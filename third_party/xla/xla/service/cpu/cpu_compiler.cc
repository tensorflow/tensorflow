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

#include "xla/service/cpu/cpu_compiler.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"

// IWYU pragma: no_include "llvm/Config/Disassemblers.def.inc"
// IWYU pragma: no_include "llvm/Config/Targets.def.inc"

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Mangler.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/cpu/alias_info.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/codegen/builtin_definition_generator.h"
#include "xla/backends/cpu/codegen/execution_engine.h"
#include "xla/backends/cpu/codegen/ir_compiler.h"
#include "xla/backends/cpu/codegen/jit_compiler.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/constant_allocation.h"
#include "xla/backends/cpu/core/backend_config.pb.h"
#include "xla/backends/cpu/core/cpu_options.h"
#include "xla/backends/cpu/core/metrics.h"
#include "xla/backends/cpu/custom_fusion_configs.h"
#include "xla/backends/cpu/export_hlo.h"
#include "xla/backends/cpu/runtime/function_library.h"
#include "xla/backends/cpu/runtime/thunk.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/cpu/thunk_emitter/thunk_emitter.h"
#include "xla/backends/cpu/transforms/collectives/all_reduce_combiner.h"
#include "xla/backends/cpu/transforms/conv_canonicalization.h"
#include "xla/backends/cpu/transforms/cpu_instruction_fusion.h"
#include "xla/backends/cpu/transforms/cpu_layout_assignment.h"
#include "xla/backends/cpu/transforms/cpu_multi_output_fusion.h"
#include "xla/backends/cpu/transforms/embedded_while_loop_unroller.h"
#include "xla/backends/cpu/transforms/fusion_wrapper.h"
#include "xla/backends/cpu/transforms/library_rewriter.h"
#include "xla/backends/cpu/transforms/parallel_task_assignment.h"
#include "xla/backends/cpu/transforms/small_while_loop_hoisting_pass.h"
#include "xla/backends/cpu/ynn_support.h"
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/hlo/transforms/change_op_data_type.h"
#include "xla/hlo/transforms/collectives/all_gather_combiner.h"
#include "xla/hlo/transforms/collectives/all_reduce_promotion.h"
#include "xla/hlo/transforms/collectives/all_to_all_decomposer.h"
#include "xla/hlo/transforms/collectives/async_collective_custom_call_rewriter.h"
#include "xla/hlo/transforms/collectives/async_collective_replacer.h"
#include "xla/hlo/transforms/collectives/collective_permute_cse.h"
#include "xla/hlo/transforms/control_dep_rewriter.h"
#include "xla/hlo/transforms/copy_insertion.h"
#include "xla/hlo/transforms/dynamic_padder.h"
#include "xla/hlo/transforms/expanders/batched_gather_scatter_normalizer.h"
#include "xla/hlo/transforms/expanders/batchnorm_expander.h"
#include "xla/hlo/transforms/expanders/bitcast_dtypes_expander.h"
#include "xla/hlo/transforms/expanders/cholesky_expander.h"
#include "xla/hlo/transforms/expanders/comparison_expander.h"
#include "xla/hlo/transforms/expanders/dot_decomposer.h"
#include "xla/hlo/transforms/expanders/dynamic_index_splitter.h"
#include "xla/hlo/transforms/expanders/eigh_expander.h"
#include "xla/hlo/transforms/expanders/elementary_function_expander.h"
#include "xla/hlo/transforms/expanders/gather_expander.h"
#include "xla/hlo/transforms/expanders/logistic_expander.h"
#include "xla/hlo/transforms/expanders/map_inliner.h"
#include "xla/hlo/transforms/expanders/optimization_barrier_expander.h"
#include "xla/hlo/transforms/expanders/permutation_sort_expander.h"
#include "xla/hlo/transforms/expanders/qr_expander.h"
#include "xla/hlo/transforms/expanders/reduce_decomposer.h"
#include "xla/hlo/transforms/expanders/reshape_decomposer.h"
#include "xla/hlo/transforms/expanders/rng_bit_generator_expander.h"
#include "xla/hlo/transforms/expanders/rng_expander.h"
#include "xla/hlo/transforms/expanders/scan_expander.h"
#include "xla/hlo/transforms/expanders/scatter_expander.h"
#include "xla/hlo/transforms/expanders/scatter_simplifier.h"
#include "xla/hlo/transforms/expanders/select_and_scatter_expander.h"
#include "xla/hlo/transforms/expanders/shuffle_expander.h"
#include "xla/hlo/transforms/expanders/stochastic_convert_decomposer.h"
#include "xla/hlo/transforms/expanders/triangular_solve_expander.h"
#include "xla/hlo/transforms/layout_assignment.h"
#include "xla/hlo/transforms/literal_canonicalizer.h"
#include "xla/hlo/transforms/nullary_function_wrap_inliner.h"
#include "xla/hlo/transforms/operand_upcaster.h"
#include "xla/hlo/transforms/propagate_call_metadata.h"
#include "xla/hlo/transforms/shape_canonicalizer.h"
#include "xla/hlo/transforms/sharding_propagation.h"
#include "xla/hlo/transforms/sharding_remover.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/hlo/transforms/simplifiers/batch_dot_simplification.h"
#include "xla/hlo/transforms/simplifiers/broadcast_canonicalizer.h"
#include "xla/hlo/transforms/simplifiers/conditional_canonicalizer.h"
#include "xla/hlo/transforms/simplifiers/conditional_simplifier.h"
#include "xla/hlo/transforms/simplifiers/conditional_to_select.h"
#include "xla/hlo/transforms/simplifiers/convolution_group_converter.h"
#include "xla/hlo/transforms/simplifiers/dynamic_dimension_simplifier.h"
#include "xla/hlo/transforms/simplifiers/flatten_call_graph.h"
#include "xla/hlo/transforms/simplifiers/float_normalization.h"
#include "xla/hlo/transforms/simplifiers/gather_simplifier.h"
#include "xla/hlo/transforms/simplifiers/gemv_rewriter.h"
#include "xla/hlo/transforms/simplifiers/hlo_computation_deduplicator.h"
#include "xla/hlo/transforms/simplifiers/hlo_constant_folding.h"
#include "xla/hlo/transforms/simplifiers/hlo_cse.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/hlo_memory_scheduler.h"
#include "xla/hlo/transforms/simplifiers/optimize_input_output_buffer_alias.h"
#include "xla/hlo/transforms/simplifiers/recognize_reduce_window.h"
#include "xla/hlo/transforms/simplifiers/reduce_window_resizer.h"
#include "xla/hlo/transforms/simplifiers/reduce_window_rewriter.h"
#include "xla/hlo/transforms/simplifiers/reshape_mover.h"
#include "xla/hlo/transforms/simplifiers/result_caster.h"
#include "xla/hlo/transforms/simplifiers/sort_simplifier.h"
#include "xla/hlo/transforms/simplifiers/sub_byte_normalization.h"
#include "xla/hlo/transforms/simplifiers/transpose_folding.h"
#include "xla/hlo/transforms/simplifiers/tree_reduction_rewriter.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/hlo/transforms/simplifiers/while_loop_constant_sinking.h"
#include "xla/hlo/transforms/simplifiers/while_loop_simplifier.h"
#include "xla/hlo/transforms/simplifiers/zero_sized_hlo_elimination.h"
#include "xla/hlo/transforms/strip_memory_placement_annotations.h"
#include "xla/hlo/transforms/topk_rewriter.h"
#include "xla/hlo/transforms/while_loop_invariant_code_motion.h"
#include "xla/hlo/transforms/while_loop_trip_count_annotator.h"
#include "xla/literal_pool.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/call_graph.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/cpu/cpu_aot_compilation_result.h"
#include "xla/service/cpu/cpu_aot_loader.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/cpu/cpu_float_support.h"
#include "xla/service/cpu/dot_op_emitter.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/function_library_loader.h"
#include "xla/service/cpu/orc_function_library_loader.h"
#include "xla/service/cpu_gpu_shape_verifier.h"
#include "xla/service/dump.h"
#include "xla/service/dynamic_dimension_inference.h"
#include "xla/service/executable.h"
#include "xla/service/float_support.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/llvm_compiler.h"
#include "xla/service/llvm_ir/llvm_command_line_options.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/service/logical_buffer.h"
#include "xla/service/multi_module_driver.h"
#include "xla/service/slow_operation_alarm.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/shardy/shardy_xla_pass.h"
#include "xla/service/spmd/spmd_partitioner.h"
#include "xla/service/xla_transform.h"
#include "xla/shape.h"
#include "xla/shape_pool.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/host/host_platform_id.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/platform/logging.h"  // IWYU pragma: keep
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/lib/traceme_encode.h"

#ifdef TF_LLVM_X86_AVAILABLE
#include "llvm/TargetParser/X86TargetParser.h"
#endif

#ifdef XLA_ONEDNN
#include "xla/backends/cpu/libraries/onednn/onednn_float_support.h"
#include "xla/backends/cpu/transforms/onednn_contraction_rewriter.h"
#include "xla/backends/cpu/transforms/onednn_ops_rewriter.h"
#include "xla/hlo/transforms/simplifiers/simplify_fp_conversions.h"
#endif  // XLA_ONEDNN

namespace xla {
namespace {

using tsl::profiler::TraceMe;
using tsl::profiler::TraceMeEncode;

// A module identifier (prefix) for emitted LLVM modules.
static constexpr absl::string_view kXlaModuleIdentifier = "__compute_module";

// Returns a global (per-process) thread pool for XLA CPU compilation tasks.
static tsl::thread::ThreadPool* GetCompilationThreadPool() {
  // LLVM compilation has a lot of memory-bound pointer chasing and not
  // so much CPU-bound work. Based on profiling a few examples, 32 threads seems
  // to be enough to achieve maximum parallel compilation speedup.
  static constexpr int kMaxCompilationThreads = 32;

  // On Mac OS the default stack size is 512KiB, this is too small for compiling
  // reasonably sized programs
  tsl::ThreadOptions thread_options;
  thread_options.stack_size = 4 * 1024 * 1024;  // 4 MB

  static auto* const thread_pool = new tsl::thread::ThreadPool(
      tsl::Env::Default(), thread_options, "xla-cpu-codegen",
      std::min(kMaxCompilationThreads, tsl::port::MaxParallelism()));
  return thread_pool;
}

// Returns task runner that uses the global compilation thread pool.
static cpu::JitCompiler::TaskRunner GetCompilationTaskRunner() {
  return [](cpu::JitCompiler::Task task) {
    cpu::GetCpuCompilationThreadPool()->Execute(std::move(task));
  };
}

}  // namespace

namespace cpu {

inline bool IsOneDnnCompatible(bool is_aot_compile) {
#if defined(XLA_ONEDNN) && defined(ENABLE_ONEDNN_ASYNC)
  return !is_aot_compile;
#endif
  return false;
}

tsl::Executor* GetCpuCompilationThreadPool() {
  return GetCompilationThreadPool()->AsExecutor();
}

CpuCompiler::CpuCompiler() {
  // Initialize LLVM the first time the CpuCompiler is initialized.
  static bool llvm_initialized = []() {
    InitializeLLVMTarget();
    return true;
  }();
  (void)llvm_initialized;
}

absl::StatusOr<std::vector<std::unique_ptr<Executable>>> CpuCompiler::Compile(
    std::unique_ptr<HloModule> hlo_module,
    std::vector<se::StreamExecutor*> stream_execs,
    const CompileOptions& options) {
  if (stream_execs.size() != 1) {
    return Unimplemented(
        "Model partitioning not implemented for the CPU compiler");
  }

  return LLVMCompiler::Compile(std::move(hlo_module), stream_execs, options);
}

/* static */ void CpuCompiler::InitializeLLVMTarget() {
  // Initialize LLVM's MC layer for the native target.
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
}

namespace {

// Adds the HloVerifier for CPU to the given pipeline.
void AddHloVerifier(HloPassPipeline* pipeline, HloVerifierOpts&& opts = {},
                    bool debug_only = false) {
  auto verifier_metadata =
      std::make_unique<CpuGpuVerifierMetadata>(std::move(opts));

  if (debug_only) {
    pipeline->AddInvariantCheckerDebug<HloVerifier>(
        std::move(verifier_metadata), "hlo verifier (debug)");
  } else {
    pipeline->AddInvariantChecker<HloVerifier>(std::move(verifier_metadata),
                                               "hlo verifier");
  }
}

bool IsHostOffload(const HloModule* module) {
  const auto& extra_options =
      module->config().debug_options().xla_backend_extra_options();
  auto it = extra_options.find("xla_is_host_offload");
  return it != extra_options.end() && it->second == "true";
}

std::unique_ptr<HloPassFix<HloPassPipeline>> CreateSimplificationPipeline(
    absl::string_view name, HloModule* module, bool use_onednn_custom_call) {
  // Run the following passes to a fixed point.
  const bool fast_compile =
      module->config().debug_options().xla_cpu_opt_preset() ==
      xla::DebugOptions::CPU_OPT_PRESET_FAST_COMPILE;

  const int iteration_limit = fast_compile ? 4 : 25;

  auto pipeline =
      HloPassFix<HloPassPipeline>::Create(iteration_limit, std::string(name));
  AddHloVerifier(pipeline.get(), HloVerifierOpts{},
                 /*debug_only=*/true);

  AlgebraicSimplifierOptions options;
  options.set_enable_dot_strength_reduction(true);
  // "slow" minmax means we propagate nan.
  options.set_minmax_propagate_nan(
      !module->config().debug_options().xla_cpu_enable_fast_min_max());
  options.set_supports_non_canonical_dots(false);
  options.set_executing_on_cpu(true);
  options.set_enable_fast_math(
      module->config().debug_options().xla_cpu_enable_fast_math());
  options.set_enable_onednn_support(use_onednn_custom_call);
  options.set_rewrite_no_op_bitcast_convert_to_bitcast(true);
  pipeline->AddPass<AlgebraicSimplifier>(options);
  pipeline->AddPass<SortSimplifier>();
  pipeline->AddPass<HloDCE>();
  pipeline->AddPass<GatherExpander>(GatherExpander::kEliminateSimpleGathers);
  // Conversion to MLIR only works with simplified gathers.
  pipeline->AddPass<GatherSimplifier>();

  if (!IsHostOffload(module) &&
      absl::c_contains(module->config()
                           .debug_options()
                           .xla_cpu_experimental_ynn_fusion_type(),
                       DebugOptions::LIBRARY_FUSION_TYPE_REDUCE)) {
    // TreeReductionRewriter serves two purposes:
    // - Improving numerical properties by hierarchically performing reductions.
    // - Improving performance by allowing parallelism.
    // YNNPACK doesn't need TreeReductionRewriter to do either of these.
    pipeline->AddPass<TreeReductionRewriter>([](const HloInstruction* hlo) {
      return !(IsInstructionPreferredByYnn(hlo) &&
               IsReduceLikeOpSupportedByYnn(hlo));
    });
  } else {
    pipeline->AddPass<TreeReductionRewriter>();
  }

  // BatchNormExpander can create zero-sized ops, so zero-sized HLO
  // elimination has to come after that pass.
  pipeline->AddPass<ZeroSizedHloElimination>();

  pipeline->AddPass<WhileLoopInvariantCodeMotion>();
  pipeline->AddPass<TupleSimplifier>();
  pipeline->AddPass<WhileLoopConstantSinking>();
  pipeline->AddPass<WhileLoopSimplifier>();

  // TODO(b/134075051): Re-enable after b/134075051 is fixed.
  // pipeline->AddPass<SliceSinker>();

  pipeline->AddPass<HloDCE>();
  pipeline->AddPass<ReshapeMover>();
  pipeline->AddPass<HloConstantFolding>(
      options::FoldAllConstants(module->config())
          ? HloConstantFolding::Level::kAggressive
          : HloConstantFolding::Level::kDefault);
  pipeline->AddPass<ConditionalSimplifier>();

  return pipeline;
}

auto LibrarySupportsConvolution(HloModule* module) {
  const bool ynnpack_convolution_enabled =
      !IsHostOffload(module) &&
      absl::c_linear_search(
          module->config()
              .debug_options()
              .xla_cpu_experimental_ynn_fusion_type(),
          DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_CONVOLUTION);
  return [=](const HloInstruction& instr) {
    return ynnpack_convolution_enabled && IsInstructionPreferredByYnn(&instr) &&
           IsConvolutionOpSupportedByYnn(&instr);
  };
}

auto LibrarySupportsDot(HloModule* module) {
  const bool ynnpack_dot_enabled =
      !IsHostOffload(module) &&
      absl::c_linear_search(module->config()
                                .debug_options()
                                .xla_cpu_experimental_ynn_fusion_type(),
                            DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT);
  return [=](const HloInstruction& instr) {
    if (ynnpack_dot_enabled && IsInstructionPreferredByYnn(&instr) &&
        IsDotSupportedByYnn(&instr).value_or(false)) {
      return true;
    }

    return false;
  };
}

// Rewrites BF16-emulated F32 dot algorithms to standard F32 dots on CPU, where
// native F32 arithmetic is at least as accurate and supported by all CPU
// emitters.
class CpuDotAlgorithmRewriter : public HloModulePass {
 public:
  absl::string_view name() const override {
    return "cpu-dot-algorithm-rewriter";
  }

 protected:
  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    bool changed = false;
    for (HloComputation* computation :
         module->computations(execution_threads)) {
      for (HloInstruction* instr : computation->instructions()) {
        if (instr->opcode() != HloOpcode::kDot) {
          continue;
        }
        auto* dot = Cast<HloDotInstruction>(instr);
        switch (dot->precision_config().algorithm()) {
          case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
          case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
          case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
            dot->mutable_precision_config()->set_algorithm(
                PrecisionConfig::ALG_UNSET);
            changed = true;
            break;
          default:
            break;
        }
      }
    }
    return changed;
  }
};

// Per-pass predicate for `FlattenCallGraph` that returns true iff `computation`
// is only called directly by `kCall` instructions and is not transitively
// reachable from any `CallContext::kEmbedded` caller. Used to keep pure
// control-flow `kCall` callees deduplicated while splitting direct and
// transitive `CallContext::kBoth` callees as well as non-`kCall`
// subcomputations (such as `kWhile` and `kConditional` bodies).
//
// Caches computations proven to have no transitive `kEmbedded` caller; this
// property is monotone within a single `FlattenCallGraph` run because cloning
// only partitions existing caller edges and never introduces new `kEmbedded`
// ancestors (must not be reused across passes or wrapped in `HloPassFix`).
// Direct `kCall`-only callers are always checked first, and negative results
// are not cached because splitting away a mixed embedded caller can leave a
// computation purely `kCall`-called.
class SkipCloningForControlFlowCalls {
 public:
  bool operator()(const HloComputation& computation) {
    const auto callers = computation.caller_instructions();
    if (!absl::c_all_of(callers, [](const HloInstruction* caller) {
          return caller->opcode() == HloOpcode::kCall;
        })) {
      return false;
    }
    if (no_embedded_ancestor_.contains(&computation)) {
      return true;
    }
    if (absl::c_all_of(callers, [&](const HloInstruction* caller) {
          const HloComputation* parent = caller->parent();
          return parent == nullptr || no_embedded_ancestor_.contains(parent);
        })) {
      no_embedded_ancestor_.insert(&computation);
      return true;
    }
    std::vector<const HloComputation*> worklist;
    absl::flat_hash_set<const HloComputation*> visited = {&computation};
    for (const HloInstruction* caller : callers) {
      if (const HloComputation* parent = caller->parent();
          parent != nullptr && !no_embedded_ancestor_.contains(parent) &&
          visited.insert(parent).second) {
        worklist.push_back(parent);
      }
    }
    while (!worklist.empty()) {
      const HloComputation* current = worklist.back();
      worklist.pop_back();
      for (const HloInstruction* caller : current->caller_instructions()) {
        if (GetInstructionCallContext(caller->opcode()) ==
            CallContext::kEmbedded) {
          return false;
        }
        if (const HloComputation* parent = caller->parent();
            parent != nullptr && !no_embedded_ancestor_.contains(parent) &&
            visited.insert(parent).second) {
          worklist.push_back(parent);
        }
      }
    }
    no_embedded_ancestor_.insert(visited.begin(), visited.end());
    return true;
  }

 private:
  absl::flat_hash_set<const HloComputation*> no_embedded_ancestor_;
};

}  // namespace

absl::Status CpuCompiler::RunHloPassesThroughLayoutAssn(
    HloModule* module, bool is_aot_compile,
    TargetMachineFeatures* target_machine_features) {
  const int64_t num_partitions = module->config().num_partitions();
  const bool use_shardy_partitioner = module->config().use_shardy_partitioner();
  const bool fast_compile =
      module->config().debug_options().xla_cpu_opt_preset() ==
      xla::DebugOptions::CPU_OPT_PRESET_FAST_COMPILE;
  const bool flatten_before_fusion =
      !options::FlattenAfterFusion(module->config()) && !fast_compile;
  const bool is_host_offload = IsHostOffload(module);

  // Replace asynchronous collectives with synchronous ones.
  HloPassPipeline async_collective_pipeline("async-collective");
  async_collective_pipeline.AddPass<AsyncCollectiveCustomCallRewriter>(
      /*use_legacy_collectives=*/false);
  AsyncCollectiveReplacer::Config acr_config(HloPredicateTrue);
  async_collective_pipeline.AddPass<AsyncCollectiveReplacer>(acr_config);
  ABSL_RETURN_IF_ERROR(async_collective_pipeline.Run(module).status());

  if (num_partitions > 1) {
    if (!module->config().use_spmd_partitioning()) {
      return InvalidArgument(
          "num_partitions=%d but SPMD partitioning not enabled.",
          num_partitions);
    }
    HloPassPipeline spmd_pipeline("spmd-partitioner");
    AddHloVerifier(&spmd_pipeline);
    if (use_shardy_partitioner) {
      spmd_pipeline.AddPass<CallInliner>();
      spmd_pipeline.AddPass<sdy::ShardyXLA>();
      spmd_pipeline.AddPass<StripMemoryPlacementAnnotations>(
          StripMemoryPlacementAnnotations::ShardingMode::
              kPostShardingPropagation);
      spmd_pipeline.AddPass<ZeroSizedHloElimination>();
      // Split any computation with a non-kCall caller or transitive embedded
      // caller (e.g., kCustomCall -> kCall) before SpmdPartitioner, while
      // leaving pure control-flow kCall-only callees deduplicated. This relies
      // on ShardyXLA (`dedupFunctionsFully == false` plus call-site reshard
      // insertion) keeping operand and result shardings uniform across all call
      // sites of a shared callee.
      spmd_pipeline.AddPass<FlattenCallGraph>(SkipCloningForControlFlowCalls());
    } else {
      // Run legacy IR cleanup passes before ShardingPropagation.
      spmd_pipeline.AddPass<FlattenCallGraph>();
      spmd_pipeline.AddPass<CallInliner>();
      spmd_pipeline.AddPass<StripMemoryPlacementAnnotations>();
      spmd_pipeline.AddPass<ZeroSizedHloElimination>();
      spmd_pipeline.AddPass<ShardingPropagation>(
          /*is_spmd=*/true, /*propagate_metadata=*/false);
    }
    spmd::SpmdPartitionerOptions spmd_options;
    spmd_options.threshold_for_windowed_einsum_mib = 100000;
    spmd_pipeline.AddPass<spmd::SpmdPartitioner>(
        num_partitions, module->config().replica_count(), spmd_options);
    spmd_pipeline.AddPass<ControlDepRewriter>();
    spmd_pipeline.AddPass<NullaryFunctionWrapInliner>();
    if (module->config().debug_options().xla_enable_enzyme_comms_opt()) {
      spmd_pipeline.AddPass<RecognizeReduceWindow>();
      spmd_pipeline.AddPass<CollectivePermuteCSE>();
    }
    spmd_pipeline.AddPass<xla::CallInliner>(
        /*single_call_site=*/false,
        /*composites_to_preserve=*/absl::flat_hash_set<std::string>{},
        /*override_policy=*/
        [](const xla::CallGraph& call_graph,
           const xla::HloInstruction* instruction) {
          if (absl::StrContains(instruction->to_apply()->name(),
                                sdy::kInlineableManualComputationFuncName)) {
            return CallInliner::InlineOverridePolicy::kAllowInline;
          }
          return CallInliner::InlineOverridePolicy::kProhibitInline;
        });
    // Flatten remaining shared callees after manual-computation inlining. Under
    // post-fusion flattening or fast compile, still split non-kCall
    // subcomputations (e.g., kWhile/kConditional bodies duplicated by inlining)
    // before simplification and layout assignment while deferring pure kCall
    // flattening until after fusion.
    if (use_shardy_partitioner) {
      if (flatten_before_fusion) {
        spmd_pipeline.AddPass<FlattenCallGraph>();
      } else {
        spmd_pipeline.AddPass<FlattenCallGraph>(
            SkipCloningForControlFlowCalls());
      }
    }
    ABSL_RETURN_IF_ERROR(spmd_pipeline.Run(module).status());
  } else {
    HloPassPipeline sharding_removal_pipeline("sharding-removal");
    AddHloVerifier(&sharding_removal_pipeline);
    if (!use_shardy_partitioner && flatten_before_fusion) {
      sharding_removal_pipeline.AddPass<FlattenCallGraph>();
    }
    // Remove redundant sharding ops when partition_count == 1.
    sharding_removal_pipeline.AddPass<ShardingRemover>();
    // Run ShardyXLA without propagation, which enforces use-tuple-args and
    // clears `inlineable="xla_late"` on manual computations before
    // FlattenCallGraph.
    if (use_shardy_partitioner) {
      sharding_removal_pipeline.AddPass<sdy::ShardyXLA>(
          /*runSdyShardingPropagation=*/false);
    }
    sharding_removal_pipeline.AddPass<StripMemoryPlacementAnnotations>();
    if (use_shardy_partitioner && flatten_before_fusion) {
      sharding_removal_pipeline.AddPass<FlattenCallGraph>();
    }
    sharding_removal_pipeline.AddPass<ControlDepRewriter>();
    sharding_removal_pipeline.AddPass<NullaryFunctionWrapInliner>();
    sharding_removal_pipeline.AddPass<HloDCE>();
    ABSL_RETURN_IF_ERROR(sharding_removal_pipeline.Run(module).status());
  }

  {
    // SubbytePacker must be run before the rest of the pipeline since it
    // modifies the layout of the entry computation inputs/outputs, which is
    // passed to LayoutAssignment.
    HloPassPipeline subbyte_packer_pipeline("SubbytePacker pipeline");
    subbyte_packer_pipeline.AddPass<SubByteNormalization>(
        SubByteNormalization::SET_ELEMENT_SIZE);
    ABSL_RETURN_IF_ERROR(subbyte_packer_pipeline.Run(module).status());
  }

  HloPassPipeline pipeline("HLO passes through layout assignment");
  AddHloVerifier(&pipeline);
  pipeline.AddPass<BatchedGatherScatterNormalizer>();
  pipeline.AddPass<ResultCaster>();

  auto library_supports_dot = LibrarySupportsDot(module);

  auto library_supports_convolution = LibrarySupportsConvolution(module);

  auto call_library_for_instruction = [&](const HloInstruction& instr) {
    if (is_host_offload) {
      return false;
    }
    switch (instr.opcode()) {
      case HloOpcode::kDot: {
        auto dot_strategy = GetDotImplementationStrategy(
            module->config(), instr, *target_machine_features,
            /*allow_runtime_calls=*/true);
        if (dot_strategy != DotImplementationStrategy::kEigen) {
          // We aren't going to call a library for this dot.
          return false;
        }
        return library_supports_dot(instr);
      }
      case HloOpcode::kConvolution:
        return library_supports_convolution(instr);
      case HloOpcode::kReduce:
      case HloOpcode::kReduceWindow:
        return IsInstructionPreferredByYnn(&instr) &&
               IsReduceLikeOpSupportedByYnn(&instr);
      default:
        return false;
    }
  };

  // If YNNPACK is enabled, we only need to upcast dots that YnnDotThunk does
  // not support. `upcaster_filter` returns false if the instruction shouldn't
  // be processed.
  HloPredicate upcaster_filter = [&](const HloInstruction* instr) {
    return !call_library_for_instruction(*instr);
  };

  // xla::cpu::GetDotImplementationStrategy (used by
  // call_library_for_instruction) relies on the canonical form of dots.
  pipeline.AddPass<DotDecomposer>();
  pipeline.AddPass<CpuDotAlgorithmRewriter>();
  pipeline.AddPass<OperandUpcaster>(upcaster_filter);

  // Expand random number generation.
  pipeline.AddPass<RngExpander>();
  pipeline.AddPass<RngBitGeneratorExpander>(RandomAlgorithm::RNG_PHILOX);

  // Remove zero-sized HLO from the input so that other passes don't have to
  // handle it.
  pipeline.AddPass<ZeroSizedHloElimination>();

  pipeline.AddPass<DynamicIndexSplitter>();

  pipeline.AddPass<ConditionalToSelect>();
  pipeline.AddPass<MapInliner>();

  // The TopkDecomposer generates a compare op with order=TOTAL and must
  // run before the ComparisonExpander which rewrites such comparisons.
  pipeline.AddPass<TopkDecomposer>([&](const HloInstruction* instr) {
    return instr->opcode() == HloOpcode::kTopK;
  });

  // Replaces sort with scatter where possible. Needs to run before
  // ComparisonExpander, as this rewrite requires a simple less-than comparator.
  pipeline.AddPass<PermutationSortExpander>();

  pipeline.AddPass<ComparisonExpander>(
      /*expand_via_upcast=*/
      absl::Span<const std::pair<PrimitiveType, PrimitiveType>>{},
      [](const HloInstruction* instr) {
        if (instr->comparison_order() != ComparisonOrder::kWeak) {
          return true;
        }
        const HloComputation* comp = instr->parent();
        if (comp->root_instruction() != instr ||
            comp->caller_instructions().empty()) {
          return true;
        }
        // Skip expanding if all callers use SortThunk's fast sort path.
        return !absl::c_all_of(comp->caller_instructions(),
                               [](const HloInstruction* caller) {
                                 return caller->opcode() == HloOpcode::kSort &&
                                        ThunkEmitter::MatchSortDirection(
                                            Cast<HloSortInstruction>(caller))
                                            .has_value();
                               });
      });
  pipeline.AddPass<CholeskyExpander>();
  pipeline.AddPass<QrExpander>();
  pipeline.AddPass<EighExpander>();
  pipeline.AddPass<TriangularSolveExpander>();
  pipeline.AddPass<AllToAllDecomposer>();
  pipeline.AddPass<StochasticConvertDecomposer>();

  // Inline computations with a single call site.
  pipeline.AddPass<CallInliner>(/*single_call_site=*/true);
  pipeline.AddPass<BatchDotSimplification>();
  pipeline.AddPass<DotDecomposer>();

  // Rewrite to custom calls with target as oneDNN library calls.
  bool use_onednn_custom_call =
      !is_host_offload &&
      module->config()
          .debug_options()
          .xla_cpu_experimental_onednn_custom_call() &&
      IsOneDnnCompatible(is_aot_compile);
#ifdef XLA_ONEDNN
  if (use_onednn_custom_call) {
    // Placing OneDnnOpsRewriter here to match the flax patterns
    // TODO: Decide where would be the appropriate place for this pass to make
    // it more generic
    // TODO - intel: Name of the pass might seem redundant as oneDnnRewriter,
    // but in future plan to rename oneDNNrewriter to specific to onednn matmul
    pipeline.AddPass<OneDnnOpsRewriter>();
  }
#endif  // XLA_ONEDNN

  // Promote BF16 all-reduce to F32.
  const std::pair<PrimitiveType, PrimitiveType> ar_promoted_types[] = {
      {BF16, F32}};
  pipeline.AddPass<AllReducePromotion>(ar_promoted_types);
  // Convert BF16 and F8 operations to F32 and F16 respectively so that the CPU
  // backend can support BF16/F8 operations without directly implementing a
  // BF16/F8 lowering for most ops.
  CpuFloatSupport bf16_support(BF16, call_library_for_instruction);
#ifdef XLA_ONEDNN
  bool use_onednn_graph =
      !is_host_offload &&
      module->config().debug_options().xla_cpu_use_onednn() &&
      IsOneDnnCompatible(is_aot_compile);
  OneDnnFloatSupport onednn_bf16_support(BF16, call_library_for_instruction);
  if (use_onednn_custom_call || use_onednn_graph) {
    pipeline.AddPass<FloatNormalization>(&onednn_bf16_support);
  } else {
    pipeline.AddPass<FloatNormalization>(&bf16_support);
  }
#else
  pipeline.AddPass<FloatNormalization>(&bf16_support);
#endif  // XLA_ONEDNN
  FloatSupport f8e5m2_support(F8E5M2, F16);
  pipeline.AddPass<FloatNormalization>(&f8e5m2_support);
  FloatSupport f8e4m3_support(F8E4M3, F16);
  pipeline.AddPass<FloatNormalization>(&f8e4m3_support);
  FloatSupport f8e4m3fn_support(F8E4M3FN, F16);
  pipeline.AddPass<FloatNormalization>(&f8e4m3fn_support);
  FloatSupport f8e4m3b11fnuz_support(F8E4M3B11FNUZ, F16);
  pipeline.AddPass<FloatNormalization>(&f8e4m3b11fnuz_support);
  FloatSupport f8e5m2fnuz_support(F8E5M2FNUZ, F16);
  pipeline.AddPass<FloatNormalization>(&f8e5m2fnuz_support);
  FloatSupport f8e4m3fnuz_support(F8E4M3FNUZ, F16);
  pipeline.AddPass<FloatNormalization>(&f8e4m3fnuz_support);
  FloatSupport f8e3m4_support(F8E3M4, F16);
  pipeline.AddPass<FloatNormalization>(&f8e3m4_support);
  FloatSupport s4_support(S4, S8);
  pipeline.AddPass<FloatNormalization>(&s4_support);
  FloatSupport u4_support(U4, U8);
  pipeline.AddPass<FloatNormalization>(&u4_support);
  FloatSupport f4e2m1fn_support(F4E2M1FN, F16);
  pipeline.AddPass<FloatNormalization>(&f4e2m1fn_support);
  FloatSupport f6e2m3fn_support(F6E2M3FN, F16);
  pipeline.AddPass<FloatNormalization>(&f6e2m3fn_support);
  FloatSupport f6e3m2fn_support(F6E3M2FN, F16);
  pipeline.AddPass<FloatNormalization>(&f6e3m2fn_support);
  FloatSupport f8e8m0fnu_support(F8E8M0FNU, F32);
  pipeline.AddPass<FloatNormalization>(&f8e8m0fnu_support);
  // After canonicalization, there may be more batch dots that can be
  // simplified.
  pipeline.AddPass<BatchDotSimplification>();
  auto cost_model = [](HloInstruction* conv) {
    // We need a cost model for CPUs. Currently, do nothing.
    return false;
  };
  pipeline.AddPass<ConvolutionGroupConverter>(
      /*should_expand=*/
      [&library_supports_convolution](HloInstruction* conv) {
        return !library_supports_convolution(*conv);
      },
      cost_model,
      /*convert_batch_groups_only=*/true);
  auto feature_group_should_expand =
      [&library_supports_convolution](HloInstruction* conv) {
        if (library_supports_convolution(*conv)) {
          return false;
        }
        switch (conv->shape().element_type()) {
          case F16:
          case F32:
            return false;
          default:
            return true;
        }
      };
  pipeline.AddPass<ConvolutionGroupConverter>(
      feature_group_should_expand, cost_model,
      /*convert_batch_groups_only=*/false);
  pipeline.AddPass<BatchNormExpander>(
      /*rewrite_training_op=*/true,
      /*rewrite_inference_op=*/true,
      /*rewrite_grad_op=*/true);
  pipeline.AddPass<LogisticExpander>();
  pipeline.AddPass<ElementaryFunctionExpander>();
  pipeline.AddPass<ConditionalCanonicalizer>();
  pipeline.AddPass<DynamicDimensionSimplifier>();

  int64_t rw_length =
      module->config().debug_options().xla_reduce_window_rewrite_base_length();
  pipeline.AddPass<HloPassFix<AssociativeScanRewriter>>(rw_length);
  if (rw_length != 0) {
    pipeline.AddPass<HloPassFix<ReduceWindowRewriter>>(rw_length);
    pipeline.AddPass<ReduceWindowResizer>();
  }
  pipeline.AddPass<ScanExpander>();
  auto dynamic_padder_options = DynamicPadderOptions();
  // TODO(pgavin): ShapeChecks were never implemented correctly by the dynamic
  // padder.  The mode defaults to kIgnore, and it was not overridden for nested
  // computations (such as while bodies or conditional branches), and so cases
  // that could not be proven would still be accepted even with compile-time
  // checks enabled.  Recent changes to the DynamicPadder correctly
  // override the mode.  However, some models have started to rely on the check
  // being ignored, and they would be broken if it is enforced.
  dynamic_padder_options.shape_check_mode =
      DynamicDimensionInference::ShapeCheckMode::kIgnore;
  pipeline.AddPass<DynamicPadder>(dynamic_padder_options);

  pipeline.AddPass<ConvCanonicalization>(target_machine_features);

  // If we aren't going to call a library, run fp16 dots/convs in fp32 and then
  // downcast the result to fp16. Justification:
  //
  //   - This is significantly faster on our CPUs today than true fp16.
  //   - It's numerically more accurate.  (Granted, this is not always
  //     desirable, thus the ability to disable this functionality.)
  //   - It matches more closely the GPU's behavior on fp16 dot/conv, where
  //     accumulation happens in f32.
  if (!module->config().debug_options().xla_cpu_strict_dot_conv_math()) {
    auto dot_conv_f16_to_f32_filter = [&](const HloInstruction* instr) {
      if (instr->opcode() != HloOpcode::kDot &&
          instr->opcode() != HloOpcode::kConvolution) {
        return false;
      }

#ifdef XLA_ONEDNN
      // We must re-obtain the reference to debug_options because the previous
      // reference is invalidated by the pipeline passes that run before this
      // lambda.
      const DebugOptions& debug_options = module->config().debug_options();
      if ((debug_options.xla_cpu_use_onednn() ||
           debug_options.xla_cpu_experimental_onednn_custom_call()) &&
          cpu::OneDnnContractionRewriter::ShouldRewriteInstr(instr, true)) {
        return false;
      }
#endif  // XLA_ONEDNN

      if (call_library_for_instruction(*instr)) {
        return false;
      }
      return true;
    };
    pipeline.AddPass<ChangeOpDataType>(F16, F32, dot_conv_f16_to_f32_filter);
  }

  pipeline.AddPass(CreateSimplificationPipeline("simplification", module,
                                                use_onednn_custom_call));

  // Expand shuffles after DynamicPadder and initial simplification so
  // algebraic simplification and constant folding see the original kShuffle.
  pipeline.AddPass<ShuffleExpander>();

  // Scatter expander is sandwiched between two simplification pipelines to
  // enable constant folding with the original scatter instructions (which is
  // more efficient than with the expanded version) but then to also ensure that
  // the resulting while loops are simplified.
  pipeline.AddPass<SelectAndScatterExpander>();
  pipeline.AddPass<ScatterExpander>(ScatterExpander::kEliminateSimpleScatters);
  pipeline.AddPass<ScatterSimplifier>();
  // The nested IR emitter cannot emit while loops (e.g. the ones the scatter
  // expansion produces) inside embedded computations, so unroll them.
  // Fusions are never formed inside embedded computations (e.g. sort
  // comparators), so scatters there cannot use the fusion emitter. Unrolling
  // a loop can move a scatter from its body into an embedded computation, so
  // expand and unroll to a fixed point.
  auto& embedded_pipeline = pipeline.AddPass<HloPassFix<HloPassPipeline>>(
      "embedded_scatter_expansion");
  embedded_pipeline.AddPass<ScatterExpander>(
      ScatterExpander::kEliminateEmbeddedScatters);
  embedded_pipeline.AddPass<EmbeddedWhileLoopUnroller>();

  pipeline.AddPass(CreateSimplificationPipeline(
      "post_scatter_expansion_simplification", module, use_onednn_custom_call));
  pipeline.AddPass<GemvRewriter>(/*is_layout_sensitive=*/false);

  pipeline.AddPass<BitcastDtypesExpander>();

  pipeline.AddPass<TopkRewriter>([](const HloSortInstruction* sort, int64_t) {
    return sort->operand(0)->shape().element_type() == F32;
  });
  pipeline.AddPass<TransposeFolding>(
      [&](const HloInstruction& dot, int64_t operand) -> absl::StatusOr<bool> {
        if (DotImplementationCanHandleTranspose(dot, *target_machine_features,
                                                /*allow_runtime_calls=*/true)) {
          return TransposeFolding::IsRowColumnTransposeDotOperand(dot, operand);
        }
        return false;
      },
      TransposeFolding::NeverFoldTranspose);
  pipeline.AddPass<HloCSE>(/*is_layout_sensitive=*/false);

  // Annotate while loops with statically known trip counts, so that at run time
  // we can avoid running the loop condition computations.
  pipeline.AddPass<WhileLoopTripCountAnnotator>();

  if (flatten_before_fusion) {
    pipeline.AddPass<FlattenCallGraph>();
  } else {
    // Split non-kCall subcomputations newly shared during simplification
    // (e.g., kWhile bodies inside callees shallow-cloned by
    // HloConstantFolding::SpecializeCalls) before CpuLayoutAssignment, while
    // keeping pure control-flow kCall callees deduplicated until after fusion.
    pipeline.AddPass<FlattenCallGraph>(SkipCloningForControlFlowCalls());
  }

  pipeline.AddPass<CpuLayoutAssignment>(
      module->mutable_entry_computation_layout(), target_machine_features);
  // Run SubByteNormalization because CpuLayoutAssignment may modify a
  // Layout's element_size_in_bits field.
  pipeline.AddPass<SubByteNormalization>(
      SubByteNormalization::SET_ELEMENT_SIZE);

  // Canonicalize all shapes in the module.
  pipeline.AddPass<ShapeCanonicalizer>(ShapePool::Default());

  // Finally canonicalize all literals larger than 1024 bytes in the module to
  // reuse the same literal across multiple HLO modules.
  pipeline.AddPass<LiteralCanonicalizer>(LiteralPool::Default(),
                                         /*min_size_bytes=*/1024);

  return pipeline.Run(module).status();
}

absl::Status CpuCompiler::RunHloPassesAfterLayoutAssn(
    HloModule* module, bool is_aot_compile,
    TargetMachineFeatures* target_machine_features,
    const CompileOptions& compile_options) {
  const auto& debug_options = module->config().debug_options();
  const bool is_host_offload = IsHostOffload(module);

  bool flatten_after_fusion = options::FlattenAfterFusion(module->config());
  if (debug_options.xla_cpu_opt_preset() ==
      xla::DebugOptions::CPU_OPT_PRESET_FAST_COMPILE) {
    flatten_after_fusion = true;
  }
  HloPassPipeline pipeline("HLO passes after layout assignment");

  {
    HloPassPipeline normalization_pipeline("hlo normalization");
    normalization_pipeline.AddPass<ReshapeDecomposer>();
    normalization_pipeline.AddPass<ReduceDecomposer>();
    normalization_pipeline.AddPass<BroadcastCanonicalizer>();
    ABSL_RETURN_IF_ERROR(normalization_pipeline.Run(module).status());
  }

  // After layout assignment, use a layout-sensitive verifier.
  pipeline.AddPass<HloPassPipeline>("after layout assignment");
  AddHloVerifier(&pipeline, HloVerifierOpts{}.MakeLayoutSensitive(),
                 /*debug_only=*/true);

  pipeline.AddPass<ReshapeDecomposer>();

  const int max_parallelism =
      module->config().intra_op_parallelism_threads() > 0
          ? module->config().intra_op_parallelism_threads()
          : tsl::port::NumSchedulableCPUs();

  bool use_onednn_custom_call =
      !is_host_offload &&
      debug_options.xla_cpu_experimental_onednn_custom_call() &&
      IsOneDnnCompatible(is_aot_compile);

#ifdef XLA_ONEDNN
  if (use_onednn_custom_call) {
    // Run SimplifyFPConversions pass to simplify the BF16 pattern and make it
    // easier to match.
    // Remove `f32 -> bf16 -> f32` casts inserted by bf16 normalization.
    if (debug_options.xla_allow_excess_precision()) {
      pipeline.AddPass<SimplifyFPConversions>();
    }
    bool use_onednn_graph =
        !is_host_offload && debug_options.xla_cpu_use_onednn() &&
        (!debug_options.xla_cpu_experimental_onednn_fusion_type().empty());
    pipeline.AddPass<OneDnnContractionRewriter>(
        max_parallelism, compile_options.thread_pool, use_onednn_graph);
    // Run SimplifyFPConversions pass again to remove redundant Convert ops
    // that may exist as a result of running OneDnnContractionRewriter pass.
    if (debug_options.xla_allow_excess_precision()) {
      pipeline.AddPass<SimplifyFPConversions>();
    }
  }
#endif  // XLA_ONEDNN

  // Guard this experimental pipeline with flags until we make sure that
  // calling `DotDecomposer` early is okay.
  //
  // XNNPACK ops availability checks depend on the layout information,
  // so until another solution is developed the passes creating XNNPACK fusions
  // have to run after layout assignment.
  const bool use_ynnpack =
      !is_host_offload &&
      !debug_options.xla_cpu_experimental_ynn_fusion_type().empty();
  const bool use_onednn =
      !is_host_offload && debug_options.xla_cpu_use_onednn();
  LibraryRewriterOptions options = {
      /*use_onednn=*/use_onednn,
      /*use_ynnpack=*/use_ynnpack,
      /*onednn_fusion_types=*/
      &debug_options.xla_cpu_experimental_onednn_fusion_type(),
      /*ynn_fusion_types=*/
      &debug_options.xla_cpu_experimental_ynn_fusion_type()};
  if (options.use_onednn || options.use_ynnpack) {
    HloPassPipeline lib_pipeline("dot-library-passes");
    lib_pipeline.AddPass<DotDecomposer>();
    lib_pipeline.AddPass<LibraryRewriter>(target_machine_features, options);
    ABSL_RETURN_IF_ERROR(lib_pipeline.Run(module).status());
  }

  CpuAliasInfo alias_info;
  bool use_multi_output_fusion =
      options::UseMultiOutputFusion(module->config());
  pipeline.AddPass<CpuInstructionFusion>(
      &alias_info,
      /*may_duplicate=*/!use_multi_output_fusion);

  pipeline.AddPass<FusionWrapper>(target_machine_features);

  if (use_multi_output_fusion) {
    pipeline.AddPass<CpuMultiOutputFusion>(&alias_info);
    pipeline.AddPass<TupleSimplifier>();
  }

  if (flatten_after_fusion) {
    pipeline.AddPass<FlattenCallGraph>();
    pipeline.AddPass<CallInliner>(/*single_call_site=*/true);
  }

  // Combine collective operations to maximize network bandwidth usage.
  constexpr int64_t kCombineBytes = std::numeric_limits<int64_t>::max();
  constexpr int64_t kCombineCount = 256;
  pipeline.AddPass<CpuAllReduceCombiner>(kCombineBytes, kCombineCount);
  const int64_t all_gather_threshold =
      module->config()
          .debug_options()
          .xla_cpu_all_gather_combine_threshold_bytes();
  if (all_gather_threshold > 0) {
    pipeline.AddPass<AllGatherCombiner>(all_gather_threshold,
                                        /*combine_threshold_count=*/64,
                                        /*combine_by_dim=*/true);
  }
  pipeline.AddPass<TupleSimplifier>();

  // The LayoutAssignment pass may leave behind kCopy instructions which are
  // duplicate or NOPs, so remove them with algebraic simplification and CSE.
  // Run this to a fixed point.
  [&pipeline = pipeline.AddPass<HloPassFix<HloPassPipeline>>(
       "simplification after layout assignment"),
   &module, use_onednn_custom_call] {
    AddHloVerifier(
        &pipeline,
        HloVerifierOpts{}.MakeLayoutSensitive().WithInstructionCanChangeLayout(
            LayoutAssignment::InstructionCanChangeLayout),
        /*debug_only=*/true);
    AlgebraicSimplifierOptions options;
    options.set_is_layout_sensitive(true);
    options.set_supports_non_canonical_dots(false);
    options.set_enable_dot_strength_reduction(true);
    // "slow" minmax means we propagate nan.
    options.set_minmax_propagate_nan(
        !module->config().debug_options().xla_cpu_enable_fast_min_max());
    options.set_executing_on_cpu(true);
    options.set_enable_onednn_support(use_onednn_custom_call);
    options.set_rewrite_no_op_bitcast_convert_to_bitcast(true);
    pipeline.AddPass<AlgebraicSimplifier>(options);
    pipeline.AddPass<HloDCE>();
    pipeline.AddPass<HloCSE>(/*is_layout_sensitive=*/true);
  }();

  // Safeguard for late elemental instructions created during post-layout
  // simplification.
  pipeline.AddPass<FusionWrapper>(target_machine_features);

  // Outline ops in the entry computation into calls to subcomputations.
  if (!is_aot_compile) {
    // Run ParallelTaskAssigner to assign parallel tasks to HLOs in module.
    // Note this is not run for AOT because it would bring in thread pool
    // and thread synchronization dependencies which would likely increase
    // binary size (and most AOT applications are single-threaded).
    // TODO(b/29630486) Support multi-threaded AOT.
    pipeline.AddPass<ParallelTaskAssigner>(
        max_parallelism, ShapeSizeBytesFunction(), target_machine_features);
  }

  // Copy insertion should be performed immediately before IR emission to
  // avoid inserting unnecessary copies (later pass adds an instruction which
  // materializes the value) or missing a necessary copy (later pass removes
  // an instruction which materializes a value). DCE must be run immediately
  // before (and sometime after) copy insertion, to avoid dead code from
  // interfering with the rewrites.
  pipeline.AddPass<HloDCE>();
  pipeline.AddPass<OptimizeInputOutputBufferAlias>(true);

  pipeline.AddPass<CopyInsertion>(&alias_info);

  // The hoisting of small while loops is only useful in the context of the
  // thunk runtime.
  {
    ABSL_ASSIGN_OR_RETURN(
        int64_t byte_threshold,
        xla::cpu::options::SmallWhileLoopByteThreshold(module->config()));
    pipeline.AddPass<SmallWhileLoopHoistingPass>(byte_threshold,
                                                 target_machine_features);
  }

  pipeline.AddPass<PropagateCallMetadata>();
  pipeline.AddPass<ApplyXlaTransforms>(
      HloXlaTransform::PipelineStage::kPreScheduler);
  pipeline.AddPass<HloDCE>();
  ABSL_RETURN_IF_ERROR(pipeline.Run(module).status());

  if (use_ynnpack) {
    for (HloComputation* computation : module->MakeNonfusionComputations()) {
      for (HloInstruction* instr : computation->instructions()) {
        if (!instr->IsCustomFusion()) {
          continue;
        }
        absl::StatusOr<BackendConfig> backend_config =
            instr->backend_config<BackendConfig>();
        if (backend_config.ok() &&
            backend_config->fusion_config().kind() == kYnnFusionKind) {
          MarkConstantYnnFusionOperands(Cast<HloFusionInstruction>(instr));
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status CpuCompiler::RunHloPasses(HloModule* module, bool is_aot_compile,
                                       llvm::TargetMachine* target_machine,
                                       const CompileOptions& compile_options) {
  TargetMachineFeatures target_machine_features(target_machine);

  const bool has_uploader =
      GetGlobalSymbolUploaderRegistry().uploader() != nullptr &&
      module->config().debug_options().xla_enable_hlo_modules_upload();
  TargetMachineOptionsProto target_machine_options_proto;
  std::optional<std::string> unoptimized_fingerprint;

  if (has_uploader) {
    TargetMachineOptions target_machine_options;
    if (target_machine != nullptr) {
      target_machine_options =
          TargetMachineOptions(target_machine->getTargetTriple().normalize(),
                               target_machine->getTargetCPU(),
                               target_machine->getTargetFeatureString());
    } else {
      target_machine_options =
          TargetMachineOptions(module->config().debug_options());
      if (compile_options.cpu_target_config &&
          compile_options.cpu_target_config->cpu_target_machine_options) {
        target_machine_options = compile_options.cpu_target_config
                                     ->cpu_target_machine_options.value();
      }
    }
    target_machine_options_proto = target_machine_options.ToProto();
    unoptimized_fingerprint =
        MaybeUploadUnoptimizedCpuSymbols(module, target_machine_options_proto);
  }

  ABSL_RETURN_IF_ERROR(RunHloPassesThroughLayoutAssn(module, is_aot_compile,
                                                &target_machine_features));

  ABSL_RETURN_IF_ERROR(RunHloPassesAfterLayoutAssn(
      module, is_aot_compile, &target_machine_features, compile_options));

  if (has_uploader) {
    const std::optional<std::string> optimized_fingerprint =
        MaybeUploadOptimizedCpuSymbols(module, target_machine_options_proto);

    if (unoptimized_fingerprint.has_value() &&
        optimized_fingerprint.has_value()) {
      MaybeUploadCpuSymbolMapping(*unoptimized_fingerprint,
                                  *optimized_fingerprint);
    }
  }

  return absl::OkStatus();
}

namespace {

// Align buffers to XLA:CPU minimal alignment.
int64_t memory_alignment(LogicalBuffer::Color) { return MinAlign(); }

std::pair<LLVMCompiler::ModuleHook, LLVMCompiler::ModuleHook> GetIRModuleHooks(
    const HloModule& hlo_module,
    const LLVMCompiler::ModuleHook& user_pre_optimization_hook,
    const LLVMCompiler::ModuleHook& user_post_optimization_hook) {
  // Create the IR hooks. If applicable, each IR hook does the following:
  //
  //  * Calls the user supplied module hook.
  //  * Writes out the IR to a file in the output directory designated by
  //    --xla_dump_to
  const HloModule* hlo_module_ptr = &hlo_module;
  auto hook = [user_pre_optimization_hook, user_post_optimization_hook,
               hlo_module_ptr](bool optimized,
                               const llvm::Module& llvm_module) {
    const auto& user_hook =
        !optimized ? user_pre_optimization_hook : user_post_optimization_hook;
    if (user_hook) {
      user_hook(llvm_module);
    }

    // Include LLVM module identifier suffix in case `llvm_module` is just a
    // part of the original LLVM module constructed by the XLA.
    absl::string_view id = llvm_module.getModuleIdentifier();
    size_t pos = std::min(id.size(), 1 + kXlaModuleIdentifier.size());
    llvm_ir::DumpIrIfEnabled(*hlo_module_ptr, llvm_module, optimized,
                             /*filename_suffix=*/id.substr(pos));
  };
  return {[hook](const llvm::Module& llvm_module) {
            return hook(/*optimized=*/false, llvm_module);
          },
          [hook](const llvm::Module& llvm_module) {
            return hook(/*optimized=*/true, llvm_module);
          }};
}

absl::Status VerifyLlvmModule(const llvm::Module& llvm_module) {
  XLA_SCOPED_LOGGING_TIMER("CpuCompiler - Running LLVM verifier");

  std::string err;
  llvm::raw_string_ostream err_stream(err);

  // verifyModule() returns true if the module is broken.
  TF_RET_CHECK(!llvm::verifyModule(llvm_module, &err_stream))
      << "Invalid LLVM IR before optimizations:\n"
      << err_stream.str()
      << "\nThis probably indicates a bug in the HLO -> LLVM IR lowering. "
         "Rerun with --xla_dump_to to get the IR. ";
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::unique_ptr<HloModule>> CpuCompiler::RunHloPasses(
    std::unique_ptr<HloModule> module, se::StreamExecutor* stream_exec,
    const CompileOptions& options) {
  XLA_SCOPED_LOGGING_TIMER(
      absl::StrFormat("Running HLO passes on [%s] for CPU", module->name()));
  if (MultiModuleDriver::ShouldProcess(*module)) {
    VLOG(1) << "Triggering HLO module splitting for module: " << module->name();
    {
      HloComputationDeduplicator deduplicator(
          /*mark_fusion_duplications=*/false,
          /*deduplicate_large_computations=*/true);
      ABSL_RETURN_IF_ERROR(deduplicator.Run(module.get()).status());
    }
    MultiModuleDriver driver(
        [this, stream_exec](std::unique_ptr<HloModule> m,
                            const CompileOptions& opts) {
          return this->RunHloPasses(std::move(m), stream_exec, opts);
        },
        GetCpuCompilationThreadPool());
    return driver.Compile(std::move(module), {stream_exec}, options);
  }
  auto& config = module->config();

  std::unique_ptr<llvm::TargetMachine> jit_target_machine;

  {
    auto llvm_options = llvm_ir::ExtractXlaBackendExtraOptions(
        module->config().debug_options().xla_backend_extra_options());
    llvm_ir::LLVMCommandLineOptionsLock llvm_lock(llvm_options);

    // Use default target machine options if not specified in the target config.
    TargetMachineOptions target_machine_options(
        module->config().debug_options());
    if (options.cpu_target_config &&
        options.cpu_target_config->cpu_target_machine_options) {
      target_machine_options =
          options.cpu_target_config->cpu_target_machine_options.value();
    }

    ABSL_ASSIGN_OR_RETURN(
        jit_target_machine,
        IrCompiler::InferTargetMachine(
            llvm::TargetOptions(), IrCompiler::GetCodeGenOptLevel(config),
            target_machine_options,
            /*msan_enabled=*/IrCompiler::HostMsanEnabled()));
  }

  ABSL_RETURN_IF_ERROR(RunHloPasses(module.get(), options.is_aot_compile,
                               jit_target_machine.get(),
                               /*compile_options=*/options));
  return std::move(module);
}

namespace {

static void DumpModuleToFile(const llvm::Module& llvm_module,
                             const llvm::object::ObjectFile& obj_file,
                             const HloModule& hlo_module) {
  absl::string_view id = llvm_module.getModuleIdentifier();
  size_t pos = std::min(id.size(), 1 + kXlaModuleIdentifier.size());
  auto get_file_suffix = [&]() {
    std::vector<absl::string_view> parts = {"obj-file"};
    parts.reserve(3);
    absl::string_view middle_name = id.substr(pos);
    if (!middle_name.empty()) {
      parts.push_back(middle_name);
    }
    parts.push_back("o");
    return absl::StrJoin(parts, ".");
  };
  DumpToFileInDir(
      hlo_module, /*file_prefix=*/"", get_file_suffix(),
      absl::string_view(obj_file.getData().data(), obj_file.getData().size()));
}

// Post-compilation callback functor for use by SimpleOrcJIT.
//
// Dumps machine code if dumping is enabled for the module.
static std::function<void(const llvm::Module&, const llvm::object::ObjectFile&)>
CreateOrcJITPostCompilationHook(const HloModule* hlo_module,
                                std::vector<ObjFileProto>* obj_files) {
  return [=](const llvm::Module& llvm_module,
             const llvm::object::ObjectFile& obj_file) {
    if (obj_files) {
      ObjFileProto obj_file_proto;
      obj_file_proto.set_name(obj_file.getFileName().str());
      obj_file_proto.set_contents(obj_file.getData().str());
      obj_files->push_back(obj_file_proto);
    }

    if (DumpingEnabledForHloModule(*hlo_module)) {
      DumpModuleToFile(llvm_module, obj_file, *hlo_module);
    }
  };
}

}  // namespace

inline void VlogMaxIsa(absl::string_view max_cpu_isa) {
  if (VLOG_IS_ON(1) && !max_cpu_isa.empty()) {
    if (tsl::port::IsX86CPU()) {
      VLOG(1) << "`xla_cpu_max_isa` is set. Will not use features newer than: "
              << max_cpu_isa;
    } else {
      VLOG(1) << "`xla_cpu_max_isa` is set to `" << max_cpu_isa
              << "`. This flag is not supported on non-x86 CPUs yet.";
    }
  }
}

namespace {

// We have to clone the LLVM module into a local
// context to be able to link it with the other modules. This enables us to
// have one object file for all the kernels.
absl::StatusOr<std::unique_ptr<llvm::Module>> CopyLlvmModuleToLocalContext(
    llvm::LLVMContext& llvm_context, const llvm::Module& module) {
  return llvm_ir::CloneModuleToContext(
      module, llvm_context,
      absl::StrFormat("%s_cloned_to_local_context", kXlaModuleIdentifier));
};

class LlvmMultipleModuleCompiler {
 public:
  virtual ~LlvmMultipleModuleCompiler() = default;
  virtual absl::Status AddModule(llvm::orc::ThreadSafeModule tsm,
                                 size_t dylib_index) = 0;
  virtual absl::StatusOr<std::unique_ptr<FunctionLibrary>> Compile(
      absl::Span<const FunctionLibrary::Symbol> compiled_symbols) && = 0;
};

class JitLlvmMultipleModuleCompiler : public LlvmMultipleModuleCompiler {
 public:
  explicit JitLlvmMultipleModuleCompiler(JitCompiler jit_compiler)
      : jit_compiler_(std::move(jit_compiler)) {}

  absl::Status AddModule(llvm::orc::ThreadSafeModule tsm,
                         size_t dylib_index) override {
    return jit_compiler_.AddModule(std::move(tsm), dylib_index);
  }

  absl::StatusOr<std::unique_ptr<FunctionLibrary>> Compile(
      absl::Span<const FunctionLibrary::Symbol> compiled_symbols) &&
      override {
    return std::move(jit_compiler_).Compile(compiled_symbols);
  }

 private:
  JitCompiler jit_compiler_;
};

class AotLlvmMultipleModuleCompiler : public LlvmMultipleModuleCompiler {
 public:
  AotLlvmMultipleModuleCompiler(const llvm::TargetMachine& target_machine,
                                llvm::PICLevel::Level pic_level,
                                llvm::PIELevel::Level pie_level,
                                std::unique_ptr<IrCompiler> ir_compiler)
      : llvm_context_(std::make_unique<llvm::LLVMContext>()),
        llvm_module_(std::make_unique<llvm::Module>(kXlaModuleIdentifier,
                                                    *llvm_context_)),
        linker_(std::make_unique<llvm::Linker>(*llvm_module_)),
        ir_compiler_(std::move(ir_compiler)) {
    llvm_module_->setTargetTriple(target_machine.getTargetTriple());
    llvm_module_->setDataLayout(target_machine.createDataLayout());
    if (pic_level != llvm::PICLevel::NotPIC) {
      llvm_module_->setPICLevel(pic_level);
    }
    if (pie_level != llvm::PIELevel::Default) {
      llvm_module_->setPIELevel(pie_level);
    }
  }

  absl::Status AddModule(llvm::orc::ThreadSafeModule tsm,
                         size_t dylib_index) override {
    ABSL_ASSIGN_OR_RETURN(
        auto cloned_module,
        CopyLlvmModuleToLocalContext(*llvm_context_, *tsm.getModuleUnlocked()));

    // Match data layouts to avoid warning messages.
    cloned_module->setTargetTriple(llvm_module_->getTargetTriple());
    cloned_module->setDataLayout(llvm_module_->getDataLayout());
    if (linker_->linkInModule(std::move(cloned_module))) {
      return Internal("Failed to link LLVM module for AOT compilation");
    }
    return absl::OkStatus();
  }

  absl::StatusOr<std::unique_ptr<FunctionLibrary>> Compile(
      absl::Span<const FunctionLibrary::Symbol> compiled_symbols) &&
      override {
    if (llvm_module_->getNamedMetadata(
            std::string(kMemoryRegionNameMetadataName)) == nullptr) {
      SetModuleMemoryRegionName(*llvm_module_, "aot_module");
    }
    cantFail((*ir_compiler_)(*llvm_module_));
    return nullptr;
  }

 private:
  std::unique_ptr<llvm::LLVMContext> llvm_context_;
  std::unique_ptr<llvm::Module> llvm_module_;
  std::unique_ptr<llvm::Linker> linker_;
  std::unique_ptr<IrCompiler> ir_compiler_;
};

}  // namespace

absl::StatusOr<std::unique_ptr<CpuExecutable>>
CpuCompiler::CompileCpuExecutable(std::unique_ptr<HloModule> module,
                                  bool is_aot_compilation,
                                  std::unique_ptr<IrCompiler> ir_compiler,
                                  const llvm::PICLevel::Level& pic_level,
                                  const llvm::PIELevel::Level& pie_level) {
  TraceMe trace([&] {
    return TraceMeEncode("CpuCompiler::CompileCpuExecutable",
                         {{"name", module->name()}});
  });

  ModuleHook pre_optimization_ir_hook;
  ModuleHook post_optimization_ir_hook;
  std::tie(pre_optimization_ir_hook, post_optimization_ir_hook) =
      GetIRModuleHooks(
          *module,
          [this](const llvm::Module& module) {
            CallUserPreOptimizationHook(module);
          },
          [this](const llvm::Module& module) {
            CallUserPostOptimizationHook(module);
          });

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<llvm::TargetMachine> target_machine,
                   ir_compiler->build_target_machine());

  const DebugOptions& debug_options = module->config().debug_options();

  // We collect compiled object files (machine code) so we can export
  // CpuExecutable to an AOT compilation result.
  std::vector<ObjFileProto> obj_files;

  // Distribute compiled kernel modules across separate DyLibs to enable
  // parallel compilation at run time.
  int32_t split_count = debug_options.xla_cpu_parallel_codegen_split_count();
  if (split_count <= 0) {
    return Internal("xla_cpu_parallel_codegen_split_count (%d) must be > 0",
                    split_count);
  }
  size_t parallel_codegen_split_count = static_cast<size_t>(split_count);
  VlogMaxIsa(debug_options.xla_cpu_max_isa());

  // Compiler hooks to intercept compiled LLVM IR modules.
  IrCompiler::CompilationHooks ir_compiler_hooks{
      pre_optimization_ir_hook,
      post_optimization_ir_hook,
      CreateOrcJITPostCompilationHook(module.get(), &obj_files),
  };

  ir_compiler->register_compilation_hooks(std::move(ir_compiler_hooks));

  // Definition generator to link with XLA:CPU host runtime symbols.
  ExecutionEngine::DefinitionGenerator definition_generator =
      [](const llvm::DataLayout& data_layout) {
        return std::make_unique<BuiltinDefinitionGenerator>(data_layout);
      };

  std::unique_ptr<LlvmMultipleModuleCompiler> llvm_module_compiler;

  std::optional<CompilationResultProto::SanitizerOptions> sanitizer_options;
  if (ir_compiler->options().msan_enabled) {
    sanitizer_options.emplace();
    sanitizer_options->set_msan_enabled(true);
    sanitizer_options->set_msan_track_origins(
        ir_compiler->options().msan_track_origins);
  }

  // We don't want to JIT in AOT compilation mode.
  if (!is_aot_compilation) {
    // Options for orchestrating the JIT compilation process.
    JitCompiler::Options jit_compiler_options{
        /*num_dylibs=*/parallel_codegen_split_count,
        /*definition_generator=*/std::move(definition_generator),
    };
    ABSL_ASSIGN_OR_RETURN(auto jit_compiler,
                     JitCompiler::Create(std::move(jit_compiler_options),
                                         std::move(ir_compiler),
                                         GetCompilationTaskRunner()));
    llvm_module_compiler = std::make_unique<JitLlvmMultipleModuleCompiler>(
        std::move(jit_compiler));
  } else {
    llvm_module_compiler = std::make_unique<AotLlvmMultipleModuleCompiler>(
        *target_machine, pic_level, pie_level, std::move(ir_compiler));
  }

  TargetMachineFeatures target_machine_features(target_machine.get());

  // ThunkEmitter needs elemental ops in fusions. Always run the idempotent
  // wrapper: run_hlo_passes=false or --xla_disable_hlo_passes may skip it.
  FusionWrapper fusion_wrapper(&target_machine_features);
  ABSL_RETURN_IF_ERROR(fusion_wrapper.Run(module.get()).status());

  // Cache these flags here since we'll want to access them after the module's
  // ownership is std::moved.
  const bool embed_ir_in_executable =
      debug_options.xla_embed_ir_in_executable();

  ABSL_ASSIGN_OR_RETURN(HloSchedule schedule, CreateHloSchedule(*module));
  ABSL_RETURN_IF_ERROR(module->set_schedule(schedule));

  {
    HloPassPipeline post_scheduler_pipeline("HLO passes after scheduling");
    post_scheduler_pipeline.AddPass<ApplyXlaTransforms>(
        HloXlaTransform::PipelineStage::kPostScheduler);
    post_scheduler_pipeline.AddPass<OptimizationBarrierExpander>();
    post_scheduler_pipeline.AddPass<TupleSimplifier>();
    ABSL_RETURN_IF_ERROR(post_scheduler_pipeline.Run(module.get()).status());
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<BufferAssignment> assignment,
                   CreateBufferAssignment(*module));
  DumpHloModuleIfEnabled(*module, *assignment,
                         absl::StrCat("cpu_", kAfterOptimizationsDumpName));

  // Dump computation proto state and buffer assignment for
  // GetCompiledMemoryStats results.
  auto with_hlo_proto = [&](std::unique_ptr<CpuExecutable> cpu_executable) {
    if (embed_ir_in_executable) {
      auto hlo_proto = std::make_unique<HloProto>();
      *hlo_proto->mutable_hlo_module() = cpu_executable->module().ToProto();
      *hlo_proto->mutable_buffer_assignment() =
          cpu_executable->buffer_assignment().ToProto();
      StripPayloadFromLiteralProto(*hlo_proto);
      cpu_executable->set_buffer_assignment_proto(
          hlo_proto->buffer_assignment());
      cpu_executable->set_hlo_proto(std::move(hlo_proto));
    }
    return cpu_executable;
  };

  // Thunk emitter is responsible for building a Thunk sequence that will
  // resolve kernels in the compiled LLVM modules and execute them together
  // with Thunks implemented as library calls (e.g. oneDNN or Eigen).
  ThunkEmitter thunk_emitter(
      *GetCompilationThreadPool(), *assignment, target_machine_features,
      *module,
      ThunkEmitter::Options{/*is_aot_compilation=*/is_aot_compilation});
  ABSL_ASSIGN_OR_RETURN(ThunkSequence thunks,
                   thunk_emitter.EmitEntryComputation(*module));

  ABSL_ASSIGN_OR_RETURN(std::vector<ThunkEmitter::EmittedKernel> kernels,
                   thunk_emitter.ConsumeKernels());
  std::vector<ThunkEmitter::EmittedKernel> comparators =
      thunk_emitter.ConsumeComparators();

  std::string ir_module_string;
  if (embed_ir_in_executable) {
    auto thunk_kernel_fmt = [](std::string* out,
                               const ThunkEmitter::EmittedKernel& kernel) {
      absl::StrAppend(out,
                      llvm_ir::DumpToString(kernel.module.getModuleUnlocked()));
    };
    ir_module_string = absl::StrJoin(kernels, "\n", thunk_kernel_fmt);
    if (!comparators.empty()) {
      if (!ir_module_string.empty()) {
        absl::StrAppend(&ir_module_string, "\n");
      }
      absl::StrAppend(&ir_module_string,
                      absl::StrJoin(comparators, "\n", thunk_kernel_fmt));
    }
  }

  for (const auto& [name, module] :
       llvm::concat<const ThunkEmitter::EmittedKernel>(kernels, comparators)) {
    ABSL_RETURN_IF_ERROR(VerifyLlvmModule(*module.getModuleUnlocked()));
  }

  size_t num_compiled_functions = kernels.size() + comparators.size();
  size_t num_default_parts =
      is_aot_compilation
          ? 1
          : std::min(num_compiled_functions, parallel_codegen_split_count);

  // Collect compiled symbols from all LLVM modules.
  std::vector<FunctionLibrary::Symbol> compiled_symbols;

  absl::flat_hash_map<FunctionLibrary::TypeId, SymbolProto::FunctionTypeId>
      symbol_type_id_to_function_type_id;

  VLOG(3) << "Adding " << kernels.size() << " kernels to the JIT compiler";
  size_t kernel_dylib_index = 0;
  auto add_compiled_module =
      [&](llvm::orc::ThreadSafeModule module) -> absl::Status {
    if (pic_level != llvm::PICLevel::NotPIC ||
        pie_level != llvm::PIELevel::Default) {
      module.withModuleDo([&](llvm::Module& llvm_module) {
        // `setPICLevel`/`setPIELevel` append via `addModuleFlag` rather than
        // replacing, so skip if already set to avoid duplicate flag verifier
        // errors.
        if (pic_level != llvm::PICLevel::NotPIC &&
            llvm_module.getModuleFlag("PIC Level") == nullptr) {
          llvm_module.setPICLevel(pic_level);
        }
        if (pie_level != llvm::PIELevel::Default &&
            llvm_module.getModuleFlag("PIE Level") == nullptr) {
          llvm_module.setPIELevel(pie_level);
        }
      });
    }
    size_t dylib_index = is_aot_compilation ? 0 : kernel_dylib_index;
    ABSL_RETURN_IF_ERROR(
        llvm_module_compiler->AddModule(std::move(module), dylib_index));
    if (!is_aot_compilation) {
      // Simply roundrobin the default kernel dylibs.
      kernel_dylib_index = (kernel_dylib_index + 1) % num_default_parts;
    }
    return absl::OkStatus();
  };
  for (auto& [name, module] : kernels) {
    compiled_symbols.push_back(
        FunctionLibrary::Sym<FunctionLibrary::Kernel>(name));
    symbol_type_id_to_function_type_id.emplace(compiled_symbols.back().type_id,
                                               SymbolProto::KERNEL);
    ABSL_RETURN_IF_ERROR(add_compiled_module(std::move(module)));
  }
  for (auto& [name, module] : comparators) {
    compiled_symbols.push_back(
        FunctionLibrary::Sym<FunctionLibrary::Comparator>(name));
    symbol_type_id_to_function_type_id.emplace(compiled_symbols.back().type_id,
                                               SymbolProto::COMPARATOR);
    ABSL_RETURN_IF_ERROR(add_compiled_module(std::move(module)));
  }

  VLOG(3) << "Collected " << compiled_symbols.size() << " compiled symbols";

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<FunctionLibrary> function_library, std::invoke([&] {
        TraceMe trace_codegen([&] {
          return TraceMeEncode(
              "Codegen", {{"num_default_parts", num_default_parts},
                          {"num_compiled_functions", num_compiled_functions}});
        });
        return std::move(*llvm_module_compiler).Compile(compiled_symbols);
      }));

  if (function_library != nullptr) {
    function_library->set_is_msan_instrumented(
        sanitizer_options.has_value() && sanitizer_options->msan_enabled());
  }

  // Create constant allocations from the buffer assignment.
  ABSL_ASSIGN_OR_RETURN(std::vector<ConstantAllocation> constants,
                   CreateConstantAllocations(*assignment));

  // We don't use the target machine options from the
  // CompileOptions::target_config field as we consider TargetMachine to be the
  // source of truth at this point. This is because the AOT path might set its
  // own target machine options.
  TargetMachineOptions target_machine_options(
      target_machine->getTargetTriple().normalize(),
      target_machine->getTargetCPU(), target_machine->getTargetFeatureString());

  std::string data_layout =
      target_machine->createDataLayout().getStringRepresentation();

  ABSL_ASSIGN_OR_RETURN(
      auto cpu_executable,
      CpuExecutable::Create(
          std::move(function_library), std::move(assignment), std::move(module),
          std::move(thunks), std::move(constants),
          std::move(target_machine_options), std::move(data_layout)));

  // Save object files to be able to export them to AOT compilation
  // result.
  cpu_executable->set_obj_files(std::move(obj_files));

  // Save compiled symbols to be able to export them to AOT compilation
  // result.
  cpu_executable->set_compiled_symbols(std::move(compiled_symbols));

  // Save mapping between symbol type id and function type id to be able to
  // export them to AOT compilation result.
  cpu_executable->set_symbol_type_id_to_function_type_id(
      symbol_type_id_to_function_type_id);

  if (sanitizer_options.has_value()) {
    cpu_executable->set_sanitizer_options(std::move(*sanitizer_options));
  }

  if (embed_ir_in_executable) {
    cpu_executable->set_ir_module_string(ir_module_string);
  }

  return with_hlo_proto(std::move(cpu_executable));
}

absl::StatusOr<std::unique_ptr<Executable>> CpuCompiler::RunBackend(
    std::unique_ptr<HloModule> module,
    [[maybe_unused]] se::StreamExecutor* stream_exec,
    const CompileOptions& options) {
  TraceMe trace([&] {
    return TraceMeEncode("CpuCompiler::RunBackend", {{"name", module->name()}});
  });

  VLOG(1) << "Compiling: " << module->name();
  RecordCpuCompilerStacktrace();
  XLA_SCOPED_LOGGING_TIMER(
      absl::StrFormat("Compiling [%s] for CPU using JIT", module->name()));
  std::string slow_compilation_msg =
      absl::StrCat("Compiling module ", module->name(), " for CPU");
  auto slow_compile_alarm = SlowCompilationAlarm(slow_compilation_msg);
  auto llvm_options = llvm_ir::ExtractXlaBackendExtraOptions(
      module->config().debug_options().xla_backend_extra_options());
  llvm_ir::LLVMCommandLineOptionsLock llvm_lock(llvm_options);

  TargetMachineOptions target_machine_options(module->config().debug_options());
  if (options.cpu_target_config &&
      options.cpu_target_config->cpu_target_machine_options) {
    target_machine_options =
        options.cpu_target_config->cpu_target_machine_options.value();
  }

  const bool fast_compile =
      module->config().debug_options().xla_cpu_opt_preset() ==
      xla::DebugOptions::CPU_OPT_PRESET_FAST_COMPILE;

  llvm::CodeGenOptLevel opt_level =
      IrCompiler::GetCodeGenOptLevel(module->config());
  if (fast_compile &&
      !module->config().debug_options().has_xla_backend_optimization_level()) {
    opt_level = llvm::CodeGenOptLevel::Less;
  }

  // Options for compiling LLVM IR to machine code.
  IrCompiler::Options ir_compiler_options{
      /*optimization_level=*/opt_level,
      /*optimize_for_size=*/
      options::OptimizeForSizeRequested(module->config()),
      /*target_machine_options=*/
      target_machine_options,
      /*fast_math_flags=*/llvm_ir::GetCpuFastMathFlags(module->config()),
      /*disable_slp_vectorizer=*/
      options::SlpVectorizerDisabled(module->config()),
      /*disable_loop_unrolling=*/
      options::DisableLoopUnrolling(module->config()),
      /*disable_platform_dependent_math=*/
      options::DisablePlatformDependentMath(module->config()) || fast_compile,
      /*msan_enabled=*/IrCompiler::HostMsanEnabled(),
      /*msan_track_origins=*/IrCompiler::HostMsanTrackOrigins(),
  };
  const bool emit_shared_object =
      module->config().debug_options().xla_cpu_aot_emit_shared_object();
  if (emit_shared_object) {
    // Shared objects need position-independent code (no text relocations) and
    // the small code model (PC-relative addressing within 2 GiB).
    ir_compiler_options.reloc_model = llvm::Reloc::PIC_;
    ir_compiler_options.code_model = llvm::CodeModel::Small;
  }

  auto ir_compiler = IrCompiler::Create(llvm::TargetOptions(),
                                        std::move(ir_compiler_options), {});

  llvm::PICLevel::Level pic_level =
      emit_shared_object ? llvm::PICLevel::SmallPIC : llvm::PICLevel::NotPIC;
  // Since we are JIT compiling, we don't need a triple or target machine
  // features as those will be inferred.s
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CpuExecutable> cpu_executable,
      CompileCpuExecutable(std::move(module),
                           /*is_aot_compilation=*/options.is_aot_compile,
                           std::move(ir_compiler), pic_level));

  VLOG(1) << "Compilation finished";
  cpu_executable->Finalize();

  return std::unique_ptr<Executable>(std::move(cpu_executable));
}

absl::StatusOr<std::vector<std::unique_ptr<CompiledModule>>>
CpuCompiler::CompileAheadOfTime(std::unique_ptr<HloModule> hlo_module,
                                const AotCompilationOptions& aot_options) {
  auto llvm_options = llvm_ir::ExtractXlaBackendExtraOptions(
      hlo_module->config().debug_options().xla_backend_extra_options());
  VlogMaxIsa(hlo_module->config().debug_options().xla_cpu_max_isa());
  llvm_ir::LLVMCommandLineOptionsLock llvm_lock(llvm_options);

  if (aot_options.PlatformId() != se::host::kHostPlatformId) {
    return InvalidArgument("Incompatible AOT compilation platform");
  }
  const CpuAotCompilationOptions& options =
      static_cast<const CpuAotCompilationOptions&>(aot_options);
  if (options.sanitize_memory_track_origins() < 0 ||
      options.sanitize_memory_track_origins() > 2) {
    return InvalidArgument(
        "sanitize_memory_track_origins must be 0, 1 or 2; got %d",
        options.sanitize_memory_track_origins());
  }
  // Like the JIT path, let callers cross-compile without initializing the LLVM
  // targets themselves.
  IrCompiler::InitializeTargets();
  llvm::Triple triple(llvm::Triple::normalize(options.triple()));
  std::string error;
  const llvm::Target* target =
      llvm::TargetRegistry::lookupTarget(triple, error);
  if (target == nullptr) {
    return Internal("TargetRegistry::lookupTarget failed: %s", error);
  }

  llvm::Reloc::Model reloc_model = llvm::Reloc::Static;
  llvm::PICLevel::Level pic_level = llvm::PICLevel::NotPIC;
  llvm::PIELevel::Level pie_level = llvm::PIELevel::Default;
  switch (options.relocation_model()) {
    case CpuAotCompilationOptions::RelocationModel::Static:
      reloc_model = llvm::Reloc::Static;
      pic_level = llvm::PICLevel::NotPIC;
      pie_level = llvm::PIELevel::Default;
      break;
    case CpuAotCompilationOptions::RelocationModel::SmallPic:
      reloc_model = llvm::Reloc::PIC_;
      pic_level = llvm::PICLevel::SmallPIC;
      pie_level = llvm::PIELevel::Default;
      break;
    case CpuAotCompilationOptions::RelocationModel::BigPic:
      reloc_model = llvm::Reloc::PIC_;
      pic_level = llvm::PICLevel::BigPIC;
      pie_level = llvm::PIELevel::Default;
      break;
    case CpuAotCompilationOptions::RelocationModel::SmallPie:
      reloc_model = llvm::Reloc::PIC_;
      pic_level = llvm::PICLevel::SmallPIC;
      pie_level = llvm::PIELevel::Small;
      break;
    case CpuAotCompilationOptions::RelocationModel::BigPie:
      reloc_model = llvm::Reloc::PIC_;
      pic_level = llvm::PICLevel::BigPIC;
      pie_level = llvm::PIELevel::Large;
      break;
  }
  llvm::CodeGenOptLevel opt_level =
      IrCompiler::GetCodeGenOptLevel(hlo_module->config());
  llvm::TargetOptions target_options;
  std::string features = options.features();
  if (options.sanitize_memory()) {
    IrCompiler::AdjustTargetOptionsForMsan(target_options);
    std::vector<std::string> overrides = IrCompiler::MsanTargetFeatureOverrides(
        triple, options.cpu_name(), features);
    if (!overrides.empty()) {
      absl::StrAppend(&features, features.empty() ? "" : ",",
                      absl::StrJoin(overrides, ","));
    }
  }
  auto target_machine_builder = [&]() {
    return absl::WrapUnique(target->createTargetMachine(
        triple, options.cpu_name(), features, target_options, reloc_model,
        std::nullopt, opt_level));
  };

  std::unique_ptr<llvm::TargetMachine> target_machine =
      target_machine_builder();

  std::vector<std::unique_ptr<CompiledModule>> results;
  VLOG(1) << "Compiling ahead-of-time: " << hlo_module->name();
  if (hlo_module->has_schedule()) {
    return results;
  }

  ABSL_RETURN_IF_ERROR(RunHloPasses(hlo_module.get(), /*is_aot_compile=*/true,
                               target_machine.get(),
                               /*dummy*/ CompileOptions{}));

  ABSL_ASSIGN_OR_RETURN(
      results.emplace_back(),
      CompileAheadOfTimeThunks(std::move(hlo_module), target_machine_builder,
                               options, triple, pic_level, pie_level));

  VLOG(1) << "Compilation finished";
  return std::move(results);
}

absl::StatusOr<std::unique_ptr<CompiledModule>>
CpuCompiler::CompileAheadOfTimeThunks(
    std::unique_ptr<HloModule> module,
    IrCompiler::TargetMachineBuilder target_machine_builder,
    const CpuAotCompilationOptions& aot_options, const llvm::Triple& triple,
    const llvm::PICLevel::Level& pic_level,
    const llvm::PIELevel::Level& pie_level) {
  TraceMe trace([&] {
    return TraceMeEncode("CpuCompiler::CompileAheadOfTimeThunks",
                         {{"name", module->name()}});
  });

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<llvm::TargetMachine> target_machine,
                   target_machine_builder());

  TargetMachineOptions target_machine_options(
      triple.normalize(), target_machine->getTargetCPU(),
      target_machine->getTargetFeatureString());

  const bool fast_compile =
      module->config().debug_options().xla_cpu_opt_preset() ==
      xla::DebugOptions::CPU_OPT_PRESET_FAST_COMPILE;

  llvm::CodeGenOptLevel opt_level = target_machine->getOptLevel();
  if (fast_compile &&
      !module->config().debug_options().has_xla_backend_optimization_level()) {
    opt_level = llvm::CodeGenOptLevel::Less;
  }

  IrCompiler::Options ir_compiler_options = {
      /*optimization_level=*/opt_level,
      /*optimize_for_size=*/
      options::OptimizeForSizeRequested(module->config()),
      /*target_machine_options=*/target_machine_options,
      /*fast_math_flags=*/llvm_ir::GetCpuFastMathFlags(module->config()),
      /*disable_slp_vectorizer=*/
      options::SlpVectorizerDisabled(module->config()),
      /*disable_loop_unrolling=*/
      options::DisableLoopUnrolling(module->config()),
      /*disable_platform_dependent_math=*/
      options::DisablePlatformDependentMath(module->config()) || fast_compile,
      /*msan_enabled=*/aot_options.sanitize_memory(),
      /*msan_track_origins=*/aot_options.sanitize_memory_track_origins(),
      /*dfsan_enabled=*/aot_options.sanitize_dataflow(),
      /*dfsan_abilists_enabled=*/aot_options.sanitize_abilists_dataflow()};

  auto ir_compiler = std::make_unique<IrCompiler>(
      std::move(target_machine_builder), ir_compiler_options,
      IrCompiler::CompilationHooks{});

  ABSL_ASSIGN_OR_RETURN(
      auto cpu_executable,
      CompileCpuExecutable(std::move(module), /*is_aot_compilation=*/true,
                           std::move(ir_compiler), pic_level, pie_level));

  const ThunkSequence& thunk_sequence =
      cpu_executable->thunks().thunk_sequence();

  if (cpu_executable->obj_files().size() > 1) {
    return Internal(
        "Expected at most one object file for AOT compilation, but got %d",
        cpu_executable->obj_files().size());
  }

  std::vector<ObjFileProto> obj_files;

  for (const auto& obj_file : cpu_executable->obj_files()) {
    obj_files.push_back(obj_file);
  }

  return CpuAotCompilationResult::Create(
      &cpu_executable->module(), &cpu_executable->buffer_assignment(),
      cpu_executable->module_name(), std::move(obj_files),
      cpu_executable->get_compiled_symbols_proto(), thunk_sequence,
      std::move(*cpu_executable).consume_function_library(),
      cpu_executable->target_machine_options().ToProto(),
      target_machine->createDataLayout().getStringRepresentation(),
      cpu_executable->sanitizer_options());
}

se::Platform::Id CpuCompiler::PlatformId() const {
  return se::host::kHostPlatformId;
}

HloCostAnalysis::ShapeSizeFunction CpuCompiler::ShapeSizeBytesFunction() const {
  return CpuExecutable::ShapeSizeBytes;
}

absl::StatusOr<std::unique_ptr<CompiledModule>> CpuCompiler::Export(
    Executable* executable) {
  auto* cpu_executable = absl::down_cast<CpuExecutable*>(executable);
  if (!cpu_executable) {
    return Internal("Could not downcast Executable to CpuExecutable");
  }

  // Export object files for all dylibs.
  std::vector<ObjFileProto> obj_files;
  for (const auto& obj_file : cpu_executable->obj_files()) {
    obj_files.push_back(obj_file);
  }

  if (!cpu_executable->has_thunks()) {
    return xla::Internal("CpuExecutable should have thunks.");
  }
  const ThunkSequence* thunk_sequence =
      &cpu_executable->thunks().thunk_sequence();

  std::vector<SymbolProto> compiled_symbols_proto =
      cpu_executable->get_compiled_symbols_proto();

  ABSL_ASSIGN_OR_RETURN(auto compiled_symbols,
                   GetCompiledSymbolsFromProto(compiled_symbols_proto));

  ABSL_ASSIGN_OR_RETURN(auto function_library,
                   LoadObjectFilesWithOrc(compiled_symbols, obj_files,
                                          cpu_executable->data_layout()));

  return CpuAotCompilationResult::Create(
      &cpu_executable->module(), &cpu_executable->buffer_assignment(),
      cpu_executable->module_name(), std::move(obj_files),
      std::move(compiled_symbols_proto), *thunk_sequence,
      std::move(function_library),
      cpu_executable->target_machine_options().ToProto(),
      cpu_executable->data_layout(), cpu_executable->sanitizer_options());
}

absl::StatusOr<std::unique_ptr<CompiledModule>>
CpuCompiler::LoadAotCompilationResult(
    const std::string& serialized_aot_result) {
  return CpuAotLoader::LoadAotCompilationResult(serialized_aot_result,
                                                LoadFunctionLibraryWithOrc);
}

absl::StatusOr<HloSchedule> CpuCompiler::CreateHloSchedule(
    HloModule& hlo_module) const {
  CpuAliasInfo alias_info;
  auto scheduler =
      hlo_module.config().debug_options().xla_cpu_scheduler_type() ==
              DebugOptions::CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED
          ? std::make_unique<DFSMemoryScheduler>(&alias_info,
                                                 BufferSizeBytesFunction())
          : std::unique_ptr<ModuleSchedulerAlgorithm>(
                std::make_unique<BFScheduler>(&alias_info,
                                              BufferSizeBytesFunction()));
  // Select an order for emitting the HLO instructions for each
  // computation. Using this sequence enables tighter buffer liveness analysis
  // and reduced memory usage (as compared to using `DependencyHloOrdering`).
  return ScheduleModule(&hlo_module, *scheduler);
}

absl::StatusOr<std::unique_ptr<BufferAssignment>>
CpuCompiler::CreateBufferAssignment(const HloModule& module) const {
  // Run buffer allocation on the HLO graph.
  CpuAliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  return BufferAssigner::Run(
      &module, std::make_unique<SequentialHloOrdering>(module.schedule()),
      BufferSizeBytesFunction(), &alias_info, memory_alignment,
      std::move(opts));
}

}  // namespace cpu
}  // namespace xla
