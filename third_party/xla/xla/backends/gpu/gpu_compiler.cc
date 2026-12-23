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

#include "xla/backends/gpu/gpu_compiler.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/call_once.h"
#include "absl/base/casts.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/optional_ref.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "google/protobuf/text_format.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/bytes/string_writer.h"
#include "xla/backends/cpu/nanort/nanort_client.h"
#include "xla/backends/cpu/nanort/nanort_executable.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/codegen/cubin_custom_kernel_compiler.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.pb.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/pdl_utils.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/codegen/triton/triton_build_config.h"
#include "xla/backends/gpu/core/autotuner/autotuner_cache.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/core/metrics.h"
#include "xla/backends/gpu/executable/dense_data_intermediate.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/backends/gpu/export_hlo.h"
#include "xla/backends/gpu/gpu_aot_compilation_options.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/gpu_memory_space_assignment.h"
#include "xla/backends/gpu/hlo/analysis/reduction_utils.h"
#include "xla/backends/gpu/hlo/gpu_pipeline.h"
#include "xla/backends/gpu/hlo/transforms/add_tracking_suffix_to_instruction_names.h"
#include "xla/backends/gpu/hlo/transforms/algebraic_simplifier.h"
#include "xla/backends/gpu/hlo/transforms/algorithm_checker.h"
#include "xla/backends/gpu/hlo/transforms/alias_passthrough_params.h"
#include "xla/backends/gpu/hlo/transforms/async_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/block_scaling_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/collective_ptable_stats_collection.h"
#include "xla/backends/gpu/hlo/transforms/collectives/all_gather_combiner.h"
#include "xla/backends/gpu/hlo/transforms/collectives/all_gather_dynamic_slice_simplifier.h"
#include "xla/backends/gpu/hlo/transforms/collectives/all_gather_major_dimension_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/collectives/all_gather_optimizer.h"
#include "xla/backends/gpu/hlo/transforms/collectives/all_reduce_blueconnect.h"
#include "xla/backends/gpu/hlo/transforms/collectives/all_reduce_combiner.h"
#include "xla/backends/gpu/hlo/transforms/collectives/all_reduce_decomposer.h"
#include "xla/backends/gpu/hlo/transforms/collectives/all_reduce_splitter.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_backend_assigner.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_combiner_annotator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_domain_assigner.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_fusion.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_kernel_strategy_annotator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_permute_cycle_decomposer.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_pipelining_analyzer.h"
#include "xla/backends/gpu/hlo/transforms/collectives/convert_async_collectives_to_sync.h"
#include "xla/backends/gpu/hlo/transforms/collectives/dot_reduce_scatter_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/collectives/gpu_collective_combiner_utils.h"
#include "xla/backends/gpu/hlo/transforms/collectives/legalize_collective_domain.h"
#include "xla/backends/gpu/hlo/transforms/collectives/reduce_scatter_combiner.h"
#include "xla/backends/gpu/hlo/transforms/config_assigner_pass.h"
#include "xla/backends/gpu/hlo/transforms/constant_fill_copy_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/convert_triton_gemm_config.h"
#include "xla/backends/gpu/hlo/transforms/copy_fusion.h"
#include "xla/backends/gpu/hlo/transforms/cublas_pad_for_gemms.h"
#include "xla/backends/gpu/hlo/transforms/dot_algorithm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/dot_bf16_demotion.h"
#include "xla/backends/gpu/hlo/transforms/dot_operand_converter.h"
#include "xla/backends/gpu/hlo/transforms/dot_strength_reduction.h"
#include "xla/backends/gpu/hlo/transforms/double_buffer_loop_unrolling.h"
#include "xla/backends/gpu/hlo/transforms/dus_accumulator_zero_init_elimination.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_annotator.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_copy.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_copy_fusion_async_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_fusion_rewriter_v2.h"
#include "xla/backends/gpu/hlo/transforms/estimate_cub_scan_scratch_size.h"
#include "xla/backends/gpu/hlo/transforms/estimate_cub_sort_scratch_size.h"
#include "xla/backends/gpu/hlo/transforms/explicit_collectives_group_async_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/explicit_stream_annotation_async_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_pipeline.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/fusion/gemm_fusion.h"
#include "xla/backends/gpu/hlo/transforms/fusion/gemm_fusion_swap_operands.h"
#include "xla/backends/gpu/hlo/transforms/fusion/horizontal_fusion.h"
#include "xla/backends/gpu/hlo/transforms/gemm_broadcast_folding_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/gemm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/gpu_copy_async_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/gpu_cost_model_stats_collection.h"
#include "xla/backends/gpu/hlo/transforms/gpu_transpose_folding.h"
#include "xla/backends/gpu/hlo/transforms/group_collectives_by_key.h"
#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_hlo_schedule.h"
#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_latency_hiding_scheduler.h"
#include "xla/backends/gpu/hlo/transforms/layout_assignment.h"
#include "xla/backends/gpu/hlo/transforms/layout_normalization.h"
#include "xla/backends/gpu/hlo/transforms/matmul_ptable_stats_collection.h"
#include "xla/backends/gpu/hlo/transforms/move_copy_to_users.h"
#include "xla/backends/gpu/hlo/transforms/pdl_launch_annotation.h"
#include "xla/backends/gpu/hlo/transforms/ragged_all_to_all_canonicalizer.h"
#include "xla/backends/gpu/hlo/transforms/ragged_all_to_all_decomposer.h"
#include "xla/backends/gpu/hlo/transforms/ragged_all_to_all_multi_host_decomposer.h"
#include "xla/backends/gpu/hlo/transforms/reduce_scatter_creator.h"
#include "xla/backends/gpu/hlo/transforms/reduction_degenerate_dim_remover.h"
#include "xla/backends/gpu/hlo/transforms/reduction_dimension_grouper.h"
#include "xla/backends/gpu/hlo/transforms/reduction_layout_normalizer.h"
#include "xla/backends/gpu/hlo/transforms/reduction_splitter.h"
#include "xla/backends/gpu/hlo/transforms/rename_fusions.h"
#include "xla/backends/gpu/hlo/transforms/sanitize_constant_names.h"
#include "xla/backends/gpu/hlo/transforms/scalar_constant_sinker.h"
#include "xla/backends/gpu/hlo/transforms/scaled_dot_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/scan_rewriter_triton.h"
#include "xla/backends/gpu/hlo/transforms/scatter_determinism_expander.h"
#include "xla/backends/gpu/hlo/transforms/scatter_expander.h"
#include "xla/backends/gpu/hlo/transforms/scatter_slice_simplifier.h"
#include "xla/backends/gpu/hlo/transforms/softmax_rewriter_triton.h"
#include "xla/backends/gpu/hlo/transforms/sol_gpu_cost_model_stats_collection.h"
#include "xla/backends/gpu/hlo/transforms/sort_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/splitk_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/stream_attribute_annotator.h"
#include "xla/backends/gpu/hlo/transforms/stream_attribute_async_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/topk_specializer.h"
#include "xla/backends/gpu/hlo/transforms/topk_splitter.h"
#include "xla/backends/gpu/hlo/transforms/tree_reduction_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/triton_fusion_numerics_verifier.h"
#include "xla/backends/gpu/hlo/transforms/windowed_einsum_handler.h"
#include "xla/backends/gpu/hlo/utils/determinism.h"
#include "xla/backends/gpu/hlo/utils/flag_utils.h"
#include "xla/backends/gpu/hlo/utils/gpu_float_support.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/runtime/early_exit_compilation_result.h"
#include "xla/backends/gpu/runtime/gpu_aot_compilation_result.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/host_execute_thunk.h"
#include "xla/backends/gpu/runtime/runtime_intrinsics.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/autotuner/in_memory_store.h"
#include "xla/core/host_offloading/hlo_host_device_type_call_wrapper.h"
#include "xla/core/host_offloading/host_compute_asyncifier.h"
#include "xla/core/host_offloading/host_offloading_executable.h"
#include "xla/ffi/ffi_registry.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/pass/hlo_pass_context.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/pass/hlo_pipeline.pb.h"
#include "xla/hlo/pass/hlo_pipeline_builder.h"
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/hlo/transforms/collectives/all_gather_broadcast_reorder.h"
#include "xla/hlo/transforms/collectives/all_gather_remove_degenerate_dims.h"
#include "xla/hlo/transforms/collectives/all_reduce_contiguous.h"
#include "xla/hlo/transforms/collectives/all_reduce_promotion.h"
#include "xla/hlo/transforms/collectives/all_reduce_reassociate.h"
#include "xla/hlo/transforms/collectives/all_reduce_simplifier.h"
#include "xla/hlo/transforms/collectives/async_collective_custom_call_rewriter.h"
#include "xla/hlo/transforms/collectives/collective_permute_combiner.h"
#include "xla/hlo/transforms/collectives/collective_permute_decomposer.h"
#include "xla/hlo/transforms/collectives/collective_pipeliner.h"
#include "xla/hlo/transforms/collectives/collective_pipeliner_utils.h"
#include "xla/hlo/transforms/collectives/collective_quantizer.h"
#include "xla/hlo/transforms/collectives/collectives_schedule_linearizer.h"
#include "xla/hlo/transforms/collectives/reduce_scatter_reassociate.h"
#include "xla/hlo/transforms/collectives/while_loop_all_reduce_code_motion.h"
#include "xla/hlo/transforms/copy_insertion.h"
#include "xla/hlo/transforms/dot_dimension_normalizer.h"
#include "xla/hlo/transforms/dynamic_padder.h"
#include "xla/hlo/transforms/expanders/batched_gather_scatter_normalizer.h"
#include "xla/hlo/transforms/expanders/batchnorm_expander.h"
#include "xla/hlo/transforms/expanders/bitcast_dtypes_expander.h"
#include "xla/hlo/transforms/expanders/cholesky_expander.h"
#include "xla/hlo/transforms/expanders/comparison_expander.h"
#include "xla/hlo/transforms/expanders/convolution_4d_expander.h"
#include "xla/hlo/transforms/expanders/convolution_pred_expander.h"
#include "xla/hlo/transforms/expanders/dynamic_index_splitter.h"
#include "xla/hlo/transforms/expanders/eigh_expander.h"
#include "xla/hlo/transforms/expanders/elementary_function_expander.h"
#include "xla/hlo/transforms/expanders/gather_expander.h"
#include "xla/hlo/transforms/expanders/logistic_expander.h"
#include "xla/hlo/transforms/expanders/optimization_barrier_expander.h"
#include "xla/hlo/transforms/expanders/permutation_sort_expander.h"
#include "xla/hlo/transforms/expanders/qr_expander.h"
#include "xla/hlo/transforms/expanders/ragged_dot_rewriter.h"
#include "xla/hlo/transforms/expanders/reduce_decomposer.h"
#include "xla/hlo/transforms/expanders/reshape_decomposer.h"
#include "xla/hlo/transforms/expanders/rng_bit_generator_expander.h"
#include "xla/hlo/transforms/expanders/rng_expander.h"
#include "xla/hlo/transforms/expanders/scan_expander.h"
#include "xla/hlo/transforms/expanders/scatter_expander.h"
#include "xla/hlo/transforms/expanders/scatter_simplifier.h"
#include "xla/hlo/transforms/expanders/select_and_scatter_expander.h"
#include "xla/hlo/transforms/expanders/shuffle_expander.h"
#include "xla/hlo/transforms/expanders/stable_sort_expander.h"
#include "xla/hlo/transforms/expanders/stochastic_convert_decomposer.h"
#include "xla/hlo/transforms/host_offload_legalize.h"
#include "xla/hlo/transforms/host_offloader.h"
#include "xla/hlo/transforms/host_offloading_prepare.h"
#include "xla/hlo/transforms/layout_assignment.h"
#include "xla/hlo/transforms/loop_schedule_linearizer.h"
#include "xla/hlo/transforms/operand_upcaster.h"
#include "xla/hlo/transforms/propagate_call_metadata.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/hlo/transforms/simplifiers/all_gather_pad_ds_simplifier.h"
#include "xla/hlo/transforms/simplifiers/all_gather_permuted_ds_simplifier.h"
#include "xla/hlo/transforms/simplifiers/all_reduce_folder.h"
#include "xla/hlo/transforms/simplifiers/broadcast_canonicalizer.h"
#include "xla/hlo/transforms/simplifiers/conditional_canonicalizer.h"
#include "xla/hlo/transforms/simplifiers/conditional_simplifier.h"
#include "xla/hlo/transforms/simplifiers/convert_mover.h"
#include "xla/hlo/transforms/simplifiers/copy_to_transpose_rewriter.h"
#include "xla/hlo/transforms/simplifiers/degenerate_dimension_rewriter.h"
#include "xla/hlo/transforms/simplifiers/dot_merger.h"
#include "xla/hlo/transforms/simplifiers/dynamic_dimension_simplifier.h"
#include "xla/hlo/transforms/simplifiers/flatten_call_graph.h"
#include "xla/hlo/transforms/simplifiers/float_normalization.h"
#include "xla/hlo/transforms/simplifiers/gather_simplifier.h"
#include "xla/hlo/transforms/simplifiers/hlo_computation_deduplicator.h"
#include "xla/hlo/transforms/simplifiers/hlo_constant_folding.h"
#include "xla/hlo/transforms/simplifiers/hlo_cse.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/hlo_rematerialization.h"
#include "xla/hlo/transforms/simplifiers/host_memory_transfer_asyncifier.h"
#include "xla/hlo/transforms/simplifiers/optimize_input_output_buffer_alias.h"
#include "xla/hlo/transforms/simplifiers/reduce_window_resizer.h"
#include "xla/hlo/transforms/simplifiers/reduce_window_rewriter.h"
#include "xla/hlo/transforms/simplifiers/reshape_mover.h"
#include "xla/hlo/transforms/simplifiers/result_caster.h"
#include "xla/hlo/transforms/simplifiers/simplify_fp_conversions.h"
#include "xla/hlo/transforms/simplifiers/slice_sinker.h"
#include "xla/hlo/transforms/simplifiers/sort_simplifier.h"
#include "xla/hlo/transforms/simplifiers/sub_byte_collective_normalization.h"
#include "xla/hlo/transforms/simplifiers/sub_byte_normalization.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/hlo/transforms/simplifiers/while_loop_constant_sinking.h"
#include "xla/hlo/transforms/simplifiers/while_loop_simplifier.h"
#include "xla/hlo/transforms/simplifiers/zero_sized_hlo_elimination.h"
#include "xla/hlo/transforms/topk_rewriter.h"
#include "xla/hlo/transforms/while_loop_trip_count_annotator.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/collective_utils.h"
#include "xla/service/compilation_stats.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/cpu/cpu_aot_compilation_result.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu_gpu_shape_verifier.h"
#include "xla/service/debug/unstable_reduction_detector.h"
#include "xla/service/decision.h"
#include "xla/service/device_assignment.h"
#include "xla/service/dump.h"
#include "xla/service/dynamic_dimension_inference.h"
#include "xla/service/executable.h"
#include "xla/service/float_support.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_value.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/host_offload_utils.h"
#include "xla/service/llvm_ir/error_handler.h"
#include "xla/service/llvm_ir/llvm_command_line_options.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/service/memory_annotations.h"
#include "xla/service/slow_operation_alarm.h"
#include "xla/service/spmd/schedule_aware_collective_ops_cse.h"
#include "xla/service/xla_transform.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/abi/executable_abi_version.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/kernel_stats.h"
#include "xla/stream_executor/memory_space.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/maybe_owning.h"
#include "xla/util.h"
#include "xla/util/split_proto/split_proto_reader.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/platform/numbers.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"
#include "tsl/platform/protobuf.h"  // IWYU pragma: keep
#include "tsl/profiler/lib/scoped_annotation.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla {
namespace gpu {
namespace {

bool IsPdlLaunchInsertionEnabled(const DebugOptions& debug_options,
                                 const se::GpuComputeCapability& gpu_cc) {
  return IsPdlEnabled(debug_options, gpu_cc) &&
         debug_options.xla_gpu_enable_pdl_launch();
}

bool IsTritonEnabled(const se::GpuComputeCapability& gpu_version) {
  if (!IsTritonEnabledInBuild()) {
    return false;
  }
  const auto* cuda_cc = gpu_version.cuda_compute_capability();
  const auto* rocm_cc = gpu_version.rocm_compute_capability();
  return (cuda_cc != nullptr &&
          cuda_cc->IsAtLeast(se::CudaComputeCapability::kAmpere)) ||
         rocm_cc != nullptr;
}

bool IsTritonGemmEnabled(const DebugOptions& debug_options,
                         const se::GpuComputeCapability& gpu_version) {
  if (!debug_options.xla_gpu_enable_triton_gemm()) {
    return false;
  }
  return IsTritonEnabled(gpu_version);
}

using MaybeOwningThreadPool = tsl::MaybeOwning<tsl::thread::ThreadPool>;

MaybeOwningThreadPool CreateMaybeOwningThreadPool(
    int parallelism, tsl::thread::ThreadPool* default_thread_pool,
    int default_parallelism) {
  tsl::profiler::TraceMe traceme("CreateMaybeOwningThreadPool");
  CHECK_GE(parallelism, 0);
  CHECK_GE(default_parallelism, 1);
  // CurrentThreadId() returns -1 if the current thread does not belong to the
  // thread pool. If the current thread belongs to the thread pool, we should
  // not be using it, because it can potentially cause deadlocks.
  CHECK(default_thread_pool == nullptr ||
        default_thread_pool->CurrentThreadId() == -1);

  auto create_thread_pool = [&](int num_threads) {
    CHECK_GE(num_threads, 1);
    return std::make_unique<tsl::thread::ThreadPool>(tsl::Env::Default(), "",
                                                     num_threads);
  };

  switch (parallelism) {
    case 0:
      if (default_thread_pool == nullptr && default_parallelism > 1) {
        return MaybeOwningThreadPool(create_thread_pool(default_parallelism));
      }
      return MaybeOwningThreadPool(default_thread_pool);
    case 1:
      return MaybeOwningThreadPool(nullptr);
    default:
      return MaybeOwningThreadPool(create_thread_pool(parallelism));
  }
}

struct NumDevicesForPlatform {
  int32_t num_devices_per_host;
  int32_t num_devices_per_process;
};

absl::StatusOr<NumDevicesForPlatform> GetNumDevicesFromPlatform(
    se::PlatformId platform_id) {
  absl::StatusOr<se::Platform*> platform =
      se::PlatformManager::PlatformWithId(platform_id);
  if (!platform.ok()) {
    return absl::Status(
        platform.status().code(),
        absl::StrCat(
            platform.status().message(),
            ". Are you missing gpu_plugin or stream_executor dependency?"));
  }
  // VisibleDeviceCount() returns the number of devices visible to the driver.
  // This is not necessarily the same number as the devices registered with
  // this XLA process. FindExisting will only return success if a stream
  // executor has already been registered/created for the given device
  // ordinal.
  const int32_t num_devices = platform.value()->VisibleDeviceCount();
  int32_t num_devices_per_process = 0;
  for (int i = 0; i < num_devices; ++i) {
    if (const auto executor = platform.value()->FindExisting(i);
        executor.ok()) {
      num_devices_per_process++;
    }
  }
  return NumDevicesForPlatform{num_devices, num_devices_per_process};
}

// Returns a `GpuTopology` that will be populated with all the information about
// the target compilation environment required for compilation. Namely the
// `TargetConfig` will always be populated.
//
// For AOT compilations (with or without a device attached) this is from the
// CompileOptions or from the xla_gpu_target_config_filename.
//
// For JIT compilations this will be constructed from the stream_exec.
//
// When loading a legacy AOT result when we don't have a stream executor this
// will be constructed from the device_description.
absl::StatusOr<GpuTopology> InferGpuTopology(
    const HloModuleConfig& hlo_config,
    se::StreamExecutor* absl_nullable stream_exec,

    const Compiler::CompileOptions& options, const DebugOptions& debug_opts,
    se::PlatformId platform_id,
    const se::DeviceDescription* absl_nullable device_description = nullptr) {
  int32_t num_partitions;
  int32_t num_hosts_per_partition;
  int32_t num_devices_per_host;
  std::optional<int32_t> num_devices_per_process = std::nullopt;
  std::optional<GpuTargetConfig> gpu_target_config;
  std::optional<cpu::TargetMachineOptions> cpu_target_options;

  if (options.cpu_target_config.has_value()) {
    cpu_target_options = options.cpu_target_config->cpu_target_machine_options;
  }

  std::optional<GpuTopology> topology_from_options = options.gpu_topology;
  if (!topology_from_options.has_value() &&
      !debug_opts.xla_gpu_topology_filename().empty()) {
    ABSL_ASSIGN_OR_RETURN(topology_from_options,
                     ParseGpuTopology(debug_opts.xla_gpu_topology_filename()));
  }

  if (topology_from_options.has_value()) {
    const GpuTopology& gpu_topology = *topology_from_options;
    if (gpu_topology.has_gpu_target_config()) {
      gpu_target_config = gpu_topology.gpu_target_config();
    }
    // TODO: b/491510579: We likely should double check that the HLO and
    // topology `num_partitions` match, once we fix the other TODOs from this
    // bug.
    num_partitions = gpu_topology.num_partitions();
    num_hosts_per_partition = gpu_topology.num_hosts_per_partition();
    num_devices_per_host = gpu_topology.num_devices_per_host();
    if (gpu_topology.host_target_machine_options().has_value()) {
      cpu_target_options = gpu_topology.host_target_machine_options();
    }
    num_devices_per_process = gpu_topology.num_devices_per_process_opt();
  } else {
    // If GPU Topology is not provided, we infer it from the HLO config and the
    // platform. This is not foolproof, but is used as a fallback when the
    // topology is not explicitly specified (e.g., JIT compilation or legacy
    // AOT workflows).
    // A partition in GpuTopology is a slice. A slice depends on physical
    // layout but in general devices in a slice are laid as close as possible.
    // Since the layout is unknown in this case, we assume an hlo partition
    // first layout. So P0R0, P0R1, ... , P1R0, P1R1, ... and so on.
    num_partitions = hlo_config.num_partitions();
    // This looks wrong, but it's the current behavior, so keep it for now.
    // Note that using GetNumDevicesFromPlatform() implies  a device must be
    // present.
    // TODO: b/491510579 - Check if we can do something better in this case.
    ABSL_ASSIGN_OR_RETURN(NumDevicesForPlatform device_counts,
                     GetNumDevicesFromPlatform(platform_id));
    num_devices_per_host = device_counts.num_devices_per_host;
    num_devices_per_process = device_counts.num_devices_per_process;
    if (num_devices_per_host > 0) {
      // NB: replica_count is the number of devices per partition.
      num_hosts_per_partition =
          CeilOfRatio(static_cast<int32_t>(hlo_config.replica_count()),
                      num_devices_per_host);
    } else {
      // If the caller didn't pass this in the GPU Topology assume single host.
      num_hosts_per_partition = 1;
    }
  }

  if ((!options.gpu_topology.has_value() || !gpu_target_config.has_value()) &&
      !debug_opts.xla_gpu_target_config_filename().empty()) {
    ABSL_ASSIGN_OR_RETURN(
        gpu_target_config,
        GetTargetConfigFromFile(debug_opts.xla_gpu_target_config_filename()));
  }

  // When loading a legacy AOT result, we don't have a stream executor or the
  // topology, but we have a device description. See:
  // LoadExecutableFromLegacyAotResult
  if (!gpu_target_config.has_value() && stream_exec == nullptr &&
      device_description != nullptr) {
    se::GpuTargetConfigProto target_config_proto;
    *target_config_proto.mutable_gpu_device_info() =
        device_description->ToProto();
    target_config_proto.set_platform_name(platform_id->ToName());
    target_config_proto.set_device_description_str(device_description->name());
    ABSL_ASSIGN_OR_RETURN(GpuTargetConfig target_config,
                     gpu::GpuTargetConfig::FromProto(target_config_proto));
    gpu_target_config = std::move(target_config);
  }

  if (!gpu_target_config.has_value() && stream_exec == nullptr) {
    return absl::InvalidArgumentError(
        "Couldn't determine the target compilation environment. Either stream "
        "executor (GPU) has to be attached for JIT compilation, or a target "
        "config has to be passed in as a parameter or provided via "
        "--xla_gpu_target_config_filename or --xla_gpu_topology_filename for "
        "AOT compilation.");
  }

  // If the CPU target options are not set, we infer them from the host CPU
  // (typical JIT compilation)
  if (!cpu_target_options.has_value()) {
    VLOG(2) << "Inferring CPU target options from the host architecture.";
    cpu_target_options.emplace(debug_opts);
  }

  // Populate the number of devices per process if not yet resolved.
  if (stream_exec != nullptr && !num_devices_per_process.has_value()) {
    ABSL_ASSIGN_OR_RETURN(NumDevicesForPlatform device_counts,
                     GetNumDevicesFromPlatform(platform_id));
    num_devices_per_process = device_counts.num_devices_per_process;
  }

  if (gpu_target_config.has_value()) {
    VLOG(2) << "Found target compilation environment, and "
            << (stream_exec == nullptr
                    ? "not stream executor. Performing deviceless compilation."
                    : "stream executor. Performing cross compilation.");
    return GpuTopology{gpu_target_config->device_description.platform_version(),
                       num_partitions,
                       num_hosts_per_partition,
                       num_devices_per_host,
                       std::move(gpu_target_config),
                       std::move(cpu_target_options),
                       num_devices_per_process};
  }

  VLOG(1) << "Found stream executor, and not a target compilation environment. "
             "Performing JIT compilation.";
  GpuTargetConfig local_target_config = GpuTargetConfig{stream_exec};

  int64_t device_memory_size =
      local_target_config.device_description.device_memory_size();
  if (device_memory_size == -1) {
    return absl::FailedPreconditionError(
        "When running on an NVIDIA simulation device, you must use "
        "--xla_gpu_target_config_filename to pass in target information. "
        "The target config from StreamExecutor is inaccurate.");
  }
  return GpuTopology{stream_exec->GetDeviceDescription().platform_version(),
                     num_partitions,
                     num_hosts_per_partition,
                     num_devices_per_host,
                     std::move(local_target_config),
                     std::move(cpu_target_options),
                     num_devices_per_process};
}

void MergeModuleStatsInPlace(const ModuleStats& from, ModuleStats& to) {
  // NOLINTNEXTLINE
  for (const auto& [name, kernel_stats] : from) {
    to[name].load_bytes_spilled += kernel_stats.load_bytes_spilled;
    to[name].store_bytes_spilled += kernel_stats.store_bytes_spilled;
  }
}

}  // namespace

// Preallocate MLIR contexts for parallel compilation.
static constexpr int32_t kPreallocateMlirContexts = 32;

GpuCompiler::GpuCompiler(se::Platform::Id platform_id,
                         const char* target_triple, const char* data_layout)
    : platform_id_(platform_id),
      target_triple_(target_triple),
      data_layout_(data_layout),
      pointer_size_(llvm::DataLayout(data_layout)
                        .getPointerSize(0 /* default address space */)),
      mlir_context_pool_(CreateMlirContext, kPreallocateMlirContexts) {}

void GpuCompiler::ClearMlirContextPool() { mlir_context_pool_.Clear(); }

namespace {
// Creates the HloVerifier metadata for GPU.
std::unique_ptr<CpuGpuVerifierMetadata> CreateGpuVerifierMetadata(
    HloVerifierOpts&& opts = {}) {
  opts.verify_no_collective_deadlocks = true;
  return std::make_unique<CpuGpuVerifierMetadata>(std::move(opts));
}

// Adds the HloVerifier for GPU to the given pipeline.
void AddHloVerifier(HloPassPipeline* pipeline, HloVerifierOpts&& opts = {},
                    bool debug_only = false) {
  auto verifier_metadata = CreateGpuVerifierMetadata(std::move(opts));
  if (debug_only) {
    pipeline->AddInvariantCheckerDebug<HloVerifier>(
        std::move(verifier_metadata), "hlo verifier (debug)");
  } else {
    pipeline->AddInvariantChecker<HloVerifier>(std::move(verifier_metadata),
                                               "hlo verifier");
  }
}

void CheckNotScheduled(HloModule* hlo_module) {
  if (hlo_module->has_schedule() &&
      !hlo_module->config().debug_options().xla_disable_all_hlo_passes()) {
    LOG(WARNING) << "\nThe current HLO module " << hlo_module->name()
                 << " is scheduled and optimized. \n"
                 << "It is not expected to run optimization passes again.\n"
                    "Use a test method like RunAndCompareNoHloPasses() or "
                 << "the xla_disable_all_hlo_passes flag.";
  }
}

void LogDebugOptions(HloModule* hlo_module) {
  // LOG_LINES is used instead of LOG since the message can exceed the
  // maximum line length, which results in the message being truncated.
  //
  // We are also printing all the fields, instead of the DebugString() because
  // DebugString() does not print the default values of the fields. For example
  // for all boolean fields, the default value is false, it will not be printed
  // by DebugString() if the value is false. We however need that value to be
  // printed, because our "default" values (defined in
  // xla/debug_options_flags.cc) override the default values of the fields. If
  // we set the "default" value of a field to be true in
  // `debug_option_flags.cc`, and it is overridden by XLA_FLAGS to false, we
  // will not see it in the DebugString(). So, we print all the fields.
  if (VLOG_IS_ON(1)) {
    XLA_VLOG_LINES(
        1,
        absl::StrFormat("GpuCompilationEnvironment of hlo_module %s:\n%s",
                        hlo_module->name(),
                        PrintAllFields(hlo_module->config().debug_options())));
  }
}

absl::Status RunHloPassPipeline(HloModule* hlo_module,
                                const HloPipelineProto& proto,
                                const HloPassContext& context,
                                CompilationStats* compilation_stats) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloPassPipeline> pipeline,
      BuildHloPassPipeline(proto, "root", context, compilation_stats));
  return pipeline->Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

absl::Status SetHostDeviceType(HloInstruction* instr) {
  ABSL_ASSIGN_OR_RETURN(auto backend_config,
                   instr->backend_config<GpuBackendConfig>());
  backend_config.set_device_type(DEVICE_TYPE_HOST);
  ABSL_RETURN_IF_ERROR(instr->set_backend_config(backend_config));
  return absl::OkStatus();
}

absl::Status ClearBackendConfigDeviceType(HloInstruction* instr) {
  ABSL_ASSIGN_OR_RETURN(auto backend_config,
                   instr->backend_config<GpuBackendConfig>());
  backend_config.clear_device_type();
  return instr->set_backend_config(backend_config);
}

bool BackendConfigDeviceTypeIsHost(const HloInstruction* instr) {
  if (!instr->has_backend_config()) {
    return false;
  }
  auto backend_config = instr->backend_config<GpuBackendConfig>();
  if (!backend_config.ok()) {
    return false;
  }
  return backend_config->device_type() == DEVICE_TYPE_HOST;
}

Decision IsTritonScaledDotSupported(
    const HloScaledDotInstruction& scaled_dot,
    const DebugOptions& debug_options,
    const se::GpuComputeCapability& gpu_version) {
  if (!debug_options.xla_gpu_experimental_scaled_dot_with_triton()) {
    return Decision::Forbid("Triton scaled dot is disabled by debug options.");
  }
  // On ROCm, HIPBLASLT and HIPBLASLT_FISSION also tune the Triton GEMM fusion,
  // so the TRITON backend filters below must not decompose the scaled dot.
  // TODO: b/578351695 - Replace with a separate hipBLASLt allow-check.
  if (gpu_version.IsRocm()) {
    return IsTritonSupportedInstruction(scaled_dot, gpu_version);
  }
  if (!absl::c_linear_search(GetEnabledBackendTypes(debug_options, gpu_version),
                             autotuner::Backend::TRITON)) {
    return Decision::Forbid("TRITON backend is disabled for autotuning.");
  }
  return IsTritonSupportedInstruction(scaled_dot, gpu_version);
}

Decision IsCudnnScaledDotSupported(const HloScaledDotInstruction& scaled_dot,
                                   const DebugOptions& debug_options,
                                   const GpuTargetConfig& gpu_target_config,
                                   bool is_deviceless) {
  if (!absl::c_linear_search(
          GetEnabledBackendTypes(
              debug_options,
              gpu_target_config.device_description.gpu_compute_capability()),
          autotuner::Backend::CUDNN_FISSION)) {
    return Decision::Forbid(
        "CUDNN_FISSION backend is disabled for autotuning.");
  }
  if (is_deviceless) {
    Decision deviceless(
        ResolveCudnnSupport(debug_options, /*stream_exec=*/nullptr,
                            gpu_target_config.device_description.dnn_version())
            .status());
    if (deviceless.IsForbidden()) {
      return deviceless;
    }
  }
  if (!CudnnScaledDotHelper::IsAvailable(
          gpu_target_config.device_description)) {
    return Decision::Forbid("cuDNN scaled dot is not available on target.");
  }
  if (!CudnnScaledDotHelper::IsSupportedPreLayout(&scaled_dot)) {
    return Decision::Forbid(
        "unsupported scaled-dot types, shapes, or dimensions.");
  }
  return Decision::Allow();
}

Decision IsScaledDotSupportedByBackend(const HloInstruction* instr,
                                       const GpuTargetConfig& gpu_target_config,
                                       bool is_deviceless) {
  const auto& scaled_dot = *Cast<HloScaledDotInstruction>(instr);
  const DebugOptions& debug_options =
      instr->GetModule()->config().debug_options();
  const se::GpuComputeCapability& gpu_version =
      gpu_target_config.device_description.gpu_compute_capability();
  // Both Triton and cuDNN are reached via the __triton_gemm fusion that
  // GemmFusion creates for the autotuner.
  if (!IsTritonGemmEnabled(debug_options, gpu_version)) {
    return Decision::Forbid("GemmFusion is disabled.");
  }
  Decision triton =
      IsTritonScaledDotSupported(scaled_dot, debug_options, gpu_version);
  if (triton.IsAllowed()) {
    return triton;
  }
  Decision cudnn = IsCudnnScaledDotSupported(scaled_dot, debug_options,
                                             gpu_target_config, is_deviceless);
  if (cudnn.IsAllowed()) {
    return cudnn;
  }
  return Decision::Forbid(
      absl::StrCat("Triton: ", triton.Explain(), "; cuDNN: ", cudnn.Explain()));
}

// Whether no use of `instr`, other than operand `skip_index` of `skip_user`,
// could fuse a broadcast in its place: every use is an operand that its user
// updates in place (e.g. operand 0 of a dynamic-update-slice or a scatter), an
// operand of a custom call, or an operand of a dot or convolution. Whether a
// dot becomes a library call (cuBLAS/hipBLASLt), which reads a materialized
// buffer, or a GEMM fusion is only decided later, so a dot operand does not
// count as a fusing use. Bitcasts, reshapes, transposes, copies and converts
// are looked through, since the simplifier folds them into a sunk broadcast.
bool NoUseCanFuseBroadcast(const HloInstruction* instr,
                           const HloInstruction* skip_user,
                           int64_t skip_index) {
  for (const HloInstruction* user : instr->users()) {
    switch (user->opcode()) {
      case HloOpcode::kBitcast:
      case HloOpcode::kReshape:
      case HloOpcode::kTranspose:
      case HloOpcode::kCopy:
      case HloOpcode::kConvert:
        if (!NoUseCanFuseBroadcast(user, /*skip_user=*/nullptr,
                                   /*skip_index=*/-1)) {
          return false;
        }
        continue;
      case HloOpcode::kCustomCall:
      case HloOpcode::kDot:
      case HloOpcode::kScaledDot:
      case HloOpcode::kRaggedDot:
      case HloOpcode::kConvolution:
        continue;
      default:
        break;
    }
    const auto in_place_pairs =
        HloDataflowAnalysis::GetInPlaceInputOutputPairs(user);
    for (int64_t i = 0, e = user->operand_count(); i < e; ++i) {
      if (user->operand(i) != instr || (user == skip_user && i == skip_index)) {
        continue;
      }
      const bool in_place =
          absl::c_any_of(in_place_pairs, [&](const auto& pair) {
            return pair.first.operand_number == i &&
                   pair.first.operand_index.empty();
          });
      if (!in_place) {
        return false;
      }
    }
  }
  return true;
}

// WhileLoopConstantSinking hook: keeps a broadcast of a constant in the loop
// state when no use of it in the body can fuse it. Sinking it would only add a
// broadcast kernel to every iteration, where a custom call or a GEMM library
// call reads the carried buffer as is and copy insertion gives an in-place
// user a copy of the same size.
bool ShouldSinkIntoWhileLoop(const HloInstruction& init_value,
                             const HloInstruction& body_gte) {
  if (init_value.opcode() != HloOpcode::kBroadcast ||
      body_gte.user_count() <= 1) {
    return true;
  }
  return !NoUseCanFuseBroadcast(
      &body_gte, body_gte.parent()->root_instruction(), body_gte.tuple_index());
}

absl::Status RunOptimizationPasses(
    const GpuCompiler& compiler, HloModule* hlo_module,
    const GpuTargetConfig& gpu_target_config,
    const AlgebraicSimplifierOptions& layout_insensitive_algsimp_opts,
    se::StreamExecutor* absl_nullable stream_exec,
    bool is_early_exit_with_layouts, CompilationStats* compilation_stats) {
  const bool is_deviceless = stream_exec == nullptr;
  const DebugOptions& debug_options = hlo_module->config().debug_options();
  se::GpuComputeCapability gpu_version =
      gpu_target_config.device_description.gpu_compute_capability();

  HloPassPipeline pipeline("optimization", compilation_stats);
  AddHloVerifier(&pipeline);
  if (debug_options.xla_detect_unstable_reductions() !=
      DebugOptions::DETECTION_MODE_NONE) {
    pipeline.AddPass<UnstableReductionDetector>();
  }
  pipeline.AddPass<RaggedDotRewriter>(
      gpu_version,
      se::dnn::VersionInfo(gpu_target_config.device_description.dnn_version()),
      gpu_target_config.device_description.runtime_version(),
      [&compiler, &gpu_target_config,
       stream_exec](const HloInstruction* ragged_dot) {
        return compiler.IsRaggedDotSupportedByCuDnn(
            ragged_dot, gpu_target_config, stream_exec);
      });
  pipeline.AddPass<ScaledDotRewriter>(
      [&gpu_target_config, is_deviceless](const HloInstruction* instr) {
        Decision d = IsScaledDotSupportedByBackend(instr, gpu_target_config,
                                                   is_deviceless);
        if (d.IsForbidden()) {
          VLOG(3) << "Decomposing " << instr->name() << ": " << d.Explain();
        }
        return d.IsForbidden();
      });
  pipeline.AddPass<BatchedGatherScatterNormalizer>();
  if (debug_options.xla_gpu_multi_streamed_windowed_einsum()) {
    pipeline.AddPass<WindowedEinsumHandler>();
  }
  pipeline.AddPass<TopKSplitter>();
  pipeline.AddPass<TopkSpecializer>(gpu_target_config.device_description);
  pipeline.AddPass<TopkDecomposer>();

  pipeline.AddPass<DotOperandConverter>(gpu_version);

  HloPredicate upcaster_filter = [&](const HloInstruction* instr) {
    const auto* cuda_cc =
        gpu_target_config.device_description.gpu_compute_capability()
            .cuda_compute_capability();
    if (cuda_cc != nullptr &&
        !cuda_cc->IsAtLeast(se::CudaComputeCapability::kVolta)) {
      return true;
    }
    if (instr->opcode() == HloOpcode::kDot &&
        DotOperandConverter::SupportsBf16Dot(gpu_version) &&
        instr->shape().element_type() == F32 &&
        instr->operand(0)->shape().element_type() == BF16 &&
        instr->operand(1)->shape().element_type() == BF16) {
      return false;
    }
    return !gpu::IsCublasSupportedMatMul(
                *instr, /*allow_matrix_vector_multiplication=*/false,
                /*is_normalized=*/false)
                .value_or(false);
  };
  pipeline.AddPass<ResultCaster>(upcaster_filter);
  pipeline.AddPass<OperandUpcaster>(upcaster_filter);

  pipeline.AddPass<SubByteNormalization>(
      SubByteNormalization::SET_ELEMENT_SIZE);

  // Expand random number generation.
  pipeline.AddPass<RngExpander>();
  pipeline.AddPass<RngBitGeneratorExpander>(RandomAlgorithm::RNG_PHILOX);

  // Replaces sort with scatter where possible. Needs to run before
  // SortRewriter, as this rewrite is even more efficient than what SortRewriter
  // would do.
  pipeline.AddPass<PermutationSortExpander>();

  // TODO(phawkins): replace QR and Eigh decompositions with calls to
  // cuSOLVER.
  pipeline.AddPass<QrExpander>();
  pipeline.AddPass<EighExpander>();

  if (debug_options.xla_gpu_enable_cub_radix_sort()) {
    pipeline.AddPass<SortRewriter>(gpu_target_config.device_description,
                                   is_deviceless, is_early_exit_with_layouts);
  }
  // Comparison total order expander
  std::vector<std::pair<PrimitiveType, PrimitiveType>>
      comparison_expander_upcasts = {{BF16, F32}};
  // On Intel GPUs, additionally upcast F4E2M1FN to F16 to avoid an fp4 compare
  // that SPIR-V backend cannot lower.
  // TODO(intel-tf): Remove this once SPIR-V backend can lower fp4 compares.
  if (gpu_version.IsOneAPI()) {
    comparison_expander_upcasts.push_back({F4E2M1FN, F16});
  }
  pipeline.AddPass<ComparisonExpander>(comparison_expander_upcasts);

  // Rewrite select-and-scatter as a scatter and a reduce-window.
  pipeline.AddPass<SelectAndScatterExpander>();

  // Rewrite Cholesky.
  pipeline.AddPass<CholeskyExpander>();

  if (RequireDeterminism(hlo_module->config()) ||
      debug_options.xla_gpu_enable_scatter_determinism_expander()) {
    // Scatter can be indeterministic if indices are not unique or a non
    // associative combiner function is used. Eliminate these Scatter ops.
    pipeline.AddPass<ScatterDeterminismExpander>();
    pipeline.AddPass<ScatterExpander>(
        ScatterExpander::kEliminateIndeterministicScatters);
  }
  // Scatters unsupported on XLA:GPU are eliminated.
  pipeline.AddPass<GpuScatterExpander>();

  pipeline.AddPass<DynamicIndexSplitter>();

  pipeline.AddPass<CallInliner>(
      /*single_call_site=*/false,
      /*composites_to_preserve=*/absl::flat_hash_set<std::string>());

  // Runs AsyncCollectiveCustomCallRewriter post-SPMD (pre-layout assignment)
  // rather than pre-SPMD to keep async collectives wrapped in custom calls
  // during the Shardy/SPMD pipeline. This avoids introducing async bundle
  // types that are not supported across optimization barriers in Shardy.
  // Runs after CallInliner because start and done can be split across
  // different functions/shard_maps, so they must be inlined first for the
  // rewriter to see them together in the same computation.
  pipeline.AddPass<AsyncCollectiveCustomCallRewriter>(
      /*use_legacy_collectives=*/false);

  pipeline.AddPass<StochasticConvertDecomposer>();

  pipeline.AddPass<Convolution4DExpander>();

  // Replace PRED convolutions with F16.
  pipeline.AddPass<ConvolutionPredExpander>();

  pipeline.AddPass<BatchNormExpander>(
      /*rewrite_training_op=*/true,
      /*rewrite_inference_op=*/true,
      /*rewrite_grad_op=*/true);

  pipeline.AddPass<ElementaryFunctionExpander>(
      [](const HloInstruction* instruction) {
        return ShapeUtil::ElementIsComplex(instruction->shape());
      });
  pipeline.AddPass<LogisticExpander>();
  pipeline.AddPass<ConditionalCanonicalizer>();
  pipeline.AddPass<DynamicDimensionSimplifier>();

  DynamicPadderOptions dynamic_padder_options;

  switch (debug_options.xla_gpu_shape_checks()) {
    case DebugOptions::IGNORE:
      dynamic_padder_options.shape_check_mode =
          DynamicDimensionInference::ShapeCheckMode::kIgnore;
      break;
    case DebugOptions::RUNTIME: {
      dynamic_padder_options.shape_check_mode =
          DynamicDimensionInference::ShapeCheckMode::kRuntime;
      dynamic_padder_options.assertion_generator = [&](HloInstruction* inst) {
        auto created = Cast<HloCustomCallInstruction>(
            inst->parent()->AddInstruction(HloInstruction::CreateCustomCall(
                ShapeUtil::MakeTokenShape(), {inst}, kXlaGpuAssertCustomCallTag,
                "{error_msg = \"Buffers have different size at runtime\"}",
                API_VERSION_TYPED_FFI)));
        created->set_custom_call_has_side_effect(true);
      };
      break;
    }
    case DebugOptions::COMPILE_TIME:
      dynamic_padder_options.shape_check_mode =
          DynamicDimensionInference::ShapeCheckMode::kCompileTime;
      break;
    default:
      LOG(FATAL) << "Unreachable";
  }

  // DynamicPadder creates a stable KeyValue sort for dynamic reshapes.
  pipeline.AddPass<DynamicPadder>(dynamic_padder_options);
  // SortRewriter needs to run before StableSortExpander.
  if (debug_options.xla_gpu_enable_cub_radix_sort()) {
    pipeline.AddPass<SortRewriter>(gpu_target_config.device_description,
                                   is_deviceless, is_early_exit_with_layouts);
  }
  // Expand the sort op to support stable sorting if required.
  pipeline.AddPass<StableSortExpander>();

  // Build simplification pipeline.  The passes in here are run to a fixed
  // point.
  [&, &pipeline =
          pipeline.AddPass<HloPassFix<HloPassPipeline>>("simplification")] {
    AddHloVerifier(&pipeline, HloVerifierOpts{}, /*debug_only=*/true);

    // BatchNormExpander can create zero-sized ops, so zero-sized HLO
    // elimination has to come after that pass.
    pipeline.AddPass<ZeroSizedHloElimination>();

    pipeline.AddPass<GatherSimplifier>();
    pipeline.AddPass<GatherExpander>(GatherExpander::kEliminateSimpleGathers);
    pipeline.AddPass<ScatterSimplifier>(
        /*reorder_operand_dims_for_coalescing=*/true);
    pipeline.AddPass<ScatterExpander>(
        ScatterExpander::kEliminateSimpleScatters);
    pipeline.AddPass<ScatterSliceSimplifier>();
    pipeline.AddPass<DotStrengthReduction>(
        gpu_target_config.device_description.gpu_compute_capability());

    // It's important to run AlgebraicSimplifier after
    // DegenerateDimensionRewriter before ReshapeMover.
    // DegenerateDimensionRewriter introduces reshape to remove size-1 dims from
    // ops like iota and broadcast, and algebraic simplifier has patterns to
    // fold reshape(iota) and reshape(broadcast). If we run ReshapeMover first,
    // it will move these reshapes down the graph, and prevent the folding.
    pipeline.AddPass<DegenerateDimensionRewriter>();
    pipeline.AddPass<GpuAlgebraicSimplifier>(layout_insensitive_algsimp_opts,
                                             gpu_version);
    pipeline.AddPass<SortSimplifier>();
    pipeline.AddPass<TupleSimplifier>();
    if (debug_options
            .xla_gpu_experimental_while_loop_sink_broadcast_constants()) {
      pipeline.AddPass<WhileLoopConstantSinking>(
          /*sink_broadcast_of_constants=*/true,
          /*sink_only_scalar_constants=*/false, ShouldSinkIntoWhileLoop);
    } else {
      pipeline.AddPass<WhileLoopConstantSinking>();
    }
    pipeline.AddPass<WhileLoopSimplifier>();
    pipeline.AddPass<SliceSinker>();

    ReshapeMoverOptions reshape_mover_options;
    reshape_mover_options.reshape_of_1d_broadcast_is_cheap = true;
    pipeline.AddPass<ReshapeMover>(reshape_mover_options);
    pipeline.AddPass<HloConstantFolding>();
    pipeline.AddPass<ConditionalSimplifier>();
    pipeline.AddPass<GpuTransposeFolding>(gpu_version,
                                          /*fold_into_convolutions=*/true);
    pipeline.AddPass<HloCSE>(/*is_layout_sensitive=*/false);
    pipeline.AddPass<HloDCE>();
  }();

  // Losslessly demote TF32-eligible F32 dots with BF16-exact operands after
  // HloCSE/HloDCE/ConditionalSimplifier and before DotMerger.
  pipeline.AddPass<DotBf16Demotion>(gpu_version);

  // Expand shuffles after DynamicPadder and initial simplification so
  // algebraic simplification and constant folding see the original kShuffle.
  pipeline.AddPass<ShuffleExpander>();
  // Do not merge dots when they are assigned different stream ids.
  std::function<int64_t(const HloInstruction* dot)> queue_id =
      [&](const HloInstruction* dot) -> int64_t {
    absl::StatusOr<GpuBackendConfig> config =
        dot->backend_config<GpuBackendConfig>();
    CHECK_OK(config);
    return config->operation_queue_id();
  };
  pipeline.AddPass<DotMerger>(
      /*max_size_to_merge=*/int64_t{debug_options
                                        .xla_gpu_dot_merger_threshold_mb()}
          << 20,
      queue_id);
  // TODO(crem): Change the condition to !IsTritonGemmEnabled(debug_options,
  // gpu_version) once Triton emitter supports multiple non-contracting
  // dimensions.
  pipeline.AddPass<DotDimensionNormalizer>(true);
  pipeline.AddPass<GpuTransposeFolding>(gpu_version,
                                        /*fold_into_convolutions=*/true);

  // ConvertMover and ReshapeMover fight with each other: ConvertMover wants
  // to move some converts down the graph, but ReshapeMover wants to move them
  // up the graph.  As a compromise, let ReshapeMover run to a fixed point,
  // and then run ConvertMover + algsimp to a fixed point.
  [&, &pipeline =
          pipeline.AddPass<HloPassFix<HloPassPipeline>>("simplification-2")] {
    pipeline.AddPass<ConvertMover>();
    pipeline.AddPass<GpuAlgebraicSimplifier>(layout_insensitive_algsimp_opts,
                                             gpu_version);
  }();

  pipeline.AddPass<HloComputationDeduplicator>(
      /*mark_fusion_duplications=*/false);
  pipeline.AddPass<ApplyXlaTransforms>(
      HloXlaTransform::PipelineStage::kPreScheduler,
      CreateGpuVerifierMetadata());
  return pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

template <HloOpcode opcode>
static HloPredicate CollectivePipeliningPredicate(
    DebugOptions::CollectivePipeliningMode mode) {
  switch (mode) {
    case DebugOptions::COLLECTIVE_PIPELINING_MODE_ON:
      return HloPredicateIsOp<opcode>;
    case DebugOptions::COLLECTIVE_PIPELINING_MODE_EXPLICIT:
      return HloPredicateIsPipelineableOp<opcode>();
    case DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT:
    case DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF:
      return HloPredicateFalse;
    default:
      return HloPredicateFalse;
  }
}

absl::Status RunCollectiveOptimizationPasses(
    HloModule* hlo_module, const GpuTopology& gpu_topology,
    const AlgebraicSimplifierOptions& layout_insensitive_algsimp_opts,
    se::GpuComputeCapability gpu_version, int64_t pointer_size,
    CompilationStats* compilation_stats) {
  // Optimize collectives generated by SPMD partitioning. Enable these passes
  // otherwise as well so that all collectives can get these optimizations.
  const HloModuleConfig& config = hlo_module->config();
  const DebugOptions& debug_options = config.debug_options();

  HloPassPipeline collectives_pipeline("collective-optimizations",
                                       compilation_stats);
  collectives_pipeline.AddPass<LegalizeCollectiveDomain>();
  collectives_pipeline.AddPass<RaggedAllToAllCanonicalizer>();

  const RaggedAllToAllImplSelection ragged_impl =
      ResolveRaggedAllToAllImpl(debug_options);
  if (ragged_impl.reference_decomposer) {
    collectives_pipeline.AddPass<RaggedAllToAllDecomposer>();
  }

  int64_t fast_interconnect_slice_size = [&]() {
    if (debug_options
            .xla_gpu_unsupported_override_fast_interconnect_slice_size() > 0) {
      return debug_options
          .xla_gpu_unsupported_override_fast_interconnect_slice_size();
    }
    return static_cast<int64_t>(gpu_topology.slice_size());
  }();

  // `fast_interconnect_slice_size` can be 0 if the slice size is 0 and the
  // override flag is not set. In this case, we should not run the
  // RaggedAllToAllMultiHostDecomposer.
  if (ragged_impl.multi_host_decomposer && fast_interconnect_slice_size > 0) {
    collectives_pipeline.AddPass<RaggedAllToAllMultiHostDecomposer>(
        fast_interconnect_slice_size);
  }

  collectives_pipeline.AddPass<AllReduceSimplifier>();
  collectives_pipeline.AddPass<AllReduceFolder>();
  collectives_pipeline.AddPass<AllReduceSplitter>(
      debug_options.xla_gpu_all_reduce_splitter_ignore_profitability_check());
  if (debug_options.xla_gpu_unsupported_enable_all_reduce_decomposer()) {
    collectives_pipeline.AddPass<AllReduceDecomposer>();
  }
  collectives_pipeline.AddPass<AllGatherOptimizer>();
  collectives_pipeline.AddPass<AllGatherDynamicSliceSimplifier>();
  collectives_pipeline.AddPass<AllGatherPadDsSimplifier>();
  collectives_pipeline.AddPass<AllGatherDynamicSlicePermutedOffsetSimplifier>();
  collectives_pipeline.AddPass<AllReduceReassociate>(
      debug_options.xla_gpu_enable_reassociation_for_converted_ar());
  collectives_pipeline.AddPass<ReduceScatterReassociate>();

  collectives_pipeline.AddPass<WhileLoopAllReduceCodeMotion>(
      /*enable_reduce_scatter=*/debug_options
          .xla_gpu_enable_while_loop_reduce_scatter_code_motion());

  // Moves collectives' subsequent quantization before the collective to
  // minimize data transfers.
  collectives_pipeline.AddPass<CollectiveQuantizer>();
  // Remove dead computations after collective quantization.
  collectives_pipeline.AddPass<HloDCE>();

  collectives_pipeline.AddPass<CollectivePipeliningAnalyzer>(pointer_size);

  const DebugOptions::CollectivePipeliningMode effort_default =
      IsPassEnabledAtOptimizationEffort<CollectivePipeliner>(*hlo_module)
          ? DebugOptions::COLLECTIVE_PIPELINING_MODE_ON
          : DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF;
  DebugOptions::CollectivePipeliningMode all_reduce_pipelining =
      debug_options.xla_gpu_pipeline_all_reduce();
  if (all_reduce_pipelining ==
      DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT) {
    all_reduce_pipelining = effort_default;
  }
  if (all_reduce_pipelining != DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF) {
    CollectivePipeliner::Config config{
        /*level_to_operate_on=*/0,
        /*max_pipelining_per_loop=*/INT64_MAX,
        /*last_run=*/true,
        /*pipeline_use_tree=*/true,
        /*process_different_sized_ops=*/true,
        /*pipelining_direction=*/
        collective_pipeliner_utils::PipeliningDirection::kForward,
        /*should_process=*/
        CollectivePipeliningPredicate<HloOpcode::kAllReduce>(
            all_reduce_pipelining),
        /*acceptable_formatting=*/HloPredicateTrue,
        /*reuse_pipelined_op_buffer=*/HloPredicateFalse,
        /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
        /*should_allow_control_dependencies=*/false,
        /*additional_chain_start_op_finder=*/nullptr,
        /*postprocess_backward_peeled_op=*/{},
        /*postprocess_backward_rotated_op=*/{},
        /*postprocess_backward_peeled_trailing_op=*/{},
        /*should_add_loop_invariant_op_in_chain=*/false,
        /*postprocess_pipelined_ops=*/AppendPipelinedInstruction,
    };
    collectives_pipeline.AddPass<CollectivePipeliner>(config);
  }

  DebugOptions::CollectivePipeliningMode all_gather_pipelining =
      debug_options.xla_gpu_pipeline_all_gather();
  if (all_gather_pipelining ==
      DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT) {
    all_gather_pipelining = effort_default;
  }
  if (all_gather_pipelining != DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF) {
    CollectivePipeliner::Config config{
        /*level_to_operate_on=*/0,
        /*max_pipelining_per_loop=*/INT64_MAX,
        /*last_run=*/true,
        /*pipeline_use_tree=*/true,
        /*process_different_sized_ops=*/true,
        /*pipelining_direction=*/
        collective_pipeliner_utils::PipeliningDirection::kBackward,
        /*should_process=*/
        CollectivePipeliningPredicate<HloOpcode::kAllGather>(
            all_gather_pipelining),
        /*acceptable_formatting=*/HloPredicateTrue,
        /*reuse_pipelined_op_buffer=*/HloPredicateFalse,
        /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
        /*should_allow_control_dependencies=*/false,
        /*additional_chain_start_op_finder=*/nullptr,
        /*postprocess_backward_peeled_op=*/{},
        /*postprocess_backward_rotated_op=*/{},
        /*postprocess_backward_peeled_trailing_op=*/{},
        /*should_add_loop_invariant_op_in_chain=*/true,
        /*postprocess_pipelined_ops=*/AppendPipelinedInstruction,
    };
    collectives_pipeline.AddPass<CollectivePipeliner>(config);
  }

  DebugOptions::CollectivePipeliningMode reduce_scatter_pipelining =
      debug_options.xla_gpu_pipeline_reduce_scatter();
  if (reduce_scatter_pipelining ==
      DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT) {
    reduce_scatter_pipelining = effort_default;
  }
  if (reduce_scatter_pipelining !=
      DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF) {
    CollectivePipeliner::Config config{
        /*level_to_operate_on=*/0,
        /*max_pipelining_per_loop=*/INT64_MAX,
        /*last_run=*/true,
        /*pipeline_use_tree=*/true,
        /*process_different_sized_ops=*/true,
        /*pipelining_direction=*/
        collective_pipeliner_utils::PipeliningDirection::kForward,
        /*should_process=*/
        CollectivePipeliningPredicate<HloOpcode::kReduceScatter>(
            reduce_scatter_pipelining),
        /*acceptable_formatting=*/HloPredicateTrue,
        /*reuse_pipelined_op_buffer=*/HloPredicateFalse,
        /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
        /*should_allow_control_dependencies=*/false,
        /*additional_chain_start_op_finder=*/nullptr,
        /*postprocess_backward_peeled_op=*/{},
        /*postprocess_backward_rotated_op=*/{},
        /*postprocess_backward_peeled_trailing_op=*/{},
        /*should_add_loop_invariant_op_in_chain=*/false,
        /*postprocess_pipelined_ops=*/AppendPipelinedInstruction,
    };
    collectives_pipeline.AddPass<CollectivePipeliner>(config);
  }

  if (debug_options.xla_gpu_enable_pipelined_host_offloading() ||
      IsPassEnabledAtOptimizationEffort<CollectivePipeliner>(*hlo_module)) {
    // Forward pass host offloading pipelining
    CollectivePipeliner::Config config{
        /*level_to_operate_on=*/0,
        /*max_pipelining_per_loop=*/INT64_MAX,
        /*last_run=*/true,
        /*pipeline_use_tree=*/true,
        /*process_different_sized_ops=*/true,
        /*pipelining_direction=*/
        collective_pipeliner_utils::PipeliningDirection::kForward,
        /*should_process=*/
        host_offload_utils::IsMoveToHostWithDynamicUpdateSlice,
        /*acceptable_formatting=*/HloPredicateTrue,
        /*reuse_pipelined_op_buffer=*/HloPredicateFalse,
        /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
        /*should_allow_control_dependencies=*/false,
        /*additional_chain_start_op_finder=*/nullptr,
        /*postprocess_backward_peeled_op=*/{},
        /*postprocess_backward_rotated_op=*/{},
        /*postprocess_backward_peeled_trailing_op=*/{},
        /*should_add_loop_invariant_op_in_chain=*/false,
        /*postprocess_pipelined_ops=*/AppendPipelinedInstruction,
        /*collective_size_threshold_to_delay_sinking=*/INT64_MAX,
        /*delay_sinking_large_collectives=*/true,
        /*unique_channel_id=*/true,
        /*postprocess_transformed_while_loop=*/{},
    };
    collectives_pipeline.AddPass<CollectivePipeliner>(config);
  }

  if (debug_options.xla_gpu_enable_pipelined_host_offloading() ||
      IsPassEnabledAtOptimizationEffort<CollectivePipeliner>(*hlo_module)) {
    // Backward pass host offloading pipelining
    auto acceptable_formatting = [](const HloInstruction* instr) {
      return instr->opcode() == HloOpcode::kReshape ||
             instr->opcode() == HloOpcode::kBroadcast ||
             instr->opcode() == HloOpcode::kTranspose;
    };
    CollectivePipeliner::Config config_backward{
        /*level_to_operate_on=*/0,
        /*max_pipelining_per_loop=*/INT64_MAX,
        /*last_run=*/true,
        /*pipeline_use_tree=*/true,
        /*process_different_sized_ops=*/true,
        /*pipelining_direction=*/
        collective_pipeliner_utils::PipeliningDirection::kBackward,
        /*should_process=*/host_offload_utils::IsMoveToDeviceWithDynamicSlice,
        /*acceptable_formatting=*/acceptable_formatting,
        /*reuse_pipelined_op_buffer=*/HloPredicateFalse,
        /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
        /*should_allow_control_dependencies=*/false,
        /*additional_chain_start_op_finder=*/
        [acceptable_formatting](
            HloInstruction* instr) -> std::optional<HloInstruction*> {
          if (!instr->IsCustomCall(
                  memory_annotations::kMoveToDeviceCustomCallTarget)) {
            return std::nullopt;
          }
          if (instr->operand_count() == 0) {
            return std::nullopt;
          }

          std::vector<HloInstruction*> to_check = {instr->mutable_operand(0)};
          absl::flat_hash_set<HloInstruction*> visited;

          while (!to_check.empty()) {
            HloInstruction* current = to_check.back();
            to_check.pop_back();

            if (visited.insert(current).second) {
              if (current->opcode() == HloOpcode::kDynamicSlice) {
                return current;
              }
              if (acceptable_formatting(current)) {
                for (HloInstruction* operand : current->operands()) {
                  to_check.push_back(operand);
                }
              }
            }
          }
          return std::nullopt;
        },
        /*postprocess_backward_peeled_op=*/{},
        /*postprocess_backward_rotated_op=*/{},
        /*postprocess_backward_peeled_trailing_op=*/{},
        /*should_add_loop_invariant_op_in_chain=*/true,
        /*postprocess_pipelined_ops=*/AppendPipelinedInstruction,
        /*collective_size_threshold_to_delay_sinking=*/INT64_MAX,
        /*delay_sinking_large_collectives=*/true,
        /*unique_channel_id=*/true,
        /*postprocess_transformed_while_loop=*/{},
    };

    collectives_pipeline.AddPass<CollectivePipeliner>(config_backward);
  }

  DebugOptions::PipelineParallelismOptLevel pipeline_parallelism_opt_level =
      debug_options.xla_gpu_experimental_pipeline_parallelism_opt_level();
  if (debug_options.xla_gpu_enable_pipelined_p2p()) {
    collectives_pipeline.AddPass<CollectivePermuteCycleDecomposer>(
        debug_options.xla_gpu_collective_permute_decomposer_threshold());
  }

  if (pipeline_parallelism_opt_level !=
          DebugOptions::PIPELINE_PARALLELISM_OPT_LEVEL_DISABLE ||
      debug_options.xla_gpu_enable_pipelined_p2p()) {
    collectives_pipeline.AddPass<CollectivePermuteDecomposer>(
        debug_options.xla_gpu_collective_permute_decomposer_threshold(),
        pipeline_parallelism_opt_level);
  }

  // Run algebraic simplifier to reshape(broadcast) into a broadcast when
  // the reshape is just adding a unit dimension. This will help with the
  // AllGatherBroadcastReorder pass.
  collectives_pipeline.AddPass<GpuAlgebraicSimplifier>(
      layout_insensitive_algsimp_opts, gpu_version);

  collectives_pipeline.AddPass<ReduceScatterCreator>();
  if (debug_options.xla_gpu_experimental_dot_reduce_scatter_rewrite()) {
    collectives_pipeline.AddPass<DotReduceScatterRewriter>();
  }

  collectives_pipeline.AddPass<AllGatherBroadcastReorder>();
  collectives_pipeline.AddPass<AllGatherRemoveDegenerateDims>();

  if (debug_options.xla_gpu_experimental_collective_cse_distance_threshold() >
      0) {
    collectives_pipeline.AddPass<ScheduleAwareCollectiveOpsCSE>(
        /*distance_threshold=*/debug_options
            .xla_gpu_experimental_collective_cse_distance_threshold(),
        /*for_replicas=*/false);
  }

  // promote 16 bit integer all-reduce and reduce-scatter to 32-bit.
  const std::pair<PrimitiveType, PrimitiveType> ar_promoted_types[] = {
      {U16, U32}, {S16, S32}};
  collectives_pipeline.AddPass<AllReducePromotion>(ar_promoted_types);
  // Remove dead computations left over after ar/rs promotion.
  collectives_pipeline.AddPass<HloDCE>();

  // Run WhileLoopTripCountAnnotator after collective pipelining and before
  // layout assignment and fusion.This pass does some pattern-matching on
  // while bodies/conditions, and this is where the HLO is "nicest".
  //
  // It's important that we don't make semantic changes (e.g. unrolling) to
  // any `while` loops after this point, because otherwise the trip-count
  // annotations added by this pass may not be correct after the
  // modifications.
  collectives_pipeline.AddPass<WhileLoopTripCountAnnotator>();

  return collectives_pipeline
      .Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

absl::Status RunLayoutAssignmentPasses(
    HloModule* hlo_module, se::GpuComputeCapability gpu_version,
    const se::DeviceDescription& device_description,
    CompilationStats* compilation_stats) {
  // Run layout assignment in a separate pipeline from
  // "post-layout-assignment" because we want everything after layout
  // assignment to have a layout-sensitive invariant-checker, but
  // HloPassPipeline also runs its invariant checker before any passes are
  // run, meaning, the pipeline that contains layout assignment cannot contain
  // a layout-sensitive verifier!
  HloPassPipeline pipeline("layout assignment", compilation_stats);
  // Layout assignment uses alias analysis, which requires the call graph to
  // be flattened.
  pipeline.AddPass<FlattenCallGraph>();
  pipeline.AddPass<GpuLayoutAssignment>(
      hlo_module->mutable_entry_computation_layout(), gpu_version,
      device_description);
  // Run SubByteNormalization because GpuLayoutAssignment may modify a
  // Layout's element_size_in_bits field.
  pipeline.AddPass<SubByteNormalization>(
      SubByteNormalization::SET_ELEMENT_SIZE);
  pipeline.AddPass<OptimizeInputOutputBufferAlias>(true);
  // Run HostOffloadLegalize before LayoutNormalization to prevent
  // the creation of invalid transpose/bitcast operations within
  // host memory offloading segments.
  pipeline.AddPass<HostOffloadLegalize>();
  pipeline.AddPass<AllGatherMajorDimensionRewriter>();
  return pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

absl::Status RunFusionPasses(HloModule* hlo_module,
                             const GpuTargetConfig& gpu_target_config,
                             tsl::thread::ThreadPool* thread_pool,
                             HloCostAnalysis::ShapeSizeFunction shape_size_fn,
                             const GpuAliasInfo* alias_info,
                             mlir::MLIRContext* mlir_context,
                             CompilationStats* compilation_stats,
                             MlirContextPool* mlir_context_pool) {
  const se::DeviceDescription& gpu_device_info =
      gpu_target_config.device_description;

  HloPassPipeline pre_fusion("pre-fusion", compilation_stats);
  pre_fusion.AddPass<AddTrackingSuffixToInstructionNames>();
  ABSL_RETURN_IF_ERROR(pre_fusion.Run(hlo_module).status());

  ABSL_RETURN_IF_ERROR(FusionPipeline(hlo_module->config().debug_options(),
                                 shape_size_fn, alias_info, thread_pool,
                                 gpu_device_info, mlir_context,
                                 mlir_context_pool)
                      .Run(hlo_module, {HloInstruction::kMainExecutionThread})
                      .status());
  return absl::OkStatus();
}

// Adds unrolling while loop optimization. Mostly to get rid of extra D2D
// copies, but also there are some performance benefits (better comm-compute
// overlap) when collectives are present within a while loop.
void AddDoubleBufferingPasses(const HloModule& module,
                              HloPassPipeline& pipeline) {
  const DebugOptions& opts = module.config().debug_options();
  std::optional<DoubleBufferLoopUnrolling::UnrollStrategy> unroll_strategy =
      std::nullopt;
  // Support old flag.
  if (opts.xla_gpu_enable_while_loop_double_buffering()) {
    unroll_strategy = DoubleBufferLoopUnrolling::UnrollStrategy::kDoubleBuffer;
  }
  // Support new flag setting style, override the old one.
  if (opts.xla_gpu_enable_while_loop_unrolling() ==
      DebugOptions::WHILE_LOOP_UNROLLING_DOUBLE_BUFFER) {
    unroll_strategy = DoubleBufferLoopUnrolling::UnrollStrategy::kDoubleBuffer;
  }
  if (opts.xla_gpu_enable_while_loop_unrolling() ==
      DebugOptions::WHILE_LOOP_UNROLLING_FULL_UNROLL) {
    LOG_IF(WARNING, unroll_strategy.has_value())
        << "Overriding double buffering set via "
           "`xla_gpu_enable_while_loop_double_buffering` flag.";
    unroll_strategy = DoubleBufferLoopUnrolling::UnrollStrategy::kFullUnroll;
  }
  if (opts.xla_gpu_enable_while_loop_unrolling() ==
          DebugOptions::WHILE_LOOP_UNROLLING_AUTO_UNROLL &&
      IsPassEnabledAtOptimizationEffort<DoubleBufferLoopUnrolling>(module) &&
      !opts.xla_gpu_enable_while_loop_double_buffering()) {
    unroll_strategy = DoubleBufferLoopUnrolling::UnrollStrategy::kAuto;
  }
  if (opts.xla_gpu_enable_while_loop_unrolling() ==
          DebugOptions::WHILE_LOOP_UNROLLING_MANUAL_UNROLL &&
      IsPassEnabledAtOptimizationEffort<DoubleBufferLoopUnrolling>(module) &&
      !opts.xla_gpu_enable_while_loop_double_buffering()) {
    unroll_strategy = DoubleBufferLoopUnrolling::UnrollStrategy::kManual;
  }
  if (unroll_strategy.has_value()) {
    pipeline.AddPass<WhileLoopSimplifier>();
    pipeline.AddPass<DoubleBufferLoopUnrolling>(*unroll_strategy);
    pipeline.AddPass<TupleSimplifier>();
    pipeline.AddPass<HloDCE>();
    pipeline.AddPass<ScalarConstantSinker>();
  }
}

void AddCollectiveCombinerPasses(
    HloPassPipeline& pipeline, const HloModule& module,
    const se::DeviceDescription& device_description,
    const GpuAliasInfo* alias_info, int pointer_size,
    const GpuCompiler::CompileOptions& options, const GpuTopology& gpu_topology,
    mlir::MLIRContext* mlir_context) {
  const DebugOptions& opts = module.config().debug_options();

  if (EnableHeuristicCollectiveCombining(module.config(), device_description,
                                         gpu_topology.slice_size())) {
    pipeline.AddPass<CollectiveCombinerAnnotator>(
        device_description, alias_info, pointer_size, mlir_context);
  }

  pipeline.AddPass<GpuAllGatherCombiner>(
      kDefaultAllGatherCombineThreshold,
      opts.xla_gpu_all_gather_combine_threshold_bytes(),
      opts.xla_gpu_collective_combine_threshold_count(),
      opts.xla_gpu_enable_all_gather_combine_by_dim(),
      /*combine_different_dtypes=*/true);
  pipeline.AddPass<GpuAllReduceCombiner>(
      kDefaultAllReduceCombineThreshold,
      opts.xla_gpu_all_reduce_combine_threshold_bytes(),
      opts.xla_gpu_collective_combine_threshold_count());
  pipeline.AddPass<GpuReduceScatterCombiner>(
      kDefaultReduceScatterCombineThreshold,
      opts.xla_gpu_reduce_scatter_combine_threshold_bytes(),
      opts.xla_gpu_collective_combine_threshold_count(),
      opts.xla_gpu_enable_reduce_scatter_combine_by_dim());
  pipeline.AddPass<CollectivePermuteCombiner>(
      opts.xla_gpu_collective_permute_combine_threshold_bytes(),
      opts.xla_gpu_collective_combine_threshold_count());

  // Assign collective backends after combining, so that combined collectives
  // get the correct backend config.
  pipeline.AddPass<CollectiveBackendAssigner>();
  // Pattern based Collective fusion passes.
  {
    // Annotate collective ops with the Triton kernel strategy (one-shot /
    // two-shot) that will be used at runtime. This annotation is consumed by
    // SolLatencyEstimator to apply the correct NVLink-based cost model
    // instead of the NCCL ring model.  Only added when the Triton collective
    // kernel flag is enabled; when the flag is off all collectives keep
    // KERNEL_STRATEGY_DEFAULT.
    // Run the annotator if any collective kernel type is enabled.
    // It annotates AllReduce and AllGather instructions with the
    // kernel strategy determined at compile time (before scheduling),
    // so that SolLatencyEstimator and the thunk emitter can consume it.
    pipeline.AddPass<CollectiveKernelStrategyAnnotator>(
        gpu_topology, /*is_multimem_enabled=*/false);
    if (!opts.xla_gpu_experimental_vmm_disabled()) {
      pipeline.AddPass<CollectiveFusion>(gpu_topology);
    }
  }
}

absl::Status RunPostFusionPasses(
    HloModule* hlo_module, const se::DeviceDescription& device_description,
    const GpuAliasInfo* alias_info, int pointer_size,
    const GpuCompiler::CompileOptions& options, const GpuTopology& gpu_topology,
    mlir::MLIRContext* mlir_context, CompilationStats* compilation_stats) {
  HloPassPipeline pipeline("post-fusion optimization", compilation_stats);
  pipeline.AddPass<RenameFusions>();
  pipeline.AddPass<DusAccumulatorZeroInitElimination>();
  pipeline.AddPass<HloDCE>();
  pipeline.AddPass<TupleSimplifier>();
  AddCollectiveCombinerPasses(pipeline, *hlo_module, device_description,
                              alias_info, pointer_size, options, gpu_topology,
                              mlir_context);

  pipeline.AddPass<CollectiveDomainAssigner>(gpu_topology);

  // Runs before grouping so that the concatenate and slices of contiguous
  // all-reduces stay outside of collectives groups.
  pipeline.AddPass<AllReduceContiguous>();

  // Form async collective groups from collectives sharing a
  // `collective_group_key` frontend attribute; runs after the combiner so
  // combined collectives are grouped as a unit. Domain assignment runs first
  // so collectives from different communication domains are grouped separately.
  pipeline.AddPass<GroupCollectivesByKey>();

  int32_t blueconnect_num_devices_per_host =
      hlo_module->config()
          .debug_options()
          .xla_gpu_all_reduce_blueconnect_num_devices_per_host();
  if (blueconnect_num_devices_per_host > 0) {
    pipeline.AddPass<AllReduceBlueConnect>(blueconnect_num_devices_per_host);
  }

  AddDoubleBufferingPasses(*hlo_module, pipeline);

  // Assign domains to collectives created by post-group transformations such
  // as BlueConnect and loop unrolling.
  pipeline.AddPass<CollectiveDomainAssigner>(gpu_topology);

  return pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

absl::Status RunPostFusionSimplificationPasses(
    HloModule* hlo_module, const AlgebraicSimplifierOptions& algsimp_options,
    se::GpuComputeCapability gpu_version,
    const GpuTargetConfig& gpu_target_config,
    CompilationStats* compilation_stats) {
  HloPassPipeline pipeline("post-fusion-simplification-pipeline optimization",
                           compilation_stats);
  pipeline.AddPass<GpuAlgebraicSimplifier>(algsimp_options, gpu_version);

  // This invocation is used to populate deduplicated_name for fusions that
  // are considered duplicates according to the comparator in this pass.
  // Currently, the pass doesn't actually deduplicate the fusions.
  pipeline.AddPass<HloComputationDeduplicator>(
      /*mark_fusion_duplications=*/true);

  if (hlo_module->config()
          .debug_options()
          .xla_gpu_multi_streamed_windowed_einsum()) {
    pipeline.AddPass<StreamAttributeAnnotator>(
        gpu_target_config.device_description);
    pipeline.AddPass<StreamAttributeAsyncWrapper>();
  }
  if (hlo_module->config()
          .debug_options()
          .xla_gpu_experimental_stream_annotation()) {
    pipeline.AddPass<ExplicitStreamAnnotationAsyncWrapper>();
  }

  // Rewrite any remaining hand-written `_collectives_group` calls into async
  // pairs, these are non-inlineable calls in the original HLO module.
  pipeline.AddPass<ExplicitCollectivesGroupAsyncWrapper>();

  return pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

absl::Status RunPostFusionVerificationPasses(
    HloModule* hlo_module, se::StreamExecutor* stream_exec,
    const GpuCompiler::CompileOptions& options,
    const GpuTargetConfig& gpu_target_config, const AliasInfo* alias_info,
    mlir::MLIRContext* mlir_context, CompilationStats* compilation_stats) {
  HloPassPipeline pipeline("post-fusion-verification-pipeline optimization",
                           compilation_stats);

  if (hlo_module->config()
          .debug_options()
          .xla_gpu_verify_triton_fusion_numerics()) {
    if (stream_exec != nullptr) {
      pipeline.AddPass<TritonFusionNumericsVerifier>(
          *stream_exec, options.device_allocator, alias_info, mlir_context);
    }
  }

  return pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

absl::Status RunLayoutNormalizationPasses(
    HloModule* hlo_module, const AlgebraicSimplifierOptions& algsimp_options,
    const se::GpuComputeCapability& gpu_version,
    CompilationStats* compilation_stats) {
  HloPassPipeline layout_normalization_pipeline("layout normalization",
                                                compilation_stats);
  layout_normalization_pipeline.AddPass<ReshapeDecomposer>();
  layout_normalization_pipeline.AddPass<HloPassFix<MoveCopyToUsers>>();
  layout_normalization_pipeline.AddPass<LayoutNormalization>();
  // The LayoutAssignment pass may leave behind kCopy instructions which are
  // duplicate or NOPs, so remove them with algebraic simplification and CSE.
  layout_normalization_pipeline.AddPass<HloPassFix<GpuAlgebraicSimplifier>>(
      algsimp_options, gpu_version);
  // Layout normalization will create broadcasts that are not canonical.
  layout_normalization_pipeline.AddPass<BroadcastCanonicalizer>();
  // Layout normalization will create scatters that are not simplified and
  // also have unsorted update_window_dims.
  layout_normalization_pipeline.AddPass<ScatterSimplifier>(
      /*reorder_operand_dims_for_coalescing=*/true);
  return layout_normalization_pipeline
      .Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

absl::Status RunAsyncDotPasses(HloModule* hlo_module,
                               CompilationStats* compilation_stats) {
  tsl::profiler::TraceMe traceme("RunAsyncDotPasses");
  HloPassPipeline pipeline("async-wrapper", compilation_stats);
  const DebugOptions& debug_options = hlo_module->config().debug_options();
  if (debug_options.xla_gpu_async_dot()) {
    pipeline.AddPass<AsyncWrapper>([](HloInstruction* instruction) {
      // TODO(b/339654953): Use a better heuristic to determine whether a
      // `dot` operation should be wrapped in an async computation.
      if (IsCublasLtGemm(*instruction)) {
        return true;
      }
      if (instruction->called_computations().size() == 1 &&
          IsTritonFusedComputation(
              *instruction->called_computations().front())) {
        return true;
      }
      return false;
    });
  }
  return pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

bool IsFfiCustomCall(const HloInstruction* hlo, se::Platform::Id platform_id) {
  auto* custom_call = DynCast<HloCustomCallInstruction>(hlo);
  if (!custom_call || custom_call->api_version() !=
                          CustomCallApiVersion::API_VERSION_TYPED_FFI) {
    return false;
  }
  return ffi::FindHandler(custom_call->custom_call_target(),
                          platform_id->ToName())
      .ok();
}

absl::Status RunDynamicSliceFusionPasses(HloModule* hlo_module,
                                         se::Platform::Id platform_id,
                                         CompilationStats* compilation_stats) {
  const DebugOptions& opts = hlo_module->config().debug_options();

  // Always annotate dynamic slice operation with statically know offsets. We
  // rely on these annotations when running fusion dispatch pipeline to optimize
  // DS/DUS fusions that can be replaced by a more efficient copy operation.
  HloPassPipeline pipeline("dynamic-slice", compilation_stats);
  pipeline.AddPass<DynamicSliceAnnotator>(
      opts.xla_gpu_experimental_enable_dynamic_slice_table_offsets());

  if (opts.xla_gpu_enable_dynamic_slice_fusion()) {
    DynamicSliceFusionRewriterV2::Options opts;
    opts.predicate = [platform_id](const HloInstruction* instr) {
      return IsNonFusedCublasLtMatmul(*instr) ||
             IsFfiCustomCall(instr, platform_id);
    };
    pipeline.AddPass<DynamicSliceFusionRewriterV2>(platform_id,
                                                   std::move(opts));
  }

  ABSL_RETURN_IF_ERROR(
      pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
          .status());

  return absl::OkStatus();
}

// CollectivesScheduleLinearizer enforces a total ordering between collectives
// to work around divergence in executables introduced due to auto tuning,
// specifically the use of extra scratch space for convolutions. This
// function decides whether to apply this pass. If convolutions are present in
// the code and we are using "online" autotuning (i.e., not AOT) we need to
// use the pass, else we do not need to enable the pass.
bool RequiresCollectiveScheduleLinearizer(const HloModule* module,
                                          se::StreamExecutor* stream_exec) {
  if (stream_exec == nullptr ||
      module->config().debug_options().xla_gpu_autotune_level() == 0) {
    return false;
  }
  for (const HloComputation* comp : module->MakeNonfusionComputations()) {
    for (const HloInstruction* instruction : comp->instructions()) {
      if (IsCustomCallToDnnConvolution(*instruction) ||
          IsCudnnFusion(*instruction)) {
        return true;
      }
    }
  }
  // No convolution auto-tuning candidates found in the module.
  return false;
}

}  // namespace

absl::Status GpuCompiler::RunCollectiveScheduleLinearizerPasses(
    HloModule* hlo_module, se::StreamExecutor* stream_exec,
    CompilationStats* compilation_stats) {
  HloPassPipeline pipeline("collective-schedule-linearizer", compilation_stats);
  pipeline.AddPass<CollectivesScheduleLinearizer>(
      [stream_exec](const HloModule* module) {
        return RequiresCollectiveScheduleLinearizer(module, stream_exec);
      });
  return pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
      .status();
}

// Runs optimization passes on the given HLO module.
absl::Status GpuCompiler::OptimizeHloModule(
    HloModule* hlo_module, se::StreamExecutor* stream_exec,
    const CompileOptions& options, const GpuTopology& gpu_topology,
    const GpuAliasInfo* alias_info, CompilationStats* compilation_stats) {
  tsl::profiler::TraceMe traceme("OptimizeHloModule");
  TF_RET_CHECK(gpu_topology.has_gpu_target_config());
  const se::DeviceDescription& device_description =
      gpu_topology.gpu_target_config().device_description;

  ABSL_ASSIGN_OR_RETURN(BorrowedMlirContext borrowed_context,
                   mlir_context_pool_.GetOrCreate());
  mlir::MLIRContext* mlir_context = borrowed_context->get();

  CheckNotScheduled(hlo_module);
  LogDebugOptions(hlo_module);

  MaybeOwningThreadPool thread_pool = CreateMaybeOwningThreadPool(
      /*parallelism=*/hlo_module->config()
          .debug_options()
          .xla_gpu_force_compilation_parallelism(),
      /*default_thread_pool=*/options.thread_pool,
      /*default_parallelism=*/tsl::port::MaxParallelism());

  const se::GpuComputeCapability gpu_version =
      device_description.gpu_compute_capability();
  AlgebraicSimplifierOptions layout_insensitive_algsimp_opts =
      GetAlgebraicSimplifierOptions(AlgebraicSimplifierMode::kLayoutInsensitive,
                                    hlo_module->config().debug_options(),
                                    gpu_version.IsCuda());

  const HloHostDeviceTypeCallWrapper::Options host_device_type_options{
      /*set_backend_config_fn=*/SetHostDeviceType,
      /*clear_backend_config_device_type=*/ClearBackendConfigDeviceType,
  };
  HloPassContext pass_context;
  ABSL_RETURN_IF_ERROR(pass_context.Set(device_description));
  ABSL_RETURN_IF_ERROR(pass_context.Set(gpu_topology));
  ABSL_RETURN_IF_ERROR(pass_context.Set(host_device_type_options));
  ABSL_ASSIGN_OR_RETURN(
      HloPipelineProto pipeline_proto,
      GetDefaultCompilationPipeline(hlo_module->config(), pass_context));
  ABSL_RETURN_IF_ERROR(RunHloPassPipeline(hlo_module, pipeline_proto, pass_context,
                                     compilation_stats));

  {
    HloPassPipeline pipeline("host-compute", compilation_stats);
    pipeline.AddPass<HostComputeAsyncifier>(BackendConfigDeviceTypeIsHost);
    pipeline.AddPass<HostOffloadingPrepare>(
        HostOffloadingPrepare::Rewrite::kConvertToCustomCall);
    ABSL_RETURN_IF_ERROR(pipeline.Run(hlo_module).status());
  }

  // Dump the HLO module after SPMD partitioning. There should be no more Python
  // callbacks at this point.
  DumpHloModuleIfEnabled(*hlo_module, "after_spmd_partitioner");

  ABSL_RETURN_IF_ERROR(RunOptimizationPasses(
      *this, hlo_module, gpu_topology.gpu_target_config(),
      layout_insensitive_algsimp_opts, stream_exec,
      options.early_exit_with_layouts, compilation_stats));
  ABSL_RETURN_IF_ERROR(RunCollectiveOptimizationPasses(
      hlo_module, gpu_topology, layout_insensitive_algsimp_opts, gpu_version,
      pointer_size_, compilation_stats));

  // Run target-specific HLO optimization passes for convolution
  // canonicalization.
  ABSL_RETURN_IF_ERROR(OptimizeHloConvolutionCanonicalization(
      hlo_module, gpu_version,
      se::dnn::VersionInfo(
          gpu_topology.gpu_target_config().device_description.dnn_version()),
      device_description.runtime_version(), compilation_stats));

  ABSL_RETURN_IF_ERROR(RunLayoutAssignmentPasses(
      hlo_module, gpu_version, device_description, compilation_stats));
  if (options.early_exit_with_layouts) {
    return absl::OkStatus();
  }

  if (!hlo_module->config()
           .debug_options()
           .xla_gpu_disable_layout_normalization()) {
    ABSL_RETURN_IF_ERROR(RunLayoutNormalizationPasses(
        hlo_module,
        GetAlgebraicSimplifierOptions(
            AlgebraicSimplifierMode::kLayoutNormalization,
            hlo_module->config().debug_options(), gpu_version.IsCuda()),
        gpu_version, compilation_stats));
  } else {
    HloPassPipeline pipeline("copy-to-transpose", compilation_stats);
    pipeline.AddPass<ReshapeDecomposer>();
    pipeline.AddPass<HloPassFix<MoveCopyToUsers>>();
    pipeline.AddPass<CopyToTransposeRewriter>();
    ABSL_RETURN_IF_ERROR(
        pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
            .status());
  }

  // Run target-specific HLO optimization passes after layout assignment.
  ABSL_RETURN_IF_ERROR(OptimizeHloPostLayoutAssignment(
      hlo_module, stream_exec, options, gpu_topology, alias_info,
      thread_pool.get_mutable(), compilation_stats, mlir_context));

  // This is a "low effort, high impact" fusion that should be run first.
  ABSL_RETURN_IF_ERROR(RunDynamicSliceFusionPasses(
      hlo_module, /*platform_id=*/PlatformId(), compilation_stats));

  ABSL_RETURN_IF_ERROR(RunFusionPasses(
      hlo_module, gpu_topology.gpu_target_config(), thread_pool.get_mutable(),
      ShapeSizeBytesFunction(), alias_info, mlir_context, compilation_stats,
      &mlir_context_pool_));
  ABSL_RETURN_IF_ERROR(RunPostFusionPasses(
      hlo_module, device_description, alias_info, pointer_size_, options,
      gpu_topology, mlir_context, compilation_stats));
  ABSL_RETURN_IF_ERROR(RunAsyncCollectivesConversionPasses(hlo_module));
  ABSL_RETURN_IF_ERROR(RunPostFusionSimplificationPasses(
      hlo_module,
      GetAlgebraicSimplifierOptions(
          AlgebraicSimplifierMode::kPostFusionSimplification,
          hlo_module->config().debug_options(), gpu_version.IsCuda()),
      gpu_version, gpu_topology.gpu_target_config(), compilation_stats));

  ABSL_RETURN_IF_ERROR(RunPostFusionVerificationPasses(
      hlo_module, stream_exec, options, gpu_topology.gpu_target_config(),
      alias_info, mlir_context, compilation_stats));

  ABSL_RETURN_IF_ERROR(RunCollectiveScheduleLinearizerPasses(hlo_module, stream_exec,
                                                        compilation_stats));

  {
    HloPassPipeline pipeline("invariant-checkers", compilation_stats);
    if (hlo_module->config()
            .debug_options()
            .xla_detect_unstable_reductions_post_optimizations() !=
        DebugOptions::DETECTION_MODE_NONE) {
      pipeline.AddPass<UnstableReductionDetector>();
    }
    ABSL_RETURN_IF_ERROR(pipeline.Run(hlo_module).status());
  }

  ABSL_RETURN_IF_ERROR(RunAsyncDotPasses(hlo_module, compilation_stats));

  {
    HloPassPipeline pipeline("fusion-wrapper", compilation_stats);
    pipeline.AddPass<FusionWrapper>(
        gpu_topology.gpu_target_config().device_description);
    ABSL_RETURN_IF_ERROR(pipeline.Run(hlo_module).status());
  }

  DumpHloModuleIfEnabled(*hlo_module, "before_config_assignment");

  {
    HloPassPipeline pipeline("config-assigner", compilation_stats);
    ABSL_RETURN_IF_ERROR(AddConfigAssignerPass(
        &pipeline, hlo_module, gpu_version, options, thread_pool.get_mutable(),
        stream_exec, &gpu_topology.gpu_target_config(), alias_info,
        mlir_context, ShapeSizeBytesFunction(), options.key_value_store));

    ABSL_RETURN_IF_ERROR(pipeline.Run(hlo_module).status());
    mlir_context_pool_.Clear();
  }

  {
    // Fission backends rewrite each GEMM fusion in an isolated module, so
    // sibling GEMMs that shared a prologue come back with identical copies of
    // it. Fused computations are skipped: their tiling is already assigned.
    HloPassPipeline pipeline("post-config-assignment-cse", compilation_stats);
    pipeline.AddPass<HloCSE>(
        /*is_layout_sensitive=*/true, /*ignore_control_dependencies=*/false,
        /*should_eliminate_computation=*/
        [](const HloComputation* computation) {
          return !computation->IsFusionComputation();
        },
        /*should_eliminate_instruction=*/
        [](const HloInstruction* instruction) {
          return HloPredicateIsOp<HloOpcode::kFusion, HloOpcode::kBitcast,
                                  HloOpcode::kGetTupleElement>(instruction) &&
                 HloCSE::ShouldEliminateInstruction(instruction);
        });
    ABSL_RETURN_IF_ERROR(pipeline.Run(hlo_module).status());
  }

  {
    HloPassPipeline pipeline("propagate-call-metadata", compilation_stats);
    pipeline.AddPass<PropagateCallMetadata>();
    ABSL_RETURN_IF_ERROR(pipeline.Run(hlo_module).status());
  }

  return absl::OkStatus();
}  // NOLINT(readability/fn_size)

absl::Status GpuCompiler::RunPreSchedulingCopyInsertion(
    HloModule& hlo_module, const se::DeviceDescription& device_description,
    const GpuAliasInfo* alias_info) {
  // In some cases, we have to place the result of an instruction in a temporary
  // buffer. For instance, the buffer that holds an external parameter is
  // assumed immutable at this point, and should not be reused for output

  // Therefore, in that case, we set the output to be a copy of the parameter.
  HloPassPipeline pipeline("pre-scheduling-copy-insertion");
  HloVerifierOpts opts = EnableGPULayoutChecks(HloVerifierOpts{});
  auto verifier_metadata =
      std::make_unique<CpuGpuVerifierMetadata>(std::move(opts));
  pipeline.AddInvariantCheckerDebug<HloVerifier>(std::move(verifier_metadata),
                                                 "hlo verifier (debug)");

  // Copy insertion should be performed immediately before IR emission to avoid
  // inserting unnecessary copies (later pass adds an instruction which
  // materializes the value) or missing a necessary copy (later pass removes an
  // instruction which materializes the value). DCE must be run immediately
  // before (and sometime after) copy insertion, to avoid dead code from
  // interfering with the rewrites.
  pipeline.AddPass<HloDCE>();
  if (hlo_module.config().alias_passthrough_params()) {
    pipeline.AddPass<AliasPassthroughParams>();
  }
  pipeline.AddPass<LoopScheduleLinearizer>(alias_info);

  pipeline.AddPass<CopyInsertion>(alias_info);

  pipeline.AddPass<ConstantFillCopyRewriter>();
  pipeline.AddPass<CopyFusion>(device_description);
  pipeline.AddPass<SanitizeConstantNames>();

  // Computations wrapped by the stream-annotation async wrappers run on the
  // parallel execution thread. Copy insertion is required for correctness
  // there too (e.g. in-place loop-carried updates in while loops need copies
  // or ordering edges), so run the pipeline on both threads.
  return pipeline
      .Run(&hlo_module, {HloInstruction::kMainExecutionThread,
                         HloInstruction::kParallelExecutionThread})
      .status();
}

namespace {
void AddGemmRewriterPasses(HloPassPipeline& pipeline,
                           const DebugOptions& debug_options,
                           const se::GpuComputeCapability gpu_version,
                           const se::SemanticVersion& toolkit_version,
                           const se::dnn::VersionInfo& cudnn_version,
                           std::function<Decision(const HloInstruction*)>
                               is_supported_by_cudnn_fusion) {
  // Adding bias to GEMMs is helpful for skipping kernel launches for `add`
  // operations. However, the bias term can add dependencies between the GEMMs
  // that could otherwise be parallelized. Because of this, we disable bias
  // addition when async dot is enabled.
  GemmRewriterOptions::BiasMode bias_mode =
      GemmRewriterOptions::BiasMode::kBias;
  if (debug_options.xla_gpu_async_dot()) {
    bias_mode = GemmRewriterOptions::BiasMode::kNoBias;
  }

  // Decompose FP8xN dot algorithms into F8E4M3FN dots before the FP8
  // GemmRewriter lowers them to cuBLASLt (see b/576656261 for Triton lowering
  // and b/576655907 for cuDNN fusion).
  pipeline.AddPass<DotAlgorithmRewriter>(gpu_version, /*fp8xn_only=*/true);

  GemmRewriterOptions fp8_options{GemmRewriterOptions::DType::kFp8Only,
                                  bias_mode};
  pipeline.AddPass<GemmRewriter>(gpu_version, toolkit_version, fp8_options,
                                 cudnn_version, is_supported_by_cudnn_fusion);

  // Rewrite dots with the algorithms that cannot be handled by cublas directly.
  // I.e. transform single dot into a chain of dots with the default algorithm
  // that cublas can handle. These dots were inlined by the CallInliner pass
  // above.
  pipeline.AddPass<DotAlgorithmRewriter>(gpu_version);

  if (!debug_options.xla_gpu_experimental_disable_binary_libraries()) {
    pipeline.AddPass<CublasPadForGemms>(gpu_version);
    // Padding a gemm operand that's a constant results in pad(constant). Run
    // constant-folding to simplify this into a new constant.
    pipeline.AddPass<HloConstantFolding>();
  }

  pipeline.AddPass<GemmRewriter>(
      gpu_version, toolkit_version,
      GemmRewriterOptions{GemmRewriterOptions::DType::kNonFp8Only, bias_mode},
      cudnn_version, std::move(is_supported_by_cudnn_fusion));
}
}  // namespace

absl::Status GpuCompiler::OptimizeHloPostLayoutAssignment(
    HloModule* hlo_module, se::StreamExecutor* stream_exec,
    const CompileOptions& options, const GpuTopology& gpu_topology,
    const GpuAliasInfo* alias_info, tsl::thread::ThreadPool* thread_pool,
    CompilationStats* compilation_stats, mlir::MLIRContext* mlir_context) {
  // Constants:
  const DebugOptions& debug_options = hlo_module->config().debug_options();
  const GpuTargetConfig& gpu_target_config = gpu_topology.gpu_target_config();
  const se::GpuComputeCapability gpu_version =
      gpu_target_config.device_description.gpu_compute_capability();
  const AlgebraicSimplifierOptions simplifier_options =
      GetAlgebraicSimplifierOptions(
          AlgebraicSimplifierMode::kPostLayoutAssignment,
          hlo_module->config().debug_options(), gpu_version.IsCuda());
  // Lambdas and related constants:
  const GpuFloatSupport bf16_support(gpu_version, BF16);
  const GpuFloatSupport f8e5m2_support(gpu_version, F8E5M2, F16);
  const GpuFloatSupport f8e4m3_support(gpu_version, F8E4M3, F16);
  const GpuFloatSupport f8e4m3fn_support(gpu_version, F8E4M3FN, F16);
  const FloatSupport f8e4m3b11fnuz_support(F8E4M3B11FNUZ, F16);
  const GpuFloatSupport f8e5m2fnuz_support(gpu_version, F8E5M2FNUZ, F16);
  const GpuFloatSupport f8e4m3fnuz_support(gpu_version, F8E4M3FNUZ, F16);
  const GpuFloatSupport f8e3m4_support(gpu_version, F8E3M4, F16);
  const GpuFloatSupport s4_support(gpu_version, S4, S8);
  const GpuFloatSupport u4_support(gpu_version, U4, U8);
  const GpuFloatSupport f4e2m1fn_support(gpu_version, F4E2M1FN, F16);
  const GpuFloatSupport f8e8m0fnu_support(gpu_version, F8E8M0FNU, F32);
  const GpuFloatSupport f8e5m3fnu_support(gpu_version, F8E5M3FNU, F32);
  auto add_float_normalization = [&](HloPassPipeline& pipeline) {
    auto& sub_pipeline =
        pipeline.AddPass<HloPassPipeline>("float_normalization");
    sub_pipeline.AddPass<FloatNormalization>(&bf16_support);
    sub_pipeline.AddPass<FloatNormalization>(&f8e5m2_support);
    sub_pipeline.AddPass<FloatNormalization>(&f8e4m3_support);
    sub_pipeline.AddPass<FloatNormalization>(&f8e4m3fn_support);
    sub_pipeline.AddPass<FloatNormalization>(&f8e4m3b11fnuz_support);
    sub_pipeline.AddPass<FloatNormalization>(&f8e5m2fnuz_support);
    sub_pipeline.AddPass<FloatNormalization>(&f8e4m3fnuz_support);
    sub_pipeline.AddPass<FloatNormalization>(&f8e3m4_support);
    sub_pipeline.AddPass<FloatNormalization>(&s4_support);
    sub_pipeline.AddPass<FloatNormalization>(&u4_support);
    sub_pipeline.AddPass<FloatNormalization>(&f4e2m1fn_support);
    sub_pipeline.AddPass<FloatNormalization>(&f8e8m0fnu_support);
    sub_pipeline.AddPass<FloatNormalization>(&f8e5m3fnu_support);
    // Remove `f32 -> bf16 -> f32` casts inserted by bf16 normalization.
    if (debug_options.xla_allow_excess_precision()) {
      sub_pipeline.AddPass<SimplifyFPConversions>();
    }
  };

  {
    HloPassPipeline pipeline("hlo normalization", compilation_stats);

    // The LayoutAssignment pass may leave behind kCopy instructions which are
    // duplicate or NOPs, so remove them with algebraic simplification and CSE.
    pipeline.AddPass<HloPassFix<GpuAlgebraicSimplifier>>(simplifier_options,
                                                         gpu_version);

    // Expand bitcast-converts which are not bitcasts remaining after algebraic
    // simplification.
    pipeline.AddPass<BitcastDtypesExpander>();

    // GemmRewriter assumes that all transposes are folded into gemms, but,
    // since commit 7d529df, this is not always true at this point.
    // Therefore, rerun transpose folding. Convolution layouts are already
    // assigned at this point, so do not fold into convolutions.
    pipeline.AddPass<GpuTransposeFolding>(gpu_version,
                                          /*fold_into_convolutions=*/false);

    pipeline.AddPass<ReshapeDecomposer>();
    pipeline.AddPass<ReduceDecomposer>([&](const HloInstruction* r) {
      return IsReductionFromOrToContiguousDimensions(
          *r, gpu_target_config.device_description);
    });
    // ReshapeDecomposer and ReduceDecomposer insert layout-changing copies as
    // they are shared with CPU; GPU passes expect them to be rewritten, so
    // rewrite them here.
    pipeline.AddPass<CopyToTransposeRewriter>();

    // Rewrite GEMMs into custom calls.
    se::GpuComputeCapability gpu_version =
        gpu_target_config.device_description.gpu_compute_capability();
    pipeline.AddPass<AlgorithmChecker>(gpu_version);

    if (IsTritonGemmEnabled(debug_options, gpu_version)) {
      pipeline.AddPass<DotDimensionNormalizer>(
          /*normalize_noncontracting_dimensions=*/false);
      pipeline.AddPass<SplitkRewriter>(gpu_target_config.device_description);
      pipeline.AddPass<GemmFusion>(gpu_target_config.device_description);
      pipeline.AddPass<GemmFusionSwapOperands>();
    }

    // GemmFusion wraps every supported kScaledDot for the autotuner; decompose
    // the ones it could not tile into kDot.
    pipeline.AddPass<ScaledDotRewriter>();

    // Rewrite GEMMs into custom calls.
    AddGemmRewriterPasses(
        pipeline, debug_options, gpu_version,
        gpu_target_config.device_description.runtime_version(),
        se::dnn::VersionInfo(
            gpu_target_config.device_description.dnn_version()),
        [this, &gpu_target_config, stream_exec](const HloInstruction* r) {
          return IsRaggedDotSupportedByCuDnn(r, gpu_target_config, stream_exec);
        });

    // Rewrite GEMMs with broadcasted inputs as strided GEMMs.
    pipeline.AddPass<GemmBroadcastFoldingRewriter>();

    // GemmRewriter pins "__cublas$lt$matmul" output layouts to {n-1,...,1,0},
    // which can leave a downstream reshape no longer bitcast-compatible.
    // Decompose any such reshape so the ReshapeIsBitcast invariant holds.
    pipeline.AddPass<ReshapeDecomposer>();
    if (debug_options.xla_gpu_disable_layout_normalization()) {
      pipeline.AddPass<CopyToTransposeRewriter>();
    } else {
      pipeline.AddPass<LayoutNormalization>();
      // Remove any redundant operations (such as bitcasts) introduced by
      // layout normalization.
      pipeline.AddPass<HloPassFix<GpuAlgebraicSimplifier>>(simplifier_options,
                                                           gpu_version);
      // Layout normalization will create scatters that are not simplified and
      // also have unsorted update_window_dims.
      pipeline.AddPass<ScatterSimplifier>(
          /*reorder_operand_dims_for_coalescing=*/true);
    }
    pipeline.AddPass<BroadcastCanonicalizer>();
    pipeline.AddPass<ReductionDegenerateDimRemover>();
    if (!debug_options.xla_gpu_disable_layout_normalization()) {
      pipeline.AddPass<ReductionLayoutNormalizer>();
    }
    // Run Softmax fusion before ReductionDimensionGrouper, as grouping
    // reduction dimensions makes matching the softmax pattern harder.
    if (IsTritonEnabled(gpu_version)) {
      pipeline.AddPass<HloPassFix<GpuAlgebraicSimplifier>>(simplifier_options,
                                                           gpu_version);
      pipeline.AddPass<HloCSE>(/*is_layout_sensitive=*/true);
      pipeline.AddPass<HloConstantFolding>();
      pipeline.AddPass<HloDCE>();
      pipeline.AddPass<SoftmaxRewriterTriton>(
          gpu_target_config.device_description, ShapeSizeBytesFunction(),
          alias_info, mlir_context,
          /*only_fuse_if_profitable=*/true, thread_pool, &mlir_context_pool_);
      pipeline.AddPass<ScanRewriterTriton>(gpu_target_config.device_description,
                                           ShapeSizeBytesFunction(),
                                           mlir_context);
    }

    int64_t rw_length = debug_options.xla_reduce_window_rewrite_base_length();
    pipeline.AddPass<HloPassFix<AssociativeScanRewriter>>(rw_length);
    if (rw_length != 0) {
      pipeline.AddPass<HloPassFix<ReduceWindowRewriter>>(rw_length);
      pipeline.AddPass<ReduceWindowResizer>();
    }
    pipeline.AddPass<ScanExpander>();

    // AssociativeScanRewriter generates call instructions for scan bodies and
    // the emitter cannot compute indexing maps for the Call opcode. Inline the
    // calls so the emitter can compute indexing maps.
    pipeline.AddPass<CallInliner>();

    pipeline.AddPass<ReductionDimensionGrouper>();
    pipeline.AddPass<HloPassFix<ReductionSplitter>>(
        gpu_target_config.device_description,
        /*ignore_small_reduce_dims=*/false);
    pipeline.AddPass<HloPassFix<TreeReductionRewriter>>(
        gpu_target_config.device_description);
    // Normalization passes might have introduced s4 tensors without bit width
    // annotations, this pass will add the annotations.
    pipeline.AddPass<SubByteNormalization>(
        SubByteNormalization::SET_ELEMENT_SIZE);
    if (gpu_version.IsCuda() || stream_exec != nullptr) {
      pipeline.AddPass<EstimateCubSortScratchSize>(
          gpu_target_config.platform_name, gpu_version);
    }
    pipeline.AddPass<EstimateCubScanScratchSize>(
        gpu_target_config.platform_name);
    ABSL_RETURN_IF_ERROR(
        pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
            .status());
  }

  HloPassPipeline pipeline("post-layout_assignment", compilation_stats);
  HloVerifierOpts verifier_opts = HloVerifierOpts{}
                                      .VerifyBroadcastDimensionsOrder()
                                      .VerifyReshapeIsBitcast();
  verifier_opts = EnableGPULayoutChecks(std::move(verifier_opts));
  AddHloVerifier(&pipeline, std::move(verifier_opts), /*debug_only=*/true);

  pipeline.AddPass<SubByteCollectiveNormalization>();

  // Triton compilation needs normalized operations on bf16 (i.e. converted to
  // f32).
  add_float_normalization(pipeline);

  // Rewrite GEMMs with broadcasted inputs as strided GEMMs.
  pipeline.AddPass<GemmBroadcastFoldingRewriter>();

  // GemmRewriter pins "__cublas$lt$matmul" output layouts to {n-1,...,1,0},
  // which can leave a downstream reshape no longer bitcast-compatible.
  // Decompose any such reshape so the ReshapeIsBitcast invariant holds.
  pipeline.AddPass<ReshapeDecomposer>();
  if (debug_options.xla_gpu_disable_layout_normalization()) {
    pipeline.AddPass<CopyToTransposeRewriter>();
  } else {
    pipeline.AddPass<LayoutNormalization>();
    // Layout normalization will create scatters that are not simplified and
    // also have unsorted update_window_dims.
    pipeline.AddPass<ScatterSimplifier>(
        /*reorder_operand_dims_for_coalescing=*/true);
  }

  // Verify the host memory space before the host offloader pass
  auto verifier_metadata = std::make_unique<CpuGpuVerifierMetadata>(
      HloVerifierOpts{}.VerifyNoHostMemorySpace());
  pipeline.AddPass<HloVerifier>(std::move(verifier_metadata));

  pipeline.AddPass<HostOffloader>(alias_info);

  // Clean up new_tuple described above.
  pipeline.AddPass<TupleSimplifier>();

  // The LayoutAssignment pass may leave behind kCopy instructions which are
  // duplicate or NOPs, so remove them with algebraic simplification and CSE.
  pipeline.AddPass<HloPassFix<GpuAlgebraicSimplifier>>(simplifier_options,
                                                       gpu_version);

  if (debug_options.xla_allow_excess_precision()) {
    // This pass cleans up chains of compiler-generated converts
    // (i.e. f32 -> bf16 -> f32) that have been produced by the algebraic
    // simplifier by rearranging ops (i.e. by pushing broadcasts towards the
    // root).
    pipeline.AddPass<SimplifyFPConversions>();
  }

  {
    // Because of an issue with JAX remat and `SimplifyFPConversions` (see PR:
    // https://github.com/jax-ml/jax/pull/22244), we can only eliminate the
    // no-op reduce-precision operations after the last call to
    // `SimplifyFPConversions`. We are creating a sub-pipeline here because that
    // allows us to test this order in a unit test.
    HloPassPipeline& remove_no_op_reduce_precision_pipeline =
        pipeline.AddPass<HloPassPipeline>(
            "remove-no-op-reduce-precision-algebraic-simplifier");
    AlgebraicSimplifierOptions options = GetAlgebraicSimplifierOptions(
        AlgebraicSimplifierMode::kAfterSimplifyFPConversions, debug_options,
        gpu_version.IsCuda());
    remove_no_op_reduce_precision_pipeline
        .AddPass<HloPassFix<GpuAlgebraicSimplifier>>(options, gpu_version);
  }

  pipeline.AddPass<HloCSE>(/*is_layout_sensitive=*/true);

  pipeline.AddPass<HostMemoryTransferAsyncifier>(
      static_cast<int64_t>(stream_executor::MemorySpace::kHost));

  if constexpr (!tsl::kIsDebugBuild) {
    // Verify the module in non-debug builds. For debug builds, the verifier
    // already runs after every pass.
    HloVerifierOpts opts = HloVerifierOpts{}
                               .VerifyBroadcastDimensionsOrder()
                               .VerifyReshapeIsBitcast();
    opts = EnableGPULayoutChecks(std::move(opts));
    pipeline.AddPass<HloVerifier>(CreateGpuVerifierMetadata(std::move(opts)),
                                  "end-of-post-layout_assignment");
  }

  ABSL_RETURN_IF_ERROR(
      pipeline.Run(hlo_module, {HloInstruction::kMainExecutionThread})
          .status());
  return absl::OkStatus();
}

namespace {
// Turns each symmetric mode option into the private mode and a list entry.
void ConsolidateSymmetricMemoryOptions(DebugOptions& opts) {
  auto consolidate_mode = [&](DebugOptions::CollectivesMode mode,
                              void (DebugOptions::*set_mode)(
                                  DebugOptions::CollectivesMode),
                              DebugOptions::CollectiveOpType collective) {
    // The symmetric mode runs one sided transfers, kept for backward
    // compatibility of AOT executables. The private mode calls NCCL,
    // and the added filter puts the collective on symmetric memory.
    if (mode == DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY) {
      (opts.*set_mode)(DebugOptions::COLLECTIVES_PRIVATE_MEMORY);
      opts.add_xla_gpu_use_symmetric_memory_for_collectives()->set_collective(
          collective);
    }
  };
  consolidate_mode(opts.xla_gpu_all_gather_mode(),
                   &DebugOptions::set_xla_gpu_all_gather_mode,
                   DebugOptions::ALLGATHER);
  consolidate_mode(opts.xla_gpu_collective_permute_mode(),
                   &DebugOptions::set_xla_gpu_collective_permute_mode,
                   DebugOptions::COLLECTIVEPERMUTE);
  consolidate_mode(opts.xla_gpu_ragged_all_to_all_mode(),
                   &DebugOptions::set_xla_gpu_ragged_all_to_all_mode,
                   DebugOptions::RAGGEDALLTOALL);
}
}  // namespace

absl::StatusOr<std::unique_ptr<HloModule>> GpuCompiler::RunHloPasses(
    std::unique_ptr<HloModule> module, se::StreamExecutor* stream_exec,
    const CompileOptions& options) {
  ConsolidateSymmetricMemoryOptions(
      module->mutable_config().mutable_debug_options());
  const DebugOptions debug_opts = module->config().debug_options();
  ABSL_RETURN_IF_ERROR(LoadAutotuneResultsFromFile(debug_opts));

  std::unique_ptr<CompilationStats> compilation_stats;

  if (debug_opts.xla_gpu_print_compilation_stats()) {
    compilation_stats = CompilationStats::MakeStats();
  } else {
    compilation_stats = CompilationStats::MakeNoopStats();
  }
  ABSL_ASSIGN_OR_RETURN(GpuTopology gpu_topology,
                   InferGpuTopology(module->config(), stream_exec, options,
                                    debug_opts, platform_id_));
  if (gpu_topology.slice_size() > 0) {
    module->mutable_config().set_partition_size(gpu_topology.slice_size());
  }
  if (debug_opts.xla_enable_hlo_modules_upload()) {
    MaybeUploadUnoptimizedGpuSymbols(
        module.get(), gpu_topology.gpu_target_config().ToProto());
  }
  DumpHloConfigIfEnabled(*module);
  // We dump the post-optimization HLO in RunBackend so no need to dump it here.
  XLA_SCOPED_LOGGING_TIMER_IF(
      absl::StrCat("GpuCompiler::RunHloPasses for ", module->name()),
      debug_opts.xla_enable_scoped_logging_timers());
  uint64_t start_usecs = tsl::Env::Default()->NowMicros();
  tsl::profiler::TraceMe activity(
      [&] { return absl::StrCat("HLO Transforms:", module->name()); },
      tsl::profiler::TraceMeLevel::kInfo);

  const se::DeviceDescription& device_description =
      gpu_topology.gpu_target_config().device_description;
  std::unique_ptr<GpuAliasInfo> alias_info = GetAliasInfo(device_description);
  ABSL_RETURN_IF_ERROR(OptimizeHloModule(module.get(), stream_exec, options,
                                    gpu_topology, alias_info.get(),
                                    compilation_stats.get()));
  if (options.early_exit_with_layouts) {
    return std::move(module);
  }

  ABSL_RETURN_IF_ERROR(RunPreSchedulingCopyInsertion(*module, device_description,
                                                alias_info.get()));

  uint64_t end_usecs = tsl::Env::Default()->NowMicros();

  // This won't record values for calls that error out (because if they error
  // out we have no way of telling how far through the process we got).
  RecordHloPassesDuration(end_usecs - start_usecs);

  DumpHloModuleMetadataIfEnabled(module.get());

  if (stream_exec != nullptr) {
    ABSL_RETURN_IF_ERROR(SerializeAutotuneResultsToFile(debug_opts));
  }

  if (DumpingEnabledForHloModule(*module)) {
    ABSL_ASSIGN_OR_RETURN(
        std::string autotune_results,
        AutotunerCache::SerializeAutotuneResults(/*as_textproto=*/true));
    DumpToFileInDirOrStdout(*module, "", "autotune_results.pbtxt",
                            autotune_results);
  }

  compilation_stats->CompilationReport();

  return std::move(module);
}

namespace {

void GpuCollectiveBufferAnalysis(
    HloModule* module, const HloAliasAnalysis& alias_analysis,
    std::function<void(HloInstruction*, const ShapeIndex&)> add_index_to_copy) {
  const auto& opts = module->config().debug_options();
  VLOG(2) << "Running unified GPU Custom Buffer Analysis for collective memory "
             "spaces";

  for (const HloBuffer& buffer : alias_analysis.buffers()) {
    // Entry inputs or constants contained in this buffer
    absl::InlinedVector<const HloValue*, 2> entry_input_values;
    // Values in this buffer that flow out of the module
    absl::InlinedVector<const HloValue*, 2> live_out_values;
    bool used_by_collective = false;
    bool defined_by_collective = false;
    // Analyze all values sharing this Hlo Buffer
    for (const HloValue* value : buffer.values()) {
      HloInstruction* def = value->defining_instruction();

      // Track if this buffer hosts an Entry Parameter or a Constant
      if ((def->opcode() == HloOpcode::kParameter &&
           def->parent()->IsEntryComputation()) ||
          def->opcode() == HloOpcode::kConstant) {
        entry_input_values.push_back(value);
      }

      // Check if this buffer value is used by an op which requires collective
      // input memory space.
      for (const HloUse& use : value->GetUses()) {
        if (RequiresCollectiveInput(use, opts)) {
          used_by_collective = true;
          break;
        }
      }

      // Track if this buffer flows directly out of the module
      if (value->live_out_of_module()) {
        live_out_values.push_back(value);
      }

      if (RequiresCollectiveOutput(*value, opts)) {
        defined_by_collective = true;
      }
    }

    if (VLOG_IS_ON(5)) {
      std::string buf = absl::StrCat("HloBuffer: ", buffer.ToString(), "\n");
      for (const HloValue* v : entry_input_values) {
        absl::StrAppend(&buf, "  entry_input_value: ", v->ToShortString(),
                        "\n");
      }
      for (const HloValue* v : live_out_values) {
        absl::StrAppend(&buf, "  live_out_value: ", v->ToShortString(), "\n");
      }
      absl::StrAppend(&buf, "  used_by_collective: ", used_by_collective, "\n");
      absl::StrAppend(&buf, "  defined_by_collective: ", defined_by_collective);
      VLOG(5) << buf;
    }

    bool is_hlo_buffer_s1 = used_by_collective || defined_by_collective;

    // Special Copy Insertion Case A: Entry input
    if (is_hlo_buffer_s1 && !entry_input_values.empty()) {
      for (const HloValue* input_value : entry_input_values) {
        VLOG(2) << "Special Copy Insertion Case A: Entry input "
                << input_value->ToShortString()
                << " is associated with S1 HloBuffer. Inserting copy.";
        add_index_to_copy(input_value->defining_instruction(),
                          input_value->defining_index());
      }
    }

    // Special Copy Insertion Case B: Entry output
    if (is_hlo_buffer_s1 && !live_out_values.empty()) {
      for (const HloValue* live_out_value : live_out_values) {
        VLOG(2) << "Special Copy Insertion Case B: Live-out value is "
                << "associated with S1 HloBuffer. Searching for entry-level "
                   "ROOT position for "
                << live_out_value->ToShortString();

        bool marked_for_copy = false;
        for (const HloPosition& pos : live_out_value->positions()) {
          if (pos.instruction->parent()->IsEntryComputation() &&
              pos.instruction->IsRoot()) {
            // If the ROOT is already a copy, it serves as the isolation
            // barrier. Do not insert a redundant copy(copy) chain.
            if (pos.instruction->opcode() == HloOpcode::kCopy) {
              VLOG(2) << "Skipping ENTRY ROOT copy insertion because it is "
                         "already a copy instruction: "
                      << pos.instruction->name();
              marked_for_copy = true;
              continue;
            }

            VLOG(2) << "Marking ENTRY ROOT instruction for S1 output copy: "
                    << pos.instruction->name() << " at index "
                    << pos.index.ToString();
            add_index_to_copy(pos.instruction, pos.index);
            marked_for_copy = true;
          }
        }

        if (!marked_for_copy) {
          LOG(WARNING) << "Special Copy Insertion Case B: Could not find "
                          "entry-level ROOT position for S1 live-out value "
                       << live_out_value->ToShortString() << " in buffer "
                       << buffer.id();
        }
      }
    }
  }
}

absl::Status RunPostSchedulingCopyInsertion(HloModule* module,
                                            const GpuAliasInfo* alias_info) {
  // We run a separate pass of copy elision here because the sequential ordering
  // from the HLO schedule potentially allows for more copies to be eliminated.
  CopyInsertion copy_insertion(alias_info);
  ABSL_RETURN_IF_ERROR(copy_insertion.RemoveUnnecessaryCopies(module));
  ABSL_RETURN_IF_ERROR(HloDCE().Run(module).status());

  // Stash away the schedule during copy insertion, to avoid validation failures
  // while the module is in flux.
  HloSchedule saved_schedule = module->schedule();
  module->clear_schedule();

  // RemoveUnnecessaryCopies only considers interference when determining
  // whether it is legal to remove a copy. However, copies in the graph may be
  // necessary for other reason such as preventing a constant from being live
  // out of the graph. So run AddSpecialCaseCopies to re-insert these copies.
  // Use GpuCollectiveBufferAnalysis to insert required copies for collective
  // memory space buffers.
  ABSL_RETURN_IF_ERROR(copy_insertion.CopyInsertion::AddSpecialCaseCopies(
      module, /*execution_threads=*/{},
      /*custom_buffer_analysis=*/
      [](HloModule* mod, const HloAliasAnalysis& alias_analysis,
         std::function<void(HloInstruction*, const ShapeIndex&)>
             add_index_to_copy) {
        GpuCollectiveBufferAnalysis(mod, alias_analysis, add_index_to_copy);
      }));

  ABSL_RETURN_IF_ERROR(HloDCE().Run(module).status());

  // The passes above can add and remove copies, update the schedule to
  // account for these transformations. Newly added instructions will be
  // placed ASAP in the schedule.

  // Update and restore the schedule. The saved schedule has a reference to the
  // updated HLO module. The saved schedule needs to be updated before restoring
  // it to the module to avoid validation failures.
  ABSL_RETURN_IF_ERROR(saved_schedule.Update());
  ABSL_RETURN_IF_ERROR(module->set_schedule(std::move(saved_schedule)));

  return absl::OkStatus();
}

}  // namespace

using OutputInfoMap =
    absl::flat_hash_map<ShapeIndex, GpuExecutable::OutputInfo>;

static void NullDiagnosticHandler(const llvm::DiagnosticInfo* diag_info,
                                  void* context) {
  std::string error_string;
  llvm::raw_string_ostream string_printer(error_string);
  llvm::DiagnosticPrinterRawOStream diagnostic_printer(string_printer);
  diag_info->print(diagnostic_printer);

  VLOG(5) << error_string;
}

absl::StatusOr<GpuCompiler::BackendCompileResult>
GpuCompiler::CompileSingleModule(
    const HloModuleConfig& module_config,
    const stream_executor::DeviceDescription& device_description,
    const HloModule* debug_module, llvm::Module* llvm_module,
    absl::optional_ref<const GpuKernelSpec> spec,
    absl::string_view kernel_fingerprint, bool relocatable,
    std::optional<int> shard_number) {
  tsl::profiler::TraceMe traceme("CompileSingleModule");
  const DebugOptions& debug_options = module_config.debug_options();
  {
    // This may print multiple lines per HLO compilation because of the
    // parallelized compilation of LLVM modules.
    XLA_SCOPED_LOGGING_TIMER_IF(
        absl::StrCat(
            "GpuCompiler::RunBackend - Running LLVM verifier for ",
            (debug_module != nullptr ? debug_module->name() : "(unknown)")),
        VLOG_IS_ON(4) && debug_options.xla_enable_scoped_logging_timers());

    llvm_module->getContext().setDiagnosticHandlerCallBack(
        NullDiagnosticHandler, nullptr);

    std::string err;
    llvm::raw_string_ostream err_stream(err);

    // verifyModule() returns true if the module is broken.
    TF_RET_CHECK(!llvm::verifyModule(*llvm_module, &err_stream))
        << "Invalid LLVM IR before optimizations:\n"
        << err_stream.str()
        << "\nThis probably indicates a bug in the HLO -> LLVM IR "
           "lowering. Rerun with --xla_dump_to to get the IR"
        << (debug_module
                ? absl::StrCat(" and looks for files with name containing: *",
                               FilenameFor(*debug_module, "", ""), "*")
                : ".");
  }

  const std::string debug_name = debug_module ? debug_module->name() : "";
  XlaScopedFatalErrorHandler fatal_error_handler([&debug_name](
                                                     absl::string_view reason) {
    LOG(ERROR) << "LLVM Fatal Error while compiling target binary for module: "
               << debug_name << " Reason: " << reason;
  });

  ABSL_ASSIGN_OR_RETURN(
      BackendCompileResult result,
      CompileTargetBinary(module_config, llvm_module, kernel_fingerprint,
                          device_description, relocatable, debug_module,
                          shard_number));

  bool dumping_enabled = DumpingEnabledForHloModule(
      debug_module ? debug_module->name() : "", debug_options);
  if (dumping_enabled && !debug_module) {
    LOG(ERROR) << "Dumping is not implemented since the file name cannot be "
                  "inferred. Please implement (potentially MLIR) module -> "
                  "filename heuristic.";
    dumping_enabled = false;
  }

  if (dumping_enabled && DumpingEnabledForEmitter("llvm", debug_options)) {
    llvm_ir::DumpIrIfEnabled(
        *debug_module, *llvm_module,
        /*optimized=*/true,
        shard_number.has_value() ? std::to_string(*shard_number) : "");
  }

  CallUserPostOptimizationHook(*llvm_module);

  if (!result.asm_text.empty()) {
    ABSL_ASSIGN_OR_RETURN(absl::string_view asm_extension, AsmFileExtension());
    if (dumping_enabled &&
        DumpingEnabledForEmitter(asm_extension, debug_options)) {
      absl::string_view asm_text = result.asm_text;
      std::string asm_storage;
      if (spec.has_value()) {
        std::string result_str;
        tsl::protobuf::TextFormat::Printer printer;
        printer.SetSingleLineMode(true);

        ABSL_ASSIGN_OR_RETURN(GpuKernelSpecProto proto, spec->ToProto());
        if (!printer.PrintToString(proto, &result_str)) {
          return absl::InternalError("Failed to serialize GPU kernel spec.");
        }

        asm_storage = absl::StrCat(
            "// Fingerprint: ", absl::CEscape(kernel_fingerprint), "\n",
            "// GpuKernelSpec: ", result_str, "\n", result.asm_text);
        asm_text = asm_storage;
      }
      DumpToFileInDirOrStdout(
          *debug_module, "",
          shard_number.has_value()
              ? absl::StrCat(*shard_number, ".", asm_extension)
              : asm_extension,
          asm_text);
    }

    absl::MutexLock lock(user_asm_hook_m_);
    if (user_asm_hook_) {
      user_asm_hook_(result.asm_text);
    }
  }

  return result;
}

namespace {
absl::StatusOr<xla::cpu::CompilationResultProto> GetCpuCompilationResult(
    const HloModuleProto& hlo_proto,
    xla::cpu::TargetMachineOptions cpu_target_machine_options) {
  xla::cpu::NanoRtClient client(xla::SetHostOffloadingHloModuleConfig);
  XlaComputation computation(hlo_proto);
  Compiler::CompileOptions cpu_compile_options;
  cpu_compile_options.cpu_target_config.emplace(
      std::move(cpu_target_machine_options));

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<xla::cpu::NanoRtExecutable> executable,
                   client.Compile(computation));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CompiledModule> result,
                   client.Export(executable.get()));
  xla::cpu::CpuAotCompilationResult* cpu_aot_compilation_result =
      absl::down_cast<cpu::CpuAotCompilationResult*>(result.get());
  return cpu_aot_compilation_result->proto();
}
}  // namespace

absl::StatusOr<GpuCompiler::CompileResultWithMetadata>
GpuCompiler::CompileToBackendResult(
    HloModule* module, llvm::LLVMContext* llvm_context,
    const GpuTopology& gpu_topology, const CompileOptions& options,
    se::StreamExecutor* absl_nullable stream_exec,
    mlir::MLIRContext* mlir_context, bool use_shared_kernel_cache) {
  tsl::profiler::TraceMe traceme("CompileToBackendResult");

  std::unique_ptr<GpuAliasInfo> alias_info =
      GetAliasInfo(gpu_topology.gpu_target_config().device_description);
  ABSL_RETURN_IF_ERROR(RunPreSchedulingPasses(
      module, gpu_topology.gpu_target_config().device_description,
      alias_info.get(), mlir_context));
  ABSL_ASSIGN_OR_RETURN(
      ScheduleMetadata schedule_metadata,
      ScheduleGpuModule(module, pointer_size_,
                        gpu_topology.gpu_target_config().device_description,
                        mlir_context, alias_info.get()));
  HloPassPipeline pipeline("scheduled-gpu-module");
  AddHloVerifier(&pipeline);
  ABSL_RETURN_IF_ERROR(pipeline.Run(module).status());

  MaybeOwningThreadPool thread_pool = CreateMaybeOwningThreadPool(
      /*parallelism=*/module->config()
          .debug_options()
          .xla_gpu_force_compilation_parallelism(),
      /*default_thread_pool=*/options.thread_pool,
      /*default_parallelism=*/tsl::port::MaxParallelism());

  ABSL_RETURN_IF_ERROR(
      RunPostSchedulingPipelines(module, schedule_metadata.scheduler_mem_limit,
                                 gpu_topology, alias_info.get()));

  absl::Mutex module_stats_m_;
  ModuleStats module_stats;
  CompileModuleResults compile_module_results;
  std::atomic<int> shard_number = 0;

  std::optional<KernelCacheView> shared_kernel_cache_view;
  if (use_shared_kernel_cache && !HasUserHooks()) {
    // Shared cache hits bypass LLVM and PTX compilation, so user IR/asm hooks
    // would not fire for reused kernels.
    bool has_asm_hook = false;
    {
      absl::MutexLock lock(user_asm_hook_m_);
      has_asm_hook = static_cast<bool>(user_asm_hook_);
    }
    if (!has_asm_hook) {
      shared_kernel_cache_view = shared_kernel_cache_.MakeView(
          *module, gpu_topology.gpu_target_config().device_description);
    }
  }

  BackendCompileResult backend_result;
  {
    xla::llvm_ir::LLVMCommandLineOptionsReleasableLock llvm_options_lock(
        GetLLVMCommandLineOptions(module->config().debug_options()));
    BufferValue::SizeFunction buffer_size_bytes_function =
        BufferSizeBytesFunction();

    auto llvm_compiler =
        [&](llvm::Module& llvm_module,
            absl::optional_ref<const GpuKernelSpec> spec,
            absl::string_view kernel_fingerprint,
            const se::DeviceDescription& descr,
            const DebugOptions& opts) -> absl::StatusOr<std::vector<uint8_t>> {
      llvm_ir::DumpIrIfEnabled(
          *module, llvm_module,
          /*optimized=*/false,
          std::to_string(shard_number.fetch_add(1, std::memory_order_relaxed)));
      ABSL_ASSIGN_OR_RETURN(
          BackendCompileResult result,
          CompileSingleModule(
              module->config(), descr, module, &llvm_module, spec,
              kernel_fingerprint, false,
              shard_number.fetch_add(1, std::memory_order_relaxed)));

      absl::MutexLock lock(module_stats_m_);
      MergeModuleStatsInPlace(result.module_stats, module_stats);

      return std::move(result.binary);
    };
    CubinCustomKernelCompiler kernel_compiler(
        std::move(llvm_compiler),
        gpu_topology.gpu_target_config().device_description,
        module->config().debug_options(), gpu_topology,
        llvm::Triple(target_triple_), data_layout_, thread_pool.get_mutable());
    kernel_compiler.SetPreOptimizationHook([&](const llvm::Module& module) {
      CallUserPreOptimizationHook(module);
    });

    // Compile the module to thunks and llvm IR.
    xla::cpu::TargetMachineOptions cpu_target_machine_options =
        gpu_topology.host_target_machine_options().value();

    ABSL_ASSIGN_OR_RETURN(
        compile_module_results,
        CompileModuleToThunks(
            module, llvm_context, target_triple_, data_layout_, PlatformId(),
            gpu_topology, alias_info.get(),
            std::move(buffer_size_bytes_function), llvm_options_lock,
            &kernel_compiler, std::move(cpu_target_machine_options),
            &mlir_context_pool_, std::move(shared_kernel_cache_view)));

    backend_result.binary = std::move(compile_module_results.constants_binary);
  }

  {
    absl::MutexLock lock(module_stats_m_);
    backend_result.module_stats = module_stats;
  }

  RecordXlaDeviceBinarySize(backend_result.binary.size());
  if (DumpingEnabledForHloModule(*module)) {
    DumpToFileInDirOrStdout(
        *module, "", "thunk_sequence.txt",
        compile_module_results.executable->ToString(/*indent=*/0));
  }

  // Host executable has to be compiled the GPU compilation is done to
  // avoid a deadlock on the LLVM command line options lock. We can then load
  // it.
  compile_module_results.executable->Walk([&](Thunk* thunk) {
    if (thunk->kind() == Thunk::Kind::kHostExecuteStart) {
      auto* host_execute_start_thunk =
          absl::down_cast<HostExecuteStartThunk*>(thunk);
      absl::StatusOr<xla::cpu::CompilationResultProto> cpu_compilation_result =
          GetCpuCompilationResult(
              host_execute_start_thunk->executable_proto().hlo_module(),
              gpu_topology.host_target_machine_options().value());

      CHECK_OK(cpu_compilation_result) << "Failed to compile host executable.";

      *host_execute_start_thunk->mutable_executable_proto()
           ->mutable_aot_compilation_result() =
          std::move(cpu_compilation_result.value());

      CHECK_OK(host_execute_start_thunk->LoadExecutable())
          << "Failed to load host executable.";
    }
  });

  return CompileResultWithMetadata{std::move(backend_result),
                                   std::move(compile_module_results)};
}

absl::StatusOr<std::unique_ptr<Executable>> GpuCompiler::RunBackend(
    std::unique_ptr<HloModule> module, se::StreamExecutor* stream_exec,
    const CompileOptions& options) {
  return RunBackendWithKernelCache(std::move(module), stream_exec, options,
                                   /*use_shared_kernel_cache=*/false);
}

absl::StatusOr<std::unique_ptr<Executable>>
GpuCompiler::RunBackendWithKernelCache(std::unique_ptr<HloModule> module,
                                       se::StreamExecutor* stream_exec,
                                       const CompileOptions& options,
                                       bool use_shared_kernel_cache) {
  tsl::profiler::ScopedAnnotation backend_annotation{[&] {
    return absl::StrFormat("XlaCompileBackend:#module=%s,program_id=%d#",
                           module->name(), module->unique_id());
  }};

  if (module->config().has_static_device_assignment()) {
    const DeviceAssignment& da = module->config().static_device_assignment();
    if (!da.IsIota() && !da.IsAll(0)) {
      LOG(ERROR) << "XLA:GPU only supports IOTA device assignment. Got: "
                 << da.ToString();
    }
  }

  ConsolidateSymmetricMemoryOptions(
      module->mutable_config().mutable_debug_options());
  const DebugOptions& debug_opts = module->config().debug_options();
  XLA_SCOPED_LOGGING_TIMER_IF(
      absl::StrCat("GpuCompiler::RunBackend for ", module->name()),
      debug_opts.xla_enable_scoped_logging_timers());
  std::string slow_compilation_msg =
      absl::StrCat("Compiling module ", module->name(), " for GPU");
  auto slow_compile_alarm = SlowCompilationAlarm(slow_compilation_msg);

  ABSL_ASSIGN_OR_RETURN(GpuTopology gpu_topology,
                   InferGpuTopology(module->config(), stream_exec, options,
                                    debug_opts, platform_id_));

  BinaryMap dnn_compiled_graphs;
  ABSL_RETURN_IF_ERROR(RunCudnnCompilerPasses(module.get(), stream_exec,
                                         gpu_topology.gpu_target_config(),
                                         &dnn_compiled_graphs));

  if (DumpingEnabledForHloModule(*module)) {
    std::string textproto;
    tsl::protobuf::TextFormat::PrintToString(
        gpu_topology.gpu_target_config().ToProto(), &textproto);
    DumpToFileInDirOrStdout(*module, "", "gpu_target_config.pbtxt", textproto);
  }

  llvm::LLVMContext llvm_context;
  const se::DeviceDescription& gpu_device_info =
      gpu_topology.gpu_target_config().device_description;

  if (module->config().hlo_profiling_enabled() || VLOG_IS_ON(1)) {
    HloCostAnalysis::Options cost_analysis_options{ShapeSizeBytesFunction()};
    cost_analysis_options.set_bytes_per_second(
        gpu_device_info.memory_bandwidth());
    GpuHloCostAnalysis cost_analysis(cost_analysis_options, gpu_device_info);
    ABSL_RETURN_IF_ERROR(module->entry_computation()->Accept(&cost_analysis));
    VLOG(2) << absl::StrFormat(
        "#module=%s,program_id=%d# estimated memory r+w %s", module->name(),
        module->unique_id(),
        tsl::strings::HumanReadableNumBytes(cost_analysis.bytes_accessed()));
  }

  ABSL_ASSIGN_OR_RETURN(BorrowedMlirContext borrowed_context,
                   mlir_context_pool_.GetOrCreate());

  ABSL_ASSIGN_OR_RETURN(
      CompileResultWithMetadata res,
      CompileToBackendResult(module.get(), &llvm_context, gpu_topology, options,
                             stream_exec, borrowed_context->get(),
                             use_shared_kernel_cache));
  ModuleStats module_stats = res.backend_result.module_stats;

  if (DumpingEnabledForHloModule(*module)) {
    DumpToFileInDirOrStdout(
        *module, "", "thunk_sequence.txt",
        res.compile_module_results.executable->ToString(/*indent=*/0));
  }

  // The module is being moved into the GpuExecutable below and we need to
  // read a few config values from the module, before it becomes invalid.
  bool embed_debug_info = debug_opts.xla_gpu_executable_embed_debug_info();

  tsl::profiler::ScopedAnnotation annotation([&] {
    return absl::StrFormat("XlaCreateGpuExecutable:#module=%s#",
                           module->name());
  });

  std::unique_ptr<GpuAliasInfo> alias_info = GetAliasInfo(gpu_device_info);

  ABSL_ASSIGN_OR_RETURN(stream_executor::ExecutableAbiVersion executable_abi_version,
                   stream_executor::ExecutableAbiVersion::FromDeviceDescription(
                       gpu_device_info));

  std::string buffer_allocations_debug_summary =
      res.compile_module_results.buffer_assignment->ToVerboseString(
          alias_info.get(), debug_opts.xla_debug_buffer_assignment_show_max());
  BufferAssignmentProto buffer_assignment_proto =
      res.compile_module_results.buffer_assignment->ToProto();

  // The constants' content usually aliases the literals of `module` (see
  // `LiteralToXlaFormat`). If the module doesn't get embedded in the
  // executable, it is destroyed at the end of this function, so the constants
  // need to own a copy of their content.
  if (!options.embed_hlo_module) {
    for (GpuExecutable::ConstantInfo& constant :
         res.compile_module_results.constants) {
      constant.content = std::move(constant.content).ToOwned();
    }
  }

  // The executable only exposes the buffer assignment with `embed_debug_info`,
  // but the upload below needs it whenever the module is embedded.
  std::optional<BufferAssignmentProto> buffer_assignment_proto_for_upload;
  if (options.embed_hlo_module &&
      module->config().debug_options().xla_enable_hlo_modules_upload()) {
    buffer_assignment_proto_for_upload = buffer_assignment_proto;
  }

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<GpuExecutable> gpu_executable,
      GpuExecutable::Create(GpuExecutable::Params{
          /*binary=*/std::move(res.backend_result.binary),
          /*dnn_compiled_graphs=*/
          std::move(dnn_compiled_graphs),
          /*executable=*/
          std::make_unique<ThunkExecutor>(
              std::move(res.compile_module_results.executable->thunks())),
          /*constants=*/std::move(res.compile_module_results.constants),
          /*output_info=*/std::move(res.compile_module_results.output_info),
          /*module_name=*/std::move(res.compile_module_results.module_name),
          /*program_shape=*/
          module->compute_computation_layout().ComputeProgramShape(),
          /*allocations=*/
          std::move(*res.compile_module_results.buffer_assignment)
              .TakeAllocations(),
          /*alias_info=*/std::move(alias_info),
          /*debug_options=*/debug_opts,
          /*device_description=*/gpu_device_info,
          /*debug_module=*/options.embed_hlo_module
              ? std::move(module)
              : std::unique_ptr<HloModule>(),
          /*enable_debug_info_manager=*/embed_debug_info,
          /*module_stats=*/std::move(module_stats),
          /*executable_abi_version=*/executable_abi_version,
          /*cpu_target_machine_options=*/
          options.cpu_target_config.has_value()
              ? options.cpu_target_config->cpu_target_machine_options
              : std::nullopt,
          /*buffer_assignment_proto=*/std::move(buffer_assignment_proto),
          /*buffer_allocations_debug_summary=*/
          std::move(buffer_allocations_debug_summary),
          /*gpu_topology=*/gpu_topology,
          /*expose_buffer_assignment_proto=*/embed_debug_info &&
              options.embed_hlo_module,
          /*target_compute_capability=*/
          gpu_topology.gpu_target_config().target_compute_capability}));
  IncrementCompiledProgramsCount();

  if (buffer_assignment_proto_for_upload.has_value()) {
    MaybeUploadOptimizedGpuSymbols(gpu_executable->module(),
                                   *buffer_assignment_proto_for_upload);
  }

  if (embed_debug_info && gpu_executable->has_module()) {
    // Dump computation proto state and buffer assignment for
    // CompiledMemoryAnalysis.
    auto hlo_proto = std::make_unique<HloProto>();
    *hlo_proto->mutable_buffer_assignment() =
        *gpu_executable->buffer_assignment_proto();
    gpu_executable->set_hlo_proto(std::move(hlo_proto));
  }

  return static_cast<std::unique_ptr<Executable>>(std::move(gpu_executable));
}

absl::StatusOr<std::vector<std::unique_ptr<CompiledModule>>>
GpuCompiler::CompileAheadOfTime(std::unique_ptr<HloModule> hlo_module,
                                const AotCompilationOptions& options) {
  tsl::profiler::TraceMe traceme("CompileAheadOfTime");
  // Check that we are on the platform (CUDA or ROCm) that was chosen for AOT
  // compilation.
  CHECK_EQ(options.PlatformId(), PlatformId());

  bool use_shared_kernel_cache = false;
  if (const auto* gpu_options =
          dynamic_cast<const GpuAotCompilationOptions*>(&options);
      gpu_options != nullptr) {
    use_shared_kernel_cache = gpu_options->enable_shared_kernel_cache();
  }

  CompileOptions compile_options;
  compile_options.device_allocator = options.device_allocator();
  compile_options.gpu_topology = options.gpu_topology();
  if (options.gpu_topology().has_value() &&
      options.gpu_topology()->host_target_machine_options().has_value()) {
    compile_options.cpu_target_config.emplace(
        *options.gpu_topology()->host_target_machine_options());
  }
  compile_options.early_exit_with_layouts =
      options.early_exit_point() ==
      AotCompilationOptions::EarlyExitPoint::kAfterLayoutAssignment;

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> optimized_hlo_module,
                   RunHloPassesIfNeeded(std::move(hlo_module),
                                        options.executor(), compile_options));

  if (options.early_exit_point() !=
      AotCompilationOptions::EarlyExitPoint::kNone) {
    std::vector<std::unique_ptr<CompiledModule>> results;
    results.push_back(std::make_unique<EarlyExitCompilationResult>(
        std::move(optimized_hlo_module)));
    return results;
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Executable> executable,
                   RunBackendWithKernelCache(
                       std::move(optimized_hlo_module), options.executor(),
                       compile_options, use_shared_kernel_cache));

  std::vector<std::unique_ptr<CompiledModule>> results;
  ABSL_ASSIGN_OR_RETURN(results.emplace_back(), Export(executable.get()));
  return results;
}

absl::StatusOr<std::unique_ptr<HloModule>> GpuCompiler::RunHloPassesIfNeeded(
    std::unique_ptr<HloModule> hlo_module,
    se::StreamExecutor* absl_nullable executor,
    const CompileOptions& compile_options) {
  if (hlo_module->has_schedule()) {
    return hlo_module;
  }

  tsl::profiler::ScopedAnnotation annotation{[&] {
    return absl::StrFormat("XlaCompile:#module=%s,program_id=%d#",
                           hlo_module->name(), hlo_module->unique_id());
  }};
  return RunHloPasses(std::move(hlo_module), executor, compile_options);
}

HloCostAnalysis::ShapeSizeFunction GpuCompiler::ShapeSizeBytesFunction() const {
  // Capture just the pointer size, not the entire GpuCompiler object.
  return gpu::ShapeSizeBytesFunction(pointer_size_);
}

absl::StatusOr<std::unique_ptr<CompiledModule>> GpuCompiler::Export(
    Executable* executable) {
  auto* gpu_executable = absl::down_cast<GpuExecutable*>(executable);
  if (!gpu_executable) {
    return Internal("GpuExecutable is null");
  }

  ABSL_ASSIGN_OR_RETURN(GpuExecutableProto proto, gpu_executable->ToProto());
  return GpuAotCompilationResult::FromProto(std::move(proto));
}

absl::Status GpuCompiler::RunPreSchedulingPasses(
    HloModule* module, const se::DeviceDescription& gpu_device_info,
    const GpuAliasInfo* alias_info, mlir::MLIRContext* mlir_context) {
  tsl::profiler::TraceMe traceme("RunPreSchedulingPasses");
  HloPassPipeline pipeline("pre-scheduling-passes");
  pipeline.AddPass<FusionWrapper>(gpu_device_info);
  if (SupportsDynamicSliceCopyThunks(gpu_device_info)) {
    pipeline.AddPass<DynamicSliceCopyFusionAsyncWrapper>();
  }
  // GpuCopyAsyncWrapper is disabled when xla_gpu_async_copy_min_bytes is -1.
  pipeline.AddPass<GpuCopyAsyncWrapper>();
  if (module->config().debug_options().xla_gpu_collect_cost_model_stats()) {
    GpuHloCostAnalysis::Options cost_analysis_options{
        ShapeSizeBytesFunction(),
        /*per_second_rates=*/{},
        /*min_latencies_seconds=*/{},
        /*count_multiple_input_accesses=*/true};
    // Cost model analysis for compute.
    pipeline.AddPass<GpuCostModelStatsCollection>(
        gpu_device_info, cost_analysis_options, mlir_context,
        module->config()
            .debug_options()
            .xla_gpu_experimental_enable_same_shape_multi_output_fusion());
    // S-curve model analysis for collectives.
    if (module->config()
            .debug_options()
            .xla_gpu_enable_analytical_sol_latency_estimator()) {
      pipeline.AddPass<SolGpuCostModelStatsCollection>(
          gpu_device_info, ShapeSizeBytesFunction(), pointer_size_);
    }

    // Perf tables model analysis for collectives.
    if (std::string collective_perf_table_path =
            module->config()
                .debug_options()
                .xla_gpu_experimental_collective_perf_table_path();
        !collective_perf_table_path.empty()) {
      pipeline.AddPass<CollectivePerfTableStatsCollection>(
          collective_perf_table_path, gpu_device_info);
    }

    // Perf tables model analysis for matmuls.
    if (std::string matmul_perf_table_path =
            module->config()
                .debug_options()
                .xla_gpu_experimental_matmul_perf_table_path();
        !matmul_perf_table_path.empty()) {
      pipeline.AddPass<MatmulPerfTableStatsCollection>(matmul_perf_table_path,
                                                       gpu_device_info);
    }
  }
  return pipeline.Run(module, {HloInstruction::kMainExecutionThread}).status();
}

HloCostAnalysis::Options CreateHloAnalysisOpts(
    const HloModule& module, const se::DeviceDescription& gpu_device_info,
    ShapeSizeFn shape_size_fn) {
  tsl::profiler::TraceMe traceme("CreateHloAnalysisOpts");
  HloCostAnalysis::Options hlo_cost_analysis_options;
  hlo_cost_analysis_options.shape_size = shape_size_fn;
  std::optional<HloRematerialization::HostMemoryOffloadConfig>
      offloading_config = std::nullopt;
  if (module.config().debug_options().xla_gpu_enable_host_memory_offloading()) {
    constexpr float kGiga = 1e+9;
    // Fused multiply-add means that these two instructions are computed as
    // one, so for this case the maximum flops is doubled.
    constexpr float kFma = 2;
    float flops_per_sec = gpu_device_info.core_count() *
                          gpu_device_info.fpus_per_core() *
                          gpu_device_info.clock_rate_ghz() * kGiga * kFma;
    int64_t host_memory_space_color =
        static_cast<int64_t>(stream_executor::MemorySpace::kHost);
    hlo_cost_analysis_options.set_flops_per_second(flops_per_sec);
    hlo_cost_analysis_options.set_transcendentals_per_second(flops_per_sec);
    offloading_config =
        std::make_optional<HloRematerialization::HostMemoryOffloadConfig>(
            /*host_memory_space=*/host_memory_space_color,
            /*bandwidth_to_host_bytes_per_second=*/
            gpu_device_info.memory_bandwidth(),
            /*bandwidth_from_host_bytes_per_second=*/
            gpu_device_info.memory_bandwidth());
  }
  return hlo_cost_analysis_options;
}

HloRematerialization::Options CreateRematOpts(
    const HloModule& module, const se::DeviceDescription& gpu_device_info,
    HloCostAnalysis& hlo_cost_analysis, int64_t scheduler_mem_limit,
    const AliasInfo* alias_info) {
  tsl::profiler::TraceMe traceme("CreateRematOpts");
  bool enable_offloading =
      module.config().debug_options().xla_gpu_enable_host_memory_offloading();
  std::optional<HloRematerialization::HostMemoryOffloadConfig>
      offloading_config = std::nullopt;
  if (enable_offloading) {
    int64_t host_memory_space_color =
        static_cast<int64_t>(stream_executor::MemorySpace::kHost);
    offloading_config =
        std::make_optional<HloRematerialization::HostMemoryOffloadConfig>(
            /*host_memory_space=*/host_memory_space_color,
            /*bandwidth_to_host_bytes_per_second=*/
            gpu_device_info.memory_bandwidth(),
            /*bandwidth_from_host_bytes_per_second=*/
            gpu_device_info.memory_bandwidth());
  }
  HloRematerialization::RematerializationModeConfig
      rematerialization_mode_config(/*recompute=*/true, /*compress=*/true,
                                    /*host_offload=*/enable_offloading);
  HloRematerialization::Options options(
      hlo_cost_analysis, rematerialization_mode_config,
      // Assume 75% of the total device memory is available for XLA.
      /*memory_limit_bytes=*/scheduler_mem_limit,
      /*block_size_limit=*/1, /*block_rematerialization_factor=*/1,
      /*min_remat_size=*/0, /*compact_shape_function=*/nullptr,
      /*host_memory_offload_config=*/offloading_config);
  // Runs after copy insertion, so values may share storage.
  options.alias_info = alias_info;
  return options;
}

absl::Status GpuCompiler::RunPostSchedulingPipelines(
    HloModule* module, int64_t scheduler_mem_limit,
    const GpuTopology& gpu_topology, const GpuAliasInfo* alias_info) {
  tsl::profiler::TraceMe traceme("RunPostSchedulingPipelines");
  ABSL_RETURN_IF_ERROR(RunPostSchedulingCopyInsertion(module, alias_info));
  {
    HloPassPipeline post_scheduler_pipeline("post-scheduler-xla-transforms");
    post_scheduler_pipeline.AddPass<ApplyXlaTransforms>(
        HloXlaTransform::PipelineStage::kPostScheduler,
        CreateGpuVerifierMetadata(
            HloVerifierOpts{}
                .MakeLayoutSensitive()
                .WithInstructionCanChangeLayout(
                    LayoutAssignment::InstructionCanChangeLayout)));
    ABSL_RETURN_IF_ERROR(post_scheduler_pipeline.Run(module).status());
  }
  HloPassPipeline main_pipeline("post-scheduling-passes");

  // Pipeline for async -> sync conversion on for non-overlapped async ops.
  {
    HloPassPipeline& pipeline =
        main_pipeline.AddPass<HloPassPipeline>("async-to-sync-converter");
    pipeline.AddPass<GpuConvertAsyncCollectivesToSync>();
  }

  // Pipeline rematerialization passes with optional host offloading.
  HloRematerialization::RematerializationSizes sizes;
  // `HloCostAnalysis` initialization.
  const se::DeviceDescription& gpu_device_info =
      gpu_topology.gpu_target_config().device_description;
  HloCostAnalysis::Options hlo_cost_analysis_opts =
      CreateHloAnalysisOpts(*module, gpu_device_info, ShapeSizeBytesFunction());
  HloCostAnalysis hlo_cost_analysis(hlo_cost_analysis_opts);
  // `HloRematerialization` options initialization.
  // `scheduler_mem_limit` cannot directly be reused for HloRematerialization.
  // It reduces the memory limit by the size of the output, which is done again
  // in HloRematerialization. So to account for that, add back the size of the
  // output.
  int64_t remat_mem_limit = scheduler_mem_limit;
  ShapeUtil::ForEachSubshape(
      module->result_shape(),
      [&](const Shape& subshape, const ShapeIndex& /*index*/) {
        remat_mem_limit += ShapeSizeBytesFunction()(subshape);
      });
  HloRematerialization::Options remat_opts = CreateRematOpts(
      *module, gpu_device_info, hlo_cost_analysis, remat_mem_limit, alias_info);
  {
    HloPassPipeline& pipeline =
        main_pipeline.AddPass<HloPassPipeline>("remat-pipeline");

    pipeline.AddPass<HloRematerialization>(remat_opts, sizes);
    pipeline.AddPass<StreamAttributeAnnotator>(gpu_device_info);
    pipeline.AddPass<OptimizationBarrierExpander>();
    pipeline.AddPass<TupleSimplifier>();
  }

  // Wrap remaining unfused ops that have no LHLO equivalent in single-op
  // fusions. This needs to happen after rematerialization, because that
  // will insert additional copies.
  {
    HloPassPipeline& pipeline =
        main_pipeline.AddPass<HloPassPipeline>("fusion-wrapper");
    pipeline.AddPass<FusionWrapper>(gpu_device_info);
  }

  if (module->config()
          .debug_options()
          .xla_gpu_experimental_enable_horizontal_fusion()) {
    HloPassPipeline& pipeline =
        main_pipeline.AddPass<HloPassPipeline>("horizontal-fusion");
    pipeline.AddPass<HorizontalFusion>(gpu_device_info);
  }

  // Sanitize constant names. This is in its own pipeline to ensure it always
  // runs, as the preceding pipeline is conditional.
  {
    auto& pipeline =
        main_pipeline.AddPass<HloPassPipeline>("sanitize-constant-names");
    pipeline.AddPass<SanitizeConstantNames>();
  }

  if (IsPdlLaunchInsertionEnabled(module->config().debug_options(),
                                  gpu_device_info.gpu_compute_capability())) {
    HloPassPipeline& pipeline =
        main_pipeline.AddPass<HloPassPipeline>("pdl-launch-annotation");
    pipeline.AddPass<PdlLaunchAnnotationPass>();
  }

  if (module->config().debug_options().xla_gpu_pgle_accuracy_checker() ==
      DebugOptions::PGLE_STRICTNESS_LEVEL_ERROR) {
    AddHloVerifier(&main_pipeline,
                   HloVerifierOpts{}.VerifyInstructionNameUnchanged());
  }
  return main_pipeline.Run(module, {HloInstruction::kMainExecutionThread})
      .status();
}

absl::Status GpuCompiler::LoadAutotuneResultsFromFile(
    const DebugOptions& debug_options) {
  tsl::profiler::TraceMe traceme("LoadAutotuneResultsFromFile");
  if (absl::string_view file_path =
          !debug_options.xla_load_autotune_cache_from().empty()
              ? debug_options.xla_load_autotune_cache_from()
              : debug_options.xla_gpu_load_autotune_results_from();
      !file_path.empty()) {
    bool use_new_format = debug_options.xla_gpu_use_new_autotune_cache_format();
    static absl::once_flag once;
    absl::Status status = absl::OkStatus();
    absl::call_once(once, [file_path, use_new_format, &status] {
      std::string resolved_path;
      if (!tsl::io::ResolveTestPrefixes(file_path, resolved_path)) {
        status = absl::FailedPreconditionError(
            absl::StrCat("File path can not be resolved: ", file_path));
        return;
      }
      if (!tsl::Env::Default()->FileExists(resolved_path).ok()) {
        status = absl::FailedPreconditionError(absl::StrCat(
            "Autotune results file does not exist: ", resolved_path));
        return;
      }
      // Allow fallback between the two formats to avoid error when flipping the
      // xla_gpu_use_new_autotune_cache_format flag.
      if (use_new_format) {
        status = InMemoryStore::LoadFromFile(resolved_path);
        if (!status.ok()) {
          LOG(WARNING)
              << "Failed to load autotune results using new format from "
              << resolved_path << ": " << status
              << ". Attempting fallback to legacy format.";
          status = AutotunerCache::LoadAutotuneResultsFromFile(file_path);
        }
      } else {
        status = AutotunerCache::LoadAutotuneResultsFromFile(file_path);
        if (!status.ok()) {
          LOG(WARNING)
              << "Failed to load autotune results using legacy format from "
              << resolved_path << ": " << status
              << ". Attempting fallback to new format.";
          status = InMemoryStore::LoadFromFile(resolved_path);
        }
      }
    });
    ABSL_RETURN_IF_ERROR(status);
  }
  return absl::OkStatus();
}

absl::Status GpuCompiler::SerializeAutotuneResultsToFile(
    const DebugOptions& debug_options) {
  // We are doing this after the timer is finished.
  if (absl::string_view file_path =
          !debug_options.xla_dump_autotune_cache_to().empty()
              ? debug_options.xla_dump_autotune_cache_to()
              : debug_options.xla_gpu_dump_autotune_results_to();
      !file_path.empty()) {
    // Warning: This writes the autotune results at every compilation,
    // possibly multiple times per process.
    if (debug_options.xla_gpu_use_new_autotune_cache_format()) {
      std::string resolved_path;
      if (!tsl::io::ResolveTestPrefixes(file_path, resolved_path)) {
        return absl::FailedPreconditionError(
            absl::StrCat("File path can not be resolved: ", file_path));
      }
      ABSL_RETURN_IF_ERROR(InMemoryStore::DumpToFile(resolved_path));
    } else {
      ABSL_RETURN_IF_ERROR(
          AutotunerCache::SerializeAutotuneResultsToFile(file_path));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<CompiledModule>>
GpuCompiler::LoadAotCompilationResult(
    const std::string& serialized_aot_result) {
  auto reader =
      std::make_unique<riegeli::StringReader<>>(serialized_aot_result);
  ABSL_ASSIGN_OR_RETURN(bool is_split_proto, IsSplitProto(*reader));
  if (is_split_proto) {
    return GpuAotCompilationResult::FromSerialized(std::move(reader));
  }

  return InvalidArgument(
      "Failed to load AOT result: serialized format not recognized (old "
      "format is no longer supported).");
}

absl::Status GpuCompiler::AddConfigAssignerPass(
    HloPassPipeline* pipeline, HloModule* hlo_module,
    const se::GpuComputeCapability& gpu_version, const CompileOptions& options,
    tsl::thread::ThreadPool* thread_pool, se::StreamExecutor* stream_exec,
    const Compiler::GpuTargetConfig* target_config, const AliasInfo* alias_info,
    mlir::MLIRContext* mlir_context,
    HloCostAnalysis::ShapeSizeFunction shape_size_fn,
    const MultiProcessKeyValueStore& key_value_store) {
  const DebugOptions& debug_options = hlo_module->config().debug_options();
  auto get_backends_fn =
      [&]() -> absl::StatusOr<std::vector<std::unique_ptr<CodegenBackend>>> {
    return ConfigAssignerPass::CreateBackends(
        GetEnabledBackendTypes(debug_options, gpu_version), stream_exec,
        options.device_allocator, target_config, alias_info, debug_options,
        mlir_context, shape_size_fn, this, PlatformId(), thread_pool,
        &mlir_context_pool_);
  };

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ConfigAssignerPass> config_assigner_pass,
                   ConfigAssignerPass::Create(
                       get_backends_fn, debug_options, stream_exec, thread_pool,
                       target_config, alias_info, mlir_context, shape_size_fn,
                       options.device_allocator, key_value_store));
  pipeline->AddPass(std::move(config_assigner_pass));
  // Post autotuning transformations needed after autotuning happens.
  pipeline->AddPass<ConvertTritonGemmConfig>(target_config->device_description,
                                             mlir_context);
  return absl::OkStatus();
}

}  // namespace gpu
}  // namespace xla
