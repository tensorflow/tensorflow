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

#include "xla/backends/gpu/hlo/transforms/fusion/priority_fusion.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/combined_gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/triton_emitter_constraints.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_deduplication_cache.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_process_dump.pb.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_dfs_reachability.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/map_util.h"
#include "xla/service/dump.h"
#include "xla/service/hlo_graph_dumper.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/sorted_range.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

using ::xla::xtile::BlockLevelParameters;

bool AllScansHaveDimSizeAtMost(const HloInstruction& instr, int64_t max_size) {
  if (instr.opcode() == HloOpcode::kScan) {
    const auto* scan = Cast<HloScanInstruction>(&instr);
    absl::StatusOr<int64_t> scan_dim_size = scan->GetScanDimSize();
    return scan_dim_size.ok() && *scan_dim_size <= max_size;
  }
  if (instr.opcode() == HloOpcode::kFusion) {
    for (const HloInstruction* fused :
         instr.fused_instructions_computation()->instructions()) {
      if (!AllScansHaveDimSizeAtMost(*fused, max_size)) {
        return false;
      }
    }
  }
  return true;
}

bool IsCheapProducerOp(const HloInstruction& instr) {
  switch (instr.opcode()) {
    case HloOpcode::kConstant:
    case HloOpcode::kParameter:
      return ShapeUtil::IsEffectiveScalar(instr.shape());
    case HloOpcode::kIota:
      return true;
    case HloOpcode::kBroadcast:
      return ShapeUtil::IsEffectiveScalar(instr.operand(0)->shape());
    case HloOpcode::kFusion:
      return absl::c_all_of(
          instr.fused_instructions_computation()->instructions(),
          [](const HloInstruction* fused) {
            return IsCheapProducerOp(*fused);
          });
    default:
      return instr.IsElementwise();
  }
}

// Returns true if `producer` computes its output from only scalar operands,
// scalar constants, iotas, broadcasts of scalars, and elementwise ops.
bool IsCheapNoMemoryProducer(const HloInstruction& producer) {
  return IsCheapProducerOp(producer) &&
         absl::c_all_of(producer.operands(), [](const HloInstruction* operand) {
           return ShapeUtil::IsEffectiveScalar(operand->shape());
         });
}

// Bitcasts are fusible if they don't change the bit width.
bool IsFusibleBitcast(const HloInstruction& instr) {
  return instr.opcode() == HloOpcode::kBitcast &&
         hlo_instruction_utils::KeepsBitwidth(instr);
}

// Returns whether `user` evaluates `user.operand(operand_index)` across
// multiple output threads in the `kLoop` emitter even though `HloCostAnalysis`
// leaves `operand_utilization` at `1.0f` for that scalar operand.
bool IsScalarOperandEvaluatedPerThread(const HloInstruction& user,
                                       int64_t operand_index) {
  if (!user.shape().IsArray() || user.shape().is_unbounded_dynamic() ||
      ShapeUtil::ElementsIn(user.shape()) <= 1) {
    return false;
  }
  if (const auto* dynamic_index = DynCast<HloDynamicIndexInstruction>(&user)) {
    return operand_index >= dynamic_index->first_index_operand_number();
  }
  return user.opcode() == HloOpcode::kPad && operand_index == 1;
}

// Returns whether `param` inside a fusion computation feeds a scalar operand
// that the `kLoop` emitter evaluates across multiple output threads.
bool ParameterFeedsPerThreadScalarOperand(const HloInstruction& param) {
  if (!param.shape().IsArray() ||
      !ShapeUtil::IsEffectiveScalar(param.shape())) {
    return false;
  }
  absl::InlinedVector<const HloInstruction*, 4> worklist = {&param};
  absl::flat_hash_set<const HloInstruction*> visited = {&param};
  while (!worklist.empty()) {
    const HloInstruction* instruction = worklist.back();
    worklist.pop_back();
    for (const HloInstruction* user : instruction->users()) {
      for (int64_t operand_index : user->OperandIndices(instruction)) {
        if (IsScalarOperandEvaluatedPerThread(*user, operand_index)) {
          return true;
        }
      }
      bool can_forward_scalar =
          user->shape().IsArray() &&
          ShapeUtil::IsEffectiveScalar(user->shape()) &&
          (user->IsElementwise() || user->opcode() == HloOpcode::kBitcast ||
           user->opcode() == HloOpcode::kReshape);
      if (can_forward_scalar && visited.insert(user).second) {
        worklist.push_back(user);
      }
    }
  }
  return false;
}

bool IsFusible(const HloInstruction& instr) {
  // Side-effecting operations are not fusible.
  if (!instr.IsFusible()) {
    return false;
  }

  // Element-wise operations are always fusible.
  if (instr.IsElementwise()) {
    return true;
  }

  // Bitcasts are fusible if they don't change the bit width.
  if (IsFusibleBitcast(instr)) {
    return true;
  }

  // Other non-elementwise ops also supported by elemental fusion.
  switch (instr.opcode()) {
    case HloOpcode::kFusion:
      return IsGenericTritonFusion(instr) ||
             instr.fusion_kind() != HloInstruction::FusionKind::kCustom;
    case HloOpcode::kCopy:
    case HloOpcode::kIota:
    case HloOpcode::kConstant:
    case HloOpcode::kReduce:
    case HloOpcode::kBroadcast:
    case HloOpcode::kConcatenate:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kGather:
    case HloOpcode::kPad:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kScatter:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return true;
    default:
      return false;
  }
}

// Returns a GpuBackendConfig proto for a Triton fusion with the given
// BlockLevelParameters.
GpuBackendConfig GetTritonGpuBackendConfig(
    const BlockLevelParameters& block_level_parameters) {
  GpuBackendConfig gpu_backend_config;
  gpu_backend_config.mutable_fusion_backend_config()->set_kind(
      kTritonFusionKind);
  *gpu_backend_config.mutable_fusion_backend_config()
       ->mutable_block_level_fusion_config() =
      block_level_parameters.ToBlockLevelFusionConfig();
  return gpu_backend_config;
}

// Folds `future` into a `FusionDecision`, mapping a failure status onto a
// negative decision.
//
// This should only be invoked from the main thread or on a future that is
// already known to be ready.
FusionDecision AwaitFusionDecision(tsl::Future<FusionDecision> future) {
  const absl::StatusOr<FusionDecision>& decision = future.Await();
  if (!decision.ok()) {
    return FusionDecision::Forbid(decision.status().message());
  }
  return *decision;
}

// Returns the executor to evaluate tiling candidates on, or nullptr to evaluate
// them inline on the calling thread.
//
// Fanning out requires an `MlirContextPool` as well as a thread pool, because
// each candidate clones the tiling space into its own context. Contexts handed
// out by that pool are created with `mlir::MLIRContext::Threading::DISABLED`
// and therefore have no internal locking, so sharing one across concurrent
// candidates would be a data race rather than merely a bottleneck.
tsl::Executor* absl_nullable TilingSearchExecutor(
    tsl::thread::ThreadPool* absl_nullable thread_pool,
    MlirContextPool* absl_nullable mlir_context_pool) {
  if (thread_pool == nullptr || mlir_context_pool == nullptr) {
    return nullptr;
  }
  // `PriorityFusion::Run` blocks on the results, so driving it from a thread of
  // the pool it dispatches to would deadlock.
  CHECK_EQ(thread_pool->CurrentThreadId(), -1);
  return thread_pool->AsExecutor();
}

// An implementation of FusionQueue that determines whether to fuse instructions
// according to a cost model, and chooses the next fusion candidate according to
// dynamically updated priorities. The elements in the queue are producer nodes
// that could be fused, and the priority of a producer is the benefit in
// performance when fusing it to all of its fusible users. We greedily pick the
// max-benefit producer to fuse, and update the estimated benefits of the fused
// nodes and their operands.
class PriorityFusionQueue {
  using Priority = absl::Duration;

 public:
  static absl::StatusOr<std::unique_ptr<PriorityFusionQueue>> Create(
      HloComputation* computation,
      const GpuHloCostAnalysis::Options& cost_analysis_options,
      const se::DeviceDescription* device_info,
      FusionProcessDumpProto* fusion_process_dump,
      tsl::thread::ThreadPool* thread_pool, mlir::MLIRContext* mlir_context,
      HloFusionAnalysisCache& fusion_analysis_cache,
      FusionDeduplicationCache& fusion_deduplication_cache,
      bool triton_heroless_fusion_enabled, const AliasInfo* alias_info,
      MlirContextPool* mlir_context_pool) {
    auto cost_analysis = std::make_unique<GpuHloCostAnalysis>(
        cost_analysis_options, *device_info);
    VLOG(2) << "Running full HLO cost analysis for " << computation->name();
    ABSL_RETURN_IF_ERROR(computation->Accept(cost_analysis.get()));

    auto queue = std::make_unique<PriorityFusionQueue>(
        computation, std::move(cost_analysis), cost_analysis_options,
        device_info, fusion_process_dump, thread_pool, mlir_context,
        fusion_analysis_cache, fusion_deduplication_cache,
        triton_heroless_fusion_enabled, alias_info, mlir_context_pool);

    std::vector<HloInstruction*> instructions;
    for (auto* instruction : computation->MakeInstructionPostOrder()) {
      ABSL_RETURN_IF_ERROR(queue->UpdatePerformanceModelCache(instruction));
      if (HloPredicateIsOp<HloOpcode::kParameter>(instruction) ||
          instruction->user_count() == 0 || !instruction->IsFusible() ||
          HloPredicateIsOp<HloOpcode::kTuple, HloOpcode::kGetTupleElement>(
              instruction)) {
        continue;
      }
      instructions.push_back(instruction);
    }

    ABSL_RETURN_IF_ERROR(queue->ComputeAndSetPriorities(std::move(instructions)));

    return queue;
  }

  PriorityFusionQueue(HloComputation* computation,
                      std::unique_ptr<GpuHloCostAnalysis>&& cost_analysis,
                      const GpuHloCostAnalysis::Options& cost_analysis_options,
                      const se::DeviceDescription* device_info,
                      FusionProcessDumpProto* fusion_process_dump,
                      tsl::thread::ThreadPool* thread_pool,
                      mlir::MLIRContext* mlir_context,
                      HloFusionAnalysisCache& fusion_analysis_cache,
                      FusionDeduplicationCache& fusion_deduplication_cache,
                      bool triton_heroless_fusion_enabled,
                      const AliasInfo* alias_info,
                      MlirContextPool* mlir_context_pool)
      : computation_(computation),
        device_info_(device_info),
        cost_analysis_(std::move(cost_analysis)),
        combined_gpu_performance_model_(
            *device_info, fusion_analysis_cache, *mlir_context,
            cost_analysis_options.shape_size,
            computation->parent()
                ->config()
                .debug_options()
                .xla_gpu_experimental_enable_same_shape_multi_output_fusion(),
            mlir_context_pool),
        fusion_process_dump_(fusion_process_dump),
        thread_pool_(thread_pool),
        tiling_search_executor_(
            TilingSearchExecutor(thread_pool, mlir_context_pool)),
        fusion_analysis_cache_(fusion_analysis_cache),
        fusion_deduplication_cache_(fusion_deduplication_cache),
        fusion_info_cache_(*device_info_),
        reachability_(HloDfsReachability::Build(computation)),
        triton_heroless_fusion_enabled_(triton_heroless_fusion_enabled),
        alias_info_(alias_info) {
    dump_fusion_visualization_ = computation->parent()
                                     ->config()
                                     .debug_options()
                                     .xla_dump_fusion_visualization();
  }

  absl::Status ComputeAndSetPriorities(
      const std::vector<HloInstruction*>& instructions) {
    ABSL_ASSIGN_OR_RETURN(std::vector<Priority> priorities,
                     ComputePriorities(instructions));

    for (auto [instruction, priority] : llvm::zip(instructions, priorities)) {
      auto key = std::make_pair(priority, instruction->unique_id());

      // Remove instruction with the old priority from the queue.
      auto reverse_it = reverse_map_.find(instruction);
      if (reverse_it != reverse_map_.end()) {
        const PriorityQueue::iterator& queue_it = reverse_it->second;
        // Priority didn't change. Nothing to do.
        if (key == queue_it->first) {
          continue;
        }
        producer_priority_queue_.erase(queue_it);
        reverse_map_.erase(reverse_it);
      }

      // If the priority is negative, it's not helpful to perform fusion on this
      // instruction.
      if (priority < absl::ZeroDuration()) {
        if (dump_fusion_visualization_ &&
            priority != -absl::InfiniteDuration()) {
          RegisterFusionState(*computation_,
                              absl::StrCat("Rejected |", instruction->name(),
                                           "|: Negative benefit (",
                                           absl::FormatDuration(priority), ")"),
                              *instruction);
        }
        continue;
      }

      auto emplace_result = producer_priority_queue_.emplace(key, instruction);
      reverse_map_.emplace(instruction, emplace_result.first);
    }
    return absl::OkStatus();
  }

  absl::StatusOr<std::vector<Priority>> ComputePriorities(
      const std::vector<HloInstruction*>& instructions) {
    if (instructions.empty()) {
      return std::vector<Priority>{};
    }
    // Fast-path single-instruction updates (the common case during incremental
    // `UpdatePriorities()` after fusing a producer into a single consumer) and
    // single-threaded runs inline on the calling thread. This avoids
    // constructing an `absl::BlockingCounter`, scheduling a thread-pool task,
    // and paying cross-thread wakeup latency for a single instruction.
    if (instructions.size() == 1 || thread_pool_ == nullptr) {
      std::vector<Priority> priorities;
      priorities.reserve(instructions.size());
      for (HloInstruction* instruction : instructions) {
        ABSL_ASSIGN_OR_RETURN(Priority priority,
                         CalculateProducerPriorityAsync(instruction).Await());
        priorities.push_back(priority);
      }
      return priorities;
    }

    absl::BlockingCounter counter(instructions.size());
    std::vector<absl::StatusOr<Priority>> priorities_or_status(
        instructions.size());

    for (size_t i = 0; i < instructions.size(); ++i) {
      thread_pool_->Schedule([&, i] {
        CalculateProducerPriorityAsync(instructions[i])
            .OnReady([&priorities_or_status, &counter,
                      i](const absl::StatusOr<Priority>& priority) {
              priorities_or_status[i] = priority;
              counter.DecrementCount();
            });
      });
    }
    counter.Wait();

    std::vector<Priority> priorities(instructions.size());
    for (size_t i = 0; i < instructions.size(); ++i) {
      ABSL_ASSIGN_OR_RETURN(priorities[i], priorities_or_status[i]);
    }
    return priorities;
  }

  // Gets the next pair of (producer, consumers) from the queue for fusion.
  // Returns true if there is the next producer to fuse, otherwise false. Stores
  // the producer and consumers in `current_producer_` and `current_consumers_`.
  bool DequeueNextProducer() {
    current_producer_ = nullptr;
    current_consumers_.clear();

    while (!producer_priority_queue_.empty() && current_consumers_.empty()) {
      auto next_it = std::prev(producer_priority_queue_.end());

      current_producer_ = next_it->second;
      producer_priority_queue_.erase(next_it);
      reverse_map_.erase(current_producer_);

      current_consumers_ = current_producer_->users();
      auto preferred_consumer = GetPreferredConsumer(current_producer_);
      if (preferred_consumer) {
        current_consumers_ = {*preferred_consumer};
      }

      if (IsFusibleBitcast(*current_producer_)) {
        // We don't check if bitcasts can be fused with all consumers, so we
        // have to do it here.
        llvm::erase_if(current_consumers_, [&](HloInstruction* consumer) {
          return !AwaitFusionDecision(
              CanFuseCachedAsync(current_producer_, consumer));
        });
      }
    }

    return !current_consumers_.empty();
  }

  std::optional<HloInstruction*> GetPreferredConsumer(
      HloInstruction* producer) {
    absl::MutexLock lock(preferred_consumer_mutex_);
    auto it = preferred_consumer_.find(producer);
    if (it == preferred_consumer_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  absl::Status UpdatePerformanceModelCache(HloInstruction* producer) {
    if (!IsFusible(*producer)) {
      return absl::OkStatus();
    }

    // Discard the result, we only care about ensuring that the cost model's
    // cache contains the entry for the producer.
    return combined_gpu_performance_model_
        .EstimateRunTimeForInstruction(producer, cost_analysis_.get())
        .status();
  }

  // Update priorities of all affected ops.
  absl::Status UpdatePriorities() {
    // Revisit costs of all updated fusion ops. Unmodified operands in
    // `to_update_priority_` only had their consumers updated; their own HLO
    // costs and standalone runtime estimates have not changed.
    for (HloInstruction* instruction :
         tsl::SortedRange(updated_fusions_, HloPtrComparator{})) {
      ABSL_RETURN_IF_ERROR(cost_analysis_->RevisitInstruction(instruction));
      ABSL_RETURN_IF_ERROR(UpdatePerformanceModelCache(instruction));
    }

    if (!to_update_priority_.empty()) {
      ABSL_RETURN_IF_ERROR(ComputeAndSetPriorities(std::vector<HloInstruction*>{
          to_update_priority_.begin(), to_update_priority_.end()}));
    }

    to_update_priority_.clear();
    updated_fusions_.clear();
    operands_to_new_consumers_.clear();
    operands_to_removed_consumers_runtimes_.clear();
    return absl::OkStatus();
  }

  // Prepares producer and consumer instruction to be fused. Invalidates caches
  // and writes logs.
  void PreFusion(HloInstruction* producer, HloInstruction* consumer) {
    if (dump_fusion_visualization_) {
      RegisterFusionState(
          *computation_,
          absl::StrCat("About to fuse |", producer->name(), "| into |",
                       consumer->name(), "| inside PriorityFusion"),
          *consumer, producer);
    }
  }

  // Invalidates all cached value related to this instruction. Called before the
  // instruction is fused. The instruction can be either producer or consumer.
  void InvalidateCaches(HloInstruction* instruction) {
    can_fuse_cache_.erase(instruction);
    for (const HloInstruction* operand : instruction->operands()) {
      auto it = can_fuse_cache_.find(operand);
      if (it != can_fuse_cache_.end()) {
        it->second.erase(instruction);
      }
    }

    combined_gpu_performance_model_.Invalidate(*instruction);
    fusion_info_cache_.Invalidate(instruction);
  }

  void UpdateRuntimes(
      GpuPerformanceModel::RunTimes& runtimes, const HloInstruction* consumer,
      const absl::flat_hash_map<const HloInstruction*, absl::Duration>&
          original_consumers) {
    auto it = original_consumers.find(consumer);
    if (it != original_consumers.end()) {
      runtimes.time_fused += it->second;
      auto consumer_cache_result =
          combined_gpu_performance_model_.GetCache().Get(*consumer);
      CHECK(consumer_cache_result.has_value());
      runtimes.time_unfused += (*consumer_cache_result).exec_time;
    }
  }

  // Prepare for incremental updates
  void ComputeRuntimesOfRemovedConsumers() {
    for (const auto& pair : operands_to_new_consumers_) {
      auto operand = pair.first;
      // Checks if this producer's priority was calculated before. If so, we can
      // do incremental update here.
      if (!reverse_map_.contains(operand)) {
        continue;
      }
      // Get all of this producer's original consumers. Bitcast/constant have
      // priority calculated but they don't have cache entries.
      if (!combined_gpu_performance_model_.GetCache().ContainsConsumers(
              *operand)) {
        continue;
      }
      const auto& original_consumers =
          combined_gpu_performance_model_.GetCache().GetAllConsumers(*operand);
      GpuPerformanceModel::RunTimes runtimes;
      for (auto consumer : current_consumers()) {
        UpdateRuntimes(runtimes, consumer, original_consumers);
      }
      UpdateRuntimes(runtimes, current_producer(), original_consumers);
      auto operand_cache_result =
          combined_gpu_performance_model_.GetCache().Get(*operand);
      runtimes.time_unfused += (*operand_cache_result).exec_time +
                               GpuPerformanceModel::kKernelLaunchOverhead;
      operands_to_removed_consumers_runtimes_.emplace(operand, runtimes);
    }
  }

  // Updates data for the new fusion instruction and its users and operands.
  // Both `original_producer` and `original_consumer` could have been removed
  // already from the computation, waiting for deletion. We can still
  // dereference them though.
  void OnFusingInstruction(HloInstruction* fusion,
                           HloInstruction* original_producer,
                           HloInstruction* original_consumer,
                           int64_t original_consumer_operand_index,
                           int64_t original_consumer_unique_id) {
    bool creates_multi_output_fusion = false;
    {
      absl::MutexLock lock(preferred_consumer_mutex_);
      creates_multi_output_fusion =
          preferred_consumer_.contains(original_producer);
    }
    {
      absl::MutexLock lock(fusion_deduplication_cache_mutex_);
      fusion_deduplication_cache_.UpdateFusedInstructionId(
          fusion, original_producer, original_consumer,
          original_consumer_operand_index, creates_multi_output_fusion);
    }

    if (fusion_process_dump_) {
      auto* fusion_step =
          fusion_process_dump_->add_fusion_steps()->mutable_fusion();

      // Explicit std::string is needed for OSS proto implementation.
      fusion_step->set_fusion_name(fusion->name());
      fusion_step->set_producer_name(original_producer->name());
      fusion_step->set_consumer_name(original_consumer->name());
    }

    if (dump_fusion_visualization_) {
      RegisterFusionState(
          *computation_,
          absl::StrCat("Fused |", original_producer->name(), "| into |",
                       fusion->name(), "| inside PriorityFusion"),
          *fusion);
    }

    if (fusion == original_consumer) {
      // We need to check again whether we can use `original_consumer` as a
      // producer for a ProducerConsumer multi-output fusion.
      absl::MutexLock lock(preferred_consumer_mutex_);
      preferred_consumer_.erase(original_consumer);
    } else {
      // The original consumer was replaced with the fusion, but it's pointer
      // can still be referenced somewhere, for example, in to_update_priority_.
      // Priority recomputation is called before DCE. Remove all references to
      // the original consumer here.
      reachability_->OnInstructionReplaced(/*previous=*/original_consumer,
                                           /*now=*/fusion);
      RemoveInstruction(original_consumer);
      fusion_analysis_cache_.Invalidate(original_consumer_unique_id);
    }
    if (creates_multi_output_fusion) {
      // After a multi-output fusion was created, we need to rebuild the
      // HloDfsReachability data structure.
      reachability_ = HloDfsReachability::Build(computation_);
    }

    // Collect the instructions whose priorities need to be updated.
    for (HloInstruction* operand : fusion->operands()) {
      if (operand == original_producer ||
          HloPredicateIsOp<HloOpcode::kConstant, HloOpcode::kGetTupleElement>(
              operand)) {
        continue;
      }
      // Need to consider only instructions that are fusible, e.g., rng with
      // greater than one user is not fusible.
      if (!operand->IsFusible()) {
        continue;
      }

      to_update_priority_.insert(operand);
      // Update the consumers of this operand that we care about,
      // so we can do incremental update of the operand.
      operands_to_new_consumers_[operand].push_back(fusion);

      // We may need to reset `preferred_consumer_`, as we don't know yet
      // whether that fusion would still be valid.
      absl::MutexLock lock(preferred_consumer_mutex_);
      auto it = preferred_consumer_.find(operand);
      if (it != preferred_consumer_.end() && it->second == original_consumer) {
        preferred_consumer_.erase(it);
      }
    }
    // TODO(b/390559452): For multi-output fusion, we would also need to update
    // the priorities of the other consumers of `producer` with which we did not
    // fuse. For now, as we only allow multi-output fusion if there is just a
    // single fusible consumer, this is not needed.
    to_update_priority_.insert(fusion);
    updated_fusions_.insert(fusion);
  }

  // Removes data for the instruction.
  void RemoveInstruction(HloInstruction* instruction) {
    to_update_priority_.erase(instruction);
    updated_fusions_.erase(instruction);

    auto reverse_it = reverse_map_.find(instruction);
    if (reverse_it == reverse_map_.end()) {
      return;
    }
    producer_priority_queue_.erase(reverse_it->second);
    reverse_map_.erase(reverse_it);
    absl::MutexLock lock(preferred_consumer_mutex_);
    preferred_consumer_.erase(instruction);
  }

  // Returns a map from consumer to BlockLevelParameters. This is used to
  // determine if a producer-consumer fusion is a Triton fusion.
  absl::flat_hash_map<const HloInstruction*, BlockLevelParameters>
  GetCurrentBlockLevelParametersMap(bool use_multi_output_fusion) {
    absl::flat_hash_map<const HloInstruction*, BlockLevelParameters> result;

    for (const HloInstruction* consumer : current_consumers()) {
      FusionDeduplicationCache::FusionId id;
      {
        absl::MutexLock lock(fusion_deduplication_cache_mutex_);
        id = fusion_deduplication_cache_.GetFusionId(
            current_producer(), consumer, use_multi_output_fusion);
      }

      absl::MutexLock lock(tiled_run_time_data_cache_mutex_);
      auto tiled_rt_data_it = tiled_run_time_data_cache_.find(id);
      if (tiled_rt_data_it != tiled_run_time_data_cache_.end()) {
        if (const auto* tiled_rt_data =
                std::get_if<TiledRunTimeData>(&tiled_rt_data_it->second)) {
          result.insert({consumer, tiled_rt_data->block_level_parameters});
        }
      }
    }

    return result;
  }

  HloInstruction* current_producer() { return current_producer_; }

  const std::vector<HloInstruction*>& current_consumers() {
    return current_consumers_;
  }

 private:
  // Returns the priority of the producer based on its current operands and
  // users.
  [[nodiscard]] tsl::Future<Priority> CalculateProducerPriorityAsync(
      HloInstruction* producer) {
    // First cleanup any potentially remaining preferred consumer. We will
    // recompute it here.
    {
      absl::MutexLock lock(preferred_consumer_mutex_);
      preferred_consumer_.erase(producer);
    }
    // Bitcasts should always be fused first, since they are no-ops.
    if (IsFusibleBitcast(*producer)) {
      return absl::InfiniteDuration();
    }
    // We always fuse constants, but the cost model doesn't handle them very
    // well: fusing constants changes costs significantly. Also, there's no
    // point recomputing priorities. Therefore, we fuse all of them at the end.
    if (HloPredicateIsOp<HloOpcode::kConstant>(producer)) {
      return -absl::InfiniteDuration();
    }

    return CanFuseWithAllNonBitcastUsersAsync(producer).Map(
        [this, producer](
            const FusionDecision& fusion_decision) -> tsl::Future<Priority> {
          if (!fusion_decision) {
            return CalculatePriorityForIneligibleProducerAsync(producer,
                                                               fusion_decision);
          }
          return CalculatePriorityForFusibleProducer(producer);
        });
  }

  // Computes the priority of a producer that cannot be fused into all of its
  // non-bitcast users. Falls back to Triton multi-output fusion, and gives up
  // if that is not possible either.
  [[nodiscard]] tsl::Future<Priority>
  CalculatePriorityForIneligibleProducerAsync(
      HloInstruction* producer, const FusionDecision& fusion_decision) {
    // If we cannot fuse `producer` into all non-bitcast consumers, try
    // Triton multi-output fusion next.
    return FindPossibleConsumersForTritonMultiOutputFusionAsync(producer).Map(
        [this, producer, fusion_decision](
            const std::vector<HloInstruction*>& possible_consumers)
            -> absl::StatusOr<Priority> {
          if (CanFuseTritonMultiOutputWithSingleUser(producer,
                                                     possible_consumers)) {
            ABSL_ASSIGN_OR_RETURN(CombinedGpuPerformanceModel::RunTimes run_times,
                             combined_gpu_performance_model_.EstimateRunTimes(
                                 producer, cost_analysis_.get(),
                                 /*fused_consumers=*/possible_consumers));
            absl::MutexLock lock(preferred_consumer_mutex_);
            preferred_consumer_[producer] = possible_consumers[0];
            return run_times.time_unfused - run_times.time_fused;
          }
          // Don't fuse if we can't fuse in all users.
          if (fusion_process_dump_) {
            absl::MutexLock lock(fusion_process_dump_mutex_);
            auto* step = fusion_process_dump_->add_fusion_steps()
                             ->mutable_producer_ineligible();
            step->set_producer_name(producer->name());
            step->set_reason(fusion_decision.Explain());
          }
          if (dump_fusion_visualization_) {
            RegisterFusionState(*computation_,
                                absl::StrCat("Ineligible |", producer->name(),
                                             "|: ", fusion_decision.Explain()),
                                *producer);
          }
          return -absl::InfiniteDuration();
        });
  }

  // Computes the priority of a producer that can be fused into all of its
  // non-bitcast users.
  absl::StatusOr<Priority> CalculatePriorityForFusibleProducer(
      HloInstruction* producer) {
    auto removed_consumers_runtime_it =
        operands_to_removed_consumers_runtimes_.find(producer);
    bool is_incremental_update = removed_consumers_runtime_it !=
                                 operands_to_removed_consumers_runtimes_.end();
    absl::Span<HloInstruction* const> fused_consumers =
        is_incremental_update
            ? operands_to_new_consumers_.find(producer)->second
            : absl::MakeConstSpan(producer->users());
    // Note that `gpu_performance_model_cache_` may contain a runtime estimate
    // from the Triton cost model.
    ABSL_ASSIGN_OR_RETURN(CombinedGpuPerformanceModel::RunTimes run_times,
                     combined_gpu_performance_model_.EstimateRunTimes(
                         producer, cost_analysis_.get(), fused_consumers));
    Priority current_priority;
    if (is_incremental_update) {
      // subtract the runtimes of removed consumers
      const GpuPerformanceModel::RunTimes& removed_consumers_runtime =
          removed_consumers_runtime_it->second;
      run_times.time_unfused -= removed_consumers_runtime.time_unfused;
      run_times.time_fused -= removed_consumers_runtime.time_fused;
      // get the original priority
      const PriorityQueue::iterator& queue_it =
          FindOrDie(reverse_map_, producer);
      current_priority = queue_it->first.first;
    }

    if (fusion_process_dump_) {
      absl::MutexLock lock(fusion_process_dump_mutex_);
      auto* step =
          fusion_process_dump_->add_fusion_steps()->mutable_update_priority();
      step->set_producer_name(producer->name());
      for (auto* consumer : producer->users()) {
        step->add_consumer_names(std::string(consumer->name()));
      }
      step->set_us_fused(absl::ToDoubleMicroseconds(run_times.time_fused));
      step->set_us_unfused(absl::ToDoubleMicroseconds(run_times.time_unfused));
    }
    return current_priority + run_times.time_unfused - run_times.time_fused;
  }

  FusionDecision IsTritonSupported(const HloInstruction& instruction) {
    if (IsGenericTritonFusion(instruction)) {
      return FusionDecision::Allow();
    }

    auto is_unaligned_concat = [](const HloInstruction* instr) {
      // In PriorityFusion, concatenate operands must be aligned to a minimum
      // tile size (64) to avoid an expensive tiling search that cannot tile
      // across unaligned boundaries.
      const auto* concat = DynCast<HloConcatenateInstruction>(instr);
      return concat != nullptr &&
             !IsConcatenateAligned(*concat, /*min_fragment_size=*/64);
    };
    constexpr absl::string_view kUnalignedConcatReason =
        "Concatenate operand is not aligned for tiling in PriorityFusion.";
    if (instruction.opcode() != HloOpcode::kFusion) {
      if (is_unaligned_concat(&instruction)) {
        return FusionDecision::Forbid(kUnalignedConcatReason);
      }
      return IsTritonSupportedInstructionForFusion(
          instruction, device_info_->gpu_compute_capability());
    }
    const HloComputation& computation =
        *instruction.fused_instructions_computation();
    if (absl::c_any_of(computation.instructions(), is_unaligned_concat)) {
      return FusionDecision::Forbid(kUnalignedConcatReason);
    }
    return IsTritonSupportedFusionComputation(
        computation, device_info_->gpu_compute_capability());
  }

  [[nodiscard]] tsl::Future<TiledRunTimeDataOrError>
  GetTiledRunTimeDataCachedAsync(const HloInstruction* producer,
                                 const HloInstruction* consumer,
                                 bool use_multi_output_fusion = false) {
    FusionDeduplicationCache::FusionId fusion_id = [&]() {
      absl::MutexLock lock(fusion_deduplication_cache_mutex_);
      return fusion_deduplication_cache_.GetFusionId(producer, consumer,
                                                     use_multi_output_fusion);
    }();

    {
      absl::MutexLock lock(tiled_run_time_data_cache_mutex_);

      auto it = tiled_run_time_data_cache_.find(fusion_id);
      if (it != tiled_run_time_data_cache_.end()) {
        return it->second;
      }
    }

    std::unique_ptr<HloFusionAdaptor> fusion =
        HloFusionAdaptor::ForProducerConsumer(producer, consumer,
                                              use_multi_output_fusion);
    const HloFusionAdaptor& fusion_ref = *fusion;

    auto [promise, future] = tsl::MakePromise<TiledRunTimeDataOrError>();

    // `OnReady` rather than `Map`, for two reasons: the continuation has to
    // observe the error status in order to fold it into a `FusionDecision`,
    // and it writes the cache, which is a side effect that `Map` is explicitly
    // allowed to skip when it believes its result is unused.
    //
    // `fusion` is moved into the continuation because the cost model captures
    // the adaptor by reference; it has to outlive the future it returns.
    combined_gpu_performance_model_
        .TryFindBestTilingForFusionAsync(fusion_ref, tiling_search_executor_)
        .OnReady([this, fusion_id, fusion = std::move(fusion),
                  promise = std::move(promise)](
                     const absl::StatusOr<TiledRunTimeDataOrError>&
                         result_or_status) mutable {
          // Convert absl::Status into FusionDecision. We don't distinguish
          // between status and FusionDecision here, because both indicate that
          // tile analysis failed and we shouldn't fuse.
          TiledRunTimeDataOrError tiled_run_time_data_or_error =
              [&]() -> TiledRunTimeDataOrError {
            if (result_or_status.ok()) {
              return *result_or_status;
            }
            return FusionDecision::Forbid(
                absl::StrCat("TiledRunTimeDataOrError return status: ",
                             result_or_status.status().message()));
          }();

          if (const auto* fusion_decision =
                  std::get_if<FusionDecision>(&tiled_run_time_data_or_error)) {
            tiled_run_time_data_or_error = FusionDecision::Forbid(absl::StrCat(
                "Failed to tile the fusion: ", fusion_decision->Explain()));
          }

          {
            absl::MutexLock lock(tiled_run_time_data_cache_mutex_);
            tiled_run_time_data_cache_.emplace(fusion_id,
                                               tiled_run_time_data_or_error);
          }
          promise.Set(std::move(tiled_run_time_data_or_error));
        });

    return std::move(future);
  }

  [[nodiscard]] tsl::Future<FusionDecision> CanFuseTritonAsync(
      HloInstruction* producer, HloInstruction* consumer,
      bool use_multi_output_fusion = false) {
    if (!IsFusible(*producer)) {
      return FusionDecision::Forbid("the producer is not fusible");
    }

    if (!IsFusible(*consumer)) {
      return FusionDecision::Forbid("the consumer is not fusible");
    }

    // Check O(1) Triton eligibility flags before querying `ContainsScan` (which
    // may lock and lookup in `fusion_info_cache_`).
    if (!(IsGenericTritonFusion(*producer) ||
          IsGenericTritonFusion(*consumer) ||
          triton_heroless_fusion_enabled_)) {
      return FusionDecision::Forbid("triton heroless fusion is not enabled");
    }

    if (ContainsScan(*producer, &fusion_info_cache_) &&
        !IsGenericTritonFusion(*producer)) {
      return FusionDecision::Forbid(
          "epilogue fusion for a non-Triton scan is not supported");
    }

    if (ContainsScan(*consumer, &fusion_info_cache_)) {
      if (!IsGenericTritonFusion(*consumer)) {
        return FusionDecision::Forbid(
            "producer fusion into a non-Triton scan fusion is not supported");
      }
      if (!AllScansHaveDimSizeAtMost(*consumer, kMaxRowLocalScanDimSize) &&
          !IsCheapNoMemoryProducer(*producer)) {
        return FusionDecision::Forbid(
            absl::StrCat("producer fusion into scan fusions with a scan "
                         "dimension > ",
                         kMaxRowLocalScanDimSize, " is not supported"));
      }
    }

    if (auto fusion_decision = IsTritonSupported(*producer); !fusion_decision) {
      return fusion_decision;
    }

    if (auto fusion_decision = IsTritonSupported(*consumer); !fusion_decision) {
      return fusion_decision;
    }

    // Avoid cases where we'd create a fusion that hit limitations in ptxas
    // regarding the maximum number of parameters that can be passed to a
    // kernel.
    if (auto fits_budget = FusionFitsInParameterLimit(
            *consumer, *producer, /*is_consumer_producer_fusion=*/true);
        !fits_budget) {
      return fits_budget;
    }

    return GetTiledRunTimeDataCachedAsync(producer, consumer,
                                          use_multi_output_fusion)
        .Map([this, producer, consumer](
                 const TiledRunTimeDataOrError& tiled_run_time_data_or_error)
                 -> FusionDecision {
          if (const auto* fusion_decision =
                  std::get_if<FusionDecision>(&tiled_run_time_data_or_error)) {
            return *fusion_decision;
          }

          const TiledRunTimeData& tiled_run_time_data =
              std::get<TiledRunTimeData>(tiled_run_time_data_or_error);

          // This is our way to pass the runtime estimate to the
          // CalculatePriorities() function.
          // This is somewhat brittle as we currently don't distinguish between
          // ProducerConsumer fusion where we allow multi-output fusions to be
          // formed, and ProducerConsumer fusion where we don't allow it. Same
          // for the `block_level_parameters_cache_` down below. Currently we
          // only try out multi-output fusion if we cannot fuse into all
          // consumers, and it is tried last, so the final cached value should
          // be what we want.
          combined_gpu_performance_model_.GetCache().Set(
              *producer, *consumer, tiled_run_time_data.runtime_data.exec_time);

          return FusionDecision::Allow();
        });
  }

  [[nodiscard]] tsl::Future<FusionDecision> CanFuseAsync(
      HloInstruction* producer, HloInstruction* consumer) {
    // Don't fuse across a root instruction. There are situations when a root
    // instruction is not the last in the computation. Instructions after the
    // root are not necessary dead. They can be inputs to instructions with side
    // effects, like outfeed.
    if (producer == producer->parent()->root_instruction()) {
      return FusionDecision::Forbid(
          "not fusing into the output of the root instruction");
    }

    if (!IsFusible(*producer)) {
      return FusionDecision::Forbid("the producer is not fusible");
    }

    if (!IsFusible(*consumer)) {
      return FusionDecision::Forbid("the consumer is not fusible");
    }

    // Fusing with Triton is our preferred choice. If the producer-consumer
    // fusion is supported by Triton and all necessary flags are enabled, the
    // result will be a Triton fusion. If either `producer` or `consumer` is
    // already a Triton fusion, we can fuse only if the result will also be a
    // Triton fusion.
    //
    // Otherwise, we'll check if the fusion is supported by the emitter.
    return CanFuseTritonAsync(producer, consumer)
        .Map([this, producer, consumer](
                 const FusionDecision& can_fuse_triton) -> FusionDecision {
          if (IsGenericTritonFusion(*producer) ||
              IsGenericTritonFusion(*consumer) || can_fuse_triton) {
            return can_fuse_triton;
          }

          if (dump_fusion_visualization_) {
            RegisterFusionState(
                *computation_,
                absl::StrCat("Cannot fuse producer |", producer->name(),
                             "| with consumer |", consumer->name(),
                             "| using Triton (will try fallback): ",
                             can_fuse_triton.Explain()),
                *consumer, producer);
          }

          return CanFuseWithNativeEmitter(producer, consumer);
        });
  }

  // Checks whether `producer` can be fused into `consumer` using native
  // emitters.
  FusionDecision CanFuseWithNativeEmitter(HloInstruction* producer,
                                          HloInstruction* consumer) {
    if (IsFusibleBitcast(*consumer)) {
      return FusionDecision::Forbid(
          "not fusing into a single bitcast as consumer");
    }

    // Scatter is special as it has no elemental version but is still input
    // fusible. Block attempts to create scatter fusions we can't codegen.
    if (auto can_fuse = CanEmitInputFusedScatter(*producer, *consumer);
        !can_fuse) {
      return can_fuse;
    }

    // Avoid fusing reduce into reduce. Our cost model doesn't currently
    // understand this case due to a lack of tiling analysis. Query
    // `fusion_info_cache_` to avoid repeatedly traversing the producer and
    // consumer fusion computations on every candidate pair.
    // TODO(b/312200883): Remove this.
    if (ContainsSignificantReduce(*producer, &fusion_info_cache_) &&
        ContainsSignificantReduce(*consumer, &fusion_info_cache_)) {
      return FusionDecision::Forbid(
          "both the producer and the consumer contain a reduce");
    }

    // Avoid doing fusions into the output of a reduction fusion when it would
    // switch away from the reduction emitter (e.g. to the loop or concatenate
    // emitter, which would emit the reduction as a sequential elemental loop).
    // TODO(b/312686229): Cost model should handle this.
    const auto& analysis = fusion_analysis_cache_.Get(*producer);
    if (analysis.emitter_fusion_kind() ==
        HloFusionAnalysis::EmitterFusionKind::kReduction) {
      const auto& analysis_fused =
          fusion_analysis_cache_.Get(*producer, *consumer);
      if (analysis_fused.emitter_fusion_kind() !=
          HloFusionAnalysis::EmitterFusionKind::kReduction) {
        return FusionDecision::Forbid(
            "fusion into output of a reduce fusion would drop the reduction "
            "emitter");
      }
    }

    // Avoid cases where we'd create a fusion that hit limitations in ptxas.
    // Would be nice to model this with cost instead.
    if (auto fits_budget = FusionFitsInBudget(
            *consumer, *producer, *device_info_,
            /*is_consumer_producer_fusion=*/true, &fusion_info_cache_);
        !fits_budget) {
      return fits_budget;
    }

    // Also check that our emitter can handle the fusion node. We currently can
    // have exponential time/memory requirements for emitting certain fusion
    // kernels, in which case we don't want to fuse.
    // TODO(b/119692968): Remove this once we have fixed our fusion emitter.
    if (cost_analysis_->ProducerConsumerMergedTooLarge(*producer, *consumer)) {
      return FusionDecision::Forbid(
          "the fusion would result in an overly large code duplication");
    }

    if (WouldOverBroadcastReductionInLoopFusion(producer, consumer)) {
      return FusionDecision::Forbid(
          "not fusing a reduction into a loop fusion that replicates or "
          "broadcasts it across a much larger output domain");
    }

    return InstructionFusion::ShouldFuseInPlaceOp(producer, consumer,
                                                  alias_info_, std::nullopt);
  }

  // Returns whether fusing `producer` into `consumer` would create a `kLoop`
  // fusion that re-evaluates a reduction across a much larger iteration domain
  // (at least 16x the reduction's input elements in total evaluations and at
  // least 256K excess output threads). Below this threshold (e.g. same-shape
  // softmax stages or small-batch consumers), keeping the computation fused
  // avoids extra kernel launch and memory traffic overhead.
  bool WouldOverBroadcastReductionInLoopFusion(const HloInstruction* producer,
                                               const HloInstruction* consumer) {
    constexpr int64_t kMinOverBroadcastRatio = 16;
    constexpr int64_t kMinOverBroadcastExcessElements = 256 * 1024;

    std::optional<int64_t> min_reduce_input_elements =
        GetMinReduceInputElements(*producer, &fusion_info_cache_);
    if (!min_reduce_input_elements.has_value()) {
      return false;
    }

    const Shape& consumer_root_shape =
        consumer->shape().IsTuple() && !consumer->shape().tuple_shapes().empty()
            ? consumer->shape().tuple_shapes(0)
            : consumer->shape();
    if (!consumer_root_shape.IsArray() ||
        consumer_root_shape.is_unbounded_dynamic()) {
      return false;
    }
    int64_t consumer_elements = ShapeUtil::ElementsIn(consumer_root_shape);
    if (consumer_elements - *min_reduce_input_elements <
        kMinOverBroadcastExcessElements) {
      return false;
    }

    float utilization_by_this_consumer = 0;
    int64_t producer_replication = 0;
    bool feeds_per_thread_scalar_operand = false;
    for (int64_t i = 0; i < consumer->operand_count(); ++i) {
      if (consumer->operand(i) == producer ||
          (consumer->operand(i)->opcode() == HloOpcode::kGetTupleElement &&
           consumer->operand(i)->operand(0) == producer)) {
        utilization_by_this_consumer +=
            cost_analysis_->operand_utilization(*consumer, i);
        if (consumer->opcode() == HloOpcode::kFusion) {
          const HloInstruction* fused_param = consumer->fused_parameter(i);
          producer_replication +=
              static_cast<int64_t>(cost_analysis_->IrSize(*fused_param));
          if (!feeds_per_thread_scalar_operand) {
            feeds_per_thread_scalar_operand =
                ParameterFeedsPerThreadScalarOperand(*fused_param);
          }
        } else if (!feeds_per_thread_scalar_operand) {
          feeds_per_thread_scalar_operand =
              IsScalarOperandEvaluatedPerThread(*consumer, i);
        }
      }
    }

    if (producer_replication <= 1 && utilization_by_this_consumer <= 1.0f &&
        !feeds_per_thread_scalar_operand) {
      return false;
    }

    const HloFusionAnalysis& analysis_fused =
        fusion_analysis_cache_.Get(*producer, *consumer);
    if (analysis_fused.emitter_fusion_kind() !=
        HloFusionAnalysis::EmitterFusionKind::kLoop) {
      return false;
    }

    // `InPlaceDynamicUpdateSliceFusion` launches threads over `update`'s shape
    // (`operand(1)`) rather than `dest`'s shape (`consumer->shape()`).
    if (IsDynamicUpdateSliceFusion(analysis_fused.fusion_spec()) &&
        CanEmitFusedDynamicUpdateSlice(analysis_fused.fusion())
            .value_or(false)) {
      std::vector<HloInstructionAdaptor> dus_ops =
          GetOutputDefiningDynamicUpdateSlices(analysis_fused.fusion_roots());
      if (!dus_ops.empty()) {
        HloInstructionAdaptor update_op = dus_ops.front().GetOperand(1);
        const Shape& update_shape = update_op.shape();
        if (!update_shape.IsArray() || update_shape.is_unbounded_dynamic()) {
          return false;
        }
        consumer_elements = ShapeUtil::ElementsIn(update_shape);
        if (consumer_elements - *min_reduce_input_elements <
            kMinOverBroadcastExcessElements) {
          return false;
        }
      }
    }

    int64_t replication_factor = std::max<int64_t>(1, producer_replication);
    return absl::int128(consumer_elements) * replication_factor >=
           absl::int128(*min_reduce_input_elements) * kMinOverBroadcastRatio;
  }

  [[nodiscard]] tsl::Future<FusionDecision> CanFuseCachedAsync(
      HloInstruction* producer, HloInstruction* consumer) {
    {
      absl::MutexLock lock(can_fuse_cache_mutex_);
      // Use `find(producer)` rather than `operator[]` on cache lookup so a
      // cache miss does not default-construct an empty inner `flat_hash_map`.
      auto producer_it = can_fuse_cache_.find(producer);
      if (producer_it != can_fuse_cache_.end()) {
        auto it = producer_it->second.find(consumer);
        if (it != producer_it->second.end()) {
          return it->second;
        }
      }
    }
    return CanFuseAsync(producer, consumer)
        .Map([this, producer, consumer](
                 const FusionDecision& fusion_decision) -> FusionDecision {
          // The lock is required, because writing to a flat_hash_map is not
          // thread-safe even for different keys. We never call this computation
          // concurrently for the same producer, so it's guaranteed that we
          // don't override any value.
          {
            absl::MutexLock lock(can_fuse_cache_mutex_);
            can_fuse_cache_[producer].insert_or_assign(consumer,
                                                       fusion_decision);
          }

          return fusion_decision;
        });
  }

  // Checks whether any operand of `consumer` is reachable from `producer`
  // following user edges in the HLO graph. If that is the case, we would
  // introduce a cycle by fusing `producer` into `consumer`.
  bool OperandReachableFromProducer(const HloInstruction* producer,
                                    const HloInstruction* consumer) {
    for (const auto* consumer_operand : consumer->operands()) {
      CHECK(reachability_->IsPresent(consumer_operand) &&
            reachability_->IsPresent(producer))
          << "Reachability map is incomplete. This should never "
             "happen.";
      if (producer != consumer_operand &&
          reachability_->IsReachable(producer, consumer_operand)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] tsl::Future<std::vector<HloInstruction*>>
  FindPossibleConsumersForTritonMultiOutputFusionAsync(
      HloInstruction* producer) {
    bool triton_multi_output_fusion_enabled =
        producer->GetModule()
            ->config()
            .debug_options()
            .xla_gpu_unsupported_enable_triton_multi_output_fusion();
    // The empty results below are spelled out because `return {}` would
    // default-construct an invalid future rather than a ready empty vector.
    if (!triton_multi_output_fusion_enabled) {
      return std::vector<HloInstruction*>{};
    }
    // Don't fuse across a root instruction. There are situations when a root
    // instruction is not the last in the computation. Instructions after the
    // root are not necessary dead. They can be inputs to instructions with side
    // effects, like outfeed.
    if (producer == producer->parent()->root_instruction()) {
      return std::vector<HloInstruction*>{};
    }
    std::vector<tsl::Future<HloInstruction*>> candidates;
    for (HloInstruction* user : producer->users()) {
      if (IsFusibleBitcast(*user)) {
        continue;
      }
      candidates.push_back(
          CanFuseTritonAsync(producer, user, /*use_multi_output_fusion=*/true)
              .Map([user](const FusionDecision& decision) -> HloInstruction* {
                return decision ? user : nullptr;
              }));
    }

    // `tsl::JoinFutures` returns an invalid future for an empty span.
    if (candidates.empty()) {
      return std::vector<HloInstruction*>{};
    }
    return tsl::JoinFutures(absl::MakeSpan(candidates))
        .Map([this, producer](const std::vector<HloInstruction*>& results) {
          std::vector<HloInstruction*> possible_consumers;
          for (HloInstruction* user : results) {
            if (user != nullptr &&
                !OperandReachableFromProducer(producer, user)) {
              possible_consumers.push_back(user);
            }
          }
          return possible_consumers;
        });
  }

  FusionDecision CanFuseTritonMultiOutputWithSingleUser(
      HloInstruction* producer,
      const std::vector<HloInstruction*>& possible_consumers) {
    if (possible_consumers.empty()) {
      return FusionDecision::Forbid("No users to fuse");
    }

    if (possible_consumers.size() != 1) {
      // TODO(b/390559452): If there are several possible consumers to fuse
      // with, decide which one is best. Also depends on what further fusions
      // might be possible, needs checking the reachability graph.
      return FusionDecision::Forbid("more than one consumer to fuse with");
    }
    return FusionDecision::Allow();
  }

  // Records that `producer` cannot be fused into `user`.
  void RecordUnfusableUser(HloInstruction* producer, HloInstruction* user,
                           const FusionDecision& fusion_decision) {
    VLOG(10) << "Cannot fuse " << producer->name() << " with " << user->name()
             << ", because: " << fusion_decision.Explain();
    if (dump_fusion_visualization_) {
      RegisterFusionState(
          *computation_,
          absl::StrCat("Cannot fuse producer |", producer->name(),
                       "| with consumer |", user->name(),
                       "|: ", fusion_decision.Explain()),
          *user, producer);
    }
  }

  [[nodiscard]] tsl::Future<FusionDecision> CanFuseWithAllNonBitcastUsersAsync(
      HloInstruction* producer) {
    if (producer->users().empty()) {
      return FusionDecision::Forbid("No users to fuse");
    }
    if (absl::c_all_of(producer->users(), [&](const HloInstruction* user) {
          return IsFusibleBitcast(*user);
        })) {
      return FusionDecision::Forbid(
          "not fusing because there are only bitcast users");
    }
    return CheckUsersFrom(producer, /*index=*/0);
  }

  // Walks the users of `producer` in order starting at `index`, stopping at the
  // first one that `producer` cannot be fused into.
  [[nodiscard]] tsl::Future<FusionDecision> CheckUsersFrom(
      HloInstruction* producer, size_t index) {
    absl::Span<HloInstruction* const> users =
        absl::MakeConstSpan(producer->users());
    for (size_t i = index; i < users.size(); ++i) {
      HloInstruction* user = users[i];
      if (IsFusibleBitcast(*user)) {
        continue;
      }

      tsl::Future<FusionDecision> decision_future =
          CanFuseCachedAsync(producer, user);
      if (!decision_future.IsKnownReady()) {
        // Suspend, and resume the walk once the decision arrives.
        return decision_future.Map(
            [this, producer, user, i](const FusionDecision& fusion_decision)
                -> tsl::Future<FusionDecision> {
              if (!fusion_decision) {
                RecordUnfusableUser(producer, user, fusion_decision);
                return fusion_decision;
              }
              return CheckUsersFrom(producer, i + 1);
            });
      }

      // Does not block: the future is already resolved.
      FusionDecision fusion_decision =
          AwaitFusionDecision(std::move(decision_future));
      if (!fusion_decision) {
        RecordUnfusableUser(producer, user, fusion_decision);
        return fusion_decision;
      }
    }
    return FusionDecision::Allow();
  }

  // Store computation for cost analysis.
  HloComputation* computation_;

  const se::DeviceDescription* device_info_;

  // Cost Analysis that is used to estimate the cost of a fusion.
  std::unique_ptr<GpuHloCostAnalysis> cost_analysis_;

  // Combined performance model.
  CombinedGpuPerformanceModel combined_gpu_performance_model_;

  // The priority queue of producers, implemented as an ordered map, where a
  // key is a pair: the first element is the priority and the second element is
  // the unique ID of the instruction to break ties.
  using PriorityQueue = std::map<std::pair<Priority, int64_t>, HloInstruction*>;
  PriorityQueue producer_priority_queue_;

  // A reverse map that helps find an instruction in the priority queue.
  absl::flat_hash_map<HloInstruction*, PriorityQueue::iterator> reverse_map_;

  // Stores a mapping from the producer to the preferred consumer to fuse into.
  // This is only used in case that we want to use ProducerConsumer multi-output
  // fusion.
  absl::flat_hash_map<HloInstruction*, HloInstruction*> preferred_consumer_
      ABSL_GUARDED_BY(preferred_consumer_mutex_);
  absl::Mutex preferred_consumer_mutex_;

  // The current producer being visited.
  HloInstruction* current_producer_;

  // The current consumers being visited.
  std::vector<HloInstruction*> current_consumers_;

  // The set of producers whose priorities need to be updated. Their
  // priorities are changed because their neighbors got fused, but we delay
  // the priority updates until current_consumers_ becomes empty. This is to
  // avoid recomputing priorities multiple times before we dequeue a new
  // producer.
  absl::flat_hash_set<HloInstruction*> to_update_priority_;
  // The subset of `to_update_priority_` consisting of newly created or modified
  // fusion instructions whose HLO cost analysis and standalone performance
  // model cache entries need to be updated before recomputing priorities.
  absl::flat_hash_set<HloInstruction*> updated_fusions_;
  absl::flat_hash_map<HloInstruction*, std::vector<HloInstruction*>>
      operands_to_new_consumers_;
  absl::flat_hash_map<HloInstruction*, GpuPerformanceModel::RunTimes>
      operands_to_removed_consumers_runtimes_;
  // Proto with structured logs of fusion decisions. Used only for debugging. If
  // null, logging is disabled.
  FusionProcessDumpProto* fusion_process_dump_;
  absl::Mutex fusion_process_dump_mutex_;

  tsl::thread::ThreadPool* thread_pool_;

  // Executor that the per-tiling-candidate cost model evaluations are fanned
  // out onto, or null to evaluate them inline. See `TilingSearchExecutor` for
  // why fanning out requires both a thread pool and an MLIRContext pool.
  tsl::Executor* absl_nullable tiling_search_executor_;

  HloFusionAnalysisCache& fusion_analysis_cache_;

  FusionDeduplicationCache& fusion_deduplication_cache_
      ABSL_GUARDED_BY(fusion_deduplication_cache_mutex_);
  absl::Mutex fusion_deduplication_cache_mutex_;

  // Caches result of can_fuse for a (producer, consumer) pair. A cache entry is
  // invalidated if producer or consumer is modified.
  absl::flat_hash_map<
      const HloInstruction*,
      absl::flat_hash_map<const HloInstruction*, FusionDecision>>
      can_fuse_cache_;
  absl::Mutex can_fuse_cache_mutex_;

  absl::flat_hash_map<FusionDeduplicationCache::FusionId,
                      TiledRunTimeDataOrError>
      tiled_run_time_data_cache_
          ABSL_GUARDED_BY(tiled_run_time_data_cache_mutex_);
  absl::Mutex tiled_run_time_data_cache_mutex_;

  // Cache for `FusionFitsInBudget` to avoid recomputing expensive properties
  // like shared memory usage or number of unnested reductions of fusion nodes.
  FusionInfoCache fusion_info_cache_;

  // Allows evaluation of whether an HloInstruction is an ancestor of another
  // HloInstruction.
  std::unique_ptr<HloDfsReachability> reachability_;

  // If true, redirect all fusion decisions to Triton fusion.
  bool triton_heroless_fusion_enabled_;

  const AliasInfo* alias_info_;

  bool dump_fusion_visualization_;
};

}  // namespace

// Return true, if instr is a small constant.
//
// There is not single definition for what is a small constant in XLA.
// ThunkEmitter::EmitConstant treats as small only constants of 1 element.
// HloPrintOptions::print_large_constants is effective for constants larger
// than 10 elements.
//
// This function matches the emitter logic.
bool IsSmallConstant(const HloInstruction* instr) {
  return HloPredicateIsOp<HloOpcode::kConstant>(instr) &&
         instr->shape().IsArray() && ShapeUtil::ElementsIn(instr->shape()) <= 1;
}

bool PriorityFusion::ConsumeFuel(HloInstruction* producer,
                                 HloInstruction* consumer) {
  return xla::ConsumeFuel(name(), /*ran_out_of_fuel_msg=*/[&] {
    return absl::StrFormat("Not fusing producer %s with consumer %s",
                           producer->name(), consumer->name());
  });
}

FusionDecision PriorityFusion::CanFuseConstant(const HloInstruction* constant,
                                               const HloInstruction* user) {
  // If user is a scatter, verify that we can fuse the constant correctly.
  if (auto fusion_decision = CanEmitInputFusedScatter(*constant, *user);
      !fusion_decision) {
    return fusion_decision;
  }

  // If user is a Triton fusion, verify that the constant is supported
  // by Triton.
  //
  // Note: `IsFusible` should not be used for Triton fusions. Generally,
  // `IsFusible` returns `false` for Triton fusions, because Triton fusions have
  // kCustom fusion kind, but sometimes `IsFusible` will return `true` if the
  // fusion contains only elementwise instructions.
  // We can always fuse a producer into Triton fusions if the producer is
  // supported by Triton, so it's enough to check if the constant is supported.
  if (IsGenericTritonFusion(*user)) {
    return IsTritonSupportedInstruction(*constant,
                                        device_info_.gpu_compute_capability());
  }

  // Verify that the user is fusible.
  if (!IsFusible(*user)) {
    return FusionDecision::Forbid("User is not fusible");
  }

  return FusionDecision::Allow();
}

absl::StatusOr<bool> PriorityFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_SCOPED_LOGGING_TIMER("PriorityFusion::RunImpl");
  bool dump_enabled =
      DumpingEnabledForHloPass(name(), module->config().debug_options());
  if (dump_enabled) {
    fusion_process_dump_ = std::make_unique<FusionProcessDumpProto>();
    *fusion_process_dump_->mutable_gpu_device_info() = device_info_.ToProto();
  }

  // Compute the computations within which more fusion is possible.
  auto fusible_computations =
      GetFusibleComputations(*module, execution_threads);

  if (dump_enabled) {
    fusion_process_dump_->set_hlo_module_before_fusion(
        module->ToString(HloPrintOptions::ShortParsable()));
  }

  bool triton_heroless_fusion_enabled =
      module->config()
          .debug_options()
          .xla_gpu_experimental_enable_triton_heroless_priority_fusion();

  FusionDeduplicationCache fusion_deduplication_cache =
      FusionDeduplicationCache::Create(*module, IsFusible);

  bool changed = false;
  for (auto* computation : fusible_computations) {
    CHECK(!computation->IsFusionComputation());

    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<PriorityFusionQueue> fusion_queue,
        PriorityFusionQueue::Create(
            computation, cost_analysis_options_, &device_info_,
            fusion_process_dump_.get(), thread_pool_, mlir_context_,
            fusion_analysis_cache_, fusion_deduplication_cache,
            triton_heroless_fusion_enabled, alias_info_, mlir_context_pool_));

    while (fusion_queue->DequeueNextProducer()) {
      auto producer = fusion_queue->current_producer();

      auto preferred_consumer = fusion_queue->GetPreferredConsumer(producer);
      std::vector<HloInstruction*> consumers =
          fusion_queue->current_consumers();
      bool use_multi_output_fusion = preferred_consumer.has_value();
      int64_t pre_fusion_producer_id = producer->unique_id();
      absl::flat_hash_set<int64_t> pre_fusion_consumer_ids;
      absl::flat_hash_map<const HloInstruction*, BlockLevelParameters>
          block_level_parameters_map =
              fusion_queue->GetCurrentBlockLevelParametersMap(
                  use_multi_output_fusion);

      for (auto* consumer : consumers) {
        // Don't fuse into single bitcasts. We ignore them in the check
        // CanFuseWithAllNonBitcastUsers(), so we need to check it here.
        if (IsFusibleBitcast(*consumer)) {
          continue;
        }
        if (!ConsumeFuel(producer, consumer)) {
          continue;
        }

        VLOG(5) << "next: " << consumer->name() << "(" << consumer << ") + "
                << producer->name() << "(" << producer << ")";

        int64_t consumer_operand_index = consumer->operand_index(producer);

        fusion_queue->PreFusion(producer, consumer);
        int64_t consumer_pre_fusion_id = consumer->unique_id();
        pre_fusion_consumer_ids.insert(consumer_pre_fusion_id);
        auto fusion_instruction =
            Fuse(producer, consumer, use_multi_output_fusion);
        auto backend_config_it = block_level_parameters_map.find(consumer);
        if (backend_config_it != block_level_parameters_map.end()) {
          ABSL_RETURN_IF_ERROR(fusion_instruction->set_backend_config(
              GetTritonGpuBackendConfig(backend_config_it->second)));
          fusion_instruction->set_fusion_kind(
              HloInstruction::FusionKind::kCustom);
        }
        fusion_queue->OnFusingInstruction(fusion_instruction, producer,
                                          consumer, consumer_operand_index,
                                          consumer_pre_fusion_id);

        changed = true;
      }

      fusion_queue->ComputeRuntimesOfRemovedConsumers();
      if (use_multi_output_fusion || producer->user_count() == 0) {
        fusion_queue->InvalidateCaches(producer);
        fusion_queue->RemoveInstruction(producer);
        fusion_analysis_cache_.Invalidate(pre_fusion_producer_id);
        // When we use ProducerConsumer multi-output fusion, `producer` will
        // have been removed already.
        if (!use_multi_output_fusion) {
          producer->DetachFromOperandsAndUsers();
          ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(producer));
        }
      }

      for (auto* consumer : consumers) {
        fusion_queue->InvalidateCaches(consumer);
      }
      for (auto consumer_id : pre_fusion_consumer_ids) {
        fusion_analysis_cache_.Invalidate(consumer_id);
      }
      ABSL_RETURN_IF_ERROR(fusion_queue->UpdatePriorities());
    }

    // Fuse all constants.
    std::vector<HloInstruction*> constants;
    for (auto* instruction : computation->instructions()) {
      // Small constants should be fused, because they can be folded and
      // codegened efficiently.
      // Fusing large constants doesn't give much benefits, because they're
      // treated like parameters and read from global memory anyway. Fusion
      // and duplication of large constants can, however, cause problems if we
      // want to dump hlo and parse back, because in that case duplicated
      // constants will be filled with different data.
      if (IsSmallConstant(instruction)) {
        constants.push_back(instruction);
      }
    }

    for (auto* constant : constants) {
      auto users = constant->users();
      for (auto* user : users) {
        if (CanFuseConstant(constant, user)) {
          Fuse(constant, user);
          changed = true;
        }
      }
    }
  }

  // FusionAnalysis cache uses unique_id as key. IDs are only unique inside one
  // module. It's important to fully clear the cache if the same instance of the
  // pass will be called on a different module.
  fusion_analysis_cache_.Clear();

  if (dump_enabled) {
    DumpPerModuleProtobufToFile(*module, *fusion_process_dump_,
                                module->config().debug_options(),
                                "priority_fusion_dump");
  }

  return changed;
}

HloInstruction::FusionKind PriorityFusion::ChooseKind(
    const HloInstruction* producer, const HloInstruction* consumer) {
  // Derive kInput/kLoop fusion kinds from fusion analysis. This shouldn't
  // matter but some passes downstream still query these instead of fusion
  // analysis.
  const auto& analysis = fusion_analysis_cache_.Get(*producer, *consumer);
  switch (analysis.emitter_fusion_kind()) {
    case HloFusionAnalysis::EmitterFusionKind::kLoop:
      return HloInstruction::FusionKind::kLoop;
    case HloFusionAnalysis::EmitterFusionKind::kTriton:
    case HloFusionAnalysis::EmitterFusionKind::kCustomFusion:
    case HloFusionAnalysis::EmitterFusionKind::kCuDnn:
    case HloFusionAnalysis::EmitterFusionKind::kSort:
    case HloFusionAnalysis::EmitterFusionKind::kTensorIr:
    case HloFusionAnalysis::EmitterFusionKind::kThreadBlockSpecialized:
      return HloInstruction::FusionKind::kCustom;
    case HloFusionAnalysis::EmitterFusionKind::kConcatenate:
    case HloFusionAnalysis::EmitterFusionKind::kReduction:
    case HloFusionAnalysis::EmitterFusionKind::kTranspose:
    case HloFusionAnalysis::EmitterFusionKind::kScatter:
      return HloInstruction::FusionKind::kInput;
  }
}

HloInstruction* PriorityFusion::Fuse(HloInstruction* producer,
                                     HloInstruction* consumer,
                                     bool use_multi_output_fusion) {
  VLOG(2) << "Fusing " << producer->ToString() << " into "
          << consumer->ToString();

  HloComputation* computation = consumer->parent();
  auto kind = ChooseKind(producer, consumer);
  HloInstruction* fusion_instruction = consumer;

  if (HloPredicateIsNotOp<HloOpcode::kFusion>(fusion_instruction)) {
    fusion_instruction = computation->AddInstruction(
        HloInstruction::CreateFusion(consumer->shape(), kind, consumer));
    CHECK_OK(computation->ReplaceInstruction(consumer, fusion_instruction));
  } else if (kind != fusion_instruction->fusion_kind()) {
    fusion_instruction->set_fusion_kind(kind);
  }

  fusion_instruction->set_called_computations_execution_thread(
      computation->execution_thread());

  if (HloPredicateIsOp<HloOpcode::kFusion>(producer)) {
    if (use_multi_output_fusion) {
      fusion_instruction->MergeFusionInstructionIntoMultiOutput(producer);
    } else {
      fusion_instruction->MergeFusionInstruction(producer);
    }
  } else {
    if (use_multi_output_fusion) {
      fusion_instruction->FuseInstructionIntoMultiOutput(producer);
      // MergeFusionInstructionIntoMultiOutput already removes `producer` from
      // the computation. Do the same here, so that we have the invariant that
      // the producer has been cleaned up when multi-output fusion is used.
      CHECK_EQ(0, producer->user_count());
      CHECK_OK(producer->parent()->RemoveInstruction(producer));
    } else {
      fusion_instruction->FuseInstruction(producer);
    }
  }

  if (fusion_instruction != consumer) {
    VLOG(2) << "       created new fusion: " << fusion_instruction->ToString();
  }

  return fusion_instruction;
}

}  // namespace gpu
}  // namespace xla
