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

#include "xla/hlo/transforms/instruction_fusion.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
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
#include "absl/log/vlog_is_on.h"
#include "absl/numeric/bits.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/platform/errors.h"
// The source_location.h is not available in open source.
#if defined(PLATFORM_GOOGLE)
#endif  // PLATFORM_GOOGLE
#include "absl/status/status_macros.h"
#include "absl/types/span.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_operand_index.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/fusion_queue.h"
#include "xla/map_util.h"
#include "xla/service/call_graph.h"
#include "xla/service/hlo_graph_dumper.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"

namespace xla {
namespace {

// These nodes can always be duplicated into consumers, even if
// InstructionFusion::may_duplicate_ is false.
//
// In general these should be nodes that get *cheaper* the more they're
// duplicated (and fused into consumers).
//
// TODO(jlebar): Duplicating instructions when we have a variable called "may
// duplicate" that's equal to false is not pretty.
bool IsAlwaysDuplicable(const HloInstruction& instruction) {
  // We are always willing to duplicate a widening type-conversion instruction
  // if it means we can fuse the convert into a consumer.  This allows the
  // consumer to read less memory, which is almost always a performance win.
  return (instruction.opcode() == HloOpcode::kConvert &&
          ShapeUtil::ByteSizeOf(instruction.operand(0)->shape()) <
              ShapeUtil::ByteSizeOf(instruction.shape())) ||
         instruction.opcode() == HloOpcode::kBroadcast;
}
}  // namespace

/*static*/ bool InstructionFusion::IsExpensive(
    const HloInstruction& instruction) {
  namespace m = match;

  switch (instruction.opcode()) {
    // Cheap instructions.
    case HloOpcode::kAdd:
    case HloOpcode::kAnd:
    case HloOpcode::kBitcast:
    case HloOpcode::kBitcastConvert:
    case HloOpcode::kBroadcast:
    case HloOpcode::kCeil:
    case HloOpcode::kClamp:
    case HloOpcode::kClz:
    case HloOpcode::kCompare:
    case HloOpcode::kComplex:
    case HloOpcode::kConcatenate:
    case HloOpcode::kConstant:
    case HloOpcode::kConvert:
    case HloOpcode::kCopy:
    case HloOpcode::kCopyDone:
    case HloOpcode::kCopyStart:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kFloor:
    case HloOpcode::kFma:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kImag:
    case HloOpcode::kInfeed:
    case HloOpcode::kIota:
    case HloOpcode::kIsFinite:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kMultiply:
    case HloOpcode::kMulhi:
    case HloOpcode::kNegate:
    case HloOpcode::kNot:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kOr:
    case HloOpcode::kXor:
    case HloOpcode::kOutfeed:
    case HloOpcode::kPad:
    case HloOpcode::kPartitionId:
    case HloOpcode::kPopulationCount:
    case HloOpcode::kReal:
    case HloOpcode::kReducePrecision:
    case HloOpcode::kReplicaId:
    case HloOpcode::kReshape:
    case HloOpcode::kDynamicReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kSelect:
    case HloOpcode::kShiftLeft:
    case HloOpcode::kShiftRightArithmetic:
    case HloOpcode::kShiftRightLogical:
    case HloOpcode::kShuffle:
    case HloOpcode::kSlice:
    case HloOpcode::kStochasticConvert:
    case HloOpcode::kSubtract:
    case HloOpcode::kTranspose:
    case HloOpcode::kTuple:
      return false;

    // Cheap instructions for reals, but expensive for complex.
    case HloOpcode::kAbs:
    case HloOpcode::kCos:
    case HloOpcode::kSign:
    case HloOpcode::kSin:
    case HloOpcode::kSinh:
    case HloOpcode::kTan:
      return ShapeUtil::ElementIsComplex(instruction.shape());

    // We say that integer div/mod by a constant is cheap because it gets
    // compiled down to multiplies and shifts, and we consider those to be
    // cheap.
    case HloOpcode::kDivide:
    case HloOpcode::kRemainder:
      return !ShapeUtil::ElementIsIntegral(instruction.shape()) ||
             !Match(instruction.operand(1),
                    m::AnyOf<const HloInstruction>(
                        m::ConstantEffectiveScalar(),
                        m::Broadcast(m::ConstantEffectiveScalar())));

    // Expensive instructions or unusual instructions for which fusion is
    // nonsensical.
    case HloOpcode::kAcos:
    case HloOpcode::kAcosh:
    case HloOpcode::kAsin:
    case HloOpcode::kAsinh:
    case HloOpcode::kAddDependency:
    case HloOpcode::kAfterAll:
    case HloOpcode::kAtan2:
    case HloOpcode::kAtanh:
    case HloOpcode::kAsyncStart:
    case HloOpcode::kAsyncUpdate:
    case HloOpcode::kAsyncDone:
    case HloOpcode::kBatchNormGrad:
    case HloOpcode::kCosh:
    case HloOpcode::kBatchNormInference:
    case HloOpcode::kBatchNormTraining:
    case HloOpcode::kCall:
    case HloOpcode::kCholesky:
    case HloOpcode::kConditional:
    case HloOpcode::kConvolution:
    case HloOpcode::kAllGather:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kAllReduce:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kAllToAll:
    case HloOpcode::kCollectiveBroadcast:
    case HloOpcode::kCollectiveReduce:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kCollectivePermuteDone:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kCustomCall:
    case HloOpcode::kDot:
    case HloOpcode::kErf:
    case HloOpcode::kExp:
    case HloOpcode::kExp2:
    case HloOpcode::kExpm1:
    case HloOpcode::kFft:
    case HloOpcode::kFusion:
    case HloOpcode::kGather:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kLog2:
    case HloOpcode::kLogistic:
    case HloOpcode::kMap:
    case HloOpcode::kParameter:
    case HloOpcode::kPower:
    case HloOpcode::kRaggedAllToAll:
    case HloOpcode::kRaggedDot:
    case HloOpcode::kRecv:
    case HloOpcode::kRecvDone:
    case HloOpcode::kReduce:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kRng:
    case HloOpcode::kRngGetAndUpdateState:
    case HloOpcode::kRngBitGenerator:
    case HloOpcode::kRsqrt:
    case HloOpcode::kDotGeneral:
    case HloOpcode::kScaledDot:
    case HloOpcode::kScan:
    case HloOpcode::kScatter:
    case HloOpcode::kSelectAndScatter:
    case HloOpcode::kSend:
    case HloOpcode::kSendDone:
    case HloOpcode::kSort:
    case HloOpcode::kTopK:
    case HloOpcode::kSqrt:
    case HloOpcode::kCbrt:
    case HloOpcode::kTanh:
    case HloOpcode::kTriangularSolve:
    case HloOpcode::kWhile:
    case HloOpcode::kGetDimensionSize:
    case HloOpcode::kSetDimensionSize:
      return true;
  }

  return false;
}

// An "effectively at most unary" operation is one that has at most one "large"
// input with the others being negligible in terms of memory usage.
// We use "has a smaller true rank than the output" as a heuristic
// for "negligible" memory usage.
bool InstructionFusion::EffectivelyAtMostUnary(HloInstruction* hlo) {
  int64_t output_rank = 0;
  ShapeUtil::ForEachSubshape(
      hlo->shape(),
      [&output_rank](const Shape& subshape, const ShapeIndex& shape_index) {
        if (subshape.IsArray()) {
          output_rank =
              std::max(output_rank, ShapeUtil::TrueNumDimensions(subshape));
        }
      });
  return absl::c_count_if(
             hlo->operands(), [output_rank](HloInstruction* operand) {
               if (operand->opcode() == HloOpcode::kBroadcast ||
                   operand->opcode() == HloOpcode::kIota) {
                 return false;
               }
               if (operand->opcode() == HloOpcode::kConstant &&
                   ShapeUtil::IsEffectiveScalar(operand->shape())) {
                 return false;
               }
               const int true_dims =
                   operand->shape().IsArray()
                       ? ShapeUtil::TrueNumDimensions(operand->shape())
                       : 0;
               return true_dims >= output_rank;
             }) <= 1;
}

bool InstructionFusion::CanFuseOnAllPaths(
    HloInstruction* producer, HloInstruction* consumer,
    const HloInstructionSet& do_not_fuse,
    const HloReachabilityMap& reachability,
    absl::flat_hash_map<std::pair<HloInstruction*, HloInstruction*>, bool>*
        result_cache) {
  if (consumer == producer) {
    return true;
  }
  if (!consumer->IsFusible()) {
    return false;
  }
  auto cache_it = result_cache->find(std::make_pair(producer, consumer));
  if (cache_it != result_cache->end()) {
    return cache_it->second;
  }
  bool result = true;
  for (int64_t i = 0, e = consumer->operand_count(); i < e; ++i) {
    auto* consumer_operand = consumer->mutable_operand(i);
    // If the operand is not on a path to the producer, it doesn't matter
    // whether it's fusible.
    if (!reachability.IsReachable(producer, consumer_operand)) {
      continue;
    }
    if (do_not_fuse.contains(consumer_operand) || !ShouldFuse(consumer, i)) {
      result = false;
      break;
    }
    // The producer is reachable from consumer_operand which means we need
    // to be able to fuse consumer_operand into consumer in order for
    // producer to be fusible into consumer on all paths.
    // Perform the recursive step: make sure producer can be fused into
    // consumer_operand on all paths.
    if (!CanFuseOnAllPaths(producer, consumer_operand, do_not_fuse,
                           reachability, result_cache)) {
      result = false;
      break;
    }
  }
  result_cache->emplace(std::make_pair(producer, consumer), result);
  return result;
}

InstructionFusion::HloInstructionSet
InstructionFusion::ComputeGloballyUnfusible(
    absl::Span<HloInstruction* const> post_order,
    const HloReachabilityMap& reachability) {
  // Forbid fusion of producers that:
  // a) Need to be duplicated, unless they can be fused into all consumers
  //    via all paths.
  // b) Are more than unary, that is, fusing them would likely lead to an
  //    increase in memory bandwidth use.
  //
  // Note that if we allow fusion by these global rules, we may still forbid
  // fusing operations that require duplication later depending on
  // is_expensive_().
  HloInstructionSet do_not_duplicate;
  absl::flat_hash_map<std::pair<HloInstruction*, HloInstruction*>, bool>
      can_fuse_on_all_paths_result_cache;
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    HloInstruction* producer = *it;
    // If the producer is effectively not more than unary, duplicating it
    // will not increase the number of relevant inputs read, as the fusion
    // node will only need to read at most 1 relevant input (the input of
    // the producer). In that case, we do not forbid fusion of the operation
    // here.
    if (EffectivelyAtMostUnary(producer)) {
      continue;
    }

    // If the total size of the inputs is less than or equal to the total size
    // of the outputs for the producer then duplicating it won't increase the
    // memory traffic. In that case, we do not forbid fusion of the operation
    // here.
    auto total_size = [](const Shape& shape) {
      int64_t size = 0;
      ShapeUtil::ForEachSubshape(
          shape, [&size](const Shape& subshape, const ShapeIndex& shape_index) {
            if (subshape.IsArray()) {
              size += ShapeUtil::ElementsIn(subshape);
            }
          });
      return size;
    };
    int64_t operands_size = 0;
    for (const HloInstruction* op : producer->unique_operands()) {
      operands_size += total_size(op->shape());
    }
    if (operands_size <= total_size(producer->shape())) {
      continue;
    }

    // Otherwise we will forbid fusing the op unless we can fuse it into
    // all of its consumers on all paths.
    //
    // That means, that for:
    // A --> B (fusible)
    //   \-> C (non-fusible)
    // A will be not allowed to be fused into B, as it cannot be fused into C.
    //
    // Similarly, for:
    // A -------------> B
    //   \-> C -> D -/
    // If:
    // - A is fusible into B and C, and D is fusible into B
    // - C is *not* fusible into D
    // A will be not allowed to be fused into B, as it cannot be fused via
    // all paths.
    if (producer->IsFusible() &&
        absl::c_all_of(producer->users(), [&](HloInstruction* consumer) {
          return CanFuseOnAllPaths(producer, consumer, do_not_duplicate,
                                   reachability,
                                   &can_fuse_on_all_paths_result_cache);
        })) {
      continue;
    }
    do_not_duplicate.insert(producer);
  }

  return do_not_duplicate;
}

namespace {

// A FusionQueue that uses reverse post order.
//
// We want to be able to remove arbitrary instructions from the post order and
// also compare positions of instructions in the post order. To make this
// possible, create vector of instructions in post order and create a map from
// HloInstruction* to the instruction's index in the vector. An instruction is
// "removed" from the vector by setting it's element to nullptr.
class ReversePostOrderFusionQueue : public FusionQueue {
 public:
  explicit ReversePostOrderFusionQueue(HloComputation* computation) {
    post_order_ = computation->MakeInstructionPostOrder();

    for (size_t i = 0; i < post_order_.size(); ++i) {
      InsertOrDie(&post_order_index_, post_order_[i], i);
    }
  }

  std::pair<HloInstruction*, std::vector<int64_t>>
  DequeueNextInstructionAndOperandsToFuseInOrder() override {
    // Instructions are "removed" from the post order by nulling out the element
    // in the vector, so if the pointer is null, continue to the next
    // instruction in the sort.
    while (!post_order_.empty() && post_order_.back() == nullptr) {
      post_order_.pop_back();
    }
    if (post_order_.empty()) {
      return std::pair<HloInstruction*, std::vector<int64_t>>{nullptr, {}};
    }
    // We want to iterate in reverse post order, so remove from the back of the
    // vector.
    HloInstruction* instruction = post_order_.back();
    post_order_.pop_back();

    CHECK(instruction != nullptr);
    // Remove instruction from the index map to ensure the vector and map stay
    // consistent.
    post_order_index_.erase(instruction);

    // Consider each operand of this instruction for fusion into this
    // instruction. We want to consider the operands in a particular order to
    // avoid creating duplicate instruction clones in the fusion instruction.
    // For example, consider the following expression:
    //
    //   A = ...
    //   B = op(A)
    //   C = op(A, B)
    //
    // If we are considering the operands of C for fusion into C. We might
    // fuse A or B first. If we fuse A first, we get:
    //
    //   A = ...
    //   B = op(A)
    //   C_fusion = { A' = ...
    //                C' = op(A', B) }
    //
    // Where A' and C' are clones of A and C, respectively. Now only B is an
    // operand of the fusion instruction C_fusion, so then we fuse B:
    //
    //   A = ...
    //   B = op(A)
    //   C_fusion = { A' = ...
    //                B' = op(A)
    //                C' = op(A', B') }
    //
    // Now A is an operand of C_fusion again, so we then fuse A (again!):
    //
    //   A = ...
    //   B = op(A)
    //   C_fusion = { A' = ...
    //                A" = ..
    //                B' = op(A")
    //                C' = op(A', B') }
    //
    // We prevent this duplication by considering the operands in the order
    // they appear in the reverse post order queue. In the example, this ensures
    // that B will be considered before A.
    //
    // We store the original indices of the operands to pass to ShouldFuse.
    std::vector<int64_t> sorted_operand_numbers;
    sorted_operand_numbers.reserve(instruction->operands().size());
    for (int i = 0; i < instruction->operands().size(); ++i) {
      // This will happen if we have two possible instructions to fuse the
      // same operand into; once the operand is fused into one instruction,
      // the other instruction will get a new get-tuple-element as its
      // operand, which is not in the queue.
      // TODO(tjoerg): Look into fusing past these multi-output fuse points.
      if (!post_order_index_.contains(instruction->mutable_operand(i))) {
        continue;
      }
      sorted_operand_numbers.push_back(i);
    }
    absl::c_sort(sorted_operand_numbers, [&](int64_t i, int64_t j) {
      // Instructions with higher priority in the queue come first.
      return (FindOrDie(post_order_index_, instruction->mutable_operand(i)) >
              FindOrDie(post_order_index_, instruction->mutable_operand(j)));
    });
    return std::make_pair(instruction, sorted_operand_numbers);
  }

  void OnFusingInstruction(HloInstruction* fusion,
                           HloInstruction* original_producer,
                           HloInstruction* original_consumer) override {
    // Fusing an instruction into a fusion instruction can change the operand
    // set of the fusion instruction. For simplicity just re-enqueue the
    // instruction and reconsider it for further fusion in the next iteration.
    InsertOrDie(&post_order_index_, fusion, post_order_.size());
    post_order_.push_back(fusion);
  }

  void RemoveInstruction(HloInstruction* instruction) override {
    post_order_[FindOrDie(post_order_index_, instruction)] = nullptr;
    post_order_index_.erase(instruction);
  }

  const std::vector<bool>* FusionConfiguration() override {
    return &fusion_config_;
  }

 private:
  std::vector<HloInstruction*> post_order_;
  absl::flat_hash_map<HloInstruction*, int> post_order_index_;
  std::vector<bool> fusion_config_;
};

// Topological levels of the instructions in a computation, used to bound the
// DFS traversal in MultiOutputFusionCreatesCycle.
//
// Invariant (restored after each update to the topological levels):
// - Every instruction has a level > 0.
// - For every data or control edge u -> v: Level(u) < Level(v).
// - Hence, if u can reach v, then Level(u) < Level(v).
//
// Cycle search pruning:
// When searching forward from a 'producer' P to see if it can reach any
// operand O of 'consumer' C, the search can safely prune any instruction W with
// Level(W) >= Level(C), because all nodes reachable from W will have
// levels strictly greater than Level(C) and thus cannot reach any
// operand of C.
//
// Initial levels & spacing:
// The topological level of each instruction is computed once using a single
// post-order traversal. Level numbers are spaced 2^k apart so that subsequent
// fusions and insertions can increase levels in the gaps without having to
// renumber the entire graph.
//
// Incremental maintenance of the topological levels:
// - UpdateLevelsAfterFusion(): After a producer P is fused into a consumer C,
//   the new fusion node's level is set to
//   max(Level(C), Level(P), 1 + max(predecessors)).
//   This accommodates:
//   - Multi-Output Fusion (MOF): Sibling instructions S1 and S2 can be fused
//     together into a single multi-output fusion that produces a tuple (even
//     when neither is an ancestor of the other). Level(S1) and Level(S2) may be
//     different, so the new fusion node's level is set to the max of the two.
//   - TPU Fusion Overrides: Subclasses like TpuInstructionFusion support fusing
//     in reverse (e.g. FuseConsumerIntoSingleOutputProducer), where a producer
//     absorbs multiple consumers.
//   - External Users of Producer: In MOF, a producer P can still have external
//     users (which get rewired to get-tuple-element(fusion)). Ensuring that
//     Level(fusion) >= Level(P) guarantees that when get-tuple-element is
//     placed at Level(fusion) + 1, it stays strictly above Level(P) without
//     violating the order of the producer's former users.
//   It also assigns levels to any instructions added since the last update
//   (e.g. get-tuple-elements created by MOF or instructions added by a fusion
//   hook), and propagates any level increases downstream.
// - PropagateIncreases(): Cascades level increases downstream to affected
//   successors using a min-heap ordered by each node's level before the
//   increase, ensuring nodes are processed in topological order.
//
// Thread-safety: Thread-compatible. An instance operates on a single
// computation and is not accessed concurrently.
class TopologicalLevels {
 public:
  using LevelValue = int64_t;

  explicit TopologicalLevels(HloComputation* computation)
      : computation_(computation) {}

  // Computes the levels the first time a check needs them; fusions before
  // that need no maintenance.
  void EnsureLevelsInitialized() {
    if (computed_) {
      return;
    }
    VLOG(2) << "Computing the instruction levels of " << computation_->name()
            << " for the multi-output fusion cycle check";
    // Ensure (instruction_count * spacing) < 2^62 so initial levels never
    // overflow kLevelLimit.
    const uint64_t count =
        std::max<int64_t>(computation_->instruction_count(), 1);
    const LevelValue spacing = LevelValue{1} << (62 - absl::bit_width(count));
    levels_.assign(computation_->next_unique_instruction_internal_id(), 0);
    in_worklist_.assign(levels_.size(), false);
    // Compute and store initial levels for all instructions in post-order
    // (visiting inputs before users). Because predecessors are always visited
    // first, every predecessor already has an assigned level, allowing a direct
    // linear O(V + E) assignment without needing heap propagation.
    for (const HloInstruction* instruction :
         computation_->MakeInstructionPostOrder()) {
      SetInstructionLevel(instruction,
                          ComputeLevelFromPredecessors(instruction, spacing));
    }
    next_unseen_id_ = computation_->next_unique_instruction_internal_id();
    computed_ = true;
  }

  // The level of instruction, or 0 when it has none.
  LevelValue Level(const HloInstruction* instruction) const {
    const int32_t id = instruction->local_id();
    return id >= 0 && static_cast<size_t>(id) < levels_.size() ? levels_[id]
                                                               : 0;
  }

  // Restores the invariant after producer was fused into a consumer, giving
  // fusion; the levels are the two instructions' before the fusion. Also gives
  // a level to each instruction added since the last update that has none,
  // such as one a fusion hook added away from the fusion.
  void UpdateLevelsAfterFusion(const HloInstruction* fusion,
                               LevelValue consumer_level,
                               LevelValue producer_level) {
    if (!computed_) {
      return;
    }
    // Use key = -1 so the fusion instruction is processed first from the
    // min-heap.
    PushToWorklist(fusion, /*key=*/-1,
                   std::max({consumer_level, producer_level,
                             ComputeLevelFromPredecessors(fusion)}));
    const int32_t end = computation_->next_unique_instruction_internal_id();
    for (int32_t id = next_unseen_id_; id < end; ++id) {
      const HloInstruction* instruction =
          computation_->GetInstructionWithLocalId(id);
      if (instruction != nullptr && Level(instruction) == 0) {
        PushToWorklist(instruction, /*key=*/0,
                       ComputeLevelFromPredecessors(instruction));
      }
    }
    next_unseen_id_ = end;
    PropagateIncreases();
  }

 private:
  struct WorklistEntry {
    LevelValue old_level;
    int32_t local_id;

    bool operator>(const WorklistEntry& other) const {
      return old_level != other.old_level ? old_level > other.old_level
                                          : local_id > other.local_id;
    }
  };

  // No level exceeds this: the initial ones stay at least a spacing less than
  // it, and a propagation that reaches it starts the levels over.
  static constexpr LevelValue kLevelLimit = LevelValue{1} << 62;

  // Increases the levels of the instructions in the heap and everything they
  // reach whose level is not greater than theirs. The levels before the
  // increases order the affected instructions topologically, so increasing
  // them in that order (a min-heap of the level before the increase and the
  // local id) finishes each one after all of its predecessors; a new
  // instruction, keyed 0, that finishes before a predecessor's level is
  // increased goes back in the heap when that predecessor finishes. An
  // instruction waiting in the heap has in_worklist_ set to true: a further
  // predecessor increases its level in place rather than pushing it again.
  //
  // Time complexity: O(V_aff * log(V_aff) + E_aff) where V_aff and E_aff are
  // the affected vertices and outgoing edges whose levels increase (worst-case
  // O(V log V + E) for a single update; O(V + E) if the rare overflow
  // recomputation triggers). Each affected existing vertex is popped at most
  // once because increasing old-level order guarantees all existing
  // predecessors finish first.
  //
  // In practice this is usually very fast: initial levels are spaced widely
  // apart (2^(62 - bit_width(V))), so raising a fusion's level typically fits
  // inside the gap below its successors' existing levels and terminates
  // immediately without propagating downstream.
  void PropagateIncreases() {
    while (!worklist_.empty()) {
      absl::c_pop_heap(worklist_, std::greater<>());
      const int32_t id = worklist_.back().local_id;
      worklist_.pop_back();
      in_worklist_[id] = false;
      const HloInstruction* instruction =
          computation_->GetInstructionWithLocalId(id);
      const LevelValue bound = levels_[id];
      if (bound >= kLevelLimit) {
        // Guard against int64_t overflow: reaching kLevelLimit requires at
        // least `spacing` increases above the initial maximum. If that ever
        // happens, clear the worklist and recompute all levels from scratch on
        // the current computation.
        worklist_.clear();
        computed_ = false;
        EnsureLevelsInitialized();
        return;
      }
      auto increase_level = [&](const HloInstruction* successor) {
        const int32_t succ_id = successor->local_id();
        if (succ_id >= 0 &&
            static_cast<size_t>(succ_id) < in_worklist_.size() &&
            in_worklist_[succ_id]) {
          levels_[succ_id] = std::max(levels_[succ_id], bound + 1);
        } else {
          const LevelValue current = Level(successor);
          if (current <= bound) {
            PushToWorklist(successor, /*key=*/current,
                           current == 0
                               ? ComputeLevelFromPredecessors(successor)
                               : bound + 1);
          }
        }
      };
      absl::c_for_each(instruction->users(), increase_level);
      absl::c_for_each(instruction->control_successors(), increase_level);
    }
  }

  // The largest level of the operands and control predecessors plus step, or
  // if no predecessors, then just 0 + step. A predecessor without a level is
  // given one and then pushed onto the heap to propagate increases to its
  // users.
  LevelValue ComputeLevelFromPredecessors(const HloInstruction* instruction,
                                          LevelValue step = 1) {
    LevelValue level = 0;
    auto visit_predecessor = [&](const HloInstruction* predecessor) {
      LevelValue other = Level(predecessor);
      if (other == 0) {
        other = ComputeLevelFromPredecessors(predecessor);
        PushToWorklist(predecessor, /*key=*/0, other);
      }
      level = std::max(level, other);
    };
    absl::c_for_each(instruction->operands(), visit_predecessor);
    absl::c_for_each(instruction->control_predecessors(), visit_predecessor);
    return level + step;
  }

  void SetInstructionLevel(const HloInstruction* instruction, LevelValue level,
                           bool in_worklist = false) {
    const int32_t id = instruction->local_id();
    CHECK_GE(id, 0);
    if (static_cast<size_t>(id) >= levels_.size()) {
      levels_.resize(id + 1, 0);
      in_worklist_.resize(id + 1, false);
    }
    levels_[id] = level;
    in_worklist_[id] = in_worklist;
  }

  // Gives instruction the level, marking it as in the worklist while it waits
  // in the heap under key, its level before the increase.
  void PushToWorklist(const HloInstruction* instruction, LevelValue key,
                      LevelValue level) {
    SetInstructionLevel(instruction, level, /*in_worklist=*/true);
    worklist_.push_back({key, instruction->local_id()});
    absl::c_push_heap(worklist_, std::greater<>());
  }

  HloComputation* computation_;
  // Indexed by HloInstruction::local_id; InstructionFusion::RunImpl never
  // calls HloComputation::Cleanup, so local ids are not compacted during the
  // pass.
  std::vector<LevelValue> levels_;
  std::vector<bool> in_worklist_;
  // The propagation's min-heap, kept across fusions to avoid an allocation per
  // fusion. Empty between updates.
  std::vector<WorklistEntry> worklist_;
  // The first local id not yet assigned at the end of the last update.
  // Instructions added since then have local ids >= next_unseen_id_.
  int32_t next_unseen_id_ = 0;
  bool computed_ = false;
};

bool MultiOutputFusionCreatesCycle(HloInstruction* producer,
                                   HloInstruction* consumer,
                                   const HloReachabilityMap& reachability,
                                   TopologicalLevels& levels) {
  absl::flat_hash_set<int64_t> operands;
  auto insert = [&](const HloInstruction* operand) {
    // The search cannot reach an instruction without operands or control
    // predecessors, so it need not look for one.
    if (operand == producer || (operand->operand_count() == 0 &&
                                operand->control_predecessors().empty())) {
      return false;
    }

    // If the reachability map already contains the producer and the operand of
    // the consumer, and the producer can reach the operand, then we know for
    // sure MultiOutputFusion would create a cycle. If not, we need to do a DFS
    // traversal of the computation to verify that this multioutput fusion would
    // not create a cycle.
    if (reachability.IsPresent(producer) && reachability.IsPresent(operand) &&
        reachability.IsReachable(producer, operand)) {
      return true;
    }

    operands.insert(operand->unique_id());
    return false;
  };

  if (absl::c_any_of(consumer->operands(), insert) ||
      absl::c_any_of(consumer->control_predecessors(), insert)) {
    return true;
  }
  if (operands.empty()) {
    return false;
  }

  // Do a DFS on the producer to see if any of the other consumer operands are
  // reachable in the current state of the graph. An instruction whose level is
  // greater than or equal to the consumer's cannot reach them (they and
  // everything that reaches them have levels less than the consumer's), so the
  // search does not expand it.
  levels.EnsureLevelsInitialized();
  const TopologicalLevels::LevelValue bound = levels.Level(consumer);

  std::vector<HloInstruction*> worklist = producer->users();
  absl::c_copy(producer->control_successors(), std::back_inserter(worklist));
  absl::flat_hash_set<int64_t> visits;

  while (!worklist.empty()) {
    const HloInstruction* user = worklist.back();
    worklist.pop_back();
    if (operands.contains(user->unique_id())) {
      return true;
    }
    if (levels.Level(user) >= bound) {
      continue;
    }
    if (visits.insert(user->unique_id()).second) {
      absl::c_copy(user->users(), std::back_inserter(worklist));
      absl::c_copy(user->control_successors(), std::back_inserter(worklist));
    }
  }
  return false;
}

}  // namespace

std::vector<HloComputation*> InstructionFusion::GetNonFusionComputations(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return module->MakeNonfusionComputations(execution_threads);
}

std::unique_ptr<FusionQueue> InstructionFusion::GetFusionQueue(
    HloComputation* computation) {
  return std::make_unique<ReversePostOrderFusionQueue>(computation);
}

absl::StatusOr<bool> InstructionFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  int64_t fuse_count = 0;
  std::vector<std::vector<bool>> fusion_config;

  bool dump_fusion =
      module->config().debug_options().xla_dump_fusion_visualization();

  std::unique_ptr<CallGraph> call_graph =
      CallGraph::Build(module, execution_threads);
  for (auto* computation :
       GetNonFusionComputations(module, execution_threads)) {
    CHECK(!computation->IsFusionComputation());
    // Skip fusion inside any computation reachable from a kEmbedded callsite
    // (kEmbedded or kBoth), including control-flow bodies (kWhile,
    // kConditional, kCall) nested inside one. These bodies are typically
    // scalar-in / scalar-out and do not materialize tensors, so wrapping their
    // instructions in kFusion ops is unhelpful and breaks backends that expect
    // them to stay flat.
    if (call_graph->GetNode(computation).IsEmbedded()) {
      continue;
    }
    std::unique_ptr<HloReachabilityMap> reachability =
        HloReachabilityMap::Build(computation);

    HloInstructionSet do_not_duplicate;
    // If we allow duplications, we need to compute which instructions we do not
    // want to duplicate based on a global analysis of the graph.
    if (may_duplicate_) {
      do_not_duplicate = ComputeGloballyUnfusible(
          computation->MakeInstructionPostOrder(), *reachability);
    }
    auto fusion_queue = GetFusionQueue(computation);
    TopologicalLevels levels(computation);

    // Instruction fusion effectively fuses edges in the computation graph
    // (producer instruction -> consumer instruction) so we iterate over all
    // edges. When we fuse an edge, we create a copy of the producer inside the
    // fusion instruction.
    while (true) {
      std::pair<HloInstruction*, std::vector<int64_t>> next_entry =
          fusion_queue->DequeueNextInstructionAndOperandsToFuseInOrder();
      HloInstruction* instruction = next_entry.first;
      if (instruction == nullptr) {
        break;
      }

      if (!instruction->IsFusible() &&
          instruction->opcode() != HloOpcode::kFusion) {
        continue;
      }

      std::vector<int64_t>& sorted_operand_numbers = next_entry.second;

      // Cached result of IsConsumerSuitableForMultiOutputFusion for the current
      // instruction.
      std::optional<FusionDecision> mof_suitable;

      for (int64_t i : sorted_operand_numbers) {
        HloInstruction* operand = instruction->mutable_operand(i);
        VLOG(5) << "Considering fusion of: " << instruction->ToString()
                << " with operand " << operand->name();

        if (!operand->IsFusible()) {
          VLOG(3) << "Operand (" << operand->ToString() << ") is not fusible";
          continue;
        }

        // Consumes a unit of compiler fuel and returns true if we should
        // continue with the transformation.
        auto consume_fuel = [&] {
          return ConsumeFuel(name(), /*ran_out_of_fuel_msg=*/[&] {
            return absl::StrFormat("Not fusing operand %d of %s, namely, %s", i,
                                   instruction->ToString(),
                                   operand->ToString());
          });
        };

        HloInstruction* fusion_instruction = nullptr;
        // Fuses operand into instruction, as a multi-output fusion if is_mof.
        auto do_fuse = [&](bool is_mof) {
          if (dump_fusion) {
            DumpPreFusionState(computation, /*consumer=*/instruction,
                               /*producer=*/operand, is_mof);
          }
          fusion_queue->PreFusion(operand, instruction);
          const TopologicalLevels::LevelValue consumer_level =
              levels.Level(instruction);
          const TopologicalLevels::LevelValue producer_level =
              levels.Level(operand);
          fusion_instruction =
              is_mof ? FuseIntoMultiOutput(operand, instruction, computation)
                     : Fuse(operand, instruction, computation);
          levels.UpdateLevelsAfterFusion(fusion_instruction, consumer_level,
                                         producer_level);
        };

        // Try "regular" fusion if the operand does not need to be duplicated,
        // or if it may be duplicated. Otherwise, perform multi-output fusion,
        // unless this creates a cycle.
        FusionDecision use_regular_fusion(
            !FusionWouldDuplicate(*operand, *instruction) ||
                !do_not_duplicate.contains(operand),
            "operand can not be duplicated");
        if (use_regular_fusion) {
          use_regular_fusion =
              use_regular_fusion.And(ShouldFuse(instruction, i));
        }

        if (use_regular_fusion && consume_fuel()) {
          do_fuse(/*is_mof=*/false);
        } else {
          VLOG(3) << "not fusing operand " << operand->ToString() << " because "
                  << use_regular_fusion.Explain();
        }

        FusionDecision use_mof = FusionDecision::Allow();
        if (!use_regular_fusion) {
          if (!mof_suitable.has_value()) {
            mof_suitable = IsConsumerSuitableForMultiOutputFusion(instruction);
          }
          use_mof = mof_suitable->And(
              ShouldFuseOperandIntoMultiOutputFusion(instruction, i));

          if (use_mof) {
            use_mof = use_mof.And(
                FusionDecision{!MultiOutputFusionCreatesCycle(
                                   operand, instruction, *reachability, levels),
                               "multi-output fusion creates a cycle"});
          }
          if (use_mof && consume_fuel()) {
            do_fuse(/*is_mof=*/true);
          }
        }

        if (fusion_instruction == nullptr) {
          FusionDecision fusion_decision = use_regular_fusion.Or(use_mof);
          CHECK(fusion_decision.IsForbidden());
          if (dump_fusion) {
            VLOG(2) << "Not fusing " << operand->ToShortString() << "| into |"
                    << instruction->ToShortString() << "| as "
                    << fusion_decision.Explain();

            DumpNotFusingState(computation,
                               /*consumer=*/instruction,
                               /*producer=*/operand,
                               /*decision=*/fusion_decision);
          }

          fusion_queue->NotFusingInstruction(operand, instruction);
          continue;
        }

        // Saving name to use after the instruction is removed.
        std::string producer_name(operand->name());
        fusion_queue->OnFusingInstruction(fusion_instruction, operand,
                                          instruction);
        changed = true;
        ++fuse_count;

        if (operand->user_count() == 0) {
          do_not_duplicate.erase(operand);
          // Operand is now dead. Remove from queue.
          fusion_queue->RemoveInstruction(operand);
          // Remove from computation.
          ABSL_RETURN_IF_ERROR(operand->SafelyDropAllControlDependencies());
          ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(operand));
        }

        if (dump_fusion) {
          DumpStateAfterFusion(computation, fusion_instruction, producer_name);
        }

        if (fusion_instruction != instruction) {
          do_not_duplicate.erase(instruction);
        }
        break;
      }
    }

    if (config_collection_mode_ != FusionConfigCollection::kOff) {
      const std::vector<bool>* comp_fusion_config =
          fusion_queue->FusionConfiguration();
      if (comp_fusion_config && !comp_fusion_config->empty()) {
        fusion_config.push_back(*comp_fusion_config);
      }
    }
  }

  if (config_collection_mode_ != FusionConfigCollection::kOff) {
    if (VLOG_IS_ON(1)) {
      int64_t fused_count = 0;
      for (auto& config_per_computation : fusion_config) {
        fused_count += std::count(config_per_computation.begin(),
                                  config_per_computation.end(), true);
      }
      VLOG(1) << "There are " << fused_count << " fused bits that cause "
              << fuse_count << " fusion actions.";
    }
    module->mutable_config().set_fusion_config(std::move(fusion_config));
  }

  VLOG(1) << "Fusion count: " << fuse_count;

  return changed;
}

HloInstruction* InstructionFusion::AddFusionInstruction(
    HloInstruction* producer, HloInstruction* consumer,
    HloComputation* computation) {
  HloInstruction* fusion_instruction;
  auto kind = ChooseKind(producer, consumer);
  if (consumer->opcode() == HloOpcode::kFusion) {
    fusion_instruction = consumer;
    if (kind != fusion_instruction->fusion_kind()) {
      fusion_instruction->set_fusion_kind(kind);
    }
  } else {
    fusion_instruction =
        computation->AddInstruction(HloInstruction::CreateFusion(
            consumer->shape(), kind, consumer,
            absl::StrCat(HloOpcodeString(producer->opcode()), "_",
                         HloOpcodeString(consumer->opcode()), "_")));
    // A fussion instruction does not require an original value, which should
    // have the same value as the root of the fused computation. However, we
    // copy the value nontheless to simplify some use cases that involve
    // fusions.
    auto status_or_changed = computation->ReplaceInstruction(
        consumer, fusion_instruction, /*preserve_sharding=*/false,
        /*relay_control_dependency=*/true);
    CHECK_OK(status_or_changed.status());
    CHECK(status_or_changed.value());
  }
  return fusion_instruction;
}

HloInstruction* InstructionFusion::FuseInstruction(
    HloInstruction* fusion_instruction, HloInstruction* producer) {
  if (producer->opcode() == HloOpcode::kFusion) {
    fusion_instruction->MergeFusionInstruction(producer);
    return fusion_instruction;
  }
  return fusion_instruction->FuseInstruction(producer);
}

void InstructionFusion::UpdateReusedOperandsForFusion(
    HloInstruction* producer, HloInstruction* fusion_instruction) {
  // Find or compute the existing fusion reused operands. Note these reflect the
  // state *before* the current fusion has taken place, although if we have
  // replaced the consumer with a new single-element fusion, we will compute
  // the new single-element fusion's reused operands here.
  absl::flat_hash_set<const HloInstruction*>& fusion_reused_operands =
      ReusedOperandsOf(fusion_instruction);

  // If the producer is reused, replace it with its operands.
  if (fusion_reused_operands.erase(producer)) {
    fusion_reused_operands.insert(producer->operands().begin(),
                                  producer->operands().end());
  } else {
    const absl::flat_hash_set<const HloInstruction*>& producer_reused_operands =
        ReusedOperandsOf(producer);
    // Otherwise add the producer's reused operands to the set.
    fusion_reused_operands.insert(producer_reused_operands.begin(),
                                  producer_reused_operands.end());
  }
}

HloInstruction* InstructionFusion::Fuse(HloInstruction* producer,
                                        HloInstruction* consumer,
                                        HloComputation* computation) {
  VLOG(2) << "Fusing " << producer->ToString() << " into "
          << consumer->ToString();
  HloInstruction* fusion_instruction =
      AddFusionInstruction(producer, consumer, computation);
  UpdateReusedOperandsForFusion(producer, fusion_instruction);
  FuseInstruction(fusion_instruction, producer);
  if (fusion_instruction != producer && fusion_instruction != consumer) {
    VLOG(2) << "       created new fusion: " << fusion_instruction->ToString();
  }
  return fusion_instruction;
}

HloInstruction* InstructionFusion::FuseIntoMultiOutput(
    HloInstruction* producer, HloInstruction* consumer,
    HloComputation* computation) {
  VLOG(2) << "Multi-output fusing " << producer->ToString() << " into "
          << consumer->ToString();
  HloInstruction* fusion_instruction =
      AddFusionInstruction(producer, consumer, computation);
  UpdateReusedOperandsForFusion(producer, fusion_instruction);
  fusion_instruction->FuseInstructionIntoMultiOutput(producer);
  return fusion_instruction;
}

namespace {

// Extracts instructions from the fusion that satisfy the filter.
std::vector<const HloInstruction*> ExtractInstructions(
    const HloInstruction* hlo, const HloPredicate& filter) {
  if (filter(hlo)) {
    return {hlo};
  }
  if (hlo->opcode() != HloOpcode::kFusion) {
    return {};
  }
  std::vector<const HloInstruction*> matches;
  for (HloInstruction* inst :
       hlo->fused_instructions_computation()->instructions()) {
    if (filter(inst)) {
      matches.push_back(inst);
    }
  }
  return matches;
}

std::vector<const HloInstruction*> ExtractInstructions(
    const HloInstruction* hlo, HloOpcode opcode) {
  return ExtractInstructions(hlo, [opcode](const HloInstruction* inst) {
    return inst->opcode() == opcode;
  });
}

// Returns true if fusing a slice or dynamic slice in producer into a dynamic
// update slice fusion in consumer is safe. It is not safe to fuse the slice and
// DUS when fusing will cause another non-elementwise op to share operands with
// the DUS in-place buffer.
bool IsSafeToFuseSliceIntoDusFusion(const HloInstruction* producer,
                                    const HloInstruction* consumer,
                                    const HloInstruction* dus) {
  // Use a memoization map to avoid exponential runtime.
  absl::flat_hash_map<const HloInstruction*, bool> nonelementwise_memo;
  // Recursively check if the instruction or its users (or their users) are
  // non-elementwise with the exception of the DUS. We have already verified
  // that the slice and DUS are compatible since their indices match.
  HloPredicate has_nonelementwise_uses_except_dus =
      [&](const HloInstruction* instruction) {
        auto record_and_return = [&](bool val) {
          nonelementwise_memo[instruction] = val;
          return val;
        };
        auto nonelementwise_memo_it = nonelementwise_memo.find(instruction);
        if (nonelementwise_memo_it != nonelementwise_memo.end()) {
          return nonelementwise_memo_it->second;
        }
        if (instruction != dus && !instruction->IsElementwise() &&
            instruction->opcode() != HloOpcode::kParameter) {
          return record_and_return(true);
        }
        return record_and_return(absl::c_any_of(
            instruction->users(), has_nonelementwise_uses_except_dus));
      };
  for (int i = 0; i < consumer->operand_count(); ++i) {
    if (consumer->operand(i) == producer &&
        has_nonelementwise_uses_except_dus(consumer->fused_parameter(i))) {
      VLOG(4) << "Found a different elementwise";
      return false;
    }
  }
  return true;
}

const HloInstruction* StripBitcasts(const HloInstruction* hlo,
                                    const ShapeIndex& index = {}) {
  for (int64_t i : index) {
    if (hlo->opcode() != HloOpcode::kTuple) {
      return nullptr;
    }
    hlo = hlo->operand(i);
  }
  while (hlo->opcode() == HloOpcode::kBitcast) {
    hlo = hlo->operand(0);
  }
  return hlo;
}

bool SharesArrayBuffer(const HloInstruction* op,
                       const HloInstruction* target_base) {
  op = StripBitcasts(op);
  return op == target_base ||
         (op->opcode() == HloOpcode::kTuple &&
          absl::c_any_of(op->operands(),
                         [target_base](const HloInstruction* operand) {
                           return SharesArrayBuffer(operand, target_base);
                         }));
}

}  // namespace

/*static*/ FusionDecision InstructionFusion::ShouldFuseInPlaceOp(
    const HloInstruction* producer, const HloInstruction* consumer,
    const AliasInfo* alias_info,
    std::optional<const InPlaceFusionOptions> in_place_fusion_options) {
  // Don't fuse if the producer is a non-elementwise op that has the same
  // operand as an in-place operand of the consumer. The consumer will modify
  // the buffer in-place, which will cause producer's operand to change if we
  // allow them to fuse.
  std::vector<std::pair<HloOperandIndex, ShapeIndex>>
      in_place_input_output_pairs =
          alias_info->GetInPlaceInputOutputPairs(consumer);
  for (auto& pair : in_place_input_output_pairs) {
    int operand_number = pair.first.operand_number;
    VLOG(4) << "in/out pair: " << operand_number << " "
            << pair.first.operand_index.ToString() << " "
            << pair.second.ToString();
    const HloInstruction* in_place_operand = consumer->operand(operand_number);
    const HloInstruction* in_place_base =
        StripBitcasts(in_place_operand, pair.first.operand_index);
    // Check if the consumer also has an additional operand that has the same
    // value as the in-place buffer. If so, it's unsafe to fuse.
    for (int i = 0; i < consumer->operand_count(); ++i) {
      if (i != operand_number &&
          (in_place_operand == consumer->operand(i) ||
           (in_place_base != nullptr &&
            SharesArrayBuffer(consumer->operand(i), in_place_base)))) {
        return FusionDecision::Forbid(
            "The consumer is an in-place operation that has an additional "
            "operand that has the same value as the in-place buffer");
      }
    }
    if (in_place_base != nullptr && producer != in_place_operand &&
        (SharesArrayBuffer(producer, in_place_base) ||
         absl::c_any_of(producer->operands(), [&](const HloInstruction* op) {
           return op != in_place_operand &&
                  SharesArrayBuffer(op, in_place_base);
         }))) {
      return FusionDecision::Forbid(
          "Producer aliases the consumer in place buffer.");
    }
    if (consumer->operand(operand_number) == producer ||
        absl::c_find(producer->operands(), consumer->operand(operand_number)) !=
            producer->operands().end()) {
      VLOG(4) << "Found producer that uses the same operand of "
                 "an in-place consumer";
      auto get_real_operand = [](const HloInstruction* op,
                                 const HloInstruction* operand) {
        if (op->opcode() == HloOpcode::kFusion &&
            operand->opcode() == HloOpcode::kParameter) {
          return op->operand(operand->parameter_number());
        }
        return operand;
      };
      // Fusion passes may clone a shared bitcast into each consumer, so peel
      // fused bitcasts to find the buffer outside the fusion.
      auto get_real_operand_peeling_fused_bitcasts =
          [&](const HloInstruction* op, const HloInstruction* operand) {
            if (op->opcode() == HloOpcode::kFusion) {
              const HloInstruction* stripped = StripBitcasts(operand);
              if (stripped->opcode() == HloOpcode::kParameter) {
                return op->operand(stripped->parameter_number());
              }
            }
            return get_real_operand(op, operand);
          };
      // The slice and the DUS must index the same buffer through the same
      // shape, or equal indices address different elements.
      auto slice_and_dus_operands_match = [&](const HloInstruction* slice,
                                              const HloInstruction* dus) {
        const HloInstruction* slice_operand = slice->operand(0);
        const HloInstruction* dus_operand = dus->operand(0);
        return slice_operand->shape() == dus_operand->shape() &&
               get_real_operand_peeling_fused_bitcasts(producer,
                                                       slice_operand) ==
                   get_real_operand_peeling_fused_bitcasts(consumer,
                                                           dus_operand);
      };

      auto get_constant_operand =
          [](const HloInstruction* operand) -> std::optional<int64_t> {
        if (operand->IsConstant()) {
          return operand->literal().GetFirstInteger();
        }
        return std::nullopt;
      };
      // A common special case is a slice or dynamic-slice and a
      // dynamic-update-slice that use the same indices. This pattern is safe.

      auto is_nonelementwise_op = [](const HloInstruction* inst) {
        return inst->opcode() != HloOpcode::kFusion && !inst->IsElementwise() &&
               inst->opcode() != HloOpcode::kBitcast &&
               inst->opcode() != HloOpcode::kParameter;
      };
      auto producer_nonelementwise_ops =
          ExtractInstructions(producer, [&](const HloInstruction* inst) {
            return is_nonelementwise_op(inst);
          });
      if ((producer_nonelementwise_ops.size() > 1) &&
          !(in_place_fusion_options.has_value() &&
            in_place_fusion_options->relax_multiple_non_elementwise_ops)) {
        return FusionDecision::Forbid(
            "Producer fusion has multiple non-elementwise ops, bailing.");
      }
      // If the producer has only elementwise ops or bitcasts, we can fuse.
      if (producer_nonelementwise_ops.empty()) {
        if (consumer->opcode() != HloOpcode::kFusion) {
          continue;
        }
        // If the consumer fusion has both elementwise and non-elementwise ops,
        // and ops of the two groups access the same buffer of the producer, we
        // have a potential conflict even if all the ops in the producer are
        // elementwise.
        auto inplace_instr_and_index = FollowTupleIndirection(
            consumer->fused_expression_root(), pair.second);
        auto consumer_nonelementwise_ops =
            ExtractInstructions(consumer, [&](const HloInstruction* inst) {
              // Exclude instructions which are same as inplace fusion roots.
              return is_nonelementwise_op(inst) &&
                     inst != StripBitcasts(inplace_instr_and_index.first);
            });
        auto* fused_computation = consumer->fused_instructions_computation();
        std::unique_ptr<HloReachabilityMap> reachability =
            HloReachabilityMap::Build(fused_computation);
        auto inplace_consumer_parameter =
            fused_computation->parameter_instruction(
                consumer->operand_index(producer));
        bool inplace_conflict_after_fusion = absl::c_any_of(
            consumer_nonelementwise_ops, [&](const HloInstruction* instr) {
              return reachability->IsReachable(inplace_consumer_parameter,
                                               instr);
            });
        if (inplace_conflict_after_fusion) {
          return FusionDecision::Forbid(
              "Non-elementwise ops in consumer lead to inplace "
              "conflict after fusion.");
        }
        continue;
      }
      auto dus_ops =
          ExtractInstructions(consumer, HloOpcode::kDynamicUpdateSlice);
      // Check whether we have a DUS, in which case we should not fuse to make
      // sure we can compute the fusion in place.
      // TODO(akuegel): Are there other ops than dynamic update slice where we
      // have a special emitter if it can be done in-place?
      if (dus_ops.empty()) {
        continue;
      }
      if (dus_ops.size() > 1) {
        return FusionDecision::Forbid("multiple dus ops, bailing.");
      }
      auto dus = dus_ops[0];
      auto producer_nonelementwise = producer_nonelementwise_ops[0];
      if (producer_nonelementwise->opcode() == HloOpcode::kSlice) {
        if (producer_nonelementwise->shape() != dus->operand(1)->shape()) {
          return FusionDecision::Forbid(
              "Slice op has a different shape than the update shape of the "
              "dus op, bailing.");
        }
        if (!slice_and_dus_operands_match(producer_nonelementwise, dus)) {
          return FusionDecision::Forbid(
              "Slice and DUS operands or shapes do not match, bailing.");
        }
        for (int i = 0; i < dus->shape().dimensions().size(); ++i) {
          const HloInstruction* dus_operand =
              get_real_operand(consumer, dus->operand(2 + i));
          auto constant_operand = get_constant_operand(dus_operand);
          if (!constant_operand ||
              *constant_operand != producer_nonelementwise->slice_starts(i) ||
              producer_nonelementwise->slice_strides(i) != 1) {
            return FusionDecision::Forbid("DUS and slice index mismatch");
          }
        }
        VLOG(4) << "DUS and slice index match";
        if (consumer->opcode() == HloOpcode::kFusion &&
            !IsSafeToFuseSliceIntoDusFusion(producer, consumer, dus)) {
          return FusionDecision::Forbid(
              "Fusing slice into DUS will also fuse another non-elementwise "
              "op with shared operand as DUS.");
        }
        continue;
      }
      if (producer_nonelementwise->opcode() == HloOpcode::kDynamicSlice) {
        if (producer_nonelementwise->shape() != dus->operand(1)->shape()) {
          return FusionDecision::Forbid(
              "Dynamic slice op has a different shape than the update shape "
              "of the dus op, bailing.");
        }
        if (!slice_and_dus_operands_match(producer_nonelementwise, dus)) {
          return FusionDecision::Forbid(
              "Dynamic slice and DUS operands or shapes do not match, "
              "bailing.");
        }
        for (int i = 0; i < dus->shape().dimensions().size(); ++i) {
          const HloInstruction* ds_operand = get_real_operand(
              producer, producer_nonelementwise->operand(1 + i));
          const HloInstruction* dus_operand =
              get_real_operand(consumer, dus->operand(2 + i));
          auto constant_ds_operand = get_constant_operand(ds_operand);
          auto constant_dus_operand = get_constant_operand(dus_operand);
          if (constant_ds_operand != constant_dus_operand ||
              (!constant_ds_operand && ds_operand != dus_operand)) {
            return FusionDecision::Forbid("DUS and DS index mismatch");
          }
        }
        VLOG(4) << "DUS and DS index match";
        if (consumer->opcode() == HloOpcode::kFusion &&
            !IsSafeToFuseSliceIntoDusFusion(producer, consumer, dus)) {
          return FusionDecision::Forbid(
              "Fusing DS into DUS will also fuse another non-elementwise op "
              "with shared operand as DUS.");
        }
        continue;
      }
      return FusionDecision::Forbid(
          "unrecognized inplace update non-elementwise output pair");
    }
  }
  return FusionDecision::Allow();
}

FusionDecision InstructionFusion::ShouldFuse(HloInstruction* consumer,
                                             int64_t operand_index) {
  return ShouldFuse(consumer, operand_index,
                    InstructionFusion::ShouldFuseInPlaceOp);
}

FusionDecision InstructionFusion::ShouldFuse(
    HloInstruction* consumer, int64_t operand_index,
    std::function<FusionDecision(const HloInstruction*, const HloInstruction*,
                                 const AliasInfo* alias_info,
                                 std::optional<const InPlaceFusionOptions>)>
        inplace_op_fusion_decider,
    bool legality_check_only /*=false*/) {
  HloInstruction* producer = consumer->mutable_operand(operand_index);
  VLOG(2) << "Evaluating fusion: producer '" << producer->name()
          << "' into consumer '" << consumer->name() << "'.";

  // Don't fuse across a root instruction.
  if (producer == producer->parent()->root_instruction()) {
    VLOG(2) << "Fusion rejected: producer '" << producer->name()
            << "' is the root instruction. Cannot fuse into consumer '"
            << consumer->name() << "'.";
    return FusionDecision::Forbid(
        "not fusing into the output of the root instruction");
  }

  // Cost condition: don't duplicate expensive instructions.
  if (!legality_check_only && FusionWouldDuplicate(*producer, *consumer) &&
      (!may_duplicate_ || is_expensive_(*producer)) &&
      !IsAlwaysDuplicable(*producer)) {
    VLOG(2) << "Fusion rejected: producer '" << producer->name()
            << "' is too expensive to duplicate into '" << consumer->name()
            << "'.";
    return FusionDecision::Forbid(may_duplicate_
                                      ? "expensive producer would be duplicated"
                                      : "fusion pass cannot duplicate");
  }
  return inplace_op_fusion_decider(producer, consumer, alias_info_,
                                   std::nullopt);
}

HloInstruction::FusionKind InstructionFusion::ChooseKind(
    const HloInstruction* producer, const HloInstruction* consumer) {
  return HloInstruction::FusionKind::kLoop;
}

absl::flat_hash_set<const HloInstruction*>& InstructionFusion::ReusedOperandsOf(
    const HloInstruction* instruction) {
  std::unique_ptr<absl::flat_hash_set<const HloInstruction*>>& reused_operands =
      reused_fusion_operands_[instruction];
  if (reused_operands != nullptr) {
    return *reused_operands;
  }
  reused_operands =
      std::make_unique<absl::flat_hash_set<const HloInstruction*>>();

  for (int64_t i = 0; i < instruction->operand_count(); ++i) {
    bool reuses = instruction->ReusesOperandElements(i);
    if (reuses) {
      // We cache the operand corresponding to the fusion parameter, because the
      // parameter numbers would be invalidated after the next fusion.
      reused_operands->insert(instruction->operand(i));
    }
  }
  return *reused_operands;
}

bool InstructionFusion::ReusesOperandElements(const HloInstruction* consumer,
                                              int64_t operand_index) {
  auto operand = consumer->operand(operand_index);
  return ReusedOperandsOf(consumer).contains(operand);
}

void InstructionFusion::DumpPreFusionState(HloComputation* computation,
                                           HloInstruction* consumer,
                                           HloInstruction* producer,
                                           bool is_mof) {
  RegisterFusionState(
      *computation,
      absl::StrCat(
          "About to ", is_mof ? "MOF-fuse" : "fuse", " |", producer->name(),
          "| into |", consumer->name(),
          "| inside InstructionFusion with may_duplicate=", may_duplicate_),
      *consumer, producer);
}

void InstructionFusion::DumpNotFusingState(HloComputation* computation,
                                           HloInstruction* consumer,
                                           HloInstruction* producer,
                                           FusionDecision decision) {
  // Readability optimizations: lack of fusion for tuple accesses
  // generates a lot of noise.
  if (producer->opcode() == HloOpcode::kGetTupleElement ||
      consumer->opcode() == HloOpcode::kGetTupleElement) {
    return;
  }

  RegisterFusionState(
      *computation,
      absl::StrCat("Not fusing |", producer->name(), "| into |",
                   consumer->name(), "| as ", decision.Explain()),
      *consumer, producer);
}

void InstructionFusion::DumpStateAfterFusion(HloComputation* computation,
                                             HloInstruction* fusion_instruction,
                                             const std::string& producer_name) {
  RegisterFusionState(
      *computation,
      absl::StrCat(
          "Fused |", producer_name, "| into |", fusion_instruction->name(),
          "| inside InstructionFusion with may_duplicate=", may_duplicate_),
      *fusion_instruction);
}

}  // namespace xla
