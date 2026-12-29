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

#include "xla/hlo/transforms/collectives/collective_pipeliner.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/dfs_hlo_visitor.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/transforms/collectives/collective_pipeliner_utils.h"
#include "xla/hlo/transforms/simplifiers/flatten_call_graph.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/constant_value.h"
#include "xla/service/scheduling_annotations_util.h"
#include "xla/service/value_range.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/errors.h"
#include "tsl/platform/statusor.h"

namespace xla {

const char* const CollectivePipeliner::kInsertedByPreviousStep =
    "InsertedByPreviousStep";
const char* const CollectivePipeliner::kSunkByPreviousStep =
    "SunkByPreviousStep";

namespace {

using InstructionMap =
    absl::flat_hash_map<const HloInstruction*, HloInstruction*>;
// Record the loop invariant parameters used in a chain as well as their
// parameter indices.
using LoopVariantParameterInfo =
    std::vector<std::pair<int64_t, HloInstruction*>>;

// Update all control dependencies for a cloned instruction to connect other
// cloned instructions rather than originals.
absl::Status UpdateControlDependencies(HloInstruction* original,
                                       HloInstruction* new_instr,
                                       const InstructionMap& cloned_map) {
  for (auto* pred : original->control_predecessors()) {
    auto it = cloned_map.find(pred);
    if (it == cloned_map.end()) {
      continue;
    }
    // Only update add control dependencies between ops outside of the loop or
    // within the loop body. If the control dependency crosses the loop boundary
    // it is enforced by the loop structure.
    // Note that parent can be null here if the instruction is in flight in a
    // body builder. If both parents are null, then these instructions will be
    // in the same computation eventually and we do want to add the control
    // dependency here.
    if (it->second->parent() == new_instr->parent()) {
      ABSL_RETURN_IF_ERROR(it->second->AddControlDependencyTo(new_instr));
    }
  }
  return absl::OkStatus();
}

// Checks for the condition where all indices except the one passed as parameter
// of a dynamic slice are constants. Something like dynamic-slice(operand, i, c,
// c), where "c" are constants and "i" is a dynamic value.
bool AllIndicesConstantsExceptOne(
    const HloDynamicUpdateSliceInstruction* dyn_update, int64_t index) {
  if (dyn_update->operand(index)->IsConstant()) {
    return false;
  }
  for (int64_t i = dyn_update->first_index_operand_number();
       i < dyn_update->operand_count(); ++i) {
    if (i == index) {
      continue;
    }
    if (!dyn_update->operand(i)->IsConstant()) {
      return false;
    }
  }
  return true;
}

// Checks if a dynamic-update-slice() HLO has only the first dimension being
// actually inserted "sliced" and the other dimensions are the same size of the
// output on the tensor to be "inserted".
std::optional<int> GetSlicedDimension(
    const HloDynamicUpdateSliceInstruction* dyn_update) {
  std::optional<int> sliced_dim;
  for (int64_t i = dyn_update->first_index_operand_number();
       i < dyn_update->operand_count(); ++i) {
    const HloInstruction* idx = dyn_update->operand(i);
    if (!idx->IsConstant()) {
      if (sliced_dim.has_value()) {
        return std::nullopt;
      }
      sliced_dim = i - dyn_update->first_index_operand_number();
      continue;
    }
    if (Cast<HloConstantInstruction>(idx)->literal().GetFirstInteger() != 0) {
      return std::nullopt;
    }
  }
  return sliced_dim;
}

bool CheckIndexIsMonotonic(
    const HloInstruction* index,
    absl::flat_hash_map<const HloInstruction*, Range>& induction_map,
    HloDataflowAnalysis* dataflow_analysis) {
  // Because the only math operations supported by RecursivelyIdentifyRange()
  // are only sub/add then checking that we can compute the range here is enough
  // to guarantee that the index is monotonic if the base index is monotonic. If
  // we want to make the function more powerful we need to have a more
  // sophisticated check for monotonicity.
  Range range =
      RecursivelyIdentifyRange(index, induction_map, dataflow_analysis);
  VLOG(6) << "Range for: " << index->ToString() << " " << range.ToString();
  return !range.IsEmpty() && range.IsBounded() && range.IsLinear();
}

// Returns true if `instr` is a dynamic-slice of `dus`'s buffer operand that
// reads exactly the slab `dus` writes: same start indices and a slice shape
// equal to the update's. Such a read feeding the update (e.g. `dus(buf,
// add(ds(buf, i), x), i)`, an in-place accumulation into a stacked buffer) is a
// read-modify-write of the slab.
bool IsReadModifyWriteSliceOf(const HloInstruction* instr,
                              const HloDynamicUpdateSliceInstruction* dus) {
  if (instr->opcode() != HloOpcode::kDynamicSlice ||
      instr->operand(0) != dus->operand(0) || instr->HasControlDependencies() ||
      !ShapeUtil::Compatible(instr->shape(), dus->update()->shape())) {
    return false;
  }
  // Both read the same buffer, so they have the same number of indices, unless
  // one uses a single vector of indices (which shape inference accepts) and the
  // other scalar indices.
  if (instr->operand_count() - 1 !=
      dus->operand_count() - dus->first_index_operand_number()) {
    return false;
  }
  for (int64_t i = 1; i < instr->operand_count(); ++i) {
    const HloInstruction* a = instr->operand(i);
    const HloInstruction* b =
        dus->operand(dus->first_index_operand_number() + i - 1);
    if (a != b &&
        !(a->IsConstant() && b->IsConstant() && a->literal() == b->literal())) {
      return false;
    }
  }
  return true;
}

// Check that the parameter is only used in a pattern param -> gte ->
// dyn-slice(,i, ...) where the only users of the parameter are an extraction of
// a subslice of it driven by the loop iteration counter. If
// `allow_read_modify_write` is true, the parameter may additionally be read by
// dynamic-slices of exactly the slab the dynamic-update-slice writes (see
// IsReadModifyWriteSliceOf); `has_read_modify_write` is set if any is found.
bool CheckParameterUsageIsCompatible(
    const HloInstruction* gte, const HloDynamicUpdateSliceInstruction* dus,
    const HloInstruction* dus_idx, int64_t sliced_index,
    bool allow_read_modify_write, bool& has_read_modify_write) {
  for (auto* user : gte->users()) {
    if (allow_read_modify_write && user != dus &&
        IsReadModifyWriteSliceOf(user, dus)) {
      has_read_modify_write = true;
      continue;
    }
    // Expected all users are dynamic-slices
    if (dus != user) {
      VLOG(5) << "CheckParameterUsageIsCompatible(): User not a dynamic slice "
                 "or the dynamic-update-slice for the output."
              << user->ToString();
      return false;
    }
    // Expected same index as dynamic-update-slice().
    if (user->operand(static_cast<HloDynamicUpdateSliceInstruction*>(user)
                          ->first_index_operand_number() +
                      sliced_index) != dus_idx) {
      VLOG(5) << "CheckParameterUsageIsCompatible(): Idx is not the same as "
                 "dynamic-update-slice() "
              << user->ToString();
      return false;
    }
  }
  return true;
}

// Given a kInsertedByPreviousStep custom call return the level it represents.
std::optional<int64_t> GetLevelFromCustomCall(const HloInstruction* instr) {
  if (!instr->IsCustomCall(CollectivePipeliner::kInsertedByPreviousStep)) {
    return std::nullopt;
  }
  return Cast<HloConstantInstruction>(instr->operand(1))
      ->literal()
      .GetFirstInteger();
}

std::optional<std::vector<HloInstruction*>>
CollectDynamicSliceIndicesIfConstant(HloInstruction* instr) {
  CHECK_EQ(instr->opcode(), HloOpcode::kDynamicSlice);
  std::vector<HloInstruction*> indices;
  HloDynamicSliceInstruction* dyn_slice =
      Cast<HloDynamicSliceInstruction>(instr);
  for (int64_t i = dyn_slice->first_index_operand_number();
       i < instr->operand_count(); ++i) {
    HloInstruction* operand = dyn_slice->mutable_operand(i);
    CHECK(operand->shape().dimensions().empty());
    std::vector<std::pair<HloInstruction*, int>> stack(
        1, std::make_pair(operand, 0));
    absl::flat_hash_set<HloInstruction*> visited;
    while (!stack.empty()) {
      auto& [curr_instr, operand_idx] = stack.back();
      if (operand_idx == curr_instr->operand_count()) {
        indices.push_back(curr_instr);
        stack.pop_back();
        continue;
      }
      HloInstruction* next_operand = curr_instr->mutable_operand(operand_idx++);
      if (next_operand->opcode() == HloOpcode::kParameter ||
          next_operand->HasSideEffect()) {
        return std::nullopt;
      }
      if (visited.insert(next_operand).second) {
        stack.push_back(std::make_pair(next_operand, 0));
      }
    }
  }
  return indices;
}

bool IsSupportedLoopIndexType(PrimitiveType type) {
  switch (type) {
    case PrimitiveType::S32:
    case PrimitiveType::S64:
    case PrimitiveType::S16:
    case PrimitiveType::S8:
    case PrimitiveType::U32:
    case PrimitiveType::U64:
    case PrimitiveType::U16:
    case PrimitiveType::U8:
      return true;
    default:
      return false;
  }
}

std::optional<Literal> CreateLiteralOfShape(const Shape& shape, int64_t value) {
  return primitive_util::PrimitiveTypeSwitch<std::optional<Literal>>(
      [&](auto kType) -> std::optional<Literal> {
        if constexpr (primitive_util::IsIntegralType(kType)) {
          using NativeT = typename primitive_util::NativeTypeOf<kType>;
          CHECK_LE(value, static_cast<absl::int128>(
                              std::numeric_limits<NativeT>::max()));
          CHECK_GE(value, static_cast<absl::int128>(
                              std::numeric_limits<NativeT>::min()));
          return LiteralUtil::CreateR0(static_cast<NativeT>(value));
        }
        return std::nullopt;
      },
      shape.element_type());
}

// Collect input data dependencies of instructions we want to pipeline that are
// simple to be cloned. Returns if an unexpected dependency has been found for
// pipelining.
bool CollectSimpleDependencies(HloInstruction* i,
                               std::vector<HloInstruction*>& deps_vector,
                               absl::flat_hash_set<HloInstruction*>& deps_set) {
  if (i->opcode() == HloOpcode::kDynamicSlice) {
    auto indices = CollectDynamicSliceIndicesIfConstant(i);
    if (!indices.has_value()) {
      return false;
    }
    deps_vector.insert(deps_vector.end(), indices->begin(), indices->end());
    deps_set.insert(indices->begin(), indices->end());
    return true;
  }
  for (HloInstruction* op : i->mutable_operands()) {
    absl::InlinedVector<HloInstruction*, 4> to_add;
    if (op->opcode() == HloOpcode::kBroadcast) {
      if (deps_set.insert(op).second) {
        to_add.push_back(op);
        op = op->mutable_operand(0);
        if (op->opcode() == HloOpcode::kConstant) {
          if (deps_set.insert(op).second) {
            to_add.push_back(op);
          }
        }
      }
    }
    deps_vector.insert(deps_vector.end(), to_add.rbegin(), to_add.rend());
  }
  return true;
}

// Check that the value we plan to push to the next iteration is stored
// in a way we support into an output to the loop.
// If this level 0 we require the unique dynamic update slice to feed directly
// into the root instruction. If this is level > 1 then we require that the
// unique dynamic_update slice is inserted using the index created in the
// previous level. In the kForwardSink mode, if the value to be pushed has
// multiple dynamic update slices in its user subtree, we will return all of
// those dynamic update slices along with all of the formatting ops between the
// value and the dynamic update slices.
std::tuple<std::vector<HloDynamicUpdateSliceInstruction*>,
           std::vector<HloInstruction*>, HloInstruction*>
CheckStoreIntoSliceIsCompatible(
    HloInstruction* instr, const HloComputation* while_body,
    int64_t level_to_operate_on, bool multi_uses_pipelining,
    HloPredicate acceptable_formatting,
    collective_pipeliner_utils::PipeliningDirection direction) {
  std::tuple<std::vector<HloDynamicUpdateSliceInstruction*>,
             std::vector<HloInstruction*>, HloInstruction*>
      empty_pair{{}, {}, nullptr};
  if ((!multi_uses_pipelining && instr->user_count() != 1) ||
      instr->operand_count() != 1 || instr->HasControlDependencies()) {
    return empty_pair;
  }
  // Set to collect instructions that have been already added.
  absl::flat_hash_set<HloInstruction*> added_instructions;
  HloInstruction* folded_instr = instr;
  std::vector<HloInstruction*> formatting_ops;
  absl::flat_hash_set<HloInstruction*> formatting_set;
  // Returns if this is an acceptable user of a pipelined instruction.
  // Generic elementwise ops can have multiple operands that require the inputs
  // of being saved across the loop. So protect them through
  // "multi_uses_pipelining" flag.
  auto is_acceptable_user = [&](HloInstruction* i) {
    if (i->HasControlDependencies() || !acceptable_formatting(i)) {
      return false;
    }
    if (i->opcode() == HloOpcode::kReduce && i->shape().IsArray() &&
        (ShapeUtil::ElementsIn(i->shape()) ==
             ShapeUtil::ElementsIn(instr->operand(0)->shape()) ||
         ShapeUtil::ElementsIn(instr->operand(0)->shape()) < 1024)) {
      return true;
    }
    if (direction ==
        collective_pipeliner_utils::PipeliningDirection::kForwardSink) {
      // TODO(maggioni): Support these ops in forward sink.
      if (HloPredicateIsOp<HloOpcode::kGetTupleElement,
                           HloOpcode::kReduceScatter>(i)) {
        return false;
      }
      // Allow DynamicUpdateSlice as a formatting op if it inserts in a
      // dimension other than the pipeline's sliced dimension (dim 0).
      // This enables sinking patterns where an intermediate DUS inserts
      // a value into a small buffer before the final DUS inserts into the
      // loop's output buffer. The intermediate DUS will be converted to a
      // scatter when the batch dimension is added.
      if (i->opcode() == HloOpcode::kDynamicUpdateSlice) {
        auto* dus = Cast<HloDynamicUpdateSliceInstruction>(i);
        auto sliced_dim = GetSlicedDimension(dus);
        // GetSlicedDimension checks that only one index is non-constant
        // and all constant indices are 0. The non-constant dimension must
        // not be dimension 0 (the pipeline's batch/sliced dimension).
        return sliced_dim.has_value() && *sliced_dim != 0;
      }
    }
    return collective_pipeliner_utils::IsBaseAcceptableFormattingOp(i) ||
           (multi_uses_pipelining && i->IsElementwise()) ||
           i->IsCustomCall(CollectivePipeliner::kInsertedByPreviousStep) ||
           i->IsCustomCall(CollectivePipeliner::kSunkByPreviousStep);
  };
  // Returns if this instruction is a dynamic-update-slice inserting the value
  // into a bigger buffer that we are going to pipeline to the next iteration.
  auto is_final_slice_insertion = [&](HloInstruction* i) {
    HloDynamicUpdateSliceInstruction* dyn_update =
        DynCast<HloDynamicUpdateSliceInstruction>(i);
    // Detect if this is a token sink instruction, which means that it has only
    // one user and the output is a token value.
    if (i->shape().IsToken() && i->user_count() == 1 &&
        i->parent()->root_instruction() == i->users()[0]) {
      return true;
    }
    if (dyn_update == nullptr || dyn_update->user_count() != 1) {
      return false;
    }
    if (level_to_operate_on == 0) {
      if (dyn_update->users()[0] == while_body->root_instruction()) {
        return true;
      }
      return false;
    }
    for (int64_t i = dyn_update->first_index_operand_number();
         i < dyn_update->operand_count(); ++i) {
      if (auto level = GetLevelFromCustomCall(dyn_update->operand(i))) {
        if (*level == level_to_operate_on) {
          return true;
        }
        return false;
      }
    }
    return false;
  };
  absl::flat_hash_set<HloInstruction*> final_slice_set;
  std::vector<HloDynamicUpdateSliceInstruction*> final_slice_insertions;
  std::vector<std::pair<HloInstruction*, int>> stack;
  HloInstruction* token_sink = nullptr;
  stack.push_back(std::make_pair(folded_instr, 0));
  // Post order traversal to discover the dynamic update slices.
  while (!stack.empty()) {
    auto& data = stack.back();
    HloInstruction* inst = data.first;
    if (data.second == inst->user_count()) {
      stack.pop_back();
      continue;
    }
    HloInstruction* next_user = inst->users()[data.second++];
    if (is_final_slice_insertion(next_user)) {
      // Token sinks are special cases, where a value is sent to an instruction
      // that doesn't have any other output except of a token, meaning that this
      // instruction is consuming the value in some target specific way.
      const bool is_token_sink =
          next_user->shape().IsToken() && next_user->user_count() == 1 &&
          next_user->parent()->root_instruction() == next_user->users()[0];
      if (!is_token_sink &&
          (next_user->user_count() != 1 || next_user->operand(1) != inst)) {
        return empty_pair;
      }
      if (final_slice_set.contains(next_user)) {
        continue;
      }
      if (direction != collective_pipeliner_utils::kForwardSink &&
          (!final_slice_insertions.empty() || token_sink != nullptr)) {
        return empty_pair;
      }
      if (is_token_sink) {
        token_sink = next_user;
        continue;
      }
      final_slice_insertions.push_back(
          Cast<HloDynamicUpdateSliceInstruction>(next_user));
      final_slice_set.insert(next_user);
      continue;
    }
    if (!is_acceptable_user(next_user)) {
      return empty_pair;
    }
    if (added_instructions.insert(next_user).second) {
      stack.push_back(std::make_pair(next_user, 0));
    }
  }
  if (final_slice_insertions.empty() && !token_sink) {
    return empty_pair;
  }
  stack.push_back(std::make_pair(folded_instr, 0));
  added_instructions.clear();
  // Post order traversal to discover the formatting ops.
  while (!stack.empty()) {
    auto& data = stack.back();
    HloInstruction* instr = data.first;
    if (data.second == 0 && instr != folded_instr) {
      if (!CollectSimpleDependencies(instr, formatting_ops, formatting_set)) {
        return empty_pair;
      }
      if (formatting_set.insert(instr).second) {
        formatting_ops.push_back(instr);
      }
    }
    if (data.second == instr->user_count()) {
      stack.pop_back();
      continue;
    }
    HloInstruction* next_user = instr->users()[data.second++];
    if (is_final_slice_insertion(next_user)) {
      continue;
    }
    if (added_instructions.insert(next_user).second) {
      stack.push_back(std::make_pair(next_user, 0));
    }
  }
  return std::make_tuple(final_slice_insertions, formatting_ops, token_sink);
}

bool IsLoopIterator(const HloInstruction* instr,
                    int64_t loop_iteration_tuple_idx) {
  if (instr->opcode() != HloOpcode::kGetTupleElement ||
      instr->operand(0)->opcode() != HloOpcode::kParameter) {
    return false;
  }
  return instr->tuple_index() == loop_iteration_tuple_idx;
}

// Scavenge operands that are dependencies not included in the ops set and that
// aren't the source_op passed as input parameter and return them in a vector.
std::vector<HloInstruction*> CollectDependenciesToPipeline(
    absl::Span<const HloInstruction* const> source_ops,
    absl::Span<HloInstruction* const> ops) {
  absl::flat_hash_set<const HloInstruction*> formatting_set(ops.begin(),
                                                            ops.end());
  formatting_set.insert(source_ops.begin(), source_ops.end());
  std::vector<HloInstruction*> to_return;
  for (const HloInstruction* op : ops) {
    for (HloInstruction* operand : op->operands()) {
      if (!formatting_set.contains(operand)) {
        formatting_set.insert(operand);
        to_return.push_back(operand);
      }
    }
  }
  return to_return;
}

std::optional<std::vector<HloInstruction*>> CollectIndependentOperandChain(
    HloInstruction* instr, int64_t loop_iter,
    const absl::flat_hash_set<const HloInstruction*>& loop_invariant_params,
    HloPredicate should_allow_loop_variant_parameter_in_chain,
    const absl::flat_hash_set<const HloInstruction*>&
        loop_invariant_instructions,
    bool should_add_loop_invariant_op_in_chain,
    CollectivePipeliner::AdditionalChainStartOpFinder
        additional_chain_start_op_finder) {
  std::vector<HloInstruction*> chain;
  absl::flat_hash_set<const HloInstruction*> visited_set({instr});
  std::vector<std::pair<HloInstruction*, int>> stack(1, {instr, 0});
  auto is_loop_variant_parameter_input =
      [&loop_invariant_params, loop_iter](const HloInstruction* instr) {
        if (instr->opcode() != HloOpcode::kGetTupleElement ||
            instr->operand(0)->opcode() != HloOpcode::kParameter) {
          return false;
        }
        return !IsLoopIterator(instr, loop_iter) &&
               !loop_invariant_params.contains(instr) &&
               !ShapeUtil::IsEffectiveScalar(instr->shape());
      };

  if (additional_chain_start_op_finder) {
    auto maybe_additional_op = additional_chain_start_op_finder(instr);
    if (maybe_additional_op.has_value()) {
      if (visited_set.insert(maybe_additional_op.value()).second) {
        stack.emplace_back(maybe_additional_op.value(), 0);
      }
    }
  }

  while (!stack.empty()) {
    auto& curr = stack.back();
    if (curr.second == curr.first->operand_count()) {
      if (curr.first != instr) {
        chain.push_back(curr.first);
      }
      stack.pop_back();
      continue;
    }
    HloInstruction* curr_operand = curr.first->mutable_operand(curr.second++);
    if (curr_operand->opcode() == HloOpcode::kParameter) {
      continue;
    }
    if (is_loop_variant_parameter_input(curr_operand) &&
        !should_allow_loop_variant_parameter_in_chain(curr_operand)) {
      return std::nullopt;
    }
    if (visited_set.insert(curr_operand).second) {
      stack.emplace_back(curr_operand, 0);
    }
  }
  for (auto* chain_instr : chain) {
    // Allow tokens in the chain.
    if (chain_instr->opcode() == HloOpcode::kAfterAll) {
      continue;
    }
    if (chain_instr->opcode() == HloOpcode::kRecvDone) {
      // Since we allow tokens in the chain, we need to exclude Recv-done in
      // the chain, to prevent pipelining Recv/Recv-done by accident.
      return std::nullopt;
    }
    const bool all_users_in_chain = absl::c_all_of(
        chain_instr->users(), [&visited_set](const HloInstruction* u) {
          return visited_set.contains(u);
        });
    const bool is_scalar_shaped =
        ShapeUtil::IsEffectiveScalar(chain_instr->shape());
    if (!all_users_in_chain) {
      // Whether we should allow loop variant parameter in the operand chain of
      // the collective.
      bool allow_loop_variant_parameter_in_chain =
          (chain_instr->opcode() != HloOpcode::kGetTupleElement ||
           chain_instr->operand(0)->opcode() != HloOpcode::kParameter ||
           !should_allow_loop_variant_parameter_in_chain(chain_instr));
      // Whether we should allow loop invariant instructions in the operand
      // chain of the collective.
      bool add_loop_invariant_op_in_chain =
          (should_add_loop_invariant_op_in_chain &&
           loop_invariant_instructions.contains(chain_instr));
      if ((!loop_invariant_params.contains(chain_instr) && !is_scalar_shaped &&
           allow_loop_variant_parameter_in_chain) &&
          !add_loop_invariant_op_in_chain) {
        return std::nullopt;
      }
    }
  }
  return std::move(chain);
}

// Collect chains of instructions that we can pipeline backwards.
// These are chains of instructions culminating in one of the instructions we
// are interested in pipelining (like all-gather for example), that have uses
// only inside the chain (except for scalar instructions that get duplicated)
// and use a parameter value from the loop that is invariant (doesn't get
// updated between loop iterations).
std::optional<std::vector<HloInstruction*>> CollectChainsToPushBackwards(
    HloInstruction* instr, int64_t loop_iter, const HloComputation* while_body,
    int64_t level_to_operate_on,
    const absl::flat_hash_set<const HloInstruction*>& loop_invariant_params,
    HloPredicate should_allow_loop_variant_parameter_in_chain,
    bool should_allow_control_dependencies,
    const absl::flat_hash_set<const HloInstruction*>&
        loop_invariant_instructions,
    bool should_add_loop_invariant_op_in_chain,
    CollectivePipeliner::AdditionalChainStartOpFinder
        additional_chain_start_op_finder) {
  if (instr->HasControlDependencies() && !should_allow_control_dependencies) {
    return std::nullopt;
  }
  return CollectIndependentOperandChain(
      instr, loop_iter, loop_invariant_params,
      should_allow_loop_variant_parameter_in_chain, loop_invariant_instructions,
      should_add_loop_invariant_op_in_chain, additional_chain_start_op_finder);
}

// Given a dynamic-update-slice find the output index of the loop we feed into.
// We assume that the insertion instruction has been already validated.
std::optional<int64_t> FindOutputIndexForDynamicUpdateSlice(
    const HloInstruction* dus, const HloInstruction* root_instr) {
  std::optional<int64_t> output_idx;
  while (dus->opcode() == HloOpcode::kDynamicUpdateSlice) {
    if (dus->user_count() != 1) {
      output_idx = std::nullopt;
      break;
    }
    if (dus->users()[0] == root_instr) {
      auto indices = root_instr->OperandIndices(dus);
      if (indices.size() != 1) {
        output_idx = std::nullopt;
        break;
      }
      output_idx = indices[0];
      break;
    }
    dus = Cast<HloDynamicUpdateSliceInstruction>(dus->users()[0]);
  }
  return output_idx;
}

std::vector<HloInstruction*> MapNewOperands(
    absl::Span<HloInstruction* const> operands, const InstructionMap& clone_map,
    bool allow_unmapped = false) {
  std::vector<HloInstruction*> new_operands;
  new_operands.reserve(operands.size());
  for (HloInstruction* operand : operands) {
    auto it = clone_map.find(operand);
    HloInstruction* mapped_operand = operand;
    CHECK(it != clone_map.end() || allow_unmapped)
        << operand->ToString() << " not present in map";
    if (it != clone_map.end()) {
      mapped_operand = it->second;
    }
    new_operands.push_back(mapped_operand);
  }
  return new_operands;
}

// Information regarding the movement of data for the pipelining directions:
//  (i)      kBackward: pushed to the previous iteration,
//  (ii)      kForward: pushed to the next iteration, and
//  (iii) kForwardSink: completely pushed outside of the loop.
// collectives_to_move has only a single collective for (i) and (ii), but can
// have multiple collectives for (iii). Similarly, dynamic_update_slices can
// have multiple instructions for only (iii). In that case, sliced_idx for each
// dynamic-update-slice is the same, so we store one value to represent all of
// them. Output_indices[i] represents where dynamic_update_slices[i] is
// in the original while tuple. formatting_ops are the instructions between the
// collective(s) to be pushed and the respective dynamic-update-slice(s). Empty
// or -1 indicates the absence of the respective information. The only mandatory
// field is collectives_to_move.
struct WhileMoveInfo {
  std::vector<HloInstruction*> collectives_to_move;
  std::vector<HloDynamicUpdateSliceInstruction*> dynamic_update_slices;
  std::vector<HloInstruction*> formatting_ops;
  int64_t sliced_idx;
  std::vector<int64_t> output_indices;
  HloInstruction* sink_instruction;
  bool invalidated = false;
};

// Returns the dependencies of `move_info`'s formatting ops that read the slab
// its dynamic-update-slice writes (see IsReadModifyWriteSliceOf). When the
// update is deferred, these are re-read at the deferred index instead of being
// carried in the loop state. Empty unless `enabled` (see
// CollectivePipeliner::Config::pipeline_read_modify_write_dynamic_update_slices):
// loops that were not validated for it must keep carrying every value.
std::vector<HloInstruction*> CollectReadModifyWriteReads(
    const WhileMoveInfo& move_info, bool enabled) {
  std::vector<HloInstruction*> reads;
  if (!enabled || move_info.dynamic_update_slices.empty()) {
    return reads;
  }
  for (HloInstruction* dep : CollectDependenciesToPipeline(
           absl::MakeConstSpan(move_info.collectives_to_move),
           absl::MakeConstSpan(move_info.formatting_ops))) {
    if (IsReadModifyWriteSliceOf(dep,
                                 move_info.dynamic_update_slices.front())) {
      reads.push_back(dep);
    }
  }
  return reads;
}

std::string ToString(const WhileMoveInfo& move_info) {
  // Combine the dynamic-update-slices and output indices into a single vector
  // so we can print them together.
  if (!move_info.dynamic_update_slices.empty()) {
    CHECK_EQ(move_info.dynamic_update_slices.size(),
             move_info.output_indices.size());
  }
  std::vector<std::pair<HloInstruction*,
                        decltype(move_info.output_indices)::value_type>>
      zip_result;
  zip_result.reserve(move_info.output_indices.size());
  if (!move_info.dynamic_update_slices.empty()) {
    for (int64_t i = 0; i < move_info.dynamic_update_slices.size(); ++i) {
      zip_result.push_back(std::make_pair(move_info.dynamic_update_slices[i],
                                          move_info.output_indices[i]));
    }
  } else if (move_info.output_indices.size() > 0) {
    CHECK_NE(move_info.sink_instruction, nullptr);
    zip_result.push_back(std::make_pair(move_info.sink_instruction,
                                        move_info.output_indices[0]));
  }
  return absl::StrFormat(
      "\tCollectives:\n\t\t%s\n\tDynamicUpdateSlices:\n\t\t%s\n\tFormatting "
      "ops:\n\t\t%s\n\tSliced index: %d",
      absl::StrJoin(move_info.collectives_to_move, ",\n\t\t",
                    [](std::string* out, HloInstruction* instr) {
                      absl::StrAppend(out, instr->name());
                    }),
      absl::StrJoin(zip_result, ",\n\t\t",
                    [](std::string* out, const auto& item) {
                      absl::StrAppend(
                          out, absl::StrFormat("%s (%d)", item.first->name(),
                                               item.second));
                    }),
      absl::StrJoin(move_info.formatting_ops, ",\n\t\t",
                    [](std::string* out, HloInstruction* instr) {
                      absl::StrAppend(out, instr->name());
                    }),
      move_info.sliced_idx);
}

// Set channel_id of instruction to next available to avoid collisions, if
// necessary.
void UpdateInstructionChannelId(HloInstruction* cloned_instr,
                                int64_t& next_channel_id,
                                bool update_collective) {
  // Avoid updating Send and Recv instructions because pipelined Send and Recv
  // instructions should keep the same channel-id to indicate that the group of
  // instructions need to cooperate.
  if (const auto* send_recv_instr =
          DynCast<HloSendRecvInstruction>(cloned_instr)) {
    if (!send_recv_instr->is_host_transfer()) {
      return;
    }
  }
  if (auto* channel_instr = DynCast<HloChannelInstruction>(cloned_instr)) {
    if (channel_instr->opcode() == HloOpcode::kSendDone ||
        channel_instr->opcode() == HloOpcode::kRecvDone) {
      auto* operand = channel_instr->operand(0);
      CHECK(operand->opcode() == HloOpcode::kSend ||
            operand->opcode() == HloOpcode::kRecv);
      channel_instr->set_channel_id(
          Cast<HloChannelInstruction>(operand)->channel_id());
      return;
    }
    if (update_collective && channel_instr->channel_id()) {
      channel_instr->set_channel_id(next_channel_id++);
    }
  }
}

// Update scheduling annotation with a new id. If the original id was not seen
// before (checking annotation_map), use a new id and save it in the map. If it
// was seen before, use the saved id.
absl::Status UpdateInstructionSchedulingAnnotation(
    HloInstruction* cloned_instr, int64_t& scheduling_id,
    absl::flat_hash_map<int64_t, int64_t>& annotation_map) {
  ABSL_ASSIGN_OR_RETURN(std::optional<int64_t> annotation_idx,
                   GetSchedulingAnnotationGroupId(cloned_instr));
  if (annotation_idx) {
    if (!annotation_map.contains(*annotation_idx)) {
      annotation_map[*annotation_idx] = scheduling_id++;
    }
    ABSL_RETURN_IF_ERROR(SetSchedulingAnnotationGroupId(
        cloned_instr, annotation_map[*annotation_idx]));
  }
  return absl::OkStatus();
}

// Clones a chain of instructions from a move_info for backward movement, and
// returns the cloned of the last instruction in the chain. The last instruction
// in the chain is the collective instruction being pipelined and shouldn't be
// shared by multiple chains. As such, the last_cloned being returned shouldn't
// be nullptr.
template <typename Comp>
absl::StatusOr<HloInstruction*> CloneBackwardChain(
    Comp& target_computation, const WhileMoveInfo& move_info,
    InstructionMap& clone_map, int64_t loop_iter_idx, int64_t& next_channel_id,
    bool update_collective_channel_id, int64_t& next_scheduling_id,
    absl::flat_hash_map<int64_t, int64_t>& annotation_map,
    LoopVariantParameterInfo* loop_variant_parameter_info = nullptr,
    CollectivePipeliner::HloPostprocessor postprocess_pipelined_ops = {}) {
  std::vector<HloInstruction*> to_clone(move_info.formatting_ops.begin(),
                                        move_info.formatting_ops.end());
  to_clone.push_back(move_info.collectives_to_move[0]);
  HloInstruction* last_cloned = nullptr;
  for (auto* chain_op : to_clone) {
    // Do not clone a loop iterator or an op that is already cloned.
    if (IsLoopIterator(chain_op, loop_iter_idx) ||
        clone_map.contains(chain_op)) {
      continue;
    }
    auto new_operands = MapNewOperands(chain_op->operands(), clone_map);
    HloInstruction* cloned = target_computation.AddInstruction(
        chain_op->CloneWithNewOperands(chain_op->shape(), new_operands));
    ABSL_RETURN_IF_ERROR(UpdateControlDependencies(chain_op, cloned, clone_map));
    UpdateInstructionChannelId(cloned, next_channel_id,
                               update_collective_channel_id);
    if (next_scheduling_id != -1) {
      RemoveSchedulingAnnotation(cloned);
    }
    clone_map[chain_op] = cloned;
    if (postprocess_pipelined_ops) {
      ABSL_RETURN_IF_ERROR(
          postprocess_pipelined_ops(cloned, /*new_while_instr=*/nullptr));
    }
    last_cloned = cloned;
    if (loop_variant_parameter_info != nullptr &&
        chain_op->opcode() == HloOpcode::kGetTupleElement &&
        chain_op->operand(0)->opcode() == HloOpcode::kParameter &&
        chain_op->tuple_index() != loop_iter_idx) {
      loop_variant_parameter_info->push_back(
          std::make_pair(chain_op->tuple_index(), cloned));
    }
  }
  CHECK_NE(last_cloned, nullptr);
  return last_cloned;
}

// Analyzes a loop and collects information to understand if this transformation
// can be performed or if it should be performed (because there are collectives
// to optimize).
class WhileLoopAnalysis {
 public:
  explicit WhileLoopAnalysis(
      HloInstruction* while_instr, int64_t max_pipelining_per_loop,
      bool pipeline_use_tree, bool process_different_sized_options,
      HloDataflowAnalysis* dataflow_analysis,
      std::optional<ConstantValue> known_start = std::nullopt,
      bool delay_sinking_large_collectives = false,
      int64_t collective_size_threshold = INT64_MAX,
      bool pipeline_read_modify_write_dynamic_update_slices = false)
      : while_(while_instr),
        loop_start_(known_start),
        max_pipelining_per_loop_(max_pipelining_per_loop),
        dataflow_analysis_(dataflow_analysis),
        pipeline_use_tree_(pipeline_use_tree),
        process_different_sized_options_(process_different_sized_options),
        delay_sinking_large_collectives_(delay_sinking_large_collectives),
        collective_size_threshold_(collective_size_threshold),
        pipeline_read_modify_write_dynamic_update_slices_(
            pipeline_read_modify_write_dynamic_update_slices) {}
  std::optional<ConstantValue> GetLoopIterationCount() const;
  std::optional<ConstantValue> GetLoopStart() const;
  std::optional<ConstantValue> GetLoopIncrement() const;
  const std::vector<WhileMoveInfo>& GetMoveInfos() const;
  std::optional<int64_t> GetLoopIterationIdx() const {
    return loop_iteration_idx_;
  }
  int64_t GetDUSIndex(const HloInstruction* dus) const;
  const absl::flat_hash_map<HloInstruction*, int64_t>& GetDUSIndices() const {
    return dus_index_map_;
  }
  int64_t GetUniqueDUSIndices() const { return dus_index_map_.size(); }
  int64_t GetMaxPipeliningPerLoop() const { return max_pipelining_per_loop_; }
  bool PipelineReadModifyWriteDynamicUpdateSlices() const {
    return pipeline_read_modify_write_dynamic_update_slices_;
  }

  bool ComputeLoopStatistics();
  // Checks if the given dynamic-update-slice is supported for pipelining and
  // returns its slice dimension and index in the while tuple if supported.
  // Returns std::nullopt if it is not supported, which can happen for several
  // reasons:
  // - The slice dimension can not be found or is not 0 for forward-sinking.
  // - The number of slices size does not match the loop iteration count.
  // - There is an unexpected shape/size in the overall dependency chain.
  // - The buffer to insert into is not a GTE from the loop parameter.
  // - The parameter usage is not compatible with the expected pattern.
  // - The update slicing is not compatible with the expected pattern.
  // - The update index is not monotonic.
  // - The output index for the insertion can not be found.
  std::optional<std::pair<int64_t, int64_t>> IsSupportedDynamicUpdateSlice(
      const HloDynamicUpdateSliceInstruction* dyn_update,
      const HloInstruction* instr,
      const std::vector<HloInstruction*>& formatting_ops,
      collective_pipeliner_utils::PipeliningDirection direction,
      int64_t level_to_operate_on,
      const absl::flat_hash_map<int64_t, int64_t>& parameter_gtes_count,
      absl::flat_hash_map<const HloInstruction*, Range>& index_ranges) const;

  // Merges the new collective (instr) with the existing one stored in
  // move_infos_[indices_to_merge[0]]. indices_to_merge.size() should be 1.
  // This is done by adding the formating ops of the new collective and the new
  // collective itself to the formatting ops of the existing collective.

  void MergeIntoExistingCollectivesForward(
      HloInstruction* instr, std::vector<HloInstruction*> formatting_ops,
      std::vector<HloDynamicUpdateSliceInstruction*> dyn_updates,
      HloInstruction* sink_instruction, std::vector<int64_t> indices_to_merge,
      absl::flat_hash_map<const HloInstruction*, int64_t> instruction_order);
  // Merges the new collective (inst) and the existing collectives in
  // indices_to_merge into a single entry in move_infos_. This is done because
  // they mutually share at least one dynamic-update-slice so their dynamic
  // update slices and formatting ops become inseparable. The smallest index in
  // indices_to_merge is picked to hold the merged entry at the end and other
  // entries in indices_to_merge are removed from move_infos_.
  void MergeIntoExistingCollectivesForwardSink(
      HloInstruction* instr, std::vector<HloInstruction*> formatting_ops,
      std::vector<HloDynamicUpdateSliceInstruction*> dyn_updates,
      int64_t sliced_idx, std::vector<int64_t> output_indices,
      std::vector<int64_t> indices_to_merge,
      absl::flat_hash_map<const HloInstruction*, int64_t>&
          index_per_dyn_update_slice,
      absl::flat_hash_map<const HloInstruction*, int64_t> instruction_order);
  void MergeIntoExistingCollectives(
      HloInstruction* instr, std::vector<HloInstruction*> formatting_ops,
      std::vector<HloDynamicUpdateSliceInstruction*> dyn_updates,
      HloInstruction* sink_instruction, int64_t sliced_idx,
      std::vector<int64_t> output_indices,
      std::vector<int64_t> indices_to_merge,
      absl::flat_hash_map<const HloInstruction*, int64_t>&
          index_per_dyn_update_slice,
      absl::flat_hash_map<const HloInstruction*, int64_t> instruction_order,
      collective_pipeliner_utils::PipeliningDirection direction);
  void CollectCollectivesToMove(
      int64_t level_to_operate_on,
      collective_pipeliner_utils::PipeliningDirection direction,
      HloPredicate should_process, HloPredicate acceptable_formatting,
      HloPredicate should_allow_loop_variant_parameter_in_chain =
          HloPredicateFalse,
      bool should_allow_control_dependencies = false,
      bool should_add_loop_invariant_op_in_chain = false,
      CollectivePipeliner::AdditionalChainStartOpFinder
          additional_chain_start_op_finder = nullptr);
  HloInstruction* while_loop_instruction() const { return while_; }
  void ExtractLoopInvariantOps();

 private:
  HloInstruction* while_;
  std::optional<ConstantValue> loop_iteration_count_;
  std::optional<ConstantValue> loop_increment_;
  std::optional<ConstantValue> loop_start_;
  std::optional<ConstantValue> loop_bound_;
  std::optional<int64_t> loop_iteration_idx_;
  std::vector<WhileMoveInfo> move_infos_;
  absl::flat_hash_map<HloInstruction*, int64_t> dus_index_map_;
  absl::flat_hash_set<const HloInstruction*> invariant_loop_parameters_;
  absl::flat_hash_set<const HloInstruction*> invariant_loop_instructions_;
  int64_t max_pipelining_per_loop_;

  HloDataflowAnalysis* dataflow_analysis_;

  bool pipeline_use_tree_;
  bool process_different_sized_options_;
  bool delay_sinking_large_collectives_;
  int64_t collective_size_threshold_;
  bool pipeline_read_modify_write_dynamic_update_slices_;
};

int64_t WhileLoopAnalysis::GetDUSIndex(const HloInstruction* dus) const {
  auto it = dus_index_map_.find(dus);
  CHECK(it != dus_index_map_.end());
  return it->second;
}

void WhileLoopAnalysis::ExtractLoopInvariantOps() {
  for (HloInstruction* inst :
       while_->while_body()->MakeInstructionPostOrder()) {
    if (inst->opcode() == HloOpcode::kConstant) {
      invariant_loop_instructions_.insert(inst);
      continue;
    }
    if (invariant_loop_instructions_.contains(inst)) {
      continue;
    }
    // Nodes that only consume loop invariants are also invariants.
    bool should_add = true;
    for (const HloInstruction* operand : inst->operands()) {
      should_add &= (invariant_loop_instructions_.contains(operand) ||
                     invariant_loop_parameters_.contains(operand));
    }
    if (should_add) {
      invariant_loop_instructions_.insert(inst);
    }
  }
}

bool WhileLoopAnalysis::ComputeLoopStatistics() {
  // Loop iteration count already computed. This means a previous analysis as
  // been successful and we don't need to do anything.
  if (loop_iteration_count_) {
    return true;
  }
  std::optional<ParsedWhileLoop> parsed_loop =
      PatternMatchParseWhileLoop(while_, {dataflow_analysis_});
  if (!parsed_loop || !parsed_loop->static_while_loop) {
    return false;
  }
  if (!IsSupportedLoopIndexType(
          while_->shape()
              .tuple_shapes(parsed_loop->static_while_loop->induction_var_index)
              .element_type())) {
    return false;
  }
  const HloInstruction* loop_root = while_->while_body()->root_instruction();
  const int64_t bitwidth = primitive_util::BitWidth(
      loop_root->operand(parsed_loop->static_while_loop->induction_var_index)
          ->shape()
          .element_type());
  const bool is_signed = primitive_util::IsSignedIntegralType(
      loop_root->operand(parsed_loop->static_while_loop->induction_var_index)
          ->shape()
          .element_type());
  const ConstantValue bound =
      is_signed ? ConstantValue::GetSigned(
                      parsed_loop->static_while_loop->loop_bound, bitwidth)
                : ConstantValue::GetUnsigned(
                      parsed_loop->static_while_loop->loop_bound, bitwidth);
  const ConstantValue increment =
      is_signed ? ConstantValue::GetSigned(
                      parsed_loop->static_while_loop->step_size, bitwidth)
                : ConstantValue::GetUnsigned(
                      parsed_loop->static_while_loop->step_size, bitwidth);
  loop_start_ =
      is_signed ? ConstantValue::GetSigned(
                      parsed_loop->static_while_loop->induction_var_init_value,
                      bitwidth)
                : ConstantValue::GetUnsigned(
                      parsed_loop->static_while_loop->induction_var_init_value,
                      bitwidth);

  auto iteration_range = bound.sub(*loop_start_);
  auto iter_count = iteration_range.div(increment);
  loop_iteration_count_ =
      iteration_range.mod(increment).gt(
          ConstantValue::GetZero(increment.GetBitwidth(), increment.IsSigned()))
          ? iter_count.add(ConstantValue::GetOne(increment.GetBitwidth(),
                                                 increment.IsSigned()))
          : iter_count;

  // Overflowing the iteration count.
  if (loop_iteration_count_->lt(iter_count)) {
    return false;
  }

  loop_bound_ = bound;
  loop_increment_ = increment;
  loop_iteration_idx_ = parsed_loop->static_while_loop->induction_var_index;

  VLOG(1) << "Bound: " << loop_bound_->ToString()
          << " Start: " << loop_start_->ToString()
          << " Increment: " << loop_increment_->ToString();
  // Simple invariant analysis. Just support arrays in the first nest of the
  // while() input.
  if (loop_root->opcode() == HloOpcode::kTuple) {
    HloInstruction* loop_parameter =
        while_->while_body()->parameter_instruction(0);
    absl::flat_hash_set<int64_t> invariant_indices;

    // 1. identify which tuple indices are passed through completely unmodified.
    // (This naturally catches scalars that LICM hoisted and threaded through
    // the state)
    for (int i = 0; i < loop_root->operand_count(); ++i) {
      const HloInstruction* out_val = loop_root->operand(i);
      if (out_val->opcode() == HloOpcode::kGetTupleElement &&
          out_val->tuple_index() == i &&
          out_val->operand(0) == loop_parameter) {
        invariant_indices.insert(i);
      }
    }

    // 2. register every clone in the loop body that reads an invariant index.
    for (HloInstruction* inst : while_->while_body()->instructions()) {
      if (inst->opcode() == HloOpcode::kGetTupleElement &&
          inst->operand(0) == loop_parameter &&
          invariant_indices.contains(inst->tuple_index())) {
        invariant_loop_parameters_.insert(inst);
      }
    }
  }

  // Extract all loop invariant instructions.
  ExtractLoopInvariantOps();

  return true;
}

std::optional<std::pair<int64_t, int64_t>>
WhileLoopAnalysis::IsSupportedDynamicUpdateSlice(
    const HloDynamicUpdateSliceInstruction* dyn_update,
    const HloInstruction* instr,
    const std::vector<HloInstruction*>& formatting_ops,
    collective_pipeliner_utils::PipeliningDirection direction,
    int64_t level_to_operate_on,
    const absl::flat_hash_map<int64_t, int64_t>& parameter_gtes_count,
    absl::flat_hash_map<const HloInstruction*, Range>& index_ranges) const {
  HloComputation* while_body = while_->while_body();
  const HloInstruction* loop_parameter =
      while_body->parameter_instructions()[0];
  std::optional<int64_t> sliced_dim = GetSlicedDimension(dyn_update);
  if (!sliced_dim.has_value()) {
    VLOG(5) << "Skipping " << instr->name()
            << " because couldn't find sliced dimension";
    return std::nullopt;
  }
  if (direction ==
          collective_pipeliner_utils::PipeliningDirection::kForwardSink &&
      (*sliced_dim != 0 || dyn_update->shape().dimensions(0) !=
                               loop_iteration_count_->GetUnsignedValue())) {
    VLOG(5) << "Skipping " << instr->name()
            << " because number of iteration of the loop doesn't match "
               "slices being inserted or slice dim is not 0. slice_dim = "
            << *sliced_dim
            << " loop count = " << loop_iteration_count_->GetUnsignedValue();
    return std::nullopt;
  }
  if (!process_different_sized_options_) {
    if (!formatting_ops.empty()) {
      if (instr->operand(0)->shape() != formatting_ops.back()->shape()) {
        VLOG(5) << "Skipping " << instr->name()
                << " because operand and last formatting op don't have the "
                   "same shape";
        return std::nullopt;
      }
      auto dependencies_to_pipeline = CollectDependenciesToPipeline(
          absl::MakeConstSpan({instr}), absl::MakeConstSpan(formatting_ops));
      bool skip_because_not_same_size = false;
      // If any instruction in the dependency chain is not of the same size
      // then we abort for this instruction.
      for (auto* dependency : dependencies_to_pipeline) {
        if (ShapeUtil::IsEffectiveScalar(dependency->shape())) {
          skip_because_not_same_size = true;
          break;
        }
      }
      if (skip_because_not_same_size) {
        VLOG(5)
            << "Skipping " << instr->name()
            << " because formatting ops do not have the expected shapes/sizes";
        return std::nullopt;
      }
    } else if (instr->operand(0)->shape() != instr->shape()) {
      VLOG(5) << "Skipping " << instr->name()
              << " because instr does not have the same shape as its operand";
      return std::nullopt;
    }
  }
  const HloInstruction* to_insert_into = dyn_update->operand(0);
  // Look through an optimization barrier wrapping a single GTE from the
  // loop parameter. Pattern: param -> GTE -> opt-barrier -> DUS.
  const HloInstruction* gte_for_insert = to_insert_into;
  if (to_insert_into->opcode() == HloOpcode::kOptimizationBarrier) {
    gte_for_insert = to_insert_into->operand(0);
  }
  bool always_sink = dyn_update->get_frontend_attribute(
                         CollectivePipeliner::kAlwaysSinkAttr) == "1";

  if (!always_sink && level_to_operate_on == 0 &&
      (gte_for_insert->opcode() != HloOpcode::kGetTupleElement ||
       gte_for_insert->operand(0) != loop_parameter)) {
    VLOG(5) << "Skipping " << instr->name()
            << " because slice to insert into is not a GTE from input "
               "parameter "
            << to_insert_into->ToString();
    return std::nullopt;
  }
  bool has_read_modify_write = false;
  // If Level is > 0 then we already did our analysis in the previous
  // iteration for safeness of this index to transform.
  if (level_to_operate_on == 0) {
    if (gte_for_insert->opcode() == HloOpcode::kGetTupleElement) {
      // GTE for this parameter is not CSEd. Abort because we don't analyze
      // every single use from other GTEs.
      if (parameter_gtes_count.at(gte_for_insert->tuple_index()) != 1) {
        VLOG(5) << "Skipping " << instr->name()
                << " because there are multiple parameter GTEs for this slice";
        return std::nullopt;
      }
    }
    // Only the users of the barrier are checked below, so the barrier must be
    // the only user of the buffer it wraps: any other read of the buffer would
    // stay in the current iteration and miss the deferred update.
    if (to_insert_into != gte_for_insert && gte_for_insert->user_count() != 1) {
      VLOG(5) << "Skipping " << instr->name()
              << " because the buffer behind the optimization barrier has "
                 "other users";
      return std::nullopt;
    }
    const HloInstruction* dyn_update_idx = dyn_update->operand(
        dyn_update->first_index_operand_number() + *sliced_dim);
    // Check parameter usage on to_insert_into (which may be an opt-barrier).
    // Its users should only be the DUS itself or, when pipelining forward,
    // dynamic-slices reading the slab the DUS writes (a read-modify-write, e.g.
    // an in-place accumulation into a stacked buffer).
    if (level_to_operate_on == 0 &&
        !CheckParameterUsageIsCompatible(
            to_insert_into, dyn_update, dyn_update_idx, *sliced_dim,
            /*allow_read_modify_write=*/
            pipeline_read_modify_write_dynamic_update_slices_ &&
                direction ==
                    collective_pipeliner_utils::PipeliningDirection::kForward,
            has_read_modify_write)) {
      VLOG(5) << "Skipping " << instr->name()
              << " because parameter usage doesn't follow the expected pattern";
      return std::nullopt;
    }
    if (has_read_modify_write) {
      // The read-modify-write reads are deferred together with the update:
      // the next iteration re-reads the slab at the deferred index (see
      // extract_and_process_slice), so the read, the formatting ops and the
      // write of a slab still run back to back, in the original order. This
      // is exact for any index, provided nothing that stays in the current
      // iteration consumes the read, so every transitive user of every
      // read-modify-write read must be one of the formatting ops that get
      // deferred (or the update itself). Ops such as broadcasts are pulled
      // into the formatting ops through their operands, without a check of
      // their own users, so the users are followed through them.
      absl::flat_hash_set<const HloInstruction*> formatting_set(
          formatting_ops.begin(), formatting_ops.end());
      absl::flat_hash_set<const HloInstruction*> visited;
      std::vector<const HloInstruction*> worklist;
      for (const HloInstruction* user : to_insert_into->users()) {
        if (user == dyn_update) {
          continue;
        }
        worklist.push_back(user);
        visited.insert(user);
      }
      bool is_read = true;
      while (!worklist.empty()) {
        std::vector<const HloInstruction*> next;
        for (const HloInstruction* node : worklist) {
          for (const HloInstruction* user : node->users()) {
            // The update consumes the deferred value, but not a bare read.
            if (user == dyn_update && !is_read) {
              continue;
            }
            if (!formatting_set.contains(user)) {
              VLOG(5) << "Skipping " << instr->name()
                      << " because the read-modify-write value " << node->name()
                      << " has a user outside the formatting ops: "
                      << user->name();
              return std::nullopt;
            }
            if (visited.insert(user).second) {
              next.push_back(user);
            }
          }
        }
        worklist = std::move(next);
        is_read = false;
      }
    }
    if (!AllIndicesConstantsExceptOne(
            dyn_update,
            dyn_update->first_index_operand_number() + *sliced_dim)) {
      VLOG(5) << "Skipping " << instr->name()
              << " because update slicing doesn't match expectation";
      return std::nullopt;
    }
    if (!CheckIndexIsMonotonic(dyn_update_idx, index_ranges,
                               dataflow_analysis_)) {
      VLOG(5) << "Skipping " << instr->name()
              << " because update index is not monotonic";
      return std::nullopt;
    }
  }
  std::optional<int64_t> output_idx = FindOutputIndexForDynamicUpdateSlice(
      dyn_update, while_body->root_instruction());
  if (!output_idx.has_value()) {
    VLOG(5) << "Skipping " << instr->name()
            << " because couldn't find unique output index for insertion";
    return std::nullopt;
  }
  // The deferred reads and write of a read-modify-write use the slab's loop
  // state position, so the update must go back to the position it was read
  // from. A loop that moves the slab to another position is not supported.
  if (has_read_modify_write &&
      (gte_for_insert->opcode() != HloOpcode::kGetTupleElement ||
       gte_for_insert->tuple_index() != *output_idx)) {
    VLOG(5) << "Skipping " << instr->name()
            << " because the read-modify-write output goes to loop state "
               "position "
            << *output_idx << ", not to the position it reads from";
    return std::nullopt;
  }
  return std::make_pair(*sliced_dim, *output_idx);
}

void WhileLoopAnalysis::MergeIntoExistingCollectivesForward(
    HloInstruction* instr, std::vector<HloInstruction*> formatting_ops,
    std::vector<HloDynamicUpdateSliceInstruction*> dyn_updates,
    HloInstruction* sink_instruction, std::vector<int64_t> indices_to_merge,
    absl::flat_hash_map<const HloInstruction*, int64_t> instruction_order) {
  CHECK_EQ(indices_to_merge.size(), 1);
  CHECK(dyn_updates.size() == 1 || sink_instruction != nullptr);
  int64_t target_idx = indices_to_merge[0];
  CHECK_EQ(move_infos_[target_idx].dynamic_update_slices.size(),
           dyn_updates.size());
  CHECK_EQ(move_infos_[target_idx].collectives_to_move.size(), 1);
  if (!dyn_updates.empty()) {
    HloDynamicUpdateSliceInstruction* dyn_update = dyn_updates[0];
    CHECK_EQ(move_infos_[target_idx].dynamic_update_slices[0], dyn_update)
        << "Not the same dynamic-update-slice for converging entry";
  }
  if (sink_instruction != nullptr) {
    CHECK_EQ(move_infos_[target_idx].sink_instruction, sink_instruction)
        << "Not the same sink instruction for converging entry";
  }
  absl::flat_hash_set<const HloInstruction*> existing_entry_instrs(
      move_infos_[target_idx].formatting_ops.begin(),
      move_infos_[target_idx].formatting_ops.end());
  existing_entry_instrs.insert(move_infos_[target_idx].collectives_to_move[0]);
  // If instr is already in the set then this instruction is already
  // in formatting-ops of the other one, so its already pipelined.
  if (existing_entry_instrs.contains(instr)) {
    return;
  }
  move_infos_[target_idx].formatting_ops.push_back(instr);
  for (auto* op : formatting_ops) {
    if (!existing_entry_instrs.contains(op)) {
      move_infos_[target_idx].formatting_ops.push_back(op);
    }
  }
  absl::c_sort(move_infos_[target_idx].formatting_ops,
               [&](const HloInstruction* a, const HloInstruction* b) {
                 return instruction_order[a] < instruction_order[b];
               });
}

void WhileLoopAnalysis::MergeIntoExistingCollectivesForwardSink(
    HloInstruction* instr, std::vector<HloInstruction*> formatting_ops,
    std::vector<HloDynamicUpdateSliceInstruction*> dyn_updates,
    int64_t sliced_idx, std::vector<int64_t> output_indices,
    std::vector<int64_t> indices_to_merge,
    absl::flat_hash_map<const HloInstruction*, int64_t>&
        index_per_dyn_update_slice,
    absl::flat_hash_map<const HloInstruction*, int64_t> instruction_order) {
  CHECK(!indices_to_merge.empty());
  // Always pick the smallest group index to absorb the others.
  const int64_t target_idx = *absl::c_min_element(indices_to_merge);
  absl::flat_hash_set<const HloInstruction*> existing_formatting_ops(
      move_infos_[target_idx].formatting_ops.begin(),
      move_infos_[target_idx].formatting_ops.end());
  absl::flat_hash_set<const HloInstruction*> existing_collectives_to_move(
      move_infos_[target_idx].collectives_to_move.begin(),
      move_infos_[target_idx].collectives_to_move.end());
  absl::flat_hash_set<const HloInstruction*> existing_dyn_updates(
      move_infos_[target_idx].dynamic_update_slices.begin(),
      move_infos_[target_idx].dynamic_update_slices.end());

  auto merge_entry_to_target =
      [&](std::vector<HloInstruction*> collectives_to_merge,
          std::vector<HloInstruction*>& formatting_ops_to_merge,
          std::vector<HloDynamicUpdateSliceInstruction*>& dyn_updates_to_merge,
          int64_t sliced_idx_to_merge,
          std::vector<int64_t>& output_indices_to_merge) {
        for (HloInstruction* op : collectives_to_merge) {
          if (!existing_collectives_to_move.contains(op) &&
              !existing_formatting_ops.contains(op)) {
            move_infos_[target_idx].collectives_to_move.push_back(op);
          }
        }
        for (HloInstruction* op : formatting_ops_to_merge) {
          if (!existing_formatting_ops.contains(op)) {
            move_infos_[target_idx].formatting_ops.push_back(op);
          }
        }
        for (int64_t i = 0; i < dyn_updates_to_merge.size(); ++i) {
          HloDynamicUpdateSliceInstruction* dyn_update =
              dyn_updates_to_merge[i];
          index_per_dyn_update_slice[dyn_update] = target_idx;
          if (!existing_dyn_updates.contains(dyn_update)) {
            move_infos_[target_idx].dynamic_update_slices.push_back(dyn_update);
            CHECK_EQ(sliced_idx_to_merge, move_infos_[target_idx].sliced_idx);
            move_infos_[target_idx].output_indices.push_back(
                output_indices_to_merge[i]);
          }
        }
      };

  // First merge the existing entries among themselves.
  for (int64_t idx : indices_to_merge) {
    if (idx == target_idx) {
      continue;
    }
    // Merge idx to target_idx and delete idx.
    merge_entry_to_target(
        move_infos_[idx].collectives_to_move, move_infos_[idx].formatting_ops,
        move_infos_[idx].dynamic_update_slices, move_infos_[idx].sliced_idx,
        move_infos_[idx].output_indices);
    move_infos_[idx].invalidated = true;
  }

  // Now merge the current entry into the existing target entry.
  merge_entry_to_target({instr}, formatting_ops, dyn_updates, sliced_idx,
                        output_indices);

  absl::c_sort(move_infos_[target_idx].formatting_ops,
               [&](const HloInstruction* a, const HloInstruction* b) {
                 return instruction_order[a] < instruction_order[b];
               });
}

void WhileLoopAnalysis::MergeIntoExistingCollectives(
    HloInstruction* instr, std::vector<HloInstruction*> formatting_ops,
    std::vector<HloDynamicUpdateSliceInstruction*> dyn_updates,
    HloInstruction* sink_instruction, int64_t sliced_idx,
    std::vector<int64_t> output_indices, std::vector<int64_t> indices_to_merge,
    absl::flat_hash_map<const HloInstruction*, int64_t>&
        index_per_dyn_update_slice,
    absl::flat_hash_map<const HloInstruction*, int64_t> instruction_order,
    collective_pipeliner_utils::PipeliningDirection direction) {
  if (direction ==
      collective_pipeliner_utils::PipeliningDirection::kForwardSink) {
    CHECK_EQ(sink_instruction, nullptr);
    MergeIntoExistingCollectivesForwardSink(
        instr, formatting_ops, dyn_updates, sliced_idx, output_indices,
        indices_to_merge, index_per_dyn_update_slice, instruction_order);
    return;
  }
  if (direction == collective_pipeliner_utils::PipeliningDirection::kForward) {
    MergeIntoExistingCollectivesForward(instr, formatting_ops, dyn_updates,
                                        sink_instruction, indices_to_merge,
                                        instruction_order);
    return;
  }
  CHECK(false) << "Backward pipelining is not supported in "
                  "MergeIntoExistingCollectives ";
}

// Returns the number of dimensions of the array shape, or 0 if the shape is not
// an array.
static int GetNumArrayDimensionsOrZero(const Shape& shape) {
  if (shape.IsArray()) {
    return shape.dimensions().size();
  }
  return 0;
}

void WhileLoopAnalysis::CollectCollectivesToMove(
    int64_t level_to_operate_on,
    collective_pipeliner_utils::PipeliningDirection direction,
    HloPredicate should_process, HloPredicate acceptable_formatting,
    HloPredicate should_allow_loop_variant_parameter_in_chain,
    bool should_allow_control_dependencies,
    bool should_add_loop_invariant_op_in_chain,
    CollectivePipeliner::AdditionalChainStartOpFinder
        additional_chain_start_op_finder) {
  move_infos_.clear();
  HloComputation* while_body = while_->while_body();
  const HloInstruction* loop_parameter =
      while_body->parameter_instructions()[0];

  // If the parameter tuple escapes then we can't guarantee that the replacement
  // for the next iteration is used by everybody unless we create a tuple with
  // the replacement that would probably limit overlap, so avoid this.
  if (absl::c_any_of(loop_parameter->users(), [](const HloInstruction* instr) {
        return instr->opcode() != HloOpcode::kGetTupleElement;
      })) {
    return;
  }

  if (absl::c_any_of(while_->users(), [](const HloInstruction* instr) {
        return instr->opcode() != HloOpcode::kGetTupleElement;
      })) {
    return;
  }
  absl::flat_hash_map<int64_t, int64_t> parameter_gtes_count;
  for (auto* user : loop_parameter->users()) {
    CHECK_EQ(user->opcode(), HloOpcode::kGetTupleElement);
    ++parameter_gtes_count[user->tuple_index()];
  }
  absl::flat_hash_map<const HloInstruction*, Range> index_ranges;
  absl::flat_hash_map<const HloInstruction*, int64_t>
      index_per_dyn_update_slice;
  std::optional<Range> index_range;
  if (loop_bound_) {
    // Compute the range of the index as "start + iteration_count * increment"
    index_range = Range{*loop_start_,
                        loop_start_->add(loop_iteration_count_
                                             ->sub(ConstantValue::GetOne(
                                                 loop_start_->GetBitwidth(),
                                                 loop_start_->IsSigned()))
                                             .mul(*loop_increment_)),
                        /*is_linear=*/true};
  }
  int64_t count = 0;
  absl::flat_hash_map<const HloInstruction*, int64_t> instruction_order;
  std::vector<HloInstruction*> instructions_post_order =
      while_body->MakeInstructionPostOrder();
  for (auto* instr : instructions_post_order) {
    if (instr->opcode() == HloOpcode::kGetTupleElement) {
      if (index_range && instr->tuple_index() == 0) {
        index_ranges.insert({instr, *index_range});
      }
    }
    instruction_order[instr] = count++;
  }

  for (auto* instr : instructions_post_order) {
    if (!should_process(instr)) {
      continue;
    }
    if (delay_sinking_large_collectives_ &&
        direction ==
            collective_pipeliner_utils::PipeliningDirection::kForwardSink &&
        ShapeUtil::ElementsIn(instr->shape()) >= collective_size_threshold_) {
      VLOG(1) << "Delay sinking " << instr->name() << " because its size "
              << ShapeUtil::ElementsIn(instr->shape())
              << " is greater than the threshold "
              << collective_size_threshold_;
      continue;
    }

    if (direction ==
            collective_pipeliner_utils::PipeliningDirection::kForward ||
        direction ==
            collective_pipeliner_utils::PipeliningDirection::kForwardSink) {
      auto [dyn_updates, formatting_ops, token_sink] =
          CheckStoreIntoSliceIsCompatible(
              instr, while_body, level_to_operate_on, pipeline_use_tree_,
              acceptable_formatting, direction);
      if (dyn_updates.empty() && token_sink == nullptr) {
        VLOG(5)
            << "Skipping " << instr->name()
            << " because storing into slice is not compatible with pipelining";
        continue;
      }
      CHECK(direction !=
                collective_pipeliner_utils::PipeliningDirection::kForward ||
            dyn_updates.size() == 1 || token_sink != nullptr);
      CHECK(direction !=
                collective_pipeliner_utils::PipeliningDirection::kForwardSink ||
            token_sink == nullptr);

      // Collect the information for each dynamic-update-slice. Skip the
      // collectives that have at least one unsupported dynamic-update-slice.
      int64_t sliced_idx = -1;
      std::vector<int64_t> output_indices;
      bool skip_instr = false;
      bool not_first_dyn_update = false;
      for (HloDynamicUpdateSliceInstruction* dyn_update : dyn_updates) {
        std::optional<std::pair<int64_t, int64_t>> maybe_dus_info =
            IsSupportedDynamicUpdateSlice(dyn_update, instr, formatting_ops,
                                          direction, level_to_operate_on,
                                          parameter_gtes_count, index_ranges);
        if (!maybe_dus_info.has_value()) {
          VLOG(5) << "Skipping " << instr->name() << " because "
                  << dyn_update->name() << " is not supported";
          skip_instr = true;
          break;
        }
        output_indices.push_back(maybe_dus_info->second);
        if (not_first_dyn_update) {
          // Dyn updates should not be writing into the same buffer.
          CHECK_NE(dyn_update->operand(0), dyn_updates[0]->operand(0));
          // Dyn updates should have the same slice index.
          CHECK_EQ(sliced_idx, maybe_dus_info->first);
        } else {
          sliced_idx = maybe_dus_info->first;
        }
        not_first_dyn_update = true;
      }
      if (skip_instr) {
        continue;
      }
      CHECK(sliced_idx != -1 || dyn_updates.empty());
      // First find the other collective groups that share at least one
      // dynamic-update-slice with the current collective.
      std::vector<int64_t> indices_to_merge;
      for (HloDynamicUpdateSliceInstruction* dyn_update : dyn_updates) {
        if (index_per_dyn_update_slice.find(dyn_update) !=
            index_per_dyn_update_slice.end()) {
          int64_t index = index_per_dyn_update_slice[dyn_update];
          if (!absl::c_linear_search(indices_to_merge, index)) {
            indices_to_merge.push_back(index);
          }
        }
      }
      if (token_sink != nullptr) {
        if (index_per_dyn_update_slice.find(token_sink) !=
            index_per_dyn_update_slice.end()) {
          indices_to_merge.push_back(index_per_dyn_update_slice[token_sink]);
        }
        CHECK_EQ(token_sink->users()[0],
                 token_sink->parent()->root_instruction());
        output_indices.push_back(
            token_sink->parent()->root_instruction()->OperandIndices(
                token_sink)[0]);
      }
      // Merge with the existing group(s) if common instructions are found.
      if (!indices_to_merge.empty()) {
        MergeIntoExistingCollectives(
            instr, formatting_ops, dyn_updates, token_sink, sliced_idx,
            output_indices, indices_to_merge, index_per_dyn_update_slice,
            instruction_order, direction);
      } else {
        // This group is isolated from existing groups, so it should be inserted
        // as a new entry to move_infos_.
        absl::c_sort(formatting_ops,
                     [&](const HloInstruction* a, const HloInstruction* b) {
                       return instruction_order[a] < instruction_order[b];
                     });
        for (HloDynamicUpdateSliceInstruction* dyn_update : dyn_updates) {
          index_per_dyn_update_slice[dyn_update] = move_infos_.size();
        }
        if (token_sink != nullptr) {
          index_per_dyn_update_slice[token_sink] = move_infos_.size();
        }
        move_infos_.push_back({{instr},
                               dyn_updates,
                               std::move(formatting_ops),
                               sliced_idx,
                               std::move(output_indices),
                               token_sink});
      }
    } else {
      CHECK_EQ(direction,
               collective_pipeliner_utils::PipeliningDirection::kBackward);
      auto chain_collected = CollectChainsToPushBackwards(
          instr, *loop_iteration_idx_, while_body, level_to_operate_on,
          invariant_loop_parameters_,
          should_allow_loop_variant_parameter_in_chain,
          should_allow_control_dependencies, invariant_loop_instructions_,
          should_add_loop_invariant_op_in_chain,
          additional_chain_start_op_finder);
      if (!chain_collected.has_value()) {
        VLOG(5) << "Skipping " << instr->name()
                << " because didn't find compatible slice of parameter";
        continue;
      }
      move_infos_.push_back(
          WhileMoveInfo{{instr}, {}, std::move(*chain_collected), {}, {}});
    }
    if (move_infos_.size() >= max_pipelining_per_loop_) {
      break;
    }
  }
  if (direction ==
      collective_pipeliner_utils::PipeliningDirection::kForwardSink) {
    int64_t last_index = move_infos_.size() - 1;
    for (int64_t i = move_infos_.size() - 1; i >= 0; --i) {
      if (move_infos_[i].invalidated) {
        move_infos_[i] = std::move(move_infos_[last_index]);
        move_infos_.pop_back();
        last_index--;
      }
    }
  }
  if (direction != collective_pipeliner_utils::PipeliningDirection::kForward) {
    return;
  }
  dus_index_map_.clear();
  for (auto& to_move : move_infos_) {
    CHECK(to_move.dynamic_update_slices.size() == 1 ||
          to_move.sink_instruction != nullptr);
    if (to_move.dynamic_update_slices.size() == 1) {
      HloInstruction* dus_index =
          to_move.dynamic_update_slices[0]->mutable_operand(
              to_move.dynamic_update_slices[0]->first_index_operand_number() +
              to_move.sliced_idx);
      auto it = dus_index_map_.find(dus_index);
      int64_t dus_index_tuple_position = dus_index_map_.size();
      if (it != dus_index_map_.end()) {
        dus_index_tuple_position = it->second;
      } else {
        dus_index_map_[dus_index] = dus_index_tuple_position;
      }
    }
  }
}

std::optional<ConstantValue> WhileLoopAnalysis::GetLoopIterationCount() const {
  return loop_iteration_count_;
}

std::optional<ConstantValue> WhileLoopAnalysis::GetLoopStart() const {
  return loop_start_;
}

std::optional<ConstantValue> WhileLoopAnalysis::GetLoopIncrement() const {
  return loop_increment_;
}

const std::vector<WhileMoveInfo>& WhileLoopAnalysis::GetMoveInfos() const {
  return move_infos_;
}

// Simple loop invariant check. If the data doesn't depend in any way from the
// input tuple consider it loop invariant.
// TODO: Extract something more complete in a separate file. This is current
// quite custom to the transformation here.
bool IsLoopInvariant(
    const HloInstruction* instr,
    absl::flat_hash_map<const HloInstruction*, bool>& invariant_cache) {
  auto it = invariant_cache.find(instr);
  if (it != invariant_cache.end()) {
    return it->second;
  }
  // This performs a post order iteration of the graph. First element is the
  // current HLO in the stack and the second parameter is the number of operands
  // to still visit before visiting the HLO itself.
  std::vector<std::pair<const HloInstruction*, int>> stack(
      1, std::make_pair(instr, 0));
  while (!stack.empty()) {
    auto& current = stack.back();
    invariant_cache[std::get<0>(current)] = true;
    if (std::get<0>(current)->HasSideEffect() ||
        std::get<0>(current)->opcode() == HloOpcode::kParameter) {
      invariant_cache[std::get<0>(current)] = false;
      stack.pop_back();
      continue;
    }
    if (std::get<0>(current)->operands().empty()) {
      invariant_cache[std::get<0>(current)] = true;
      stack.pop_back();
      continue;
    }
    if (std::get<1>(current) > 0) {
      auto* current_operand =
          std::get<0>(current)->operand(std::get<1>(current) - 1);
      auto cop_it = invariant_cache.find(current_operand);
      CHECK(cop_it != invariant_cache.end())
          << "Entry expected to be populated";
      if (!cop_it->second) {
        invariant_cache[std::get<0>(current)] = false;
        stack.pop_back();
        continue;
      }
    }
    if (std::get<0>(current)->operand_count() == std::get<1>(current)) {
      stack.pop_back();
      continue;
    }
    auto* next_operand = std::get<0>(current)->operand(std::get<1>(current)++);
    auto op_it = invariant_cache.find(next_operand);
    if (op_it == invariant_cache.end()) {
      stack.push_back(std::make_pair(next_operand, 0));
    } else if (!op_it->second) {
      invariant_cache[next_operand] &= op_it->second;
    }
  }
  it = invariant_cache.find(instr);
  CHECK(it != invariant_cache.end())
      << "We should have computed \"instr\" value";
  return it->second;
}

// Compute a shape that can hold a concatenation of tensors of shape base_shape.
Shape ComputeFullOutputShape(const WhileMoveInfo& move_info,
                             const Shape& base_shape) {
  HloDynamicUpdateSliceInstruction* dus = move_info.dynamic_update_slices[0];
  return ShapeUtil::PrependMajorDimension(
      dus->operand(0)->shape().dimensions()[move_info.sliced_idx], base_shape);
}

// Create zero of base type ptype and broadcast it to shape.
HloInstruction* CreateZero(HloComputation* comp, const Shape& shape,
                           PrimitiveType ptype) {
  if (shape.dimensions().empty()) {
    return comp->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::Zero(ptype)));
  }
  HloInstruction* zero_constant =
      comp->AddInstruction(HloInstruction::CreateBroadcast(
          shape,
          comp->AddInstruction(
              HloInstruction::CreateConstant(LiteralUtil::Zero(ptype))),
          {}));
  return zero_constant;
}

// In a nested loop structure, this calculates the final value of the outer loop
// induction variable without executing the inner loop. It determines the total
// number of iterations by computing the ceiling of the distance to the bound
// i.e.((bound - start + step - 1) / step). It guards against negative
// iterations by forcing the count to zero if the starting value is already past
// the bound. Finally, it projects the end state using the formula: final_value
// = start + (iters * step).
HloInstruction* ProjectNestedLoopCounter(
    HloInstruction* inner_while, int64_t t_idx, HloInstruction* loop_param,
    HloComputation::Builder& body_builder) {
  const Shape& shape = inner_while->shape().tuple_shapes(t_idx);
  // Only project scalar integers.
  if (!ShapeUtil::IsEffectiveScalar(shape) ||
      !primitive_util::IsIntegralType(shape.element_type())) {
    return nullptr;
  }

  int64_t bound_val = 0;
  int64_t step_val = 0;
  bool found = false;
  auto parsed = PatternMatchParseWhileLoop(inner_while);
  if (parsed && parsed->static_while_loop &&
      parsed->static_while_loop->induction_var_index == t_idx) {
    bound_val = parsed->static_while_loop->loop_bound;
    step_val = parsed->static_while_loop->step_size;
    found = true;
  } else {
    HloInstruction* cond_root =
        inner_while->while_condition()->root_instruction();
    if (cond_root->opcode() == HloOpcode::kCompare &&
        cond_root->operand(1)->opcode() == HloOpcode::kConstant) {
      std::optional<int64_t> bound =
          cond_root->operand(1)->literal().GetFirstInteger();
      if (bound.has_value()) {
        bound_val = *bound;
        HloInstruction* update =
            inner_while->while_body()->root_instruction()->mutable_operand(
                t_idx);
        // Look through GTE(Tuple) if necessary for the update
        while (update->opcode() == HloOpcode::kGetTupleElement &&
               update->operand(0)->opcode() == HloOpcode::kTuple) {
          update = update->mutable_operand(0)->mutable_operand(
              update->tuple_index());
        }
        if (update->opcode() == HloOpcode::kAdd &&
            update->operand(1)->opcode() == HloOpcode::kConstant) {
          std::optional<int64_t> step =
              update->operand(1)->literal().GetFirstInteger();
          if (step.has_value()) {
            step_val = *step;
            found = true;
          }
        }
      }
    }
  }
  if (!found || step_val <= 0) {
    return nullptr;
  }

  auto bound_literal = CreateLiteralOfShape(shape, bound_val);
  auto step_literal = CreateLiteralOfShape(shape, step_val);
  auto step_m1_literal = CreateLiteralOfShape(shape, step_val - 1);
  auto zero_literal = CreateLiteralOfShape(shape, 0);

  if (!bound_literal.has_value() || !step_literal.has_value() ||
      !step_m1_literal.has_value() || !zero_literal.has_value()) {
    return nullptr;
  }

  HloInstruction* i_start = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(shape, loop_param, t_idx));
  HloInstruction* bound_hlo = body_builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(*bound_literal)));
  HloInstruction* step_hlo = body_builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(*step_literal)));
  HloInstruction* zero_hlo = body_builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(*zero_literal)));

  HloInstruction* diff =
      body_builder.AddInstruction(HloInstruction::CreateBinary(
          shape, HloOpcode::kSubtract, bound_hlo, i_start));
  HloInstruction* dividend =
      body_builder.AddInstruction(HloInstruction::CreateBinary(
          shape, HloOpcode::kAdd, diff,
          body_builder.AddInstruction(
              HloInstruction::CreateConstant(std::move(*step_m1_literal)))));
  HloInstruction* iteration_count =
      body_builder.AddInstruction(HloInstruction::CreateBinary(
          shape, HloOpcode::kDivide, dividend, step_hlo));

  HloInstruction* past_bound = body_builder.AddInstruction(
      HloInstruction::CreateCompare(ShapeUtil::MakeShape(PRED, {}), i_start,
                                    bound_hlo, ComparisonDirection::kGe));
  iteration_count = body_builder.AddInstruction(HloInstruction::CreateTernary(
      shape, HloOpcode::kSelect, past_bound, zero_hlo, iteration_count));

  return body_builder.AddInstruction(HloInstruction::CreateBinary(
      shape, HloOpcode::kAdd, i_start,
      body_builder.AddInstruction(HloInstruction::CreateBinary(
          shape, HloOpcode::kMultiply, iteration_count, step_hlo))));
}

}  // namespace

// If there is a collective-permute instruction with _xla_send_recv_validation
// attribute in the computation, then during pipelining the loop trip count
// changes. This function fixes the attribute for the cloned instruction.
//
// For forward pipelining: A peeled collective permute is executed before the
// loop. This peeled collective permute runs for all the devices that were
// supposed to run on iteration 0. The second execution of collective-permute
// occurs in the second iteration of the old loop, but the first iteration of
// the transformed loop (because of the peeled instruction). Hence, the
// collective permutes inside the loop see iteration bounds reducing by 1. For
// example, let the original trip count be 7, and the attribute be
// {{0,4},{0,5},{1,5},{1,6},{2,6}}. For the peeled collective this attribute
// will become {{0,0},{0,0},{1,0},{1,0},{1,0}} and for the internal collective
// this will become {{0,3},{0,4},{0,4},{0,5},{1,5}}
//
// For backward pipelining: A peeled collective permute is executed after the
// loop. This peeled collective permute runs for all devices that were supposed
// to run the last iteration (trip_count-1). All the other executions, except
// the last instance of collective permute, except the last execution run
// as-it-is without any change to iteration bounds. So, only the devices that
// were supposed to run the last iteration instance see a change in their bounds
// inside the while loop. For example, let the original trip count be 7 and the
// attribute be {{0,4},{0,4},{1,5},{1,6},{2,6}}. For the peeled collective, this
// attribute will become {{1,0},{1,0},{1,0},{0,0},{0,0}} and for the collective
// inside while loop, this attribute will become
// {{0,4},{0,4},{1,5},{1,5},{2,5}}.

// Function that does the work of pushing forward instructions that have been
// determined that can be pipelined. Rough transformation:
// while (i < LAYERS) {
//   p0 = param(0)
//   p1 = param(1)
//   x = computation(p0)
//   xg = all-reduce(x)
//   y = computation(p1)
//   yg = all-reduce(y)
// }
//
// to
//
// x_prev = computation(p0)
// y_prev = computation(p1)
// i = i + 1
// while (i < LAYERS, x_prev, y_prev) {
//   p0 = param(0)
//   p1 = param(1)
//   xg = all-reduce(x_prev)
//   yg = all-reduce(y_prev)
//   x = computation(p0)
//   y = computation(p1)
//   x_prev = x
//   y_prev = y
// }
// xg_last = all-reduce(x)
// yg_last = all-reduce(y)
absl::StatusOr<HloInstruction*> TransformLoopForward(
    const WhileLoopAnalysis& loop_analysis, bool insert_non_alias_custom_call,
    int64_t level_to_operate_on, bool pipeline_use_tree,
    bool process_different_sized_ops, HloPredicate should_process,
    HloPredicate acceptable_formatting, HloPredicate reuse_output_buffer,
    int64_t& next_channel_id, bool update_collective_channel_id,
    CollectivePipeliner::HloPostprocessor post_processing_fn) {
  // Read-modify-write deferral is validated only for level 0 (see
  // IsSupportedDynamicUpdateSlice), so it must not run at higher levels.
  const bool read_modify_write_enabled =
      level_to_operate_on == 0 &&
      loop_analysis.PipelineReadModifyWriteDynamicUpdateSlices();
  // Defining some maps/sets to keep track of instructions duplicated.
  InstructionMap while_body_to_peeled;
  absl::flat_hash_set<HloInstruction*> to_skip_set;
  absl::flat_hash_map<HloInstruction*, HloInstruction*> formatting_map;
  absl::flat_hash_map<HloInstruction*, absl::InlinedVector<int64_t, 1>>
      is_output_instruction;
  std::vector<int64_t> moves_requiring_special_output;
  int64_t count = 0;
  // Add all-reduces to duplicate into a set.
  for (auto& to_move : loop_analysis.GetMoveInfos()) {
    CHECK((to_move.dynamic_update_slices.size() == 1 &&
           to_move.sink_instruction == nullptr) ||
          (to_move.dynamic_update_slices.empty() &&
           to_move.sink_instruction != nullptr));
    to_skip_set.insert(to_move.collectives_to_move.front());
    if (!to_move.formatting_ops.empty()) {
      formatting_map[to_move.formatting_ops.back()] =
          to_move.collectives_to_move.front();
    }
    const Shape& output_shape =
        to_move.formatting_ops.empty()
            ? to_move.collectives_to_move.front()->shape()
            : to_move.formatting_ops.back()->shape();
    // Reusing the output buffer's slab to carry the collective's operand to
    // the next iteration would overwrite the slab that a read-modify-write
    // update re-reads at the deferred point, so such moves always carry the
    // operand in a separate loop state element, whatever
    // `reuse_output_buffer` says.
    const bool has_read_modify_write =
        !CollectReadModifyWriteReads(to_move, read_modify_write_enabled)
             .empty();
    const bool reuse_requested =
        reuse_output_buffer(to_move.collectives_to_move.front()) &&
        output_shape ==
            to_move.collectives_to_move.front()->operand(0)->shape() &&
        to_move.sink_instruction == nullptr;
    if (reuse_requested && has_read_modify_write) {
      // The caller asked to reuse the output buffer (e.g.
      // CollectivePipeliner::Config::reuse_pipelined_op_buffer), but doing so
      // would be incorrect here. Ignoring the request costs one extra loop
      // state buffer of the collective operand's size.
      VLOG(1) << "CollectivePipeliner: not reusing the output buffer for "
              << to_move.collectives_to_move.front()->name() << " in loop "
              << loop_analysis.while_loop_instruction()->name()
              << ": read-modify-write update "
              << to_move.dynamic_update_slices.front()->ToString()
              << "; carrying "
              << to_move.collectives_to_move.front()->operand(0)->shape()
              << " in a separate loop state buffer.";
    }
    if (!reuse_requested || has_read_modify_write) {
      moves_requiring_special_output.push_back(count);
      if (!to_move.dynamic_update_slices.empty()) {
        to_skip_set.insert(to_move.dynamic_update_slices.front());
      } else {
        to_skip_set.insert(to_move.sink_instruction);
      }
    }
    ++count;
  }
  // Map get-tuple-elements() inside of the loop with elements passed to the
  // tuple that is the "init" of the loop.
  HloInstruction* while_loop = loop_analysis.while_loop_instruction();
  HloComputation* while_body = while_loop->while_body();
  CHECK_EQ(while_body->parameter_instructions().size(), 1)
      << "Expected only one parameter";
  HloInstruction* loop_parameter = while_body->parameter_instructions()[0];
  HloInstruction* loop_init = while_loop->mutable_operand(0);
  const int64_t initial_inputs = loop_init->operand_count();
  while_body_to_peeled[loop_parameter] = loop_init;
  for (auto* user : loop_parameter->users()) {
    CHECK_EQ(user->opcode(), HloOpcode::kGetTupleElement)
        << "Expected only get-tuple-elements as users";
    while_body_to_peeled[user] =
        loop_init->mutable_operand(user->tuple_index());
  }
  CHECK_EQ(while_body->root_instruction()->opcode(), HloOpcode::kTuple);
  for (int i = 0; i < while_body->root_instruction()->operand_count(); ++i) {
    is_output_instruction[while_body->root_instruction()->mutable_operand(i)]
        .push_back(i);
  }

  // Collect the new parameter shapes with the additional state for the indices
  // and construct new operand vectors for the init of the new loop and its root
  // instruction.
  HloComputation* loop_computation = while_loop->parent();
  std::vector<HloInstruction*> new_init_operands;
  std::vector<Shape> new_parameter_shapes;
  std::vector<HloInstruction*> new_root_operands;
  const int64_t operands_indices_count =
      loop_init->operand_count() + loop_analysis.GetUniqueDUSIndices();
  const int64_t new_loop_tuple_operand_count =
      operands_indices_count + moves_requiring_special_output.size();
  new_parameter_shapes.resize(new_loop_tuple_operand_count);
  new_root_operands.resize(new_loop_tuple_operand_count);
  new_init_operands.resize(new_loop_tuple_operand_count);
  for (int i = 0; i < loop_parameter->shape().tuple_shapes().size(); ++i) {
    new_parameter_shapes[i] = loop_parameter->shape().tuple_shapes(i);
    new_root_operands[i] = while_body->root_instruction()->mutable_operand(i);
    new_init_operands[i] = loop_init->mutable_operand(i);
  }

  // Duplicate the loop body into the loop parent computation, so that the first
  // iteration happens there.
  ABSL_ASSIGN_OR_RETURN(int64_t next_scheduling_id,
                   NextSchedulingGroupId(*while_loop->GetModule()));
  absl::flat_hash_map<int64_t, int64_t> annotation_map;
  for (auto* instr : while_body->MakeInstructionPostOrder()) {
    if (instr == loop_parameter) {
      continue;
    }
    if (to_skip_set.contains(instr)) {
      auto it = while_body_to_peeled.find(instr->operand(0));
      CHECK(it != while_body_to_peeled.end());
      HloInstruction* passthrough_operand = it->second;
      while_body_to_peeled[instr] = passthrough_operand;
      continue;
    }
    auto formatting_it = formatting_map.find(instr);
    if (formatting_it != formatting_map.end()) {
      auto it = while_body_to_peeled.find(formatting_it->second);
      CHECK(it != while_body_to_peeled.end());
      HloInstruction* passthrough_operand = it->second;
      while_body_to_peeled[instr] = passthrough_operand;
      continue;
    }
    std::vector<HloInstruction*> new_operands =
        MapNewOperands(instr->operands(), while_body_to_peeled);
    HloInstruction* cloned_instr = loop_computation->AddInstruction(
        instr->CloneWithNewOperands(instr->shape(), new_operands));
    ABSL_RETURN_IF_ERROR(
        UpdateControlDependencies(instr, cloned_instr, while_body_to_peeled));
    UpdateInstructionChannelId(cloned_instr, next_channel_id,
                               update_collective_channel_id);
    if (HasSchedulingAnnotation(cloned_instr) &&
        GetSchedulingAnnotation(cloned_instr)
            ->value()
            .iteration_id.has_value()) {
      RemoveSchedulingAnnotation(cloned_instr);
    } else {
      ABSL_RETURN_IF_ERROR(UpdateInstructionSchedulingAnnotation(
          cloned_instr, next_scheduling_id, annotation_map));
    }
    while_body_to_peeled[instr] = cloned_instr;
    auto output_it = is_output_instruction.find(instr);
    if (output_it != is_output_instruction.end()) {
      for (int64_t i : output_it->second) {
        new_init_operands[i] = cloned_instr;
      }
    }
  }

  // Add indices to access the slices for the previous iteration to the
  // loop state. Indices used multiple times for multiple slices have been
  // deduped.
  for (auto& dus : loop_analysis.GetDUSIndices()) {
    new_parameter_shapes[dus.second + initial_inputs] = dus.first->shape();
    new_root_operands[dus.second + initial_inputs] = dus.first;
    new_init_operands[dus.second + initial_inputs] =
        while_body_to_peeled[dus.first];
  }
  absl::flat_hash_map<int64_t, int64_t> moves_requiring_special_output_to_idx;
  for (int i = 0; i < moves_requiring_special_output.size(); ++i) {
    HloInstruction* collective =
        loop_analysis.GetMoveInfos()[moves_requiring_special_output[i]]
            .collectives_to_move.front();
    moves_requiring_special_output_to_idx[moves_requiring_special_output[i]] =
        operands_indices_count + i;
    new_parameter_shapes[operands_indices_count + i] =
        collective->operand(0)->shape();
    new_root_operands[operands_indices_count + i] =
        collective->mutable_operand(0);
    new_init_operands[operands_indices_count + i] =
        while_body_to_peeled[collective->mutable_operand(0)];
  }

  for (auto& move_info : loop_analysis.GetMoveInfos()) {
    auto pipelined_instrs = CollectDependenciesToPipeline(
        absl::MakeConstSpan(move_info.collectives_to_move),
        absl::MakeSpan(move_info.formatting_ops));
    // Reads of the slab the deferred dynamic-update-slice writes are re-read
    // from the buffer with the deferred index instead of being carried to the
    // next iteration (see extract_and_process_slice).
    const std::vector<HloInstruction*> read_modify_write_reads =
        CollectReadModifyWriteReads(move_info, read_modify_write_enabled);
    for (auto* pipelined : pipelined_instrs) {
      if (absl::c_linear_search(read_modify_write_reads, pipelined)) {
        continue;
      }
      is_output_instruction[pipelined].push_back(new_init_operands.size());
      new_parameter_shapes.push_back(pipelined->shape());
      new_root_operands.push_back(pipelined);
      new_init_operands.push_back(while_body_to_peeled[pipelined]);
    }
  }
  // Clone new loop computations (cond and body) and create the new loop
  // instruction and connect it to the users/operands of the old loop.
  Shape loop_state_shape = ShapeUtil::MakeTupleShape(new_parameter_shapes);
  absl::flat_hash_map<const HloInstruction*, std::unique_ptr<HloInstruction>>
      replacements;
  InstructionMap pipelined_values_map_inloop;
  InstructionMap pipelined_values_map_outloop;
  replacements[loop_parameter] = HloInstruction::CreateParameter(
      0, ShapeUtil::MakeTupleShape(new_parameter_shapes), "loop_peel_param");
  replacements[while_loop->while_condition()->parameter_instructions()[0]] =
      HloInstruction::CreateParameter(
          0, ShapeUtil::MakeTupleShape(new_parameter_shapes),
          "loop_peel_cond_param");
  replacements[while_body->root_instruction()] =
      HloInstruction::CreateTuple(new_root_operands);
  HloComputation* new_while_condition =
      loop_computation->parent()->AddEmbeddedComputation(
          while_loop->while_condition()->CloneWithReplacements(&replacements));
  HloComputation* new_while_body =
      loop_computation->parent()->AddEmbeddedComputation(
          while_body->CloneWithReplacements(&replacements));
  HloInstruction* new_init = loop_computation->AddInstruction(
      HloInstruction::CreateTuple(new_init_operands));
  while_body_to_peeled[while_body->root_instruction()] = new_init;
  ABSL_RETURN_IF_ERROR(UpdateControlDependencies(while_body->root_instruction(),
                                            new_init, while_body_to_peeled));
  HloInstruction* new_while_loop =
      loop_computation->AddInstruction(HloInstruction::CreateWhile(
          loop_state_shape, new_while_condition, new_while_body, new_init));
  new_while_loop->set_frontend_attributes(while_loop->frontend_attributes());
  ABSL_RETURN_IF_ERROR(while_loop->ReplaceAllUsesWithDifferentShape(new_while_loop));
  ABSL_RETURN_IF_ERROR(
      loop_computation->RemoveInstructionAndUnusedOperands(while_loop));
  ABSL_RETURN_IF_ERROR(new_while_loop->GetModule()->RemoveUnusedComputations());
  // Run WhileLoopAnalysis again on the new loop to collect the position of the
  // all-reduces in the new cloned loop as they aren't the same of the old.
  // Loop analysis should result exactly the same, because the loop is the same
  // except some new scalar unused parameters added at the end.
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloDataflowAnalysis> new_dataflow_analysis,
                   HloDataflowAnalysis::Run(*(new_while_loop->GetModule()),
                                            /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/false));
  WhileLoopAnalysis new_loop_analysis(
      new_while_loop, loop_analysis.GetMaxPipeliningPerLoop(),
      pipeline_use_tree, process_different_sized_ops,
      new_dataflow_analysis.get(),
      loop_analysis.GetLoopStart()->add(*loop_analysis.GetLoopIncrement()),
      /*delay_sinking_large_collectives=*/false,
      /*collective_size_threshold=*/INT64_MAX,
      loop_analysis.PipelineReadModifyWriteDynamicUpdateSlices());
  new_loop_analysis.ComputeLoopStatistics();
  new_loop_analysis.CollectCollectivesToMove(
      level_to_operate_on,
      collective_pipeliner_utils::PipeliningDirection::kForward, should_process,
      acceptable_formatting);
  CHECK_EQ(new_loop_analysis.GetMoveInfos().size(),
           loop_analysis.GetMoveInfos().size());
  for (int64_t i = new_loop_tuple_operand_count;
       i < new_parameter_shapes.size(); ++i) {
    HloInstruction* pipelined_value_load_inloop =
        new_while_body->AddInstruction(HloInstruction::CreateGetTupleElement(
            new_while_body->parameter_instruction(0), i));
    HloInstruction* pipelined_value_load_outloop =
        loop_computation->AddInstruction(
            HloInstruction::CreateGetTupleElement(new_while_loop, i));
    pipelined_values_map_inloop[new_while_body->root_instruction()->operand(
        i)] = pipelined_value_load_inloop;
    pipelined_values_map_outloop[new_while_body->root_instruction()->operand(
        i)] = pipelined_value_load_outloop;
  }
  auto insert_slice = [](HloInstruction* to_insert, int64_t index_position,
                         int64_t num_indices, HloInstruction* dus_index,
                         HloInstruction* base) {
    HloComputation* computation = to_insert->parent();
    HloInstruction* zero =
        computation->AddInstruction(HloInstruction::CreateConstant(
            LiteralUtil::Zero(dus_index->shape().element_type())));
    std::vector<HloInstruction*> indices(num_indices, zero);
    indices[index_position] = dus_index;
    return computation->AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
        base->shape(), base, to_insert, indices));
  };
  auto process_slice =
      [&next_channel_id, &update_collective_channel_id, &post_processing_fn,
       insert_non_alias_custom_call, level_to_operate_on](
          HloInstruction* stacked_data,
          const InstructionMap& pipelined_values_map,
          const WhileMoveInfo& move_info, InstructionMap* formatting_cloned_map,
          bool update_annotations) -> absl::StatusOr<HloInstruction*> {
    HloInstruction* processed = stacked_data->parent()->AddInstruction(
        move_info.collectives_to_move.front()->CloneWithNewOperands(
            move_info.collectives_to_move.front()->shape(), {stacked_data}));
    UpdateInstructionChannelId(processed, next_channel_id,
                               update_collective_channel_id);
    if (update_annotations) {
      RemoveSchedulingAnnotation(processed);
    }
    if (insert_non_alias_custom_call) {
      HloInstruction* level =
          stacked_data->parent()->AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0(level_to_operate_on + 1)));
      processed = stacked_data->parent()->AddInstruction(
          HloInstruction::CreateCustomCall(
              processed->shape(), {processed, level},
              CollectivePipeliner::kInsertedByPreviousStep));
    }

    if (post_processing_fn) {
      ABSL_RETURN_IF_ERROR(
          post_processing_fn(processed, /*new_while_instr=*/nullptr));
    }
    InstructionMap new_cloned_map;
    if (formatting_cloned_map == nullptr) {
      formatting_cloned_map = &new_cloned_map;
    }
    *formatting_cloned_map = pipelined_values_map;
    (*formatting_cloned_map)[move_info.collectives_to_move.front()] = processed;
    for (auto* formatting_op : move_info.formatting_ops) {
      auto new_operands =
          MapNewOperands(formatting_op->operands(), *formatting_cloned_map);
      processed = stacked_data->parent()->AddInstruction(
          formatting_op->CloneWithNewOperands(formatting_op->shape(),
                                              new_operands));
      if (update_annotations) {
        RemoveSchedulingAnnotation(processed);
      }
      (*formatting_cloned_map)[formatting_op] = processed;
      if (post_processing_fn) {
        ABSL_RETURN_IF_ERROR(
            post_processing_fn(processed, /*new_while_instr=*/nullptr));
      }
    }
    return processed;
  };
  auto extract_and_process_slice =
      [&process_slice, read_modify_write_enabled](
          HloInstruction* stacked_data, HloInstruction* data_to_slice,
          const WhileMoveInfo& move_info,
          const InstructionMap& pipelined_values_map, HloInstruction* dus_index,
          bool update_annotations) -> absl::StatusOr<HloInstruction*> {
    HloComputation* computation = stacked_data->parent();
    const Shape& slice_target_shape =
        move_info.collectives_to_move.front()->operand(0)->shape();
    HloInstruction* sliced_data = data_to_slice;
    HloDynamicUpdateSliceInstruction* dyn_update =
        move_info.dynamic_update_slices.front();
    PrimitiveType element_type =
        dyn_update
            ->operand(dyn_update->first_index_operand_number() +
                      move_info.sliced_idx)
            ->shape()
            .element_type();
    HloInstruction* zero = computation->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::Zero(element_type)));
    std::vector<HloInstruction*> indices(
        dyn_update->operand_count() - dyn_update->first_index_operand_number(),
        zero);
    indices[move_info.sliced_idx] = dus_index;
    if (slice_target_shape != data_to_slice->shape()) {
      // Slice matrix.
      absl::InlinedVector<int64_t, 4> dynamic_slice_sizes;
      dynamic_slice_sizes.reserve(slice_target_shape.dimensions().size());
      for (int i = 0; i < slice_target_shape.dimensions().size(); ++i) {
        dynamic_slice_sizes.push_back(slice_target_shape.dimensions(i));
      }
      sliced_data =
          computation->AddInstruction(HloInstruction::CreateDynamicSlice(
              slice_target_shape, data_to_slice, indices, dynamic_slice_sizes));
    }
    // Re-read the slabs that the formatting ops read from the buffer being
    // updated (read-modify-write) at the deferred index, right before the
    // deferred update writes them, instead of carrying the values read in the
    // previous iteration in the loop state.
    InstructionMap values_map = pipelined_values_map;
    for (HloInstruction* read :
         CollectReadModifyWriteReads(move_info, read_modify_write_enabled)) {
      // Clone the read so it keeps its metadata, sharding, frontend attributes
      // and original value.
      std::vector<HloInstruction*> read_operands = {stacked_data};
      read_operands.insert(read_operands.end(), indices.begin(), indices.end());
      HloInstruction* deferred_read = computation->AddInstruction(
          read->CloneWithNewOperands(read->shape(), read_operands));
      if (update_annotations) {
        RemoveSchedulingAnnotation(deferred_read);
      }
      values_map[read] = deferred_read;
    }
    ABSL_ASSIGN_OR_RETURN(
        sliced_data,
        process_slice(sliced_data, values_map, move_info,
                      /*formatting_cloned_map=*/nullptr, update_annotations));
    return computation->AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
        dyn_update->shape(), stacked_data, sliced_data, indices));
  };
  for (int i = 0; i < new_loop_analysis.GetMoveInfos().size(); ++i) {
    auto& move_info = new_loop_analysis.GetMoveInfos()[i];
    HloInstruction* parameter_instr =
        new_while_body->parameter_instructions()[0];
    std::vector<HloInstruction*> loop_output_to_replace;
    for (auto* user : new_while_loop->users()) {
      if (user->tuple_index() != move_info.output_indices[0]) {
        continue;
      }
      loop_output_to_replace.push_back(user);
    }
    auto replace_instructions_with =
        [](absl::Span<HloInstruction*> to_replace_instrs,
           HloInstruction* new_instr) -> absl::Status {
      for (auto* to_replace : to_replace_instrs) {
        HloComputation* computation = to_replace->parent();
        ABSL_RETURN_IF_ERROR(to_replace->ReplaceAllUsesWith(new_instr));
        ABSL_RETURN_IF_ERROR(
            computation->RemoveInstructionAndUnusedOperands(to_replace));
      }
      return absl::OkStatus();
    };
    if (move_info.dynamic_update_slices.empty()) {
      auto it = moves_requiring_special_output_to_idx.find(i);
      CHECK(it != moves_requiring_special_output_to_idx.end());
      CHECK_EQ(move_info.collectives_to_move.front()->operand(0)->shape(),
               parameter_instr->shape().tuple_shapes(it->second));
      HloInstruction* input_data_to_sink =
          new_while_body->AddInstruction(HloInstruction::CreateGetTupleElement(
              move_info.collectives_to_move.front()->operand(0)->shape(),
              parameter_instr, it->second));
      HloInstruction* output_data_to_sink = loop_computation->AddInstruction(
          HloInstruction::CreateGetTupleElement(
              move_info.collectives_to_move.front()->operand(0)->shape(),
              new_while_loop, it->second));
      // This is the case where the instruction is a sink.
      InstructionMap updated_pipelined_values_map;
      ABSL_ASSIGN_OR_RETURN(
          auto* in_sink_instr,
          process_slice(input_data_to_sink, pipelined_values_map_inloop,
                        move_info,
                        /*formatting_cloned_map=*/&updated_pipelined_values_map,
                        /*update_annotations=*/false));
      auto* token_input = move_info.sink_instruction->operands().back();
      CHECK(token_input->shape().IsToken());
      updated_pipelined_values_map[token_input] = token_input;
      auto new_input_sink_operands = MapNewOperands(
          move_info.sink_instruction->operands(), updated_pipelined_values_map);
      in_sink_instr = in_sink_instr->parent()->AddInstruction(
          move_info.sink_instruction->CloneWithNewOperands(
              move_info.sink_instruction->shape(), new_input_sink_operands));
      updated_pipelined_values_map.clear();
      ABSL_ASSIGN_OR_RETURN(
          auto* out_sink_instr,
          process_slice(output_data_to_sink, pipelined_values_map_outloop,
                        move_info,
                        /*formatting_cloned_map=*/&updated_pipelined_values_map,
                        /*update_annotations=*/true));
      HloInstruction* token_output = loop_computation->AddInstruction(
          HloInstruction::CreateGetTupleElement(
              move_info.sink_instruction->shape(), new_while_loop,
              move_info.output_indices[0]));
      updated_pipelined_values_map[token_input] = token_output;
      auto new_output_sink_operands = MapNewOperands(
          move_info.sink_instruction->operands(), updated_pipelined_values_map);
      out_sink_instr = out_sink_instr->parent()->AddInstruction(
          move_info.sink_instruction->CloneWithNewOperands(
              move_info.sink_instruction->shape(), new_output_sink_operands));
      RemoveSchedulingAnnotation(out_sink_instr);
      ABSL_RETURN_IF_ERROR(
          move_info.sink_instruction->ReplaceAllUsesWith(in_sink_instr));
      ABSL_RETURN_IF_ERROR(new_while_body->RemoveInstructionAndUnusedOperands(
          move_info.sink_instruction));
      ABSL_RETURN_IF_ERROR(replace_instructions_with(
          absl::MakeSpan(loop_output_to_replace), out_sink_instr));
      continue;
    }
    HloDynamicUpdateSliceInstruction* dyn_update =
        move_info.dynamic_update_slices.front();
    const HloInstruction* dus_index_curr_iteration = dyn_update->operand(
        dyn_update->first_index_operand_number() + move_info.sliced_idx);
    const int64_t offset_for_index =
        new_loop_analysis.GetDUSIndex(dus_index_curr_iteration) +
        initial_inputs;
    Shape index_shape = dus_index_curr_iteration->shape();
    HloInstruction* input_dus_idx =
        new_while_body->AddInstruction(HloInstruction::CreateGetTupleElement(
            index_shape, parameter_instr, offset_for_index));
    if (insert_non_alias_custom_call) {
      HloInstruction* level =
          new_while_body->AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0(level_to_operate_on + 1)));
      input_dus_idx =
          new_while_body->AddInstruction(HloInstruction::CreateCustomCall(
              index_shape, {input_dus_idx, level},
              CollectivePipeliner::kInsertedByPreviousStep));
    }
    HloInstruction* output_dus_idx =
        loop_computation->AddInstruction(HloInstruction::CreateGetTupleElement(
            index_shape, new_while_loop, offset_for_index));
    HloInstruction* input_stacked_data = dyn_update->mutable_operand(0);
    HloInstruction* output_stacked_data =
        loop_computation->AddInstruction(HloInstruction::CreateGetTupleElement(
            dyn_update->shape(), new_while_loop, move_info.output_indices[0]));
    HloInstruction* input_data_to_slice = input_stacked_data;
    HloInstruction* output_data_to_slice = output_stacked_data;
    auto it = moves_requiring_special_output_to_idx.find(i);
    if (it != moves_requiring_special_output_to_idx.end()) {
      input_data_to_slice =
          new_while_body->AddInstruction(HloInstruction::CreateGetTupleElement(
              move_info.collectives_to_move.front()->operand(0)->shape(),
              parameter_instr, it->second));
      output_data_to_slice = loop_computation->AddInstruction(
          HloInstruction::CreateGetTupleElement(
              move_info.collectives_to_move.front()->operand(0)->shape(),
              new_while_loop, it->second));
    }
    ABSL_ASSIGN_OR_RETURN(
        input_stacked_data,
        extract_and_process_slice(input_stacked_data, input_data_to_slice,
                                  move_info, pipelined_values_map_inloop,
                                  input_dus_idx, /*update_annotations=*/false));
    ABSL_ASSIGN_OR_RETURN(
        output_stacked_data,
        extract_and_process_slice(output_stacked_data, output_data_to_slice,
                                  move_info, pipelined_values_map_outloop,
                                  output_dus_idx, /*update_annotations=*/true));
    auto* new_peeled_dus = input_stacked_data;
    if (it == moves_requiring_special_output_to_idx.end()) {
      new_peeled_dus = insert_slice(
          move_info.collectives_to_move.front()->mutable_operand(0),
          move_info.sliced_idx,
          dyn_update->operand_count() -
              dyn_update->first_index_operand_number(),
          dyn_update->mutable_operand(dyn_update->first_index_operand_number() +
                                      move_info.sliced_idx),
          input_stacked_data);
    }
    ABSL_RETURN_IF_ERROR(dyn_update->ReplaceAllUsesWith(new_peeled_dus));
    ABSL_RETURN_IF_ERROR(
        new_while_body->RemoveInstructionAndUnusedOperands(dyn_update));
    ABSL_RETURN_IF_ERROR(replace_instructions_with(
        absl::MakeSpan(loop_output_to_replace), output_stacked_data));
  }
  ABSL_RETURN_IF_ERROR(loop_computation->parent()->RemoveUnusedComputations());
  return new_while_loop;
}

absl::Status TransformFormattingOp(
    HloInstruction* formatting_op, const WhileMoveInfo& to_move,
    HloComputation* loop_computation, InstructionMap& pipelined_map,
    const absl::flat_hash_set<HloInstruction*>& to_add_batch_set,
    int64_t& next_channel_id, bool update_collective_channel_id) {
  auto collect_operands = [&pipelined_map, &to_add_batch_set, loop_computation,
                           &to_move](HloInstruction* instr) {
    std::vector<HloInstruction*> operands;
    for (auto* operand : instr->mutable_operands()) {
      if (operand->opcode() == HloOpcode::kConstant) {
        if (instr->opcode() == HloOpcode::kPad &&
            instr->operand_index(operand) == 1) {
          // No need to broadcast the padding value.
          operands.push_back(loop_computation->AddInstruction(
              operand->CloneWithNewOperands(operand->shape(), {})));
          continue;
        }

        // Broadcast constant into full shape.
        HloInstruction* cloned_constant = loop_computation->AddInstruction(
            operand->CloneWithNewOperands(operand->shape(), {}));
        if (!to_add_batch_set.contains(instr)) {
          operands.push_back(cloned_constant);
          continue;
        }
        Shape full_shape =
            ComputeFullOutputShape(to_move, cloned_constant->shape());
        absl::InlinedVector<int64_t, 4> operand_dims;
        operand_dims.resize(cloned_constant->shape().dimensions().size());
        absl::c_iota(operand_dims, 1);
        HloInstruction* broadcasted =
            loop_computation->AddInstruction(HloInstruction::CreateBroadcast(
                full_shape, cloned_constant, operand_dims));
        operands.push_back(broadcasted);
        continue;
      }
      auto it = pipelined_map.find(operand);
      CHECK(it != pipelined_map.end());
      operands.push_back(it->second);
    }
    return operands;
  };
  const int64_t new_dim_limit =
      to_move.dynamic_update_slices[0]->shape().dimensions(0);
  if (pipelined_map.contains(formatting_op)) {
    return absl::OkStatus();
  }
  if (!to_add_batch_set.contains(formatting_op) &&
      formatting_op->opcode() != HloOpcode::kBroadcast) {
    HloInstruction* cloned_not_to_batch =
        loop_computation->AddInstruction(formatting_op->CloneWithNewOperands(
            formatting_op->shape(), collect_operands(formatting_op)));
    UpdateInstructionChannelId(cloned_not_to_batch, next_channel_id,
                               update_collective_channel_id);
    pipelined_map[formatting_op] = cloned_not_to_batch;
    return absl::OkStatus();
  }
  if (formatting_op->IsElementwise() ||
      formatting_op->opcode() == HloOpcode::kReshape ||
      formatting_op->opcode() == HloOpcode::kAllReduce ||
      formatting_op->opcode() == HloOpcode::kConvert ||
      formatting_op->opcode() == HloOpcode::kCollectivePermute) {
    HloInstruction* cloned_elementwise =
        loop_computation->AddInstruction(formatting_op->CloneWithNewOperands(
            ComputeFullOutputShape(to_move, formatting_op->shape()),
            collect_operands(formatting_op)));
    pipelined_map[formatting_op] = cloned_elementwise;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kCustomCall &&
      formatting_op->custom_call_target() == "LayoutConstraint") {
    auto operands = collect_operands(formatting_op);
    auto* custom_call = Cast<HloCustomCallInstruction>(formatting_op);
    Shape expanded_shape =
        ComputeFullOutputShape(to_move, formatting_op->shape());

    std::vector<Shape> operand_shapes_with_layout;
    for (const Shape& old_shape : custom_call->operand_shapes_with_layout()) {
      Shape new_shape_with_layout = ComputeFullOutputShape(to_move, old_shape);
      std::vector<int64_t> new_minor_to_major;
      new_minor_to_major.reserve(old_shape.layout().minor_to_major().size() +
                                 1);
      for (int64_t dim : old_shape.layout().minor_to_major()) {
        new_minor_to_major.push_back(dim + 1);
      }
      new_minor_to_major.push_back(0);
      *new_shape_with_layout.mutable_layout() =
          LayoutUtil::MakeLayout(new_minor_to_major);
      operand_shapes_with_layout.push_back(new_shape_with_layout);
    }

    HloInstruction* expanded_custom_call =
        loop_computation->AddInstruction(HloInstruction::CreateCustomCall(
            expanded_shape, operands, custom_call->custom_call_target(),
            operand_shapes_with_layout, custom_call->opaque(),
            custom_call->api_version()));
    pipelined_map[formatting_op] = expanded_custom_call;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kAllGather) {
    auto* all_gather_instruction = Cast<HloAllGatherInstruction>(formatting_op);
    auto operands = collect_operands(formatting_op);
    HloInstruction* expanded_all_gather =
        loop_computation->AddInstruction(HloInstruction::CreateAllGather(
            ComputeFullOutputShape(to_move, formatting_op->shape()), operands,
            all_gather_instruction->all_gather_dimension() + 1,
            all_gather_instruction->replica_groups(),
            all_gather_instruction->constrain_layout(),
            all_gather_instruction->channel_id(),
            all_gather_instruction->use_global_device_ids()));
    CopyCollectiveGroupKey(*formatting_op, *expanded_all_gather);
    pipelined_map[formatting_op] = expanded_all_gather;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kReduce) {
    auto operands = collect_operands(formatting_op);
    std::vector<int64_t> dimensions(formatting_op->dimensions().begin(),
                                    formatting_op->dimensions().end());
    for (auto& dim : dimensions) {
      ++dim;
    }
    // Look through broadcast for reduce init value.
    if (operands[1]->opcode() == HloOpcode::kBroadcast) {
      CHECK(operands[1]->operand(0)->opcode() == HloOpcode::kConstant);
      operands[1] = operands[1]->mutable_operand(0);
    }
    HloInstruction* expanded_reduce =
        loop_computation->AddInstruction(HloInstruction::CreateReduce(
            ComputeFullOutputShape(to_move, formatting_op->shape()),
            operands[0], operands[1], dimensions, formatting_op->to_apply()));
    pipelined_map[formatting_op] = expanded_reduce;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kBroadcast) {
    auto operands = collect_operands(formatting_op);
    std::vector<int64_t> dimensions(1, 0);
    for (const int64_t dim : formatting_op->dimensions()) {
      dimensions.push_back(dim + 1);
    }
    // Constant scalars don't get expanded ahead of time and are kept
    // scalar.
    if (operands[0]->shape().dimensions().empty()) {
      dimensions.clear();
    }
    HloInstruction* expanded_broadcast =
        loop_computation->AddInstruction(HloInstruction::CreateBroadcast(
            ComputeFullOutputShape(to_move, formatting_op->shape()),
            operands[0], dimensions));
    pipelined_map[formatting_op] = expanded_broadcast;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kSlice) {
    std::vector<int64_t> slice_start = formatting_op->slice_starts();
    std::vector<int64_t> slice_limits = formatting_op->slice_limits();
    std::vector<int64_t> slice_strides = formatting_op->slice_strides();
    slice_start.insert(slice_start.begin(), 0);
    slice_limits.insert(slice_limits.begin(), new_dim_limit);
    slice_strides.insert(slice_strides.begin(), 1);
    HloInstruction* expanded_slice =
        loop_computation->AddInstruction(HloInstruction::CreateSlice(
            ComputeFullOutputShape(to_move, formatting_op->shape()),
            collect_operands(formatting_op)[0], slice_start, slice_limits,
            slice_strides));
    pipelined_map[formatting_op] = expanded_slice;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kDynamicSlice) {
    std::vector<int64_t> dynamic_slice_sizes =
        formatting_op->dynamic_slice_sizes();
    dynamic_slice_sizes.insert(dynamic_slice_sizes.begin(), new_dim_limit);
    HloDynamicSliceInstruction* dynslice =
        Cast<HloDynamicSliceInstruction>(formatting_op);
    HloInstruction* zero = loop_computation->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::Zero(
            formatting_op->operand(dynslice->first_index_operand_number())
                ->shape()
                .element_type())));
    std::vector<HloInstruction*> indices(1, zero);
    auto collected_operands = collect_operands(formatting_op);
    indices.insert(indices.end(), std::next(collected_operands.begin()),
                   collected_operands.end());
    HloInstruction* expanded_dynslice =
        loop_computation->AddInstruction(HloInstruction::CreateDynamicSlice(
            ComputeFullOutputShape(to_move, formatting_op->shape()),
            collected_operands[0], indices, dynamic_slice_sizes));
    pipelined_map[formatting_op] = expanded_dynslice;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kPad) {
    HloPadInstruction* pad_instruction = Cast<HloPadInstruction>(formatting_op);
    PaddingConfig p_config = pad_instruction->padding_config();
    PaddingConfig new_p_config;
    new_p_config.add_dimensions();
    for (auto& dim : p_config.dimensions()) {
      auto* new_dim = new_p_config.add_dimensions();
      *new_dim = dim;
    }
    auto new_operands = collect_operands(formatting_op);
    HloInstruction* expanded_pad =
        loop_computation->AddInstruction(HloInstruction::CreatePad(
            ComputeFullOutputShape(to_move, formatting_op->shape()),
            new_operands[0], new_operands[1], new_p_config));
    pipelined_map[formatting_op] = expanded_pad;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kTranspose) {
    HloTransposeInstruction* transpose_instruction =
        Cast<HloTransposeInstruction>(formatting_op);
    std::vector<int64_t> new_dims(transpose_instruction->dimensions().begin(),
                                  transpose_instruction->dimensions().end());
    new_dims.insert(new_dims.begin(), 0);
    for (int64_t i = 1; i < new_dims.size(); ++i) {
      ++new_dims[i];
    }
    HloInstruction* expanded_transpose =
        loop_computation->AddInstruction(HloInstruction::CreateTranspose(
            ComputeFullOutputShape(to_move, formatting_op->shape()),
            collect_operands(formatting_op)[0], new_dims));
    pipelined_map[formatting_op] = expanded_transpose;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kConcatenate) {
    HloConcatenateInstruction* concat =
        Cast<HloConcatenateInstruction>(formatting_op);
    HloInstruction* expanded_concat =
        loop_computation->AddInstruction(HloInstruction::CreateConcatenate(
            ComputeFullOutputShape(to_move, formatting_op->shape()),
            collect_operands(formatting_op),
            concat->concatenate_dimension() + 1));
    pipelined_map[formatting_op] = expanded_concat;
    return absl::OkStatus();
  }
  if (formatting_op->opcode() == HloOpcode::kDynamicUpdateSlice) {
    VLOG(1) << "Transforming DUS: " << formatting_op->ToString()
            << " to scatter.";
    // Convert an intermediate DUS formatting op to a scatter when adding
    // the batch dimension. The DUS inserts a value into a small buffer at
    // a position determined by a single non-constant index. After batching,
    // each batch element independently performs its own insertion, which is
    // naturally expressed as a scatter with explicit batch indexing.
    auto* dus = Cast<HloDynamicUpdateSliceInstruction>(formatting_op);
    auto sliced_dim = GetSlicedDimension(dus);
    CHECK(sliced_dim.has_value() && *sliced_dim != to_move.sliced_idx)
        << "DUS formatting op should have been validated in "
           "is_acceptable_user";
    auto operands = collect_operands(formatting_op);
    CHECK_GE(operands.size(), 2);
    HloInstruction* expanded_base = operands[0];
    HloInstruction* expanded_update = operands[1];
    // Reshape the update to remove the DUS insert dimension. In scatter,
    // inserted_window_dims means those operand dims are NOT present in
    // the update tensor. The DUS update has size 1 in the insert dimension,
    // so we squeeze it out.
    std::vector<int64_t> squeezed_dims;
    for (int64_t i = 0; i < expanded_update->shape().dimensions().size(); ++i) {
      if (i != *sliced_dim + 1) {
        squeezed_dims.push_back(expanded_update->shape().dimensions(i));
      }
    }
    Shape squeezed_update_shape = ShapeUtil::MakeShape(
        expanded_update->shape().element_type(), squeezed_dims);
    expanded_update = loop_computation->AddInstruction(
        HloInstruction::CreateReshape(squeezed_update_shape, expanded_update));
    // The non-constant index (insertion position).
    // In collect_operands, operands[0] is base, operands[1] is update,
    // and operands[2+] are index operands.
    int64_t non_const_index_operand =
        *sliced_dim + dus->first_index_operand_number();
    HloInstruction* insert_index = operands[non_const_index_operand];
    // insert_index shape is [N] (batched scalar).
    int64_t num_iterations = insert_index->shape().dimensions(0);
    // Create an iota for batch indexing: [0, 1, 2, ..., N-1]
    HloInstruction* batch_iota =
        loop_computation->AddInstruction(HloInstruction::CreateIota(
            ShapeUtil::MakeShape(insert_index->shape().element_type(),
                                 {num_iterations}),
            0));
    // Reshape both to [N, 1] and concatenate to [N, 2]:
    //   column 0 = batch index (iota)
    //   column 1 = insertion position
    Shape col_shape = ShapeUtil::MakeShape(insert_index->shape().element_type(),
                                           {num_iterations, 1});
    HloInstruction* batch_col = loop_computation->AddInstruction(
        HloInstruction::CreateReshape(col_shape, batch_iota));
    HloInstruction* insert_col = loop_computation->AddInstruction(
        HloInstruction::CreateReshape(col_shape, insert_index));
    Shape indices_shape = ShapeUtil::MakeShape(
        insert_index->shape().element_type(), {num_iterations, 2});
    HloInstruction* scatter_indices =
        loop_computation->AddInstruction(HloInstruction::CreateConcatenate(
            indices_shape, {batch_col, insert_col}, 1));
    // Build the scatter dimension numbers.
    // After batching, the operand shape is [N, d0, d1, ...].
    // The DUS inserts along original dim *sliced_dim, which is now
    // dim (*sliced_dim + 1) in the batched operand. Dim 0 is the batch dim.
    ScatterDimensionNumbers scatter_dims;
    // update_window_dims: all dims of the squeezed update except dim 0
    // (which is the scatter dim, iterating over the N scatter index rows).
    // The insert dimension has already been removed from the update by
    // the reshape above.
    for (int64_t i = 1; i < expanded_update->shape().dimensions().size(); ++i) {
      scatter_dims.add_update_window_dims(i);
    }
    scatter_dims.add_inserted_window_dims(0);
    scatter_dims.add_inserted_window_dims(*sliced_dim + 1);
    scatter_dims.add_scatter_dims_to_operand_dims(0);
    scatter_dims.add_scatter_dims_to_operand_dims(*sliced_dim + 1);
    scatter_dims.set_index_vector_dim(1);
    // Create an "assign" computation: (a, b) -> b, since DUS overwrites.
    PrimitiveType element_type = expanded_base->shape().element_type();
    HloComputation::Builder assign_builder("dus_assign");
    assign_builder.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(element_type, {}), "lhs"));
    auto assign_rhs =
        assign_builder.AddInstruction(HloInstruction::CreateParameter(
            1, ShapeUtil::MakeShape(element_type, {}), "rhs"));
    HloComputation* assign_computation =
        loop_computation->parent()->AddEmbeddedComputation(
            assign_builder.Build(assign_rhs));
    HloInstruction* expanded_scatter =
        loop_computation->AddInstruction(HloInstruction::CreateScatter(
            expanded_base->shape(), expanded_base, scatter_indices,
            expanded_update, assign_computation, scatter_dims,
            /*indices_are_sorted=*/true,
            /*unique_indices=*/true));
    VLOG(1) << "Expanded scatter: " << expanded_scatter->ToString();
    pipelined_map[formatting_op] = expanded_scatter;
    return absl::OkStatus();
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unsupported instruction ", formatting_op->ToString()));
}

// Function that does the work of sinking all-reduces the output of which are
// concatenated after the loop. Rough transformation: while (i < LAYERS) {
//   p0 = param(0)
//   p1 = param(1)
//   x = computation(p0)
//   xg = all-reduce(x)
//   y = computation(p1)
//   yg = all-reduce(y)
// }
//
// to
//
// x_prev = computation(p0)
// y_prev = computation(p1)
// i = i + 1
// while (i < LAYERS, x_all, y_all) {
//   p0 = param(0)
//   p1 = param(1)
//   x = computation(p0)
//   y = computation(p1)
//   x_all = append(x)
//   y_all = append(y)
// }
// xg_all = all-reduce(x_all)
// yg_all = all-reduce(y_all)
absl::StatusOr<HloInstruction*> TransformLoopForwardSink(
    const WhileLoopAnalysis& loop_analysis, bool insert_non_alias_custom_call,
    int64_t level_to_operate_on, bool pipeline_use_tree,
    bool process_different_sized_ops, HloPredicate should_process,
    int64_t& next_channel_id, bool update_collective_channel_id) {
  // Defining some maps/sets to keep track of instructions duplicated.
  absl::flat_hash_map<HloInstruction*, int64_t> is_output_instruction;
  absl::flat_hash_map<const HloInstruction*, bool> invariant_cache;

  // Map get-tuple-elements() inside of the loop with elements passed to the
  // tuple that is the "init" of the loop.
  HloInstruction* while_loop = loop_analysis.while_loop_instruction();
  HloComputation* while_body = while_loop->while_body();
  CHECK_EQ(while_body->parameter_instructions().size(), 1)
      << "Expected only one parameter";
  HloInstruction* loop_parameter = while_body->parameter_instructions()[0];
  HloInstruction* loop_init = while_loop->mutable_operand(0);

  // Clean up the SunkByPreviousStep custom calls that were inserted before.
  for (HloInstruction* inst : while_body->root_instruction()->operands()) {
    if (inst->opcode() == HloOpcode::kDynamicUpdateSlice &&
        inst->operand(1)->IsCustomCall(
            CollectivePipeliner::kSunkByPreviousStep)) {
      HloInstruction* cc = inst->mutable_operand(1);
      ABSL_RETURN_IF_ERROR(inst->ReplaceOperandWith(1, cc->mutable_operand(0)));
      ABSL_RETURN_IF_ERROR(cc->parent()->RemoveInstruction(cc));
    }
  }
  CHECK_EQ(while_body->root_instruction()->opcode(), HloOpcode::kTuple);
  for (int i = 0; i < while_body->root_instruction()->operand_count(); ++i) {
    is_output_instruction[while_body->root_instruction()->mutable_operand(i)] =
        i;
  }

  // Collect the new parameter shapes with the additional state for the indices
  // and construct new operand vectors for the init of the new loop and its root
  // instruction.
  HloComputation* loop_computation = while_loop->parent();
  HloComputation* body_computation = while_loop->while_body();
  std::vector<HloInstruction*> new_init_operands;
  std::vector<Shape> new_parameter_shapes;
  std::vector<HloInstruction*> new_root_operands;
  absl::flat_hash_set<int64_t> indices_to_insert;
  const int64_t operands_indices_count = loop_init->operand_count();
  absl::flat_hash_map<const HloInstruction*, std::unique_ptr<HloInstruction>>
      replacements;
  new_parameter_shapes.resize(operands_indices_count);
  new_root_operands.resize(operands_indices_count);
  new_init_operands.resize(operands_indices_count);
  absl::flat_hash_set<int64_t> original_to_move_indices;
  // Initialize data structures with information about the outputs that need to
  // be sunk.
  VLOG(1) << "Initial size for " << body_computation->name() << ": "
          << operands_indices_count;
  absl::flat_hash_map<HloInstruction*, int64_t> collective_to_new_tuple_index;
  for (auto& to_move : loop_analysis.GetMoveInfos()) {
    for (HloInstruction* collective : to_move.collectives_to_move) {
      Shape shape =
          ComputeFullOutputShape(to_move, collective->operand(0)->shape());
      new_init_operands.push_back(
          CreateZero(loop_computation, shape, shape.element_type()));
      new_parameter_shapes.push_back(shape);
      collective_to_new_tuple_index[collective] = new_root_operands.size();
      indices_to_insert.insert(new_root_operands.size());
      new_root_operands.push_back(collective->mutable_operand(0));
      invariant_cache[collective] = false;
    }
    CHECK_EQ(to_move.dynamic_update_slices.size(),
             to_move.output_indices.size());
    for (int64_t i = 0; i < to_move.dynamic_update_slices.size(); ++i) {
      int64_t output_idx = to_move.output_indices[i];
      original_to_move_indices.insert(output_idx);
    }
  }
  // Initialize the data structures for output indices that aren't modified.
  for (int i = 0; i < loop_parameter->shape().tuple_shapes().size(); ++i) {
    if (original_to_move_indices.contains(i)) {
      new_parameter_shapes[i] = loop_parameter->shape().tuple_shapes(i);
      new_init_operands[i] = loop_init->mutable_operand(i);
      continue;
    }
    new_parameter_shapes[i] = loop_parameter->shape().tuple_shapes(i);
    new_init_operands[i] = loop_init->mutable_operand(i);
    new_root_operands[i] = while_body->root_instruction()->mutable_operand(i);
  }
  VLOG(1) << "Size of " << body_computation->name()
          << " after adding collectives: " << new_root_operands.size();
  // Collect instructions that are necessary for the execution of the sunk
  // instructions. If they are loop invariant they are stored as is, otherwise
  // the version for each iteration is accumulated in a buffer.
  absl::flat_hash_set<HloInstruction*> added_pipelined;
  for (auto& move_info : loop_analysis.GetMoveInfos()) {
    auto pipelined_instrs = CollectDependenciesToPipeline(
        absl::MakeSpan(move_info.collectives_to_move),
        absl::MakeSpan(move_info.formatting_ops));
    for (auto* pipelined : pipelined_instrs) {
      if (pipelined->opcode() == HloOpcode::kConstant) {
        continue;
      }
      if (added_pipelined.contains(pipelined)) {
        continue;
      }
      const bool is_loop_invariant =
          IsLoopInvariant(pipelined, invariant_cache);
      is_output_instruction[pipelined] = new_init_operands.size();
      if (is_loop_invariant) {
        new_parameter_shapes.push_back(pipelined->shape());
        new_init_operands.push_back(
            CreateZero(loop_computation, pipelined->shape(),
                       pipelined->shape().element_type()));
        new_root_operands.push_back(pipelined);
        added_pipelined.insert(pipelined);
        continue;
      }
      Shape expanded_shape =
          ComputeFullOutputShape(move_info, pipelined->shape());
      new_parameter_shapes.push_back(expanded_shape);
      new_init_operands.push_back(CreateZero(loop_computation, expanded_shape,
                                             expanded_shape.element_type()));
      Shape extra_trivial_dim_shape =
          ShapeUtil::PrependMajorDimension(1, pipelined->shape());
      HloInstruction* reshaped = body_computation->AddInstruction(
          HloInstruction::CreateReshape(extra_trivial_dim_shape, pipelined));
      Shape index_shape =
          move_info.dynamic_update_slices.front()->index_shapes()[0];
      std::vector<HloInstruction*> indices(
          expanded_shape.dimensions().size(),
          CreateZero(body_computation, index_shape,
                     index_shape.element_type()));
      indices[0] = move_info.dynamic_update_slices.front()->index_operands()[0];
      HloInstruction* input =
          body_computation->AddInstruction(HloInstruction::CreateCustomCall(
              expanded_shape,
              {body_computation->AddInstruction(HloInstruction::CreateConstant(
                  LiteralUtil::CreateR0((int32_t)new_root_operands.size())))},
              "PlaceHolder"));
      reshaped = body_computation->AddInstruction(
          HloInstruction::CreateDynamicUpdateSlice(expanded_shape, input,
                                                   reshaped, indices));
      new_root_operands.push_back(reshaped);
      added_pipelined.insert(pipelined);
    }
  }
  VLOG(1) << "Size of " << body_computation->name()
          << " after adding dependencies: " << new_root_operands.size();
  std::unique_ptr<HloInstruction> new_parameter =
      HloInstruction::CreateParameter(
          0, ShapeUtil::MakeTupleShape(new_parameter_shapes),
          absl::StrCat("sink_", loop_parameter->name()));
  // Insert inputs to the collective we are sinking in slices for the loop.
  for (auto& to_move : loop_analysis.GetMoveInfos()) {
    for (HloInstruction* collective : to_move.collectives_to_move) {
      int64_t new_tuple_index = collective_to_new_tuple_index[collective];
      HloInstruction* collective_operand = collective->mutable_operand(0);
      HloInstruction* to_insert =
          body_computation->AddInstruction(HloInstruction::CreateReshape(
              ShapeUtil::PrependMajorDimension(1, collective_operand->shape()),
              collective_operand));
      Shape expanded_shape =
          ComputeFullOutputShape(to_move, collective_operand->shape());
      HloInstruction* input =
          body_computation->AddInstruction(HloInstruction::CreateCustomCall(
              expanded_shape,
              {body_computation->AddInstruction(HloInstruction::CreateConstant(
                  LiteralUtil::CreateR0((int32_t)new_tuple_index)))},
              "PlaceHolder"));
      // All dyn update slices in this move_info have the same indices so it is
      // safe to use the first one to create the indices.
      HloDynamicUpdateSliceInstruction* dyn_update =
          to_move.dynamic_update_slices[0];
      std::vector<HloInstruction*> indices(
          expanded_shape.dimensions().size(),
          CreateZero(body_computation, dyn_update->index_shapes()[0],
                     dyn_update->index_shapes()[0].element_type()));
      indices[0] = dyn_update->index_operands()[0];
      to_insert = body_computation->AddInstruction(
          HloInstruction::CreateDynamicUpdateSlice(expanded_shape, input,
                                                   to_insert, indices));
      new_root_operands[new_tuple_index] = to_insert;
    }
  }
  // Mark for removal (by setting replacement entry to nullptr) the users of the
  // old parameters we are replacing for the loops. All the computation tree
  // for those should be not used in the new loop.
  for (auto* p_user : body_computation->parameter_instructions()[0]->users()) {
    CHECK_EQ(p_user->opcode(), HloOpcode::kGetTupleElement);
    const int64_t tuple_idx = p_user->tuple_index();
    if (!original_to_move_indices.contains(tuple_idx)) {
      continue;
    }
    replacements[p_user] =
        HloInstruction::CreateGetTupleElement(new_parameter.get(), tuple_idx);
    std::vector<HloInstruction*> stack(p_user->users().begin(),
                                       p_user->users().end());
    new_root_operands[tuple_idx] = replacements[p_user].get();
    while (!stack.empty()) {
      auto* u = stack.back();
      stack.pop_back();
      replacements[u] = nullptr;
      for (auto* user : u->users()) {
        if (user == body_computation->root_instruction()) {
          continue;
        }
        stack.push_back(user);
      }
    }
  }
  std::unique_ptr<HloInstruction> new_root_instr =
      HloInstruction::CreateTuple(new_root_operands);
  replacements[body_computation->parameter_instruction(0)] =
      std::move(new_parameter);
  replacements[body_computation->root_instruction()] =
      std::move(new_root_instr);
  replacements[while_loop->while_condition()->parameter_instruction(0)] =
      HloInstruction::CreateParameter(
          0, ShapeUtil::MakeTupleShape(new_parameter_shapes),
          absl::StrCat(
              "sink_",
              while_loop->while_condition()->parameter_instruction(0)->name()));
  // Clone and create new loop.
  HloInstruction* new_init = loop_computation->AddInstruction(
      HloInstruction::CreateTuple(new_init_operands));
  HloComputation* cloned_body =
      body_computation->parent()->AddEmbeddedComputation(
          body_computation->CloneWithReplacements(&replacements));
  HloComputation* cloned_cond =
      body_computation->parent()->AddEmbeddedComputation(
          while_loop->while_condition()->CloneWithReplacements(&replacements));
  for (int64_t i = 0; i < cloned_body->root_instruction()->operand_count();
       ++i) {
    HloInstruction* output =
        cloned_body->root_instruction()->mutable_operand(i);
    if (output->opcode() != HloOpcode::kDynamicUpdateSlice) {
      continue;
    }
    if (!output->operand(0)->IsCustomCall("PlaceHolder")) {
      continue;
    }
    auto idx = Cast<HloConstantInstruction>(output->operand(0)->operand(0))
                   ->literal()
                   .GetFirstInteger();
    auto* new_param =
        cloned_body->AddInstruction(HloInstruction::CreateGetTupleElement(
            output->shape(), cloned_body->parameter_instruction(0), *idx));
    HloInstruction* old_operand_param = output->mutable_operand(0);
    ABSL_RETURN_IF_ERROR(output->ReplaceOperandWith(0, new_param));
    ABSL_RETURN_IF_ERROR(
        old_operand_param->parent()->RemoveInstruction(old_operand_param));
    if (insert_non_alias_custom_call && indices_to_insert.contains(i)) {
      auto* old_operand = output->mutable_operand(1);
      auto* custom_call =
          cloned_body->AddInstruction(HloInstruction::CreateCustomCall(
              old_operand->shape(), {old_operand},
              /*custom_call_target=*/CollectivePipeliner::kSunkByPreviousStep));
      ABSL_RETURN_IF_ERROR(output->ReplaceOperandWith(1, custom_call));
    }
  }
  HloInstruction* new_while =
      loop_computation->AddInstruction(HloInstruction::CreateWhile(
          new_init->shape(), cloned_cond, cloned_body, new_init));
  new_while->set_frontend_attributes(while_loop->frontend_attributes());
  // Create the new tuple with the original while tuple size.
  std::vector<HloInstruction*> new_output_tuple;
  new_output_tuple.resize(operands_indices_count, nullptr);
  InstructionMap pipelined_map;
  // Reproduce computation to the output after the loop on the full shape.
  for (auto& to_move : loop_analysis.GetMoveInfos()) {
    for (int64_t i = 0; i < to_move.collectives_to_move.size(); ++i) {
      HloInstruction* collective = to_move.collectives_to_move[i];
      int64_t gte_index = collective_to_new_tuple_index[collective];
      HloInstruction* to_sink = loop_computation->AddInstruction(
          HloInstruction::CreateGetTupleElement(new_while, gte_index));
      pipelined_map[collective->mutable_operand(0)] = to_sink;
    }
    auto pipelined_instrs = CollectDependenciesToPipeline(
        absl::MakeSpan(to_move.collectives_to_move),
        absl::MakeSpan(to_move.formatting_ops));
    for (auto* original_pipelined : pipelined_instrs) {
      if (original_pipelined->opcode() == HloOpcode::kConstant) {
        continue;
      }
      const bool is_loop_invariant =
          IsLoopInvariant(original_pipelined, invariant_cache);
      CHECK(is_output_instruction.contains(original_pipelined));
      int64_t pipelined_idx = is_output_instruction[original_pipelined];
      HloInstruction* pipelined = loop_computation->AddInstruction(
          HloInstruction::CreateGetTupleElement(new_while, pipelined_idx));
      // Broadcast loop invariant instructions.
      if (is_loop_invariant) {
        Shape full_shape = ComputeFullOutputShape(to_move, pipelined->shape());
        absl::InlinedVector<int64_t, 4> operand_dims;
        operand_dims.resize(pipelined->shape().dimensions().size());
        absl::c_iota(operand_dims, 1);
        HloInstruction* broadcasted =
            loop_computation->AddInstruction(HloInstruction::CreateBroadcast(
                full_shape, pipelined, operand_dims));
        pipelined_map[original_pipelined] = broadcasted;
      } else {
        pipelined_map[original_pipelined] = pipelined;
      }
    }
    // Cloning the main instruction
    for (HloInstruction* collective : to_move.collectives_to_move) {
      HloInstruction* pipelined_instr_cloned =
          loop_computation->AddInstruction(collective->CloneWithNewOperands(
              ComputeFullOutputShape(to_move, collective->shape()),
              {pipelined_map[collective->mutable_operand(0)]}));
      UpdateInstructionChannelId(pipelined_instr_cloned, next_channel_id,
                                 update_collective_channel_id);
      pipelined_map[collective] = pipelined_instr_cloned;
    }
    absl::flat_hash_set<HloInstruction*> to_add_batch_set;
    for (auto* current : to_move.formatting_ops) {
      if (IsLoopInvariant(current, invariant_cache)) {
        continue;
      }
      to_add_batch_set.insert(current);
    }
    //  We are adding a batch dimension to the formatting ops, so we need to
    //  specially rewrite each instruction potentially if adding dimensions has
    //  an effect on the instruction itself (like say broadcast, slices ...
    //  etc).
    for (HloInstruction* formatting_op : to_move.formatting_ops) {
      ABSL_RETURN_IF_ERROR(TransformFormattingOp(
          formatting_op, to_move, loop_computation, pipelined_map,
          to_add_batch_set, next_channel_id, update_collective_channel_id));
    }
    for (int64_t i = 0; i < to_move.output_indices.size(); ++i) {
      HloDynamicUpdateSliceInstruction* d_update =
          to_move.dynamic_update_slices[i];
      HloInstruction* inserted_operand = d_update->mutable_operand(1);
      CHECK(pipelined_map.contains(inserted_operand))
          << "Expected to be processed";
      HloInstruction* expanded_inserted = pipelined_map[inserted_operand];
      if (!ShapeUtil::Compatible(expanded_inserted->shape(),
                                 d_update->shape())) {
        expanded_inserted =
            loop_computation->AddInstruction(HloInstruction::CreateReshape(
                d_update->shape(), expanded_inserted));
      }
      new_output_tuple[to_move.output_indices[i]] = expanded_inserted;
    }
  }
  // Create new loop tuple replacement.
  for (int64_t i = 0; i < operands_indices_count; ++i) {
    if (new_output_tuple[i] != nullptr) {
      continue;
    }
    new_output_tuple[i] = loop_computation->AddInstruction(
        HloInstruction::CreateGetTupleElement(new_while, i));
  }
  HloInstruction* new_tuple = loop_computation->AddInstruction(
      HloInstruction::CreateTuple(new_output_tuple));
  ABSL_RETURN_IF_ERROR(while_loop->ReplaceAllUsesWithDifferentShape(new_tuple));
  ABSL_RETURN_IF_ERROR(
      loop_computation->RemoveInstructionAndUnusedOperands(while_loop));
  ABSL_RETURN_IF_ERROR(loop_computation->parent()->RemoveUnusedComputations());
  return new_while;
}

// Function that does the work of pushing backward instructions that have been
// determined that can be pipelined. Rough transformation:
// while (i < LAYERS) {
//   p0 = param(0)
//   p1 = param(1)
//   p0_ag = all-gather(p0)
//   x = computation(p0_ag)
//   y = computation(p1)
// }
//
// to
//
// x_ag = all-gather(x)
// while (i < LAYERS-1, x_ag) {
//   p0 = param(0)
//   p1 = param(1)
//   p0_ag = param(2)
//   p0_ag_next = all-gather(p0)
//   x = computation(p0_ag)
//   y = computation(p1)
//   x_ag = p0_ag_next
// }
// x_last = computation(p0_ag_next)
static absl::StatusOr<HloInstruction*> TransformLoopBackward(
    const WhileLoopAnalysis& loop_analysis, bool insert_non_alias_custom_call,
    int64_t level_to_operate_on, bool process_different_sized_ops,
    HloPredicate acceptable_formatting,
    CollectivePipeliner::HloPostprocessor postprocess_peeled,
    CollectivePipeliner::HloPostprocessor postprocess_rotated,
    CollectivePipeliner::HloPostprocessor postprocess_peeled_trailing_op,
    int64_t& next_channel_id, bool update_collective_channel_id,
    CollectivePipeliner::HloPostprocessor post_processing_fn) {
  // Defining some maps/sets to keep track of instructions duplicated.
  absl::flat_hash_map<HloInstruction*, HloInstruction*> while_body_to_peeled;
  absl::flat_hash_map<HloInstruction*, int64_t> collective_to_move_map;
  absl::flat_hash_set<HloInstruction*> is_pipelined_instruction;
  absl::flat_hash_map<HloInstruction*, std::vector<int64_t>>
      is_output_instruction;
  absl::flat_hash_set<const HloInstruction*> sideeffect_unused_instructions;
  int64_t count = 0;
  // Add instructions to duplicate into a set.
  for (auto& to_move : loop_analysis.GetMoveInfos()) {
    CHECK_EQ(to_move.collectives_to_move.size(), 1);
    HloInstruction* instr = to_move.collectives_to_move[0];
    collective_to_move_map[instr] = count;
    is_pipelined_instruction.insert(instr);
    is_pipelined_instruction.insert(to_move.formatting_ops.begin(),
                                    to_move.formatting_ops.end());
    ++count;

    // Collect unused instructions with side-effect in the chain, so that we
    // can skip cloning such instructions. This is to work around the fact that
    // we can't have unused Recv instructions to avoid deadlock, and
    // HloModule::RemoveUnusedComputations can't remove unused Recv instructions
    // as they are tagged as has-side-effect. The operand_count check here
    // assumes we only need to collect such instructions when pipelining
    // Recv-done, which may be changed though.
    if (instr->operand_count() == 1) {
      const HloInstruction* opnd = instr->operand(0);
      if (opnd->HasSideEffect() && opnd->user_count() == 1) {
        sideeffect_unused_instructions.insert(opnd);
      }
    }
  }
  HloInstruction* while_loop = loop_analysis.while_loop_instruction();
  HloComputation* while_body = while_loop->while_body();
  CHECK_EQ(while_body->parameter_instructions().size(), 1)
      << "Expected only one parameter";
  HloInstruction* loop_parameter = while_body->parameter_instructions()[0];
  HloInstruction* loop_initial_iteration_idx =
      while_loop->mutable_operand(0)->mutable_operand(
          *loop_analysis.GetLoopIterationIdx());
  // Map loop_parameter to the input tuple for peeling backward.
  while_body_to_peeled[loop_parameter] = while_loop;
  CHECK_EQ(while_body->root_instruction()->opcode(), HloOpcode::kTuple);
  // Record instructions that are part of the output of the loop.
  for (int i = 0; i < while_body->root_instruction()->operand_count(); ++i) {
    is_output_instruction[while_body->root_instruction()->mutable_operand(i)]
        .push_back(i);
  }

  // Collect the new parameter shapes with the additional state for the indices
  // and construct new operand vectors for the init of the new loop and its root
  // instruction.
  std::vector<HloInstruction*> new_init_operands;
  std::vector<Shape> new_parameter_shapes;
  std::vector<HloInstruction*> new_root_operands;
  // Number of tuple elements is all the original inputs/outputs to the loop +
  // the pipelined values + the previous iteration loop iteration, which is the
  // only dynamic thing that is allowed to be used by the computation pipelined
  // in the previous iteration.
  const int64_t operands_indices_count =
      while_loop->shape().tuple_shapes().size() +
      loop_analysis.GetMoveInfos().size() + 1;
  new_parameter_shapes.resize(operands_indices_count);
  new_root_operands.resize(operands_indices_count);
  new_init_operands.resize(operands_indices_count);
  // Fill up root and init operands for the new loop.
  for (int i = 0; i < loop_parameter->shape().tuple_shapes().size(); ++i) {
    new_parameter_shapes[i] = loop_parameter->shape().tuple_shapes(i);
    new_root_operands[i] = while_body->root_instruction()->mutable_operand(i);
    new_init_operands[i] = while_loop->mutable_operand(0)->mutable_operand(i);
  }
  // Populating map for cloned instructions in chains pushed backwards.
  // We need a different map, because we want to map the loop iterator
  // differently from the rest of the loop. The whole chain is copied
  // completely, so we don't share anything with the rest of the loop except
  // parameter.
  InstructionMap chain_clone_map;
  chain_clone_map[loop_parameter] = while_loop->mutable_operand(0);
  for (auto* u : loop_parameter->users()) {
    if (IsLoopIterator(u, *loop_analysis.GetLoopIterationIdx())) {
      chain_clone_map[u] = loop_initial_iteration_idx;
    }
  }
  // Add to the rewritten loop the new parameter/output data that is going to be
  // pipelined. Clone chains of pipelined data in the parent computation in the
  // process (they will endup being executed before the loop).
  ABSL_ASSIGN_OR_RETURN(int64_t next_scheduling_id,
                   NextSchedulingGroupId(*while_loop->GetModule()));
  absl::flat_hash_map<int64_t, int64_t> annotation_map;
  for (int i = 0; i < loop_analysis.GetMoveInfos().size(); ++i) {
    const int64_t idx = i + loop_parameter->shape().tuple_shapes().size();
    new_parameter_shapes[idx] =
        loop_analysis.GetMoveInfos()[i].collectives_to_move[0]->shape();
    new_root_operands[idx] =
        loop_analysis.GetMoveInfos()[i].collectives_to_move[0];
    ABSL_ASSIGN_OR_RETURN(
        new_init_operands[idx],
        CloneBackwardChain(
            *while_loop->parent(), loop_analysis.GetMoveInfos()[i],
            chain_clone_map, *loop_analysis.GetLoopIterationIdx(),
            next_channel_id, update_collective_channel_id, next_scheduling_id,
            annotation_map,
            /*loop_variant_parameter_info=*/nullptr, post_processing_fn));

    if (post_processing_fn) {
      ABSL_RETURN_IF_ERROR(post_processing_fn(new_init_operands[idx],
                                         /*new_while_instr=*/nullptr));
    }
    if (postprocess_peeled) {
      ABSL_RETURN_IF_ERROR(postprocess_peeled(new_init_operands[idx],
                                         /*new_while_instr=*/nullptr));
    }
  }
  ConstantValue next_loop_iteration =
      loop_analysis.GetLoopStart()->add(*loop_analysis.GetLoopIncrement());
  const Shape& loop_index_shape =
      while_loop->shape().tuple_shapes(*loop_analysis.GetLoopIterationIdx());
  HloInstruction* next_iteration_idx = while_loop->parent()->AddInstruction(
      HloInstruction::CreateConstant(*CreateLiteralOfShape(
          loop_index_shape, next_loop_iteration.GetSignedValue())));
  new_parameter_shapes.back() = loop_parameter->shape().tuple_shapes(
      *loop_analysis.GetLoopIterationIdx());
  new_init_operands.back() = next_iteration_idx;
  auto body_builder = HloComputation::Builder(while_body->name());
  HloInstruction* new_loop_param =
      body_builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeTupleShape(new_parameter_shapes), "param"));
  HloInstruction* loop_iterator_for_pipelined_instrs =
      body_builder.AddInstruction(HloInstruction::CreateGetTupleElement(
          new_loop_param, new_init_operands.size() - 1));
  InstructionMap while_body_replacement_map;
  while_body_replacement_map[loop_parameter] = new_loop_param;
  InstructionMap collective_to_move_clone_map;
  collective_to_move_clone_map[loop_parameter] = new_loop_param;
  for (auto* u : loop_parameter->users()) {
    if (IsLoopIterator(u, *loop_analysis.GetLoopIterationIdx())) {
      collective_to_move_clone_map[u] = loop_iterator_for_pipelined_instrs;
    }
  }
  // Record the loop variant parameters used in the backward chain.
  LoopVariantParameterInfo loop_variant_parameter_info;
  annotation_map.clear();
  // Clone loop in the body of the new loop. We change some things like
  // input/output shapes and how we connect loop iterator to the original
  // chains that we are pipelining.
  for (auto* instr : while_body->MakeInstructionPostOrder()) {
    if (instr == loop_parameter || instr == while_body->root_instruction() ||
        sideeffect_unused_instructions.contains(instr)) {
      continue;
    }
    HloInstruction* cloned_instr = nullptr;
    auto it = collective_to_move_map.find(instr);
    if (it != collective_to_move_map.end()) {
      // Passing -1 as the next scheduling id to indicate that we should not
      // update the scheduling id of the cloned instructions.
      int64_t next_scheduling_id = -1;
      ABSL_ASSIGN_OR_RETURN(
          cloned_instr,
          CloneBackwardChain(
              body_builder, loop_analysis.GetMoveInfos()[it->second],
              collective_to_move_clone_map,
              *loop_analysis.GetLoopIterationIdx(), next_channel_id,
              update_collective_channel_id, next_scheduling_id, annotation_map,
              &loop_variant_parameter_info, post_processing_fn));

      if (post_processing_fn) {
        ABSL_RETURN_IF_ERROR(
            post_processing_fn(cloned_instr, /*new_while_instr=*/nullptr));
      }
      if (postprocess_rotated) {
        ABSL_RETURN_IF_ERROR(
            postprocess_rotated(cloned_instr, /*new_while_instr=*/nullptr));
      }
    } else {
      auto new_operands =
          MapNewOperands(instr->operands(), while_body_replacement_map);
      if (instr->opcode() == HloOpcode::kGetTupleElement &&
          instr->operand(0)->opcode() == HloOpcode::kWhile) {
        cloned_instr = ProjectNestedLoopCounter(instr->mutable_operand(0),
                                                instr->tuple_index(),
                                                new_loop_param, body_builder);
      }

      if (cloned_instr == nullptr) {
        cloned_instr = body_builder.AddInstruction(
            instr->CloneWithNewOperands(instr->shape(), new_operands));
        ABSL_RETURN_IF_ERROR(UpdateControlDependencies(instr, cloned_instr,
                                                  while_body_replacement_map));
        UpdateInstructionChannelId(cloned_instr, next_channel_id,
                                   update_collective_channel_id);
      }
    }
    if (it != collective_to_move_map.end()) {
      const int64_t tuple_idx =
          while_loop->shape().tuple_shapes().size() + it->second;
      HloInstruction* pipelined_value = body_builder.AddInstruction(
          HloInstruction::CreateGetTupleElement(new_loop_param, tuple_idx));
      while_body_replacement_map[instr] = pipelined_value;
      new_root_operands[tuple_idx] = cloned_instr;
      continue;
    }
    while_body_replacement_map[instr] = cloned_instr;
  }
  // For each loop variant parameter used in the backward chain, we temporarily
  // use a newly added loop parameter in the cloned loop. We now need to replace
  // this temporary value with an element in the loop output tuple. The index
  // of the element in the tuple is the same as the index of the loop variant
  // parameter before we pipeline the loop.
  for (const auto& [idx, value] : loop_variant_parameter_info) {
    auto it = while_body_replacement_map.find(new_root_operands[idx]);
    CHECK(it != while_body_replacement_map.end())
        << new_root_operands[idx]->ToString() << " not present in map";
    ABSL_RETURN_IF_ERROR(value->ReplaceAllUsesWith(it->second));
  }

  new_root_operands.back() =
      body_builder.AddInstruction(HloInstruction::CreateBinary(
          loop_index_shape, HloOpcode::kAdd,
          while_body_replacement_map
              [new_root_operands[*loop_analysis.GetLoopIterationIdx()]],
          body_builder.AddInstruction(
              HloInstruction::CreateConstant(*CreateLiteralOfShape(
                  loop_index_shape,
                  loop_analysis.GetLoopIncrement()->GetSignedValue())))));

  HloInstruction* new_loop_root =
      body_builder.AddInstruction(HloInstruction::CreateTuple(
          MapNewOperands(new_root_operands, while_body_replacement_map,
                         /*allow_unmapped=*/true)));
  while_body_replacement_map[while_body->root_instruction()] = new_loop_root;
  HloComputation* new_while_body =
      while_loop->GetModule()->AddEmbeddedComputation(
          body_builder.Build(new_loop_root));
  ABSL_RETURN_IF_ERROR(UpdateControlDependencies(while_body->root_instruction(),
                                            new_loop_root,
                                            while_body_replacement_map));
  auto cond_builder =
      HloComputation::Builder(while_loop->while_condition()->name());
  HloInstruction* new_cond_param =
      cond_builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeTupleShape(new_parameter_shapes), "cond_param"));

  // Update the loop bound of the loop to iterate one iteration less.
  // The updated bound is loop_start + (num_iterations-1) * loop_increment.
  HloInstruction* loop_bound = cond_builder.AddInstruction(
      HloInstruction::CreateConstant(*CreateLiteralOfShape(
          loop_initial_iteration_idx->shape(),
          loop_analysis.GetLoopStart()
              ->add(loop_analysis.GetLoopIterationCount()
                        ->sub(ConstantValue::GetOne(
                            loop_analysis.GetLoopStart()->GetBitwidth(),
                            loop_analysis.GetLoopStart()->IsSigned()))
                        .mul(*loop_analysis.GetLoopIncrement()))
              .GetSignedValue())));
  // Construct the new loop condition computation.
  ComparisonDirection cd =
      loop_analysis.GetLoopIncrement()->GetSignedValue() > 0
          ? ComparisonDirection::kLt
          : ComparisonDirection::kGt;
  HloInstruction* loop_iterator =
      cond_builder.AddInstruction(HloInstruction::CreateGetTupleElement(
          new_cond_param, *loop_analysis.GetLoopIterationIdx()));
  HloInstruction* comparison =
      cond_builder.AddInstruction(HloInstruction::CreateCompare(
          while_loop->while_condition()->root_instruction()->shape(),
          loop_iterator, loop_bound, cd));

  HloComputation* new_while_condition =
      while_loop->GetModule()->AddEmbeddedComputation(
          cond_builder.Build(comparison));
  HloInstruction* new_loop_init = while_loop->parent()->AddInstruction(
      HloInstruction::CreateTuple(new_init_operands));
  ABSL_RETURN_IF_ERROR(UpdateControlDependencies(while_body->root_instruction(),
                                            new_loop_init, chain_clone_map));
  // Create the new loop.
  HloInstruction* new_while_loop =
      while_loop->parent()->AddInstruction(HloInstruction::CreateWhile(
          new_while_body->root_instruction()->shape(), new_while_condition,
          new_while_body, new_loop_init));
  new_while_loop->set_frontend_attributes(while_loop->frontend_attributes());
  // Clone the loop body in the parent computation of the loop. This is the
  // peeled computation that happens after the loop happened to handle the
  // computation that we peeled away.
  while_body_replacement_map.clear();
  while_body_replacement_map[loop_parameter] = new_while_loop;
  std::vector<HloInstruction*> output_tuple_instructions(
      while_loop->shape().tuple_shapes().size(), nullptr);
  for (auto* instr : while_body->MakeInstructionPostOrder()) {
    if (instr == loop_parameter || instr == while_body->root_instruction() ||
        sideeffect_unused_instructions.contains(instr)) {
      continue;
    }
    auto instruction_is_output_it = is_output_instruction.find(instr);
    auto it = collective_to_move_map.find(instr);
    if (it != collective_to_move_map.end()) {
      const int64_t tuple_idx =
          while_loop->shape().tuple_shapes().size() + it->second;
      HloInstruction* pipelined_value = while_loop->parent()->AddInstruction(
          HloInstruction::CreateGetTupleElement(new_while_loop, tuple_idx));
      while_body_replacement_map[instr] = pipelined_value;
      if (instruction_is_output_it != is_output_instruction.end()) {
        for (int64_t index : instruction_is_output_it->second) {
          output_tuple_instructions[index] = pipelined_value;
        }
      }
      continue;
    }
    auto new_operands =
        MapNewOperands(instr->operands(), while_body_replacement_map);
    HloInstruction* cloned_instr = while_loop->parent()->AddInstruction(
        instr->CloneWithNewOperands(instr->shape(), new_operands));
    if (postprocess_peeled_trailing_op) {
      CHECK_NE(new_while_loop, nullptr);
      ABSL_RETURN_IF_ERROR(
          postprocess_peeled_trailing_op(cloned_instr, new_while_loop));
    }

    ABSL_RETURN_IF_ERROR(UpdateControlDependencies(instr, cloned_instr,
                                              while_body_replacement_map));
    UpdateInstructionChannelId(cloned_instr, next_channel_id,
                               update_collective_channel_id);
    ABSL_RETURN_IF_ERROR(UpdateInstructionSchedulingAnnotation(
        cloned_instr, next_scheduling_id, annotation_map));
    while_body_replacement_map[instr] = cloned_instr;
    if (instruction_is_output_it != is_output_instruction.end()) {
      for (int64_t index : instruction_is_output_it->second) {
        output_tuple_instructions[index] = cloned_instr;
      }
    }
  }
  // Substitute old loop with the result of the last peeled iteration.
  HloInstruction* final_loop_output = while_loop->parent()->AddInstruction(
      HloInstruction::CreateTuple(output_tuple_instructions));
  HloComputation* loop_computation = while_loop->parent();
  ABSL_RETURN_IF_ERROR(
      while_loop->ReplaceAllUsesWithDifferentShape(final_loop_output));
  ABSL_RETURN_IF_ERROR(
      loop_computation->RemoveInstructionAndUnusedOperands(while_loop));
  ABSL_RETURN_IF_ERROR(loop_computation->parent()->RemoveUnusedComputations());
  return new_while_loop;
}

absl::StatusOr<bool> CollectivePipeliner::RunPipeliner(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;

  // Precompute module-scoped analysis. Because we are running a while-loop
  // analysis over all while instructions in the module, computing it here and
  // passing it in avoids recomputing it once for each while instruction.
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloDataflowAnalysis> dataflow_analysis,
                   HloDataflowAnalysis::Run(*module, /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/false));

  std::vector<std::pair<HloInstruction*, std::unique_ptr<WhileLoopAnalysis>>>
      loop_analyses;
  for (HloComputation* computation : module->MakeComputationPostOrder()) {
    if (!computation->HasCalledComputations()) {
      continue;
    }
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (instruction->opcode() != HloOpcode::kWhile) {
        continue;
      }

      if (std::none_of(instruction->while_body()->instructions().begin(),
                       instruction->while_body()->instructions().end(),
                       config_.should_process)) {
        continue;
      }
      VLOG(1) << "Pipelinable while: " << instruction->name();
      auto loop_analysis = std::make_unique<WhileLoopAnalysis>(
          instruction, config_.max_pipelining_per_loop,
          config_.pipeline_use_tree, config_.process_different_sized_ops,
          dataflow_analysis.get(), /*known_start=*/std::nullopt,
          config_.delay_sinking_large_collectives,
          config_.collective_size_threshold_to_delay_sinking,
          config_.pipeline_read_modify_write_dynamic_update_slices);
      loop_analysis->ComputeLoopStatistics();
      if (loop_analysis->GetLoopIterationCount() &&
          loop_analysis->GetLoopIterationCount()->GetUnsignedValue() > 1) {
        loop_analyses.push_back(
            std::make_pair(instruction, std::move(loop_analysis)));
      }
    }
  }
  int64_t transformed_loops = 0;
  int64_t transformed_instructions = 0;
  int64_t next_channel_id = hlo_query::NextChannelId(*module);
  VLOG(1) << "Pipelining on direction: "
          << GetPipelineDirectionString(config_.pipelining_direction);
  for (auto& [instruction, loop_analysis] : loop_analyses) {
    VLOG(1) << "While iterations: "
            << loop_analysis->GetLoopIterationCount()->ToString();
    loop_analysis->CollectCollectivesToMove(
        config_.level_to_operate_on, config_.pipelining_direction,
        config_.should_process, config_.acceptable_formatting,
        config_.should_allow_loop_variant_parameter_in_chain,
        config_.should_allow_control_dependencies,
        config_.should_add_loop_invariant_op_in_chain,
        config_.additional_chain_start_op_finder);
    if (loop_analysis->GetMoveInfos().empty()) {
      continue;
    }
    transformed_instructions += loop_analysis->GetMoveInfos().size();
    VLOG(1) << "Found Collectives to optimize";
    if (VLOG_IS_ON(1)) {
      int64_t id = 0;
      for (auto& to_move : loop_analysis->GetMoveInfos()) {
        VLOG(1) << "MoveInfo #" << id++ << "\n" << ToString(to_move);
      }
    }
    HloInstruction* transformed_while_loop;
    if (config_.pipelining_direction ==
        collective_pipeliner_utils::PipeliningDirection::kForward) {
      CHECK(config_.reuse_pipelined_op_buffer);
      ABSL_ASSIGN_OR_RETURN(
          transformed_while_loop,
          TransformLoopForward(
              *loop_analysis, !config_.last_run, config_.level_to_operate_on,
              config_.pipeline_use_tree, config_.process_different_sized_ops,
              config_.should_process, config_.acceptable_formatting,
              config_.reuse_pipelined_op_buffer, next_channel_id,
              config_.unique_channel_id, config_.postprocess_pipelined_ops));
    } else if (config_.pipelining_direction ==
               collective_pipeliner_utils::PipeliningDirection::kForwardSink) {
      ABSL_ASSIGN_OR_RETURN(
          transformed_while_loop,
          TransformLoopForwardSink(
              *loop_analysis, !config_.last_run, config_.level_to_operate_on,
              config_.pipeline_use_tree, config_.process_different_sized_ops,
              config_.should_process, next_channel_id,
              config_.unique_channel_id));
    } else {
      CHECK_EQ(config_.pipelining_direction,
               collective_pipeliner_utils::PipeliningDirection::kBackward);
      ABSL_ASSIGN_OR_RETURN(
          transformed_while_loop,
          TransformLoopBackward(
              *loop_analysis, !config_.last_run, config_.level_to_operate_on,
              config_.process_different_sized_ops,
              config_.acceptable_formatting,
              config_.postprocess_backward_peeled_op,
              config_.postprocess_backward_rotated_op,
              config_.postprocess_backward_peeled_trailing_op, next_channel_id,
              config_.unique_channel_id, config_.postprocess_pipelined_ops));
    }
    if (config_.postprocess_transformed_while_loop) {
      ABSL_RETURN_IF_ERROR(
          config_.postprocess_transformed_while_loop(transformed_while_loop));
    }
    ++transformed_loops;
    changed = true;
  }
  // If this is the last expected run then remove all the custom-calls that we
  // inserted as they shouldn't reach the backend.
  if (config_.last_run) {
    std::vector<HloInstruction*> to_remove;
    for (HloComputation* computation : module->MakeComputationPostOrder()) {
      for (HloInstruction* instruction : computation->instructions()) {
        if (instruction->IsCustomCall(
                CollectivePipeliner::kInsertedByPreviousStep)) {
          to_remove.push_back(instruction);
          ABSL_RETURN_IF_ERROR(
              instruction->ReplaceAllUsesWith(instruction->mutable_operand(0)));
          changed = true;
        }
      }
    }
    for (auto* instruction : to_remove) {
      ABSL_RETURN_IF_ERROR(instruction->parent()->RemoveInstructionAndUnusedOperands(
          instruction));
    }
  }
  VLOG(1) << "Transformed loops: " << transformed_loops
          << " and transformed instructions: " << transformed_instructions
          << " for pipelining direction: "
          << GetPipelineDirectionString(config_.pipelining_direction);
  // Run necessary cleanup to make sure unused code doesn't trigger HloVerifier.
  if (changed) {
    ABSL_RETURN_IF_ERROR(FlattenCallGraph(FlattenCallGraph::SkipCloningForCalls)
                        .Run(module, execution_threads)
                        .status());
    ABSL_RETURN_IF_ERROR(HloDCE().Run(module, execution_threads).status());
  }

  return changed;
}

absl::StatusOr<bool> CollectivePipeliner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  CHECK(config_.acceptable_formatting);
  CHECK(config_.should_process);

  if (config_.pipelining_direction !=
      collective_pipeliner_utils::PipeliningDirection::kForwardSink) {
    return RunPipeliner(module, execution_threads);
  }

  // If the pipelining direction is kForwardSink, first run the pipeliner on
  // small collectives iteratively until it does not change the module anymore.
  // In each iteration, we pipeline the last pipelineable collectives, which do
  // not have any other pipelineable collectives in their user subtrees. Then
  // run the pipeliner one last time on the large collectives.
  bool changed = true;
  int64_t iter = 0;
  while (changed) {
    ABSL_ASSIGN_OR_RETURN(changed, RunPipeliner(module, execution_threads));
    VLOG(1) << "Finished running pipeliner's iteration for small collectives: "
            << iter;
    iter++;
  }
  config_.delay_sinking_large_collectives = false;
  ABSL_ASSIGN_OR_RETURN(changed, RunPipeliner(module, execution_threads));
  VLOG(1) << "Finished running pipeliner's iteration for large collectives: "
          << iter;
  return iter > 1 || changed;
}

}  // namespace xla
