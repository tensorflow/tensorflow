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

#include "xla/hlo/transforms/simplifiers/hlo_rematerialization.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/hlo_rematerialization_data_structures.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/layout_util.h"
#include "xla/service/call_graph.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_value.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/numbers.h"

namespace xla {

namespace {

using ::tsl::strings::HumanReadableNumBytes;
using RematAlgorithm = HloRematerialization::RematAlgorithm;

// Potential optimizations:
// . Avoid N^2 behavior by keeping a priority queue of candidates.
// . Cache IsRematerializable in HloRematItem?  Only correct if control
//   predecessors and successors don't change.

// Returns true if the given instruction is rematerializable.
bool IsRematerializable(const HloInstruction* instruction) {
  if (instruction->opcode() == HloOpcode::kCopy) {
    if (LayoutUtil::Equal(instruction->shape().layout(),
                          instruction->operand(0)->shape().layout())) {
      // Don't rematerialize copies added by copy insertion (layout doesn't
      // change).
      return false;
    }
  }

  if (auto collective = DynCast<HloCollectiveInstruction>(instruction)) {
    return !collective->constrain_layout();
  }

  // Don't rematerialize instructions with side effects or instructions which
  // cannot be cloned safely.
  switch (instruction->opcode()) {
    case HloOpcode::kCall:
    case HloOpcode::kConstant:
    case HloOpcode::kConditional:
    case HloOpcode::kCustomCall:
    case HloOpcode::kParameter:
    case HloOpcode::kWhile:
      return false;
    default:
      return !instruction->HasSideEffect();
  }
}

// Checks whether an instruction can be rematerialized, by looking up the
// cache before, and eventually calling the IsRematerializable() API.
bool CanBeRematerialized(
    const HloInstruction* instruction,
    absl::flat_hash_map<const HloInstruction*, bool>* rematerializable_map) {
  auto it = rematerializable_map->find(instruction);
  if (it != rematerializable_map->end()) {
    return it->second;
  }
  bool rematerializable = IsRematerializable(instruction);
  (*rematerializable_map)[instruction] = rematerializable;
  return rematerializable;
}

// Return if this is an instruction that relays the buffers it uses to its own
// users and if this is one of these instructions we support the
// rematerialization of.
bool IsSupportedIndirectUser(const HloInstruction* instruction) {
  return instruction->opcode() == HloOpcode::kBitcast ||
         instruction->opcode() == HloOpcode::kGetTupleElement;
}

// Returns true if an instruction has no active users, looking through
// supported indirect users (e.g. Bitcast, GetTupleElement).
bool UsesEmpty(const HloInstruction* instruction) {
  if (instruction->IsRoot()) {
    return false;
  }
  absl::InlinedVector<const HloInstruction*, 8> stack;
  absl::flat_hash_set<const HloInstruction*> visited;
  stack.push_back(instruction);
  visited.insert(instruction);

  while (!stack.empty()) {
    const HloInstruction* current = stack.back();
    stack.pop_back();

    for (const HloInstruction* user : current->users()) {
      if (user->IsRoot() || !IsSupportedIndirectUser(user)) {
        return false;
      }
      if (visited.insert(user).second) {
        stack.push_back(user);
      }
    }
  }
  return true;
}

// Removes all leftover uses of "best" in post-order (leaves first). These uses
// are inactive as the instructions have been rendered dead by
// rematerialization.
absl::Status RemoveDeadUserTree(HloInstruction* best,
                                HloComputation* computation) {
  absl::InlinedVector<HloInstruction*, 8> post_order;
  absl::InlinedVector<std::pair<HloInstruction*, size_t>, 8> stack;
  absl::flat_hash_set<HloInstruction*> visited;

  stack.push_back({best, 0});
  visited.insert(best);

  while (!stack.empty()) {
    HloInstruction* current = stack.back().first;
    size_t user_index = stack.back().second;

    if (user_index < current->users().size()) {
      stack.back().second++;
      HloInstruction* user = current->users()[user_index];
      if (visited.insert(user).second) {
        stack.push_back({user, 0});
      }
    } else {
      post_order.push_back(current);
      stack.pop_back();
    }
  }

  for (HloInstruction* instr : post_order) {
    const bool is_source = (instr == best);
    TF_RET_CHECK(instr->IsDead())
        << (is_source ? "Instruction " : "User ") << instr->name()
        << (is_source ? "" : absl::StrCat(" of instruction ", best->name()))
        << " killed by rematerialization is not dead";
    VLOG(3) << "Deleting " << (is_source ? "instruction " : "user ")
            << instr->name()
            << (is_source ? "" : absl::StrCat(" of instruction ", best->name()))
            << " because the instruction was killed by rematerialization.";
    ABSL_RETURN_IF_ERROR(instr->DropAllControlDeps());
    ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(instr));
  }
  return absl::OkStatus();
}

// Type holding a unique identifier for each Buffer object.
using BufferId = int64_t;
using BufferIdList = absl::InlinedVector<BufferId, 3>;

struct RematStrategy {
  enum {
    // Recompute the node at a later program point.
    kRecompute,
    // Change the layout into a compact form and uncompress it back at a later
    // program point.
    kCompress,
    // Copy the data off the device to the host to be copied back later.
    kHostOffload,
  } kind;
  Shape compact_shape;
};

constexpr HloCallBoundaryOptions kRematCallBoundaryOptions(
    /*include_calls_in=*/true, /*include_control_flow_in=*/true,
    /*include_fusions_in=*/true, /*include_associative_scans_in=*/true);

bool InstructionOperandUsesBuffer(const HloInstruction* user, int64_t op_idx,
                                  const ShapeIndex& shape_idx,
                                  const HloDataflowAnalysis& dataflow_analysis,
                                  absl::flat_hash_set<HloPosition>* visited);

// Returns true if the value at ('instruction', 'shape_idx') is used by any
// instruction or live out of the module, propagating across call, control flow,
// and fusion boundaries.
bool PositionIsUsed(const HloInstruction* instruction,
                    const ShapeIndex& shape_idx,
                    const HloDataflowAnalysis& dataflow_analysis,
                    absl::flat_hash_set<HloPosition>* visited) {
  if (!visited
           ->insert(
               HloPosition{const_cast<HloInstruction*>(instruction), shape_idx})
           .second) {
    return false;
  }
  const HloComputation* computation = instruction->parent();
  const HloInstruction* root = computation->root_instruction();
  for (const HloValue* value :
       dataflow_analysis.GetValueSet(instruction, shape_idx).values()) {
    for (const HloUse& use : value->GetUses()) {
      if (use.instruction == root &&
          (root->opcode() == HloOpcode::kTuple ||
           ((root->opcode() == HloOpcode::kGetTupleElement ||
             root->opcode() == HloOpcode::kCopy) &&
            !use.operand_index.empty()))) {
        // Forwarding into the computation root is checked via root positions
        // below so tuple roots only count when the corresponding caller output
        // (or while backedge) is used.
        continue;
      }
      if (InstructionOperandUsesBuffer(use.instruction, use.operand_number,
                                       use.operand_index, dataflow_analysis,
                                       visited)) {
        return true;
      }
    }
    for (const HloPosition& alias : value->positions()) {
      if (alias.instruction != root) {
        continue;
      }
      if (computation->IsEntryComputation() ||
          computation->IsFusionComputation()) {
        return true;
      }
      bool has_caller_boundary = false;
      bool used_in_caller = false;
      HloDataflowPropagation::ForEachCallerBoundary(
          computation,
          [&](const HloCallBoundary& boundary) {
            has_caller_boundary = true;
            if (!boundary.root_feeds_callsite) {
              used_in_caller = true;
              return;
            }
            if (boundary.callsite->opcode() == HloOpcode::kWhile) {
              HloDataflowPropagation::ForEachCalledParameter(
                  boundary.callsite, /*operand_number=*/0,
                  [&](HloInstruction* while_param) {
                    if (PositionIsUsed(while_param, alias.index,
                                       dataflow_analysis, visited)) {
                      used_in_caller = true;
                    }
                  },
                  kRematCallBoundaryOptions);
            }
            if (!used_in_caller &&
                PositionIsUsed(boundary.callsite,
                               boundary.CallerOutputIndex(alias.index),
                               dataflow_analysis, visited)) {
              used_in_caller = true;
            }
          },
          kRematCallBoundaryOptions);
      if (!has_caller_boundary || used_in_caller) {
        return true;
      }
    }
  }
  return false;
}

// Returns true if 'user' accesses the buffer at 'shape_idx' of its operand
// 'op_idx', looking through call, control flow, and fusion boundaries.
bool InstructionOperandUsesBuffer(const HloInstruction* user, int64_t op_idx,
                                  const ShapeIndex& shape_idx,
                                  const HloDataflowAnalysis& dataflow_analysis,
                                  absl::flat_hash_set<HloPosition>* visited) {
  if (user->opcode() == HloOpcode::kGetTupleElement && !shape_idx.empty()) {
    return false;
  }
  if (user->opcode() == HloOpcode::kConditional && op_idx == 0) {
    return true;
  }
  bool has_boundary = false;
  bool used_in_callee = false;
  HloDataflowPropagation::ForEachCallBoundary(
      user,
      [&](const HloCallBoundary& boundary) {
        has_boundary = true;
        const int64_t param_no = op_idx - boundary.first_operand_index;
        if (param_no >= 0 && param_no < boundary.num_parameters() &&
            PositionIsUsed(boundary.callee_parameter(param_no), shape_idx,
                           dataflow_analysis, visited)) {
          used_in_callee = true;
        }
      },
      kRematCallBoundaryOptions);
  if (has_boundary) {
    return used_in_callee;
  }
  return true;
}

bool InstructionOperandUsesBuffer(
    const HloInstruction* user, int64_t op_idx, const ShapeIndex& shape_idx,
    const HloDataflowAnalysis& dataflow_analysis) {
  absl::flat_hash_set<HloPosition> visited;
  return InstructionOperandUsesBuffer(user, op_idx, shape_idx,
                                      dataflow_analysis, &visited);
}

// If ('instruction', 'index') reuses or forwards a buffer from an operand of
// 'instruction' (as in kWhile or a passthrough kCall/kConditional output),
// returns that operand HloValue; otherwise returns nullptr.
const HloValue* FindPassthroughSourceValue(
    const HloInstruction* instruction, const ShapeIndex& index,
    const HloDataflowAnalysis& dataflow_analysis) {
  if (instruction->opcode() == HloOpcode::kWhile) {
    return &dataflow_analysis.GetUniqueValueAt(instruction->operand(0), index);
  }
  if (instruction->opcode() != HloOpcode::kCall &&
      instruction->opcode() != HloOpcode::kConditional) {
    return nullptr;
  }
  const HloValue* common_source = nullptr;
  bool all_passthrough = true;
  bool has_boundary = false;
  HloDataflowPropagation::ForEachCallBoundary(
      instruction,
      [&](const HloCallBoundary& boundary) {
        if (!boundary.root_feeds_callsite || !all_passthrough) {
          return;
        }
        has_boundary = true;
        std::optional<ShapeIndex> root_index = boundary.CalleeRootIndex(index);
        if (!root_index.has_value()) {
          all_passthrough = false;
          return;
        }
        const HloValueSet& root_values =
            dataflow_analysis.GetValueSet(boundary.callee_root(), *root_index);
        if (root_values.values().size() != 1) {
          all_passthrough = false;
          return;
        }
        const HloValue& callee_value = root_values.GetUniqueValue();
        if (callee_value.defining_instruction()->opcode() !=
                HloOpcode::kParameter ||
            callee_value.defining_instruction()->parent() != boundary.callee) {
          all_passthrough = false;
          return;
        }
        const int64_t param_no =
            callee_value.defining_instruction()->parameter_number();
        if (param_no >= boundary.num_parameters()) {
          all_passthrough = false;
          return;
        }
        const HloValueSet& caller_values = dataflow_analysis.GetValueSet(
            boundary.caller_operand(param_no), callee_value.defining_index());
        if (caller_values.values().size() != 1) {
          all_passthrough = false;
          return;
        }
        const HloValue* source = &caller_values.GetUniqueValue();
        if (common_source == nullptr) {
          common_source = source;
        } else if (common_source != source) {
          all_passthrough = false;
        }
      },
      kRematCallBoundaryOptions);
  return (has_boundary && all_passthrough) ? common_source : nullptr;
}

// Return the items which use the given HloValue. Sets
// has_indirect_users to whether any of the uses is indirect. A use is indirect
// if the instruction defining value is not an operand of the use. This
// can happen via buffer aliasing (eg, tuples).
UsesList GetUsers(const HloRematInstructionList& instruction_list,
                  const HloValue* value,
                  const HloDataflowAnalysis& dataflow_analysis,
                  bool* has_indirect_users) {
  UsesList users;
  // To identify uses iterate through all HloInstruction users of the
  // positions of the value.
  *has_indirect_users = false;
  const std::optional<int64_t> user_index =
      value->index().size() == 1 ? std::make_optional(value->index().front())
                                 : std::nullopt;
  for (const HloPosition& position : value->positions()) {
    const bool is_unsupported_indirect =
        position.instruction != value->instruction() &&
        !IsSupportedIndirectUser(position.instruction);
    for (const HloInstruction* user : position.instruction->users()) {
      if (user->opcode() == HloOpcode::kGetTupleElement &&
          !position.index.empty()) {
        // GetTupleElement instructions only access the top-level buffer of
        // their operand.
        continue;
      }
      HloRematItem* user_item = nullptr;

      auto record_use = [&](int64_t op_idx) {
        if (is_unsupported_indirect) {
          *has_indirect_users = true;
        }
        if (user_item == nullptr) {
          user_item = instruction_list.GetItem(user);
        }
        HloRematItemUse item_use{user_item, op_idx, user_index};
        if (!absl::c_linear_search(users, item_use)) {
          users.push_back(item_use);
        }
      };

      if (user->operand_count() == 1) {
        if (InstructionOperandUsesBuffer(user, 0, position.index,
                                         dataflow_analysis)) {
          record_use(0);
        }
      } else {
        for (int64_t op_idx = 0; op_idx < user->operand_count(); ++op_idx) {
          if (user->operand(op_idx) == position.instruction) {
            if (InstructionOperandUsesBuffer(user, op_idx, position.index,
                                             dataflow_analysis)) {
              record_use(op_idx);
            }
          }
        }
      }
    }
  }
  return users;
}

// Class for tracking memory usage of a computation as the instructions are
// placed sequentially. Memory usage is the sum of the sizes of live values
// at the current point in the instruction sequence.
class MemoryUsageTracker {
 public:
  // `value_overwriters` and `overwriter_ids` may be null.
  MemoryUsageTracker(
      const HloRematerialization::Options& options,
      const HloComputation* computation,
      const HloDataflowAnalysis& dataflow_analysis,
      const HloRematInstructionList& instruction_list,
      const absl::flat_hash_map<std::pair<int64_t, ShapeIndex>, int64_t>*
          value_overwriters = nullptr,
      const absl::flat_hash_set<int64_t>* overwriter_ids = nullptr);

  // Starts the placement of the given instruction. This adds the sizes of the
  // HloValues defined by the instruction to the current memory
  // usage. Placement is broken into two steps (BeginInstruction and
  // EndInstruction) to accurately model memory usage. At BeginInstruction the
  // memory for the output value(s) of the current instruction is allocated. At
  // EndInstruction memory for dead operand(s) is freed.
  absl::Status BeginInstruction(HloRematItem* item);

  // Finishes the placement of the current instruction. This frees any dead
  // operands or dead result of the instruction. This must be called after
  // each call to BeginInstruction.
  absl::Status EndInstruction();

  // Returns the number of bytes that the current memory usage will be reduced
  // if the given instruction is compact.
  int64_t MemoryReducedIfCompressed(const HloRematItem* item,
                                    const Shape& compact_shape) const;

  absl::Status AddCompressInstructions(HloRematItem* original_item,
                                       HloRematItem* compressed_item,
                                       HloRematItem* uncompressed_item);

  // Adjusts memory usage to account for the rematerialization of
  // original_item for all remaining unplaced uses. The rematerialization
  // is remat_item. This method should be called after the HLO graph has
  // been transformed (rematerialization instruction created and connected
  // to uses).
  absl::Status AddRematerializedInstruction(
      HloRematItem* original_item, HloRematItem* remat_item,
      absl::Span<HloRematItem*> indirect_users);

  // Given a list of uses return two lists where one is the ones which are
  // placed and the other is ones which are not yet placed.
  std::tuple<UsesList, UsesList> GetPlacedAndUnplacedUsers(
      const UsesList& uses) const;

 public:
  // Given the newly created instructions for host memory offload, create new
  // buffers, link their uses to their users, and update the current memory
  // usage.
  absl::Status AddHostOffloadCopyInstructions(
      HloRematItem* original_item, HloRematItem* copy_start_to_host_item,
      HloRematItem* copy_done_to_host_item,
      HloRematItem* copy_start_to_device_item,
      HloRematItem* copy_done_to_device_item);

  // Counts the bytes that this item occupies by summing up the buffers defined
  // by this item. If only_count_unplaced_users is true, only count users of
  // buffers which are not yet placed. This will represent the current memory
  // usage of the item. Otherwise, count all buffers. This will represent the
  // peak memory usage of the item.
  int64_t BytesUsedByBuffers(const HloRematItem* item,
                             bool only_count_unplaced_users) const;

  // Calculates the cost of compressing the candidate_item's output.
  std::optional<int64_t> GetCostOfCompression(
      const HloRematItem* candidate_item, int64_t memory_limit_bytes,
      int64_t peak_memory_bytes);

  // Calculates the cost of offloading the candidate_item's output to host
  // memory.
  std::optional<int64_t> GetCostOfHostOffload(
      const HloRematItem* candidate_item, int64_t memory_limit_bytes) const;

  // Selects and returns the best candidate instructions for rematerialization.
  // A sequence of candidate instructions of length between min_block_size and
  // max_block_size (both inclusive) with the lowest rematerialization cost is
  // selected among those candidates which reduce memory use at the program
  // point of the current instruction as indicated by memory_tracker. Returns an
  // empty vector if no candidates are found. Also returns an integer that
  // represents the amount of "effort" expended to find the candidate
  // instructions.
  std::tuple<std::vector<HloRematItem*>, RematStrategy, int>
  PickRematerializationCandidates(
      const HloRematInstructionList& instruction_list,
      int64_t memory_limit_bytes,
      absl::flat_hash_map<const HloInstruction*, bool>* rematerializable_map,
      int min_block_size, int max_block_size, int64_t peak_memory_bytes);

  // Returns whether the given instruction has been placed (BeginInstruction
  // has been called with 'instruction' as the argument).
  bool IsPlaced(const HloInstruction* instruction) const {
    return instruction_list_.GetItem(instruction)->placed;
  }

  // Returns whether 'item' has any unplaced users.
  bool HasUnplacedUsers(HloRematItem* item) const;

  // Returns the list of uses for a specific 'item'.
  UsesList GetItemUses(HloRematItem* item) const;

  // An operand whose buffer 'writer' overwrites later.
  struct OperandOverwrite {
    int64_t operand_number;
    BufferId buffer_id;
    HloRematItem* writer;
  };

  // Returns the operands of 'item' whose writer is placed, or unplaced.
  absl::InlinedVector<OperandOverwrite, 1> Overwrites(const HloRematItem* item,
                                                      bool placed) const;

  // Makes 'remat_item' read 'copy_item', a placed copy of 'buffer_id' made
  // before the overwrite, instead of the buffer.
  absl::Status AddSavedCopy(HloRematItem* remat_item, BufferId buffer_id,
                            HloRematItem* copy_item);

  // Returns whether 'item' overwrites a buffer or defines an overwritten one.
  // Such items must not move, so they are not rematerialized.
  bool IsPinnedByOverwrite(const HloRematItem* item) const {
    return pinned_items_.contains(item);
  }

  // Returns whether 'item' is currently in progress.
  bool IsInProgressItem(HloRematItem* item) const {
    return item == in_progress_item_;
  }

  // Returns the current memory usage. This is the sum of sizes of all live
  // values.
  int64_t memory_usage() const { return memory_usage_; }

  //
  int64_t AllocatedSize(HloRematItem* item) const {
    int64_t size = 0;
    for (auto buffer_id : item->buffers_defined) {
      size += AllocatedSize(buffer_id);
    }
    return size;
  }

  const HloComputation* computation() const { return computation_; }

  const HloRematerialization::Options& options() const { return options_; }

  // Checks invariants of the data structure. This is expensive to call.
  bool Check() const;

  std::string ToString() const;

 private:
  // A Buffer represents a single HloValue in the computation including
  // various metadata useful for tracking liveness of the value. An HloValue
  // is not used directly because the HLO graph is transformed and
  // HloDataflowAnalysis which owns all HloValues cannot be updated after
  // HLO graph transformations.
  struct Buffer {
    // The unique id of this Buffer. This value is equal to the buffer's index
    // in the vector buffers_.
    const BufferId id;

    // The instruction which defines this buffer.
    HloRematItem* defining_instruction;

    // The materialized size of the buffer in bytes.
    const int64_t size;

    // Shape of the buffer.
    Shape shape;

    // Whether this buffer is live-out of the computation.
    bool live_out;

    // Whether this buffer has indirect uses. Ie, an instruction which is not a
    // user of defining_instruction uses this buffer. This can occur due to
    // buffer aliasing (eg, tuples).
    bool has_indirect_uses;

    // Position in the tuple this buffer definition lives in.
    ShapeIndex index;

    // The instructions which use this buffer.
    UsesList users;

    // The number of users (HloInstructions) of this buffer which have not yet
    // been placed in the sequence.
    int64_t unfinished_user_count;

    std::string ToString() const {
      return absl::StrCat("Buffer ", id, " (defined by ",
                          defining_instruction->instruction->name(), ", size ",
                          size, " bytes)");
    }
  };

  // Adjusts our tracked memory usage as a result of this new item coming into
  // scope.
  void CountAllocatedMemory(HloRematItem* item);

  // Tracks incremental memory reduction, placed user dependencies, and operand
  // live range extensions during candidate block evaluation in
  // ExtendRecomputeBlock.
  struct BlockRematState {
    int64_t memory_reduced = 0;
    bool zero_cost_move = true;
    absl::InlinedVector<const HloRematItem*, 16> items;
    absl::InlinedVector<BufferId, 16> extended_dead_buffers;
  };

  // Incrementally evaluates whether appending item to the candidate block is
  // legal and updates state with net memory changes and required live range
  // extensions. Returns false if the block cannot be extended with item.
  bool ExtendRecomputeBlock(const HloRematItem* item,
                            BlockRematState* state) const;

  // Adjusts our tracked memory usage as a result of this item going out of
  // scope.
  absl::Status CountFreedMemory(HloRematItem* item);

  // Buffers have users and users have buffers used. This function resolves
  // outstanding issues in that bidirectional dependency.
  void ReplaceUsesInUsersOfBuffer(Buffer& buffer, BufferId old_id) const;

  // Gets the compact shape of given hlo instruction. An internal cache is used
  // to avoid computing the shape multiple times.
  absl::StatusOr<const Shape*> GetCompactShape(const HloInstruction* hlo);

  // Creates a Buffer representing the given HloValue. The buffer is added
  // to buffers_ and a reference is returned.
  Buffer& CreateBufferFromValue(const HloValue* value,
                                const HloDataflowAnalysis& dataflow_analysis,
                                bool live_out) {
    bool has_indirect_uses = false;
    UsesList users = GetUsers(instruction_list_, value, dataflow_analysis,
                              &has_indirect_uses);
    return NewBuffer(instruction_list_.GetItem(value->instruction()),
                     value->shape(), value->index(), std::move(users), live_out,
                     has_indirect_uses);
  }

  // Creates a new buffer representing a rematerialization of given buffer for
  // the given uses.
  Buffer& RematerializeBuffer(const Buffer& original_buffer,
                              HloRematItem* remat_item,
                              UsesList&& rematerialized_uses) {
    CHECK(original_buffer.defining_instruction->placed)
        << original_buffer.defining_instruction->instruction->name();
    CHECK(!original_buffer.has_indirect_uses) << original_buffer.ToString();
    CHECK(!original_buffer.live_out) << original_buffer.ToString();
    for (HloRematItemUse& use : rematerialized_uses) {
      CHECK(!use.user->placed) << use.user->instruction->name();
    }
    return NewBuffer(remat_item, original_buffer.shape, original_buffer.index,
                     std::move(rematerialized_uses), /*live_out=*/false,
                     /*has_indirect_uses=*/false);
  }

  // Returns the number of bytes allocated for the buffer with the given id.
  // Buffers allocated by the calling computation (eg, parameter and output
  // buffers) are considered to have zero bytes because the memory is accounted
  // for in a different computation.
  int64_t AllocatedSize(BufferId buffer_id) const {
    const Buffer& buffer = buffers_.at(buffer_id);
    HloInstruction* inst = buffer.defining_instruction->instruction;
    HloOpcode def_opcode = inst->opcode();
    if (buffer.live_out || def_opcode == HloOpcode::kParameter) {
      return 0;
    }
    if (options_.host_memory_offload_config && buffer.shape.has_layout() &&
        buffer.shape.layout().memory_space() ==
            options_.host_memory_offload_config->host_memory_space) {
      // Host memory counts for nothing.
      return 0;
    }
    return buffer.size;
  }

  // Returns whether BeginInstruction and EndInstruction have been called for
  // the given instruction.
  bool IsFinished(HloRematItem* item) const {
    return item->placed && item != in_progress_item_;
  }

  // Returns whether the given buffer is being used by the in-progress
  // instruction.
  bool IsInUse(BufferId buffer_id) const {
    if (in_progress_item_ == nullptr) {
      return false;
    }
    const BufferIdList& in_progress_uses = in_progress_item_->buffers_used;
    return absl::c_linear_search(in_progress_uses, buffer_id);
  }

  bool IsCurrentlyLive(BufferId buffer_id) const {
    const Buffer& buffer = buffers_[buffer_id];
    return (buffer.defining_instruction->placed &&
            buffer.unfinished_user_count > 0);
  }

  // Returns whether the given instruction is live at the current program
  // point.
  bool IsInstructionCurrentlyLive(const HloRematItem* instruction) const {
    // If the instruction has not started yet, it is not alive.
    if (!IsPlaced(instruction->instruction)) {
      return false;
    }
    for (const HloInstruction* user : instruction->instruction->users()) {
      if (!IsPlaced(user)) {
        // If there is an unplaced user, consider this instruction currently
        // live.
        return true;
      }
    }
    return false;
  }

  // Creates a new buffer, adds it to buffers_, and returns a reference.
  Buffer& NewBuffer(HloRematItem* defining_instruction, const Shape& shape,
                    const ShapeIndex& index, UsesList&& uses, bool live_out,
                    bool has_indirect_uses) {
    int buffer_id = buffers_.size();
    auto get_num_of_unique_users = [](const UsesList& uses) -> int64_t {
      absl::flat_hash_set<HloRematItem*> users_set;
      for (const HloRematItemUse& use : uses) {
        users_set.insert(use.user);
      }
      return users_set.size();
    };
    buffers_.push_back(Buffer{buffer_id, defining_instruction,
                              options_.hlo_cost_analysis.GetShapeSize(shape),
                              shape, live_out, has_indirect_uses, index, uses,
                              get_num_of_unique_users(uses)});
    return buffers_.back();
  }

  const HloRematerialization::Options& options_;

  const HloComputation* computation_;

  // Instruction list containing the ordering of instructions in
  // computation_. This is the order in which instructions are placed
  // (BeginInstruction/EndInstruction calls).
  const HloRematInstructionList& instruction_list_;

  // A map that caches existing known compact shape for each instruction.
  absl::flat_hash_map<const HloInstruction*, Shape> compact_shape_;

  // Memory usage at the currently placed instruction.
  int64_t memory_usage_ = 0;

  // The instruction currently being placed. This value is non-null only
  // between the calling of BeginInstruction and EndInstruction.
  HloRematItem* in_progress_item_ = nullptr;

  // All buffers in the computation.
  std::vector<Buffer> buffers_;

  absl::flat_hash_map<const HloRematItem*,
                      absl::InlinedVector<OperandOverwrite, 1>>
      operand_overwrites_;

  // See IsPinnedByOverwrite.
  absl::flat_hash_set<const HloRematItem*> pinned_items_;

  // Size of a copy of 'buffer_id'. Nonzero even for parameters.
  int64_t SavedCopySize(BufferId buffer_id) const {
    const Buffer& buffer = buffers_.at(buffer_id);
    if (options_.host_memory_offload_config && buffer.shape.has_layout() &&
        buffer.shape.layout().memory_space() ==
            options_.host_memory_offload_config->host_memory_space) {
      return 0;
    }
    return buffer.size;
  }
};

MemoryUsageTracker::MemoryUsageTracker(
    const HloRematerialization::Options& options,
    const HloComputation* computation,
    const HloDataflowAnalysis& dataflow_analysis,
    const HloRematInstructionList& instruction_list,
    const absl::flat_hash_map<std::pair<int64_t, ShapeIndex>, int64_t>*
        value_overwriters,
    const absl::flat_hash_set<int64_t>* overwriter_ids)
    : options_(options),
      computation_(computation),
      instruction_list_(instruction_list) {
  HloValueSet live_out_values =
      dataflow_analysis.GetFlattenedValueSet(computation_->root_instruction());
  absl::flat_hash_set<const HloValue*> live_out_set(
      live_out_values.values().begin(), live_out_values.values().end());
  absl::flat_hash_map<const HloValue*, BufferId> value_to_buffer_id;
  for (auto* item = instruction_list_.first(); item != nullptr;
       item = instruction_list_.next(item)) {
    const HloInstruction* const instruction = item->instruction;
    for (const auto& [index, value_set] :
         dataflow_analysis.GetInstructionValueSet(instruction)) {
      if (value_set.values().size() != 1 ||
          value_set.GetUniqueValue().defining_instruction() != instruction) {
        continue;
      }
      const HloValue* value = &value_set.GetUniqueValue();
      Buffer* buffer;
      if (const HloValue* source_value = FindPassthroughSourceValue(
              instruction, value->index(), dataflow_analysis);
          source_value != nullptr) {
        // The instruction defines no new buffer at this index and instead
        // reuses the buffer of its operand.
        buffer = &buffers_.at(value_to_buffer_id.at(source_value));

        bool unused = false;
        UsesList passthrough_users =
            GetUsers(instruction_list_, value, dataflow_analysis, &unused);
        if (!passthrough_users.empty() ||
            (instruction->opcode() == HloOpcode::kWhile &&
             InstructionOperandUsesBuffer(instruction, 0, value->index(),
                                          dataflow_analysis))) {
          buffer->has_indirect_uses = true;
        }
        buffer->live_out = buffer->live_out || live_out_set.contains(value);

        // Add users of passthrough instruction to Buffer users.
        for (HloRematItemUse& user_item : passthrough_users) {
          auto existing_user_it =
              absl::c_find_if(buffer->users, [&](const HloRematItemUse& use) {
                return user_item.user == use.user;
              });
          if (existing_user_it == buffer->users.end()) {
            buffer->unfinished_user_count++;
            user_item.user->buffers_used.push_back(buffer->id);
            buffer->users.push_back(user_item);
          }
        }
      } else {
        buffer = &CreateBufferFromValue(value, dataflow_analysis,
                                        live_out_set.contains(value));
        item->buffers_defined.push_back(buffer->id);
        for (HloRematItemUse& user : buffer->users) {
          if (!absl::c_linear_search(user.user->buffers_used, buffer->id)) {
            user.user->buffers_used.push_back(buffer->id);
          }
        }
      }

      value_to_buffer_id[value] = buffer->id;
    }

    // Trace the output of each instruction. This is so that we can properly
    // track which outputs does GTEs have.
    HloValueSet flattened_values =
        dataflow_analysis.GetFlattenedValueSet(instruction);
    for (const HloValue* value : flattened_values.values()) {
      item->buffers_output.push_back(value_to_buffer_id.at(value));
    }
  }

  // Record operands whose buffer is overwritten later.
  if (value_overwriters != nullptr && !value_overwriters->empty()) {
    absl::flat_hash_map<int64_t, HloRematItem*> item_by_unique_id;
    item_by_unique_id.reserve(instruction_list_.size());
    for (auto* item = instruction_list_.first(); item != nullptr;
         item = instruction_list_.next(item)) {
      const int64_t id = item->instruction->unique_id();
      item_by_unique_id[id] = item;
      // Writers must not move. This includes in place updates of an operand,
      // which a recomputation would apply twice even after the operand is
      // rematerialized.
      if (overwriter_ids != nullptr && overwriter_ids->contains(id)) {
        pinned_items_.insert(item);
      }
    }
    for (auto* item = instruction_list_.first(); item != nullptr;
         item = instruction_list_.next(item)) {
      const HloInstruction* instruction = item->instruction;
      for (int64_t operand_number = 0;
           operand_number < instruction->operand_count(); ++operand_number) {
        const HloInstruction* operand = instruction->operand(operand_number);
        ShapeUtil::ForEachSubshape(
            operand->shape(),
            [&](const Shape& subshape, const ShapeIndex& index) {
              if (!subshape.IsArray()) {
                return;
              }
              auto overwriter =
                  value_overwriters->find({operand->unique_id(), index});
              if (overwriter == value_overwriters->end()) {
                return;
              }
              auto writer = item_by_unique_id.find(overwriter->second);
              if (writer != item_by_unique_id.end() && writer->second == item) {
                return;
              }
              if (instruction->opcode() == HloOpcode::kGetTupleElement) {
                if (index.front() == instruction->tuple_index()) {
                  pinned_items_.insert(item);
                  pinned_items_.insert(instruction_list_.GetItem(operand));
                }
                return;
              }
              // Skip operands that don't read the buffer, e.g. unused fusion
              // parameters.
              if (!InstructionOperandUsesBuffer(instruction, operand_number,
                                                index, dataflow_analysis)) {
                return;
              }
              pinned_items_.insert(instruction_list_.GetItem(operand));
              const HloValueSet& value_set =
                  dataflow_analysis.GetValueSet(operand, index);
              if (writer == item_by_unique_id.end() ||
                  value_set.values().size() != 1) {
                pinned_items_.insert(item);
                return;
              }
              auto buffer_id =
                  value_to_buffer_id.find(&value_set.GetUniqueValue());
              if (buffer_id == value_to_buffer_id.end() ||
                  !absl::c_any_of(buffers_.at(buffer_id->second).users,
                                  [&](const HloRematItemUse& use) {
                                    return use.user == item;
                                  })) {
                pinned_items_.insert(item);
                return;
              }
              auto& overwrites = operand_overwrites_[item];
              if (!absl::c_any_of(
                      overwrites, [&](const OperandOverwrite& existing) {
                        return existing.operand_number == operand_number &&
                               existing.buffer_id == buffer_id->second &&
                               existing.writer == writer->second;
                      })) {
                overwrites.push_back(
                    {operand_number, buffer_id->second, writer->second});
              }
            });
      }
    }
  }
  XLA_VLOG_LINES(10, ToString());
  DCHECK(Check());
}

void MemoryUsageTracker::CountAllocatedMemory(HloRematItem* item) {
  // All buffers defined by this instruction need memory.
  for (BufferId buffer_id : item->buffers_defined) {
    VLOG(3) << "  Buffer " << buffers_.at(buffer_id).ToString()
            << " is now live.";
    memory_usage_ += AllocatedSize(buffer_id);
  }
}

absl::Status MemoryUsageTracker::CountFreedMemory(HloRematItem* item) {
  for (BufferId buffer_id : item->buffers_used) {
    Buffer& buffer = buffers_.at(buffer_id);
    buffer.unfinished_user_count--;
    TF_RET_CHECK(buffer.unfinished_user_count >= 0)
        << buffer.ToString() << " has negative unfinished user count.";
    if (buffer.unfinished_user_count == 0) {
      // Buffer is now dead.
      VLOG(3) << "  " << buffer.ToString() << " is now dead.";
      memory_usage_ -= AllocatedSize(buffer_id);
      // The memory usage can become negative inside the computation as we can
      // free up the parameter space and reuse it for other tensors.
    }
  }

  // If any buffer defined by this instruction has no uses, then memory can be
  // reclaimed immediately.
  for (BufferId buffer_id : item->buffers_defined) {
    const Buffer& buffer = buffers_.at(buffer_id);
    if (buffer.unfinished_user_count == 0) {
      VLOG(3) << "  " << buffer.ToString() << " is immediately dead.";
      memory_usage_ -= AllocatedSize(buffer_id);
      // The memory usage can become negative inside the computation as we can
      // free up the parameter space and reuse it for other tensors.
    }
  }
  return absl::OkStatus();
}

absl::Status MemoryUsageTracker::BeginInstruction(HloRematItem* item) {
  const HloInstruction* instruction = item->instruction;
  VLOG(3) << "BeginInstruction " << instruction->name();
  TF_RET_CHECK(in_progress_item_ == nullptr);
  in_progress_item_ = item;

  item->placed = true;

  CountAllocatedMemory(item);

  // TODO(b/37686934): Elementwise instructions can share the buffer of a (dead)
  // operand. Account for this potential reuse here.

  VLOG(3) << "  memory usage = " << memory_usage_;
  VLOG(10) << ToString();

  if (VLOG_IS_ON(1)) {
    DCHECK(Check());
  }
  return absl::OkStatus();
}

absl::Status MemoryUsageTracker::EndInstruction() {
  TF_RET_CHECK(in_progress_item_ != nullptr);
  VLOG(3) << "EndInstruction " << in_progress_item_->instruction->name();

  ABSL_RETURN_IF_ERROR(CountFreedMemory(in_progress_item_));

  in_progress_item_ = nullptr;

  VLOG(3) << "  memory usage = " << memory_usage_;
  VLOG(10) << ToString();

  if (VLOG_IS_ON(1)) {
    DCHECK(Check());
  }
  return absl::OkStatus();
}

int64_t MemoryUsageTracker::MemoryReducedIfCompressed(
    const HloRematItem* item, const Shape& compact_shape) const {
  CHECK_NE(in_progress_item_, nullptr);
  if (!item->placed || item == in_progress_item_) {
    return 0;
  }

  int64_t memory_reduced = 0;

  // We only compress a single piece of an output at one time.
  CHECK_EQ(item->buffers_output.size(), 1);
  BufferId buffer_id = item->buffers_output[0];
  if (IsCurrentlyLive(buffer_id) && !IsInUse(buffer_id) &&
      IsInstructionCurrentlyLive(item)) {
    const Buffer& buffer = buffers_.at(buffer_id);
    memory_reduced += buffer.size;

    int64_t compact_shape_size =
        options_.hlo_cost_analysis.GetShapeSize(compact_shape);
    // Account for buffers that are compressed after instruction.
    memory_reduced -= compact_shape_size;
  }
  return memory_reduced;
}

bool MemoryUsageTracker::ExtendRecomputeBlock(const HloRematItem* item,
                                              BlockRematState* state) const {
  CHECK_NE(in_progress_item_, nullptr);
  if (!item->placed || item == in_progress_item_) {
    LOG(WARNING) << "Unplaced item or in progress item being checked for "
                    "rematerialization.";
    return false;
  }

  const HloInstruction* candidate = item->instruction;
  if (absl::c_any_of(
          candidate->control_successors(),
          [this](const HloInstruction* inst) { return IsPlaced(inst); })) {
    return false;
  }

  // An already overwritten operand is read from a copy saved before the
  // overwrite. Each item pays for its own copy.
  absl::InlinedVector<BufferId, 2> saved_buffers;
  for (const OperandOverwrite& overwrite : Overwrites(item, /*placed=*/true)) {
    const HloInstruction* operand =
        candidate->operand(overwrite.operand_number);
    // One array copy can't replace a tuple operand or other views of the
    // buffer, e.g. a bitcast.
    if (!operand->shape().IsArray() ||
        absl::c_any_of(buffers_.at(overwrite.buffer_id).users,
                       [&](const HloRematItemUse& use) {
                         return use.user == item &&
                                candidate->operand(use.operand_number) !=
                                    operand;
                       })) {
      return false;
    }
    if (!absl::c_linear_search(saved_buffers, overwrite.buffer_id)) {
      saved_buffers.push_back(overwrite.buffer_id);
      state->memory_reduced -= SavedCopySize(overwrite.buffer_id);
      state->zero_cost_move = false;
    }
  }

  for (BufferId buffer_id : item->buffers_defined) {
    const Buffer& buffer = buffers_.at(buffer_id);
    // Avoid rematerializing instructions with indirect uses as it is
    // difficult to reason about liveness after rematerializing the
    // instruction.
    // Avoid rematerializing instructions with live out buffers.
    // Avoid rematerializing buffers that are in nested tuples.
    // TODO(mpurohit): Check why live_out buffers are an issue here.
    if (buffer.has_indirect_uses || buffer.live_out ||
        buffer.index.size() > 1 || IsInUse(buffer_id)) {
      return false;
    }
    if (IsCurrentlyLive(buffer_id)) {
      state->memory_reduced += AllocatedSize(buffer_id);
    }
  }

  for (BufferId buffer_id : item->buffers_used) {
    if (!IsCurrentlyLive(buffer_id) &&
        !absl::c_linear_search(saved_buffers, buffer_id)) {
      HloRematItem* defining_instruction =
          buffers_.at(buffer_id).defining_instruction;
      if (!absl::c_linear_search(state->items, defining_instruction) &&
          !absl::c_linear_search(state->extended_dead_buffers, buffer_id)) {
        state->extended_dead_buffers.push_back(buffer_id);
        state->memory_reduced -= AllocatedSize(buffer_id);
      }
    }
  }

  if (state->zero_cost_move &&
      absl::c_any_of(candidate->users(), [this](const HloInstruction* inst) {
        return IsPlaced(inst);
      })) {
    state->zero_cost_move = false;
  }

  state->items.push_back(item);
  return true;
}

std::tuple<UsesList, UsesList> MemoryUsageTracker::GetPlacedAndUnplacedUsers(
    const UsesList& uses) const {
  UsesList placed_users, unplaced_users;
  for (const HloRematItemUse& use : uses) {
    if (use.user->placed) {
      DCHECK(IsFinished(use.user)) << use.user->instruction->name();
      placed_users.push_back(use);
    } else {
      unplaced_users.push_back(use);
    }
  }
  return {placed_users, unplaced_users};
}

void MemoryUsageTracker::ReplaceUsesInUsersOfBuffer(Buffer& buffer,
                                                    BufferId old_id) const {
  // Loop over the users of this buffer. For each of those users look at their
  // buffers used. If that buffer Id matches the passed in old_id, then replace
  // it with the Id of this current buffer.
  for (HloRematItemUse& use : buffer.users) {
    BufferIdList& buffers_used = use.user->buffers_used;
    absl::c_replace(buffers_used, old_id, buffer.id);
  }
}

absl::Status MemoryUsageTracker::AddCompressInstructions(
    HloRematItem* original_item, HloRematItem* compressed_item,
    HloRematItem* uncompressed_item) {
  CHECK(original_item->placed)
      << "Compressing instruction, but the original is not yet placed.";
  CHECK_EQ(original_item->buffers_output.size(), 1)
      << "Only compressing items which have a single output buffer";

  // Update the memory usage by replacing the old instruction with the new one.
  // Original buffer is now dead.
  memory_usage_ -= options_.hlo_cost_analysis.GetShapeSize(
      original_item->instruction->shape());
  // Compressed buffer is now alive.
  memory_usage_ += options_.hlo_cost_analysis.GetShapeSize(
      compressed_item->instruction->shape());

  // Update the original item's only output buffer.
  BufferId original_buffer_id = original_item->buffers_output[0];
  Buffer& original_buffer = buffers_.at(original_buffer_id);
  auto [placed_users, unplaced_users] =
      GetPlacedAndUnplacedUsers(original_buffer.users);
  // Update the list of users to only be placed_users.
  original_buffer.users = std::move(placed_users);
  // Update to reflect that all users are finished, since any user after this
  // point will be using the uncompressed version.
  original_buffer.unfinished_user_count = 0;
  // Add the new compression instruction as a user of the original instruction.
  original_buffer.users.push_back(
      HloRematItemUse{compressed_item, 0, std::nullopt});

  // We are reallocating the vector containing the buffers potentially,
  // invalidating the original_buffer reference, so copy the index that we need
  // across NewBuffer calls.
  ShapeIndex copied_index = original_buffer.index;

  // Create a new buffer which is the one that the new compress instruction will
  // define.
  Buffer& compressed_buffer = NewBuffer(
      compressed_item, compressed_item->instruction->shape(), copied_index,
      {HloRematItemUse{uncompressed_item, 0, std::nullopt}},
      /*live_out=*/false,
      /*has_indirect_uses=*/false);
  // Update the compress item to only use the output buffer of the original
  // item.
  compressed_item->buffers_used = original_item->buffers_output;
  // Update the compress item to define & output this newly created buffer.
  compressed_item->buffers_output = {compressed_buffer.id};
  compressed_item->buffers_defined.push_back(compressed_buffer.id);

  // Create a new buffer which is the one that the new uncompress instruction
  // will define.
  Buffer& uncompressed_buffer =
      NewBuffer(uncompressed_item, uncompressed_item->instruction->shape(),
                copied_index, std::move(unplaced_users), /*live_out=*/false,
                /*has_indirect_uses=*/false);
  // Update the uncompressed item to only use the output buffer of the compress
  // item.
  uncompressed_item->buffers_used = {compressed_item->buffers_output[0]};
  // Update the uncompressed item to define & output this newly created buffer.
  uncompressed_item->buffers_output = {uncompressed_buffer.id};
  uncompressed_item->buffers_defined = {uncompressed_buffer.id};

  // uncompressed_buffer inherited its users as the unplaced users of the
  // original instruction. In each of these uses, replace the use of the
  // original buffer with the newly created final buffer.
  ReplaceUsesInUsersOfBuffer(uncompressed_buffer, original_buffer_id);

  return absl::OkStatus();
}

absl::Status MemoryUsageTracker::AddRematerializedInstruction(
    HloRematItem* original_item, HloRematItem* remat_item,
    absl::Span<HloRematItem*> indirect_users) {
  VLOG(3) << "AddRematerializedInstruction: original_instruction = "
          << original_item->instruction->name()
          << ", remat_instruction = " << remat_item->instruction->name();

  TF_RET_CHECK(in_progress_item_ != nullptr);
  TF_RET_CHECK(original_item->placed) << original_item->instruction->name();
  TF_RET_CHECK(!remat_item->placed) << remat_item->instruction->name();

  // Construct the list of buffers used and defined by the rematerialization.
  remat_item->buffers_used = original_item->buffers_used;
  if (auto it = operand_overwrites_.find(original_item);
      it != operand_overwrites_.end()) {
    // Copy first: inserting may rehash and invalidate 'it'.
    auto overwrites = it->second;
    operand_overwrites_[remat_item] = std::move(overwrites);
  }

  // Account for the additional buffer uses created by the new rematerialization
  // instruction. Update memory usage if the rematerialization makes a dead
  // buffer live again.
  for (BufferId buffer_id : original_item->buffers_used) {
    Buffer& buffer = buffers_.at(buffer_id);
    if (buffer.unfinished_user_count == 0) {
      // Buffer used by this instruction was dead, now is alive.
      memory_usage_ += AllocatedSize(buffer.id);
    }
    buffer.unfinished_user_count++;
    absl::InlinedVector<HloRematItemUse, 2> filtered_users;
    std::copy_if(
        buffer.users.begin(), buffer.users.end(),
        std::back_inserter(filtered_users),
        [&](const HloRematItemUse& iu) { return iu.user == original_item; });
    for (HloRematItemUse& u : filtered_users) {
      buffer.users.push_back(
          HloRematItemUse{remat_item, u.operand_number, u.index});
    }
  }

  const absl::flat_hash_set<HloRematItem*> indirect_users_set(
      indirect_users.begin(), indirect_users.end());
  // Create a new set of Buffers defined by the new rematerialization
  // instruction. Update the internal data structures and memory use to account
  // for them.
  for (BufferId old_buffer_id : original_item->buffers_defined) {
    Buffer& old_buffer = buffers_.at(old_buffer_id);

    UsesList placed_users;
    UsesList unplaced_users;
    for (HloRematItemUse& user : old_buffer.users) {
      if (user.user->placed) {
        placed_users.push_back(user);
      } else {
        // We keep only the indirect users that are in the provided list.
        // We consider all the other dead and remove any buffer use they might
        // perform and remove it from the buffer user list.
        if (!IsSupportedIndirectUser(user.user->instruction) ||
            indirect_users_set.contains(user.user)) {
          unplaced_users.push_back(user);
        } else {
          CHECK(user.user->buffers_defined.empty())
              << "Buffers defined expected to be empty for use passthrough "
                 "instructions";
          user.user->buffers_output.clear();
          user.user->buffers_used.clear();
        }
      }
    }
    old_buffer.users = std::move(placed_users);
    old_buffer.unfinished_user_count = 0;

    // Buffer is now dead.
    memory_usage_ -= AllocatedSize(old_buffer.id);

    Buffer& new_buffer =
        RematerializeBuffer(old_buffer, remat_item, std::move(unplaced_users));

    remat_item->buffers_defined.push_back(new_buffer.id);
    remat_item->buffers_output.push_back(new_buffer.id);
    auto update_buffers = [old_buffer_id, new_buffer_id = new_buffer.id](
                              BufferIdList& to_update) {
      std::replace(to_update.begin(), to_update.end(), old_buffer_id,
                   new_buffer_id);
    };
    // Update users with the id of the new buffer.
    for (HloRematItemUse& user : new_buffer.users) {
      update_buffers(user.user->buffers_used);
      update_buffers(user.user->buffers_output);
    }
  }

  // Update the indirect users with the id of the new buffers.
  for (HloRematItem* indirect_user : indirect_users) {
    // Source of the buffers that are gonna be passthrough.
    const HloRematItem* source_item =
        instruction_list_.GetItem(indirect_user->instruction->operand(0));
    switch (indirect_user->instruction->opcode()) {
      case HloOpcode::kBitcast: {
        // If the source is another indirect user then copy the output
        // in the used and output lists of the bitcast as they don't define any
        // buffer.
        if (IsSupportedIndirectUser(source_item->instruction)) {
          indirect_user->buffers_used = source_item->buffers_output;
          indirect_user->buffers_output = source_item->buffers_output;
        } else {
          // If it's a real instruction producing a buffer then copy the defined
          // buffers into used and output.
          indirect_user->buffers_used = source_item->buffers_defined;
          indirect_user->buffers_output = source_item->buffers_defined;
        }
        break;
      }
      case HloOpcode::kGetTupleElement: {
        // GTEs just use the tuple buffer and output the buffer they actually
        // extract from the tuple.
        const HloGetTupleElementInstruction* gte =
            Cast<HloGetTupleElementInstruction>(indirect_user->instruction);
        for (BufferId buffer_id : source_item->buffers_defined) {
          const Buffer& def_buffer = buffers_.at(buffer_id);
          if (def_buffer.index == ShapeIndex{gte->tuple_index()}) {
            indirect_user->buffers_output.push_back(buffer_id);
          }
          // This is the tuple buffer.
          if (def_buffer.index.empty()) {
            indirect_user->buffers_used.push_back(buffer_id);
          }
        }
        break;
      }
      default: {
        LOG(FATAL) << "Unsupported indirect instruction with opcode "
                   << indirect_user->instruction->opcode();
        break;
      }
    }
    // Fixup buffer users for the indirect instructions. For GTEs is only the
    // tuple buffer, while for bitcast is the buffer they pass through.
    for (BufferId buffer_id : indirect_user->buffers_used) {
      Buffer& buffer = buffers_.at(buffer_id);
      buffer.unfinished_user_count++;
      buffer.users.push_back(HloRematItemUse{indirect_user, 0, std::nullopt});
    }
  }

  VLOG(3) << "  memory usage = " << memory_usage_;
  XLA_VLOG_LINES(10, ToString());

  DCHECK(Check());

  return absl::OkStatus();
}

absl::Status MemoryUsageTracker::AddHostOffloadCopyInstructions(
    HloRematItem* original_item, HloRematItem* copy_start_to_host_item,
    HloRematItem* copy_done_to_host_item,
    HloRematItem* copy_start_to_device_item,
    HloRematItem* copy_done_to_device_item) {
  CHECK_EQ(original_item->buffers_defined.size(), 1);

  // Split up the users of the original instruction into placed and unplaced.
  CHECK_EQ(original_item->buffers_output.size(), 1);
  BufferId original_buffer_id = original_item->buffers_output[0];
  Buffer& original_buffer = buffers_.at(original_buffer_id);
  auto [placed_users, unplaced_users] =
      GetPlacedAndUnplacedUsers(original_buffer.users);

  // Update the original item's buffer's users to be:
  //  1. The placed_users only.
  //  2. The newly created copy_start_to_host.
  original_buffer.users = std::move(placed_users);
  original_buffer.users.emplace_back(copy_start_to_host_item, 0, std::nullopt);
  // Set the only unfinished user as the newly created copy_to_host instruction.
  // We will later determine if that user is finished or not and update this
  // value if so.
  original_buffer.unfinished_user_count = 1;

  // Create new buffers for all of the newly created instructions.
  CHECK_EQ(copy_start_to_host_item->instruction->shape().tuple_shapes().size(),
           3)
      << "copy_start_to_host_item's shape is "
      << copy_start_to_host_item->instruction->shape().ToString();
  CHECK_EQ(
      copy_start_to_device_item->instruction->shape().tuple_shapes().size(), 3)
      << "copy_start_to_device_item's shape is "
      << copy_start_to_device_item->instruction->shape().ToString();

  // The first copy-start is a tuple of 3 elements: (host_buffer, device_buffer,
  // context). Since we're not tracking host memory, we'll only create buffers
  // for the other two.
  BufferId copy_start_to_host_device_buffer_id =
      NewBuffer(
          copy_start_to_host_item,
          copy_start_to_host_item->instruction->shape().tuple_shapes(1),
          ShapeIndex(),
          UsesList{HloRematItemUse{copy_done_to_host_item, 0, std::nullopt}},
          /*live_out=*/false, /*has_indirect_uses=*/false)
          .id;
  BufferId copy_start_to_host_context_buffer_id =
      NewBuffer(
          copy_start_to_host_item,
          copy_start_to_host_item->instruction->shape().tuple_shapes(2),
          ShapeIndex(),
          UsesList{HloRematItemUse{copy_done_to_host_item, 0, std::nullopt}},
          /*live_out=*/false, /*has_indirect_uses=*/false)
          .id;

  // The second copy-start is a tuple of 3 elements: (device_buffer,
  // host_buffer, context). Since we're not tracking host memory, we'll only
  // create buffers for the other two.
  BufferId copy_start_to_device_device_buffer_id =
      NewBuffer(
          copy_start_to_device_item,
          copy_start_to_device_item->instruction->shape().tuple_shapes(0),
          ShapeIndex(),
          UsesList{HloRematItemUse{copy_done_to_device_item, 0, std::nullopt}},
          /*live_out=*/false, /*has_indirect_uses=*/false)
          .id;
  BufferId copy_start_to_device_context_buffer_id =
      NewBuffer(
          copy_start_to_device_item,
          copy_start_to_device_item->instruction->shape().tuple_shapes(2),
          ShapeIndex(),
          UsesList{HloRematItemUse{copy_done_to_device_item, 0, std::nullopt}},
          /*live_out=*/false, /*has_indirect_uses=*/false)
          .id;

  // The final copy-done outputs the final device buffer that is the
  // rematerialized original buffer.
  BufferId copy_done_to_device_buffer_id =
      NewBuffer(copy_done_to_device_item,
                copy_done_to_device_item->instruction->shape(), ShapeIndex(),
                std::move(unplaced_users), /*live_out=*/false,
                /*has_indirect_uses=*/false)
          .id;

  // Update items of the newly created instructions to reference the newly
  // created buffers.
  copy_start_to_host_item->buffers_used = original_item->buffers_output;
  copy_start_to_host_item->buffers_output = {
      copy_start_to_host_device_buffer_id,
      copy_start_to_host_context_buffer_id};
  copy_start_to_host_item->buffers_defined = {
      copy_start_to_host_device_buffer_id,
      copy_start_to_host_context_buffer_id};

  copy_done_to_host_item->buffers_used =
      copy_start_to_host_item->buffers_output;
  // The only buffer that copy_done_to_host defines is a host buffer. Since
  // we're not tracking host memory, we're not going to bother with that buffer
  // for now.
  copy_done_to_host_item->buffers_output = {};
  copy_done_to_host_item->buffers_defined = {};

  copy_start_to_device_item->buffers_used =
      copy_done_to_host_item->buffers_output;
  copy_start_to_device_item->buffers_output = {
      copy_start_to_device_device_buffer_id,
      copy_start_to_device_context_buffer_id};
  copy_start_to_device_item->buffers_defined = {
      copy_start_to_device_device_buffer_id,
      copy_start_to_device_context_buffer_id};

  copy_done_to_device_item->buffers_used =
      copy_start_to_device_item->buffers_output;
  copy_done_to_device_item->buffers_output = {copy_done_to_device_buffer_id};
  copy_done_to_device_item->buffers_defined = {copy_done_to_device_buffer_id};

  Buffer& copy_done_to_device_buffer =
      buffers_.at(copy_done_to_device_buffer_id);
  ReplaceUsesInUsersOfBuffer(copy_done_to_device_buffer, original_buffer_id);

  // We know that the 4 newly created instructions are not in progress, so if
  // they're marked as placed, we can count the allocation and deallocation of
  // buffers. Calling these functions also does some user accounting. Since
  // these instructions have a strict order, if one isn't placed, the following
  // ones won't be either.
  if (copy_start_to_host_item->placed) {
    CountAllocatedMemory(copy_start_to_host_item);
    ABSL_RETURN_IF_ERROR(CountFreedMemory(copy_start_to_host_item));
    // This will account for the freed memory that is defined by the original
    // item.

    if (copy_done_to_host_item->placed) {
      CountAllocatedMemory(copy_done_to_host_item);
      ABSL_RETURN_IF_ERROR(CountFreedMemory(copy_done_to_host_item));

      if (copy_start_to_device_item->placed) {
        CountAllocatedMemory(copy_start_to_device_item);
        ABSL_RETURN_IF_ERROR(CountFreedMemory(copy_start_to_device_item));

        if (copy_done_to_device_item->placed) {
          CountAllocatedMemory(copy_done_to_device_item);
          ABSL_RETURN_IF_ERROR(CountFreedMemory(copy_done_to_device_item));
        }
      }
    }
  }

  return absl::OkStatus();
}

std::string MemoryUsageTracker::ToString() const {
  std::string output =
      absl::StrCat("MemoryUsageTracker for ", computation_->name(), "\n");
  absl::StrAppend(&output,
                  "Memory usage: ", HumanReadableNumBytes(memory_usage()), " (",
                  memory_usage(), " bytes)");
  for (auto* item = instruction_list_.first(); item != nullptr;
       item = instruction_list_.next(item)) {
    const HloInstruction* instruction = item->instruction;
    absl::string_view inprogress =
        item == in_progress_item_ ? " in-progress" : "";
    absl::string_view placed = item->placed ? " placed" : "";
    absl::StrAppend(&output, "  ", instruction->name(), inprogress, placed,
                    "\n    Defines:\n");
    for (BufferId buffer_id : item->buffers_defined) {
      const Buffer& buffer = buffers_[buffer_id];
      absl::string_view live = IsCurrentlyLive(buffer_id) ? " live" : "";
      absl::StrAppend(&output, "      ", buffer.ToString(), live, ", ",
                      buffer.unfinished_user_count, " unfinished uses\n");
    }
    absl::StrAppend(&output, "    Outputs:\n");
    for (BufferId buffer_id : item->buffers_output) {
      absl::StrAppend(&output, "      ", buffers_[buffer_id].ToString(), "\n");
    }
    absl::StrAppend(&output, "    Uses:\n");
    for (BufferId buffer_id : item->buffers_used) {
      absl::StrAppend(&output, "      ", buffers_[buffer_id].ToString(), "\n");
    }
  }
  return output;
}

absl::StatusOr<const Shape*> MemoryUsageTracker::GetCompactShape(
    const HloInstruction* hlo) {
  auto it = compact_shape_.find(hlo);
  if (it != compact_shape_.end()) {
    return &it->second;
  }
  const Shape& original_shape = hlo->shape();
  ABSL_ASSIGN_OR_RETURN(Shape min_shape,
                   options_.compact_shape_function(original_shape));
  return &compact_shape_.emplace(hlo, min_shape).first->second;
}

bool MemoryUsageTracker::Check() const {
  auto elements_are_unique = [](const BufferIdList& vec) {
    return vec.size() == std::set<BufferId>(vec.begin(), vec.end()).size();
  };

  // Verify buffers_defined per instruction.
  for (auto* instruction : computation_->instructions()) {
    const BufferIdList& defined_buffers =
        instruction_list_.GetItem(instruction)->buffers_defined;
    CHECK(elements_are_unique(defined_buffers))
        << "Instruction " << instruction->name()
        << " does not have unique defined buffers: "
        << absl::StrJoin(defined_buffers, ", ",
                         [this](std::string* out, BufferId buffer_id) {
                           absl::StrAppend(out,
                                           buffers_.at(buffer_id).ToString());
                         });

    for (const Buffer& buffer : buffers_) {
      if (buffer.defining_instruction->instruction == instruction) {
        CHECK(absl::c_linear_search(defined_buffers, buffer.id))
            << "Instruction " << instruction->name()
            << " defined buffers is missing: " << buffer.ToString();
      }
    }
  }

  // Verify buffers_used per instruction.
  for (auto* instruction : computation_->instructions()) {
    const BufferIdList& used_buffers =
        instruction_list_.GetItem(instruction)->buffers_used;
    CHECK(elements_are_unique(used_buffers))
        << "Instruction " << instruction->name()
        << " does not have unique used buffers: "
        << absl::StrJoin(used_buffers, ", ",
                         [this](std::string* out, BufferId buffer_id) {
                           absl::StrAppend(out,
                                           buffers_.at(buffer_id).ToString());
                         });
  }
  for (const Buffer& buffer : buffers_) {
    int64_t unfinished_uses = 0;
    absl::flat_hash_set<HloRematItem*> already_counted_user;
    for (const HloRematItemUse& user : buffer.users) {
      const BufferIdList& used_buffers = user.user->buffers_used;
      CHECK(absl::c_linear_search(used_buffers, buffer.id))
          << "Instruction " << user.user->instruction->name()
          << " used buffers is missing " << buffer.ToString();
      if (!IsFinished(user.user) &&
          already_counted_user.insert(user.user).second) {
        unfinished_uses++;
      }
    }
    CHECK_EQ(buffer.unfinished_user_count, unfinished_uses)
        << "Incorrect unplaced use count for " << buffer.ToString();
  }
  return true;
}

// Returns a block of up to min_block_size consecutive candidate instructions
// from instruction_list starting from start_item. Returns fewer than
// min_block_size instructions if the block of unplaced instructions starting
// from start_item is smaller than min_block_size.
std::vector<HloRematItem*> GetInitialBlock(
    const HloRematInstructionList& instruction_list,
    const MemoryUsageTracker& tracker, HloRematItem* start_item,
    int min_block_size) {
  std::vector<HloRematItem*> item_block;
  HloRematItem* curr_item = start_item;
  for (int i = 0; i < min_block_size; ++i) {
    if (curr_item == nullptr || !curr_item->placed ||
        tracker.IsInProgressItem(curr_item)) {
      break;
    }
    item_block.push_back(curr_item);
    curr_item = instruction_list.next(curr_item);
  }
  return item_block;
}

// Returns whether any instruction in 'block' is denylisted or
// non-rematerializable.
bool AnyDenylistedOrNonRematerializable(
    const std::vector<HloRematItem*>& block,
    absl::flat_hash_map<const HloInstruction*, bool>* rematerializable_map) {
  for (auto* item : block) {
    if (item->denylisted) {
      return true;
    }
    if (!CanBeRematerialized(item->instruction, rematerializable_map)) {
      return true;
    }
  }
  return false;
}

int64_t MemoryUsageTracker::BytesUsedByBuffers(
    const HloRematItem* item, bool only_count_unplaced_users) const {
  int64_t bytes_used_by_buffers = 0;
  for (const auto& buffer_id : item->buffers_defined) {
    VLOG(3) << "  buffer " << buffer_id << "'s users are "
            << absl::StrJoin(buffers_.at(buffer_id).users, ", ",
                             [](std::string* str, const auto& use) {
                               str->append(use.user->instruction->name());
                             });
    for (const auto& use : buffers_.at(buffer_id).users) {
      if (!only_count_unplaced_users || !use.user->placed) {
        // Found a non-placed user
        bytes_used_by_buffers += AllocatedSize(buffer_id);
        // Don't count uses of this buffer multiple times.
        break;
      }
    }
  }
  return bytes_used_by_buffers;
}

std::optional<int64_t> MemoryUsageTracker::GetCostOfCompression(
    const HloRematItem* candidate_item, int64_t memory_limit_bytes,
    int64_t peak_memory_bytes) {
  CHECK(candidate_item != nullptr);

  // Only consider compressing single output instruction.
  if (candidate_item->buffers_output.size() != 1) {
    // TODO(b/291824123): Currently only handling single output buffers.
    HloInstruction* candidate_instruction = candidate_item->instruction;
    VLOG(2) << "  " << candidate_instruction->name()
            << " has more than one output buffer; cannot offload to host.";
    return {};
  }

  const Buffer& output_buffer = buffers_.at(candidate_item->buffers_output[0]);
  if (!candidate_item->placed || candidate_item == in_progress_item_ ||
      output_buffer.live_out) {
    return {};
  }

  const Shape& original_shape = candidate_item->instruction->shape();
  if (!original_shape.IsArray()) {
    return {};
  }

  const Shape* compact_shape =
      GetCompactShape(candidate_item->instruction).value();
  const int64_t memory_reduced =
      MemoryReducedIfCompressed(candidate_item, *compact_shape);
  // Since the compressed and uncompressed buffers need to be alive
  // while performing the compression/uncompression, only perform
  // the compression if the sum of the two sizes is less than the
  // peak memory.
  const int64_t size = options_.hlo_cost_analysis.GetShapeSize(
      candidate_item->instruction->shape());
  const int64_t reduced_size =
      options_.hlo_cost_analysis.GetShapeSize(*compact_shape);
  // TODO(victorstone): I don't think this size check is right.
  if (memory_reduced > 0 && size + reduced_size < peak_memory_bytes) {
    return memory_limit_bytes / memory_reduced;
  } else {
    return {};
  }
}

std::optional<int64_t> MemoryUsageTracker::GetCostOfHostOffload(
    const HloRematItem* candidate_item, int64_t memory_limit_bytes) const {
  CHECK(candidate_item != nullptr);
  HloInstruction* candidate_instruction = candidate_item->instruction;

  VLOG(2)
      << "Considering host offload as an option for remat. looking at instr "
      << candidate_instruction->name();

  if (candidate_item->buffers_output.size() != 1) {
    // TODO(b/291824123): Currently only handling single output buffers.
    VLOG(2) << "  " << candidate_instruction->name()
            << " has more than one output buffer; cannot offload to host.";
    return {};
  }

  // TODO(b/291823800): Bitcasts and tuples complicate things. Skip for now.
  for (auto buffer_id : candidate_item->buffers_defined) {
    for (auto use : buffers_.at(buffer_id).users) {
      if (use.user->instruction->opcode() == HloOpcode::kBitcast) {
        VLOG(3) << "  " << candidate_item->instruction->name()
                << " has a user which is a bitcast instruction("
                << use.user->instruction->name()
                << "); cannot offload "
                   "to host.";
        return {};
      } else if (use.user->instruction->opcode() == HloOpcode::kTuple) {
        VLOG(3) << "  " << candidate_item->instruction->name()
                << " has a user which is a tuple instruction("
                << use.user->instruction->name()
                << "); cannot offload "
                   "to host.";
        return {};
      }
    }
  }

  const Buffer& output_buffer = buffers_.at(candidate_item->buffers_output[0]);
  // Conservatively skip buffers with indirect uses (e.g. through an
  // async-start): only direct users are rewired to the copy back to device.
  if (output_buffer.has_indirect_uses) {
    VLOG(2) << "  " << candidate_instruction->name()
            << " has indirect uses; cannot offload to host.";
    return {};
  }

  if (!candidate_item->placed || candidate_item == in_progress_item_ ||
      output_buffer.live_out) {
    VLOG(2) << "  " << candidate_instruction->name()
            << " is not yet placed, is in progress, or is \"live_out\"; cannot "
               "offload to host.";
    return {};
  }

  // If the current instruction uses this buffer, it doesn't make sense to
  // offload.
  const bool current_instruction_uses_this_item = [&]() {
    if (in_progress_item_ == nullptr) {
      // There is no current instruction.
      return false;
    }
    // Check if any of our output buffers' users are the current item.
    const auto& output_buffer_ids = candidate_item->buffers_output;
    for (const auto& output_buffer_id : output_buffer_ids) {
      const Buffer& output_buffer = buffers_.at(output_buffer_id);
      for (const auto& use : output_buffer.users) {
        if (use.user == in_progress_item_) {
          return true;
        }
      }
    }
    return false;
  }();
  if (current_instruction_uses_this_item) {
    VLOG(2) << "  " << candidate_instruction->name()
            << " is used by the current instruction in mem tracker ("
            << in_progress_item_->instruction->name()
            << "); cannot offload to host.";
    return {};
  }

  const int64_t bytes_used_by_buffers =
      BytesUsedByBuffers(candidate_item, /*only_count_unplaced_users=*/true);

  if (bytes_used_by_buffers == 0) {
    VLOG(2) << "  " << candidate_instruction->name()
            << " consumes no memory; no point in offloading.";
    return {};
  }

  // How much compute is between this candidate's last placed user and its first
  // non-placed user?
  const auto [placed_uses, unplaced_uses] =
      GetPlacedAndUnplacedUsers(output_buffer.users);
  const HloRematItem* last_placed_user = nullptr;
  const HloRematItem* first_unplaced_user = nullptr;
  for (const auto* item = instruction_list_.first(); item != nullptr;
       item = instruction_list_.next(item)) {
    if (absl::c_find_if(placed_uses, [&](const auto& use) {
          return use.user == item;
        }) != placed_uses.end()) {
      last_placed_user = item;
    }
    if (first_unplaced_user == nullptr &&
        absl::c_find_if(unplaced_uses, [&](const auto& use) {
          return use.user == item;
        }) != unplaced_uses.end()) {
      first_unplaced_user = item;
      break;
    }
  }

  if (last_placed_user == nullptr) {
    VLOG(3) << "  " << candidate_instruction->name()
            << " has no placed users, starting search at self.";
    last_placed_user = candidate_item;
  }
  CHECK(first_unplaced_user != nullptr)
      << "Didn't find any unplaced user for instruction \""
      << candidate_instruction->name()
      << "\". There must be a "
         "bug in how we calculate how much memory this item uses.";

  float time_spent_before_next_use = 0.0;
  for (auto* item = last_placed_user; item != first_unplaced_user;
       item = instruction_list_.next(item)) {
    time_spent_before_next_use += std::max(
        0.0f, options_.hlo_cost_analysis.optimal_seconds(*item->instruction));
  }

  if (time_spent_before_next_use <= 0.0) {
    // Instructions between take no time.
    return {};
  }

  const float time_spent_on_copies =
      bytes_used_by_buffers / options_.host_memory_offload_config
                                  ->bandwidth_to_host_bytes_per_second +
      bytes_used_by_buffers / options_.host_memory_offload_config
                                  ->bandwidth_from_host_bytes_per_second;
  if (time_spent_before_next_use < time_spent_on_copies) {
    // Host offload only considers cases where we can completely hide the copy
    // times. In this case, there is not enough compute time to hide offloading
    // and copying the data back in.
    return {};
  }
  VLOG(3) << "  " << candidate_instruction->name() << " has enough time ("
          << time_spent_before_next_use
          << ") between itself and next use. The memcpy out and back will take "
          << time_spent_on_copies << "s";
  // TODO(b/293323448): Properly calculate a cost; this cost metric is not
  // useful.
  return memory_limit_bytes / bytes_used_by_buffers;
}

std::tuple<std::vector<HloRematItem*>, RematStrategy, int>
MemoryUsageTracker::PickRematerializationCandidates(
    const HloRematInstructionList& instruction_list, int64_t memory_limit_bytes,
    absl::flat_hash_map<const HloInstruction*, bool>* rematerializable_map,
    int min_block_size, int max_block_size, int64_t peak_memory_bytes) {
  // Keep track of the cost of each rematerialization option.
  // This cost is defined as:
  //
  // memory_limit_bytes / memory_reduced
  //
  // The idea is to choose the operation that will save the most memory for
  // rematerialization and do not worry about how much the compute costs since
  // running out of memory is more harmful than taking longer to get the answer.
  std::vector<HloRematItem*> best_items;
  int64_t best_cost = std::numeric_limits<int64_t>::max();
  RematStrategy best_strategy;
  int effort = 0;
  VLOG(5) << "Picking candidate block with size in [" << min_block_size << ", "
          << max_block_size << "]";

  for (auto* start_item = instruction_list.first_skip_node();
       start_item != nullptr;
       start_item = instruction_list.next_skip_node(start_item)) {
    if (start_item->instruction->IsDead()) {
      // This should only happen in peak priority mode because it does not run a
      // DCE pass to remove dead instructions in between certain remat calls.
      continue;
    }
    std::vector<HloRematItem*> block =
        GetInitialBlock(instruction_list, *this, start_item, min_block_size);
    if (block.size() < min_block_size) {
      VLOG(5) << "No more blocks of size at least " << min_block_size;
      break;
    }

    // If any item in the starting block are denylisted or non-rematable, then
    // break and move on to next start_item (we can actually move to the last
    // invalid item in this block, but let's ignore that optimization for now).
    // In peak priority mode, the map includes all instructions that were
    // recomputed so far, except those exempted by
    // Options::remat_recomputed_instructions, to improve compilation time and
    // remat efficiency. Such optimization could be applied to other modes as
    // well.
    if (AnyDenylistedOrNonRematerializable(block, rematerializable_map) ||
        absl::c_any_of(block, [this](const HloRematItem* item) {
          return IsPinnedByOverwrite(item);
        })) {
      VLOG(5) << "Block contains denylisted or non-rematerializable items, "
                 "skipping.";
      continue;
    }

    // First, calculate the cost of compression rematerialization for this
    // instruction.
    if (options_.remat_mode_config.compress && block.size() == 1) {
      auto cost =
          GetCostOfCompression(block[0], memory_limit_bytes, peak_memory_bytes);
      ++effort;
      if (cost && *cost < best_cost) {
        VLOG(1) << "Found new best cost; from " << best_cost << " to " << *cost
                << " with strategy kCompress on block of size " << block.size();
        best_strategy.kind = RematStrategy::kCompress;
        // TODO(b/293323448): This `best_strategy.compact_shape` is already
        // computed inside GetCostOfCompression, should we get it from there? Or
        // is it ok to recompute?
        best_strategy.compact_shape =
            *GetCompactShape(block[0]->instruction).value();
        best_items = block;
        best_cost = *cost;
      }
    }

    // Second, calculate the cost of host offload rematerialization for this
    // instruction.
    if (options_.remat_mode_config.host_offload && block.size() == 1) {
      auto cost = GetCostOfHostOffload(block[0], memory_limit_bytes);
      ++effort;
      if (cost && *cost < best_cost) {
        VLOG(1) << "Found new best cost; from " << best_cost << " to " << *cost
                << " with strategy kHostOffload on block of size "
                << block.size();
        best_strategy.kind = RematStrategy::kHostOffload;
        best_items = block;
        best_cost = *cost;
      }
    }

    // Finally, calculate the cost of recompute rematerialization for this
    // instruction block. There is one difference between this rematerialization
    // strategy and the other two: recompute can rematerialize more than one
    // instruction at a time. Evaluate the cost of rematerializing the current
    // block, add the next instruction to the block, and then repeat until we
    // reach the configured max block size.
    if (!options_.remat_mode_config.recompute) {
      // Recompute is not enabled, nothing else to do for this block.
      continue;
    }

    BlockRematState block_state;
    bool valid_initial_block = true;
    for (const HloRematItem* item : block) {
      if (!ExtendRecomputeBlock(item, &block_state)) {
        valid_initial_block = false;
        break;
      }
    }
    if (!valid_initial_block) {
      ++effort;
      continue;
    }

    while (block.size() <= max_block_size) {
      ++effort;
      if (block_state.memory_reduced > 0) {
        int64_t cost = block_state.zero_cost_move
                           ? 0
                           : memory_limit_bytes / block_state.memory_reduced;
        if (cost < best_cost) {
          VLOG(1) << "Found new best cost; from " << best_cost << " to " << cost
                  << " with strategy kRecompute on block of size "
                  << block.size();
          best_strategy.kind = RematStrategy::kRecompute;
          best_items = block;
          best_cost = cost;
        }
      }

      if (block.size() == max_block_size) {
        break;
      }

      // Try to add the next instruction to this block to evaluate as a possibly
      // better candidate for rematerialization.
      auto* last_item = block.back();
      auto* next_item = instruction_list.next(last_item);
      if (next_item == nullptr || next_item->denylisted || !next_item->placed ||
          next_item == in_progress_item_ ||
          !CanBeRematerialized(next_item->instruction, rematerializable_map) ||
          IsPinnedByOverwrite(next_item) ||
          !ExtendRecomputeBlock(next_item, &block_state)) {
        break;
      }
      block.push_back(next_item);
    }
  }
  return {best_items, best_strategy, effort};
}

bool MemoryUsageTracker::HasUnplacedUsers(HloRematItem* item) const {
  for (BufferId buffer_id : item->buffers_defined) {
    const Buffer& buffer = buffers_.at(buffer_id);
    for (const HloRematItemUse& user : buffer.users) {
      if (!user.user->placed) {
        return true;
      }
    }
  }
  return false;
}

UsesList MemoryUsageTracker::GetItemUses(HloRematItem* item) const {
  UsesList combined_users;
  for (BufferId buffer_id : item->buffers_defined) {
    const Buffer& buffer = buffers_.at(buffer_id);
    for (const HloRematItemUse& user : buffer.users) {
      combined_users.push_back(user);
    }
  }
  return combined_users;
}

absl::InlinedVector<MemoryUsageTracker::OperandOverwrite, 1>
MemoryUsageTracker::Overwrites(const HloRematItem* item, bool placed) const {
  absl::InlinedVector<OperandOverwrite, 1> overwrites;
  if (auto it = operand_overwrites_.find(item);
      it != operand_overwrites_.end()) {
    absl::c_copy_if(it->second, std::back_inserter(overwrites),
                    [&](const OperandOverwrite& overwrite) {
                      return overwrite.writer->placed == placed;
                    });
  }
  return overwrites;
}

absl::Status MemoryUsageTracker::AddSavedCopy(HloRematItem* remat_item,
                                              BufferId buffer_id,
                                              HloRematItem* copy_item) {
  TF_RET_CHECK(copy_item->placed);
  TF_RET_CHECK(!remat_item->placed);
  auto& overwrites = operand_overwrites_[remat_item];
  overwrites.erase(std::remove_if(overwrites.begin(), overwrites.end(),
                                  [&](const OperandOverwrite& overwrite) {
                                    return overwrite.buffer_id == buffer_id;
                                  }),
                   overwrites.end());

  Buffer& buffer = buffers_.at(buffer_id);
  UsesList copy_uses;
  UsesList kept_uses;
  for (const HloRematItemUse& use : buffer.users) {
    if (use.user == remat_item) {
      copy_uses.push_back(
          HloRematItemUse{use.user, use.operand_number, std::nullopt});
    } else {
      kept_uses.push_back(use);
    }
  }
  TF_RET_CHECK(!copy_uses.empty()) << buffer.ToString();
  kept_uses.push_back(HloRematItemUse{copy_item, 0, std::nullopt});
  buffer.users = std::move(kept_uses);
  copy_item->buffers_used = {buffer_id};
  auto used_it = absl::c_find(remat_item->buffers_used, buffer_id);
  TF_RET_CHECK(used_it != remat_item->buffers_used.end());
  remat_item->buffers_used.erase(used_it);
  if (--buffer.unfinished_user_count == 0) {
    memory_usage_ -= AllocatedSize(buffer_id);
  }

  Buffer& copy_buffer =
      NewBuffer(copy_item, copy_item->instruction->shape(), ShapeIndex{},
                std::move(copy_uses), /*live_out=*/false,
                /*has_indirect_uses=*/false);
  copy_item->buffers_defined = {copy_buffer.id};
  copy_item->buffers_output = {copy_buffer.id};
  remat_item->buffers_used.push_back(copy_buffer.id);
  memory_usage_ += SavedCopySize(buffer_id);

  VLOG(3) << "  memory usage = " << memory_usage_;
  DCHECK(Check());
  return absl::OkStatus();
}

// Performs the rematerialization of all items in `best_items` and returns the
// number of net instructions added.
absl::StatusOr<int64_t> RematerializeInstructions(
    MemoryUsageTracker* memory_tracker, std::vector<HloRematItem*>* best_items,
    absl::flat_hash_set<const HloInstruction*>* remat_move_instructions,
    HloRematInstructionList* instruction_list, HloSchedule* schedule,
    HloRematerialization* rematerialization,
    absl::flat_hash_map<const HloInstruction*, bool>* rematerializable_map) {
  int64_t net_instructions_added = 0;
  // Rematerialize the block of instructions in the reverse order to account for
  // dependencies between instructions in best_items.
  for (int i = best_items->size() - 1; i >= 0; --i) {
    HloRematItem* best_item = (*best_items)[i];
    HloInstruction* best = best_item->instruction;
    if (best->parent() == nullptr) {
      continue;
    }
    HloComputation* computation = best->parent();

    // If the item to remat has no unplaced users, then skip the
    // rematerialization. Such an instruction can appear in best_items because
    // it is part of a good block, but does not itself add any benefit.
    if (!memory_tracker->HasUnplacedUsers(best_item)) {
      continue;
    }

    HloCloneContext context(computation->parent());
    HloInstruction* remat =
        computation->AddInstruction(best->Clone(/*suffix=*/"remat", &context));
    // Call the callback on the original and rematerialized instruction.
    ABSL_RETURN_IF_ERROR(rematerialization->on_rematerialized(best, remat));
    for (auto& cloned_computation_pair : context.cloned_computations()) {
      if (!schedule->is_computation_scheduled(cloned_computation_pair.first)) {
        continue;
      }
      HloInstructionSequence& sequence =
          schedule->GetOrCreateSequence(cloned_computation_pair.second);
      HloInstructionSequence& old_sequence =
          schedule->GetOrCreateSequence(cloned_computation_pair.first);
      for (HloInstruction* instr : old_sequence.instructions()) {
        sequence.push_back(instr);
      }
    }
    // Increment channel_id on channel instructions with a channel id.
    if (DynCast<HloChannelInstruction>(best) &&
        DynCast<HloChannelInstruction>(best)->channel_id()) {
      remat->set_channel_id(rematerialization->NextChannelId());
    }

    // Add control dependencies to the new operation.
    ABSL_RETURN_IF_ERROR(remat->CopyAllControlDepsFrom(best));

    HloRematItem* remat_item = instruction_list->CreateItem(remat);
    // Peak priority specific optimization. Any recomputed instruction
    // should not be rematerialized again. This is undone below if
    // Options::remat_recomputed_instructions exempts `remat`.
    if (rematerialization->remat_algorithm() == RematAlgorithm::kPeakPriority) {
      (*rematerializable_map)[remat] = false;
    }

    // Replace each remaining use of 'best' with the rematerialization.
    absl::InlinedVector<HloRematItem*, 4> indirect_users;
    absl::flat_hash_map<int64_t, HloInstruction*> gte_cache;
    for (auto& user : memory_tracker->GetItemUses(best_item)) {
      if (!memory_tracker->IsPlaced(user.user->instruction)) {
        VLOG(2) << "  Replacing use of " << best->name() << " in "
                << user.user->instruction->name() << " with " << remat->name();
        HloInstruction* remat_use = remat;
        HloInstruction* const user_operand =
            user.user->instruction->mutable_operand(user.operand_number);
        if (remat_use == user_operand) {
          continue;
        }
        // If the output of a multi-output fusion node is forwarded to one of
        // its users as is, all the element buffers are also treated as uses
        // by that user, which need to be skipped.
        if (user.index && remat_use->shape() != user_operand->shape()) {
          auto cached_gte = gte_cache.find(*user.index);
          if (cached_gte == gte_cache.end()) {
            remat_use = computation->AddInstruction(
                HloInstruction::CreateGetTupleElement(
                    ShapeUtil::GetTupleElementShape(remat_use->shape(),
                                                    *user.index),
                    remat_use, *user.index),
                /*new_name=*/"gte.remat");
            indirect_users.push_back(instruction_list->CreateItem(remat_use));
            gte_cache[*user.index] = remat_use;
          } else {
            remat_use = cached_gte->second;
          }
        }
        if (user_operand->shape() != remat_use->shape()) {
          remat_use = computation->AddInstruction(
              HloInstruction::CreateBitcast(user_operand->shape(), remat_use),
              /*new_name=*/"bitcast.remat");
          indirect_users.push_back(instruction_list->CreateItem(remat_use));
        }
        ABSL_RETURN_IF_ERROR(user.user->instruction->ReplaceOperandWith(
            user.operand_number, remat_use));
        // Peak priority specific optimization. The indirect users created
        // above for `remat` should not be rematerialized.
        if (remat_use != remat && rematerialization->remat_algorithm() ==
                                      RematAlgorithm::kPeakPriority) {
          (*rematerializable_map)[remat_use] = false;
        }
        ABSL_RETURN_IF_ERROR(
            rematerialization->on_rematerialized(user_operand, remat_use));
      }
    }

    // Account for the rematerialization in the memory tracker.
    ABSL_RETURN_IF_ERROR(memory_tracker->AddRematerializedInstruction(
        best_item, remat_item, absl::MakeSpan(indirect_users)));

    // Read already overwritten operands from a copy made before the overwrite.
    absl::InlinedVector<BufferId, 2> saved_buffers;
    for (const MemoryUsageTracker::OperandOverwrite& overwrite :
         memory_tracker->Overwrites(remat_item, /*placed=*/true)) {
      if (absl::c_linear_search(saved_buffers, overwrite.buffer_id)) {
        continue;
      }
      saved_buffers.push_back(overwrite.buffer_id);
      HloInstruction* operand =
          remat->mutable_operand(overwrite.operand_number);
      HloInstruction* copy = computation->AddInstruction(
          HloInstruction::CreateUnary(operand->shape(), HloOpcode::kCopy,
                                      operand),
          /*new_name=*/absl::StrCat(operand->name(), ".remat_saved"));
      copy->set_metadata(operand->metadata());
      ABSL_RETURN_IF_ERROR(
          copy->AddControlDependencyTo(overwrite.writer->instruction));
      ABSL_RETURN_IF_ERROR(operand->ReplaceUseWith(remat, copy));
      HloRematItem* copy_item = instruction_list->CreateItem(copy);
      copy_item->placed = true;
      instruction_list->InsertBeforeInstructions(copy_item, {overwrite.writer});
      instruction_list->Denylist(copy);
      (*rematerializable_map)[copy] = false;
      ABSL_RETURN_IF_ERROR(memory_tracker->AddSavedCopy(
          remat_item, overwrite.buffer_id, copy_item));
      ++net_instructions_added;
    }

    // Insert rematerialized instruction right before the earliest unplaced
    // use of the instruction *and* the earliest unplaced last use of any
    // operands of remat. Unplaced uses of the remat's operands are included
    // because we don't want to extend the live range of remat's operands as
    // this could increase memory usage.
    ItemList place_before;
    const absl::flat_hash_set<HloRematItem*> indirect_users_set(
        indirect_users.begin(), indirect_users.end());
    for (auto user : remat->users()) {
      if (!indirect_users_set.contains(instruction_list->GetItem(user))) {
        place_before.push_back(instruction_list->GetItem(user));
      }
    }
    for (auto* indirect_user : indirect_users) {
      for (auto user : indirect_user->instruction->users()) {
        if (!indirect_users_set.contains(instruction_list->GetItem(user))) {
          place_before.push_back(instruction_list->GetItem(user));
        }
      }
    }
    for (auto* operand : remat->operands()) {
      for (auto* operand_user : operand->users()) {
        if (operand_user != remat) {
          HloRematItem* operand_user_item =
              instruction_list->GetItem(operand_user);
          if (!operand_user_item->placed) {
            // If an operand is smaller than the remat instruction, placing
            // its last user first will reduce the peak memory usage in between
            // it and the remat instruction's user. This is because in that
            // interval you have to extend the live range of either the remat
            // instruction or the operand. Whichever is smaller will cause the
            // smallest the peak memory usage. This optimization is only applied
            // when using the peak priority rematerialization algorithm but can
            // be extended to other algorithms in the future.
            if (rematerialization->remat_algorithm() ==
                RematAlgorithm::kPeakPriority) {
              int64_t operand_size = memory_tracker->BytesUsedByBuffers(
                  instruction_list->GetItem(operand), false);
              int64_t remat_size =
                  memory_tracker->BytesUsedByBuffers(remat_item, false);
              if (operand_size < remat_size) {
                VLOG(2) << "Skipping operand_user: " << operand_user->name()
                        << " of operand: " << operand->name()
                        << " when choosing to place remat instruction before "
                           "it. Remat instruction: "
                        << remat->name()
                        << ", remat instruction size: " << remat_size
                        << ", operand size: " << operand_size;
                continue;
              }
            }
            place_before.push_back(operand_user_item);
          }
        }
      }
    }
    // Run before unplaced overwriters of an operand. The control edge also
    // places it before them below.
    for (const MemoryUsageTracker::OperandOverwrite& overwrite :
         memory_tracker->Overwrites(remat_item, /*placed=*/false)) {
      ABSL_RETURN_IF_ERROR(
          remat->AddControlDependencyTo(overwrite.writer->instruction));
    }
    // Insert rematerialized instruction before any of its successors to
    // preserve ordering regarding control dependency.
    for (auto successor : remat->control_successors()) {
      HloRematItem* successor_item = instruction_list->GetItem(successor);
      // Assert to make sure we never remat an operation with control
      // successor already placed.
      CHECK(!successor_item->placed) << successor_item->instruction->name();
      place_before.push_back(successor_item);
    }
    instruction_list->InsertBeforeInstructions(remat_item, place_before);

    for (auto* bitcast : indirect_users) {
      instruction_list->InsertBeforeInstructions(bitcast, place_before);
    }
    // For kAlwaysRemat, if the rematerialized instruction is dead then
    // rematerialization is essentially a move. We do not delete the instruction
    // immediately to avoid duplicate HloInstruction* values in pointer maps.
    // (See kPeakPriority below for the exception where immediate deletion is
    // required).
    if (UsesEmpty(best)) {
      VLOG(2) << best->name() << " is now dead";
      if (remat_move_instructions->contains(best)) {
        // Previously, 'best' was a rematerialization which killed the
        // instruction it was a copying of. Now 'remat' is a rematerialization
        // of 'best' and kills 'best'. Stop rematerializing this instruction
        // to avoid an infinite loop.
        instruction_list->Denylist(remat);
      }
      // Peak priority specific cleanup. If the source (best) instruction
      // is dead, we are forced to remove it from the computation immediately
      // before any other rematerialization occurs. Otherwise, the dead
      // instruction may influence instruction placement.
      // TODO(b/486858124): Generalize this to all strategies.
      if (rematerialization->remat_algorithm() ==
          RematAlgorithm::kPeakPriority) {
        ABSL_RETURN_IF_ERROR(RemoveDeadUserTree(best, computation));
      }
      remat_move_instructions->insert(remat);
      net_instructions_added += indirect_users.size();
    } else {
      net_instructions_added += indirect_users.size() + 1;
      // Unlike a move, this left `remat` with fewer uses than `best` had, so
      // it may be rematerialized again.
      if (memory_tracker->options().remat_recomputed_instructions) {
        rematerializable_map->erase(remat);
      }
    }
    for (auto* indirect_user : indirect_users) {
      instruction_list->Denylist(indirect_user->instruction);
    }
    if (best->parent() != nullptr &&
        (HloDataflowAnalysis::IsAsynchronousOperationStart(best->opcode()) ||
         HloDataflowAnalysis::IsAsynchronousOperationDone(best->opcode()))) {
      VLOG(2) << "The old instruction " << best->name()
              << " is an async op. Removing to maintain one start to one done "
                 "invariant to keep the HLO valid.";
      // We need to remove all control dependencies from best before removing it
      // from the computation.  Its control dependencies were previously copied
      // to the remat instruction.
      ABSL_RETURN_IF_ERROR(best->DropAllControlDeps());
      ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(best));
    }
  }
  return net_instructions_added;
}

// Performs rematerialization of `best_item` via the compression strategy.
// Returns the net number of instructions added.
absl::StatusOr<int64_t> CompressInstruction(
    MemoryUsageTracker* memory_tracker, HloRematItem* best_item,
    const Shape& compact_shape, HloRematInstructionList* instruction_list) {
  HloInstruction* best = best_item->instruction;
  VLOG(5) << "Transposing instruction " << best->name() << " (saving "
          << HumanReadableNumBytes(memory_tracker->MemoryReducedIfCompressed(
                 best_item, compact_shape))
          << ") to" << compact_shape.ToString(true);

  HloComputation* computation = best->parent();
  HloInstruction* compressed = computation->AddInstruction(
      HloInstruction::CreateUnary(compact_shape, HloOpcode::kCopy, best),
      /*new_name=*/absl::StrCat(best->name(), ".remat_compressed"));

  HloInstruction* uncompressed = computation->AddInstruction(
      HloInstruction::CreateUnary(best->shape(), HloOpcode::kCopy, compressed),
      /*new_name=*/absl::StrCat(best->name(), ".remat_uncompressed"));

  HloRematItem* compressed_item = instruction_list->CreateItem(compressed);
  compressed_item->placed = true;

  HloRematItem* uncompressed_item = instruction_list->CreateItem(uncompressed);

  // Replace each remaining use of 'best' with the uncompressed.
  std::vector<HloInstruction*> best_users_copy = best->users();
  for (HloInstruction* user : best_users_copy) {
    if (!memory_tracker->IsPlaced(user)) {
      VLOG(5) << "  Replacing use of " << best->name() << " in " << user->name()
              << " with " << uncompressed->name();
      ABSL_RETURN_IF_ERROR(best->ReplaceUseWith(user, uncompressed));
    }
  }

  // Account for the rematerialization in the memory tracker.
  ABSL_RETURN_IF_ERROR(memory_tracker->AddCompressInstructions(
      best_item, compressed_item, uncompressed_item));

  // Insert rematerialized instruction right before the earliest unplaced
  // use of the instruction.
  ItemList place_before;
  for (auto user : uncompressed->users()) {
    place_before.push_back(instruction_list->GetItem(user));
  }

  // Insert `compressed_item` after the latest placed user of `best` (or
  // immediately after `best` if it has no placed users) so that `best` and
  // `compressed` do not both remain live across all placed uses of `best`.
  ItemList place_after = {best_item};
  for (const HloRematItemUse& use : memory_tracker->GetItemUses(best_item)) {
    if (use.user != compressed_item && use.user->placed) {
      place_after.push_back(use.user);
    }
  }

  instruction_list->Denylist(compressed_item->instruction);
  instruction_list->Denylist(uncompressed_item->instruction);
  instruction_list->InsertBeforeInstructions(uncompressed_item, place_before);
  instruction_list->InsertAfterInstructions(compressed_item, place_after);

  // Net two instructions added.
  return 2;
}

// Performs rematerialization of `best_item` via the host offload strategy.
// Returns the net number of instructions added.
absl::StatusOr<int64_t> OffloadInstruction(
    MemoryUsageTracker* memory_tracker, HloRematItem* best_item,
    HloRematInstructionList* instruction_list) {
  HloInstruction* best_instruction = best_item->instruction;
  HloComputation* computation = best_instruction->parent();
  VLOG(2) << "Best_instruction's users: "
          << absl::StrJoin(best_instruction->users(), ", ",
                           [](std::string* str, const auto* x) {
                             return str->append(x->name());
                           });

  // Set up shapes for different memory locations.
  Shape instruction_shape_device = best_instruction->shape();
  Shape instruction_shape_host = best_instruction->shape();
  instruction_shape_host.mutable_layout()->set_memory_space(
      memory_tracker->options().host_memory_offload_config->host_memory_space);
  Shape context_shape = ShapeUtil::MakeShape(U32, {});

  // Create copy instructions to and from host memory.
  HloInstruction* copy_start_to_host =
      computation->AddInstruction(HloInstruction::CreateCopyStart(
          ShapeUtil::MakeTupleShape({instruction_shape_host,
                                     instruction_shape_device, context_shape}),
          best_instruction));
  HloInstruction* copy_done_to_host =
      computation->AddInstruction(HloInstruction::CreateUnary(
          instruction_shape_host, HloOpcode::kCopyDone, copy_start_to_host));

  HloInstruction* copy_start_to_device =
      computation->AddInstruction(HloInstruction::CreateCopyStart(
          ShapeUtil::MakeTupleShape({instruction_shape_device,
                                     instruction_shape_host, context_shape}),
          copy_done_to_host));
  HloInstruction* copy_done_to_device = computation->AddInstruction(
      HloInstruction::CreateUnary(instruction_shape_device,
                                  HloOpcode::kCopyDone, copy_start_to_device));
  VLOG(3) << "Created copy_start_to_host instr: "
          << copy_start_to_host->ToString();
  VLOG(3) << "Created copy_done_to_host instr: "
          << copy_done_to_host->ToString();
  VLOG(3) << "Created copy_start_to_device instr: "
          << copy_start_to_device->ToString();
  VLOG(3) << "Created copy_done_to_device instr: "
          << copy_done_to_device->ToString();

  // Update the HloCostAnalysis with the new instructions.
  ABSL_RETURN_IF_ERROR(
      copy_start_to_host->Visit(&memory_tracker->options().hlo_cost_analysis));
  ABSL_RETURN_IF_ERROR(
      copy_done_to_host->Visit(&memory_tracker->options().hlo_cost_analysis));
  ABSL_RETURN_IF_ERROR(copy_start_to_device->Visit(
      &memory_tracker->options().hlo_cost_analysis));
  ABSL_RETURN_IF_ERROR(
      copy_done_to_device->Visit(&memory_tracker->options().hlo_cost_analysis));

  // Create an HloRematItem for each instruction. These items will be inserted
  // into the HloRematInstructionList, which is essentially our schedule.
  HloRematItem* copy_start_to_host_item =
      instruction_list->CreateItem(copy_start_to_host);
  HloRematItem* copy_done_to_host_item =
      instruction_list->CreateItem(copy_done_to_host);
  HloRematItem* copy_start_to_device_item =
      instruction_list->CreateItem(copy_start_to_device);
  HloRematItem* copy_done_to_device_item =
      instruction_list->CreateItem(copy_done_to_device);

  // Add the newly created instructions to the deny list to prevent them from
  // becoming rematerialized later.
  instruction_list->Denylist(copy_start_to_host);
  instruction_list->Denylist(copy_done_to_host);
  instruction_list->Denylist(copy_start_to_device);
  instruction_list->Denylist(copy_done_to_device);

  HloRematItem* place_before{nullptr};
  // Find the first item that we need to place our final copy-done before. That
  // will be the first unplaced user of best_instruction.
  {
    ItemList place_before_list;
    for (auto user : best_instruction->users()) {
      if (user == copy_start_to_host) {
        // Skip the copy that we just added.
        continue;
      }
      auto item_of_user = instruction_list->GetItem(user);
      if (item_of_user->placed) {
        // Skip placed items.
        continue;
      }
      place_before_list.push_back(item_of_user);
    }
    CHECK(!place_before_list.empty()) << "Have nothing to place this before!";
    for (auto* item = instruction_list->first(); item != nullptr;
         item = instruction_list->next(item)) {
      if (absl::c_linear_search(place_before_list, item)) {
        place_before = item;
        break;
      }
    }
  }
  CHECK_NE(place_before, nullptr)
      << "Could not find an item to place this before.";

  // This function walks along the instruction list (schedule) and returns first
  // instruction which will be executed after `time_spent_on_copy` seconds of
  // compute has elapsed. Returns a result in the range [start_item, end_item).
  auto get_first_item_after_compute_time = [&](HloRematItem* start_item,
                                               HloRematItem* end_item,
                                               auto successor_func,
                                               float time_spent_on_copy) {
    // Do not count the computation time of the first item.
    // In the case of iterating forward in time, it is the output of this
    // item which we want to offload. In the case of iterating backward in
    // time, this buffer is a dependency of that start item.
    float time_so_far = 0.0;
    auto* current_item = start_item;
    // Walk the instruction list and accumulate the computation time.
    while (time_so_far < time_spent_on_copy) {
      auto next_item = successor_func(current_item);
      if (next_item == end_item) {
        // TODO(b/293323448): This is a bad thing, but not an error. Previously,
        // when evaluating whether or not to host offload this instruction we
        // checked how much compute there was between uses. We found that there
        // was enough total compute to cover the time required to copy the data
        // to the host and back. However, that check does not necessarily
        // guarantee that the compute is split in such a way that it will give
        // us enough compute to hide both copies in series. For example lets say
        // that the copies in total take this long:
        // | <-------------  Copies take this long --------------> |
        // Lets say the two copies take the same amount of time:
        // | <----- Copy to host -----> <---- Copy to device ----> |
        //
        // And you have a compute sequence that looks like this:
        // +-----------+ +-----------+   +-----------+ +-----------+
        // | Compute-1 | | Compute-2 |   | Compute-3 | | Compute-4 |
        // +-----------+ +-----------+   +-----------+ +-----------+
        // It would make sense to insert the copy-start/done instructions
        // as follows:
        // ^ Copy-start to host
        //          Copy-done to host ^
        //        Copy-start to device ^
        //                                     Copy-done to device ^
        //
        // However, if the compute sequence is not even, like this:
        // +-----------------------------------------+ +-----------+
        // |                Compute-1                | | Compute-2 |
        // +-----------------------------------------+ +-----------+
        // Then we would find enough compute to hide our copy on the forward
        // pass, but on the backward pass, there wouldn't be enough compute
        // remaining, even though we originally calculated that there was enough
        // total compute for the two copies.
        LOG(WARNING) << "Didn't find enough computation before end of window";
        break;
      }
      current_item = next_item;
      CHECK_NE(current_item, nullptr) << "current_item is null";
      CHECK_NE(current_item->instruction, nullptr)
          << "current_item's instruction is null";
      // TODO(b/293321321): HloCostAnalysis has no knowledge of any newly
      // rematerialized instructions via recompute or compression strategies.
      // This should be fixed.
      time_so_far += std::max(
          0.0f, memory_tracker->options().hlo_cost_analysis.optimal_seconds(
                    *current_item->instruction));
    }
    return current_item;
  };

  // Figure out how much time these copies will take.
  const int64_t bytes_used_by_buffers = memory_tracker->BytesUsedByBuffers(
      best_item, /*only_count_unplaced_users=*/false);
  const float copy_to_host_time_seconds =
      bytes_used_by_buffers /
      memory_tracker->options()
          .host_memory_offload_config->bandwidth_to_host_bytes_per_second;
  const float copy_from_host_time_seconds =
      bytes_used_by_buffers /
      memory_tracker->options()
          .host_memory_offload_config->bandwidth_from_host_bytes_per_second;
  VLOG(2) << "HloRematItem uses " << bytes_used_by_buffers << "B and will take "
          << copy_to_host_time_seconds << "s to copy to host and "
          << copy_from_host_time_seconds << "s to copy from host.";

  // Place the copy-start to host as early as possible.
  VLOG(2) << "Inserting " << copy_start_to_host_item->instruction->name()
          << " immediately after " << best_item->instruction->name();
  instruction_list->InsertAfterInstructions(copy_start_to_host_item,
                                            {best_item});

  // Place the copy-done to device as late as possible.
  VLOG(2) << "Inserting " << copy_done_to_device_item->instruction->name()
          << " immediately before " << place_before->instruction->name();
  instruction_list->InsertBeforeInstructions(copy_done_to_device_item,
                                             {place_before});

  // Place the first copy-done after enough runtime after the first copy-start
  // to hide the memory transfer.
  auto first_item_after_to_host_copy = get_first_item_after_compute_time(
      copy_start_to_host_item, copy_done_to_device_item,
      [&instruction_list](HloRematItem* item) {
        return instruction_list->next(item);
      },
      copy_to_host_time_seconds);
  VLOG(2) << "Inserting " << copy_done_to_host_item->instruction->name()
          << " immediately after "
          << first_item_after_to_host_copy->instruction->name();
  instruction_list->InsertAfterInstructions(copy_done_to_host_item,
                                            {first_item_after_to_host_copy});

  // Place the second copy-start early enough so that there is enough
  // runtime to hide the memory transfer before the second copy-done.
  auto first_item_before_from_host_copy = get_first_item_after_compute_time(
      copy_done_to_device_item, copy_done_to_host_item,
      [&instruction_list](HloRematItem* item) {
        return instruction_list->prev(item);
      },
      copy_from_host_time_seconds);
  VLOG(2) << "Inserting " << copy_start_to_device_item->instruction->name()
          << " immediately before "
          << first_item_before_from_host_copy->instruction->name();
  instruction_list->InsertBeforeInstructions(
      copy_start_to_device_item, {first_item_before_from_host_copy});

  // Once all of the items are in the proper place in the instruction list, mark
  // them as placed or not depending on which item is the current item in the
  // memory tracker.
  {
    auto item = instruction_list->first();
    while (item != nullptr) {
      if (item == copy_start_to_host_item || item == copy_done_to_host_item ||
          item == copy_start_to_device_item ||
          item == copy_done_to_device_item) {
        item->placed = true;
      } else if (memory_tracker->IsInProgressItem(item)) {
        // Our newly added items are defaulted as not placed, so breaking here
        // gives us our desired result.
        break;
      }
      item = instruction_list->next(item);
    }
  }

  // It is critical to only update the users after items have been marked as
  // placed, since we will only want to update non-placed items.

  // Replace uses of best_instruction with copy_done_to_device.
  // Note that items must be created before this point.
  std::vector<HloInstruction*> best_users_copy = best_instruction->users();
  for (HloInstruction* user : best_users_copy) {
    if (!memory_tracker->IsPlaced(user)) {
      VLOG(3) << "  Replacing use of " << best_instruction->name() << " in "
              << user->name() << " with " << copy_done_to_device->name();
      ABSL_RETURN_IF_ERROR(
          best_instruction->ReplaceUseWith(user, copy_done_to_device));
    } else {
      VLOG(3) << user->name() << " is placed, not going to update";
    }
  }

  // Finally, update the MemoryUsageTracker. This will update the tracking of
  // buffer creations and uses.
  ABSL_RETURN_IF_ERROR(memory_tracker->AddHostOffloadCopyInstructions(
      best_item, copy_start_to_host_item, copy_done_to_host_item,
      copy_start_to_device_item, copy_done_to_device_item));

  // Net four instructions added.
  return 4;
}

// A simple struct to encapsulate the number of instructions added during
// rematerialization.
struct InstructionsAdded {
  // Total count of instructions rematerialized.
  int remat_count;
  // Total count of instructions rematerialized minus number of original
  // instructions that are now dead.
  int net_instructions_added;
  // Amount of effort expended to find the instructions to rematerialize.
  int effort;
};

// Rematerializes the best block of instructions of size between min_block_size
// and max_block_size (both inclusive) if at least one candidate block of
// instructions can be found. Returns number of instructions rematerialized.
absl::StatusOr<InstructionsAdded> RematerializeBestBlock(
    int min_block_size, int max_block_size, MemoryUsageTracker* memory_tracker,
    HloRematInstructionList* instruction_list, HloSchedule* schedule,
    int64_t memory_limit_bytes,
    absl::flat_hash_map<const HloInstruction*, bool>* rematerializable_map,
    absl::flat_hash_set<const HloInstruction*>* remat_move_instructions,
    HloRematerialization* rematerialization) {
  CHECK(min_block_size > 0) << "Negative block size.";

  std::vector<HloRematItem*> best_items;
  RematStrategy best_strategy;
  int effort;
  std::tie(best_items, best_strategy, effort) =
      memory_tracker->PickRematerializationCandidates(
          *instruction_list, memory_limit_bytes, rematerializable_map,
          min_block_size, max_block_size,
          rematerialization->ComputationPeakMemory(
              memory_tracker->computation()));
  InstructionsAdded num_instructions_added;
  num_instructions_added.remat_count = best_items.size();
  num_instructions_added.effort = effort;
  if (best_items.empty()) {
    VLOG(5) << "No items found when trying to rematerializing block.";
    num_instructions_added.net_instructions_added = 0;
    return num_instructions_added;
  }

  if (best_strategy.kind == RematStrategy::kCompress) {
    CHECK(best_items.size() == 1)
        << "More than one instruction compressed simultaneously.";
    HloInstruction* best = best_items[0]->instruction;
    VLOG(1) << "Remat via compression: " << best->name() << " (saving "
            << HumanReadableNumBytes(memory_tracker->MemoryReducedIfCompressed(
                   best_items[0], best_strategy.compact_shape))
            << ")";

    ABSL_ASSIGN_OR_RETURN(
        num_instructions_added.net_instructions_added,
        CompressInstruction(memory_tracker, best_items[0],
                            best_strategy.compact_shape, instruction_list));

  } else if (best_strategy.kind == RematStrategy::kHostOffload) {
    CHECK_EQ(best_items.size(), 1)
        << "More than one buffer offloaded simultaneously.";
    VLOG(1) << "Remat via offload: " << best_items[0]->instruction->name();
    ABSL_ASSIGN_OR_RETURN(
        num_instructions_added.net_instructions_added,
        OffloadInstruction(memory_tracker, best_items[0], instruction_list));
    VLOG(4) << "Offload done, hlo computation:\n"
            << memory_tracker->computation()->ToString();
    VLOG(6) << "Memory tracker:\n" << memory_tracker->ToString();
  } else {
    CHECK_EQ(best_strategy.kind, RematStrategy::kRecompute)
        << "Expecting strategy to be Recompute";
    VLOG(1) << "Remat via recomputation: {"
            << absl::StrJoin(best_items, ", ",
                             [](std::string* out, HloRematItem* item) {
                               absl::StrAppend(out, item->instruction->name());
                             })
            << '}';
    ABSL_ASSIGN_OR_RETURN(num_instructions_added.net_instructions_added,
                     RematerializeInstructions(
                         memory_tracker, &best_items, remat_move_instructions,
                         instruction_list, schedule, rematerialization,
                         rematerializable_map));
  }

  rematerialization->on_block_rematerialized(
      num_instructions_added.remat_count);
  return num_instructions_added;
}
}  // namespace

absl::StatusOr<int64_t> HloRematerialization::ComputePeakMemory(
    const HloComputation* computation, const HloInstructionSequence& order,
    const absl::flat_hash_set<absl::string_view>& execution_threads) const {
  ABSL_ASSIGN_OR_RETURN(
      auto peak_memory_result,
      ComputePeakMemoryAndInstruction(computation, order, execution_threads));
  return peak_memory_result.memory_usage;
}

absl::StatusOr<HloRematerialization::MemoryUsageAndInstruction>
HloRematerialization::ComputePeakMemoryAndInstruction(
    const HloComputation* computation, const HloInstructionSequence& order,
    const absl::flat_hash_set<absl::string_view>& execution_threads) const {
  HloRematInstructionList instruction_list(order);
  MemoryUsageTracker tracker(options_, computation, *dataflow_analysis_,
                             instruction_list);
  int64_t peak_memory = tracker.memory_usage();
  const HloInstruction* peak_instruction =
      instruction_list.first() == nullptr
          ? nullptr
          : instruction_list.first()->instruction;
  for (auto* item = instruction_list.first(); item != nullptr;
       item = instruction_list.next(item)) {
    const HloInstruction* instruction = item->instruction;
    ABSL_RETURN_IF_ERROR(tracker.BeginInstruction(item));
    ABSL_ASSIGN_OR_RETURN(int64_t callee_usage, CalledComputationsMemoryUsage(
                                               instruction, execution_threads));
    int64_t memory_at_instruction = tracker.memory_usage() + callee_usage;
    if (memory_at_instruction > peak_memory) {
      peak_memory = memory_at_instruction;
      peak_instruction = instruction;
    }
    ABSL_RETURN_IF_ERROR(tracker.EndInstruction());
  }
  VLOG(1) << "Peak memory for " << computation->name() << ": "
          << HumanReadableNumBytes(peak_memory);
  return HloRematerialization::MemoryUsageAndInstruction(
      {peak_memory, peak_instruction});
}

absl::StatusOr<int64_t> HloRematerialization::CalledComputationsMemoryUsage(
    const HloInstruction* instruction,
    const absl::flat_hash_set<absl::string_view>& execution_threads) const {
  const CallSite* callsite =
      call_graph_->GetNode(instruction->parent()).GetCallSite(instruction);
  if (callsite == nullptr || callsite->context() == CallContext::kEmbedded) {
    return 0;
  }
  int64_t callee_usage = 0;
  for (const HloComputation* computation : callsite->called_computations()) {
    if (!HloInstruction::IsThreadIncluded(computation->execution_thread(),
                                          execution_threads)) {
      continue;
    }
    if (auto it = computation_peak_memory_.find(computation);
        it != computation_peak_memory_.end()) {
      callee_usage += it->second;
    }
  }
  return callee_usage;
}

absl::StatusOr<HloRematerialization::MemoryUsageAndInstruction>
HloRematerialization::UpdateScheduleFromSequence(
    HloComputation* computation, HloSchedule* schedule,
    const HloInstructionSequence& sequence,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  schedule->set_sequence(computation, sequence);

  // TODO(b/398843357): This is expensive and we shouldn't need to recompute
  // the dataflow_analysis_ after rematerializing each computation. Recompute
  // dataflow_analysis_ since the older analysis does not include
  // rematerialized instructions.
  ABSL_RETURN_IF_ERROR(UpdateDataflowAnalysis(computation->parent()));
  ABSL_ASSIGN_OR_RETURN(
      MemoryUsageAndInstruction peak_memory_result,
      ComputePeakMemoryAndInstruction(
          computation, schedule->sequence(computation), execution_threads));
  computation_peak_memory_[computation] = peak_memory_result.memory_usage;

  return peak_memory_result;
}

absl::Status HloRematerialization::UpdateDataflowAnalysis(HloModule* module) {
  if (dataflow_analysis_ == nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        dataflow_analysis_,
        HloDataflowAnalysis::Run(
            *module, /*ssa_form=*/false,
            /*bitcast_defines_value=*/false,
            /*execution_threads=*/{},
            /*propagate_through_calls=*/false,
            /*precompute_uses=*/[](const HloValue&) { return true; },
            /*propagate_through_control_flow=*/false));
  }
  return absl::OkStatus();
}

void HloRematerialization::SetDataflowAnalysisStale() {
  dataflow_analysis_ = nullptr;
}

absl::Status HloRematerialization::ComputeValueOverwriters(
    const HloModule* module) {
  if (value_overwriters_computed_) {
    return absl::OkStatus();
  }
  value_overwriters_computed_ = true;
  if (options_.alias_info == nullptr) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                   HloAliasAnalysis::Run(module, options_.alias_info));
  absl::flat_hash_map<const HloInstruction*, int64_t> position;
  for (const HloComputation* computation : module->computations()) {
    if (!module->schedule().is_computation_scheduled(computation)) {
      continue;
    }
    int64_t i = 0;
    for (const HloInstruction* instruction :
         module->schedule().sequence(computation).instructions()) {
      position[instruction] = i++;
    }
  }
  const CallGraph& call_graph =
      alias_analysis->dataflow_analysis().call_graph();
  for (const HloBuffer& buffer : alias_analysis->buffers()) {
    if (buffer.values().size() < 2 || !buffer.values()[0]->shape().IsArray()) {
      continue;
    }
    // Order the buffer's values within each scheduled computation by the
    // earliest instruction where the value appears or is written in a callee.
    struct ValueInComputation {
      int64_t computation_id;
      int64_t value_id;
      int64_t position;
      const HloInstruction* instruction;
      const HloValue* value;
    };
    std::vector<ValueInComputation> entries;
    auto record = [&](const HloInstruction* instruction,
                      const HloValue* value) {
      if (auto it = position.find(instruction); it != position.end()) {
        entries.push_back({instruction->parent()->unique_id(), value->id(),
                           it->second, instruction, value});
      }
    };
    for (const HloValue* value : buffer.values()) {
      for (const HloPosition& pos : value->positions()) {
        record(pos.instruction, value);
      }
      absl::InlinedVector<const HloComputation*, 4> worklist = {
          value->defining_instruction()->parent()};
      absl::InlinedVector<const HloComputation*, 4> seen = worklist;
      while (!worklist.empty()) {
        const HloComputation* comp = worklist.back();
        worklist.pop_back();
        for (const CallSite& callsite :
             call_graph.GetNode(comp).caller_callsites()) {
          if (callsite.context() != CallContext::kControlFlow) {
            continue;
          }
          record(callsite.instruction(), value);
          const HloComputation* caller = callsite.instruction()->parent();
          if (!absl::c_linear_search(seen, caller)) {
            seen.push_back(caller);
            worklist.push_back(caller);
          }
        }
      }
    }
    absl::c_sort(entries,
                 [](const ValueInComputation& a, const ValueInComputation& b) {
                   return std::tie(a.computation_id, a.value_id, a.position) <
                          std::tie(b.computation_id, b.value_id, b.position);
                 });
    entries.erase(std::unique(entries.begin(), entries.end(),
                              [](const ValueInComputation& a,
                                 const ValueInComputation& b) {
                                return a.computation_id == b.computation_id &&
                                       a.value_id == b.value_id;
                              }),
                  entries.end());
    absl::c_sort(entries,
                 [](const ValueInComputation& a, const ValueInComputation& b) {
                   return std::tie(a.computation_id, a.position, a.value_id) <
                          std::tie(b.computation_id, b.position, b.value_id);
                 });
    for (size_t i = 0; i < entries.size(); ++i) {
      size_t next = i + 1;
      while (next < entries.size() &&
             entries[next].computation_id == entries[i].computation_id &&
             entries[next].position == entries[i].position) {
        ++next;
      }
      if (next == entries.size() ||
          entries[next].computation_id != entries[i].computation_id) {
        continue;
      }
      const HloInstruction* writer = entries[next].instruction;
      for (const HloPosition& pos : entries[i].value->positions()) {
        if (pos.instruction->parent() != writer->parent()) {
          continue;
        }
        auto pos_it = position.find(pos.instruction);
        if (pos_it != position.end() &&
            pos_it->second < entries[next].position) {
          value_overwriters_.try_emplace(
              {pos.instruction->unique_id(), pos.index}, writer->unique_id());
          overwriter_ids_.insert(writer->unique_id());
        }
      }
    }
  }
  VLOG(2) << "Rematerialization respects " << value_overwriters_.size()
          << " positions of overwritten values.";
  return absl::OkStatus();
}

absl::StatusOr<bool>
HloRematerialization::RematerializeCalledComputationsPeakPriority(
    const CallSite* callsite, int64_t memory_tracker_memory_usage,
    HloSchedule* schedule, int64_t memory_limit_bytes, int64_t min_remat_size,
    int64_t cost_estimate_memory_limit_bytes,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool module_changed_in_this_pass = false;
  for (HloComputation* called_computation : callsite->called_computations()) {
    if (!rematerialized_computations_.contains(called_computation) &&
        HloInstruction::IsThreadIncluded(called_computation->execution_thread(),
                                         execution_threads)) {
      // Memory limit for the subcomputation is the memory limit less the
      // amount of memory used at this point in the computation.
      int64_t subcomputation_memory_limit_bytes = std::max<int64_t>(
          0, memory_limit_bytes - memory_tracker_memory_usage);

      ABSL_ASSIGN_OR_RETURN(
          bool subcomputation_changed,
          RematerializeComputationPeakPriority(
              called_computation, schedule, subcomputation_memory_limit_bytes,
              min_remat_size, execution_threads));
      module_changed_in_this_pass |= subcomputation_changed;
    }
  }
  return module_changed_in_this_pass;
}

// Rematerializes the given peak memory instruction until the peak memory is
// reduced or the effort is exhausted. Returns whether the module was changed.
absl::StatusOr<HloRematerialization::RematerializationStepResult>
RematPeakAggressively(
    const HloInstruction* peak_instruction,
    HloRematerialization::RematerializationStateData& state,
    HloRematerialization* remat, MemoryUsageTracker& memory_tracker,
    int64_t callee_usage, int64_t peak_memory_during_remat,
    int64_t memory_limit_bytes,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Initialize max_block_size to 1 so that only
  // single instruction rematerialization is considered first.
  bool module_changed_in_this_pass = false;
  int max_block_size = 1;
  int net_instructions_added = 0;
  int remat_count = 0;
  // Rematerialize until the peak usage is brought down.
  while (memory_tracker.memory_usage() + callee_usage >=
         peak_memory_during_remat) {
    VLOG(2) << "Highest peak memory at instruction " << peak_instruction->name()
            << ", using "
            << HumanReadableNumBytes(memory_tracker.memory_usage() +
                                     callee_usage)
            << " (peak memory "
            << HumanReadableNumBytes(peak_memory_during_remat) << ") "
            << ", limit is " << HumanReadableNumBytes(memory_limit_bytes);

    ABSL_ASSIGN_OR_RETURN(
        InstructionsAdded instructions_added,
        RematerializeBestBlock(
            /*min_block_size=*/1, max_block_size, &memory_tracker,
            state.instruction_list, state.schedule,
            state.cost_estimate_memory_limit_bytes, state.rematerializable_map,
            state.remat_move_instructions, remat));
    net_instructions_added += instructions_added.net_instructions_added;
    remat_count += instructions_added.remat_count;
    if (instructions_added.net_instructions_added > 0) {
      VLOG(1) << "memory_usage after rematerialization = "
              << HumanReadableNumBytes(memory_tracker.memory_usage());
      VLOG(1) << "net_instructions_added = "
              << instructions_added.net_instructions_added
              << " remat_count = " << instructions_added.remat_count;
    }
    if (instructions_added.remat_count == 0) {
      // Unable to find a block to rematerialize.
      // Consider doubling the block size.
      max_block_size = 2 * max_block_size;
      VLOG(3) << "Unable to find a block to rematerialize, increasing "
                 "block size to "
              << max_block_size;
    }
    if (instructions_added.remat_count > 0) {
      VLOG(2) << "Instructions were rematerialized";
      // Found a valid block. Reset to start looking for single
      // instructions again.
      remat->UpdateMaxRematerializedBlockSize(max_block_size);
      module_changed_in_this_pass = true;
      max_block_size = 1;
    }
    if (max_block_size > remat->GetBlockSizeLimit()) {
      VLOG(2) << "Block size limit reached. Block size = " << max_block_size;
      break;
    }
  }
  return HloRematerialization::RematerializationStepResult{
      module_changed_in_this_pass,
      net_instructions_added,
      remat_count,
  };
}

absl::StatusOr<HloRematerialization::RematSubpassResult>
HloRematerialization::PeakPrioritySubPass(
    const HloInstruction* peak_memory_instruction,
    HloRematerialization::RematerializationStateData& state,
    HloComputation* computation, const CallGraphNode& call_graph_node,
    int64_t min_remat_size, int64_t peak_memory_during_remat,
    int64_t memory_limit_bytes,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  VLOG(3) << "Creating memory tracker for rematerialization on "
          << computation->name() << " instruction list size "
          << state.instruction_list->size();
  ABSL_RETURN_IF_ERROR(UpdateDataflowAnalysis(computation->parent()));
  ABSL_RETURN_IF_ERROR(ComputeValueOverwriters(computation->parent()));
  MemoryUsageTracker memory_tracker(options_, computation, *dataflow_analysis_,
                                    *state.instruction_list,
                                    &value_overwriters_, &overwriter_ids_);
  state.instruction_list->PromoteNodesToSkip([&](HloRematItem* item) {
    return memory_tracker.AllocatedSize(item) >= min_remat_size;
  });
  bool module_changed_in_this_subpass = false;

  // The peak memory of the computation at any point in the instruction
  // sequence.
  int64_t peak_memory = memory_tracker.memory_usage();

  // Total count of instructions rematerialized.
  int64_t remat_count = 0;
  // Total count of clones created minus number of original rematerialized
  // instructions which are dead.
  int64_t net_instructions_added = 0;

  // Iterate through all instructions in the sequence. At each instruction
  // (program point) if the total peak memory of the module exceeds the memory
  // limit then rematerialize the computation called by the instruction.
  int64_t instruction_index = 0;

  for (HloRematItem* item = state.instruction_list->first(); item != nullptr;
       item = state.instruction_list->next(item)) {
    const HloInstruction* instruction = item->instruction;
    if (instruction->IsDead()) {
      VLOG(3) << "Instruction is dead: " << instruction->name();
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(int64_t callee_usage, CalledComputationsMemoryUsage(
                                               instruction, execution_threads));
    ABSL_RETURN_IF_ERROR(memory_tracker.BeginInstruction(item));

    VLOG(2) << "Program point at " << instruction->name()
            << ", memory usage = " << memory_tracker.memory_usage()
            << ", callee usage = " << callee_usage << ", [" << instruction_index
            << "/" << state.instruction_list->size() << "]";
    ++instruction_index;

    // Only trigger rematerialization at peak memory instruction
    if (peak_memory_instruction == instruction) {
      // Rematerialize until the peak usage is brought down.
      ABSL_ASSIGN_OR_RETURN(
          HloRematerialization::RematerializationStepResult remat_step_result,
          RematPeakAggressively(instruction, state, this, memory_tracker,
                                callee_usage, peak_memory_during_remat,
                                memory_limit_bytes, execution_threads));
      remat_count += remat_step_result.remat_instructions_count;
      net_instructions_added += remat_step_result.net_instructions_added;
      module_changed_in_this_subpass |= remat_step_result.module_changed;
      VLOG(2) << "Remat was "
              << (remat_step_result.module_changed ? "able" : "not able")
              << " to rematerialize the peak memory instant";
    }
    VLOG(2) << "Finished block rematerialization, peak memory = "
            << HumanReadableNumBytes(peak_memory_during_remat)
            << " with peak memory at instruction "
            << peak_memory_instruction->name();
    const CallSite* callsite = call_graph_node.GetCallSite(instruction);
    if (callsite != nullptr &&
        callsite->context() == CallContext::kControlFlow &&
        memory_tracker.memory_usage() + callee_usage > memory_limit_bytes) {
      // Memory usage exceeds the limit. Try to rematerialize any
      // subcomputation(s) that this instruction calls.
      VLOG(1) << "Memory usage still over the limit ("
              << (memory_tracker.memory_usage() + callee_usage) << " > "
              << memory_limit_bytes
              << "). Rematerializing computations called by "
              << instruction->name();

      ABSL_ASSIGN_OR_RETURN(
          bool callee_usage_changed_sub_module,
          RematerializeCalledComputationsPeakPriority(
              callsite, memory_tracker.memory_usage(), state.schedule,
              memory_limit_bytes, min_remat_size,
              state.cost_estimate_memory_limit_bytes, execution_threads));
      module_changed_in_this_subpass |= callee_usage_changed_sub_module;

      // Recompute callee usage to account for any rematerialization performed
      // in the callee computations.
      ABSL_ASSIGN_OR_RETURN(callee_usage, CalledComputationsMemoryUsage(
                                         instruction, execution_threads));
    }

    peak_memory = std::max<int64_t>(
        peak_memory, memory_tracker.memory_usage() + callee_usage);
    VLOG(2) << "peak memory usage = " << HumanReadableNumBytes(peak_memory);

    ABSL_RETURN_IF_ERROR(memory_tracker.EndInstruction());
    if (module_changed_in_this_subpass) {
      VLOG(2) << "Rematerialization successful, breaking.";
      break;
    }
  }

  if (module_changed_in_this_subpass) {
    VLOG(2) << "Module changed in this pass, updating peak memory stats.";
    HloRematerialization::MemoryUsageAndInstruction
        new_peak_memory_and_instruction;
    ABSL_ASSIGN_OR_RETURN(
        new_peak_memory_and_instruction,
        PeakPriorityUpdateVariables(*state.instruction_list, computation,
                                    state.schedule, execution_threads));
    VLOG(3) << "Updating peak_memory_during_remat, OLD: "
            << peak_memory_during_remat
            << " NEW: " << new_peak_memory_and_instruction.memory_usage;
    VLOG(3) << "Updating peak_memory_instruction, OLD: "
            << peak_memory_instruction->name()
            << " NEW: " << new_peak_memory_and_instruction.instruction->name();
    peak_memory_during_remat = new_peak_memory_and_instruction.memory_usage;
    peak_memory_instruction = new_peak_memory_and_instruction.instruction;
  } else {
    VLOG(2)
        << "No instructions were rematerialized, stopping remat inner loop, "
           "peak memory = "
        << HumanReadableNumBytes(peak_memory_during_remat);
  }

  bool over_memory_limit = peak_memory_during_remat > memory_limit_bytes;

  VLOG(1) << "In computation " << computation->name() << " rematerialized "
          << remat_count << " instructions; " << net_instructions_added
          << " net instructions added";
  VLOG(1) << "  peak memory usage now "
          << HumanReadableNumBytes(peak_memory_during_remat) << " (was "
          << HumanReadableNumBytes(peak_memory) << ")";
  VLOG(2) << "Should stop remat of computation: "
          << (!over_memory_limit || !module_changed_in_this_subpass)
          << "(peak memory_during_remat = " << peak_memory_during_remat
          << ", memory_limit_bytes = " << memory_limit_bytes
          << ", changed = " << module_changed_in_this_subpass << ")";

  // Update peak memory used by computation.
  computation_peak_memory_[computation] = peak_memory_during_remat;
  RematSubpassResult remat_subpass_result{
      .status = RematSubpassStatus::kUnchanged,
      .peak_memory_during_remat = peak_memory_during_remat,
      .peak_memory_instruction = peak_memory_instruction,
  };
  if (module_changed_in_this_subpass && over_memory_limit) {
    remat_subpass_result.status =
        RematSubpassStatus::kChangedButOverMemoryLimit;
  }
  if (module_changed_in_this_subpass && !over_memory_limit) {
    remat_subpass_result.status =
        RematSubpassStatus::kChangedAndUnderMemoryLimit;
  }
  return remat_subpass_result;
}

absl::StatusOr<bool> HloRematerialization::RematerializeComputationPeakPriority(
    HloComputation* computation, HloSchedule* schedule,
    int64_t memory_limit_bytes, int64_t min_remat_size,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  VLOG(1) << "Rematerializing Using Peak Priority";
  // If memory limit is zero, cost savings estimates don't work because the cost
  // is defined as memory_limit_bytes / memory_reduced. Bounds it to a large
  // enough value for cost differences to be comparable.
  int64_t cost_estimate_memory_limit_bytes =
      std::max(kMinimumCostEstimateMemoryLimitBytes, memory_limit_bytes);

  ABSL_RETURN_IF_ERROR(UpdateDataflowAnalysis(computation->parent()));
  ABSL_ASSIGN_OR_RETURN(
      HloRematerialization::MemoryUsageAndInstruction peak_memory_result,
      ComputePeakMemoryAndInstruction(
          computation, schedule->sequence(computation), execution_threads));
  int64_t peak_memory_during_remat = peak_memory_result.memory_usage;
  const HloInstruction* peak_memory_instruction =
      peak_memory_result.instruction;
  if (peak_memory_during_remat <= memory_limit_bytes) {
    // Nothing to do.
    VLOG(1) << "Asked to rematerialize computation of size "
            << peak_memory_during_remat
            << " but it already fits within the given memory limit ("
            << memory_limit_bytes << ")";
    return false;
  }
  VLOG(1) << "Rematerializing computation " << computation->name()
          << " with limit " << HumanReadableNumBytes(memory_limit_bytes);
  VLOG(1) << "peak memory usage is "
          << HumanReadableNumBytes(peak_memory_during_remat);
  CHECK(!rematerialized_computations_.contains(computation));

  // If the rematerialization makes the source instruction dead, then the
  // rematerialization is added to 'remat_move_instructions' (the
  // rematerialization is essentially a move). If the next rematerialization
  // of the instruction is also a move then the rematerialization should be
  // added to the denylist instead.
  absl::flat_hash_set<const HloInstruction*> remat_move_instructions;

  // The map from instructions to their rematerializable status.
  absl::flat_hash_map<const HloInstruction*, bool> rematerializable_map;
  const CallGraphNode& call_graph_node = call_graph_->GetNode(computation);
  HloRematInstructionList instruction_list(schedule->sequence(computation));

  HloRematerialization::RematerializationStateData rematerialization_state = {
      &instruction_list,
      computation,
      schedule,
      memory_limit_bytes,
      cost_estimate_memory_limit_bytes,
      &rematerializable_map,
      &remat_move_instructions,
      &execution_threads};

  RematSubpassStatus remat_subpass_status;
  bool changed = false;
  do {
    CheckTimeLimit();
    int64_t previous_peak_memory = peak_memory_during_remat;
    ABSL_ASSIGN_OR_RETURN(
        RematSubpassResult remat_subpass_result,
        PeakPrioritySubPass(peak_memory_instruction, rematerialization_state,
                            computation, call_graph_node, min_remat_size,
                            peak_memory_during_remat, memory_limit_bytes,
                            execution_threads));
    changed |= (remat_subpass_result.status != RematSubpassStatus::kUnchanged);
    remat_subpass_status = remat_subpass_result.status;
    peak_memory_during_remat = remat_subpass_result.peak_memory_during_remat;
    peak_memory_instruction = remat_subpass_result.peak_memory_instruction;

    if (remat_subpass_status ==
        RematSubpassStatus::kChangedButOverMemoryLimit) {
      if (previous_peak_memory > 0) {
        int64_t memory_saved = previous_peak_memory - peak_memory_during_remat;
        double savings_pct =
            static_cast<double>(memory_saved) / previous_peak_memory;
        if (savings_pct < 0.01 && !warned_too_little_progress_) {
          LOG(WARNING) << absl::StrFormat(
              "Rematerialization making too little progress: saved %s (%.2f%%) "
              "between passes, which is less than 1%%.",
              HumanReadableNumBytes(memory_saved), savings_pct * 100.0);
          warned_too_little_progress_ = true;
        }
      }
    }
  } while (remat_subpass_status ==
           RematSubpassStatus::kChangedButOverMemoryLimit);

  rematerialized_computations_.insert(computation);
  return changed;
}

absl::StatusOr<HloRematerialization::MemoryUsageAndInstruction>
HloRematerialization::PeakPriorityUpdateVariables(
    HloRematInstructionList& instruction_list, HloComputation* computation,
    HloSchedule* schedule,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  HloInstructionSequence sequence_from_list;
  for (auto* item = instruction_list.first(); item != nullptr;
       item = instruction_list.next(item)) {
    // No parent means the instruction has already been deleted.
    if (item->instruction->parent() == nullptr) {
      continue;
    }
    sequence_from_list.push_back(item->instruction);
  }
  // Updates schedule and returns the peak memory usage and the instruction
  // that caused it.
  ABSL_ASSIGN_OR_RETURN(
      MemoryUsageAndInstruction peak_memory_result,
      UpdateScheduleFromSequence(computation, schedule, sequence_from_list,
                                 execution_threads));
  VLOG(2) << "Schedule updated";
  // Update instruction list to reflect the new instruction in computation.
  ABSL_RETURN_IF_ERROR(
      instruction_list.UpdateFromSequence(schedule->sequence(computation)));
  return peak_memory_result;
}

absl::StatusOr<bool> HloRematerialization::RematerializeComputation(
    HloComputation* computation, HloSchedule* schedule,
    int64_t memory_limit_bytes, int64_t min_remat_size,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  auto it = computation_peak_memory_.find(computation);
  if (it == computation_peak_memory_.end()) {
    return false;
  }
  const auto peak_memory_usage = it->second;
  if (peak_memory_usage <= memory_limit_bytes) {
    VLOG(1) << "Asked to rematerialize computation of size "
            << peak_memory_usage
            << " but it already fits within the given memory limit ("
            << memory_limit_bytes << ")";
    return false;
  }
  VLOG(1) << "Rematerializing computation " << computation->name()
          << " with limit " << HumanReadableNumBytes(memory_limit_bytes);
  VLOG(1) << "peak memory usage is "
          << HumanReadableNumBytes(peak_memory_usage);
  CHECK(!rematerialized_computations_.contains(computation));

  ABSL_RETURN_IF_ERROR(ComputeValueOverwriters(computation->parent()));
  HloRematInstructionList instruction_list(schedule->sequence(computation));
  MemoryUsageTracker memory_tracker(options_, computation, *dataflow_analysis_,
                                    instruction_list, &value_overwriters_,
                                    &overwriter_ids_);

  instruction_list.PromoteNodesToSkip([&](HloRematItem* item) {
    return memory_tracker.AllocatedSize(item) >= min_remat_size;
  });
  bool changed = false;

  // If the rematerialization makes the source instruction dead, then the
  // rematerialization is added to 'remat_move_instructions' (the
  // rematerialization is essentially a move). If the next rematerialization of
  // the instruction is also a move then the rematerialization is added to the
  // denylist.
  absl::flat_hash_set<const HloInstruction*> remat_move_instructions;

  // The map from instructions to their rematerializable status.
  // In Peak priority remat, it also stores instructions that were at any point
  // recomputed by this pass for optimization reasons.
  absl::flat_hash_map<const HloInstruction*, bool> rematerializable_map;

  // The peak memory of the computation at any point in the instruction
  // sequence.
  int64_t peak_memory = memory_tracker.memory_usage();

  // Total count of instructions rematerialized.
  int64_t remat_count = 0;
  // Total count of clones created minus number of original rematerialized
  // instructions which are dead.
  int64_t net_instructions_added = 0;

  const CallGraphNode& call_graph_node = call_graph_->GetNode(computation);

  // Iterate through all instructions in the sequence. At each instruction
  // (program point) if memory_usage exceeds the specified limit then
  // rematerialize HLO instructions until memory_usage is reduced.
  int64_t instruction_index = 0;
  for (auto* item = instruction_list.first(); item != nullptr;
       item = instruction_list.next(item)) {
    const HloInstruction* instruction = item->instruction;
    ABSL_ASSIGN_OR_RETURN(int64_t callee_usage, CalledComputationsMemoryUsage(
                                               instruction, execution_threads));
    ABSL_RETURN_IF_ERROR(memory_tracker.BeginInstruction(item));

    VLOG(2) << "Program point at " << instruction->name()
            << ", memory usage = " << memory_tracker.memory_usage()
            << ", callee usage = " << callee_usage << ", [" << instruction_index
            << "/" << instruction_list.size() << "]";
    instruction_index++;

    // Initialize both min_block_size and max_block_size to 1 so that only
    // single instruction rematerialization is considered first.
    int min_block_size = 1;
    int max_block_size = 1;
    // Only trigger rematerialization when the memory usage changes.
    if (memory_tracker.AllocatedSize(item) + callee_usage > 0) {
      CheckTimeLimit();
      // Finding larger blocks of instructions to rematerialize can be time
      // consuming. To limit the amount of time spent attempting to find such
      // large blocks, count the amount of effort expended to find single
      // instructions to rematerialize and then limit the total amount of effort
      // to at most a factor of block_rematerialization_factor_ more.
      bool is_first_phase = true;
      int64_t first_phase_effort = 0;
      int64_t second_phase_effort = 0;
      while (memory_tracker.memory_usage() + callee_usage >
             memory_limit_bytes) {
        VLOG(2) << "Over memory limit at instruction " << instruction->name()
                << ", using "
                << HumanReadableNumBytes(memory_tracker.memory_usage() +
                                         callee_usage)
                << ", limit is " << HumanReadableNumBytes(memory_limit_bytes);

        ABSL_ASSIGN_OR_RETURN(
            InstructionsAdded instructions_added,
            RematerializeBestBlock(min_block_size, max_block_size,
                                   &memory_tracker, &instruction_list, schedule,
                                   memory_limit_bytes, &rematerializable_map,
                                   &remat_move_instructions, this));
        net_instructions_added += instructions_added.net_instructions_added;
        remat_count += instructions_added.remat_count;
        if (is_first_phase) {
          first_phase_effort += instructions_added.effort;
        } else {
          second_phase_effort += instructions_added.effort;
        }
        if (instructions_added.net_instructions_added > 0) {
          VLOG(1) << "memory_usage after rematerialization = "
                  << HumanReadableNumBytes(memory_tracker.memory_usage());
        }
        if (instructions_added.remat_count == 0) {
          // Unable to find a block to rematerialize.
          // Consider doubling the block size.
          min_block_size = max_block_size + 1;
          max_block_size = 2 * max_block_size;
          is_first_phase = false;
        } else {
          // Found a valid block. Reset to start looking for single instructions
          // again.
          UpdateMaxRematerializedBlockSize(max_block_size);
          changed = true;
          min_block_size = 1;
          max_block_size = 1;
        }
        if (max_block_size > options_.block_size_limit ||
            second_phase_effort >
                options_.block_rematerialization_factor * first_phase_effort) {
          break;
        }
      }
    }
    const CallSite* callsite = call_graph_node.GetCallSite(instruction);
    if (callsite != nullptr &&
        callsite->context() == CallContext::kControlFlow &&
        memory_tracker.memory_usage() + callee_usage > memory_limit_bytes) {
      // Memory usage exceeds the limit. Try to rematerialize any
      // subcomputation(s) that this instruction calls.
      VLOG(1) << "Memory usage still over the limit ("
              << (memory_tracker.memory_usage() + callee_usage) << " > "
              << memory_limit_bytes
              << "). Rematerializing computations called by "
              << instruction->name();

      // Recompute callee usage to account for any rematerialization performed
      // in the callee computations.
      for (HloComputation* called_computation :
           callsite->called_computations()) {
        if (!rematerialized_computations_.contains(called_computation) &&
            HloInstruction::IsThreadIncluded(
                called_computation->execution_thread(), execution_threads)) {
          // Memory limit for the subcomputation is the memory limit less the
          // amount of memory used at this point in the computation.
          int64_t subcomputation_memory_limit_bytes = std::max<int64_t>(
              0, memory_limit_bytes - memory_tracker.memory_usage());
          ABSL_ASSIGN_OR_RETURN(
              bool subcomputation_changed,
              RematerializeComputation(called_computation, schedule,
                                       subcomputation_memory_limit_bytes,
                                       min_remat_size, execution_threads));
          changed |= subcomputation_changed;
        }
      }

      ABSL_ASSIGN_OR_RETURN(callee_usage, CalledComputationsMemoryUsage(
                                         instruction, execution_threads));
    }

    peak_memory = std::max<int64_t>(
        peak_memory, memory_tracker.memory_usage() + callee_usage);
    VLOG(3) << "peak memory usage = " << HumanReadableNumBytes(peak_memory);

    ABSL_RETURN_IF_ERROR(memory_tracker.EndInstruction());
  }

  // Verify some invariants on the memory tracker.
  for (auto* instruction : computation->instructions()) {
    CHECK(memory_tracker.IsPlaced(instruction)) << instruction->name();
  }

  VLOG(1) << "In computation " << computation->name() << " rematerialized "
          << remat_count << " instructions; " << net_instructions_added
          << " net instructions added";
  VLOG(1) << "  peak memory usage now " << HumanReadableNumBytes(peak_memory)
          << " (was " << HumanReadableNumBytes(peak_memory_usage) << ")";

  // Update peak memory used by computation.
  computation_peak_memory_[computation] = peak_memory;

  // Update order to include rematerialized instructions.
  HloInstructionSequence& sequence = schedule->GetOrCreateSequence(computation);
  sequence.clear();
  for (auto* item = instruction_list.first(); item != nullptr;
       item = instruction_list.next(item)) {
    HloInstruction* instruction = item->instruction;
    if (instruction->parent() == nullptr) {
      // TODO(b/446297799): Stop it before it reaches this point.
      VLOG(2) << "Instruction " << instruction->name()
              << " is not in a computation. Ignoring";
      continue;
    }
    sequence.push_back(instruction);
  }
  rematerialized_computations_.insert(computation);

  instructions_rematerialized_ += remat_count;
  net_instructions_added_ += net_instructions_added;

  return changed;
}

absl::StatusOr<RematAlgorithmFunction>
HloRematerialization::GetRematAlgorithmFunction(
    RematAlgorithm remat_algorithm) {
  switch (remat_algorithm) {
    case RematAlgorithm::kAlwaysRemat:
      return std::bind_front(&HloRematerialization::RematerializeComputation,
                             this);
    case RematAlgorithm::kPeakPriority:
      return std::bind_front(
          &HloRematerialization::RematerializeComputationPeakPriority, this);
    default:
      return absl::InvalidArgumentError(
          "Unsupported rematerialization algorithm.");
  }
}

void HloRematerialization::CheckTimeLimit() {
  if (warned_too_long_) {
    return;
  }
  absl::Duration elapsed = absl::Now() - start_time_;
  if (elapsed > absl::Minutes(3)) {
    LOG(WARNING) << "Rematerialization is taking too long: elapsed time is "
                 << absl::FormatDuration(elapsed)
                 << ", which is more than 3 minutes.";
    warned_too_long_ = true;
  }
}

absl::StatusOr<bool> HloRematerialization::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  start_time_ = absl::Now();
  warned_too_long_ = false;
  warned_too_little_progress_ = false;
  if (options_.remat_mode_config.host_offload) {
    CHECK(options_.host_memory_offload_config.has_value())
        << "Host memory config is required when host memory offload strategy "
           "is specified";
  }
  VLOG(1) << "HloRematerialization() with memory limit of "
          << HumanReadableNumBytes(options_.memory_limit_bytes);
  if (!options_.remat_mode_config.compress &&
      !options_.remat_mode_config.recompute &&
      !options_.remat_mode_config.host_offload) {
    // All rematerialization strategies are disabled; nothing to do.
    VLOG(1) << "All rematerialization strategies are disabled. Skipping.";
    return false;
  }
  VLOG(2) << "HloRemat mode: compress: " << options_.remat_mode_config.compress
          << ", host_offload: " << options_.remat_mode_config.host_offload
          << ", recompute: " << options_.remat_mode_config.recompute;
  XLA_VLOG_LINES(3, "Before HloRematerialization:\n" + module->ToString());

  // Initialize pass object state.
  computation_peak_memory_.clear();
  rematerialized_computations_.clear();
  instructions_rematerialized_ = 0;
  net_instructions_added_ = 0;
  SetDataflowAnalysisStale();

  TF_RET_CHECK(module->has_schedule());
  ABSL_RETURN_IF_ERROR(UpdateDataflowAnalysis(module));
  value_overwriters_.clear();
  overwriter_ids_.clear();
  value_overwriters_computed_ = false;
  next_channel_id_ = hlo_query::NextChannelId(*module);

  // Adjust memory limit to account for the output of the entry
  // computation. This is necessary because the per-computation accounting in
  // MemoryUsageTracker do not include output as these are typically allocated
  // by the caller.
  int64_t module_output_size = 0;
  ShapeUtil::ForEachSubshape(
      module->result_shape(),
      [&module_output_size, this](const Shape& subshape,
                                  const ShapeIndex& output_index) {
        module_output_size += options_.hlo_cost_analysis.GetShapeSize(subshape);
      });

  int64_t adjusted_memory_limit_bytes =
      std::max<int64_t>(0, options_.memory_limit_bytes - module_output_size);
  VLOG(1) << "Adjusted memory limit accounting for output ("
          << HumanReadableNumBytes(module_output_size)
          << "): " << HumanReadableNumBytes(adjusted_memory_limit_bytes);

  call_graph_ = CallGraph::Build(module);

  // Buffer assignment allocates a single stack for all asynchronous
  // computations of the same thread, which persists for the entire duration of
  // the program. We need to account for this by adjusting the memory limit.
  int64_t total_async_peak_memory = 0;
  if (!options_.async_computation_parallelism.empty()) {
    // We cannot compute memory usage for both the main and asynchronous threads
    // at the same time, as that will cause the asynchronous callee usage to be
    // added to the main thread callers usage. The callee's memory is
    // preallocated, so the caller doesn't pay for it.
    absl::flat_hash_set<absl::string_view> async_threads;
    for (const auto& [computation, _] :
         options_.async_computation_parallelism) {
      async_threads.insert(computation->execution_thread());
    }
    ABSL_RETURN_IF_ERROR(call_graph_->VisitNodes(
        [this, module,
         &async_threads](const CallGraphNode& node) -> absl::Status {
          auto callee_thread = node.computation()->execution_thread();
          if (node.context() == CallContext::kControlFlow &&
              HloInstruction::IsThreadIncluded(callee_thread, async_threads)) {
            ABSL_ASSIGN_OR_RETURN(computation_peak_memory_[node.computation()],
                             ComputePeakMemory(node.computation(),
                                               module->schedule().sequence(
                                                   node.computation()),
                                               {callee_thread}));
          }
          return absl::OkStatus();
        },
        /*visit_unreachable_nodes=*/false));

    int64_t async_peak_memory = 0;
    // Only consider asynchronous computations invoked from the main thread.
    for (const auto [entry_computation, parallel_threads] :
         options_.async_computation_parallelism) {
      int64_t peak_memory = 0;
      if (auto it = computation_peak_memory_.find(entry_computation);
          it != computation_peak_memory_.end()) {
        peak_memory = it->second;
      }
      // Adjust memory usage for parallel execution of the same computation
      // on different devices.
      const int64_t parallel_peak_memory = peak_memory * parallel_threads;
      async_peak_memory = std::max(async_peak_memory, parallel_peak_memory);
    }
    adjusted_memory_limit_bytes =
        std::max<int64_t>(0, adjusted_memory_limit_bytes - async_peak_memory);
    total_async_peak_memory += async_peak_memory;
    VLOG(1) << "Adjusted memory limit accounting for async computations ("
            << HumanReadableNumBytes(async_peak_memory)
            << "): " << HumanReadableNumBytes(adjusted_memory_limit_bytes);

    // Reset back to a clean state, since we don't expect to utilize the
    // async computation memory usage anymore.
    computation_peak_memory_.clear();
  }
  // Compute peak memory usage of all computations in the module called in a
  // sequential context.
  ABSL_RETURN_IF_ERROR(call_graph_->VisitNodes(
      [this, module,
       &execution_threads](const CallGraphNode& node) -> absl::Status {
        if (node.context() == CallContext::kControlFlow &&
            HloInstruction::IsThreadIncluded(
                node.computation()->execution_thread(), execution_threads)) {
          ABSL_ASSIGN_OR_RETURN(
              computation_peak_memory_[node.computation()],
              ComputePeakMemory(node.computation(),
                                module->schedule().sequence(node.computation()),
                                execution_threads));
        }
        return absl::OkStatus();
      },
      /*visit_unreachable_nodes=*/false));

  // The peak memory usage of the module equals the peak memory use of the entry
  // computation plus the output size of the computation plus memory use of
  // asynchronous computations. This is because the peak memory for a
  // computation does not include the output as this is typically accounted for
  // in the caller.
  int64_t before_entry_peak_memory = 0;
  if (auto it = computation_peak_memory_.find(module->entry_computation());
      it != computation_peak_memory_.end()) {
    before_entry_peak_memory = it->second;
  }
  const int64_t before_peak_memory =
      before_entry_peak_memory + module_output_size + total_async_peak_memory;
  VLOG(1) << "Peak memory usage of module (before): "
          << HumanReadableNumBytes(before_peak_memory);

  // Initialize the HloCostAnalysis on this computation.
  for (auto* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    ABSL_RETURN_IF_ERROR(computation->Accept(&options_.hlo_cost_analysis));
  }

  ABSL_ASSIGN_OR_RETURN(RematAlgorithmFunction remat_algorithm_func,
                   GetRematAlgorithmFunction(options_.remat_algorithm));

  // Subcomputations called by the entry computation will also be
  // rematerialized.
  ABSL_ASSIGN_OR_RETURN(
      bool changed,
      remat_algorithm_func(module->entry_computation(), &module->schedule(),
                           adjusted_memory_limit_bytes, options_.min_remat_size,
                           execution_threads));
  // Rematerialization can introduce dead code. This occurs if all uses of an
  // instruction are replaced with rematerializations of the instruction.

  // Stash away the schedule during copy insertion, to avoid validation failures
  // while the module is in flux.
  HloSchedule saved_schedule = module->schedule();
  module->clear_schedule();
  ABSL_ASSIGN_OR_RETURN(bool dead_code_removed, HloPassFix<HloDCE>().Run(module));
  changed |= dead_code_removed;

  // After DCE, the module sequence may include instructions which no longer
  // exist. Update the schedule across all execution threads and restore it.
  ABSL_RETURN_IF_ERROR(saved_schedule.Update());
  ABSL_RETURN_IF_ERROR(module->set_schedule(std::move(saved_schedule)));
  VLOG(1) << "Rematerialized " << instructions_rematerialized_
          << " instructions in module " << module->name() << "; "
          << net_instructions_added_ << " net instructions added";
  int64_t current_entry_peak_memory = 0;
  if (auto it = computation_peak_memory_.find(module->entry_computation());
      it != computation_peak_memory_.end()) {
    current_entry_peak_memory = it->second;
  }
  const int64_t current_peak_memory =
      current_entry_peak_memory + module_output_size + total_async_peak_memory;
  VLOG(1) << "Peak memory usage of module now "
          << HumanReadableNumBytes(current_peak_memory) << " ("
          << current_peak_memory << " bytes), was "
          << HumanReadableNumBytes(before_peak_memory) << " ("
          << before_peak_memory << " bytes)";
  const int64_t reduced_peak_memory = before_peak_memory - current_peak_memory;
  VLOG(1) << "Reduced peak memory by "
          << HumanReadableNumBytes(reduced_peak_memory) << " ("
          << reduced_peak_memory << " bytes)";

  sizes_.before_bytes = before_peak_memory;
  sizes_.after_bytes = current_peak_memory;

  XLA_VLOG_LINES(5, "After HloRematerialization:\n" + module->ToString());

  if (current_peak_memory > options_.memory_limit_bytes) {
    LOG(WARNING) << absl::StrFormat(
        "Can't reduce memory use below %s (%d bytes) by rematerialization; "
        "only reduced to %s (%d bytes), down from %s (%d bytes) originally",
        HumanReadableNumBytes(options_.memory_limit_bytes),
        options_.memory_limit_bytes, HumanReadableNumBytes(current_peak_memory),
        current_peak_memory, HumanReadableNumBytes(before_peak_memory),
        before_peak_memory);
  }
  return changed;
}

}  // namespace xla
