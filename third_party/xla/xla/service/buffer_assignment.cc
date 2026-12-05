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

// Defines the data returned by the XLA buffer assignment packages.

#include "xla/service/buffer_assignment.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <queue>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_op_metadata.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/utils/hlo_live_range.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/map_util.h"
#include "xla/service/buffer_assignment.pb.h"
#include "xla/service/buffer_value.h"
#include "xla/service/call_graph.h"
#include "xla/service/heap_simulator/heap_simulator.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_value.h"
#include "xla/service/logical_buffer.h"
#include "xla/service/memory_space_assignment/memory_space_assignment.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/sorted_range.h"
#include "xla/util.h"
#include "tsl/platform/numbers.h"

namespace xla {

namespace {

constexpr int64_t kUninitializedStartTime = -1;

struct BufferLiveRange {
  int64_t min_start = std::numeric_limits<int64_t>::max();
  int64_t max_end = -1;
};

BufferLiveRange GetHloBufferLiveRange(const HloBuffer* hlo_buffer,
                                      const BufferAssignment& assignment) {
  BufferLiveRange result;
  for (const HloValue* value : hlo_buffer->values()) {
    BufferAssignment::ValueLiveRange lr =
        assignment.GetValueLiveRange(value->id());
    if (lr.start >= 0) {
      result.min_start = std::min(result.min_start, lr.start);
      result.max_end = std::max(result.max_end, lr.end);
    }
  }
  return result;
}

std::vector<LogicalBuffer::Color> GetColors(
    const absl::flat_hash_map<LogicalBuffer::Color,
                              absl::flat_hash_set<const HloValue*>>&
        color_map) {
  std::vector<LogicalBuffer::Color> colors;
  colors.reserve(color_map.size());
  for (const std::pair<const LogicalBuffer::Color,
                       absl::flat_hash_set<const HloValue*>>& pair :
       tsl::KeySortedRange(color_map)) {
    colors.push_back(pair.first);
  }
  return colors;
}

}  // namespace

class DefaultBufferAllocationsManagerForComputationsWithoutOrdering
    : public BufferAllocationsManagerForComputationsWithoutOrdering {
 public:
  // `assignment` and `assigner` must outlive this manager.
  DefaultBufferAllocationsManagerForComputationsWithoutOrdering(
      BufferAssignment* assignment, BufferAssigner* assigner)
      : assignment_(assignment), assigner_(assigner) {}

  DefaultBufferAllocationsManagerForComputationsWithoutOrdering(
      const DefaultBufferAllocationsManagerForComputationsWithoutOrdering&) =
      delete;
  DefaultBufferAllocationsManagerForComputationsWithoutOrdering& operator=(
      const DefaultBufferAllocationsManagerForComputationsWithoutOrdering&) =
      delete;
  DefaultBufferAllocationsManagerForComputationsWithoutOrdering(
      DefaultBufferAllocationsManagerForComputationsWithoutOrdering&&) = delete;
  DefaultBufferAllocationsManagerForComputationsWithoutOrdering& operator=(
      DefaultBufferAllocationsManagerForComputationsWithoutOrdering&&) = delete;

  void RegisterAliasedEntryParameterAllocation(
      BufferAllocation::Index index) override {
    allocation_indices_.push_back(index);
  }

  absl::StatusOr<bool> TryAssignToExistingAllocation(
      const HloBuffer* hlo_buffer, int64_t required_size) override {
    // Reuses the smallest fitting allocation to preserve larger allocations for
    // future large buffers.
    for (int allocation_index = allocation_indices_.size() - 1;
         allocation_index >= 0; --allocation_index) {
      BufferAllocation* allocation = assignment_->GetMutableAllocation(
          allocation_indices_[allocation_index]);
      ABSL_ASSIGN_OR_RETURN(bool success, assigner_->MaybeAssignBuffer(
                                         allocation, *hlo_buffer, assignment_));
      if (success) {
        VLOG(3) << "Reusing allocation #" << allocation->index()
                << " for: " << *hlo_buffer;
        return true;
      }
    }
    return false;
  }

  void RegisterNewAllocation(const HloBuffer* hlo_buffer,
                             BufferAllocation::Index index) override {
    allocation_indices_.push_back(index);
  }

 private:
  BufferAssignment* const assignment_;
  BufferAssigner* const assigner_;
  std::vector<BufferAllocation::Index> allocation_indices_;
};

// An efficient buffer allocation manager for computations without ordering
// (used when FAST_MERGE is enabled).
//
// Efficiency:
// Instead of the default O(N * M) naive allocation scan (where N is the number
// of buffers and M is the number of allocations, leading to O(N^2) worst-case),
// this algorithm achieves O(N log M) time complexity for allocation reuse.
//
// Key features:
// 1. For each `HloBuffer`, we merge the live ranges of its constituent
//    colocated `HloValue`s (hence the name "FastMerge") to get a unified
//    `min_start` and `max_end` (via `GetHloBufferLiveRange`). Incoming buffers
//    are processed in increasing order of their merged live range start times
//    (BufferOrder::kLiveRangeStart). It tracks active allocations in a min-heap
//    (`active_allocations_`) ordered by their maximum live range end time.
// 2. Before assigning a new buffer, it advances the sweep-line
//    (`UpdateLiveness`), moving any active allocations that have fully expired
//    (max_end_time <= new_buffer.min_start) into a free pool. By this,
//    allocations in the free pool are guaranteed to have no live range
//    conflicts with the incoming buffer.
// 3. The free pool (`free_pool_`) indexes available allocations by color and
//    size using balanced trees (absl::btree_set of std::pair). Finding the
//    smallest fitting reusable allocation takes O(log M) time via
//    `lower_bound`, avoiding linear scans over all existing allocations.
class FastMergeBufferAllocationsManagerForComputationsWithoutOrdering
    : public BufferAllocationsManagerForComputationsWithoutOrdering {
 public:
  FastMergeBufferAllocationsManagerForComputationsWithoutOrdering(
      BufferAssignment* assignment, BufferAssigner* assigner,
      std::optional<BufferAssignment::LiveRangeInterferenceOptions>
          live_range_interference_options = std::nullopt)
      : assignment_(assignment),
        assigner_(assigner),
        live_range_interference_options_(
            std::move(live_range_interference_options)) {}

  void RegisterAliasedEntryParameterAllocation(
      BufferAllocation::Index index) override {
    allocation_indices_.push_back(index);
  }

  // Attempts to assign the given buffer to an existing active allocation.
  absl::StatusOr<bool> TryAssignToExistingAllocation(
      const HloBuffer* hlo_buffer, int64_t required_size) override {
    BufferLiveRange live_range = GetBufferLiveRange(hlo_buffer);
    UpdateLiveness(live_range.min_start);

    ABSL_ASSIGN_OR_RETURN(BufferValue::Color buffer_color, hlo_buffer->color());
    auto& pool = free_pool_[buffer_color];
    // Finds the smallest buffer in the free pool that is at least
    // `required_size`.
    auto it = pool.lower_bound(
        {required_size, std::numeric_limits<BufferAllocation::Index>::min()});
    while (it != pool.end()) {
      BufferAllocation::Index index = it->second;
      BufferAllocation* allocation = assignment_->GetMutableAllocation(index);
      // MaybeAssignBuffer can return false for a buffer in free_pool_ due to:
      // 1. Live range boundary collision (end == start) between unrelated
      //    instructions.
      // 2. Size mismatch for live-out buffers (which require an exact match).
      // 3. Must-not-live-out restrictions.
      //
      // If a collision occurs, we move to the next best-fit allocation.
      ABSL_ASSIGN_OR_RETURN(bool success, assigner_->MaybeAssignBuffer(
                                         allocation, *hlo_buffer, assignment_));
      if (success) {
        RecordAllocationUse(allocation, live_range.max_end);
        VLOG(3) << "Reusing allocation #" << allocation->index()
                << " via "
                   "FastMergeBufferAllocationsManagerForComputationsWithout"
                   "Ordering "
                   "for: "
                << *hlo_buffer;
        return true;
      }
      ++it;
    }

    if (live_range_interference_options_.has_value()) {
      bool has_custom_interference =
          absl::c_any_of(hlo_buffer->values(), [&](const HloValue* hlo_value) {
            return live_range_interference_options_->has_custom_interference(
                assignment_->alias_analysis(), *hlo_value);
          });
      if (has_custom_interference) {
        // Collect active allocations that are of the same color, have
        // sufficient size, and are not in the free pool (which was already
        // searched above). When custom interference rules are present, active
        // allocations may be safely reusable if custom interference returns
        // false.
        std::vector<BufferAllocation*> candidates;
        for (BufferAllocation::Index index : allocation_indices_) {
          BufferAllocation* allocation =
              assignment_->GetMutableAllocation(index);
          if (allocation->color() == buffer_color &&
              allocation->size() >= required_size &&
              !pool.contains({allocation->size(), index})) {
            candidates.push_back(allocation);
          }
        }
        // Sort candidates by size (best-fit) to preserve larger allocations for
        // future large buffers.
        absl::c_sort(candidates,
                     [](const BufferAllocation* a, const BufferAllocation* b) {
                       if (a->size() != b->size()) {
                         return a->size() < b->size();
                       }
                       return a->index() < b->index();
                     });
        for (BufferAllocation* allocation : candidates) {
          ABSL_ASSIGN_OR_RETURN(bool success,
                           assigner_->MaybeAssignBuffer(allocation, *hlo_buffer,
                                                        assignment_));
          if (success) {
            RecordAllocationUse(allocation, live_range.max_end);
            return true;
          }
        }
      }
    }

    return false;
  }

  // Registers a new standalone allocation to be tracked.
  void RegisterNewAllocation(const HloBuffer* hlo_buffer,
                             BufferAllocation::Index index) override {
    allocation_indices_.push_back(index);
    BufferLiveRange live_range = GetBufferLiveRange(hlo_buffer);
    allocation_max_end_time_[index] = live_range.max_end;
    active_allocations_.emplace(ActiveAllocation({live_range.max_end, index}));
  }

 private:
  void RecordAllocationUse(BufferAllocation* allocation, int64_t max_end_time) {
    BufferAllocation::Index index = allocation->index();
    size_t erased =
        free_pool_[allocation->color()].erase({allocation->size(), index});
    int64_t& current_max_end = allocation_max_end_time_[index];
    if (erased > 0 || max_end_time > current_max_end) {
      current_max_end = std::max(current_max_end, max_end_time);
      active_allocations_.emplace(ActiveAllocation({current_max_end, index}));
    }
  }

  BufferLiveRange GetBufferLiveRange(const HloBuffer* hlo_buffer) const {
    return GetHloBufferLiveRange(hlo_buffer, *assignment_);
  }

  // Advances the sweep-line state to the current start time, moving expired
  // active allocations to the free lookup pool.
  void UpdateLiveness(int64_t current_start_time) {
    CHECK_GE(current_start_time, prev_start_time_);
    prev_start_time_ = current_start_time;
    while (!active_allocations_.empty() &&
           active_allocations_.top().max_end_time <= current_start_time) {
      auto top = active_allocations_.top();
      active_allocations_.pop();
      auto it = allocation_max_end_time_.find(top.index);
      if (it != allocation_max_end_time_.end() &&
          top.max_end_time < it->second) {
        continue;
      }
      BufferAllocation* alloc = assignment_->GetMutableAllocation(top.index);
      free_pool_[alloc->color()].emplace(alloc->size(), top.index);
    }
  }

  // Represents a currently in-use buffer allocation and its expiration time
  // (maximum live range end time), used to order the sweep-line min-heap.
  struct ActiveAllocation {
    int64_t max_end_time;
    BufferAllocation::Index index;
    bool operator>(const ActiveAllocation& other) const {
      return std::forward_as_tuple(max_end_time, index) >
             std::forward_as_tuple(other.max_end_time, other.index);
    }
  };

  BufferAssignment* const assignment_;
  BufferAssigner* const assigner_;
  std::optional<BufferAssignment::LiveRangeInterferenceOptions>
      live_range_interference_options_;
  int64_t prev_start_time_ = 0;
  std::priority_queue<ActiveAllocation, std::vector<ActiveAllocation>,
                      std::greater<ActiveAllocation>>
      active_allocations_;
  absl::flat_hash_map<BufferAllocation::Index, int64_t>
      allocation_max_end_time_;
  absl::flat_hash_map<
      LogicalBuffer::Color,
      absl::btree_set<std::pair<int64_t, BufferAllocation::Index>>>
      free_pool_;
  std::vector<BufferAllocation::Index> allocation_indices_;
};

std::unique_ptr<BufferAllocationsManagerForComputationsWithoutOrdering>
BufferAssigner::CreateFastMergeManagerForTest(BufferAssignment* assignment,
                                              BufferAssigner* assigner) {
  return std::make_unique<
      FastMergeBufferAllocationsManagerForComputationsWithoutOrdering>(
      assignment, assigner, assigner->opts_.live_range_interference_options);
}

namespace {

using absl::flat_hash_map;
using absl::flat_hash_set;
using absl::StrAppend;
using absl::StrAppendFormat;
using memory_space_assignment::PresetAssignments;
using ::tsl::strings::HumanReadableNumBytes;

std::optional<bool> CompareSize(
    absl::AnyInvocable<int64_t(const HloBuffer&)> size_of, const HloBuffer* a,
    const HloBuffer* b) {
  const int64_t a_size = size_of(*a);
  const int64_t b_size = size_of(*b);
  if (a_size != b_size) {
    // Unbounded size is considered larger than any bounded size.
    if (a_size == Shape::kUnboundedSize) {
      return true;
    }
    if (b_size == Shape::kUnboundedSize) {
      return false;
    }
    return a_size > b_size;  // use ">" for decreasing size.
  }
  return std::nullopt;
};

std::optional<bool> CompareLiveOut(const BufferAssignment* assignment,
                                   const HloBuffer* a, const HloBuffer* b) {
  const bool a_live_out = assignment->BufferLivesOut(*a);
  const bool b_live_out = assignment->BufferLivesOut(*b);
  if (a_live_out != b_live_out) {
    return a_live_out;
  }
  return std::nullopt;
};

std::optional<bool> ComparePosition(
    const absl::flat_hash_map<const HloInstruction*, int>* post_order_position,
    const HloBuffer* a, const HloBuffer* b) {
  auto compare = [post_order_position](const HloValue* value1,
                                       const HloValue* value2) {
    return post_order_position->at(value1->instruction()) <
           post_order_position->at(value2->instruction());
  };
  const HloValue* a_min = *absl::c_min_element(a->values(), compare);
  const HloValue* b_min = *absl::c_min_element(b->values(), compare);
  int a_position = post_order_position->at(a_min->instruction());
  int b_position = post_order_position->at(b_min->instruction());
  if (a_position != b_position) {
    return a_position < b_position;
  }
  return std::nullopt;
}

// Compares two buffers by their earliest live range start time.
std::optional<bool> CompareLiveRangeStart(const BufferAssignment* assignment,
                                          std::vector<int64_t>* min_start_cache,
                                          const HloBuffer* a,
                                          const HloBuffer* b) {
  auto get_min_start = [assignment, min_start_cache](const HloBuffer* buffer) {
    int64_t& cached = (*min_start_cache)[buffer->id()];
    if (cached == kUninitializedStartTime) {
      cached = GetHloBufferLiveRange(buffer, *assignment).min_start;
    }
    return cached;
  };
  int64_t a_start = get_min_start(a);
  int64_t b_start = get_min_start(b);
  if (a_start != b_start) {
    return a_start < b_start;
  }
  return std::nullopt;
}

absl::flat_hash_map<int64_t, const HloInstruction*> BuildIdToHloInstructionMap(
    const HloModule* module) {
  // Build a map from a unique_id to corresponding HloInstruction in the module.
  absl::flat_hash_map<int64_t, const HloInstruction*> id_to_hlo_instruction;
  for (const HloComputation* computation : module->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      id_to_hlo_instruction[instruction->unique_id()] = instruction;
    }
  }
  return id_to_hlo_instruction;
}

absl::StatusOr<absl::flat_hash_map<int64_t, const HloValue*>>
BuildIdToLogicalBufferMap(
    const BufferAssignmentProto& proto,
    const absl::flat_hash_map<int64_t, const HloInstruction*>&
        id_to_hlo_instruction,
    HloDataflowAnalysis& dataflow_analysis) {
  absl::flat_hash_map<int64_t, const HloValue*> id_to_logical_buffer;
  // Process each logical buffer in the proto.
  for (const LogicalBufferProto& logical_buffer_proto :
       proto.logical_buffers()) {
    TF_RET_CHECK(logical_buffer_proto.has_defined_at())
        << "Expected logical buffer to have location information in the proto.";
    TF_RET_CHECK(id_to_hlo_instruction.contains(
        logical_buffer_proto.defined_at().instruction_id()))
        << "Expected hlo instruction with the id '"
        << logical_buffer_proto.defined_at().instruction_id()
        << "' in the proto to also exist in the "
           "HLO module.";
    // Assumption: An hlo module loaded from an hlo proto
    // preserves each instruction's unique_id. An instruction's name is a
    // deprecated field in the LocationProto.
    const HloInstruction* hlo_instruction = id_to_hlo_instruction.at(
        logical_buffer_proto.defined_at().instruction_id());

    std::vector<int64_t> shape_idx_vals;
    absl::c_copy(logical_buffer_proto.defined_at().shape_index(),
                 std::back_inserter(shape_idx_vals));
    ShapeIndex proto_shape_index(shape_idx_vals);

    // Look up logical buffer by hlo instruction and shape index.
    auto& logical_buffer =
        dataflow_analysis.GetUniqueValueAt(hlo_instruction, proto_shape_index);

    // Assign color to a logical buffer from the proto.
    logical_buffer.set_color(logical_buffer_proto.color());

    id_to_logical_buffer[logical_buffer_proto.id()] = &logical_buffer;
  }
  return id_to_logical_buffer;
}

std::string GetMemorySpaceName(int color) {
  switch (color) {
    case 0:
      return "default";
    case 1:
      return "vmem";
    case 2:
      return "smem";
    case 3:
      return "hbm";
    case 4:
      return "host";
    case 5:
      return "cmem";
    default:
      return absl::StrCat("color_", color);
  }
}

}  // namespace

absl::Status GatherComputationsByAllocationType(
    const HloModule* module,
    std::vector<const HloComputation*>* thread_local_computations,
    std::vector<const HloComputation*>* global_computations) {
  // Create a worklist of computations paired with whether the allocation must
  // be thread-local.
  std::deque<std::pair<const HloComputation*, bool>> worklist;
  worklist.push_back(std::make_pair(module->entry_computation(),
                                    /*is_thread_local=*/false));

  // Sets for quickly checking membership. Computations are returned in vectors
  // for stable iteration.
  flat_hash_set<const HloComputation*> thread_local_set;
  flat_hash_set<const HloComputation*> global_set;

  while (!worklist.empty()) {
    auto worklist_front = worklist.front();
    worklist.pop_front();
    const HloComputation* computation = worklist_front.first;
    bool is_thread_local = worklist_front.second;
    bool in_thread_local_set = thread_local_set.contains(computation);
    bool in_global_set = global_set.contains(computation);

    // If the computation has already been added to the respective set, then
    // nothing to do.
    if ((is_thread_local && in_thread_local_set) ||
        (!is_thread_local && in_global_set)) {
      continue;
    }

    // If the computation has already been added to the other set this is an
    // error condition because the global call to the computation (eg,
    // while/call) may return a reference to one of the thread-local buffers to
    // the calling computation which will become a dangling reference when the
    // thread-local is deallocated with the call return.
    if ((is_thread_local && in_global_set) ||
        (!is_thread_local && in_thread_local_set)) {
      return InvalidArgument(
          "computation %s has conflicting allocation requirements (global "
          "and thread-local)",
          computation->name());
    }

    if (is_thread_local) {
      thread_local_set.insert(computation);
    } else {
      global_set.insert(computation);
    }

    for (auto* instruction : computation->instructions()) {
      for (HloComputation* subcomputation :
           instruction->called_computations()) {
        switch (instruction->opcode()) {
          case HloOpcode::kCall:
          case HloOpcode::kConditional:
          case HloOpcode::kWhile:
          case HloOpcode::kAsyncStart:
          case HloOpcode::kAsyncUpdate:
          case HloOpcode::kAsyncDone:
            // Call, conditional, while, and async operations inherit their
            // thread-locality from their parent computation.
            worklist.push_back(std::make_pair(subcomputation, is_thread_local));
            break;
          case HloOpcode::kCustomCall:
          case HloOpcode::kAllReduce:
          case HloOpcode::kReduceScatter:
          case HloOpcode::kCollectiveReduce:
          case HloOpcode::kAllReduceStart:
          case HloOpcode::kMap:
          case HloOpcode::kReduce:
          case HloOpcode::kReduceWindow:
          case HloOpcode::kScan:
          case HloOpcode::kScatter:
          case HloOpcode::kSelectAndScatter:
          case HloOpcode::kSort:
          case HloOpcode::kFusion:
            // Map/reduce etc computations are always thread-local.
            worklist.push_back(std::make_pair(subcomputation, true));
            break;
          default:
            return Internal("Unexpected calling opcode: %s",
                            HloOpcodeString(instruction->opcode()));
        }
      }
    }
  }

  // Add the computations to the vectors in post order.
  for (auto* computation : module->MakeComputationPostOrder()) {
    if (thread_local_set.contains(computation)) {
      thread_local_computations->push_back(computation);
    } else if (global_set.contains(computation)) {
      global_computations->push_back(computation);
    }
    // If the computation is not reachable from the entry computation, then it
    // will not appear in either thread_local_set or global_set. We don't bother
    // assigning buffers for these.
  }
  return absl::OkStatus();
}

std::string BufferAllocation::Slice::ToString() const {
  return absl::StrCat("{index:", allocation_ == nullptr ? -1 : index(),
                      ", offset:", offset_, ", size:", size_, "}");
}

absl::StatusOr<xla::buffer_assignment::BufferAllocationSliceProto>
BufferAllocation::Slice::ToProto() const {
  xla::buffer_assignment::BufferAllocationSliceProto proto;
  proto.set_offset(offset());
  proto.set_size(size());
  proto.set_buffer_allocation_index(allocation() == nullptr ? -1 : index());
  proto.set_element_type(element_type());
  return proto;
}

absl::StatusOr<BufferAllocation::Slice> BufferAllocation::Slice::FromProto(
    const xla::buffer_assignment::BufferAllocationSliceProto& proto,
    absl::Span<const BufferAllocation> buffer_allocations) {
  if (proto.buffer_allocation_index() < 0 ||
      proto.buffer_allocation_index() >= buffer_allocations.size()) {
    return absl::OutOfRangeError(absl::StrCat("Buffer allocation index ",
                                              proto.buffer_allocation_index(),
                                              " is out of range."));
  }
  const BufferAllocation& allocation =
      buffer_allocations[proto.buffer_allocation_index()];
  if (proto.offset() < 0 || proto.size() < 0) {
    return absl::OutOfRangeError(absl::StrCat(
        "Buffer slice has negative offset/size: offset=", proto.offset(),
        " size=", proto.size()));
  }
  if (proto.size() > allocation.size() ||
      proto.offset() > allocation.size() - proto.size()) {
    return absl::OutOfRangeError(absl::StrCat(
        "Buffer slice [offset=", proto.offset(), ", size=", proto.size(),
        "] is out of range for allocation #", proto.buffer_allocation_index(),
        " of size ", allocation.size()));
  }
  return BufferAllocation::Slice(&allocation, proto.offset(), proto.size(),
                                 proto.element_type());
}

BufferAllocation::Slice BufferAssignment::GetAssignedSlice(
    const HloValue& value) const {
  const BufferAllocation& allocation = GetAssignedAllocation(value);
  const BufferAllocation::OffsetSize os =
      FindOrDie(values(allocation).assigned_buffers, &value);
  return BufferAllocation::Slice(&allocation, os.offset, os.size,
                                 value.shape().element_type());
}

absl::Status BufferAssignment::AddAssignmentToAllocation(
    BufferAllocation* allocation, const HloValue& buffer, int64_t offset,
    int64_t size, ValueLiveRange live_range) {
  AllocationValues& vals = mutable_values(allocation);
  VLOG(4) << "Adding the following buffer to allocation #"
          << allocation->index()
          << absl::StrFormat(" (size=%d, offset=%d) %s", size, offset,
                             buffer.ToShortString());
  DCHECK(!vals.assigned_buffers.contains(&buffer))
      << "LogicalBuffer " << buffer << " already assigned to allocation "
      << allocation->index_;
  TF_RET_CHECK(!allocation->is_persistent())
      << "Cannot assign LogicalBuffer " << buffer
      << " to persistent allocation " << allocation->index_;
  // TF_RET_CHECK (rather than CHECK_LE) so that a malformed offset/size --
  // e.g. deserialized from an untrusted BufferAssignmentProto -- returns an
  // error instead of crashing the process. Negative values are checked
  // explicitly: a bare `offset <= size_` check does not catch a negative
  // offset, since -1 <= size_ is true for any non-negative allocation size.
  TF_RET_CHECK(offset >= 0)
      << "LogicalBuffer " << buffer << " has a negative offset: " << offset;
  TF_RET_CHECK(size >= 0 || size == Shape::kUnboundedSize)
      << "LogicalBuffer " << buffer << " has a negative size: " << size;
  TF_RET_CHECK(offset <= allocation->size_ || size == Shape::kUnboundedSize)
      << "LogicalBuffer " << buffer << " offset out of range";
  TF_RET_CHECK(offset + size <= allocation->size_)
      << "LogicalBuffer " << buffer
      << " size out of range at offset: " << offset << " with size: " << size;
  if (allocation->IsInputOrOutput()) {
    TF_RET_CHECK(buffer.color() == allocation->color())
        << "Buffer color " << buffer.color() << " for buffer " << buffer
        << " does not match input/output allocation color "
        << allocation->color()
        << ". This could be caused by an unusable donated buffer.";
  }
  BufferAllocation::OffsetSize offset_size;
  offset_size.offset = offset;
  offset_size.size = size;
  vals.assigned_buffers.emplace(&buffer, offset_size);
  vals.assigned_values.push_back(&buffer);
  vals.assigned_live_ranges.push_back(live_range);
  // For debugging purposes, store the assigned memory space in the
  // instruction's layout.
  for (const HloPosition& position : buffer.positions()) {
    const Shape& shape =
        ShapeUtil::GetSubshape(position.instruction->shape(), position.index);
    if (!shape.has_layout() ||
        shape.layout().memory_space() == buffer.color()) {
      continue;
    }

    Shape* mutable_shape = ShapeUtil::GetMutableSubshape(
        position.instruction->mutable_shape(), position.index);
    mutable_shape->mutable_layout()->set_memory_space(buffer.color());
  }
  return absl::OkStatus();
}

BufferAllocationProto BufferAllocation::ToProto() const {
  BufferAllocationProto proto;
  proto.set_index(index_);
  proto.set_size(size_);
  proto.set_is_thread_local(is_thread_local_);
  proto.set_is_tuple(is_tuple_);
  proto.set_color(color_);
  if (is_entry_computation_parameter_) {
    proto.set_is_entry_computation_parameter(true);
    for (int64_t idx : param_shape_index()) {
      proto.add_parameter_shape_index(idx);
    }
    proto.set_parameter_number(parameter_number_);
    proto.set_is_parameter_aliased_with_output(
        is_parameter_aliased_with_output_);
  }
  proto.set_is_constant(is_constant_);
  proto.set_is_persistent(is_persistent_);
  if (!initial_data_.empty()) {
    proto.set_initial_data(initial_data_.data(), initial_data_.size());
  }
  proto.set_maybe_live_out(maybe_live_out_);
  return proto;
}

BufferAllocation BufferAllocation::FromProto(
    const BufferAllocationProto& proto) {
  BufferAllocation allocation{proto.index(), proto.size(), proto.color()};
  allocation.set_constant(proto.is_constant());
  allocation.set_persistent(proto.is_persistent());
  if (!proto.initial_data().empty()) {
    allocation.set_initial_data(std::vector<uint8_t>(
        proto.initial_data().begin(), proto.initial_data().end()));
  }
  allocation.set_is_thread_local(proto.is_thread_local());
  allocation.set_is_tuple(proto.is_tuple());
  if (proto.is_entry_computation_parameter()) {
    ShapeIndex shape_index{proto.parameter_shape_index().begin(),
                           proto.parameter_shape_index().end()};
    allocation.set_entry_computation_parameter(
        proto.parameter_number(), std::move(shape_index),
        proto.is_parameter_aliased_with_output());
  }
  allocation.set_maybe_live_out(proto.maybe_live_out());

  return allocation;
}

static bool CompareHloValuesById(const HloValue* a, const HloValue* b) {
  return a->id() < b->id();
}

// Returns parameter instruction corresponding to the allocation or nullptr.
static const HloInstruction* GetEntryParameterInstruction(
    const BufferAssignment& assignment, const BufferAllocation& alloc) {
  // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
  for (const auto& p : assignment.assigned_buffers(alloc)) {
    const HloValue* value = p.first;
    const HloInstruction* instr = value->instruction();
    if (instr->opcode() == HloOpcode::kParameter &&
        instr->parent() == instr->GetModule()->entry_computation()) {
      return instr;
    }
  }
  return nullptr;
}

// Returns root module output instruction corresponding to the allocation or
// nullptr.
static const HloInstruction* GetOutputInstruction(
    const BufferAssignment& assignment, const BufferAllocation& alloc) {
  // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
  for (const auto& p : assignment.assigned_buffers(alloc)) {
    const HloValue* value = p.first;
    for (const HloPosition& position : value->positions()) {
      const HloInstruction* instr = position.instruction;
      if (position.index.empty() &&
          instr->parent()->root_instruction() == instr &&
          instr->parent()->IsEntryComputation()) {
        return instr;
      }
    }
  }
  return nullptr;
}

std::string BufferAllocation::ToShortString(bool human_readable_size) const {
  std::string output;
  if (human_readable_size) {
    StrAppendFormat(&output, "allocation %d: size %s", index_,
                    HumanReadableNumBytes(size()));
  } else {
    StrAppendFormat(&output, "allocation %d: size %d", index_, size());
  }
  if (color() != 0) {
    StrAppend(&output, ", color ", color());
  }
  if (page_id() != -1) {
    StrAppend(&output, ", page ", page_id());
  }
  if (is_entry_computation_parameter()) {
    StrAppend(&output, ", parameter ", parameter_number(), " at ShapeIndex ",
              param_shape_index().ToString());
  }
  if (is_constant()) {
    StrAppend(&output, ", constant");
  }
  if (is_persistent()) {
    StrAppend(&output, ", persistent");
  }
  if (is_thread_local()) {
    StrAppend(&output, ", thread-local");
  }
  if (maybe_live_out()) {
    StrAppend(&output, ", maybe-live-out");
  }
  if (IsPreallocatedTempBuffer()) {
    StrAppend(&output, ", preallocated-temp");
  }
  StrAppend(&output, ":\n");
  return output;
}

std::string BufferAllocation::ToString() const { return ToShortString(); }

std::string BufferAssignment::AllocationToString(
    const BufferAllocation& allocation) const {
  std::string output;
  StrAppendFormat(&output, "allocation %d: size %d", allocation.index(),
                  allocation.size());
  if (allocation.color() != 0) {
    StrAppend(&output, ", color ", allocation.color());
  }
  if (allocation.page_id() != -1) {
    StrAppend(&output, ", page ", allocation.page_id());
  }
  if (allocation.is_entry_computation_parameter()) {
    const HloInstruction* param =
        GetEntryParameterInstruction(*this, allocation);
    StrAppend(&output, ", parameter ", allocation.parameter_number(),
              ", shape |",
              param ? ShapeUtil::GetSubshape(param->shape(),
                                             allocation.param_shape_index())
                          .ToString(/*print_layout=*/false)
                    : "<unknown shape>",
              "| at ShapeIndex ", allocation.param_shape_index().ToString());
  }
  if (const HloInstruction* instr = GetOutputInstruction(*this, allocation)) {
    StrAppend(&output, ", output shape is |",
              instr->shape().ToString(/*print_layout=*/false), "|");
  }
  if (allocation.is_constant()) {
    StrAppend(&output, ", constant");
  }
  if (allocation.is_thread_local()) {
    StrAppend(&output, ", thread-local");
  }
  if (allocation.maybe_live_out()) {
    StrAppend(&output, ", maybe-live-out");
  }
  if (allocation.IsPreallocatedTempBuffer()) {
    StrAppend(&output, ", preallocated-temp");
  }
  StrAppend(&output, ":\n");
  const AllocationValues& vals = values(allocation);
  // Dump the assigned buffers ordered by id.
  std::vector<const HloValue*> sorted_buffers;
  // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
  for (const auto& buffer_offset_size : vals.assigned_buffers) {
    sorted_buffers.push_back(buffer_offset_size.first);
  }
  absl::c_sort(sorted_buffers, &CompareHloValuesById);
  for (const HloValue* buffer : sorted_buffers) {
    const BufferAllocation::OffsetSize& offset_size =
        FindOrDie(vals.assigned_buffers, buffer);
    StrAppend(&output,
              absl::StrFormat(
                  " value: %s (size=%d,offset=%d): %s\n",
                  buffer->ToShortString(), offset_size.size, offset_size.offset,
                  ShapeUtil::HumanStringWithLayout(buffer->shape())));
  }
  // Report any buffers that reused this allocation's free space despite having
  // a different color. They are already listed above; this makes the
  // cross-color reuse explicit for humans reading the dump.
  if (!vals.cross_color_buffers.empty()) {
    std::vector<const HloValue*> sorted_reused(vals.cross_color_buffers.begin(),
                                               vals.cross_color_buffers.end());
    absl::c_sort(sorted_reused, &CompareHloValuesById);
    StrAppend(&output, " reused by buffers of a different color:\n");
    for (const HloValue* buffer : sorted_reused) {
      StrAppend(&output,
                absl::StrFormat("  value: %s (color=%d)\n",
                                buffer->ToShortString(), buffer->color()));
    }
  }
  return output;
}

std::ostream& operator<<(std::ostream& out, const BufferAllocation& buffer) {
  out << buffer.ToString();
  return out;
}

std::ostream& operator<<(std::ostream& out, const BufferAllocation::Slice& s) {
  out << s.ToString();
  return out;
}

void BufferAssignment::InitCaches() {
  HloValue::Id max_value_id = -1;
  for (const HloValue* value : dataflow_analysis().values()) {
    max_value_id = std::max(max_value_id, value->id());
  }
  const size_t num_value_ids = static_cast<size_t>(max_value_id + 1);
  allocation_index_for_value_id_.assign(num_value_ids, -1);
  value_lives_out_.assign(num_value_ids, 0);
  value_must_not_live_out_.assign(num_value_ids, kMustNotLiveOutUncomputed);

  HloBuffer::Id max_buffer_id = -1;
  for (const HloBuffer& buffer : alias_analysis_->buffers()) {
    max_buffer_id = std::max(max_buffer_id, buffer.id());
  }
  const size_t num_buffer_ids = static_cast<size_t>(max_buffer_id + 1);
  cached_buffer_sizes_.assign(num_buffer_ids, kUncomputedBufferSize);
  buffer_lives_out_.assign(num_buffer_ids, 0);
  buffer_must_not_live_out_.assign(num_buffer_ids, kMustNotLiveOutUncomputed);

  for (const HloBuffer* live_out_buffer : alias_analysis_->LiveOutBuffers()) {
    buffer_lives_out_[live_out_buffer->id()] = 1;
    for (const HloValue* value : live_out_buffer->values()) {
      value_lives_out_[value->id()] = 1;
    }
  }

  if (hlo_live_range_ != nullptr) {
    live_ranges_by_value_id_.resize(num_value_ids);
    const auto& buffer_live_ranges = hlo_live_range_->buffer_live_ranges();
    for (const HloValue* value : dataflow_analysis().values()) {
      if (auto it = buffer_live_ranges.find(value);
          it != buffer_live_ranges.end()) {
        live_ranges_by_value_id_[value->id()] =
            ValueLiveRange{it->second.start, it->second.end};
      }
    }
  }
}

bool BufferAssignment::HasAllocation(const HloValue& value) const {
  return HasAllocation(value.id());
}

bool BufferAssignment::HasAllocation(HloValue::Id value_id) const {
  return value_id >= 0 &&
         static_cast<size_t>(value_id) <
             allocation_index_for_value_id_.size() &&
         allocation_index_for_value_id_[value_id] >= 0;
}

bool BufferAssignment::HasAllocation(const HloBuffer& buffer) const {
  return HasAllocation(buffer.values()[0]->id());
}

const BufferAllocation& BufferAssignment::GetAssignedAllocation(
    const HloValue& value) const {
  CHECK(HasAllocation(value.id()));
  return GetAllocation(allocation_index_for_value_id_[value.id()]);
}

const BufferAllocation& BufferAssignment::GetAssignedAllocation(
    const HloBuffer& hlo_buffer) const {
  return GetAssignedAllocation(*hlo_buffer.values()[0]);
}

BufferAllocation* BufferAssignment::GetMutableAssignedAllocation(
    const HloBuffer& buffer) {
  return const_cast<BufferAllocation*>(&GetAssignedAllocation(buffer));
}

std::set<BufferAllocation::Slice> BufferAssignment::GetAllSlices(
    const HloInstruction* instruction, const ShapeIndex& index) const {
  std::set<BufferAllocation::Slice> result;
  for (const HloValue* value :
       dataflow_analysis().GetValueSet(instruction, index).values()) {
    if (HasAllocation(*value)) {
      result.insert(GetAssignedSlice(*value));
    }
  }
  return result;
}

const BufferAllocation& BufferAssignment::GetAllocation(
    BufferAllocation::Index index) const {
  DCHECK_GE(index, 0);
  DCHECK_LT(index, allocations_.size());
  return allocations_[index];
}

const BufferAllocation* BufferAssignment::GetInstructionAllocation(
    const HloInstruction* hlo, const ShapeIndex& shape_index) const {
  const HloValue* value =
      dataflow_analysis().GetValueSet(hlo, shape_index).values()[0];

  if (!HasAllocation(*value)) {
    return nullptr;
  }

  const BufferAllocation& instruction_allocation =
      GetAssignedAllocation(*value);
  return &instruction_allocation;
}

BufferAllocation* BufferAssignment::GetMutableAllocation(
    BufferAllocation::Index index) {
  return const_cast<BufferAllocation*>(&GetAllocation(index));
}

bool BufferAssignment::HasAllocationAt(const HloInstruction* instruction,
                                       const ShapeIndex& index) const {
  return absl::c_any_of(
      dataflow_analysis().GetValueSet(instruction, index).values(),
      [this](const HloValue* value) { return HasAllocation(*value); });
}

bool BufferAssignment::HasTopLevelAllocation(
    const HloInstruction* instruction) const {
  return HasAllocationAt(instruction, /*index=*/{});
}

absl::StatusOr<BufferAllocation::Slice> BufferAssignment::GetUniqueSlice(
    const HloInstruction* instruction, const ShapeIndex& index) const {
  VLOG(3) << "Trying to find unique slice for " << instruction->name() << " ["
          << index << "]";
  BufferAllocation::Slice result;
  for (const HloValue* value :
       dataflow_analysis().GetValueSet(instruction, index).values()) {
    VLOG(3) << "Examining value " << *value;
    if (HasAllocation(*value)) {
      VLOG(3) << "Has allocation";
      const BufferAllocation::Slice slice = GetAssignedSlice(*value);
      if (result.allocation() == nullptr) {
        result = slice;
      } else if (result != slice) {
        return FailedPrecondition(
            "BufferAllocation::Slice for instruction %s at index %s cannot "
            "be determined at compile-time.",
            instruction->name(), index.ToString());
      }
    } else {
      VLOG(3) << "No allocation";
    }
  }
  if (result.allocation() == nullptr) {
    return FailedPrecondition(
        "BufferAllocation::Slice not assigned for instruction %s at index %s",
        instruction->name(), index.ToString());
  }
  return result;
}

absl::StatusOr<Shape> BufferAssignment::GetShapeForUniqueSlice(
    const HloInstruction* instruction, const ShapeIndex& index) const {
  VLOG(3) << "Trying to find shape for unique slice for " << instruction->name()
          << " [" << index << "]";
  std::optional<Shape> result;
  for (const HloValue* value :
       dataflow_analysis().GetValueSet(instruction, index).values()) {
    VLOG(3) << "Examining value " << *value;
    if (HasAllocation(*value)) {
      VLOG(3) << "Has allocation";
      if (result == std::nullopt) {
        result = value->shape();
      } else if (result != value->shape()) {
        return FailedPrecondition(
            "Shape for instruction %s at index %s cannot "
            "be determined at compile-time.",
            instruction->name(), index.ToString());
      }
    } else {
      VLOG(3) << "No allocation";
    }
  }
  if (result == std::nullopt) {
    return FailedPrecondition(
        "BufferAllocation::Slice not assigned for instruction %s at index %s",
        instruction->name(), index.ToString());
  }
  return *result;
}

absl::StatusOr<BufferAllocation::Slice>
BufferAssignment::GetUniqueTopLevelSlice(
    const HloInstruction* instruction) const {
  return GetUniqueSlice(instruction, /*index=*/{});
}

bool BufferAssignment::SharesSliceAtIndex(
    const HloInstruction* hlo_a, const ShapeIndex& shape_index_a,
    const HloInstruction* hlo_b, const ShapeIndex& shape_index_b) const {
  return GetUniqueSlice(hlo_a, shape_index_a).value() ==
         GetUniqueSlice(hlo_b, shape_index_b).value();
}

bool BufferAssignment::HaveDisjointSlices(const HloInstruction* hlo_a,
                                          const HloInstruction* hlo_b) const {
  using SliceSet = flat_hash_set<BufferAllocation::Slice>;
  // Gets the slices all of instr's subshapes.  If any subshape doesn't have an
  // assigned slice, returns the empty set.
  auto collect_slices = [&](const HloInstruction* instr) -> SliceSet {
    SliceSet slices;
    absl::Status status = ShapeUtil::ForEachSubshapeWithStatus(
        instr->shape(),
        [&](const Shape& /*subshape*/,
            const ShapeIndex& index) -> absl::Status {
          auto shape_slices = GetAllSlices(instr, index);
          if (shape_slices.empty()) {
            return InvalidArgument("No slices assigned to part of instr.");
          }
          slices.insert(shape_slices.begin(), shape_slices.end());
          return absl::OkStatus();
        });
    if (!status.ok()) {
      return {};
    }
    return slices;
  };

  SliceSet slices_a = collect_slices(hlo_a);
  SliceSet slices_b = collect_slices(hlo_b);
  // hlo_a and hlo_b have disjoint slices if collect_slices succeeded (i.e.
  // didn't return the empty set) for both HLOs, and the two resulting sets of
  // slices are disjoint.
  return !slices_a.empty() && !slices_b.empty() &&
         absl::c_none_of(slices_a, [&](const BufferAllocation::Slice& slice) {
           return slices_b.contains(slice);
         });
}

absl::StatusOr<BufferAllocation::Slice>
BufferAssignment::GetUniqueTopLevelOutputSlice() const {
  return GetUniqueTopLevelSlice(
      module_->entry_computation()->root_instruction());
}

BufferAllocation* BufferAssignment::NewEmptyAllocation(
    int64_t size, LogicalBuffer::Color color) {
  BufferAllocation::Index index = allocations_.size();
  allocations_.emplace_back(index, size, color);
  allocation_values_.emplace_back();
  DCHECK_EQ(allocations_.size(), allocation_values_.size());
  BufferAllocation* allocation = &allocations_.back();
  return allocation;
}

absl::StatusOr<BufferAllocation*> BufferAssignment::AddPersistentAllocation(
    int64_t size, std::vector<uint8_t> initial_data) {
  TF_RET_CHECK(size > 0) << "Persistent allocation size must be positive";
  TF_RET_CHECK(initial_data.empty() ||
               static_cast<int64_t>(initial_data.size()) == size)
      << "Initial data has " << initial_data.size() << " bytes, expected "
      << size;
  BufferAllocation* allocation =
      NewEmptyAllocation(size, Layout::kDefaultMemorySpace);
  allocation->set_persistent(true);
  allocation->set_initial_data(std::move(initial_data));
  stats_.persistent_allocation_count++;
  stats_.persistent_allocation_bytes += size;
  stats_.total_allocation_count++;
  stats_.total_allocation_bytes += size;
  return allocation;
}

absl::StatusOr<BufferAllocation*> BufferAssignment::NewAllocation(
    const HloBuffer& buffer, int64_t size, int64_t offset) {
  ABSL_ASSIGN_OR_RETURN(auto color, buffer.color());
  BufferAllocation* allocation = NewEmptyAllocation(offset + size, color);
  ABSL_RETURN_IF_ERROR(AddAssignment(allocation, buffer, offset, size));
  mutable_values(allocation).peak_buffers.push_back(buffer.values()[0]);
  return allocation;
}

absl::Status BufferAssignment::AddAssignment(BufferAllocation* allocation,
                                             const HloBuffer& buffer,
                                             int64_t offset, int64_t size) {
  DCHECK(allocation->is_reusable() || assigned_buffers(*allocation).empty())
      << "Non-reusable allocation already assigned a buffer: "
      << AllocationToString(*allocation);

  for (const HloValue* buffer_value : buffer.values()) {
    DCHECK(!HasAllocation(buffer_value->id()))
        << "BufferValue " << buffer_value << " already has an allocation.";
    ABSL_RETURN_IF_ERROR(
        AddAssignmentToAllocation(allocation, *buffer_value, offset, size,
                                  GetValueLiveRange(buffer_value->id())));
    allocation_index_for_value_id_[buffer_value->id()] = allocation->index();
    ++num_assigned_values_;
  }

  if (BufferLivesOut(buffer)) {
    VLOG(3) << "HloBuffer lives out: " << buffer.ToString();
    VLOG(3) << "Set maybe live out: " << AllocationToString(*allocation);
    allocation->set_maybe_live_out(true);
  }
  return absl::OkStatus();
}

absl::Status BufferAssignment::AddAssignment(BufferAllocation* allocation,
                                             const HloValue& value,
                                             int64_t offset, int64_t size) {
  ABSL_RETURN_IF_ERROR(AddAssignmentToAllocation(allocation, value, offset, size,
                                            GetValueLiveRange(value.id())));
  if (allocation_index_for_value_id_[value.id()] < 0) {
    ++num_assigned_values_;
  }
  allocation_index_for_value_id_[value.id()] = allocation->index();
  if (ValueLivesOut(value)) {
    VLOG(3) << "HloValue lives out: " << value.ToString();
    VLOG(3) << "Set maybe live out: " << AllocationToString(*allocation);
    allocation->set_maybe_live_out(true);
  }
  return absl::OkStatus();
}

// Combines allocations of temporary buffers of the same color into one big
// BufferAllocation.
absl::Status BufferAssignment::CombineTempAllocations(
    std::optional<BufferValue::Color> temp_buffer_color,
    absl::Span<const std::optional<int64_t>> fixed_offset_for_value) {
  VLOG(1) << "CombineTempAllocations()";
  DCHECK_EQ(allocations_.size(), allocation_values_.size());
  // All temp allocations, including the ones combined by an earlier call, are
  // processed below, so the total is recomputed from scratch.
  temp_allocation_total_size_ = 0;

  // Move all temp allocations into a single run at the end of the allocations
  // vector. While `allocations_` is partitioned and sorted, each
  // `BufferAllocation` retains its original `index()` into `allocation_values_`
  // until the final re-indexing pass below.
  const auto first_temp_it =
      std::partition(allocations_.begin(), allocations_.end(),
                     [](const BufferAllocation& allocation) {
                       return !allocation.IsPreallocatedTempBuffer();
                     });
  // Stores the combined allocations.
  std::vector<BufferAllocation> combined_allocations;
  // Reserve the max possible size we'd need to ensure pointer stability.
  combined_allocations.reserve(allocations_.end() - first_temp_it);
  auto get_fixed_offset = [&](const HloValue* val) -> std::optional<int64_t> {
    if (fixed_offset_for_value.empty()) {
      return std::nullopt;
    }
    DCHECK_GE(val->id(), 0);
    DCHECK_LT(static_cast<size_t>(val->id()), fixed_offset_for_value.size());
    return fixed_offset_for_value[val->id()];
  };
  // Prioritize temp allocations requiring a fixed offset of zero so that they
  // are placed first at offset 0 within the combined allocation, allowing other
  // temp allocations of the same color to be placed on top.
  auto has_zero_fixed_offset_fn = [&](const BufferAllocation& alloc) {
    if (fixed_offset_for_value.empty()) {
      return false;
    }
    for (const auto& buffer_offset_size :
         // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
         allocation_values_[alloc.index()].assigned_buffers) {
      const HloValue* val = buffer_offset_size.first;
      std::optional<int64_t> req_offset = get_fixed_offset(val);
      if (req_offset.has_value() && *req_offset == 0 &&
          buffer_offset_size.second.offset == 0) {
        return true;
      }
    }
    return false;
  };

  // Holds the pointer to a combined allocation of each (color, page), if any.
  absl::flat_hash_map<std::pair<BufferValue::Color, int64_t>, BufferAllocation*>
      combined_allocation_map;
  // Write `*temp_buffer_color` to uncolored default allocations (color 0)
  // before scanning `kPagingColor` page IDs below.
  if (temp_buffer_color.has_value()) {
    for (auto it = first_temp_it; it != allocations_.end(); ++it) {
      if (it->color() == 0) {
        it->set_color(*temp_buffer_color);
      }
    }
  }
  const int64_t page_size_bytes = module_->config().page_size_kib() * 1024;
  // Find the first unused virtual page ID for kPagingColor so allocations that
  // overflow or have fixed offsets receive unique page IDs when split off.
  int64_t next_fresh_page_id = 0;
  if (page_size_bytes > 0) {
    for (auto it = first_temp_it; it != allocations_.end(); ++it) {
      if (it->color() == kPagingColor) {
        next_fresh_page_id = std::max(next_fresh_page_id, it->page_id() + 1);
      }
    }
  }
  absl::flat_hash_set<int64_t> used_page_ids;
  auto push_combined_allocation = [&](BufferAllocation&& alloc,
                                      bool use_page_constraint) {
    if (use_page_constraint && !used_page_ids.insert(alloc.page_id()).second) {
      const int64_t fresh_page_id = next_fresh_page_id++;
      alloc.set_page_id(fresh_page_id);
      used_page_ids.insert(fresh_page_id);
    }
    combined_allocations.push_back(std::move(alloc));
  };

  if (!fixed_offset_for_value.empty() || page_size_bytes > 0) {
    std::stable_sort(first_temp_it, allocations_.end(),
                     [&](const BufferAllocation& a, const BufferAllocation& b) {
                       bool a_zero = has_zero_fixed_offset_fn(a);
                       bool b_zero = has_zero_fixed_offset_fn(b);
                       if (a_zero != b_zero) {
                         return a_zero > b_zero;
                       }
                       if (page_size_bytes > 0) {
                         // Process larger allocations such as multi page heap
                         // simulator results before smaller unpaged allocations
                         // that default to page_id 0 so small allocations can
                         // pack into free space at the tail of existing
                         // pages.
                         return a.size() > b.size();
                       }
                       return false;
                     });
  }

  // Walk over the run of temp allocations, collecting the allocations belonging
  // to the same color.
  for (auto it = first_temp_it; it != allocations_.end(); ++it) {
    BufferAllocation& temp_allocation = *it;
    AllocationValues& temp_vals = allocation_values_[temp_allocation.index()];
    BufferValue::Color color = temp_allocation.color();
    int64_t page = temp_allocation.page_id();
    const bool use_page_constraint =
        page_size_bytes > 0 && color == kPagingColor;
    bool has_fixed_offset = false;
    bool all_fixed_offsets_are_zero = true;
    if (!fixed_offset_for_value.empty()) {
      // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
      for (const auto& [val, slice] : temp_vals.assigned_buffers) {
        std::optional<int64_t> offset = get_fixed_offset(val);
        if (offset.has_value()) {
          has_fixed_offset = true;
          if (*offset != 0 || slice.offset != 0) {
            all_fixed_offsets_are_zero = false;
          }
        }
      }
    }
    // Allocations with non-zero fixed offset requirements cannot be safely
    // merged into a combined allocation at base 0.
    if (has_fixed_offset && !all_fixed_offsets_are_zero) {
      push_combined_allocation(std::move(temp_allocation), use_page_constraint);
      continue;
    }

    auto combined_it = combined_allocation_map.find({color, page});
    if (combined_it == combined_allocation_map.end()) {
      // We have found the first temp allocation of this color. Collect
      // the other temp allocations of the same color into it subject to the
      // size constraint.
      VLOG(1) << "Combined temp allocation for color " << color << " page "
              << page << " is: " << temp_allocation;
      push_combined_allocation(std::move(temp_allocation), use_page_constraint);
      combined_allocation_map.emplace(std::make_pair(color, page),
                                      &combined_allocations.back());
      continue;
    }
    // Any subsequent fixed-offset-0 allocation interfered with the first one
    // during MaybeAssignBuffer and cannot be shifted to a non-zero base offset.
    if (has_fixed_offset) {
      push_combined_allocation(std::move(temp_allocation), use_page_constraint);
      continue;
    }
    int64_t alignment = color_alignment_(color);
    int64_t base = RoundUpTo(combined_it->second->size(), alignment);
    auto fits_in_page = [&](int64_t aligned_base) {
      return aligned_base < page_size_bytes &&
             temp_allocation.size() <= page_size_bytes - aligned_base;
    };
    if (use_page_constraint && !fits_in_page(base)) {
      for (BufferAllocation& candidate : combined_allocations) {
        if (candidate.color() == color) {
          const int64_t candidate_base = RoundUpTo(candidate.size(), alignment);
          if (fits_in_page(candidate_base)) {
            combined_it->second = &candidate;
            base = candidate_base;
            break;
          }
        }
      }
    }
    if (use_page_constraint
            ? !fits_in_page(base)
            : (combined_it->second->size() + temp_allocation.size() >=
               multiheap_size_constraint_per_heap_)) {
      // We cannot put more into the current combined_it. So, appoint a new
      // combined_it.
      VLOG(1) << "Due to size constraint, reset temp allocation for color "
              << color << " to: " << temp_allocation;
      push_combined_allocation(std::move(temp_allocation), use_page_constraint);
      combined_it->second = &combined_allocations.back();
      continue;
    }

    // If we got here, temp_allocation is still valid, since all the paths
    // that `std::move` it continue.
    BufferAllocation* combined_allocation = combined_it->second;
    AllocationValues& combined_vals =
        allocation_values_[combined_allocation->index()];
    VLOG(1) << "Combined allocation (page " << combined_allocation->page_id()
            << ") absorbing temp allocation: " << temp_allocation;

    // Each temp allocation is placed end-to-end, accounting for alignment.
    // The offset of each buffer in the combined allocation is computed from
    // the base offset of the allocation.
    combined_allocation->set_size(base + temp_allocation.size());
    // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
    for (const auto& buffer_offset_size : temp_vals.assigned_buffers) {
      const HloValue* value = buffer_offset_size.first;
      const int64_t offset = buffer_offset_size.second.offset;
      const int64_t size = buffer_offset_size.second.size;
      ABSL_RETURN_IF_ERROR(
          AddAssignmentToAllocation(combined_allocation, *value, base + offset,
                                    size, GetValueLiveRange(value->id())));
    }
    if (!temp_vals.heap_traces.empty()) {
      CHECK_EQ(temp_vals.heap_traces.size(), 1);
      combined_vals.heap_traces.push_back(temp_vals.heap_traces.front());
      combined_vals.heap_traces.back().set_buffer_allocation_index(
          combined_allocation->index());
    }

    combined_vals.peak_buffers.insert(combined_vals.peak_buffers.end(),
                                      temp_vals.peak_buffers.begin(),
                                      temp_vals.peak_buffers.end());

    // Carry over the cross-color reuse reporting info from the absorbed
    // allocation so the combined allocation's dump still reflects it.
    combined_vals.cross_color_buffers.insert(
        combined_vals.cross_color_buffers.end(),
        temp_vals.cross_color_buffers.begin(),
        temp_vals.cross_color_buffers.end());
  }
  // Replace all existing temporary allocations with the new combined
  // allocations.
  allocations_.erase(first_temp_it, allocations_.end());
  for (BufferAllocation& combined : combined_allocations) {
    temp_allocation_total_size_ += combined.size();
    allocations_.push_back(std::move(combined));
  }

  // Update allocation indices to their new positions and rebuild
  // `allocation_values_` in lockstep.
  std::fill(allocation_index_for_value_id_.begin(),
            allocation_index_for_value_id_.end(), -1);
  num_assigned_values_ = 0;
  std::vector<AllocationValues> new_allocation_values;
  new_allocation_values.reserve(allocations_.size());
  for (BufferAllocation::Index index = 0; index < allocations_.size();
       ++index) {
    BufferAllocation& allocation = allocations_[index];
    AllocationValues vals = std::move(allocation_values_[allocation.index()]);
    allocation.set_index(index);
    for (HeapSimulatorTrace& trace : vals.heap_traces) {
      trace.set_buffer_allocation_index(index);
    }
    for (const HloValue* value : vals.assigned_values) {
      allocation_index_for_value_id_[value->id()] = index;
      ++num_assigned_values_;
    }
    new_allocation_values.push_back(std::move(vals));
  }
  allocation_values_ = std::move(new_allocation_values);
  DCHECK_EQ(allocations_.size(), allocation_values_.size());
  return absl::OkStatus();
}

void BufferAssignment::RestoreStateForColors(
    const State& state,
    const absl::flat_hash_set<LogicalBuffer::Color>& colors) {
  DCHECK_EQ(allocations_.size(), allocation_values_.size());
  DCHECK_EQ(state.allocations.size(), state.allocation_values.size());
  size_t write = 0;
  for (size_t read = 0; read < allocations_.size(); ++read) {
    if (!colors.contains(allocations_[read].color())) {
      if (write != read) {
        allocations_[write] = std::move(allocations_[read]);
        allocation_values_[write] = std::move(allocation_values_[read]);
      }
      ++write;
    }
  }
  allocations_.erase(allocations_.begin() + write, allocations_.end());
  allocation_values_.erase(allocation_values_.begin() + write,
                           allocation_values_.end());
  for (size_t i = 0; i < state.allocations.size(); ++i) {
    if (colors.contains(state.allocations[i].color())) {
      allocations_.push_back(state.allocations[i]);
      allocation_values_.push_back(state.allocation_values[i]);
    }
  }
  DCHECK_EQ(allocations_.size(), allocation_values_.size());

  temp_allocation_total_size_ = 0;
  std::fill(allocation_index_for_value_id_.begin(),
            allocation_index_for_value_id_.end(), -1);
  num_assigned_values_ = 0;
  // NOLINTNEXTLINE : the order of the loop is not important.
  for (LogicalBuffer::Color color : colors) {
    auto it = state.fragmentation_bytes_by_color.find(color);
    if (it != state.fragmentation_bytes_by_color.end()) {
      fragmentation_bytes_by_color_[color] = it->second;
    } else {
      fragmentation_bytes_by_color_.erase(color);
    }
  }
  stats_ = Stats();
  for (BufferAllocation::Index index = 0; index < allocations_.size();
       ++index) {
    BufferAllocation& allocation = allocations_[index];
    AllocationValues& vals = allocation_values_[index];
    allocation.set_index(index);
    for (HeapSimulatorTrace& trace : vals.heap_traces) {
      trace.set_buffer_allocation_index(index);
    }
    if (allocation.IsPreallocatedTempBuffer()) {
      temp_allocation_total_size_ += allocation.size();
    }
    for (const HloValue* value : vals.assigned_values) {
      allocation_index_for_value_id_[value->id()] = index;
      ++num_assigned_values_;
    }
  }
}

void BufferAssignment::ClearAllocationsForColors(
    const absl::flat_hash_set<LogicalBuffer::Color>& colors) {
  RestoreStateForColors({}, colors);
}

void BufferAssignment::ComputeSummaryStats() {
  for (auto& allocation : Allocations()) {
    if (allocation.is_entry_computation_parameter()) {
      stats_.parameter_allocation_count++;
      stats_.parameter_allocation_bytes += allocation.size();
    }
    if (allocation.is_constant()) {
      stats_.constant_allocation_count++;
      stats_.constant_allocation_bytes += allocation.size();
    }
    if (allocation.is_persistent()) {
      stats_.persistent_allocation_count++;
      stats_.persistent_allocation_bytes += allocation.size();
    }
    if (allocation.maybe_live_out()) {
      stats_.maybe_live_out_allocation_count++;
      stats_.maybe_live_out_allocation_bytes += allocation.size();
    }
    if (allocation.IsPreallocatedTempBuffer()) {
      stats_.preallocated_temp_allocation_count++;
      stats_.preallocated_temp_allocation_bytes += allocation.size();
    }
    stats_.total_allocation_count++;
    stats_.total_allocation_bytes += allocation.size();
  }
  if (!fragmentation_bytes_by_color_.empty()) {
    stats_.preallocated_temp_fragmentation_bytes = 0;
    for (const auto& [color, bytes] : fragmentation_bytes_by_color_) {
      stats_.preallocated_temp_fragmentation_bytes += bytes;
    }
  }
}

absl::StatusOr<int64_t> BufferAssignment::ComputeTotalFragmentationBytes(
    const AliasInfo* alias_info) const {
  // Only compute total fragmentation if all computations have schedules.
  HloSchedule schedule(module_);
  bool schedule_complete = true;
  for (const auto& computation : module_->computations()) {
    if (!computation->IsFusionComputation()) {
      const HloInstructionSequence* sequence =
          hlo_ordering().SequentialOrder(*computation);
      if (sequence == nullptr) {
        schedule_complete = false;
      } else {
        schedule.set_sequence(computation, *sequence);
      }
    }
  }
  if (schedule_complete) {
    ABSL_RETURN_IF_ERROR(schedule.Verify());
    ABSL_ASSIGN_OR_RETURN(
        const int64_t min_size,
        HeapSimulator::MinimumMemoryForModule(schedule, alias_analysis(),
                                              alias_info, &buffer_size_));
    return stats_.total_allocation_bytes - stats_.persistent_allocation_bytes -
           min_size;
  }
  return -1;
}

std::string BufferAssignment::StatsString(const AliasInfo* alias_info) const {
  std::string s;
  StrAppendFormat(&s, "BufferAssignment stats:\n");
  StrAppendFormat(&s, "             parameter allocation: %10s\n",
                  HumanReadableNumBytes(stats_.parameter_allocation_bytes));
  StrAppendFormat(&s, "              constant allocation: %10s\n",
                  HumanReadableNumBytes(stats_.constant_allocation_bytes));
  StrAppendFormat(&s, "            persistent allocation: %10s\n",
                  HumanReadableNumBytes(stats_.persistent_allocation_bytes));
  StrAppendFormat(
      &s, "        maybe_live_out allocation: %10s\n",
      HumanReadableNumBytes(stats_.maybe_live_out_allocation_bytes));
  StrAppendFormat(
      &s, "     preallocated temp allocation: %10s\n",
      HumanReadableNumBytes(stats_.preallocated_temp_allocation_bytes));
  if (stats_.preallocated_temp_fragmentation_bytes >= 0) {
    const double percent = 100. * stats_.preallocated_temp_fragmentation_bytes /
                           stats_.preallocated_temp_allocation_bytes;
    StrAppendFormat(
        &s, "  preallocated temp fragmentation: %10s (%.2f%%)\n",
        HumanReadableNumBytes(stats_.preallocated_temp_fragmentation_bytes),
        percent);
  }
  StrAppendFormat(&s, "                 total allocation: %10s\n",
                  HumanReadableNumBytes(stats_.total_allocation_bytes));
  auto total_fragmentation_bytes = ComputeTotalFragmentationBytes(alias_info);
  if (total_fragmentation_bytes.ok() && *total_fragmentation_bytes >= 0) {
    const double percent =
        100. * *total_fragmentation_bytes / stats_.total_allocation_bytes;
    StrAppendFormat(&s, "              total fragmentation: %10s (%.2f%%)\n",
                    HumanReadableNumBytes(*total_fragmentation_bytes), percent);
  }
  return s;
}

std::string BufferAssignment::ToString() const {
  std::string output;
  absl::StrAppend(&output, "BufferAssignment:\n");
  for (auto& allocation : allocations_) {
    absl::StrAppend(&output, AllocationToString(allocation));
  }
  return output;
}

std::string BufferAssignment::ValuesToString() const {
  std::string output;
  std::vector<const HloValue*> used_values;
  int64_t total_size = 0;
  for (auto& allocation : allocations_) {
    total_size += allocation.size();
    // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
    for (const auto& p : assigned_buffers(allocation)) {
      used_values.push_back(p.first);
    }
  }
  absl::StrAppend(&output, "\nTotal bytes used: ", total_size, " (",
                  HumanReadableNumBytes(total_size), ")\n");
  absl::StrAppend(&output, "\nUsed values:\n");
  absl::c_sort(used_values, &CompareHloValuesById);
  for (const HloValue* value : used_values) {
    absl::StrAppend(&output, value->ToString());
  }
  return output;
}

std::string BufferAssignment::MemoryUsageReport(float percentile,
                                                int64_t more_than_k,
                                                bool print_shape_layout) const {
  MemoryUsageReportProto proto =
      GetMemoryUsageReportProto(percentile, more_than_k);
  std::string report;
  for (const auto& memory_space_entry :
       proto.memory_space_allocation_entries()) {
    int32_t color = memory_space_entry.has_memory_space_color()
                        ? memory_space_entry.memory_space_color()
                        : 0;
    StrAppend(&report, "Memory Space: ", GetMemorySpaceName(color),
              " (color=", color, ")\n");
    StrAppend(&report, "Total bytes: ", memory_space_entry.total_bytes(), " (",
              HumanReadableNumBytes(memory_space_entry.total_bytes()), ")\n");
    for (const auto& entry : memory_space_entry.allocation_entries()) {
      StrAppend(&report, entry.hlo_text(), "\n");
    }
    StrAppend(&report, "\n");
  }
  return report;
}

std::string BufferAssignment::MemoryUsageReport(
    const BufferAllocation& allocation, absl::string_view prefix,
    float percentile, int64_t more_than_k, bool print_shape_layout) const {
  std::string output;
  const auto& assigned = assigned_buffers(allocation);

  struct OffsetInfo {
    std::vector<const HloValue*> values;
    BufferAllocation::OffsetSize offset_size;
  };

  // Group the values by their offset in the allocation.
  absl::flat_hash_map<int64_t, OffsetInfo> offset_to_buffers;
  std::vector<const HloValue*> sorted_hlo_values;
  sorted_hlo_values.reserve(assigned.size());
  // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
  for (const auto& element : assigned) {
    sorted_hlo_values.push_back(element.first);
  }
  absl::c_sort(sorted_hlo_values, [](const HloValue* a, const HloValue* b) {
    return a->id() < b->id();
  });
  for (const HloValue* value : sorted_hlo_values) {
    const BufferAllocation::OffsetSize& offset_size =
        assigned.find(value)->second;
    OffsetInfo& offset_info = offset_to_buffers[offset_size.offset];
    offset_info.values.push_back(value);
    offset_info.offset_size.offset = offset_size.offset;
    offset_info.offset_size.size =
        std::max(offset_info.offset_size.size, offset_size.size);
  }

  // Sort the offset infos by the max size of the values in the group.
  std::vector<OffsetInfo> sorted_offset_infos;
  int64_t total_size = 0;
  for (auto& element : offset_to_buffers) {
    total_size += element.second.offset_size.size;
    sorted_offset_infos.push_back(std::move(element.second));
  }
  absl::c_sort(sorted_offset_infos,
               [](const OffsetInfo& a, const OffsetInfo& b) {
                 if (a.offset_size.size != b.offset_size.size) {
                   return a.offset_size.size > b.offset_size.size;
                 }
                 // Each HloValue appears in just one OffsetInfo `values`
                 // vector. Therefore we can use the id of any element of the
                 // `values` vector as tie breaker, as long as the `values`
                 // vector has a deterministic order.
                 return a.values.back()->id() < b.values.back()->id();
               });

  StrAppend(&output, prefix,
            "cumulative_size;       size;       offset; used_by_n_values; "
            "shapes_list\n");
  StrAppend(&output, prefix,
            "------------------------------------------------------------\n");
  int64_t cumulative_size = 0;
  int64_t index = 0;
  for (const auto& offset_info : sorted_offset_infos) {
    cumulative_size += offset_info.offset_size.size;
    StrAppendFormat(&output, "%s%9s(%3.0f%%); %10s; %12d; %16d; ", prefix,
                    xla::HumanReadableNumBytes(cumulative_size),
                    100. * cumulative_size / total_size,
                    xla::HumanReadableNumBytes(offset_info.offset_size.size),
                    offset_info.offset_size.offset, offset_info.values.size());

    // Count the number of values with the same shape and append them at the end
    // of the line.
    absl::flat_hash_map<std::string, int64_t> shapes;
    for (auto& value : offset_info.values)
      shapes[value->shape().ToString(print_shape_layout)]++;
    std::vector<std::pair<int64_t, std::string>> sorted_shapes;
    sorted_shapes.reserve(shapes.size());
    for (const auto& entry : shapes) {
      sorted_shapes.emplace_back(entry.second, entry.first);
    }
    absl::c_sort(sorted_shapes);

    StrAppend(&output,
              absl::StrJoin(
                  sorted_shapes, ", ", [](std::string* out, const auto& pair) {
                    if (pair.first == 1) {
                      return absl::StrAppend(out, pair.second);
                    }
                    return absl::StrAppend(out, pair.first, "×", pair.second);
                  }));

    StrAppend(&output, "\n");

    // Skip the rest of the values if they are less than percentile of the
    // total size and not more than k.
    if (++index > more_than_k &&
        total_size - cumulative_size < total_size * percentile) {
      StrAppendFormat(
          &output,
          "%sThe rest %d values are less than %d%% of the total size and not "
          "shown.\n",
          prefix, sorted_offset_infos.size() - index,
          static_cast<int>(percentile * 100));
      break;
    }
  }

  return output;
}

// Returns the largest k buffers present at the point of peak memory usage
// across allocations as a vector of pairs with their corresponding sizes.
std::vector<std::pair<int64_t, const HloValue*>> TopKPeakBuffers(
    uint64_t k, const BufferAssignment& assignment) {
  if (k == 0) {
    return {};
  }
  absl::btree_multimap<int64_t, const HloValue*> topk;
  for (const BufferAllocation& allocation : assignment.Allocations()) {
    const auto& assigned = assignment.assigned_buffers(allocation);
    for (const HloValue* value :
         assignment.PeakMemoryLogicalBuffers(allocation)) {
      int64_t size = assigned.at(value).size;
      if (topk.size() < k) {
        topk.insert({size, value});
      } else {
        auto it = topk.begin();
        if (size > it->first) {
          topk.erase(it);
          topk.insert({size, value});
        }
      }
    }
  }

  // map will iterate smallest first, so reverse it.
  std::vector<std::pair<int64_t, const HloValue*>> topk_descending;
  topk_descending.reserve(topk.size());
  absl::c_reverse_copy(topk, std::back_inserter(topk_descending));
  return topk_descending;
}

std::string BufferAssignment::ToVerboseString(
    const AliasInfo* alias_info, size_t max_buffers_to_show) const {
  std::string output = absl::StrCat("BufferAssignment OOM Debugging.\n",
                                    StatsString(alias_info));

  std::vector<std::pair<int64_t, const HloValue*>> peak_buffers =
      TopKPeakBuffers(max_buffers_to_show, *this);
  std::vector<std::string> buf_strs;
  for (size_t i = 0; i < std::min(max_buffers_to_show, peak_buffers.size());
       ++i) {
    const HloValue* value = peak_buffers[i].second;
    const HloInstruction* instr = value->instruction();
    int64_t size = peak_buffers[i].first;
    buf_strs.push_back(absl::StrCat("\n\tBuffer ", i + 1, ":\n\t\tSize: ",
                                    xla::HumanReadableNumBytes(size)));
    if (!instr->metadata().op_name().empty()) {
      buf_strs.push_back(absl::StrCat(
          "\n\t\tOperator: ", xla::OpMetadataToString(instr->metadata())));
    }
    if (instr->opcode() == HloOpcode::kParameter &&
        (instr->parent() == instr->GetModule()->entry_computation())) {
      // Special case on entry parameters as they sometimes have hundreds of
      // indices in their shapes, and overwhelm the output.
      buf_strs.push_back(absl::StrCat(
          "\n\t\tEntry Parameter Subshape: ",
          ShapeUtil::GetSubshape(instr->shape(), value->index()).ToString()));
    } else {
      // TODO(loreno): change this to a truncated string of the instruction.
      buf_strs.push_back(
          absl::StrCat("\n\t\tXLA Label: ", HloOpcodeString(instr->opcode()),
                       "\n\t\tShape: ", value->shape().ToString()));
    }
    buf_strs.push_back("\n\t\t==========================\n");
  }
  absl::StrAppend(&output, "Peak buffers:", absl::StrJoin(buf_strs, ""));
  return output;
}

std::string BufferAssignment::BufferInfoString() const {
  std::string binfo;
  // Columns in buffer information:
  // buffer_id: int. This value can be used to match the allocation in
  // allocation information.
  // buffer_name: string.
  // offset: int. Starting position of the buffer in the memory space.
  // size: int. Size of the buffer in bytes.
  // definition_time: int. Position in the schedule where the buffer starts
  // being live (inclusive).
  // end_time: int. Position in the schedule where the buffer stops being live
  // (exclusive).
  // num_uses: int. Number of uses of the buffer.
  // use_names: string. This is a semicolon-separated list of string
  // representation of uses.
  // Append the column names.
  absl::StrAppend(&binfo,
                  "buffer_id,buffer_name,offset,size,"
                  "definition_time,end_time,num_uses,use_times,use_names\n");
  const HloLiveRange& live_ranges = hlo_live_range();
  const auto& instruction_schedule = live_ranges.instruction_schedule();
  const auto& buffer_live_ranges = live_ranges.buffer_live_ranges();
  // Sort the buffers by Id.
  std::vector<std::pair<const HloValue*, BufferAllocation::OffsetSize>> buffers;
  for (const BufferAllocation& allocation : allocations_) {
    absl::c_copy(assigned_buffers(allocation), std::back_inserter(buffers));
  }
  absl::c_sort(
      buffers,
      [](const std::pair<const HloValue*, BufferAllocation::OffsetSize>& b1,
         const std::pair<const HloValue*, BufferAllocation::OffsetSize>& b2) {
        return b1.first->id() < b2.first->id();
      });
  for (const auto& buffer_pair : buffers) {
    const HloValue& buffer = *buffer_pair.first;
    const BufferAllocation::OffsetSize& offset_size = buffer_pair.second;
    if (!buffer_live_ranges.contains(&buffer)) {
      continue;
    }
    // Ordering uses by their use position.
    std::vector<std::pair<int64_t, std::string>> uses;
    uses.reserve(buffer.GetUses().size());
    for (const HloUse& use : buffer.GetUses()) {
      uses.emplace_back(instruction_schedule.at(use.instruction),
                        use.ToString());
    }
    absl::c_sort(uses);
    std::vector<int64_t> use_positions;
    std::vector<std::string> use_names;
    use_positions.reserve(uses.size());
    use_names.reserve(uses.size());
    for (const auto& use : uses) {
      use_positions.push_back(use.first);
      use_names.push_back(use.second);
    }
    const int64_t definition_time =
        instruction_schedule.at(buffer.defining_position().instruction);
    const int64_t end_t = buffer_live_ranges.at(&buffer).end;
    absl::StrAppend(&binfo, buffer.id(), ",");
    absl::StrAppend(&binfo, "\"", buffer.ToShortString(), "\",");
    absl::StrAppend(&binfo, offset_size.offset, ",");
    absl::StrAppend(&binfo, offset_size.size, ",");
    absl::StrAppend(&binfo, definition_time, ",");
    absl::StrAppend(&binfo, end_t, ",");
    absl::StrAppend(&binfo, use_positions.size(), ",");
    absl::StrAppend(&binfo, "\"", absl::StrJoin(use_positions, ";"), "\",");
    absl::StrAppend(&binfo, "\"", absl::StrJoin(use_names, ";"), "\"");
    absl::StrAppend(&binfo, "\n");
  }
  return binfo;
}

BufferAssignmentProto BufferAssignment::ToProto() const {
  BufferAssignmentProto proto;
  ToProto(&proto);
  return proto;
}

void BufferAssignment::ToProto(BufferAssignmentProto* proto) const {
  // NOTE: DataflowAnalysis state is serialized here in BufferAssignment,
  // because we need to do the HasAllocation check for each buffer. Otherwise
  // the buffer_size_ call might fail for some backends.
  const HloDataflowAnalysis& dataflow = this->dataflow_analysis();
  proto->mutable_logical_buffers()->Reserve(dataflow.values().size());
  for (BufferValue::Id id = 0; id < dataflow.values().size(); id++) {
    auto& value = dataflow.values().at(id);
    if (HasAllocation(*value)) {
      LogicalBufferProto* pb = proto->add_logical_buffers();
      pb->set_id(value->id());
      pb->set_size(buffer_size_(*value));
      LogicalBufferProto::Location* loc = pb->mutable_defined_at();
      loc->set_instruction_id(value->instruction()->unique_id());
      for (int64_t i : value->index()) {
        loc->add_shape_index(i);
      }
      if (value->has_color()) {
        pb->set_color(value->color());
      }

      // Fill buffer aliases once per HloBuffer (using the first allocated
      // HloValue as the canonical source_buffer_id) to avoid O(K^2) all-pairs
      // serialization when an HloBuffer contains K aliased HloValues.
      const HloBuffer& buffer =
          alias_analysis().GetBufferContainingValue(*value);
      const HloValue* first_allocated_value = nullptr;
      for (const HloValue* v : buffer.values()) {
        if (HasAllocation(*v)) {
          first_allocated_value = v;
          break;
        }
      }
      if (first_allocated_value == value) {
        for (const HloValue* alias : buffer.values()) {
          if (alias->instruction() == value->instruction() &&
              alias->index() == value->index()) {
            continue;  // skip self-aliases
          }
          BufferAssignmentProto::BufferAlias* proto_alias =
              proto->add_buffer_aliases();
          proto_alias->set_source_buffer_id(value->id());
          LogicalBufferProto::Location* aloc = proto_alias->mutable_location();
          aloc->set_instruction_id(alias->instruction()->unique_id());
          for (int64_t i : alias->index()) {
            aloc->add_shape_index(i);
          }
        }
      }
    }
  }
  proto->mutable_buffer_allocations()->Reserve(Allocations().size());
  proto->mutable_peak_buffers()->Reserve(Allocations().size());
  using Entry = std::pair<const HloValue* const, BufferAllocation::OffsetSize>;
  for (const BufferAllocation& allocation : Allocations()) {
    const AllocationValues& vals = values(allocation);
    BufferAllocationProto proto_allocation = allocation.ToProto();
    std::vector<const Entry*> sorted;
    sorted.reserve(vals.assigned_buffers.size());
    // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
    for (const auto& kv : vals.assigned_buffers) {
      sorted.push_back(&kv);
    }
    absl::c_sort(sorted, [](const Entry* a, const Entry* b) {
      return a->first->id() < b->first->id();
    });
    // Although assigned buffers now live in `BufferAssignment` rather than
    // `BufferAllocation`, we still serialize them inside
    // `BufferAllocationProto` because external consumers (e.g. XProf,
    // `ComputePeakMemorySizes`) read `BufferAllocationProto.assigned` directly
    // and AOT requires forward/backward compatibility.
    // TODO(b/530831203): Consider migrating `assigned` to
    // `BufferAssignmentProto` via a staged dual-read/dual-write rollout.
    proto_allocation.mutable_assigned()->Reserve(sorted.size());
    for (const Entry* ptr : sorted) {
      const auto& buffer_offset_size = *ptr;
      BufferAllocationProto::Assigned* proto_assigned =
          proto_allocation.add_assigned();
      proto_assigned->set_logical_buffer_id(buffer_offset_size.first->id());
      proto_assigned->set_offset(buffer_offset_size.second.offset);
      proto_assigned->set_size(buffer_offset_size.second.size);
      proto_assigned->set_element_type(
          buffer_offset_size.first->shape().element_type());
    }
    proto->add_buffer_allocations()->Swap(&proto_allocation);
    for (const HeapSimulatorTrace& heap_trace : vals.heap_traces) {
      *proto->add_heap_simulator_traces() = heap_trace;
    }
    BufferAssignmentProto::PeakBuffers* proto_peak_buffers =
        proto->add_peak_buffers();
    proto_peak_buffers->set_index(allocation.index_);
    for (const auto& buffer : vals.peak_buffers) {
      proto_peak_buffers->add_logical_buffer_ids(buffer->id());
    }
  }
}

MemoryUsageReportProto BufferAssignment::GetMemoryUsageReportProto(
    float percentile, int64_t more_than_k) const {
  xla::MemoryUsageReportProto proto;

  absl::flat_hash_map<int64_t, std::vector<const BufferAllocation*>>
      allocations_by_color;
  for (const BufferAllocation& allocation : allocations_) {
    // GatherComputationsByAllocationType marks `to_apply` subcomputations of
    // ops like reduce, sort, map, and custom-call (including `HostExecute`
    // host-offload computations whose parameters can be full tensors) as
    // `is_thread_local`. Their BufferAllocations bypass HeapSimulator and are
    // never materialized in global device memory (matching
    // ComputeTotalAllocationBytes and backend allocators).
    if (allocation.is_thread_local()) {
      continue;
    }
    allocations_by_color[allocation.color()].push_back(&allocation);
  }

  std::vector<int64_t> sorted_colors;
  sorted_colors.reserve(allocations_by_color.size());
  for (const std::pair<const int64_t, std::vector<const BufferAllocation*>>&
           entry : allocations_by_color) {
    sorted_colors.push_back(entry.first);
  }
  std::sort(sorted_colors.begin(), sorted_colors.end());

  for (int64_t color : sorted_colors) {
    std::vector<const BufferAllocation*>& color_allocations =
        allocations_by_color[color];
    std::sort(color_allocations.begin(), color_allocations.end(),
              [](const BufferAllocation* a, const BufferAllocation* b) {
                if (a->size() > b->size()) {
                  return true;
                }
                if (a->size() < b->size()) {
                  return false;
                }
                return a->index() < b->index();
              });

    int64_t total_size = std::accumulate(
        color_allocations.begin(), color_allocations.end(), int64_t{0},
        [](int64_t sum, const BufferAllocation* a) { return sum + a->size(); });

    MemoryUsageReportProto::AllocationEntryInMemorySpace* memory_space_entry =
        proto.add_memory_space_allocation_entries();
    memory_space_entry->set_total_bytes(total_size);
    memory_space_entry->set_memory_space_color(color);

    int64_t cumulative_size = 0;
    int64_t index = 0;
    for (const BufferAllocation* allocation : color_allocations) {
      cumulative_size += allocation->size();
      MemoryUsageReportProto::AllocationEntry* entry =
          memory_space_entry->add_allocation_entries();
      entry->set_index(allocation->index());
      entry->set_size(allocation->size());
      entry->set_cumulative_size(cumulative_size);
      if (total_size > 0) {
        entry->set_cumulative_percentage(static_cast<double>(cumulative_size) /
                                         total_size);
      } else {
        entry->set_cumulative_percentage(0.0);
      }

      entry->set_hlo_text(
          MemoryUsageReport(*allocation, "  ", percentile, more_than_k));

      for (const std::pair<const HloValue* const, BufferAllocation::OffsetSize>&
               // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
               buffer_entry : assigned_buffers(*allocation)) {
        entry->add_defining_positions(
            buffer_entry.first->defining_position().ToString());
      }

      if (++index > more_than_k &&
          static_cast<double>(total_size - cumulative_size) <
              total_size * percentile) {
        break;
      }
    }
  }
  return proto;
}

/* static */
absl::StatusOr<std::unique_ptr<BufferAssignment>> BufferAssignment::FromProto(
    const BufferAssignmentProto& proto, const HloModule* module,
    BufferValue::SizeFunction buffer_size, const AliasInfo* alias_info) {
  // Create alias and dataflow analysis.
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                   HloAliasAnalysis::Run(module, alias_info));

  // Build a map from a unique_id to corresponding HloInstruction in the module.
  auto id_to_hlo_instruction = BuildIdToHloInstructionMap(module);

  // Build a map from logical buffer id in the proto to hlo value in the
  // existing dataflow analysis.
  absl::flat_hash_map<int64_t, const HloValue*> id_to_logical_buffer;
  ABSL_ASSIGN_OR_RETURN(
      id_to_logical_buffer,
      BuildIdToLogicalBufferMap(proto, id_to_hlo_instruction,
                                alias_analysis->dataflow_analysis()));

  std::unique_ptr<BufferAssignment> buffer_assignment =
      absl::WrapUnique(new BufferAssignment(
          module, /*hlo_ordering=*/nullptr, std::move(buffer_size),
          /*color_alignment=*/nullptr, std::move(alias_analysis),
          /*hlo_live_range=*/nullptr));

  // Process each buffer allocation entry in the proto to create a new
  // allocation.
  for (const auto& alloc_proto : proto.buffer_allocations()) {
    if (alloc_proto.is_persistent()) {
      TF_RET_CHECK(alloc_proto.size() > 0)
          << "Persistent allocation " << alloc_proto.index()
          << " size must be positive, got " << alloc_proto.size();
      TF_RET_CHECK(alloc_proto.color() == Layout::kDefaultMemorySpace)
          << "Unsupported persistent allocation color " << alloc_proto.color()
          << " for allocation " << alloc_proto.index();
      TF_RET_CHECK(alloc_proto.initial_data().empty() ||
                   static_cast<int64_t>(alloc_proto.initial_data().size()) ==
                       alloc_proto.size())
          << "Persistent allocation " << alloc_proto.index()
          << " initial_data has " << alloc_proto.initial_data().size()
          << " bytes, expected " << alloc_proto.size();
      TF_RET_CHECK(alloc_proto.assigned().empty())
          << "Persistent allocation " << alloc_proto.index()
          << " must not have assigned logical buffers";
      TF_RET_CHECK(!alloc_proto.is_thread_local() && !alloc_proto.is_tuple() &&
                   !alloc_proto.is_constant() &&
                   !alloc_proto.is_entry_computation_parameter() &&
                   !alloc_proto.maybe_live_out())
          << "Persistent allocation " << alloc_proto.index()
          << " has incompatible allocation flags";
    } else {
      TF_RET_CHECK(alloc_proto.initial_data().empty())
          << "Non-persistent allocation " << alloc_proto.index()
          << " must not have initial_data";
    }

    BufferAllocation* allocation = buffer_assignment->NewEmptyAllocation(
        alloc_proto.size(), alloc_proto.color());

    // We don't copy allocation index as it gets automatically assigned.
    CHECK(allocation->index() == alloc_proto.index())
        << "Expected allocations in BufferAssignment proto to be sorted by "
           "index.";

    // Set allocation properties for a newly constructed BufferAllocation.
    allocation->set_is_thread_local(alloc_proto.is_thread_local());
    allocation->set_is_tuple(alloc_proto.is_tuple());
    allocation->set_constant(alloc_proto.is_constant());
    allocation->set_persistent(alloc_proto.is_persistent());
    if (!alloc_proto.initial_data().empty()) {
      allocation->set_initial_data(
          std::vector<uint8_t>(alloc_proto.initial_data().begin(),
                               alloc_proto.initial_data().end()));
    }

    // If allocation corresponds to an entry computation parameter, copy
    // parameter properties to a BufferAllocation.
    if (alloc_proto.is_entry_computation_parameter()) {
      std::vector<int64_t> shape_idx_vals;
      absl::c_copy(alloc_proto.parameter_shape_index(),
                   std::back_inserter(shape_idx_vals));
      ShapeIndex shape_index(shape_idx_vals);
      const bool parameter_has_alias =
          module->input_output_alias_config().ParameterHasAlias(
              alloc_proto.parameter_number(), shape_index);
      allocation->set_entry_computation_parameter(
          alloc_proto.parameter_number(), shape_index, parameter_has_alias);
    }

    // Process each logical buffer assigned to the current allocation and create
    // buffer assignment entries.
    for (const auto& assignee : alloc_proto.assigned()) {
      HloValue::Id logical_buffer_id = assignee.logical_buffer_id();
      const auto& buffer_val = id_to_logical_buffer[logical_buffer_id];
      ABSL_RETURN_IF_ERROR(buffer_assignment->AddAssignment(
          allocation, *buffer_val, assignee.offset(), assignee.size()));
    }

    // We don't set `maybe_live_out` as it is inferred automatically by
    // buffer assignment when we call `AddAssignment` above.
    CHECK_EQ(allocation->maybe_live_out(), alloc_proto.maybe_live_out())
        << "Dataflow analysis differs from proto.";
  }

  // Populate peak buffers.
  for (const auto& peak_buffers_proto : proto.peak_buffers()) {
    int64_t i = peak_buffers_proto.index();
    TF_RET_CHECK(i >= 0 && i < buffer_assignment->Allocations().size());
    BufferAllocation* allocation = &buffer_assignment->allocations_[i];
    AllocationValues& vals = buffer_assignment->mutable_values(allocation);

    for (const auto& id : peak_buffers_proto.logical_buffer_ids()) {
      auto it = id_to_logical_buffer.find(id);
      TF_RET_CHECK(it != id_to_logical_buffer.end());
      vals.peak_buffers.push_back(it->second);
    }
  }

  // Ensure each buffer in the proto has an allocation assigned.
  TF_RET_CHECK(proto.logical_buffers_size() ==
               buffer_assignment->num_assigned_values_);
  for (auto& logical_buffer_proto : proto.logical_buffers()) {
    TF_RET_CHECK(buffer_assignment->HasAllocation(
        *id_to_logical_buffer[logical_buffer_proto.id()]));
  }
  buffer_assignment->ComputeSummaryStats();
  return buffer_assignment;
}

void BufferAssignment::Finalize() {
  hlo_ordering_.reset();
  hlo_live_range_.reset();
  live_ranges_by_value_id_.clear();
  live_ranges_by_value_id_.shrink_to_fit();

  for (AllocationValues& vals : allocation_values_) {
    vals.heap_traces.clear();
    vals.heap_traces.shrink_to_fit();
    vals.assigned_values.clear();
    vals.assigned_values.shrink_to_fit();
    vals.assigned_live_ranges.clear();
    vals.assigned_live_ranges.shrink_to_fit();
  }
}

BufferAssigner::BufferAssigner(const AliasInfo* alias_info, Options opts)
    : alias_info_(alias_info), opts_(std::move(opts)) {}

int64_t BufferAssigner::GetMemoryLimit(const BufferAssignment& assignment,
                                       LogicalBuffer::Color color) const {
  if (opts_.color_memory_limit) {
    int64_t limit = opts_.color_memory_limit(color);
    return limit > 0 ? limit : 0;
  }
  return assignment.module().config().device_memory_size();
}

/* static */
absl::StatusOr<std::unique_ptr<BufferAssignment>> BufferAssigner::Run(
    const HloModule* module, std::unique_ptr<HloOrdering> hlo_ordering,
    BufferValue::SizeFunction buffer_size, const AliasInfo* alias_info,
    LogicalBuffer::AlignmentFunction color_alignment, Options opts) {
  BufferAssigner assigner(alias_info, std::move(opts));
  return assigner.CreateAssignment(module, std::move(hlo_ordering),
                                   std::move(buffer_size),
                                   std::move(color_alignment));
}

absl::Status BufferAssigner::PrecomputeFixedOffsets(
    const HloAliasAnalysis& alias_analysis) {
  fixed_offset_for_buffer_.clear();
  fixed_offset_for_value_.clear();
  if (!opts_.fixed_offset.has_value()) {
    return absl::OkStatus();
  }

  const auto& buffers = alias_analysis.buffers();
  const auto& values = alias_analysis.dataflow_analysis().values();
  for (const HloBuffer& buffer : buffers) {
    std::optional<int64_t> req_offset;
    for (const HloValue* val : buffer.values()) {
      std::optional<int64_t> offset = (*opts_.fixed_offset)(
          alias_analysis, val->instruction(), val->index());
      if (offset.has_value()) {
        if (*offset < 0) {
          return Internal("Negative fixed offset %d for buffer %s", *offset,
                          buffer.ToString());
        }
        if (req_offset.has_value() && *req_offset != *offset) {
          return Internal(
              "Conflicting fixed offset requirements for buffer %s: %d vs %d",
              buffer.ToString(), *req_offset, *offset);
        }
        req_offset = offset;
      }
    }
    if (req_offset.has_value()) {
      if (fixed_offset_for_buffer_.empty()) {
        fixed_offset_for_buffer_.assign(buffers.size(), std::nullopt);
        // HloValue::Ids are monotonic and can have gaps if earlier values
        // were deleted during dataflow analysis, so `values.back()->id() + 1`
        // (the sorted max ID + 1) can exceed `values.size()`.
        const int64_t num_value_ids =
            values.empty() ? 0 : values.back()->id() + 1;
        fixed_offset_for_value_.assign(num_value_ids, std::nullopt);
      }
      fixed_offset_for_buffer_[buffer.id()] = req_offset;
      for (const HloValue* val : buffer.values()) {
        fixed_offset_for_value_[val->id()] = req_offset;
      }
    }
  }
  return absl::OkStatus();
}

std::optional<int64_t> BufferAssigner::GetRequiredFixedOffset(
    const HloBuffer& hlo_buffer) const {
  if (fixed_offset_for_buffer_.empty()) {
    return std::nullopt;
  }
  DCHECK_GE(hlo_buffer.id(), 0);
  DCHECK_LT(static_cast<size_t>(hlo_buffer.id()),
            fixed_offset_for_buffer_.size());
  return fixed_offset_for_buffer_[hlo_buffer.id()];
}

std::optional<int64_t> BufferAssigner::GetRequiredFixedOffset(
    const HloValue& hlo_value) const {
  if (fixed_offset_for_value_.empty()) {
    return std::nullopt;
  }
  DCHECK_GE(hlo_value.id(), 0);
  DCHECK_LT(static_cast<size_t>(hlo_value.id()),
            fixed_offset_for_value_.size());
  return fixed_offset_for_value_[hlo_value.id()];
}

bool BufferAssigner::LiveRangeInterferes(
    const HloValue* buffer1, BufferAssignment::ValueLiveRange live_range1,
    const HloValue* buffer2, BufferAssignment::ValueLiveRange live_range2,
    BufferAssignment* assignment) {
  DCHECK((assignment->hlo_live_range().total_order_scheduled()));

  // An HloValue can hold multiple instruction positions during its lifetime
  // (e.g. when passed into a while loop tuple or bitcast view). The user does
  // not necessarily consume the position at which the live range of the value
  // ends (which may be a tuple instruction inside a loop body). It may consume
  // a different position (such as the definition instruction before the loop),
  // or several positions (such as an instruction and a bitcast of it). All
  // positions are backed by the same buffer, so the user can only share that
  // buffer if every position that it consumes allows it.
  auto can_share_as_operand = [&assignment, this](
                                  const HloValue* user_value,
                                  const HloValue* operand_value) {
    if (user_value->instruction()->opcode() == HloOpcode::kCopy) {
      return false;
    }
    return assignment->dataflow_analysis().CanShareOperandValueBufferWithUser(
        *operand_value, user_value->instruction(), user_value->index(),
        alias_info_);
  };

  bool interferes = false;
  if (!(live_range1.start > live_range2.end ||
        live_range2.start > live_range1.end)) {
    if (live_range1.end == live_range2.start) {
      auto operand_value = buffer1;
      auto user_value = buffer2;
      if (!can_share_as_operand(user_value, operand_value)) {
        VLOG(4) << "End of live range of " << buffer1->ToShortString()
                << " is equal to the start of live range of "
                << buffer2->ToShortString() << ", buffer cannot be shared.";
        interferes = true;
      }
    } else if (live_range2.end == live_range1.start) {
      auto operand_value = buffer2;
      auto user_value = buffer1;
      if (!can_share_as_operand(user_value, operand_value)) {
        VLOG(4) << "End of live range of " << buffer2->ToShortString()
                << " is equal to the start of live range of "
                << buffer1->ToShortString() << ", buffer cannot be shared.";
        interferes = true;
      }
    } else {
      VLOG(4) << "Can't assign: assignee " << *buffer1 << " may interfere with "
              << *buffer2;
      VLOG(4) << "assigned_buffer.start: " << live_range1.start;
      VLOG(4) << "assigned_buffer.end: " << live_range1.end;
      VLOG(4) << "live_range2.start" << live_range2.start;
      VLOG(4) << "live_range2.end" << live_range2.end;
      interferes = true;
    }
  }

  if (interferes && opts_.live_range_interference_options.has_value()) {
    const auto& options = *opts_.live_range_interference_options;
    if (options.has_custom_interference(assignment->alias_analysis(),
                                        *buffer1) &&
        options.has_custom_interference(assignment->alias_analysis(),
                                        *buffer2)) {
      std::optional<bool> custom_interference =
          options.interferes(assignment->alias_analysis(), *buffer1, *buffer2);
      if (custom_interference.has_value()) {
        return *custom_interference;
      }
    }
  }

  return interferes;
}

bool BufferAssigner::HasLiveRangeInterference(
    const BufferAllocation& allocation, const HloBuffer& hlo_buffer,
    BufferAssignment* assignment) {
  const auto& vals = assignment->values(allocation);
  const auto& assigned_live_ranges = vals.assigned_live_ranges;
  const auto& assigned_values = vals.assigned_values;
  const size_t num_assigned = assigned_live_ranges.size();
  for (const HloValue* new_value : hlo_buffer.values()) {
    const BufferAssignment::ValueLiveRange new_lr =
        assignment->GetValueLiveRange(new_value->id());
    DCHECK_GE(new_lr.start, 0)
        << "Buffer doesn't have a proper live range:" << new_value->ToString();
    for (size_t j = 0; j < num_assigned; ++j) {
      DCHECK_GE(assigned_live_ranges[j].start, 0)
          << "Buffer doesn't have a proper live range:"
          << assigned_values[j]->ToString();
      if (LiveRangeInterferes(new_value, new_lr, assigned_values[j],
                              assigned_live_ranges[j], assignment)) {
        VLOG(4) << "Can't assign: assignee " << *assigned_values[j]
                << " live range interferes with " << new_value->ToShortString();
        return true;
      }
    }
  }
  return false;
}

absl::StatusOr<bool> BufferAssigner::MaybeAssignBuffer(
    BufferAllocation* allocation, const HloBuffer& hlo_buffer,
    BufferAssignment* assignment) {
  DCHECK(!assignment->HasAllocation(hlo_buffer))
      << "buffer " << hlo_buffer << " already has an allocation assigned.";

  const int64_t buffer_size = assignment->HloBufferSize(hlo_buffer);
  VLOG(4) << "Trying to assign " << hlo_buffer << " size " << buffer_size
          << " to allocation: " << *allocation;

  if (buffer_size > allocation->size()) {
    VLOG(4) << "Can't assign: buffer is larger than allocation (" << buffer_size
            << " > " << allocation->size() << ")";
    return false;
  }

  if (allocation->is_readonly()) {
    VLOG(4) << "Can't assign: allocation is readonly";
    return false;
  }

  if (!allocation->is_reusable()) {
    VLOG(4) << "Can't assign: allocation is not reusable";
    return false;
  }

  const auto& new_values = hlo_buffer.values();
  ABSL_ASSIGN_OR_RETURN(BufferValue::Color buffer_color, hlo_buffer.color());

  // Input/output allocations are backed by caller-provided or live-out storage,
  // so buffer assignment cannot strengthen their runtime allocation
  // requirements after the fact. Temporary allocations can use the backend's
  // directional color-assignment predicate below.
  if (allocation->IsInputOrOutput() && buffer_color != allocation->color()) {
    VLOG(4) << "Cannot assign: input/output allocation has color "
            << allocation->color() << ", but buffer has color " << buffer_color
            << ".";
    return false;
  }

  // This is a storage-compatibility check, not recoloring: the buffer keeps its
  // HLO color even when it can use an allocation with a different color.
  if (buffer_color != allocation->color() &&
      !opts_.can_use_allocation(buffer_color, allocation->color())) {
    VLOG(4) << "Can't assign: buffer has color " << buffer_color
            << " and allocation has color " << allocation->color() << ".";
    return false;
  }

  const bool buffer_lives_out = assignment->BufferLivesOut(hlo_buffer);

  // If the buffer is live out of the computation then it should only be
  // assigned a buffer which exactly fits the result to avoid wasting memory
  // (result buffers can have arbitrary lifetimes).
  if (buffer_lives_out && allocation->size() != buffer_size) {
    VLOG(4) << "Can't assign: buffer " << hlo_buffer
            << "is live out and size not the same as allocation";
    return false;
  }

  if (!opts_.allow_reusing_aliased_entry_params_for_temp &&
      allocation->is_parameter_aliased_with_output()) {
    VLOG(4) << "Can't assign: reusing aliased parameter allocation for "
               "temporary buffers is disabled";
    return false;
  }

  // Keep non-live-out buffers separate from non-parameter-aliased live-out
  // allocations. Because every non-parameter-aliased allocation is then purely
  // live-out or purely non-live-out, checking both flags covers both
  // directions.
  if (opts_.isolate_temps_from_non_donated_outputs &&
      !allocation->is_parameter_aliased_with_output() &&
      buffer_lives_out != allocation->maybe_live_out()) {
    VLOG(4) << "Can't assign: buffer " << hlo_buffer
            << " (live_out=" << buffer_lives_out << ") into allocation #"
            << allocation->index()
            << " (maybe_live_out=" << allocation->maybe_live_out() << ")";
    return false;
  }

  if (opts_.must_not_live_out.has_value()) {
    if (allocation->maybe_live_out()) {
      // If a buffer maybe live out, the allocation cannot contain any node
      // where must_not_live_out returns true.
      if (assignment->BufferMustNotLiveOut(hlo_buffer,
                                           *opts_.must_not_live_out)) {
        VLOG(4) << "Can't assign: buffer " << hlo_buffer
                << " cannot live out of the module";
        return false;
      }
    }
    // The above check is not enough -- There could be the case where an
    // allocation can be not live out and contains an instruction where
    // must_not_live_out_ returns true, but assigning a live out buffer to
    // that allocation makes the allocation live out and also contain an
    // instruction where must_not_live_out_ returns true.
    if (buffer_lives_out) {
      if (assignment->AllocationHasMustNotLiveOut(allocation,
                                                  *opts_.must_not_live_out)) {
        VLOG(4) << "Can't assign: allocation contains a buffer that cannot "
                   "live out of the module";
        return false;
      }
    }
  }

  const auto& vals = assignment->values(*allocation);
  if (assignment->hlo_live_range().total_order_scheduled()) {
    if (HasLiveRangeInterference(*allocation, hlo_buffer, assignment)) {
      return false;
    }
  } else {
    for (const HloValue* assigned_buffer : vals.assigned_values) {
      for (const HloValue* new_value : new_values) {
        if (assignment->hlo_ordering().MayInterfere(
                *assigned_buffer, *new_value, assignment->dataflow_analysis(),
                alias_info_)) {
          std::optional<bool> custom_interference;
          if (opts_.live_range_interference_options.has_value()) {
            const auto& options = *opts_.live_range_interference_options;
            if (options.has_custom_interference(assignment->alias_analysis(),
                                                *new_value) &&
                options.has_custom_interference(assignment->alias_analysis(),
                                                *assigned_buffer)) {
              custom_interference = options.interferes(
                  assignment->alias_analysis(), *new_value, *assigned_buffer);
            }
          }
          if (custom_interference.value_or(true)) {
            // Fallback to partial order based interference detection (slower)
            // when we don't have a total order scheduled module.
            VLOG(4) << "Can't assign: assignee " << *assigned_buffer
                    << " may interfere with " << new_value->ToShortString();
            return false;
          }
        }
      }
    }
  }

  // Copy instruction don't share a buffer with their input operand.
  for (const HloValue* new_value : new_values) {
    if (new_value->instruction()->opcode() == HloOpcode::kCopy) {
      const HloInstruction* copy_operand = new_value->instruction()->operand(0);
      for (const HloValue* assigned_buffer : vals.assigned_values) {
        for (const HloPosition& assigned_buffer_position :
             assigned_buffer->positions()) {
          if (assigned_buffer_position.instruction == copy_operand) {
            VLOG(4) << "Can't assign: assignee " << *assigned_buffer
                    << " is used at copy instruction "
                    << new_value->ToShortString();
            return false;
          }
        }
      }
    }
  }

  int64_t target_offset = 0;
  if (!fixed_offset_for_buffer_.empty()) {
    std::optional<int64_t> req_offset = GetRequiredFixedOffset(hlo_buffer);
    if (req_offset.has_value()) {
      target_offset = *req_offset;
      if (target_offset + buffer_size > allocation->size()) {
        VLOG(4) << "Can't assign: buffer at fixed offset " << target_offset
                << " of size " << buffer_size << " exceeds allocation size "
                << allocation->size();
        return false;
      }
      // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
      for (const auto& buffer_offset_size : vals.assigned_buffers) {
        const HloValue* val = buffer_offset_size.first;
        if (!GetRequiredFixedOffset(*val).has_value()) {
          VLOG(4) << "Can't assign: allocation contains non-fixed offset "
                  << "buffer, fixed offset buffer " << hlo_buffer
                  << " cannot reuse it.";
          return false;
        }
        int64_t exist_offset = buffer_offset_size.second.offset;
        if (exist_offset != target_offset) {
          VLOG(4) << "Can't assign: allocation has buffer at offset "
                  << exist_offset << ", but required fixed offset is "
                  << target_offset;
          return false;
        }
      }
    } else {
      for (const HloValue* val : vals.assigned_values) {
        if (GetRequiredFixedOffset(*val).has_value()) {
          VLOG(4) << "Can't assign: allocation contains fixed offset buffer, "
                  << "non-fixed buffer " << hlo_buffer << " cannot reuse it.";
          return false;
        }
      }
    }
  }

  ABSL_RETURN_IF_ERROR(assignment->AddAssignment(allocation, hlo_buffer,
                                            target_offset, buffer_size));
  return true;
}

absl::StatusOr<bool> BufferAssigner::AssignViewOrConstantBuffer(
    const HloBuffer* hlo_buffer, BufferAssignment* assignment) {
  // "View" buffers are pointer stand-ins that alias into another allocation, so
  // they get no allocation of their own.
  if (opts_.dus_view_color.has_value()) {
    ABSL_ASSIGN_OR_RETURN(BufferValue::Color buffer_color, hlo_buffer->color());
    if (buffer_color == *opts_.dus_view_color) {
      VLOG(3) << "Not allocating buffer for view buffer: " << *hlo_buffer;
      return true;
    }
  }

  for (const HloValue* value : hlo_buffer->values()) {
    if (value->instruction()->opcode() == HloOpcode::kConstant) {
      if (opts_.allocate_buffers_for_constants) {
        ABSL_ASSIGN_OR_RETURN(
            BufferAllocation * allocation,
            assignment->NewAllocation(*hlo_buffer,
                                      assignment->HloBufferSize(*hlo_buffer)));
        allocation->set_constant(true);
        VLOG(3) << "New allocation #" << allocation->index() << " for constant "
                << *hlo_buffer << " value ptr: " << value;
      }
      VLOG(3) << "Not allocating buffer for constant";
      return true;
    }
  }
  return false;
}

absl::StatusOr<bool> BufferAssigner::AssignSpecialHloBuffer(
    const HloBuffer* hlo_buffer,
    BufferAllocationsManagerForComputationsWithoutOrdering* allocation_manager,
    BufferAssignment* assignment) {
  ABSL_ASSIGN_OR_RETURN(bool handled,
                   AssignViewOrConstantBuffer(hlo_buffer, assignment));
  if (handled) {
    return true;
  }

  for (const HloValue* value : hlo_buffer->values()) {
    const HloInstruction* instruction = value->instruction();
    const bool is_entry_parameter =
        instruction->opcode() == HloOpcode::kParameter &&
        instruction->parent() == instruction->GetModule()->entry_computation();

    if (is_entry_parameter) {
      bool parameter_has_alias =
          assignment->module().input_output_alias_config().ParameterHasAlias(
              instruction->parameter_number(), value->index());
      // If the hlo buffer is part of an external parameter, creates a new
      // allocation and sets its parameter number. Parameters of non-entry
      // computations do not need special allocations because they live inside
      // callers.
      ABSL_ASSIGN_OR_RETURN(
          BufferAllocation * allocation,
          assignment->NewAllocation(*hlo_buffer,
                                    assignment->HloBufferSize(*hlo_buffer)));

      allocation->set_entry_computation_parameter(
          instruction->parameter_number(), value->index(), parameter_has_alias);
      if (parameter_has_alias &&
          opts_.allow_reusing_aliased_entry_params_for_temp) {
        allocation_manager->RegisterAliasedEntryParameterAllocation(
            allocation->index());
      }
      VLOG(3) << "New allocation #" << allocation->index()
              << " marked as entry computation parameter: " << *hlo_buffer;
      return true;
    }
  }

  for (const HloValue* value : hlo_buffer->values()) {
    if (value->shape().IsTuple()) {
      ABSL_ASSIGN_OR_RETURN(
          BufferAllocation * allocation,
          assignment->NewAllocation(*hlo_buffer,
                                    assignment->HloBufferSize(*hlo_buffer)));
      allocation->set_is_tuple(true);
      VLOG(3) << "New allocation #" << allocation->index()
              << " for tuple-shaped buffer: " << *hlo_buffer;
      return true;
    }
  }

  return false;
}

bool BufferAssigner::DelayTemporaryBufferAssignment(
    const HloBuffer* hlo_buffer,
    absl::flat_hash_map<const HloComputation*,
                        absl::flat_hash_set<const HloValue*>>*
        buffers_to_assign_sequentially,
    BufferAssignment* assignment) {
  if (assignment->HasAllocation(*hlo_buffer) ||
      assignment->BufferLivesOut(*hlo_buffer)) {
    return false;
  }

  // Buffers with custom interference overrides must bypass heap simulation,
  // which only checks interval overlap. Being pessimistic here by only
  // checking if the buffer is subject to overrides is fine - bypassing delay
  // simply falls back to standard sequential assignment, where exact pairwise
  // interference is checked before any reuse and downstream buffers can still
  // reuse this allocation.
  if (opts_.live_range_interference_options.has_value() &&
      absl::c_any_of(hlo_buffer->values(), [&](const HloValue* hlo_value) {
        return opts_.live_range_interference_options->has_custom_interference(
            assignment->alias_analysis(), *hlo_value);
      })) {
    return false;
  }

  // Buffers requiring a fixed offset must not be delayed to heap simulation
  // because the heap simulator packs temporary buffers into dynamic offsets
  // based on live-range intervals without honoring fixed offset requirements.
  if (GetRequiredFixedOffset(*hlo_buffer).has_value()) {
    return false;
  }

  bool all_computations_have_sequential_order = true;
  for (const HloValue* hlo_value : hlo_buffer->values()) {
    HloComputation* computation = hlo_value->instruction()->parent();
    const bool has_sequential_order =
        assignment->hlo_ordering().SequentialOrder(*computation) != nullptr;
    all_computations_have_sequential_order &= has_sequential_order;
  }

  if (all_computations_have_sequential_order) {
    for (const HloValue* hlo_value : hlo_buffer->values()) {
      HloComputation* computation = hlo_value->instruction()->parent();
      // There is a sequential instruction ordering, so we delay assignment
      // of temp buffers until after the loop. We do this right before we
      // decide to create a new allocation, to ensure we've exhausted all
      // the buffer re-use cases above.
      //
      // Special buffers (entry parameters, constants, tuples) were already
      // handled earlier in this loop iteration.  See
      // BufferAllocation::IsPreallocatedTempBuffer for the definition of
      // temp buffers.
      (*buffers_to_assign_sequentially)[computation].insert(hlo_value);
      VLOG(3) << "Delaying assignment of temp buffer: " << *hlo_value;
    }
    return true;
  }
  return false;
}

absl::Status BufferAssigner::AssignSingleHloBuffer(
    const HloBuffer* hlo_buffer,
    absl::flat_hash_map<const HloComputation*,
                        absl::flat_hash_set<const HloValue*>>*
        buffers_to_assign_sequentially,
    BufferAllocationsManagerForComputationsWithoutOrdering* allocation_manager,
    BufferAssignment* assignment) {
  const int64_t buffer_size = assignment->HloBufferSize(*hlo_buffer);

  // Attempt to reuse an existing allocation from an operand.
  for (const HloValue* value : hlo_buffer->values()) {
    if (value->IsTopLevel() && !value->IsTuple()) {
      const HloInstruction* instruction = value->instruction();
      for (auto* operand : instruction->operands()) {
        for (const auto& operand_slice :
             assignment->GetAllSlices(operand, /*index=*/{})) {
          BufferAllocation* allocation =
              assignment->GetMutableAllocation(operand_slice.index());
          ABSL_ASSIGN_OR_RETURN(
              bool buffer_assigned,
              MaybeAssignBuffer(allocation, *hlo_buffer, assignment));
          if (buffer_assigned) {
            VLOG(3) << "Reusing (operand) allocation #" << allocation->index()
                    << " for: " << *hlo_buffer;
            return absl::OkStatus();
          }
        }
      }
    }
  }

  // Attempt to reuse existing buffer according to the chosen algorithm.
  ABSL_ASSIGN_OR_RETURN(bool success,
                   allocation_manager->TryAssignToExistingAllocation(
                       hlo_buffer, buffer_size));
  if (success) {
    return absl::OkStatus();
  }

  if (DelayTemporaryBufferAssignment(hlo_buffer, buffers_to_assign_sequentially,
                                     assignment)) {
    return absl::OkStatus();
  }

  if (!assignment->HasAllocation(*hlo_buffer)) {
    const int64_t target_offset =
        GetRequiredFixedOffset(*hlo_buffer).value_or(0);
    ABSL_ASSIGN_OR_RETURN(
        BufferAllocation * allocation,
        assignment->NewAllocation(*hlo_buffer, buffer_size, target_offset));
    allocation_manager->RegisterNewAllocation(hlo_buffer, allocation->index());
    VLOG(3) << "New allocation #" << allocation->index()
            << " for: " << *hlo_buffer;
  }

  TF_RET_CHECK(assignment->HasAllocation(*hlo_buffer));
  return absl::OkStatus();
}

absl::Status BufferAssigner::AssignBuffersForThreadLocalComputations(
    const std::vector<const HloComputation*>& computations,
    BufferAssignment* assignment) {
  if (computations.empty()) {
    return absl::OkStatus();
  }

  const HloAliasAnalysis& alias_analysis = assignment->alias_analysis();
  absl::flat_hash_set<const HloComputation*> computations_set(
      computations.begin(), computations.end());

  for (const HloBuffer& buffer : alias_analysis.buffers()) {
    TF_RET_CHECK(!buffer.values().empty());
    const HloComputation* comp = buffer.values()[0]->instruction()->parent();
    if (!computations_set.contains(comp) || assignment->HasAllocation(buffer)) {
      continue;
    }

    ABSL_ASSIGN_OR_RETURN(bool handled,
                     AssignViewOrConstantBuffer(&buffer, assignment));
    if (handled) {
      continue;
    }

    ABSL_ASSIGN_OR_RETURN(
        BufferAllocation * allocation,
        assignment->NewAllocation(buffer, assignment->HloBufferSize(buffer)));
    allocation->set_is_thread_local(true);
    VLOG(3) << "New allocation #" << allocation->index()
            << " for thread-local: " << buffer;
  }
  return absl::OkStatus();
}

absl::Status BufferAssigner::AssignBuffersForGlobalComputations(
    const std::vector<const HloComputation*>& computations,
    absl::flat_hash_map<const HloComputation*,
                        absl::flat_hash_set<const HloValue*>>*
        buffers_to_assign_sequentially,
    BufferAssignment* assignment,
    buffer_assignment::AssignmentAlgorithmForComputationsWithoutOrderingProto::
        Value algorithm,
    const absl::flat_hash_set<LogicalBuffer::Color>* colors_to_assign) {
  if (computations.empty()) {
    return absl::OkStatus();
  }
  TF_RET_CHECK(buffers_to_assign_sequentially != nullptr);
  std::vector<const HloBuffer*> sorted_buffers;

  // First assign the preset allocations.
  absl::flat_hash_set<const HloBuffer*> preset_assigned_buffers;

  ABSL_RETURN_IF_ERROR(AssignPresetBuffers(&preset_assigned_buffers, assignment,
                                      colors_to_assign));

  const HloAliasAnalysis& alias_analysis = assignment->alias_analysis();

  absl::flat_hash_set<const HloComputation*> computations_set(
      computations.begin(), computations.end());
  for (const HloBuffer& buffer : alias_analysis.buffers()) {
    // Skip if the buffer is already assigned since it had a preset allocation.
    if (preset_assigned_buffers.find(&buffer) !=
        preset_assigned_buffers.end()) {
      VLOG(3) << "Skip allocation for buffer: " << buffer;
      continue;
    }
    TF_RET_CHECK(!buffer.values().empty());
    const HloComputation* comp = buffer.values()[0]->instruction()->parent();
    if (computations_set.contains(comp)) {
      ABSL_ASSIGN_OR_RETURN(LogicalBuffer::Color color, buffer.color());
      if (colors_to_assign != nullptr && !colors_to_assign->contains(color)) {
        continue;
      }
      sorted_buffers.push_back(&buffer);
    }
  }

  for (const HloComputation* computation : computations) {
    const HloInstructionSequence* instruction_sequence =
        assignment->hlo_ordering().SequentialOrder(*computation);
    const bool has_sequential_order = instruction_sequence != nullptr;
    if (has_sequential_order && buffers_to_assign_sequentially != nullptr) {
      // Every sequential computation must get an entry in the
      // buffers_to_assign_sequentially map, even if we end up with an empty
      // set of buffers. This ensures we can correctly determine whether to
      // run whole-module heap simulation.
      buffers_to_assign_sequentially->emplace(computation,
                                              flat_hash_set<const HloValue*>());
    }
  }
  if (sorted_buffers.empty()) {
    return absl::OkStatus();
  }

  // Generate a post order sort of instructions for sorting of the
  // HloBuffers.
  flat_hash_map<const HloInstruction*, int> post_order_position;
  int position = 0;
  std::vector<const HloComputation*> reverse_post_order_computations;
  std::unique_ptr<CallGraph> call_graph =
      CallGraph::Build(computations[0]->parent());
  ABSL_RETURN_IF_ERROR(call_graph->VisitNodes([&](const CallGraphNode& node) {
    if (computations_set.contains(node.computation())) {
      reverse_post_order_computations.push_back(node.computation());
    }
    return absl::OkStatus();
  }));
  absl::c_reverse(reverse_post_order_computations);
  for (auto* computation : reverse_post_order_computations) {
    for (auto* instruction : computation->MakeInstructionPostOrder()) {
      post_order_position.emplace(instruction, position);
      position++;
    }
  }

  using Comparator = absl::AnyInvocable<std::optional<bool>(
      const HloBuffer* a, const HloBuffer* b)>;
  auto size_of = std::bind_front(&BufferAssignment::HloBufferSize, assignment);
  Comparator compare_size = std::bind_front(CompareSize, size_of);
  Comparator compare_live_out = std::bind_front(CompareLiveOut, assignment);
  Comparator compare_position =
      std::bind_front(ComparePosition, &post_order_position);
  std::vector<int64_t> min_start_cache(assignment->num_buffer_ids(),
                                       kUninitializedStartTime);
  Comparator compare_live_range_start =
      std::bind_front(CompareLiveRangeStart, assignment, &min_start_cache);
  BufferOrder buffer_order = opts_.buffer_order;
  if (algorithm ==
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE) {
    buffer_order = BufferOrder::kLiveRangeStart;
  }

  auto has_fixed_offset = [&](const HloBuffer* buffer) {
    return GetRequiredFixedOffset(*buffer).has_value();
  };

  std::vector<Comparator> comparators;
  if (!fixed_offset_for_buffer_.empty()) {
    comparators.push_back(
        [&](const HloBuffer* a, const HloBuffer* b) -> std::optional<bool> {
          bool a_fixed = has_fixed_offset(a);
          bool b_fixed = has_fixed_offset(b);
          if (a_fixed != b_fixed) {
            return a_fixed > b_fixed;
          }
          if (a_fixed) {
            return CompareSize(size_of, a, b);
          }
          return std::nullopt;
        });
  }
  switch (buffer_order) {
    case BufferOrder::kBiggestFirst:
      comparators.push_back(std::move(compare_size));
      comparators.push_back(std::move(compare_live_out));
      comparators.push_back(std::move(compare_position));
      break;
    case BufferOrder::kTopological:
      comparators.push_back(std::move(compare_position));
      comparators.push_back(std::move(compare_size));
      comparators.push_back(std::move(compare_live_out));
      break;
    case BufferOrder::kLiveRangeStart:
      comparators.push_back(std::move(compare_live_range_start));
      comparators.push_back(std::move(compare_size));
      comparators.push_back(std::move(compare_live_out));
      break;
  }

  absl::c_sort(sorted_buffers,
               [&comparators](const HloBuffer* a, const HloBuffer* b) {
                 for (Comparator& c : comparators) {
                   if (std::optional<bool> lt = c(a, b); lt.has_value()) {
                     return *lt;
                   }
                 }
                 return a->id() < b->id();
               });

  FastMergeBufferAllocationsManagerForComputationsWithoutOrdering fast_manager(
      assignment, this, opts_.live_range_interference_options);
  DefaultBufferAllocationsManagerForComputationsWithoutOrdering default_manager(
      assignment, this);

  auto get_manager = [&](const HloBuffer* buffer, LogicalBuffer::Color color)
      -> BufferAllocationsManagerForComputationsWithoutOrdering* {
    if (has_fixed_offset(buffer)) {
      return &default_manager;
    }
    if (algorithm ==
        buffer_assignment::
            AssignmentAlgorithmForComputationsWithoutOrderingProto::
                FAST_MERGE) {
      if (opts_.supports_fast_buffer_assignment(color)) {
        return &fast_manager;
      }
    }
    return &default_manager;
  };

  for (const HloBuffer* buffer : sorted_buffers) {
    VLOG(3) << "=================================================";
    VLOG(3) << "Assigning buffer for " << *buffer;
    ABSL_ASSIGN_OR_RETURN(BufferValue::Color color, buffer->color());
    BufferAllocationsManagerForComputationsWithoutOrdering* allocation_manager =
        get_manager(buffer, color);

    ABSL_ASSIGN_OR_RETURN(bool special, AssignSpecialHloBuffer(
                                       buffer, allocation_manager, assignment));
    if (!special) {
      ABSL_RETURN_IF_ERROR(AssignSingleHloBuffer(buffer,
                                            buffers_to_assign_sequentially,
                                            allocation_manager, assignment));
    }
  }
  return absl::OkStatus();
}

flat_hash_map<LogicalBuffer::Color, flat_hash_set<const HloValue*>>
BufferAssigner::SplitBuffersByColor(
    const flat_hash_set<const HloValue*>& buffers) const {
  flat_hash_map<LogicalBuffer::Color, flat_hash_set<const HloValue*>> color_map;
  for (auto buffer : buffers) {
    LogicalBuffer::Color color = buffer->color();
    if (opts_.temp_buffer_color.has_value() && color == 0) {
      color = *opts_.temp_buffer_color;
    }
    color_map[color].insert(buffer);
  }
  return color_map;
}

std::vector<LogicalBuffer::Color> BufferAssigner::SortColorsForCanUseAllocation(
    absl::Span<const LogicalBuffer::Color> colors) const {
  std::vector<LogicalBuffer::Color> sorted(colors.begin(), colors.end());

  // If buffers of color A can use allocations of color B (but not the reverse),
  // process B first so that B's fixed-size heap is materialized and available
  // for opportunistic reuse before A's buffers are heap-simulated. When the
  // predicate is symmetric (same group) or unrelated in both directions, fall
  // back to a stable order by numeric color.
  absl::c_sort(sorted, [&](LogicalBuffer::Color a, LogicalBuffer::Color b) {
    const bool a_uses_b = opts_.can_use_allocation(a, b);
    const bool b_uses_a = opts_.can_use_allocation(b, a);
    // If the relation is asymmetric, the color that can use the other's
    // allocations must come later; otherwise fall back to numeric color.
    return (a_uses_b != b_uses_a) ? b_uses_a : a < b;
  });

  return sorted;
}

namespace {
// A whole HloBuffer that is a candidate for being placed into an existing,
// compatible temp allocation. `size` is the buffer's allocation size, cached
// because it is the (hot) sort key.
struct ReuseCandidate {
  const HloBuffer* hlo_buffer;
  int64_t size;
};

// A spot found inside an existing allocation where a candidate fits.
// `allocation` is the destination; `offset` is where to place the candidate;
// `slack` is the leftover free space in the gap (used to pick the tightest,
// i.e. best, fit).
struct ReusePlacement {
  BufferAllocation* allocation;
  int64_t offset;
  int64_t slack;
};

// Finds the best-fit free gap (the fitting gap that leaves the least leftover
// slack) of at least `size` bytes, aligned to `alignment`, inside `allocation`;
// returns nullopt if it does not fit. `blocking` are the byte ranges already
// occupied by buffers that conflict with the candidate; ranges not listed are
// treated as free.
std::optional<ReusePlacement> FindBestFitGap(
    BufferAllocation& allocation, int64_t size, int64_t alignment,
    std::vector<BufferAllocation::OffsetSize> blocking) {
  // Placing a candidate larger than the whole allocation would require growing
  // it, which we never do.
  if (size > allocation.size()) {
    return std::nullopt;
  }
  absl::c_sort(blocking, [](const BufferAllocation::OffsetSize& a,
                            const BufferAllocation::OffsetSize& b) {
    return a.offset < b.offset;
  });

  // Sentinel so the trailing free space [last_blocking_end, size) is handled by
  // the loop like any other gap.
  blocking.push_back({allocation.size(), 0});

  // Sweep left to right. `free_start` is the first byte not covered by a
  // blocking range seen so far; [free_start, blocking_range.offset) is the next
  // free gap. We keep the gap with the least leftover slack.
  std::optional<ReusePlacement> best;
  int64_t free_start = 0;
  for (const BufferAllocation::OffsetSize& blocking_range : blocking) {
    int64_t offset = RoundUpTo(free_start, alignment);
    int64_t slack = blocking_range.offset - (offset + size);
    if (slack >= 0 && (!best.has_value() || slack < best->slack)) {
      best = ReusePlacement{&allocation, offset, slack};
    }
    free_start =
        std::max(free_start, blocking_range.offset + blocking_range.size);
  }
  return best;
}

}  // namespace

absl::StatusOr<int64_t> BufferAssigner::ReuseCompatibleTempHeaps(
    absl::flat_hash_set<const HloValue*>* values,
    LogicalBuffer::Color buffer_color, BufferAssignment* assignment) {
  // Opportunistically packs whole buffers of `buffer_color` into the free space
  // of allocations already materialized for a *different*, compatible color,
  // WITHOUT growing those allocations. This is what lets GPU S(0) temps live in
  // the holes of the (large, mostly-idle) S(1) collective allocation while
  // keeping that allocation honestly colored S(1), so the runtime allocates it
  // from the S(1) pool with no special-casing.
  //
  // Colors are processed in SortColorsForCanUseAllocation order, so by the time
  // we assign `buffer_color`, every allocation it is allowed to reuse has
  // already been materialized. A value that is placed here is removed from
  // `values`, so the caller will not heap-simulate a separate allocation for
  // it.
  //
  // We only run when the module is fully scheduled, because placement relies on
  // exact live ranges to prove two buffers can share storage.
  if (values->empty() ||
      !assignment->hlo_live_range().total_order_scheduled()) {
    return 0;
  }

  const auto& live_ranges = assignment->hlo_live_range().buffer_live_ranges();

  // Step 1: Collect the destination allocations we are allowed to reuse: the
  // already-materialized temp allocations of a different but compatible color.
  std::vector<BufferAllocation*> destinations;
  for (BufferAllocation& allocation : assignment->allocations_) {
    if (allocation.color() != buffer_color &&
        allocation.IsPreallocatedTempBuffer() &&
        opts_.can_use_allocation(buffer_color, allocation.color())) {
      if (!fixed_offset_for_buffer_.empty() &&
          absl::c_any_of(
              assignment->assigned_buffers(allocation), [&](const auto& entry) {
                return GetRequiredFixedOffset(*entry.first).has_value();
              })) {
        continue;
      }
      destinations.push_back(&allocation);
    }
  }
  if (destinations.empty()) {
    return 0;
  }

  // Step 2: Collect movable candidates.
  std::vector<ReuseCandidate> candidates;
  absl::flat_hash_set<const HloBuffer*> seen_buffers;
  for (const HloValue* value : *values) {
    const HloBuffer& hlo_buffer =
        assignment->alias_analysis().GetBufferContainingValue(*value);

    // Check if we already processed this buffer via another of its values.
    auto [it, inserted] = seen_buffers.insert(&hlo_buffer);
    if (!inserted) {
      continue;
    }

    // We can only move a buffer as a whole (all its aliased values together),
    // because the values share storage by construction. A buffer is movable
    // only if every one of its values is still unassigned (present in
    // `values`), has the color we are currently processing, and has a known
    // live range.
    auto is_moveable = [&](const HloValue* buffer_value) {
      // Exclude values with custom interference rules. By the
      // LiveRangeInterferenceOptions invariant, `interferes(a, b)` can only
      // return non-nullopt when both `a` and `b` have custom interference, so
      // excluding them here also guarantees standard live-range checks suffice
      // in `candidate_interferes_with`.
      if (opts_.live_range_interference_options.has_value() &&
          opts_.live_range_interference_options->has_custom_interference(
              assignment->alias_analysis(), *buffer_value)) {
        return false;
      }
      if (GetRequiredFixedOffset(*buffer_value).has_value()) {
        return false;
      }
      return values->contains(buffer_value) &&
             (buffer_value->color() == buffer_color ||
              (opts_.temp_buffer_color == buffer_color &&
               buffer_value->color() == 0)) &&
             live_ranges.contains(buffer_value);
    };

    if (absl::c_all_of(hlo_buffer.values(), is_moveable)) {
      candidates.push_back(
          ReuseCandidate{&hlo_buffer, assignment->HloBufferSize(hlo_buffer)});
    }
  }

  // Step 3: Try the largest buffers first; they are the hardest to fit into a
  // gap, and placing them frees the most space in `buffer_color`'s own heap.
  // Ties broken by buffer id (a stable unique key) for deterministic output.
  absl::c_sort(candidates, [](const auto& a, const auto& b) {
    return (a.size != b.size) ? (a.size > b.size)
                              : (a.hlo_buffer->id() < b.hlo_buffer->id());
  });

  // Returns true if any value of `candidate` is live at the same time as
  // `other_value`. If so, they cannot occupy overlapping storage.
  auto candidate_interferes_with = [&](const ReuseCandidate& candidate,
                                       const HloValue* other_value) {
    const auto other_range = assignment->GetValueLiveRange(other_value->id());
    return absl::c_any_of(candidate.hlo_buffer->values(),
                          [&](const HloValue* value) {
                            const auto candidate_range =
                                assignment->GetValueLiveRange(value->id());
                            // LiveRangeInterferes allows touching operand/user
                            // ranges for exact in-place sharing. This best-fit
                            // placer does not preserve the operand's exact
                            // chunk, so touching ranges must block placement.
                            return !(candidate_range.start > other_range.end ||
                                     other_range.start > candidate_range.end);
                          });
  };

  // Finds the best-fit free gap into which `candidate` fits inside
  // `allocation`, or nullopt if it does not fit. A gap is free if no buffer
  // occupying it is live at the same time as the candidate.
  auto find_placement = [&](const ReuseCandidate& candidate,
                            BufferAllocation& allocation) {
    // Collect the byte ranges that block the candidate: only buffers whose live
    // range overlaps the candidate's. Non-overlapping buffers are invisible
    // because the candidate can safely reuse their storage.
    std::vector<BufferAllocation::OffsetSize> blocking;
    for (const auto& [assigned_value, offset_size] :
         // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
         assignment->assigned_buffers(allocation)) {
      if (candidate_interferes_with(candidate, assigned_value)) {
        blocking.push_back(offset_size);
      }
    }
    int64_t alignment = assignment->color_alignment_(allocation.color());
    return FindBestFitGap(allocation, candidate.size, alignment,
                          std::move(blocking));
  };

  // Step 4: Place each candidate into the first compatible allocation where it
  // fits, committing through the normal AddAssignment path.
  int64_t placed_buffers = 0;
  for (const ReuseCandidate& candidate : candidates) {
    for (BufferAllocation* allocation : destinations) {
      std::optional<ReusePlacement> placement =
          find_placement(candidate, *allocation);
      if (!placement.has_value()) {
        continue;
      }
      // Commit: assign the whole buffer at the chosen offset and drop its
      // values from `values` so the caller does not allocate a separate heap
      // for them. The buffer keeps its own color; only the storage is shared.
      ABSL_RETURN_IF_ERROR(
          assignment->AddAssignment(allocation, *candidate.hlo_buffer,
                                    placement->offset, candidate.size));
      for (const HloValue* value : candidate.hlo_buffer->values()) {
        assignment->mutable_values(allocation)
            .cross_color_buffers.push_back(value);
        values->erase(value);
      }
      VLOG(2) << "Reused temp allocation #" << allocation->index() << " (color "
              << allocation->color() << ") for buffer color " << buffer_color
              << ": " << candidate.hlo_buffer->ToString() << " at offset "
              << placement->offset;
      ++placed_buffers;
      break;
    }
  }
  return placed_buffers;
}

namespace {

// Collects every HloInstruction pointer currently in `module` for membership
// validation of preset trace positions.
absl::flat_hash_set<const HloInstruction*> CollectModuleInstructions(
    const HloModule& module) {
  absl::flat_hash_set<const HloInstruction*> instructions;
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      instructions.insert(instruction);
    }
  }
  return instructions;
}

// Validates and resolves an old preset trace buffer ID to its current
// HloValue::Id using `buffer_id_to_position`, caching lookups in `id_cache`.
// Requires ValueIsDefinedAt except on kWhile, kConditional, and kParameter ops
// where OptimizePhiValues can collapse a trivial phi to a single value.
absl::StatusOr<int64_t> ResolvePresetTraceBufferId(
    int64_t old_id,
    const absl::flat_hash_map<int64_t, HloPosition>& buffer_id_to_position,
    LogicalBuffer::Color color, const HloDataflowAnalysis& dataflow,
    const absl::flat_hash_set<const HloInstruction*>& module_instructions,
    absl::flat_hash_map<int64_t, int64_t>& id_cache) {
  if (auto cached = id_cache.find(old_id); cached != id_cache.end()) {
    return cached->second;
  }
  auto it = buffer_id_to_position.find(old_id);
  TF_RET_CHECK(it != buffer_id_to_position.end())
      << "Missing preset trace position for buffer_id " << old_id;
  const HloPosition& pos = it->second;
  TF_RET_CHECK(module_instructions.contains(pos.instruction))
      << "Preset trace position references instruction not in module";
  TF_RET_CHECK(ShapeUtil::IndexIsValid(pos.instruction->shape(), pos.index))
      << "Invalid shape index " << pos.index << " for preset trace position on "
      << pos.instruction->ToString();
  const HloValue* value = nullptr;
  if (dataflow.ValueIsDefinedAt(pos.instruction, pos.index)) {
    value = &dataflow.GetValueDefinedAt(pos.instruction, pos.index);
  } else {
    const HloOpcode opcode = pos.instruction->opcode();
    TF_RET_CHECK(opcode == HloOpcode::kWhile ||
                 opcode == HloOpcode::kConditional ||
                 opcode == HloOpcode::kParameter)
        << "Expected HloValue definition at preset trace position "
        << pos.ToString();
    const HloValueSet& value_set =
        dataflow.GetValueSet(pos.instruction, pos.index);
    TF_RET_CHECK(value_set.values().size() == 1)
        << "Expected unique HloValue at preset trace position "
        << pos.ToString() << ", got " << value_set.values().size();
    value = &value_set.GetUniqueValue();
  }
  TF_RET_CHECK(value->has_color())
      << "Expected colored HloValue at preset trace position "
      << pos.ToString();
  TF_RET_CHECK(value->color() == color)
      << "Preset trace color mismatch at " << pos.ToString() << ": expected "
      << color << ", got " << value->color();
  id_cache.emplace(old_id, value->id());
  return value->id();
}

// Tracks liveness and sharing state for one remapped HloValue::Id so collapsed
// trivial phi events do not double count allocations or create self sharing.
struct RemappedBufferState {
  bool live = false;
  int64_t live_sharers = 0;
  int64_t dropped_frees = 0;
  std::optional<int64_t> root;
};

// Applies one remapped trace event to `states`, rewriting self sharing
// SHARE_WITH events to ALLOC when the buffer is free. Returns false when the
// event is a nested reacquisition or its matching FREE and should be dropped.
bool ApplyRemappedTraceEvent(
    HeapSimulatorTrace::Event& event, std::optional<int64_t> new_canonical_id,
    absl::flat_hash_map<int64_t, RemappedBufferState>& states) {
  const int64_t new_buffer_id = event.buffer_id();
  // A buffer whose memory is held by a live sharer is never reacquired, so
  // roots never become sharers and one hop reaches the root.
  std::optional<int64_t> root;
  if (new_canonical_id.has_value()) {
    auto it = states.find(*new_canonical_id);
    root = it != states.end() && it->second.root.has_value()
               ? *it->second.root
               : *new_canonical_id;
  }
  RemappedBufferState& state = states[new_buffer_id];
  if (event.kind() == HeapSimulatorTrace::Event::FREE) {
    if (state.dropped_frees > 0) {
      --state.dropped_frees;
      return false;
    }
    const std::optional<int64_t> held_root = state.root;
    state.live = false;
    state.root.reset();
    if (held_root.has_value()) {
      --states.at(*held_root).live_sharers;
    }
    return true;
  }
  if (state.live || state.live_sharers > 0) {
    ++state.dropped_frees;
    return false;
  }
  state.live = true;
  if (root == new_buffer_id) {
    event.set_kind(HeapSimulatorTrace::Event::ALLOC);
    event.clear_share_with_canonical_id();
  } else if (root.has_value()) {
    event.set_share_with_canonical_id(*new_canonical_id);
    state.root = root;
    ++states[*root].live_sharers;
  }
  return true;
}

// Remaps `buffer_id` and `share_with_canonical_id` in `trace` from preset
// assignment IDs to current HloValue IDs in `assignment`, validating module
// membership, shape index, value definition, and `color` via
// `buffer_id_to_position`. Lazily populates `module_instructions` on first use.
//
// Collapsed trivial phis can map multiple old IDs onto one new ID, nesting
// ALLOC and FREE events or making a SHARE_WITH resolve to its own buffer.
// Because XProf adds the buffer size on every ALLOC and ComputePeakMemoryImpl
// rejects self sharing, reacquisitions while a buffer or a live sharer still
// holds memory are dropped with their matching FREE, and direct self sharing on
// a freed buffer is rewritten to ALLOC.
absl::StatusOr<HeapSimulatorTrace> RemapPresetHeapTrace(
    const HeapSimulatorTrace& trace,
    const absl::flat_hash_map<int64_t, HloPosition>& buffer_id_to_position,
    LogicalBuffer::Color color, const BufferAssignment& assignment,
    std::optional<absl::flat_hash_set<const HloInstruction*>>&
        module_instructions) {
  if (!module_instructions.has_value()) {
    module_instructions = CollectModuleInstructions(assignment.module());
  }
  HeapSimulatorTrace remapped_trace = trace;
  remapped_trace.clear_events();
  const HloDataflowAnalysis& dataflow = assignment.dataflow_analysis();
  absl::flat_hash_map<int64_t, int64_t> id_cache;
  absl::flat_hash_map<int64_t, RemappedBufferState> states;
  for (const HeapSimulatorTrace::Event& old_event : trace.events()) {
    HeapSimulatorTrace::Event event = old_event;
    ABSL_ASSIGN_OR_RETURN(int64_t new_buffer_id,
                     ResolvePresetTraceBufferId(
                         event.buffer_id(), buffer_id_to_position, color,
                         dataflow, *module_instructions, id_cache));
    event.set_buffer_id(new_buffer_id);
    std::optional<int64_t> new_canonical_id;
    if (event.kind() == HeapSimulatorTrace::Event::SHARE_WITH) {
      ABSL_ASSIGN_OR_RETURN(
          new_canonical_id,
          ResolvePresetTraceBufferId(event.share_with_canonical_id(),
                                     buffer_id_to_position, color, dataflow,
                                     *module_instructions, id_cache));
    }
    if (ApplyRemappedTraceEvent(event, new_canonical_id, states)) {
      *remapped_trace.add_events() = std::move(event);
    }
  }
  return remapped_trace;
}

}  // namespace

absl::Status BufferAssigner::AssignPresetBuffers(
    absl::flat_hash_set<const HloBuffer*>* assigned_buffers,
    BufferAssignment* assignment,
    const absl::flat_hash_set<LogicalBuffer::Color>* colors_to_assign) {
  if (!opts_.preset_assignments) {
    return absl::OkStatus();
  }

  // Populated lazily if an active preset color has both trace events and
  // position mappings, so dangling HloInstruction* entries fail cleanly.
  std::optional<absl::flat_hash_set<const HloInstruction*>> module_instructions;

  // Create an allocation for each preset color.
  absl::flat_hash_map<LogicalBuffer::Color, BufferAllocation*>
      preset_allocations;
  for (auto& color_and_info :
       opts_.preset_assignments->assignment_informations()) {
    LogicalBuffer::Color color(color_and_info.first);
    if (colors_to_assign != nullptr && !colors_to_assign->contains(color)) {
      continue;
    }
    auto inserted = preset_allocations.emplace(
        color,
        assignment->NewEmptyAllocation(color_and_info.second.size, color));
    BufferAllocation* inserted_allocation = inserted.first->second;
    const auto& buffer_id_to_position =
        color_and_info.second.buffer_id_to_position;
    if (buffer_id_to_position.empty() ||
        color_and_info.second.heap_simulator_trace.events().empty()) {
      assignment->AddHeapTrace(inserted_allocation,
                               color_and_info.second.heap_simulator_trace);
    } else {
      ABSL_ASSIGN_OR_RETURN(
          HeapSimulatorTrace remapped_trace,
          RemapPresetHeapTrace(color_and_info.second.heap_simulator_trace,
                               buffer_id_to_position, color, *assignment,
                               module_instructions));
      assignment->AddHeapTrace(inserted_allocation, std::move(remapped_trace));
    }
    VLOG(3) << "Created preset buffer allocation "
            << inserted_allocation->index()
            << ", color: " << inserted_allocation->color()
            << ", size: " << inserted_allocation->size();
  }

  const HloAliasAnalysis& alias_analysis = assignment->alias_analysis();

  for (auto& position_and_chunk : opts_.preset_assignments->chunks()) {
    const HloPosition& defining_position = position_and_chunk.first;
    const HloBuffer& buffer = alias_analysis.GetUniqueBufferAt(
        defining_position.instruction, defining_position.index);
    ABSL_ASSIGN_OR_RETURN(LogicalBuffer::Color color, buffer.color());
    if (colors_to_assign != nullptr && !colors_to_assign->contains(color)) {
      continue;
    }
    for (const HloValue* value : buffer.values()) {
      VLOG(3) << "Preset allocation for value: " << value->ToShortString();
      const HeapSimulator::Chunk& chunk = position_and_chunk.second;
      auto preset_allocations_iter = preset_allocations.find(value->color());
      CHECK(preset_allocations_iter != preset_allocations.end())
          << "No preset value allocation for color " << value->color()
          << " for " << value->ToShortString() << " found.";
      ABSL_RETURN_IF_ERROR(assignment->AddAssignmentToAllocation(
          preset_allocations_iter->second, *value, chunk.offset, chunk.size,
          assignment->GetValueLiveRange(value->id())));
    }

    assigned_buffers->insert(&buffer);
  }

  // Upon consumption of the preset assignments, delete it so that if this
  // method is called again, it does not assign the same buffers multiple times.
  opts_.preset_assignments = {};

  return absl::OkStatus();
}

absl::Status BufferAssigner::AssignBuffersWithSequentialOrdering(
    const flat_hash_map<const HloComputation*, flat_hash_set<const HloValue*>>&
        buffers_to_assign_sequentially,
    bool run_whole_module_heap_simulation, BufferAssignment* assignment,
    buffer_assignment::BufferAssignmentAlgorithmProto::Value
        buffer_assignment_algorithm,
    GlobalDecreasingSizeBestFitHeap<HloValue>::BufferIntervalCompare
        heap_buffer_interval_compare,
    std::optional<BufferAssignment::BufferIsolationOptions> isolation_options) {
  // Run the sequence of instructions through the heap simulator.  The
  // heuristic that seems to give the best results is lazy-best-fit, with all
  // runs of alloc / free calls sorted in decreasing size order.
  const HloOrdering& hlo_ordering = assignment->hlo_ordering();

  // Returns a heap algorithm that chooses the best result from several
  // algorithms.
  auto get_heap_algorithm = [&](int64_t alignment, LogicalBuffer::Color color)
      -> std::unique_ptr<HeapAlgorithm<HloValue>> {
    uint64_t page_size = assignment->module().config().page_size_kib() * 1024;
    if (page_size > 0 && color == BufferAssignment::kPagingColor) {
      // Check that all buffers that are assigned fit in the page size. This is
      // a requirement for multi-page buffer assignment.
      absl::c_for_each(buffers_to_assign_sequentially, [&](const auto& pair) {
        absl::c_for_each(pair.second, [&](const HloValue* hlo_value) {
          if (hlo_value->color() == color &&
              !assignment->alias_analysis().ValueLivesOut(*hlo_value)) {
            uint64_t size = assignment->buffer_size_(*hlo_value);
            CHECK_LE(size, page_size)
                << "Temp buffer size " << size << " is larger than page size "
                << page_size
                << " for hlo value: " << hlo_value->ToShortString();
          }
        });
      });
      VLOG(1) << "Executing multi page buffer assignment";
      return std::make_unique<ConstrainedGlobalDecreasingSizeBestFitHeap>(
          page_size, alignment, opts_.multi_page_strategy);
    }

    if (heap_buffer_interval_compare) {
      return std::make_unique<ConstrainedGlobalDecreasingSizeBestFitHeap>(
          assignment->multiheap_size_constraint_per_heap(), alignment,
          GlobalDecreasingSizeBestFitHeap<HloValue>::kCustom,
          heap_buffer_interval_compare);
    }
    using HeapType = GlobalDecreasingSizeBestFitHeap<HloValue>;

    auto build_algorithm =
        [alignment, assignment](
            buffer_assignment::BufferAssignmentAlgorithmProto::Value algo)
        -> std::unique_ptr<HeapAlgorithm<HloValue>> {
      switch (algo) {
        case buffer_assignment::BufferAssignmentAlgorithmProto::SPATIAL:
          return std::make_unique<ConstrainedGlobalDecreasingSizeBestFitHeap>(
              assignment->multiheap_size_constraint_per_heap(), alignment,
              HeapType::kSpatial);
        case buffer_assignment::BufferAssignmentAlgorithmProto::TEMPORAL:
          return std::make_unique<ConstrainedGlobalDecreasingSizeBestFitHeap>(
              assignment->multiheap_size_constraint_per_heap(), alignment,
              HeapType::kTemporal);
        case buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE:
          return std::make_unique<ConstrainedGlobalDecreasingSizeBestFitHeap>(
              assignment->multiheap_size_constraint_per_heap(), alignment,
              HeapType::kFastMerge);
        case buffer_assignment::BufferAssignmentAlgorithmProto::FAST_SPLIT:
          return std::make_unique<ConstrainedGlobalDecreasingSizeBestFitHeap>(
              assignment->multiheap_size_constraint_per_heap(), alignment,
              HeapType::kFastSplit);
        case buffer_assignment::BufferAssignmentAlgorithmProto::
            BEST_OF_SPATIAL_TEMPORAL:
        case buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT:
        default: {
          auto algorithms = std::make_unique<
              std::vector<std::unique_ptr<HeapAlgorithm<HloValue>>>>();
          algorithms->push_back(
              std::make_unique<ConstrainedGlobalDecreasingSizeBestFitHeap>(
                  assignment->multiheap_size_constraint_per_heap(), alignment,
                  HeapType::kSpatial));
          algorithms->push_back(
              std::make_unique<ConstrainedGlobalDecreasingSizeBestFitHeap>(
                  assignment->multiheap_size_constraint_per_heap(), alignment,
                  HeapType::kTemporal));
          return std::make_unique<ChooseBestHeapAlgorithm<HloValue>>(
              std::move(algorithms));
        }
      }
    };

    buffer_assignment::BufferAssignmentAlgorithmProto::Value algo_to_use =
        buffer_assignment_algorithm;
    if (algo_to_use ==
            buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE ||
        algo_to_use ==
            buffer_assignment::BufferAssignmentAlgorithmProto::FAST_SPLIT) {
      if (!opts_.supports_fast_buffer_assignment(color)) {
        algo_to_use =
            buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT;
      }
    }
    return build_algorithm(algo_to_use);
  };

  if (run_whole_module_heap_simulation) {
    // Run the heap simulation over the whole module. This reduces memory
    // usage, since buffers for kCall, kWhile, and kConditional
    // sub-computations are only live for the duration of their calling
    // instructions.
    VLOG(1) << "Running whole-module heap simulation";
    HloSchedule schedule(&assignment->module());
    flat_hash_set<const HloValue*> all_buffers_to_assign;
    for (const auto& pair : buffers_to_assign_sequentially) {
      const HloComputation* computation = pair.first;
      const flat_hash_set<const HloValue*>& buffers_to_assign = pair.second;
      const HloInstructionSequence* instruction_sequence =
          hlo_ordering.SequentialOrder(*computation);
      CHECK(instruction_sequence != nullptr) << computation->name();
      schedule.set_sequence(computation, *instruction_sequence);
      all_buffers_to_assign.insert(buffers_to_assign.begin(),
                                   buffers_to_assign.end());
    }
    auto color_map = SplitBuffersByColor(all_buffers_to_assign);
    std::vector<LogicalBuffer::Color> sorted_colors = GetColors(color_map);
    sorted_colors = SortColorsForCanUseAllocation(sorted_colors);

    for (auto color : sorted_colors) {
      // First try to place this color's buffers into the free space of already-
      // materialized compatible allocations (earlier colors). Whatever fits is
      // removed from color_map[color] and will not get its own allocation.
      ABSL_ASSIGN_OR_RETURN(
          int64_t reused_buffers,
          ReuseCompatibleTempHeaps(&color_map[color], color, assignment));
      VLOG(2) << "Placed " << reused_buffers << " buffers of color " << color
              << " into existing compatible temp allocations";

      // All buffers were placed into existing allocations. Nothing left to
      // heap-simulate for this color.
      if (color_map[color].empty()) {
        continue;
      }

      VLOG(2) << "Simulating heap for color " << color;
      int64_t alignment = assignment->color_alignment_(color);
      HeapSimulator::Options options;
      options.alloc_constants = opts_.allocate_buffers_for_constants;
      options.view_color = opts_.dus_view_color;
      options.buffers_to_assign = &color_map[color];
      HeapSimulator::Result<HloValue> result;
      ABSL_ASSIGN_OR_RETURN(
          result, HeapSimulator::Run(get_heap_algorithm(alignment, color),
                                     assignment->module(), schedule,
                                     assignment->alias_analysis(), alias_info_,
                                     &assignment->buffer_size_, options));
      ABSL_RETURN_IF_ERROR(AssignBuffersFromHeapSimulator(result, assignment, color,
                                                     isolation_options));
    }
  } else {
    // Run the heap-simulation on a per-computation basis. Buffers for
    // sub-computations are assigned disjoint BufferAllocations, assuming the
    // worst-case that they may all be live concurrently.
    VLOG(1) << "Running per-computation heap simulation";
    for (const auto& pair : buffers_to_assign_sequentially) {
      const HloComputation* computation = pair.first;
      const flat_hash_set<const HloValue*>& buffers_to_assign = pair.second;
      const HloInstructionSequence* instruction_sequence =
          hlo_ordering.SequentialOrder(*computation);
      CHECK(instruction_sequence != nullptr) << computation->name();
      auto color_map = SplitBuffersByColor(buffers_to_assign);
      std::vector<LogicalBuffer::Color> sorted_colors = GetColors(color_map);
      absl::c_sort(sorted_colors);
      for (auto color : sorted_colors) {
        VLOG(2) << "Simulating heap for color " << color;
        int64_t alignment = assignment->color_alignment_(color);
        HeapSimulator::Options options;
        options.buffers_to_assign = &color_map[color];
        options.view_color = opts_.dus_view_color;
        HeapSimulator::Result<HloValue> result;
        ABSL_ASSIGN_OR_RETURN(
            result, HeapSimulator::Run(
                        get_heap_algorithm(alignment, color), *computation,
                        *instruction_sequence, assignment->alias_analysis(),
                        alias_info_, &assignment->buffer_size_, options));
        ABSL_RETURN_IF_ERROR(AssignBuffersFromHeapSimulator(
            result, assignment, color, isolation_options));
      }
    }
  }
  return absl::OkStatus();
}

namespace {
// Computes and returns the set of logical buffers live at the point of
// maximal liveness in the given heap trace. LogicalBuffers are (stabily)
// sorted by id.
std::vector<const HloValue*> ComputePeakMemoryLogicalBuffers(
    const absl::flat_hash_map<const HloValue*, BufferAllocation::OffsetSize>&
        assigned_buffers,
    const HeapSimulatorTrace& heap_trace) {
  // Create a map from LogicalBuffer::Id to LogicalBuffer* for the logical
  // buffers in this allocation.
  absl::flat_hash_map<BufferValue::Id, const HloValue*> id_to_value;
  absl::flat_hash_map<const HloValue*, int64_t> buffer_sizes;
  // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
  for (const auto& pair : assigned_buffers) {
    const HloValue* value = pair.first;
    const BufferAllocation::OffsetSize& offset_size = pair.second;
    id_to_value[value->id()] = value;
    buffer_sizes[value] = offset_size.size;
  }
  VLOG(1) << "Compute peak memory logical buffers";

  // To properly account for shared buffers, we keep track of the number of
  // instances of the same shared buffer are currently live, their canonical ids
  // and the size we had returned when allocating the buffer so that we can
  // return the -size when freeing the buffer.
  absl::flat_hash_map<int64_t, int> num_outstanding_shared_buffers;
  absl::flat_hash_map<int64_t, int64_t> shared_canonical_ids;
  absl::flat_hash_map<int64_t, int64_t> allocated_sizes;
  // Returns how much the given event increases the total size of live
  // buffers. Can be negative.
  auto memory_delta = [&](const HeapSimulatorTrace::Event& event) -> int64_t {
    const HloValue* buffer = id_to_value.at(event.buffer_id());
    const int64_t buffer_size = buffer_sizes.at(buffer);
    if (event.kind() == HeapSimulatorTrace::Event::ALLOC) {
      num_outstanding_shared_buffers[event.buffer_id()] = 1;
      allocated_sizes[event.buffer_id()] = buffer_size;
      return buffer_size;
    } else if (event.kind() == HeapSimulatorTrace::Event::SHARE_WITH) {
      shared_canonical_ids[event.buffer_id()] = event.share_with_canonical_id();
      if (++num_outstanding_shared_buffers[event.share_with_canonical_id()] ==
          1) {
        // This shared buffer is currently the only instance of the buffer with
        // the canonical id. So we return the buffer size.
        allocated_sizes[event.buffer_id()] = buffer_size;
        return buffer_size;
      }
      // There are multiple instances of this buffer, so return 0.
      allocated_sizes[event.buffer_id()] = 0;
      return 0;
    } else if (event.kind() == HeapSimulatorTrace::Event::FREE) {
      auto shared_canonical_id_it =
          shared_canonical_ids.find(event.buffer_id());
      // Decrement the outstanding instances of this buffer and return the
      // -size.
      int64_t buffer_id = (shared_canonical_id_it == shared_canonical_ids.end())
                              ? event.buffer_id()
                              : shared_canonical_id_it->second;
      --num_outstanding_shared_buffers[buffer_id];
      return -1 * allocated_sizes[event.buffer_id()];
    }
    LOG(FATAL) << "Unknown event kind: " << event.kind();
  };

  // First compute the size of the maximal live set.
  int64_t max_live_size = 0;
  int64_t live_size = 0;
  for (const auto& event : heap_trace.events()) {
    if (!id_to_value.contains(event.buffer_id())) {
      // Skip as the buffer associated with this trace event is not placed into
      // this allocation. This can happen when size constraints are given to the
      // heap simulator.
      continue;
    }
    live_size += memory_delta(event);
    if (max_live_size < live_size) {
      max_live_size = live_size;
    }
  }

  // Next gather the set of logical buffers live at the earliest point of
  // maximal live set size.
  absl::flat_hash_set<const HloValue*> live_values;
  live_size = 0;
  num_outstanding_shared_buffers.clear();
  for (const auto& event : heap_trace.events()) {
    if (!id_to_value.contains(event.buffer_id())) {
      // Skip as the buffer associated with this trace event is not placed into
      // this allocation. This can happen when size constraints are given to the
      // heap simulator.
      continue;
    }
    const HloValue* value = id_to_value.at(event.buffer_id());
    int64_t delta = memory_delta(event);
    // To avoid including buffers that are aliases of each other to the peak
    // buffers list, only add the buffers that memory_delta returns non-zero
    // positive sizes. memory_delta returns 0 as the size for the buffer already
    // has a live alias of itself.
    if (delta > 0) {
      InsertOrDie(&live_values, value);
    } else if (delta < 0) {
      CHECK(live_values.contains(value));
      live_values.erase(value);
    }
    live_size += delta;

    if (live_size == max_live_size) {
      break;
    }
  }
  CHECK_EQ(live_size, max_live_size);

  std::vector<const HloValue*> live_values_vector;
  live_values_vector.insert(live_values_vector.end(), live_values.begin(),
                            live_values.end());

  // Stabily sort the live buffers.
  absl::c_sort(live_values_vector, [](const HloValue* a, const HloValue* b) {
    return a->id() < b->id();
  });
  VLOG(4) << "Peak memory buffer:";
  for (auto value : live_values_vector) {
    VLOG(4) << "  " << value->ToString();
  }
  return live_values_vector;
}

}  // namespace

void BufferAssigner::IsolateHeapBuffers(
    std::optional<BufferAssignment::BufferIsolationOptions> isolation_options,
    const BufferAssignment* assignment, LogicalBuffer::Color color,
    HeapSimulator::Result<HloValue>& result) const {
  if (!isolation_options) {
    return;
  }

  result.heap_size = 0;
  for (HeapSimulator::HeapResult<HloValue>& heap_result : result.heap_results) {
    if (absl::c_find(isolation_options->config.isolation_colors(), color) !=
        isolation_options->config.isolation_colors().end()) {
      VLOG(1) << "Isolating color: " << color;
      int64_t alignment = assignment->color_alignment_(color);
      // First, sort the values by the provided comparison function.
      std::vector<const HloValue*> sorted_values;
      sorted_values.reserve(heap_result.chunk_map.size());
      for (const auto& [value, chunk] : heap_result.chunk_map) {
        sorted_values.push_back(value);
      }
      absl::c_sort(sorted_values, isolation_options->hlo_value_compare);

      // Calculate the offset to place the next isolated buffer.
      int64_t isolation_offset =
          RoundUpTo(isolation_options->config.base_offset_bytes() +
                        heap_result.heap_size +
                        isolation_options->config.isolation_padding_bytes(),
                    alignment);
      int64_t value_index;
      // Iterate on the buffers up to the size of values or the fuel, whichever
      // is smaller.
      for (value_index = 0;
           value_index < std::min(static_cast<int64_t>(sorted_values.size()),
                                  isolation_options->config.isolation_fuel());
           ++value_index) {
        const HloValue* value = sorted_values[value_index];
        HeapSimulator::Chunk& chunk = heap_result.chunk_map.at(value);
        VLOG(1) << "Isolating " << value->ToShortString() << " from "
                << chunk.offset << " to " << isolation_offset;
        chunk.offset = isolation_offset;
        isolation_offset += RoundUpTo(
            chunk.size + isolation_options->config.isolation_padding_bytes(),
            alignment);
      }
      // For the values that aren't isolated, adjust the offset by the provided
      // base offset.
      for (; value_index < sorted_values.size(); ++value_index) {
        const HloValue* value = sorted_values[value_index];
        HeapSimulator::Chunk& chunk = heap_result.chunk_map.at(value);
        int64_t new_offset = RoundUpTo(
            chunk.offset + isolation_options->config.base_offset_bytes(),
            alignment);
        VLOG(1) << "Not isolating " << value->ToShortString() << ", from "
                << chunk.offset << " to " << new_offset;
        chunk.offset = new_offset;
      }
      heap_result.heap_size = isolation_offset;
    }
    result.heap_size += heap_result.heap_size;
  }
}

absl::Status BufferAssigner::AssignBuffersFromHeapSimulator(
    HeapSimulator::Result<HloValue>& result, BufferAssignment* assignment,
    BufferValue::Color color,
    std::optional<BufferAssignment::BufferIsolationOptions> isolation_options) {
  IsolateHeapBuffers(isolation_options, assignment, color, result);
  if (result.fragmentation_size >= 0) {
    assignment->fragmentation_bytes_by_color_[color] +=
        result.fragmentation_size;
  }
  VLOG(1) << "Result size from heap simulator: " << result.heap_size;

  // Iterate through heap_results. For each heap_result, create a new allocation
  // in `assignment`.
  int64_t page_index = 0;
  for (const HeapSimulator::HeapResult<HloValue>& heap_result :
       result.heap_results) {
    BufferAllocation* allocation =
        assignment->NewEmptyAllocation(heap_result.heap_size, color);
    if (assignment->module().config().page_size_kib() > 0 &&
        color == BufferAssignment::kPagingColor) {
      allocation->set_page_id(page_index++);
    }
    for (const auto& [value, chunk] : heap_result.chunk_map) {
      TF_RET_CHECK(
          opts_.can_use_allocation(value->color(), allocation->color()) ||
          (opts_.temp_buffer_color == allocation->color() &&
           value->color() == 0))
          << "Buffer color " << value->color() << " for buffer " << *value
          << " cannot use temp allocation color " << allocation->color() << ".";
      ABSL_RETURN_IF_ERROR(assignment->AddAssignment(allocation, *value,
                                                chunk.offset, chunk.size));
    }
    assignment->mutable_values(allocation).peak_buffers =
        ComputePeakMemoryLogicalBuffers(
            assignment->assigned_buffers(*allocation), result.debug_trace);

    XLA_VLOG_LINES(2, assignment->AllocationToString(*allocation));

    assignment->AddHeapTrace(allocation, result.debug_trace);
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<BufferAssignment>>
BufferAssigner::CreateAssignment(
    const HloModule* module, std::unique_ptr<HloOrdering> hlo_ordering,
    BufferValue::SizeFunction buffer_size,
    LogicalBuffer::AlignmentFunction color_alignment) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                   HloAliasAnalysis::Run(module, alias_info_));

  // Set up a schedule for each computation.
  HloSchedule schedule(module);
  for (const HloComputation* computation : module->computations()) {
    const HloInstructionSequence* instruction_sequence =
        hlo_ordering->SequentialOrder(*computation);
    const bool has_sequential_order = instruction_sequence != nullptr;
    if (has_sequential_order) {
      schedule.set_sequence(computation, *instruction_sequence);
    }
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloLiveRange> hlo_live_range,
                   HloLiveRange::Run(schedule, *alias_analysis,
                                     module->entry_computation(), true));

  // A view base's storage is read through the view by the view's consumers,
  // so its live range must reach the last transitive reader; allocation reuse
  // decisions below consult these live ranges.
  if (opts_.dus_view_color.has_value()) {
    ExtendViewBaseLiveRanges(hlo_live_range.get(),
                             alias_analysis->dataflow_analysis(),
                             *opts_.dus_view_color);
  }

  VLOG(1) << "Assigning buffers to module " << module->name();
  XLA_VLOG_LINES(3, module->ToString());
  XLA_VLOG_LINES(3, alias_analysis->ToString());
  XLA_VLOG_LINES(3, alias_analysis->dataflow_analysis().ToString());
  VLOG(1) << "Number of buffers to assign: "
          << alias_analysis->buffers().size();

  // Can't use std::make_unique because BufferAssignment constructor is
  // private.
  std::unique_ptr<BufferAssignment> assignment(new BufferAssignment(
      module, std::move(hlo_ordering), std::move(buffer_size),
      std::move(color_alignment), std::move(alias_analysis),
      std::move(hlo_live_range)));

  ABSL_RETURN_IF_ERROR(
      opts_.colorer(&assignment->alias_analysis(), assignment->hlo_ordering()));
  ABSL_RETURN_IF_ERROR(PrecomputeFixedOffsets(assignment->alias_analysis()));
  VLOG(3) << "After coloring:";
  XLA_VLOG_LINES(3,
                 assignment->alias_analysis().dataflow_analysis().ToString());

  std::vector<const HloComputation*> thread_local_computations;
  std::vector<const HloComputation*> global_computations;
  ABSL_RETURN_IF_ERROR(GatherComputationsByAllocationType(
      module, &thread_local_computations, &global_computations));

  if (!opts_.enable_fallback) {
    ABSL_RETURN_IF_ERROR(RunAssignBuffers(
        module, global_computations, thread_local_computations,
        assignment.get(), opts_.buffer_assignment_algorithm,
        opts_.assignment_algorithm_for_computations_without_ordering));
  } else {
    ABSL_RETURN_IF_ERROR(RunAssignBuffersWithFallback(module, global_computations,
                                                 thread_local_computations,
                                                 assignment.get()));
  }

  XLA_VLOG_LINES(2, assignment->ToString());
  assignment->ComputeSummaryStats();
  XLA_VLOG_LINES(1, assignment->StatsString(alias_info_));
  VLOG(1) << "Buffer assignment done.";
  return std::move(assignment);
}

absl::Status BufferAssigner::RunAssignBuffersWithFallback(
    const HloModule* module,
    const std::vector<const HloComputation*>& global_computations,
    const std::vector<const HloComputation*>& thread_local_computations,
    BufferAssignment* assignment) {
  TF_RET_CHECK(!opts_.temp_buffer_color.has_value() ||
               *opts_.temp_buffer_color == 0);
  // 1. Backup preset assignments for potential fallback. Because the primary
  // assignment run consumes opts_.preset_assignments, we create an identical
  // clone to restore if fallback occurs.
  std::unique_ptr<memory_space_assignment::PresetAssignments> backup_presets;
  if (opts_.preset_assignments) {
    backup_presets = opts_.preset_assignments->ClonePresetAssignments();
  }

  // 2. Define the assignment strategies to try. The (non-sequential,
  // sequential) pairs are, depending on the sequential algorithm:
  //  * FAST_MERGE: (FAST_MERGE, FAST_MERGE) -> (FAST_MERGE, FAST_SPLIT) ->
  //    (SPATIAL, SPATIAL) -> (SPATIAL, TEMPORAL)
  //  * FAST_SPLIT: (FAST_MERGE, FAST_SPLIT) -> (SPATIAL, SPATIAL) ->
  //    (SPATIAL, TEMPORAL)
  //  * SPATIAL: (FAST_MERGE, SPATIAL) -> (SPATIAL, SPATIAL) ->
  //    (SPATIAL, TEMPORAL)
  //  * TEMPORAL: (FAST_MERGE, TEMPORAL) -> (SPATIAL, SPATIAL) ->
  //    (SPATIAL, TEMPORAL)
  //  * DEFAULT, BEST_OF_SPATIAL_TEMPORAL: (FAST_MERGE, X) -> (SPATIAL, X)
  // The best assignment of each color is kept, so trying SPATIAL and then
  // TEMPORAL is like BEST_OF_SPATIAL_TEMPORAL, but skips TEMPORAL if SPATIAL
  // fits.
  using SequentialAlgorithm = buffer_assignment::BufferAssignmentAlgorithmProto;
  using NonSequentialAlgorithm =
      buffer_assignment::AssignmentAlgorithmForComputationsWithoutOrderingProto;
  const NonSequentialAlgorithm::Value non_sequential =
      opts_.assignment_algorithm_for_computations_without_ordering;
  const SequentialAlgorithm::Value sequential =
      opts_.buffer_assignment_algorithm;
  std::vector<BufferAssigner::AssignmentStrategy> assignment_strategies;
  // Adds the strategy unless it was already added.
  auto add_strategy = [&](NonSequentialAlgorithm::Value strategy_non_sequential,
                          SequentialAlgorithm::Value strategy_sequential) {
    for (const BufferAssigner::AssignmentStrategy& strategy :
         assignment_strategies) {
      if (strategy.non_sequential_algorithm == strategy_non_sequential &&
          strategy.sequential_algorithm == strategy_sequential) {
        return;
      }
    }
    assignment_strategies.push_back(
        {strategy_non_sequential, strategy_sequential});
  };

  add_strategy(non_sequential, sequential);
  if (sequential == SequentialAlgorithm::FAST_MERGE) {
    add_strategy(non_sequential, SequentialAlgorithm::FAST_SPLIT);
  }

  const NonSequentialAlgorithm::Value fallback_non_sequential =
      non_sequential == NonSequentialAlgorithm::FAST_MERGE
          ? opts_.fallback_algorithm_for_computations_without_ordering
          : non_sequential;
  if (sequential == SequentialAlgorithm::DEFAULT ||
      sequential == SequentialAlgorithm::BEST_OF_SPATIAL_TEMPORAL) {
    add_strategy(fallback_non_sequential, sequential);
  } else if (opts_.fallback_algorithm == SequentialAlgorithm::DEFAULT) {
    add_strategy(fallback_non_sequential, SequentialAlgorithm::SPATIAL);
    add_strategy(fallback_non_sequential, SequentialAlgorithm::TEMPORAL);
  } else {
    add_strategy(fallback_non_sequential, opts_.fallback_algorithm);
  }

  // The first step of RunAssignBuffers (AssignBuffersForGlobalComputations)
  // only depends on the non-sequential algorithm. Its result, i.e. the
  // allocations it creates and the temp buffers it leaves for heap simulation,
  // is cached and reused by the following strategies with the same
  // non-sequential algorithm.
  std::optional<
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::Value>
      cached_non_sequential_algorithm;
  BufferAssignment::State cached_non_sequential_assignment_state;
  absl::flat_hash_map<const HloComputation*,
                      absl::flat_hash_set<const HloValue*>>
      cached_buffers_to_assign_sequentially;

  // The lowest memory usage and the assignment with it for each color that
  // exceeded its memory limit with every strategy so far. Colors are assigned
  // independently, so each one keeps its own best assignment.
  struct BestAssignment {
    int64_t memory_usage;
    std::shared_ptr<const BufferAssignment::State> snapshot;
  };
  absl::flat_hash_map<LogicalBuffer::Color, BestAssignment> best_assignments;

  std::optional<absl::flat_hash_set<LogicalBuffer::Color>> active_colors;

  // 3. Iterate through the assignment strategies. Return the first result that
  // fits the limit for all colors, or the best per color if none fits.
  for (const BufferAssigner::AssignmentStrategy& strategy :
       assignment_strategies) {
    const std::string non_sequential_name(
        NonSequentialAlgorithm::Value_Name(strategy.non_sequential_algorithm));
    const std::string sequential_name(
        SequentialAlgorithm::Value_Name(strategy.sequential_algorithm));
    LOG(INFO) << "Trying strategy: " << non_sequential_name << ", "
              << sequential_name;
    const absl::flat_hash_set<LogicalBuffer::Color>* colors_to_assign =
        active_colors.has_value() ? &*active_colors : nullptr;

    if (cached_non_sequential_algorithm == strategy.non_sequential_algorithm) {
      // Reuse the cached AssignBuffersForGlobalComputations result for the
      // colors that are reassigned.
      if (colors_to_assign != nullptr) {
        assignment->RestoreStateForColors(
            cached_non_sequential_assignment_state, *colors_to_assign);
        // NOLINTNEXTLINE : the order of the loop is not important.
        for (auto& [comp, buffers] : cached_buffers_to_assign_sequentially) {
          absl::erase_if(buffers, [&](const HloValue* value) {
            return !colors_to_assign->contains(value->color());
          });
        }
      } else {
        assignment->RestoreState(cached_non_sequential_assignment_state);
      }
    } else {
      if (backup_presets) {
        opts_.preset_assignments = backup_presets->ClonePresetAssignments();
      }
      if (colors_to_assign != nullptr) {
        assignment->ClearAllocationsForColors(*colors_to_assign);
      } else {
        assignment->ClearAllocations();
      }
      // Clear the buffers collected for the previous non-sequential algorithm.
      cached_buffers_to_assign_sequentially.clear();
      ABSL_RETURN_IF_ERROR(AssignBuffersForGlobalComputations(
          global_computations, &cached_buffers_to_assign_sequentially,
          assignment, strategy.non_sequential_algorithm, colors_to_assign));

      cached_non_sequential_algorithm = strategy.non_sequential_algorithm;
      cached_non_sequential_assignment_state = assignment->GetState();
    }

    // Proceed identically to what RunAssignBuffers does, but skip step 1
    // (AssignBuffersForGlobalComputations) since we just did it.
    ABSL_RETURN_IF_ERROR(RunAssignBuffers(
        module, global_computations, thread_local_computations, assignment,
        strategy.sequential_algorithm, strategy.non_sequential_algorithm,
        colors_to_assign, &cached_buffers_to_assign_sequentially));

    absl::btree_map<LogicalBuffer::Color, int64_t> allocated_bytes_by_color;
    for (const BufferAllocation& alloc : assignment->Allocations()) {
      LogicalBuffer::Color color = alloc.color();
      if (alloc.IsPreallocatedTempBuffer()) {
        int64_t alignment = assignment->color_alignment_(color);
        int64_t& allocated_bytes = allocated_bytes_by_color[color];
        int64_t base = RoundUpTo(allocated_bytes, alignment);
        allocated_bytes = base + alloc.size();
      } else if (!alloc.is_thread_local()) {
        allocated_bytes_by_color[color] += alloc.size();
      }
    }

    absl::flat_hash_set<LogicalBuffer::Color> fallback_colors;
    for (const auto& [color, total_allocated_bytes] :
         allocated_bytes_by_color) {
      int64_t memory_limit = GetMemoryLimit(*assignment, color);
      if (memory_limit > 0) {
        // Apply a safety margin of 2.5 GiB to the initial memory limit.
        constexpr int64_t kTwoPointFiveGiB = int64_t{5} << 29;
        int64_t adjusted_limit =
            std::max<int64_t>(0, memory_limit - kTwoPointFiveGiB);

        if (total_allocated_bytes > adjusted_limit) {
          fallback_colors.insert(color);
          VLOG(1) << "BufferAssignment strategy (non_sequential: "
                  << non_sequential_name << ", sequential: " << sequential_name
                  << ") exceeded memory limit for color " << color << " ("
                  << total_allocated_bytes << " bytes vs limit of "
                  << adjusted_limit << " bytes).";
        } else {
          VLOG(1) << "BufferAssignment strategy (non_sequential: "
                  << non_sequential_name << ", sequential: " << sequential_name
                  << ") did not exceed memory limit for color " << color << " ("
                  << total_allocated_bytes << " bytes vs limit of "
                  << adjusted_limit << " bytes).";
        }
      } else {
        VLOG(1) << "BufferAssignment strategy (non_sequential: "
                << non_sequential_name << ", sequential: " << sequential_name
                << ") did not set memory limit for color " << color
                << ". Fallback not triggered.";
      }
    }

    if (fallback_colors.empty()) {
      return absl::OkStatus();
    }
    // The colors that fit now keep this assignment.
    absl::erase_if(best_assignments, [&](const auto& entry) {
      return !fallback_colors.contains(entry.first);
    });
    // Record the colors whose memory usage improved, with a snapshot since the
    // next strategy reassigns them. After the last strategy, the current
    // assignment is kept, so no snapshot is taken.
    const bool is_last_strategy = &strategy == &assignment_strategies.back();
    std::shared_ptr<const BufferAssignment::State> snapshot;
    for (const auto& [color, memory_usage] : allocated_bytes_by_color) {
      if (!fallback_colors.contains(color)) {
        continue;
      }
      auto it = best_assignments.find(color);
      if (it != best_assignments.end() &&
          it->second.memory_usage <= memory_usage) {
        continue;
      }
      if (snapshot == nullptr && !is_last_strategy) {
        snapshot = std::make_shared<const BufferAssignment::State>(
            assignment->GetState());
      }
      best_assignments[color] = {memory_usage, snapshot};
    }
    active_colors = std::move(fallback_colors);
  }

  // No strategy fits all colors. Each color that still exceeds its limit gets
  // its best assignment back, unless it is the current one.
  std::vector<LogicalBuffer::Color> colors_to_restore;
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [color, best_assignment] : best_assignments) {
    if (best_assignment.snapshot != nullptr) {
      colors_to_restore.push_back(color);
    }
  }
  absl::c_sort(colors_to_restore);
  for (LogicalBuffer::Color color : colors_to_restore) {
    assignment->RestoreStateForColors(*best_assignments.at(color).snapshot,
                                      {color});
  }
  return absl::OkStatus();
}

absl::Status BufferAssigner::RunAssignBuffers(
    const HloModule* module,
    const std::vector<const HloComputation*>& global_computations,
    const std::vector<const HloComputation*>& thread_local_computations,
    BufferAssignment* assignment,
    buffer_assignment::BufferAssignmentAlgorithmProto::Value
        sequential_algorithm,
    buffer_assignment::AssignmentAlgorithmForComputationsWithoutOrderingProto::
        Value non_sequential_algorithm,
    const absl::flat_hash_set<LogicalBuffer::Color>* colors_to_assign,
    const flat_hash_map<const HloComputation*, flat_hash_set<const HloValue*>>*
        precomputed_sequential_buffers) {
  // First assign buffers for global computations. Temporary buffers for
  // sequential computations are collected in
  // 'buffers_to_assign_sequentially'. Skipped if the caller has already done
  // this and passed the collected buffers in `precomputed_sequential_buffers`.
  flat_hash_map<const HloComputation*, flat_hash_set<const HloValue*>>
      local_buffers_to_assign_sequentially;
  if (precomputed_sequential_buffers == nullptr) {
    ABSL_RETURN_IF_ERROR(AssignBuffersForGlobalComputations(
        global_computations, &local_buffers_to_assign_sequentially, assignment,
        non_sequential_algorithm, colors_to_assign));
  }
  const flat_hash_map<const HloComputation*, flat_hash_set<const HloValue*>>&
      buffers_to_assign_sequentially =
          precomputed_sequential_buffers != nullptr
              ? *precomputed_sequential_buffers
              : local_buffers_to_assign_sequentially;
  // Assign buffers with sequential ordering, if any. If all global
  // computations are sequential, we can run heap simulation on the whole
  // module, which reduces memory usage.
  const bool run_whole_module_heap_simulation =
      buffers_to_assign_sequentially.size() == global_computations.size();
  VLOG(2) << "Running whole module heap simulation: "
          << run_whole_module_heap_simulation;
  const int32_t multiheap_size_constraint_per_heap =
      module->config().debug_options().xla_multiheap_size_constraint_per_heap();
  VLOG(2) << "Multiheap per heap size limit: "
          << multiheap_size_constraint_per_heap;
  ABSL_RETURN_IF_ERROR(AssignBuffersWithSequentialOrdering(
      buffers_to_assign_sequentially, run_whole_module_heap_simulation,
      assignment, sequential_algorithm, opts_.heap_buffer_interval_compare,
      opts_.isolation_options));

  std::vector<const HloComputation*> thread_local_computations_no_fusion;
  // Now assign buffers for thread-local computations. All LogicalBuffers get
  // their own BufferAllocation.

  for (auto* computation : thread_local_computations) {
    TF_RET_CHECK(computation != module->entry_computation());
    if (computation->IsFusionComputation()) {
      continue;
    }
    thread_local_computations_no_fusion.push_back(computation);
  }

  ABSL_RETURN_IF_ERROR(AssignBuffersForThreadLocalComputations(
      thread_local_computations_no_fusion, assignment));
  // Mark all buffers which may be live out of the entry computation as
  // "liveout".
  for (const HloBuffer* buffer :
       assignment->alias_analysis().LiveOutBuffers()) {
    VLOG(3) << "maybe_live_out LogicalBuffer: " << *buffer;
    if (assignment->HasAllocation(*buffer)) {
      BufferAllocation* alloc =
          assignment->GetMutableAssignedAllocation(*buffer);
      alloc->set_maybe_live_out(true);
      VLOG(3) << "maybe_live_out BufferAllocation: " << *alloc;
    }
  }

  // Combines allocations of temporary buffers into big BufferAllocations
  // subject to the buffer allocation size constraint. This can only be
  // performed after all buffers have been assigned, and after maybe_live_out
  // is marked, since it is used to determine whether an allocation contains
  // temporary buffers or not.
  ABSL_RETURN_IF_ERROR(assignment->CombineTempAllocations(opts_.temp_buffer_color,
                                                     fixed_offset_for_value_));
  return absl::OkStatus();
}

namespace {

struct Buffer {
  int64_t size;
  int64_t unpadded_size;
  int ref_count;
  struct Buffer* underlying;  // canonical buffer in case of SHARE_WITH
  explicit Buffer(int64_t size, int64_t unpadded_size)
      : size(size),
        unpadded_size(unpadded_size),
        ref_count(0),
        underlying(nullptr) {}
};

struct BufferMap {
  explicit BufferMap(
      const BufferAssignmentProto& proto,
      const absl::flat_hash_map<int64_t, int64_t>& unpadded_sizes) {
    buffers.reserve(proto.logical_buffers_size());
    for (const LogicalBufferProto& b : proto.logical_buffers()) {
      buffers.push_back(Buffer(b.size(), unpadded_sizes.at(b.id())));
      id_to_buffer[b.id()] = &buffers.back();
    }
  }
  absl::flat_hash_map<int64_t, Buffer*> id_to_buffer;
  std::vector<Buffer> buffers;
};

PeakMemorySizes AllocateStaticBuffers(BufferMap& buffers,
                                      const BufferAssignmentProto& proto) {
  int64_t padded_memory = 0;
  int64_t unpadded_memory = 0;
  for (const auto& alloc : proto.buffer_allocations()) {
    if (alloc.is_thread_local()) {
      continue;
    }
    if (alloc.is_persistent()) {
      padded_memory += alloc.size();
      unpadded_memory += alloc.size();
      continue;
    }
    if (!alloc.is_entry_computation_parameter() && !alloc.is_constant() &&
        !alloc.maybe_live_out()) {
      continue;
    }
    Buffer* largest_buffer = nullptr;
    size_t largest_size = 0;
    for (const auto& assigned : alloc.assigned()) {
      if (!buffers.id_to_buffer.contains(assigned.logical_buffer_id())) {
        continue;
      }
      Buffer* buffer = buffers.id_to_buffer[assigned.logical_buffer_id()];
      if (buffer->size > largest_size) {
        largest_size = buffer->size;
        largest_buffer = buffer;
      }
    }
    if (largest_buffer) {
      largest_buffer->ref_count++;
      padded_memory += largest_buffer->size;
      unpadded_memory += largest_buffer->unpadded_size;
    }
  }
  return {padded_memory, unpadded_memory};
}

}  // namespace

absl::StatusOr<absl::flat_hash_map<int64_t, int64_t>>
ComputeLogicalBufferUnpaddedSizes(
    const HloModuleProto& hlo_module_proto,
    const BufferAssignmentProto& buffer_assignment_proto) {
  absl::flat_hash_map<int64_t, const HloInstructionProto*> id_to_instruction;
  for (const HloComputationProto& computation :
       hlo_module_proto.computations()) {
    for (const HloInstructionProto& instruction : computation.instructions()) {
      id_to_instruction[instruction.id()] = &instruction;
    }
  }

  absl::flat_hash_map<int64_t, int64_t> logical_buffer_unpadded_sizes;
  for (const LogicalBufferProto& buffer_proto :
       buffer_assignment_proto.logical_buffers()) {
    const HloInstructionProto* instruction_proto =
        id_to_instruction.at(buffer_proto.defined_at().instruction_id());
    const xla::ShapeProto* subshape_proto = &instruction_proto->shape();

    // If this buffer is returned as a part of a tuple, dig into said tuple to
    // find the shape information.
    const auto& shape_index = buffer_proto.defined_at().shape_index();
    for (int64_t i : shape_index) {
      if (i < 0 || i >= subshape_proto->tuple_shapes_size()) {
        // If any component is out of range or encounters a non-tuple before the
        // path is exhausted, fall back to historical behavior (applying only
        // the last component at the top level if in range, otherwise keeping
        // the top-level shape) rather than crashing on data-dependent input.
        subshape_proto = &instruction_proto->shape();
        int64_t back = shape_index.Get(shape_index.size() - 1);
        if (back >= 0 && back < subshape_proto->tuple_shapes_size()) {
          subshape_proto = &subshape_proto->tuple_shapes(back);
        }
        break;
      }
      subshape_proto = &subshape_proto->tuple_shapes(i);
    }

    ABSL_ASSIGN_OR_RETURN(Shape subshape, Shape::FromProto(*subshape_proto));

    // Same logic as tensorflow::profiler::ShapeUnpaddedSize.
    LayoutUtil::SetToDefaultLayout(&subshape);
    logical_buffer_unpadded_sizes[buffer_proto.id()] =
        ShapeUtil::ByteSizeOf(subshape, sizeof(void*));
  }
  return logical_buffer_unpadded_sizes;
}

int64_t ComputeTotalAllocationBytes(const BufferAssignmentProto& proto,
                                    int64_t memory_color) {
  int64_t total_allocation_bytes = 0;
  for (const auto& alloc : proto.buffer_allocations()) {
    if (alloc.color() == memory_color && !alloc.is_thread_local()) {
      total_allocation_bytes += alloc.size();
    }
  }
  return total_allocation_bytes;
}

int64_t ComputeIndefiniteAllocationsInBytes(const BufferAssignmentProto& proto,
                                            int64_t memory_color) {
  int64_t indefinite_allocations_bytes = 0;
  for (const auto& alloc : proto.buffer_allocations()) {
    if (alloc.color() != memory_color || alloc.is_thread_local()) {
      continue;
    }
    if (alloc.is_entry_computation_parameter() || alloc.is_constant() ||
        alloc.is_persistent() || alloc.maybe_live_out()) {
      indefinite_allocations_bytes += alloc.size();
    }
  }
  return indefinite_allocations_bytes;
}

absl::StatusOr<PeakMemorySizes> ComputePeakMemoryImpl(
    const BufferAssignmentProto& proto,
    const absl::flat_hash_map<int64_t, int64_t>&
        logical_buffer_unpadded_sizes) {
  BufferMap buffers(proto, logical_buffer_unpadded_sizes);

  PeakMemorySizes initial_sizes = AllocateStaticBuffers(buffers, proto);
  int64_t memory = initial_sizes.padded;
  int64_t unpadded_memory = initial_sizes.unpadded;
  int64_t peak_memory = memory;
  int64_t peak_unpadded_memory = unpadded_memory;

  for (const HeapSimulatorTrace& trace : proto.heap_simulator_traces()) {
    for (const HeapSimulatorTrace::Event& event : trace.events()) {
      auto buffer_it = buffers.id_to_buffer.find(event.buffer_id());
      if (buffer_it == buffers.id_to_buffer.end()) {
        return Internal(
            "HeapSimulatorTrace event references unknown buffer_id %d "
            "(instruction: %s)",
            event.buffer_id(), event.instruction_name());
      }
      Buffer* buffer = buffer_it->second;
      switch (event.kind()) {
        case HeapSimulatorTrace::Event::ALLOC:
          buffer->ref_count++;
          if (buffer->ref_count == 1) {
            memory += buffer->size;
            unpadded_memory += buffer->unpadded_size;
          }
          break;
        case HeapSimulatorTrace::Event::FREE: {
          Buffer* root = buffer;
          while (root->underlying) {
            root = root->underlying;
          }
          buffer->underlying = nullptr;  // we no longer share the buffer.
          if (--root->ref_count == 0) {
            memory -= root->size;
            unpadded_memory -= root->unpadded_size;
          }
          break;
        }
        case HeapSimulatorTrace::Event::SHARE_WITH: {
          auto root_it =
              buffers.id_to_buffer.find(event.share_with_canonical_id());
          if (root_it == buffers.id_to_buffer.end()) {
            return Internal(
                "HeapSimulatorTrace SHARE_WITH event references unknown "
                "share_with_canonical_id %d (instruction: %s)",
                event.share_with_canonical_id(), event.instruction_name());
          }
          Buffer* root = root_it->second;
          while (root->underlying) {
            root = root->underlying;
          }
          if (buffer == root) {
            return Internal(
                "HeapSimulatorTrace SHARE_WITH event creates self-sharing "
                "for buffer_id %d (instruction: %s)",
                event.buffer_id(), event.instruction_name());
          }
          buffer->underlying = root;
          if (++root->ref_count == 1) {
            memory += root->size;
            unpadded_memory += root->unpadded_size;
          }
          break;
        }
        default:
          break;
      }
      peak_memory = std::max(peak_memory, memory);
      peak_unpadded_memory = std::max(peak_unpadded_memory, unpadded_memory);
    }
  }
  return PeakMemorySizes{peak_memory, peak_unpadded_memory};
}

absl::StatusOr<PeakMemorySizes> ComputePeakMemorySizes(
    const BufferAssignmentProto& proto, const HloModuleProto& hlo) {
  ABSL_ASSIGN_OR_RETURN(auto logical_buffer_unpadded_sizes,
                   ComputeLogicalBufferUnpaddedSizes(hlo, proto));
  return ComputePeakMemoryImpl(proto, logical_buffer_unpadded_sizes);
}

absl::StatusOr<int64_t> ComputePeakMemory(const BufferAssignmentProto& proto) {
  absl::flat_hash_map<int64_t, int64_t> dummy_unpadded_sizes;
  // Set these to zero. We don't have an HLO to derive them, and we don't need
  // them for the (padded) peak memory.
  for (const LogicalBufferProto& b : proto.logical_buffers()) {
    dummy_unpadded_sizes[b.id()] = 0;
  }
  auto result = ComputePeakMemoryImpl(proto, dummy_unpadded_sizes);
  if (result.ok()) {
    return result->padded;
  }
  return result.status();
}

}  // namespace xla
