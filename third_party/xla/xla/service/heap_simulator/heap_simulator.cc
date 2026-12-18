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

#include "xla/service/heap_simulator/heap_simulator.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "tsl/platform/platform.h"  // For PLATFORM_GOOGLE.

#if defined(PLATFORM_GOOGLE)
#include "third_party/ortools/ortools/algorithms/multikey_radix_sort.h"
#endif  // PLATFORM_GOOGLE
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/utils/hlo_live_range.h"
#include "xla/map_util.h"
#include "xla/service/buffer_value.h"
#include "xla/service/heap_simulator/allocation_block.h"
#include "xla/service/heap_simulator/free_chunks_manager.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_value.h"
#include "xla/service/logical_buffer.h"
#include "xla/service/time_utils.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"

namespace xla {
namespace {

constexpr int64_t kMaxMemoryMapDimensionSize = 100;

struct AsciiMemoryMapParameters {
  int64_t memory_block_size = 1;
  int64_t end_of_last_occupied_chunk = -1;
};

// Given a set of BufferIntervalTreeNodes, returns the best memory block size(to
// visually represent all chunks in a compact fashion) and the maximum chunk end
// of all occupied chunks. The best memory block size is the greatest common
// divisor of all chunk offsets and chunk ends. These are parameters required to
// construct a compact memory map.
AsciiMemoryMapParameters GetAsciiMemoryMapParameters(
    std::vector<const BufferIntervalTreeNode*>& nodes) {
  CHECK(!nodes.empty());
  int64_t min_chunk_offset = std::numeric_limits<int64_t>::max();
  int64_t end_of_last_occupied_chunk = -1;
  int64_t memory_block_size = nodes.front()->chunk.offset;
  for (const BufferIntervalTreeNode* node : nodes) {
    min_chunk_offset = std::min(min_chunk_offset, node->chunk.offset);
    end_of_last_occupied_chunk =
        std::max(end_of_last_occupied_chunk, node->chunk.chunk_end());
    memory_block_size = std::gcd(memory_block_size, node->chunk.offset);
    memory_block_size = std::gcd(memory_block_size, node->chunk.chunk_end());
  }
  VLOG(3) << " min_chunk_offset: " << min_chunk_offset
          << " end_of_last_occupied_chunk: " << end_of_last_occupied_chunk
          << " memory_block_size: " << memory_block_size;
  return {memory_block_size, end_of_last_occupied_chunk};
}

// Returns a memory map for the given time interval [start, end].
// The memory map is a 2D array of size [n, m], where n is the number of memory
// blocks and m is the number of time steps. Each row represents a memory block
// and each column represents a time step. The value at (i, j) indicates whether
// there is a buffer occupying the entire memory block at time j.
std::vector<std::vector<bool>> GetMemoryMap(
    int64_t start, int64_t end, int64_t memory_block_size,
    int64_t num_memory_blocks,
    std::vector<const BufferIntervalTreeNode*>& nodes) {
  int64_t total_time = end - start + 1;
  std::vector<std::vector<bool>> memory_map(
      num_memory_blocks, std::vector<bool>(total_time, false));
  for (const BufferIntervalTreeNode* node : nodes) {
    for (int64_t i = node->chunk.offset / memory_block_size;
         i < node->chunk.chunk_end() / memory_block_size; ++i) {
      for (int64_t j = std::max(node->start - start, int64_t{0});
           j <= std::min(node->end - start, end - start); ++j) {
        memory_map[i][j] = true;
      }
    }
  }
  return memory_map;
}

// Given a list of BufferIntervalTreeNodes, returns a string representation of
// the nodes.
std::string BufferIntervalTreeNodesToString(
    absl::Span<const BufferIntervalTreeNode* const> nodes) {
  std::string output;
  for (const BufferIntervalTreeNode* node : nodes) {
    absl::StrAppend(&output, node->ToString(), "\n");
  }
  return output;
}

// Returns a string representation of the memory map of occupied memory blocks
// for the given time interval [start, end].
std::string MemoryMapToString(int64_t start, int64_t end,
                              int64_t memory_block_size, int64_t group_size,
                              std::vector<std::vector<bool>>& memory_map) {
  int64_t num_memory_blocks = memory_map.size();
  int64_t total_time = memory_map.front().size();
  std::string output = "\n";
  absl::StrAppend(&output, "Memory map for time: [", start, ",", end,
                  "], memory_block_size: ", memory_block_size,
                  ", group_size: ", group_size, "\n\n");
  for (int64_t i = num_memory_blocks - 1; i >= 0; --i) {
    for (int64_t j = 0; j < total_time; ++j) {
      if (group_size && j % group_size == 0) {
        absl::StrAppend(&output, " ");
      }
      absl::StrAppend(&output, memory_map[i][j] ? "#" : ".");
    }
    absl::StrAppend(&output, " ", std::to_string((i + 1) * memory_block_size),
                    "\n");
  }
  for (int64_t j = start; j <= end; ++j) {
    if (group_size && j % group_size == 0) {
      absl::StrAppend(&output, " ");
    }
    absl::StrAppend(&output, std::to_string(j % 10));
  }
  absl::StrAppend(&output, "\n\n");
  return output;
}

}  // namespace

using absl::flat_hash_map;
using absl::flat_hash_set;

bool IsOdd(int x) { return (x % 2) == 1; }

bool IsEven(int x) { return (x % 2) == 0; }

HeapSimulator::Chunk HeapSimulator::Chunk::FromOffsetEnd(int64_t offset,
                                                         int64_t end) {
  return FromOffsetSize(offset, end - offset);
}

HeapSimulator::Chunk HeapSimulator::Chunk::FromOffsetSize(int64_t offset,
                                                          int64_t size) {
  return Chunk(offset, size);
}

std::string HeapSimulator::Chunk::ToString() const {
  return absl::StrCat("[", offset, ",", chunk_end(), ")");
}

std::string BufferIntervalTreeNode::ToString() const {
  return absl::StrCat("start: ", start, " end: ", end,
                      " chunk: ", chunk.ToString());
}

bool HeapSimulator::Chunk::OverlapsWith(Chunk other_chunk) const {
  CHECK_NE(size, 0);
  CHECK_NE(other_chunk.size, 0);
  return offset < other_chunk.chunk_end() && other_chunk.offset < chunk_end();
}

std::ostream& operator<<(std::ostream& stream,
                         const HeapSimulator::Chunk& chunk) {
  stream << chunk.ToString();
  return stream;
}

/*static*/
absl::StatusOr<int64_t> HeapSimulator::MinimumMemoryForModule(
    const HloSchedule& schedule, const HloAliasAnalysis& alias_analysis,
    const AliasInfo* alias_info,
    const LogicalBuffer::SizeFunction* absl_nonnull size_function) {
  if (schedule.empty()) {
    return 0;
  }
  const HloModule* module = schedule.module();

  // The absolute minimum memory required for a given sequence of instructions
  // is determined by the sequence of Alloc and Free calls on a simulated heap,
  // ignoring fragmentation. We run the heap simulation on the whole module,
  // rather than summing each computation, since it gives us a better lower
  // bound, by minimizing the liveness of sub-computations.
  ABSL_ASSIGN_OR_RETURN(
      HeapSimulator::Result<HloValue> result,
      HeapSimulator::Run(std::make_unique<NoFragmentationStatsHeap<HloValue>>(),
                         *module, schedule, alias_analysis, alias_info,
                         size_function));
  return result.heap_size;
}

/*static*/
absl::StatusOr<int64_t> HeapSimulator::MinimumMemoryForComputation(
    const HloComputation& computation, const HloInstructionSequence& sequence,
    const HloAliasAnalysis& alias_analysis, const AliasInfo* alias_info,
    const LogicalBuffer::SizeFunction* absl_nonnull size_function) {
  ABSL_ASSIGN_OR_RETURN(
      HeapSimulator::Result<HloValue> result,
      HeapSimulator::Run(std::make_unique<NoFragmentationStatsHeap<HloValue>>(),
                         computation, sequence, alias_analysis, alias_info,
                         size_function, HeapSimulator::Options()));
  return result.heap_size;
}

/*static*/
absl::StatusOr<HeapSimulator::Result<HloValue>> HeapSimulator::Run(
    std::unique_ptr<HeapAlgorithm<HloValue>> algorithm, const HloModule& module,
    const HloSchedule& schedule, const HloAliasAnalysis& alias_analysis,
    const AliasInfo* alias_info,
    const BufferValue::SizeFunction* absl_nonnull size_fn,
    const Options& options) {
  HeapSimulator heap(std::move(algorithm), size_fn, options, &schedule);
  const HloComputation* entry_computation = module.entry_computation();
  const HloInstructionSequence& instruction_sequence =
      schedule.sequence(entry_computation);
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloLiveRange> hlo_live_range,
      HloLiveRange::Run(schedule, alias_analysis, entry_computation));
  ABSL_RETURN_IF_ERROR(heap.RunComputation(*entry_computation, instruction_sequence,
                                      alias_analysis, alias_info,
                                      hlo_live_range.get()));
  return heap.Finish();
}

/*static*/
absl::StatusOr<HeapSimulator::Result<HloValue>> HeapSimulator::Run(
    std::unique_ptr<HeapAlgorithm<HloValue>> algorithm,
    const HloComputation& computation,
    const HloInstructionSequence& instruction_sequence,
    const HloAliasAnalysis& alias_analysis, const AliasInfo* alias_info,
    const BufferValue::SizeFunction* absl_nonnull size_fn,
    const Options& options) {
  HeapSimulator heap(std::move(algorithm), size_fn, options,
                     /*schedule=*/nullptr);
  HloSchedule schedule(computation.parent());
  schedule.set_sequence(&computation, instruction_sequence);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloLiveRange> hlo_live_range,
                   HloLiveRange::Run(schedule, alias_analysis, &computation,
                                     /*module_scoped_analysis=*/false));
  ABSL_RETURN_IF_ERROR(heap.RunComputation(computation, instruction_sequence,
                                      alias_analysis, alias_info,
                                      hlo_live_range.get()));
  return heap.Finish();
}

/*static*/
absl::StatusOr<HeapSimulator::Result<HloValue>> HeapSimulator::Run(
    std::unique_ptr<HeapAlgorithm<HloValue>> algorithm,
    const HloComputation& computation,
    const HloInstructionSequence& instruction_sequence,
    const HloAliasAnalysis& alias_analysis, const AliasInfo* alias_info,
    const BufferValue::SizeFunction* absl_nonnull size_fn,
    const HloSchedule* schedule, const Options& options) {
  HeapSimulator heap(std::move(algorithm), size_fn, options,
                     /*schedule=*/schedule);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloLiveRange> hlo_live_range,
                   HloLiveRange::Run(*schedule, alias_analysis, &computation));
  ABSL_RETURN_IF_ERROR(heap.RunComputation(computation, instruction_sequence,
                                      alias_analysis, alias_info,
                                      hlo_live_range.get()));
  return heap.Finish();
}

// Runs a heap simulation for the given 'computation', assuming the given
// 'instruction_sequence'.
absl::Status HeapSimulator::RunComputation(
    const HloComputation& computation,
    const HloInstructionSequence& instruction_sequence,
    const HloAliasAnalysis& alias_analysis, const AliasInfo* alias_info,
    HloLiveRange* hlo_live_range) {
  XLA_VLOG_LINES(1, computation.parent()->ToString());
  XLA_VLOG_LINES(2, computation.ToString());

  VLOG(1) << hlo_live_range->ToString();

  HloDataflowAnalysis& dataflow_analysis = alias_analysis.dataflow_analysis();

  // Record the buffer define/free event for each time step. We free all
  // remaining buffers (entry parameter, etc) after the program has finished
  // running, so we set the size of to program_end_time + 1.
  std::vector<std::vector<const HloValue*>> buffers_defined(
      hlo_live_range->schedule_end_time() + 1);
  std::vector<std::vector<const HloValue*>> buffers_freed(
      hlo_live_range->schedule_end_time() + 1);

  // values_to_assign tracks the HloValues that we need to assign a buffer to.
  // Note that we only need to assign a buffer to a value when both of the
  // following conditions are met:
  //
  // - The user specifically asks us to assign a buffer to a set of HloValues,
  // and the value is in the set. If the user don't provide such a set, by
  // default we assign buffer to all HloValues.
  //
  // - If the instruction is in a nested call of the current computation, only
  // assign a buffer if we are doing global heap simulation.
  std::vector<const HloValue*> values_to_assign;
  values_to_assign.reserve(dataflow_analysis.values().size());

  auto& buffer_live_ranges = hlo_live_range->buffer_live_ranges();

  // A value used as the base of a "view" (a value colored options_.view_color,
  // an address into the base's buffer with no storage of its own) is read
  // through the view by the view's consumers at later schedule times. Extend
  // the base's live range to the view's last transitive reader before the
  // define/free events are laid out, so the buffer cannot be recycled while a
  // reader still loads from it.
  if (options_.view_color.has_value()) {
    ExtendViewBaseLiveRanges(hlo_live_range, dataflow_analysis,
                             *options_.view_color);
  }

  for (const HloValue* value : dataflow_analysis.values()) {
    // Ignore buffers that are not tracked.
    if (!buffer_live_ranges.contains(value)) {
      continue;
    }
    if (!IsHeapPressureImpacting(value)) {
      continue;
    }

    values_to_assign.push_back(value);
  }

  absl::c_sort(values_to_assign,
               [&](const HloValue* value1, const HloValue* value2) {
                 const auto& live_range1 = buffer_live_ranges.at(value1);
                 const auto& live_range2 = buffer_live_ranges.at(value2);
                 return std::forward_as_tuple(live_range1.start,
                                              live_range1.end, value1->id()) <
                        std::forward_as_tuple(live_range2.start,
                                              live_range2.end, value2->id());
               });

  // For each value that we need to assign a buffer to, add the define and free
  // events.
  for (const HloValue* value : values_to_assign) {
    auto live_range = buffer_live_ranges.at(value);
    buffers_defined[live_range.start].push_back(value);
    buffers_freed[live_range.end].push_back(value);
  }

  // All HloValues in a hlo buffer should be allocated to the same address. This
  // map tracks the first value that got allocated in a buffer.
  absl::flat_hash_map<const HloBuffer*, const HloValue*> first_allocated_value;

  VLOG(1) << "Program time" << hlo_live_range->schedule_end_time();

  // Populate buffer sizes with the maximum size of the constituent HloValues.
  for (const HloBuffer& buffer : alias_analysis.buffers()) {
    int64_t size = buffer.ComputeSize(*size_fn_);
    const HloValue* first_value = nullptr;
    for (const HloValue* value : buffer.values()) {
      buffer_groups_.emplace(value, size);
      if (first_value == nullptr) {
        first_value = value;
      } else {
        buffer_groups_.at(first_value).Merge(&buffer_groups_.at(value));
      }
    }
  }

  // Go through each step in the program and replay each buffer define and free
  // events.
  for (int64_t i = 0; i < hlo_live_range->schedule_end_time() + 1; ++i) {
    VLOG(1) << "Time step: " << i;

    for (const HloValue* value : buffers_defined[i]) {
      bool shared = false;
      VLOG(1) << "Start buffer: " << value->ToShortString();
      const HloBuffer* hlo_buffer =
          &alias_analysis.GetBufferContainingValue(*value);
      if (first_allocated_value.contains(hlo_buffer)) {
        // We've already assigned an address for another value in this HloBuffer
        // (HloBuffer holds several aliased HloValues). All values in a buffer
        // should be assigned the same address. Find the one that's already
        // allocated and reuse its address.
        ShareBuffer(value, first_allocated_value[hlo_buffer],
                    value->instruction());
        VLOG(1) << "  ShareWith"
                << first_allocated_value[hlo_buffer]->ToShortString();
        continue;
      }
      if (options_.may_reuse_operand_buffers &&
          hlo_buffer->values().size() == 1 &&
          value->instruction()->opcode() != HloOpcode::kCopy) {
        // We don't support sharing an aliased buffer
        // (hlo_buffer->values().size() > 1) with its operand.
        for (const HloInstruction* operand : value->instruction()->operands()) {
          const HloValueSet& operand_value_set =
              dataflow_analysis.GetValueSet(operand);
          for (const HloValue* operand_value : operand_value_set.values()) {
            const HloBuffer* operand_buffer =
                &alias_analysis.GetBufferContainingValue(*operand_value);
            if (operand_buffer->values().size() > 1) {
              continue;
            }
            auto it = buffer_live_ranges.find(operand_value);
            if (it == buffer_live_ranges.end()) {
              continue;
            }

            auto& operand_live_range = it->second;

            auto& user_live_range = buffer_live_ranges[value];

            // Can only share buffers that are about to be freed.
            if (operand_live_range.end != i) {
              continue;
            }

            if (!IsHeapPressureImpacting(operand_value)) {
              continue;
            }

            if (!absl::c_linear_search(buffers_freed[i], operand_value)) {
              // If the operand buffer is not being freed (either because it has
              // existing users, or it has been reused by other buffers), don't
              // consider the operand as a candidate of buffer sharing.
              continue;
            }

            // Only share with values that the user consumes through their
            // defining instruction. The user may also read the value through
            // other positions (e.g. a bitcast of it) or through several
            // operands. All of them are backed by the same buffer, so every use
            // of the value by the user has to allow sharing.
            if (value->instruction()->IsUserOf(operand_value->instruction()) &&
                dataflow_analysis.CanShareOperandValueBufferWithUser(
                    *operand_value, value->instruction(), value->index(),
                    alias_info)) {
              // Remove the operand buffer right before sharing (allocating) a
              // new one.
              Free(operand_value, operand_value->instruction());
              std::erase(buffers_freed[i], operand_value);
              ShareBuffer(value, operand_value, value->instruction());
              // The live range of the operand buffer is now extended to the end
              // of the current instruction.
              operand_live_range.end = user_live_range.end;
              VLOG(1) << "Sharing " << value->ToShortString() << " with "
                      << operand_value->ToShortString()
                      << ", size:" << (*size_fn_)(*value);
              shared = true;
              break;
            }
          }
          if (shared) {
            break;
          }
        }
      }
      if (!shared) {
        Alloc(value, value->instruction());
        first_allocated_value[hlo_buffer] = value;
      }
    }

    if (!buffers_freed[i].empty()) {
      VLOG(1) << "Free Buffer: ";
    }
    for (const HloValue* value : buffers_freed[i]) {
      VLOG(1) << "  " << value->ToShortString();

      Free(value, value->instruction());
    }
  }
  return absl::OkStatus();
}

HeapSimulator::HeapSimulator(
    std::unique_ptr<HeapAlgorithm<HloValue>> algorithm,
    const BufferValue::SizeFunction* absl_nonnull size_fn,
    const Options& options, const HloSchedule* schedule)
    : no_fragmentation_stats_(
          std::make_unique<NoFragmentationStatsHeap<HloValue>>()),
      algorithm_(std::move(algorithm)),
      size_fn_(size_fn),
      options_(options),
      schedule_(schedule) {
  debug_trace_.set_whole_module_simulation(schedule_ != nullptr);
}

HeapSimulator::~HeapSimulator() = default;

bool HeapSimulator::IsHeapPressureImpacting(const HloValue* buffer) const {
  return HloBuffer::IsHeapPressureImpacting(*buffer, options_.alloc_constants,
                                            options_.buffers_to_assign);
}

// Alloc always calls the underlying heap algorithm.
void HeapSimulator::Alloc(const HloValue* buffer,
                          const HloInstruction* instruction) {
  CHECK(!allocated_buffers_.contains(buffer))
      << "Alloc called on allocated buffer: " << *buffer;
  CHECK(!freed_buffers_.contains(buffer))
      << "Alloc called on freed buffer: " << *buffer;

  allocated_buffers_.insert(buffer);
  const int64_t size = GetBufferSize(buffer);
  algorithm_->Alloc(buffer, size);
  no_fragmentation_stats_->Alloc(buffer, size);
  FillDebugTrace(HeapSimulatorTrace::Event::ALLOC, buffer, instruction,
                 nullptr);
}

// Free calls the underlying algorithm for non-shared buffers, and for shared
// buffers whose group liveness has expired.  Shared group liveness is tracked
// by maintaining a refcount; the Free call on the last buffer in the group
// causes Free to be called on the underlying algorithm.
void HeapSimulator::Free(const HloValue* buffer,
                         const HloInstruction* instruction) {
  const int64_t size = GetBufferSize(buffer);
  algorithm_->Free(buffer, size);
  no_fragmentation_stats_->Free(buffer, size);
  FillDebugTrace(HeapSimulatorTrace::Event::FREE, buffer, instruction, nullptr);
}

// ShareBuffer associates buffers with their SharedGroup in shared_buffers_.
// The 'buffer' must be a non-allocated, non-freed buffer, just like in calls
// to Alloc.  The 'shared' buffer must be a previously allocated or shared
// buffer. Both 'buffer' and 'shared' will be associated with the same
// SharedGroup.
void HeapSimulator::ShareBuffer(const HloValue* buffer, const HloValue* shared,
                                const HloInstruction* instruction) {
  // Update the size of the shared group.
  int64_t new_size = std::max(GetBufferSize(buffer), GetBufferSize(shared));
  buffer_groups_.at(buffer).Get() = new_size;
  buffer_groups_.at(buffer).Merge(&buffer_groups_.at(shared));

  algorithm_->ShareWith(buffer, shared, GetBufferSize(shared));
  no_fragmentation_stats_->ShareWith(buffer, shared, GetBufferSize(shared));
  FillDebugTrace(HeapSimulatorTrace::Event::SHARE_WITH, buffer, instruction,
                 shared);
}

int64_t HeapSimulator::GetBufferSize(const HloValue* buffer) const {
  auto it = buffer_groups_.find(buffer);
  CHECK(it != buffer_groups_.end());
  return it->second.Get();
}

absl::StatusOr<HeapSimulator::Result<HloValue>> HeapSimulator::Finish() {
  ABSL_ASSIGN_OR_RETURN(Result<HloValue> result, algorithm_->Finish());

  // Post-process the result to add chunks for shared buffers.  An empty chunk
  // map means that either no buffers were allocated, or the heap was only
  // collecting statistics, e.g. NoFragmentationStatsHeap.
  size_t total_chunk_count = absl::c_accumulate(
      result.heap_results, static_cast<size_t>(0),
      [&](size_t lhs, const HeapResult<HloValue>& rhs) -> size_t {
        return lhs + rhs.chunk_map.size();
      });
  if (total_chunk_count != 0) {
    // If we were told to assign specific buffers, make sure we've assigned
    // exactly that many buffers.
    if (options_.buffers_to_assign != nullptr) {
      CHECK_EQ(options_.buffers_to_assign->size(), total_chunk_count);
    }
  }

  // Fragmentation is the difference between the actual and ideal sizes.
  ABSL_ASSIGN_OR_RETURN(const Result<HloValue> no_frag_result,
                   no_fragmentation_stats_->Finish());
  result.fragmentation_size = result.heap_size - no_frag_result.heap_size;

  // Copy the debug trace we collected to the final result.
  result.debug_trace.Swap(&debug_trace_);

  return result;
}

void HeapSimulator::FillDebugTrace(HeapSimulatorTrace::Event::Kind kind,
                                   const HloValue* buffer,
                                   const HloInstruction* instruction,
                                   const HloValue* share_with_canonical) {
  HeapSimulatorTrace::Event* event = debug_trace_.add_events();
  event->set_kind(kind);
  event->set_buffer_id(buffer->id());
  *event->mutable_computation_name() =
      std::string(instruction->parent()->name());
  *event->mutable_instruction_name() = std::string(instruction->name());
  if (kind == HeapSimulatorTrace::Event::SHARE_WITH) {
    CHECK(share_with_canonical != nullptr);
    event->set_share_with_canonical_id(share_with_canonical->id());
  } else {
    CHECK(share_with_canonical == nullptr);
  }
}

template <typename BufferType>
void NoFragmentationStatsHeap<BufferType>::Alloc(const BufferType* buffer,
                                                 int64_t size) {
  current_heap_size_ += size;
  if (current_heap_size_ > max_heap_size_) {
    max_heap_size_ = current_heap_size_;
  }
}

template <typename BufferType>
void NoFragmentationStatsHeap<BufferType>::AccountForSubcomputationMemory(
    const HloInstruction* instruction, int64_t alloc_size_by_instruction) {
  // We only count the memory usage of the largest subcomputation, instead of
  // adding them all, because subcomputations won't execute in parallel.
  int64_t max_subcomputation_bytes = 0;
  if (max_subcomputation_bytes > 0 &&
      (instruction->opcode() == HloOpcode::kWhile ||
       instruction->opcode() == HloOpcode::kCall ||
       instruction->opcode() == HloOpcode::kConditional)) {
    // The output buffer of while/call/conditional is always aliased with the
    // output buffer of the root instruction in the body. Don't double count.
    max_subcomputation_bytes -= alloc_size_by_instruction;
  }
  max_heap_size_ =
      std::max(max_heap_size_, current_heap_size_ + max_subcomputation_bytes);
}

template <typename BufferType>
void NoFragmentationStatsHeap<BufferType>::Free(const BufferType* buffer,
                                                int64_t size) {
  current_heap_size_ -= size;
}

template <typename BufferType>
absl::StatusOr<HeapSimulator::Result<BufferType>>
NoFragmentationStatsHeap<BufferType>::Finish() {
  // The result.chunk_map is empty, since we only collect stats, and don't
  // actually compute chunk assignments.
  Result result;
  result.heap_size = max_heap_size_;
  return result;
}

template <typename BufferType>
GlobalDecreasingSizeBestFitHeap<BufferType>::GlobalDecreasingSizeBestFitHeap(
    int64_t alignment, PackingStrategy packing_strategy,
    BufferIntervalCompare buffer_interval_compare,
    SliceTimePermutationIterator::Ty slice_time_permutation_iterator_type)
    : alignment_(alignment),
      slice_time_permutation_iteration_type_(
          slice_time_permutation_iterator_type) {
  CHECK_GT(alignment, 0) << "Alignment (" << alignment << ") must be positive.";
  if (packing_strategy == kTemporal) {
    buffer_interval_compare_ = GetTemporalBufferIntervalCompare();
    CHECK(buffer_interval_compare == nullptr);
  } else if (packing_strategy == kSpatial) {
    buffer_interval_compare_ = GetSpatialBufferIntervalCompare();
    CHECK(buffer_interval_compare == nullptr);
  } else if (packing_strategy == kFastMerge) {
    buffer_interval_compare_ = GetColocationStartTimeBufferIntervalCompare();
    CHECK(buffer_interval_compare == nullptr);
  } else if (packing_strategy == kFastSplit) {
    buffer_interval_compare_ = GetSpatialBufferIntervalCompare();
    CHECK(buffer_interval_compare == nullptr);
  } else if (packing_strategy == kPhaseWindow) {
    buffer_interval_compare_ = GetColocationStartTimeBufferIntervalCompare();
    CHECK(buffer_interval_compare == nullptr);
  } else if (packing_strategy == kPhaseWindowEnd) {
    buffer_interval_compare_ = GetColocationEndTimeBufferIntervalCompare();
    CHECK(buffer_interval_compare == nullptr);
  } else {
    CHECK(packing_strategy == kCustom);
    CHECK(buffer_interval_compare != nullptr);
    buffer_interval_compare_ = buffer_interval_compare;
  }
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<BufferType>::BufferIntervalCompare
GlobalDecreasingSizeBestFitHeap<BufferType>::GetTemporalBufferIntervalCompare()
    const {
  return LessThanByKey([](const BufferInterval& x) {
    // Sort by hlo buffer live range duration (descending), size (descending),
    // buffer (ascending).
    return std::make_tuple(
        x.min_colocation_start_time - x.max_colocation_end_time, -x.size,
        std::cref(*x.buffer));
  });
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<BufferType>::BufferIntervalCompare
GlobalDecreasingSizeBestFitHeap<
    BufferType>::GetColocationStartTimeBufferIntervalCompare() const {
  return LessThanByKey([](const BufferInterval& x) {
    // Sort by start time (ascending), size (descending), buffer (ascending).
    return std::make_tuple(x.min_colocation_start_time, -x.size,
                           std::cref(*x.buffer));
  });
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<BufferType>::BufferIntervalCompare
GlobalDecreasingSizeBestFitHeap<
    BufferType>::GetColocationEndTimeBufferIntervalCompare() const {
  return LessThanByKey([](const BufferInterval& x) {
    // Sort by end time (ascending), size (descending), buffer (ascending) so
    // buffers that expire together are packed onto the same page.
    return std::make_tuple(x.max_colocation_end_time, -x.size,
                           std::cref(*x.buffer));
  });
}

template <typename BufferType>
SliceTimePermutationIterator::Ty GlobalDecreasingSizeBestFitHeap<
    BufferType>::slice_time_permutation_iterator_type() const {
  return slice_time_permutation_iteration_type_;
}

template <typename BufferType>
/*static*/ typename GlobalDecreasingSizeBestFitHeap<
    BufferType>::BufferIntervalCompare
GlobalDecreasingSizeBestFitHeap<BufferType>::GetSpatialBufferIntervalCompare() {
  return LessThanByKey([](const BufferInterval& x) {
    // Sort by size (descending), duration (descending), buffer (ascending).
    return std::make_tuple(-x.size, x.start - x.end, std::cref(*x.buffer));
  });
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::Alloc(
    const BufferType* buffer, int64_t size) {
  // Degenerate case: 0-sized buffers are always allocated at offset 0.
  if (size == 0) {
    result_.chunk_map.emplace(buffer, Chunk::FromOffsetSize(0, 0));
    return;
  }

  auto emplace_result = buffer_intervals_.emplace(
      buffer, BufferInterval{buffer, size, current_time_, -1, {}, true});
  CHECK(emplace_result.second);
  ++current_time_;
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::ShareWith(
    const BufferType* buffer, const BufferType* share_with, int64_t size) {
  // Degenerate case: 0-sized buffers are always allocated at offset 0.
  if (size == 0) {
    result_.chunk_map.emplace(buffer, Chunk::FromOffsetSize(0, 0));
    return;
  }
  CHECK(buffer_intervals_.contains(share_with));
  buffer_intervals_[share_with].colocations.push_back(buffer);
  auto emplace_result = buffer_intervals_.emplace(
      buffer, BufferInterval{buffer, size, current_time_, -1, {}, false});
  CHECK(emplace_result.second);
  ++current_time_;
}

template <typename BufferType>
absl::flat_hash_set<const BufferType*>
GlobalDecreasingSizeBestFitHeap<BufferType>::GetTransitiveColocations(
    const BufferInterval& interval) const {
  absl::flat_hash_set<const BufferType*> result;
  std::vector<const BufferInterval*> worklist = {&interval};
  while (!worklist.empty()) {
    const BufferInterval* item = worklist.back();
    worklist.pop_back();
    for (const BufferType* buffer_colocated : item->colocations) {
      if (result.insert(buffer_colocated).second) {
        worklist.push_back(&buffer_intervals_.at(buffer_colocated));
      }
    }
  }

  return result;
}

template <typename BufferType>
int64_t GlobalDecreasingSizeBestFitHeap<BufferType>::ComputeAlignedChunkEnd(
    int64_t chunk_end) const {
  int64_t chunk_end_aligned = chunk_end;
  if (alignment_ != 1) {
    if (absl::has_single_bit(static_cast<uint64_t>(alignment_))) {
      // Alignment is 2^n, add 2^n-1 and then zero the last n bits.
      chunk_end_aligned =
          (chunk_end_aligned + alignment_ - 1) & ~(alignment_ - 1);
    } else {
      chunk_end_aligned = RoundUpTo(chunk_end, alignment_);
    }
  }
  return chunk_end_aligned;
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::Free(const BufferType* buffer,
                                                       int64_t size) {
  // Degenerate case: 0-sized buffers are always allocated at offset 0.
  if (size == 0) {
    return;
  }
  BufferInterval& buffer_interval = FindOrDie(buffer_intervals_, buffer);
  CHECK_EQ(buffer_interval.buffer, buffer);
  CHECK_EQ(buffer_interval.size, size);
  CHECK_EQ(buffer_interval.end, -1);
  if (buffer_interval.end != -1) {
    return;
  }
  buffer_interval.end = current_time_;
  ++current_time_;
}

using Chunk = HeapSimulator::Chunk;

namespace {

// Total order on nodes: (start, end, chunk.offset) lexicographically. Used as
// the treap's BST key. `start` is the primary key, so all overlap query pruning
// (which only reasons about `start` and `subtree_end`) is unaffected.
bool BufferIntervalTreeNodeKeyLess(int64_t a_start, int64_t a_end,
                                   int64_t a_offset, int64_t b_start,
                                   int64_t b_end, int64_t b_offset) {
  return std::forward_as_tuple(a_start, a_end, a_offset) <
         std::forward_as_tuple(b_start, b_end, b_offset);
}

// Deterministic treap priority from the node key, so the tree shape (and thus
// compilation) is reproducible. Tree shape does not affect query results.
//
// The constants are the standard splitmix64 and xxHash64 mixing multipliers.
// Their specific values do not matter beyond being odd and giving decent
// avalanche; all that is required is that they never change, so a given key
// always hashes to the same priority.
uint64_t BufferIntervalTreeNodePriority(int64_t start, int64_t end,
                                        int64_t offset) {
  uint64_t p = static_cast<uint64_t>(start) * 0x9E3779B97F4A7C15ull;
  p ^= (static_cast<uint64_t>(end) + 0x9E3779B9ull) * 0xC2B2AE3D27D4EB4Full;
  p ^= (static_cast<uint64_t>(offset) + 0x85EBCA6Bull) * 0x165667B19E3779F9ull;
  p ^= p >> 31;
  p *= 0xD6E8FEB86659FD93ull;
  p ^= p >> 32;
  return p;
}

}  // namespace

void BufferIntervalTree::RecomputeSubtreeEnd(BufferIntervalTreeNode* node) {
  node->subtree_end = node->end;
  if (node->left != nullptr) {
    node->subtree_end = std::max(node->subtree_end, node->left->subtree_end);
  }
  if (node->right != nullptr) {
    node->subtree_end = std::max(node->subtree_end, node->right->subtree_end);
  }
}

// Left rotation: x's right child y moves up to x's position; x becomes y's left
// child. Preserves BST order; recomputes subtree_end for the rotated pair
// (x first, since it moves down and becomes y's child).
void BufferIntervalTree::RotateLeft(BufferIntervalTreeNode* x) {
  BufferIntervalTreeNode* y = x->right;
  x->right = y->left;
  if (y->left != nullptr) {
    y->left->parent = x;
  }
  y->parent = x->parent;
  if (x->parent == nullptr) {
    root_ = y;
  } else if (x == x->parent->left) {
    x->parent->left = y;
  } else {
    x->parent->right = y;
  }
  y->left = x;
  x->parent = y;
  RecomputeSubtreeEnd(x);
  RecomputeSubtreeEnd(y);
}

// Right rotation: mirror of RotateLeft.
void BufferIntervalTree::RotateRight(BufferIntervalTreeNode* x) {
  BufferIntervalTreeNode* y = x->left;
  x->left = y->right;
  if (y->right != nullptr) {
    y->right->parent = x;
  }
  y->parent = x->parent;
  if (x->parent == nullptr) {
    root_ = y;
  } else if (x == x->parent->left) {
    x->parent->left = y;
  } else {
    x->parent->right = y;
  }
  y->right = x;
  x->parent = y;
  RecomputeSubtreeEnd(x);
  RecomputeSubtreeEnd(y);
}

void BufferIntervalTree::Add(int64_t start, int64_t end, const Chunk& chunk) {
  if (!OccupiedRangeIndex::Supports(start, end, chunk)) {
    occupied_ranges_state_ = OccupiedRangeIndexState::kUnsupported;
    occupied_ranges_.Clear();
  } else if (occupied_ranges_state_ == OccupiedRangeIndexState::kBuilt) {
    occupied_ranges_.Add(start, end, chunk);
  }
  const uint64_t priority =
      BufferIntervalTreeNodePriority(start, end, chunk.offset);
  node_storage_.emplace_back(BufferIntervalTreeNode{
      start, end, end, chunk,
      /*left=*/nullptr, /*right=*/nullptr, /*parent=*/nullptr, priority});
  BufferIntervalTreeNode* node = &node_storage_.back();
  if (root_ == nullptr) {
    root_ = node;
    return;
  }

  // BST insert keyed by (start, end, offset).
  BufferIntervalTreeNode* parent = root_;
  while (true) {
    if (BufferIntervalTreeNodeKeyLess(start, end, chunk.offset, parent->start,
                                      parent->end, parent->chunk.offset)) {
      if (parent->left == nullptr) {
        parent->left = node;
        node->parent = parent;
        break;
      }
      parent = parent->left;
    } else {
      if (parent->right == nullptr) {
        parent->right = node;
        node->parent = parent;
        break;
      }
      parent = parent->right;
    }
  }

  // Propagate the new leaf's end up the ancestor chain (subtree_end is
  // non-decreasing as you walk up the tree, so stop once an ancestor already
  // covers `end`).
  for (BufferIntervalTreeNode* a = parent; a != nullptr; a = a->parent) {
    if (a->subtree_end >= end) {
      break;
    }
    a->subtree_end = end;
  }

  // Bubble up to restore the max heap on priority. Each rotation recomputes
  // subtree_end for the rotated pair; a rotation preserves the multiset of
  // nodes in that subtree, so ancestors above keep a correct subtree_end.
  while (node->parent != nullptr && node->parent->priority < node->priority) {
    if (node == node->parent->left) {
      RotateRight(node->parent);
    } else {
      RotateLeft(node->parent);
    }
  }
}

bool BufferIntervalTree::Remove(int64_t start, int64_t end,
                                const Chunk& chunk) {
  // Find the node by the total (start, end, offset) key.
  BufferIntervalTreeNode* to_delete = root_;
  while (to_delete != nullptr) {
    if (to_delete->start == start && to_delete->end == end &&
        to_delete->chunk.offset == chunk.offset) {
      break;
    }
    if (BufferIntervalTreeNodeKeyLess(start, end, chunk.offset,
                                      to_delete->start, to_delete->end,
                                      to_delete->chunk.offset)) {
      to_delete = to_delete->left;
    } else {
      to_delete = to_delete->right;
    }
  }
  if (to_delete == nullptr) {
    // Nothing to delete.
    return false;
  }
  // Merged ranges cannot give a chunk back; an index built later from the
  // remaining nodes is still exact, an existing one is not.
  if (occupied_ranges_state_ == OccupiedRangeIndexState::kBuilt) {
    occupied_ranges_state_ = OccupiedRangeIndexState::kUnsupported;
    occupied_ranges_.Clear();
  }

  // Treap delete: rotate `to_delete` down until it is a leaf, always bringing
  // up the higher-priority child so the remaining tree keeps the max heap
  // property (and stays balanced). Each rotation recomputes subtree_end for the
  // rotated pair.
  while (to_delete->left != nullptr || to_delete->right != nullptr) {
    if (to_delete->left == nullptr) {
      RotateLeft(to_delete);
    } else if (to_delete->right == nullptr) {
      RotateRight(to_delete);
    } else if (to_delete->left->priority > to_delete->right->priority) {
      RotateRight(to_delete);
    } else {
      RotateLeft(to_delete);
    }
  }

  // `to_delete` is now a leaf. Detach it and fix subtree_end up to the root.
  BufferIntervalTreeNode* parent = to_delete->parent;
  if (parent == nullptr) {
    root_ = nullptr;
  } else {
    if (parent->left == to_delete) {
      parent->left = nullptr;
    } else {
      parent->right = nullptr;
    }
    to_delete->parent = nullptr;
    for (BufferIntervalTreeNode* a = parent; a != nullptr; a = a->parent) {
      RecomputeSubtreeEnd(a);
    }
  }
  // Don't free the entry in node_storage_ until we free the entire tree.
  return true;
}

void BufferIntervalTree::ApplyToNodesOverlappingInTime(
    int64_t start, int64_t end,
    absl::FunctionRef<void(const BufferIntervalTreeNode*)> fn) const {
  if (root_ == nullptr) {
    return;
  }
  std::vector<const BufferIntervalTreeNode*> visiting_stack;
  visiting_stack.push_back(root_);
  while (!visiting_stack.empty()) {
    const BufferIntervalTreeNode* top = visiting_stack.back();
    visiting_stack.pop_back();
    if (start > top->subtree_end) {
      continue;
    }
    if (const BufferIntervalTreeNode* left = top->left; left != nullptr) {
      visiting_stack.push_back(left);
    }
    const int64_t top_start = top->start;
    if (top_start <= end && top->end >= start) {
      fn(top);
    }
    if (end < top_start) {
      continue;
    }
    if (const BufferIntervalTreeNode* right = top->right; right != nullptr) {
      visiting_stack.push_back(right);
    }
  }
}

void BufferIntervalTree::ApplyToSortedNodesOverlapping(
    int64_t start, int64_t end,
    absl::FunctionRef<bool(const BufferIntervalTreeNode*)> fn) const {
  if (root_ == nullptr) {
    return;
  }
  // We do an inorder traversal of the binary tree, keeping in the visiting
  // stack whether we have visited the left subtree of the current node.
  struct NodeInfo {
    const BufferIntervalTreeNode* node;
    bool have_visited_left_subtree;

    NodeInfo(const BufferIntervalTreeNode* node, bool have_visited_left_subtree)
        : node(node), have_visited_left_subtree(have_visited_left_subtree) {}
  };
  std::vector<NodeInfo> visiting_stack;
  visiting_stack.emplace_back(root_, false);
  int64_t prev_start = -1;
  while (!visiting_stack.empty()) {
    auto top = visiting_stack.back();
    // Skip the subtree if there is no overlap with the given interval.
    if (start > top.node->subtree_end) {
      visiting_stack.pop_back();
      continue;
    }
    // Ensure that we have first visited the left child.
    const BufferIntervalTreeNode* left = top.node->left;
    if (!top.have_visited_left_subtree && left != nullptr) {
      visiting_stack.back().have_visited_left_subtree = true;
      visiting_stack.emplace_back(left, false);
      continue;
    }
    // Visit current node.
    const int64_t top_start = top.node->start;
    if (top_start <= end && top.node->end >= start) {
      // Ensure that this is indeed an inorder traversal.
      CHECK_LE(prev_start, top_start);
      prev_start = top_start;
      // If the callback signals, then we terminate the traversal early.
      if (fn(top.node)) {
        break;
      }
    }
    visiting_stack.pop_back();
    // Skip the right subtree if there is no overlap.
    if (end < top_start) {
      continue;
    }
    // Finally, visit the right child.
    if (const BufferIntervalTreeNode* right = top.node->right;
        right != nullptr) {
      visiting_stack.emplace_back(right, false);
    }
  }
}

int BufferIntervalTree::NumChunksOverlappingInTime(int64_t start,
                                                   int64_t end) const {
  int result = 0;
  ApplyToNodesOverlappingInTime(
      start, end, [&result](const BufferIntervalTreeNode* node) { ++result; });
  return result;
}

std::vector<Chunk> BufferIntervalTree::ChunksOverlappingInTime(
    int64_t start, int64_t end) const {
  std::vector<Chunk> result;
  ApplyToNodesOverlappingInTime(start, end,
                                [&result](const BufferIntervalTreeNode* node) {
                                  result.push_back(node->chunk);
                                });
  return result;
}

std::vector<const BufferIntervalTreeNode*>
BufferIntervalTree::NodesOverlappingInTime(int64_t start, int64_t end) const {
  std::vector<const BufferIntervalTreeNode*> result;
  ApplyToNodesOverlappingInTime(start, end,
                                [&result](const BufferIntervalTreeNode* node) {
                                  result.push_back(node);
                                });
  return result;
}

std::string BufferIntervalTree::NodesOverlappingInTimeToAsciiArt(
    int64_t start, int64_t end, int64_t group_size) const {
  std::vector<const BufferIntervalTreeNode*> nodes =
      NodesOverlappingInTime(start, end);
  if (nodes.empty()) {
    return "No nodes overlapping in time. Memory is free!";
  }
  auto [memory_block_size, end_of_last_occupied_chunk] =
      GetAsciiMemoryMapParameters(nodes);
  CHECK_GE(end_of_last_occupied_chunk, 0);
  CHECK_NE(memory_block_size, 0);
  int64_t total_time = end - start + 1;
  int64_t num_memory_blocks = end_of_last_occupied_chunk / memory_block_size;
  if (total_time > kMaxMemoryMapDimensionSize ||
      num_memory_blocks > kMaxMemoryMapDimensionSize) {
    std::string output;
    absl::StrAppend(
        &output,
        "\nCannot print memory usage to ASCII art. Printing nodes instead!\n\n",
        BufferIntervalTreeNodesToString(nodes));
    return output;
  }
  std::vector<std::vector<bool>> memory_map =
      GetMemoryMap(start, end, memory_block_size, num_memory_blocks, nodes);
  return MemoryMapToString(start, end, memory_block_size, group_size,
                           memory_map);
}

std::vector<int64_t> BufferIntervalTree::MemoryUsedInInterval(
    int64_t start, int64_t end) const {
  int64_t total_time = end - start + 1;
  CHECK_GE(total_time, 0);
  std::vector<const BufferIntervalTreeNode*> nodes =
      NodesOverlappingInTime(start, end);
  std::vector<int64_t> memory_used_in_interval(total_time, 0);
  for (const BufferIntervalTreeNode* node : nodes) {
    int64_t node_start = std::max(node->start, start);
    int64_t node_end = std::min(node->end, end);
    for (int64_t time = node_start; time <= node_end; ++time) {
      memory_used_in_interval[time - start] += node->chunk.size;
    }
  }
  return memory_used_in_interval;
}

int64_t BufferIntervalTree::HeapSizeInInterval(const int64_t start,
                                               const int64_t end) const {
  CHECK_LE(start, end);
  std::vector<const BufferIntervalTreeNode*> nodes =
      NodesOverlappingInTime(start, end);
  int64_t max_memory_used = 0;
  for (const BufferIntervalTreeNode* node : nodes) {
    max_memory_used = std::max(max_memory_used, node->chunk.chunk_end());
  }
  return max_memory_used;
}

void BufferIntervalTree::Clear() {
  root_ = nullptr;
  node_storage_.clear();
  occupied_ranges_.Clear();
  occupied_ranges_state_ = OccupiedRangeIndexState::kNotBuilt;
}

void BufferIntervalTree::DisableOccupiedRangeIndexForTesting() {
  occupied_ranges_state_ = OccupiedRangeIndexState::kUnsupported;
  occupied_ranges_.Clear();
}

bool BufferIntervalTree::IsOccupiedRangeIndexActiveForTesting() const {
  return occupied_ranges_state_ == OccupiedRangeIndexState::kBuilt;
}

void BufferIntervalTree::AppendOccupiedRangesOverlappingInTime(
    int64_t start, int64_t end, std::vector<Chunk>* chunks) const {
  // An inverted query interval matches the nodes containing [end, start], a
  // set the index cannot express.
  if (start > end ||
      occupied_ranges_state_ == OccupiedRangeIndexState::kUnsupported) {
    ApplyToNodesOverlappingInTime(start, end,
                                  [chunks](const BufferIntervalTreeNode* node) {
                                    chunks->push_back(node->chunk);
                                  });
    return;
  }
  if (occupied_ranges_state_ == OccupiedRangeIndexState::kNotBuilt) {
    // Walk the treap rather than node_storage_, which keeps removed nodes.
    // Every node passed Supports, or the state would be kUnsupported.
    std::vector<const BufferIntervalTreeNode*> pending;
    if (root_ != nullptr) {
      pending.push_back(root_);
    }
    while (!pending.empty()) {
      const BufferIntervalTreeNode* node = pending.back();
      pending.pop_back();
      occupied_ranges_.Add(node->start, node->end, node->chunk);
      if (node->left != nullptr) {
        pending.push_back(node->left);
      }
      if (node->right != nullptr) {
        pending.push_back(node->right);
      }
    }
    occupied_ranges_state_ = OccupiedRangeIndexState::kBuilt;
  }
  occupied_ranges_.AppendOccupiedRanges(start, end, chunks);
}

/*static*/ bool BufferIntervalTree::OccupiedRangeIndex::Supports(
    int64_t start, int64_t end, const Chunk& chunk) {
  return start >= 0 && start <= end && end < (int64_t{1} << 62) &&
         chunk.size > 0;
}

/*static*/ void BufferIntervalTree::OccupiedRangeIndex::InsertRange(
    const Chunk& range, std::vector<Chunk>* ranges) {
  // Ranges are sorted by offset, disjoint and non adjacent, so their ends are
  // sorted too: the ranges to merge with `range` form one run, from the first
  // range ending at or after range.offset to the last one starting at or
  // before range.chunk_end().
  auto first = std::lower_bound(
      ranges->begin(), ranges->end(), range.offset,
      [](const Chunk& c, int64_t offset) { return c.chunk_end() < offset; });
  auto last = std::upper_bound(
      first, ranges->end(), range.chunk_end(),
      [](int64_t end, const Chunk& c) { return end < c.offset; });
  if (first == last) {
    ranges->insert(first, range);
    return;
  }
  *first = Chunk::FromOffsetEnd(
      std::min(first->offset, range.offset),
      std::max(std::prev(last)->chunk_end(), range.chunk_end()));
  ranges->erase(std::next(first), last);
}

int32_t BufferIntervalTree::OccupiedRangeIndex::NewNode() {
  DCHECK_LT(nodes_.size(), std::numeric_limits<int32_t>::max());
  nodes_.emplace_back();
  return static_cast<int32_t>(nodes_.size() - 1);
}

void BufferIntervalTree::OccupiedRangeIndex::Add(int64_t start, int64_t end,
                                                 const Chunk& chunk) {
  DCHECK(Supports(start, end, chunk));
  if (root_ < 0) {
    root_ = NewNode();
    capacity_ = 1;
  }
  // Grow to the right: the old root keeps covering [0, old capacity) as the
  // left child of the new root, so the canonical nodes of the chunks already
  // stored do not move.
  while (end >= capacity_) {
    const int32_t new_root = NewNode();
    nodes_[new_root].left = root_;
    nodes_[new_root].subtree = nodes_[root_].subtree;
    root_ = new_root;
    capacity_ *= 2;
  }
  Insert(root_, 0, capacity_ - 1, start, end, chunk);
}

void BufferIntervalTree::OccupiedRangeIndex::Insert(int32_t node, int64_t lo,
                                                    int64_t hi, int64_t start,
                                                    int64_t end,
                                                    const Chunk& range) {
  // `subtree` covers the canonical nodes themselves: Query reads only
  // `subtree` at a node whose range the query interval contains.
  InsertRange(range, &nodes_[node].subtree);
  if (start <= lo && hi <= end) {
    InsertRange(range, &nodes_[node].own);
    return;
  }
  const int64_t mid = lo + (hi - lo) / 2;
  if (start <= mid) {
    if (nodes_[node].left < 0) {
      const int32_t child = NewNode();
      nodes_[node].left = child;
    }
    Insert(nodes_[node].left, lo, mid, start, end, range);
  }
  if (end > mid) {
    if (nodes_[node].right < 0) {
      const int32_t child = NewNode();
      nodes_[node].right = child;
    }
    Insert(nodes_[node].right, mid + 1, hi, start, end, range);
  }
}

void BufferIntervalTree::OccupiedRangeIndex::AppendOccupiedRanges(
    int64_t start, int64_t end, std::vector<Chunk>* out) const {
  // Nothing is stored outside [0, capacity_).
  start = std::max<int64_t>(start, 0);
  end = std::min(end, capacity_ - 1);
  if (root_ < 0 || start > end) {
    return;
  }
  Query(root_, 0, capacity_ - 1, start, end, out);
}

void BufferIntervalTree::OccupiedRangeIndex::Query(
    int32_t node, int64_t lo, int64_t hi, int64_t start, int64_t end,
    std::vector<Chunk>* out) const {
  const Node& n = nodes_[node];
  if (start <= lo && hi <= end) {
    // Every chunk with a canonical node in this subtree is live somewhere in
    // [lo, hi], hence in [start, end].
    out->insert(out->end(), n.subtree.begin(), n.subtree.end());
    return;
  }
  // The chunks canonical here are live throughout [lo, hi], which meets
  // [start, end].
  out->insert(out->end(), n.own.begin(), n.own.end());
  const int64_t mid = lo + (hi - lo) / 2;
  if (start <= mid && n.left >= 0) {
    Query(n.left, lo, mid, start, end, out);
  }
  if (end > mid && n.right >= 0) {
    Query(n.right, mid + 1, hi, start, end, out);
  }
}

void BufferIntervalTree::OccupiedRangeIndex::Clear() {
  // Release the nodes: a heap that clears between its heaps, or a tree that
  // turned the index off, would otherwise hold them for the rest of its life.
  std::vector<Node>().swap(nodes_);
  root_ = -1;
  capacity_ = 0;
}

template <typename BufferType>
std::string
GlobalDecreasingSizeBestFitHeap<BufferType>::BufferInterval::ToString() const {
  return absl::StrCat("{ ",  //
                      "buffer: {", (buffer ? buffer->ToString() : "null"),
                      "}, ",                                          //
                      "size: ", size, ", ",                           //
                      "start: ", start, ", ",                         //
                      "end: ", end, ", ",                             //
                      "num_colocations: ", colocations.size(), ", ",  //
                      "need_allocation: ", need_allocation,           //
                      " }");
}

template <typename BufferType>
const  // NOLINT(readability-const-return-type)
    typename GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedBufferInterval
    GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedBufferInterval::
        CreateConstInterval(const BufferInterval& full_buffer_interval) {
  return SlicedBufferInterval(full_buffer_interval);
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedBufferInterval
GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedBufferInterval::
    CreateMutableInterval(BufferInterval& full_buffer_interval) {
  return SlicedBufferInterval(full_buffer_interval, &full_buffer_interval);
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedBufferInterval::Slice(
    absl::Span<const int64_t> slice_sizes_sorted_by_offset) {
  if (slice_sizes_sorted_by_offset.empty()) {
    slice_sizes_sorted_by_offset_ = {full_buffer_interval_.size};
    make_free_chunks_intervals_ = {full_buffer_interval_};
    return;
  }

  const int64_t min_slice_size =
      *absl::c_min_element(slice_sizes_sorted_by_offset);
  slice_sizes_sorted_by_offset_ = std::vector<int64_t>(
      slice_sizes_sorted_by_offset.begin(), slice_sizes_sorted_by_offset.end());

  size_t num_slices = slice_sizes_sorted_by_offset.size();
  make_free_chunks_intervals_.clear();
  make_free_chunks_intervals_.reserve(num_slices);

  int64_t size_total = 0;
  absl::InlinedVector<const BufferType*, 2> empty_colocations;
  for (int i = 0; i < num_slices; ++i) {
    int64_t new_size = slice_sizes_sorted_by_offset[i];
    size_total += new_size;
    make_free_chunks_intervals_.push_back(BufferInterval{
        full_buffer_interval_.buffer,
        /*size=*/
        (i == num_slices - 1 ? full_buffer_interval_.size : min_slice_size),
        /*start=*/0,
        /*end=*/full_buffer_interval_.end,
        /*colocations=*/
        (i == num_slices - 1 ? full_buffer_interval_.colocations
                             : empty_colocations),
        full_buffer_interval_.need_allocation});
  }

  CHECK_EQ(size_total, full_buffer_interval_.size)
      << " slice sizes: {" << absl::StrJoin(slice_sizes_sorted_by_offset, ", ")
      << "};";
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedBufferInterval::
    UpdateExclusiveSliceStartTimes(
        const std::vector<int64_t>& exclusive_start_times) {
  std::vector<int64_t> inclusive_start_times = exclusive_start_times;
  absl::c_for_each(inclusive_start_times,
                   [](int64_t& t) { t = ExclusiveToInclusiveStartTime(t); });
  UpdateInclusiveSliceStartTimes(inclusive_start_times);
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedBufferInterval::
    UpdateInclusiveSliceStartTimes(
        const std::vector<int64_t>& inclusive_start_times) {
  CHECK_EQ(inclusive_start_times.size(), num_slices());
  CHECK(mutable_full_buffer_interval_ != nullptr);
  mutable_full_buffer_interval_->start = inclusive_start_times.front();
  for (size_t slice_time = 0; slice_time < num_slices(); ++slice_time) {
    make_free_chunks_intervals_[slice_time].start =
        inclusive_start_times[slice_time];
    if (slice_time != num_slices() - 1) {
      make_free_chunks_intervals_[slice_time].end =
          ExclusiveToInclusiveEndTime(inclusive_start_times[slice_time + 1]);
    } else {
      make_free_chunks_intervals_[slice_time].end = full_buffer_interval_.end;
    }
  }
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedBufferInterval::UpdateEndTime(int64_t end_time) {
  CHECK(mutable_full_buffer_interval_ != nullptr);
  mutable_full_buffer_interval_->end = end_time;
  make_free_chunks_intervals_.back().end = end_time;
}

template <typename BufferType>
const typename GlobalDecreasingSizeBestFitHeap<BufferType>::BufferInterval&
GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedBufferInterval::full_buffer_interval() const {
  return full_buffer_interval_;
}

template <typename BufferType>
const std::vector<int64_t>& GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedBufferInterval::SliceSizesSortedByOffset() const {
  return slice_sizes_sorted_by_offset_;
}

template <typename BufferType>
std::vector<int64_t> GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedBufferInterval::inclusive_start_times() const {
  std::vector<int64_t> inclusive_start_times;
  inclusive_start_times.reserve(num_slices());
  for (const BufferInterval& buffer_interval : make_free_chunks_intervals_) {
    inclusive_start_times.push_back(buffer_interval.start);
  }

  return inclusive_start_times;
}

template <typename BufferType>
const typename GlobalDecreasingSizeBestFitHeap<BufferType>::BufferInterval&
GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedBufferInterval::
    IntervalForMakeFreeChunks(int64_t slice_time) const {
  CHECK_LT(slice_time, num_slices());
  return make_free_chunks_intervals_[slice_time];
}

template <typename BufferType>
GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedBufferInterval::
    SlicedBufferInterval(const BufferInterval& full_buffer_interval,
                         BufferInterval* mutable_full_buffer_interval)
    : full_buffer_interval_(full_buffer_interval),
      mutable_full_buffer_interval_(mutable_full_buffer_interval) {
  // Start with 1 slice. Slice() will initialize the remaining data members.
  Slice({});
}

template <typename BufferType>
std::string GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedBufferInterval::ToString() const {
  return absl::StrCat(
      "{ full_buffer_interval: ", full_buffer_interval_.ToString(), ", ",
      "MakeFreeChunks intervals: { ",
      absl::StrJoin(make_free_chunks_intervals_, ", ",
                    [](std::string* out, const BufferInterval& interval) {
                      absl::StrAppend(out, interval.ToString());
                    }),
      " }, ", "slize_sizes_sorted_by_offsets: { ",
      absl::StrJoin(slice_sizes_sorted_by_offset_, ", "), " } }");
}

namespace {

// A class that indicates if a permutation of starting slice times is valid. See
// SliceTimePermutationIterator for the meaning of slice time permutations.
//
// In non-repacking scenarios, all slices are valid. In repacking scenarios,
// a permutation is invalid if it does not maintain the mapping between slice
// times and slice sizes of the original placement.
class SliceTimePermutationValidator {
 public:
  explicit SliceTimePermutationValidator(
      const SlicedAllocationData* original_slices)
      : original_num_slices_(original_slices ? original_slices->num_slices()
                                             : 0) {
    if (original_num_slices_ <= 0) {
      return;
    }
    slice_time_to_inclusive_schedule_time_ =
        original_slices->SortedInclusiveStartTimes();
    absl::c_sort(slice_time_to_inclusive_schedule_time_);

    original_slice_sizes_and_start_times_pairwise_sorted_.reserve(
        original_num_slices_);
    for (const AllocatedSlice& slice :
         original_slices->slices_sorted_by_offset) {
      original_slice_sizes_and_start_times_pairwise_sorted_.push_back(
          std::make_pair(slice.size, slice.inclusive_start_time));
    }
    absl::c_sort(original_slice_sizes_and_start_times_pairwise_sorted_);

    sizes_sorted_by_offset_ = original_slices->SizesSortedByOffset();
  }

  bool IsValid(absl::Span<const int64_t> permutation) {
    if (original_num_slices_ <= 0) {
      return true;
    }

    // Compute the slice size to slice start time mapping proposed by the
    // permutation.
    std::vector<std::pair<int64_t, int64_t>>
        proposed_slice_sizes_and_start_times_pairwise_sorted;
    proposed_slice_sizes_and_start_times_pairwise_sorted.reserve(
        original_num_slices_);
    CHECK_EQ(sizes_sorted_by_offset_.size(), original_num_slices_);
    CHECK_EQ(permutation.size(), original_num_slices_);
    for (int i = 0; i < original_num_slices_; ++i) {
      proposed_slice_sizes_and_start_times_pairwise_sorted.push_back(
          std::make_pair(
              sizes_sorted_by_offset_[i],
              slice_time_to_inclusive_schedule_time_[permutation[i]]));
    }
    absl::c_sort(proposed_slice_sizes_and_start_times_pairwise_sorted);

    bool allowed = (original_slice_sizes_and_start_times_pairwise_sorted_ ==
                    proposed_slice_sizes_and_start_times_pairwise_sorted);
    VLOG(3) << [&]() {
      auto export_pair = [](std::string* out,
                            const std::pair<int64_t, int64_t>& p) {
        absl::StrAppend(out, "<", p.first, ", ", p.second, ">");
      };
      return absl::StrCat(
          "Slice permutation ", (allowed ? "allowed" : "disallowed"),
          ". Original slice <size, start_time> mapping: ",
          absl::StrJoin(original_slice_sizes_and_start_times_pairwise_sorted_,
                        ", ", export_pair),
          ". Proposed mapping: ",
          absl::StrJoin(proposed_slice_sizes_and_start_times_pairwise_sorted,
                        ", ", export_pair),
          ".");
    }();

    return allowed;
  }

 private:
  int64_t original_num_slices_;

  // The original allocation mapping from slice times to schedule times.
  std::vector<int64_t> slice_time_to_inclusive_schedule_time_;

  // The original allocation mapping from slice size to start time, sorted as
  // pairs. A slice time permutation is valid if and only if it results in the
  // same slice-size-to-start-time mapping.
  std::vector<std::pair<int64_t, int64_t>>
      original_slice_sizes_and_start_times_pairwise_sorted_;

  std::vector<int64_t> sizes_sorted_by_offset_;
};

// A manager class that tracks if we've already observed an equivalent
// permutation. See the description of SliceTimePermutationIterator for a
// definition of permutation equivalence.
class ObservedPermutationManager {
 public:
  explicit ObservedPermutationManager(
      absl::Span<const int64_t> inclusive_start_times) {
    slice_time_to_inclusive_start_time_ = std::vector<int64_t>(
        inclusive_start_times.begin(), inclusive_start_times.end());
    absl::c_sort(slice_time_to_inclusive_start_time_);
  }

  // Returns true if an equivalent permutation was already seen. If false is
  // returned, we track that we've now observed permutation.
  bool Insert(absl::Span<const int64_t> permutation) {
    std::vector<int64_t> permutation_inclusive_start_times;
    permutation_inclusive_start_times.reserve(permutation.size());
    for (int64_t slice_time : permutation) {
      permutation_inclusive_start_times.push_back(
          slice_time_to_inclusive_start_time_[slice_time]);
    }

    return observed_inclusive_start_time_permutation_
        .insert(std::move(permutation_inclusive_start_times))
        .second;
  }

  void Clear() { observed_inclusive_start_time_permutation_.clear(); }

 protected:
  std::vector<int64_t> slice_time_to_inclusive_start_time_;
  absl::flat_hash_set<std::vector<int64_t>>
      observed_inclusive_start_time_permutation_;
};

// A SliceTimePermutationIterator that iterates over all valid (see
// SliceTimePermutationValidator for more details) permutations of slice times.
class SliceTimeAllPermutationIterator : public SliceTimePermutationIterator {
 public:
  explicit SliceTimeAllPermutationIterator(int64_t num_slices)
      : num_slices_(num_slices), permutation_(num_slices, 0) {}

  ~SliceTimeAllPermutationIterator() override = default;

  void Begin() override {
    done_ = (num_slices_ <= 0);

    for (int64_t i = 0; i < num_slices_; ++i) {
      permutation_[i] = i;
    }
  }

  bool Done() const override { return done_; }

  void Next() override {
    if (Done()) {
      return;
    }
    done_ = !absl::c_next_permutation(permutation_);
  }

  absl::Span<const int64_t> Get() const override { return permutation_; }

 private:
  SliceTimeAllPermutationIterator() = default;

  int64_t num_slices_ = 0;  // Initialize to 0
  bool done_ = true;
  std::vector<int64_t> permutation_;
};

// A SliceTimePermutationIterator that iterates over "preferred" shapes, as
// described in SliceTimePermutationIterator::Ty::kPreferred. When we have
// original sliced allocation data available (from a repack), before
// generating preferred permutation, we fix the slice time of any slice whose
// size is different from the first slice. We fix the slice time for such slices
// to their slice times in the original sliced data. Doing so avoids generating
// invalid permutations (as defined in SliceTimePermutationIterator).
//
// Note, in repacking situations, we don't know the exact slice time that each
// slice was assigned. We only know the inclusive start time of each slice.
// This gives us the slice time, except in cases where 2 slices have the same
// inclusive slice time. We choose to break such ties using offset, which is
// fine because it doesn't hurt performance.
class SliceTimePreferredPermutationIterator
    : public SliceTimePermutationIterator {
 public:
  SliceTimePreferredPermutationIterator(
      int64_t num_slices,
      const SlicedAllocationData* original_sliced_allocation)
      : num_slices_(num_slices),
        fixed_permutation_values_(num_slices, false),
        permutation_(num_slices, 0) {
    // In the body of the constructor we need to:
    // - If original_sliced_allocation is specified, we update
    //   fixed_permutation_values_ and permutation_ accordingly
    // - Initialize slice_times_available_for_permutation_.

    if (!original_sliced_allocation) {
      // If there are no original slice times, then any slice time can appear
      // at any permutation index.
      slice_times_available_for_permutation_.reserve(num_slices_);
      for (int64_t slice_time = 0; slice_time < num_slices_; ++slice_time) {
        slice_times_available_for_permutation_.push_back(slice_time);
      }
      return;
    }

    absl::flat_hash_map<const AllocatedSlice*, int64_t>
        slice_to_slice_time_map =
            BuildSliceToSliceTimeMap(original_sliced_allocation);
    const AllocatedSlice* first_slice = nullptr;
    if (!original_sliced_allocation->slices_sorted_by_offset.empty()) {
      first_slice =
          &original_sliced_allocation->slices_sorted_by_offset.front();
    }
    for (int offset_index = 0; offset_index < num_slices_; ++offset_index) {
      CHECK(first_slice);
      const AllocatedSlice& slice =
          original_sliced_allocation->slices_sorted_by_offset[offset_index];
      if (slice.size != first_slice->size) {
        fixed_permutation_values_[offset_index] = true;
        permutation_[offset_index] = slice_to_slice_time_map[&slice];
        continue;
      }
      slice_times_available_for_permutation_.push_back(
          slice_to_slice_time_map[&slice]);
    }
    absl::c_sort(slice_times_available_for_permutation_);
  }

  ~SliceTimePreferredPermutationIterator() override = default;

  void Begin() override {
    permutation_type_ = NextPermutationType(PermutationType::kUninitialized);
    SetUpPermutationForCurrentType();
  }

  bool Done() const override {
    return permutation_type_ == PermutationType::kDone;
  }

  void Next() override {
    permutation_type_ = NextPermutationType(permutation_type_);
    SetUpPermutationForCurrentType();
  }

  absl::Span<const int64_t> Get() const override { return permutation_; }

 private:
  enum class PermutationType {
    kUninitialized,
    // space
    //   ^
    //   |             +--+
    //   |          +--+  |
    //   |       +--+     |
    //   |    +--+        |
    //   | +--+           |
    //   | +--------------+
    //   +------------------> time
    kSmallerOffsetSmallerSliceTime,
    // space
    //   ^
    //   | +--------------+
    //   | +--+           |
    //   |    +--+        |
    //   |       +--+     |
    //   |          +--+  |
    //   |             +--+
    //   +------------------> time
    kSmallerOffsetLargerSliceTime,
    // space
    //   ^
    //   |             +--+
    //   |       +-----+  |
    //   | +-----+        |
    //   | +--+           |
    //   |    +-----+     |
    //   |          +-----+
    //   +------------------> time
    kDistributeSmallSliceTimesAroundMiddleOffset,
    kDone,
  };

  SliceTimePreferredPermutationIterator() = default;

  // Increments from one PermutationType to the next. Note, we skip some
  // PermutationTypes if the number of slices is small enough to make some
  // PermutationTypes generate the same permutation.
  PermutationType NextPermutationType(PermutationType ty) {
    switch (ty) {
      case PermutationType::kUninitialized:
        if (num_slices_ <= 0) {
          return PermutationType::kDone;
        }
        return PermutationType::kSmallerOffsetSmallerSliceTime;
      case PermutationType::kSmallerOffsetSmallerSliceTime:
        if (num_slices_ <= 1) {
          return PermutationType::kDone;
        }
        return PermutationType::kSmallerOffsetLargerSliceTime;
      case PermutationType::kSmallerOffsetLargerSliceTime:
        if (num_slices_ <= 2) {
          return PermutationType::kDone;
        }
        return PermutationType::kDistributeSmallSliceTimesAroundMiddleOffset;
      case PermutationType::kDistributeSmallSliceTimesAroundMiddleOffset:
      case PermutationType::kDone:
        return PermutationType::kDone;
    }
  }

  // Maps slices in original_sliced_allocation to their slice time.
  //
  // REQUIRES:
  // - original_sliced_allocation may not be null
  absl::flat_hash_map<const AllocatedSlice*, int64_t> BuildSliceToSliceTimeMap(
      const SlicedAllocationData* original_sliced_allocation) {
    CHECK(original_sliced_allocation);
    std::vector<const AllocatedSlice*> slice_time_to_slice;
    slice_time_to_slice.reserve(num_slices_);
    for (const AllocatedSlice& slice :
         original_sliced_allocation->slices_sorted_by_offset) {
      slice_time_to_slice.push_back(&slice);
    }
    absl::c_sort(slice_time_to_slice, [](const AllocatedSlice* lhs,
                                         const AllocatedSlice* rhs) {
      return std::make_tuple(lhs->inclusive_start_time, lhs->offset) <
             std::make_tuple(rhs->inclusive_start_time, rhs->offset);
    });

    absl::flat_hash_map<const AllocatedSlice*, int64_t> map;
    for (int slice_time = 0; slice_time < slice_time_to_slice.size();
         ++slice_time) {
      map[slice_time_to_slice[slice_time]] = slice_time;
    }

    return map;
  }

  // Builds permutation_ according to permutation_type_.
  //
  // REQUIRES:
  // - permutation_type_ != kUninitialized
  void SetUpPermutationForCurrentType() {
    CHECK(permutation_type_ != PermutationType::kUninitialized);
    if (Done()) {
      return;
    }

    int permutation_index = NextAvailablePermutationIndex(-1);

    for (int i = slice_times_available_for_permutation_.size() - 1; i >= 0;
         --i) {
      if (permutation_type_ == PermutationType::kSmallerOffsetLargerSliceTime ||
          (permutation_type_ ==
               PermutationType::kDistributeSmallSliceTimesAroundMiddleOffset &&
           IsOdd(i))) {
        CHECK_LT(permutation_index, permutation_.size());
        permutation_[permutation_index] =
            slice_times_available_for_permutation_[i];
        permutation_index = NextAvailablePermutationIndex(permutation_index);
      }
    }
    for (int i = 0; i < slice_times_available_for_permutation_.size(); ++i) {
      if (permutation_type_ ==
              PermutationType::kSmallerOffsetSmallerSliceTime ||
          (permutation_type_ ==
               PermutationType::kDistributeSmallSliceTimesAroundMiddleOffset &&
           IsEven(i))) {
        CHECK_LT(permutation_index, permutation_.size());
        permutation_[permutation_index] =
            slice_times_available_for_permutation_[i];
        permutation_index = NextAvailablePermutationIndex(permutation_index);
      }
    }
    CHECK_EQ(permutation_index, permutation_.size());
  }

  // Increments permutation_index. We skip over indices with fixed slice times.
  int NextAvailablePermutationIndex(int permutation_index) {
    do {
      ++permutation_index;
    } while (permutation_index < permutation_.size() &&
             fixed_permutation_values_[permutation_index]);
    return permutation_index;
  }

  int64_t num_slices_ = 0;  // Initialize to 0
  // For each value in permutation, indicates if it has a fixed value tied to
  // a sliced allocation before repacking. If fixed_permutation_values[i] is
  // true, permutation_[i] holds the fixed slice time for the slice with the
  // ith smallest offset.
  std::vector<bool> fixed_permutation_values_;
  // Slice times that are available for permutation. A slice time is not
  // available for permutation if we have to fix it to an offset to generate
  // valid permutations, due to repacking.
  std::vector<int64_t> slice_times_available_for_permutation_;
  // The current type of permutation we are generating.
  PermutationType permutation_type_ = PermutationType::kUninitialized;
  // The permutation pertaining to permutation_type_.
  std::vector<int64_t> permutation_;
};

// A ComposedSliceTimePermutationIterator uses a base_iterator to generate
// permutations. However, it only returns valid permutations, for which we
// have not already emitted an equivalent permutation.
class ComposedSliceTimePermutationIterator
    : public SliceTimePermutationIterator {
 public:
  ComposedSliceTimePermutationIterator(
      SliceTimePermutationValidator validator,
      ObservedPermutationManager seen_manager,
      std::unique_ptr<SliceTimePermutationIterator> base_iterator)
      : validator_(std::move(validator)),
        seen_(std::move(seen_manager)),
        base_iterator_(std::move(base_iterator)) {}

  ~ComposedSliceTimePermutationIterator() override = default;

  void Begin() override { NextImpl(/*initialize=*/true); }

  bool Done() const override { return base_iterator_->Done(); }

  void Next() override { NextImpl(/*initialize=*/false); }

  absl::Span<const int64_t> Get() const override {
    return base_iterator_->Get();
  }

 private:
  void NextImpl(bool initialize) {
    if (initialize) {
      seen_.Clear();
      base_iterator_->Begin();
    }

    if (Done()) {
      return;
    }

    if (!initialize) {
      base_iterator_->Next();
    }

    // Keep advancing if we're not done, and the permutation is invalid or an
    // equivalent permutation has already been observed.
    while (!Done() && (!validator_.IsValid(Get()) || !seen_.Insert(Get()))) {
      base_iterator_->Next();
    }
  }

  SliceTimePermutationValidator validator_;
  ObservedPermutationManager seen_;
  std::unique_ptr<SliceTimePermutationIterator> base_iterator_;
};

// A trivial iterator that yields exactly one permutation, {0}, for an unsliced
// allocation (num_slices == 1). This is the overwhelmingly common case.
// Short circuiting here avoids the heap allocations of the general
// ComposedSliceTimePermutationIterator, a compile time speedup that preserves
// the exact same behavior.
class SingleSliceTimePermutationIterator : public SliceTimePermutationIterator {
 public:
  SingleSliceTimePermutationIterator() : permutation_(1, 0) {}
  ~SingleSliceTimePermutationIterator() override = default;

  void Begin() override { done_ = false; }
  bool Done() const override { return done_; }
  void Next() override { done_ = true; }
  absl::Span<const int64_t> Get() const override { return permutation_; }

 private:
  bool done_ = true;
  std::vector<int64_t> permutation_;
};

}  // namespace

std::unique_ptr<SliceTimePermutationIterator>
SliceTimePermutationIterator::CreateForNewAllocation(
    Ty ty, absl::Span<const int64_t> inclusive_slice_start_times) {
  // Fast path for the common unsliced case.
  if (inclusive_slice_start_times.size() == 1) {
    return std::make_unique<SingleSliceTimePermutationIterator>();
  }
  switch (ty) {
    case Ty::kAll:
      return std::make_unique<ComposedSliceTimePermutationIterator>(
          SliceTimePermutationValidator(/*original_slices=*/nullptr),
          ObservedPermutationManager(inclusive_slice_start_times),
          std::make_unique<SliceTimeAllPermutationIterator>(
              inclusive_slice_start_times.size()));
    case Ty::kPreferred:
      return std::make_unique<ComposedSliceTimePermutationIterator>(
          SliceTimePermutationValidator(/*original_slices=*/nullptr),
          ObservedPermutationManager(inclusive_slice_start_times),
          std::make_unique<SliceTimePreferredPermutationIterator>(
              inclusive_slice_start_times.size(),
              /*original_sliced_allocation=*/nullptr));
  }
}

std::unique_ptr<SliceTimePermutationIterator>
SliceTimePermutationIterator::CreateForRepack(
    Ty ty, const SlicedAllocationData* original_sliced_allocation) {
  // Repacking defaults to 1 slice in the absence of slicing data.
  int64_t num_slices = 1;
  if (original_sliced_allocation) {
    num_slices = original_sliced_allocation->num_slices();
  }

  std::vector<int64_t> inclusive_start_times;
  if (original_sliced_allocation) {
    inclusive_start_times =
        original_sliced_allocation->SortedInclusiveStartTimes();
  } else {
    // We don't actually know the first inclusive start time, but the actual
    // values don't matter, just their uniqueness within
    // inclusive_start_times. So, for a single slice, which is how we
    // treat any repacked allocation without slice data, any start time will
    // work.
    inclusive_start_times.push_back(0);
  }

  switch (ty) {
    case Ty::kAll:
      return std::make_unique<ComposedSliceTimePermutationIterator>(
          SliceTimePermutationValidator(original_sliced_allocation),
          ObservedPermutationManager(inclusive_start_times),
          std::make_unique<SliceTimeAllPermutationIterator>(num_slices));
    case Ty::kPreferred:
      return std::make_unique<ComposedSliceTimePermutationIterator>(
          SliceTimePermutationValidator(original_sliced_allocation),
          ObservedPermutationManager(inclusive_start_times),
          std::make_unique<SliceTimePreferredPermutationIterator>(
              num_slices, original_sliced_allocation));
  }
}

template <typename BufferType>
std::string GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedAllocationFinder::FreeChunkPiece::ToString() const {
  return absl::StrCat("{ dimensions: ", dimensions.ToString(), ", free at: t",
                      earliest_free_slice_time, " }");
}

template <typename BufferType>
std::string GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedAllocationFinder::FreeChunkRoot::ToString() const {
  return absl::StrCat(
      "{ chunk: ", chunk.ToString(), ", pieces: { ",
      absl::StrJoin(
          pieces.rbegin(), pieces.rend(), ", ",
          [](std::string* out, const auto& offset_sliced_free_chunk_pair) {
            absl::StrAppend(out,
                            offset_sliced_free_chunk_pair.second.ToString());
          }),
      " } }");
}

template <typename BufferType>
GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedAllocationFinder::
    FreeChunkRoot::FreeChunkRoot(const Chunk& free_chunk,
                                 int64_t free_chunk_slice_time)
    : chunk(free_chunk),
      pieces({{free_chunk.offset, {free_chunk_slice_time, free_chunk}}}) {}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedAllocationFinder::
    FreeChunkRoot::Update(const Chunk& free_chunk,
                          int64_t free_chunk_slice_time) {
  VLOG(4) << "Updating root " << chunk.ToString() << " with "
          << free_chunk.ToString() << ", free at t" << free_chunk_slice_time;

  // Iterate through all pieces that might overlap with free_chunk.
  std::vector<FreeChunkPiece> new_pieces;
  for (auto it = pieces.lower_bound(free_chunk.chunk_end() - 1);
       it != pieces.end() &&
       it->second.dimensions.chunk_end() >= free_chunk.offset;) {
    const FreeChunkPiece& piece = it->second;
    if (!free_chunk.OverlapsWith(piece.dimensions) ||
        free_chunk_slice_time != piece.earliest_free_slice_time - 1) {
      ++it;
      continue;
    }

    // If free_chunk overlaps with piece and the slice time of piece is 1 before
    // that of free_chunk, replace piece with up to 3 new pieces:
    // - new_piece0: the part of piece that spatially comes before free_chunk
    // - new_piece1: the part of free_chunk that overlaps with piece
    // - new_piece2: the part of piece that spatially comes after free_chunk

    if (free_chunk.offset > piece.dimensions.offset) {
      FreeChunkPiece new_piece0(
          {piece.earliest_free_slice_time,
           Chunk::FromOffsetEnd(
               piece.dimensions.offset,
               std::min(free_chunk.offset, piece.dimensions.chunk_end()))});
      new_pieces.push_back(new_piece0);
    }

    FreeChunkPiece new_piece1(
        {free_chunk_slice_time,
         Chunk::FromOffsetEnd(
             std::max(free_chunk.offset, piece.dimensions.offset),
             std::min(free_chunk.chunk_end(), piece.dimensions.chunk_end()))});
    new_pieces.push_back(new_piece1);

    if (free_chunk.chunk_end() < piece.dimensions.chunk_end()) {
      FreeChunkPiece new_piece2(
          {piece.earliest_free_slice_time,
           Chunk::FromOffsetEnd(free_chunk.chunk_end(),
                                piece.dimensions.chunk_end())});
      new_pieces.push_back(new_piece2);
    }
    it = pieces.erase(it);
  }

  for (auto it = new_pieces.begin(); it != new_pieces.end(); ++it) {
    pieces.insert({it->dimensions.offset, *it});
  }

  VLOG(4) << "Root after update: " << ToString();
}

namespace {

// Code for rendering time_by_chunks as ascii art. Since this is for debugging,
// we only render ascii art of certain dimensions.
constexpr int64_t kMaxRenderOffset = 200;
constexpr int64_t kMaxRenderSliceTime = 9;
std::string RenderTimeByFreeChunks(
    const std::vector<std::vector<Chunk>>& time_by_chunks) {
  if (time_by_chunks.size() - 1 > kMaxRenderSliceTime) {
    return "too many time slices to render";
  }

  std::vector<std::string> time_by_memory_units;
  for (int i = 0; i < time_by_chunks.size(); ++i) {
    // Populate each row with Xs to start.
    time_by_memory_units.push_back(std::string(kMaxRenderOffset + 1, 'X'));

    for (const Chunk& chunk : time_by_chunks[i]) {
      if (chunk.chunk_end() > kMaxRenderOffset) {
        return "largest offset is too large to render";
      }
      for (int j = chunk.offset; j < chunk.chunk_end(); ++j) {
        // Overwrite X with a space if memory_unit j is free at slice time i.
        time_by_memory_units[i][j] = ' ';
      }
    }
  }

  // Create the final ascii art lines.
  std::vector<std::string> lines;
  lines.push_back("   ^");
  for (int i = time_by_memory_units.size() - 1; i >= 0; --i) {
    lines.push_back(absl::StrCat("t", i, " |", time_by_memory_units[i]));
  }
  std::string yaxis = "   +";
  for (int i = 0; i < kMaxRenderOffset + 1; ++i) {
    if (i % 10 == 0) {
      yaxis += "!";
      continue;
    }
    if (i % 5 == 0) {
      yaxis += "|";
      continue;
    }
    yaxis += "-";
  }
  lines.push_back(absl::StrCat(yaxis, ">"));
  lines.push_back("         space");

  return absl::StrJoin(lines, "\n");
}

}  // namespace

#if defined(PLATFORM_GOOGLE)
// Sorts `chunks` in ascending order of `Chunk::offset` using an adaptive sort
// strategy.
//
// Optimizations:
// 1. Tuned cutoff: For small arrays (N < 3000, ~48 kB for 16-byte Chunks),
//    elements fit comfortably in L2 cache (typically 1+ MB, though spilling
//    the 32-48 kB L1d cache). For this size, introsort (`absl::c_sort`) has
//    lower constant factor overhead and is faster than radix sort.
// 2. Single pass to check sortedness by counting inversions:
//    - If nearly sorted (`inversions <= n / 10`), introsort does almost zero
//      swaps and beats radix sort by >2x.
// 3. AutoRadixSort:
//    For high-entropy inputs with N >= 3000, dispatches to zero-allocation
//    `operations_research::AutoRadixSort`, reusing the caller-provided scratch
//    buffer without heap reallocations.
void AdaptiveHybridSortChunks(std::vector<HeapSimulator::Chunk>& chunks,
                              std::vector<HeapSimulator::Chunk>& scratch) {
  using Chunk = HeapSimulator::Chunk;
  const size_t n = chunks.size();

  // Small lists fit within L2 cache (~48 kB data spills 32-48 kB L1d, but is
  // well within L2) where introsort has lower constant overhead than radix sort
  if (n < 3000) {
    absl::c_sort(chunks, [](const Chunk& a, const Chunk& b) {
      return a.offset < b.offset;
    });
    return;
  }

  // Single pass for sortedness by local inversion count.
  int64_t prev = chunks[0].offset;
  size_t inversions = 0;
  constexpr size_t kMaxInversionDivisor = 10;
  const size_t max_inversions_for_stdsort = n / kMaxInversionDivisor;

  for (size_t i = 1; i < n; ++i) {
    const int64_t curr = chunks[i].offset;
    if (curr < prev) {
      ++inversions;
    }
    prev = curr;
  }

  // Immediate early exit for already-sorted or uniform arrays.
  if (inversions == 0) {
    return;
  }

  // For nearly-sorted data, introsort does almost no swaps and beats radix
  // sort.
  if (inversions <= max_inversions_for_stdsort) {
    absl::c_sort(chunks, [](const Chunk& a, const Chunk& b) {
      return a.offset < b.offset;
    });
    return;
  }

  // Use zero-allocation AutoRadixSort.
  operations_research::AutoRadixSort(
      chunks, scratch, [](const Chunk& chunk) { return chunk.offset; });
}
#endif  // PLATFORM_GOOGLE

template <typename BufferType>
GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedAllocationFinder::
    SlicedAllocationFinder(
        absl::Span<const FreeChunks> free_chunks_per_slice_time,
        std::vector<int64_t> sorted_slice_sizes, int64_t max_colocation_size,
        int64_t preferred_offset, int64_t alignment,
        std::unique_ptr<SliceTimePermutationIterator>
            slice_time_permutation_iterator,
        absl::AnyInvocable<bool(int64_t) const> is_offset_allowed)
    : sorted_slice_sizes_(std::move(sorted_slice_sizes)),
      slice_size_sum_(std::accumulate(sorted_slice_sizes_.begin(),
                                      sorted_slice_sizes_.end(),
                                      static_cast<int64_t>(0))),
      max_colocation_size_(max_colocation_size),
      preferred_offset_(preferred_offset),
      alignment_(alignment),
      slice_time_permutation_iterator_(
          std::move(slice_time_permutation_iterator)),
      is_offset_allowed_(std::move(is_offset_allowed)) {
  CHECK_EQ(sorted_slice_sizes_.size(), free_chunks_per_slice_time.size())
      << "We expect a data structure explaining the free chunks at each slice "
         "time.";
  CHECK(!free_chunks_per_slice_time.empty())
      << "Even an unsliced allocation is expected to have a list of free "
         "chunks at slice time t0.";

  if (VLOG_IS_ON(1)) {
    // Create a 2d vector where each row represents a slice time and each
    // column represents a free chunk at that slice time.
    std::vector<std::vector<Chunk>> time_by_chunks;
    for (int64_t i = 0; i < free_chunks_per_slice_time.size(); ++i) {
      std::vector<Chunk> chunks;
      for (const auto& free_chunk : free_chunks_per_slice_time[i]) {
        chunks.push_back(
            Chunk::FromOffsetEnd(free_chunk.first, free_chunk.second));
      }
      time_by_chunks.push_back(chunks);
    }

    LOG(INFO) << "Initial free space:\n"
              << RenderTimeByFreeChunks(time_by_chunks);
  }

  if (max_colocation_size_ < slice_size_sum_) {
    // If max_colocation_size was specified as -1 (or some other incorrect
    // value), set it to the sum of the real slices.
    max_colocation_size_ = slice_size_sum_;
  }

  // Build free_chunks_.
  //
  // Start by initializing FreeChunkRoots at LatestSliceTime().
  for (const auto& free_chunk_pair : free_chunks_per_slice_time.back()) {
    Chunk free_chunk =
        Chunk::FromOffsetEnd(free_chunk_pair.first, free_chunk_pair.second);
    if (free_chunk.size == 0) {
      continue;
    }
    CHECK_GT(free_chunk.size, 0);

    free_chunks_.insert(
        {free_chunk_pair.first, FreeChunkRoot(free_chunk, LatestSliceTime())});
  }
  // For slice times < LatestSliceTime(), slice the space of each root according
  // to when each subset of that root space is available.
  for (int64_t free_chunk_slice_time = LatestSliceTime() - 1;
       free_chunk_slice_time >= EarliestSliceTime(); --free_chunk_slice_time) {
    // Note, free_chunks_ and free_chunks_per_slice_time[] are sorted in
    // descending order of free chunk offsets. We simultaneously iterate through
    // the 2 data structures, increasing the iterator for whichever one points
    // to the greater chunk position.
    auto it = free_chunks_.begin();
    for (const auto& free_chunk_pair :
         free_chunks_per_slice_time[free_chunk_slice_time]) {
      Chunk free_chunk =
          Chunk::FromOffsetEnd(free_chunk_pair.first, free_chunk_pair.second);

      if (free_chunk.size == 0) {
        continue;
      }
      CHECK_GT(free_chunk.size, 0);

      // Increment it while all of free_chunk < all of it.
      for (; it != free_chunks_.end() &&
             free_chunk.chunk_end() - 1 < it->second.chunk.offset;
           ++it) {
      }

      if (it == free_chunks_.end()) {
        // free_chunk (and everything remaining in
        // free_chunks_per_slice_time[free_chunk_slice_time]) spatially come
        // before everything in free_chunks_.
        break;
      }

      // At this point, free_chunk and it overlap OR all of it < all of
      // free_chunk. For example, the following diagram illustrates the
      // relationship between the position of it and the possible positions for
      // free_chunk (fc below):
      //
      //           [---- it ----)
      //       [-fc-)..................................[-fc-)... ->

      // While free_chunk and it overlap, keep iterating it and updating
      // the root at it.

      // We restore it to 1 before its last value (in the loop) because at the
      // end of the loop it no longer overlaps with free_chunk, and it - 1
      // may overlap with the next free_chunk as well.
      auto previous_it = it;
      for (; it != free_chunks_.end() &&
             it->second.chunk.OverlapsWith(free_chunk);
           previous_it = it, ++it) {
        FreeChunkRoot& root = it->second;
        root.Update(free_chunk, free_chunk_slice_time);
      }
      it = previous_it;
    }
  }

  VLOG(2) << "Initial candidates:\n" << FreeChunksToAsciiArt();
  VLOG(2) << "SlicedAllocationFinder:\n" << ToString();
}

template <typename BufferType>
std::string GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedAllocationFinder::FreeChunksToAsciiArt() const {
  auto it = free_chunks_.begin();
  if (it == free_chunks_.end()) {
    return "no candidate data";
  }
  int64_t final_offset = it->second.chunk.chunk_end();

  if (LatestSliceTime() > kMaxRenderSliceTime ||
      final_offset > kMaxRenderOffset) {
    return "candidates too large to render";
  }

  std::vector<std::vector<Chunk>> time_by_chunks;
  for (int64_t i = EarliestSliceTime(); i <= LatestSliceTime(); ++i) {
    time_by_chunks.push_back({});
  }

  for (const auto& offset_root_pair : free_chunks_) {
    for (const auto& offset_piece_pair : offset_root_pair.second.pieces) {
      for (int64_t slice_time =
               offset_piece_pair.second.earliest_free_slice_time;
           slice_time <= LatestSliceTime(); ++slice_time) {
        time_by_chunks[slice_time].push_back(
            offset_piece_pair.second.dimensions);
      }
    }
  }

  return RenderTimeByFreeChunks(time_by_chunks);
}

template <typename BufferType>
std::string GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedAllocationFinder::ToString() const {
  std::vector<std::string> lines;

  lines.push_back(absl::StrCat("slices:              { ",
                               absl::StrJoin(sorted_slice_sizes_, ", "), " }"));
  lines.push_back(absl::StrCat("max_colocation_size: ", max_colocation_size_));
  lines.push_back(absl::StrCat("preferred_offset:    ", preferred_offset_));
  lines.push_back("free chunks:");
  int i = 0;
  for (auto it = free_chunks_.rbegin(); it != free_chunks_.rend(); ++it) {
    lines.push_back(absl::StrCat("  chunk ", i, ": ", it->second.ToString()));
    ++i;
  }

  return absl::StrJoin(lines, "\n");
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedAllocationFinder::ChunksSortedBySliceTime
GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedAllocationFinder::Find()
    const {
  // Check if we can place the fully allocated buffer at the preferred offset
  if (preferred_offset_ >= 0) {
    ChunksSortedBySliceTime chunks = FindForOffset(preferred_offset_);
    if (!chunks.empty()) {
      VLOG(1) << "SlicedAllocationFinder found chunks: "
              << "{ " << absl::StrJoin(chunks, ", ", absl::StreamFormatter())
              << " }";
      return chunks;
    }
  }

  // Find the smallest overall chunk that fits the allocation request
  std::vector<const FreeChunkRoot*> root_heap;
  root_heap.reserve(free_chunks_.size());
  for (auto it = free_chunks_.rbegin(); it != free_chunks_.rend(); ++it) {
    root_heap.push_back(&it->second);
  }
  auto heap_cmp = [](const FreeChunkRoot* lhs, const FreeChunkRoot* rhs) {
    if (lhs->chunk.size != rhs->chunk.size) {
      return lhs->chunk.size > rhs->chunk.size;
    }
    return lhs->chunk.offset > rhs->chunk.offset;
  };
  auto heap_next = [&]() -> const FreeChunkRoot* {
    if (root_heap.empty()) {
      return nullptr;
    }
    absl::c_pop_heap(root_heap, heap_cmp);
    const FreeChunkRoot* root = root_heap.back();
    root_heap.pop_back();
    return root;
  };
  absl::c_make_heap(root_heap, heap_cmp);
  // Each call to heap_next() gives us the next smallest root.
  for (const FreeChunkRoot* root = heap_next(); root != nullptr;
       root = heap_next()) {
    VLOG(3) << "SlicedAllocationFinder::Find() searching " << root->ToString();
    ChunksSortedBySliceTime chunks = FindInRoot(*root);
    if (!chunks.empty()) {
      VLOG(1) << "SlicedAllocationFinder found chunks: "
              << "{ " << absl::StrJoin(chunks, ", ", absl::StreamFormatter())
              << " }";
      return chunks;
    }
  }

  LOG(ERROR) << "We did not find a place for our sliced allocation. This "
                "should not happen because MSA operates on an infinitely "
                "sized heap.";
  return {};
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedAllocationFinder::ChunksSortedBySliceTime
GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedAllocationFinder::FindForOffset(int64_t offset) const {
  VLOG(3) << "SlicedAllocationFinder::FindForOffset() searching offset "
          << offset;
  auto it = free_chunks_.lower_bound(offset);
  if (it != free_chunks_.end()) {
    const FreeChunkRoot* root = &it->second;
    ChunksSortedBySliceTime chunks = FindInRoot(*root, offset);
    if (!chunks.empty()) {
      VLOG(3) << "SlicedAllocationFinder found chunks at " << offset << ": "
              << "{ " << absl::StrJoin(chunks, ", ", absl::StreamFormatter())
              << " }";
      return chunks;
    }
  }

  return {};
}

template <typename BufferType>
bool GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedAllocationFinder::
    DoesPermutationFit(absl::Span<const int64_t> permutation_of_slice_times,
                       const FreeChunkRoot& root, int64_t offset,
                       int64_t* min_next_offset) const {
  CHECK(min_next_offset != nullptr);
  auto vlog_prefix = [&]() {
    return absl::StrCat("SlicedAllocationFinder::DoesPermutationFit\n",
                        "  permutation of slice times: [ ",
                        absl::StrJoin(permutation_of_slice_times, ","), " ]\n",
                        "  offset: ", offset, "\n", "  root: ", root.ToString(),
                        "\n  -> ");
  };

  if (permutation_of_slice_times.size() != sorted_slice_sizes_.size()) {
    *min_next_offset = std::numeric_limits<int64_t>::max();
    VLOG(3) << vlog_prefix() << sorted_slice_sizes_.size()
            << " slices times expected in permutation. "
            << permutation_of_slice_times.size() << " specified.";
    return false;
  }
  if (offset >= root.chunk.chunk_end()) {
    *min_next_offset = std::numeric_limits<int64_t>::max();
    VLOG(3) << vlog_prefix() << "Free chunk root " << root.chunk.ToString()
            << " does not overlap with offset " << offset << ".";
    return false;
  }
  if (offset > root.chunk.chunk_end() - max_colocation_size_) {
    *min_next_offset = std::numeric_limits<int64_t>::max();
    VLOG(3) << vlog_prefix() << "Not enough space to fit entire allocation ["
            << offset << ", " << offset + max_colocation_size_
            << ") in free chunk root " << root.chunk.ToString();
    return false;
  }
  if (!is_offset_allowed_(offset)) {
    *min_next_offset = offset + alignment_;
    VLOG(3) << vlog_prefix()
            << "We are not permitted to place an allocation at offset "
            << offset << ".";
    return false;
  }

  auto piece_fwd_it = root.pieces.lower_bound(offset);
  if (piece_fwd_it == root.pieces.end()) {
    *min_next_offset = root.chunk.offset;
    VLOG(3) << vlog_prefix() << "Offset " << offset
            << " comes before free chunk root " << root.chunk.ToString();
    return false;
  }
  ++piece_fwd_it;
  auto piece_reverse_it = std::make_reverse_iterator(piece_fwd_it);
  auto at_pieces_end = [&](auto it) { return it == root.pieces.rend(); };
  size_t slice_index = 0;
  auto out_of_slices = [&](size_t index) { return index > LatestSliceTime(); };

  // Check to see if the slices will fit in pieces, starting at
  // piece_reverse_it.
  int64_t amount_of_current_slice_consumed = 0;
  int64_t current_offset = offset;
  while (!at_pieces_end(piece_reverse_it) && !out_of_slices(slice_index)) {
    int64_t current_slice_time = permutation_of_slice_times[slice_index];
    int64_t current_slice_size = sorted_slice_sizes_[slice_index];
    int64_t remaining_in_slice =
        current_slice_size - amount_of_current_slice_consumed;

    int64_t current_piece_time =
        piece_reverse_it->second.earliest_free_slice_time;
    int64_t remaining_in_piece =
        piece_reverse_it->second.dimensions.chunk_end() - current_offset;

    int64_t amount_to_consume =
        std::min(remaining_in_slice, remaining_in_piece);

    if (current_piece_time > current_slice_time) {
      // The current slice must be contiguous. If it hits a busy piece, shift
      // the base offset forward just enough so the start of this slice clears
      // the piece.
      int64_t current_slice_offset_from_start =
          (current_offset - amount_of_current_slice_consumed) - offset;
      *min_next_offset = piece_reverse_it->second.dimensions.chunk_end() -
                         current_slice_offset_from_start;
      VLOG(3) << vlog_prefix() << "At slice time t" << current_slice_time
              << ", slice " << slice_index << " does not fit at offset "
              << current_offset << " in root " << root.chunk.ToString();
      return false;
    }

    if (remaining_in_slice >= remaining_in_piece) {
      ++piece_reverse_it;
      amount_of_current_slice_consumed += amount_to_consume;
    }
    if (remaining_in_slice <= remaining_in_piece) {
      ++slice_index;
      amount_of_current_slice_consumed = 0;
    }

    current_offset += amount_to_consume;
  }

  if (!out_of_slices(slice_index)) {
    *min_next_offset = std::numeric_limits<int64_t>::max();
    VLOG(3) << vlog_prefix() << "Ran out of space in root "
            << root.chunk.ToString()
            << " to fit slice permutation; however, we should "
               "have caught such a condition earlier.";
    return false;
  }

  return true;
}

// Future opportunity: We don't have a specific way to prioritize 1 permutation
// or 1 offset over another. For example, it is likely better to place an
// allocation at the beginning or the end of a root, to minimize fragmentation.
// In the future, we may want to prioritize such considerations.
template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedAllocationFinder::ChunksSortedBySliceTime
GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedAllocationFinder::FindInRoot(
    const FreeChunkRoot& root,
    std::optional<int64_t> only_try_this_offset) const {
  int64_t first_offset = root.chunk.offset;
  int64_t last_end = root.chunk.chunk_end();
  if (only_try_this_offset.has_value()) {
    first_offset = *only_try_this_offset;
    last_end = *only_try_this_offset + max_colocation_size_;
    if (*only_try_this_offset % alignment_ != 0) {
      return {};
    }
  } else if (first_offset % alignment_ != 0) {
    first_offset = first_offset + (alignment_ - (first_offset % alignment_));
  }
  CHECK_EQ(first_offset % alignment_, 0);
  const int64_t max_valid_offset = last_end - max_colocation_size_;
  int64_t offset = first_offset;
  while (offset <= max_valid_offset) {
    int64_t next_offset = std::numeric_limits<int64_t>::max();
    for (slice_time_permutation_iterator_->Begin();
         !slice_time_permutation_iterator_->Done();
         slice_time_permutation_iterator_->Next()) {
      int64_t min_next_offset_for_permutation =
          std::numeric_limits<int64_t>::max();
      if (DoesPermutationFit(slice_time_permutation_iterator_->Get(), root,
                             offset, &min_next_offset_for_permutation)) {
        return PermutationToChunks(slice_time_permutation_iterator_->Get(),
                                   offset);
      }
      next_offset = std::min(next_offset, min_next_offset_for_permutation);
    }

    // Optimization: We can skip checking other offsets if the root
    // represents the same space at all slice times. In such a case, if we
    // don't fit at the first offset, we won't fit at any offset.
    // Also break if next_offset exceeds max_valid_offset (which avoids signed
    // integer overflow in RoundUpTo when next_offset is near INT64_MAX).
    if (root.pieces.size() == 1 || next_offset > max_valid_offset) {
      break;
    }

    offset = RoundUpTo(std::max(next_offset, offset + alignment_), alignment_);
  }

  return {};
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<
    BufferType>::SlicedAllocationFinder::ChunksSortedBySliceTime
GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedAllocationFinder::
    PermutationToChunks(absl::Span<const int64_t> permutation_of_slice_times,
                        int64_t offset) const {
  ChunksSortedBySliceTime chunks(permutation_of_slice_times.size() + 1,
                                 Chunk::FromOffsetSize(-1, 1));
  int64_t current_offset = offset;
  for (int64_t slice_index = 0; slice_index <= LatestSliceTime();
       ++slice_index) {
    int64_t size = sorted_slice_sizes_[slice_index];
    chunks[permutation_of_slice_times[slice_index]] =
        Chunk::FromOffsetSize(current_offset, size);
    current_offset += size;
  }
  chunks.back() = Chunk::FromOffsetSize(
      current_offset, max_colocation_size_ - (current_offset - offset));

  DCHECK(std::all_of(chunks.begin(), chunks.end(), [](const Chunk& chunk) {
    return chunk.offset >= 0 && chunk.size >= 0;
  }));

  return chunks;
}

template <typename BufferType>
absl::StatusOr<HeapSimulator::Result<BufferType>>
GlobalDecreasingSizeBestFitHeap<BufferType>::Finish() {
  std::vector<BufferInterval> sorted_buffer_intervals =
      GetSortedBufferIntervals();

  for (auto& buffer_interval : sorted_buffer_intervals) {
    if (!buffer_interval.need_allocation) {
      continue;
    }

    // This implementation of the heap algorithm does not have a notion of
    // maximum heap size, so it just commits.
    CommitChunkAndInterval(buffer_interval,
                           FindChunkCandidate(buffer_interval));
  }
  VLOG(1) << "result heap_size: " << result_.heap_size;
  Result result;
  result.heap_size = result_.heap_size;
  result.heap_results.push_back(result_);
  return result;
}

template <typename BufferType>
std::vector<
    typename GlobalDecreasingSizeBestFitHeap<BufferType>::BufferInterval>
GlobalDecreasingSizeBestFitHeap<BufferType>::GetSortedBufferIntervals() const {
  std::vector<BufferInterval> sorted_buffer_intervals;
  sorted_buffer_intervals.reserve(buffer_intervals_.size());
  for (auto& entry : buffer_intervals_) {
    sorted_buffer_intervals.push_back(entry.second);
  }

  // Precompute colocation time ranges for sorting.
  for (BufferInterval& interval : sorted_buffer_intervals) {
    interval.min_colocation_start_time = interval.start;
    interval.max_colocation_end_time = interval.end;
    // TODO(vedernikova): Optimize this using a Union-Find algorithm updated
    // during ShareWith() to incrementally track min/max times and sizes.
    // Using a sorted container in the following cycle instead of the hash set
    // would result in increasing time complexity for this function. After the
    // optimization is implemented, we can remove the NOLINTNEXTLINE below.
    // NOLINTNEXTLINE
    for (const BufferType* colocation : GetTransitiveColocations(interval)) {
      const BufferInterval& colocated_interval =
          buffer_intervals_.at(colocation);
      interval.min_colocation_start_time = std::min(
          interval.min_colocation_start_time, colocated_interval.start);
      interval.max_colocation_end_time =
          std::max(interval.max_colocation_end_time, colocated_interval.end);
    }
  }

  absl::c_sort(sorted_buffer_intervals, buffer_interval_compare_);

  return sorted_buffer_intervals;
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<BufferType>::Chunk
GlobalDecreasingSizeBestFitHeap<BufferType>::FindChunkCandidate(
    const GlobalDecreasingSizeBestFitHeap::BufferInterval& buffer_interval,
    int64_t preferred_offset) const {
  const SlicedBufferInterval sliced_buffer_interval =
      SlicedBufferInterval::CreateConstInterval(buffer_interval);
  std::vector<Chunk> chunks =
      FindChunkCandidates(sliced_buffer_interval, preferred_offset);
  CHECK_EQ(chunks.size(), 1);
  return chunks[0];
}

template <typename BufferType>
const std::vector<std::pair<int64_t, int64_t>>&
GlobalDecreasingSizeBestFitHeap<BufferType>::MakeFreeChunksList(
    const BufferInterval& buffer_interval, int64_t max_colocation_size) const {
  used_chunks_.clear();

  // Collect the memory occupied while the buffer or any of its colocations is
  // live. The gap filter below hides the zero width gap between two touching
  // chunks from every buffer of positive size, so merged ranges serve them;
  // a buffer without a positive size fits that gap and needs the chunks.
  auto collect_used_chunks = [&](int64_t start, int64_t end) {
    if (buffer_interval.size > 0) {
      interval_tree_.AppendOccupiedRangesOverlappingInTime(start, end,
                                                           &used_chunks_);
      return;
    }
    interval_tree_.ApplyToNodesOverlappingInTime(
        start, end, [&](const BufferIntervalTreeNode* node) {
          used_chunks_.push_back(node->chunk);
        });
  };
  collect_used_chunks(buffer_interval.start, buffer_interval.end);

  for (const BufferType* colocation :
       GetTransitiveColocations(buffer_interval)) {
    const BufferInterval& interval = buffer_intervals_.at(colocation);
    VLOG(1) << "  Alias size " << interval.size << ", start " << interval.start
            << ", end " << interval.end << " " << interval.buffer->ToString();
    collect_used_chunks(interval.start, interval.end);
  }

#if defined(PLATFORM_GOOGLE)
  // Sort used chunks by offset ascending using adaptive hybrid sort.
  AdaptiveHybridSortChunks(used_chunks_, radix_scratch_);
#else
  // Sort used chunks by offset ascending.
  std::sort(used_chunks_.begin(), used_chunks_.end(),
            [](const Chunk& a, const Chunk& b) { return a.offset < b.offset; });
#endif  // PLATFORM_GOOGLE

  free_chunks_list_.clear();
  if (used_chunks_.empty()) {
    free_chunks_list_.push_back({0, INT64_MAX});
    return free_chunks_list_;
  }

  // Merge overlapping used chunks and build free chunks in a single pass.
  // Track the start of the current free space candidate.
  int64_t current_free_chunk_start = 0;

  {
    const absl::Span<const Chunk> used_chunks = used_chunks_;
    int64_t current_offset = used_chunks[0].offset;
    int64_t current_end = used_chunks[0].chunk_end();
    for (size_t i = 1; i < used_chunks.size(); ++i) {
      const Chunk& curr = used_chunks[i];
      if (curr.offset < current_end) {
        current_end = std::max(current_end, curr.chunk_end());
      } else {
        // Emit free chunk before this disjoint used range.
        if (current_offset - current_free_chunk_start >= buffer_interval.size) {
          free_chunks_list_.push_back(
              {current_free_chunk_start, current_offset});
        }
        current_free_chunk_start = std::max(
            current_free_chunk_start, ComputeAlignedChunkEnd(current_end));
        current_offset = curr.offset;
        current_end = curr.chunk_end();
      }
    }
    // Emit free chunk before the last disjoint used range.
    if (current_offset - current_free_chunk_start >= buffer_interval.size) {
      free_chunks_list_.push_back({current_free_chunk_start, current_offset});
    }
    current_free_chunk_start =
        std::max(current_free_chunk_start, ComputeAlignedChunkEnd(current_end));
  }

  free_chunks_list_.push_back({current_free_chunk_start, INT64_MAX});

  return free_chunks_list_;
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<BufferType>::FreeChunks
GlobalDecreasingSizeBestFitHeap<BufferType>::MakeFreeChunks(
    const BufferInterval& buffer_interval, int64_t max_colocation_size) const {
  const std::vector<std::pair<int64_t, int64_t>>& free_chunks_list =
      MakeFreeChunksList(buffer_interval, max_colocation_size);
  return FreeChunks(free_chunks_list.rbegin(), free_chunks_list.rend());
}

template <typename BufferType>
int64_t GlobalDecreasingSizeBestFitHeap<BufferType>::
    FindLatestEndWithFreeChunkAtPreferredOffset(
        const BufferInterval& buffer_interval, int64_t preferred_offset) const {
  CHECK_GE(preferred_offset, 0);
  int64_t latest_end_with_free_chunk_at_preferred_offset = buffer_interval.end;

  interval_tree_.ApplyToSortedNodesOverlapping(
      buffer_interval.start, buffer_interval.end,
      [&](const BufferIntervalTreeNode* node) {
        const Chunk& used_chunk = node->chunk;
        if ((used_chunk.offset < preferred_offset &&
             preferred_offset <
                 ComputeAlignedChunkEnd(used_chunk.chunk_end())) ||
            (preferred_offset <= used_chunk.offset &&
             used_chunk.offset < preferred_offset + buffer_interval.size)) {
          // There is a chunk that intersects with the preferred location, then
          // stop the search.
          latest_end_with_free_chunk_at_preferred_offset = node->start - 1;
          return true;
        }
        return false;
      });

  return latest_end_with_free_chunk_at_preferred_offset;
}

template <typename BufferType>
std::vector<typename GlobalDecreasingSizeBestFitHeap<BufferType>::Chunk>
GlobalDecreasingSizeBestFitHeap<BufferType>::FindChunkCandidates(
    const SlicedBufferInterval& sliced_buffer_interval,
    int64_t preferred_offset) const {
  VLOG(1) << "Finding chunks for sliced buffer interval: "
          << sliced_buffer_interval.ToString();

  int64_t max_colocation_size =
      GetMaxColocationSize(sliced_buffer_interval.full_buffer_interval());
  if (sliced_buffer_interval.num_slices() == 1) {
    return FindUnslicedChunkCandidates(sliced_buffer_interval,
                                       max_colocation_size, preferred_offset);
  }
  auto chunks =
      CreateSlicedAllocationFinder(
          sliced_buffer_interval, max_colocation_size, preferred_offset,
          SliceTimePermutationIterator::CreateForNewAllocation(
              slice_time_permutation_iteration_type_,
              sliced_buffer_interval.inclusive_start_times()))
          .Find();
  return PostProcessFindChunkCandidatesResult(sliced_buffer_interval,
                                              std::move(chunks));
}

template <typename BufferType>
std::vector<typename GlobalDecreasingSizeBestFitHeap<BufferType>::Chunk>
GlobalDecreasingSizeBestFitHeap<BufferType>::FindUnslicedChunkCandidates(
    const SlicedBufferInterval& sliced_buffer_interval,
    int64_t max_colocation_size, int64_t preferred_offset) const {
  // For a single slice, SlicedAllocationFinder::Find() reduces to:
  //   1. If preferred_offset >= 0 and it is aligned, find the free chunk with
  //      the largest start <= preferred_offset; if
  //      [preferred_offset, preferred_offset + max_colocation_size) lies
  //      inside it, place at preferred_offset.
  //   2. Otherwise, among free chunks whose aligned start still fits
  //      max_colocation_size before the chunk end, pick the one with the
  //      smallest (size, start) and place at its aligned start.
  // (In SlicedAllocationFinder, each FreeChunkRoot holds a single
  // FreeChunkPiece for a single slice time, so FindInRoot only ever tries the
  // first aligned offset, and the single permutation {0} always satisfies its
  // piece time check.) Computing this directly from the merged free chunk list
  // skips the FreeChunks map, the finder's root map and its root heap, all
  // otherwise built per probe on the prefetch hot path. The last free chunk
  // extends to INT64_MAX, so a fit always exists.
  const std::vector<std::pair<int64_t, int64_t>>& free_chunks =
      MakeFreeChunksList(sliced_buffer_interval.IntervalForMakeFreeChunks(0),
                         max_colocation_size);
  CHECK(!free_chunks.empty());
  const int64_t slice_size =
      sliced_buffer_interval.SliceSizesSortedByOffset().front();
  std::vector<Chunk> result;

  auto compute_candidate = [&]() -> int64_t {
    if (preferred_offset >= 0 && preferred_offset % alignment_ == 0) {
      // Find the free chunk with the largest start <= preferred_offset.
      auto it = std::upper_bound(
          free_chunks.begin(), free_chunks.end(), preferred_offset,
          [](int64_t offset, const std::pair<int64_t, int64_t>& free_chunk) {
            return offset < free_chunk.first;
          });
      if (it != free_chunks.begin()) {
        const std::pair<int64_t, int64_t>& free_chunk = *std::prev(it);
        if (preferred_offset < free_chunk.second &&
            free_chunk.second - max_colocation_size >= preferred_offset) {
          return preferred_offset;
        }
      }
    }
    // Best fit: smallest (size, start) free chunk that fits
    // max_colocation_size at its aligned start.
    int64_t best_offset = -1;
    int64_t best_size = std::numeric_limits<int64_t>::max();
    for (const std::pair<int64_t, int64_t>& free_chunk : free_chunks) {
      int64_t aligned_start = free_chunk.first;
      if (aligned_start % alignment_ != 0) {
        aligned_start += alignment_ - (aligned_start % alignment_);
      }
      if (free_chunk.second - max_colocation_size < aligned_start) {
        continue;
      }
      int64_t size = free_chunk.second - free_chunk.first;
      // Note: best_offset < 0 must be checked explicitly because the final
      // free chunk extends to INT64_MAX, so its size can equal the best_size
      // sentinel.
      if (best_offset < 0 || size < best_size) {
        best_size = size;
        best_offset = aligned_start;
      }
    }
    return best_offset;
  };

  int64_t candidate_offset = compute_candidate();
  if (candidate_offset >= 0) {
    result.push_back(Chunk::FromOffsetSize(candidate_offset, slice_size));
  }

  return result;
}

template <typename BufferType>
int64_t GlobalDecreasingSizeBestFitHeap<BufferType>::GetMaxColocationSize(
    const BufferInterval& buffer_interval) const {
  int64_t max_colocation_size = buffer_interval.size;
  for (const BufferType* colocation :
       GetTransitiveColocations(buffer_interval)) {
    max_colocation_size =
        std::max(max_colocation_size, buffer_intervals_.at(colocation).size);
  }

  return max_colocation_size;
}

template <typename BufferType>
typename GlobalDecreasingSizeBestFitHeap<BufferType>::SlicedAllocationFinder
GlobalDecreasingSizeBestFitHeap<BufferType>::CreateSlicedAllocationFinder(
    const SlicedBufferInterval& sliced_interval, int64_t max_colocation_size,
    int64_t preferred_offset,
    std::unique_ptr<SliceTimePermutationIterator>
        slice_time_permutation_iterator,
    absl::AnyInvocable<bool(int64_t) const> is_offset_allowed) const {
  // Build up a list of free chunks for each slice time.
  std::vector<FreeChunks> free_chunks_per_slice_time;
  free_chunks_per_slice_time.reserve(sliced_interval.num_slices());
  for (int slice_time = 0; slice_time < sliced_interval.num_slices() - 1;
       ++slice_time) {
    // We don't need to account for colocation until the last slice time, in
    // which we've allocated all the slices. So we set max_colocation_size to
    // -1.
    free_chunks_per_slice_time.push_back(
        MakeFreeChunks(sliced_interval.IntervalForMakeFreeChunks(slice_time),
                       /*max_colocation_size=*/-1));
  }
  // We account for colocation size in the last slice time, where we've
  // allocated all the slices.
  free_chunks_per_slice_time.push_back(MakeFreeChunks(
      sliced_interval.IntervalForMakeFreeChunks(sliced_interval.num_slices() -
                                                1),
      max_colocation_size));

  return SlicedAllocationFinder(
      free_chunks_per_slice_time, sliced_interval.SliceSizesSortedByOffset(),
      max_colocation_size, preferred_offset, alignment_,
      std::move(slice_time_permutation_iterator), std::move(is_offset_allowed));
}

template <typename BufferType>
std::vector<typename GlobalDecreasingSizeBestFitHeap<BufferType>::Chunk>
GlobalDecreasingSizeBestFitHeap<BufferType>::
    PostProcessFindChunkCandidatesResult(
        const SlicedBufferInterval& sliced_interval,
        std::vector<Chunk> chunks) const {
  if (chunks.empty()) {
    return {};
  }
  CHECK_EQ(chunks.size(), sliced_interval.num_slices() + 1);
  // The extra chunk is to ensure that colocations of larger sizes can fit.
  // However, we don't need that extra space for the buffer for which we found
  // chunks.
  chunks.pop_back();

  return chunks;
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::CommitChunkOnly(
    const GlobalDecreasingSizeBestFitHeap<BufferType>::BufferInterval&
        buffer_interval,
    GlobalDecreasingSizeBestFitHeap<BufferType>::Chunk chunk) {
  CHECK_EQ(chunk.size, buffer_interval.size)
      << "Chunk size mismatch for buffer: "
      << buffer_interval.buffer->ToString();
  const int64_t max_colocation_size = GetMaxColocationSize(buffer_interval);
  Chunk max_size_chunk =
      Chunk::FromOffsetSize(chunk.offset, max_colocation_size);

  result_.heap_size = result_.UpdatedHeapSize(max_size_chunk);
  // NOLINTNEXTLINE
  for (auto colocation : GetTransitiveColocations(buffer_interval)) {
    AddToChunkMap(colocation, max_size_chunk);
  }

  AddToChunkMap(buffer_interval.buffer, max_size_chunk);
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::CommitChunkAndInterval(
    const GlobalDecreasingSizeBestFitHeap<BufferType>::BufferInterval&
        buffer_interval,
    GlobalDecreasingSizeBestFitHeap<BufferType>::Chunk chunk) {
  CommitChunkOnly(buffer_interval, chunk);
  const int64_t max_colocation_size = GetMaxColocationSize(buffer_interval);
  Chunk max_size_chunk =
      Chunk::FromOffsetSize(chunk.offset, max_colocation_size);
  interval_tree_.Add(buffer_interval.start, buffer_interval.end,
                     max_size_chunk);
  // NOLINTNEXTLINE
  for (auto colocation : GetTransitiveColocations(buffer_interval)) {
    auto colocation_interval = buffer_intervals_[colocation];
    interval_tree_.Add(colocation_interval.start, colocation_interval.end,
                       max_size_chunk);
  }
}

template <typename BufferType>
void GlobalDecreasingSizeBestFitHeap<BufferType>::AddToChunkMap(
    const BufferType* buffer, Chunk chunk) {
  const auto emplace_result = result_.chunk_map.emplace(buffer, chunk);
  DCHECK(emplace_result.second);
}

absl::StatusOr<HeapSimulator::Result<HloValue>>
ConstrainedGlobalDecreasingSizeBestFitHeap::Finish() {
  switch (packing_strategy_) {
    case kSpatial:
    case kTemporal:
    case kCustom:
    case kPhaseWindow:
    case kPhaseWindowEnd:
      return FinishBestOfSpatialTemporal();
    case kFastMerge:
      return FinishFastMerge();
    case kFastSplit:
      return FinishFastSplit();
    default:
      return absl::InternalError("Unknown heap algorithm type");
  }
}

absl::StatusOr<HeapSimulator::Result<HloValue>>
ConstrainedGlobalDecreasingSizeBestFitHeap::FinishBestOfSpatialTemporal() {
  std::vector<BufferInterval> original_sorted_buffers =
      GetSortedBufferIntervals();
  // Convert into std::list so that erase() is O(1).
  std::list<BufferInterval> sorted_buffer_intervals(
      original_sorted_buffers.begin(), original_sorted_buffers.end());

  // Use do-while here, because we need to create 1 heap in `multi_heap_result`
  // even if `sorted_buffer_intervals` is empty.
  Result multi_heap_result;
  do {
    AllocateBuffersInSingleHeap(sorted_buffer_intervals);

    // Collect the result from the currently processed heap and reset the heap
    // states.
    multi_heap_result.heap_size += result_.heap_size;
    multi_heap_result.heap_results.push_back(std::move(result_));
    result_ = {};
    interval_tree_.Clear();
  } while (!sorted_buffer_intervals.empty());

  VLOG(1) << "Number of heaps produced = "
          << multi_heap_result.heap_results.size();
  return multi_heap_result;
}

int64_t ConstrainedGlobalDecreasingSizeBestFitHeap::AllocateBuffersInSingleHeap(
    std::list<BufferInterval>& buffer_intervals_in_order) {
  int64_t max_end = 0;
  uint64_t heap_limit = size_limit_per_heap_;
  // Place buffers into the currently processed heap as many as possible.
  for (auto it = buffer_intervals_in_order.begin();
       it != buffer_intervals_in_order.end();) {
    if (!RequiresAllocation(*it)) {
      if (it->size == 0) {
        // Trivial 0-sized buffers don't need heap space but need a mapping.
        CommitChunkOnly(*it, Chunk::FromOffsetSize(0, 0));
      }
      it = buffer_intervals_in_order.erase(it);
      continue;
    }
    BufferInterval buffer_interval = *it;
    Chunk chunk_candidate = FindChunkCandidate(buffer_interval);
    const int64_t effective_size = GetMaxColocationSize(buffer_interval);
    const int64_t chunk_end = chunk_candidate.offset + effective_size;
    // A rounded up heap only takes buffers that need all of its limit.
    const bool fits_in_heap =
        chunk_end <= heap_limit && (heap_limit == size_limit_per_heap_ ||
                                    static_cast<uint64_t>(effective_size) >
                                        heap_limit - size_limit_per_heap_);
    // Alloc places 0 byte buffers into result_.chunk_map before Finish(), so
    // check chunk_map to keep oversized buffers out of that first heap.
    const bool is_empty_heap = result_.chunk_map.empty();
    if (fits_in_heap ||
        // Commit the chunk as long as the heap is empty. We do this because
        // we want the size constraint to be soft, meaning that results are
        // successfully generated even if there are some buffer sizes larger
        // than the given constraint size.
        is_empty_heap) {
      if (size_limit_per_heap_ > 0 && is_empty_heap && chunk_end > heap_limit) {
        heap_limit = RoundUpTo<uint64_t>(chunk_end, size_limit_per_heap_);
      }
      max_end = std::max(max_end, chunk_end);
      CommitChunkAndInterval(buffer_interval, chunk_candidate);
      it = buffer_intervals_in_order.erase(it);
      continue;
    }

    ++it;
  }
  return max_end;
}

absl::StatusOr<HeapSimulator::Result<HloValue>>
ConstrainedGlobalDecreasingSizeBestFitHeap::FinishFastMerge() {
  std::vector<BufferInterval> original_sorted_buffers =
      GetSortedBufferIntervals();

  std::list<BufferInterval> remaining_sorted_buffers(
      original_sorted_buffers.begin(), original_sorted_buffers.end());

  Result multi_heap_result;
  do {
    FreeChunksManager chunks_manager(
        [this](int64_t addr) { return ComputeAlignedChunkEnd(addr); });
    ABSL_RETURN_IF_ERROR(AllocateBuffersSortedByTimeInSingleHeap(
        remaining_sorted_buffers, chunks_manager));
    // Collect the result from the currently processed heap and reset the heap
    // states.
    multi_heap_result.heap_size += result_.heap_size;
    multi_heap_result.heap_results.push_back(std::move(result_));
    result_ = {};
    interval_tree_.Clear();
  } while (!remaining_sorted_buffers.empty());

  VLOG(1) << "Number of heaps produced = "
          << multi_heap_result.heap_results.size();
  return multi_heap_result;
}

absl::StatusOr<HeapSimulator::Result<HloValue>>
ConstrainedGlobalDecreasingSizeBestFitHeap::FinishFastSplit() {
  std::vector<BufferInterval> original_sorted_buffers =
      GetSortedBufferIntervals();

  // Split the buffers into two groups: those that will be scheduled using
  // an expensive pass and those that will be scheduled using a fast pass. The
  // fast pass only works for buffers without colocations.
  // To avoid using too much memory, we schedule the largest buffers without
  // colocations in the expensive pass.
  std::list<BufferInterval> remaining_expensive_pass_sorted_buffers;
  std::vector<BufferInterval> fast_pass_sorted_buffers;

  // Constant is chosen so that even if there are that many buffers, in the
  // worst-case (where the interval tree takes a quadratic time), the slow
  // pass should terminate within few seconds.
  const int64_t kMaxBuffersWithoutColocationsInExpensivePass = 500;
  int64_t buffers_without_colocations_in_expensive_pass = 0;
  for (const auto& buffer_interval : original_sorted_buffers) {
    if (!RequiresAllocation(buffer_interval)) {
      if (buffer_interval.size == 0) {
        // Trivial 0-sized buffers don't need heap space but need a mapping.
        CommitChunkOnly(buffer_interval, Chunk::FromOffsetSize(0, 0));
      }
      continue;
    }

    auto colocations = GetTransitiveColocations(buffer_interval);
    if (colocations.empty() &&
        buffers_without_colocations_in_expensive_pass >=
            kMaxBuffersWithoutColocationsInExpensivePass) {
      fast_pass_sorted_buffers.push_back(buffer_interval);
    } else {
      buffers_without_colocations_in_expensive_pass += colocations.empty();
      remaining_expensive_pass_sorted_buffers.push_back(buffer_interval);
    }
  }
  // The buffers of the fast pass need to be sorted by start time.
  absl::c_sort(fast_pass_sorted_buffers,
               GetColocationStartTimeBufferIntervalCompare());
  std::list<BufferInterval> remaining_fast_pass_sorted_buffers(
      fast_pass_sorted_buffers.begin(), fast_pass_sorted_buffers.end());

  Result multi_heap_result;
  do {
    FreeChunksManager chunks_manager(
        [this](int64_t addr) { return ComputeAlignedChunkEnd(addr); });

    // First phase: process the buffers without colocations.
    int64_t max_end_in_phase_one =
        AllocateBuffersInSingleHeap(remaining_expensive_pass_sorted_buffers);

    // Pessimistically occupy everything used in the first phase.
    chunks_manager.Allocate(0, max_end_in_phase_one);

    // Second phase: process the rest of the buffers.
    ABSL_RETURN_IF_ERROR(AllocateBuffersSortedByTimeInSingleHeap(
        remaining_fast_pass_sorted_buffers, chunks_manager));

    // Collect the result from the currently processed heap and reset the heap
    // states.
    multi_heap_result.heap_size += result_.heap_size;
    multi_heap_result.heap_results.push_back(std::move(result_));
    result_ = {};
    interval_tree_.Clear();
  } while (!remaining_expensive_pass_sorted_buffers.empty() ||
           !remaining_fast_pass_sorted_buffers.empty());

  VLOG(1) << "Number of heaps produced = "
          << multi_heap_result.heap_results.size();
  return multi_heap_result;
}

bool ConstrainedGlobalDecreasingSizeBestFitHeap::RequiresAllocation(
    const BufferInterval& buffer_interval) const {
  if (!buffer_interval.need_allocation || buffer_interval.size == 0) {
    // Trivial allocations (size 0) are handled at call sites.
    return false;
  }
  if (buffer_interval.size > size_limit_per_heap_) {
    LOG(WARNING) << "Alloc buffer size " << buffer_interval.size
                 << " larger than the per-heap size limit "
                 << size_limit_per_heap_;
  }
  return true;
}

absl::Status ConstrainedGlobalDecreasingSizeBestFitHeap::
    AllocateBuffersSortedByTimeInSingleHeap(
        std::list<BufferInterval>& buffer_intervals_in_order,
        FreeChunksManager& chunks_manager) {
  struct ChunkToErase {
    int64_t when;
    FreeChunksManager::MemoryChunk chunk;

    bool operator<(const ChunkToErase& other) const {
      return std::forward_as_tuple(when, chunk.offset()) <
             std::forward_as_tuple(other.when, other.chunk.offset());
    }
  };
  // Keeps track of memory chunks that are in use and when they should be
  // freed.
  absl::btree_set<ChunkToErase> chunks_to_remove;
  // This loop iterates through buffer intervals in increasing order of start
  // times and allocates them in the current heap. Before allocating each
  // buffer, it checks for any memory chunks that can be freed because their
  // liveness has ended, making more memory available. If a buffer interval fits
  // within heap limits, it's allocated and removed from
  // 'buffer_intervals_in_order'; otherwise, it's skipped to be allocated in a
  // subsequent heap.
  for (auto it = buffer_intervals_in_order.begin();
       it != buffer_intervals_in_order.end();) {
    BufferInterval buffer_interval = *it;
    if (!RequiresAllocation(buffer_interval)) {
      if (buffer_interval.size == 0) {
        // Trivial 0-sized buffers don't need heap space but need a mapping.
        CommitChunkOnly(buffer_interval, Chunk::FromOffsetSize(0, 0));
      }
      it = buffer_intervals_in_order.erase(it);
      continue;
    }

    int64_t colocation_size = GetMaxColocationSize(buffer_interval);
    int64_t min_time = buffer_interval.min_colocation_start_time;
    int64_t max_time = buffer_interval.max_colocation_end_time;

    // Remove chunks that are no longer valid.
    while (!chunks_to_remove.empty() &&
           chunks_to_remove.begin()->when <= min_time) {
      chunks_manager.Deallocate(chunks_to_remove.begin()->chunk.offset(),
                                chunks_to_remove.begin()->chunk.end());
      chunks_to_remove.erase(chunks_to_remove.begin());
    }

    // Find the smallest available free chunk that is large enough to hold this
    // colocation block.
    std::optional<FreeChunksManager::MemoryChunk> memory_chunk_opt =
        chunks_manager.FindJustLargeEnough(colocation_size);
    CHECK(memory_chunk_opt.has_value())
        << "Could not find a free memory chunk to fit allocation of size "
        << colocation_size
        << ". This should not happen because FreeChunksManager operates on an "
           "infinitely sized heap.";
    FreeChunksManager::MemoryChunk memory_chunk = *memory_chunk_opt;
    CHECK(memory_chunk.end() - memory_chunk.aligned_chunk_offset() >=
          colocation_size);
    auto chunk_end = memory_chunk.aligned_chunk_offset() + colocation_size;
    CHECK_LE(chunk_end, memory_chunk.end());
    FreeChunksManager::MemoryChunk new_memory_chunk(
        memory_chunk.offset(), chunk_end, memory_chunk.aligned_chunk_offset(),
        memory_chunk.id());
    if (new_memory_chunk.end() <= size_limit_per_heap_ ||
        // Commit the chunk as long as the heap is empty. We do this because
        // we want the size constraint to be soft, meaning that results are
        // successfully generated even if there are some buffer sizes larger
        // than the given constraint size.
        result_.heap_size == 0) {
      Chunk chunk_candidate = Chunk::FromOffsetEnd(
          new_memory_chunk.aligned_chunk_offset(), new_memory_chunk.end());
      chunks_manager.Allocate(new_memory_chunk.offset(),
                              new_memory_chunk.end());
      // This chunk will be removed at the end of the buffer interval's live
      // range.
      chunks_to_remove.insert({max_time, new_memory_chunk});
      CommitChunkOnly(buffer_interval, chunk_candidate);
      it = buffer_intervals_in_order.erase(it);
      continue;
    }

    ++it;
  }
  return absl::OkStatus();
}

template <typename BufferType>
absl::StatusOr<HeapSimulator::Result<BufferType>>
ChooseBestHeapAlgorithm<BufferType>::Finish() {
  DCHECK(!algorithms_.empty());
  std::vector<Result> results(algorithms_.size());
  int64_t min_size = INT64_MAX;
  int min_size_index = -1;
  for (int i = 0; i < algorithms_.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(results[i], algorithms_[i]->Finish());
    if (results[i].heap_size < min_size) {
      min_size = results[i].heap_size;
      min_size_index = i;
    }
  }

  DCHECK_GE(min_size_index, 0);
  return results[min_size_index];
}

BreadthFirstMidpointIterator::BreadthFirstMidpointIterator(int start, int end)
    : initial_work_item_({start, end}) {
  Begin();
}

int BreadthFirstMidpointIterator::value() const {
  CHECK(value_.has_value());
  return *value_;
}

void BreadthFirstMidpointIterator::Begin() {
  work_items_.clear();
  value_ = std::nullopt;

  work_items_.push_back(initial_work_item_);
  Next();
}

void BreadthFirstMidpointIterator::Next() {
  if (work_items_.empty()) {
    value_ = std::nullopt;
    return;
  }

  WorkItem work_item = work_items_.front();
  work_items_.pop_front();
  if (work_item.start > work_item.end) {
    value_ = std::nullopt;
    return;
  }
  int midpoint = CeilOfRatio(work_item.start + work_item.end, 2);
  value_ = midpoint;
  if (work_item.start < midpoint) {
    work_items_.push_back({work_item.start, midpoint - 1});
  }
  if (work_item.end > midpoint) {
    work_items_.push_back({midpoint + 1, work_item.end});
  }
}

template class GlobalDecreasingSizeBestFitHeap<HloValue>;
template class GlobalDecreasingSizeBestFitHeap<AllocationBlock>;
template class ChooseBestHeapAlgorithm<HloValue>;

}  // namespace xla
