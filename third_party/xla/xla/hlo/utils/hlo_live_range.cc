/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/hlo/utils/hlo_live_range.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/dfs_hlo_visitor.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/utils/hlo_stack_trace.h"
#include "xla/service/buffer_value.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_value.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {
/*static*/
absl::StatusOr<std::unique_ptr<HloLiveRange>> HloLiveRange::Run(
    const HloSchedule& schedule, const HloAliasAnalysis& alias_analysis,
    const HloComputation* computation, bool module_scoped_analysis,
    absl::flat_hash_set<absl::string_view> execution_threads) {
  std::unique_ptr<HloLiveRange> hlo_live_range(
      new HloLiveRange(schedule, alias_analysis, module_scoped_analysis,
                       std::move(execution_threads)));
  ABSL_RETURN_IF_ERROR(hlo_live_range->FlattenSchedule(*computation));
  hlo_live_range->CalculateBufferStartEndMap();
  hlo_live_range->NormalizeAliasedBuffers();
  return hlo_live_range;
}

/*static*/
std::vector<const HloValue*> HloLiveRange::GetValuesDefined(
    const HloInstruction* instruction, const HloDataflowAnalysis& dataflow) {
  std::vector<const HloValue*> values;
  const auto& value_set_tree = dataflow.GetInstructionValueSet(instruction);
  for (const auto& entry : value_set_tree) {
    if (dataflow.ValueIsDefinedAt(instruction, entry.first)) {
      values.push_back(&dataflow.GetValueDefinedAt(instruction, entry.first));
    }
  }
  return values;
}

/*static*/
std::vector<const HloBuffer*> HloLiveRange::GetBuffersDefined(
    const HloInstruction* instruction, const HloAliasAnalysis& alias_analysis) {
  std::vector<const HloBuffer*> buffers;
  absl::flat_hash_set<const HloBuffer*> seen;
  for (const HloValue* value :
       GetValuesDefined(instruction, alias_analysis.dataflow_analysis())) {
    const HloBuffer* buffer = &alias_analysis.GetBufferContainingValue(*value);
    if (seen.insert(buffer).second) {
      buffers.push_back(buffer);
    }
  }
  return buffers;
}

/*static*/
int64_t HloLiveRange::GetBytesDefined(
    const HloInstruction* instruction, const HloAliasAnalysis& alias_analysis,
    const BufferValue::SizeFunction& size_fn) {
  if (instruction->opcode() == HloOpcode::kParameter) {
    return 0;
  }
  int64_t bytes = 0;
  for (const HloBuffer* buffer :
       GetBuffersDefined(instruction, alias_analysis)) {
    if (buffer->IsHeapPressureImpacting()) {
      bytes += buffer->ComputeSize(size_fn);
    }
  }
  return bytes;
}

/*static*/
std::vector<const HloBuffer*> HloLiveRange::GetBuffersUsed(
    const HloInstruction* instruction, const HloAliasAnalysis& alias_analysis) {
  std::vector<const HloBuffer*> buffers;
  absl::flat_hash_set<const HloBuffer*> seen;
  const auto& dataflow = alias_analysis.dataflow_analysis();
  for (const HloInstruction* operand : instruction->operands()) {
    HloValueSet value_set = dataflow.GetFlattenedValueSet(operand);
    for (const HloValue* value : value_set.values()) {
      const HloBuffer* buffer =
          &alias_analysis.GetBufferContainingValue(*value);
      if (seen.insert(buffer).second) {
        buffers.push_back(buffer);
      }
    }
  }
  return buffers;
}

/*static*/
int32_t HloLiveRange::GetTotalUsers(const HloBuffer& buffer,
                                    const HloComputation* computation) {
  int32_t total = 0;
  for (const HloValue* value : buffer.values()) {
    for (const HloUse& use : value->GetUses()) {
      if (computation == nullptr || use.instruction->parent() == computation) {
        ++total;
      }
    }
  }
  return total;
}

/*static*/
int64_t HloLiveRange::GetParameterBytesAtStart(
    const HloComputation& computation, const HloAliasAnalysis& alias_analysis,
    const BufferValue::SizeFunction& size_fn) {
  int64_t bytes = 0;
  absl::flat_hash_set<const HloBuffer*> seen;
  for (const HloInstruction* param : computation.parameter_instructions()) {
    for (const HloBuffer* buffer : GetBuffersDefined(param, alias_analysis)) {
      if (seen.insert(buffer).second && buffer->IsHeapPressureImpacting()) {
        bytes += buffer->ComputeSize(size_fn);
      }
    }
  }
  return bytes;
}

/*static*/
bool HloLiveRange::BufferLivesOut(const HloBuffer& buffer,
                                  const HloAliasAnalysis& alias_analysis,
                                  const HloComputation* computation) {
  if (alias_analysis.BufferLivesOut(buffer)) {
    return true;
  }
  if (computation != nullptr) {
    for (const HloValue* value : buffer.values()) {
      for (const HloUse& use : value->GetUses()) {
        if (use.instruction->parent() != computation) {
          return true;
        }
      }
    }
  }
  return false;
}

void HloLiveRange::NormalizeAliasedBuffers() {
  absl::flat_hash_map<HloBuffer::Id,
                      std::vector<std::pair<LiveRangeBounds*, HloValue::Id>>>
      live_ranges_by_buffer;
  for (auto& entry : buffer_live_ranges_) {
    const HloValue& value = *entry.first;
    const HloBuffer& buffer = alias_analysis_.GetBufferContainingValue(value);
    live_ranges_by_buffer[buffer.id()].push_back({&entry.second, value.id()});
  }

  for (auto& entry : live_ranges_by_buffer) {
    auto& aliased_live_ranges = entry.second;
    absl::c_sort(
        aliased_live_ranges,
        [](std::pair<const LiveRangeBounds*, HloValue::Id> a,
           std::pair<const LiveRangeBounds*, HloValue::Id> b) {
          return std::forward_as_tuple(a.first->start, a.first->end, a.second) <
                 std::forward_as_tuple(b.first->start, b.first->end, b.second);
        });

    for (int64_t i = 0; i + 1 < aliased_live_ranges.size(); ++i) {
      LiveRangeBounds& live_range1 = *aliased_live_ranges[i].first;
      LiveRangeBounds& live_range2 = *aliased_live_ranges[i + 1].first;
      live_range2.end = std::max(live_range1.end, live_range2.end);
      live_range1.end = std::min(live_range1.end, live_range2.start);
    }
  }
}

// FlattenSchedule walks through the computation and tracks down the ordinal
// number of each instruction in the schedule.
absl::Status HloLiveRange::FlattenSchedule(
    const HloComputation& computation, const HloComputation* async_context) {
  if (!HloInstruction::IsThreadIncluded(computation.execution_thread(),
                                        execution_threads_)) {
    return absl::OkStatus();
  }
  auto it = schedule_.sequences().find(computation.unique_id());
  if (it == schedule_.sequences().end()) {
    total_order_scheduled_ = false;
    return absl::OkStatus();
  }

  // Check if we've already processed this computation.
  if (computation_span_times_.contains(&computation)) {
    return absl::OkStatus();
  }

  // Mark this computation into the async context, if available.
  if (async_context != nullptr) {
    computations_in_async_context_[&computation] = async_context;
  }

  LogicalTime start_time = flattened_instruction_sequence_.size();

  const HloInstructionSequence& instruction_sequence = it->second;
  for (HloInstruction* instruction : instruction_sequence.instructions()) {
    if (module_scoped_analysis_) {
      // Recurse into sub computations if running with module scoped analysis
      // mode.
      if (instruction->opcode() == HloOpcode::kCall ||
          instruction->opcode() == HloOpcode::kConditional) {
        for (const HloComputation* called_computation :
             instruction->called_computations()) {
          ABSL_RETURN_IF_ERROR(FlattenSchedule(*called_computation, async_context));
        }
      } else if (instruction->IsAsynchronous()) {
        // For async operations, the async wrapped computation is flattened
        // before the first async instruction that has its operands and output
        // fully bound.
        ABSL_ASSIGN_OR_RETURN(
            const bool is_first_fully_bound,
            hlo_instruction_utils::async::IsFirstFullyBound(instruction));
        if (is_first_fully_bound) {
          const HloComputation* called_computation =
              instruction->async_wrapped_computation();
          ABSL_RETURN_IF_ERROR(
              FlattenSchedule(*called_computation, called_computation));
        }
      } else if (instruction->opcode() == HloOpcode::kWhile) {
        // Order of flattening matters here: for while loops, the condition
        // must be flattened first, then the body.
        ABSL_RETURN_IF_ERROR(
            FlattenSchedule(*instruction->while_condition(), async_context));
        ABSL_RETURN_IF_ERROR(
            FlattenSchedule(*instruction->while_body(), async_context));
      }
    }

    LogicalTime time = flattened_instruction_sequence_.size();
    CHECK(instruction_schedule_.insert({instruction, time}).second);
    flattened_instruction_sequence_.push_back(instruction);
  }

  LogicalTime end_time = flattened_instruction_sequence_.size();
  computation_span_times_[&computation] = {start_time, end_time};
  return absl::OkStatus();
}

std::pair<HloLiveRange::LogicalTime, HloPosition>
HloLiveRange::ComputeValueLiveRangeEnd(
    const HloValue& value,
    HloLiveRange::LogicalTime defining_instruction_end_time) const {
  LogicalTime end_time = defining_instruction_end_time;
  const HloPosition* end_position = &value.defining_position();
  // Loop over the non-defining positions to find the final one.
  for (const HloPosition& position :
       absl::Span<const HloPosition>(value.positions()).subspan(1)) {
    const HloInstruction* position_inst = position.instruction;
    LogicalTime position_time;
    if (position_inst->IsRoot()) {  // See comment above.
      auto it = computation_span_times_.find(position_inst->parent());
      if (it == computation_span_times_.end()) {
        continue;
      }
      position_time = it->second.end;
    } else {
      auto it = instruction_schedule_.find(position_inst);
      if (it == instruction_schedule_.end()) {
        continue;
      }
      position_time = it->second;
    }

    if (position_time > end_time) {
      end_time = position_time;
      end_position = &position;
    }
  }
  return {end_time, *end_position};
}

HloLiveRange::LogicalTime HloLiveRange::GetLastUsageTime(
    const HloValue& value) const {
  LogicalTime end_time = -1;
  for (const HloUse& use : value.GetUses()) {
    const HloInstruction* used = use.instruction;

    // In module scoped mode when all call operations are flattened ignore uses
    // by call operation itself, and rely on the last usage time inferred from
    // the operations in the called computation.
    if (module_scoped_analysis_ && used->opcode() == HloOpcode::kCall) {
      if (computation_span_times_.contains(used->to_apply())) {
        continue;
      }
    }

    // As an optimization, we deem a while's init value's live range ends as
    // soon as the loop body starts. This optimization is only applicable in
    // module scoped mode.
    if (module_scoped_analysis_ && used->opcode() == HloOpcode::kWhile) {
      if (computation_span_times_.contains(used->while_body())) {
        // The current live range is at the end of the while, move it to
        // the beginning of the body.
        used = used->while_body()->parameter_instruction(0);
        VLOG(1) << "Moved value " << value.ToShortString()
                << " to while param: " << used->ToString();
      }
    }

    // It's possible that we didn't track the instruction `used`. This
    // happens when we do computation scope (versus module scope) heap
    // simulation and the used instruction is outside of the computation
    // being simulated.
    auto it = instruction_schedule_.find(used);
    if (it != instruction_schedule_.end()) {
      end_time = std::max(end_time, it->second);
    }
  }
  return end_time;
}

namespace {

// Returns true if `position` is an output subshape `{1, ...}` on an
// async-start or async-update instruction.
bool IsAsyncOutputPosition(const HloPosition& position) {
  const HloOpcode opcode = position.instruction->opcode();
  return (opcode == HloOpcode::kAsyncStart ||
          opcode == HloOpcode::kAsyncUpdate) &&
         !position.index.empty() && position.index.front() == 1;
}

}  // namespace

absl::flat_hash_map<const HloComputation*, HloLiveRange::AsyncComputationBounds>
HloLiveRange::BuildAsyncComputationBounds() const {
  // Computes a conservative `[earliest_first_fully_bound, latest_async_done]`
  // window across all async callers of `async_context`. When an async-wrapped
  // computation is shared by multiple callers, FlattenSchedule inlines it once
  // at the earliest caller and shares one HloValue per inner instruction;
  // spanning [min_start, max_end] keeps inner buffers safely live across all
  // launches (even across gaps between launches) until FlattenCallGraph clones
  // callees for tighter per-callsite lifetimes. Cached per unique
  // `async_context` because nested callees share the same entry.
  auto compute_context_bounds =
      [this](const HloComputation* async_context) -> AsyncComputationBounds {
    AsyncComputationBounds ctx;
    for (const HloInstruction* caller : async_context->caller_instructions()) {
      if (!caller->IsAsynchronous()) {
        continue;
      }
      // Extend the async window to `async-done` (if present and scheduled) so
      // inner buffers stay live for the full async execution duration.
      if (const HloInstruction* async_done = caller->async_chain_done();
          async_done != nullptr) {
        if (auto done_it = instruction_schedule_.find(async_done);
            done_it != instruction_schedule_.end()) {
          ctx.end_time =
              std::max(done_it->second, ctx.end_time.value_or(done_it->second));
        }
      }
      // FlattenSchedule inlines the async computation once, right before the
      // earliest first-fully-bound caller; take the minimum across callers so
      // shared callees stay deterministic.
      absl::StatusOr<bool> is_first_fully_bound =
          hlo_instruction_utils::async::IsFirstFullyBound(caller);
      if (!is_first_fully_bound.ok() || !*is_first_fully_bound) {
        continue;
      }
      if (auto caller_it = instruction_schedule_.find(caller);
          caller_it != instruction_schedule_.end()) {
        ctx.start_time = std::min(caller_it->second,
                                  ctx.start_time.value_or(caller_it->second));
      }
    }
    return ctx;
  };

  absl::flat_hash_map<const HloComputation*, AsyncComputationBounds>
      context_bounds;
  absl::flat_hash_map<const HloComputation*, AsyncComputationBounds> bounds;
  bounds.reserve(computations_in_async_context_.size());
  std::vector<std::pair<const HloComputation*, const HloComputation*>>
      async_computations(computations_in_async_context_.begin(),
                         computations_in_async_context_.end());
  absl::c_sort(async_computations, [](const auto& lhs, const auto& rhs) {
    return lhs.first->unique_id() < rhs.first->unique_id();
  });
  for (const auto& [computation, async_context] : async_computations) {
    auto [ctx_it, inserted] = context_bounds.try_emplace(async_context);
    if (inserted) {
      ctx_it->second = compute_context_bounds(async_context);
    }
    const AsyncComputationBounds& ctx = ctx_it->second;
    const LogicalTime computation_end =
        computation_span_times_.at(computation).end;
    const LogicalTime end_time = ctx.end_time.has_value()
                                     ? std::max(computation_end, *ctx.end_time)
                                     : computation_end;
    // Only the async-wrapped computation itself (not computations reached
    // transitively through a nested kCall/kConditional/kWhile inside it)
    // tightens its start_time to the first-fully-bound caller. Cap by end_time
    // so a late-binding caller without a scheduled async-done never pushes
    // start past end.
    const std::optional<LogicalTime> start_time =
        computation == async_context && ctx.start_time.has_value()
            ? std::optional<LogicalTime>(std::min(*ctx.start_time, end_time))
            : std::nullopt;
    bounds.emplace(computation, AsyncComputationBounds{start_time, end_time});
  }
  return bounds;
}

HloLiveRange::LogicalTime HloLiveRange::ComputeValueStartTime(
    const HloValue& value,
    const absl::flat_hash_map<const HloComputation*, AsyncComputationBounds>&
        async_bounds) const {
  // Anchor `start_time` at `defining_position()` rather than taking the
  // minimum over all `value.positions()`: non-defining `kParameter` positions
  // in shared or nested callees can be flattened earlier than the argument's
  // actual definition. Parameters start at the computation's beginning so
  // instructions scheduled before the parameter cannot clobber its buffer.
  const HloPosition& defining_pos = value.defining_position();
  const HloComputation* def_comp = defining_pos.instruction->parent();
  LogicalTime start_time =
      defining_pos.instruction->opcode() == HloOpcode::kParameter
          ? computation_span_times_.at(def_comp).start
          : instruction_schedule_.at(defining_pos.instruction);

  auto async_it = async_bounds.find(def_comp);
  if (async_it == async_bounds.end()) {
    return start_time;
  }
  if (async_it->second.start_time.has_value()) {
    start_time = *async_it->second.start_time;
  }

  // An early-bound async output already occupies subshape {1, ...}
  // on kAsyncStart (or an earlier kAsyncUpdate) even when FlattenSchedule
  // defers inlining the async body until a later first-fully-bound
  // kAsyncUpdate.  Without clamping, BufferAssigner treats the output buffer
  // as dead during [async-start, async-update) and can alias it with ops
  // in between.
  for (const HloPosition& position :
       absl::Span<const HloPosition>(value.positions()).subspan(1)) {
    if (!IsAsyncOutputPosition(position)) {
      continue;
    }
    if (auto pos_it = instruction_schedule_.find(position.instruction);
        pos_it != instruction_schedule_.end()) {
      start_time = std::min(start_time, pos_it->second);
    }
  }
  return start_time;
}

std::pair<HloLiveRange::LogicalTime, HloPosition>
HloLiveRange::ComputeValueEndTimeAndPosition(
    const HloInstruction& instruction, const HloValue& value,
    LogicalTime definition_end_time) const {
  auto [end_time, end_position] =
      ComputeValueLiveRangeEnd(value, definition_end_time);
  const HloComputation* computation = instruction.parent();
  const HloModule& module = *computation->parent();
  // Readonly entry parameters (parameters that don't alias) live across the
  // whole computation.
  if (instruction.opcode() == HloOpcode::kParameter &&
      computation == module.entry_computation() &&
      !module.input_output_alias_config().ParameterHasAlias(
          instruction.parameter_number(), value.index())) {
    end_time = schedule_end_time();
  } else {
    end_time = std::max(end_time, GetLastUsageTime(value));
  }
  return {end_time, end_position};
}

void HloLiveRange::CalculateBufferStartEndMap() {
  const absl::flat_hash_map<const HloComputation*, AsyncComputationBounds>
      async_bounds = BuildAsyncComputationBounds();
  for (LogicalTime schedule_time = 0;
       schedule_time < flattened_instruction_sequence_.size();
       ++schedule_time) {
    const HloInstruction& instruction =
        *flattened_instruction_sequence_.instructions()[schedule_time];
    const HloComputation* computation = instruction.parent();

    // Root instructions live out to the end of their computation; instructions
    // inside an async context stay live at least through `async-done`.
    LogicalTime definition_end_time =
        instruction.IsRoot() ? computation_span_times_.at(computation).end
                             : schedule_time;
    if (auto async_it = async_bounds.find(computation);
        async_it != async_bounds.end() &&
        async_it->second.end_time.has_value()) {
      definition_end_time =
          std::max(definition_end_time, *async_it->second.end_time);
    }

    for (const HloValue* value :
         GetValuesDefined(&instruction, alias_analysis_.dataflow_analysis())) {
      const LogicalTime start_time =
          ComputeValueStartTime(*value, async_bounds);
      auto [end_time, end_position] = ComputeValueEndTimeAndPosition(
          instruction, *value, definition_end_time);
      CHECK_LE(start_time, end_time) << instruction.ToString();
      CHECK(buffer_live_ranges_
                .insert({value,
                         LiveRangeBounds{start_time, end_time, end_position}})
                .second);
    }
  }
}

int64_t HloLiveRange::ComputePeakMemoryMoment() const {
  std::vector<std::tuple<int64_t /*time*/, bool /*is_end*/, const HloValue*>>
      events;
  for (const HloValue* value : alias_analysis_.dataflow_analysis().values()) {
    auto it = buffer_live_ranges_.find(value);
    if (it != buffer_live_ranges_.end()) {
      events.emplace_back(it->second.start, false, value);
      events.emplace_back(it->second.end + 1, true, value);
    }
  }
  std::sort(events.begin(), events.end());

  int64_t memory_usage = 0;
  int64_t peak_usage = 0;
  std::optional<int64_t> peak_time;
  for (const auto& event : events) {
    int64_t time;
    bool is_end;
    const HloValue* value;
    std::tie(time, is_end, value) = event;
    const Shape& shape = value->instruction()->shape();
    if (shape.is_unbounded_dynamic()) {
      return -1;
    }
    auto buffer_size = ShapeUtil::ByteSizeOf(shape, 8);
    if (is_end) {
      memory_usage -= buffer_size;
    } else {
      memory_usage += buffer_size;
    }
    if (peak_usage < memory_usage) {
      peak_usage = memory_usage;
      peak_time = time;
    }
  }
  return peak_time.value_or(0);
}

std::string HloLiveRange::ToString() const {
  std::string output;
  absl::StrAppendFormat(&output, "HloLiveRange (max %d):\n",
                        schedule_end_time());
  absl::StrAppendFormat(&output, "  InstructionSequence:\n");
  auto& instructions = flattened_instruction_sequence().instructions();
  for (int64_t i = 0; i < instructions.size(); ++i) {
    absl::StrAppendFormat(&output, "    %d:%s\n", i, instructions[i]->name());
  }

  absl::StrAppendFormat(&output, "  BufferLiveRange:\n");

  for (const HloValue* value : alias_analysis_.dataflow_analysis().values()) {
    auto it = buffer_live_ranges_.find(value);
    if (it != buffer_live_ranges_.end()) {
      absl::StrAppendFormat(
          &output, "    %s%s:%d-%d\n", value->instruction()->name(),
          value->index().ToString(), it->second.start, it->second.end);
    }
  }

  int64_t peak_moment = ComputePeakMemoryMoment();

  if (peak_moment < 0) {
    absl::StrAppend(&output,
                    "  Peak memory could not be determined due to unbounded "
                    "dynamic shape.\n");
    return output;
  }

  absl::StrAppendFormat(&output, "  Live ranges at %lld (peak):\n",
                        peak_moment);

  std::vector<std::pair<int64_t, const HloValue*>> sized_buffers;
  for (const HloValue* value : alias_analysis_.dataflow_analysis().values()) {
    auto it = buffer_live_ranges_.find(value);
    if (it != buffer_live_ranges_.end()) {
      if (it->second.start <= peak_moment && peak_moment <= it->second.end) {
        int64_t bytes = ShapeUtil::ByteSizeOf(value->shape(), 8);
        sized_buffers.push_back({bytes, value});
      }
    }
  }

  absl::c_sort(sized_buffers, [](const std::pair<int64_t, const HloValue*>& a,
                                 const std::pair<int64_t, const HloValue*>& b) {
    if (a.first != b.first) {
      return a.first > b.first;  // Size descending
    }
    // Sizes are equal, compare by name then index (ascending).
    return std::make_pair(a.second->instruction()->name(), a.second->index()) <
           std::make_pair(b.second->instruction()->name(), b.second->index());
  });

  int64_t total_bytes = 0;
  for (const auto& [bytes, value] : sized_buffers) {
    total_bytes += bytes;
    absl::StrAppendFormat(&output,
                          "    %s%s: %lld bytes (cumulative: %lld bytes)\n",
                          value->instruction()->name(),
                          value->index().ToString(), bytes, total_bytes);
  }

  const HloModule* module =
      instructions.empty() ? nullptr : instructions[0]->GetModule();
  if (module != nullptr) {
    absl::StrAppend(&output, FormatStackTraceBreakdown(sized_buffers, module));
  }

  return output;
}

int64_t ViewExtendedTransitiveUseTime(
    const HloInstruction* view, int64_t view_color,
    const absl::flat_hash_map<const HloInstruction*, int64_t>&
        instruction_schedule) {
  CHECK(!view->shape().IsTuple() && view->shape().has_layout() &&
        view->shape().layout().memory_space() == view_color)
      << "not a view: " << view->ToString();
  auto is_view_colored = [view_color](const HloInstruction* instruction) {
    return instruction->shape().has_layout() &&
           instruction->shape().layout().memory_space() == view_color;
  };
  int64_t use_time = -1;
  absl::flat_hash_set<const HloInstruction*> visited = {view};
  std::vector<const HloInstruction*> worklist = {view};
  while (!worklist.empty()) {
    const HloInstruction* current = worklist.back();
    worklist.pop_back();
    auto time_it = instruction_schedule.find(current);
    if (time_it != instruction_schedule.end()) {
      use_time = std::max(use_time, time_it->second);
    }
    for (const HloInstruction* user : current->users()) {
      if (is_view_colored(user)) {
        if (visited.insert(user).second) {
          worklist.push_back(user);
        }
      } else {
        auto user_time_it = instruction_schedule.find(user);
        if (user_time_it != instruction_schedule.end()) {
          use_time = std::max(use_time, user_time_it->second);
        }
      }
    }
  }
  return use_time;
}

void ExtendViewBaseLiveRanges(HloLiveRange* hlo_live_range,
                              const HloDataflowAnalysis& dataflow_analysis,
                              int64_t view_color) {
  const absl::flat_hash_map<const HloInstruction*, int64_t>&
      instruction_schedule = hlo_live_range->instruction_schedule();
  absl::flat_hash_map<const HloValue*, HloLiveRange::LiveRangeBounds>&
      buffer_live_ranges = hlo_live_range->buffer_live_ranges();
  // dataflow_analysis.values() is id ordered, so the walk is deterministic.
  for (const HloValue* value : dataflow_analysis.values()) {
    auto live_range_it = buffer_live_ranges.find(value);
    if (live_range_it == buffer_live_ranges.end()) {
      continue;
    }
    HloLiveRange::LiveRangeBounds& live_range = live_range_it->second;
    for (const HloUse& use : value->GetUses()) {
      const HloInstruction* user = use.instruction;
      // Only the viewed value itself (operand 0 of the view) needs the
      // extension; a view's start index operands are consumed at the view's
      // own time.
      if (use.operand_number != 0 || user->shape().IsTuple() ||
          !user->shape().has_layout() ||
          user->shape().layout().memory_space() != view_color) {
        continue;
      }
      live_range.end =
          std::max(live_range.end, ViewExtendedTransitiveUseTime(
                                       user, view_color, instruction_schedule));
    }
  }
}

}  // namespace xla
