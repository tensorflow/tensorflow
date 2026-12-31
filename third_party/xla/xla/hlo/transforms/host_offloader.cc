/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/hlo/transforms/host_offloader.h"

#include <cstdint>
#include <iomanip>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/error/error_codes.h"
#include "xla/error_util.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/simplifiers/hlo_cse.h"
#include "xla/layout.h"
#include "xla/literal_util.h"
#include "xla/service/call_graph.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_value.h"
#include "xla/service/host_offload_utils.h"
#include "xla/service/memory_annotations.h"
#include "xla/shape.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {

namespace {

using ::xla::host_offload_utils::InstructionAndShapeIndex;

void SetMemorySpace(Shape* shape, int64_t memory_space_color) {
  ShapeUtil::ForEachMutableLeafShape(
      shape, [memory_space_color](Shape* subshape, const ShapeIndex& index) {
        if (subshape->IsArray()) {
          CHECK(subshape->has_layout());
          subshape->mutable_layout()->set_memory_space(memory_space_color);
        }
      });
}

bool SetBuffersToMemorySpaceColor(
    const std::vector<InstructionAndShapeIndex>& buffers_to_set_to_host_memory,
    int64_t memory_space_color) {
  bool changed = false;
  for (const auto& instr_and_shape : buffers_to_set_to_host_memory) {
    VLOG(2) << absl::StreamFormat("Setting %s to memory space %d",
                                  instr_and_shape.ToString(),
                                  memory_space_color);
    Shape* shape = ShapeUtil::GetMutableSubshape(
        instr_and_shape.instruction->mutable_shape(),
        instr_and_shape.shape_index);
    SetMemorySpace(shape, memory_space_color);
    changed = true;
  }
  return changed;
}

void PrintTrace(InstructionAndShapeIndex instruction_and_shape_index,
                const absl::flat_hash_map<InstructionAndShapeIndex,
                                          InstructionAndShapeIndex>& previous) {
  std::vector<InstructionAndShapeIndex> trace;
  trace.push_back(instruction_and_shape_index);
  auto it = previous.find(instruction_and_shape_index);
  while (it != previous.end()) {
    trace.push_back(it->second);
    instruction_and_shape_index = it->second;
    it = previous.find(instruction_and_shape_index);
  }
  absl::c_reverse(trace);
  for (const auto& instruction_and_shape_index : trace) {
    VLOG(1) << "  " << instruction_and_shape_index.ToString();
  }
}

bool IsLeafInHostMemory(const HloInstruction* instruction,
                        const ShapeIndex& index) {
  const Shape& subshape = ShapeUtil::GetSubshape(instruction->shape(), index);
  return subshape.has_layout() &&
         subshape.layout().memory_space() == Layout::kHostMemorySpace;
}

// Returns true if `instr` carries a stack trace or file-and-line location,
// avoiding `GetStackTraceStringFromMetadata()`'s "<no source information>"
// placeholder when only `op_name` or empty metadata is present.
bool HasSourceLocation(const HloInstruction* instr) {
  return instr->has_metadata() &&
         (!instr->GetStackTraceFromMetadata().empty() ||
          (!instr->metadata().source_file().empty() &&
           instr->metadata().source_line() != 0));
}

// Returns an InvalidArgument error if any while loop array leaf has a different
// memory space at the while output or body root than at its initial operand,
// in either direction (host values entering device loop state, or device
// values entering host loop state). Checks both the while instruction and body
// root because an unannotated host-to-device DynamicUpdateSlice root keeps its
// output in device memory even when the caller while is marked as host memory.
absl::Status ValidateWhileLoopMemorySpaces(
    const HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (instruction->opcode() != HloOpcode::kWhile) {
        continue;
      }
      const HloInstruction* init = instruction->operand(0);
      const HloComputation* body = instruction->while_body();
      const HloInstruction* root = body->root_instruction();
      ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
          instruction->shape(),
          [&](const Shape& subshape, const ShapeIndex& index) -> absl::Status {
            if (!subshape.IsArray()) {
              return absl::OkStatus();
            }
            const bool init_in_host = IsLeafInHostMemory(init, index);
            if (IsLeafInHostMemory(instruction, index) == init_in_host &&
                IsLeafInHostMemory(root, index) == init_in_host) {
              return absl::OkStatus();
            }
            const HloInstruction* value = root;
            for (int64_t tuple_index : index) {
              if (value->opcode() != HloOpcode::kTuple) {
                break;
              }
              value = value->operand(tuple_index);
            }
            const std::string value_description =
                (value->has_metadata() && !value->metadata().op_name().empty())
                    ? absl::StrFormat("\"%s\" (op_name=\"%s\")", value->name(),
                                      value->metadata().op_name())
                    : absl::StrFormat("\"%s\"", value->name());
            const std::string location =
                index.empty()
                    ? ""
                    : absl::StrFormat(" at tuple index %s", index.ToString());
            absl::Status status;
            if (init_in_host) {
              status = InvalidArgument(
                  "Device memory value %s reaches the root of body computation "
                  "\"%s\" for while loop \"%s\"%s, whose initial value is in "
                  "host memory. While loop state must stay in a consistent "
                  "memory space across iterations; move the body output to "
                  "host memory (for example, with jax.device_put(..., "
                  "jax.memory.Space.Host)) or initialize that loop state in "
                  "device memory.",
                  value_description, body->name(), instruction->name(),
                  location);
            } else {
              status = InvalidArgument(
                  "Host memory or host compute value %s reaches the root of "
                  "body computation \"%s\" for while loop \"%s\"%s, whose "
                  "initial value is in device memory. While loop state must "
                  "stay in a consistent memory space across iterations; move "
                  "host inputs or the body output to device memory (for "
                  "example, with jax.device_put(..., jax.memory.Space.Device)) "
                  "or initialize that loop state in host memory.",
                  value_description, body->name(), instruction->name(),
                  location);
            }
            const HloInstruction* const candidates[] = {value, root,
                                                        instruction};
            for (const HloInstruction* candidate : candidates) {
              if (HasSourceLocation(candidate)) {
                status = WrapWithPythonStacktrace(
                    std::move(status),
                    candidate->GetStackTraceStringFromMetadata(/*indent=*/2));
                break;
              }
            }
            return status;
          }));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::vector<int64_t>>
HostOffloader::GetPallasCustomCallOutputMemorySpaces(
    HloInstruction* instruction) const {
  if (instruction->shape().IsArray()) {
    return std::vector<int64_t>(1, Layout::kDefaultMemorySpace);
  }
  if (instruction->shape().IsTuple()) {
    return std::vector<int64_t>(instruction->shape().tuple_shapes().size(),
                                Layout::kDefaultMemorySpace);
  }
  CHECK(false) << "When getting the output memory spaces of a Pallas custom "
                  "call, the shape must be an array or a tuple. Found: "
               << instruction->shape().ToString();
}

bool HostOffloader::InstructionIsAllowedBetweenMoveToHostAndDus(
    const HloInstruction* instruction) const {
  if (instruction->opcode() == HloOpcode::kReshape) {
    return ShapeUtil::ReshapeIsBitcast(instruction->operand(0)->shape(),
                                       instruction->shape());
  }
  return (instruction->opcode() == HloOpcode::kBitcast ||
          instruction->opcode() == HloOpcode::kCopy);
}

bool HostOffloader::InstructionIsAllowedBetweenDsAndMoveToDevice(
    const HloInstruction* instruction) const {
  if (instruction->opcode() == HloOpcode::kReduce) {
    // TODO(b/333902007): Remove this once trivial reduces no longer appear.
    // A variadic reduce has a tuple shape; the verifier guarantees all its
    // elements have the same dimensions, so the first one is representative.
    const Shape& output_shape = instruction->shape().IsTuple()
                                    ? instruction->shape().tuple_shapes(0)
                                    : instruction->shape();
    return ShapeUtil::TrueNumDimensions(instruction->operand(0)->shape()) ==
           ShapeUtil::TrueNumDimensions(output_shape);
  }
  if (instruction->opcode() == HloOpcode::kReshape) {
    return ShapeUtil::ReshapeIsBitcast(instruction->operand(0)->shape(),
                                       instruction->shape());
  }
  if (instruction->opcode() == HloOpcode::kBitcast ||
      instruction->opcode() == HloOpcode::kCopy) {
    return true;
  }
  // Allow an annotation to sit inside a loop.
  if (instruction->opcode() == HloOpcode::kTuple ||
      instruction->opcode() == HloOpcode::kOptimizationBarrier ||
      instruction->opcode() == HloOpcode::kGetTupleElement ||
      instruction->opcode() == HloOpcode::kParameter ||
      instruction->opcode() == HloOpcode::kWhile) {
    return true;
  }
  return false;
}

absl::StatusOr<bool> HostOffloader::WalkDownHostMemoryOffloadPaths(
    const InstructionAndShapeIndex& starting_instruction_and_index,
    const bool insert_copy_before, std::optional<int64_t> operand_index) {
  VLOG(3) << absl::StreamFormat(
      "Walking down host memory offload paths starting from (%s, %s). Insert "
      "copy before: %v",
      starting_instruction_and_index.instruction->name(),
      starting_instruction_and_index.shape_index.ToString(),
      insert_copy_before);
  bool changed = false;
  HloInstructionSet mth_custom_calls_to_remove;
  HloInstructionSet slices_to_dynamify;
  HloInstructionSet custom_calls_to_insert_copies_before;
  HloInstructionSet x64_split_instructions;
  std::vector<InstructionAndShapeIndex> buffers_to_set_to_host_memory;
  HloInstruction* starting_instruction =
      starting_instruction_and_index.instruction;
  const CallGraph& call_graph =
      GetOrBuildCallGraph(starting_instruction->GetModule());
  std::queue<InstructionAndShapeIndex> queue;
  absl::flat_hash_map<InstructionAndShapeIndex, InstructionAndShapeIndex>
      previous;
  queue.push(starting_instruction_and_index);
  while (!queue.empty()) {
    InstructionAndShapeIndex instruction_and_shape_index = queue.front();
    queue.pop();
    HloInstruction* instruction = instruction_and_shape_index.instruction;
    VLOG(4) << absl::StreamFormat("Visiting instruction: %s",
                                  instruction_and_shape_index.ToString());
    bool already_saved_buffer = false;
    bool need_to_wrap_instruction_as_host_compute = false;
    if (instruction->opcode() == HloOpcode::kCustomCall &&
        instruction->custom_call_target() ==
            memory_annotations::kMoveToHostCustomCallTarget) {
      // This MoveToHost custom call is a no-op; save it to remove later.
      already_visited_move_to_host_custom_calls_.insert(instruction);
      mth_custom_calls_to_remove.insert(instruction);
    } else if (instruction->opcode() == HloOpcode::kCustomCall &&
               instruction->custom_call_target() ==
                   memory_annotations::kMoveToDeviceCustomCallTarget) {
      // This MoveToDevice marks the end of this path.
      custom_calls_to_insert_copies_before.insert(instruction);
      continue;
    } else if (instruction->opcode() == HloOpcode::kDynamicUpdateSlice) {
      // Save every DynamicUpdateSlice we see to process after all host memory
      // space propagation is done.
      if (!absl::c_linear_search(dynamic_update_slices_seen_, instruction)) {
        dynamic_update_slices_seen_.push_back(instruction);
      }
      if (instruction == starting_instruction) {
        // This DynamicUpdateSlice's update operand had a MoveToHost annotation.
        if (!absl::c_linear_search(dynamic_update_slices_seen_with_annotation_,
                                   instruction)) {
          dynamic_update_slices_seen_with_annotation_.push_back(instruction);
        }
      }
    } else if (host_offload_utils::IsValidDuringPureMemoryOffload(
                   instruction)) {
      if (instruction->opcode() == HloOpcode::kAsyncStart) {
        // When visiting the parameter, we already set the memory space of the
        // input of the async-start; do not set it now.
        already_saved_buffer = true;
      } else if (instruction->opcode() == HloOpcode::kAsyncDone) {
        // Also set host memory space for the output in the async-start's shape.
        HloInstruction* async_start = instruction->mutable_operand(0);
        buffers_to_set_to_host_memory.emplace_back(async_start, ShapeIndex{1});
      } else if (instruction->opcode() == HloOpcode::kParameter) {
        // When setting the memory space of a parameter, also set the memory
        // space of the call site of the computation with this parameter if that
        // caller is an async-start.
        std::vector<HloInstruction*> callers =
            call_graph.GetComputationCallers(instruction->parent());
        for (HloInstruction* caller : callers) {
          if (caller->opcode() == HloOpcode::kAsyncStart) {
            ShapeIndex tmp_index = instruction_and_shape_index.shape_index;
            tmp_index.push_front(instruction->parameter_number());
            tmp_index.push_front(
                0);  // Index 0 for the inputs of the async-start. The shape of
                     // async-start is ((inputs, ...), output, context).
            buffers_to_set_to_host_memory.emplace_back(caller, tmp_index);
          }
        }
      }
    } else if (instruction->opcode() == HloOpcode::kDynamicSlice) {
      ABSL_ASSIGN_OR_RETURN(bool is_end_of_offload,
                       SliceLeadsToMoveToDeviceCustomCall(instruction));
      if (is_end_of_offload) {
        // This DynamicSlice is the end of this path of host memory offload.
        continue;
      }  // This is not the end of host memory offload. This is treated as
         // device
      // compute happening on host memory, convert it to host compute.
      need_to_wrap_instruction_as_host_compute = true;

    } else if (instruction->opcode() == HloOpcode::kSlice) {
      ABSL_ASSIGN_OR_RETURN(bool is_end_of_offload,
                       SliceLeadsToMoveToDeviceCustomCall(instruction));
      if (is_end_of_offload) {
        // This Slice is the end of this path of host memory offload.
        // This Slice should be a DynamicSlice to be able to work with host
        // memory.
        slices_to_dynamify.insert(instruction);
        continue;
      }  // This is not the end of host memory offload. This is treated as
         // device
      // compute happening on host memory, convert it to host compute.
      need_to_wrap_instruction_as_host_compute = true;

    } else if (instruction->opcode() == HloOpcode::kCopy) {
      if (instruction->shape() == instruction->operand(0)->shape()) {
        need_to_wrap_instruction_as_host_compute = true;
      } else {
        // For copies that change layout, etc., don't rewrite here.
      }
    } else {
      // This is some unaccounted for instruction. Since it is unaccounted for,
      // it must be something which is not legal to do with device compute.
      need_to_wrap_instruction_as_host_compute = true;
    }

    // We need to insert copies before X64SplitLow and X64SplitHigh custom
    // calls.
    for (const auto user : instruction->users()) {
      if (user->opcode() == HloOpcode::kCustomCall &&
          (user->custom_call_target() == "X64SplitLow" ||
           user->custom_call_target() == "X64SplitHigh")) {
        x64_split_instructions.insert(user);
      }
    }

    if (need_to_wrap_instruction_as_host_compute) {
      LOG(WARNING) << absl::StreamFormat(
          "Found an instruction (\"%s\") which does device compute in host "
          "memory space. Converting into host compute. This is likely to have "
          "a very slow execution time. If you're using JAX, use device_put() "
          "to move the inputs to the device so that computation happens on the "
          "device.",
          instruction->name());
      bool h2h_copy_allowed =
          instruction->opcode() == HloOpcode::kCopy &&
          instruction->GetModule()
              ->config()
              .debug_options()
              .xla_allow_h2h_copy_when_automatic_host_compute_offload_disabled();  // NOLINT
      if (instruction->GetModule()
              ->config()
              .debug_options()
              .xla_disable_automatic_host_compute_offload() &&
          !h2h_copy_allowed) {
        return absl::InvalidArgumentError(
            "Automatic host compute offloading is disabled.");
      }
      host_offload_utils::SetHostComputeFrontendAttribute(*instruction);
    }
    if (!already_saved_buffer) {
      const HloInstruction* instruction =
          instruction_and_shape_index.instruction;
      bool set_as_host_memory = true;
      if (instruction->opcode() == HloOpcode::kDynamicUpdateSlice) {
        // We'll do DUSes later.
        set_as_host_memory = false;
      }

      if (set_as_host_memory) {
        // Save buffer to be set to host memory.
        VLOG(5) << "Saving " << instruction_and_shape_index.ToString()
                << " to be set to host memory.";
        buffers_to_set_to_host_memory.push_back(instruction_and_shape_index);
      }
    }

    // Check if this path ends at the output of the entry computation.
    if (instruction->IsRoot() && instruction->parent()->IsEntryComputation()) {
      const Shape& output_shape = ShapeUtil::GetSubshape(
          instruction->GetModule()->entry_computation_layout().result_shape(),
          instruction_and_shape_index.shape_index);
      // The output may be a tuple (e.g. a variadic reduce is the root); it is
      // output streamed when every leaf is in host memory.
      bool output_in_host_memory = true;
      ShapeUtil::ForEachLeafShape(
          output_shape, [&](const Shape& leaf, const ShapeIndex&) {
            if (!leaf.IsArray()) {
              // Tokens (e.g. in a send result) have no layout and no data.
              return;
            }
            CHECK(leaf.has_layout())
                << "Expecting output shape of entry computation to have a "
                   "layout.";
            output_in_host_memory &=
                leaf.layout().memory_space() == Layout::kHostMemorySpace;
          });
      if (output_in_host_memory) {
        VLOG(2) << absl::StreamFormat(
            "Memory offloaded starting from %s is output streamed",
            starting_instruction_and_index.ToString());
        continue;
      }
      if (VLOG_IS_ON(1)) {
        LOG(INFO) << "Instruction trace leading to error:";
        PrintTrace(instruction_and_shape_index, previous);
      }
      return error::CompileTimeHostOffloadOutputLocationMismatch(
          "Tensor which is moved to host (starting from %s) "
          "is returned from the entry computation but the "
          "layout for this output is not set to host memory.",
          starting_instruction->name());
    }
    // Push successors onto the queue to be visited.
    ABSL_ASSIGN_OR_RETURN(const std::vector<InstructionAndShapeIndex> successors,
                     host_offload_utils::GetSuccessors(
                         instruction_and_shape_index, call_graph));
    for (const InstructionAndShapeIndex& successor : successors) {
      if (VLOG_IS_ON(1)) {
        previous.emplace(successor, instruction_and_shape_index);
      }
      const Shape& successor_shape = ShapeUtil::GetSubshape(
          successor.instruction->shape(), successor.shape_index);
      if (successor_shape.IsToken()) {
        // A token (e.g. the result of send-done) carries no data to offload.
        continue;
      }
      if (successor_shape.has_layout() &&
          successor_shape.layout().memory_space() == Layout::kHostMemorySpace) {
        // When a successor shape already has host memory space, we know that
        // we've visited it, so we can skip adding it to the queue here.
        continue;
      }
      queue.push(successor);
    }
  }

  // Finished walking all host memory paths. Now we'll make all the necessary
  // changes.
  const bool set_buffers_changed = SetBuffersToMemorySpaceColor(
      buffers_to_set_to_host_memory, Layout::kHostMemorySpace);
  changed = changed || set_buffers_changed;

  if (insert_copy_before) {
    const std::vector<InstructionAndShapeIndex> predecessors =
        host_offload_utils::GetPredecessors(starting_instruction_and_index,
                                            call_graph,
                                            operand_index.value_or(0));
    CHECK_EQ(predecessors.size(), 1);
    ABSL_ASSIGN_OR_RETURN(
        const bool inserted_copy,
        InsertCopyBetween(predecessors.front(), starting_instruction_and_index,
                          operand_index));
    changed = changed || inserted_copy;
  }

  // Insert copies to move to device.
  for (HloInstruction* custom_call : custom_calls_to_insert_copies_before) {
    HloInstruction* data_to_copy = custom_call->mutable_operand(0);
    HloInstruction* copy_to_device =
        data_to_copy->parent()->AddInstruction(HloInstruction::CreateUnary(
            data_to_copy->shape(), HloOpcode::kCopy, data_to_copy));
    SetMemorySpace(copy_to_device->mutable_shape(),
                   Layout::kDefaultMemorySpace);
    VLOG(1) << absl::StreamFormat(
        "Inserted copy \"%s\" before custom call \"%s\"",
        copy_to_device->name(), custom_call->name());
    // Update the MoveToDevice input without bypassing the custom call itself;
    // later traversals rely on MoveToDevice remaining the end-of-path barrier.
    ABSL_RETURN_IF_ERROR(custom_call->ReplaceOperandWith(0, copy_to_device));
    changed = true;
  }

  if (!x64_split_instructions.empty()) {
    LOG(WARNING) << "64-bit type on device is decomposed into 32-bit types "
                    "very early on so host offloader only sees 32-bit "
                    "types. Thus the current handling of 64-bit type host "
                    "offloading might be sub-optimal";
  }
  for (HloInstruction* x64_split_instruction : x64_split_instructions) {
    HloInstruction* data_to_copy = x64_split_instruction->mutable_operand(0);
    HloInstruction* copy_to_device =
        data_to_copy->parent()->AddInstruction(HloInstruction::CreateUnary(
            data_to_copy->shape(), HloOpcode::kCopy, data_to_copy));
    SetMemorySpace(copy_to_device->mutable_shape(),
                   Layout::kDefaultMemorySpace);
    ABSL_RETURN_IF_ERROR(
        x64_split_instruction->ReplaceOperandWith(0, copy_to_device));
  }

  // All host memory offloading has been completed. Remove MoveToHost custom
  // calls.
  for (HloInstruction* custom_call : mth_custom_calls_to_remove) {
    VLOG(1) << absl::StreamFormat("Removing MoveToHost custom call \"%s\"",
                                  custom_call->name());
    ABSL_RETURN_IF_ERROR(
        custom_call->ReplaceAllUsesWith(custom_call->mutable_operand(0)));
    ABSL_RETURN_IF_ERROR(custom_call->parent()->RemoveInstruction(custom_call));
    changed = true;
  }

  for (HloInstruction* slice : slices_to_dynamify) {
    ABSL_RETURN_IF_ERROR(DynamifySlice(slice));
    changed = true;
  }

  return changed;
}

absl::StatusOr<bool> HostOffloader::HandleInputStreaming(
    HloComputation* entry_computation) {
  bool changed = false;
  const ComputationLayout& entry_computation_layout =
      entry_computation->parent()->entry_computation_layout();

  for (int i = 0; i < entry_computation_layout.parameter_count(); ++i) {
    ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
        entry_computation_layout.parameter_shape(i),
        [&](const Shape& subshape, const ShapeIndex& index) {
          if (subshape.has_layout() &&
              subshape.layout().memory_space() == Layout::kHostMemorySpace) {
            HloInstruction* parameter_instruction =
                entry_computation->parameter_instruction(i);
            VLOG(1) << "Host parameter #" << i
                    << " streamed into program with shape: "
                    << subshape.ToString(/*print_layout=*/true) << " at index "
                    << index.ToString();
            ABSL_ASSIGN_OR_RETURN(bool result, WalkDownHostMemoryOffloadPaths(
                                              InstructionAndShapeIndex(
                                                  parameter_instruction, index),
                                              /*insert_copy_before=*/false));
            changed = changed || result;
          }
          return absl::OkStatus();
        }));
  }
  return changed;
}

absl::StatusOr<bool> HostOffloader::HandleMoveToHostCustomCall(
    HloInstruction* custom_call_instruction) {
  if (already_visited_move_to_host_custom_calls_.contains(
          custom_call_instruction)) {
    return false;
  }
  VLOG(1) << "Offloading \"" << custom_call_instruction->operand(0)->name()
          << "\" to host.";

  // Check if operand should be set to host memory directly.
  HloInstruction* operand = custom_call_instruction->mutable_operand(0);
  if (operand->IsCustomCall("AllocateBuffer") && operand->users().size() == 1) {
    SetMemorySpace(operand->mutable_shape(), Layout::kHostMemorySpace);
  } else if (operand->opcode() == HloOpcode::kBroadcast &&
             operand->users().size() == 1 &&
             custom_call_instruction->users().size() == 1 &&
             custom_call_instruction->users()[0]->opcode() ==
                 HloOpcode::kDynamicUpdateSlice &&
             custom_call_instruction->users()[0]->operand(0) ==
                 custom_call_instruction) {
    HloInstruction* allocate_buffer =
        operand->AddInstruction(HloInstruction::CreateCustomCall(
            operand->shape(), {}, "AllocateBuffer"));
    SetMemorySpace(allocate_buffer->mutable_shape(), Layout::kHostMemorySpace);
    VLOG(2) << absl::StreamFormat(
        "Created new AllocateBuffer instruction \"%s\" to replace "
        "broadcast \"%s\"",
        allocate_buffer->ToString(), operand->name());
    ABSL_RETURN_IF_ERROR(
        custom_call_instruction->ReplaceOperandWith(0, allocate_buffer));
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<InstructionAndShapeIndex> starting_instruction_and_shapes,
      GetStartingInstructions(custom_call_instruction));
  if (starting_instruction_and_shapes.empty()) {
    // Either:
    //  1. This custom call has no users.
    //  2. It is the root of the entry computation.
    // In the case of 1, there is nothing to do. You could argue that we should
    // still copy the data to the host, as it is side effecting. However, that
    // would be wasteful, so we won't do it. In the case of 2, we'll simply
    // insert a copy to host and replace the root instruction with that.
    if (custom_call_instruction == custom_call_instruction->GetModule()
                                       ->entry_computation()
                                       ->root_instruction()) {
      HloInstruction* data_to_copy =
          custom_call_instruction->mutable_operand(0);
      HloInstruction* copy_to_host =
          data_to_copy->parent()->AddInstruction(HloInstruction::CreateUnary(
              data_to_copy->shape(), HloOpcode::kCopy, data_to_copy));
      SetMemorySpace(copy_to_host->mutable_shape(), Layout::kHostMemorySpace);
      ABSL_RETURN_IF_ERROR(
          custom_call_instruction->ReplaceAllUsesWith(copy_to_host));
      VLOG(2) << absl::StreamFormat(
          "Custom call \"%s\" is entry computation root. Inserted copy \"%s\" "
          "and replaced root instruction.",
          custom_call_instruction->name(), copy_to_host->name());
    }
  }

  // Walk down the graph from each starting instruction.
  for (const InstructionAndShapeIndex& starting_instruction_and_shape :
       starting_instruction_and_shapes) {
    const bool should_insert_copy_before_instruction =
        starting_instruction_and_shape.instruction->opcode() !=
        HloOpcode::kDynamicUpdateSlice;

    const absl::InlinedVector<int64_t, 4> operand_indices =
        starting_instruction_and_shape.instruction->OperandIndices(
            custom_call_instruction);

    if (operand_indices.empty()) {
      ABSL_ASSIGN_OR_RETURN(bool result, WalkDownHostMemoryOffloadPaths(
                                        starting_instruction_and_shape,
                                        should_insert_copy_before_instruction,
                                        std::nullopt));
      (void)result;
    } else {
      for (const int64_t operand_index : operand_indices) {
        ABSL_ASSIGN_OR_RETURN(bool result, WalkDownHostMemoryOffloadPaths(
                                          starting_instruction_and_shape,
                                          should_insert_copy_before_instruction,
                                          operand_index));
        (void)result;
      }
    }
  }

  already_visited_move_to_host_custom_calls_.insert(custom_call_instruction);

  // Remove custom call.
  VLOG(2) << absl::StreamFormat("Removing MoveToHost custom call \"%s\"",
                                custom_call_instruction->name());
  ABSL_RETURN_IF_ERROR(custom_call_instruction->ReplaceAllUsesWith(
      custom_call_instruction->mutable_operand(0)));
  ABSL_RETURN_IF_ERROR(custom_call_instruction->parent()->RemoveInstruction(
      custom_call_instruction));
  return true;
}

absl::StatusOr<bool> HostOffloader::HandleMoveToDeviceCustomCall(
    HloInstruction* custom_call_instruction) {
  VLOG(2) << absl::StreamFormat("Removing MoveToDevice custom call \"%s\"",
                                custom_call_instruction->name());
  ABSL_RETURN_IF_ERROR(custom_call_instruction->ReplaceAllUsesWith(
      custom_call_instruction->mutable_operand(0)));
  ABSL_RETURN_IF_ERROR(custom_call_instruction->parent()->RemoveInstruction(
      custom_call_instruction));
  return true;
}

absl::StatusOr<bool> HostOffloader::InsertCopyBetween(
    const InstructionAndShapeIndex& before_instruction_and_index,
    const InstructionAndShapeIndex& after_instruction_and_index,
    std::optional<int64_t> operand_index) {
  VLOG(3) << "InsertCopyBetween: " << before_instruction_and_index.ToString()
          << " and " << after_instruction_and_index.ToString();
  bool changed = false;
  HloInstruction* after_instruction = after_instruction_and_index.instruction;

  // Get a list of instructions to insert copies before. Normally, this is just
  // `after_instruction_and_index.instruction`, however, if this instruction is
  // a parameter, then we need to insert the copies before the call sites.
  std::vector<InstructionAndShapeIndex> instructions_to_insert_copies_before;
  if (after_instruction->opcode() == HloOpcode::kParameter) {
    // To insert a copy between an instruction and a parameter means we actually
    // want to insert a copy between the instruction and the call site of the
    // computation with this parameter.
    const std::vector<HloInstruction*> callers =
        GetOrBuildCallGraph(after_instruction->GetModule())
            .GetComputationCallers(after_instruction->parent());
    for (HloInstruction* caller : callers) {
      const auto indices =
          caller->OperandIndices(before_instruction_and_index.instruction);
      for (int64_t index : indices) {
        // We really use operand index as shape index here for the next step's
        // ReplaceOperandWith().
        instructions_to_insert_copies_before.push_back(
            InstructionAndShapeIndex{caller, {index}});
      }
    }
  } else {
    // Instruction is not a parameter, replacement is straightforward.
    instructions_to_insert_copies_before.push_back(after_instruction_and_index);
  }

  // Insert a copy before each of the above instructions.
  for (const InstructionAndShapeIndex& instruction_and_index :
       instructions_to_insert_copies_before) {
    const int64_t actual_operand_index =
        operand_index.has_value()
            ? *operand_index
            : (instruction_and_index.shape_index.empty()
                   ? 0
                   : instruction_and_index.shape_index.front());
    std::pair<InstructionAndShapeIndex, int64_t> lookup_key{
        instruction_and_index, actual_operand_index};
    if (already_inserted_copy_before_.find(lookup_key) ==
        already_inserted_copy_before_.end()) {
      HloInstruction* data_to_copy = before_instruction_and_index.instruction;
      HloInstruction* copy_to_host;
      if (host_offload_utils::IsSynchronousCopyFromOrToHost(data_to_copy) &&
          data_to_copy->shape().layout().memory_space() ==
              Layout::kHostMemorySpace) {
        copy_to_host = data_to_copy;
      } else {
        const auto it = copies_created_after_.find(data_to_copy);
        if (it == copies_created_after_.end()) {
          // Don't have a copy yet; create it.
          copy_to_host = data_to_copy->parent()->AddInstruction(
              HloInstruction::CreateUnary(data_to_copy->shape(),
                                          HloOpcode::kCopy, data_to_copy));
          SetMemorySpace(copy_to_host->mutable_shape(),
                         Layout::kHostMemorySpace);
          copies_created_after_[data_to_copy] = copy_to_host;
        } else {
          // We already have a copy which feeds into this instruction.
          copy_to_host = it->second;
        }
      }
      const absl::InlinedVector<int64_t, 4> operand_indices =
          instruction_and_index.instruction->OperandIndices(data_to_copy);
      for (const int64_t operand_index : operand_indices) {
        ABSL_RETURN_IF_ERROR(instruction_and_index.instruction->ReplaceOperandWith(
            operand_index, copy_to_host));
      }
      VLOG(2) << absl::StreamFormat(
          "Inserted copy \"%s\" between \"%s\" and \"%s\"",
          copy_to_host->name(), before_instruction_and_index.ToString(),
          after_instruction_and_index.ToString());
      already_inserted_copy_before_.insert(lookup_key);
      changed = true;
    }
  }
  return changed;
}

absl::StatusOr<std::vector<InstructionAndShapeIndex>>
HostOffloader::GetStartingInstructions(
    HloInstruction* custom_call_instruction) {
  // We want to offload the single operand of this custom call to the host.
  // For each user, it either:
  // 1. Feeds into a DynamicUpdateSlice.
  // 2. Does "normal" memory offloading.
  std::vector<InstructionAndShapeIndex> result;
  std::queue<InstructionAndShapeIndex> queue;
  const CallGraph& call_graph =
      GetOrBuildCallGraph(custom_call_instruction->GetModule());
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<InstructionAndShapeIndex> successors_of_custom_call,
      host_offload_utils::GetSuccessors(
          InstructionAndShapeIndex(custom_call_instruction), call_graph));
  for (const InstructionAndShapeIndex& successor : successors_of_custom_call) {
    queue.push(successor);
  }
  while (!queue.empty()) {
    InstructionAndShapeIndex instruction_and_shape = queue.front();
    queue.pop();
    HloInstruction* current_instruction = instruction_and_shape.instruction;
    if (current_instruction->opcode() == HloOpcode::kDynamicUpdateSlice) {
      // Found a DynamicUpdateSlice.
      result.push_back(instruction_and_shape);
      continue;
    }
    if (!InstructionIsAllowedBetweenMoveToHostAndDus(current_instruction)) {
      // Found the start of "normal" memory offloading.
      result.push_back(instruction_and_shape);
      continue;
    }
    // Is a logical bitcast/reshape, we won't offload this yet.
    ABSL_ASSIGN_OR_RETURN(
        const std::vector<InstructionAndShapeIndex> successors,
        host_offload_utils::GetSuccessors(instruction_and_shape, call_graph));
    for (const InstructionAndShapeIndex& successor : successors) {
      queue.push(successor);
    }
  }
  return result;
}

absl::StatusOr<bool> HostOffloader::SliceLeadsToMoveToDeviceCustomCall(
    HloInstruction* slice) {
  // Every host-to-device DynamicSlice/Slice must be followed by a MoveToDevice
  // custom call. This function verifies that.
  CHECK(slice->opcode() == HloOpcode::kDynamicSlice ||
        slice->opcode() == HloOpcode::kSlice)
      << "This function must only be called with a slice or dynamic slice.";
  std::queue<InstructionAndShapeIndex> queue;
  const CallGraph& call_graph = GetOrBuildCallGraph(slice->GetModule());
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<InstructionAndShapeIndex> successors_of_slice,
      host_offload_utils::GetSuccessors(InstructionAndShapeIndex(slice),
                                        call_graph));
  for (const InstructionAndShapeIndex& successor : successors_of_slice) {
    queue.push(successor);
  }
  while (!queue.empty()) {
    InstructionAndShapeIndex instruction_and_shape = queue.front();
    queue.pop();
    HloInstruction* current_instruction = instruction_and_shape.instruction;
    if (current_instruction->opcode() == HloOpcode::kCustomCall &&
        current_instruction->custom_call_target() ==
            memory_annotations::kMoveToDeviceCustomCallTarget) {
      // This path ended with the MoveToDevice custom call. This path is good.
      continue;
    }
    if (!InstructionIsAllowedBetweenDsAndMoveToDevice(current_instruction)) {
      // We were expecting to find a MoveToDevice custom call here, marking the
      // end of host memory offloading, but we did not.
      LOG(WARNING) << absl::StreamFormat(
          "Encountered %s on tensor which is in host memory. %s does not move "
          "the tensor back to device. %s will be converted into host compute.",
          HloOpcodeString(slice->opcode()), slice->name(), slice->name());
      return false;
    }
    ABSL_ASSIGN_OR_RETURN(
        const std::vector<InstructionAndShapeIndex> successors,
        host_offload_utils::GetSuccessors(instruction_and_shape, call_graph));
    for (const InstructionAndShapeIndex& successor : successors) {
      queue.push(successor);
    }
  }
  return true;
}

absl::Status HostOffloader::CreateAllocateBufferForDynamicUpdateSlice(
    HloInstruction* dynamic_update_slice) {
  if (dynamic_update_slices_already_allocated_.find(dynamic_update_slice) !=
      dynamic_update_slices_already_allocated_.end()) {
    // Already added an AllocateBuffer for this DynamicUpdateSlice.
    return absl::OkStatus();
  }
  VLOG(2) << absl::StreamFormat(
      "Possibly creating an AllocateBuffer from broadcast in host memory space "
      "for \"%s\"",
      dynamic_update_slice->name());
  // Walk the graph up. We expect to find a broadcast. Also, while walking up
  // the graph, set host memory space on everything between the AllocateBuffer
  // and the DynamicUpdateSlice.
  const CallGraph& call_graph =
      GetOrBuildCallGraph(dynamic_update_slice->GetModule());
  std::queue<InstructionAndShapeIndex> queue;
  queue.push(InstructionAndShapeIndex(dynamic_update_slice));
  std::optional<InstructionAndShapeIndex> previous_instruction_and_shape =
      std::nullopt;
  bool found_broadcast = false;
  while (!queue.empty()) {
    InstructionAndShapeIndex instruction_and_shape = queue.front();
    queue.pop();
    VLOG(2) << absl::StreamFormat("Setting %s to have host memory space",
                                  instruction_and_shape.ToString());
    const int64_t previous_memory_space =
        ShapeUtil::GetSubshape(instruction_and_shape.instruction->shape(),
                               instruction_and_shape.shape_index)
            .layout()
            .memory_space();
    SetMemorySpace(ShapeUtil::GetMutableSubshape(
                       instruction_and_shape.instruction->mutable_shape(),
                       instruction_and_shape.shape_index),
                   Layout::kHostMemorySpace);
    HloInstruction* instruction = instruction_and_shape.instruction;
    const ShapeIndex& shape_index = instruction_and_shape.shape_index;
    if (instruction->opcode() == HloOpcode::kParameter) {
      if (instruction->parent()->IsEntryComputation()) {
        if (ShapeUtil::GetSubshape(
                instruction->GetModule()
                    ->entry_computation_layout()
                    .parameter_layout(instruction->parameter_number())
                    .shape(),
                shape_index)
                .layout()
                .memory_space() == Layout::kHostMemorySpace) {
          // Buffer comes from one parameter. Stop the process.
          return absl::OkStatus();
        }
        return InvalidArgument(
            "Entry computation parameter \"%s\" (shape index "
            "%s) is not in host memory space.",
            instruction->name(), shape_index.ToString());
      }

      // If this is a parameter of a while_body, we also need to find the
      // matching parameter in the while_condition and set the memory spaces
      // there.
      const std::vector<HloInstruction*> callers =
          call_graph.GetComputationCallers(instruction->parent());
      for (HloInstruction* caller : callers) {
        if (caller->opcode() == HloOpcode::kWhile) {
          // This parameter belongs to a while.
          CHECK(caller->while_body() == instruction->parent())
              << "We assume that we're starting from the while body";
          HloComputation* while_condition_computation =
              caller->while_condition();
          CHECK(while_condition_computation->num_parameters() == 1)
              << "Expecting While to have just 1 parameter";
          HloInstruction* while_condition_parameter =
              while_condition_computation->parameter_instruction(0);
          VLOG(2) << absl::StreamFormat("Setting %s to have host memory space",
                                        while_condition_parameter->name());
          SetMemorySpace(
              ShapeUtil::GetMutableSubshape(
                  while_condition_parameter->mutable_shape(), shape_index),
              Layout::kHostMemorySpace);
          // Walk further down the graph and set the memory spaces of all uses
          // too. This includes verifying that no compute is done on the buffer.
          // Another, better way, to do this, is to walk down the graph starting
          // from the newly created AllocateBuffer and set everything visited as
          // host memory space.
          std::queue<InstructionAndShapeIndex> nested_queue;
          nested_queue.push(
              InstructionAndShapeIndex(while_condition_parameter, shape_index));
          while (!nested_queue.empty()) {
            InstructionAndShapeIndex nested_instruction_and_shape =
                nested_queue.front();
            nested_queue.pop();
            if (!host_offload_utils::IsValidDuringPureMemoryOffload(
                    nested_instruction_and_shape.instruction)) {
              return InvalidArgument(
                  "Tensor which is moved to host is used by an invalid "
                  "instruction (\"%s\") during while condition body.",
                  nested_instruction_and_shape.instruction->name());
            }
            SetMemorySpace(
                ShapeUtil::GetMutableSubshape(
                    nested_instruction_and_shape.instruction->mutable_shape(),
                    nested_instruction_and_shape.shape_index),
                Layout::kHostMemorySpace);
            ABSL_ASSIGN_OR_RETURN(
                const std::vector<InstructionAndShapeIndex> successors,
                host_offload_utils::GetSuccessors(nested_instruction_and_shape,
                                                  call_graph));
            for (const InstructionAndShapeIndex& successor : successors) {
              nested_queue.push(successor);
            }
          }
        }
      }
    } else if (instruction->opcode() == HloOpcode::kDynamicUpdateSlice) {
      // The AllocateBuffer that we're about to create will suffice for every
      // DynamicUpdateSlice we pass through as we walk up the graph.
      dynamic_update_slices_already_allocated_.insert(instruction);
    } else if (instruction->IsCustomCall("AllocateBuffer")) {
      VLOG(2) << absl::StreamFormat(
          "DynamicUpdateSlice \"%s\" already writes into an AllocateBuffer "
          "\"%s\"",
          dynamic_update_slice->name(), instruction->name());
      // At the start of the iteration of this loop, we overwrote the memory
      // space of this instruction to host memory space. If the AllocateBuffer
      // was not already in host memory space and still has at least one
      // non-host memory space user, we need to restore it to its original
      // memory space and create a new AllocateBuffer on host just for the
      // instruction that we're walking up the graph from.
      CHECK(previous_instruction_and_shape.has_value())
          << "We expect to have a previous instruction at this point.";
      ABSL_ASSIGN_OR_RETURN(
          std::vector<InstructionAndShapeIndex> successors,
          host_offload_utils::GetSuccessors(
              InstructionAndShapeIndex(instruction, shape_index), call_graph));
      for (const InstructionAndShapeIndex& successor : successors) {
        if (ShapeUtil::GetSubshape(successor.instruction->shape(),
                                   successor.shape_index)
                .layout()
                .memory_space() != Layout::kHostMemorySpace) {
          // We have at least one non-host memory space user. We need to restore
          // the memory space of this AllocateBuffer. Rather than take over this
          // AllocateBuffer, we will create a new AllocateBuffer on host.
          SetMemorySpace(ShapeUtil::GetMutableSubshape(
                             instruction->mutable_shape(), shape_index),
                         previous_memory_space);
          std::vector<int64_t> operand_indices =
              previous_instruction_and_shape->instruction->operand_indices(
                  instruction);
          if (operand_indices.size() > 1 &&
              previous_instruction_and_shape->instruction->opcode() !=
                  HloOpcode::kTuple) {
            return absl::UnimplementedError(
                "We do not yet support adjusting AllocateBuffer when it "
                "appears in multiple operand indices unless in a tuple.");
          }
          int64_t operand_index = operand_indices[0];
          if (previous_instruction_and_shape->instruction->opcode() ==
              HloOpcode::kTuple) {
            TF_RET_CHECK(!previous_instruction_and_shape->shape_index.empty());
            operand_index = previous_instruction_and_shape->shape_index.front();
            TF_RET_CHECK(previous_instruction_and_shape->instruction->operand(
                             operand_index) == instruction);
          }
          HloInstruction* new_allocate_buffer =
              instruction->parent()->AddInstruction(
                  HloInstruction::CreateCustomCall(instruction->shape(), {},
                                                   "AllocateBuffer"));
          SetMemorySpace(new_allocate_buffer->mutable_shape(),
                         Layout::kHostMemorySpace);
          ABSL_RETURN_IF_ERROR(
              previous_instruction_and_shape->instruction->ReplaceOperandWith(
                  operand_index, new_allocate_buffer));
          break;
        }
      }
      // Buffer is already from AllocateBuffer, stop the process.
      return absl::OkStatus();
    }
    previous_instruction_and_shape = instruction_and_shape;

    if (!host_offload_utils::IsValidDuringPureMemoryOffload(
            instruction_and_shape.instruction) &&
        instruction_and_shape.instruction->opcode() !=
            HloOpcode::kDynamicUpdateSlice &&
        instruction_and_shape.instruction->opcode() != HloOpcode::kCopy) {
      VLOG(1) << "Unexpected instruction: "
              << instruction_and_shape.instruction->name();
      // Hit some unexpected instruction, stop the process.
      return absl::OkStatus();
    }
    const std::vector<InstructionAndShapeIndex> predecessors =
        host_offload_utils::GetPredecessors(instruction_and_shape, call_graph);
    for (const InstructionAndShapeIndex& predecessor : predecessors) {
      HloInstruction* predecessor_instruction = predecessor.instruction;
      if (predecessor_instruction->opcode() == HloOpcode::kBroadcast) {
        // Found a broadcast.
        found_broadcast = true;
        HloInstruction* broadcast_user = instruction_and_shape.instruction;
        HloInstruction* matched_copy = nullptr;
        if (predecessor_instruction->user_count() == 1) {
          HloInstruction* user = predecessor_instruction->users()[0];
          CHECK_EQ(user, broadcast_user);
          if (user->opcode() == HloOpcode::kCopy && user->user_count() == 1) {
            CHECK(user->shape().has_layout() &&
                  user->shape().layout().memory_space() ==
                      Layout::kHostMemorySpace);
            matched_copy = user;
          }
        }
        HloInstruction* allocate_buffer =
            predecessor_instruction->parent()->AddInstruction(
                HloInstruction::CreateCustomCall(
                    predecessor_instruction->shape(), {}, "AllocateBuffer"));
        SetMemorySpace(allocate_buffer->mutable_shape(),
                       Layout::kHostMemorySpace);
        VLOG(1) << absl::StreamFormat(
            "Created new AllocateBuffer instruction \"%s\" to replace "
            "broadcast \"%s\"'s use at index %s in user \"%s\"",
            allocate_buffer->ToString(), predecessor_instruction->name(),
            shape_index.ToString(), broadcast_user->name());
        if (shape_index.size() == 1) {
          // Have a shape index, this broadcast must be going into a tuple
          // (because the shape index is meant to be a tuple index, not a use
          // index). Use only the index from which we arrived here, as any other
          // index might not be expecting host memory.
          CHECK(matched_copy == nullptr)
              << "Expecting empty shape_index for copy op: "
              << matched_copy->name();
          CHECK_EQ(instruction->opcode(), HloOpcode::kTuple)
              << "Expecting a tuple when shape index has ndim>0";
          ABSL_RETURN_IF_ERROR(broadcast_user->ReplaceOperandWith(shape_index[0],
                                                             allocate_buffer));
        } else {
          // Any shape index larger than 1 would mean that the broadcast
          // produces a tuple, which is not possible.
          CHECK_EQ(shape_index.size(), 0)
              << "Only other supported shape index size is 0";
          if (matched_copy != nullptr) {
            CHECK_EQ(matched_copy->user_count(), 1);
            ABSL_RETURN_IF_ERROR(matched_copy->ReplaceAllUsesWith(allocate_buffer));
            ABSL_RETURN_IF_ERROR(
                matched_copy->parent()->RemoveInstruction(matched_copy));
          } else {
            // Ideally, we'd like to know via which index we arrived here, but
            // we do not. We'll look up at which indices this broadcast is used.
            const auto operand_indices =
                broadcast_user->OperandIndices(predecessor_instruction);
            // 0 uses would be a hard error, as that would mean there is a bug
            // in the GetPredecessors function. If there are more than 1 uses,
            // we do not know via which use we arrived here and setting all uses
            // as host memory space could be incorrect.
            CHECK_EQ(operand_indices.size(), 1)
                << "Only a single use is currently supported";
            ABSL_RETURN_IF_ERROR(broadcast_user->ReplaceOperandWith(
                operand_indices[0], allocate_buffer));
          }
        }
        if (predecessor_instruction->user_count() == 0) {
          // No remaining users. Remove the broadcast.
          VLOG(3) << absl::StreamFormat(
              "Broadcast \"%s\" has no remaining users; removing.",
              predecessor_instruction->name());
          ABSL_RETURN_IF_ERROR(predecessor_instruction->parent()->RemoveInstruction(
              predecessor_instruction));
        }
      } else {
        queue.push(predecessor);
      }
    }
  }
  if (!found_broadcast) {
    return InvalidArgument(
        "DynamicUpdateSlice \"%s\"'s first operand is not the "
        "result of a broadcast.",
        dynamic_update_slice->name());
  }
  return absl::OkStatus();
}

absl::Status HostOffloader::DynamifySlice(HloInstruction* slice) {
  std::vector<HloInstruction*> start_constants;
  for (int64_t start : slice->slice_starts()) {
    HloInstruction* constant = slice->parent()->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(start)));
    start_constants.push_back(constant);
  }
  std::vector<int64_t> slice_sizes;
  slice_sizes.reserve(slice->slice_limits().size());
  for (int i = 0; i < slice->slice_limits().size(); ++i) {
    slice_sizes.push_back(slice->slice_limits()[i] - slice->slice_starts()[i]);
  }
  HloInstruction* new_ds =
      slice->parent()->AddInstruction(HloInstruction::CreateDynamicSlice(
          slice->shape(), slice->mutable_operand(0), start_constants,
          slice_sizes));
  ABSL_RETURN_IF_ERROR(slice->ReplaceAllUsesWith(new_ds));
  VLOG(2) << absl::StreamFormat(
      "Changed slice \"%s\" into dynamic slice \"%s\"", slice->name(),
      new_ds->name());
  ABSL_RETURN_IF_ERROR(slice->parent()->RemoveInstruction(slice));
  return absl::OkStatus();
}

absl::StatusOr<bool> HostOffloader::ApplySchedulingFix(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                   HloAliasAnalysis::Run(module, alias_info_));
  auto uses_parameter_buffer = [&](HloInstruction* hlo) {
    for (const HloBuffer* buffer : alias_analysis->ComputeBuffersAt(hlo)) {
      for (const HloValue* value : buffer->values()) {
        for (const HloPosition& pos : value->positions()) {
          if (absl::c_linear_search(hlo->parent()->parameter_instructions(),
                                    pos.instruction)) {
            return true;
          }
        }
      }
    }
    return false;
  };
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    if (computation == computation->parent()->entry_computation()) {
      continue;
    }
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (instruction->opcode() != HloOpcode::kDynamicUpdateSlice) {
        continue;
      }
      if (instruction->shape().layout().memory_space() !=
          Layout::kHostMemorySpace) {
        continue;
      }
      // Replace DynamicUpdateSlice's 1st operand with a copy in case it
      // used parameter buffer directly because in case of aliasing with loop
      // parameters control dependencies can mess with scheduling.
      HloInstruction* operand = instruction->mutable_operand(1);
      if (uses_parameter_buffer(operand)) {
        HloInstruction* copy =
            instruction->parent()->AddInstruction(HloInstruction::CreateUnary(
                operand->shape(), HloOpcode::kCopy, operand));
        VLOG(5) << "Added copy " << std::quoted(copy->name())
                << " for DynamicUpdateSlice " << instruction->name()
                << "'s 1st operand " << operand->name();
        ABSL_RETURN_IF_ERROR(instruction->ReplaceOperandWith(1, copy));
        changed = true;
      }
    }
  }
  return changed;
}

namespace {

absl::Status ValidateAsyncComputationStructure(HloComputation* computation) {
  for (HloInstruction* instr : computation->instructions()) {
    if (instr->opcode() == HloOpcode::kParameter || instr->IsRoot()) {
      continue;
    }

    return InternalStrCat("Unexpected instruction found in async computation: ",
                          instr->ToString());
  }

  return absl::OkStatus();
}

// Updates memory space for all outputs of the host offloaded computation
// (associated with `call_start`) that are ONLY used on host. NOTE: We also
// remove redundant copies to host, if any.
absl::StatusOr<bool> UpdateMemorySpaceForHostOffloadedOutputs(
    HloInstruction* call_start,
    ShapeTree<std::vector<InstructionAndShapeIndex>> host_instrs_tree) {
  // Keep track of MoveToHost instructions that need to be removed.
  std::vector<InstructionAndShapeIndex> to_replace;

  HloComputation* called_computation = call_start->async_wrapped_computation();
  ABSL_RETURN_IF_ERROR(ValidateAsyncComputationStructure(called_computation));
  HloInstruction* root = called_computation->root_instruction();
  Shape* root_shape = root->mutable_shape();

  host_instrs_tree.ForEachMutableElement(
      [&](ShapeIndex output_index,
          std::vector<InstructionAndShapeIndex>* instruction_and_shape_indexes)
          -> void {
        for (InstructionAndShapeIndex& instr_and_shape :
             *instruction_and_shape_indexes) {
          // If instruction is MoveToHost, we will replace usage.
          if (instr_and_shape.instruction->IsCustomCall(
                  memory_annotations::kMoveToHostCustomCallTarget)) {
            to_replace.push_back(instr_and_shape);
            continue;
          }

          SetMemorySpace(ShapeUtil::GetMutableSubshape(
                             instr_and_shape.instruction->mutable_shape(),
                             instr_and_shape.shape_index),
                         Layout::kHostMemorySpace);
        }

        if (!instruction_and_shape_indexes->empty()) {
          // Update the memory space for the output of the computation call
          // itself.
          SetMemorySpace(
              ShapeUtil::GetMutableSubshape(root_shape, output_index),
              Layout::kHostMemorySpace);
        }
      });
  bool modified = false;
  // Remove MoveToHost usage.
  for (InstructionAndShapeIndex& instr_and_shape : to_replace) {
    modified = true;
    HloInstruction* pred = instr_and_shape.instruction->mutable_operand(0);
    ABSL_RETURN_IF_ERROR(instr_and_shape.instruction->ReplaceAllUsesWith(pred));
  }

  return modified;
}

// Additional checks (does not run IsValidDuringPureMemoryOffload) to determine
// if the respective tensor can be on host.
bool ExtraCheckForValidUsageOnHostForHostOffloadedOutputs(
    const Shape& entry_computation_shape,
    InstructionAndShapeIndex& instruction_and_shape_index) {
  HloInstruction* instruction = instruction_and_shape_index.instruction;
  ShapeIndex& shape_index = instruction_and_shape_index.shape_index;

  // We respect entry computation layout. So for the cases where the
  // outputs are not expected on host, we bail.
  if (instruction->IsRoot() && instruction->parent()->IsEntryComputation()) {
    if (ShapeUtil::GetSubshape(entry_computation_shape, shape_index)
            .layout()
            .memory_space() != Layout::kHostMemorySpace) {
      return false;
    }
  }

  // For custom calls, we conservatively only accept MoveToHost.
  // For MoveToDevice, this could be re-considered, or done as part of a
  // generic redundant copies removal.
  if (instruction->opcode() == HloOpcode::kCustomCall &&
      instruction->custom_call_target() !=
          memory_annotations::kMoveToHostCustomCallTarget) {
    return false;
  }

  // TODO(b/347101407): To also consider host async computations, as we
  // extend GetSuccessors to properly treat it.
  if (instruction->opcode() == HloOpcode::kAsyncStart ||
      instruction->opcode() == HloOpcode::kAsyncDone) {
    return false;
  }

  return true;
}

bool RemoveHostMemorySpaceFromAllShapes(HloModule* module) {
  bool changed = false;
  for (HloComputation* computation : module->computations()) {
    for (HloInstruction* instruction : computation->instructions()) {
      ShapeUtil::ForEachMutableLeafShape(
          instruction->mutable_shape(),
          [&](Shape* subshape, const ShapeIndex& index) {
            if (subshape->has_layout() &&
                subshape->layout().memory_space() == Layout::kHostMemorySpace) {
              subshape->mutable_layout()->set_memory_space(
                  Layout::kDefaultMemorySpace);
              changed = true;
            }
          });
    }
  }
  return changed;
}

}  // namespace

absl::StatusOr<bool> HostOffloader::HandleRedundantCopiesBackToHost(
    const HloModule* module, HloInstruction* instruction) {
  HloAsyncInstruction* call_start = Cast<HloAsyncInstruction>(instruction);

  CHECK_EQ(call_start->users().size(), 1);
  HloInstruction* call_done = call_start->users()[0];

  const Shape& entry_computation_shape =
      module->entry_computation_layout().result_layout().shape();
  const CallGraph& call_graph = GetOrBuildCallGraph(module);

  // We collect all usages per output index, stopping at any non host
  // instruction.
  Shape* done_shape = call_done->mutable_shape();
  ShapeTree<std::vector<InstructionAndShapeIndex>> host_instrs_tree(done_shape);

  ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachMutableLeafShapeWithStatus(
      done_shape, [&](Shape* subshape, const ShapeIndex& output_shape_index) {
        if (subshape->IsToken()) {
          return absl::OkStatus();
        }
        std::queue<InstructionAndShapeIndex> queue;
        queue.push(InstructionAndShapeIndex(call_done, output_shape_index));

        // async-start packs the (inputs, outputs, context) in a tuple.
        constexpr int64_t kShapeTupleOutputIndexInAsyncStart = 1;
        std::vector<int32_t> start_shape_index_vec;
        start_shape_index_vec.push_back(kShapeTupleOutputIndexInAsyncStart);
        start_shape_index_vec.insert(start_shape_index_vec.end(),
                                     output_shape_index.begin(),
                                     output_shape_index.end());
        ShapeIndex start_shape_index = {start_shape_index_vec.begin(),
                                        start_shape_index_vec.end()};

        // TODO(b/347101407): Start from async-start and trace through the
        // computation as well in GetSuccessors instead of having to manually
        // add async-done and update the async computation separately.
        host_instrs_tree.mutable_element(output_shape_index)
            ->push_back(
                InstructionAndShapeIndex(call_start, start_shape_index));
        host_instrs_tree.mutable_element(output_shape_index)
            ->push_back(
                InstructionAndShapeIndex(call_done, output_shape_index));

        bool host_only = true;
        // Keep track if the output of the host offloading computation is also
        // an output of the entry computation. Temporaries are conservatively
        // kept on HBM.
        //
        // TODO(b/347101407): Better use AliasAnalysis here to trace host
        // compute outputs to entry compute outputs instead. NOTE: The current
        // algorithm only tracks accepted host offloading operations which
        // operate on the same tensor.
        bool entry_compute_output = false;

        while (!queue.empty() && host_only) {
          InstructionAndShapeIndex instruction_and_shape_index = queue.front();
          queue.pop();

          // TODO(b/347101407): GetSuccessors only follows parameters that alias
          // in async computations. In the cases where it does not, the async
          // computation (start & done) are not returned as we stop before going
          // through the host computation. For now, since we bail if outputs of
          // host computations flow into another host computation, check outside
          // of GetSuccessors and if we do have async-starts successors, bail.
          for (HloInstruction* user :
               instruction_and_shape_index.instruction->users()) {
            if (user->opcode() == HloOpcode::kAsyncStart) {
              host_only = false;
              break;
            }
          }

          ABSL_ASSIGN_OR_RETURN(std::vector<InstructionAndShapeIndex> successors,
                           host_offload_utils::GetSuccessors(
                               InstructionAndShapeIndex(
                                   instruction_and_shape_index.instruction,
                                   instruction_and_shape_index.shape_index),
                               call_graph));

          // Check if any of the successors needs to be on device.
          for (InstructionAndShapeIndex& successor : successors) {
            if (!host_offload_utils::IsValidDuringPureMemoryOffload(
                    successor.instruction) ||
                !ExtraCheckForValidUsageOnHostForHostOffloadedOutputs(
                    entry_computation_shape, successor)) {
              host_only = false;
              break;
            }

            if (successor.instruction->IsRoot() &&
                successor.instruction->parent()->IsEntryComputation()) {
              entry_compute_output = true;
            }

            queue.push(successor);
            host_instrs_tree.mutable_element(output_shape_index)
                ->push_back(successor);
          }
        }

        if (!host_only || !entry_compute_output) {
          host_instrs_tree.mutable_element(output_shape_index)->clear();
        }

        return absl::OkStatus();
      }));

  // Update memory space for the host_offloading outputs that never get used on
  // device.
  return UpdateMemorySpaceForHostOffloadedOutputs(call_start, host_instrs_tree);
}

absl::StatusOr<bool> HostOffloader::ProcessNextMoveToHostInstr(
    HloComputation* computation) {
  for (HloInstruction* instruction : computation->MakeInstructionPostOrder()) {
    if (instruction->IsCustomCall(
            memory_annotations::kMoveToHostCustomCallTarget)) {
      ABSL_ASSIGN_OR_RETURN(bool removed_move_to_host,
                       HandleMoveToHostCustomCall(instruction));
      if (removed_move_to_host) {
        return true;
      }
    }

    if (instruction->has_called_computations()) {
      for (HloComputation* called_comp : instruction->called_computations()) {
        ABSL_ASSIGN_OR_RETURN(bool removed_move_to_host,
                         ProcessNextMoveToHostInstr(called_comp));
        if (removed_move_to_host) {
          return true;
        }
      }
    }
  }
  return false;
}

absl::StatusOr<bool> HostOffloader::HandleDynamicUpdateSlices() {
  bool changed = false;
  for (HloInstruction* dus : dynamic_update_slices_seen_) {
    // Look at the memory spaces of the operand and update. These should have
    // already been updated by host memory space propagation. Maybe update this
    // DynamicUpdateSlice depending on what memory space they are and whether or
    // not the update had a MoveToHost annotation.
    const int64_t operand_memory_space =
        dus->operand(0)->shape().layout().memory_space();
    const int64_t update_memory_space =
        dus->operand(1)->shape().layout().memory_space();
    const bool host_to_host = update_memory_space == Layout::kHostMemorySpace &&
                              operand_memory_space == Layout::kHostMemorySpace;
    const bool host_to_device =
        update_memory_space == Layout::kHostMemorySpace &&
        operand_memory_space == Layout::kDefaultMemorySpace;
    const bool device_to_host =
        update_memory_space == Layout::kDefaultMemorySpace &&
        operand_memory_space == Layout::kHostMemorySpace;
    const bool device_to_device =
        update_memory_space == Layout::kDefaultMemorySpace &&
        operand_memory_space == Layout::kDefaultMemorySpace;
    if (host_to_device) {
      // This is only supported via host compute.
      if (dus->GetModule()
              ->config()
              .debug_options()
              .xla_disable_automatic_host_compute_offload()) {
        return absl::InvalidArgumentError(
            "Automatic host compute offloading is disabled.");
      }
      host_offload_utils::SetHostComputeFrontendAttribute(*dus);
      changed = true;
    } else if (host_to_host) {
      // Host to host. Execute as host compute. Also set as host memory space.
      if (dus->GetModule()
              ->config()
              .debug_options()
              .xla_disable_automatic_host_compute_offload()) {
        return absl::InvalidArgumentError(
            "Automatic host compute offloading is disabled.");
      }
      host_offload_utils::SetHostComputeFrontendAttribute(*dus);
      SetMemorySpace(dus->mutable_shape(), Layout::kHostMemorySpace);
      changed = true;
    } else if (device_to_host) {
      // Operand of dus can be a broadcast that's already moved to host memory
      // space. Look for this case and create an AllocateBuffer for it.
      ABSL_RETURN_IF_ERROR(CreateAllocateBufferForDynamicUpdateSlice(dus));
      changed = true;
    } else if (device_to_device) {
      // Device to device.
      if (absl::c_linear_search(dynamic_update_slices_seen_with_annotation_,
                                dus)) {
        // This DynamicUpdateSlice is used as a pure memory offload. Create a
        // host AllocateBuffer instruction which this DynamicUpdateSlice will
        // update-slice into.
        ABSL_RETURN_IF_ERROR(CreateAllocateBufferForDynamicUpdateSlice(dus));
        changed = true;
      }
    }
  }
  return changed;
}

absl::StatusOr<bool> HostOffloader::HandlePallasKernel(
    HloInstruction* instruction) {
  ABSL_ASSIGN_OR_RETURN(std::vector<int64_t> memory_space_colors,
                   GetPallasCustomCallOutputMemorySpaces(instruction));
  if (instruction->shape().IsArray()) {
    CHECK_EQ(memory_space_colors.size(), 1)
        << "Pallas custom calls with non-tuple output must have exactly "
           "one output memory space color.";
    if (memory_space_colors.at(0) != Layout::kHostMemorySpace) {
      // Does not output to host memory; skip.
      return false;
    }
    ABSL_ASSIGN_OR_RETURN(bool result, WalkDownHostMemoryOffloadPaths(
                                      InstructionAndShapeIndex(instruction, {}),
                                      /*insert_copy_before=*/false));
    return result;
  }
  CHECK(instruction->shape().IsTuple())
      << "Pallas custom calls must have array or tuple output. Found: "
      << instruction->shape().ToString();
  CHECK_EQ(memory_space_colors.size(),
           instruction->shape().tuple_shapes().size())
      << "Pallas custom calls with tuple outputs must have exactly one output "
         "memory space color per tuple element.";

  // Check the output memory space colors for each tuple element.
  bool changed = false;
  for (int64_t tuple_index = 0; tuple_index < memory_space_colors.size();
       ++tuple_index) {
    const int64_t memory_space_color = memory_space_colors.at(tuple_index);
    if (memory_space_color != Layout::kHostMemorySpace) {
      // Does not output to host memory; skip.
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(bool result,
                     WalkDownHostMemoryOffloadPaths(
                         InstructionAndShapeIndex(instruction, {tuple_index}),
                         /*insert_copy_before=*/false));
    if (result) {
      changed = true;
    }
  }
  return changed;
}

absl::StatusOr<bool> HostOffloader::HandlePallasKernels(HloModule* module) {
  bool changed = false;
  for (HloComputation* computation : module->computations()) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (!instruction->IsCustomCall("tpu_custom_call")) {
        // Is not a pallas kernel; skip.
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(bool this_changed, HandlePallasKernel(instruction));
      changed = changed || this_changed;
    }
  }
  return changed;
}

const CallGraph& HostOffloader::GetOrBuildCallGraph(const HloModule* module) {
  if (call_graph_ == nullptr) {
    call_graph_ = CallGraph::Build(module);
  }
  return *call_graph_;
}

absl::StatusOr<bool> HostOffloader::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Dropped on every exit so that no run sees another run's state.
  absl::Cleanup drop_per_run_state = [this] {
    already_visited_move_to_host_custom_calls_.clear();
    dynamic_update_slices_already_allocated_.clear();
    copies_created_after_.clear();
    already_inserted_copy_before_.clear();
    call_graph_.reset();
    dynamic_update_slices_seen_.clear();
    dynamic_update_slices_seen_with_annotation_.clear();
  };

  // Start by removing all host memory space from all shapes. Host memory space
  // might have been set by other passes, however, this pass is the one which is
  // solely responsible for the propagation of host memory space throughout the
  // entire program.
  bool changed = RemoveHostMemorySpaceFromAllShapes(module);

  // Remove redundant copies to and from host (conservatively) starting
  // from the outputs of the host offloaded computations. Iterate over all
  // instructions and look for XLA host offload annotations.
  bool changed_in_loop;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (host_offload_utils::IsHostAsyncStart(instruction)) {
        ABSL_ASSIGN_OR_RETURN(changed_in_loop,
                         HandleRedundantCopiesBackToHost(module, instruction));
        changed = changed || changed_in_loop;
      }
    }
  }

  ABSL_ASSIGN_OR_RETURN(const bool input_streaming_changed_module,
                   HandleInputStreaming(module->entry_computation()));
  changed = changed || input_streaming_changed_module;

  ABSL_ASSIGN_OR_RETURN(const bool handled_mosaic, HandlePallasKernels(module));
  changed = changed || handled_mosaic;

  // Since we're modifying the graph as we iterate over it, any time we change
  // it, we need to re-run the loop.
  do {
    changed_in_loop = false;
    // Iterate over the computations in the order that they are executed. This
    // ensures we process "MoveToHost" instructions that are at the beginning of
    // a host memory offload instruction chain.
    ABSL_ASSIGN_OR_RETURN(changed_in_loop,
                     ProcessNextMoveToHostInstr(module->entry_computation()));
    if (changed_in_loop) {
      changed = true;
    }
  } while (changed_in_loop);

  // For other ops, we can immediately know whether or not they need to be
  // converted to host compute. DynamicUpdateSlices are different because they
  // have multiple operands. Only after finishing all host memory space
  // propagation can we know what to do with the DynamicUpdateSlice.
  ABSL_ASSIGN_OR_RETURN(bool any_dus_changed, HandleDynamicUpdateSlices());
  changed = changed || any_dus_changed;

  // Run only after all host-memory propagation (including
  // HandleDynamicUpdateSlices) has marked every host-resident while operand.
  ABSL_RETURN_IF_ERROR(ValidateWhileLoopMemorySpaces(module, execution_threads));

  // Remove all MoveToDevice custom calls.
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (instruction->IsCustomCall(
              memory_annotations::kMoveToDeviceCustomCallTarget)) {
        ABSL_ASSIGN_OR_RETURN(bool result,
                         HandleMoveToDeviceCustomCall(instruction));
        changed = changed || result;
      }
    }
  }

  ABSL_ASSIGN_OR_RETURN(bool applied_scheduling_fix,
                   ApplySchedulingFix(module, execution_threads));
  changed = changed || applied_scheduling_fix;

  // Finally, run CSE to do a little cleanup.
  HloCSE cse(/*is_layout_sensitive=*/true);
  ABSL_ASSIGN_OR_RETURN(bool cse_changed, cse.Run(module, execution_threads));
  changed = changed || cse_changed;

  return changed;
}

}  // namespace xla
