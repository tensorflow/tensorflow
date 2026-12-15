/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/command_executor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/annotation.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_state.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/runtime/buffer_use.h"
#include "xla/runtime/execution_graph.h"
#include "xla/runtime/resource_use.h"
#include "xla/service/buffer_allocation.h"
#include "xla/stream_executor/gpu/scoped_command_buffer_annotation.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "tsl/profiler/lib/scoped_annotation.h"

namespace xla::gpu {

namespace {
// An adaptor from Command to ExecutionGraph::Operation for building an
// execution graph from a command sequence.
class CommandOperation : public ExecutionGraph::Operation {
 public:
  explicit CommandOperation(const Command* cmd,
                            absl::Span<const ResourceUse> extra_resources = {})
      : name_(absl::StrFormat("cmd %s: %s", cmd->ToString(0),
                              cmd->profile_annotation())),
        cmd_(cmd),
        buffers_(CollectBufferUses(cmd)),
        resources_({ResourceUse::Write(cmd->token())}) {
    resources_.insert(resources_.end(), extra_resources.begin(),
                      extra_resources.end());
  }

  absl::string_view name() const final { return name_; }
  absl::Span<const BufferUse> BufferUses() const final { return buffers_; }
  absl::Span<const ResourceUse> ResourceUses() const final {
    return resources_;
  }

  const Command* cmd() const { return cmd_; }

  std::string ToString() const final {
    std::vector<std::string> resource_reprs;
    resource_reprs.reserve(resources_.size());
    for (const ResourceUse& use : resources_) {
      absl::string_view access =
          use.access() == ResourceUse::kRead ? "read" : "write";
      absl::string_view kind = Resource::ToString(use.resource()->kind());
      resource_reprs.push_back(
          absl::StrFormat("%s@%p(%s)", kind, use.resource().get(), access));
    }
    return absl::StrFormat("%s resources=[%s]", cmd_->ToString(0),
                           absl::StrJoin(resource_reprs, ", "));
  }

 private:
  static Command::BufferUses CollectBufferUses(const Command* cmd) {
    absl::flat_hash_set<BufferUse> buffers;
    cmd->Walk([&](const Command* command) {
      auto command_buffers = command->buffer_uses();
      buffers.insert(command_buffers.begin(), command_buffers.end());
    });
    return {buffers.begin(), buffers.end()};
  }

  std::string name_;
  const Command* cmd_;
  Command::BufferUses buffers_;
  Command::ResourceUses resources_;
};

void VlogOperations(const std::vector<CommandOperation>& operations) {
  if (VLOG_IS_ON(2)) {
    for (const CommandOperation& op : operations) {
      VLOG(2) << op.ToString();
    }
  }
}

std::vector<CommandOperation> CreateCommandOperationsWithConcurrentMode(
    const CommandSequence& commands,
    absl::Span<const Command::ResourceUses> extra_resources) {
  VLOG(3) << "CreateCommandOperations with synchronization mode: Concurrent";
  std::vector<CommandOperation> operations;
  operations.reserve(commands.size());

  // For concurrent synchronization mode, pass in buffer and resources for
  // dependency inference.
  for (size_t i = 0; i < commands.size(); ++i) {
    operations.emplace_back(commands[i], extra_resources.empty()
                                             ? absl::Span<const ResourceUse>{}
                                             : extra_resources[i]);
  }

  VlogOperations(operations);
  return operations;
}

// Removes duplicate commands while preserving insertion order. GPU graph APIs
// (e.g. cuGraphAddNode) reject duplicate entries in a node's dependency list,
// which can arise when multiple paths traverse no-op (`nullptr`) commands and
// converge on the same predecessor or external dependency.
void DeduplicateCommands(
    std::vector<const se::CommandBuffer::Command*>& commands) {
  if (commands.size() <= 1) {
    return;
  }
  absl::flat_hash_set<const se::CommandBuffer::Command*> seen;
  seen.reserve(commands.size());
  auto out = commands.begin();
  for (const se::CommandBuffer::Command* cmd : commands) {
    if (seen.insert(cmd).second) {
      *out++ = cmd;
    }
  }
  commands.erase(out, commands.end());
}

}  // namespace

static absl::StatusOr<std::vector<CommandOperation>> CreateCommandOperations(
    const CommandSequence& commands,
    CommandExecutor::SynchronizationMode synchronization_mode,
    absl::Span<const Command::ResourceUses> extra_resources) {
  using Mode = CommandExecutor::SynchronizationMode;
  switch (synchronization_mode) {
    // Building an execution graph works the same for kConcurrent,
    // kConcurrentRegions and kLHS: dependencies are inferred from buffer
    // conflicts and from the resources in `extra_resources`. In kLHS mode the
    // thunk schedule order is expressed by the emitter as token resources.
    case Mode::kConcurrent:
    case Mode::kConcurrentRegions:
    case Mode::kLHS: {
      return CreateCommandOperationsWithConcurrentMode(commands,
                                                       extra_resources);
    }

    case Mode::kSerialize:
    default: {
      return Unimplemented(
          "CreateCommandOperations is only supported for Concurrent/LHS "
          "synchronization mode");
    }
  }
}

absl::StatusOr<CommandExecutor> CommandExecutor::Create(
    CommandSequence commands, SynchronizationMode synchronization_mode,
    std::vector<Command::ResourceUses> extra_resources) {
  std::optional<ExecutionGraph> execution_graph = std::nullopt;

  // In automatic synchronization mode construct an execution graph for the
  // sequence of commands and derive the structure of command dependencies
  // from the buffer use conflicts.
  if (synchronization_mode != SynchronizationMode::kSerialize) {
    ABSL_ASSIGN_OR_RETURN(auto operations,
                     CreateCommandOperations(commands, synchronization_mode,
                                             extra_resources));
    ABSL_ASSIGN_OR_RETURN(execution_graph,
                     ExecutionGraph::Create<CommandOperation>(operations));
    VLOG(3) << "Execution graph: " << execution_graph->ToString();
  }

  return CommandExecutor(synchronization_mode, std::move(commands),
                         std::move(execution_graph),
                         std::move(extra_resources));
}

CommandExecutor::CommandExecutor(
    SynchronizationMode synchronization_mode, CommandSequence commands,
    std::optional<ExecutionGraph> execution_graph,
    std::vector<Command::ResourceUses> extra_resources)
    : synchronization_mode_(synchronization_mode),
      commands_(std::move(commands)),
      execution_graph_(std::move(execution_graph)),
      extra_resources_(std::move(extra_resources)) {
  // Walk all nested commands and collect all buffers used by this executor.
  commands_.Walk([&](const Command* command) {
    Command::BufferUses buffer_uses = command->buffer_uses();
    buffer_uses_.insert(buffer_uses.begin(), buffer_uses.end());
    requires_update_on_initialize_ |= command->requires_update_on_initialize();
    requires_update_on_execute_ |= command->requires_update_on_execute();
  });

  // Buffer allocations referenced by all buffer uses.
  absl::btree_set<BufferAllocation::Index> allocs_indices;
  for (const BufferUse& buffer_use : buffer_uses_) {
    allocs_indices.insert(buffer_use.slice().index());
  }
  allocs_indices_.assign(allocs_indices.begin(), allocs_indices.end());

  // Iterate over the commands in the top level command sequence to build a
  // mapping from command index to allocation indices.
  for (Command* cmd : commands_) {
    absl::btree_set<BufferAllocation::Index> cmd_allocs_indices;
    cmd->Walk([&](const Command* command) {
      for (const BufferUse& buffer_use : command->buffer_uses()) {
        cmd_allocs_indices.insert(buffer_use.slice().index());
      }
    });

    // Record buffer allocations indices referenced by the `cmd`.
    cmd_allocs_indices_.emplace_back(cmd_allocs_indices.begin(),
                                     cmd_allocs_indices.end());
  }
}

absl::Status CommandExecutor::Prepare(const Thunk::PrepareParams& params) {
  for (auto& command : commands_) {
    ABSL_RETURN_IF_ERROR(command->Prepare(params));
  }
  return absl::OkStatus();
}

absl::Status CommandExecutor::Initialize(
    const Thunk::InitializeParams& params) {
  for (auto& command : commands_) {
    ABSL_RETURN_IF_ERROR(command->Initialize(params));
  }
  return absl::OkStatus();
}

// A helper function that logs the details of a given command sequence for
// debugging purposes only.
static void VlogCommandSequenceDetails(const CommandSequence& commands) {
  if (!VLOG_IS_ON(5)) {
    return;
  }

  int64_t input_count = 0;
  int64_t output_count = 0;
  int64_t temp_count = 0;
  int64_t input_temp_count = 0;
  int64_t output_temp_count = 0;
  int64_t input_output_count = 0;
  int64_t input_temp_output_count = 0;

  absl::flat_hash_map<std::string, int64_t> input_cmds;
  absl::flat_hash_map<std::string, int64_t> output_cmds;
  absl::flat_hash_map<std::string, int64_t> temp_cmds;
  absl::flat_hash_map<std::string, int64_t> input_temp_cmds;
  absl::flat_hash_map<std::string, int64_t> output_temp_cmds;
  absl::flat_hash_map<std::string, int64_t> input_output_cmds;
  absl::flat_hash_map<std::string, int64_t> input_temp_output_cmds;

  for (const auto& cmd : commands) {
    bool has_input = false;
    bool has_output = false;
    bool has_temp = false;

    for (const auto& buffer : cmd->buffer_uses()) {
      if (buffer.slice().allocation()->IsPreallocatedTempBuffer()) {
        has_temp = true;
      }
      if (buffer.slice().allocation()->is_entry_computation_parameter()) {
        has_input = true;
      }
      if (buffer.slice().allocation()->maybe_live_out()) {
        has_output = true;
      }
    }

    std::string cmd_name = std::string(Thunk::KindToString(cmd->kind()));

    if (has_input && !has_output && !has_temp) {
      input_count++;
      input_cmds[cmd_name]++;
    }
    if (!has_input && has_output && !has_temp) {
      output_count++;
      output_cmds[cmd_name]++;
    }
    if (!has_input && !has_output && has_temp) {
      temp_count++;
      temp_cmds[cmd_name]++;
    }
    if (has_input && !has_output && has_temp) {
      input_temp_count++;
      input_temp_cmds[cmd_name]++;
    }
    if (!has_input && has_output && has_temp) {
      output_temp_count++;
      output_temp_cmds[cmd_name]++;
    }
    if (has_input && has_output && !has_temp) {
      input_output_count++;
      input_output_cmds[cmd_name]++;
    }
    if (has_input && has_output && has_temp) {
      input_temp_output_count++;
      input_temp_output_cmds[cmd_name]++;
    }
  }

  auto print_cmds = [](const absl::flat_hash_map<std::string, int64_t>& cmds) {
    std::string s;
    for (const auto& [name, count] : cmds) {
      absl::StrAppend(&s, "\n    ", name, ": ", count);
    }
    return s;
  };

  VLOG(5) << "CommandExecutor allocation summary:\n"
          << "  Total commands                                 : "
          << commands.size() << "\n"
          << "  ------------------------------------------------\n"
          << "  Commands consuming input buffer                : "
          << input_count << print_cmds(input_cmds) << "\n"
          << "  Commands consuming output buffer               : "
          << output_count << print_cmds(output_cmds) << "\n"
          << "  Commands consuming temp buffer                 : " << temp_count
          << print_cmds(temp_cmds) << "\n"
          << "  Commands consuming input, temp buffers         : "
          << input_temp_count << print_cmds(input_temp_cmds) << "\n"
          << "  Commands consuming output, temp buffers        : "
          << output_temp_count << print_cmds(output_temp_cmds) << "\n"
          << "  Commands consuming input, output buffers       : "
          << input_output_count << print_cmds(input_output_cmds) << "\n"
          << "  Commands consuming input, temp, output buffers : "
          << input_temp_output_count << print_cmds(input_temp_output_cmds);
}

absl::Status CommandExecutor::Record(const Thunk::ExecuteParams& execute_params,
                                     const Command::RecordParams& record_params,
                                     se::CommandBuffer* command_buffer,
                                     RecordId record_id) {
  if (command_buffer->state() == se::CommandBuffer::State::kFinalized) {
    ABSL_RETURN_IF_ERROR(command_buffer->Update());
  }

  if (command_buffer->state() == se::CommandBuffer::State::kUpdate) {
    ABSL_RETURN_IF_ERROR(
        RecordUpdate(execute_params, record_params, command_buffer, record_id));
  } else {
    ABSL_RETURN_IF_ERROR(RecordCreate(execute_params, record_params, command_buffer,
                                 /*dependencies=*/{}, record_id)
                        .status());
  }

  return command_buffer->Finalize();
}

absl::StatusOr<std::vector<const se::CommandBuffer::Command*>>
CommandExecutor::RecordCreate(
    const Thunk::ExecuteParams& execute_params,
    const Command::RecordParams& record_params,
    se::CommandBuffer* command_buffer,
    absl::Span<const se::CommandBuffer::Command* const> dependencies,
    RecordId record_id) const {
  // Command buffer must be in create state.
  ABSL_RETURN_IF_ERROR(CheckCommandBufferState(command_buffer,
                                          se::CommandBuffer::State::kCreate));

  VLOG(1) << absl::StreamFormat(
      "Record create %d commands into command buffer %p: dependencies=%d, "
      "record_id=%v",
      commands_.size(), command_buffer, dependencies.size(), record_id);
  uint64_t start_micros = tsl::Env::Default()->NowMicros();

  // Short-circuit if there are no commands to record, forwarding incoming
  // dependencies so subsequent executors stay ordered after predecessors.
  if (commands_.empty()) {
    return std::vector<const se::CommandBuffer::Command*>(dependencies.begin(),
                                                          dependencies.end());
  }

  auto* state = command_buffer->GetOrConstructResource<CommandExecutorsState>();
  RecordedCommands& recorded_commands =
      state->recorded_commands[std::make_pair(this, record_id)];

  // Check that this executor was not already recorded into the command buffer.
  if (!recorded_commands.empty()) {
    return Internal(
        "Recorded commands are not empty (size %d). Command executor can be "
        "recorded into the command buffer at most once. After it was recorded "
        "it can be only updated",
        recorded_commands.size());
  }

  // Collect sink commands while recording the command sequence.
  std::vector<const se::CommandBuffer::Command*> sink_commands;
  bool has_noop_sink = false;

  for (CommandId id = 0; id < commands_.size(); ++id) {
    Command* command = commands_[id];

    std::optional<tsl::profiler::ScopedAnnotation> annotation =
        GetInstructionAnnotation(command->profile_annotation());

    // Skip recording collective commands if mock collectives are enabled.
    if (execute_params.mock_collectives && command->IsCollective()) {
      continue;
    }

    // Builds the annotation only while telemetry recording is on: this runs
    // for every command on every record.
    stream_executor::ScopedCommandBufferAnnotation cb_annotation([&] {
      return GetInstructionAnnotationString(command->profile_annotation());
    });

    std::vector<const se::CommandBuffer::Command*> command_dependencies =
        Dependencies(record_params, command_buffer, id, record_id,
                     dependencies);

    // Source command must depend on external dependencies passed by the
    // caller, internal commands dependencies are defined by the command
    // sequence structure (buffer and resource dependencies). Both cases are
    // handled by `Dependencies`.
    auto record_action = Command::RecordCreate{command_dependencies};

    ABSL_ASSIGN_OR_RETURN(const se::CommandBuffer::Command* recorded_command,
                     command->Record(execute_params, record_params,
                                     std::move(record_action), command_buffer));

    // Collect sink commands as external dependencies for the next command
    // sequence recorded into the same command buffer. If a sink command is a
    // no-op (`nullptr`), forward its dependencies so ordering is preserved.
    if (IsSink(id)) {
      if (recorded_command != nullptr) {
        sink_commands.push_back(recorded_command);
      } else {
        has_noop_sink = true;
        sink_commands.insert(sink_commands.end(), command_dependencies.begin(),
                             command_dependencies.end());
      }
    }

    recorded_commands.push_back(recorded_command);
  }

  if (has_noop_sink) {
    // Multiple no-op sinks can forward the same predecessor or external
    // dependency; deduplicate so downstream graph nodes do not receive
    // duplicate dependency edges.
    DeduplicateCommands(sink_commands);
  }

  uint64_t end_micros = tsl::Env::Default()->NowMicros();
  VLOG(1) << absl::StreamFormat(
      "Created %d commands in %d μs (num sink commands: %d)", commands_.size(),
      end_micros - start_micros, sink_commands.size());

  // Log the details of a created command buffer if it is the primary one.A
  if (command_buffer->mode() == se::CommandBuffer::Mode::kPrimary) {
    VlogCommandSequenceDetails(commands_);
  }

  return sink_commands;
}

absl::Status CommandExecutor::RecordUpdate(
    const Thunk::ExecuteParams& execute_params,
    const Command::RecordParams& record_params,
    se::CommandBuffer* command_buffer, RecordId record_id) const {
  VLOG(1) << absl::StreamFormat(
      "Record update %d commands into command buffer %p: record_id=%v",
      commands_.size(), command_buffer, record_id);
  uint64_t start_micros = tsl::Env::Default()->NowMicros();

  // Command buffer must be already prepared for recording updates.
  ABSL_RETURN_IF_ERROR(CheckCommandBufferState(command_buffer,
                                          se::CommandBuffer::State::kUpdate));

  // Short-circuit if there are no commands to update.
  if (commands_.empty()) {
    return absl::OkStatus();
  }

  auto* state = command_buffer->GetOrConstructResource<CommandExecutorsState>();
  CommandExecutorsState::Key key = std::make_pair(this, record_id);
  RecordedCommands& recorded_commands = state->recorded_commands[key];

  if (execute_params.persistent_alloc_indices.has_value()) {
    DCHECK(absl::c_is_sorted(*execute_params.persistent_alloc_indices))
        << "Persistent allocs must be sorted: "
        << absl::StrJoin(*execute_params.persistent_alloc_indices, ", ");
  }

  // Check if command `id` has to be updated based on the buffer allocations
  // that changed since the last call to `Record`.
  auto skip_command_update = [&](CommandId id) {
    // If we don't know what allocations changed since the last call to
    // `Record` we must always update the command.
    if (!record_params.updated_allocs) {
      return false;
    }

    Command* command = commands_[id];

    if (command->requires_update_on_execute()) {
      return false;
    }

    const bool requires_initialization_update =
        record_params.is_initialization &&
        command->requires_update_on_initialize();

    // Check updated allocations before scanning persistent allocations. In the
    // common steady-state case the updated allocation set is empty, so we can
    // skip the command without traversing the persistent allocation set.
    if (!requires_initialization_update) {
      if (record_params.updated_allocs->empty()) {
        return true;
      }

      DCHECK(absl::c_is_sorted(*record_params.updated_allocs))
          << "Updated allocs must be sorted: "
          << absl::StrJoin(*record_params.updated_allocs, ", ");

      DCHECK(absl::c_is_sorted(cmd_allocs_indices_[id]))
          << "Command allocs must be sorted: "
          << absl::StrJoin(cmd_allocs_indices_[id], ", ");

      // Stop at the first updated allocation instead of materializing the
      // complete intersection. Both allocation lists are sorted.
      if (absl::c_none_of(cmd_allocs_indices_[id],
                          [&](BufferAllocation::Index index) {
                            return absl::c_binary_search(
                                *record_params.updated_allocs, index);
                          })) {
        return true;
      }
    }

    // Persistent allocations keep stable command-buffer-visible addresses. If
    // every allocation referenced by this command is persistent, the command
    // does not need an update, including traced collective commands that also
    // require initialization.
    if (execute_params.persistent_alloc_indices.has_value()) {
      DCHECK(absl::c_is_sorted(cmd_allocs_indices_[id]))
          << "Command allocs must be sorted: "
          << absl::StrJoin(cmd_allocs_indices_[id], ", ");
    }
    if (execute_params.persistent_alloc_indices.has_value() &&
        absl::c_includes(*execute_params.persistent_alloc_indices,
                         cmd_allocs_indices_[id])) {
      return true;
    }

    return false;
  };

  // Check this this executor was correctly recorded into the command buffer.
  if (recorded_commands.size() != commands_.size()) {
    return Internal(
        "The number of recorded commands must match the size of command "
        "sequence: %d vs %d",
        recorded_commands.size(), commands_.size());
  }

  size_t num_skipped_command_updates = 0;

  for (CommandId id = 0; id < commands_.size(); ++id) {
    Command* command = commands_[id];

    // Skip updating collective commands if mock collectives are enabled.
    if (execute_params.mock_collectives && command->IsCollective()) {
      continue;
    }

    // Skip updating command if it doesn't use any of the updated allocations.
    if (skip_command_update(id)) {
      VLOG(3) << "Skip updating command " << command->ToString(0);
      ++num_skipped_command_updates;
      continue;
    }

    // Do not push a per-command ScopedAnnotation during in-place parameter
    // updates: unchanged-buffer commands are skipped above (leaving update-time
    // NVTX attribution incomplete even when CUPTI tracks
    // cuGraphExec*NodeSetParams), while full node attribution uses RecordCreate
    // (or --cuda-graph-trace=node:nvtx-precapture for cudaProfilerStart).
    // Commands that rebuild a child graph on RecordUpdate (TracedCommand cache
    // misses, direct TraceCommandBufferFactory::Create callers, and
    // HostExecuteStartThunk::Record) still push their annotation locally.
    // Builds the annotation only while telemetry recording is on: this runs
    // for every command on every record.
    stream_executor::ScopedCommandBufferAnnotation cb_annotation([&] {
      return GetInstructionAnnotationString(command->profile_annotation());
    });
    Command::RecordUpdate record_action{recorded_commands[id]};
    ABSL_ASSIGN_OR_RETURN(recorded_commands[id],
                     command->Record(execute_params, record_params,
                                     std::move(record_action), command_buffer));
  }

  uint64_t end_micros = tsl::Env::Default()->NowMicros();
  VLOG(1) << "Updated " << commands_.size() << " commands in "
          << (end_micros - start_micros) << " μs (skipped "
          << num_skipped_command_updates << " command updates)";

  return absl::OkStatus();
}

absl::Status CommandExecutor::CheckCommandBufferState(
    se::CommandBuffer* command_buffer,
    se::CommandBuffer::State expected_state) const {
  if (command_buffer->state() != expected_state) {
    return Internal("Command buffer must be in %v state, got %v",
                    expected_state, command_buffer->state());
  }
  return absl::OkStatus();
}

bool CommandExecutor::IsSource(CommandId id) const {
  return execution_graph_ ? execution_graph_->is_source(id) : id == 0;
}

bool CommandExecutor::IsSink(CommandId id) const {
  return execution_graph_ ? execution_graph_->is_sink(id)
                          : id + 1 == commands_.size();
}

std::vector<const se::CommandBuffer::Command*> CommandExecutor::Dependencies(
    const Command::RecordParams& record_params,
    se::CommandBuffer* command_buffer, CommandId id, RecordId record_id,
    absl::Span<const se::CommandBuffer::Command* const> external_dependencies)
    const {
  // Collect commands that are dependencies of the command `id`.
  absl::InlinedVector<CommandId, 4> dependencies_ids;

  if (IsSource(id)) {
    VLOG(2) << "Command ID " << id
            << " is a source command, forwarding external dependencies ("
            << external_dependencies.size() << ")";
    return std::vector<const se::CommandBuffer::Command*>(
        external_dependencies.begin(), external_dependencies.end());
  }

  if (execution_graph_) {
    for (const ExecutionGraph::NodeEdge& in_edge :
         execution_graph_->in_edges(id)) {
      dependencies_ids.push_back(in_edge.id);
    }
  } else {
    dependencies_ids.push_back(id - 1);
  }

  auto* state = command_buffer->GetOrConstructResource<CommandExecutorsState>();
  RecordedCommands& recorded_commands =
      state->recorded_commands[std::make_pair(this, record_id)];

  // Collect dependencies from the recorded command state.
  std::vector<const se::CommandBuffer::Command*> dependencies;
  bool has_noop_dependency = false;
  for (CommandId dependency_id : dependencies_ids) {
    DCHECK_LT(dependency_id, recorded_commands.size());
    if (recorded_commands[dependency_id] == nullptr) {
      // Some commands might end up not recording anything into the command
      // buffer, e.g. memcpy commands where source and destination are the
      // same. We have to follow dependencies of such commands to find the
      // real dependencies, so we don't record a command that is immediately
      // ready to execute, as it will create data races.
      has_noop_dependency = true;
      auto deps = Dependencies(record_params, command_buffer, dependency_id,
                               record_id, external_dependencies);
      dependencies.insert(dependencies.end(), deps.begin(), deps.end());
    } else {
      dependencies.push_back(recorded_commands[dependency_id]);
    }
  }

  if (has_noop_dependency) {
    // Following no-op commands can converge on the same predecessor or external
    // dependency; deduplicate because GPU graph APIs (e.g. cuGraphAddNode)
    // reject duplicate entries in a node's dependency list.
    DeduplicateCommands(dependencies);
  }

  return dependencies;
}

const absl::flat_hash_set<BufferUse>& CommandExecutor::buffer_uses() const {
  return buffer_uses_;
}

absl::Span<const BufferAllocation::Index> CommandExecutor::allocs_indices()
    const {
  return allocs_indices_;
}

absl::StatusOr<std::string> CommandExecutor::RenderExecutionGraph() const {
  ExecutionGraph::Renderer* renderer = ExecutionGraph::GetRenderer();
  if (renderer == nullptr) {
    return Unimplemented("No execution graph renderer registered");
  }

  if (synchronization_mode_ == SynchronizationMode::kSerialize) {
    return Unimplemented(
        "Execution graph rendering is only supported for "
        "concurrent/LHS synchronization mode");
  }

  ABSL_ASSIGN_OR_RETURN(auto operations,
                   CreateCommandOperations(commands_, synchronization_mode_,
                                           extra_resources_));
  absl::InlinedVector<const ExecutionGraph::Operation*, 32> operations_ptrs;
  operations_ptrs.reserve(operations.size());
  for (const auto& operation : operations) {
    operations_ptrs.push_back(&operation);
  }

  auto graph_as_string = renderer->GenerateGraphAsString(operations_ptrs);
  return renderer->PublishGraph(graph_as_string);
}

}  // namespace xla::gpu
