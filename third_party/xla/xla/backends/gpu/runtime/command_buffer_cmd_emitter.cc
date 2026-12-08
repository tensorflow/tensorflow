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

#include "xla/backends/gpu/runtime/command_buffer_cmd_emitter.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/node_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/async_execution.h"
#include "xla/backends/gpu/runtime/async_thunk.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_executor.h"
#include "xla/backends/gpu/runtime/conditional_thunk.h"
#include "xla/backends/gpu/runtime/dynamic_slice_fusion_v2_thunk.h"
#include "xla/backends/gpu/runtime/execution_stream_id.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/backends/gpu/runtime/while_thunk.h"
#include "xla/runtime/buffer_use.h"
#include "xla/runtime/resource_use.h"
#include "xla/status_macros.h"
#include "xla/util.h"

namespace xla::gpu {

namespace {
// A context for tracking thunks to commands conversion details.
struct ConversionContext {
  ConversionContext() = default;
  // Not copyable: `current_frontier` may point to `main_stream_frontier`.
  ConversionContext(const ConversionContext&) = delete;
  ConversionContext& operator=(const ConversionContext&) = delete;

  std::vector<Command::ResourceUses> extra_resources;

  // State for kLHS synchronization mode (fork/join dependencies). A stream's
  // frontier is the set of commands the next command on that stream depends
  // on. The main stream is not an `ExecutionStreamId` (see
  // execution_stream_id.h), so it has a dedicated frontier instead of a key in
  // `async_stream_frontiers`.
  Command::ResourceUses main_stream_frontier;
  // Uses node_hash_map for pointer stability: `current_frontier` may point into
  // it while nested async starts insert new streams.
  absl::node_hash_map<ExecutionStreamId, Command::ResourceUses>
      async_stream_frontiers;
  // Frontier of the stream that commands are currently emitted on.
  Command::ResourceUses* current_frontier = &main_stream_frontier;
  absl::flat_hash_map<const AsyncExecution*, Command::ResourceUses>
      async_completions;

  // Locality-domain start commands, keyed by their async execution so the
  // matching done thunks can find them.
  absl::flat_hash_map<const AsyncExecution*, const Command*> locality_starts;
  // Outside kLHS, maps each locality-domain done command to the start command
  // it joins.
  absl::flat_hash_map<const Command*, const Command*> locality_done_to_start;
  // In kConcurrentRegions, records command indices in original program order
  // since `cmd_sequence` is emitted in scheduler output order.
  std::vector<size_t> program_order;

  void Append(CommandSequence& commands, Command* command,
              const ConvertToCommandsOptions& options) {
    if (options.synchronization_mode ==
        CommandExecutor::SynchronizationMode::kLHS) {
      extra_resources.push_back(*current_frontier);
      *current_frontier = {ResourceUse::Read(command->token())};
    }
    commands.Append(command);
  }
};

// A thunk with its concurrent region id in the case where inherited
// region id is used.
struct ThunkWithRegionId {
  Thunk* thunk;
  std::optional<uint64_t> region_id;
};

void FlattenThunksImpl(const ThunkSequence& sequence,
                       const absl::flat_hash_set<uint64_t>& locality_async_ids,
                       std::optional<uint64_t> inherited_region_id,
                       std::vector<ThunkWithRegionId>& thunks) {
  for (const auto& thunk : sequence) {
    std::optional<uint64_t> region_id =
        thunk->concurrent_region_id().has_value()
            ? thunk->concurrent_region_id()
            : inherited_region_id;
    // Additional thunks with nesting must be added here to support
    // concurrent regions.
    if (thunk->kind() == Thunk::Kind::kSequential) {
      FlattenThunksImpl(
          static_cast<const SequentialThunk*>(thunk.get())->thunks(),
          locality_async_ids, region_id, thunks);
    } else if (thunk->kind() == Thunk::Kind::kAsyncStart) {
      const auto* start = static_cast<const AsyncStartThunk*>(thunk.get());
      if (start->execution_stream_id().is_locality_domain()) {
        thunks.push_back({thunk.get(), region_id});
      } else {
        FlattenThunksImpl(start->thunks(), locality_async_ids, region_id,
                          thunks);
      }
    } else if (thunk->kind() == Thunk::Kind::kAsyncDone) {
      const auto* done = static_cast<const AsyncDoneThunk*>(thunk.get());
      if (locality_async_ids.contains(done->async_execution_id().value())) {
        thunks.push_back({thunk.get(), region_id});
      }
    } else {
      thunks.push_back({thunk.get(), region_id});
    }
  }
}

// Returns a flattened list of thunks in the given sequence with their
// concurrent region ids.
// Eg:
// Input:  [A(R1), B(R1), SequentialThunk(R2){C, D}, E(R3)]
// Output: [{A, 1}, {B, 1}, {C, 2}, {D, 2}, {E, 3}]
std::vector<ThunkWithRegionId> FlattenThunks(
    const ThunkSequence& sequence,
    std::optional<uint64_t> inherited_region_id) {
  absl::flat_hash_set<uint64_t> locality_async_ids;
  for (const std::unique_ptr<Thunk>& thunk : sequence) {
    thunk->Walk([&](const Thunk* nested) {
      if (nested->kind() != Thunk::Kind::kAsyncStart) {
        return;
      }
      const auto* start = static_cast<const AsyncStartThunk*>(nested);
      if (start->execution_stream_id().is_locality_domain()) {
        locality_async_ids.insert(start->async_execution_id().value());
      }
    });
  }

  std::vector<ThunkWithRegionId> thunks;
  FlattenThunksImpl(sequence, locality_async_ids, inherited_region_id, thunks);
  return thunks;
}
}  // namespace

// Appends command(s) converted from `sequence` to `cmd_sequence`.
static absl::Status AppendCommands(ConversionContext& ctx,
                                   CommandSequence& cmd_sequence,
                                   const ThunkSequence& sequence,
                                   const ConvertToCommandsOptions& options);

//===----------------------------------------------------------------------===//
// Conversions from Thunk to Command
//===----------------------------------------------------------------------===//

static absl::Status SetOrUpdateCommandBufferExecutors(
    WhileThunk& thunk, const ConvertToCommandsOptions& options) {
  VLOG(1) << "WhileThunk: " << thunk.profile_annotation();
  ABSL_ASSIGN_OR_RETURN(
      CommandExecutor cond_cmds,
      ConvertToCommands(thunk.condition_executor().thunks(), options));
  ABSL_ASSIGN_OR_RETURN(CommandExecutor body_cmds,
                   ConvertToCommands(thunk.body_executor().thunks(), options));

  return thunk.SetOrUpdateCommandBufferExecutors(
      std::move(cond_cmds), std::move(body_cmds), options.enable_loop_unroll);
}

static absl::Status SetOrUpdateCommandBufferBranchExecutors(
    ConditionalThunk& thunk, const ConvertToCommandsOptions& options) {
  std::vector<CommandExecutor> branch_cmds;
  branch_cmds.reserve(thunk.branch_executors().size());
  if (thunk.branch_index_is_bool()) {
    // For boolean predicates, we need to convert the branches in reverse order
    // because the first branch is the "false" branch and the second is "true"
    CHECK_EQ(thunk.branch_executors().size(), 2);
    ABSL_ASSIGN_OR_RETURN(
        branch_cmds.emplace_back(),
        ConvertToCommands(thunk.branch_executors()[1].thunks(), options));
    ABSL_ASSIGN_OR_RETURN(
        branch_cmds.emplace_back(),
        ConvertToCommands(thunk.branch_executors()[0].thunks(), options));
  } else {
    for (const ThunkExecutor& branch_thunk : thunk.branch_executors()) {
      ABSL_ASSIGN_OR_RETURN(CommandExecutor cmds,
                       ConvertToCommands(branch_thunk.thunks(), options));
      branch_cmds.emplace_back(std::move(cmds));
    }
  }
  return thunk.SetOrUpdateCommandBufferBranchExecutors(std::move(branch_cmds));
}

static absl::Status AppendCommands(ConversionContext& ctx,
                                   CommandSequence& cmd_sequence, Thunk& thunk,
                                   const ConvertToCommandsOptions& options) {
  switch (thunk.kind()) {
    case Thunk::Kind::kConditional: {
      auto& conditional_thunk = static_cast<ConditionalThunk&>(thunk);
      ABSL_RETURN_IF_ERROR(
          SetOrUpdateCommandBufferBranchExecutors(conditional_thunk, options));
      ctx.Append(cmd_sequence, &conditional_thunk, options);
      return absl::OkStatus();
    }
    case Thunk::Kind::kAsyncDone: {
      auto& done = static_cast<AsyncDoneThunk&>(thunk);
      if (options.synchronization_mode ==
          CommandExecutor::SynchronizationMode::kLHS) {
        // Join: the parent stream waits for the async stream's frontier. This
        // covers locality-domain regions too, so no done command is emitted.
        if (auto it = ctx.async_completions.find(done.async_execution().get());
            it != ctx.async_completions.end()) {
          Command::ResourceUses& frontier = *ctx.current_frontier;
          frontier.insert(frontier.end(), it->second.begin(), it->second.end());
          ctx.async_completions.erase(it);
        }
        return absl::OkStatus();
      }
      auto start_it = ctx.locality_starts.find(done.async_execution().get());
      if (start_it == ctx.locality_starts.end()) {
        // Generic async done thunks are no-ops in command buffers.
        return absl::OkStatus();
      }
      // Outside kLHS a locality-domain done is an empty join node, ordered by
      // AddLocalityDomainDependencies or the concurrent-region scheduler.
      ctx.Append(cmd_sequence, &done, options);
      ctx.locality_done_to_start[&done] = start_it->second;
      return absl::OkStatus();
    }
    case Thunk::Kind::kWhile: {
      auto& while_thunk = static_cast<WhileThunk&>(thunk);
      ABSL_RETURN_IF_ERROR(SetOrUpdateCommandBufferExecutors(while_thunk, options));
      ctx.Append(cmd_sequence, &while_thunk, options);
      return absl::OkStatus();
    }
    case Thunk::Kind::kDynamicSliceFusion: {
      auto& dynamic_slice_fusion_thunk =
          static_cast<DynamicSliceFusionV2Thunk&>(thunk);
      ABSL_ASSIGN_OR_RETURN(
          CommandExecutor cmds,
          ConvertToCommands(dynamic_slice_fusion_thunk.thunks(), options));
      ABSL_RETURN_IF_ERROR(
          dynamic_slice_fusion_thunk.SetOrUpdateCommandBufferExecutor(
              std::move(cmds)));
      ctx.Append(cmd_sequence, &dynamic_slice_fusion_thunk, options);
      return absl::OkStatus();
    }
    // Sequential thunk does not have any special semantics and we simply inline
    // all nested thunks into command buffer.
    case Thunk::Kind::kSequential:
      return AppendCommands(ctx, cmd_sequence,
                            static_cast<const SequentialThunk&>(thunk).thunks(),
                            options);

    // Generic async starts inline their nested thunk sequence into the command
    // buffer. A locality-domain start instead stays as one region-level child
    // graph command so its work never loses green-context affinity.
    case Thunk::Kind::kAsyncStart: {
      auto& start = static_cast<AsyncStartThunk&>(thunk);
      const bool is_locality_domain =
          start.execution_stream_id().is_locality_domain();
      auto append_locality_start = [&] {
        ctx.locality_starts[start.async_execution().get()] = &start;
        ctx.Append(cmd_sequence, &start, options);
      };
      if (options.synchronization_mode !=
          CommandExecutor::SynchronizationMode::kLHS) {
        if (is_locality_domain) {
          append_locality_start();
          return absl::OkStatus();
        }
        return AppendCommands(ctx, cmd_sequence, start.thunks(), options);
      }
      // Fork: the async body starts from the parent stream's frontier. The
      // parent frontier is left untouched, so later commands on the parent
      // stream do not wait for the async body.
      Command::ResourceUses* parent_frontier = ctx.current_frontier;
      Command::ResourceUses& frontier =
          ctx.async_stream_frontiers[start.execution_stream_id()];
      if (&frontier != parent_frontier) {
        frontier.insert(frontier.end(), parent_frontier->begin(),
                        parent_frontier->end());
      }
      ctx.current_frontier = &frontier;
      if (is_locality_domain) {
        // The domain's stream frontier keeps starts on the same domain in
        // FIFO order, matching their single leased stream.
        append_locality_start();
      } else {
        ABSL_RETURN_IF_ERROR(
            AppendCommands(ctx, cmd_sequence, start.thunks(), options));
      }
      ctx.async_completions[start.async_execution().get()] = frontier;
      ctx.current_frontier = parent_frontier;
      return absl::OkStatus();
    }

    case Thunk::Kind::kCommandBuffer:
      return Internal(
          "Error trying to emit command for a CommandBufferThunk. Input HLO "
          "must already contain command buffers and XLA should not run command "
          "buffer scheduling pass the second time. If it happens in the test, "
          "try explicitly disabling command buffers in tested HLO module.");
    default:
      break;
  }

  if (auto* command = dynamic_cast<Command*>(&thunk)) {
    // Command/thunk hybrids are owned by the input ThunkSequence and outlive
    // the returned CommandSequence, so command sequences borrow them directly.
    ctx.Append(cmd_sequence, command, options);
    return absl::OkStatus();
  }

  return Internal("Unsupported thunk kind: %s",
                  Thunk::KindToString(thunk.kind()));
}

namespace {

// Simple list scheduler for thunks in a concurrent region. Generates a schedule
// with two concurrent lanes (kMaxConcurrentOps). That is, at most two thunks
// are executed concurrently. The schedule may execute thunks out of order to
// achieve better parallelism.
class ConcurrentRegionScheduler {
 public:
  explicit ConcurrentRegionScheduler(absl::Span<Thunk*> thunks) {
    InitializeSuccessors(thunks);
    InitializeInDegrees(thunks);
    Schedule(thunks);
  }

  // Returns the scheduled thunks in topological order.
  const std::vector<Thunk*>& scheduled_thunks() const {
    return scheduled_thunks_;
  }
  // Returns the source nodes of the current region, i.e. the nodes that will
  // execute first.
  const std::vector<Thunk*>& scheduled_source_thunks() const {
    return scheduled_source_thunks_;
  }
  // Returns the sink nodes of the current region, i.e. the nodes that will
  // execute last.
  absl::Span<Thunk* const> scheduled_sink_thunks() const {
    return absl::MakeConstSpan(scheduled_sink_thunks_);
  }
  // Returns artificial dependencies inserted by the scheduler.
  const absl::flat_hash_map<const Thunk*, std::vector<Thunk*>>&
  scheduled_successors() const {
    return scheduled_successors_;
  }

 private:
  // Build map of successors from buffer conflicts among thunks.
  void InitializeSuccessors(absl::Span<Thunk*> thunks) {
    // Pre-compute buffer read-write sets for all thunks in this sequence.
    std::vector<BufferUse::ReadWriteSet> rw_sets(thunks.size());
    for (size_t i = 0; i < thunks.size(); ++i) {
      thunks[i]->Walk(
          [&](auto* thunk) { rw_sets[i].AddAll(thunk->buffer_uses()); });
    }
    for (size_t i = 0; i < thunks.size(); ++i) {
      for (size_t j = i + 1; j < rw_sets.size(); ++j) {
        if (rw_sets[j].HasConflicts(rw_sets[i])) {
          AddSuccessor(thunks[i], thunks[j]);
        }
      }
    }

    // Collect locality starts by async execution ID so matching done thunks can
    // be recognized during the ordered walk below.
    absl::flat_hash_map<uint64_t, Thunk*> locality_starts;
    for (Thunk* thunk : thunks) {
      if (thunk->kind() != Thunk::Kind::kAsyncStart) {
        continue;
      }
      auto* start = static_cast<AsyncStartThunk*>(thunk);
      if (start->execution_stream_id().is_locality_domain()) {
        locality_starts[start->async_execution_id().value()] = start;
      }
    }

    // Preserve locality-domain structured concurrency while scheduling a
    // concurrent region. `parent_thunks` tracks ordinary parent-branch work,
    // `latest_done` tracks the most recent locality join barrier, and
    // `latest_start_by_domain` preserves FIFO ordering on each domain's single
    // leased stream.
    std::vector<Thunk*> parent_thunks;
    Thunk* latest_done = nullptr;
    absl::flat_hash_map<LocalityDomainStreamId, Thunk*> latest_start_by_domain;
    for (Thunk* thunk : thunks) {
      if (thunk->kind() == Thunk::Kind::kAsyncStart) {
        auto* start = static_cast<AsyncStartThunk*>(thunk);
        if (start->execution_stream_id().is_locality_domain()) {
          // A locality start is a child branch. It waits for prior parent work
          // but is not added to `parent_thunks`. Starts on different domains
          // remain independent, while starts on the same domain preserve the
          // FIFO ordering of their shared leased stream.
          for (Thunk* parent : parent_thunks) {
            AddSuccessor(parent, start);
          }
          if (latest_done != nullptr) {
            AddSuccessor(latest_done, start);
          }
          LocalityDomainStreamId domain =
              start->execution_stream_id().locality_domain_id();
          if (auto it = latest_start_by_domain.find(domain);
              it != latest_start_by_domain.end()) {
            AddSuccessor(it->second, start);
          }
          latest_start_by_domain[domain] = start;
          continue;
        }
      }

      if (thunk->kind() == Thunk::Kind::kAsyncDone) {
        auto* done = static_cast<AsyncDoneThunk*>(thunk);
        auto start_it =
            locality_starts.find(done->async_execution_id().value());
        if (start_it != locality_starts.end()) {
          // A locality done joins its matching child and all parent work that
          // precedes the done. It then becomes the latest parent-side barrier.
          AddSuccessor(start_it->second, done);
          for (Thunk* parent : parent_thunks) {
            AddSuccessor(parent, done);
          }
          if (latest_done != nullptr) {
            AddSuccessor(latest_done, done);
          }
          parent_thunks.push_back(done);
          latest_done = done;
          continue;
        }
      }

      // Ordinary work after a locality done must not move before the join.
      if (latest_done != nullptr) {
        AddSuccessor(latest_done, thunk);
      }
      parent_thunks.push_back(thunk);
    }

    // TODO(tjoerg): Thunks support resource dependencies. Though they are
    // currently not used for XLA GPU, support should be added in the future.
  }

  void AddSuccessor(Thunk* predecessor, Thunk* successor) {
    std::vector<Thunk*>& successors = thunks_[predecessor].successors;
    if (absl::c_find(successors, successor) == successors.end()) {
      successors.push_back(successor);
    }
  }

  // Initialize in-degrees of all thunks, based on the successors map.
  void InitializeInDegrees(absl::Span<Thunk*> thunks) {
    for (size_t i = 0; i < thunks.size(); ++i) {
      for (Thunk* successor : thunks_[thunks[i]].successors) {
        thunks_[successor].in_degree++;
      }
    }
    if (VLOG_IS_ON(5)) {
      for (Thunk* thunk : thunks) {
        VLOG(5) << "In-degree of " << thunk->thunk_info().profile_annotation
                << ": " << thunks_[thunk].in_degree;
      }
    }
  }

  // Insert thunks with in-degree 0 into the ready queue. The queue is divided
  // into kMaxConcurrentOps lanes for cache locality. For initialization, simply
  // assign to lanes in a round robin fashion.
  void InitializeReady(absl::Span<Thunk*> thunks) {
    for (size_t i = 0; i < thunks.size(); ++i) {
      if (thunks_[thunks[i]].in_degree == 0) {
        ready_[i % kMaxConcurrentOps].push_back(thunks[i]);
        ready_size_++;
      }
    }
  }

  void EnqueueReady(Thunk* thunk, size_t lane_id) {
    // Insert in the front for cache locality.
    ready_[lane_id].push_front(thunk);
    ready_size_++;
  }

  // Move ready thunks to the active list. Prefer scheduling thunks in the same
  // lane as their data predecessors.
  void MoveReadyToActive(std::vector<Thunk*>& active) {
    size_t num_ops_to_move = std::min(kMaxConcurrentOps, ready_size_);
    for (size_t i = 0; i < num_ops_to_move; ++i) {
      // Prefer thunks in the same lane, but use thunks from other lanes if
      // necessary.
      if (!ready_[i].empty()) {
        active.push_back(ready_[i].front());
        ready_[i].pop_front();
        ready_size_--;
      } else {
        for (size_t j = 0; j < kMaxConcurrentOps; ++j) {
          if (!ready_[j].empty()) {
            active.push_back(ready_[j].front());
            ready_[j].pop_front();
            ready_size_--;
            break;
          }
        }
      }
    }
  }

  // Returns the number of thunks in the ready queue.
  size_t ready_size() const { return ready_size_; }

  // Generate a schedule: While there are thunks in the ready queue, move ready
  // thunks to the active list, update in-degrees of successors, update the
  // ready queue, and start over.
  void Schedule(absl::Span<Thunk*> thunks) {
    InitializeReady(thunks);
    std::vector<Thunk*> active;
    std::vector<Thunk*> previously_active;

    while (ready_size() > 0) {
      MoveReadyToActive(active);
      VLOG(5) << "Active list: "
              << absl::StrJoin(
                     active, ", ", [](std::string* out, const Thunk* thunk) {
                       absl::StrAppend(out,
                                       thunk->thunk_info().profile_annotation);
                     });
      // Record the first active thunks of this region.
      if (scheduled_source_thunks_.empty()) {
        scheduled_source_thunks_ = active;
      }
      // Update in-degrees of successors and enqueue ready thunks.
      for (size_t lane_id = 0; lane_id < active.size(); ++lane_id) {
        Thunk* thunk = active.at(lane_id);
        for (Thunk* successor : thunks_[thunk].successors) {
          thunks_[successor].in_degree--;
          if (thunks_[successor].in_degree == 0) {
            EnqueueReady(successor, lane_id);
          }
        }
        scheduled_thunks_.push_back(thunk);

        // Add dependencies to previously active ops.
        if (lane_id < previously_active.size()) {
          Thunk* previously_active_same_lane = previously_active.at(lane_id);
          scheduled_successors_[previously_active_same_lane].push_back(thunk);
        }
      }
      previously_active = active;
      // Record the active thunks as sinks for now. Note that last while loop
      // iteration may not have all lanes filled, hence do it on each iteration.
      for (size_t lane_id = 0; lane_id < active.size(); ++lane_id) {
        scheduled_sink_thunks_[lane_id] = active[lane_id];
      }
      active.clear();
    }
  }

  // Number of concurrent lanes in the schedule.
  // Using 2 lanes is a conservative default. Higher degrees of concurrency are
  // prone to jitter, i.e. variations in the execution time. When multiple GPUs
  // run in lockstep, the worst case performance determines the overall speed.
  static constexpr size_t kMaxConcurrentOps = 2;
  // Ready queue with kMaxConcurrentOps lanes.
  std::array<std::deque<Thunk*>, kMaxConcurrentOps> ready_;

  // See comments on the methods above.
  size_t ready_size_ = 0;
  struct ThunkState {
    std::vector<Thunk*> successors;
    int64_t in_degree = 0;
  };
  absl::flat_hash_map<const Thunk*, ThunkState> thunks_;
  std::vector<Thunk*> scheduled_thunks_;
  absl::flat_hash_map<const Thunk*, std::vector<Thunk*>> scheduled_successors_;
  std::vector<Thunk*> scheduled_source_thunks_;
  std::array<Thunk*, kMaxConcurrentOps> scheduled_sink_thunks_ = {};
};

struct ConcurrentRegion {
  uint64_t id;
  std::vector<Thunk*> thunks;
};

absl::StatusOr<std::vector<ConcurrentRegion>> CollectConcurrentRegions(
    const ThunkSequence& sequence,
    std::optional<uint64_t> inherited_region_id) {
  std::vector<ThunkWithRegionId> flat_thunks =
      FlattenThunks(sequence, inherited_region_id);
  std::vector<ConcurrentRegion> concurrent_regions;

  for (const auto& [thunk, region_id] : flat_thunks) {
    TF_RET_CHECK(region_id.has_value())
        << "Concurrent region id must be set in scheduling mode "
           "kConcurrentRegions. Failed on thunk: "
        << Thunk::KindToString(thunk->kind()) << " ("
        << thunk->profile_annotation() << ")";

    const uint64_t concurrent_region_id = region_id.value();
    if (concurrent_regions.empty() ||
        concurrent_region_id != concurrent_regions.back().id) {
      TF_RET_CHECK(concurrent_regions.empty() ||
                   concurrent_region_id > concurrent_regions.back().id)
          << "Concurrent region ids are not monotonic. Failed on thunk: "
          << Thunk::KindToString(thunk->kind()) << " ("
          << thunk->profile_annotation() << ")";
      concurrent_regions.push_back({concurrent_region_id});
    }

    concurrent_regions.back().thunks.push_back(thunk);
    VLOG(3) << "Thunk " << thunk->thunk_info().profile_annotation
            << " is in region " << concurrent_region_id;
  }

  return concurrent_regions;
}

int64_t CommandIndex(
    const absl::flat_hash_map<const Thunk*, int64_t>& thunk_to_index,
    const Thunk* thunk) {
  auto it = thunk_to_index.find(thunk);
  CHECK(it != thunk_to_index.end())
      << "Missing command for thunk " << thunk->profile_annotation();
  return it->second;
}

void AddCommandDependency(
    ConversionContext& ctx, const CommandSequence& cmd_sequence,
    const absl::flat_hash_map<const Thunk*, int64_t>& thunk_to_index,
    const Thunk* predecessor, const Thunk* successor) {
  const int64_t predecessor_index = CommandIndex(thunk_to_index, predecessor);
  const int64_t successor_index = CommandIndex(thunk_to_index, successor);
  ctx.extra_resources[successor_index].push_back(
      ResourceUse::Read(cmd_sequence[predecessor_index]->token()));
}

absl::Status AppendScheduledConcurrentRegionCommands(
    ConversionContext& ctx, CommandSequence& cmd_sequence,
    std::vector<ConcurrentRegion>& concurrent_regions,
    const ConvertToCommandsOptions& options,
    std::vector<ConcurrentRegionScheduler>& concurrent_region_schedules,
    absl::flat_hash_map<const Thunk*, int64_t>& thunk_to_index) {
  concurrent_region_schedules.reserve(concurrent_regions.size());

  for (ConcurrentRegion& region : concurrent_regions) {
    ConcurrentRegionScheduler& scheduler =
        concurrent_region_schedules.emplace_back(absl::MakeSpan(region.thunks));
    for (Thunk* thunk : scheduler.scheduled_thunks()) {
      const int64_t command_index = cmd_sequence.size();
      ABSL_RETURN_IF_ERROR(AppendCommands(ctx, cmd_sequence, *thunk, options));
      TF_RET_CHECK(cmd_sequence.size() == command_index + 1)
          << "Concurrent region thunk must append exactly one command: "
          << Thunk::KindToString(thunk->kind()) << " ("
          << thunk->profile_annotation() << ")";
      thunk_to_index[thunk] = command_index;
    }
  }

  return absl::OkStatus();
}

void AddDependenciesWithinConcurrentRegions(
    ConversionContext& ctx, const CommandSequence& cmd_sequence,
    absl::Span<const ConcurrentRegionScheduler> concurrent_region_schedules,
    const absl::flat_hash_map<const Thunk*, int64_t>& thunk_to_index) {
  for (const auto& scheduler : concurrent_region_schedules) {
    // Suppress custom-deterministic-iteration-order.
    // Non-determinism is fine in this case since ctx.extra_resources is
    // ordered and accessed by index. NOLINTNEXTLINE
    for (const auto& [thunk, successors] : scheduler.scheduled_successors()) {
      for (Thunk* successor : successors) {
        AddCommandDependency(ctx, cmd_sequence, thunk_to_index, thunk,
                             successor);
      }
    }
  }
}

void AddDependenciesBetweenConcurrentRegions(
    ConversionContext& ctx, const CommandSequence& cmd_sequence,
    absl::Span<const ConcurrentRegionScheduler> concurrent_region_schedules,
    const absl::flat_hash_map<const Thunk*, int64_t>& thunk_to_index) {
  // The source nodes of each region depend on all sink nodes of the previous
  // region to enforce serialization between regions.
  for (size_t i = 1; i < concurrent_region_schedules.size(); ++i) {
    for (Thunk* sink :
         concurrent_region_schedules[i - 1].scheduled_sink_thunks()) {
      if (sink == nullptr) {
        continue;
      }
      for (Thunk* source :
           concurrent_region_schedules[i].scheduled_source_thunks()) {
        AddCommandDependency(ctx, cmd_sequence, thunk_to_index, sink, source);
      }
    }
  }
}

absl::Status AppendCommandsInConcurrentRegions(
    ConversionContext& ctx, CommandSequence& cmd_sequence,
    const ThunkSequence& sequence, const ConvertToCommandsOptions& options,
    std::optional<uint64_t> inherited_region_id) {
  ABSL_ASSIGN_OR_RETURN(std::vector<ConcurrentRegion> concurrent_regions,
                   CollectConcurrentRegions(sequence, inherited_region_id));

  std::vector<ConcurrentRegionScheduler> concurrent_region_schedules;
  absl::flat_hash_map<const Thunk*, int64_t> thunk_to_index;
  ABSL_RETURN_IF_ERROR(AppendScheduledConcurrentRegionCommands(
      ctx, cmd_sequence, concurrent_regions, options,
      concurrent_region_schedules, thunk_to_index));

  ctx.program_order.reserve(ctx.program_order.size() + cmd_sequence.size());
  for (const ConcurrentRegion& region : concurrent_regions) {
    for (const Thunk* thunk : region.thunks) {
      ctx.program_order.push_back(CommandIndex(thunk_to_index, thunk));
    }
  }

  // Ensure extra_resources is sized to cover all commands added so far
  // (including those added by nested AppendCommands calls).
  ctx.extra_resources.resize(cmd_sequence.size());

  AddDependenciesWithinConcurrentRegions(
      ctx, cmd_sequence, concurrent_region_schedules, thunk_to_index);
  AddDependenciesBetweenConcurrentRegions(
      ctx, cmd_sequence, concurrent_region_schedules, thunk_to_index);
  return absl::OkStatus();
}

}  // namespace

static absl::Status AppendCommands(ConversionContext& ctx,
                                   CommandSequence& cmd_sequence,
                                   const ThunkSequence& sequence,
                                   const ConvertToCommandsOptions& options) {
  if (options.synchronization_mode ==
      CommandExecutor::SynchronizationMode::kConcurrentRegions) {
    return AppendCommandsInConcurrentRegions(ctx, cmd_sequence, sequence,
                                             options, std::nullopt);
  }
  for (const std::unique_ptr<Thunk>& thunk : sequence) {
    ABSL_RETURN_IF_ERROR(AppendCommands(ctx, cmd_sequence, *thunk, options));
  }

  return absl::OkStatus();
}

// During op-by-op thunk execution, AsyncExecution implements parent/child
// ordering with cross-stream waits and completion events. Command-buffer
// capture deliberately executes only the nested locality body and skips those
// runtime events, because the complete execution is represented by one CUDA
// graph. Add the equivalent ordering here as graph edges:
//   - every child start depends on all prior parent work;
//   - starts on the same domain preserve their leased stream's FIFO order;
//   - done joins its matching child and all prior parent work;
//   - subsequent parent/child commands depend on the most recent done.
// kLHS expresses this ordering through stream frontiers instead.
void AddLocalityDomainDependencies(
    const CommandSequence& commands,
    const absl::flat_hash_map<const Command*, const Command*>& done_to_start,
    absl::Span<const size_t> program_order,
    std::vector<Command::ResourceUses>& extra_resources) {
  extra_resources.resize(commands.size());
  if (!program_order.empty()) {
    CHECK_EQ(program_order.size(), commands.size());
  }

  std::vector<const Command*> parent_commands;
  const Command* latest_done = nullptr;
  absl::flat_hash_map<LocalityDomainStreamId, const Command*>
      latest_start_by_domain;

  const size_t count =
      program_order.empty() ? commands.size() : program_order.size();
  for (size_t step = 0; step < count; ++step) {
    const size_t i = program_order.empty() ? step : program_order[step];
    Command* command = commands[i];
    std::vector<const Command*> dependencies;
    absl::flat_hash_set<const Command*> seen_dependencies;
    auto add_dependency = [&](const Command* dependency) {
      if (dependency != nullptr && dependency != command &&
          seen_dependencies.insert(dependency).second) {
        dependencies.push_back(dependency);
      }
    };

    if (command->kind() == Thunk::Kind::kAsyncStart &&
        static_cast<const AsyncStartThunk*>(command)
            ->execution_stream_id()
            .is_locality_domain()) {
      const auto* start = static_cast<const AsyncStartThunk*>(command);
      LocalityDomainStreamId domain_id =
          start->execution_stream_id().locality_domain_id();
      for (const Command* parent : parent_commands) {
        add_dependency(parent);
      }
      add_dependency(latest_done);
      if (auto it = latest_start_by_domain.find(domain_id);
          it != latest_start_by_domain.end()) {
        add_dependency(it->second);
      }
      latest_start_by_domain[domain_id] = start;
    } else if (auto done_it = done_to_start.find(command);
               done_it != done_to_start.end()) {
      add_dependency(done_it->second);
      for (const Command* parent : parent_commands) {
        add_dependency(parent);
      }
      add_dependency(latest_done);
      parent_commands.push_back(command);
      latest_done = command;
    } else {
      add_dependency(latest_done);
      parent_commands.push_back(command);
    }

    for (const Command* dependency : dependencies) {
      extra_resources[i].push_back(ResourceUse::Read(dependency->token()));
    }
  }
}

absl::StatusOr<CommandExecutor> ConvertToCommands(
    const ThunkSequence& sequence, const ConvertToCommandsOptions& options) {
  VLOG(3) << absl::StreamFormat(
      "Convert thunk sequence to command executor: synchronization_mode=%v",
      options.synchronization_mode);
  ConversionContext ctx;
  CommandSequence cmd_sequence;
  ABSL_RETURN_IF_ERROR(AppendCommands(ctx, cmd_sequence, sequence, options));
  if (options.synchronization_mode !=
      CommandExecutor::SynchronizationMode::kLHS) {
    AddLocalityDomainDependencies(cmd_sequence, ctx.locality_done_to_start,
                                  ctx.program_order, ctx.extra_resources);
  }
  return CommandExecutor::Create(std::move(cmd_sequence),
                                 options.synchronization_mode,
                                 std::move(ctx.extra_resources));
}

}  // namespace xla::gpu
