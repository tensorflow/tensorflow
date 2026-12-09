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

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/runtime/async_thunk.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_buffer_requests.h"
#include "xla/backends/gpu/runtime/command_executor.h"
#include "xla/backends/gpu/runtime/command_state.h"
#include "xla/backends/gpu/runtime/conditional_thunk.h"
#include "xla/backends/gpu/runtime/execution_stream_id.h"
#include "xla/backends/gpu/runtime/kernel_thunk.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_id.h"
#include "xla/backends/gpu/runtime/traced_command_buffer.h"
#include "xla/backends/gpu/runtime/while_thunk.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/runtime/execution_graph.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/tma_metadata.h"
#include "xla/stream_executor/mock_command_buffer.h"
#include "xla/stream_executor/mock_stream.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/status_matchers.h"

namespace xla::gpu {
namespace {

using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;

MATCHER_P(HasEdgeTo, node_id, "") { return arg.id == node_id; }

class FakeKernelThunk : public KernelThunk {
 public:
  FakeKernelThunk(Thunk::ThunkInfo thunk_info, BufferAllocation::Slice slice)
      : KernelThunk(thunk_info,
                    /*kernel_name=*/"kernel",
                    /*kernel_arguments=*/BuildKernelArguments(slice),
                    /*launch_dimensions=*/LaunchDimensions(),
                    /*shmem_bytes=*/0,
                    /*tma_metadata=*/se::gpu::TmaMetadata(),
                    /*devices_per_host=*/1,
                    /*zeroed_output_buffer_indices=*/std::vector<int64_t>{}) {}

 private:
  static emitters::KernelArguments BuildKernelArguments(
      BufferAllocation::Slice slice) {
    emitters::KernelArgument arg(ShapeUtil::MakeShape(F32, {256}), slice);
    arg.set_written(true);
    return emitters::KernelArguments(
        std::vector<emitters::KernelArgument>{arg});
  }
};

class WarmupFakeKernelThunk : public FakeKernelThunk {
 public:
  using FakeKernelThunk::FakeKernelThunk;

  bool requires_warmup() const override { return true; }
};

class FakeTraceCommand : public Command {
 public:
  BufferUses buffer_uses() const override { return {}; }
};

class CommandBufferCmdEmitterTest : public testing::Test {
 public:
  Thunk::ThunkInfo NextThunkInfo(absl::string_view profile_annotation) {
    Thunk::ThunkInfo thunk_info;
    thunk_info.thunk_id = thunk_id_generator_.GetNextThunkId();
    thunk_info.profile_annotation = profile_annotation;
    return thunk_info;
  }

  std::string CommandName(const Command* command) {
    return std::string(command->profile_annotation());
  }

  std::vector<Command*> TopLevelCommands(CommandExecutor& commands) {
    absl::flat_hash_set<const Command*> nested;
    std::vector<Command*> top_level;
    CHECK_OK(commands.Walk([&](Command* command) {
      if (nested.contains(command)) {
        return absl::OkStatus();
      }
      top_level.push_back(command);
      return command->Walk([&](Command* child) {
        if (child != command) {
          nested.insert(child);
        }
        return absl::OkStatus();
      });
    }));
    return top_level;
  }

  std::map<std::string, ExecutionGraph::NodeId> NamesToNodeIds(
      CommandExecutor& commands) {
    std::map<std::string, ExecutionGraph::NodeId> name_to_node_id;
    ExecutionGraph::NodeId node_id = 0;
    for (Command* command : TopLevelCommands(commands)) {
      name_to_node_id[CommandName(command)] = node_id++;
    }
    return name_to_node_id;
  }

  std::vector<std::string> CommandNames(CommandExecutor& commands) {
    std::vector<std::string> names;
    for (Command* command : TopLevelCommands(commands)) {
      names.push_back(CommandName(command));
    }
    return names;
  }

 private:
  ThunkIdGenerator thunk_id_generator_;
};

TEST_F(CommandBufferCmdEmitterTest, ConcurrentAndSequentialExecutionGraphs) {
  BufferAllocation allocation(/*index=*/0, /*size=*/2048, /*color=*/0);

  ThunkSequence thunks;
  BufferAllocation::Slice slice_a(&allocation, /*offset=*/0, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("a"), slice_a);
  BufferAllocation::Slice slice_b(&allocation, /*offset=*/1024, /*size=*/2048);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("b"), slice_b);

  ConvertToCommandsOptions options;
  {
    // Synchronization mode kConcurrent creates a concurrent execution graph.
    options.synchronization_mode =
        CommandExecutor::SynchronizationMode::kConcurrent;
    ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                         ConvertToCommands(thunks, options));
    EXPECT_FALSE(commands.execution_graph()->is_sequential());
  }

  {
    // Synchronization mode kConcurrentRegions creates a sequential execution
    // graph when all thunks are in different concurrent regions.
    thunks[0]->set_concurrent_region_id(42);
    thunks[1]->set_concurrent_region_id(43);
    options.synchronization_mode =
        CommandExecutor::SynchronizationMode::kConcurrentRegions;
    ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                         ConvertToCommands(thunks, options));
    EXPECT_TRUE(commands.execution_graph()->is_sequential());
  }

  {
    // Synchronization mode kConcurrentRegions creates a concurrent execution
    // graph when thunks are in the same regions.
    thunks[0]->set_concurrent_region_id(44);
    thunks[1]->set_concurrent_region_id(44);
    options.synchronization_mode =
        CommandExecutor::SynchronizationMode::kConcurrentRegions;
    ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                         ConvertToCommands(thunks, options));
    EXPECT_FALSE(commands.execution_graph()->is_sequential());
  }
}

TEST_F(CommandBufferCmdEmitterTest,
       LocalityRegionsBecomeIndependentChildBranchesWithDoneBarriers) {
  BufferAllocation allocation(/*index=*/0, /*size=*/5 * 1024, /*color=*/0);
  auto slice = [&](int64_t index) {
    return BufferAllocation::Slice(&allocation, index * 1024, 1024);
  };

  ThunkSequence thunks;
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("parent"), slice(0));

  auto make_locality_start = [&](absl::string_view name, uint64_t domain,
                                 int64_t slice_index) {
    ThunkSequence nested;
    nested.Emplace<FakeKernelThunk>(NextThunkInfo("nested"),
                                    slice(slice_index));
    return std::make_unique<AsyncStartThunk>(
        NextThunkInfo(name), LocalityDomainStreamId(domain), std::move(nested),
        /*devices_per_host=*/1);
  };

  auto start0 = make_locality_start("ld0", 0, 1);
  auto execution0 = start0->async_execution();
  auto start1 = make_locality_start("ld1", 1, 2);
  auto execution1 = start1->async_execution();
  thunks.push_back(std::move(start0));
  thunks.push_back(std::move(start1));
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done0"), execution0);
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done1"), execution1);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("after"), slice(4));

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrent;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  std::optional<const ExecutionGraph> graph = commands.execution_graph();
  ASSERT_TRUE(graph.has_value());
  EXPECT_EQ(graph->nodes_defs().size(), 6);
  EXPECT_FALSE(commands.requires_update_on_execute());

  auto ids = NamesToNodeIds(commands);
  const auto& defs = graph->nodes_defs();
  auto has_edge = [&](absl::string_view from, absl::string_view to) {
    return absl::c_any_of(
        defs[ids[std::string(from)]].out_edges,
        [&](const auto& edge) { return edge.id == ids[std::string(to)]; });
  };

  EXPECT_TRUE(has_edge("parent", "ld0"));
  EXPECT_TRUE(has_edge("parent", "ld1"));
  EXPECT_FALSE(has_edge("ld0", "ld1"));
  EXPECT_FALSE(has_edge("ld1", "ld0"));
  EXPECT_TRUE(has_edge("ld0", "done0"));
  EXPECT_TRUE(has_edge("ld1", "done1"));
  EXPECT_TRUE(has_edge("done0", "done1"));
  EXPECT_TRUE(has_edge("done1", "after"));
}

TEST_F(CommandBufferCmdEmitterTest, LhsPreservesLocalityDagAndSameDomainFifo) {
  BufferAllocation allocation(/*index=*/0, /*size=*/7 * 1024, /*color=*/0);
  auto slice = [&](int64_t index) {
    return BufferAllocation::Slice(&allocation, index * 1024, 1024);
  };
  auto make_locality_start = [&](absl::string_view name, uint64_t domain,
                                 int64_t slice_index) {
    ThunkSequence nested;
    nested.Emplace<FakeKernelThunk>(NextThunkInfo("nested"),
                                    slice(slice_index));
    return std::make_unique<AsyncStartThunk>(
        NextThunkInfo(name), LocalityDomainStreamId(domain), std::move(nested),
        /*devices_per_host=*/1);
  };

  ThunkSequence thunks;
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("parent"), slice(0));
  auto start0_first = make_locality_start("ld0_first", 0, 1);
  auto execution0_first = start0_first->async_execution();
  auto start1 = make_locality_start("ld1", 1, 2);
  auto execution1 = start1->async_execution();
  auto start0_second = make_locality_start("ld0_second", 0, 3);
  auto execution0_second = start0_second->async_execution();
  thunks.push_back(std::move(start0_first));
  thunks.push_back(std::move(start1));
  thunks.push_back(std::move(start0_second));
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done0_first"),
                                 execution0_first);
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done1"), execution1);
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done0_second"),
                                 execution0_second);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("after"), slice(6));

  ConvertToCommandsOptions options;
  options.synchronization_mode = CommandExecutor::SynchronizationMode::kLHS;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  std::optional<const ExecutionGraph> graph = commands.execution_graph();
  ASSERT_TRUE(graph.has_value());
  // kLHS joins through stream frontiers, so done thunks emit no nodes:
  // parent, three locality starts and after.
  ASSERT_EQ(graph->nodes_defs().size(), 5);

  auto ids = NamesToNodeIds(commands);
  EXPECT_EQ(ids.count("done0_first"), 0);
  const auto& defs = graph->nodes_defs();
  auto has_path = [&](absl::string_view from, absl::string_view to) {
    std::vector<bool> visited(defs.size(), false);
    std::vector<ExecutionGraph::NodeId> worklist = {ids[std::string(from)]};
    while (!worklist.empty()) {
      ExecutionGraph::NodeId current = worklist.back();
      worklist.pop_back();
      if (current == ids[std::string(to)]) {
        return true;
      }
      if (visited[current]) {
        continue;
      }
      visited[current] = true;
      for (const auto& edge : defs[current].out_edges) {
        worklist.push_back(edge.id);
      }
    }
    return false;
  };

  EXPECT_TRUE(has_path("parent", "ld0_first"));
  EXPECT_TRUE(has_path("parent", "ld1"));
  EXPECT_TRUE(has_path("parent", "ld0_second"));
  EXPECT_FALSE(has_path("ld0_first", "ld1"));
  EXPECT_FALSE(has_path("ld1", "ld0_first"));
  EXPECT_FALSE(has_path("ld1", "ld0_second"));
  EXPECT_TRUE(has_path("ld0_first", "ld0_second"));
  EXPECT_TRUE(has_path("ld0_first", "after"));
  EXPECT_TRUE(has_path("ld1", "after"));
  EXPECT_TRUE(has_path("ld0_second", "after"));
}

TEST_F(CommandBufferCmdEmitterTest,
       SerializePreservesLocalityCommandOrderWithoutExecutionGraph) {
  BufferAllocation allocation(/*index=*/0, /*size=*/4 * 1024, /*color=*/0);
  auto slice = [&](int64_t index) {
    return BufferAllocation::Slice(&allocation, index * 1024, 1024);
  };
  auto make_locality_start = [&](absl::string_view name, uint64_t domain,
                                 int64_t slice_index) {
    ThunkSequence nested;
    nested.Emplace<FakeKernelThunk>(NextThunkInfo("nested"),
                                    slice(slice_index));
    return std::make_unique<AsyncStartThunk>(
        NextThunkInfo(name), LocalityDomainStreamId(domain), std::move(nested),
        /*devices_per_host=*/1);
  };

  ThunkSequence thunks;
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("parent"), slice(0));
  auto start0 = make_locality_start("ld0", 0, 1);
  auto execution0 = start0->async_execution();
  auto start1 = make_locality_start("ld1", 1, 2);
  auto execution1 = start1->async_execution();
  thunks.push_back(std::move(start0));
  thunks.push_back(std::move(start1));
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done0"), execution0);
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done1"), execution1);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("after"), slice(3));

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kSerialize;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));

  EXPECT_FALSE(commands.execution_graph().has_value());
  EXPECT_THAT(CommandNames(commands),
              ElementsAre("parent", "ld0", "ld1", "done0", "done1", "after"));
}

TEST_F(CommandBufferCmdEmitterTest,
       SameDomainLocalityStartsPreserveStreamOrder) {
  BufferAllocation allocation(/*index=*/0, /*size=*/2 * 1024, /*color=*/0);
  auto make_start = [&](absl::string_view name, int64_t offset) {
    ThunkSequence nested;
    nested.Emplace<FakeKernelThunk>(
        NextThunkInfo("nested"),
        BufferAllocation::Slice(&allocation, offset, /*size=*/1024));
    return std::make_unique<AsyncStartThunk>(
        NextThunkInfo(name), LocalityDomainStreamId(0), std::move(nested),
        /*devices_per_host=*/1);
  };

  ThunkSequence thunks;
  auto start0 = make_start("ld0_first", /*offset=*/0);
  auto execution0 = start0->async_execution();
  auto start1 = make_start("ld0_second", /*offset=*/1024);
  auto execution1 = start1->async_execution();
  thunks.push_back(std::move(start0));
  thunks.push_back(std::move(start1));
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done0"), execution0);
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done1"), execution1);
  for (std::unique_ptr<Thunk>& thunk : thunks) {
    thunk->set_concurrent_region_id(1);
  }

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  std::optional<const ExecutionGraph> graph = commands.execution_graph();
  ASSERT_TRUE(graph.has_value());

  auto ids = NamesToNodeIds(commands);
  const auto& defs = graph->nodes_defs();
  auto has_path = [&](ExecutionGraph::NodeId from, ExecutionGraph::NodeId to) {
    std::vector<bool> visited(defs.size(), false);
    std::vector<ExecutionGraph::NodeId> worklist = {from};
    while (!worklist.empty()) {
      ExecutionGraph::NodeId current = worklist.back();
      worklist.pop_back();
      if (current == to) {
        return true;
      }
      if (visited[current]) {
        continue;
      }
      visited[current] = true;
      for (const auto& edge : defs[current].out_edges) {
        worklist.push_back(edge.id);
      }
    }
    return false;
  };
  EXPECT_TRUE(has_path(ids["ld0_first"], ids["ld0_second"]));
}

TEST_F(CommandBufferCmdEmitterTest,
       ConcurrentRegionsPreservesProgramOrderForLocalityDependencies) {
  BufferAllocation allocation(/*index=*/0, /*size=*/3 * 1024, /*color=*/0);
  auto slice = [&](int64_t index) {
    return BufferAllocation::Slice(&allocation, index * 1024, 1024);
  };
  auto info = [&](absl::string_view name) {
    Thunk::ThunkInfo thunk_info = NextThunkInfo(name);
    thunk_info.concurrent_region_id = 1;
    return thunk_info;
  };

  ThunkSequence nested0;
  nested0.Emplace<FakeKernelThunk>(info("ld0_first_body"), slice(0));
  auto start0 = std::make_unique<AsyncStartThunk>(
      info("ld0_first"), LocalityDomainStreamId(0), std::move(nested0),
      /*devices_per_host=*/1);
  auto execution0 = start0->async_execution();

  ThunkSequence nested1;
  nested1.Emplace<FakeKernelThunk>(info("ld0_second_body"), slice(1));
  auto start1 = std::make_unique<AsyncStartThunk>(
      info("ld0_second"), LocalityDomainStreamId(0), std::move(nested1),
      /*devices_per_host=*/1);
  auto execution1 = start1->async_execution();

  // Program order places `parent_b` after `ld0_second`, while the 2-lane
  // concurrent region scheduler schedules `parent_b` (in-degree 0) ahead of
  // `ld0_second` (which waits on `ld0_first`). Locality dependency inference
  // must follow program order so `parent_b` does not serialize `ld0_second`.
  ThunkSequence thunks;
  thunks.push_back(std::move(start0));
  thunks.push_back(std::move(start1));
  thunks.Emplace<FakeKernelThunk>(info("parent_b"), slice(2));
  thunks.Emplace<AsyncDoneThunk>(info("done0_first"), execution0);
  thunks.Emplace<AsyncDoneThunk>(info("done0_second"), execution1);

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  std::optional<const ExecutionGraph> graph = commands.execution_graph();
  ASSERT_TRUE(graph.has_value());

  auto ids = NamesToNodeIds(commands);
  const auto& defs = graph->nodes_defs();
  auto has_path = [&](ExecutionGraph::NodeId from, ExecutionGraph::NodeId to) {
    std::vector<bool> visited(defs.size(), false);
    std::vector<ExecutionGraph::NodeId> worklist = {from};
    while (!worklist.empty()) {
      ExecutionGraph::NodeId current = worklist.back();
      worklist.pop_back();
      if (current == to) {
        return true;
      }
      if (visited[current]) {
        continue;
      }
      visited[current] = true;
      for (const auto& edge : defs[current].out_edges) {
        worklist.push_back(edge.id);
      }
    }
    return false;
  };
  EXPECT_TRUE(has_path(ids["ld0_first"], ids["ld0_second"]));
  EXPECT_FALSE(has_path(ids["parent_b"], ids["ld0_second"]));
  EXPECT_FALSE(has_path(ids["ld0_second"], ids["parent_b"]));
  EXPECT_TRUE(has_path(ids["parent_b"], ids["done0_first"]));
  EXPECT_TRUE(has_path(ids["ld0_second"], ids["done0_second"]));
}

TEST_F(CommandBufferCmdEmitterTest,
       LocalityRegionPropagatesNestedWarmupRequirement) {
  BufferAllocation allocation(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice slice(&allocation, /*offset=*/0, /*size=*/1024);
  ThunkSequence nested;
  nested.Emplace<WarmupFakeKernelThunk>(NextThunkInfo("nested"), slice);
  const Command* nested_cmd = static_cast<const Command*>(nested.back().get());

  ThunkSequence thunks;
  auto start = std::make_unique<AsyncStartThunk>(
      NextThunkInfo("ld0"), LocalityDomainStreamId(0), std::move(nested),
      /*devices_per_host=*/1);
  auto execution = start->async_execution();
  thunks.push_back(std::move(start));
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done"), execution);

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, ConvertToCommandsOptions{}));
  EXPECT_TRUE(commands.requires_warmup(/*command_buffer_requests=*/{}));

  // Dynamic warmup requests keyed on nested commands (e.g. FFI handlers) must
  // override the nested command's static requires_warmup().
  CommandBufferRequests requests;
  requests.SetRequiresWarmup(nested_cmd, /*requires_warmup=*/false);
  EXPECT_FALSE(commands.requires_warmup(requests));
  requests.SetRequiresWarmup(nested_cmd, /*requires_warmup=*/true);
  EXPECT_TRUE(commands.requires_warmup(requests));
}

class UpdateOnExecuteFakeKernelThunk : public FakeKernelThunk {
 public:
  using FakeKernelThunk::FakeKernelThunk;

  bool requires_update_on_execute() const override { return true; }
};

TEST_F(CommandBufferCmdEmitterTest,
       LocalityRegionPropagatesRequiresUpdateOnExecuteAndRetraces) {
  BufferAllocation allocation(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice slice(&allocation, /*offset=*/0, /*size=*/1024);
  ThunkSequence nested;
  nested.Emplace<UpdateOnExecuteFakeKernelThunk>(NextThunkInfo("nested"),
                                                 slice);

  ThunkSequence thunks;
  auto start = std::make_unique<AsyncStartThunk>(
      NextThunkInfo("ld0"), LocalityDomainStreamId(0), std::move(nested),
      /*devices_per_host=*/1);
  auto execution = start->async_execution();
  thunks.push_back(std::move(start));
  thunks.Emplace<AsyncDoneThunk>(NextThunkInfo("done"), execution);

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, ConvertToCommandsOptions{}));
  EXPECT_TRUE(commands.requires_update_on_execute());

  testing::NiceMock<se::MockStreamExecutor> executor;
  testing::NiceMock<se::MockStream> primary_stream;
  testing::NiceMock<se::MockStream> locality_stream;
  ON_CALL(primary_stream, parent()).WillByDefault(testing::Return(&executor));
  ON_CALL(locality_stream, parent()).WillByDefault(testing::Return(&executor));

  int create_child_calls = 0;
  EXPECT_CALL(executor, CreateCommandBuffer(se::CommandBuffer::Mode::kNested))
      .Times(2)
      .WillRepeatedly([&] {
        ++create_child_calls;
        auto child =
            std::make_unique<testing::NiceMock<se::MockCommandBuffer>>();
        ON_CALL(*child, Finalize())
            .WillByDefault(testing::Return(absl::OkStatus()));
        return absl::StatusOr<std::unique_ptr<se::CommandBuffer>>(
            std::move(child));
      });

  testing::NiceMock<se::MockCommandBuffer> primary_cmd_buf;
  se::CommandBuffer::State cmd_buf_state = se::CommandBuffer::State::kCreate;
  ON_CALL(primary_cmd_buf, state())
      .WillByDefault(testing::ReturnPointee(&cmd_buf_state));
  ON_CALL(primary_cmd_buf, mode())
      .WillByDefault(testing::Return(se::CommandBuffer::Mode::kPrimary));
  const se::CommandBuffer::Command* recorded_child =
      reinterpret_cast<const se::CommandBuffer::Command*>(0x1234);
  const se::CommandBuffer::Command* recorded_done =
      reinterpret_cast<const se::CommandBuffer::Command*>(0x5678);
  EXPECT_CALL(
      primary_cmd_buf,
      CreateChildCommand(testing::A<const se::CommandBuffer&>(), testing::_))
      .WillOnce(testing::Return(recorded_child));
  EXPECT_CALL(primary_cmd_buf, CreateEmptyCmd(testing::_, testing::_))
      .WillOnce(testing::Return(recorded_done));
  EXPECT_CALL(primary_cmd_buf,
              UpdateChildCommand(recorded_child,
                                 testing::A<const se::CommandBuffer&>()))
      .WillOnce(testing::Return(absl::OkStatus()));

  std::vector<se::DeviceAddressBase> buffers = {
      se::DeviceAddressBase(reinterpret_cast<void*>(0x1000), 1024)};
  BufferAllocations allocations(buffers, /*device_ordinal=*/0,
                                /*memory_allocator=*/nullptr);
  ServiceExecutableRunOptions run_options;
  absl::flat_hash_map<LocalityDomainStreamId, se::Stream*> locality_streams = {
      {LocalityDomainStreamId(0), &locality_stream}};
  Thunk::ExecuteParams execute_params = Thunk::ExecuteParams::Create(
      run_options, allocations, &primary_stream, &primary_stream,
      /*collective_params=*/nullptr, /*collective_cliques=*/nullptr,
      /*collective_memory=*/nullptr, /*additional_compute_streams=*/{},
      /*execution_scoped_state=*/nullptr, /*persistent_alloc_indices=*/{},
      locality_streams);
  CommandStateManager state_manager;
  Command::RecordParams record_params{state_manager};

  ASSERT_OK(commands
                .RecordCreate(execute_params, record_params, &primary_cmd_buf,
                              /*dependencies=*/{})
                .status());
  cmd_buf_state = se::CommandBuffer::State::kUpdate;
  ASSERT_OK(
      commands.RecordUpdate(execute_params, record_params, &primary_cmd_buf));
  EXPECT_EQ(create_child_calls, 2);
}

TEST(TracedCommandBufferTest, CacheReusesGraphAcrossCaptureStreams) {
  testing::NiceMock<se::MockStreamExecutor> executor;
  testing::NiceMock<se::MockStream> stream0;
  testing::NiceMock<se::MockStream> stream1;

  EXPECT_CALL(executor, CreateCommandBuffer(testing::_))
      .Times(1)
      .WillRepeatedly([] {
        return absl::StatusOr<std::unique_ptr<se::CommandBuffer>>(
            std::make_unique<testing::NiceMock<se::MockCommandBuffer>>());
      });

  FakeTraceCommand command;
  TracedCommandBuffer cache(&command, Command::BufferUses{});
  std::vector<se::DeviceAddressBase> no_buffers;
  BufferAllocations allocations(no_buffers, /*device_ordinal=*/0,
                                /*memory_allocator=*/nullptr);
  auto trace = [](se::Stream*) { return absl::OkStatus(); };

  ASSERT_OK_AND_ASSIGN(
      se::CommandBuffer * graph0,
      cache.GetOrTraceCommandBuffer(&allocations, &executor, &stream0, trace));
  ASSERT_OK_AND_ASSIGN(
      se::CommandBuffer * graph0_other_stream,
      cache.GetOrTraceCommandBuffer(&allocations, &executor, &stream1, trace));
  EXPECT_EQ(graph0, graph0_other_stream);
}

TEST_F(CommandBufferCmdEmitterTest,
       ConcurrentRegionsLimitesConcurrencyToTwoChains) {
  BufferAllocation allocation(/*index=*/0, /*size=*/3 * 1024, /*color=*/0);
  ThunkSequence thunks;

  BufferAllocation::Slice slice_a(&allocation, /*offset=*/0, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("a"), slice_a);

  BufferAllocation::Slice slice_b(&allocation, /*offset=*/2 * 1024,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("b"), slice_b);

  BufferAllocation::Slice slice_c(&allocation, /*offset=*/0, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("c"), slice_c);

  BufferAllocation::Slice slice_d(&allocation, /*offset=*/1024, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("d"), slice_d);

  ConvertToCommandsOptions options;
  // In kConcurrent mode, there are 3 source nodes (a, b, d) and 3 sink nodes
  // (c, b, d).
  {
    options.synchronization_mode =
        CommandExecutor::SynchronizationMode::kConcurrent;
    ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                         ConvertToCommands(thunks, options));
    EXPECT_FALSE(commands.execution_graph()->is_sequential());
    EXPECT_EQ(commands.execution_graph()->nodes_defs().size(), 4);
    EXPECT_EQ(commands.execution_graph()->source().size(), 3);
    EXPECT_EQ(commands.execution_graph()->sink().size(), 3);
  }

  // In kConcurrentRegions mode and artificial dependencies between b and d is
  // inserted, hence there are 2 source nodes (a, b) and 2 sink nodes (c, d).
  {
    options.synchronization_mode =
        CommandExecutor::SynchronizationMode::kConcurrentRegions;
    for (auto& thunk : thunks) {
      thunk->set_concurrent_region_id(44);
    }
    ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                         ConvertToCommands(thunks, options));
    EXPECT_FALSE(commands.execution_graph()->is_sequential());
    EXPECT_EQ(commands.execution_graph()->nodes_defs().size(), 4);
    EXPECT_EQ(commands.execution_graph()->source().size(), 2);
    EXPECT_EQ(commands.execution_graph()->sink().size(), 2);
    auto node_id = NamesToNodeIds(commands);

    EXPECT_EQ(node_id["a"], 0);
    EXPECT_EQ(node_id["b"], 1);
    EXPECT_EQ(node_id["c"], 2);
    EXPECT_EQ(node_id["d"], 3);

    EXPECT_EQ(
        commands.execution_graph()->nodes_defs()[node_id["a"]].out_edges[0].id,
        node_id["c"]);
    EXPECT_EQ(
        commands.execution_graph()->nodes_defs()[node_id["b"]].out_edges[0].id,
        node_id["d"]);
  }
}

TEST_F(CommandBufferCmdEmitterTest, ConcurrentRegionsExecutesOutOfOrder) {
  BufferAllocation allocation(/*index=*/0, /*size=*/2 * 1024, /*color=*/0);
  ThunkSequence thunks;

  BufferAllocation::Slice slice_a(&allocation, /*offset=*/0, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("a"), slice_a);

  BufferAllocation::Slice slice_b(&allocation, /*offset=*/0,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("b"), slice_b);

  BufferAllocation::Slice slice_c(&allocation, /*offset=*/1024, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("c"), slice_c);

  BufferAllocation::Slice slice_d(&allocation, /*offset=*/1024, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("d"), slice_d);

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;
  for (auto& thunk : thunks) {
    thunk->set_concurrent_region_id(44);
  }
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  EXPECT_FALSE(commands.execution_graph()->is_sequential());
  EXPECT_EQ(commands.execution_graph()->nodes_defs().size(), 4);
  EXPECT_EQ(commands.execution_graph()->source().size(), 2);
  EXPECT_EQ(commands.execution_graph()->sink().size(), 2);
  auto node_id = NamesToNodeIds(commands);

  // In the ThunkSequence the order is a, b, c, d. In the execution graph (a, c)
  // and (b, d) are executed concurrently. Hence, node c has a lower id than
  // node b.
  EXPECT_EQ(node_id["a"], 0);
  EXPECT_EQ(node_id["b"], 2);
  EXPECT_EQ(node_id["c"], 1);
  EXPECT_EQ(node_id["d"], 3);

  EXPECT_EQ(
      commands.execution_graph()->nodes_defs()[node_id["a"]].out_edges[0].id,
      node_id["b"]);
  EXPECT_EQ(
      commands.execution_graph()->nodes_defs()[node_id["c"]].out_edges[0].id,
      node_id["d"]);
}

TEST_F(CommandBufferCmdEmitterTest,
       ConcurrentRegionsAddsDependenciesBetweenRegions) {
  BufferAllocation allocation(/*index=*/0, /*size=*/5 * 1024, /*color=*/0);
  ThunkSequence thunks;

  BufferAllocation::Slice slice_a(&allocation, /*offset=*/0, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("a"), slice_a);
  thunks.back()->set_concurrent_region_id(42);

  BufferAllocation::Slice slice_b(&allocation, /*offset=*/1024, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("b"), slice_b);
  thunks.back()->set_concurrent_region_id(42);

  BufferAllocation::Slice slice_c(&allocation, /*offset=*/2 * 1024,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("c"), slice_c);
  thunks.back()->set_concurrent_region_id(43);

  BufferAllocation::Slice slice_d(&allocation, /*offset=*/3 * 1024,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("d"), slice_d);
  thunks.back()->set_concurrent_region_id(43);

  BufferAllocation::Slice slice_e(&allocation, /*offset=*/4 * 1024,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("e"), slice_e);
  thunks.back()->set_concurrent_region_id(44);

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  // The execution graph contains dependencies between nodes in concurrent
  // regions: (a, b), (c, d) and (e).
  EXPECT_FALSE(commands.execution_graph()->is_sequential());
  auto node_id = NamesToNodeIds(commands);
  EXPECT_THAT(
      commands.execution_graph()->nodes_defs()[node_id["a"]].out_edges,
      UnorderedElementsAre(HasEdgeTo(node_id["c"]), HasEdgeTo(node_id["d"])));
  EXPECT_THAT(
      commands.execution_graph()->nodes_defs()[node_id["b"]].out_edges,
      UnorderedElementsAre(HasEdgeTo(node_id["c"]), HasEdgeTo(node_id["d"])));
  EXPECT_THAT(commands.execution_graph()->nodes_defs()[node_id["c"]].out_edges,
              UnorderedElementsAre(HasEdgeTo(node_id["e"])));
  EXPECT_THAT(commands.execution_graph()->nodes_defs()[node_id["d"]].out_edges,
              UnorderedElementsAre(HasEdgeTo(node_id["e"])));
}

TEST_F(CommandBufferCmdEmitterTest,
       ConcurrentRegionsAddsDependenciesBetweenRegionsDifferenLaneLength) {
  BufferAllocation allocation(/*index=*/0, /*size=*/5 * 1024, /*color=*/0);
  ThunkSequence thunks;

  BufferAllocation::Slice slice_a(&allocation, /*offset=*/0, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("a"), slice_a);
  thunks.back()->set_concurrent_region_id(42);

  BufferAllocation::Slice slice_b(&allocation, /*offset=*/1024, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("b"), slice_b);
  thunks.back()->set_concurrent_region_id(42);

  BufferAllocation::Slice slice_c(&allocation, /*offset=*/2 * 1024,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("c"), slice_c);
  thunks.back()->set_concurrent_region_id(42);

  BufferAllocation::Slice slice_d(&allocation, /*offset=*/3 * 1024,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("d"), slice_d);
  thunks.back()->set_concurrent_region_id(43);

  BufferAllocation::Slice slice_e(&allocation, /*offset=*/4 * 1024,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("e"), slice_e);
  thunks.back()->set_concurrent_region_id(43);

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  // The execution graph contains dependencies between nodes in concurrent
  // regions: (a, b, c), (d, e).
  EXPECT_FALSE(commands.execution_graph()->is_sequential());
  auto node_id = NamesToNodeIds(commands);
  EXPECT_THAT(
      commands.execution_graph()->nodes_defs()[node_id["b"]].out_edges,
      UnorderedElementsAre(HasEdgeTo(node_id["d"]), HasEdgeTo(node_id["e"])));
  EXPECT_THAT(
      commands.execution_graph()->nodes_defs()[node_id["c"]].out_edges,
      UnorderedElementsAre(HasEdgeTo(node_id["d"]), HasEdgeTo(node_id["e"])));
}

TEST_F(CommandBufferCmdEmitterTest, ConcurrentRegionsScheduleHasLaneAffinity) {
  BufferAllocation allocation(/*index=*/0, /*size=*/3 * 1024, /*color=*/0);
  ThunkSequence thunks;

  BufferAllocation::Slice slice_a(&allocation, /*offset=*/0, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("a"), slice_a);

  BufferAllocation::Slice slice_b(&allocation, /*offset=*/1024, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("b"), slice_b);

  BufferAllocation::Slice slice_c(&allocation, /*offset=*/2 * 1024,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("c"), slice_c);

  BufferAllocation::Slice slice_d(&allocation, /*offset=*/3 * 1024,
                                  /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("d"), slice_d);

  BufferAllocation::Slice slice_e(&allocation, /*offset=*/0, /*size=*/1024);
  thunks.Emplace<FakeKernelThunk>(NextThunkInfo("e"), slice_e);
  for (auto& thunk : thunks) {
    thunk->set_concurrent_region_id(44);
  }

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  auto node_id = NamesToNodeIds(commands);
  EXPECT_EQ(node_id["a"], 0);
  EXPECT_EQ(node_id["b"], 1);
  // Nodes c and d are ready from the start. However, node e is scheduled ahead
  // of them, because it has a data dependency on a.
  EXPECT_EQ(node_id["e"], 2);

  // Nade e depends on a only and should be scheduled on the same lane as a.
  EXPECT_EQ(
      commands.execution_graph()->nodes_defs()[node_id["a"]].out_edges.size(),
      1);
  EXPECT_EQ(
      commands.execution_graph()->nodes_defs()[node_id["a"]].out_edges[0].id,
      node_id["e"]);
}

TEST_F(CommandBufferCmdEmitterTest, ConvertsConditionalThunkToCommand) {
  BufferAllocation branch_index_alloc(/*index=*/0, /*size=*/sizeof(int32_t),
                                      /*color=*/0);
  BufferAllocation data_alloc(/*index=*/1, /*size=*/2 * 1024, /*color=*/0);

  BufferAllocation::Slice branch_index_slice(&branch_index_alloc, /*offset=*/0,
                                             /*size=*/sizeof(int32_t));
  BufferAllocation::Slice branch0_slice(&data_alloc, /*offset=*/0,
                                        /*size=*/1024);
  BufferAllocation::Slice branch1_slice(&data_alloc, /*offset=*/1024,
                                        /*size=*/1024);

  ThunkSequence branch0 = ThunkSequence::Of<FakeKernelThunk>(
      NextThunkInfo("branch0"), branch0_slice);

  ThunkSequence branch1 = ThunkSequence::Of<FakeKernelThunk>(
      NextThunkInfo("branch1"), branch1_slice);

  std::vector<ThunkSequence> branches;
  branches.push_back(std::move(branch0));
  branches.push_back(std::move(branch1));

  auto conditional = std::make_unique<ConditionalThunk>(
      NextThunkInfo("conditional"),
      ShapedSlice{branch_index_slice, ShapeUtil::MakeShape(S32, {})},
      std::move(branches), /*devices_per_host=*/1);
  ConditionalThunk* conditional_ptr = conditional.get();

  ThunkSequence thunks;
  thunks.push_back(std::move(conditional));

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, ConvertToCommandsOptions()));

  EXPECT_EQ(conditional_ptr->kind(), Thunk::Kind::kConditional);

  std::vector<std::string> command_names;
  CHECK_OK(commands.Walk([&](Command* command) {
    command_names.push_back(std::string(command->profile_annotation()));
    return absl::OkStatus();
  }));
  EXPECT_THAT(command_names, ElementsAre("conditional", "branch0", "branch1"));
}

TEST_F(CommandBufferCmdEmitterTest, ConvertsWhileThunkToCommand) {
  BufferAllocation pred_alloc(/*index=*/0, /*size=*/sizeof(bool), /*color=*/0);
  BufferAllocation data_alloc(/*index=*/1, /*size=*/2 * 1024, /*color=*/0);

  BufferAllocation::Slice pred_slice(&pred_alloc, /*offset=*/0,
                                     /*size=*/sizeof(bool));
  BufferAllocation::Slice cond_slice(&data_alloc, /*offset=*/0,
                                     /*size=*/1024);
  BufferAllocation::Slice body_slice(&data_alloc, /*offset=*/1024,
                                     /*size=*/1024);

  ThunkSequence cond_thunks =
      ThunkSequence::Of<FakeKernelThunk>(NextThunkInfo("cond"), cond_slice);

  ThunkSequence body_thunks =
      ThunkSequence::Of<FakeKernelThunk>(NextThunkInfo("body"), body_slice);

  auto while_thunk = std::make_unique<WhileThunk>(
      NextThunkInfo("while"), pred_slice, std::move(cond_thunks),
      std::move(body_thunks), /*trip_count=*/std::nullopt,
      /*devices_per_host=*/1);
  WhileThunk* while_ptr = while_thunk.get();

  ThunkSequence thunks;
  thunks.push_back(std::move(while_thunk));

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, ConvertToCommandsOptions()));

  EXPECT_EQ(while_ptr->kind(), Thunk::Kind::kWhile);

  std::vector<std::string> command_names;
  CHECK_OK(commands.Walk([&](Command* command) {
    command_names.push_back(std::string(command->profile_annotation()));
    return absl::OkStatus();
  }));
  EXPECT_THAT(command_names, ElementsAre("while", "cond", "body"));
}

TEST_F(CommandBufferCmdEmitterTest, ConvertsWhileThunkRepeatedly) {
  BufferAllocation pred_alloc(/*index=*/0, /*size=*/sizeof(bool), /*color=*/0);
  BufferAllocation data_alloc(/*index=*/1, /*size=*/2 * 1024, /*color=*/0);

  BufferAllocation::Slice pred_slice(&pred_alloc, /*offset=*/0,
                                     /*size=*/sizeof(bool));
  BufferAllocation::Slice cond_slice(&data_alloc, /*offset=*/0,
                                     /*size=*/1024);
  BufferAllocation::Slice body_slice(&data_alloc, /*offset=*/1024,
                                     /*size=*/1024);

  ThunkSequence cond_thunks =
      ThunkSequence::Of<FakeKernelThunk>(NextThunkInfo("cond"), cond_slice);

  ThunkSequence body_thunks =
      ThunkSequence::Of<FakeKernelThunk>(NextThunkInfo("body"), body_slice);

  ThunkSequence thunks = ThunkSequence::Of<WhileThunk>(
      NextThunkInfo("while"), pred_slice, std::move(cond_thunks),
      std::move(body_thunks), /*trip_count=*/std::nullopt,
      /*devices_per_host=*/1);

  auto collect_command_names = [](CommandExecutor& commands) {
    std::vector<std::string> command_names;
    CHECK_OK(commands.Walk([&](Command* command) {
      command_names.push_back(std::string(command->profile_annotation()));
      return absl::OkStatus();
    }));
    return command_names;
  };

  ASSERT_OK_AND_ASSIGN(CommandExecutor first_commands,
                       ConvertToCommands(thunks, ConvertToCommandsOptions()));
  EXPECT_THAT(collect_command_names(first_commands),
              ElementsAre("while", "cond", "body"));

  ConvertToCommandsOptions concurrent_options;
  concurrent_options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrent;
  ASSERT_OK_AND_ASSIGN(CommandExecutor second_commands,
                       ConvertToCommands(thunks, concurrent_options));
  ASSERT_TRUE(second_commands.execution_graph().has_value());
  EXPECT_THAT(collect_command_names(second_commands),
              ElementsAre("while", "cond", "body"));
}

TEST_F(CommandBufferCmdEmitterTest, ConvertsConditionalThunkRepeatedly) {
  BufferAllocation branch_index_alloc(/*index=*/0, /*size=*/sizeof(int32_t),
                                      /*color=*/0);
  BufferAllocation data_alloc(/*index=*/1, /*size=*/2 * 1024, /*color=*/0);

  BufferAllocation::Slice branch_index_slice(&branch_index_alloc, /*offset=*/0,
                                             /*size=*/sizeof(int32_t));
  BufferAllocation::Slice branch0_slice(&data_alloc, /*offset=*/0,
                                        /*size=*/1024);
  BufferAllocation::Slice branch1_slice(&data_alloc, /*offset=*/1024,
                                        /*size=*/1024);

  ThunkSequence branch0 = ThunkSequence::Of<FakeKernelThunk>(
      NextThunkInfo("branch0"), branch0_slice);

  ThunkSequence branch1 = ThunkSequence::Of<FakeKernelThunk>(
      NextThunkInfo("branch1"), branch1_slice);

  std::vector<ThunkSequence> branches;
  branches.push_back(std::move(branch0));
  branches.push_back(std::move(branch1));

  ThunkSequence thunks = ThunkSequence::Of<ConditionalThunk>(
      NextThunkInfo("conditional"),
      ShapedSlice{branch_index_slice, ShapeUtil::MakeShape(S32, {})},
      std::move(branches), /*devices_per_host=*/1);

  auto collect_command_names = [](CommandExecutor& commands) {
    std::vector<std::string> command_names;
    CHECK_OK(commands.Walk([&](Command* command) {
      command_names.push_back(std::string(command->profile_annotation()));
      return absl::OkStatus();
    }));
    return command_names;
  };

  ASSERT_OK_AND_ASSIGN(CommandExecutor first_commands,
                       ConvertToCommands(thunks, ConvertToCommandsOptions()));
  EXPECT_THAT(collect_command_names(first_commands),
              ElementsAre("conditional", "branch0", "branch1"));

  ConvertToCommandsOptions concurrent_options;
  concurrent_options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrent;
  ASSERT_OK_AND_ASSIGN(CommandExecutor second_commands,
                       ConvertToCommands(thunks, concurrent_options));
  ASSERT_TRUE(second_commands.execution_graph().has_value());
  EXPECT_THAT(collect_command_names(second_commands),
              ElementsAre("conditional", "branch0", "branch1"));
}

TEST_F(CommandBufferCmdEmitterTest,
       ConvertsBoolConditionalBranchesInCaseOrder) {
  BufferAllocation branch_index_alloc(/*index=*/0, /*size=*/sizeof(bool),
                                      /*color=*/0);
  BufferAllocation data_alloc(/*index=*/1, /*size=*/2 * 1024, /*color=*/0);

  BufferAllocation::Slice branch_index_slice(&branch_index_alloc, /*offset=*/0,
                                             /*size=*/sizeof(bool));
  BufferAllocation::Slice false_slice(&data_alloc, /*offset=*/0, /*size=*/1024);
  BufferAllocation::Slice true_slice(&data_alloc, /*offset=*/1024,
                                     /*size=*/1024);

  ThunkSequence false_branch = ThunkSequence::Of<FakeKernelThunk>(
      NextThunkInfo("false_branch"), false_slice);

  ThunkSequence true_branch = ThunkSequence::Of<FakeKernelThunk>(
      NextThunkInfo("true_branch"), true_slice);

  std::vector<ThunkSequence> branches;
  branches.push_back(std::move(false_branch));
  branches.push_back(std::move(true_branch));

  ThunkSequence thunks = ThunkSequence::Of<ConditionalThunk>(
      NextThunkInfo("conditional"),
      ShapedSlice{branch_index_slice, ShapeUtil::MakeShape(PRED, {})},
      std::move(branches), /*devices_per_host=*/1);

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, ConvertToCommandsOptions()));

  std::vector<std::string> command_names;
  CHECK_OK(commands.Walk([&](Command* command) {
    command_names.push_back(std::string(command->profile_annotation()));
    return absl::OkStatus();
  }));
  EXPECT_THAT(command_names,
              ElementsAre("conditional", "true_branch", "false_branch"));
}

TEST_F(CommandBufferCmdEmitterTest, ConcurrentRegionsNestedThunk) {
  BufferAllocation allocation(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice slice(&allocation, /*offset=*/0, /*size=*/1024);

  ThunkSequence nested_thunks =
      ThunkSequence::Of<FakeKernelThunk>(NextThunkInfo("nested_kernel"), slice);
  auto seq_thunk = std::make_unique<SequentialThunk>(NextThunkInfo("seq_thunk"),
                                                     std::move(nested_thunks));
  seq_thunk->set_concurrent_region_id(42);
  ThunkSequence thunks;
  thunks.push_back(std::move(seq_thunk));
  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;
  EXPECT_OK(ConvertToCommands(thunks, options));
}

TEST_F(CommandBufferCmdEmitterTest, ConcurrentRegionsWithEmptyThunkAtStart) {
  BufferAllocation allocation(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice slice(&allocation, /*offset=*/0, /*size=*/1024);
  ThunkSequence thunks;
  auto empty_seq = std::make_unique<SequentialThunk>(NextThunkInfo("empty_seq"),
                                                     ThunkSequence());
  empty_seq->set_concurrent_region_id(42);
  thunks.push_back(std::move(empty_seq));

  auto real_kernel =
      std::make_unique<FakeKernelThunk>(NextThunkInfo("real_kernel"), slice);
  real_kernel->set_concurrent_region_id(43);
  thunks.push_back(std::move(real_kernel));
  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  EXPECT_EQ(commands.size(), 1);
  auto node_id = NamesToNodeIds(commands);
  EXPECT_EQ(node_id.size(), 1);
  EXPECT_EQ(node_id.count("real_kernel"), 1);
  EXPECT_EQ(node_id["real_kernel"], 0);
  ASSERT_TRUE(commands.execution_graph().has_value());
  EXPECT_THAT(commands.execution_graph()->nodes_defs(),
              ElementsAre(AllOf(
                  Field(&ExecutionGraph::NodeDef::in_edges, IsEmpty()),
                  Field(&ExecutionGraph::NodeDef::out_edges, IsEmpty()))));
}

TEST_F(CommandBufferCmdEmitterTest, ConcurrentRegionsNestedThunksMultiple) {
  BufferAllocation allocation(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice slice(&allocation, /*offset=*/0, /*size=*/1024);

  ThunkSequence nested_thunks_1;
  nested_thunks_1.Emplace<FakeKernelThunk>(NextThunkInfo("k1"), slice);
  nested_thunks_1.Emplace<FakeKernelThunk>(NextThunkInfo("k2"), slice);
  auto seq_thunk_1 = std::make_unique<SequentialThunk>(
      NextThunkInfo("seq1"), std::move(nested_thunks_1));
  seq_thunk_1->set_concurrent_region_id(42);

  ThunkSequence nested_thunks_2;
  nested_thunks_2.Emplace<FakeKernelThunk>(NextThunkInfo("k3"), slice);
  nested_thunks_2.Emplace<FakeKernelThunk>(NextThunkInfo("k4"), slice);
  auto seq_thunk_2 = std::make_unique<SequentialThunk>(
      NextThunkInfo("seq2"), std::move(nested_thunks_2));
  seq_thunk_2->set_concurrent_region_id(42);

  ThunkSequence thunks;
  thunks.push_back(std::move(seq_thunk_1));
  thunks.push_back(std::move(seq_thunk_2));

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));

  std::map<std::string, ExecutionGraph::NodeId> name_to_ids =
      NamesToNodeIds(commands);
  EXPECT_EQ(name_to_ids["k1"], 0);
  EXPECT_EQ(name_to_ids["k2"], 1);
  EXPECT_EQ(name_to_ids["k3"], 2);
  EXPECT_EQ(name_to_ids["k4"], 3);

  // "k3" (first command of successor seq_thunk_2) should depend on "k2"
  // (last command of predecessor seq_thunk_1).
  EXPECT_THAT(
      commands.execution_graph()->nodes_defs()[name_to_ids["k2"]].out_edges,
      UnorderedElementsAre(HasEdgeTo(name_to_ids["k3"])));
}

TEST_F(CommandBufferCmdEmitterTest,
       ConcurrentRegionsBoundarySafetyWithEmptyThunks) {
  BufferAllocation allocation(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice slice_a(&allocation, /*offset=*/0, /*size=*/512);
  BufferAllocation::Slice slice_b(&allocation, /*offset=*/512, /*size=*/512);
  ThunkSequence thunks;

  const auto add_real_thunk = [&](absl::string_view name,
                                  BufferAllocation::Slice slice,
                                  uint64_t region_id) {
    auto real_thunk =
        std::make_unique<FakeKernelThunk>(NextThunkInfo(name), slice);
    real_thunk->set_concurrent_region_id(region_id);
    thunks.push_back(std::move(real_thunk));
  };
  const auto add_empty_thunk = [&](absl::string_view name, uint64_t region_id) {
    auto empty_thunk =
        std::make_unique<SequentialThunk>(NextThunkInfo(name), ThunkSequence());
    empty_thunk->set_concurrent_region_id(region_id);
    thunks.push_back(std::move(empty_thunk));
  };
  // Expected schedule (with 2 lanes):
  // Region0: real_a, real_b, empty_c
  //    Sources: real_a, real_b
  //    Sinks: empty_c, real_b
  //      empty_c
  //      real_b
  //  Region1: empty_d, real_f, real_e
  //    Sources: empty_d, real_f
  //    Sinks: real_e, real_f
  add_real_thunk("real_a", slice_a, 42);
  add_real_thunk("real_b", slice_b, 42);
  add_empty_thunk("empty_c", 42);  // < Empty sink.
  add_empty_thunk("empty_d", 43);  // < Empty source.
  add_real_thunk("real_f", slice_b, 43);
  add_real_thunk("real_e", slice_a, 43);

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));

  std::map<std::string, ExecutionGraph::NodeId> name_to_ids =
      NamesToNodeIds(commands);
  // Safely store the temporary to avoid the dangling C++ span reference!
  std::optional<const ExecutionGraph> graph = commands.execution_graph();
  ASSERT_TRUE(graph.has_value());
  absl::Span<const ExecutionGraph::NodeDef> nodes = graph->nodes_defs();

  ASSERT_NE(name_to_ids.find("real_a"), name_to_ids.end());
  ASSERT_NE(name_to_ids.find("real_b"), name_to_ids.end());
  ASSERT_NE(name_to_ids.find("real_e"), name_to_ids.end());
  ASSERT_NE(name_to_ids.find("real_f"), name_to_ids.end());

  EXPECT_THAT(nodes[name_to_ids["real_a"]].out_edges,
              UnorderedElementsAre(HasEdgeTo(name_to_ids["real_e"]),
                                   HasEdgeTo(name_to_ids["real_f"])));
  EXPECT_THAT(nodes[name_to_ids["real_b"]].out_edges,
              UnorderedElementsAre(HasEdgeTo(name_to_ids["real_e"]),
                                   HasEdgeTo(name_to_ids["real_f"])));
}

TEST_F(CommandBufferCmdEmitterTest,
       ConcurrentRegionsFlatteningEnforcesLaneLimit) {
  BufferAllocation allocation(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice slice_a(&allocation, /*offset=*/0, /*size=*/256);
  BufferAllocation::Slice slice_b(&allocation, /*offset=*/256, /*size=*/256);
  BufferAllocation::Slice slice_c(&allocation, /*offset=*/512, /*size=*/256);
  ThunkSequence thunks;
  auto k1 = std::make_unique<FakeKernelThunk>(NextThunkInfo("k1"), slice_a);
  k1->set_concurrent_region_id(42);
  thunks.push_back(std::move(k1));
  // seq_thunk (42) contains k2 (slice_b, 42) and k3 (slice_c, 42)
  ThunkSequence nested_thunks;
  nested_thunks.Emplace<FakeKernelThunk>(NextThunkInfo("k2"), slice_b);
  nested_thunks.Emplace<FakeKernelThunk>(NextThunkInfo("k3"), slice_c);
  auto seq_thunk = std::make_unique<SequentialThunk>(NextThunkInfo("seq"),
                                                     std::move(nested_thunks));
  seq_thunk->set_concurrent_region_id(42);
  thunks.push_back(std::move(seq_thunk));
  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));

  std::map<std::string, ExecutionGraph::NodeId> name_to_ids =
      NamesToNodeIds(commands);
  std::optional<const ExecutionGraph> graph = commands.execution_graph();
  ASSERT_TRUE(graph.has_value());
  absl::Span<const ExecutionGraph::NodeDef> nodes = graph->nodes_defs();

  ASSERT_NE(name_to_ids.find("k1"), name_to_ids.end());
  ASSERT_NE(name_to_ids.find("k2"), name_to_ids.end());
  ASSERT_NE(name_to_ids.find("k3"), name_to_ids.end());

  // Since k1, k2, and k3 have no data conflicts, they are scheduled as:
  // Lane 0: k1 -> k3
  // Lane 1: k2
  EXPECT_THAT(nodes[name_to_ids["k1"]].out_edges,
              UnorderedElementsAre(HasEdgeTo(name_to_ids["k3"])));
  EXPECT_THAT(nodes[name_to_ids["k2"]].out_edges, IsEmpty());
}

TEST_F(CommandBufferCmdEmitterTest, ConcurrentRegionsForwardDependencies) {
  BufferAllocation allocation(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice slice_a(&allocation, /*offset=*/0, /*size=*/256);
  BufferAllocation::Slice slice_b(&allocation, /*offset=*/256, /*size=*/256);
  BufferAllocation::Slice slice_c(&allocation, /*offset=*/512, /*size=*/256);
  BufferAllocation::Slice slice_d(&allocation, /*offset=*/768, /*size=*/256);
  ThunkSequence thunks;

  const auto add_kernel = [&](absl::string_view name,
                              BufferAllocation::Slice slice) {
    auto kernel = std::make_unique<FakeKernelThunk>(NextThunkInfo(name), slice);
    kernel->set_concurrent_region_id(42);
    thunks.push_back(std::move(kernel));
  };

  add_kernel("a", slice_a);
  add_kernel("b", slice_b);
  add_kernel("c", slice_c);
  add_kernel("d", slice_d);

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrentRegions;

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));

  std::map<std::string, ExecutionGraph::NodeId> name_to_ids =
      NamesToNodeIds(commands);
  std::optional<const ExecutionGraph> graph = commands.execution_graph();
  ASSERT_TRUE(graph.has_value());
  absl::Span<const ExecutionGraph::NodeDef> nodes = graph->nodes_defs();

  ASSERT_NE(name_to_ids.find("a"), name_to_ids.end());
  ASSERT_NE(name_to_ids.find("b"), name_to_ids.end());
  ASSERT_NE(name_to_ids.find("c"), name_to_ids.end());
  ASSERT_NE(name_to_ids.find("d"), name_to_ids.end());

  // Since a, b, c, and d have no data conflicts, they are scheduled as:
  // Lane 0: a -> c
  // Lane 1: b -> d
  EXPECT_THAT(nodes[name_to_ids["a"]].out_edges,
              UnorderedElementsAre(HasEdgeTo(name_to_ids["c"])));
  EXPECT_THAT(nodes[name_to_ids["b"]].out_edges,
              UnorderedElementsAre(HasEdgeTo(name_to_ids["d"])));
  EXPECT_THAT(nodes[name_to_ids["c"]].out_edges, IsEmpty());
  EXPECT_THAT(nodes[name_to_ids["d"]].out_edges, IsEmpty());
}

class AsyncCommandBufferCmdEmitterTest : public CommandBufferCmdEmitterTest {
 protected:
  void Kernel(ThunkSequence& thunks, absl::string_view name, int64_t slot) {
    thunks.Emplace<FakeKernelThunk>(
        NextThunkInfo(name),
        BufferAllocation::Slice(&allocation_, slot * 1024, 1024));
  }

  AsyncStartThunk* Start(ThunkSequence& thunks, ExecutionStreamId stream,
                         ThunkSequence body) {
    auto start = std::make_unique<AsyncStartThunk>(NextThunkInfo("start"),
                                                   stream, std::move(body),
                                                   /*devices_per_host=*/1);
    AsyncStartThunk* result = start.get();
    thunks.push_back(std::move(start));
    return result;
  }

  void Done(ThunkSequence& thunks, const AsyncStartThunk* start,
            absl::string_view name) {
    thunks.Emplace<AsyncDoneThunk>(NextThunkInfo(name),
                                   start->async_execution());
  }

  // Check reachability rather than direct edges: graph construction can remove
  // redundant edges without changing the execution order.
  bool HappensBefore(CommandExecutor& commands, const std::string& before,
                     const std::string& after) {
    auto ids = NamesToNodeIds(commands);
    if (!ids.contains(before) || !ids.contains(after)) {
      return false;
    }
    auto graph = commands.execution_graph();
    std::vector<bool> reachable(commands.size(), false);
    reachable[ids.at(before)] = true;
    for (int64_t i = ids.at(before); i < static_cast<int64_t>(commands.size());
         ++i) {
      if (!reachable[i]) {
        continue;
      }
      for (const auto& edge : graph->nodes_defs()[i].out_edges) {
        reachable[edge.id] = true;
      }
    }
    return reachable[ids.at(after)];
  }

  const ConvertToCommandsOptions options_ = {
      CommandExecutor::SynchronizationMode::kLHS};

 private:
  BufferAllocation allocation_{0, 16 * 1024, 0};
};

TEST_F(AsyncCommandBufferCmdEmitterTest, KeepsOrdinaryCommandsOrdered) {
  ThunkSequence thunks;
  Kernel(thunks, "first", 0);
  ThunkSequence nested;
  Kernel(nested, "second", 1);
  thunks.Emplace<SequentialThunk>(NextThunkInfo("sequential"),
                                  std::move(nested));
  Kernel(thunks, "third", 2);

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options_));
  ASSERT_EQ(commands.size(), 3);
  EXPECT_TRUE(commands.execution_graph()->is_sequential());
  EXPECT_TRUE(HappensBefore(commands, "first", "second"));
  EXPECT_TRUE(HappensBefore(commands, "second", "third"));
}

TEST_F(AsyncCommandBufferCmdEmitterTest, PreservesFlattenedAsyncOrder) {
  ThunkSequence thunks;
  Kernel(thunks, "before", 0);
  ThunkSequence body;
  Kernel(body, "async_a", 1);
  ThunkSequence nested;
  Kernel(nested, "async_b", 2);
  body.Emplace<SequentialThunk>(NextThunkInfo("sequential"), std::move(nested));
  AsyncStartThunk* start =
      Start(thunks, CommunicationStreamId(0), std::move(body));
  Kernel(thunks, "main_a", 3);
  Kernel(thunks, "main_b", 4);
  Done(thunks, start, "done");
  Kernel(thunks, "after", 5);

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options_));
  EXPECT_EQ(commands.size(), 6);
  EXPECT_FALSE(commands.execution_graph()->is_sequential());
  EXPECT_TRUE(HappensBefore(commands, "before", "async_a"));
  EXPECT_TRUE(HappensBefore(commands, "before", "main_a"));
  EXPECT_TRUE(HappensBefore(commands, "async_a", "async_b"));
  EXPECT_TRUE(HappensBefore(commands, "main_a", "main_b"));
  EXPECT_TRUE(HappensBefore(commands, "async_b", "after"));
  EXPECT_TRUE(HappensBefore(commands, "main_b", "after"));
  EXPECT_FALSE(HappensBefore(commands, "async_b", "main_a"));
  EXPECT_FALSE(HappensBefore(commands, "main_b", "async_a"));
}

TEST_F(AsyncCommandBufferCmdEmitterTest,
       LocalityRegionRunsConcurrentlyWithGenericAsync) {
  ThunkSequence thunks;
  Kernel(thunks, "before", 0);
  ThunkSequence locality_body;
  Kernel(locality_body, "ld0_body", 1);
  auto locality = std::make_unique<AsyncStartThunk>(
      NextThunkInfo("ld0"), LocalityDomainStreamId(0), std::move(locality_body),
      /*devices_per_host=*/1);
  AsyncStartThunk* locality_start = locality.get();
  thunks.push_back(std::move(locality));
  ThunkSequence generic_body;
  Kernel(generic_body, "async_a", 2);
  AsyncStartThunk* generic_start =
      Start(thunks, CommunicationStreamId(0), std::move(generic_body));
  Kernel(thunks, "main_a", 3);
  Done(thunks, generic_start, "generic_done");
  Done(thunks, locality_start, "locality_done");
  Kernel(thunks, "after", 4);

  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options_));
  // The locality region is one child-graph command; dones emit no nodes.
  EXPECT_EQ(commands.size(), 5);
  EXPECT_TRUE(HappensBefore(commands, "before", "ld0"));
  EXPECT_TRUE(HappensBefore(commands, "before", "async_a"));
  EXPECT_TRUE(HappensBefore(commands, "before", "main_a"));
  EXPECT_FALSE(HappensBefore(commands, "ld0", "async_a"));
  EXPECT_FALSE(HappensBefore(commands, "async_a", "ld0"));
  EXPECT_FALSE(HappensBefore(commands, "ld0", "main_a"));
  EXPECT_FALSE(HappensBefore(commands, "main_a", "ld0"));
  EXPECT_TRUE(HappensBefore(commands, "ld0", "after"));
  EXPECT_TRUE(HappensBefore(commands, "async_a", "after"));
  EXPECT_TRUE(HappensBefore(commands, "main_a", "after"));
}

}  // namespace
}  // namespace xla::gpu
