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

#include "xla/runtime/execution_graph.h"

#include <memory>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/runtime/buffer_use.h"
#include "xla/runtime/resource_use.h"
#include "xla/service/buffer_assignment.h"
#include "xla/shape.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::testing::ElementsAre;

using NodeEdge = ExecutionGraph::NodeEdge;

// Give aliases to the edge kinds to make tests more readable.
static constexpr auto kExecution = NodeEdge::Kind::kExecution;
static constexpr auto kScheduling = NodeEdge::Kind::kScheduling;

// A test-only operation for verifying execution graph implementation.
class Operation : public ExecutionGraph::Operation {
 public:
  explicit Operation(std::vector<BufferUse> buffers,
                     std::vector<ResourceUse> resources = {})
      : buffers_(std::move(buffers)), resources_(std::move(resources)) {}

  absl::string_view name() const final { return ""; }

  absl::Span<const BufferUse> BufferUses() const final { return buffers_; }

  absl::Span<const ResourceUse> ResourceUses() const final {
    return resources_;
  }

 private:
  std::vector<BufferUse> buffers_;
  std::vector<ResourceUse> resources_;
};

TEST(ExecutionGraphTest, EdgePriority) {
  // Scheduling edge has weaker ordering guarantee than an execution edge.
  EXPECT_LE(kScheduling, kExecution);
}

TEST(ExecutionGraphTest, DependencyOrdering) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);

  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);
  BufferAllocation::Slice slice1(&alloc, /*offset=*/40, /*size=*/40);
  BufferAllocation::Slice slice2(&alloc, /*offset=*/20, /*size=*/40);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape),
                                  BufferUse::Write(slice0, slice_shape)}));
  operations.push_back(Operation({BufferUse::Read(slice1, slice_shape),
                                  BufferUse::Write(slice1, slice_shape)}));
  operations.push_back(Operation({BufferUse::Read(slice2, slice_shape),
                                  BufferUse::Write(slice2, slice_shape)}));

  TF_ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                          ExecutionGraph::Create<Operation>(operations));

  EXPECT_FALSE(execution_graph.is_sequential());
  EXPECT_THAT(execution_graph.source(), ElementsAre(0, 1));
  EXPECT_THAT(execution_graph.sink(), ElementsAre(2));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.in_edges(2),
              ElementsAre(NodeEdge{kExecution, 0}, NodeEdge{kExecution, 1}));

  EXPECT_EQ(execution_graph.priority(0), 1);
  EXPECT_EQ(execution_graph.priority(1), 1);
  EXPECT_EQ(execution_graph.priority(2), 0);
}

TEST(ExecutionGraphTest, SequentialOrdering) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice(&alloc, /*offset=*/0, /*size=*/40);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Read(slice, slice_shape),
                                  BufferUse::Write(slice, slice_shape)}));
  operations.push_back(Operation({BufferUse::Read(slice, slice_shape),
                                  BufferUse::Write(slice, slice_shape)}));
  operations.push_back(Operation({BufferUse::Read(slice, slice_shape),
                                  BufferUse::Write(slice, slice_shape)}));

  TF_ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                          ExecutionGraph::Create<Operation>(operations));

  EXPECT_TRUE(execution_graph.is_sequential());
  EXPECT_THAT(execution_graph.source(), ElementsAre(0));
  EXPECT_THAT(execution_graph.sink(), ElementsAre(2));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 1}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.in_edges(1),
              ElementsAre(NodeEdge{kExecution, 0}));
  EXPECT_THAT(execution_graph.in_edges(2),
              ElementsAre(NodeEdge{kExecution, 1}));

  EXPECT_EQ(execution_graph.priority(0), 2);
  EXPECT_EQ(execution_graph.priority(1), 1);
  EXPECT_EQ(execution_graph.priority(2), 0);
}

TEST(ExecutionGraphTest, TokenResourceOrdering) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);

  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);
  BufferAllocation::Slice slice1(&alloc, /*offset=*/40, /*size=*/40);

  auto resource = Resource::Create(Resource::Kind::kToken);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape),
                                  BufferUse::Write(slice0, slice_shape)},
                                 {ResourceUse::Write(resource)}));
  operations.push_back(Operation({BufferUse::Read(slice1, slice_shape),
                                  BufferUse::Write(slice1, slice_shape)},
                                 {ResourceUse::Write(resource)}));

  TF_ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                          ExecutionGraph::Create<Operation>(operations));

  EXPECT_TRUE(execution_graph.is_sequential());
  EXPECT_THAT(execution_graph.source(), ElementsAre(0));
  EXPECT_THAT(execution_graph.sink(), ElementsAre(1));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 1}));
  EXPECT_THAT(execution_graph.in_edges(1),
              ElementsAre(NodeEdge{kExecution, 0}));

  EXPECT_EQ(execution_graph.priority(0), 1);
  EXPECT_EQ(execution_graph.priority(1), 0);
}

TEST(ExecutionGraphTest, CollectivesResourceOrdering) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);

  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);
  BufferAllocation::Slice slice1(&alloc, /*offset=*/40, /*size=*/40);

  auto resource = Resource::Create(Resource::Kind::kCollectiveCommunicator);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape),
                                  BufferUse::Write(slice0, slice_shape)},
                                 {ResourceUse::Write(resource)}));
  operations.push_back(Operation({BufferUse::Read(slice1, slice_shape),
                                  BufferUse::Write(slice1, slice_shape)},
                                 {ResourceUse::Write(resource)}));
  operations.push_back(Operation({BufferUse::Read(slice1, slice_shape),
                                  BufferUse::Write(slice1, slice_shape)},
                                 {ResourceUse::Write(resource)}));

  TF_ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                          ExecutionGraph::Create<Operation>(operations));

  EXPECT_TRUE(execution_graph.is_sequential());
  EXPECT_THAT(execution_graph.source(), ElementsAre(0));
  EXPECT_THAT(execution_graph.sink(), ElementsAre(2));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 1}));

  EXPECT_THAT(execution_graph.in_edges(1),
              ElementsAre(NodeEdge{kExecution, 0}));

  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.in_edges(2),
              ElementsAre(NodeEdge{kExecution, 1}));

  EXPECT_EQ(execution_graph.priority(0), 2);
  EXPECT_EQ(execution_graph.priority(1), 1);
  EXPECT_EQ(execution_graph.priority(2), 0);
}

TEST(ExecutionGraphTest, TransitiveReduction) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice(&alloc, /*offset=*/0, /*size=*/40);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Read(slice, slice_shape),
                                  BufferUse::Write(slice, slice_shape)}));
  operations.push_back(Operation({BufferUse::Read(slice, slice_shape),
                                  BufferUse::Write(slice, slice_shape)}));
  operations.push_back(Operation({BufferUse::Read(slice, slice_shape),
                                  BufferUse::Write(slice, slice_shape)}));

  TF_ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                          ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(execution_graph.source(), ElementsAre(0));
  EXPECT_THAT(execution_graph.sink(), ElementsAre(2));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 1}));
  EXPECT_THAT(execution_graph.in_edges(1),
              ElementsAre(NodeEdge{kExecution, 0}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.in_edges(2),
              ElementsAre(NodeEdge{kExecution, 1}));

  EXPECT_EQ(execution_graph.priority(0), 2);
  EXPECT_EQ(execution_graph.priority(1), 1);
  EXPECT_EQ(execution_graph.priority(2), 0);
}

TEST(ExecutionGraphTest, TransitiveReductionWithResourceEdge) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice(&alloc, /*offset=*/0, /*size=*/40);

  auto resource = Resource::Create(Resource::Kind::kCollectiveCommunicator);

  std::vector<Operation> operations;

  // All three operations are connected with resource execution edges, so
  // transitive reduction removes the direct 0-2 buffer execution edge.
  operations.push_back(Operation({BufferUse::Write(slice, slice_shape)},
                                 {ResourceUse::Write(resource)}));
  operations.push_back(
      Operation(/*buffers=*/{}, {ResourceUse::Write(resource)}));
  operations.push_back(Operation({BufferUse::Write(slice, slice_shape)},
                                 {ResourceUse::Write(resource)}));

  TF_ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                          ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(execution_graph.source(), ElementsAre(0));
  EXPECT_THAT(execution_graph.sink(), ElementsAre(2));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 1}));

  EXPECT_THAT(execution_graph.in_edges(1),
              ElementsAre(NodeEdge{kExecution, 0}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kExecution, 2}));

  EXPECT_THAT(execution_graph.in_edges(2),
              ElementsAre(NodeEdge{kExecution, 1}));

  EXPECT_EQ(execution_graph.priority(0), 2);
  EXPECT_EQ(execution_graph.priority(1), 1);
  EXPECT_EQ(execution_graph.priority(2), 0);
}

TEST(ExecutionGraphTest, LaunchOrderResourceCreatesSchedulingEdge) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);
  BufferAllocation::Slice slice1(&alloc, /*offset=*/40, /*size=*/40);

  auto launch_0_to_1 = Resource::Create(Resource::Kind::kLaunchOrder);
  auto launch_1_to_2 = Resource::Create(Resource::Kind::kLaunchOrder);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Write(slice0, slice_shape)},
                                 {ResourceUse::Write(launch_0_to_1)}));
  operations.push_back(Operation(
      {BufferUse::Write(slice1, slice_shape)},
      {ResourceUse::Read(launch_0_to_1), ResourceUse::Write(launch_1_to_2)}));
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape)},
                                 {ResourceUse::Read(launch_1_to_2)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                       ExecutionGraph::Create<Operation>(operations));

  // Concurrent execution is allowed and hence not necessarily sequential.
  EXPECT_FALSE(execution_graph.is_sequential());
  EXPECT_THAT(execution_graph.source(), ElementsAre(0));
  EXPECT_THAT(execution_graph.sink(), ElementsAre(1, 2));

  // Write-read relationship between 0 and 2 turns into a kExecution edge.
  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kScheduling, 1}, NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kScheduling, 2}));
  EXPECT_THAT(execution_graph.in_edges(2),
              ElementsAre(NodeEdge{kExecution, 0}, NodeEdge{kScheduling, 1}));
}

TEST(ExecutionGraphTest,
     TransitiveReductionExecutionEdgeAfterSchedulingOutEdge) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);

  auto launch_0_1 = Resource::Create(Resource::Kind::kLaunchOrder);
  auto launch_1_2 = Resource::Create(Resource::Kind::kLaunchOrder);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Write(slice0, slice_shape)},
                                 {ResourceUse::Write(launch_0_1)}));
  operations.push_back(Operation(
      /*buffers=*/{},
      {ResourceUse::Read(launch_0_1), ResourceUse::Write(launch_1_2)}));
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape),
                                  BufferUse::Write(slice0, slice_shape)},
                                 {ResourceUse::Read(launch_1_2)}));
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kScheduling, 1}, NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kScheduling, 2}));
  EXPECT_THAT(execution_graph.out_edges(2),
              ElementsAre(NodeEdge{kExecution, 3}));
  // Although 0 also reaches 3 via a kScheduling-first path (0 -> 1 -> 2 -> 3),
  // the kExecution path 0 --kExecution--> 2 --kExecution--> 3 still makes the
  // direct 0 --kExecution--> 3 edge redundant and prunes it.
  EXPECT_THAT(execution_graph.in_edges(3),
              ElementsAre(NodeEdge{kExecution, 2}));

  EXPECT_EQ(execution_graph.priority(0), 3);
  EXPECT_EQ(execution_graph.priority(1), 2);
  EXPECT_EQ(execution_graph.priority(2), 1);
  EXPECT_EQ(execution_graph.priority(3), 0);
}

TEST(ExecutionGraphTest,
     TransitiveReductionExecutionEdgeWithSiblingSchedulingEdge) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);

  auto launch_1_2 = Resource::Create(Resource::Kind::kLaunchOrder);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Write(slice0, slice_shape)}));
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape),
                                  BufferUse::Write(slice0, slice_shape)},
                                 {ResourceUse::Write(launch_1_2)}));
  operations.push_back(
      Operation(/*buffers=*/{}, {ResourceUse::Read(launch_1_2)}));
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 1}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kScheduling, 2}, NodeEdge{kExecution, 3}));
  EXPECT_THAT(execution_graph.in_edges(3),
              ElementsAre(NodeEdge{kExecution, 1}));

  EXPECT_EQ(execution_graph.priority(0), 3);
  EXPECT_EQ(execution_graph.priority(1), 2);
  EXPECT_EQ(execution_graph.priority(2), 0);
  EXPECT_EQ(execution_graph.priority(3), 0);
}

TEST(ExecutionGraphTest, TransitiveReductionPrunesEdgesAfterExecutionOutEdge) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);
  BufferAllocation::Slice slice1(&alloc, /*offset=*/40, /*size=*/40);

  auto launch_0_3 = Resource::Create(Resource::Kind::kLaunchOrder);
  auto launch_1_2 = Resource::Create(Resource::Kind::kLaunchOrder);
  auto launch_1_3 = Resource::Create(Resource::Kind::kLaunchOrder);

  // Graph has 0 --kExec--> 1, 1 --kSched--> 2, 1 --kSched--> 3, plus direct
  // 0 --kExec--> 2 and 0 --kSched--> 3. Under the first-edge rule, both direct
  // edges from 0 are pruned because paths from 0 begin with a kExecution edge.
  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Write(slice0, slice_shape),
                                  BufferUse::Write(slice1, slice_shape)},
                                 {ResourceUse::Write(launch_0_3)}));
  operations.push_back(Operation(
      {BufferUse::Read(slice0, slice_shape)},
      {ResourceUse::Write(launch_1_2), ResourceUse::Write(launch_1_3)}));
  operations.push_back(Operation({BufferUse::Read(slice1, slice_shape)},
                                 {ResourceUse::Read(launch_1_2)}));
  operations.push_back(Operation(
      /*buffers=*/{},
      {ResourceUse::Read(launch_0_3), ResourceUse::Read(launch_1_3)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 1}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kScheduling, 2}, NodeEdge{kScheduling, 3}));
  EXPECT_THAT(execution_graph.in_edges(2),
              ElementsAre(NodeEdge{kScheduling, 1}));
  EXPECT_THAT(execution_graph.in_edges(3),
              ElementsAre(NodeEdge{kScheduling, 1}));

  EXPECT_EQ(execution_graph.priority(0), 3);
  EXPECT_EQ(execution_graph.priority(1), 2);
  EXPECT_EQ(execution_graph.priority(2), 0);
  EXPECT_EQ(execution_graph.priority(3), 0);
}

TEST(ExecutionGraphTest,
     TransitiveReductionPrunesExecutionEdgeAcrossMixedPath) {
  BufferAllocation alloc(/*index=*/0, /*size=*/120, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);
  BufferAllocation::Slice slice1(&alloc, /*offset=*/40, /*size=*/40);
  BufferAllocation::Slice slice2(&alloc, /*offset=*/80, /*size=*/40);

  auto launch_1_2 = Resource::Create(Resource::Kind::kLaunchOrder);

  // Graph has 0 --kExec--> 1 --kSched--> 2 --kExec--> 3 and 0 --kExec--> 3.
  // Because the first edge 0 --kExec--> 1 is kExecution, 0 completes before 1
  // starts and 3 starts after 1 starts, so the direct 0 --kExec--> 3 edge is
  // pruned.
  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Write(slice0, slice_shape),
                                  BufferUse::Write(slice1, slice_shape)}));
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape)},
                                 {ResourceUse::Write(launch_1_2)}));
  operations.push_back(Operation({BufferUse::Write(slice2, slice_shape)},
                                 {ResourceUse::Read(launch_1_2)}));
  operations.push_back(Operation({BufferUse::Read(slice1, slice_shape),
                                  BufferUse::Read(slice2, slice_shape)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 1}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kScheduling, 2}));
  EXPECT_THAT(execution_graph.out_edges(2),
              ElementsAre(NodeEdge{kExecution, 3}));
  EXPECT_THAT(execution_graph.in_edges(3),
              ElementsAre(NodeEdge{kExecution, 2}));

  EXPECT_EQ(execution_graph.priority(0), 3);
  EXPECT_EQ(execution_graph.priority(1), 2);
  EXPECT_EQ(execution_graph.priority(2), 1);
  EXPECT_EQ(execution_graph.priority(3), 0);
}

TEST(ExecutionGraphTest,
     TransitiveReductionPreservesExecEdgeViaSchedThenExecPath) {
  BufferAllocation alloc(/*index=*/0, /*size=*/80, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);
  BufferAllocation::Slice slice1(&alloc, /*offset=*/40, /*size=*/40);

  auto launch_0_1 = Resource::Create(Resource::Kind::kLaunchOrder);

  // Graph has 0 --kSched--> 1 --kExec--> 2 and 0 --kExec--> 2. Because the
  // first edge is kScheduling, 1 may finish and 2 may start before 0 finishes,
  // so the direct 0 --kExec--> 2 edge must be preserved.
  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Write(slice0, slice_shape)},
                                 {ResourceUse::Write(launch_0_1)}));
  operations.push_back(Operation({BufferUse::Write(slice1, slice_shape)},
                                 {ResourceUse::Read(launch_0_1)}));
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape),
                                  BufferUse::Read(slice1, slice_shape)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(execution_graph.source(), ElementsAre(0));
  EXPECT_THAT(execution_graph.sink(), ElementsAre(2));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kScheduling, 1}, NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.in_edges(2),
              ElementsAre(NodeEdge{kExecution, 0}, NodeEdge{kExecution, 1}));

  EXPECT_EQ(execution_graph.priority(0), 2);
  EXPECT_EQ(execution_graph.priority(1), 1);
  EXPECT_EQ(execution_graph.priority(2), 0);
}

TEST(ExecutionGraphTest,
     TransitiveReductionPrunesSchedEdgeViaSchedThenExecPath) {
  BufferAllocation alloc(/*index=*/0, /*size=*/40, /*color=*/0);
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10});
  BufferAllocation::Slice slice0(&alloc, /*offset=*/0, /*size=*/40);

  auto launch_0_1 = Resource::Create(Resource::Kind::kLaunchOrder);
  auto launch_0_2 = Resource::Create(Resource::Kind::kLaunchOrder);

  // Graph has 0 --kSched--> 1 --kExec--> 2 and 0 --kSched--> 2. The path
  // guarantees 2 starts after 0 starts, so the direct 0 --kSched--> 2 edge
  // is pruned.
  std::vector<Operation> operations;
  operations.push_back(Operation(
      /*buffers=*/{},
      {ResourceUse::Write(launch_0_1), ResourceUse::Write(launch_0_2)}));
  operations.push_back(Operation({BufferUse::Write(slice0, slice_shape)},
                                 {ResourceUse::Read(launch_0_1)}));
  operations.push_back(Operation({BufferUse::Read(slice0, slice_shape)},
                                 {ResourceUse::Read(launch_0_2)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph execution_graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(execution_graph.source(), ElementsAre(0));
  EXPECT_THAT(execution_graph.sink(), ElementsAre(0, 2));

  EXPECT_THAT(execution_graph.out_edges(0),
              ElementsAre(NodeEdge{kScheduling, 1}));
  EXPECT_THAT(execution_graph.out_edges(1),
              ElementsAre(NodeEdge{kExecution, 2}));
  EXPECT_THAT(execution_graph.in_edges(2),
              ElementsAre(NodeEdge{kExecution, 1}));

  EXPECT_EQ(execution_graph.priority(0), 2);
  EXPECT_EQ(execution_graph.priority(1), 1);
  EXPECT_EQ(execution_graph.priority(2), 0);
}

}  // namespace
}  // namespace xla
