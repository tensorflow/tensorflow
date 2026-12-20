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

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/runtime/buffer_use.h"
#include "xla/runtime/resource_use.h"
#include "xla/service/buffer_allocation.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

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

TEST(ExecutionGraphTest, MiddleOverwriteKeepsOuterDependencies) {
  BufferAllocation alloc(/*index=*/0, /*size=*/32, /*color=*/0);
  Shape shape = ShapeUtil::MakeShape(U8, {8});
  BufferAllocation::Slice full(&alloc, /*offset=*/0, /*size=*/32);
  BufferAllocation::Slice left(&alloc, /*offset=*/0, /*size=*/8);
  BufferAllocation::Slice middle(&alloc, /*offset=*/8, /*size=*/16);
  BufferAllocation::Slice right(&alloc, /*offset=*/24, /*size=*/8);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Write(full, shape)}));
  operations.push_back(Operation({BufferUse::Write(middle, shape)}));
  operations.push_back(Operation({BufferUse::Read(left, shape)}));
  operations.push_back(Operation({BufferUse::Read(middle, shape)}));
  operations.push_back(Operation({BufferUse::Read(right, shape)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 1}, NodeEdge{kExecution, 2},
                          NodeEdge{kExecution, 4}));
  EXPECT_THAT(graph.out_edges(1), ElementsAre(NodeEdge{kExecution, 3}));
  EXPECT_THAT(graph.in_edges(2), ElementsAre(NodeEdge{kExecution, 0}));
  EXPECT_THAT(graph.in_edges(3), ElementsAre(NodeEdge{kExecution, 1}));
  EXPECT_THAT(graph.in_edges(4), ElementsAre(NodeEdge{kExecution, 0}));
}

// A zero-size slice conflicts with an equal zero-size slice and with a slice it
// lies strictly inside, not with one that starts or ends at its offset.
TEST(ExecutionGraphTest, ZeroSizeSliceAtAndInsideBoundaries) {
  BufferAllocation alloc(/*index=*/0, /*size=*/16, /*color=*/0);
  Shape shape = ShapeUtil::MakeShape(U8, {0});
  BufferAllocation::Slice range(&alloc, /*offset=*/4, /*size=*/8);
  BufferAllocation::Slice left_half(&alloc, /*offset=*/4, /*size=*/4);
  BufferAllocation::Slice at_start(&alloc, /*offset=*/4, /*size=*/0);
  BufferAllocation::Slice inside(&alloc, /*offset=*/8, /*size=*/0);
  BufferAllocation::Slice at_end(&alloc, /*offset=*/12, /*size=*/0);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Write(range, shape)}));
  operations.push_back(Operation({BufferUse::Write(at_start, shape)}));
  operations.push_back(Operation({BufferUse::Write(at_end, shape)}));
  operations.push_back(Operation({BufferUse::Write(inside, shape)}));
  operations.push_back(Operation({BufferUse::Read(at_start, shape)}));
  operations.push_back(Operation({BufferUse::Write(left_half, shape)}));
  operations.push_back(Operation({BufferUse::Read(inside, shape)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(graph.source(), ElementsAre(0, 1, 2));
  EXPECT_THAT(graph.sink(), ElementsAre(2, 4, 5, 6));
  EXPECT_THAT(graph.out_edges(0),
              ElementsAre(NodeEdge{kExecution, 3}, NodeEdge{kExecution, 5}));
  EXPECT_THAT(graph.out_edges(1), ElementsAre(NodeEdge{kExecution, 4}));
  EXPECT_THAT(graph.out_edges(2), IsEmpty());
  EXPECT_THAT(graph.out_edges(3), ElementsAre(NodeEdge{kExecution, 6}));
  EXPECT_THAT(graph.out_edges(5), IsEmpty());
  EXPECT_THAT(graph.in_edges(6), ElementsAre(NodeEdge{kExecution, 3}));
}

TEST(ExecutionGraphTest, NullResourceIsIgnored) {
  std::shared_ptr<Resource> token = Resource::Create(Resource::Kind::kToken);

  std::vector<Operation> operations;
  operations.push_back(
      Operation({}, {ResourceUse::Read(nullptr), ResourceUse::Write(nullptr),
                     ResourceUse::Write(token)}));
  operations.push_back(Operation({}, {ResourceUse::Write(nullptr)}));
  operations.push_back(
      Operation({}, {ResourceUse::Read(nullptr), ResourceUse::Read(token)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(graph.source(), ElementsAre(0, 1));
  EXPECT_THAT(graph.sink(), ElementsAre(1, 2));
  EXPECT_THAT(graph.out_edges(0), ElementsAre(NodeEdge{kExecution, 2}));
  EXPECT_THAT(graph.out_edges(1), IsEmpty());
  EXPECT_THAT(graph.in_edges(2), ElementsAre(NodeEdge{kExecution, 0}));
}

// `Create` works with doubled slice bounds, which do not fit in int64_t for
// these slices.
TEST(ExecutionGraphTest, BufferSlicesNearInt64Max) {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  BufferAllocation alloc(/*index=*/0, /*size=*/kMax, /*color=*/0);
  Shape shape = ShapeUtil::MakeShape(U8, {1});
  BufferAllocation::Slice middle(&alloc, /*offset=*/kMax / 2 - 3, /*size=*/8);
  BufferAllocation::Slice middle_byte(&alloc, /*offset=*/kMax / 2 + 1,
                                      /*size=*/1);
  BufferAllocation::Slice end(&alloc, /*offset=*/kMax, /*size=*/0);

  std::vector<Operation> operations;
  operations.push_back(Operation({BufferUse::Write(middle, shape)}));
  operations.push_back(Operation({BufferUse::Write(end, shape)}));
  operations.push_back(Operation({BufferUse::Read(middle_byte, shape)}));
  operations.push_back(Operation({BufferUse::Read(end, shape)}));

  ASSERT_OK_AND_ASSIGN(ExecutionGraph graph,
                       ExecutionGraph::Create<Operation>(operations));

  EXPECT_THAT(graph.in_edges(2), ElementsAre(NodeEdge{kExecution, 0}));
  EXPECT_THAT(graph.in_edges(3), ElementsAre(NodeEdge{kExecution, 1}));
}

TEST(ExecutionGraphTest, InvalidBufferSliceReturnsInvalidArgument) {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  BufferAllocation alloc(/*index=*/0, /*size=*/16, /*color=*/0);
  Shape shape = ShapeUtil::MakeShape(U8, {1});

  for (const BufferAllocation::Slice& bad_slice : {
           BufferAllocation::Slice(),
           BufferAllocation::Slice(&alloc, /*offset=*/-1, /*size=*/4),
           BufferAllocation::Slice(&alloc, /*offset=*/0, /*size=*/-1),
           BufferAllocation::Slice(&alloc, /*offset=*/kMax, /*size=*/1),
       }) {
    std::vector<Operation> operations;
    operations.push_back(Operation({BufferUse::Write(bad_slice, shape)}));
    EXPECT_THAT(ExecutionGraph::Create<Operation>(operations),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Invalid buffer slice")))
        << bad_slice.ToString();
  }
}

// Returns `num_ops` operations with random buffer uses in `allocations` and
// random uses of `resources`.
std::vector<Operation> MakeRandomOperations(
    std::mt19937& rng, int num_ops,
    absl::Span<const BufferAllocation> allocations,
    absl::Span<const std::shared_ptr<Resource>> resources, int max_buffer_uses,
    int max_resource_uses) {
  auto uniform = [&](int64_t n) -> int64_t {
    return static_cast<int64_t>(rng() % n);
  };
  Shape shape = ShapeUtil::MakeShape(U8, {1});

  std::vector<Operation> operations;
  operations.reserve(num_ops);
  for (int i = 0; i < num_ops; ++i) {
    std::vector<BufferUse> buffer_uses;
    const int64_t num_buffers = uniform(max_buffer_uses + 1);
    for (int64_t k = 0; k < num_buffers; ++k) {
      const BufferAllocation& alloc = allocations[uniform(allocations.size())];
      const int64_t offset = uniform(alloc.size() + 1);
      const int64_t max_size = std::min<int64_t>(8, alloc.size() - offset);
      const int64_t size =
          (max_size == 0 || uniform(3) == 0) ? 0 : 1 + uniform(max_size);
      BufferAllocation::Slice slice(&alloc, offset, size);
      buffer_uses.push_back(uniform(2) == 0 ? BufferUse::Read(slice, shape)
                                            : BufferUse::Write(slice, shape));
    }

    std::vector<ResourceUse> resource_uses;
    const int64_t num_resources = uniform(max_resource_uses + 1);
    for (int64_t k = 0; k < num_resources; ++k) {
      const std::shared_ptr<Resource>& resource =
          resources[uniform(resources.size())];
      resource_uses.push_back(uniform(5) < 2 ? ResourceUse::Write(resource)
                                             : ResourceUse::Read(resource));
    }

    operations.push_back(
        Operation(std::move(buffer_uses), std::move(resource_uses)));
  }
  return operations;
}

// Checks the graph that `ExecutionGraph::Create` builds for `operations`
// against the conflicts between all pairs of operations.
void ExpectMatchesBruteForceOracle(absl::Span<const Operation> operations) {
  constexpr size_t kMaxOracleOps = 4096;
  using Row = std::bitset<kMaxOracleOps>;
  ASSERT_LE(operations.size(), kMaxOracleOps);
  const int n = static_cast<int>(operations.size());

  std::vector<BufferUse::ReadWriteSet> buffer_rwsets(n);
  std::vector<ResourceUse::ReadWriteSet> resource_rwsets(n);
  for (int i = 0; i < n; ++i) {
    buffer_rwsets[i].AddAll(operations[i].BufferUses());
    resource_rwsets[i].AddAll(operations[i].ResourceUses());
  }

  // The edge kind each pair of operations needs, by the ReadWriteSet rules.
  std::vector<std::vector<NodeEdge>> raw_edges(n);
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (buffer_rwsets[i].HasConflicts(buffer_rwsets[j])) {
        raw_edges[i].push_back(NodeEdge{kExecution, j});
      } else if (resource_rwsets[i].HasConflicts(resource_rwsets[j])) {
        std::vector<ResourceUse> hits =
            resource_rwsets[i].Conflicts(resource_rwsets[j]);
        bool has_exec = absl::c_any_of(hits, [](const ResourceUse& u) {
          return NodeEdge::KindOf(u.resource()->kind()) == kExecution;
        });
        raw_edges[i].push_back(
            NodeEdge{has_exec ? kExecution : kScheduling, j});
      }
    }
  }

  std::vector<Row> reach(n);
  std::vector<std::vector<NodeEdge>> expected_out(n);
  std::vector<std::vector<NodeEdge>> expected_in(n);
  for (int i = n - 1; i >= 0; --i) {
    Row direct;
    Row via_exec;
    Row via_sched;
    for (const NodeEdge& edge : raw_edges[i]) {
      direct.set(edge.id);
      if (edge.kind == kExecution) {
        via_exec |= reach[edge.id];
      } else {
        via_sched |= reach[edge.id];
      }
    }
    reach[i] = direct | via_exec | via_sched;

    // The transitive reduction erases i -> j if j is reachable through another
    // successor o of i, unless i -> j is an execution edge and i -> o only a
    // scheduling edge.
    for (const NodeEdge& edge : raw_edges[i]) {
      if (via_exec.test(edge.id) ||
          (edge.kind == kScheduling && via_sched.test(edge.id))) {
        continue;
      }
      expected_out[i].push_back(edge);
    }
  }
  for (int i = 0; i < n; ++i) {
    for (const NodeEdge& edge : expected_out[i]) {
      expected_in[edge.id].push_back(NodeEdge{edge.kind, i});
    }
  }

  ASSERT_OK_AND_ASSIGN(ExecutionGraph graph,
                       ExecutionGraph::Create<Operation>(operations));
  for (int i = 0; i < n; ++i) {
    EXPECT_THAT(graph.out_edges(i), ElementsAreArray(expected_out[i]))
        << "node=" << i;
    EXPECT_THAT(graph.in_edges(i), ElementsAreArray(expected_in[i]))
        << "node=" << i;
    EXPECT_EQ(graph.priority(i), static_cast<int64_t>(reach[i].count()))
        << "node=" << i;
  }
}

TEST(ExecutionGraphTest, RandomOperationsMatchBruteForceOracle) {
  constexpr int kNumTrials = 250;
  constexpr int64_t kAllocSize = 16;
  std::mt19937 rng(42);

  std::vector<BufferAllocation> allocations;
  allocations.emplace_back(/*index=*/0, kAllocSize, /*color=*/0);
  allocations.emplace_back(/*index=*/1, kAllocSize, /*color=*/0);
  std::vector<std::shared_ptr<Resource>> resources = {
      Resource::Create(Resource::Kind::kToken),
      Resource::Create(Resource::Kind::kCollectiveCommunicator),
      Resource::Create(Resource::Kind::kLaunchOrder),
      Resource::Create(Resource::Kind::kLaunchOrder),
  };

  for (int trial = 0; trial < kNumTrials; ++trial) {
    SCOPED_TRACE(testing::Message() << "trial=" << trial);
    const int num_ops = static_cast<int>(rng() % 30);
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesBruteForceOracle(
        MakeRandomOperations(rng, num_ops, allocations, resources,
                             /*max_buffer_uses=*/4, /*max_resource_uses=*/2)));
  }
}

// Uses more than two 1024-node blocks of the transitive reduction.
TEST(ExecutionGraphTest,
     RandomOperationsAcrossMultipleBlocksMatchBruteForceOracle) {
  constexpr int kNumOps = 2100;
  constexpr int64_t kAllocSize = 192;
  std::mt19937 rng(42);

  std::vector<BufferAllocation> allocations;
  allocations.emplace_back(/*index=*/0, kAllocSize, /*color=*/0);
  allocations.emplace_back(/*index=*/1, kAllocSize, /*color=*/0);
  constexpr Resource::Kind kKinds[] = {
      Resource::Kind::kLaunchOrder,
      Resource::Kind::kToken,
      Resource::Kind::kLaunchOrder,
      Resource::Kind::kCollectiveCommunicator,
  };
  std::vector<std::shared_ptr<Resource>> resources;
  resources.reserve(48);
  for (int i = 0; i < 48; ++i) {
    resources.push_back(Resource::Create(kKinds[i % 4]));
  }

  ASSERT_NO_FATAL_FAILURE(ExpectMatchesBruteForceOracle(
      MakeRandomOperations(rng, kNumOps, allocations, resources,
                           /*max_buffer_uses=*/1, /*max_resource_uses=*/1)));
}

// A chain: operation i reads a slice shared by all operations, writes its own
// slice and reads the slice of operation i - 1.
void BM_CreateExecutionGraph(benchmark::State& state) {
  constexpr int64_t kSliceBytes = 64;
  const int64_t num_ops = state.range(0);
  BufferAllocation packed(/*index=*/0, num_ops * kSliceBytes, /*color=*/0);
  BufferAllocation shared(/*index=*/1, kSliceBytes, /*color=*/0);
  BufferAllocation::Slice shared_slice(&shared, /*offset=*/0, kSliceBytes);
  Shape shape = ShapeUtil::MakeShape(U8, {kSliceBytes});

  std::vector<Operation> operations;
  operations.reserve(num_ops);
  for (int64_t i = 0; i < num_ops; ++i) {
    std::vector<BufferUse> uses = {
        BufferUse::Read(shared_slice, shape),
        BufferUse::Write(
            BufferAllocation::Slice(&packed, i * kSliceBytes, kSliceBytes),
            shape),
    };
    if (i > 0) {
      uses.push_back(BufferUse::Read(
          BufferAllocation::Slice(&packed, (i - 1) * kSliceBytes, kSliceBytes),
          shape));
    }
    operations.push_back(Operation(std::move(uses)));
  }

  for (auto _ : state) {
    absl::StatusOr<ExecutionGraph> graph =
        ExecutionGraph::Create<Operation>(operations);
    CHECK_OK(graph.status());
    benchmark::DoNotOptimize(graph);
  }
}

BENCHMARK(BM_CreateExecutionGraph)->Arg(32)->Arg(256)->Arg(1024)->Arg(4096);

}  // namespace
}  // namespace xla
