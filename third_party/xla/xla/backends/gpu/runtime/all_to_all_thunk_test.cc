/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/all_to_all_thunk.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/container/btree_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/gpu_clique.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_cliques.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/collectives/mock_gpu_collectives.h"
#include "xla/backends/gpu/collectives/mock_gpu_communicator.h"
#include "xla/backends/gpu/runtime/all_gather_thunk.h"
#include "xla/backends/gpu/runtime/all_reduce_thunk.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_execution.h"
#include "xla/backends/gpu/runtime/collective_group_thunk.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/collective_reduce_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_state.h"
#include "xla/backends/gpu/runtime/launch_ordering.h"
#include "xla/backends/gpu/runtime/p2p_thunk_common.h"
#include "xla/backends/gpu/runtime/recv_thunk.h"
#include "xla/backends/gpu/runtime/send_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_test_utils.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/runtime/device_id.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/device_assignment.h"
#include "xla/service/platform_util.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::tsl::proto_testing::EqualsProto;

static se::StreamExecutor* GpuExecutor() {
  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  auto* platform = se::PlatformManager::PlatformWithName(name).value();
  return platform->ExecutorForDevice(0).value();
}

// Child command nodes (CreateChildCommand / UpdateChildCommand) require
// CUDA 12.9+ driver and toolkit.
static bool IsAtLeastCuda12900(const se::StreamExecutor* executor) {
  const auto& desc = executor->GetDeviceDescription();
  const auto* cuda_cc = desc.gpu_compute_capability().cuda_compute_capability();
  if (cuda_cc == nullptr) {
    return false;
  }
  return std::min(desc.driver_version(), desc.compile_time_toolkit_version()) >=
         se::SemanticVersion(12, 9, 0);
}

class FakeGpuCommunicator : public GpuCommunicator {
 public:
  absl::Status LaunchAllReduce(se::DeviceAddressBase, se::DeviceAddressBase,
                               PrimitiveType, size_t, ReductionKind,
                               const Executor&, bool) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchBroadcast(se::DeviceAddressBase, se::DeviceAddressBase,
                               PrimitiveType, size_t, RankId, const Executor&,
                               bool) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchReduceScatter(se::DeviceAddressBase, se::DeviceAddressBase,
                                   PrimitiveType, size_t, ReductionKind,
                                   const Executor&, bool) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchAllGather(se::DeviceAddressBase, se::DeviceAddressBase,
                               PrimitiveType, size_t, const Executor&,
                               bool) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchAllToAll(absl::InlinedVector<se::DeviceAddressBase, 4>,
                              absl::InlinedVector<se::DeviceAddressBase, 4>,
                              PrimitiveType, size_t, const Executor&,
                              bool is_rma) override {
    last_is_rma_ = is_rma;
    return absl::OkStatus();
  }

  std::optional<bool> last_is_rma() const { return last_is_rma_; }

  absl::Status LaunchCollectivePermute(se::DeviceAddressBase,
                                       se::DeviceAddressBase, PrimitiveType,
                                       size_t, std::optional<RankId>,
                                       absl::Span<const RankId>,
                                       const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchSend(se::DeviceAddressBase, PrimitiveType, size_t, RankId,
                          const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchRecv(se::DeviceAddressBase, PrimitiveType, size_t, RankId,
                          const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> AllReduce(se::DeviceAddressBase, se::DeviceAddressBase,
                     PrimitiveType, size_t, ReductionKind,
                     const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> Broadcast(se::DeviceAddressBase, se::DeviceAddressBase,
                     PrimitiveType, size_t, RankId, const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> ReduceScatter(se::DeviceAddressBase, se::DeviceAddressBase,
                         PrimitiveType, size_t, ReductionKind,
                         const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> AllGather(se::DeviceAddressBase, se::DeviceAddressBase,
                     PrimitiveType, size_t, const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> CollectivePermute(se::DeviceAddressBase, se::DeviceAddressBase,
                             PrimitiveType, size_t, std::optional<RankId>,
                             absl::Span<const RankId>,
                             const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> AllToAll(absl::InlinedVector<se::DeviceAddressBase, 4>,
                    absl::InlinedVector<se::DeviceAddressBase, 4>,
                    PrimitiveType, size_t, const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> Send(se::DeviceAddressBase, PrimitiveType, size_t, RankId,
                const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> Recv(se::DeviceAddressBase, PrimitiveType, size_t, RankId,
                const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  absl::StatusOr<size_t> NumRanks() const override { return size_t{1}; }
  absl::StatusOr<size_t> CurrentRank() override { return size_t{0}; }
  std::string ToString() const override { return "fake gpu communicator"; }

 private:
  std::optional<bool> last_is_rma_;
};

// Test-only subclass that bypasses NCCL in RunCollective only. The command
// buffer tests still exercise the production CollectiveThunk::Record path.
class MemzeroAllToAllThunk : public AllToAllThunk {
 public:
  MemzeroAllToAllThunk(Thunk::ThunkInfo thunk_info, AllToAllConfig config,
                       std::vector<CollectiveThunk::Buffer> buffers)
      : AllToAllThunk(std::move(thunk_info), config, std::move(buffers),
                      /*p2p_memcpy_enabled=*/false, /*devices_per_host=*/1) {}

 protected:
  absl::Status RunCollective(const ExecuteParams& params, const GpuCliqueKey&,
                             se::Stream& stream, Communicator&) override {
    const BufferAllocation::Slice& dst_slice =
        buffers()[0].destination_buffer.slice;
    se::DeviceAddressBase dst =
        params.buffer_allocations->GetDeviceAddress(dst_slice);
    return stream.MemZero(&dst, dst_slice.size());
  }
};

struct CollectiveTestState {
  DeviceAssignment device_assignment;
  ServiceExecutableRunOptions run_options;
  std::optional<CollectiveParams> collective_params;
  std::shared_ptr<LockableGpuClique> clique;
  CollectiveCliques collective_cliques;
};

TEST(CollectiveThunkTest, ProtoRoundTrip) {
  ThunkProto proto = tsl::proto_testing::ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "partition_id_profile_annotation" }
        all_to_all_thunk {
          collective_config {}
          has_split_dimension: false
          p2p_memcpy_enabled: true
        }
      )pb");

  Thunk::ThunkInfo thunk_info;
  thunk_info.profile_annotation = proto.thunk_info().profile_annotation();

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/4, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AllToAllThunk> thunk,
      AllToAllThunk::FromProto(thunk_info, proto.all_to_all_thunk(),
                               buffer_allocations, /*devices_per_host=*/1));

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());

  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

// Builds a MemzeroAllToAllThunk with one F32[length] src->dst buffer pair.
static MemzeroAllToAllThunk MakeThunk(const BufferAllocation& alloc_src,
                                      const BufferAllocation& alloc_dst,
                                      int64_t length) {
  int64_t byte_length = sizeof(float) * length;
  ShapedSlice src_slice{BufferAllocation::Slice(&alloc_src, 0, byte_length),
                        ShapeUtil::MakeShape(F32, {length})};
  ShapedSlice dst_slice{BufferAllocation::Slice(&alloc_dst, 0, byte_length),
                        ShapeUtil::MakeShape(F32, {length})};
  CollectiveThunk::Buffer buffer{.element_count = length,
                                 .source_buffer = src_slice,
                                 .destination_buffer = dst_slice,
                                 .source_memory_space = 0,
                                 .destination_memory_space = 0};

  AllToAllConfig config;
  config.config.operand_element_type = {F32};
  config.has_split_dimension = false;

  return MemzeroAllToAllThunk(Thunk::ThunkInfo(), config, {buffer});
}

static absl::Status InitCollectiveTestState(se::Stream* stream,
                                            const AllToAllThunk& thunk,
                                            CollectiveTestState* state) {
  state->device_assignment = DeviceAssignment(/*replica_count=*/1,
                                              /*computation_count=*/1);
  state->device_assignment(0, 0) = 0;
  state->run_options.mutable_run_options()->set_stream(stream);
  state->run_options.mutable_run_options()->set_device_assignment(
      &state->device_assignment);

  ABSL_ASSIGN_OR_RETURN(
      CollectiveParams collective_params,
      CollectiveParams::Create(state->run_options,
                               /*async_streams=*/{}, LocalDeviceId(0)));
  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(collective_params, thunk.config().replica_groups,
                      thunk.config().group_mode, thunk.communication_id()));

  absl::btree_map<RankId, std::unique_ptr<Communicator>> communicators;
  communicators.emplace(RankId(0), std::make_unique<FakeGpuCommunicator>());
  state->clique = std::make_shared<LockableGpuClique>(
      clique_key, std::nullopt, std::move(communicators),
      /*peer_access_enabled=*/true, std::make_shared<CancellationToken>());

  AcquiredCliquesMap cliques_map;
  cliques_map.emplace(clique_key, std::make_shared<LockableGpuClique::Lock>(
                                      state->clique->Acquire()));
  state->collective_cliques = CollectiveCliques(std::move(cliques_map));
  state->collective_params.emplace(std::move(collective_params));
  return absl::OkStatus();
}

static absl::Status FillDeviceBuffer(se::Stream& stream,
                                     se::DeviceAddressBase buffer,
                                     int64_t length, float value) {
  std::vector<float> data(length, value);
  ABSL_RETURN_IF_ERROR(stream.Memcpy(&buffer, data.data(), sizeof(float) * length));
  return stream.BlockHostUntilDone();
}

static absl::StatusOr<std::vector<float>> ReadDeviceBuffer(
    se::Stream& stream, se::DeviceAddressBase buffer, int64_t length) {
  std::vector<float> data(length);
  ABSL_RETURN_IF_ERROR(stream.Memcpy(data.data(), buffer, sizeof(float) * length));
  ABSL_RETURN_IF_ERROR(stream.BlockHostUntilDone());
  return data;
}

// Records AllToAllThunk into a primary command buffer (create phase) and
// verifies that a non-null command node is returned.
TEST(AllToAllThunkTest, RecordCommandBufferCreate) {
  se::StreamExecutor* executor = GpuExecutor();
  if (!IsAtLeastCuda12900(executor)) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(float) * length;

  se::DeviceAddress<float> src = executor->AllocateArray<float>(length, 0);
  se::DeviceAddress<float> dst = executor->AllocateArray<float>(length, 0);

  BufferAllocation alloc_src(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation alloc_dst(/*index=*/1, byte_length, /*color=*/0);

  MemzeroAllToAllThunk thunk = MakeThunk(alloc_src, alloc_dst, length);
  CollectiveTestState collective_state;
  ASSERT_OK(InitCollectiveTestState(stream.get(), thunk, &collective_state));

  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations allocations({src, dst}, 0, &allocator);

  ASSERT_OK(FillDeviceBuffer(*stream, dst, length, 1.0f));
  TestThunkParams thunk_params(executor, &allocations, stream.get());
  thunk_params.WithRunOptions(&collective_state.run_options)
      .WithCommandBufferTraceStream(stream.get())
      .WithCollectiveParams(&*collective_state.collective_params)
      .WithCollectiveCliques(&collective_state.collective_cliques);
  Thunk::ExecuteParams execute_params = thunk_params.ExecuteParams();

  CommandStateManager state;
  Command::RecordParams record_params = {state};

  ASSERT_OK_AND_ASSIGN(
      auto command_buffer,
      executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
  ASSERT_OK_AND_ASSIGN(const se::CommandBuffer::Command* cmd,
                       thunk.Record(execute_params, record_params,
                                    Command::RecordCreate{/*dependencies=*/{}},
                                    command_buffer.get()));
  EXPECT_NE(cmd, nullptr);

  ASSERT_OK(command_buffer->Finalize());
  ASSERT_OK(command_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK_AND_ASSIGN(std::vector<float> output,
                       ReadDeviceBuffer(*stream, dst, length));
  EXPECT_THAT(output, ::testing::Each(0.0f));
}

// Records AllToAllThunk twice into the same command buffer: first as a create,
// then as an update with different buffer allocations. Verifies that the same
// command node pointer is returned on update.
TEST(AllToAllThunkTest, RecordCommandBufferUpdate) {
  se::StreamExecutor* executor = GpuExecutor();
  if (!IsAtLeastCuda12900(executor)) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(float) * length;

  se::DeviceAddress<float> src1 = executor->AllocateArray<float>(length, 0);
  se::DeviceAddress<float> dst1 = executor->AllocateArray<float>(length, 0);

  se::DeviceAddress<float> src2 = executor->AllocateArray<float>(length, 0);
  se::DeviceAddress<float> dst2 = executor->AllocateArray<float>(length, 0);

  BufferAllocation alloc_src(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation alloc_dst(/*index=*/1, byte_length, /*color=*/0);

  MemzeroAllToAllThunk thunk = MakeThunk(alloc_src, alloc_dst, length);
  CollectiveTestState collective_state;
  ASSERT_OK(InitCollectiveTestState(stream.get(), thunk, &collective_state));

  se::StreamExecutorAddressAllocator allocator(executor);

  ASSERT_OK(FillDeviceBuffer(*stream, dst1, length, 1.0f));
  BufferAllocations allocations1({src1, dst1}, 0, &allocator);
  TestThunkParams thunk_params(executor, &allocations1, stream.get());
  thunk_params.WithRunOptions(&collective_state.run_options)
      .WithCommandBufferTraceStream(stream.get())
      .WithCollectiveParams(&*collective_state.collective_params)
      .WithCollectiveCliques(&collective_state.collective_cliques);
  Thunk::ExecuteParams params1 = thunk_params.ExecuteParams();

  CommandStateManager state;
  Command::RecordParams record_params = {state};

  ASSERT_OK_AND_ASSIGN(
      auto command_buffer,
      executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
  ASSERT_OK_AND_ASSIGN(const se::CommandBuffer::Command* cmd,
                       thunk.Record(params1, record_params,
                                    Command::RecordCreate{/*dependencies=*/{}},
                                    command_buffer.get()));
  ASSERT_NE(cmd, nullptr);

  ASSERT_OK(command_buffer->Finalize());
  ASSERT_OK(command_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
  ASSERT_OK_AND_ASSIGN(std::vector<float> output1,
                       ReadDeviceBuffer(*stream, dst1, length));
  EXPECT_THAT(output1, ::testing::Each(0.0f));

  ASSERT_OK(FillDeviceBuffer(*stream, dst2, length, 2.0f));
  BufferAllocations allocations2({src2, dst2}, 0, &allocator);
  Thunk::ExecuteParams params2 =
      thunk_params.WithBufferAllocations(&allocations2).ExecuteParams();

  std::vector<BufferAllocation::Index> updated_allocs = {0, 1};
  Command::RecordParams record_params2 = {state, std::move(updated_allocs)};

  ASSERT_OK(command_buffer->Update());
  ASSERT_OK_AND_ASSIGN(
      const se::CommandBuffer::Command* updated_cmd,
      thunk.Record(params2, record_params2, Command::RecordUpdate{cmd},
                   command_buffer.get()));
  EXPECT_EQ(updated_cmd, cmd);

  ASSERT_OK(command_buffer->Finalize());
  ASSERT_OK(command_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
  ASSERT_OK_AND_ASSIGN(std::vector<float> output2,
                       ReadDeviceBuffer(*stream, dst2, length));
  EXPECT_THAT(output2, ::testing::Each(0.0f));
}

TEST(AllToAllThunkTest, RunAllToAllSetsIsRmaFromBufferMemorySpace) {
  se::StreamExecutor* executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  constexpr int64_t kElementCount = 4;
  se::DeviceAddressHandle src_buffer(
      executor, executor->AllocateArray<float>(kElementCount));
  se::DeviceAddressHandle dst_buffer(
      executor, executor->AllocateArray<float>(kElementCount));
  ASSERT_FALSE(src_buffer.address().is_null());
  ASSERT_FALSE(dst_buffer.address().is_null());

  auto make_pair = [&](int64_t src_space, int64_t dst_space) {
    return DeviceBufferPair{
        /*element_type=*/F32,
        /*element_count=*/kElementCount,
        /*source_buffer=*/src_buffer.address(),
        /*destination_buffer=*/dst_buffer.address(),
        /*source_memory_space=*/src_space,
        /*destination_memory_space=*/dst_space,
    };
  };

  FakeGpuCommunicator comm;

  // Default memory space buffers must pass `is_rma = false`.
  std::vector<DeviceBufferPair> default_space_buffers = {
      make_pair(Layout::kDefaultMemorySpace, Layout::kDefaultMemorySpace)};
  EXPECT_OK(RunAllToAll(/*has_split_dimension=*/true, default_space_buffers,
                        *stream, comm));
  EXPECT_EQ(comm.last_is_rma(), false);

  // Mixed memory spaces must pass `is_rma = false`.
  std::vector<DeviceBufferPair> mixed_buffers = {
      make_pair(Layout::kCollectiveMemorySpace, Layout::kCollectiveMemorySpace),
      make_pair(Layout::kCollectiveMemorySpace, Layout::kDefaultMemorySpace),
  };
  EXPECT_OK(
      RunAllToAll(/*has_split_dimension=*/false, mixed_buffers, *stream, comm));
  EXPECT_EQ(comm.last_is_rma(), false);

  // Only when all buffers have both source and destination in S(7) should
  // `is_rma` be `true`.
  std::vector<DeviceBufferPair> collective_space_buffers = {make_pair(
      Layout::kCollectiveMemorySpace, Layout::kCollectiveMemorySpace)};
  EXPECT_OK(RunAllToAll(/*has_split_dimension=*/true, collective_space_buffers,
                        *stream, comm));
  EXPECT_EQ(comm.last_is_rma(), true);
  EXPECT_OK(RunAllToAll(/*has_split_dimension=*/false, collective_space_buffers,
                        *stream, comm));
  EXPECT_EQ(comm.last_is_rma(), true);
}

// With launch ordering the largest collective that is not a send or a receive
// launches alone after the group of the others, and it alone has the event.
TEST(CollectiveGroupThunkTest, LaunchOrderingLaunchesLargestCollectiveAlone) {
  using ::testing::_;
  using ::testing::ElementsAre;
  using ::testing::NiceMock;
  se::StreamExecutor* executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  DeviceAssignment device_assignment(/*replica_count=*/1,
                                     /*computation_count=*/1);
  device_assignment(0, 0) = 0;
  ServiceExecutableRunOptions run_options;
  run_options.mutable_run_options()->set_stream(stream.get());
  run_options.mutable_run_options()->set_device_assignment(&device_assignment);
  ASSERT_OK_AND_ASSIGN(
      CollectiveParams collective_params,
      CollectiveParams::Create(run_options,
                               /*async_streams=*/{}, LocalDeviceId(0)));

  // The calls of one group come between the entries group and end.
  std::vector<std::string> launches;
  int depth = 0;
  auto in_group = [&](absl::FunctionRef<absl::Status()> calls) {
    if (depth++ == 0) {
      launches.push_back("group");
    }
    absl::Status status = calls();
    if (--depth == 0) {
      launches.push_back("end");
    }
    return status;
  };
  auto record = [&](const char* call) {
    return [&launches, call]() -> Future<> {
      launches.push_back(call);
      return absl::OkStatus();
    };
  };
  NiceMock<MockGpuCollectives> collectives;
  ON_CALL(collectives, GroupLaunch(_, _))
      .WillByDefault([&](absl::Span<const GpuCommunicator* const>,
                         absl::FunctionRef<absl::Status()> calls) {
        return in_group(calls);
      });
  collective_params.collectives = &collectives;

  ReplicaGroup replica_group;
  replica_group.add_replica_ids(0);
  P2PConfig config;
  config.config.operand_element_type = {F32};
  config.config.replica_groups = {replica_group};
  config.config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
  config.id_to_source_target[0] = {.source = 0, .target = 0};

  // Sends and receives use the communicator with id 1, the others id 0.
  std::vector<std::shared_ptr<LockableGpuClique>> cliques;
  AcquiredCliquesMap cliques_map;
  for (int id : {0, 1}) {
    auto communicator = std::make_unique<NiceMock<MockGpuCommunicator>>();
    ON_CALL(*communicator, NumRanks()).WillByDefault(::testing::Return(2));
    ON_CALL(*communicator, SupportsLaunchCompletion())
        .WillByDefault(::testing::Return(true));
    ON_CALL(*communicator, GroupExecute(_))
        .WillByDefault(
            [&](absl::AnyInvocable<absl::Status() &&> calls) -> Future<> {
              return in_group([&] { return std::move(calls)(); });
            });
    ON_CALL(*communicator, Send(_, _, _, _, _)).WillByDefault(record("send"));
    ON_CALL(*communicator, Recv(_, _, _, _, _)).WillByDefault(record("recv"));
    ON_CALL(*communicator, LaunchAllGather(_, _, _, _, _, _))
        .WillByDefault([&](se::DeviceAddressBase, se::DeviceAddressBase,
                           PrimitiveType, size_t count,
                           const Communicator::Executor& on, bool) {
          bool event = absl::down_cast<const GpuCollectives::Executor&>(on)
                           .launch_event() != nullptr;
          launches.push_back(
              absl::StrCat("all-gather ", count, event ? " with event" : ""));
          return absl::OkStatus();
        });
    ASSERT_OK_AND_ASSIGN(
        GpuCliqueKey clique_key,
        GetGpuCliqueKey(collective_params, config.config.replica_groups,
                        config.config.group_mode, CommunicationId(id)));
    absl::btree_map<RankId, std::unique_ptr<Communicator>> communicators;
    communicators.emplace(RankId(0), std::move(communicator));
    cliques.push_back(std::make_shared<LockableGpuClique>(
        clique_key, std::nullopt, std::move(communicators),
        /*peer_access_enabled=*/true, std::make_shared<CancellationToken>()));
    cliques_map.emplace(clique_key, std::make_shared<LockableGpuClique::Lock>(
                                        cliques.back()->Acquire()));
  }
  CollectiveCliques collective_cliques(std::move(cliques_map));

  // The send and the receive hold the largest buffers of the group.
  BufferAllocation allocation(/*index=*/0, 16 * sizeof(float), /*color=*/0);
  auto buffer = [&](int64_t elements) {
    ShapedSlice slice{
        BufferAllocation::Slice(&allocation, 0, elements * sizeof(float)),
        ShapeUtil::MakeShape(F32, {elements})};
    return CollectiveThunk::Buffer{.element_count = elements,
                                   .source_buffer = slice,
                                   .destination_buffer = slice,
                                   .source_memory_space = 0,
                                   .destination_memory_space = 0};
  };
  ThunkSequence thunks;
  CollectiveConfig two_operands = config.config;
  two_operands.operand_element_type = {F32, F32};
  thunks.Emplace<AllGatherThunk>(
      Thunk::ThunkInfo(), two_operands,
      std::vector<CollectiveThunk::Buffer>{buffer(4), buffer(8)});
  thunks.Emplace<SendThunk>(Thunk::ThunkInfo(), config, buffer(16), "send");
  thunks.Emplace<RecvThunk>(Thunk::ThunkInfo(), config, buffer(16), "recv");
  thunks.Emplace<AllGatherThunk>(
      Thunk::ThunkInfo(), config.config,
      std::vector<CollectiveThunk::Buffer>{buffer(2)});
  CollectiveGroupThunk group(Thunk::ThunkInfo(), Thunk::kGroup,
                             std::move(thunks));

  se::DeviceAddress<float> memory = executor->AllocateArray<float>(16, 0);
  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations allocations({memory}, 0, &allocator);
  Thunk::ExecuteParams params = Thunk::ExecuteParams::Create(
      run_options, allocations, stream.get(),
      /*command_buffer_trace_stream=*/stream.get(), &collective_params,
      &collective_cliques, /*collective_memory=*/nullptr);
  LaunchOrdering ordering(
      executor->GetOrConstructResource<LaunchEventPool>(executor));
  params.launch_ordering = &ordering;

  ASSERT_OK(group.ExecuteOnStream(params));
  EXPECT_THAT(launches, ElementsAre("group", "send", "recv", "all-gather 2",
                                    "end", "group", "all-gather 4", "end",
                                    "group", "all-gather 8 with event", "end"));
}

// Non-event-recording collectives must not be picked as `alone` over an
// eligible smaller collective.
TEST(CollectiveGroupThunkTest,
     LaunchOrderingSkipsNonEventRecordingCollectives) {
  using ::testing::_;
  using ::testing::ElementsAre;
  using ::testing::NiceMock;
  se::StreamExecutor* executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  DeviceAssignment device_assignment(/*replica_count=*/1,
                                     /*computation_count=*/1);
  device_assignment(0, 0) = 0;
  ServiceExecutableRunOptions run_options;
  run_options.mutable_run_options()->set_stream(stream.get());
  run_options.mutable_run_options()->set_device_assignment(&device_assignment);
  ASSERT_OK_AND_ASSIGN(
      CollectiveParams collective_params,
      CollectiveParams::Create(run_options,
                               /*async_streams=*/{}, LocalDeviceId(0)));

  std::vector<std::string> launches;
  int depth = 0;
  auto in_group = [&](absl::FunctionRef<absl::Status()> calls) {
    if (depth++ == 0) {
      launches.push_back("group");
    }
    absl::Status status = calls();
    if (--depth == 0) {
      launches.push_back("end");
    }
    return status;
  };
  NiceMock<MockGpuCollectives> collectives;
  collective_params.collectives = &collectives;

  ReplicaGroup replica_group;
  replica_group.add_replica_ids(0);
  CollectiveConfig config;
  config.operand_element_type = {F32};
  config.replica_groups = {replica_group};
  config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;

  auto communicator = std::make_unique<NiceMock<MockGpuCommunicator>>();
  ON_CALL(*communicator, NumRanks()).WillByDefault(::testing::Return(2));
  ON_CALL(*communicator, SupportsLaunchCompletion())
      .WillByDefault(::testing::Return(true));
  ON_CALL(*communicator, GroupExecute(_))
      .WillByDefault(
          [&](absl::AnyInvocable<absl::Status() &&> calls) -> Future<> {
            return in_group([&] { return std::move(calls)(); });
          });
  // MockGpuCommunicator inherits AllToAllSupportsLaunchCompletion() -> false.
  ON_CALL(*communicator, LaunchAllToAll(_, _, _, _, _, _))
      .WillByDefault([&](absl::InlinedVector<se::DeviceAddressBase, 4>,
                         absl::InlinedVector<se::DeviceAddressBase, 4>,
                         PrimitiveType, size_t count,
                         const Communicator::Executor& on, bool) {
        bool event = absl::down_cast<const GpuCollectives::Executor&>(on)
                         .launch_event() != nullptr;
        launches.push_back(
            absl::StrCat("all-to-all ", count, event ? " with event" : ""));
        return absl::OkStatus();
      });
  ON_CALL(*communicator, LaunchAllGather(_, _, _, _, _, _))
      .WillByDefault([&](se::DeviceAddressBase, se::DeviceAddressBase,
                         PrimitiveType, size_t count,
                         const Communicator::Executor& on, bool) {
        bool event = absl::down_cast<const GpuCollectives::Executor&>(on)
                         .launch_event() != nullptr;
        launches.push_back(
            absl::StrCat("all-gather ", count, event ? " with event" : ""));
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(GpuCliqueKey clique_key,
                       GetGpuCliqueKey(collective_params, config.replica_groups,
                                       config.group_mode, CommunicationId(0)));
  absl::btree_map<RankId, std::unique_ptr<Communicator>> communicators;
  communicators.emplace(RankId(0), std::move(communicator));
  auto clique = std::make_shared<LockableGpuClique>(
      clique_key, std::nullopt, std::move(communicators),
      /*peer_access_enabled=*/true, std::make_shared<CancellationToken>());
  AcquiredCliquesMap cliques_map;
  cliques_map.emplace(
      clique_key, std::make_shared<LockableGpuClique::Lock>(clique->Acquire()));
  CollectiveCliques collective_cliques(std::move(cliques_map));

  BufferAllocation allocation(/*index=*/0, 16 * sizeof(float), /*color=*/0);
  auto buffer = [&](int64_t elements) {
    ShapedSlice slice{
        BufferAllocation::Slice(&allocation, 0, elements * sizeof(float)),
        ShapeUtil::MakeShape(F32, {elements})};
    return CollectiveThunk::Buffer{.element_count = elements,
                                   .source_buffer = slice,
                                   .destination_buffer = slice,
                                   .source_memory_space = 0,
                                   .destination_memory_space = 0};
  };

  ThunkSequence thunks;
  thunks.Emplace<AllToAllThunk>(
      Thunk::ThunkInfo(), AllToAllConfig{config, /*has_split_dimension=*/false},
      std::vector<CollectiveThunk::Buffer>{buffer(16)},
      /*p2p_memcpy_enabled=*/false, /*devices_per_host=*/1);
  thunks.Emplace<AllGatherThunk>(
      Thunk::ThunkInfo(), config,
      std::vector<CollectiveThunk::Buffer>{buffer(16)},
      DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY);
  thunks.Emplace<AllGatherThunk>(
      Thunk::ThunkInfo(), config,
      std::vector<CollectiveThunk::Buffer>{buffer(4)});
  CollectiveGroupThunk group(Thunk::ThunkInfo(), Thunk::kGroup,
                             std::move(thunks));

  se::DeviceAddress<float> memory = executor->AllocateArray<float>(16, 0);
  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations allocations({memory}, 0, &allocator);
  Thunk::ExecuteParams params = Thunk::ExecuteParams::Create(
      run_options, allocations, stream.get(),
      /*command_buffer_trace_stream=*/stream.get(), &collective_params,
      &collective_cliques, /*collective_memory=*/nullptr);
  LaunchOrdering ordering(
      executor->GetOrConstructResource<LaunchEventPool>(executor));
  params.launch_ordering = &ordering;

  ASSERT_OK(group.ExecuteOnStream(params));
  EXPECT_THAT(launches, ElementsAre("group", "all-to-all 16", "end", "group",
                                    "all-gather 4 with event", "end"));
}

TEST(CollectiveGroupThunkTest, LaunchInGroupsSkipsLaunchEventWhenBuffersEmpty) {
  using ::testing::_;
  using ::testing::NiceMock;
  NiceMock<MockGpuCommunicator> communicator;
  ON_CALL(communicator, GroupExecute(_))
      .WillByDefault(
          [](absl::AnyInvocable<absl::Status() &&> calls) -> Future<> {
            return std::move(calls)();
          });

  bool took_launch_event = false;
  bool launched = false;
  ASSERT_OK(LaunchInGroups(
      communicator, /*buffers=*/{},
      [&]() -> absl::StatusOr<se::Event*> {
        took_launch_event = true;
        return nullptr;
      },
      [&](int64_t, se::Event*) {
        launched = true;
        return absl::OkStatus();
      }));
  EXPECT_FALSE(took_launch_event);
  EXPECT_FALSE(launched);
}

TEST(CollectiveGroupThunkTest, CollectiveReduceTakesLaunchEvent) {
  using ::testing::_;
  using ::testing::NiceMock;
  se::StreamExecutor* executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto event, executor->CreateEvent());

  NiceMock<MockGpuCommunicator> communicator;
  ON_CALL(communicator, NumRanks()).WillByDefault(::testing::Return(2));
  ON_CALL(communicator, SupportsLaunchCompletion())
      .WillByDefault(::testing::Return(true));
  ON_CALL(communicator, GroupExecute(_))
      .WillByDefault(
          [](absl::AnyInvocable<absl::Status() &&> calls) -> Future<> {
            return std::move(calls)();
          });
  se::Event* seen_event = nullptr;
  ON_CALL(communicator, LaunchReduce(_, _, _, _, _, _, _, _))
      .WillByDefault([&](se::DeviceAddressBase, se::DeviceAddressBase,
                         PrimitiveType, size_t, ReductionKind, RankId,
                         const Communicator::Executor& on, bool) {
        seen_event =
            absl::down_cast<const GpuCollectives::Executor&>(on).launch_event();
        return absl::OkStatus();
      });

  se::DeviceAddress<float> mem = executor->AllocateArray<float>(4, 0);
  std::vector<DeviceBufferPair> buffers = {
      DeviceBufferPair{F32, 4, mem, mem, 0, 0}};
  bool took_event = false;
  ASSERT_OK(
      RunCollectiveReduce(ReductionKind::SUM, buffers, *stream, communicator,
                          /*metadata=*/nullptr, /*has_dynamic_root=*/false,
                          [&]() -> absl::StatusOr<se::Event*> {
                            took_event = true;
                            return event.get();
                          }));
  EXPECT_TRUE(took_event);
  EXPECT_EQ(seen_event, event.get());
}

TEST(CollectiveGroupThunkTest, RmaCollectivesSkipLaunchEvent) {
  using ::testing::_;
  using ::testing::NiceMock;
  se::StreamExecutor* executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto event, executor->CreateEvent());

  auto communicator = std::make_unique<NiceMock<MockGpuCommunicator>>();
  ON_CALL(*communicator, NumRanks()).WillByDefault(::testing::Return(2));
  ON_CALL(*communicator, SupportsLaunchCompletion())
      .WillByDefault(::testing::Return(true));
  ON_CALL(*communicator, GroupExecute(_))
      .WillByDefault(
          [](absl::AnyInvocable<absl::Status() &&> calls) -> Future<> {
            return std::move(calls)();
          });

  se::DeviceAddress<float> mem = executor->AllocateArray<float>(4, 0);
  std::vector<DeviceBufferPair> rma_buffers = {
      DeviceBufferPair{F32, 4, mem, mem, Layout::kCollectiveMemorySpace,
                       Layout::kCollectiveMemorySpace}};
  bool took_event = false;
  auto take_event = [&]() -> absl::StatusOr<se::Event*> {
    took_event = true;
    return event.get();
  };
  ASSERT_OK(RunAllGather(rma_buffers, *stream, *communicator, take_event));
  EXPECT_FALSE(took_event);
  ASSERT_OK(RunAllToAll(/*has_split_dimension=*/true, rma_buffers, *stream,
                        *communicator, take_event));
  EXPECT_FALSE(took_event);
  ASSERT_OK(RunAllReduce(ReductionKind::SUM, rma_buffers, *stream,
                         *communicator, take_event));
  EXPECT_FALSE(took_event);
  ASSERT_OK(RunReduceScatter(ReductionKind::SUM, rma_buffers, *stream,
                             *communicator, take_event));
  EXPECT_FALSE(took_event);

  DeviceAssignment device_assignment(/*replica_count=*/1,
                                     /*computation_count=*/1);
  device_assignment(0, 0) = 0;
  ServiceExecutableRunOptions run_options;
  run_options.mutable_run_options()->set_stream(stream.get());
  run_options.mutable_run_options()->set_device_assignment(&device_assignment);
  ASSERT_OK_AND_ASSIGN(
      CollectiveParams collective_params,
      CollectiveParams::Create(run_options,
                               /*async_streams=*/{}, LocalDeviceId(0)));
  ReplicaGroup replica_group;
  replica_group.add_replica_ids(0);
  CollectiveConfig config;
  config.operand_element_type = {F32};
  config.replica_groups = {replica_group};
  config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;

  ASSERT_OK_AND_ASSIGN(GpuCliqueKey clique_key,
                       GetGpuCliqueKey(collective_params, config.replica_groups,
                                       config.group_mode, CommunicationId(0)));
  absl::btree_map<RankId, std::unique_ptr<Communicator>> communicators;
  communicators.emplace(RankId(0), std::move(communicator));
  auto clique = std::make_shared<LockableGpuClique>(
      clique_key, std::nullopt, std::move(communicators),
      /*peer_access_enabled=*/true, std::make_shared<CancellationToken>());
  AcquiredCliquesMap cliques_map;
  cliques_map.emplace(
      clique_key, std::make_shared<LockableGpuClique::Lock>(clique->Acquire()));
  CollectiveCliques collective_cliques(std::move(cliques_map));

  BufferAllocation allocation(/*index=*/0, 4 * sizeof(float), /*color=*/0);
  auto make_buffer = [&](int64_t memory_space) {
    ShapedSlice slice{
        BufferAllocation::Slice(&allocation, 0, 4 * sizeof(float)),
        ShapeUtil::MakeShape(F32, {4})};
    return CollectiveThunk::Buffer{.element_count = 4,
                                   .source_buffer = slice,
                                   .destination_buffer = slice,
                                   .source_memory_space = memory_space,
                                   .destination_memory_space = memory_space};
  };
  AllReduceConfig ar_config{config, ReductionKind::SUM};
  AllReduceThunk ar_rma(Thunk::ThunkInfo(), ar_config,
                        {make_buffer(Layout::kCollectiveMemorySpace)});
  AllReduceThunk ar_normal(Thunk::ThunkInfo(), ar_config, {make_buffer(0)});
  ReduceScatterThunk rs_rma(Thunk::ThunkInfo(), ar_config,
                            {make_buffer(Layout::kCollectiveMemorySpace)});
  ReduceScatterThunk rs_normal(Thunk::ThunkInfo(), ar_config, {make_buffer(0)});

  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations allocations({mem}, 0, &allocator);
  Thunk::ExecuteParams params = Thunk::ExecuteParams::Create(
      run_options, allocations, stream.get(),
      /*command_buffer_trace_stream=*/stream.get(), &collective_params,
      &collective_cliques, /*collective_memory=*/nullptr);
  ASSERT_OK_AND_ASSIGN(bool ar_rma_supports,
                       ar_rma.SupportsLaunchCompletion(params));
  EXPECT_FALSE(ar_rma_supports);
  ASSERT_OK_AND_ASSIGN(bool ar_normal_supports,
                       ar_normal.SupportsLaunchCompletion(params));
  EXPECT_TRUE(ar_normal_supports);
  ASSERT_OK_AND_ASSIGN(bool rs_rma_supports,
                       rs_rma.SupportsLaunchCompletion(params));
  EXPECT_FALSE(rs_rma_supports);
  ASSERT_OK_AND_ASSIGN(bool rs_normal_supports,
                       rs_normal.SupportsLaunchCompletion(params));
  EXPECT_TRUE(rs_normal_supports);
}

TEST(CollectiveGroupThunkTest,
     LaunchInGroupsSkipsLaunchEventForSingleRankZeroElementsAndUnsupported) {
  using ::testing::_;
  using ::testing::NiceMock;
  se::StreamExecutor* executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto event, executor->CreateEvent());
  se::DeviceAddress<float> mem = executor->AllocateArray<float>(4, 0);

  NiceMock<MockGpuCommunicator> communicator;
  ON_CALL(communicator, GroupExecute(_))
      .WillByDefault(
          [](absl::AnyInvocable<absl::Status() &&> calls) -> Future<> {
            return std::move(calls)();
          });

  bool took_event = false;
  auto take_event = [&]() -> absl::StatusOr<se::Event*> {
    took_event = true;
    return event.get();
  };

  // Single-rank communicators never take a launch event.
  ON_CALL(communicator, NumRanks()).WillByDefault(::testing::Return(1));
  ON_CALL(communicator, SupportsLaunchCompletion())
      .WillByDefault(::testing::Return(true));
  std::vector<DeviceBufferPair> non_empty = {
      DeviceBufferPair{F32, 4, mem, mem, 0, 0}};
  ASSERT_OK(LaunchInGroups(communicator, non_empty, take_event,
                           [](int64_t, se::Event* e) {
                             EXPECT_EQ(e, nullptr);
                             return absl::OkStatus();
                           }));
  EXPECT_FALSE(took_event);
  ASSERT_OK(RunAllToAll(/*has_split_dimension=*/true, non_empty, *stream,
                        communicator, take_event));
  EXPECT_FALSE(took_event);

  // Zero-element collectives never take a launch event even on multi-rank
  // communicators.
  ON_CALL(communicator, NumRanks()).WillByDefault(::testing::Return(2));
  std::vector<DeviceBufferPair> zero_buffers = {
      DeviceBufferPair{F32, 0, mem, mem, 0, 0}};
  ASSERT_OK(LaunchInGroups(communicator, zero_buffers, take_event,
                           [](int64_t, se::Event* e) {
                             EXPECT_EQ(e, nullptr);
                             return absl::OkStatus();
                           }));
  EXPECT_FALSE(took_event);
  ASSERT_OK(RunAllToAll(/*has_split_dimension=*/true, zero_buffers, *stream,
                        communicator, take_event));
  EXPECT_FALSE(took_event);

  // When mixed with a zero-element buffer, `alone` must select the non-zero
  // buffer even if the zero-element entry had a non-zero byte span.
  std::vector<DeviceBufferPair> mixed_zero = {
      DeviceBufferPair{F32, 0, mem, mem, 0, 0},
      DeviceBufferPair{F32, 1, mem.GetByteSlice(0, sizeof(float)),
                       mem.GetByteSlice(0, sizeof(float)), 0, 0},
  };
  int64_t event_idx = -1;
  ASSERT_OK(LaunchInGroups(communicator, mixed_zero, take_event,
                           [&](int64_t i, se::Event* e) {
                             if (e != nullptr) {
                               event_idx = i;
                             }
                             return absl::OkStatus();
                           }));
  EXPECT_TRUE(took_event);
  EXPECT_EQ(event_idx, 1);

  // Unsupported communicators (e.g., old driver/NCCL or NCCL_CTA_POLICY=zero)
  // never take a launch event.
  took_event = false;
  ON_CALL(communicator, SupportsLaunchCompletion())
      .WillByDefault(::testing::Return(false));
  ASSERT_OK(LaunchInGroups(communicator, non_empty, take_event,
                           [](int64_t, se::Event* e) {
                             EXPECT_EQ(e, nullptr);
                             return absl::OkStatus();
                           }));
  EXPECT_FALSE(took_event);
}

}  // namespace
}  // namespace xla::gpu
