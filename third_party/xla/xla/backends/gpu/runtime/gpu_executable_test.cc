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

#include "xla/backends/gpu/runtime/gpu_executable.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"
#include "absl/cleanup/cleanup.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "riegeli/bytes/cfile_reader.h"
#include "riegeli/bytes/string_reader.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_cliques.h"
#include "xla/backends/gpu/collectives/loopback_collectives.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/executable/dense_data_intermediate.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_fusion.h"
#include "xla/backends/gpu/runtime/all_reduce_thunk.h"
#include "xla/backends/gpu/runtime/async_thunk.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_clique_requests.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_buffer_cmd_emitter.h"
#include "xla/backends/gpu/runtime/command_buffer_thunk.h"
#include "xla/backends/gpu/runtime/command_executor.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/device_to_device_copy_thunk.h"
#include "xla/backends/gpu/runtime/dynamic_slice_fusion_v2_thunk.h"
#include "xla/backends/gpu/runtime/gpu_executable_buffer_allocator.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/backends/gpu/runtime/gpu_module_globals.h"
#include "xla/backends/gpu/runtime/kernel_thunk.h"
#include "xla/backends/gpu/runtime/rng_get_and_update_state_thunk.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/client/executable_build_options.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/debug_options_flags.h"
#include "xla/executable_run_options.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/literal_util.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/hang_watchdog.h"
#include "xla/runtime/logical_device_id.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/device_assignment.h"
#include "xla/service/executable.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/logical_buffer.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_slice.h"
#include "xla/service/xla_debug_info_manager.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/abi/executable_abi_version.h"
#include "xla/stream_executor/abi/executable_abi_version.pb.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/tma_metadata.h"
#include "xla/stream_executor/mock_stream.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/stream_executor/module_spec.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/tuple_tree.h"
#include "xla/util/split_proto/split_proto_reader.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"

namespace xla::gpu {
namespace {
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Field;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::Optional;
using ::testing::Pair;
using ::testing::Pointee;
using ::testing::Property;
using ::testing::Return;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using ::tsl::proto_testing::Partially;
using ::tsl::testing::TemporaryDirectory;

std::string ToString(absl::Span<const uint8_t> data) {
  return std::string(reinterpret_cast<const char*>(data.data()), data.size());
}

using GpuExecutableTest = HloPjRtGpuTestBase;

void SetDummyBufferAssignment(GpuExecutable::Params& params) {
  params.buffer_assignment_proto = BufferAssignmentProto();
  params.buffer_allocations_debug_summary = "dummy";
  if (!params.gpu_topology.has_value()) {
    params.gpu_topology = GpuTopology(
        /*platform_version=*/"", /*num_partitions=*/1,
        /*num_hosts_per_partition=*/1, /*num_devices_per_host=*/1);
  }
}

Thunk::ThunkInfo ThunkInfoWithId(int thunk_id) {
  Thunk::ThunkInfo thunk_info;
  thunk_info.thunk_id = thunk_id;
  return thunk_info;
}

TEST(GpuModuleGlobalsTest, EmptyBinarySkipsModuleLoading) {
  std::vector<uint8_t> binary;
  std::vector<GpuModuleGlobals::ConstantInfo> constants;
  se::MockStreamExecutor executor;
  se::MockStream stream;
  GpuModuleGlobals module_globals(binary, constants);

  EXPECT_CALL(stream, parent()).WillOnce(Return(&executor));
  EXPECT_CALL(executor, device_ordinal()).WillRepeatedly(Return(0));
  EXPECT_CALL(executor, GetPlatform()).Times(0);
  EXPECT_CALL(executor, LoadModule(::testing::_)).Times(0);

  ASSERT_OK_AND_ASSIGN(const auto* resolved, module_globals.Resolve(&stream));

  EXPECT_TRUE(resolved->empty());
}

TEST(GpuModuleGlobalsTest, ConcurrentResolveAcrossDevices) {
  constexpr int kNumDevices = 8;
  constexpr int kThreadsPerDevice = 4;

  std::vector<uint8_t> binary = {1, 2, 3, 4};
  std::vector<GpuModuleGlobals::ConstantInfo> constants = {
      GpuModuleGlobals::ConstantInfo{
          /*symbol_name=*/"const_0",
          /*content=*/DenseDataIntermediate::Own({10, 20, 30, 40}),
          /*allocation_index=*/0}};

  std::vector<std::unique_ptr<se::MockStreamExecutor>> executors;
  std::vector<std::unique_ptr<se::MockStream>> streams;
  for (int d = 0; d < kNumDevices; ++d) {
    auto executor = std::make_unique<se::MockStreamExecutor>();
    auto stream = std::make_unique<se::MockStream>();
    const void* handle_id =
        reinterpret_cast<const void*>(static_cast<uintptr_t>(0x1000 + d));
    se::ModuleHandle module_handle(handle_id);
    se::DeviceAddressBase symbol_addr(
        reinterpret_cast<void*>(static_cast<uintptr_t>(0x2000 + d * 16)), 4);

    EXPECT_CALL(*stream, parent()).WillRepeatedly(Return(executor.get()));
    EXPECT_CALL(*executor, device_ordinal()).WillRepeatedly(Return(d));
    EXPECT_CALL(*executor, LoadModule(::testing::_))
        .Times(1)
        .WillOnce(Return(module_handle));
    EXPECT_CALL(*executor, GetSymbol("const_0", module_handle))
        .Times(1)
        .WillOnce(Return(symbol_addr));
    EXPECT_CALL(*stream, Memcpy(::testing::A<se::DeviceAddressBase*>(),
                                ::testing::A<const void*>(), 4))
        .Times(1)
        .WillOnce(Return(absl::OkStatus()));
    EXPECT_CALL(*stream, BlockHostUntilDone())
        .Times(1)
        .WillOnce(Return(absl::OkStatus()));
    EXPECT_CALL(*executor, UnloadModule(module_handle))
        .Times(1)
        .WillOnce(Return(true));

    executors.push_back(std::move(executor));
    streams.push_back(std::move(stream));
  }

  GpuModuleGlobals module_globals(binary, constants,
                                  /*devices_per_host=*/kNumDevices);

  tsl::thread::ThreadPool pool(tsl::Env::Default(), "resolve_test",
                               kNumDevices * kThreadsPerDevice);
  absl::BlockingCounter ready(kNumDevices * kThreadsPerDevice);
  absl::Notification go;
  absl::BlockingCounter done(kNumDevices * kThreadsPerDevice);

  std::vector<const GpuModuleGlobals::BufferAllocToDeviceMemoryMap*> results(
      kNumDevices * kThreadsPerDevice, nullptr);

  for (int d = 0; d < kNumDevices; ++d) {
    for (int t = 0; t < kThreadsPerDevice; ++t) {
      int idx = d * kThreadsPerDevice + t;
      pool.Schedule([&, d, idx]() {
        ready.DecrementCount();
        go.WaitForNotification();
        ASSERT_OK_AND_ASSIGN(results[idx],
                             module_globals.Resolve(streams[d].get()));
        done.DecrementCount();
      });
    }
  }

  ready.Wait();
  go.Notify();
  done.Wait();

  for (int d = 0; d < kNumDevices; ++d) {
    const auto* base = results[d * kThreadsPerDevice];
    ASSERT_NE(base, nullptr);
    ASSERT_TRUE(base->contains(0));
    EXPECT_EQ(base->at(0).opaque(),
              reinterpret_cast<void*>(static_cast<uintptr_t>(0x2000 + d * 16)));
    for (int t = 1; t < kThreadsPerDevice; ++t) {
      EXPECT_EQ(results[d * kThreadsPerDevice + t], base);
    }
  }
}

TEST_F(GpuExecutableTest, ExecuteWithWatchdogs) {
  constexpr absl::string_view kHlo = R"(
    HloModule watchdog_test
    ENTRY main {
      input = f32[4] parameter(0)
      ROOT result = f32[4] add(input, input)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_execution_terminate_timeout("10s");
  config.mutable_debug_options().set_xla_gpu_device_execution_terminate_timeout(
      "10s");

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo, config));
  EXPECT_TRUE(Run(std::move(module), /*run_hlo_passes=*/true));
}

TEST(GpuExecutableRuntimeTest,
     LocalityDomainStreamsAreExcludedFromGenericStreamCounts) {
  ThunkSequence thunks;
  auto start = std::make_unique<AsyncStartThunk>(
      ThunkInfoWithId(1), LocalityDomainStreamId(0), ThunkSequence{},
      /*devices_per_host=*/1);
  std::shared_ptr<AsyncExecution> async_execution = start->async_execution();
  thunks.push_back(std::move(start));
  thunks.Emplace<AsyncDoneThunk>(ThunkInfoWithId(2),
                                 std::move(async_execution));

  GpuExecutable::Params params;
  params.module_name = "locality_domain_stream_count_test";
  params.executable = std::make_unique<ThunkExecutor>(std::move(thunks));
  SetDummyBufferAssignment(params);

  EXPECT_OK(GpuExecutable::Create(std::move(params)));
}

TEST(GpuExecutableRuntimeTest, OutputInfoTupleTreeRoundTripsThroughProto) {
  se::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()});
  device_description.set_driver_version({12, 3, 0});
  device_description.set_runtime_version({12, 3, 0});

  const Shape leaf = ShapeUtil::MakeShape(F32, {4});
  const Shape result_shape =
      ShapeUtil::MakeTupleShape({leaf, ShapeUtil::MakeTupleShape({leaf})});
  GpuExecutable::Params params;
  params.module_name = "tuple_tree_output_info";
  params.device_description = device_description;
  params.enable_debug_info_manager = false;
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  *params.program_shape.mutable_result() = result_shape;
  params.allocations = {
      BufferAllocation(/*index=*/0, /*size=*/16, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/16, /*color=*/0)};
  params.output_info =
      TupleTree<std::optional<GpuExecutable::OutputInfo>>(result_shape);
  *params.output_info.mutable_element({0}) =
      GpuExecutable::OutputInfo{/*allocation_index=*/0};
  *params.output_info.mutable_element({1, 0}) =
      GpuExecutable::OutputInfo{/*allocation_index=*/1, /*passthrough=*/true};
  SetDummyBufferAssignment(params);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));
  EXPECT_EQ(executable->output_info().element({}), std::nullopt);
  EXPECT_EQ(executable->output_info().element({0}),
            (GpuExecutable::OutputInfo{/*allocation_index=*/0}));
  EXPECT_EQ(executable->output_info().element({1}), std::nullopt);
  EXPECT_EQ(executable->output_info().element({1, 0}),
            (GpuExecutable::OutputInfo{/*allocation_index=*/1,
                                       /*passthrough=*/true}));

  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto, executable->ToProto());
  ASSERT_EQ(proto.output_info_map_size(), 2);
  EXPECT_EQ(ShapeIndex::FromProto(proto.output_info_map(0).shape_index()),
            ShapeIndex({0}));
  EXPECT_EQ(ShapeIndex::FromProto(proto.output_info_map(1).shape_index()),
            ShapeIndex({1, 0}));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> loaded,
      GpuExecutable::FromProto(proto, device_description, "TEST_PLATFORM",
                               GetDebugOptionsFromFlags()));
  EXPECT_EQ(loaded->output_info(), executable->output_info());
}

TEST(GpuExecutableRuntimeTest, FromProtoRejectsOutOfBoundsOutputInfoIndex) {
  se::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()});
  device_description.set_driver_version({12, 3, 0});
  device_description.set_runtime_version({12, 3, 0});

  GpuExecutable::Params params;
  params.module_name = "invalid_output_info_index";
  params.device_description = device_description;
  params.enable_debug_info_manager = false;
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  *params.program_shape.mutable_result() = ShapeUtil::MakeShape(F32, {4});
  params.allocations = {
      BufferAllocation(/*index=*/0, /*size=*/16, /*color=*/0)};
  params.output_info = TupleTree<std::optional<GpuExecutable::OutputInfo>>(
      params.program_shape.result());
  *params.output_info.mutable_element({}) =
      GpuExecutable::OutputInfo{/*allocation_index=*/0};
  SetDummyBufferAssignment(params);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto, executable->ToProto());
  auto* bad_entry = proto.add_output_info_map();
  *bad_entry->mutable_shape_index() = ShapeIndex({0}).ToProto();
  bad_entry->mutable_output_info()->set_allocation_index(0);

  EXPECT_THAT(
      GpuExecutable::FromProto(proto, device_description, "TEST_PLATFORM",
                               GetDebugOptionsFromFlags()),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("out of bounds")));
}

TEST_F(GpuExecutableTest, OutputInfoToAndFromProto) {
  const GpuExecutable::OutputInfo output_info0{/*allocation_index=*/42,
                                               /*passthrough=*/true,
                                               /*alias_config=*/std::nullopt};
  EXPECT_THAT(output_info0.ToProto(), EqualsProto(R"pb(
                allocation_index: 42,
                passthrough: true
              )pb"));
  EXPECT_THAT(GpuExecutable::OutputInfo::FromProto(output_info0.ToProto()),
              absl_testing::IsOkAndHolds(output_info0));

  const GpuExecutable::OutputInfo output_info1{
      /*allocation_index=*/43,
      /*passthrough=*/false,
      /*alias_config=*/
      HloInputOutputAliasConfig::Alias{
          /*parameter_number=*/89, /*parameter_index=*/ShapeIndex{1, 2, 3, 4},
          /*kind=*/HloInputOutputAliasConfig::kMustAlias}};
  EXPECT_THAT(output_info1.ToProto(), EqualsProto(R"pb(
                allocation_index: 43,
                alias_config {
                  parameter_number: 89,
                  parameter_shape_index: [ 1, 2, 3, 4 ],
                  kind: MUST_ALIAS
                }
              )pb"));
  EXPECT_THAT(GpuExecutable::OutputInfo::FromProto(output_info1.ToProto()),
              absl_testing::IsOkAndHolds(output_info1));

  const GpuExecutable::OutputInfo output_info2{
      /*allocation_index=*/44,
      /*passthrough=*/true,
      /*alias_config=*/
      HloInputOutputAliasConfig::Alias{
          /*parameter_number=*/0, /*parameter_index=*/ShapeIndex{},
          /*kind=*/HloInputOutputAliasConfig::kMayAlias}};
  EXPECT_THAT(output_info2.ToProto(), EqualsProto(R"pb(
                allocation_index: 44,
                passthrough: true,
                alias_config { kind: MAY_ALIAS }
              )pb"));
  EXPECT_THAT(GpuExecutable::OutputInfo::FromProto(output_info2.ToProto()),
              absl_testing::IsOkAndHolds(output_info2));
}

TEST_F(GpuExecutableTest, RunThunkPasses) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  DebugOptions debug_options = GetDebugOptionsFromFlags();
  debug_options.set_xla_dump_to(dump_dir.path());
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  int execution_count = 0;
  auto create_executable = [&]() {
    Thunk::ThunkInfo thunk_info;
    BufferAllocation alloc(0, 1024, 0);
    Shape shape = ShapeUtil::MakeShape(S32, {256});
    BufferAllocation::Slice slice(&alloc, 0, 1024);

    ThunkSequence thunk_sequence;
    thunk_sequence.Emplace<KernelThunk>(
        thunk_info,
        /*kernel_name=*/"test_kernel",
        /*kernel_arguments=*/emitters::KernelArguments({}),
        /*launch_dimensions=*/LaunchDimensions(),
        /*shmem_bytes=*/0,
        /*tma_metadata=*/se::gpu::TmaMetadata(),
        /*devices_per_host=*/1);
    thunk_sequence.Emplace<DeviceToDeviceCopyThunk>(
        thunk_info, ShapedSlice{slice, shape}, ShapedSlice{slice, shape}, 1024);

    GpuExecutable::Params params;
    params.executable =
        std::make_unique<ThunkExecutor>(std::move(thunk_sequence));
    params.debug_options = debug_options;
    SetDummyBufferAssignment(params);

    params.module_name = absl::StrCat("test_module", execution_count++);
    se::DeviceDescription device_description;
    device_description.set_gpu_compute_capability(
        se::GpuComputeCapability{se::CudaComputeCapability::Volta()});
    device_description.set_driver_version({12, 3, 0});
    device_description.set_runtime_version({12, 3, 0});
    params.device_description = device_description;
    params.enable_debug_info_manager = false;
    params.debug_module =
        std::make_unique<HloModule>(params.module_name, HloModuleConfig());
    params.debug_module->mutable_config().set_debug_options(debug_options);
    return GpuExecutable::Create(std::move(params));
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       create_executable());
  const ThunkSequence& thunks = executable->thunk_executor().thunks();
  EXPECT_THAT(
      thunks,
      ElementsAre(Pointee(Property(&Thunk::kind, Thunk::kCommandBuffer))));

  std::vector<std::string> dump_files;
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(
      tsl::io::JoinPath(dump_dir.path(),
                        "*thunk_sequence_after_thunk_passes*.txt"),
      &dump_files));

  EXPECT_EQ(dump_files.size(), 1);
}

TEST_F(GpuExecutableTest, CommandBufferAllocationPolicy) {
  std::vector<BufferAllocation> allocations;
  allocations.reserve(5);
  allocations.emplace_back(0, 4, 0);
  allocations.emplace_back(1, 4, 0);
  allocations.back().set_constant(true);
  allocations.emplace_back(2, 4, 0);
  allocations.back().set_entry_computation_parameter(
      /*parameter_number=*/0, /*param_shape_index=*/{},
      /*parameter_aliased_with_output=*/false);
  allocations.emplace_back(3, 4, 0);
  allocations.back().set_maybe_live_out(true);
  allocations.emplace_back(4, 0, 0);

  Shape shape = ShapeUtil::MakeShape(S32, {});
  BufferAllocation::Slice temp_slice(&allocations[0], 0, 4);
  BufferAllocation::Slice constant_slice(&allocations[1], 0, 4);
  BufferAllocation::Slice parameter_slice(&allocations[2], 0, 4);
  BufferAllocation::Slice live_out_slice(&allocations[3], 0, 4);
  BufferAllocation::Slice zero_sized_temp_slice(&allocations[4], 0, 0);

  emitters::KernelArgument constant_arg(shape, constant_slice);
  constant_arg.set_written(false);
  emitters::KernelArgument temp_arg(shape, temp_slice);
  emitters::KernelArgument parameter_arg(shape, parameter_slice);
  parameter_arg.set_written(false);
  emitters::KernelArgument live_out_arg(shape, live_out_slice);
  emitters::KernelArgument zero_sized_temp_arg(shape, zero_sized_temp_slice);

  ThunkSequence command_thunks = ThunkSequence::Of<KernelThunk>(
      ThunkInfoWithId(123),
      /*kernel_name=*/"test_kernel",
      /*kernel_arguments=*/
      emitters::KernelArguments(std::vector<emitters::KernelArgument>{
          constant_arg, temp_arg, parameter_arg, live_out_arg,
          zero_sized_temp_arg}),
      /*launch_dimensions=*/LaunchDimensions(),
      /*shmem_bytes=*/0,
      /*tma_metadata=*/se::gpu::TmaMetadata(),
      /*devices_per_host=*/1);

  ASSERT_OK_AND_ASSIGN(
      CommandExecutor commands,
      ConvertToCommands(command_thunks, ConvertToCommandsOptions{}));
  auto sequential_thunk = std::make_unique<SequentialThunk>(
      Thunk::ThunkInfo(), std::move(command_thunks));
  ThunkSequence thunk_sequence = ThunkSequence::Of<CommandBufferThunk>(
      std::move(commands), Thunk::ThunkInfo(), /*devices_in_process=*/1,
      std::move(sequential_thunk));
  ThunkExecutor thunk_executor(std::move(thunk_sequence));

  std::vector<const BufferAllocation*> allocation_ptrs;
  allocation_ptrs.reserve(allocations.size());
  for (const BufferAllocation& allocation : allocations) {
    allocation_ptrs.push_back(&allocation);
  }

  struct AllocationPolicy {
    size_t command_buffer_allocation_count;
    std::optional<std::vector<BufferAllocation::Index>>
        persistent_alloc_indices;
  };
  auto get_allocation_policy_without_vmm =
      [&](DebugOptions::CommandBufferUpdateMode update_mode)
      -> absl::StatusOr<AllocationPolicy> {
    DebugOptions debug_options;
    debug_options.set_xla_gpu_command_buffer_update_mode(update_mode);
    std::unique_ptr<GpuExecutableBufferAllocator> buffer_allocator =
        GpuExecutableBufferAllocator::Create("test", allocation_ptrs, shape,
                                             &debug_options, &thunk_executor,
                                             /*num_devices=*/1);
    ServiceExecutableRunOptions run_options;
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<GpuExecutableBufferAllocator::ExecutionScope>
            allocation_scope,
        buffer_allocator->CreateExecutionScope(
            &run_options, /*memory_allocator=*/nullptr, /*device_ordinal=*/0));

    std::vector<se::DeviceAddressBase> buffers;
    BufferAllocations buffer_allocations(buffers, /*device_ordinal=*/0,
                                         /*memory_allocator=*/nullptr);
    std::optional<std::vector<BufferAllocation::Index>> persistent_indices;
    ABSL_RETURN_IF_ERROR(allocation_scope->ExecuteWithBufferAllocations(
        buffer_allocations,
        [&](const BufferAllocations&,
            std::optional<absl::Span<const BufferAllocation::Index>> indices) {
          if (indices.has_value()) {
            persistent_indices.emplace(indices->begin(), indices->end());
          }
          return absl::OkStatus();
        }));
    return AllocationPolicy{buffer_allocator->command_buffer_allocation_count(),
                            std::move(persistent_indices)};
  };

  ASSERT_OK_AND_ASSIGN(
      auto always_update_policy,
      get_allocation_policy_without_vmm(DebugOptions::ALWAYS_UPDATE));
  EXPECT_EQ(always_update_policy.command_buffer_allocation_count, 1);
  EXPECT_THAT(always_update_policy.persistent_alloc_indices,
              Optional(ElementsAre(1)));

  ASSERT_OK_AND_ASSIGN(auto skip_temp_policy, get_allocation_policy_without_vmm(
                                                  DebugOptions::SKIP_TEMP));
  EXPECT_EQ(skip_temp_policy.command_buffer_allocation_count, 2);
  EXPECT_THAT(skip_temp_policy.persistent_alloc_indices,
              Optional(ElementsAre(1)));

  // Without a VMM allocator, SKIP_PROFILED falls back to the base scope and
  // passes only the constant (1) as persistent.
  ASSERT_OK_AND_ASSIGN(
      auto skip_profiled_policy,
      get_allocation_policy_without_vmm(DebugOptions::SKIP_PROFILED));
  EXPECT_EQ(skip_profiled_policy.command_buffer_allocation_count, 2);
  EXPECT_THAT(skip_profiled_policy.persistent_alloc_indices,
              Optional(ElementsAre(1)));
}

TEST_F(GpuExecutableTest, CommandBufferAllocationPolicyIncludesPersistent) {
  std::vector<BufferAllocation> allocations;
  allocations.reserve(2);
  allocations.emplace_back(0, 16, 0);
  allocations.back().set_persistent(true);
  allocations.emplace_back(1, 4, 0);
  allocations.back().set_maybe_live_out(true);

  Shape shape = ShapeUtil::MakeShape(U64, {2});
  BufferAllocation::Slice persistent_slice(&allocations[0], 0, 16);
  BufferAllocation::Slice live_out_slice(&allocations[1], 0, 4);

  emitters::KernelArgument persistent_arg(shape, persistent_slice);
  persistent_arg.set_written(true);
  persistent_arg.set_invariant(false);
  emitters::KernelArgument live_out_arg(ShapeUtil::MakeShape(S32, {}),
                                        live_out_slice);

  ThunkSequence command_thunks = ThunkSequence::Of<KernelThunk>(
      ThunkInfoWithId(124),
      /*kernel_name=*/"test_persistent_kernel",
      /*kernel_arguments=*/
      emitters::KernelArguments(
          std::vector<emitters::KernelArgument>{persistent_arg, live_out_arg}),
      /*launch_dimensions=*/LaunchDimensions(),
      /*shmem_bytes=*/0,
      /*tma_metadata=*/se::gpu::TmaMetadata(),
      /*devices_per_host=*/1);

  ASSERT_OK_AND_ASSIGN(
      CommandExecutor commands,
      ConvertToCommands(command_thunks, ConvertToCommandsOptions{}));
  auto sequential_thunk = std::make_unique<SequentialThunk>(
      Thunk::ThunkInfo(), std::move(command_thunks));
  ThunkSequence thunk_sequence = ThunkSequence::Of<CommandBufferThunk>(
      std::move(commands), Thunk::ThunkInfo(), /*devices_in_process=*/1,
      std::move(sequential_thunk));
  ThunkExecutor thunk_executor(std::move(thunk_sequence));

  std::vector<const BufferAllocation*> allocation_ptrs = {&allocations[0],
                                                          &allocations[1]};
  for (DebugOptions::CommandBufferUpdateMode mode :
       {DebugOptions::ALWAYS_UPDATE, DebugOptions::SKIP_TEMP,
        DebugOptions::SKIP_PROFILED}) {
    DebugOptions debug_options;
    debug_options.set_xla_gpu_command_buffer_update_mode(mode);
    std::unique_ptr<GpuExecutableBufferAllocator> buffer_allocator =
        GpuExecutableBufferAllocator::Create("test", allocation_ptrs, shape,
                                             &debug_options, &thunk_executor,
                                             /*num_devices=*/1);
    EXPECT_EQ(buffer_allocator->command_buffer_allocation_count(), 1);
    ServiceExecutableRunOptions run_options;
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<GpuExecutableBufferAllocator::ExecutionScope>
            allocation_scope,
        buffer_allocator->CreateExecutionScope(
            &run_options, /*memory_allocator=*/nullptr, /*device_ordinal=*/0));

    std::vector<se::DeviceAddressBase> buffers;
    BufferAllocations buffer_allocations(buffers, /*device_ordinal=*/0,
                                         /*memory_allocator=*/nullptr);
    std::optional<std::vector<BufferAllocation::Index>> persistent_indices;
    ASSERT_OK(allocation_scope->ExecuteWithBufferAllocations(
        buffer_allocations,
        [&](const BufferAllocations&,
            std::optional<absl::Span<const BufferAllocation::Index>> indices) {
          if (indices.has_value()) {
            persistent_indices.emplace(indices->begin(), indices->end());
          }
          return absl::OkStatus();
        }));
    EXPECT_THAT(persistent_indices, Optional(ElementsAre(0)));
  }
}

TEST_F(GpuExecutableTest, ComputeComputationLayout) {
  GpuExecutable::Params params;
  params.module_name = "test_module";
  params.program_shape.AddParameter(ShapeUtil::MakeShape(F32, {1, 2, 3}), "p0");
  params.program_shape.AddParameter(ShapeUtil::MakeShape(U8, {1}), "p1");
  *params.program_shape.mutable_result() = ShapeUtil::MakeShape(F64, {2});
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  SetDummyBufferAssignment(params);
  params.allocations = std::vector<BufferAllocation>{BufferAllocation(0, 8, 0)};
  params.output_info = TupleTree<std::optional<GpuExecutable::OutputInfo>>(
      params.program_shape.result());
  *params.output_info.mutable_element({}) =
      GpuExecutable::OutputInfo{/*allocation_index=*/0};

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));
  EXPECT_THAT(executable->compute_computation_layout().parameter_layouts(),
              ElementsAre(ShapeLayout(ShapeUtil::MakeShape(F32, {1, 2, 3})),
                          ShapeLayout(ShapeUtil::MakeShape(U8, {1}))));
  EXPECT_EQ(executable->compute_computation_layout().result_layout(),
            ShapeLayout(ShapeUtil::MakeShape(F64, {2})));
  EXPECT_EQ(&executable->program_shape(), &executable->program_shape());
  EXPECT_EQ(executable->program_shape().result(),
            ShapeUtil::MakeShape(F64, {2}));
}

TEST_F(GpuExecutableTest, ExecutableName) {
  GpuExecutable::Params params;
  params.module_name = "test_module";
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  SetDummyBufferAssignment(params);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));
  EXPECT_THAT(executable->name(), "test_module");
}

TEST_F(GpuExecutableTest, GetMlirAllocations) {
  GpuExecutable::Params params;
  params.module_name = "test_module";
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});

  std::vector<BufferAllocation> allocations;
  allocations.emplace_back(0, 1024, 0);
  allocations.emplace_back(1, 2048, 0);

  const BufferAllocation* expected_ptr0 = &allocations[0];
  const BufferAllocation* expected_ptr1 = &allocations[1];

  params.allocations = std::move(allocations);
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));

  // The pointers must match exactly because the allocations may have Slice
  // objects which hold pointers to the parent allocations.
  EXPECT_THAT(executable->GetAllocations(),
              ElementsAre(expected_ptr0, expected_ptr1));
}

// A struct that owns a BufferAssignment and the HLO module it came from.
// Keeping the HLO module alive is necessary to keep the BufferAssignment
// valid.
struct ScopedBufferAssignment {
  std::unique_ptr<BufferAssignment> buffer_assignment;
  std::unique_ptr<HloModule> hlo_module;
};

absl::StatusOr<ScopedBufferAssignment> MakeNonEmptyBufferAssignment() {
  ScopedBufferAssignment holder;

  const char* hlo_text = R"(
    HloModule m
    ENTRY main {
      a = f32[128] parameter(0)
      b = f32[128] parameter(1)
      ROOT c = f32[128] add(a, b)
    })";
  ABSL_ASSIGN_OR_RETURN(holder.hlo_module, ParseAndReturnUnverifiedModule(hlo_text));

  AliasInfo alias_info;
  ABSL_ASSIGN_OR_RETURN(
      holder.buffer_assignment,
      BufferAssigner::Run(
          holder.hlo_module.get(),
          std::make_unique<DependencyHloOrdering>(holder.hlo_module.get()),
          [](const BufferValue& buffer) {
            return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
          },
          &alias_info, [](LogicalBuffer::Color) { return /*alignment=*/1; },
          BufferAssigner::Options{}));
  EXPECT_FALSE(holder.buffer_assignment->Allocations().empty());
  return holder;
}

TEST_F(GpuExecutableTest, GetBufferAssignmentAllocations) {
  ASSERT_OK_AND_ASSIGN(ScopedBufferAssignment holder,
                       MakeNonEmptyBufferAssignment());
  std::unique_ptr<BufferAssignment>& buffer_assignment =
      holder.buffer_assignment;

  GpuExecutable::Params params;
  params.module_name = "test_module";
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});

  params.buffer_allocations_debug_summary = buffer_assignment->ToVerboseString(
      params.alias_info.get(),
      params.debug_options.xla_debug_buffer_assignment_show_max());
  params.buffer_assignment_proto = buffer_assignment->ToProto();
  params.allocations = std::move(*buffer_assignment).TakeAllocations();

  std::vector<const BufferAllocation*> expected_allocs;
  expected_allocs.reserve(params.allocations.size());
  for (const auto& alloc : params.allocations) {
    expected_allocs.push_back(&alloc);
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));

  // The pointers must match exactly because the allocations may have Slice
  // objects which hold pointers to the parent allocations.
  EXPECT_THAT(executable->GetAllocations(), ElementsAreArray(expected_allocs));
}

TEST_F(GpuExecutableTest, ThunkChecksumPassAddsAllocation) {
  BufferAllocation alloc(0, 1024, 0);
  BufferAllocation::Slice slice(&alloc, 0, 1024);

  // Set up a thunk graph with a kernel that has some buffers that should be
  // checked, otherwise the pass is a no-op and doesn't need to allocate.
  auto make_test_thunk_sequence = [&]() {
    Thunk::ThunkInfo thunk_info;
    ThunkSequence thunk_sequence = ThunkSequence::Of<KernelThunk>(
        thunk_info,
        /*kernel_name=*/"test_kernel",
        /*kernel_arguments=*/
        emitters::KernelArguments({
            emitters::KernelArgument(
                ShapeUtil::MakeShape(F32, /*dimensions=*/{16}), slice),
        }),
        /*launch_dimensions=*/LaunchDimensions(),
        /*shmem_bytes=*/0,
        /*tma_metadata=*/se::gpu::TmaMetadata(),
        /*devices_per_host=*/1);
    return thunk_sequence;
  };
  auto make_test_hlo_module = []() {
    HloComputation::Builder builder("test_computation");
    HloInstruction* root = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0(1)));
    auto hlo_module =
        std::make_unique<HloModule>("test_module", HloModuleConfig());
    hlo_module->AddEntryComputation(builder.Build(/*root_instruction=*/root));
    return hlo_module;
  };

  GpuExecutable::Params params_without_pass;
  params_without_pass.debug_module = make_test_hlo_module();
  params_without_pass.executable =
      std::make_unique<ThunkExecutor>(make_test_thunk_sequence());
  SetDummyBufferAssignment(params_without_pass);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable_without_pass,
                       GpuExecutable::Create(std::move(params_without_pass)));
  size_t allocations_without_pass =
      executable_without_pass->GetAllocations().size();

  GpuExecutable::Params params_with_pass;
  params_with_pass.debug_module = make_test_hlo_module();
  params_with_pass.executable =
      std::make_unique<ThunkExecutor>(make_test_thunk_sequence());
  params_with_pass.debug_options
      .set_xla_gpu_experimental_enable_checksum_tracing_on_thunks(true);
  SetDummyBufferAssignment(params_with_pass);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable_with_pass,
                       GpuExecutable::Create(std::move(params_with_pass)));
  EXPECT_EQ(executable_with_pass->GetAllocations().size(),
            allocations_without_pass + 1);
}

TEST(GpuExecutableTupleOutputTest, DebugPassesAcceptTupleModuleOutputs) {
  // GetOutputInfo records the tuple index and each array leaf. The debug
  // passes reject tuple slices, so GetModuleOutputSlices must pass only the
  // leaves through.
  Shape leaf = ShapeUtil::MakeShape(F32, {4});
  GpuExecutable::Params params;
  params.module_name = "tuple_result";
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  HloComputation::Builder builder("tuple_result");
  HloInstruction* left = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({1, 2, 3, 4})));
  HloInstruction* right = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({5, 6, 7, 8})));
  HloInstruction* root =
      builder.AddInstruction(HloInstruction::CreateTuple({left, right}));
  params.debug_module =
      std::make_unique<HloModule>("tuple_result", HloModuleConfig());
  params.debug_module->AddEntryComputation(builder.Build(root));
  *params.program_shape.mutable_result() =
      ShapeUtil::MakeTupleShape({leaf, leaf});
  params.allocations = {
      BufferAllocation(/*index=*/0, /*size=*/16, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/16, /*color=*/0)};
  params.output_info = TupleTree<std::optional<GpuExecutable::OutputInfo>>(
      params.program_shape.result());
  *params.output_info.mutable_element({}) =
      GpuExecutable::OutputInfo{/*allocation_index=*/0};
  *params.output_info.mutable_element({0}) =
      GpuExecutable::OutputInfo{/*allocation_index=*/0};
  *params.output_info.mutable_element({1}) =
      GpuExecutable::OutputInfo{/*allocation_index=*/1};
  params.debug_options.set_xla_gpu_detect_nan(
      DebugOptions::DETECTION_MODE_WARNING);
  params.debug_options.set_xla_gpu_detect_inf(
      DebugOptions::DETECTION_MODE_WARNING);
  params.debug_options.set_xla_gpu_log_minmax(true);
  params.debug_options
      .set_xla_gpu_experimental_enable_checksum_tracing_on_thunks(true);
  params.debug_options.set_xla_gpu_experimental_enable_buffer_saver_on_thunks(
      true);
  params.debug_options
      .set_xla_gpu_experimental_thunk_buffer_debug_module_outputs(true);
  params.debug_options.set_xla_dump_to("/tmp");
  SetDummyBufferAssignment(params);

  EXPECT_THAT(GpuExecutable::Create(std::move(params)), absl_testing::IsOk());
}

TEST_F(GpuExecutableTest, DumpsMetadataListProto) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  DebugOptions debug_options = GetDebugOptionsFromFlags();
  debug_options.set_xla_dump_to(dump_dir.path());

  int execution_count = 0;
  auto create_executable = [&]() {
    BufferAllocation alloc(0, 1024, 0);
    BufferAllocation::Slice slice(&alloc, 0, 1024);
    Shape shape = ShapeUtil::MakeShape(S32, {256});

    ThunkSequence thunk_sequence;
    thunk_sequence.Emplace<KernelThunk>(
        ThunkInfoWithId(123),
        /*kernel_name=*/"test_kernel",
        /*kernel_arguments=*/emitters::KernelArguments({}),
        /*launch_dimensions=*/LaunchDimensions(),
        /*shmem_bytes=*/0,
        /*tma_metadata=*/se::gpu::TmaMetadata(),
        /*devices_per_host=*/1);
    thunk_sequence.Emplace<DeviceToDeviceCopyThunk>(
        ThunkInfoWithId(456), ShapedSlice{slice, shape},
        ShapedSlice{slice, shape}, 1024);

    GpuExecutable::Params params;
    params.executable =
        std::make_unique<ThunkExecutor>(std::move(thunk_sequence));
    params.debug_options = debug_options;

    params.module_name = absl::StrCat("test_module", execution_count++);
    se::DeviceDescription device_description;
    device_description.set_gpu_compute_capability(
        se::GpuComputeCapability{se::CudaComputeCapability::Volta()});
    device_description.set_driver_version({12, 3, 0});
    device_description.set_runtime_version({12, 3, 0});
    params.device_description = device_description;
    params.enable_debug_info_manager = false;
    params.debug_module =
        std::make_unique<HloModule>(params.module_name, HloModuleConfig());
    params.debug_module->mutable_config().set_debug_options(debug_options);
    SetDummyBufferAssignment(params);
    return GpuExecutable::Create(std::move(params));
  };

  ASSERT_OK(create_executable());

  std::vector<std::string> dump_files;
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(
      tsl::io::JoinPath(dump_dir.path(), "*thunk_metadata.txt"), &dump_files));
  ASSERT_THAT(dump_files, SizeIs(1));

  ThunkMetadataListProto metadata_list_proto;
  ASSERT_OK(tsl::ReadTextProto(tsl::Env::Default(), dump_files.front(),
                               &metadata_list_proto));

  EXPECT_THAT(metadata_list_proto, EqualsProto(R"pb(
                thunk_metadata {
                  thunk_info { thunk_id: 123 }
                  thunk_kind: "kKernel"
                }
                thunk_metadata {
                  thunk_info { thunk_id: 456 }
                  thunk_kind: "kCopy"
                }
              )pb"));
}

TEST_F(GpuExecutableTest, ProtoConversion) {
  se::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()});
  device_description.set_driver_version({12, 3, 0});
  device_description.set_runtime_version({12, 3, 0});

  ThunkSequence thunk_sequence = ThunkSequence::Of<KernelThunk>(
      ThunkInfoWithId(123),
      /*kernel_name=*/"test_kernel", emitters::KernelArguments({}),
      LaunchDimensions(),
      /*shmem_bytes=*/0, se::gpu::TmaMetadata(),
      /*devices_per_host=*/1);

  GpuExecutable::Params params;
  params.binary = {1, 2, 3};
  params.dnn_compiled_graphs = {{"test_dnn_compiled_graph", "test_json"}};

  params.executable =
      std::make_unique<ThunkExecutor>(std::move(thunk_sequence));
  params.device_description = device_description;

  params.module_name = "test_module";
  params.enable_debug_info_manager = false;
  params.allocations = {BufferAllocation(0, 1024, 0)};
  params.cpu_target_machine_options = xla::cpu::TargetMachineOptions(
      "test_triple", "test_cpu", "+test_features");
  params.gpu_topology =
      GpuTopology("test_platform", /*num_partitions=*/1,
                  /*num_hosts_per_partition=*/2, /*num_devices_per_host=*/4);
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> reference_executable,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto,
                       reference_executable->ToProto());

  DebugOptions debug_options = GetDebugOptionsFromFlags();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> reconstructed_executable,
      GpuExecutable::FromProto(proto, device_description, "TEST_PLATFORM",
                               debug_options));
  EXPECT_THAT(reconstructed_executable->binary(), ElementsAre(1, 2, 3));
  EXPECT_THAT(
      reconstructed_executable->dnn_compiled_graphs(),
      UnorderedElementsAre(Pair("test_dnn_compiled_graph", "test_json")));
  EXPECT_THAT(reconstructed_executable->thunk_executor().thunks(),
              ElementsAre(Pointee(Property(&Thunk::kind, Thunk::kKernel))));
  EXPECT_THAT(reconstructed_executable->GetAllocations(),
              ElementsAre(Pointee(Property(&BufferAllocation::size, 1024))));
  EXPECT_THAT(reconstructed_executable->name(), "test_module");
  ASSERT_TRUE(
      reconstructed_executable->cpu_target_machine_options().has_value());
  EXPECT_EQ(reconstructed_executable->cpu_target_machine_options().value(),
            xla::cpu::TargetMachineOptions("test_triple", "test_cpu",
                                           "+test_features"));
  ASSERT_TRUE(reconstructed_executable->gpu_topology().has_value());
  EXPECT_EQ(reconstructed_executable->gpu_topology()->platform_version(),
            "test_platform");
  EXPECT_EQ(reconstructed_executable->gpu_topology()->number_of_hosts(), 2);
  EXPECT_EQ(reconstructed_executable->gpu_topology()->num_devices_per_host(),
            4);
}

TEST_F(GpuExecutableTest, FromProtoWithoutGpuTopology) {
  se::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()});
  device_description.set_driver_version({12, 3, 0});
  device_description.set_runtime_version({12, 3, 0});

  GpuExecutable::Params params;
  params.executable =
      std::make_unique<ThunkExecutor>(ThunkSequence::Of<KernelThunk>(
          ThunkInfoWithId(123),
          /*kernel_name=*/"test_kernel", emitters::KernelArguments({}),
          LaunchDimensions(),
          /*shmem_bytes=*/0, se::gpu::TmaMetadata(),
          /*devices_per_host=*/1));
  params.device_description = device_description;
  params.module_name = "test_module";
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> reference_executable,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto,
                       reference_executable->ToProto());
  // Executables serialized before the `gpu_topology` field was introduced
  // don't have it set. Loading them must still succeed.
  proto.clear_gpu_topology();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> reconstructed_executable,
      GpuExecutable::FromProto(proto, device_description, "TEST_PLATFORM",
                               GetDebugOptionsFromFlags()));
  EXPECT_FALSE(reconstructed_executable->gpu_topology().has_value());
}

TEST_F(GpuExecutableTest, ToProtoAndFromProtoPreservesPersistentAllocation) {
  se::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()});
  device_description.set_driver_version({12, 3, 0});
  device_description.set_runtime_version({12, 3, 0});

  GpuExecutable::Params params;
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  params.device_description = device_description;
  params.module_name = "test_module";
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  BufferAllocation persistent(/*index=*/0, /*size=*/16, /*color=*/0);
  persistent.set_persistent(true);
  persistent.set_initial_data(
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
  params.allocations = {std::move(persistent)};

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));
  EXPECT_EQ(executable->SizeOfGeneratedCodeInBytes(), 16);

  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto, executable->ToProto());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> loaded,
      GpuExecutable::FromProto(proto, device_description, "TEST_PLATFORM",
                               GetDebugOptionsFromFlags()));
  ASSERT_EQ(loaded->GetAllocations().size(), 1);
  const BufferAllocation* loaded_alloc = loaded->GetAllocations()[0];
  EXPECT_TRUE(loaded_alloc->is_persistent());
  EXPECT_EQ(loaded_alloc->size(), 16);
  EXPECT_THAT(
      loaded_alloc->initial_data(),
      ElementsAre(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16));
  EXPECT_EQ(loaded->SizeOfGeneratedCodeInBytes(), 16);
}

// Returns a module with a single constant and the given config.
std::unique_ptr<HloModule> MakeModuleWithConfig(const HloModuleConfig& config) {
  HloComputation::Builder builder("test_computation");
  HloInstruction* root = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(1)));
  // The name needs sanitizing, so that the tests check that the executable
  // uses the module's (sanitized) name.
  auto hlo_module = std::make_unique<HloModule>("my module-1", config);
  hlo_module->AddEntryComputation(builder.Build(/*root_instruction=*/root));
  return hlo_module;
}

// Returns a module config with non-default runtime metadata.
HloModuleConfig MakeConfigWithRuntimeMetadata() {
  HloModuleConfig config;
  DebugOptions compile_time_options = GetDebugOptionsFromFlags();
  compile_time_options.set_xla_gpu_nccl_collective_max_nchannels(7);
  config.set_debug_options(compile_time_options);
  DeviceAssignment device_assignment(/*replica_count=*/1,
                                     /*computation_count=*/2);
  device_assignment(0, 0) = 1;
  device_assignment(0, 1) = 0;
  config.set_static_device_assignment(device_assignment);
  return config;
}

se::DeviceDescription MakeVoltaDeviceDescription() {
  se::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()});
  device_description.set_driver_version({12, 3, 0});
  device_description.set_runtime_version({12, 3, 0});
  return device_description;
}

GpuExecutable::Params MakeParamsWithModule(const HloModuleConfig& config) {
  GpuExecutable::Params params;
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  params.device_description = MakeVoltaDeviceDescription();
  params.enable_debug_info_manager = false;
  params.debug_module = MakeModuleWithConfig(config);
  params.module_name = params.debug_module->name();
  // Load-time options that differ from the compile-time options.
  params.debug_options = GetDebugOptionsFromFlags();
  params.gpu_topology =
      GpuTopology("test_platform", /*num_partitions=*/1,
                  /*num_hosts_per_partition=*/1, /*num_devices_per_host=*/4);
  SetDummyBufferAssignment(params);
  return params;
}

TEST_F(GpuExecutableTest, RuntimeMetadataFromModuleConfig) {
  HloModuleConfig config = MakeConfigWithRuntimeMetadata();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(MakeParamsWithModule(config)));
  ASSERT_TRUE(executable->has_module());

  EXPECT_THAT(executable->runtime_debug_options(),
              EqualsProto(executable->module_config().debug_options()));
  EXPECT_EQ(executable->runtime_debug_options()
                .xla_gpu_nccl_collective_max_nchannels(),
            7);
  ASSERT_TRUE(executable->static_device_assignment().has_value());
  EXPECT_EQ(executable->static_device_assignment()->ToString(),
            config.static_device_assignment().ToString());
  EXPECT_EQ(executable->name(), executable->module().name());
  EXPECT_EQ(executable->name(), "my_module-1");
}

TEST_F(GpuExecutableTest, RuntimeMetadataWithoutModuleUsesGivenOptions) {
  GpuExecutable::Params params =
      MakeParamsWithModule(MakeConfigWithRuntimeMetadata());
  // This is what `GpuCompiler` does with `embed_hlo_module=false`: it passes
  // the compile-time options but no module.
  params.debug_module = nullptr;
  params.debug_options.set_xla_gpu_nccl_collective_max_nchannels(5);
  DebugOptions compile_time_options = params.debug_options;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_FALSE(executable->has_module());

  EXPECT_THAT(executable->runtime_debug_options(),
              EqualsProto(compile_time_options));
  EXPECT_FALSE(executable->static_device_assignment().has_value());
}

TEST_F(GpuExecutableTest, RuntimeMetadataSurvivesProtoRoundTrip) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  HloModuleConfig config = MakeConfigWithRuntimeMetadata();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> reference_executable,
                       GpuExecutable::Create(MakeParamsWithModule(config)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto,
                       reference_executable->ToProto());

  // Load with the opposite of the compile-time value, so that the check below
  // does not depend on the flag's default.
  const bool compile_time_cache_nccl_window_in_communicator =
      config.debug_options()
          .xla_gpu_experimental_cache_nccl_window_in_communicator();
  DebugOptions load_time_options = GetDebugOptionsFromFlags();
  load_time_options.set_xla_dump_to(dump_dir.path());
  load_time_options.set_xla_gpu_experimental_nccl_window_symmetric(true);
  load_time_options.set_xla_gpu_experimental_cache_nccl_window_in_communicator(
      !compile_time_cache_nccl_window_in_communicator);
  load_time_options.set_xla_gpu_nccl_collective_max_nchannels(3);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> loaded_executable,
      GpuExecutable::FromProto(proto, MakeVoltaDeviceDescription(),
                               "TEST_PLATFORM", load_time_options));
  ASSERT_TRUE(loaded_executable->has_module());

  // The stored metadata matches what the deserialized module says.
  EXPECT_THAT(loaded_executable->runtime_debug_options(),
              EqualsProto(loaded_executable->module_config().debug_options()));
  ASSERT_TRUE(loaded_executable->static_device_assignment().has_value());
  EXPECT_EQ(
      loaded_executable->static_device_assignment()->ToString(),
      loaded_executable->module_config().static_device_assignment().ToString());

  // Compile-time options with the load-time overrides applied.
  const DebugOptions& runtime_options =
      loaded_executable->runtime_debug_options();
  EXPECT_EQ(runtime_options.xla_gpu_nccl_collective_max_nchannels(), 7);
  EXPECT_EQ(runtime_options.xla_dump_to(), dump_dir.path());
  EXPECT_TRUE(runtime_options.xla_gpu_experimental_nccl_window_symmetric());
  // A module-level flag: the compile-time value wins over the load-time one.
  EXPECT_EQ(
      runtime_options.xla_gpu_experimental_cache_nccl_window_in_communicator(),
      compile_time_cache_nccl_window_in_communicator);
  EXPECT_EQ(loaded_executable->static_device_assignment()->ToString(),
            config.static_device_assignment().ToString());

  EXPECT_EQ(loaded_executable->name(), reference_executable->name());
  EXPECT_EQ(loaded_executable->name(), loaded_executable->module().name());
  EXPECT_EQ(loaded_executable->name(), "my_module-1");
}

TEST_F(GpuExecutableTest, RuntimeMetadataFromProtoUsesHloModuleProtoFallbacks) {
  HloModuleConfig config = MakeConfigWithRuntimeMetadata();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> reference_executable,
                       GpuExecutable::Create(MakeParamsWithModule(config)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto,
                       reference_executable->ToProto());

  // Move the device assignment from the config to the module proto and drop
  // the debug options from the config.
  HloModuleProtoWithConfig& module_with_config =
      *proto.mutable_hlo_module_with_config();
  ASSERT_TRUE(module_with_config.config().has_static_device_assignment());
  *module_with_config.mutable_hlo_module()->mutable_device_assignment() =
      module_with_config.config().static_device_assignment();
  module_with_config.mutable_config()->clear_static_device_assignment();
  module_with_config.mutable_config()->clear_debug_options();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> loaded_executable,
      GpuExecutable::FromProto(proto, MakeVoltaDeviceDescription(),
                               "TEST_PLATFORM", GetDebugOptionsFromFlags()));
  ASSERT_TRUE(loaded_executable->has_module());

  EXPECT_THAT(loaded_executable->runtime_debug_options(),
              EqualsProto(loaded_executable->module_config().debug_options()));
  EXPECT_EQ(loaded_executable->runtime_debug_options()
                .xla_gpu_nccl_collective_max_nchannels(),
            DefaultDebugOptionsIgnoringFlags()
                .xla_gpu_nccl_collective_max_nchannels());
  ASSERT_TRUE(loaded_executable->static_device_assignment().has_value());
  EXPECT_EQ(
      loaded_executable->static_device_assignment()->ToString(),
      loaded_executable->module_config().static_device_assignment().ToString());
  EXPECT_EQ(loaded_executable->static_device_assignment()->ToString(),
            config.static_device_assignment().ToString());
}

TEST_F(GpuExecutableTest, RuntimeMetadataFromProtoWithoutModuleConfig) {
  // This is what an executable compiled with `embed_hlo_module=false`
  // serializes to: a proto without `hlo_module_with_config`.
  GpuExecutable::Params params =
      MakeParamsWithModule(MakeConfigWithRuntimeMetadata());
  params.debug_module = nullptr;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> reference_executable,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto,
                       reference_executable->ToProto());
  ASSERT_FALSE(proto.has_hlo_module_with_config());

  DebugOptions load_time_options = GetDebugOptionsFromFlags();
  load_time_options.set_xla_gpu_nccl_collective_max_nchannels(3);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> loaded_executable,
      GpuExecutable::FromProto(proto, MakeVoltaDeviceDescription(),
                               "TEST_PLATFORM", load_time_options));
  ASSERT_FALSE(loaded_executable->has_module());

  // Without a module config the compile-time options are unknown, so the
  // executable runs with the load-time options.
  EXPECT_THAT(loaded_executable->runtime_debug_options(),
              EqualsProto(load_time_options));
  EXPECT_FALSE(loaded_executable->static_device_assignment().has_value());

  // Module-less executables used to run without any debug options, which
  // disabled highest-priority communication streams. Now they get the default.
  ASSERT_TRUE(DefaultDebugOptionsIgnoringFlags()
                  .xla_gpu_enable_highest_priority_async_stream());
  EXPECT_TRUE(loaded_executable->runtime_debug_options()
                  .xla_gpu_enable_highest_priority_async_stream());
}

TEST_F(GpuExecutableTest, ToProtoFailsWithoutGpuTopology) {
  se::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()});

  GpuExecutable::Params params;
  params.module_name = "test_module";
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  params.device_description = device_description;
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  params.gpu_topology = std::nullopt;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));
  EXPECT_THAT(executable->ToProto(),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(GpuExecutableTest, ProtoConversionWithBackendConfigInterning) {
  se::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()});

  GpuExecutable::Params params;
  params.module_name = "test_module";
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  params.device_description = device_description;
  params.enable_debug_info_manager = false;

  // Create a debug module with some instructions sharing backend config using
  // parser.
  const char* hlo_text = R"(
    HloModule test_module
    ENTRY comp {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    })";
  ASSERT_OK_AND_ASSIGN(auto debug_module,
                       ParseAndReturnUnverifiedModule(hlo_text));
  HloInstruction* p0 =
      debug_module->entry_computation()->GetInstructionWithName("p0");
  HloInstruction* p1 =
      debug_module->entry_computation()->GetInstructionWithName("p1");

  p0->set_raw_backend_config_string("tokamax:{\"data\": 1}");
  p1->CopyBackendConfigFrom(p0);  // Force in-memory sharing to test fast path.
  params.debug_module = std::move(debug_module);
  SetDummyBufferAssignment(params);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto, executable->ToProto());

  // Verify that the serialized HLO module has interned backend configs using
  // Partially(EqualsProto).
  EXPECT_THAT(proto, Partially(EqualsProto(R"pb(
                hlo_module_with_config {
                  hlo_module {
                    payloads: "tokamax:{\"data\": 1}"
                    computations {
                      instructions {
                        name: "p0"
                        backend_config_payload { id: 0 }
                        backend_config: ""
                      }
                      instructions {
                        name: "p1"
                        backend_config_payload { id: 0 }
                        backend_config: ""
                      }
                      instructions { name: "add" }
                    }
                  }
                }
              )pb")));
}

TEST_F(GpuExecutableTest, GpuExecutableDump) {
  tsl::Env* env = tsl::Env::Default();

  DebugOptions debug_options = GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_experimental_dump_gpu_executable(true);
  ASSERT_OK_AND_ASSIGN(TemporaryDirectory temp_dir,
                       TemporaryDirectory::CreateForCurrentTestcase());
  debug_options.set_xla_dump_to(temp_dir.path());
  debug_options.set_xla_enable_dumping(true);

  BufferAllocation alloc(0, 1024, 0);
  auto create_executable = [&]() {
    ThunkSequence thunk_sequence;
    BufferAllocation::Slice slice(&alloc, 0, 1024);
    Shape shape = ShapeUtil::MakeShape(S32, {256});

    thunk_sequence.Emplace<KernelThunk>(
        ThunkInfoWithId(123),
        /*kernel_name=*/"test_kernel",
        /*kernel_arguments=*/emitters::KernelArguments({}),
        /*launch_dimensions=*/LaunchDimensions(),
        /*shmem_bytes=*/0,
        /*tma_metadata=*/se::gpu::TmaMetadata(),
        /*devices_per_host=*/1);
    thunk_sequence.Emplace<DeviceToDeviceCopyThunk>(
        ThunkInfoWithId(456), ShapedSlice{slice, shape},
        ShapedSlice{slice, shape}, 1024);

    GpuExecutable::Params params;
    params.executable =
        std::make_unique<ThunkExecutor>(std::move(thunk_sequence));
    params.debug_options = debug_options;

    params.module_name = "test_module";
    params.debug_module =
        std::make_unique<HloModule>(params.module_name, HloModuleConfig());
    params.debug_module->mutable_config().set_debug_options(debug_options);
    SetDummyBufferAssignment(params);
    return GpuExecutable::Create(std::move(params));
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       create_executable());
  ExecutableBuildOptions build_options;
  build_options.set_num_replicas(2);
  build_options.set_num_partitions(1);
  // Thread pool is not serializable, and should be ignored in the dump.
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "test_pool", 1);
  build_options.set_compile_thread_pool(&pool);
  ASSERT_OK(executable->DumpExecutableIfEnabled(build_options, debug_options));

  std::vector<std::string> dump_files;
  ASSERT_OK(env->GetMatchingPaths(
      tsl::io::JoinPath(debug_options.xla_dump_to(), "*gpu_executable.riegeli"),
      &dump_files));
  ASSERT_EQ(dump_files.size(), 1);

  ExecutableAndOptionsProto dump_content;
  auto reader = std::make_unique<riegeli::CFileReader<>>(dump_files[0]);
  ASSERT_OK(ReadSplitProto(std::move(reader), dump_content));
  EXPECT_THAT(dump_content.compile_options().executable_build_options(),
              Partially(EqualsProto(R"pb(
                num_replicas: 2 num_partitions: 1
              )pb")));

  GpuExecutableProto gpu_executable_proto;
  auto executable_reader = std::make_unique<riegeli::StringReader<>>(
      dump_content.serialized_executable());
  ASSERT_OK(ReadSplitProto(std::move(executable_reader), gpu_executable_proto));
  ASSERT_THAT(gpu_executable_proto, Partially(EqualsProto(R"pb(
                module_name: "test_module"
                thunks: {
                  thunk_info: { thunk_id: 123 }
                  kernel_thunk: { kernel_name: "test_kernel" }
                }
                thunks: {
                  thunk_info: { thunk_id: 456 }
                  device_to_device_copy_thunk: {}
                }
              )pb")));
}

void* InventPointerToCudaKernel(uint64_t address) {
  return reinterpret_cast<void*>(address);
}

TEST_F(GpuExecutableTest, FromProtoWithSymbolResolver) {
  const auto proto = ParseTextProtoOrDie<GpuExecutableProto>(R"pb(
    module_name: "test_module"
    buffer_assignment {}
    buffer_allocations_debug_summary: "dummy"
    gpu_compute_capability: {
      cuda_compute_capability: { major: 9 minor: 0 feature_extension: NONE }
    }
    thunks {
      thunk_info { thunk_id: 2 }
      custom_kernel_thunk {
        custom_kernel {
          kernel_spec {
            in_process_symbol { persistent_name: "persistent_kernel_name" }
            kernel_name: "kernel_name"
            arity: 42
            kernel_args_packing_spec {
              kernel_arguments {
                relocations { kind: KIND_BITS64_ABSOLUTE argument_index: 0 }
              }
              kernel_arguments { data: "\x34\x12\x00\x00" }
            }
          }
          block_dims { coordinates { x: 1 y: 1 z: 1 } }
          thread_dims { coordinates { x: 1 y: 1 z: 1 } }
          cluster_dim { coordinates { x: 1 y: 1 z: 1 } }
        }
      }
    }
  )pb");

  void* const kCudaSymbol = InventPointerToCudaKernel(0x1234567890);

  stream_executor::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()});

  int symbol_resolver_invocations = 0;
  const auto symbol_resolver = [&](absl::string_view name) {
    EXPECT_EQ(name, "persistent_kernel_name");
    ++symbol_resolver_invocations;
    return kCudaSymbol;
  };

  DebugOptions debug_options = GetDebugOptionsFromFlags();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> executable,
      GpuExecutable::FromProto(proto, device_description, "TEST_PLATFORM",
                               debug_options, symbol_resolver));

  const CustomKernelThunk* custom_kernel_thunk =
      dynamic_cast<const CustomKernelThunk*>(
          executable->thunk_executor().thunks().front().get());
  ASSERT_NE(custom_kernel_thunk, nullptr);
  EXPECT_THAT(
      custom_kernel_thunk->custom_kernel().kernel_spec().in_process_symbol(),
      Optional(Field(&stream_executor::InProcessSymbol::symbol, kCudaSymbol)));
  EXPECT_EQ(symbol_resolver_invocations, 1);
}

TEST_F(GpuExecutableTest, ToProtoReturnsUnchangedThunkGraph) {
  DebugOptions debug_options = GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  auto create_executable = [&]() {
    ThunkSequence thunk_sequence;
    thunk_sequence.Emplace<KernelThunk>(
        ThunkInfoWithId(1),
        /*kernel_name=*/"test_kernel_0",
        /*kernel_arguments=*/emitters::KernelArguments({}),
        /*launch_dimensions=*/LaunchDimensions(),
        /*shmem_bytes=*/0,
        /*tma_metadata=*/se::gpu::TmaMetadata(),
        /*devices_per_host=*/1);
    thunk_sequence.Emplace<KernelThunk>(
        ThunkInfoWithId(2),
        /*kernel_name=*/"test_kernel_1",
        /*kernel_arguments=*/emitters::KernelArguments({}),
        /*launch_dimensions=*/LaunchDimensions(),
        /*shmem_bytes=*/0,
        /*tma_metadata=*/se::gpu::TmaMetadata(),
        /*devices_per_host=*/1);
    thunk_sequence.Emplace<KernelThunk>(
        ThunkInfoWithId(3),
        /*kernel_name=*/"test_kernel_2",
        /*kernel_arguments=*/emitters::KernelArguments({}),
        /*launch_dimensions=*/LaunchDimensions(),
        /*shmem_bytes=*/0,
        /*tma_metadata=*/se::gpu::TmaMetadata(),
        /*devices_per_host=*/1);
    thunk_sequence.Emplace<KernelThunk>(
        ThunkInfoWithId(4),
        /*kernel_name=*/"test_kernel_3",
        /*kernel_arguments=*/emitters::KernelArguments({}),
        /*launch_dimensions=*/LaunchDimensions(),
        /*shmem_bytes=*/0,
        /*tma_metadata=*/se::gpu::TmaMetadata(),
        /*devices_per_host=*/1);
    thunk_sequence.Emplace<KernelThunk>(
        ThunkInfoWithId(5),
        /*kernel_name=*/"test_kernel_4",
        /*kernel_arguments=*/emitters::KernelArguments({}),
        /*launch_dimensions=*/LaunchDimensions(),
        /*shmem_bytes=*/0,
        /*tma_metadata=*/se::gpu::TmaMetadata(),
        /*devices_per_host=*/1);

    GpuExecutable::Params params;
    params.executable =
        std::make_unique<ThunkExecutor>(std::move(thunk_sequence));
    params.debug_options = debug_options;

    params.module_name = "test_module";
    // Command buffers require CUDA 12.3.
    se::DeviceDescription device_description;
    device_description.set_gpu_compute_capability(
        se::GpuComputeCapability{se::CudaComputeCapability::Volta()});
    device_description.set_driver_version({12, 3, 0});
    device_description.set_runtime_version({12, 3, 0});
    params.device_description = device_description;
    SetDummyBufferAssignment(params);
    return GpuExecutable::Create(std::move(params));
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       create_executable());

  // We expect our 5 kernel launches got wrapped in a command buffer thunk.
  // If this assertion fails, you might need to either adjust the thunk graph or
  // the debug options such that we do some kind of thunk graph transformation
  // that we can test for.
  ASSERT_THAT(executable->thunk_executor().thunks(), SizeIs(1));

  // The proto should be a straight dump of the thunk graph, without any
  // transformation.
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto, executable->ToProto());
  EXPECT_THAT(proto.thunks(), SizeIs(5));
}

TEST_F(GpuExecutableTest, FromProtoRegistersHloModuleWithDebugInfoManager) {
  const auto proto = ParseTextProtoOrDie<GpuExecutableProto>(R"pb(
    module_name: "test_module"
    buffer_assignment {}
    buffer_allocations_debug_summary: "dummy"
    gpu_compute_capability: {
      cuda_compute_capability: { major: 9 minor: 0 feature_extension: NONE }
    }
    hlo_module_with_config {
      config {
        entry_computation_layout {
          parameters { element_type: F32 dimensions: 1 }
          parameter_names: "parameter"
        }
      }
      hlo_module {
        name: "test_module"
        entry_computation_name: "test_computation"
        host_program_shape {
          parameters { element_type: F32 dimensions: 1 }
          parameter_names: "parameter"
        }
        computations {
          name: "test_computation"
          instructions {
            name: "test_instruction"
            opcode: "parameter"
            shape: { element_type: F32 dimensions: 1 }
          }
          instructions {
            name: "constant"
            id: 1
            opcode: "constant"
            shape: {
              element_type: U8
              layout { format: DENSE minor_to_major: 0 }
              dimensions: 4
            }
            literal: {
              shape: {
                element_type: U8
                layout { format: DENSE minor_to_major: 0 }
                dimensions: 4
              }
              u8s: "data"
            }
          }
        }
      }
    }
    buffer_allocations { values { index: 0 size: 4 } }
    constants {
      symbol_name: "buffer_for_constant"
      content { data: "data" }
      allocation_index: 0
    }
    thunks {
      thunk_info { thunk_id: 2 }
      host_send_done_thunk { channel_id: 123 async_events_unique_id: 1 }
    }
  )pb");

  stream_executor::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()});

  DebugOptions debug_options = GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_executable_embed_debug_info(true);
  debug_options.set_xla_gpu_experimental_nccl_window_symmetric(true);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> executable,
      GpuExecutable::FromProto(proto, device_description, "TEST_PLATFORM",
                               debug_options));
  ASSERT_TRUE(executable->has_module());
  EXPECT_EQ(executable->constants().size(), 1);
  EXPECT_TRUE(executable->module_config()
                  .debug_options()
                  .xla_gpu_experimental_nccl_window_symmetric());

  EXPECT_TRUE(XlaDebugInfoManager::Get()->TracksModule(
      executable->module().unique_id()));

  debug_options.set_xla_gpu_executable_embed_debug_info(false);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> executable_without_debug_info_manager,
      GpuExecutable::FromProto(proto, device_description, "TEST_PLATFORM",
                               debug_options));
  ASSERT_TRUE(executable_without_debug_info_manager->has_module());
  EXPECT_FALSE(XlaDebugInfoManager::Get()->TracksModule(
      executable_without_debug_info_manager->module().unique_id()));
}

TEST_F(GpuExecutableTest, ConstantContentOnlySerializedInHloModule) {
  const auto proto = ParseTextProtoOrDie<GpuExecutableProto>(R"pb(
    module_name: "test_module"
    buffer_assignment {}
    buffer_allocations_debug_summary: "dummy"
    gpu_compute_capability: {
      cuda_compute_capability: { major: 9 minor: 0 feature_extension: NONE }
    }
    hlo_module_with_config {
      config {
        entry_computation_layout {
          parameters { element_type: F32 dimensions: 1 }
          parameter_names: "parameter"
        }
      }
      hlo_module {
        name: "test_module"
        entry_computation_name: "test_computation"
        host_program_shape {
          parameters { element_type: F32 dimensions: 1 }
          parameter_names: "parameter"
        }
        computations {
          name: "test_computation"
          instructions {
            name: "test_instruction"
            opcode: "parameter"
            shape: { element_type: F32 dimensions: 1 }
          }
          instructions {
            name: "constant"
            id: 1
            opcode: "constant"
            shape: {
              element_type: U8
              layout { format: DENSE minor_to_major: 0 }
              dimensions: 4
            }
            literal: {
              shape: {
                element_type: U8
                layout { format: DENSE minor_to_major: 0 }
                dimensions: 4
              }
              u8s: "data"
            }
          }
        }
      }
    }
    buffer_allocations { values { index: 0 size: 4 } }
    constants { symbol_name: "buffer_for_constant" allocation_index: 0 }
    thunks {
      thunk_info { thunk_id: 2 }
      host_send_done_thunk { channel_id: 123 async_events_unique_id: 1 }
    }
    gpu_topology {
      num_partitions: 1
      num_hosts_per_partition: 1
      num_devices_per_host: 1
    }
  )pb");

  stream_executor::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()});

  DebugOptions debug_options = GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_executable_embed_debug_info(true);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> executable,
      GpuExecutable::FromProto(proto, device_description, "TEST_PLATFORM",
                               debug_options));
  ASSERT_TRUE(executable->has_module());
  EXPECT_EQ(executable->constants().size(), 1);

  EXPECT_EQ(ToString(executable->constants()[0].content.span()), "data");

  ASSERT_OK_AND_ASSIGN(auto serialized, executable->ToProto());
  EXPECT_EQ(serialized.constants().size(), 1);
  EXPECT_THAT(serialized.constants()[0], EqualsProto(proto.constants()[0]));
}

TEST_F(GpuExecutableTest, ExecutableAbiVersion) {
  stream_executor::ExecutableAbiVersionProto executable_abi_version_proto;
  executable_abi_version_proto.set_platform_name("TEST_PLATFORM");
  executable_abi_version_proto.mutable_cuda_platform_version()
      ->set_cuda_toolkit_version("9.9.9");

  GpuExecutable::Params params;
  ASSERT_OK_AND_ASSIGN(params.executable_abi_version,
                       stream_executor::ExecutableAbiVersion::FromProto(
                           executable_abi_version_proto));
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  SetDummyBufferAssignment(params);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> executable,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_OK_AND_ASSIGN(
      stream_executor::ExecutableAbiVersion executable_abi_version,
      executable->GetExecutableAbiVersion());
  EXPECT_THAT(executable_abi_version.proto(),
              EqualsProto(executable_abi_version_proto));

  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto, executable->ToProto());
  EXPECT_THAT(proto.executable_abi_version(),
              EqualsProto(executable_abi_version_proto));
}

class FakeDeviceAddressAllocator : public se::DeviceAddressAllocator {
 public:
  explicit FakeDeviceAddressAllocator(const se::Platform* platform)
      : se::DeviceAddressAllocator(platform) {}
  absl::StatusOr<se::ScopedDeviceAddress<uint8_t>> Allocate(
      int device_ordinal, uint64_t size, bool retry_on_failure,
      int64_t memory_space) override {
    return se::ScopedDeviceAddress<uint8_t>();
  }
  absl::Status Deallocate(int device_ordinal,
                          se::DeviceAddressBase mem) override {
    return absl::OkStatus();
  }
  bool AllowsAsynchronousDeallocation() const override { return true; }
  absl::StatusOr<se::Stream*> GetStream(int device_ordinal) override {
    return nullptr;
  }
};

// Mimics Exec 1's CommandBufferThunk::ExecuteOnStream:
// - Device 0 (slow) evicts its command buffer cache and calls BeginCapture
//   (acquiring `driver_mutex`) before submitting the collective to the stream.
// - Device 1 (fast) hits its cache and submits the collective immediately.
class Exec1CollectiveThunk : public Thunk {
 public:
  Exec1CollectiveThunk(ThunkInfo thunk_info, absl::Mutex* driver_mutex,
                       absl::Notification* d1_finished_exec1_thunk,
                       absl::Notification* d1_entered_exec2,
                       absl::BlockingCounter* exec1_collective_submitted,
                       absl::Notification* exec1_collective_done)
      : Thunk(Kind::kCommandBuffer, std::move(thunk_info)),
        driver_mutex_(driver_mutex),
        d1_finished_exec1_thunk_(d1_finished_exec1_thunk),
        d1_entered_exec2_(d1_entered_exec2),
        exec1_collective_submitted_(exec1_collective_submitted),
        exec1_collective_done_(exec1_collective_done) {}

  absl::Status Prepare(const PrepareParams& params) override {
    return params.collective_clique_requests->RequestClique(
        GpuCliqueKey({GlobalDeviceId(0), GlobalDeviceId(1)},
                     /*num_local_participants=*/2),
        /*device_groups=*/{{GlobalDeviceId(0), GlobalDeviceId(1)}});
  }

  absl::Status ExecuteOnStream(const ExecuteParams& params) override {
    if (params.stream->parent()->device_ordinal() == 0) {
      d1_finished_exec1_thunk_->WaitForNotification();
      // Give device 1 a window to race into exec2 if exec1 does not
      // rendezvous after ExecuteOnStream.
      d1_entered_exec2_->WaitForNotificationWithTimeout(absl::Milliseconds(50));
      // Mimic cudaStreamBeginCapture acquiring libcuda's global lock before
      // submitting the command buffer containing the collective.
      absl::MutexLock lock(*driver_mutex_);
      if (exec1_collective_submitted_->DecrementCount()) {
        exec1_collective_done_->Notify();
      }
    } else {
      if (exec1_collective_submitted_->DecrementCount()) {
        exec1_collective_done_->Notify();
      }
      d1_finished_exec1_thunk_->Notify();
    }
    return absl::OkStatus();
  }

  BufferUses buffer_uses() const override { return {}; }

  absl::StatusOr<ThunkProto> ToProto() const override { return ThunkProto(); }

 private:
  absl::Mutex* driver_mutex_;
  absl::Notification* d1_finished_exec1_thunk_;
  absl::Notification* d1_entered_exec2_;
  absl::BlockingCounter* exec1_collective_submitted_;
  absl::Notification* exec1_collective_done_;
};

TEST_F(GpuExecutableTest, LogsErrorForNonIotaStaticDeviceAssignment) {
  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  const se::GpuComputeCapability& compute_capability =
      device_description().gpu_compute_capability();

  // Runs `executable` until it fails to load its (fake) binary, which happens
  // right after the static device assignment check.
  auto run_until_module_loading = [&](GpuExecutable& executable) {
    se::MockStreamExecutor executor;
    se::MockStream stream;
    EXPECT_CALL(executor, GetPlatform()).WillRepeatedly(Return(platform));
    EXPECT_CALL(executor, device_ordinal()).WillRepeatedly(Return(0));
    EXPECT_CALL(executor, Activate()).WillRepeatedly([]() { return nullptr; });
    EXPECT_CALL(executor, LoadModule(::testing::_))
        .WillOnce(Return(absl::InternalError("No module loading in tests")));
    EXPECT_CALL(stream, parent()).WillRepeatedly(Return(&executor));
    if (const se::CudaComputeCapability* cuda_cc =
            compute_capability.cuda_compute_capability()) {
      EXPECT_CALL(stream, GetCudaComputeCapability())
          .WillRepeatedly(Return(*cuda_cc));
    }
    if (const se::RocmComputeCapability* rocm_cc =
            compute_capability.rocm_compute_capability()) {
      EXPECT_CALL(stream, GetRocmComputeCapability())
          .WillRepeatedly(Return(*rocm_cc));
    }
    if (const se::OneAPIComputeCapability* oneapi_cc =
            compute_capability.oneapi_compute_capability()) {
      EXPECT_CALL(stream, GetOneAPIComputeCapability())
          .WillRepeatedly(Return(*oneapi_cc));
    }

    FakeDeviceAddressAllocator allocator(platform);
    ExecutableRunOptions exec_run_options;
    exec_run_options.set_stream(&stream);
    exec_run_options.set_allocator(&allocator);
    ServiceExecutableRunOptions run_options(exec_run_options);
    EXPECT_THAT(executable.ExecuteAsyncOnStream(&run_options,
                                                std::vector<ExecutionInput>{}),
                absl_testing::StatusIs(absl::StatusCode::kInternal));
  };

  auto make_executable = [&](const HloModuleConfig& config) {
    GpuExecutable::Params params = MakeParamsWithModule(config);
    params.device_description = device_description();
    params.binary = {1, 2, 3, 4};
    return GpuExecutable::Create(std::move(params));
  };

  // `MakeConfigWithRuntimeMetadata` has a non-iota device assignment.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> non_iota_executable,
                       make_executable(MakeConfigWithRuntimeMetadata()));
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kError, ::testing::_,
                         ::testing::HasSubstr(
                             "XLA:GPU only supports iota device assignment")))
        .Times(1);
    log.StartCapturingLogs();
    run_until_module_loading(*non_iota_executable);
  }

  HloModuleConfig iota_config = MakeConfigWithRuntimeMetadata();
  DeviceAssignment iota_device_assignment(/*replica_count=*/1,
                                          /*computation_count=*/2);
  iota_device_assignment.FillIota(0);
  iota_config.set_static_device_assignment(iota_device_assignment);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> iota_executable,
                       make_executable(iota_config));
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kError, ::testing::_,
                         ::testing::HasSubstr(
                             "XLA:GPU only supports iota device assignment")))
        .Times(0);
    log.StartCapturingLogs();
    run_until_module_loading(*iota_executable);
  }
}

TEST_F(GpuExecutableTest,
       RendezvousAfterExecutionPreventsDriverLockDeadlockAcrossExecutables) {
  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));

  constexpr int kNumDevices = 2;
  absl::Mutex driver_mutex;
  absl::Notification d1_finished_exec1_thunk;
  absl::Notification d1_entered_exec2;
  absl::BlockingCounter exec1_collective_submitted(kNumDevices);
  absl::Notification exec1_collective_done;
  std::atomic<int> d1_activate_calls{0};

  se::MockStreamExecutor executors[kNumDevices];
  se::MockStream streams[kNumDevices];
  const se::GpuComputeCapability& compute_capability =
      device_description().gpu_compute_capability();

  ThunkSequence thunks1;
  thunks1.push_back(std::make_unique<Exec1CollectiveThunk>(
      ThunkInfoWithId(1), &driver_mutex, &d1_finished_exec1_thunk,
      &d1_entered_exec2, &exec1_collective_submitted, &exec1_collective_done));

  GpuExecutable::Params params1;
  params1.module_name = "exec1";
  params1.executable = std::make_unique<ThunkExecutor>(std::move(thunks1));
  params1.device_description = device_description();
  // Without a module the executable runs with these options, and the
  // rendezvous timeouts must not be 0.
  params1.debug_options = GetDebugOptionsFromFlags();
  params1.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params1);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec1,
                       GpuExecutable::Create(std::move(params1)));

  // exec2 has a non-empty binary so ResolveConstantGlobals calls
  // executor->LoadModule.
  GpuExecutable::Params params2;
  params2.module_name = "exec2";
  params2.binary = {1, 2, 3, 4};
  params2.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  params2.device_description = device_description();
  params2.debug_options = GetDebugOptionsFromFlags();
  params2.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec2,
                       GpuExecutable::Create(std::move(params2)));

  DeviceAssignment device_assn(/*replica_count=*/kNumDevices,
                               /*computation_count=*/1);
  device_assn.FillIota(0);
  LoopbackCollectives loopback_collectives;
  // Acquired cliques cache raw pointers to stack-local `executors`, so clear
  // them before `executors` and `loopback_collectives` go out of scope.
  absl::Cleanup destroy_cliques = [] { internal::DestroyAcquiredCliques(); };
  GpuExecutableRunOptions gpu_opts;
  gpu_opts.set_collectives(&loopback_collectives);
  FakeDeviceAddressAllocator allocator(platform);

  tsl::thread::ThreadPool pool(tsl::Env::Default(), "driver_lock_deadlock_test",
                               kNumDevices);
  absl::BlockingCounter done(kNumDevices);
  for (int d = 0; d < kNumDevices; ++d) {
    EXPECT_CALL(executors[d], GetPlatform()).WillRepeatedly(Return(platform));
    EXPECT_CALL(executors[d], device_ordinal()).WillRepeatedly(Return(d));
    EXPECT_CALL(executors[d], SynchronizeAllActivity())
        .WillRepeatedly(Return(true));
    EXPECT_CALL(executors[d], EnablePeerAccessTo(::testing::_))
        .WillRepeatedly(Return(absl::OkStatus()));
    EXPECT_CALL(executors[d], Activate()).WillRepeatedly([&, d]() {
      // Device 1's second Activate() call is its entry into exec2.
      if (d == 1 && d1_activate_calls.fetch_add(1) == 1) {
        d1_entered_exec2.Notify();
      }
      return nullptr;
    });
    // Mimic cuModuleLoadData in exec2's ResolveConstantGlobals holding
    // `driver_mutex` while waiting for in-flight GPU work (exec1's collective)
    // to finish on the device.
    EXPECT_CALL(executors[d], LoadModule(::testing::_))
        .WillRepeatedly([&](const se::MultiModuleLoaderSpec&) {
          absl::MutexLock lock(driver_mutex);
          exec1_collective_done.WaitForNotification();
          return se::ModuleHandle(reinterpret_cast<void*>(0x1));
        });
    EXPECT_CALL(executors[d], UnloadModule(::testing::_))
        .WillRepeatedly(Return(true));
    EXPECT_CALL(streams[d], parent()).WillRepeatedly(Return(&executors[d]));
    if (const se::CudaComputeCapability* cuda_cc =
            compute_capability.cuda_compute_capability()) {
      EXPECT_CALL(streams[d], GetCudaComputeCapability())
          .WillRepeatedly(Return(*cuda_cc));
    }
    if (const se::RocmComputeCapability* rocm_cc =
            compute_capability.rocm_compute_capability()) {
      EXPECT_CALL(streams[d], GetRocmComputeCapability())
          .WillRepeatedly(Return(*rocm_cc));
    }
    if (const se::OneAPIComputeCapability* oneapi_cc =
            compute_capability.oneapi_compute_capability()) {
      EXPECT_CALL(streams[d], GetOneAPIComputeCapability())
          .WillRepeatedly(Return(*oneapi_cc));
    }

    pool.Schedule([&, d]() {
      auto run = [&](GpuExecutable& exec, int run_id) {
        ExecutableRunOptions exec_run_options;
        exec_run_options.set_stream(&streams[d]);
        exec_run_options.set_allocator(&allocator);
        exec_run_options.set_device_assignment(&device_assn);
        exec_run_options.set_gpu_executable_run_options(&gpu_opts);
        exec_run_options.set_run_id(RunId(run_id));
        ServiceExecutableRunOptions run_opts(exec_run_options);
        EXPECT_OK(exec.ExecuteAsyncOnStream(&run_opts,
                                            std::vector<ExecutionInput>{}));
      };

      run(*exec1, 100);
      run(*exec2, 101);
      done.DecrementCount();
    });
  }
  done.Wait();
}

class RecordCollectiveParamsThunk : public Thunk {
 public:
  RecordCollectiveParamsThunk(
      ThunkInfo thunk_info, std::optional<LocalDeviceId>* local_device_id,
      std::optional<GlobalDeviceId>* global_device_id,
      std::optional<bool>* cache_nccl_window_in_communicator = nullptr,
      std::optional<DevicePlacement::Coordinates>* coordinates = nullptr)
      : Thunk(Kind::kKernel, std::move(thunk_info)),
        local_device_id_(local_device_id),
        global_device_id_(global_device_id),
        cache_nccl_window_in_communicator_(cache_nccl_window_in_communicator),
        coordinates_(coordinates) {}

  absl::Status ExecuteOnStream(const ExecuteParams& params) override {
    if (local_device_id_ != nullptr) {
      *local_device_id_ = params.collective_params->local_device_id;
    }
    if (global_device_id_ != nullptr) {
      *global_device_id_ = params.collective_params->global_device_id;
    }
    if (coordinates_ != nullptr) {
      const auto& placement = params.collective_params->device_placement;
      if (!placement.has_value()) {
        return absl::FailedPreconditionError("Missing device placement");
      }
      ABSL_ASSIGN_OR_RETURN(*coordinates_, placement->GetCoordinates());
    }
    if (cache_nccl_window_in_communicator_ != nullptr) {
      *cache_nccl_window_in_communicator_ =
          params.collective_params->cache_nccl_window_in_communicator;
    }
    return absl::OkStatus();
  }

  BufferUses buffer_uses() const override { return {}; }

  absl::StatusOr<ThunkProto> ToProto() const override { return ThunkProto(); }

 private:
  std::optional<LocalDeviceId>* local_device_id_;
  std::optional<GlobalDeviceId>* global_device_id_;
  std::optional<bool>* cache_nccl_window_in_communicator_;
  std::optional<DevicePlacement::Coordinates>* coordinates_;
};

// Sets up `executor` and `stream` mocks so that a `GpuExecutable` with
// host-only thunks can run on device 0 of `platform`.
void SetUpMockStream(se::Platform* platform,
                     const se::GpuComputeCapability& compute_capability,
                     se::MockStreamExecutor& executor, se::MockStream& stream) {
  EXPECT_CALL(executor, GetPlatform()).WillRepeatedly(Return(platform));
  EXPECT_CALL(executor, device_ordinal()).WillRepeatedly(Return(0));
  EXPECT_CALL(executor, SynchronizeAllActivity()).WillRepeatedly(Return(true));
  EXPECT_CALL(executor, Activate()).WillRepeatedly([]() { return nullptr; });
  EXPECT_CALL(stream, parent()).WillRepeatedly(Return(&executor));
  if (const se::CudaComputeCapability* cuda_cc =
          compute_capability.cuda_compute_capability()) {
    EXPECT_CALL(stream, GetCudaComputeCapability())
        .WillRepeatedly(Return(*cuda_cc));
  }
  if (const se::RocmComputeCapability* rocm_cc =
          compute_capability.rocm_compute_capability()) {
    EXPECT_CALL(stream, GetRocmComputeCapability())
        .WillRepeatedly(Return(*rocm_cc));
  }
  if (const se::OneAPIComputeCapability* oneapi_cc =
          compute_capability.oneapi_compute_capability()) {
    EXPECT_CALL(stream, GetOneAPIComputeCapability())
        .WillRepeatedly(Return(*oneapi_cc));
  }
}

TEST_F(GpuExecutableTest, CollectiveParamsUsesRunOptionsDeviceOrdinal) {
  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));

  std::optional<LocalDeviceId> recorded_local_device_id;
  std::optional<GlobalDeviceId> recorded_global_device_id;
  std::optional<DevicePlacement::Coordinates> recorded_coordinates;

  ThunkSequence thunks;
  thunks.push_back(std::make_unique<RecordCollectiveParamsThunk>(
      ThunkInfoWithId(1), &recorded_local_device_id, &recorded_global_device_id,
      /*cache_nccl_window_in_communicator=*/nullptr, &recorded_coordinates));

  GpuExecutable::Params params;
  params.module_name = "collective_params_device_ordinal_test";
  params.executable = std::make_unique<ThunkExecutor>(std::move(thunks));
  params.device_description = device_description();
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                       GpuExecutable::Create(std::move(params)));

  se::MockStreamExecutor executor;
  se::MockStream stream;
  SetUpMockStream(platform, device_description().gpu_compute_capability(),
                  executor, stream);

  DeviceAssignment device_assn(/*replica_count=*/2, /*computation_count=*/3);
  device_assn.FillIota(0);
  device_assn(1, 2) = 42;
  LoopbackCollectives loopback_collectives;
  GpuExecutableRunOptions gpu_opts;
  gpu_opts.set_collectives(&loopback_collectives);
  gpu_opts.set_gpu_global_device_ids(GpuExecutableRunOptions::DeviceIdMap{
      {LocalDeviceId(3), GlobalDeviceId(42)},
      {LocalDeviceId(0), GlobalDeviceId(7)},
  });
  FakeDeviceAddressAllocator allocator(platform);

  // When `run_options.device_ordinal()` is set (e.g., virtual GPU 3 sharing
  // physical executor 0), `CollectiveParams` should use `LocalDeviceId(3)`.
  {
    ExecutableRunOptions exec_run_options;
    exec_run_options.set_stream(&stream);
    exec_run_options.set_allocator(&allocator);
    exec_run_options.set_gpu_executable_run_options(&gpu_opts);
    exec_run_options.set_run_id(RunId(1));
    exec_run_options.set_device_ordinal(3);
    exec_run_options.set_physical_device_ordinal(0);
    exec_run_options.set_device_assignment(&device_assn, LogicalDeviceId{1, 2});
    // The supplied hint still names the old coordinates for global device 42.
    std::swap(device_assn(1, 2), device_assn(0, 1));
    ServiceExecutableRunOptions run_opts(exec_run_options);
    ASSERT_OK(
        exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}));
    EXPECT_THAT(recorded_local_device_id, Optional(LocalDeviceId(3)));
    EXPECT_THAT(recorded_global_device_id, Optional(GlobalDeviceId(42)));
    EXPECT_THAT(recorded_coordinates, Optional(FieldsAre(0, 1, 2, 3)));

    // Both entries now contain device 42. A scan would reject the duplicate.
    device_assn(1, 2) = 42;
    run_opts.mutable_run_options()->set_run_id(RunId(2));
    ASSERT_OK(
        exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}));
    EXPECT_THAT(recorded_coordinates, Optional(FieldsAre(1, 2, 2, 3)));
  }

  // When `run_options.device_ordinal()` is unset (-1), `CollectiveParams`
  // should fall back to `stream->parent()->device_ordinal()` (0).
  {
    recorded_local_device_id.reset();
    recorded_global_device_id.reset();
    recorded_coordinates.reset();
    device_assn(0, 1) = 7;
    ExecutableRunOptions exec_run_options;
    exec_run_options.set_stream(&stream);
    exec_run_options.set_allocator(&allocator);
    exec_run_options.set_device_assignment(&device_assn);
    exec_run_options.set_gpu_executable_run_options(&gpu_opts);
    exec_run_options.set_run_id(RunId(3));
    ServiceExecutableRunOptions run_opts(exec_run_options);
    ASSERT_OK(
        exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}));
    EXPECT_THAT(recorded_local_device_id, Optional(LocalDeviceId(0)));
    EXPECT_THAT(recorded_global_device_id, Optional(GlobalDeviceId(7)));
    EXPECT_THAT(recorded_coordinates, Optional(FieldsAre(0, 1, 2, 3)));
  }
}

class GpuExecutableCacheNcclWindowFlagTest
    : public GpuExecutableTest,
      public ::testing::WithParamInterface<bool> {};

TEST_P(GpuExecutableCacheNcclWindowFlagTest, PropagatesToCollectiveParams) {
  const bool enable_cache = GetParam();
  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));

  std::optional<bool> recorded_cache_flag;
  ThunkSequence thunks;
  thunks.push_back(std::make_unique<RecordCollectiveParamsThunk>(
      ThunkInfoWithId(1), /*local_device_id=*/nullptr,
      /*global_device_id=*/nullptr, &recorded_cache_flag));

  GpuExecutable::Params params;
  params.module_name = "collective_params_cache_nccl_window_test";
  params.executable = std::make_unique<ThunkExecutor>(std::move(thunks));
  params.device_description = device_description();
  params.enable_debug_info_manager = false;
  params.debug_options
      .set_xla_gpu_experimental_cache_nccl_window_in_communicator(enable_cache);
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                       GpuExecutable::Create(std::move(params)));

  se::MockStreamExecutor executor;
  se::MockStream stream;
  SetUpMockStream(platform, device_description().gpu_compute_capability(),
                  executor, stream);

  LoopbackCollectives loopback_collectives;
  GpuExecutableRunOptions gpu_opts;
  gpu_opts.set_collectives(&loopback_collectives);
  FakeDeviceAddressAllocator allocator(platform);
  ExecutableRunOptions exec_run_options;
  exec_run_options.set_stream(&stream);
  exec_run_options.set_allocator(&allocator);
  exec_run_options.set_gpu_executable_run_options(&gpu_opts);
  exec_run_options.set_run_id(RunId(1));
  ServiceExecutableRunOptions run_opts(exec_run_options);
  ASSERT_OK(
      exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}));
  EXPECT_THAT(recorded_cache_flag, Optional(enable_cache));
}

INSTANTIATE_TEST_SUITE_P(CacheEnabled, GpuExecutableCacheNcclWindowFlagTest,
                         ::testing::Bool());

class CollectivesWithVersions : public LoopbackCollectives {
 public:
  CollectivesWithVersions(int linked_version, int compiler_version)
      : linked_version_(linked_version), compiler_version_(compiler_version) {}
  int LinkedVersion() const override { return linked_version_; }
  int CompilerVersion() const override { return compiler_version_; }

 private:
  int linked_version_;
  int compiler_version_;
};

class WindowTypeThunk : public Thunk {
 public:
  explicit WindowTypeThunk(bool* symmetric_windows)
      : Thunk(Kind::kKernel, ThunkInfo()),
        symmetric_windows_(symmetric_windows) {}

  absl::Status ExecuteOnStream(const ExecuteParams& params) override {
    *symmetric_windows_ = params.collective_params->nccl_window_symmetric;
    return absl::OkStatus();
  }

  BufferUses buffer_uses() const override { return {}; }

  absl::StatusOr<ThunkProto> ToProto() const override { return ThunkProto(); }

 private:
  bool* symmetric_windows_;
};

TEST_F(GpuExecutableTest,
       SymmetricMemoryOptionsGiveSymmetricWindowsFromNccl2326) {
  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());
  FakeDeviceAddressAllocator allocator(platform);
  DeviceAssignment device_assn(/*replica_count=*/1, /*computation_count=*/1);
  device_assn(0, 0) = 0;

  DebugOptions window_flag, global_flag, deprecated_list, list, kind_list;
  window_flag.set_xla_gpu_experimental_nccl_window_symmetric(true);
  // NOLINTNEXTLINE(clang-diagnostic-deprecated-declarations)
  global_flag.set_xla_gpu_experimental_enable_nccl_symmetric_buffers(true);
  // NOLINTNEXTLINE(clang-diagnostic-deprecated-declarations)
  deprecated_list.add_xla_enable_nccl_symmetric_buffers_for_collectives()
      ->set_collective(DebugOptions::ALLCOLLECTIVES);
  list.add_xla_gpu_use_symmetric_memory_for_collectives()->set_collective(
      DebugOptions::ALLCOLLECTIVES);
  kind_list.add_xla_gpu_use_symmetric_memory_for_collectives()->set_collective(
      DebugOptions::ALLGATHER);
  DebugOptions size_limit_list = list, operand_type_list = list;
  size_limit_list.mutable_xla_gpu_use_symmetric_memory_for_collectives(0)
      ->set_max_size_bytes(1024);
  operand_type_list.mutable_xla_gpu_use_symmetric_memory_for_collectives(0)
      ->set_op_type(F32);
  DebugOptions list_window_flag_false = list, list_window_flag_true = list;
  list_window_flag_false.set_xla_gpu_experimental_nccl_window_symmetric(false);
  list_window_flag_true.set_xla_gpu_experimental_nccl_window_symmetric(true);
  struct Case {
    DebugOptions options;
    int linked_version;
    int compiler_version;
    bool symmetric_windows;
  };
  const Case cases[] = {{DebugOptions(), 23206, 23206, false},
                        {window_flag, 0, 0, true},
                        {global_flag, 23205, 23205, false},
                        {global_flag, 23206, 23206, true},
                        {deprecated_list, 23206, 23206, true},
                        {list, 0, 0, false},
                        {list, 23205, 23205, false},
                        {list, 23206, 23205, false},
                        {list, 23205, 23206, false},
                        {list, 23206, 23206, true},
                        {list, 23300, 23300, true},
                        {kind_list, 23206, 23206, false},
                        {size_limit_list, 23206, 23206, false},
                        {operand_type_list, 23206, 23206, false},
                        {list_window_flag_false, 23206, 23206, false},
                        {list_window_flag_true, 23205, 23205, true}};
  for (const Case& c : cases) {
    SCOPED_TRACE(absl::StrCat(c.options.ShortDebugString(), " with versions ",
                              c.linked_version, " and ", c.compiler_version));
    bool symmetric_windows = !c.symmetric_windows;
    ThunkSequence thunks;
    thunks.Emplace<WindowTypeThunk>(&symmetric_windows);
    GpuExecutable::Params params;
    params.module_name = "symmetric_windows_test";
    params.executable = std::make_unique<ThunkExecutor>(std::move(thunks));
    params.debug_options = c.options;
    params.device_description = device_description();
    params.enable_debug_info_manager = false;
    SetDummyBufferAssignment(params);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                         GpuExecutable::Create(std::move(params)));

    CollectivesWithVersions collectives(c.linked_version, c.compiler_version);
    GpuExecutableRunOptions gpu_opts;
    gpu_opts.set_collectives(&collectives);
    ExecutableRunOptions exec_run_options;
    exec_run_options.set_stream(stream.get());
    exec_run_options.set_allocator(&allocator);
    exec_run_options.set_device_assignment(&device_assn);
    exec_run_options.set_gpu_executable_run_options(&gpu_opts);
    ServiceExecutableRunOptions run_opts(exec_run_options);
    ASSERT_OK(
        exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}));
    ASSERT_OK(stream->BlockHostUntilDone());
    EXPECT_EQ(symmetric_windows, c.symmetric_windows);
  }
}

constexpr absl::Duration kTestTimeout = absl::Seconds(10);

class DummyThunk : public Thunk {
 public:
  DummyThunk(Kind kind, ThunkInfo thunk_info,
             absl::Notification* block_host = nullptr)
      : Thunk(kind, std::move(thunk_info)), block_host_(block_host) {}

  absl::Status ExecuteOnStream(const ExecuteParams& params) override {
    if (block_host_ != nullptr) {
      ABSL_RETURN_IF_ERROR(params.stream->BlockHostUntilDone());
      if (!block_host_->WaitForNotificationWithTimeout(kTestTimeout)) {
        return absl::DeadlineExceededError(
            "Timed out waiting for host unblock notification");
      }
    }
    return absl::OkStatus();
  }

  BufferUses buffer_uses() const override { return {}; }
  absl::StatusOr<ThunkProto> ToProto() const override { return ThunkProto(); }

 private:
  absl::Notification* block_host_;
};

class BlockingDeviceCommandBufferThunk : public Thunk {
 public:
  BlockingDeviceCommandBufferThunk(
      ThunkInfo thunk_info, std::unique_ptr<SequentialThunk> thunks,
      std::shared_ptr<absl::Notification> unblock_device)
      : Thunk(Kind::kCommandBuffer, std::move(thunk_info)),
        thunks_(std::move(thunks)),
        unblock_device_(std::move(unblock_device)) {}

  absl::Status ExecuteOnStream(const ExecuteParams& params) override {
    ABSL_RETURN_IF_ERROR(params.stream->BlockHostUntilDone());
    return params.stream->DoHostCallback([unblock = unblock_device_] {
      (void)unblock->WaitForNotificationWithTimeout(kTestTimeout);
    });
  }

  BufferUses buffer_uses() const override { return {}; }

  absl::Status WalkNested(Walker pre_order, Walker post_order) override {
    if (thunks_ != nullptr) {
      return thunks_->Walk(pre_order, post_order);
    }
    return absl::OkStatus();
  }

  absl::StatusOr<ThunkProto> ToProto() const override { return ThunkProto(); }

 private:
  std::unique_ptr<SequentialThunk> thunks_;
  std::shared_ptr<absl::Notification> unblock_device_;
};

TEST_F(GpuExecutableTest,
       DeviceExecutionTimeoutLogsProgressAndNestedCommandBufferThunks) {
  using ::testing::_;
  using ::testing::HasSubstr;
  using ::testing::StartsWith;

  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  auto unblock_device = std::make_shared<absl::Notification>();
  absl::Cleanup notify_unblock = [&] {
    if (!unblock_device->HasBeenNotified()) {
      unblock_device->Notify();
    }
  };

  auto make_info = [](int id, absl::string_view name) {
    Thunk::ThunkInfo info = ThunkInfoWithId(id);
    info.profile_annotation = std::string(name);
    return info;
  };

  ThunkSequence inner_thunks;
  inner_thunks.push_back(std::make_unique<DummyThunk>(
      Thunk::kKernel, make_info(2, "fusion_op_0")));
  inner_thunks.push_back(std::make_unique<DummyThunk>(
      Thunk::kCustomCall, make_info(3, "custom_call_op_1")));

  ThunkSequence thunks;
  thunks.push_back(std::make_unique<DummyThunk>(
      Thunk::kKernel, make_info(1, "completed_kernel")));
  thunks.push_back(std::make_unique<BlockingDeviceCommandBufferThunk>(
      make_info(4, "command_buffer_42"),
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(),
                                        std::move(inner_thunks)),
      unblock_device));

  GpuExecutable::Params params;
  params.module_name = "device_timeout_progress_test";
  params.executable = std::make_unique<ThunkExecutor>(std::move(thunks));
  params.device_description = device_description();
  params.debug_options = GetDebugOptionsFromFlags();
  params.debug_options.set_xla_gpu_execution_progress_tracking(5);
  params.debug_options.set_xla_gpu_device_execution_warn_stuck_timeout("10ms");
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                       GpuExecutable::Create(std::move(params)));

  absl::Notification warn_dump_finished;
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _, _)).Times(0);
  EXPECT_CALL(log, Log(_, _, HasSubstr("[0] Progress tracking for"))).Times(0);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       HasSubstr("[0] XLA GPU device execution "
                                 "`device_timeout_progress_test` (run_id=7) "
                                 "has not finished in 10ms (warn stuck "
                                 "timeout)")))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       StartsWith("Progress tracking for [0] XLA GPU device "
                                  "execution `device_timeout_progress_test` "
                                  "(run_id=7):")))
      .Times(1);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kWarning, _,
                  HasSubstr("[0] Completed thunks: 1/2 (unique thunks: 5)")))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       HasSubstr("[0] Pending thunks: 1/2 (unique thunks: 5)")))
      .Times(1);
  EXPECT_CALL(log, Log(_, _, HasSubstr("Last pending thunks"))).Times(0);
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kWarning, _,
          HasSubstr("[0]   - exec[0] thunk[0/5] kKernel: completed_kernel")))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       HasSubstr("[0]   - exec[1] thunk[1/5] kCommandBuffer: "
                                 "command_buffer_42")))
      .Times(1);
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kWarning, _,
               HasSubstr("[0]       nested thunk[3/5] kKernel: fusion_op_0")))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       HasSubstr("[0]       nested thunk[4/5] kCustomCall: "
                                 "custom_call_op_1")))
      .WillOnce([&] { warn_dump_finished.Notify(); });
  log.StartCapturingLogs();

  FakeDeviceAddressAllocator allocator(platform);
  DeviceAssignment device_assn(/*replica_count=*/1, /*computation_count=*/1);
  device_assn(0, 0) = 0;
  ExecutableRunOptions exec_run_options;
  exec_run_options.set_stream(stream.get());
  exec_run_options.set_allocator(&allocator);
  exec_run_options.set_device_assignment(&device_assn);
  exec_run_options.set_run_id(RunId(7));
  ServiceExecutableRunOptions run_opts(exec_run_options);

  // Host dispatch returns immediately while `command_buffer_42` remains
  // blocked on `stream`.
  ASSERT_OK(
      exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}));

  EXPECT_TRUE(warn_dump_finished.WaitForNotificationWithTimeout(kTestTimeout));
  unblock_device->Notify();
  ASSERT_OK(stream->BlockHostUntilDone());
}

TEST_F(GpuExecutableTest,
       DeviceExecutionTimeoutLogsProgressAfterExecutableDestroy) {
  using ::testing::_;
  using ::testing::HasSubstr;

  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  auto unblock_device = std::make_shared<absl::Notification>();
  absl::Cleanup notify_unblock = [&] {
    if (!unblock_device->HasBeenNotified()) {
      unblock_device->Notify();
    }
  };

  auto make_info = [](int id, absl::string_view name) {
    Thunk::ThunkInfo info = ThunkInfoWithId(id);
    info.profile_annotation = std::string(name);
    return info;
  };

  ThunkSequence inner_thunks;
  inner_thunks.push_back(std::make_unique<DummyThunk>(
      Thunk::kKernel, make_info(2, "fusion_op_0")));

  ThunkSequence thunks;
  thunks.push_back(std::make_unique<BlockingDeviceCommandBufferThunk>(
      make_info(4, "command_buffer_42"),
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(),
                                        std::move(inner_thunks)),
      unblock_device));

  GpuExecutable::Params params;
  params.module_name = "device_timeout_uaf_test";
  params.executable = std::make_unique<ThunkExecutor>(std::move(thunks));
  params.device_description = device_description();
  params.debug_options = GetDebugOptionsFromFlags();
  params.debug_options.set_xla_gpu_execution_progress_tracking(5);
  params.debug_options.set_xla_gpu_device_execution_warn_stuck_timeout("10ms");
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                       GpuExecutable::Create(std::move(params)));

  absl::Notification warn_dump_finished;
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _, _)).Times(0);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       HasSubstr("[0]   - exec[0] thunk[0/3] kCommandBuffer: "
                                 "command_buffer_42")))
      .Times(1);
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kWarning, _,
               HasSubstr("[0]       nested thunk[2/3] kKernel: fusion_op_0")))
      .WillOnce([&] { warn_dump_finished.Notify(); });
  log.StartCapturingLogs();

  FakeDeviceAddressAllocator allocator(platform);
  DeviceAssignment device_assn(/*replica_count=*/1, /*computation_count=*/1);
  device_assn(0, 0) = 0;
  ExecutableRunOptions exec_run_options;
  exec_run_options.set_stream(stream.get());
  exec_run_options.set_allocator(&allocator);
  exec_run_options.set_device_assignment(&device_assn);
  exec_run_options.set_run_id(RunId(9));
  ServiceExecutableRunOptions run_opts(exec_run_options);

  // Hold both HangWatchdog worker threads until `exec.reset()` completes so the
  // device watchdog callback cannot fire before `GpuExecutable` is destroyed.
  auto exec_destroyed = std::make_shared<absl::Notification>();
  absl::Cleanup notify_exec_destroyed = [&] {
    if (!exec_destroyed->HasBeenNotified()) {
      exec_destroyed->Notify();
    }
  };
  auto gate1 = HangWatchdog::Global().Watch(
      "gate1", absl::ZeroDuration(), [exec_destroyed] {
        (void)exec_destroyed->WaitForNotificationWithTimeout(kTestTimeout);
      });
  auto gate2 = HangWatchdog::Global().Watch(
      "gate2", absl::ZeroDuration(), [exec_destroyed] {
        (void)exec_destroyed->WaitForNotificationWithTimeout(kTestTimeout);
      });

  ASSERT_OK(
      exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}));
  // Destroy GpuExecutable before enqueued device work finishes.
  exec.reset();
  exec_destroyed->Notify();

  EXPECT_TRUE(warn_dump_finished.WaitForNotificationWithTimeout(kTestTimeout));
  unblock_device->Notify();
  ASSERT_OK(stream->BlockHostUntilDone());
}

TEST_F(GpuExecutableTest, ExecutionTimeoutHandlerLogsProgress) {
  using ::testing::_;
  using ::testing::HasSubstr;

  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  auto unblock_device = std::make_shared<absl::Notification>();
  absl::Cleanup notify_unblock = [&] {
    if (!unblock_device->HasBeenNotified()) {
      unblock_device->Notify();
    }
  };

  auto make_info = [](int id, absl::string_view name) {
    Thunk::ThunkInfo info = ThunkInfoWithId(id);
    info.profile_annotation = std::string(name);
    return info;
  };

  ThunkSequence thunks;
  thunks.push_back(std::make_unique<BlockingDeviceCommandBufferThunk>(
      make_info(1, "stalled_device_thunk"), /*thunks=*/nullptr,
      unblock_device));
  thunks.push_back(std::make_unique<DummyThunk>(
      Thunk::kKernel, make_info(2, "trailing_pending_thunk")));

  GpuExecutable::Params params;
  params.module_name = "timeout_handler_progress_test";
  params.executable = std::make_unique<ThunkExecutor>(std::move(thunks));
  params.device_description = device_description();
  params.debug_options = GetDebugOptionsFromFlags();
  // With 2 pending thunks and max_thunks_to_log=1, both "First pending thunks"
  // and "Last pending thunks" should be logged.
  params.debug_options.set_xla_gpu_execution_progress_tracking(1);
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                       GpuExecutable::Create(std::move(params)));

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("[0] First pending thunks: size=1")))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("[0]   - exec[0] thunk[0/2] kCommandBuffer: "
                                 "stalled_device_thunk")))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("[0] Last pending thunks: size=1")))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _,
                       HasSubstr("[0]   - exec[1] thunk[1/2] kKernel: "
                                 "trailing_pending_thunk")))
      .Times(1);
  log.StartCapturingLogs();

  auto handler_called = std::make_shared<absl::Notification>();
  GpuExecutableRunOptions gpu_opts;
  gpu_opts.set_execution_timeout_handlers([handler_called] {
    std::vector<ExecutionTimeoutHandler> handlers;
    handlers.push_back(ExecutionTimeoutHandler{
        ExecutionTimeoutHandler::Scope::kDevice, absl::Milliseconds(10),
        [handler_called](absl::string_view, absl::Duration) {
          handler_called->Notify();
        }});
    return handlers;
  });

  FakeDeviceAddressAllocator allocator(platform);
  DeviceAssignment device_assn(/*replica_count=*/1, /*computation_count=*/1);
  device_assn(0, 0) = 0;
  ExecutableRunOptions exec_run_options;
  exec_run_options.set_stream(stream.get());
  exec_run_options.set_allocator(&allocator);
  exec_run_options.set_device_assignment(&device_assn);
  exec_run_options.set_gpu_executable_run_options(&gpu_opts);
  exec_run_options.set_run_id(RunId(10));
  ServiceExecutableRunOptions run_opts(exec_run_options);

  ASSERT_OK(
      exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}));

  EXPECT_TRUE(handler_called->WaitForNotificationWithTimeout(kTestTimeout));
  unblock_device->Notify();
  ASSERT_OK(stream->BlockHostUntilDone());
}

TEST_F(GpuExecutableTest, HostExecutionWarnStuckTimeoutLogsProgress) {
  using ::testing::_;
  using ::testing::HasSubstr;

  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  absl::Notification unblock_host;
  absl::Cleanup notify_unblock = [&] {
    if (!unblock_host.HasBeenNotified()) {
      unblock_host.Notify();
    }
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  auto make_info = [](int id, absl::string_view name) {
    Thunk::ThunkInfo info = ThunkInfoWithId(id);
    info.profile_annotation = std::string(name);
    return info;
  };

  ThunkSequence thunks;
  thunks.push_back(std::make_unique<DummyThunk>(Thunk::kKernel,
                                                make_info(1, "first_thunk")));
  thunks.push_back(std::make_unique<DummyThunk>(
      Thunk::kKernel, make_info(2, "stalled_host_thunk"), &unblock_host));

  GpuExecutable::Params params;
  params.module_name = "host_timeout_progress_test";
  params.executable = std::make_unique<ThunkExecutor>(std::move(thunks));
  params.device_description = device_description();
  params.debug_options = GetDebugOptionsFromFlags();
  params.debug_options.set_xla_gpu_execution_progress_tracking(5);
  params.debug_options.set_xla_gpu_execution_warn_stuck_timeout("10ms");
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                       GpuExecutable::Create(std::move(params)));

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _, _)).Times(0);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       HasSubstr("[0] XLA GPU host execution "
                                 "`host_timeout_progress_test` (run_id=8) has "
                                 "not finished in 10ms (warn stuck timeout)")))
      .Times(1);
  EXPECT_CALL(log,
              Log(absl::LogSeverity::kWarning, _,
                  HasSubstr("[0]   - exec[0] thunk[0/2] kKernel: first_thunk")))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       HasSubstr("[0] First pending thunks: size=0")))
      .WillOnce([&] { unblock_host.Notify(); });
  log.StartCapturingLogs();

  FakeDeviceAddressAllocator allocator(platform);
  DeviceAssignment device_assn(/*replica_count=*/1, /*computation_count=*/1);
  device_assn(0, 0) = 0;
  ExecutableRunOptions exec_run_options;
  exec_run_options.set_stream(stream.get());
  exec_run_options.set_allocator(&allocator);
  exec_run_options.set_device_assignment(&device_assn);
  exec_run_options.set_run_id(RunId(8));
  ServiceExecutableRunOptions run_opts(exec_run_options);

  ASSERT_OK(
      exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}));
  ASSERT_OK(stream->BlockHostUntilDone());
}

TEST_F(GpuExecutableTest, RejectsNegativeExecutionTimeoutInDebugOptions) {
  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  FakeDeviceAddressAllocator allocator(platform);
  DeviceAssignment device_assn(/*replica_count=*/1, /*computation_count=*/1);
  device_assn(0, 0) = 0;
  ExecutableRunOptions exec_run_options;
  exec_run_options.set_stream(stream.get());
  exec_run_options.set_allocator(&allocator);
  exec_run_options.set_device_assignment(&device_assn);
  ServiceExecutableRunOptions run_opts(exec_run_options);

  for (absl::string_view invalid_timeout : {"-5s", "-inf"}) {
    GpuExecutable::Params params;
    params.module_name = "negative_timeout_test";
    params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
    params.device_description = device_description();
    params.debug_options = GetDebugOptionsFromFlags();
    params.debug_options.set_xla_gpu_execution_warn_stuck_timeout(
        invalid_timeout);
    params.enable_debug_info_manager = false;
    SetDummyBufferAssignment(params);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                         GpuExecutable::Create(std::move(params)));

    EXPECT_THAT(
        exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{}),
        absl_testing::StatusIs(absl::StatusCode::kInternal));
  }
}

void CheckRngGetAndUpdateStateProtoRoundTrip(
    const se::DeviceDescription& device_desc, se::Platform::Id platform_id,
    bool include_gpu_topology) {
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithId(platform_id));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());
  se::StreamExecutorAddressAllocator allocator(executor);

  // One 32 byte live out allocation holding two consecutive u64[2] outputs,
  // written by a top level thunk and a nested SequentialThunk thunk.
  constexpr int64_t kStateSizeBytes =
      RngGetAndUpdateStateThunk::kStateSizeBytes;
  constexpr int64_t kDelta0 = 65536;
  constexpr int64_t kDelta1 = 131072;
  GpuExecutable::Params params;
  params.module_name = "rng_get_and_update_state_round_trip";
  *params.program_shape.mutable_result() = ShapeUtil::MakeShape(U64, {4});
  BufferAllocation out_alloc(/*index=*/0, /*size=*/32, /*color=*/0);
  out_alloc.set_maybe_live_out(true);
  params.allocations.push_back(out_alloc);
  params.output_info = TupleTree<std::optional<GpuExecutable::OutputInfo>>(
      params.program_shape.result());
  *params.output_info.mutable_element({}) =
      GpuExecutable::OutputInfo{/*allocation_index=*/0, /*passthrough=*/false,
                                /*alias_config=*/std::nullopt};

  BufferAllocation::Slice slice0(&params.allocations[0], 0, kStateSizeBytes);
  BufferAllocation::Slice slice1(&params.allocations[0], kStateSizeBytes,
                                 kStateSizeBytes);
  auto rng_state = std::make_shared<RngState>(/*num_devices=*/1);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<RngGetAndUpdateStateThunk> thunk0,
                       RngGetAndUpdateStateThunk::Create(
                           ThunkInfoWithId(1), slice0, kDelta0, rng_state));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<RngGetAndUpdateStateThunk> thunk1,
                       RngGetAndUpdateStateThunk::Create(
                           ThunkInfoWithId(2), slice1, kDelta1, rng_state));
  ThunkSequence nested;
  nested.push_back(std::move(thunk1));
  ThunkSequence root;
  root.push_back(std::move(thunk0));
  root.Emplace<SequentialThunk>(ThunkInfoWithId(3), std::move(nested));

  params.executable = std::make_unique<ThunkExecutor>(std::move(root));
  params.device_description = device_desc;
  params.debug_options = GetDebugOptionsFromFlags();
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> original,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto, original->ToProto());
  if (!include_gpu_topology) {
    proto.clear_gpu_topology();
  }

  auto run_and_read = [&](GpuExecutable& exec, int run_id)
      -> absl::StatusOr<std::pair<absl::uint128, absl::uint128>> {
    DeviceAssignment device_assn(/*replica_count=*/1, /*computation_count=*/1);
    device_assn(0, 0) = executor->device_ordinal();
    ExecutableRunOptions run_options;
    run_options.set_stream(stream.get());
    run_options.set_allocator(&allocator);
    run_options.set_device_ordinal(executor->device_ordinal());
    run_options.set_device_assignment(&device_assn);
    run_options.set_run_id(RunId(run_id));
    ServiceExecutableRunOptions service_opts(run_options);
    ABSL_ASSIGN_OR_RETURN(ExecutionOutput out,
                     exec.ExecuteAsyncOnStream(&service_opts,
                                               std::vector<ExecutionInput>{}));
    uint64_t words[4] = {};
    ABSL_RETURN_IF_ERROR(
        stream->Memcpy(words, out.Result().root_buffer(), sizeof(words)));
    ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
    return std::make_pair(absl::MakeUint128(words[1], words[0]),
                          absl::MakeUint128(words[3], words[2]));
  };

  // Verify round trip execution and that separate FromProto calls do not share
  // RngState.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> loaded_a,
      GpuExecutable::FromProto(proto, device_desc, platform->Name(),
                               GetDebugOptionsFromFlags()));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> loaded_b,
      GpuExecutable::FromProto(proto, device_desc, platform->Name(),
                               GetDebugOptionsFromFlags()));

  constexpr uint64_t kStep = static_cast<uint64_t>(kDelta0 + kDelta1);
  ASSERT_OK_AND_ASSIGN(auto a_run0, run_and_read(*loaded_a, 100));
  EXPECT_EQ(a_run0.first, RngState::kInitialValue);
  EXPECT_EQ(a_run0.second,
            RngState::kInitialValue + static_cast<uint64_t>(kDelta0));

  ASSERT_OK_AND_ASSIGN(auto a_run1, run_and_read(*loaded_a, 101));
  EXPECT_EQ(a_run1.first, RngState::kInitialValue + kStep);
  EXPECT_EQ(a_run1.second,
            RngState::kInitialValue + kStep + static_cast<uint64_t>(kDelta0));

  ASSERT_OK_AND_ASSIGN(auto b_run0, run_and_read(*loaded_b, 200));
  EXPECT_EQ(b_run0.first, RngState::kInitialValue);
  EXPECT_EQ(b_run0.second,
            RngState::kInitialValue + static_cast<uint64_t>(kDelta0));
}

TEST_F(GpuExecutableTest,
       RngGetAndUpdateStateThunkRoundTripsThroughProtoWithGpuTopology) {
  CheckRngGetAndUpdateStateProtoRoundTrip(device_description(),
                                          stream_executor_platform_id(),
                                          /*include_gpu_topology=*/true);
}

TEST_F(GpuExecutableTest,
       RngGetAndUpdateStateThunkRoundTripsThroughProtoWithoutGpuTopology) {
  CheckRngGetAndUpdateStateProtoRoundTrip(device_description(),
                                          stream_executor_platform_id(),
                                          /*include_gpu_topology=*/false);
}

TEST_F(GpuExecutableTest,
       ExplicitLaunchOrderingExcludesCollectiveKernelInFromProto) {
  const auto proto = ParseTextProtoOrDie<GpuExecutableProto>(R"pb(
    module_name: "test_module"
    buffer_assignment {}
    buffer_allocations_debug_summary: "dummy"
    gpu_compute_capability: {
      cuda_compute_capability: { major: 9 minor: 0 feature_extension: NONE }
    }
    hlo_module_with_config {
      config {
        debug_options { xla_gpu_experimental_explicit_launch_ordering: true }
      }
    }
    thunks {
      thunk_info { thunk_id: 1 }
      collective_kernel_thunk {
        collective_config {}
        kernel_spec {}
        launch_dimensions {
          block_counts { coordinates { x: 1 y: 1 z: 1 } }
          thread_counts_per_block { coordinates { x: 1 y: 1 z: 1 } }
        }
        collective_kernel_enabled: true
        kernel_name: "k"
      }
    }
  )pb");

  se::DeviceDescription device_desc;
  device_desc.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()});
  device_desc.set_driver_version({12, 3, 0});
  device_desc.set_runtime_version({12, 3, 0});

  DebugOptions load_time_debug_options = GetDebugOptionsFromFlags();
  load_time_debug_options.set_xla_gpu_graph_min_graph_size(1);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> executable,
      GpuExecutable::FromProto(proto, device_desc, "CUDA",
                               load_time_debug_options, std::nullopt));
  for (const std::unique_ptr<Thunk>& thunk :
       executable->thunk_executor().thunks()) {
    EXPECT_NE(thunk->kind(), Thunk::kCommandBuffer);
  }
}

TEST_F(GpuExecutableTest,
       ExplicitLaunchOrderingRejectsDynamicSliceCollectiveInCommandBuffer) {
  using ::testing::HasSubstr;
  DebugOptions debug_options = GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_experimental_explicit_launch_ordering(true);

  BufferAllocation alloc(0, 1024, 0);
  ThunkSequence embedded_thunks;
  embedded_thunks.Emplace<AllReduceThunk>(
      Thunk::ThunkInfo(), AllReduceConfig{},
      std::vector<CollectiveThunk::Buffer>{});
  ThunkSequence cmd_thunks;
  cmd_thunks.Emplace<DynamicSliceFusionV2Thunk>(
      Thunk::ThunkInfo(),
      /*parameters=*/std::vector<DynamicSliceFusion::Parameter>{},
      /*results=*/std::vector<DynamicSliceFusion::Result>{},
      /*parameter_buffers=*/std::vector<BufferAllocation::Slice>{},
      /*result_buffers=*/std::vector<BufferAllocation::Slice>{},
      /*embedded_allocations=*/std::vector<BufferAllocation>{},
      std::move(embedded_thunks));

  ASSERT_OK_AND_ASSIGN(
      CommandExecutor cmd_executor,
      CommandExecutor::Create(
          CommandSequence{}, CommandExecutor::SynchronizationMode::kSerialize));
  ThunkSequence top_thunks;
  top_thunks.Emplace<CommandBufferThunk>(
      std::move(cmd_executor), Thunk::ThunkInfo(),
      /*devices_in_process=*/1,
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(),
                                        std::move(cmd_thunks)));

  GpuExecutable::Params params;
  params.executable = std::make_unique<ThunkExecutor>(std::move(top_thunks));
  params.debug_options = debug_options;
  SetDummyBufferAssignment(params);
  params.module_name = "test_dynamic_slice_collective_in_cmd_buffer";
  se::DeviceDescription device_description;
  device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()});
  device_description.set_driver_version({12, 3, 0});
  device_description.set_runtime_version({12, 3, 0});
  params.device_description = device_description;
  params.enable_debug_info_manager = false;
  params.debug_module =
      std::make_unique<HloModule>(params.module_name, HloModuleConfig());
  params.debug_module->mutable_config().set_debug_options(debug_options);

  EXPECT_THAT(GpuExecutable::Create(std::move(params)),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("command buffers")));
}

TEST_F(GpuExecutableTest,
       FromProtoPropagatesExecutionTimeoutsWithAndWithoutEmbeddedModule) {
  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));

  constexpr absl::string_view kHloText = R"hlo(
    HloModule test_module
    ENTRY comp {
      ROOT c = f32[] constant(1.0)
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> compile_time_module,
                       ParseAndReturnUnverifiedModule(kHloText));
  DebugOptions& compile_time_options =
      compile_time_module->mutable_config().mutable_debug_options();
  compile_time_options.set_xla_dump_to("/compile/dump");
  compile_time_options.set_xla_gpu_experimental_nccl_window_symmetric(true);
  compile_time_options.set_xla_gpu_execution_warn_stuck_timeout("inf");
  compile_time_options.set_xla_gpu_execution_terminate_timeout("inf");
  compile_time_options.set_xla_gpu_device_execution_warn_stuck_timeout("inf");
  compile_time_options.set_xla_gpu_device_execution_terminate_timeout("inf");
  compile_time_options.set_xla_gpu_execution_progress_tracking(0);
  compile_time_options.set_xla_gpu_executable_warn_stuck_timeout_seconds(10);
  compile_time_options.set_xla_gpu_executable_terminate_timeout_seconds(30);

  GpuExecutable::Params params;
  params.module_name = "test_module";
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  params.device_description = device_description();
  params.enable_debug_info_manager = false;
  params.debug_module = std::move(compile_time_module);
  SetDummyBufferAssignment(params);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> reference_executable,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto_with_module,
                       reference_executable->ToProto());
  ASSERT_TRUE(proto_with_module.has_hlo_module_with_config());

  // Unset load-time options preserve serialized compile-time values.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> exec_with_unset_load_options,
      GpuExecutable::FromProto(proto_with_module, device_description(),
                               "TEST_PLATFORM", DebugOptions()));
  const DebugOptions& preserved_options =
      exec_with_unset_load_options->runtime_debug_options();
  EXPECT_EQ(preserved_options.xla_dump_to(), "/compile/dump");
  EXPECT_TRUE(preserved_options.xla_gpu_experimental_nccl_window_symmetric());
  EXPECT_EQ(preserved_options.xla_gpu_execution_warn_stuck_timeout(), "inf");
  EXPECT_EQ(preserved_options.xla_gpu_execution_terminate_timeout(), "inf");
  EXPECT_EQ(preserved_options.xla_gpu_device_execution_warn_stuck_timeout(),
            "inf");
  EXPECT_EQ(preserved_options.xla_gpu_device_execution_terminate_timeout(),
            "inf");
  EXPECT_EQ(preserved_options.xla_gpu_execution_progress_tracking(), 0);
  EXPECT_EQ(preserved_options.xla_gpu_executable_warn_stuck_timeout_seconds(),
            10);
  EXPECT_EQ(preserved_options.xla_gpu_executable_terminate_timeout_seconds(),
            30);

  // Sticky-enable transitions `xla_gpu_experimental_nccl_window_symmetric` from
  // serialized `false` to load-time `true`.
  GpuExecutableProto proto_symmetric_false = proto_with_module;
  proto_symmetric_false.mutable_hlo_module_with_config()
      ->mutable_config()
      ->mutable_debug_options()
      ->set_xla_gpu_experimental_nccl_window_symmetric(false);
  DebugOptions enable_symmetric = DefaultDebugOptionsIgnoringFlags();
  enable_symmetric.set_xla_gpu_experimental_nccl_window_symmetric(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GpuExecutable> exec_with_symmetric_enabled,
      GpuExecutable::FromProto(proto_symmetric_false, device_description(),
                               "TEST_PLATFORM", enable_symmetric));
  EXPECT_TRUE(exec_with_symmetric_enabled->runtime_debug_options()
                  .xla_gpu_experimental_nccl_window_symmetric());

  GpuExecutableProto proto_with_config_only = proto_with_module;
  proto_with_config_only.mutable_hlo_module_with_config()->clear_hlo_module();

  GpuExecutableProto proto_without_module_or_config = proto_with_module;
  proto_without_module_or_config.clear_hlo_module_with_config();

  se::MockStreamExecutor executor;
  se::MockStream stream;
  const se::GpuComputeCapability& compute_capability =
      device_description().gpu_compute_capability();
  EXPECT_CALL(executor, GetPlatform()).WillRepeatedly(Return(platform));
  EXPECT_CALL(executor, device_ordinal()).WillRepeatedly(Return(0));
  EXPECT_CALL(executor, SynchronizeAllActivity()).WillRepeatedly(Return(true));
  EXPECT_CALL(executor, Activate()).WillRepeatedly([]() { return nullptr; });
  EXPECT_CALL(stream, parent()).WillRepeatedly(Return(&executor));
  EXPECT_CALL(stream, DoHostCallbackWithStatus(_))
      .WillRepeatedly([](absl::AnyInvocable<absl::Status() &&> callback) {
        return std::move(callback)();
      });
  if (const se::CudaComputeCapability* cuda_cc =
          compute_capability.cuda_compute_capability()) {
    EXPECT_CALL(stream, GetCudaComputeCapability())
        .WillRepeatedly(Return(*cuda_cc));
  }
  if (const se::RocmComputeCapability* rocm_cc =
          compute_capability.rocm_compute_capability()) {
    EXPECT_CALL(stream, GetRocmComputeCapability())
        .WillRepeatedly(Return(*rocm_cc));
  }
  if (const se::OneAPIComputeCapability* oneapi_cc =
          compute_capability.oneapi_compute_capability()) {
    EXPECT_CALL(stream, GetOneAPIComputeCapability())
        .WillRepeatedly(Return(*oneapi_cc));
  }

  DeviceAssignment device_assn(/*replica_count=*/1, /*computation_count=*/1);
  device_assn.FillIota(0);
  LoopbackCollectives loopback_collectives;
  GpuExecutableRunOptions gpu_opts;
  gpu_opts.set_collectives(&loopback_collectives);
  FakeDeviceAddressAllocator allocator(platform);

  auto execute_with_options =
      [&](const GpuExecutableProto& proto,
          const DebugOptions& load_time_options) -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<GpuExecutable> exec,
        GpuExecutable::FromProto(proto, device_description(), "TEST_PLATFORM",
                                 load_time_options));
    const DebugOptions& exec_runtime_options = exec->runtime_debug_options();
    EXPECT_EQ(exec_runtime_options.xla_dump_to(),
              load_time_options.xla_dump_to());
    EXPECT_EQ(exec_runtime_options.xla_gpu_execution_warn_stuck_timeout(),
              load_time_options.xla_gpu_execution_warn_stuck_timeout());
    EXPECT_EQ(exec_runtime_options.xla_gpu_execution_terminate_timeout(),
              load_time_options.xla_gpu_execution_terminate_timeout());
    EXPECT_EQ(
        exec_runtime_options.xla_gpu_device_execution_warn_stuck_timeout(),
        load_time_options.xla_gpu_device_execution_warn_stuck_timeout());
    EXPECT_EQ(exec_runtime_options.xla_gpu_device_execution_terminate_timeout(),
              load_time_options.xla_gpu_device_execution_terminate_timeout());
    EXPECT_EQ(exec_runtime_options.xla_gpu_execution_progress_tracking(),
              load_time_options.xla_gpu_execution_progress_tracking());
    EXPECT_EQ(
        exec_runtime_options.xla_gpu_executable_warn_stuck_timeout_seconds(),
        load_time_options.xla_gpu_executable_warn_stuck_timeout_seconds());
    EXPECT_EQ(
        exec_runtime_options.xla_gpu_executable_terminate_timeout_seconds(),
        load_time_options.xla_gpu_executable_terminate_timeout_seconds());

    if (proto.has_hlo_module_with_config()) {
      EXPECT_TRUE(
          exec_runtime_options.xla_gpu_experimental_nccl_window_symmetric());
      if (proto.hlo_module_with_config().has_hlo_module()) {
        EXPECT_TRUE(exec->has_module());
        EXPECT_THAT(exec_runtime_options,
                    EqualsProto(exec->module_config().debug_options()));
      } else {
        EXPECT_FALSE(exec->has_module());
      }
    } else {
      EXPECT_FALSE(exec->has_module());
    }

    ExecutableRunOptions exec_run_options;
    exec_run_options.set_stream(&stream);
    exec_run_options.set_allocator(&allocator);
    exec_run_options.set_device_assignment(&device_assn);
    exec_run_options.set_gpu_executable_run_options(&gpu_opts);
    exec_run_options.set_run_id(RunId(1));
    ServiceExecutableRunOptions run_opts(exec_run_options);
    return exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{})
        .status();
  };

  struct ProtoVariant {
    absl::string_view label;
    const GpuExecutableProto* proto;
  };
  for (const ProtoVariant& variant :
       {ProtoVariant{"with_module", &proto_with_module},
        ProtoVariant{"with_config_only", &proto_with_config_only},
        ProtoVariant{"without_module_or_config",
                     &proto_without_module_or_config}}) {
    SCOPED_TRACE(variant.label);
    DebugOptions valid_options = DefaultDebugOptionsIgnoringFlags();
    valid_options.set_xla_dump_to("/serve/dump");
    valid_options.set_xla_gpu_experimental_nccl_window_symmetric(false);
    valid_options.set_xla_gpu_execution_warn_stuck_timeout("150s");
    valid_options.set_xla_gpu_execution_terminate_timeout("300s");
    valid_options.set_xla_gpu_device_execution_warn_stuck_timeout("450s");
    valid_options.set_xla_gpu_device_execution_terminate_timeout("600s");
    valid_options.set_xla_gpu_execution_progress_tracking(5);
    valid_options.set_xla_gpu_executable_warn_stuck_timeout_seconds(15);
    valid_options.set_xla_gpu_executable_terminate_timeout_seconds(45);
    EXPECT_THAT(execute_with_options(*variant.proto, valid_options),
                absl_testing::IsOk());

    DebugOptions invalid_host_warn_options = valid_options;
    invalid_host_warn_options.set_xla_gpu_execution_warn_stuck_timeout(
        "not_a_duration");
    EXPECT_THAT(
        execute_with_options(*variant.proto, invalid_host_warn_options),
        absl_testing::StatusIs(
            absl::StatusCode::kInternal,
            HasSubstr(
                "Failed to parse non-negative XLA host execution warn stuck "
                "timeout")));

    DebugOptions invalid_host_timeout_options = valid_options;
    invalid_host_timeout_options.set_xla_gpu_execution_terminate_timeout(
        "not_a_duration");
    EXPECT_THAT(
        execute_with_options(*variant.proto, invalid_host_timeout_options),
        absl_testing::StatusIs(
            absl::StatusCode::kInternal,
            HasSubstr(
                "Failed to parse non-negative XLA host execution terminate "
                "timeout")));

    DebugOptions invalid_device_warn_options = valid_options;
    invalid_device_warn_options.set_xla_gpu_device_execution_warn_stuck_timeout(
        "not_a_duration");
    EXPECT_THAT(
        execute_with_options(*variant.proto, invalid_device_warn_options),
        absl_testing::StatusIs(
            absl::StatusCode::kInternal,
            HasSubstr(
                "Failed to parse non-negative XLA device execution warn stuck "
                "timeout")));

    DebugOptions invalid_device_timeout_options = valid_options;
    invalid_device_timeout_options
        .set_xla_gpu_device_execution_terminate_timeout("not_a_duration");
    EXPECT_THAT(
        execute_with_options(*variant.proto, invalid_device_timeout_options),
        absl_testing::StatusIs(
            absl::StatusCode::kInternal,
            HasSubstr(
                "Failed to parse non-negative XLA device execution terminate "
                "timeout")));
  }
}

TEST_F(GpuExecutableTest,
       FromProtoValidatesDeviceIdentityAcrossFeatureExtensions) {
  auto make_cuda_device = [](se::CudaComputeCapability cc) {
    se::DeviceDescription desc;
    desc.set_gpu_compute_capability(se::GpuComputeCapability(cc));
    desc.set_driver_version({12, 8, 0});
    desc.set_runtime_version({12, 8, 0});
    return desc;
  };

  // Serialize an executable targeting sm_100f on a legacy sm_100a device.
  se::DeviceDescription dev_100_legacy_accel =
      make_cuda_device(se::CudaComputeCapability::B200Accelerated());
  se::DeviceDescription dev_100_plain =
      make_cuda_device(se::CudaComputeCapability(10, 0));
  se::DeviceDescription dev_103 =
      make_cuda_device(se::CudaComputeCapability(10, 3));
  se::DeviceDescription dev_90 =
      make_cuda_device(se::CudaComputeCapability::Hopper());

  GpuExecutable::Params params;
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  params.device_description = dev_100_legacy_accel;
  params.target_compute_capability = se::TargetGpuComputeCapability(
      se::TargetCudaComputeCapability::BlackwellFamily());
  params.module_name = "blackwell_family_target";
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                       GpuExecutable::Create(std::move(params)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto, exec->ToProto());
  EXPECT_THAT(
      se::TargetGpuComputeCapability::FromProto(proto.gpu_compute_capability()),
      absl_testing::IsOkAndHolds(se::TargetGpuComputeCapability(
          se::TargetCudaComputeCapability::BlackwellFamily())));

  // Exact (major, minor) devices match regardless of legacy feature_extension.
  EXPECT_THAT(GpuExecutable::FromProto(proto, dev_100_plain, "CUDA",
                                       GetDebugOptionsFromFlags()),
              absl_testing::IsOk());
  EXPECT_THAT(GpuExecutable::FromProto(proto, dev_100_legacy_accel, "CUDA",
                                       GetDebugOptionsFromFlags()),
              absl_testing::IsOk());

  // Different minor, different major, or different vendor must be rejected.
  EXPECT_THAT(GpuExecutable::FromProto(proto, dev_103, "CUDA",
                                       GetDebugOptionsFromFlags()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(GpuExecutable::FromProto(proto, dev_90, "CUDA",
                                       GetDebugOptionsFromFlags()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  se::DeviceDescription rocm_dev;
  rocm_dev.set_gpu_compute_capability(
      se::GpuComputeCapability(se::RocmComputeCapability("gfx942")));
  EXPECT_THAT(GpuExecutable::FromProto(proto, rocm_dev, "ROCM",
                                       GetDebugOptionsFromFlags()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Verify SM 12.0 (rtx6000pro-style kNone target) loads on both 12.0 and
  // legacy 12.0a devices, while rejecting 12.1.
  se::DeviceDescription dev_120_legacy_accel =
      make_cuda_device(se::CudaComputeCapability(
          12, 0,
          se::CudaComputeCapability::FeatureExtension::kAcceleratedFeatures));
  se::DeviceDescription dev_120_plain =
      make_cuda_device(se::CudaComputeCapability(12, 0));
  se::DeviceDescription dev_121 =
      make_cuda_device(se::CudaComputeCapability(12, 1));

  GpuExecutable::Params params_120;
  params_120.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  params_120.device_description = dev_120_legacy_accel;
  params_120.target_compute_capability = se::TargetGpuComputeCapability(
      se::TargetCudaComputeCapability::Create<12, 0>());
  params_120.module_name = "sm120_base_target";
  params_120.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params_120);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec_120,
                       GpuExecutable::Create(std::move(params_120)));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto_120, exec_120->ToProto());
  EXPECT_THAT(GpuExecutable::FromProto(proto_120, dev_120_plain, "CUDA",
                                       GetDebugOptionsFromFlags()),
              absl_testing::IsOk());
  EXPECT_THAT(GpuExecutable::FromProto(proto_120, dev_120_legacy_accel, "CUDA",
                                       GetDebugOptionsFromFlags()),
              absl_testing::IsOk());
  EXPECT_THAT(GpuExecutable::FromProto(proto_120, dev_121, "CUDA",
                                       GetDebugOptionsFromFlags()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(GpuExecutableTest, ExecuteChecksDeviceIdentityAcrossFeatureExtensions) {
  if (!device_description().gpu_compute_capability().IsCuda()) {
    GTEST_SKIP() << "CUDA-specific compute capability test.";
  }
  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));

  se::DeviceDescription dev_100;
  dev_100.set_gpu_compute_capability(
      se::GpuComputeCapability(se::CudaComputeCapability(10, 0)));

  GpuExecutable::Params params;
  params.module_name = "execute_cc_check";
  params.executable = std::make_unique<ThunkExecutor>(ThunkSequence{});
  params.device_description = dev_100;
  params.target_compute_capability = se::TargetGpuComputeCapability(
      se::TargetCudaComputeCapability::BlackwellFamily());
  params.enable_debug_info_manager = false;
  SetDummyBufferAssignment(params);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<GpuExecutable> exec,
                       GpuExecutable::Create(std::move(params)));

  auto run_on_cc = [&](se::CudaComputeCapability stream_cc) {
    se::MockStreamExecutor executor;
    se::MockStream stream;
    SetUpMockStream(platform, se::GpuComputeCapability(stream_cc), executor,
                    stream);
    FakeDeviceAddressAllocator allocator(platform);
    DeviceAssignment device_assn(/*replica_count=*/1, /*computation_count=*/1);
    device_assn(0, 0) = 0;
    ExecutableRunOptions exec_run_options;
    exec_run_options.set_stream(&stream);
    exec_run_options.set_allocator(&allocator);
    exec_run_options.set_device_assignment(&device_assn);
    exec_run_options.set_run_id(RunId(1));
    ServiceExecutableRunOptions run_opts(exec_run_options);
    return exec->ExecuteAsyncOnStream(&run_opts, std::vector<ExecutionInput>{});
  };

  EXPECT_THAT(run_on_cc(se::CudaComputeCapability(10, 0)),
              absl_testing::IsOk());
  EXPECT_THAT(run_on_cc(se::CudaComputeCapability::B200Accelerated()),
              absl_testing::IsOk());
  EXPECT_THAT(run_on_cc(se::CudaComputeCapability(10, 3)),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(run_on_cc(se::CudaComputeCapability::Hopper()),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
}
int64_t BufferSizeBytes(const BufferValue& buffer) {
  return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
}

}  // namespace
}  // namespace xla::gpu
