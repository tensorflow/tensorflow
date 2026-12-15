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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/ffi/ffi.h"
#include "xla/backends/gpu/runtime/async_execution.h"
#include "xla/backends/gpu/runtime/async_thunk.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/command_buffer_cmd_emitter.h"
#include "xla/backends/gpu/runtime/command_buffer_requests.h"
#include "xla/backends/gpu/runtime/command_buffer_thunk.h"
#include "xla/backends/gpu/runtime/command_executor.h"
#include "xla/backends/gpu/runtime/custom_call_thunk.h"
#include "xla/backends/gpu/runtime/device_to_device_copy_thunk.h"
#include "xla/backends/gpu/runtime/execution_stream_id.h"
#include "xla/backends/gpu/runtime/ffi_kernel_registry.h"
#include "xla/backends/gpu/runtime/kernel_thunk.h"
#include "xla/backends/gpu/runtime/memset_thunk.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/backends/gpu/runtime/thunk_id.h"
#include "xla/ffi/ffi.h"
#include "xla/runtime/buffer_use.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/platform_util.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/cuda/cuda_stream.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_test_kernels_fatbin.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using MemoryAccess = BufferUse::MemoryAccess;
using LocalitySynchronizationMode = CommandExecutor::SynchronizationMode;

se::StreamExecutor* GpuExecutor() {
  absl::StatusOr<std::string> name = PlatformUtil::CanonicalPlatformName("gpu");
  CHECK_OK(name);
  absl::StatusOr<se::Platform*> platform =
      se::PlatformManager::PlatformWithName(absl::AsciiStrToUpper(*name));
  CHECK_OK(platform);
  absl::StatusOr<se::StreamExecutor*> executor =
      (*platform)->ExecutorForDevice(0);
  CHECK_OK(executor);
  return *executor;
}

struct OwningExecutableSource {
  std::string text;
  std::vector<uint8_t> binary;

  explicit operator Thunk::ExecutableSource() const { return {text, binary}; }
};

absl::StatusOr<OwningExecutableSource> ExecutableSource() {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<uint8_t> fatbin,
      se::gpu::GetGpuTestKernelsFatbin(GpuExecutor()->GetPlatform()->Name()));
  return OwningExecutableSource{/*text=*/{}, /*binary=*/fatbin};
}

class LocalityFfiInvocationState {
 public:
  void Reset() {
    absl::MutexLock lock(mu_);
    invocation_count_ = 0;
    green_contexts_.clear();
  }

  void Record(const void* green_context) {
    absl::MutexLock lock(mu_);
    ++invocation_count_;
    green_contexts_.push_back(green_context);
  }

  std::vector<const void*> green_contexts() const {
    absl::MutexLock lock(mu_);
    return green_contexts_;
  }

  int invocation_count() const {
    absl::MutexLock lock(mu_);
    return invocation_count_;
  }

 private:
  mutable absl::Mutex mu_;
  int invocation_count_ ABSL_GUARDED_BY(mu_) = 0;
  std::vector<const void*> green_contexts_ ABSL_GUARDED_BY(mu_);
};

LocalityFfiInvocationState& GetLocalityFfiInvocationState() {
  static auto* state = new LocalityFfiInvocationState;
  return *state;
}

absl::Status LocalityFfiMemcpy(se::Stream* stream, ffi::AnyBuffer source,
                               ffi::Result<ffi::AnyBuffer> destination) {
  auto* cuda_stream = dynamic_cast<se::gpu::CudaStream*>(stream);
  if (cuda_stream == nullptr) {
    return absl::FailedPreconditionError(
        "Locality FFI handler requires a CUDA stream");
  }
  GetLocalityFfiInvocationState().Record(cuda_stream->green_context());

  se::DeviceAddressBase source_memory = source.device_memory();
  se::DeviceAddressBase destination_memory = destination->device_memory();
  return stream->MemcpyD2D(&destination_memory, source_memory,
                           source_memory.size());
}

XLA_FFI_DEFINE_HANDLER(kLocalityFfiMemcpy, LocalityFfiMemcpy,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::AnyBuffer>()
                           .Ret<ffi::AnyBuffer>(),
                       {ffi::Traits::kCmdBufferCompatible});

constexpr absl::string_view kLocalityFfiMemcpyName =
    "__xla_test$$locality_command_buffer_memcpy";

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kLocalityFfiMemcpyName, "CUDA",
                         kLocalityFfiMemcpy);

absl::StatusOr<std::unique_ptr<CustomCallThunk>>
CreateLocalityFfiMemcpyCustomCall(se::StreamExecutor* executor,
                                  const BufferAllocation& source_allocation,
                                  const BufferAllocation& result_allocation,
                                  int64_t byte_length) {
  ShapedSlice source{
      BufferAllocation::Slice(&source_allocation, 0, byte_length),
      ShapeUtil::MakeShape(U8, {byte_length})};
  ShapedSlice result{
      BufferAllocation::Slice(&result_allocation, 0, byte_length),
      ShapeUtil::MakeShape(U8, {byte_length})};
  return CustomCallThunk::Create(
      Thunk::ThunkInfo(), std::string(kLocalityFfiMemcpyName),
      /*operands=*/{source},
      /*results=*/{result}, /*attributes=*/{},
      /*called_computation=*/nullptr,
      /*platform_name=*/executor->GetPlatform()->Name(),
      executor->GetDeviceDescription().gpu_compute_capability());
}

class CommandBufferThunkLocalityTest
    : public testing::TestWithParam<LocalitySynchronizationMode> {};

std::string LocalitySynchronizationModeName(
    const testing::TestParamInfo<LocalitySynchronizationMode>& info) {
  switch (info.param) {
    case LocalitySynchronizationMode::kConcurrent:
      return "Concurrent";
    case LocalitySynchronizationMode::kLHS:
      return "Lhs";
    case LocalitySynchronizationMode::kSerialize:
      return "Serialize";
    case LocalitySynchronizationMode::kConcurrentRegions:
      return "ConcurrentRegions";
  }
  return "Unknown";
}

TEST_P(CommandBufferThunkLocalityTest,
       ChildrenExecuteWithPrimaryDependenciesAndAddressUpdate) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  const se::DeviceDescription& device = stream_executor->GetDeviceDescription();
  if (device.locality_domain_count() < 2) {
    GTEST_SKIP() << "Requires at least two usable locality domains";
  }
  absl::StatusOr<std::unique_ptr<se::CommandBuffer>> command_buffer =
      stream_executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary);
  if (!command_buffer.ok()) {
    GTEST_SKIP() << "Command buffers unavailable: " << command_buffer.status();
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> primary,
                       stream_executor->CreateStream());
  std::array<std::unique_ptr<se::Stream>, 2> locality_streams;
  for (int domain = 0; domain < static_cast<int>(locality_streams.size());
       ++domain) {
    absl::StatusOr<std::unique_ptr<se::Stream>> stream =
        stream_executor->CreateStreamInLocalityDomain(domain);
    if (!stream.ok()) {
      GTEST_SKIP() << "Locality domain " << domain
                   << " is unusable: " << stream.status();
    }
    locality_streams[domain] = std::move(*stream);
  }

  constexpr int64_t kLength = 4;
  constexpr int64_t kBytes = kLength * sizeof(int32_t);
  Shape shape = ShapeUtil::MakeShape(S32, {kLength});
  BufferAllocation source_alloc(/*index=*/0, kBytes, /*color=*/0);
  BufferAllocation output0_alloc(/*index=*/1, kBytes, /*color=*/0);
  BufferAllocation output1_alloc(/*index=*/2, kBytes, /*color=*/0);
  BufferAllocation result_alloc(/*index=*/3, kBytes, /*color=*/0);
  BufferAllocation::Slice source_slice(&source_alloc, /*offset=*/0, kBytes);
  BufferAllocation::Slice output0_slice(&output0_alloc, /*offset=*/0, kBytes);
  BufferAllocation::Slice output1_slice(&output1_alloc, /*offset=*/0, kBytes);
  BufferAllocation::Slice result_slice(&result_alloc, /*offset=*/0, kBytes);
  auto kernel = [&](BufferAllocation::Slice lhs, BufferAllocation::Slice rhs,
                    BufferAllocation::Slice output) {
    std::vector<ShapedSlice> args = {
        {lhs, shape}, {rhs, shape}, {output, shape}};
    std::array<MemoryAccess, 3> access = {
        MemoryAccess::kRead, MemoryAccess::kRead, MemoryAccess::kWrite};
    return KernelThunk::MakeKernelThunk("AddI32", args, access,
                                        LaunchDimensions(1, kLength),
                                        /*shmem_bytes=*/0,
                                        /*devices_per_host=*/1);
  };
  auto thunk_info = [](int64_t id, absl::string_view annotation) {
    Thunk::ThunkInfo info;
    info.thunk_id = ThunkId(id);
    info.profile_annotation = annotation;
    return info;
  };

  ThunkSequence thunks;
  thunks.Emplace<Memset32BitValueThunk>(thunk_info(1, "primary"),
                                        /*value=*/7, source_slice);
  ThunkSequence nested0;
  nested0.push_back(kernel(source_slice, source_slice, output0_slice));
  auto start0 = std::make_unique<AsyncStartThunk>(
      thunk_info(2, "ld0"), LocalityDomainStreamId(0), std::move(nested0),
      /*devices_per_host=*/1);
  std::shared_ptr<AsyncExecution> execution0 = start0->async_execution();
  thunks.push_back(std::move(start0));
  ThunkSequence nested1;
  nested1.push_back(kernel(source_slice, source_slice, output1_slice));
  auto start1 = std::make_unique<AsyncStartThunk>(
      thunk_info(3, "ld1"), LocalityDomainStreamId(1), std::move(nested1),
      /*devices_per_host=*/1);
  std::shared_ptr<AsyncExecution> execution1 = start1->async_execution();
  thunks.push_back(std::move(start1));
  thunks.Emplace<AsyncDoneThunk>(thunk_info(4, "done0"), execution0);
  thunks.Emplace<AsyncDoneThunk>(thunk_info(5, "done1"), execution1);
  thunks.push_back(kernel(output0_slice, output1_slice, result_slice));

  ConvertToCommandsOptions options;
  options.synchronization_mode = GetParam();
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  CommandBufferThunk thunk(
      std::move(commands), Thunk::ThunkInfo(), /*devices_in_process=*/1,
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(), std::move(thunks)));

  ASSERT_OK_AND_ASSIGN(OwningExecutableSource source, ExecutableSource());
  se::StreamExecutorAddressAllocator allocator(stream_executor);
  se::DeviceAddress<int32_t> input =
      stream_executor->AllocateArray<int32_t>(kLength);
  se::DeviceAddress<int32_t> output0 =
      stream_executor->AllocateArray<int32_t>(kLength);
  se::DeviceAddress<int32_t> output1 =
      stream_executor->AllocateArray<int32_t>(kLength);
  se::DeviceAddress<int32_t> result =
      stream_executor->AllocateArray<int32_t>(kLength);
  ASSERT_OK(primary->MemZero(&input, kBytes));
  ASSERT_OK(primary->MemZero(&output0, kBytes));
  ASSERT_OK(primary->MemZero(&output1, kBytes));
  ASSERT_OK(primary->MemZero(&result, kBytes));

  BufferAllocations allocations({input, output0, output1, result},
                                stream_executor->device_ordinal(), &allocator);
  std::vector<BufferAllocation::Index> persistent_alloc_indices;
  absl::flat_hash_map<LocalityDomainStreamId, se::Stream*> locality_map = {
      {LocalityDomainStreamId(0), locality_streams[0].get()},
      {LocalityDomainStreamId(1), locality_streams[1].get()}};
  Thunk::ExecutionScopedState execution_state;
  CommandBufferRequests command_buffer_requests;
  FfiKernelRegistry ffi_kernel_registry(/*num_devices=*/1);
  Thunk::InitializeParams initialize_params(&command_buffer_requests,
                                            &ffi_kernel_registry);
  initialize_params.executor = stream_executor;
  initialize_params.src = static_cast<Thunk::ExecutableSource>(source);
  initialize_params.buffer_allocations = &allocations;
  initialize_params.stream = primary.get();
  initialize_params.command_buffer_trace_stream = primary.get();
  initialize_params.execution_scoped_state = &execution_state;
  initialize_params.persistent_alloc_indices =
      absl::MakeConstSpan(persistent_alloc_indices);
  initialize_params.locality_domain_streams = locality_map;
  ASSERT_OK(thunk.Initialize(initialize_params));

  ServiceExecutableRunOptions run_options;
  Thunk::ExecuteParams params = Thunk::ExecuteParams::Create(
      run_options, allocations, primary.get(), primary.get(), nullptr, nullptr,
      nullptr, /*additional_compute_streams=*/{}, &execution_state,
      absl::MakeConstSpan(persistent_alloc_indices), locality_map);
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(primary->BlockHostUntilDone());

  std::vector<int32_t> host_result(kLength, 0);
  ASSERT_OK(primary->Memcpy(host_result.data(), result, kBytes));
  EXPECT_EQ(host_result, std::vector<int32_t>(kLength, 28));

  se::DeviceAddress<int32_t> updated_input =
      stream_executor->AllocateArray<int32_t>(kLength);
  se::DeviceAddress<int32_t> updated_output0 =
      stream_executor->AllocateArray<int32_t>(kLength);
  se::DeviceAddress<int32_t> updated_output1 =
      stream_executor->AllocateArray<int32_t>(kLength);
  se::DeviceAddress<int32_t> updated_result =
      stream_executor->AllocateArray<int32_t>(kLength);
  ASSERT_OK(primary->MemZero(&updated_input, kBytes));
  ASSERT_OK(primary->MemZero(&updated_output0, kBytes));
  ASSERT_OK(primary->MemZero(&updated_output1, kBytes));
  ASSERT_OK(primary->MemZero(&updated_result, kBytes));
  allocations = BufferAllocations(
      {updated_input, updated_output0, updated_output1, updated_result},
      stream_executor->device_ordinal(), &allocator);

  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(primary->BlockHostUntilDone());
  std::fill(host_result.begin(), host_result.end(), 0);
  ASSERT_OK(primary->Memcpy(host_result.data(), updated_result, kBytes));
  EXPECT_EQ(host_result, std::vector<int32_t>(kLength, 28));
}

INSTANTIATE_TEST_SUITE_P(
    SchedulingModes, CommandBufferThunkLocalityTest,
    testing::Values(LocalitySynchronizationMode::kConcurrent,
                    LocalitySynchronizationMode::kLHS,
                    LocalitySynchronizationMode::kSerialize),
    LocalitySynchronizationModeName);

TEST(CommandBufferThunkLocalityDomainTest,
     CompatibleFfiCapturesAndReplaysInLocalityDomain) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  const se::DeviceDescription& device = stream_executor->GetDeviceDescription();
  constexpr int kLocalityDomain = 1;
  if (device.locality_domain_count() <= kLocalityDomain) {
    GTEST_SKIP() << "Requires at least two usable locality domains";
  }

  absl::StatusOr<std::unique_ptr<se::CommandBuffer>> command_buffer =
      stream_executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary);
  if (!command_buffer.ok()) {
    GTEST_SKIP() << "Command buffers unavailable: " << command_buffer.status();
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> primary,
                       stream_executor->CreateStream());
  absl::StatusOr<std::unique_ptr<se::Stream>> locality_stream =
      stream_executor->CreateStreamInLocalityDomain(kLocalityDomain);
  if (!locality_stream.ok()) {
    GTEST_SKIP() << "Locality domain " << kLocalityDomain
                 << " is unusable: " << locality_stream.status();
  }
  auto* cuda_locality_stream =
      dynamic_cast<se::gpu::CudaStream*>(locality_stream->get());
  ASSERT_NE(cuda_locality_stream, nullptr);
  const void* expected_green_context = cuda_locality_stream->green_context();
  ASSERT_NE(expected_green_context, nullptr);

  constexpr int64_t kLength = 4;
  constexpr int64_t kBytes = kLength * sizeof(int32_t);
  Shape byte_shape = ShapeUtil::MakeShape(U8, {kBytes});
  BufferAllocation source_allocation(/*index=*/0, kBytes, /*color=*/0);
  BufferAllocation locality_result_allocation(/*index=*/1, kBytes,
                                              /*color=*/0);
  BufferAllocation visible_result_allocation(/*index=*/2, kBytes,
                                             /*color=*/0);
  BufferAllocation::Slice locality_result_slice(&locality_result_allocation,
                                                /*offset=*/0, kBytes);
  BufferAllocation::Slice visible_result_slice(&visible_result_allocation,
                                               /*offset=*/0, kBytes);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> custom_call,
      CreateLocalityFfiMemcpyCustomCall(stream_executor, source_allocation,
                                        locality_result_allocation, kBytes));

  auto thunk_info = [](int64_t id, absl::string_view annotation) {
    Thunk::ThunkInfo info;
    info.thunk_id = ThunkId(id);
    info.profile_annotation = annotation;
    return info;
  };
  ThunkSequence locality_body;
  locality_body.push_back(std::move(custom_call));
  auto start = std::make_unique<AsyncStartThunk>(
      thunk_info(100, "locality_ffi"), LocalityDomainStreamId(kLocalityDomain),
      std::move(locality_body), /*devices_per_host=*/1);
  std::shared_ptr<AsyncExecution> async_execution = start->async_execution();

  ThunkSequence thunks;
  thunks.push_back(std::move(start));
  thunks.Emplace<AsyncDoneThunk>(thunk_info(101, "locality_ffi_done"),
                                 async_execution);
  thunks.Emplace<DeviceToDeviceCopyThunk>(
      thunk_info(102, "make_locality_result_visible"),
      ShapedSlice{locality_result_slice, byte_shape},
      ShapedSlice{visible_result_slice, byte_shape}, kBytes);

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrent;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));
  ASSERT_TRUE(commands.requires_warmup(/*command_buffer_requests=*/{}));
  CommandBufferThunk thunk(
      std::move(commands), Thunk::ThunkInfo(), /*devices_in_process=*/1,
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(), std::move(thunks)));

  se::StreamExecutorAddressAllocator allocator(stream_executor);
  se::DeviceAddress<int32_t> source =
      stream_executor->AllocateArray<int32_t>(kLength);
  se::DeviceAddress<int32_t> locality_result =
      stream_executor->AllocateArray<int32_t>(kLength);
  se::DeviceAddress<int32_t> visible_result =
      stream_executor->AllocateArray<int32_t>(kLength);
  std::vector<int32_t> expected = {3, 5, 7, 11};
  ASSERT_OK(primary->Memcpy(&source, expected.data(), kBytes));
  ASSERT_OK(primary->MemZero(&locality_result, kBytes));
  ASSERT_OK(primary->MemZero(&visible_result, kBytes));

  BufferAllocations allocations({source, locality_result, visible_result},
                                stream_executor->device_ordinal(), &allocator);
  std::vector<BufferAllocation::Index> persistent_alloc_indices;
  absl::flat_hash_map<LocalityDomainStreamId, se::Stream*> locality_map = {
      {LocalityDomainStreamId(kLocalityDomain), locality_stream->get()}};
  Thunk::ExecutionScopedState execution_state;
  LocalityFfiInvocationState& invocation_state =
      GetLocalityFfiInvocationState();
  invocation_state.Reset();
  CommandBufferRequests command_buffer_requests;
  FfiKernelRegistry ffi_kernel_registry(/*num_devices=*/1);
  Thunk::InitializeParams initialize_params(&command_buffer_requests,
                                            &ffi_kernel_registry);
  initialize_params.executor = stream_executor;
  initialize_params.buffer_allocations = &allocations;
  initialize_params.stream = primary.get();
  initialize_params.command_buffer_trace_stream = primary.get();
  initialize_params.execution_scoped_state = &execution_state;
  initialize_params.persistent_alloc_indices =
      absl::MakeConstSpan(persistent_alloc_indices);
  initialize_params.locality_domain_streams = locality_map;
  ASSERT_OK(thunk.Initialize(initialize_params));
  EXPECT_EQ(invocation_state.invocation_count(), 0);

  ServiceExecutableRunOptions run_options;
  Thunk::ExecuteParams params = Thunk::ExecuteParams::Create(
      run_options, allocations, primary.get(), primary.get(), nullptr, nullptr,
      nullptr, /*additional_compute_streams=*/{}, &execution_state,
      absl::MakeConstSpan(persistent_alloc_indices), locality_map);
  auto read_result = [&]() -> absl::StatusOr<std::vector<int32_t>> {
    std::vector<int32_t> result(kLength, 0);
    ABSL_RETURN_IF_ERROR(primary->Memcpy(result.data(), visible_result, kBytes));
    return result;
  };

  // First execution is the required eager warmup.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(primary->BlockHostUntilDone());
  ASSERT_OK_AND_ASSIGN(std::vector<int32_t> warmup_result, read_result());
  EXPECT_EQ(warmup_result, expected);
  EXPECT_EQ(invocation_state.invocation_count(), 1);
  EXPECT_THAT(invocation_state.green_contexts(),
              testing::ElementsAre(expected_green_context));

  // Second execution invokes the handler while capturing the locality child
  // graph, then submits the newly recorded parent graph.
  ASSERT_OK(primary->MemZero(&locality_result, kBytes));
  ASSERT_OK(primary->MemZero(&visible_result, kBytes));
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(primary->BlockHostUntilDone());
  ASSERT_OK_AND_ASSIGN(std::vector<int32_t> captured_result, read_result());
  EXPECT_EQ(captured_result, expected);
  EXPECT_EQ(invocation_state.invocation_count(), 2);
  EXPECT_THAT(
      invocation_state.green_contexts(),
      testing::ElementsAre(expected_green_context, expected_green_context));

  // Replaying with unchanged allocation addresses must execute captured device
  // work without invoking the host FFI handler again.
  ASSERT_OK(primary->MemZero(&locality_result, kBytes));
  ASSERT_OK(primary->MemZero(&visible_result, kBytes));
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(primary->BlockHostUntilDone());
  ASSERT_OK_AND_ASSIGN(std::vector<int32_t> replay_result, read_result());
  EXPECT_EQ(replay_result, expected);
  EXPECT_EQ(invocation_state.invocation_count(), 2);
  EXPECT_THAT(
      invocation_state.green_contexts(),
      testing::ElementsAre(expected_green_context, expected_green_context));
}

TEST(CommandBufferThunkLocalityDomainTest,
     LocalityDomainCaptureDoesNotRecordProgressTrackerEvents) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  const se::DeviceDescription& device = stream_executor->GetDeviceDescription();
  constexpr int kLocalityDomain = 0;
  if (std::min({device.driver_version(), device.runtime_version(),
                device.compile_time_toolkit_version()}) <
      se::SemanticVersion{13, 4, 0}) {
    GTEST_SKIP() << "Requires CUDA toolkit and driver 13.4 or newer";
  }
  if (device.locality_domain_count() <= kLocalityDomain) {
    GTEST_SKIP() << "Requires at least one locality domain";
  }
  absl::StatusOr<std::unique_ptr<se::CommandBuffer>> probe_cb =
      stream_executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary);
  if (!probe_cb.ok()) {
    GTEST_SKIP() << "Command buffers unavailable: " << probe_cb.status();
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> primary,
                       stream_executor->CreateStream());
  absl::StatusOr<std::unique_ptr<se::Stream>> locality_stream =
      stream_executor->CreateStreamInLocalityDomain(kLocalityDomain);
  if (!locality_stream.ok()) {
    GTEST_SKIP() << "Locality domain " << kLocalityDomain
                 << " is unusable: " << locality_stream.status();
  }

  constexpr int64_t kLength = 4;
  constexpr int64_t kBytes = kLength * sizeof(int32_t);
  Shape byte_shape = ShapeUtil::MakeShape(S32, {kLength});
  BufferAllocation source_allocation(/*index=*/0, kBytes, /*color=*/0);
  BufferAllocation dest_allocation(/*index=*/1, kBytes, /*color=*/0);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> custom_call,
      CreateLocalityFfiMemcpyCustomCall(stream_executor, source_allocation,
                                        dest_allocation, kBytes));

  auto thunk_info = [](int64_t id, absl::string_view annotation) {
    Thunk::ThunkInfo info;
    info.thunk_id = ThunkId(id);
    info.profile_annotation = annotation;
    return info;
  };
  ThunkSequence locality_body;
  locality_body.push_back(std::move(custom_call));
  auto start = std::make_unique<AsyncStartThunk>(
      thunk_info(200, "locality_ffi"), LocalityDomainStreamId(kLocalityDomain),
      std::move(locality_body), /*devices_per_host=*/1);
  std::shared_ptr<AsyncExecution> async_execution = start->async_execution();

  ThunkSequence thunks;
  thunks.push_back(std::move(start));
  thunks.Emplace<AsyncDoneThunk>(thunk_info(201, "locality_ffi_done"),
                                 async_execution);

  ConvertToCommandsOptions options;
  options.synchronization_mode =
      CommandExecutor::SynchronizationMode::kConcurrent;
  ASSERT_OK_AND_ASSIGN(CommandExecutor commands,
                       ConvertToCommands(thunks, options));

  ThunkSequence top_level;
  top_level.Emplace<CommandBufferThunk>(
      std::move(commands), thunk_info(202, "command_buffer"),
      /*devices_in_process=*/1,
      std::make_unique<SequentialThunk>(thunk_info(203, "fallback"),
                                        std::move(thunks)));
  ThunkExecutor thunk_executor(std::move(top_level));

  se::StreamExecutorAddressAllocator allocator(stream_executor);
  se::DeviceAddress<int32_t> source =
      stream_executor->AllocateArray<int32_t>(kLength);
  se::DeviceAddress<int32_t> dest =
      stream_executor->AllocateArray<int32_t>(kLength);
  std::vector<int32_t> expected = {1, 2, 3, 4};
  ASSERT_OK(primary->Memcpy(&source, expected.data(), kBytes));
  ASSERT_OK(primary->MemZero(&dest, kBytes));

  BufferAllocations allocations({source, dest},
                                stream_executor->device_ordinal(), &allocator);
  std::vector<BufferAllocation::Index> persistent_alloc_indices;
  absl::flat_hash_map<LocalityDomainStreamId, se::Stream*> locality_map = {
      {LocalityDomainStreamId(kLocalityDomain), locality_stream->get()}};
  Thunk::ExecutionScopedState execution_state;
  CommandBufferRequests command_buffer_requests;
  FfiKernelRegistry ffi_kernel_registry(/*num_devices=*/1);

  ASSERT_OK_AND_ASSIGN(ThunkExecutor::ScopedProgressTracker tracker,
                       InstallProgressTracker(stream_executor, thunk_executor));

  Thunk::InitializeParams initialize_params(&command_buffer_requests,
                                            &ffi_kernel_registry);
  initialize_params.executor = stream_executor;
  initialize_params.buffer_allocations = &allocations;
  initialize_params.stream = primary.get();
  initialize_params.command_buffer_trace_stream = primary.get();
  initialize_params.execution_scoped_state = &execution_state;
  initialize_params.persistent_alloc_indices =
      absl::MakeConstSpan(persistent_alloc_indices);
  initialize_params.locality_domain_streams = locality_map;
  ASSERT_OK(thunk_executor.Initialize(initialize_params));

  ServiceExecutableRunOptions run_options;
  Thunk::ExecuteParams params = Thunk::ExecuteParams::Create(
      run_options, allocations, primary.get(), primary.get(), nullptr, nullptr,
      nullptr, /*additional_compute_streams=*/{}, &execution_state,
      absl::MakeConstSpan(persistent_alloc_indices), locality_map);

  // Warmup (op-by-op) and capture (command buffer) each record events only for
  // executed thunks, never during stream capture of the nested locality body.
  ASSERT_OK(thunk_executor.ExecuteOnStream(params));
  const size_t after_warmup = tracker.num_executions();
  EXPECT_GT(after_warmup, 0);

  ASSERT_OK(thunk_executor.ExecuteOnStream(params));
  ASSERT_OK(primary->BlockHostUntilDone());
  // Capture execution records only the outer CommandBufferThunk (1 event).
  EXPECT_EQ(tracker.num_executions(), after_warmup + 1);
  EXPECT_EQ(tracker.NumPendingThunks(), 0);
}

}  // namespace
}  // namespace xla::gpu
