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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/types/span.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_test_kernels.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/trace_command_buffer_factory.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"

namespace stream_executor::gpu {

static Platform* GpuPlatform() {
  auto name = absl::AsciiStrToUpper(
      xla::PlatformUtil::CanonicalPlatformName("gpu").value());
  return PlatformManager::PlatformWithName(name).value();
}

static constexpr auto nested = CommandBuffer::Mode::kNested;    // NOLINT
static constexpr auto primary = CommandBuffer::Mode::kPrimary;  // NOLINT

// CUDA command buffers require CUDA 12.3+.
static bool IsAtLeastCuda12300(
    const stream_executor::StreamExecutor* executor) {
  if (executor->GetPlatform()->id() != cuda::kCudaPlatformId) {
    return false;
  }
  if (std::min({executor->GetDeviceDescription().runtime_version(),
                executor->GetDeviceDescription().driver_version()}) <
      SemanticVersion{12, 3, 0}) {
    return false;
  }
  return true;
}

absl::StatusOr<std::vector<const CommandBuffer::Command*>> Wrap(
    absl::StatusOr<const CommandBuffer::Command*> command) {
  ABSL_RETURN_IF_ERROR(command.status());
  return std::vector<const CommandBuffer::Command*>{*command};
}

// CUDA command buffers are built with graph APIs that require CUDA 12.3.
class GpuCommandBufferTest : public ::testing::Test {
 protected:
  void SetUp() override {
    StreamExecutor* executor = GpuPlatform()->ExecutorForDevice(0).value();
    if (executor->GetPlatform()->id() == cuda::kCudaPlatformId &&
        !IsAtLeastCuda12300(executor)) {
      GTEST_SKIP()
          << "CUDA command buffers require CUDA runtime and driver >= 12.3";
    }
  }
};

TEST_F(GpuCommandBufferTest, LaunchSingleKernel) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=1, b=2, c=0
  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> c = executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 1, byte_length));
  ASSERT_OK(stream->Memset32(&b, 2, byte_length));
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // Create a command buffer with a single kernel launch.
  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(
      auto* launch,
      cmd_buffer->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, {}, a, b, c));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  // Copy `c` data back to host.
  std::vector<int32_t> dst(4, 42);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  std::vector<int32_t> expected = {3, 3, 3, 3};
  ASSERT_EQ(dst, expected);

  // Prepare argument for graph update: d = 0
  DeviceAddress<int32_t> d = executor->AllocateArray<int32_t>(length, 0);
  ASSERT_OK(stream->MemZero(&d, byte_length));

  // Update command buffer to write into `d` buffer.
  ASSERT_OK(cmd_buffer->Update());
  ASSERT_OK(cmd_buffer->UpdateLaunch(launch, add, ThreadDim(), BlockDim(4),
                                     /*cluster_dims=*/{}, a, b, d));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  // Copy `d` data back to host.
  std::fill(dst.begin(), dst.end(), 42);
  ASSERT_OK(stream->Memcpy(dst.data(), d, byte_length));
  ASSERT_EQ(dst, expected);
}

// DynShmemKernel is an in-process kernel (loaded from its host symbol), so this
// also covers recording such kernels with dynamic shared memory.
TEST_F(GpuCommandBufferTest, LaunchKernelWithDynamicSharedMemory) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto kernel, LoadDynShmemTestKernel(executor));

  // DynShmemKernel reverses an n_cols x n_rows byte buffer through dynamic
  // shared memory of n_cols * n_rows bytes, one thread per column.
  constexpr uint32_t kCols = 64;
  constexpr uint32_t kMaxRows = 512;
  DeviceAddress<uint8_t> buf =
      executor->AllocateArray<uint8_t>(kCols * kMaxRows);
  DeviceAddress<uint32_t> cols = executor->AllocateScalar<uint32_t>();
  DeviceAddress<uint32_t> rows = executor->AllocateScalar<uint32_t>();
  ASSERT_OK(stream->Memcpy(&cols, &kCols, sizeof(kCols)));

  auto upload = [&](uint32_t n_rows) -> absl::StatusOr<std::vector<uint8_t>> {
    uint32_t n = kCols * n_rows;
    std::vector<uint8_t> host(n);
    for (uint32_t i = 0; i < n; ++i) {
      host[i] = static_cast<uint8_t>(i * 7 + 3);
    }
    ABSL_RETURN_IF_ERROR(stream->Memcpy(&buf, host.data(), n));
    ABSL_RETURN_IF_ERROR(stream->Memcpy(&rows, &n_rows, sizeof(n_rows)));
    return host;
  };
  auto expect_reversed = [&](const std::vector<uint8_t>& before) {
    std::vector<uint8_t> after(before.size());
    ASSERT_OK(stream->Memcpy(after.data(), buf, after.size()));
    ASSERT_OK(stream->BlockHostUntilDone());
    std::vector<uint8_t> expected(before.rbegin(), before.rend());
    ASSERT_EQ(after, expected);
  };

  // Create with a small dynamic shared memory request.
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> before, upload(16));
  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(auto* launch,
                       cmd_buffer->CreateLaunch(
                           ThreadDim(kCols), BlockDim(1), {}, *kernel,
                           *PackKernelArgs(kCols * 16, buf, cols, rows), {}));
  ASSERT_OK(cmd_buffer->Finalize());
  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_NO_FATAL_FAILURE(expect_reversed(before));

  // Update to a larger request.
  ASSERT_OK_AND_ASSIGN(before, upload(kMaxRows));
  ASSERT_OK(cmd_buffer->Update());
  ASSERT_OK(cmd_buffer->UpdateLaunch(
      launch, ThreadDim(kCols), BlockDim(1), {}, *kernel,
      *PackKernelArgs(kCols * kMaxRows, buf, cols, rows)));
  ASSERT_OK(cmd_buffer->Finalize());
  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_NO_FATAL_FAILURE(expect_reversed(before));
}

TEST_F(GpuCommandBufferTest, LaunchKernelWithClusterDims) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();
  if (!executor->GetDeviceDescription()
           .rocm_compute_capability()
           .has_cluster_support()) {
    GTEST_SKIP() << "Requires a ROCm GPU with workgroup clusters (gfx1250).";
  }
  // On ROCm the compile-time toolkit version is the HIP version, and ROCm 7.14
  // ships HIP 7.14.
  if (executor->GetDeviceDescription().compile_time_toolkit_version() <
      SemanticVersion{7, 14, 0}) {
    GTEST_SKIP() << "Cluster launches require ROCm 7.14 or newer.";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto kernel, LoadClusterIdTestKernel(executor));

  constexpr uint32_t kNumBlocks = 8;
  constexpr uint32_t kClusterSize = 2;
  constexpr int64_t kLength = 3 * kNumBlocks;
  constexpr int64_t kByteLength = sizeof(uint32_t) * kLength;
  DeviceAddress<uint32_t> a = executor->AllocateArray<uint32_t>(kLength, 0);
  DeviceAddress<uint32_t> b = executor->AllocateArray<uint32_t>(kLength, 0);
  ASSERT_OK(stream->MemZero(&a, kByteLength));
  ASSERT_OK(stream->MemZero(&b, kByteLength));

  std::vector<uint32_t> expected(kLength);
  for (uint32_t block = 0; block < kNumBlocks; ++block) {
    expected[3 * block] = block / kClusterSize;
    expected[3 * block + 1] = block % kClusterSize;
    expected[3 * block + 2] = block;
  }

  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(
      auto* launch,
      cmd_buffer->CreateLaunch(kernel, ThreadDim(64), BlockDim(kNumBlocks),
                               ClusterDim(kClusterSize), {}, a));
  ASSERT_OK(cmd_buffer->Finalize());
  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  std::vector<uint32_t> dst(kLength, 42);
  ASSERT_OK(stream->Memcpy(dst.data(), a, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  ASSERT_EQ(dst, expected);

  // Updating the launch must keep the cluster dimensions.
  ASSERT_OK(cmd_buffer->Update());
  ASSERT_OK(cmd_buffer->UpdateLaunch(launch, kernel, ThreadDim(64),
                                     BlockDim(kNumBlocks),
                                     ClusterDim(kClusterSize), b));
  ASSERT_OK(cmd_buffer->Finalize());
  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  std::fill(dst.begin(), dst.end(), 42);
  ASSERT_OK(stream->Memcpy(dst.data(), b, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  ASSERT_EQ(dst, expected);
}

TEST_F(GpuCommandBufferTest, TraceSingleKernel) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  if (executor->GetPlatform()->id() != cuda::kCudaPlatformId) {
    GTEST_SKIP() << "Command buffer tracing is not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32Ptrs3TestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=1, b=2, c=0
  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> c = executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 1, byte_length));
  ASSERT_OK(stream->Memset32(&b, 2, byte_length));
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // Use an array of device memory base pointers as argument to test packing.
  KernelArgsDeviceAddressArray args({a, b, c}, 0);

  // Create a command buffer by tracing kernel launch operations.
  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, TraceCommandBufferFactory::Create(
                                            executor,
                                            [&](Stream* stream) {
                                              return add->Launch(ThreadDim(),
                                                                 BlockDim(4),
                                                                 stream, args);
                                            },
                                            primary));

  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  // Copy data back to host.
  std::vector<int32_t> dst(4, 42);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  std::vector<int32_t> expected = {3, 3, 3, 3};
  ASSERT_EQ(dst, expected);
}

TEST_F(GpuCommandBufferTest, TraceEmptyChildCommand) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  ASSERT_OK_AND_ASSIGN(auto traced_cmd_buffer,
                       TraceCommandBufferFactory::Create(
                           executor, stream.get(),
                           [](Stream*) { return absl::OkStatus(); }, nested));

  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(auto* child,
                       cmd_buffer->CreateChildCommand(*traced_cmd_buffer, {}));
  (void)child;
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
}

TEST_F(GpuCommandBufferTest, LaunchNestedCommandBuffer) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=1, b=2, c=0
  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> c = executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 1, byte_length));
  ASSERT_OK(stream->Memset32(&b, 2, byte_length));
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // Create a command buffer with a single kernel launch.
  ASSERT_OK_AND_ASSIGN(auto primary_cmd,
                       executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(auto nested_cmd, executor->CreateCommandBuffer(nested));
  ASSERT_OK(
      nested_cmd->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, {}, a, b, c));
  ASSERT_OK_AND_ASSIGN(auto* nested_command,
                       primary_cmd->CreateChildCommand(*nested_cmd, {}));
  ASSERT_OK(primary_cmd->Finalize());

  ASSERT_OK(primary_cmd->Submit(stream.get()));

  // Copy `c` data back to host.
  std::vector<int32_t> dst(4, 42);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  std::vector<int32_t> expected = {3, 3, 3, 3};
  ASSERT_EQ(dst, expected);

  // Prepare argument for graph update: d = 0
  DeviceAddress<int32_t> d = executor->AllocateArray<int32_t>(length, 0);
  ASSERT_OK(stream->MemZero(&d, byte_length));

  // Update command buffer to write into `d` buffer by creating a new nested
  // command buffer.
  nested_cmd = executor->CreateCommandBuffer(nested).value();
  ASSERT_OK(
      nested_cmd->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, {}, a, b, d));
  ASSERT_OK(primary_cmd->Update());
  ASSERT_OK(primary_cmd->UpdateChildCommand(nested_command, *nested_cmd));
  ASSERT_OK(primary_cmd->Finalize());

  ASSERT_OK(primary_cmd->Submit(stream.get()));

  // Copy `d` data back to host.
  std::fill(dst.begin(), dst.end(), 42);
  ASSERT_OK(stream->Memcpy(dst.data(), d, byte_length));
  ASSERT_EQ(dst, expected);
}

TEST_F(GpuCommandBufferTest, MemcpyDeviceToDevice) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=42, b=uninitialized
  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 42, byte_length));

  // Create a command buffer with a single a to b memcpy command.
  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(auto* memcpy,
                       cmd_buffer->CreateMemcpyD2D(&b, a, byte_length, {}));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  // Copy `b` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), a, byte_length));

  std::vector<int32_t> expected = {42, 42, 42, 42};
  ASSERT_EQ(dst, expected);

  // Update command buffer to swap the memcpy direction.
  ASSERT_OK(cmd_buffer->Update());
  ASSERT_OK(cmd_buffer->UpdateMemcpyD2D(memcpy, &a, b, byte_length));
  ASSERT_OK(cmd_buffer->Finalize());

  // Clear destination to test that command buffer actually copied memory.
  ASSERT_OK(stream->Memset32(&a, 0, byte_length));

  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  // Copy `a` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), a, byte_length));
  ASSERT_EQ(dst, expected);
}

TEST_F(GpuCommandBufferTest, MemcpyH2D2H) {
  Platform* platform = GpuPlatform();
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Stream> stream,
                       executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommandBuffer> cmd_buffer,
                       executor->CreateCommandBuffer(primary));
  DeviceAddress<int32_t> device_buf = executor->AllocateArray<int32_t>(1);

  int32_t src = 123;
  ASSERT_OK_AND_ASSIGN(
      const CommandBuffer::Command* h2d_cmd,
      cmd_buffer->CreateMemcpyH2D(&device_buf, &src, sizeof(int32_t), {}));
  ASSERT_NE(h2d_cmd, nullptr);

  int32_t dst = 0;
  ASSERT_OK_AND_ASSIGN(const CommandBuffer::Command* d2h_cmd,
                       cmd_buffer->CreateMemcpyD2H(&dst, device_buf,
                                                   sizeof(int32_t), {h2d_cmd}));
  ASSERT_NE(d2h_cmd, nullptr);

  ASSERT_OK(cmd_buffer->Finalize());
  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(dst, 123);

  // Updating both nodes retargets the copies at new host buffers.
  int32_t src2 = 456;
  int32_t dst2 = 0;
  ASSERT_OK(cmd_buffer->Update());
  ASSERT_OK(cmd_buffer->UpdateMemcpyH2D(h2d_cmd, &device_buf, &src2,
                                        sizeof(int32_t)));
  ASSERT_OK(
      cmd_buffer->UpdateMemcpyD2H(d2h_cmd, &dst2, device_buf, sizeof(int32_t)));
  ASSERT_OK(cmd_buffer->Finalize());
  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(dst, 123);
  EXPECT_EQ(dst2, 456);

  // ... and at a new device buffer.
  DeviceAddress<int32_t> device_buf2 = executor->AllocateArray<int32_t>(1);
  int32_t src3 = 789;
  int32_t dst3 = 0;
  ASSERT_OK(cmd_buffer->Update());
  ASSERT_OK(cmd_buffer->UpdateMemcpyH2D(h2d_cmd, &device_buf2, &src3,
                                        sizeof(int32_t)));
  ASSERT_OK(cmd_buffer->UpdateMemcpyD2H(d2h_cmd, &dst3, device_buf2,
                                        sizeof(int32_t)));
  ASSERT_OK(cmd_buffer->Finalize());
  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(dst2, 456);
  EXPECT_EQ(dst3, 789);
}

TEST_F(GpuCommandBufferTest, Memset) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);

  // Create a command buffer with a single memset command.
  auto cmd_buffer = executor->CreateCommandBuffer(primary).value();

  ASSERT_OK_AND_ASSIGN(const CommandBuffer::Command* memset,
                       cmd_buffer->CreateMemset(&a, uint32_t{42}, length, {}));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  // Copy `a` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), a, byte_length));

  std::vector<int32_t> expected = {42, 42, 42, 42};
  ASSERT_EQ(dst, expected);

  // Update command buffer to use a new bit pattern.
  ASSERT_OK(cmd_buffer->Update());
  ASSERT_OK(cmd_buffer->UpdateMemset(memset, &a, uint32_t{43}, length));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  // Copy `d` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), a, byte_length));

  expected = {43, 43, 43, 43};
  ASSERT_EQ(dst, expected);
}

TEST_F(GpuCommandBufferTest, ConditionalCaseEmptyGraph) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  // See b/362769658.
  if (executor->GetPlatform()->id() != cuda::kCudaPlatformId) {
    GTEST_SKIP() << "CUDA graph conditionals are not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=2, b=3, c=0, index=0
  DeviceAddress<int32_t> index = executor->AllocateArray<int32_t>(1, 0);
  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> c = executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&index, 0, sizeof(int32_t)));
  ASSERT_OK(stream->Memset32(&a, 2, byte_length));
  ASSERT_OK(stream->Memset32(&b, 3, byte_length));
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // if (index == 0) c = a + b
  CommandBuffer::CreateCommands branch0 = [&](CommandBuffer* b0, auto deps) {
    return Wrap(
        b0->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, deps, a, b, c));
  };

  // if (index == 1) <empty graph>
  CommandBuffer::CreateCommands branch1 = [&](CommandBuffer*, auto deps) {
    return std::vector<const CommandBuffer::Command*>{};
  };

  std::vector<CommandBuffer::CreateCommands> branches;
  branches.push_back(std::move(branch0));
  branches.push_back(std::move(branch1));

  // Create a command buffer with a single conditional operation.
  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK(cmd_buffer->CreateCase(index, std::move(branches), {}));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `c` data back to host.
  std::vector<int32_t> dst(4, 42);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  std::vector<int32_t> expected_add = {5, 5, 5, 5};
  ASSERT_EQ(dst, expected_add);

  // Set index to `1`
  ASSERT_OK(stream->Memset32(&index, 1, sizeof(int32_t)));

  // Submit the same command buffer, but this time it should take the empty path
  // and do nothing.
  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));
  ASSERT_EQ(dst, expected_add);

  // Set index to `-1` (out of bound index value).
  ASSERT_OK(stream->Memset32(&index, -1, sizeof(int32_t)));

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));
  ASSERT_EQ(dst, expected_add);

  // Set index to `2` (out of bound index value).
  ASSERT_OK(stream->Memset32(&index, 2, sizeof(int32_t)));

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));
  ASSERT_EQ(dst, expected_add);
}

class GpuCommandBufferCaseTest : public testing::TestWithParam<int> {
 protected:
  int GetNumCases() { return GetParam(); }

  int GetEffectiveIndex(int i) {
    return (i < 0 || i >= GetNumCases()) ? GetNumCases() - 1 : i;
  }
};

TEST_P(GpuCommandBufferCaseTest, ConditionalMultiCase) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  if (!IsAtLeastCuda12300(executor)) {
    GTEST_SKIP() << "CUDA graph conditionals are not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto mul, LoadMulI32TestKernel(executor));

  constexpr int64_t kLength = 1;
  int64_t byte_length = sizeof(int32_t) * kLength;

  // Prepare arguments: index=0
  DeviceAddress<int32_t> index = executor->AllocateArray<int32_t>(1, 0);
  ASSERT_OK(stream->Memset32(&index, 0, sizeof(int32_t)));

  const int kNumCases = GetNumCases();
  std::vector<DeviceAddress<int32_t>> values;
  std::vector<DeviceAddress<int32_t>> results;
  std::vector<CommandBuffer::CreateCommands> branches;
  values.resize(kNumCases);
  results.resize(kNumCases);
  branches.resize(kNumCases);
  for (int i = 0; i < kNumCases; ++i) {
    values[i] = executor->AllocateArray<int32_t>(kLength, 0);
    ASSERT_OK(stream->Memset32(&values[i], i, byte_length));
    results[i] = executor->AllocateArray<int32_t>(kLength, 0);
    ASSERT_OK(stream->Memset32(&results[i], 0, byte_length));
    branches[i] = [&, i](CommandBuffer* branch_cmd, auto dependencies) {
      // result = i * i;
      return Wrap(branch_cmd->CreateLaunch(mul, ThreadDim(), BlockDim(kLength),
                                           {}, dependencies, values[i],
                                           values[i], results[i]));
    };
  }

  // Create a command buffer with a single conditional operation.
  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK(cmd_buffer->CreateCase(index, std::move(branches), {}));
  ASSERT_OK(cmd_buffer->Finalize());

  // We test the out of bounds cases as well ( i < 0, i >= kNumCases).
  for (int i = -1; i <= kNumCases; ++i) {
    // Set index.
    ASSERT_OK(stream->Memset32(&index, i, sizeof(int32_t)));

    // Submit case.
    ASSERT_OK(cmd_buffer->Submit(stream.get()));
    ASSERT_OK(stream->BlockHostUntilDone());

    int effective_index = GetEffectiveIndex(i);

    // Check all results are 0 except case index submitted.
    for (int z = 0; z < kNumCases; ++z) {
      std::vector<int32_t> dst(kLength, 42);
      ASSERT_OK(stream->Memcpy(dst.data(), results[z], byte_length));

      // Build expected result vector.
      std::vector<int32_t> expected;
      expected.resize(kLength);
      for (int p = 0; p < kLength; ++p) {
        if (effective_index == z) {
          expected[p] = effective_index * effective_index;
        } else {
          expected[p] = 0;
        }
      }

      ASSERT_EQ(dst, expected)
          << "For result " << z << " after running case " << i;
      ASSERT_OK(stream->Memset32(&results[z], 0, byte_length));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(ConditionalMultipleCaseTest, GpuCommandBufferCaseTest,
                         testing::Range(1, 32),
                         testing::PrintToStringParamName());

TEST_F(GpuCommandBufferTest, ConditionalCase) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  if (executor->GetPlatform()->id() != cuda::kCudaPlatformId) {
    GTEST_SKIP() << "CUDA graph conditionals are not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));
  ASSERT_OK_AND_ASSIGN(auto mul, LoadMulI32TestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=2, b=3, c=0, index=0
  DeviceAddress<int32_t> index = executor->AllocateArray<int32_t>(1, 0);
  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> c = executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&index, 0, sizeof(int32_t)));
  ASSERT_OK(stream->Memset32(&a, 2, byte_length));
  ASSERT_OK(stream->Memset32(&b, 3, byte_length));
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // if (index == 0) c = a + b
  CommandBuffer::CreateCommands branch0 = [&](CommandBuffer* b0, auto deps) {
    return Wrap(
        b0->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, deps, a, b, c));
  };

  // if (index == 1) c = a * b
  CommandBuffer::CreateCommands branch1 = [&](CommandBuffer* b1, auto deps) {
    return Wrap(
        b1->CreateLaunch(mul, ThreadDim(), BlockDim(4), {}, deps, a, b, c));
  };

  std::vector<CommandBuffer::CreateCommands> branches;
  branches.push_back(std::move(branch0));
  branches.push_back(std::move(branch1));

  // Create a command buffer with a single conditional operation.
  auto cmd_buffer = executor->CreateCommandBuffer(primary).value();
  ASSERT_OK(cmd_buffer->CreateCase(index, std::move(branches), {}));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `c` data back to host.
  std::vector<int32_t> dst(4, 42);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  std::vector<int32_t> expected_add = {5, 5, 5, 5};
  ASSERT_EQ(dst, expected_add);

  // Set index to `1`
  ASSERT_OK(stream->Memset32(&index, 1, sizeof(int32_t)));

  // Submit the same command buffer, but this time it should multiply inputs.
  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));
  std::vector<int32_t> expected_mul = {6, 6, 6, 6};
  ASSERT_EQ(dst, expected_mul);

  // Set index to `-1` (out of bound index value).
  ASSERT_OK(stream->Memset32(&index, -1, sizeof(int32_t)));

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));
  ASSERT_EQ(dst, expected_mul);

  // Set index to `2` (out of bound index value).
  ASSERT_OK(stream->Memset32(&index, 2, sizeof(int32_t)));

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));
  ASSERT_EQ(dst, expected_mul);
}

TEST_F(GpuCommandBufferTest, ConditionalWhile) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  if (executor->GetPlatform()->id() != cuda::kCudaPlatformId) {
    GTEST_SKIP() << "CUDA graph conditionals are not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));
  ASSERT_OK_AND_ASSIGN(auto inc_and_cmp, LoadCmpAndIncTestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=1, b=0, loop_counter=0, pred=false
  // Value of `pred` is not important, as it will be updated by `cond_builder`
  // below.
  DeviceAddress<bool> pred = executor->AllocateArray<bool>(1, 0);
  DeviceAddress<int32_t> loop_counter = executor->AllocateArray<int32_t>(1, 0);
  DeviceAddress<int32_t> num_iters = executor->AllocateArray<int32_t>(1, 0);
  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);

  static constexpr bool kFalse = false;
  ASSERT_OK(stream->Memcpy(&pred, &kFalse, 1));
  ASSERT_OK(stream->Memset32(&loop_counter, 0, sizeof(int32_t)));
  ASSERT_OK(stream->Memset32(&num_iters, 10, sizeof(int32_t)));
  ASSERT_OK(stream->Memset32(&a, 1, byte_length));
  ASSERT_OK(stream->MemZero(&b, byte_length));

  // Loop cond: loop_counter++ < num_iters;
  CommandBuffer::CreateCommands create_cond = [&](CommandBuffer* cond_cmd,
                                                  auto deps) {
    return Wrap(cond_cmd->CreateLaunch(inc_and_cmp, ThreadDim(), BlockDim(), {},
                                       {}, loop_counter, pred, num_iters));
  };

  // Loop body: b = a + b
  CommandBuffer::CreateCommands create_body = [&](CommandBuffer* body_cmd,
                                                  auto deps) {
    return Wrap(body_cmd->CreateLaunch(add, ThreadDim(), BlockDim(length), {},
                                       {}, a, b, b));
  };

  // Create a command buffer with a single conditional operation.
  auto cmd_buffer = executor->CreateCommandBuffer(primary).value();
  ASSERT_OK(cmd_buffer->CreateWhile(pred, std::move(create_cond),
                                    std::move(create_body), {}));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  // Copy `b` data back to host.
  std::vector<int32_t> dst(4, 42);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));

  std::vector<int32_t> expected = {10, 10, 10, 10};
  ASSERT_EQ(dst, expected);
}

// TODO(b/339653343): Re-enable when not failing.
TEST_F(GpuCommandBufferTest, DISABLED_WhileNestedConditional) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  if (executor->GetPlatform()->id() != cuda::kCudaPlatformId) {
    GTEST_SKIP() << "CUDA graph conditionals are not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));
  ASSERT_OK_AND_ASSIGN(auto cmp_and_inc, LoadCmpAndIncTestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=1, b=0, loop_counter=0, pred=false
  // Value of `pred` is not important, as it will be updated by `cond_builder`
  // below.
  DeviceAddress<bool> pred = executor->AllocateArray<bool>(1, 0);
  DeviceAddress<bool> pred_then = executor->AllocateArray<bool>(1, 0);
  DeviceAddress<int32_t> loop_counter = executor->AllocateArray<int32_t>(1, 0);
  DeviceAddress<int32_t> num_iters = executor->AllocateArray<int32_t>(1, 0);
  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);

  static constexpr bool kFalse = false;
  static constexpr bool kTrue = true;
  ASSERT_OK(stream->Memcpy(&pred, &kFalse, 1));
  ASSERT_OK(stream->Memcpy(&pred_then, &kTrue, 1));
  ASSERT_OK(stream->Memset32(&loop_counter, 0, sizeof(int32_t)));
  ASSERT_OK(stream->Memset32(&num_iters, 10, sizeof(int32_t)));
  ASSERT_OK(stream->Memset32(&a, 1, byte_length));
  ASSERT_OK(stream->MemZero(&b, byte_length));

  CommandBuffer::CreateCommands create_then =
      // Then body: b = a + b
      [&](CommandBuffer* then_cmd, auto deps) {
        return Wrap(then_cmd->CreateLaunch(add, ThreadDim(), BlockDim(length),
                                           {}, deps, a, b, b));
      };

  CommandBuffer::CreateCommands create_else =
      // Else body: b = a + b
      [&](CommandBuffer* then_cmd, auto deps) {
        return Wrap(then_cmd->CreateLaunch(add, ThreadDim(), BlockDim(length),
                                           {}, deps, a, b, b));
      };

  std::vector<CommandBuffer::CreateCommands> branches;
  branches.push_back(std::move(create_then));
  branches.push_back(std::move(create_else));

  auto nested_cmd = executor->CreateCommandBuffer(nested).value();
  // TODO(b/339653343): Adding this Case condition causes AddNestedCommandBuffer
  // to fail.
  ASSERT_OK(nested_cmd->CreateCase(pred_then, std::move(branches), {}));

  // Loop cond: loop_counter++ < num_iters;
  CommandBuffer::CreateCommands create_cond = [&](CommandBuffer* cond_cmd,
                                                  auto deps) {
    return Wrap(cond_cmd->CreateLaunch(cmp_and_inc, ThreadDim(),
                                       BlockDim(length), {}, deps, loop_counter,
                                       pred, num_iters));
  };

  CommandBuffer::CreateCommands create_body = [&](CommandBuffer* body_cmd,
                                                  auto deps) {
    return Wrap(body_cmd->CreateChildCommand(*nested_cmd, deps));
  };

  // Create a command buffer with a single conditional operation.
  auto cmd_buffer = executor->CreateCommandBuffer(primary).value();
  ASSERT_OK(cmd_buffer->CreateWhile(pred, std::move(create_cond),
                                    std::move(create_body), {}));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  // Copy `b` data back to host.
  std::vector<int32_t> dst(4, 42);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));

  std::vector<int32_t> expected = {10, 10, 10, 10};
  ASSERT_EQ(dst, expected);
}

struct TestResource : public CommandBuffer::Resource {
  TestResource() = default;
  explicit TestResource(int32_t value) : value(value) {}
  int32_t value = 0;
};

TEST_F(GpuCommandBufferTest, GetOrCreateResource) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto command_buffer, executor->CreateCommandBuffer(
                                                CommandBuffer::Mode::kNested));

  EXPECT_EQ(command_buffer->GetOrNullResource<TestResource>(), nullptr);

  TestResource* resource = command_buffer->GetOrCreateResource<TestResource>(
      [] { return std::make_unique<TestResource>(42); });
  EXPECT_NE(resource, nullptr);
  EXPECT_EQ(resource->value, 42);

  EXPECT_EQ(command_buffer->GetOrNullResource<TestResource>(), resource);
}

//===----------------------------------------------------------------------===//
// Performance benchmarks below
//===----------------------------------------------------------------------===//

#define BENCHMARK_SIZES(NAME) \
  BENCHMARK(NAME)->Arg(8)->Arg(32)->Arg(128)->Arg(512)->Arg(1024);

// In benchmarks we construct command buffers in nested mode when we
// do not want to measure graph executable instantiation overhead.
static void BM_CreateCommandBuffer(benchmark::State& state) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));

  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(1, 0);

  for (auto s : state) {
    auto cmd_buffer = executor->CreateCommandBuffer(nested).value();
    for (int i = 1; i < state.range(0); ++i) {
      CHECK_OK(cmd_buffer->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, {},
                                        b, b, b));
    }
    CHECK_OK(cmd_buffer->Finalize());
  }
}

BENCHMARK_SIZES(BM_CreateCommandBuffer);

// Tests that CreateEmptyCmd works: an empty node can be added to a command
// buffer alongside real commands, the graph finalizes and executes correctly,
// and the empty node does not interfere with kernel results.
TEST_F(GpuCommandBufferTest, EmptyNodeWithKernel) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> c = executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 1, byte_length));
  ASSERT_OK(stream->Memset32(&b, 2, byte_length));
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // Build: empty_node (root) -> kernel (c = a + b).
  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(auto* empty_cmd, cmd_buffer->CreateEmptyCmd({}));
  ASSERT_OK(cmd_buffer
                ->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, {empty_cmd},
                               a, b, c)
                .status());
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::vector<int32_t> dst(4, 42);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  std::vector<int32_t> expected = {3, 3, 3, 3};
  ASSERT_EQ(dst, expected);
}

// Tests that a command buffer with only an empty node can be finalized and
// executed without crashing (exercises PrepareFinalization on HIP).
TEST_F(GpuCommandBufferTest, EmptyNodeOnly) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(auto* empty_cmd, cmd_buffer->CreateEmptyCmd({}));
  (void)empty_cmd;
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
}

// Tests that an empty command buffer can be updated and submitted again.
TEST_F(GpuCommandBufferTest, UpdateEmptyCommandBuffer) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  if (executor->GetPlatform()->id() == cuda::kCudaPlatformId) {
    GTEST_SKIP() << "Tests a ROCm-only code path";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK(cmd_buffer->Finalize());
  ASSERT_OK(cmd_buffer->Submit(stream.get()));

  ASSERT_OK(cmd_buffer->Update());
  ASSERT_OK(cmd_buffer->Finalize());
  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
}

// Tests a chain of empty nodes followed by a kernel: exercises dependency
// propagation through multiple empty nodes.
TEST_F(GpuCommandBufferTest, EmptyNodeChain) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> c = executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 3, byte_length));
  ASSERT_OK(stream->Memset32(&b, 4, byte_length));
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // Build: empty_1 -> empty_2 -> empty_3 -> kernel (c = a + b).
  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(auto* e1, cmd_buffer->CreateEmptyCmd({}));
  ASSERT_OK_AND_ASSIGN(auto* e2, cmd_buffer->CreateEmptyCmd({e1}));
  ASSERT_OK_AND_ASSIGN(auto* e3, cmd_buffer->CreateEmptyCmd({e2}));
  ASSERT_OK(cmd_buffer->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, {e3}, a,
                                     b, c));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  std::vector<int32_t> expected = {7, 7, 7, 7};
  ASSERT_EQ(dst, expected);
}

// Tests that an empty node can act as a synchronization barrier between two
// kernels: kernel_1 -> empty -> kernel_2, where kernel_2 reads kernel_1's
// output.
TEST_F(GpuCommandBufferTest, EmptyNodeAsDependencyBarrier) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> c = executor->AllocateArray<int32_t>(length, 0);
  DeviceAddress<int32_t> d = executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 1, byte_length));
  ASSERT_OK(stream->Memset32(&b, 2, byte_length));
  ASSERT_OK(stream->MemZero(&c, byte_length));
  ASSERT_OK(stream->MemZero(&d, byte_length));

  // Build: kernel_1 (c = a+b) -> empty -> kernel_2 (d = a+c).
  ASSERT_OK_AND_ASSIGN(auto cmd_buffer, executor->CreateCommandBuffer(primary));
  ASSERT_OK_AND_ASSIGN(
      auto* k1,
      cmd_buffer->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, {}, a, b, c));
  ASSERT_OK_AND_ASSIGN(auto* barrier, cmd_buffer->CreateEmptyCmd({k1}));
  ASSERT_OK(cmd_buffer->CreateLaunch(add, ThreadDim(), BlockDim(4), {},
                                     {barrier}, a, c, d));
  ASSERT_OK(cmd_buffer->Finalize());

  ASSERT_OK(cmd_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  // c = 1 + 2 = 3, d = 1 + 3 = 4
  std::vector<int32_t> dst_c(4, 0), dst_d(4, 0);
  ASSERT_OK(stream->Memcpy(dst_c.data(), c, byte_length));
  ASSERT_OK(stream->Memcpy(dst_d.data(), d, byte_length));

  std::vector<int32_t> expected_c = {3, 3, 3, 3};
  std::vector<int32_t> expected_d = {4, 4, 4, 4};
  ASSERT_EQ(dst_c, expected_c);
  ASSERT_EQ(dst_d, expected_d);
}

static void BM_TraceCommandBuffer(benchmark::State& state) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));

  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(1, 0);

  for (auto s : state) {
    auto launch_kernels = [&](Stream* stream) {
      for (int i = 1; i < state.range(0); ++i) {
        CHECK_OK(add.Launch(ThreadDim(), BlockDim(4), stream, b, b, b));
      }
      return absl::OkStatus();
    };

    CHECK_OK(
        TraceCommandBufferFactory::Create(executor, launch_kernels, nested));
  }
}

BENCHMARK_SIZES(BM_TraceCommandBuffer);

static void BM_UpdateCommandBuffer(benchmark::State& state) {
  Platform* platform = GpuPlatform();
  StreamExecutor* executor = platform->ExecutorForDevice(0).value();
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));

  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(1, 0);

  auto cmd_buffer = executor->CreateCommandBuffer(primary).value();
  for (int i = 1; i < state.range(0); ++i) {
    CHECK_OK(cmd_buffer->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, {}, b,
                                      b, b));
  }
  CHECK_OK(cmd_buffer->Finalize());

  for (auto s : state) {
    CHECK_OK(cmd_buffer->Update());
    for (int i = 1; i < state.range(0); ++i) {
      CHECK_OK(cmd_buffer->CreateLaunch(add, ThreadDim(), BlockDim(4), {}, {},
                                        b, b, b));
    }
    CHECK_OK(cmd_buffer->Finalize());
  }
}

BENCHMARK_SIZES(BM_UpdateCommandBuffer);

}  // namespace stream_executor::gpu
