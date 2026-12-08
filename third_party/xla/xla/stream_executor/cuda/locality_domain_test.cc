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

#include "xla/stream_executor/cuda/locality_domain.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/cuda/cuda_executor.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/cuda/cuda_stream.h"
#include "xla/stream_executor/cuda/green_context.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_test_kernels.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/trace_command_buffer_factory.h"

namespace stream_executor {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::testing::Each;

class LocalityDomainTest : public ::testing::Test {
 public:
  CudaExecutor* executor_;

 private:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform,
                         PlatformManager::PlatformWithId(
                             stream_executor::cuda::kCudaPlatformId));
    ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                         platform->ExecutorForDevice(0));
    executor_ = reinterpret_cast<CudaExecutor*>(executor);
  }
};

// The locality-domain count query reports at least one domain when it succeeds.
TEST_F(LocalityDomainTest, GetLocalityDomainCountReturnsAtLeastOne) {
  CUdevice device;
  ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);
  absl::StatusOr<int> count_or = GetLocalityDomainCount(device);
  if (absl::IsUnimplemented(count_or.status())) {
    GTEST_SKIP() << count_or.status();
  }
  ASSERT_OK_AND_ASSIGN(int count, std::move(count_or));
  EXPECT_GE(count, 1);
}

// CreateLocalityDomains produces one domain per locality domain, in domain-id
// order, each backed by a non-empty SM partition.
TEST_F(LocalityDomainTest, CreateLocalityDomainsMatchesCountAndIds) {
  CUdevice device;
  ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);
  absl::StatusOr<int> count_or = GetLocalityDomainCount(device);
  if (absl::IsUnimplemented(count_or.status())) {
    GTEST_SKIP() << count_or.status();
  }
  ASSERT_OK_AND_ASSIGN(int count, std::move(count_or));

  std::unique_ptr<ActivateContext> activation = executor_->Activate();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<LocalityDomain>> domains,
                       CreateLocalityDomains(device));
  ASSERT_EQ(static_cast<int>(domains.size()), count);
  for (int i = 0; i < count; ++i) {
    EXPECT_EQ(domains[i]->locality_domain_id(), i);
    EXPECT_GT(domains[i]->sm_count(), 0);
  }
}

// The domains partition the device's SMs: each has a positive SM count, their
// sum equals the device total on CUDA 13.5+ (and does not exceed it on CUDA
// 13.4), and each domain's SM count agrees with its backing green context.
TEST_F(LocalityDomainTest, LocalityDomainSmPartition) {
  CUdevice device;
  ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);
  absl::StatusOr<int> count_or = GetLocalityDomainCount(device);
  if (absl::IsUnimplemented(count_or.status())) {
    GTEST_SKIP() << count_or.status();
  }
  ASSERT_OK_AND_ASSIGN(int count, std::move(count_or));
  ASSERT_GE(count, 1);

  std::unique_ptr<ActivateContext> activation = executor_->Activate();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<LocalityDomain>> domains,
                       CreateLocalityDomains(device));
  ASSERT_EQ(static_cast<int>(domains.size()), count);
  const DeviceDescription& desc = executor_->GetDeviceDescription();
  const int total_sms = desc.core_count();
  ASSERT_GT(total_sms, 0);

  int sm_sum = 0;
  for (const std::unique_ptr<LocalityDomain>& domain : domains) {
    EXPECT_GT(domain->sm_count(), 0);
    EXPECT_EQ(domain->green_context().sm_count(), domain->sm_count());
    sm_sum += domain->sm_count();
  }
  if (desc.driver_version() >= SemanticVersion{13, 5, 0} &&
      desc.compile_time_toolkit_version() >= SemanticVersion{13, 5, 0}) {
    EXPECT_EQ(sm_sum, total_sms);
  } else {
    EXPECT_LE(sm_sum, total_sms);
  }
}

// A locality domain can create a stream onto its SM partition.
TEST_F(LocalityDomainTest, LocalityDomainCreateStream) {
  CUdevice device;
  ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);
  absl::StatusOr<int> count_or = GetLocalityDomainCount(device);
  if (absl::IsUnimplemented(count_or.status())) {
    GTEST_SKIP() << count_or.status();
  }
  ASSERT_THAT(count_or, IsOk());

  std::unique_ptr<ActivateContext> activation = executor_->Activate();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<LocalityDomain>> domains,
                       CreateLocalityDomains(device));
  ASSERT_FALSE(domains.empty());

  ASSERT_OK_AND_ASSIGN(CUstream stream,
                       domains[0]->CreateStream(/*priority=*/0));
  EXPECT_NE(stream, nullptr);
  EXPECT_EQ(cuStreamDestroy(stream), CUDA_SUCCESS);
}

TEST(LocalityDomainHardwareTest,
     DependentCommandBufferChildrenRunInTwoDomains) {
  absl::StatusOr<Platform*> platform =
      PlatformManager::PlatformWithId(stream_executor::cuda::kCudaPlatformId);
  if (!platform.ok()) {
    GTEST_SKIP() << "CUDA unavailable: " << platform.status();
  }
  absl::StatusOr<StreamExecutor*> stream_executor =
      (*platform)->ExecutorForDevice(0);
  if (!stream_executor.ok()) {
    GTEST_SKIP() << "CUDA device unavailable: " << stream_executor.status();
  }
  auto* executor = static_cast<CudaExecutor*>(*stream_executor);

  const DeviceDescription& device = executor->GetDeviceDescription();
  if (std::min({device.driver_version(), device.runtime_version(),
                device.compile_time_toolkit_version()}) <
      SemanticVersion{13, 4, 0}) {
    GTEST_SKIP() << "Requires CUDA toolkit, runtime, and driver 13.4 or newer";
  }
  absl::StatusOr<absl::Span<const std::unique_ptr<LocalityDomain>>> domains =
      executor->GetLocalityDomains();
  if (!domains.ok()) {
    GTEST_SKIP() << "Locality domains unavailable: " << domains.status();
  }
  if (domains->size() < 2) {
    GTEST_SKIP() << "Requires at least two usable locality domains";
  }

  absl::StatusOr<std::unique_ptr<CommandBuffer>> primary =
      executor->CreateCommandBuffer(CommandBuffer::Mode::kPrimary);
  if (!primary.ok()) {
    GTEST_SKIP() << "Command buffers unavailable: " << primary.status();
  }

  std::array<std::unique_ptr<Stream>, 2> locality_streams;
  for (int domain = 0; domain < static_cast<int>(locality_streams.size());
       ++domain) {
    absl::StatusOr<std::unique_ptr<Stream>> stream =
        executor->CreateStreamInLocalityDomain(domain);
    if (!stream.ok()) {
      GTEST_SKIP() << "Locality domain " << domain
                   << " is unusable: " << stream.status();
    }
    locality_streams[domain] = std::move(*stream);
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Stream> execution_stream,
                       executor->CreateStream(std::nullopt));
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor));
  constexpr int64_t kLength = 4;
  constexpr int64_t kBytes = sizeof(int32_t) * kLength;
  DeviceAddress<int32_t> a = executor->AllocateArray<int32_t>(kLength);
  DeviceAddress<int32_t> b = executor->AllocateArray<int32_t>(kLength);
  DeviceAddress<int32_t> c = executor->AllocateArray<int32_t>(kLength);
  DeviceAddress<int32_t> d = executor->AllocateArray<int32_t>(kLength);
  absl::Cleanup deallocate = [&] {
    executor->Deallocate(&a);
    executor->Deallocate(&b);
    executor->Deallocate(&c);
    executor->Deallocate(&d);
  };
  ASSERT_OK(execution_stream->Memset32(&a, 1, kBytes));
  ASSERT_OK(execution_stream->Memset32(&b, 2, kBytes));
  ASSERT_OK(execution_stream->MemZero(&c, kBytes));
  ASSERT_OK(execution_stream->MemZero(&d, kBytes));
  ASSERT_OK(execution_stream->BlockHostUntilDone());

  std::array<const GreenContext*, 2> captured_contexts = {nullptr, nullptr};
  std::array<std::unique_ptr<CommandBuffer>, 2> nested;
  for (int domain = 0; domain < static_cast<int>(nested.size()); ++domain) {
    auto trace = [&, domain](Stream* stream) {
      captured_contexts[domain] =
          static_cast<CudaStream*>(stream)->green_context();
      return domain == 0
                 ? add.Launch(ThreadDim(), BlockDim(kLength), stream, a, b, c)
                 : add.Launch(ThreadDim(), BlockDim(kLength), stream, c, b, d);
    };
    absl::StatusOr<std::unique_ptr<CommandBuffer>> traced =
        TraceCommandBufferFactory::Create(
            executor, locality_streams[domain].get(), std::move(trace),
            CommandBuffer::Mode::kNested);
    if (!traced.ok()) {
      GTEST_SKIP() << "Command buffer capture unavailable: " << traced.status();
    }
    nested[domain] = std::move(*traced);
  }
  EXPECT_EQ(captured_contexts[0], &(*domains)[0]->green_context());
  EXPECT_EQ(captured_contexts[1], &(*domains)[1]->green_context());
  EXPECT_NE(captured_contexts[0]->green_ctx(),
            captured_contexts[1]->green_ctx());

  ASSERT_OK_AND_ASSIGN(const CommandBuffer::Command* ld0,
                       (*primary)->CreateChildCommand(*nested[0], {}));
  std::array<const CommandBuffer::Command*, 1> dependencies = {ld0};
  ASSERT_OK_AND_ASSIGN(
      const CommandBuffer::Command* ld1,
      (*primary)->CreateChildCommand(
          *nested[1],
          absl::Span<const CommandBuffer::Command* const>(dependencies)));
  (void)ld1;
  ASSERT_OK((*primary)->Finalize());
  ASSERT_OK((*primary)->Submit(execution_stream.get()));

  std::array<int32_t, kLength> result;
  ASSERT_OK(execution_stream->MemcpyD2H(d, absl::MakeSpan(result)));
  ASSERT_OK(execution_stream->BlockHostUntilDone());
  EXPECT_THAT(result, Each(5));
}

// On a multi-die GPU, each locality domain is exposed as its own green context
// and can independently launch a kernel. Exercises the executor-cached path
// (GetLocalityDomains / CreateStreamInLocalityDomain).
TEST_F(LocalityDomainTest, PerDomainKernelLaunch) {
  CUdevice device;
  ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);
  absl::StatusOr<int> count_or = GetLocalityDomainCount(device);
  if (absl::IsUnimplemented(count_or.status())) {
    GTEST_SKIP() << count_or.status();
  }
  ASSERT_THAT(count_or, IsOk());

  ASSERT_OK_AND_ASSIGN(
      absl::Span<const std::unique_ptr<LocalityDomain>> domains,
      executor_->GetLocalityDomains());
  if (domains.size() <= 1) {
    GTEST_SKIP() << "Device exposes " << domains.size()
                 << " locality domain(s); a multi-die GPU is required.";
  }

  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor_));
  constexpr int64_t kLength = 4;
  constexpr int64_t kByteLength = sizeof(int32_t) * kLength;

  for (int i = 0; i < static_cast<int>(domains.size()); ++i) {
    EXPECT_EQ(domains[i]->locality_domain_id(), i);
    EXPECT_GT(domains[i]->sm_count(), 0);

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Stream> stream,
                         executor_->CreateStreamInLocalityDomain(i));

    DeviceAddress<int32_t> a = executor_->AllocateArray<int32_t>(kLength, 0);
    DeviceAddress<int32_t> b = executor_->AllocateArray<int32_t>(kLength, 0);
    DeviceAddress<int32_t> c = executor_->AllocateArray<int32_t>(kLength, 0);

    EXPECT_THAT(stream->Memset32(&a, 1, kByteLength), IsOk());
    EXPECT_THAT(stream->Memset32(&b, 2, kByteLength), IsOk());
    EXPECT_THAT(stream->MemZero(&c, kByteLength), IsOk());
    EXPECT_THAT(
        add.Launch(ThreadDim(), BlockDim(kLength), stream.get(), a, b, c),
        IsOk());

    std::array<int32_t, kLength> host;
    EXPECT_THAT(stream->MemcpyD2H(c, absl::MakeSpan(host)), IsOk());
    EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
    EXPECT_THAT(host, Each(3));
  }
}

}  // namespace
}  // namespace gpu
}  // namespace stream_executor
