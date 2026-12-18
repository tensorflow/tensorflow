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

#include "xla/stream_executor/cuda/cuda_executor.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"  // IWYU pragma: keep
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/debug_options_flags.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_kernel.h"
#include "xla/stream_executor/cuda/cuda_platform.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/dma_buf.h"
#include "xla/stream_executor/gpu/gpu_executor.h"
#include "xla/stream_executor/gpu/gpu_test_kernels.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/memory_allocator.h"
#include "xla/stream_executor/memory_space.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/command_line_flags.h"
#include "xla/xla.pb.h"

namespace stream_executor::gpu {
namespace {
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AnyOf;
using ::testing::Ge;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(CudaExecutorTest, PreservesReportedMemoryBusWidth) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_GT(platform->VisibleDeviceCount(), 0);
  CUdevice device;
  ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);
  int width = 0;
  ASSERT_EQ(cuDeviceGetAttribute(
                &width, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, device),
            CUDA_SUCCESS);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeviceDescription> description,
                       CudaExecutor::CreateDeviceDescription(0));
  EXPECT_THAT(description->memory_bus_width(), ::testing::Optional(width));
}

TEST(CudaExecutorTest, CreateDeviceDescription) {
  CudaPlatform platform;
  ASSERT_GT(platform.VisibleDeviceCount(), 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeviceDescription> result,
                       CudaExecutor::CreateDeviceDescription(0));

  EXPECT_TRUE(result->runtime_version().IsValid());
  EXPECT_TRUE(result->driver_version().IsValid());
  EXPECT_TRUE(result->compile_time_toolkit_version().IsValid());
  EXPECT_TRUE(result->cub_version().IsValid());

  EXPECT_GT(result->kernel_mode_driver_version().major_version(),
            300);  // NOLINT

  if (!absl::StartsWith(result->name(), "NVIDIA GB300")) {
    EXPECT_GT(result->pcie_bandwidth(), 1024 * 1024);
  }
  EXPECT_THAT(result->platform_version(), Not(IsEmpty()));
  EXPECT_THAT(result->name(), Not(IsEmpty()));
  EXPECT_THAT(result->model_str(), Not(IsEmpty()));
  EXPECT_THAT(result->device_vendor(), "NVIDIA Corporation");

  EXPECT_THAT(*result->gpu_compute_capability().cuda_compute_capability(),
              ::testing::Field("major", &CudaComputeCapability::major, Ge(1)));

  DeviceInterconnectInfo info = result->device_interconnect_info();
  if (result->cuda_compute_capability().IsAtLeastHopper() &&
      info.active_links) {
    const auto cc = result->cuda_compute_capability();
    if (cc.major == 10 && cc.minor == 7) {
      EXPECT_EQ(info.active_links, 36);
    } else if (cc.major == 10 && (cc.minor == 0 || cc.minor == 3)) {
      EXPECT_EQ(info.active_links, 18);
    } else {
      EXPECT_GE(info.active_links, 18);
    }
    // nvmlDeviceGetGpuFabricInfoV is only available in driver r545+
    if (result->kernel_mode_driver_version().major_version() >= 545) {
      EXPECT_THAT(info.clique_id, Not(IsEmpty()));
      EXPECT_THAT(info.cluster_uuid, Not(IsEmpty()));
    }
  }
  EXPECT_THAT(DeviceDescription::FromProto(result->ToProto()),
              IsOkAndHolds(*result));
}

TEST(CudaExecutorTest, GetCudaKernel) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  auto cuda_executor = dynamic_cast<CudaExecutor*>(executor);
  ASSERT_NE(cuda_executor, nullptr);

  auto verify_kernel = [&](const KernelLoaderSpec& spec) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Kernel> kernel,
                         executor->LoadKernel(spec));
    EXPECT_THAT(cuda_executor->GetCudaKernel(kernel.get()),
                absl_testing::IsOkAndHolds(kernel.get()));

    cuda_executor->UnloadKernel(kernel.get());
    EXPECT_THAT(cuda_executor->GetCudaKernel(kernel.get()),
                absl_testing::StatusIs(absl::StatusCode::kNotFound));

    EXPECT_THAT(cuda_executor->GetCudaKernel(nullptr),
                absl_testing::StatusIs(absl::StatusCode::kNotFound));
  };

  ASSERT_OK_AND_ASSIGN(KernelLoaderSpec add,
                       GetAddI32TestKernelSpec(cuda::kCudaPlatformId));
  verify_kernel(add);
  verify_kernel(GetAddI32PtxKernelSpec());
}

TEST(CudaExecutorTest, GetKernelParamOffset) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  auto* cuda_executor = dynamic_cast<CudaExecutor*>(executor);
  ASSERT_NE(cuda_executor, nullptr);

  ASSERT_OK_AND_ASSIGN(KernelLoaderSpec add,
                       GetAddI32TestKernelSpec(cuda::kCudaPlatformId));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Kernel> kernel,
                       executor->LoadKernel(add));
  ASSERT_OK_AND_ASSIGN(const CudaKernel* cuda_kernel,
                       cuda_executor->GetCudaKernel(kernel.get()));
  CUfunction func = cuda_kernel->gpu_function();

  if (executor->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 4, 0}) {
    EXPECT_THAT(cuda_executor->GetKernelParamOffset(func, 0),
                absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
    return;
  }

  ASSERT_OK_AND_ASSIGN(size_t offset0,
                       cuda_executor->GetKernelParamOffset(func, 0));
  ASSERT_OK_AND_ASSIGN(size_t offset1,
                       cuda_executor->GetKernelParamOffset(func, 1));
  ASSERT_OK_AND_ASSIGN(size_t offset2,
                       cuda_executor->GetKernelParamOffset(func, 2));
  EXPECT_LT(offset0, offset1);
  EXPECT_LT(offset1, offset2);
  EXPECT_THAT(cuda_executor->GetKernelParamOffset(func, 99),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CudaExecutorTest, CreateUnifiedMemoryAllocatorWorks) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocator> allocator,
                       executor->CreateMemoryAllocator(MemorySpace::kUnified));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                       allocator->Allocate(1024));
  EXPECT_NE(allocation->address().opaque(), nullptr);
  EXPECT_EQ(allocation->address().size(), 1024);
}

TEST(CudaExecutorTest, CreateHostMemoryAllocatorWorks) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocator> allocator,
                       executor->CreateMemoryAllocator(MemorySpace::kHost));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                       allocator->Allocate(1024));
  EXPECT_NE(allocation->address().opaque(), nullptr);
  EXPECT_EQ(allocation->address().size(), 1024);
}

TEST(CudaExecutorTest, CreateCollectiveMemoryAllocatorWorks) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MemoryAllocator> allocator,
      executor->CreateMemoryAllocator(MemorySpace::kCollective));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                       allocator->Allocate(1024));
  EXPECT_NE(allocation->address().opaque(), nullptr);
  EXPECT_GE(allocation->address().size(), 1024);
}

TEST(CudaExecutorTest, CreateLocalityDomainMemoryAllocatorWorks) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  const int domain_count =
      executor->GetDeviceDescription().locality_domain_count();
  if (domain_count < 2) {
    EXPECT_THAT(executor->CreateLocalityDomainMemoryAllocator(0),
                Not(absl_testing::IsOk()));
    return;
  }
  for (int locality_domain_id = 0; locality_domain_id < domain_count;
       ++locality_domain_id) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<MemoryAllocator> allocator,
        executor->CreateLocalityDomainMemoryAllocator(locality_domain_id));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                         allocator->Allocate(1024));
    EXPECT_NE(allocation->address().opaque(), nullptr);
    EXPECT_GE(allocation->address().size(), 1024);
  }
}

TEST(CudaExecutorTest, CreateLocalityDomainMemoryAllocatorRejectsInvalidId) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  const int domain_count =
      executor->GetDeviceDescription().locality_domain_count();
  if (domain_count < 2) {
    GTEST_SKIP() << "Requires a GPU with at least two locality domains";
  }
  EXPECT_THAT(executor->CreateLocalityDomainMemoryAllocator(-1),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(executor->CreateLocalityDomainMemoryAllocator(domain_count),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CudaExecutorTest, DisabledVmmRejectsLocalityDomainAllocator) {
  const bool was_disabled =
      xla::GetDebugOptionsFromFlags().xla_gpu_experimental_vmm_disabled();
  std::vector<tsl::Flag> flags;
  xla::AppendDebugOptionsFlags(&flags);
  auto set_vmm_disabled = [&](bool disabled) {
    std::vector<std::string> args = {
        disabled ? "--xla_gpu_experimental_vmm_disabled=true"
                 : "--xla_gpu_experimental_vmm_disabled=false"};
    EXPECT_TRUE(tsl::Flags::Parse(args, flags));
    EXPECT_TRUE(args.empty());
  };
  absl::Cleanup restore_flag = [&] { set_vmm_disabled(was_disabled); };
  set_vmm_disabled(true);

  // Use a fresh executor: cached executors retain the options from Init().
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_GT(platform->VisibleDeviceCount(), 0);
  CudaExecutor executor(platform, /*device_ordinal=*/0);
  ASSERT_OK(executor.Init());
  const DeviceDescription& device = executor.GetDeviceDescription();
  if (std::min(device.driver_version(), device.compile_time_toolkit_version()) <
      SemanticVersion{13, 4, 0}) {
    GTEST_SKIP() << "Requires CUDA toolkit and driver 13.4 or newer";
  }
  if (device.locality_domain_count() < 2) {
    GTEST_SKIP() << "Requires a GPU with at least two locality domains";
  }
  // Locality-domain placement needs VMM; the allocator must be rejected at
  // creation rather than silently falling back to whole-device memory.
  EXPECT_THAT(executor.CreateLocalityDomainMemoryAllocator(0),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CudaExecutorTest, AllocateArrayReturnsRequestedSize) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  DeviceAddress<uint64_t> buffer = executor->AllocateScalar<uint64_t>();
  ASSERT_NE(buffer.opaque(), nullptr);
  EXPECT_EQ(buffer.size(), sizeof(uint64_t));
  EXPECT_NE(buffer.payload(), 0);
  executor->Deallocate(&buffer);
}

// TODO: b/420735471 - Enable test once fixed.
TEST(CudaExecutorTest,
     DISABLED_CreateCollectiveMemoryAllocatorFailsForExcessiveSize) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<MemoryAllocator> allocator,
      executor->CreateMemoryAllocator(MemorySpace::kCollective));
  constexpr uint64_t kTooBig = 1125899906842624;  // 1 PiB
  EXPECT_THAT(
      allocator->Allocate(kTooBig),
      absl_testing::StatusIs(
          _, AnyOf(HasSubstr("failed to allocate 1.00PiB (1125899906842624 "
                             "bytes) from device collective memory:"),
                   HasSubstr("out of memory"))));
}

TEST(CudaExecutorTest, CreateUnsupportedMemoryAllocatorsFail) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  EXPECT_THAT(executor->CreateMemoryAllocator(MemorySpace::kDevice),
              Not(absl_testing::IsOk()));
}

TEST(CudaExecutorTest, GetPointerMemorySpaceWorksWithUnifiedMemory) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  ASSERT_OK_AND_ASSIGN(auto unified_memory_allocator,
                       executor->CreateMemoryAllocator(MemorySpace::kUnified));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                       unified_memory_allocator->Allocate(256));
  EXPECT_THAT(executor->GetPointerMemorySpace(allocation->address().opaque()),
              absl_testing::IsOkAndHolds(MemorySpace::kUnified));
}

TEST(CudaExecutorTest, GetPointerMemorySpaceWorksWithHostMemory) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                       executor->HostMemoryAllocate(256));
  EXPECT_THAT(executor->GetPointerMemorySpace(allocation->address().opaque()),
              absl_testing::IsOkAndHolds(MemorySpace::kHost));
}

TEST(CudaExecutorTest, GetPointerMemorySpaceWorksWithDeviceAddress) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  DeviceAddressBase allocation = executor->Allocate(256);
  EXPECT_NE(allocation.opaque(), nullptr);
  EXPECT_THAT(executor->GetPointerMemorySpace(allocation.opaque()),
              absl_testing::IsOkAndHolds(MemorySpace::kDevice));
}

TEST(CudaExecutorTest, IsHostMemoryPinnedWorksWithRegisteredHostMemory) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  constexpr size_t kSize = 64 * 1024;
  std::vector<uint8_t> buffer(kSize);
  // Pageable host memory isn't pinned until we register it.
  EXPECT_FALSE(executor->IsHostMemoryPinned(buffer.data(), buffer.size()));

  ASSERT_TRUE(executor->HostMemoryRegister(buffer.data(), buffer.size()));
  EXPECT_TRUE(executor->IsHostMemoryPinned(buffer.data(), buffer.size()));
  EXPECT_TRUE(executor->IsHostMemoryPinned(buffer.data() + 1024, 4096));
  EXPECT_FALSE(executor->IsHostMemoryPinned(buffer.data(), 0));
  EXPECT_FALSE(executor->IsHostMemoryPinned(buffer.data() + kSize / 2, kSize));

  ASSERT_TRUE(executor->HostMemoryUnregister(buffer.data()));
  EXPECT_FALSE(executor->IsHostMemoryPinned(buffer.data(), buffer.size()));
}

// With XLA_CUDA_REGISTER_HOST_MEMORY_IN_SHARED_CONTEXT=0, which the BUILD
// target sets for this test, host memory is registered in the primary context
// (see cuda_executor_shared_context_test for the default).
TEST(CudaExecutorTest, HostMemoryRegisterUsesPrimaryContextIfSharedDisabled) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  CUcontext primary = nullptr;
  {
    std::unique_ptr<ActivateContext> activation = executor->Activate();
    ASSERT_EQ(cuCtxGetCurrent(&primary), CUDA_SUCCESS);
  }

  std::vector<uint8_t> buffer(64 * 1024);
  ASSERT_TRUE(executor->HostMemoryRegister(buffer.data(), buffer.size()));
  CUcontext context = nullptr;
  EXPECT_EQ(cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT,
                                  reinterpret_cast<CUdeviceptr>(buffer.data())),
            CUDA_SUCCESS);
  EXPECT_EQ(context, primary);
  ASSERT_TRUE(executor->HostMemoryUnregister(buffer.data()));
}

TEST(CudaExecutorTest, IsHostMemoryPinnedWorksWithHostMemory) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                       executor->HostMemoryAllocate(256));
  EXPECT_TRUE(
      executor->IsHostMemoryPinned(allocation->address().opaque(), 256));
}

TEST(CudaExecutorTest, IsHostMemoryPinnedIsFalseForDeviceAddress) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  DeviceAddressBase allocation = executor->Allocate(256);
  ASSERT_NE(allocation.opaque(), nullptr);
  EXPECT_FALSE(executor->IsHostMemoryPinned(allocation.opaque(), 256));
  executor->Deallocate(&allocation);
}

TEST(CudaExecutorTest, AllocateCollectiveMemoryWithDeviceAllocator) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  auto cuda_executor = dynamic_cast<CudaExecutor*>(executor);
  ASSERT_NE(cuda_executor, nullptr);
  DeviceAddressBase ptr =
      cuda_executor->Allocate(1024, static_cast<int>(MemorySpace::kCollective));

  EXPECT_NE(ptr.opaque(), nullptr);
  ASSERT_OK_AND_ASSIGN(size_t granularity, cuda_executor->GetVmmGranularity());
  EXPECT_EQ(ptr.size(), granularity);
  EXPECT_THAT(executor->GetPointerMemorySpace(ptr.opaque()),
              absl_testing::IsOkAndHolds(MemorySpace::kDevice));

  ASSERT_OK_AND_ASSIGN(CudaExecutor::VmmMemoryHandle handle,
                       cuda_executor->RetainVmmMemoryHandle(ptr.opaque()));
  EXPECT_NE(handle.handle(), 0);
  cuda_executor->Deallocate(&ptr);
}

TEST(CudaExecutorTest, MultipleExecutorsForSameDevice) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_GT(platform->VisibleDeviceCount(), 0);

  // Create multiple executors for device 0, bypassing the platform cache.
  // This simulates the scenario where multiple PjRt clients are created
  // without preallocation for the same physical GPU.
  constexpr int kNumExecutors = 3;
  std::vector<std::unique_ptr<CudaExecutor>> executors;
  for (int i = 0; i < kNumExecutors; ++i) {
    auto executor =
        std::make_unique<CudaExecutor>(platform, /*device_ordinal=*/0);
    ASSERT_THAT(executor->Init(), absl_testing::IsOk());
    executors.push_back(std::move(executor));
  }

  // Verify all executors can create device descriptions and allocate memory.
  for (int i = 0; i < kNumExecutors; ++i) {
    ASSERT_OK_AND_ASSIGN(auto desc, executors[i]->CreateDeviceDescription());
    EXPECT_THAT(desc->name(), Not(IsEmpty()));

    DeviceAddressBase ptr = executors[i]->Allocate(1024, /*memory_space=*/0);
    EXPECT_NE(ptr.opaque(), nullptr);
    executors[i]->Deallocate(&ptr);

    // Allocate collective memory through the device allocator.
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<MemoryAllocator> collective_allocator,
        executors[i]->CreateMemoryAllocator(MemorySpace::kCollective));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<MemoryAllocation> collective_allocation,
        collective_allocator->Allocate(4096));
    EXPECT_NE(collective_allocation->address().opaque(), nullptr);
  }
}

TEST(CudaExecutorTest, DisabledVmmRejectsReservationAndPhysicalAllocation) {
  const bool was_disabled =
      xla::GetDebugOptionsFromFlags().xla_gpu_experimental_vmm_disabled();
  std::vector<tsl::Flag> flags;
  xla::AppendDebugOptionsFlags(&flags);
  auto set_vmm_disabled = [&](bool disabled) {
    std::vector<std::string> args = {
        disabled ? "--xla_gpu_experimental_vmm_disabled=true"
                 : "--xla_gpu_experimental_vmm_disabled=false"};
    EXPECT_TRUE(tsl::Flags::Parse(args, flags));
    EXPECT_TRUE(args.empty());
  };
  absl::Cleanup restore_flag = [&] { set_vmm_disabled(was_disabled); };
  set_vmm_disabled(true);

  // Use a fresh executor: cached executors retain the options from Init().
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_GT(platform->VisibleDeviceCount(), 0);
  CudaExecutor executor(platform, /*device_ordinal=*/0);
  ASSERT_OK(executor.Init());
  EXPECT_THAT(executor.CreateMemoryReservation(4096),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(executor.CreatePhysicalMemoryAllocation(4096),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));

  // A caller falling back from reservation mode can still allocate normally.
  DeviceAddressBase memory = executor.Allocate(4096, /*memory_space=*/0);
  EXPECT_NE(memory.opaque(), nullptr);
  executor.Deallocate(&memory);

  // cuMemAlloc has no alignment parameter, so pin what the driver hands out.
  // Keep the buffers live together so neighboring allocations are checked.
  constexpr uint64_t kSizes[] = {1, 16, 16, 16, 16, 64, 100, 4096};
  std::vector<DeviceAddressBase> buffers;
  for (uint64_t size : kSizes) {
    DeviceAddressBase small = executor.Allocate(size, /*memory_space=*/0);
    ASSERT_FALSE(small.is_null()) << "size " << size;
    buffers.push_back(small);
  }
  for (DeviceAddressBase& small : buffers) {
    EXPECT_EQ(
        reinterpret_cast<uintptr_t>(small.opaque()) % kDeviceMemoryAlignBytes,
        0)
        << small.opaque();
    executor.Deallocate(&small);
  }
}

// Reservations and physical allocations created through the executor use its
// probed options, map together, and GetAllocationRange describes the mapping
// backing a pointer rather than the whole reservation.
TEST(CudaExecutorTest, ReservationMapsPhysicalMemoryAndReportsMappingRange) {
  if (xla::GetDebugOptionsFromFlags().xla_gpu_experimental_vmm_disabled()) {
    GTEST_SKIP() << "CUDA VMM is disabled";
  }
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  auto cuda_executor = dynamic_cast<CudaExecutor*>(executor);
  ASSERT_NE(cuda_executor, nullptr);

  // A one-byte reservation is padded to exactly one granule.
  ASSERT_OK_AND_ASSIGN(auto one_granule, executor->CreateMemoryReservation(1));
  const size_t granularity = one_granule->granularity();
  ASSERT_GT(granularity, 0);
  EXPECT_EQ(one_granule->address().size(), granularity);

  // Reserve two granules and back only the first with physical memory.
  ASSERT_OK_AND_ASSIGN(auto reservation,
                       executor->CreateMemoryReservation(2 * granularity));
  ASSERT_EQ(reservation->address().size(), 2 * granularity);
  ASSERT_OK_AND_ASSIGN(auto physical,
                       executor->CreatePhysicalMemoryAllocation(granularity));
  ASSERT_EQ(physical->address().size(), granularity);
  ASSERT_OK_AND_ASSIGN(
      auto mapping,
      reservation->MapTo(/*reservation_offset=*/0, /*allocation_offset=*/0,
                         granularity, *physical));
  DeviceAddressBase mapped = mapping.mapped_address();
  EXPECT_EQ(mapped.opaque(), reservation->address().opaque());
  EXPECT_EQ(mapped.size(), granularity);

  // The mapped prefix is accessible from the device.
  std::vector<uint8_t> pattern(granularity, 0xAB);
  ASSERT_OK(
      executor->SynchronousMemcpyH2D(pattern.data(), granularity, &mapped));
  std::vector<uint8_t> readback(granularity);
  ASSERT_OK(
      executor->SynchronousMemcpyD2H(mapped, granularity, readback.data()));
  EXPECT_EQ(readback, pattern);

  // RANGE_* attributes would report the whole two-granule reservation.
  ASSERT_OK_AND_ASSIGN(DeviceAddressBase range,
                       cuda_executor->GetAllocationRange(mapped.opaque()));
  EXPECT_EQ(range.opaque(), mapped.opaque());
  EXPECT_EQ(range.size(), granularity);
}

TEST(CudaExecutorTest, RetainVmmMemoryHandleForDefaultDeviceMemory) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  auto cuda_executor = dynamic_cast<CudaExecutor*>(executor);
  ASSERT_NE(cuda_executor, nullptr);
  DeviceAddressBase ptr =
      cuda_executor->Allocate(1024, static_cast<int>(MemorySpace::kDevice));

  EXPECT_NE(ptr.opaque(), nullptr);
  ASSERT_OK_AND_ASSIGN(size_t granularity, cuda_executor->GetVmmGranularity());
  EXPECT_EQ(ptr.size(), granularity);

  ASSERT_OK_AND_ASSIGN(CudaExecutor::VmmMemoryHandle handle,
                       cuda_executor->RetainVmmMemoryHandle(ptr.opaque()));
  EXPECT_NE(handle.handle(), 0);
  cuda_executor->Deallocate(&ptr);
}

TEST(CudaExecutorTest, ExportDmaBuf) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  auto* cuda_executor = dynamic_cast<CudaExecutor*>(executor);
  ASSERT_NE(cuda_executor, nullptr);

  DeviceAddressBase ptr =
      cuda_executor->Allocate(8192, static_cast<int>(MemorySpace::kDevice));
  ASSERT_NE(ptr.opaque(), nullptr);
  absl::Cleanup cleanup = [&] { cuda_executor->Deallocate(&ptr); };

  if (!cuda_executor->is_dma_buf_supported()) {
    EXPECT_THAT(cuda_executor->ExportDmaBuf(ptr),
                StatusIs(absl::StatusCode::kUnimplemented));
    GTEST_SKIP() << "dma-buf export not supported on this device.";
  }

  // Export a non-page-aligned sub-slice and verify the returned offset and fd
  // lifecycle.
  constexpr uint64_t kSubOffset = 256;
  constexpr uint64_t kSubSize = 512;
  DeviceAddressBase sub(static_cast<char*>(ptr.opaque()) + kSubOffset,
                        kSubSize);
  int sub_fd = -1;
  {
    ASSERT_OK_AND_ASSIGN(DmaBuf sub_buf, cuda_executor->ExportDmaBuf(sub));
    sub_fd = sub_buf.fd();
    EXPECT_GE(sub_fd, 0);
#if defined(__linux__)
    const int64_t page_size = sysconf(_SC_PAGESIZE);
    ASSERT_GT(page_size, 0);
    EXPECT_EQ(sub_buf.offset(), reinterpret_cast<uintptr_t>(sub.opaque()) %
                                    static_cast<uint64_t>(page_size));
    char link_target[64] = {};
    const ssize_t link_len =
        readlink(absl::StrCat("/proc/self/fd/", sub_fd).c_str(), link_target,
                 sizeof(link_target) - 1);
    ASSERT_GT(link_len, 0);
    EXPECT_THAT(absl::string_view(link_target, link_len), HasSubstr("dmabuf"));
    const off_t dmabuf_size = lseek(sub_fd, 0, SEEK_END);
    ASSERT_NE(dmabuf_size, static_cast<off_t>(-1));
    EXPECT_EQ(sub_buf.size(), static_cast<uint64_t>(dmabuf_size));
    EXPECT_GE(static_cast<uint64_t>(dmabuf_size), sub_buf.offset() + kSubSize);
#endif
  }
#if defined(__linux__)
  EXPECT_EQ(fcntl(sub_fd, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
#endif
}

TEST(CudaExecutorTest, ExportDmaBufRejectsEmptyRange) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  auto* cuda_executor = dynamic_cast<CudaExecutor*>(executor);
  ASSERT_NE(cuda_executor, nullptr);

  const absl::StatusCode expected_code =
      cuda_executor->is_dma_buf_supported() ? absl::StatusCode::kInvalidArgument
                                            : absl::StatusCode::kUnimplemented;
  EXPECT_THAT(cuda_executor->ExportDmaBuf(DeviceAddressBase()),
              StatusIs(expected_code));
}
}  // namespace
}  // namespace stream_executor::gpu
