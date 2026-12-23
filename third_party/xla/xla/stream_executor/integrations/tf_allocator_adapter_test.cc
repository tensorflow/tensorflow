/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/stream_executor/integrations/tf_allocator_adapter.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/container/node_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/platform/statusor.h"

namespace stream_executor {
namespace {

// Each allocation will have an incrementing address.
class TestAllocator : public tsl::Allocator {
 public:
  explicit TestAllocator(
      size_t start_address,
      std::shared_ptr<absl::flat_hash_set<void*>> allocations = nullptr)
      : start_address_(start_address), allocations_(allocations) {
    if (allocations_ == nullptr) {
      allocations_ = std::make_shared<absl::flat_hash_set<void*>>();
    }
  }

  std::string Name() override { return "test"; }

  void* AllocateRaw(size_t alignment, size_t num_bytes) override {
    void* ptr = reinterpret_cast<void*>(++start_address_);
    allocations_->insert(ptr);
    return ptr;
  }

  void DeallocateRaw(void* ptr) override {
    auto it = allocations_->find(ptr);
    if (it == allocations_->end()) {
      ADD_FAILURE() << "Allocation not found (double free?)";
    } else {
      allocations_->erase(it);
    }
  }

 private:
  size_t start_address_;
  std::shared_ptr<absl::flat_hash_set<void*>> allocations_;
};

TEST(MultiDeviceAdapter, UsesCorrectAllocator) {
  ASSERT_OK_AND_ASSIGN(auto* platform, xla::PlatformUtil::GetDefaultPlatform());
  ASSERT_OK_AND_ASSIGN(std::vector<StreamExecutor*> executors,
                       xla::PlatformUtil::GetStreamExecutors(platform));
  ASSERT_OK_AND_ASSIGN(auto stream, executors[0]->CreateStream());

  auto alloc0 = std::make_shared<TestAllocator>(0x1000);
  auto alloc1 = std::make_shared<TestAllocator>(0x2000);
  std::vector<MultiDeviceAdapter::AllocatorInfo> infos;
  infos.push_back({alloc0, stream.get(),
                   /*memory_space=*/0, /*device_ordinal=*/0});
  infos.push_back({alloc1, stream.get(),
                   /*memory_space=*/0, /*device_ordinal=*/1});
  infos.push_back({std::make_shared<TestAllocator>(0x3000), stream.get(),
                   /*memory_space=*/1, /*device_ordinal=*/0});
  infos.push_back({std::make_shared<TestAllocator>(0x4000), stream.get(),
                   /*memory_space=*/1, /*device_ordinal=*/1});
  auto multi_device_adapter =
      std::make_unique<MultiDeviceAdapter>(platform, std::move(infos));
  DeviceAddressAllocator* allocator = multi_device_adapter.get();

  ASSERT_OK_AND_ASSIGN(Stream * stream0,
                       allocator->GetStream(/*device_ordinal=*/0));
  EXPECT_EQ(stream0, stream.get());
  ASSERT_OK_AND_ASSIGN(Stream * stream1,
                       allocator->GetStream(/*device_ordinal=*/1));
  EXPECT_EQ(stream1, stream.get());

  ASSERT_OK_AND_ASSIGN(
      tsl::Allocator * underlying0,
      multi_device_adapter->GetAllocator(/*device_ordinal=*/0));
  EXPECT_EQ(underlying0, alloc0.get());
  ASSERT_OK_AND_ASSIGN(
      tsl::Allocator * underlying1,
      multi_device_adapter->GetAllocator(/*device_ordinal=*/1));
  EXPECT_EQ(underlying1, alloc1.get());

  ASSERT_OK_AND_ASSIGN(
      ScopedDeviceAddress<uint8_t> buff0,
      allocator->Allocate(/*device_ordinal=*/0, 4, false, /*memory_space=*/0));
  CHECK_EQ(reinterpret_cast<size_t>(buff0->opaque()), 0x1001);
  ASSERT_OK_AND_ASSIGN(
      ScopedDeviceAddress<uint8_t> buff1,
      allocator->Allocate(/*device_ordinal=*/0, 4, false, /*memory_space=*/0));
  CHECK_EQ(reinterpret_cast<size_t>(buff1->opaque()), 0x1002);
  ASSERT_OK_AND_ASSIGN(
      ScopedDeviceAddress<uint8_t> buff2,
      allocator->Allocate(/*device_ordinal=*/0, 4, false, /*memory_space=*/1));
  CHECK_EQ(reinterpret_cast<size_t>(buff2->opaque()), 0x3001);
  ASSERT_OK_AND_ASSIGN(
      ScopedDeviceAddress<uint8_t> buff3,
      allocator->Allocate(/*device_ordinal=*/1, 4, false, /*memory_space=*/0));
  CHECK_EQ(reinterpret_cast<size_t>(buff3->opaque()), 0x2001);
  ASSERT_OK_AND_ASSIGN(
      ScopedDeviceAddress<uint8_t> buff4,
      allocator->Allocate(/*device_ordinal=*/1, 4, false, /*memory_space=*/1));
  CHECK_EQ(reinterpret_cast<size_t>(buff4->opaque()), 0x4001);
}

TEST(MultiDeviceAdapter, DeallocationWithDifferentAllocator) {
  ASSERT_OK_AND_ASSIGN(auto* platform, xla::PlatformUtil::GetDefaultPlatform());
  ASSERT_OK_AND_ASSIGN(std::vector<StreamExecutor*> executors,
                       xla::PlatformUtil::GetStreamExecutors(platform));
  ASSERT_OK_AND_ASSIGN(auto stream, executors[0]->CreateStream());

  std::shared_ptr<absl::flat_hash_set<void*>> allocations =
      std::make_shared<absl::flat_hash_set<void*>>();
  std::vector<MultiDeviceAdapter::AllocatorInfo> info_allocator;
  info_allocator.push_back(
      {std::make_shared<TestAllocator>(0x1000, allocations), stream.get(),
       /*memory_space=*/0, /*device_ordinal=*/0});

  std::unique_ptr<DeviceAddressAllocator> allocator =
      std::make_unique<MultiDeviceAdapter>(platform, std::move(info_allocator));

  std::vector<MultiDeviceAdapter::AllocatorInfo> info_deallocator;
  info_deallocator.push_back(
      {std::make_shared<TestAllocator>(0x1000, allocations), stream.get(),
       /*memory_space=*/0, /*device_ordinal=*/0});
  std::unique_ptr<DeviceAddressAllocator> deallocator =
      std::make_unique<MultiDeviceAdapter>(platform,
                                           std::move(info_deallocator));

  ASSERT_OK_AND_ASSIGN(
      ScopedDeviceAddress<uint8_t> buff0,
      allocator->Allocate(/*device_ordinal=*/0, 4, false, /*memory_space=*/0));
  CHECK_EQ(allocations->size(), 1);
  CHECK_EQ(reinterpret_cast<size_t>(buff0->opaque()), 0x1001);

  CHECK_OK(deallocator->Deallocate(/*device_ordinal=*/0, buff0.cref()));
  CHECK_EQ(allocations->size(), 0);

  // Place back memory pointer to remove it during with ScopedDeviceAddress
  // destruction.
  allocations->insert(buff0->opaque());
}

TEST(MultiDeviceAdapter, ChecksAllocatorPresenceByMemorySpace) {
  ASSERT_OK_AND_ASSIGN(auto* platform, xla::PlatformUtil::GetDefaultPlatform());
  ASSERT_OK_AND_ASSIGN(std::vector<StreamExecutor*> executors,
                       xla::PlatformUtil::GetStreamExecutors(platform));
  ASSERT_OK_AND_ASSIGN(auto stream, executors[0]->CreateStream());

  auto default_allocator = std::make_shared<TestAllocator>(0x1000);
  auto domain_allocator = std::make_shared<TestAllocator>(0x2000);
  std::vector<MultiDeviceAdapter::AllocatorInfo> infos;
  infos.push_back({default_allocator, stream.get(),
                   /*memory_space=*/0, /*device_ordinal=*/0});
  infos.push_back({domain_allocator, stream.get(),
                   /*memory_space=*/16, /*device_ordinal=*/0});
  MultiDeviceAdapter adapter(platform, std::move(infos));

  EXPECT_TRUE(adapter.HasAllocator(/*device_ordinal=*/0, /*memory_space=*/0));
  EXPECT_TRUE(adapter.HasAllocator(/*device_ordinal=*/0, /*memory_space=*/16));
  EXPECT_FALSE(adapter.HasAllocator(/*device_ordinal=*/0, /*memory_space=*/17));
  EXPECT_FALSE(adapter.HasAllocator(/*device_ordinal=*/1, /*memory_space=*/16));
  EXPECT_FALSE(
      adapter.HasAllocator(/*device_ordinal=*/-1, /*memory_space=*/16));
}

TEST(MemoryAllocationError, IsMemoryAllocationError) {
  EXPECT_TRUE(IsMemoryAllocationError(MemoryAllocationError(
      /*device_ordinal=*/0,
      /*size=*/100, /*allocator_name=*/"test_allocator",
      /*is_host_mem=*/false)));
  EXPECT_FALSE(IsMemoryAllocationError(absl::OkStatus()));
  EXPECT_FALSE(IsMemoryAllocationError(absl::InternalError("")));
}

}  // namespace
}  // namespace stream_executor
