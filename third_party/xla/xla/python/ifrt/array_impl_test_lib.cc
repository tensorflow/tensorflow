/* Copyright 2022 The OpenXLA Authors.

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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/flags/flag.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/array_spec.h"
#include "xla/python/ifrt/cleanup.h"
#include "xla/python/ifrt/client.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/index.h"
#include "xla/python/ifrt/index_domain.h"
#include "xla/python/ifrt/layout.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt/test_util.h"
#include "xla/python/ifrt/user_context.h"
#include "xla/python/ifrt/value.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla_data.pb.h"

ABSL_FLAG(std::string, ifrt_test_device_kind_for_string, "cpu",
          "The device kind to use for tests that store strings. If empty, use "
          "the default device kind.");

ABSL_FLAG(std::optional<std::string>, ifrt_test_memory_kind_for_string,
          std::nullopt, "The memory kind to use for tests that store strings.");

namespace xla {
namespace ifrt {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AnyOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::testing::SizeIs;

// Returns a list of non-addressable devices in the client.
std::vector<Device*> GetNonAddressableDevices(Client* client) {
  std::vector<Device*> devices;
  for (auto* device : client->devices()) {
    if (!device->IsAddressable()) {
      devices.push_back(device);
    }
  }
  return devices;
}

// Returns all addressable devices in the client that can store strings.
std::vector<Device*> GetAddressableDevicesForString(Client* client) {
  const std::string device_kind =
      absl::GetFlag(FLAGS_ifrt_test_device_kind_for_string);
  std::vector<Device*> devices;
  if (device_kind.empty()) {
    devices.reserve(client->addressable_devices().size());
    for (const auto& device : client->addressable_devices()) {
      devices.push_back(device);
    }
  } else {
    for (const auto& device : client->GetAllDevices()) {
      if (device->IsAddressable() && device->Kind() == device_kind) {
        devices.push_back(device);
      }
    }
  }
  return devices;
}

TEST(ArrayImplTest, MakeArrayFromHostBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  UserContextScope user_context_scope(test_util::MakeUserContext(100));

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(
          data->data(), dtype, shape,
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  EXPECT_EQ(array->dtype(), dtype);
  EXPECT_EQ(array->shape(), shape);
  EXPECT_EQ(array->shared_ptr_sharding().get(), sharding.get());
  EXPECT_EQ(array->user_context()->Id(), UserContextId(100));
}

TEST(ArrayImplTest, MakeArrayFromHostBufferWithCustomLayout) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  TF_ASSERT_OK_AND_ASSIGN(CustomLayoutRef layout,
                          client->GetDefaultLayout(dtype, shape, sharding));
  UserContextScope user_context_scope(test_util::MakeUserContext(100));

  TF_ASSERT_OK_AND_ASSIGN(
      auto array, client->MakeArrayFromHostBuffer(
                      data->data(), dtype, shape,
                      /*byte_strides=*/std::nullopt, sharding, layout,
                      Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                      /*host_buffer_hold=*/nullptr));

  EXPECT_EQ(array->dtype(), dtype);
  EXPECT_EQ(array->shape(), shape);
  EXPECT_EQ(array->shared_ptr_sharding().get(), sharding.get());
  // The created array currently only needs to have an equivalent layout to the
  // requested layout.
  // TODO(hyeontaek): Tighten this check to verify `array->layout().get() ==
  // layout.get()` to make it consistent with array sharding handling.
  EXPECT_THAT(EquivalentLayouts(dtype, shape, sharding, array->layout(), dtype,
                                shape, sharding, layout),
              IsOkAndHolds(true));
  EXPECT_EQ(array->user_context()->Id(), UserContextId(100));
}

TEST(ArrayImplTest,
     MakeArrayFromHostBufferWithAddressableAndNonAddressableDevice) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  std::vector<Device*> non_addressable_devices =
      GetNonAddressableDevices(client.get());
  if (non_addressable_devices.empty()) {
    GTEST_SKIP() << "Skipping test; needs at least 1 non-addressable device.";
  }

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);

  std::vector<Device*> devices;
  devices.reserve(2);
  devices.push_back(non_addressable_devices.at(0));
  devices.push_back(client->addressable_devices().at(0));
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList(devices));
  ShardingRef sharding =
      ConcreteEvenSharding::Create(std::move(device_list), MemoryKind(), shape,
                                   /*shard_shape=*/shape,
                                   /*is_fully_replicated=*/true);
  UserContextScope user_context_scope(test_util::MakeUserContext(100));

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(
          data->data(), dtype, shape,
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  EXPECT_EQ(array->dtype(), dtype);
  EXPECT_EQ(array->shape(), shape);
  EXPECT_EQ(array->shared_ptr_sharding().get(), sharding.get());
  EXPECT_EQ(array->user_context()->Id(), UserContextId(100));
}

class ArrayImplWithHostBufferSemanticsTest
    : public testing::TestWithParam<Client::HostBufferSemantics> {};

TEST_P(ArrayImplWithHostBufferSemanticsTest,
       MakeArrayFromHostBufferCallsWithOnDoneWithHostBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  Client::HostBufferSemantics semantics = GetParam();

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());

  absl::Notification done_with_host_buffer;
  std::shared_ptr<const void> host_buffer_hold =
      MakeSharedCleanup([&]() { done_with_host_buffer.Notify(); });

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(data->data(), dtype, shape,
                                      /*byte_strides=*/std::nullopt, sharding,
                                      /*layout=*/nullptr, semantics,
                                      std::move(host_buffer_hold)));

  // Regardless of the host buffer semantics chosen, the host buffer must not be
  // used by the runtime once `host_buffer_hold` has been released.
  if (semantics == Client::HostBufferSemantics::kImmutableZeroCopy) {
    // `host_buffer_hold` is released only when the `Array` is destroyed
    // if the runtime implements `kImmutableZeroCopy`. A deadlock will occur if
    // we keep the `Array` instance.
    array.reset();

    // `done_with_host_buffer` is very likely to have been called after
    // sleeping. This method has false positives (sleeping was not long enough
    // for the callback to be called asynchronously), but it may greatly
    // increases the chance of detecting an incorrect implementation as a form
    // of test flakes.
    absl::SleepFor(absl::Seconds(3));
    ASSERT_TRUE(done_with_host_buffer.HasBeenNotified());
  } else {
    done_with_host_buffer.WaitForNotification();
  }
  data = nullptr;
  // There should be no use-after-free.
}

INSTANTIATE_TEST_CASE_P(
    AllHostBufferSemantics, ArrayImplWithHostBufferSemanticsTest,
    testing::Values(
        Client::HostBufferSemantics::kImmutableOnlyDuringCall,
        Client::HostBufferSemantics::kImmutableUntilTransferCompletes,
        Client::HostBufferSemantics::kImmutableZeroCopy));

TEST(ArrayImplTest, MakeArrayFromHostBufferImmutableOnlyDuringCall) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());

  absl::Notification done_with_host_buffer;
  std::shared_ptr<const void> host_buffer_hold = MakeSharedCleanup([&]() {
    // Sleeping facilitates testing if `MakeArrayFromHostBuffer()` releases
    // `host_buffer_hold` synchronously before returning. This
    // method has false negatives (when a call to
    // `done_with_host_buffer.HasBeenNotified()` is delayed), but it may
    // greatly increases the chance of detecting an incorrect implementation
    // as a form of test flakes.
    absl::SleepFor(absl::Seconds(3));

    done_with_host_buffer.Notify();
  });

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(
          data->data(), dtype, shape,
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          std::move(host_buffer_hold)));

  // `host_buffer_hold` should have been released before returning from
  // `MakeArrayFromHostBuffer`.
  ASSERT_TRUE(done_with_host_buffer.HasBeenNotified());
  data = nullptr;
  // There should be no use-after-free.
}

TEST(ArrayImplTest, MakeArrayFromHostBufferReleasesCaptureDuringCall) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);

  {
    Device* device = client->addressable_devices().at(0);
    ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
    std::shared_ptr<int> hold = std::make_shared<int>(42);
    int call_count = 0;

    ASSERT_OK_AND_ASSIGN(
        ArrayRef array,
        client->MakeArrayFromHostBuffer(
            data.data(), dtype, shape, /*byte_strides=*/std::nullopt, sharding,
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            MakeSharedCleanup([hold, &call_count]() { ++call_count; })));
    EXPECT_EQ(call_count, 1);
    EXPECT_EQ(hold.use_count(), 1);
    ASSERT_OK(array->GetReadyFuture().Await());
  }

  if (client->addressable_devices().size() >= 2) {
    ASSERT_OK_AND_ASSIGN(
        DeviceListRef device_list,
        client->MakeDeviceList(client->addressable_devices().subspan(0, 2)));
    ShardingRef sharding = ConcreteEvenSharding::Create(
        std::move(device_list), MemoryKind(), shape, /*shard_shape=*/shape,
        /*is_fully_replicated=*/true);
    std::shared_ptr<int> hold = std::make_shared<int>(42);
    int call_count = 0;

    ASSERT_OK_AND_ASSIGN(
        ArrayRef array,
        client->MakeArrayFromHostBuffer(
            data.data(), dtype, shape, /*byte_strides=*/std::nullopt, sharding,
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            MakeSharedCleanup([hold, &call_count]() { ++call_count; })));
    EXPECT_EQ(call_count, 1);
    EXPECT_EQ(hold.use_count(), 1);
    ASSERT_OK(array->GetReadyFuture().Await());
  }
}

TEST(ArrayImplTest, MakeArrayFromHostBufferInvokesOnDoneOnError) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());

  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  std::shared_ptr<int> hold = std::make_shared<int>(42);
  int call_count = 0;

  absl::StatusOr<ArrayRef> array = client->MakeArrayFromHostBuffer(
      /*data=*/nullptr, DType(DType::kOpaque), Shape({1}),
      /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
      Client::HostBufferSemantics::kImmutableOnlyDuringCall,
      MakeSharedCleanup([hold, &call_count]() { ++call_count; }));
  EXPECT_THAT(array, StatusIs(AnyOf(absl::StatusCode::kInvalidArgument,
                                    absl::StatusCode::kUnimplemented,
                                    absl::StatusCode::kInternal)));
  EXPECT_EQ(call_count, 1);
  EXPECT_EQ(hold.use_count(), 1);
}

TEST(ArrayImplTest, MakeArrayFromHostBufferImmutableUntilTransferCompletes) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);
  const float* data_ptr = data->data();
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  auto done_with_host_buffer = std::make_shared<absl::Notification>();

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(
          data_ptr, dtype, shape,
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableUntilTransferCompletes,
          MakeSharedCleanup(
              [data = std::move(data), done_with_host_buffer]() mutable {
                data.reset();
                done_with_host_buffer->Notify();
              })));

  done_with_host_buffer->WaitForNotification();
  TF_ASSERT_OK(array->GetReadyFuture().Await());
}

TEST(ArrayImplTest, MakeArrayFromHostBufferZeroCopy) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);
  const float* data_ptr = data->data();
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  auto done_with_host_buffer = std::make_shared<absl::Notification>();

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(
          data_ptr, dtype, shape,
          /*byte_strides=*/std::nullopt, sharding,
          /*layout=*/nullptr, Client::HostBufferSemantics::kImmutableZeroCopy,
          MakeSharedCleanup(
              [data = std::move(data), done_with_host_buffer]() mutable {
                data.reset();
                done_with_host_buffer->Notify();
              })));

  TF_ASSERT_OK(array->GetReadyFuture().Await());
  array.reset();
  done_with_host_buffer->WaitForNotification();
}

TEST(ArrayImplTest, MakeArrayFromHostBufferDefaultLayout) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices()[0];

  for (Memory* const memory : device->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    TF_ASSERT_OK_AND_ASSIGN(
        auto array,
        client->MakeArrayFromHostBuffer(
            data.data(), dtype, shape, /*byte_strides=*/std::nullopt,
            SingleDeviceSharding::Create(device, memory->Kind()),
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*host_buffer_hold=*/nullptr));
    TF_ASSERT_OK(array->GetReadyFuture().Await());

    std::shared_ptr<const xla::PjRtLayout> layout = array->pjrt_layout();
    // `layout` should be either nullptr or a concrete default layout.
    if (layout != nullptr) {
      TF_ASSERT_OK_AND_ASSIGN(auto default_layout,
                              client->GetDefaultPjRtLayout(
                                  dtype, shape.dims(), device, memory->Kind()));

      EXPECT_EQ(*layout, *default_layout);
    }
  }
}

TEST(ArrayImplTest, MakeArrayFromHostBufferAndCopyToHostBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  Device* device = client->addressable_devices().at(0);
  for (const Memory* memory : device->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    DType dtype(DType::kF32);
    Shape shape({2, 3});
    std::vector<float> data(6);
    absl::c_iota(data, 0);
    ShardingRef sharding = SingleDeviceSharding::Create(device, memory->Kind());

    TF_ASSERT_OK_AND_ASSIGN(
        auto array,
        client->MakeArrayFromHostBuffer(
            data.data(), dtype, shape,
            /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*host_buffer_hold=*/{}));

    std::vector<float> out_data(6);
    auto future =
        array->CopyToHostBuffer(out_data.data(), /*byte_strides=*/std::nullopt,
                                ArrayCopySemantics::kAlwaysCopy);
    TF_ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAreArray(data));
  }
}

TEST(ArrayImplTest, MakeArrayFromHostBufferWithByteStridesAndCopyToHostBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  Device* device = client->addressable_devices().at(0);
  for (const Memory* memory : device->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    DType dtype(DType::kF32);
    Shape shape({2, 3});
    // The input data layout is minor-to-major.
    std::vector<float> data = {0, 3, 1, 4, 2, 5};
    std::vector<int64_t> byte_strides = {4, 8};
    ShardingRef sharding = SingleDeviceSharding::Create(device, memory->Kind());

    TF_ASSERT_OK_AND_ASSIGN(
        auto array, client->MakeArrayFromHostBuffer(
                        data.data(), dtype, shape, byte_strides, sharding,
                        /*layout=*/nullptr,
                        Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                        /*host_buffer_hold=*/{}));

    std::vector<float> out_data(6);
    // The expected output data layout is major-to-minor.
    std::vector<float> expected_out_data = {0, 1, 2, 3, 4, 5};
    auto future =
        array->CopyToHostBuffer(out_data.data(), /*byte_strides=*/std::nullopt,
                                ArrayCopySemantics::kAlwaysCopy);
    TF_ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAreArray(expected_out_data));
  }
}

TEST(ArrayImplTest, MakeArrayFromHostBufferWithNonCompactByteStrides) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  TF_ASSERT_OK_AND_ASSIGN(
      DeviceListRef device_list,
      client->MakeDeviceList(client->addressable_devices()));
  ASSERT_GT(device_list->size(), 1);

  for (const Memory* memory :
       client->addressable_devices().front()->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    DType dtype(DType::kS8);
    Shape shape({2, 2});
    std::vector<int8_t> data = {0, -1, 1, -1, 2, -1, 3, -1};
    std::vector<int64_t> byte_strides = {2, 4};
    ShardingRef sharding = ConcreteEvenSharding::Create(
        device_list, memory->Kind(), shape, /*shard_shape=*/shape,
        /*is_fully_replicated=*/true);

    TF_ASSERT_OK_AND_ASSIGN(
        ArrayRef array,
        client->MakeArrayFromHostBuffer(
            data.data(), dtype, shape, byte_strides, sharding,
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*host_buffer_hold=*/nullptr));
    TF_ASSERT_OK(array->GetReadyFuture().Await());

    std::vector<int8_t> out_data(4);
    tsl::Future<> future =
        array->CopyToHostBuffer(out_data.data(), /*byte_strides=*/std::nullopt,
                                ArrayCopySemantics::kAlwaysCopy);
    TF_ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAre(0, 2, 1, 3));
  }
}

TEST(ArrayImplTest, MakeArrayFromHostBufferAndCopyToHostBufferWithByteStrides) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  Device* device = client->addressable_devices().at(0);
  for (const Memory* memory : device->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    DType dtype(DType::kF32);
    Shape shape({2, 3});
    // The input data layout is major-to-minor.
    std::vector<float> data = {0, 1, 2, 3, 4, 5};
    ShardingRef sharding = SingleDeviceSharding::Create(device, memory->Kind());

    TF_ASSERT_OK_AND_ASSIGN(
        auto array, client->MakeArrayFromHostBuffer(
                        data.data(), dtype, shape,
                        /*byte_strides=*/std::nullopt, sharding,
                        /*layout=*/nullptr,
                        Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                        /*host_buffer_hold=*/{}));

    std::vector<float> out_data(6);
    // The requested output data layout is minor-to-major.
    std::vector<int64_t> byte_strides = {4, 8};
    std::vector<float> expected_out_data = {0, 3, 1, 4, 2, 5};
    auto future = array->CopyToHostBuffer(out_data.data(), byte_strides,
                                          ArrayCopySemantics::kAlwaysCopy);
    TF_ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAreArray(expected_out_data));
  }
}

TEST(ArrayImplTest, MakeArrayFromHostBufferReplicated) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);
  const float* data_ptr = data->data();
  absl::Span<Device* const> devices = client->addressable_devices();
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList(devices));
  ShardingRef sharding = ConcreteEvenSharding::Create(
      std::move(device_list), MemoryKind(), shape,
      /*shard_shape=*/shape, /*is_fully_replicated=*/true);
  auto done_with_host_buffer = std::make_shared<absl::Notification>();

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(
          data_ptr, dtype, shape,
          /*byte_strides=*/std::nullopt, sharding,
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableUntilTransferCompletes,
          MakeSharedCleanup(
              [data = std::move(data), done_with_host_buffer]() mutable {
                data.reset();
                done_with_host_buffer->Notify();
              })));

  TF_ASSERT_OK(array->GetReadyFuture().Await());
  done_with_host_buffer->WaitForNotification();

  TF_ASSERT_OK_AND_ASSIGN(auto single_device_arrays,
                          array->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kReuseInput,
                              SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_EQ(single_device_arrays.size(), devices.size());
  for (int i = 0; i < single_device_arrays.size(); ++i) {
    EXPECT_THAT(single_device_arrays[i]->sharding().devices()->devices(),
                ElementsAre(devices[i]));

    std::vector<float> out_data(6);
    auto future = single_device_arrays[i]->CopyToHostBuffer(
        out_data.data(),
        /*byte_strides=*/std::nullopt, ArrayCopySemantics::kAlwaysCopy);
    TF_ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAre(0, 1, 2, 3, 4, 5));
  }
}

TEST(ArrayImplTest, MakeArraysFromHostBufferShardsAndCopyToHostBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices().size() < 2) {
    GTEST_SKIP() << "This test is relevant only for clients with devices that "
                    "have at least 2 devices";
  }

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  Shape shard_shape({1, 3});
  auto data0 = std::make_unique<std::vector<float>>(3);
  absl::c_iota(*data0, 0);
  auto data1 = std::make_unique<std::vector<float>>(3);
  absl::c_iota(*data1, 3);
  absl::Span<Device* const> devices =
      client->addressable_devices().subspan(0, 2);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList(devices));
  ShardingRef sharding =
      ConcreteEvenSharding::Create(device_list, MemoryKind(), shape,
                                   shard_shape, /*is_fully_replicated=*/false);

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
  // Create two arrays with the same sharding, but swapped host buffers (data0
  // and data1).
  specs.push_back({
      /*buffers=*/{
          {{0},
           {data0->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}},
          {{1},
           {data1->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });
  specs.push_back({
      /*buffers=*/{
          {{0},
           {data1->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}},
          {{1},
           {data0->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });

  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  TF_ASSERT_OK_AND_ASSIGN(
      auto arrays, client->MakeArraysFromHostBufferShards(
                       absl::MakeSpan(specs),
                       Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  ASSERT_THAT(arrays, SizeIs(2));

  // Once the `Array` has become ready, the host buffer is not accessed.
  TF_ASSERT_OK(arrays[0]->GetReadyFuture().Await());
  TF_ASSERT_OK(arrays[1]->GetReadyFuture().Await());
  data0 = nullptr;
  data1 = nullptr;
  // There should be no use-after-free.

  for (int i = 0; i < arrays.size(); ++i) {
    EXPECT_EQ(arrays[i]->user_context()->Id(), UserContextId(100));
    TF_ASSERT_OK_AND_ASSIGN(
        auto single_device_arrays,
        arrays[i]->DisassembleIntoSingleDeviceArrays(
            ArrayCopySemantics::kReuseInput,
            SingleDeviceShardSemantics::kAddressableShards));
    ASSERT_EQ(single_device_arrays.size(), devices.size());
    for (int j = 0; j < single_device_arrays.size(); ++j) {
      EXPECT_THAT(single_device_arrays[j]->sharding().devices()->devices(),
                  ElementsAre(devices[j]));

      std::vector<float> out_data(3);
      auto future = single_device_arrays[j]->CopyToHostBuffer(
          out_data.data(),
          /*byte_strides=*/std::nullopt, ArrayCopySemantics::kAlwaysCopy);
      TF_ASSERT_OK(future.Await());
      if ((i + j) % 2 == 0) {
        EXPECT_THAT(out_data, ElementsAre(0, 1, 2));
      } else {
        EXPECT_THAT(out_data, ElementsAre(3, 4, 5));
      }
    }
  }
}

TEST(ArrayImplTest, MakeArraysFromHostBufferShardsReleasesCaptureDuringCall) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);

  {
    ShardingRef sharding = SingleDeviceSharding::Create(
        client->addressable_devices().at(0), MemoryKind());
    std::shared_ptr<int> hold = std::make_shared<int>(42);
    int call_count = 0;

    std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
    specs.push_back({
        /*buffers=*/{
            {{0},
             {data.data(), dtype, shape, /*byte_strides=*/std::nullopt,
              MakeSharedCleanup([hold, &call_count]() { ++call_count; })}}},
        /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
    });

    ASSERT_OK_AND_ASSIGN(
        std::vector<ArrayRef> arrays,
        client->MakeArraysFromHostBufferShards(
            absl::MakeSpan(specs),
            Client::HostBufferSemantics::kImmutableOnlyDuringCall));
    EXPECT_EQ(call_count, 1);
    EXPECT_EQ(hold.use_count(), 1);
    ASSERT_THAT(arrays, SizeIs(1));
    ASSERT_OK(arrays[0]->GetReadyFuture().Await());
  }

  if (client->addressable_devices().size() >= 2) {
    ASSERT_OK_AND_ASSIGN(
        DeviceListRef device_list,
        client->MakeDeviceList(client->addressable_devices().subspan(0, 2)));
    ShardingRef sharding = ConcreteEvenSharding::Create(
        std::move(device_list), MemoryKind(), shape, /*shard_shape=*/shape,
        /*is_fully_replicated=*/true);
    std::shared_ptr<int> hold = std::make_shared<int>(42);
    int call_count = 0;

    std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
    specs.push_back({
        /*buffers=*/{
            {{0, 1},
             {data.data(), dtype, shape, /*byte_strides=*/std::nullopt,
              MakeSharedCleanup([hold, &call_count]() { ++call_count; })}}},
        /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
    });

    ASSERT_OK_AND_ASSIGN(
        std::vector<ArrayRef> arrays,
        client->MakeArraysFromHostBufferShards(
            absl::MakeSpan(specs),
            Client::HostBufferSemantics::kImmutableOnlyDuringCall));
    EXPECT_EQ(call_count, 1);
    EXPECT_EQ(hold.use_count(), 1);
    ASSERT_THAT(arrays, SizeIs(1));
    ASSERT_OK(arrays[0]->GetReadyFuture().Await());
  }
}

TEST(ArrayImplTest, MakeArraysFromHostBufferShardsInvokesOnDoneOnError) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  ShardingRef sharding = SingleDeviceSharding::Create(
      client->addressable_devices().at(0), MemoryKind());

  std::shared_ptr<int> hold0 = std::make_shared<int>(1);
  std::shared_ptr<int> hold1 = std::make_shared<int>(2);
  int call_count0 = 0;
  int call_count1 = 0;

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
  specs.push_back({
      /*buffers=*/{
          {{0},
           {data.data(), dtype, shape, /*byte_strides=*/std::nullopt,
            MakeSharedCleanup([hold0, &call_count0]() { ++call_count0; })}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });
  specs.push_back({
      /*buffers=*/{
          {{},
           {data.data(), dtype, shape, /*byte_strides=*/std::nullopt,
            MakeSharedCleanup([hold1, &call_count1]() { ++call_count1; })}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });

  absl::StatusOr<std::vector<ArrayRef>> result =
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(specs),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall);
  EXPECT_EQ(call_count0, 1);
  EXPECT_EQ(call_count1, 1);
  EXPECT_EQ(hold0.use_count(), 1);
  EXPECT_EQ(hold1.use_count(), 1);

  absl::Status status;
  if (result.ok()) {
    status = result->at(0)->GetReadyFuture().Await();
  } else {
    status = result.status();
  }
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, CopyArraysToHostBufferShardsSingleDevice) {
  ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  Shape shard_shape = shape;
  std::vector<float> data0(6);
  absl::c_iota(data0, 0);
  std::vector<float> data1(6);
  absl::c_iota(data1, 10);

  ShardingRef sharding = SingleDeviceSharding::Create(
      client->addressable_devices()[0], MemoryKind());

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> make_specs;
  make_specs.push_back({
      /*buffers=*/{
          {{0},
           {data0.data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });
  make_specs.push_back({
      /*buffers=*/{
          {{0},
           {data1.data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });

  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> arrays,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(make_specs),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  ASSERT_THAT(arrays, SizeIs(2));

  std::vector<float> out0(6, 0.0f);
  std::vector<float> out1(6, 0.0f);

  std::vector<Client::CopyArraysToHostBufferShardsSpec> copy_specs;
  copy_specs.push_back({
      /*array=*/arrays[0],
      /*buffers=*/
      {{out0.data(), dtype, shape, /*byte_strides=*/std::nullopt}},
  });
  copy_specs.push_back({
      /*array=*/arrays[1],
      /*buffers=*/
      {{out1.data(), dtype, shape, /*byte_strides=*/std::nullopt}},
  });

  ASSERT_OK_AND_ASSIGN(
      std::vector<tsl::Future<>> futures,
      client->CopyArraysToHostBufferShards(absl::MakeSpan(copy_specs),
                                           ArrayCopySemantics::kAlwaysCopy));
  ASSERT_THAT(futures, SizeIs(2));

  EXPECT_OK(futures[0].Await());
  EXPECT_OK(futures[1].Await());
  EXPECT_THAT(out0, ElementsAre(0, 1, 2, 3, 4, 5));
  EXPECT_THAT(out1, ElementsAre(10, 11, 12, 13, 14, 15));
}

TEST(ArrayImplTest, CopyArraysToHostBufferShardsMultiDevice) {
  ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices().size() < 2) {
    GTEST_SKIP() << "This test is relevant only for clients with devices that "
                    "have at least 2 devices";
  }

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  Shape shard_shape({1, 3});
  std::vector<float> data0(3);
  absl::c_iota(data0, 0);
  std::vector<float> data1(3);
  absl::c_iota(data1, 3);
  absl::Span<Device* const> devices =
      client->addressable_devices().subspan(0, 2);
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(devices));
  std::vector<Shape> shard_shapes = {shard_shape, shard_shape};
  std::vector<IndexDomain> index_domains = {
      IndexDomain(Index({0, 0}), shard_shape),
      IndexDomain(Index({1, 0}), shard_shape)};
  ShardingRef sharding = ConcreteSharding::Create(
      device_list, MemoryKind(), shape, shard_shapes, index_domains);

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> make_specs;
  make_specs.push_back({
      /*buffers=*/{
          {{0},
           {data0.data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}},
          {{1},
           {data1.data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });

  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> arrays,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(make_specs),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  ASSERT_THAT(arrays, SizeIs(1));

  std::vector<float> out_shard0(3, 0.0f);
  std::vector<float> out_shard1(3, 0.0f);

  std::vector<Client::CopyArraysToHostBufferShardsSpec> copy_specs;
  copy_specs.push_back({
      /*array=*/arrays[0],
      /*buffers=*/
      {{out_shard0.data(), dtype, shard_shape, /*byte_strides=*/std::nullopt},
       {out_shard1.data(), dtype, shard_shape, /*byte_strides=*/std::nullopt}},
  });

  ASSERT_OK_AND_ASSIGN(
      std::vector<tsl::Future<>> futures,
      client->CopyArraysToHostBufferShards(absl::MakeSpan(copy_specs),
                                           ArrayCopySemantics::kAlwaysCopy));
  ASSERT_THAT(futures, SizeIs(1));

  EXPECT_OK(futures[0].Await());
  EXPECT_THAT(out_shard0, ElementsAre(0, 1, 2));
  EXPECT_THAT(out_shard1, ElementsAre(3, 4, 5));
}

TEST(ArrayImplTest, CopyArraysToHostBufferShardsReplicated) {
  ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices().size() < 2) {
    GTEST_SKIP() << "This test is relevant only for clients with devices that "
                    "have at least 2 devices";
  }

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  Shape shard_shape = shape;
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  absl::Span<Device* const> devices =
      client->addressable_devices().subspan(0, 2);
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(devices));
  ShardingRef sharding =
      ConcreteEvenSharding::Create(device_list, MemoryKind(), shape,
                                   shard_shape, /*is_fully_replicated=*/true);

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> make_specs;
  make_specs.push_back({
      /*buffers=*/{
          {{0, 1},
           {data.data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });

  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> arrays,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(make_specs),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  ASSERT_THAT(arrays, SizeIs(1));

  std::vector<float> out(6, 0.0f);

  std::vector<Client::CopyArraysToHostBufferShardsSpec> copy_specs;
  copy_specs.push_back({
      /*array=*/arrays[0],
      /*buffers=*/
      {{out.data(), dtype, shape, /*byte_strides=*/std::nullopt}},
  });

  ASSERT_OK_AND_ASSIGN(
      std::vector<tsl::Future<>> futures,
      client->CopyArraysToHostBufferShards(absl::MakeSpan(copy_specs),
                                           ArrayCopySemantics::kAlwaysCopy));
  ASSERT_THAT(futures, SizeIs(1));

  EXPECT_OK(futures[0].Await());
  EXPECT_THAT(out, ElementsAre(0, 1, 2, 3, 4, 5));
}

// Creates an `Array` of `shape` using `MakeArraysFromHostBufferShards` and
// copies its addressable shards back to host buffers using
// `CopyArraysToHostBufferShards`. Returns one output shard buffer per unique
// index domain (each initialized to `-1.0f` prior to copying).
absl::StatusOr<std::vector<std::vector<float>>> MakeAndCopyArrayToHost(
    Client* client, Shape shape, ShardingRef sharding,
    absl::Span<const std::vector<float>> addressable_shard_data) {
  DType dtype(DType::kF32);
  ABSL_ASSIGN_OR_RETURN(Shape shard_shape, sharding->GetShardShape(shape));

  Client::MakeArraysFromHostBufferShardsSpec::Buffers make_buffers;
  make_buffers.reserve(addressable_shard_data.size());
  for (int i = 0; i < addressable_shard_data.size(); ++i) {
    make_buffers.push_back(
        {{i},
         {addressable_shard_data[i].data(), dtype, shard_shape,
          /*byte_strides=*/std::nullopt,
          /*hold=*/nullptr}});
  }

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> make_specs;
  make_specs.push_back({
      /*buffers=*/std::move(make_buffers),
      /*array_spec=*/{dtype, shape, std::move(sharding), /*layout=*/nullptr},
  });

  ABSL_ASSIGN_OR_RETURN(std::vector<ArrayRef> arrays,
                   client->MakeArraysFromHostBufferShards(
                       absl::MakeSpan(make_specs),
                       Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  if (arrays.size() != 1) {
    return absl::InternalError("Expected exactly 1 array.");
  }

  using UniqueIndexDomains =
      absl::InlinedVector<Sharding::IndexDomainAndShardIndices, 1>;
  ABSL_ASSIGN_OR_RETURN(
      UniqueIndexDomains unique_index_domains,
      arrays[0]->sharding().UniqueIndexDomains(arrays[0]->shape()));

  std::vector<std::vector<float>> out_shards;
  out_shards.reserve(unique_index_domains.size());
  Client::CopyArraysToHostBufferShardsSpec::Buffers copy_buffers;
  copy_buffers.reserve(unique_index_domains.size());
  for (const auto& [index_domain, _] : unique_index_domains) {
    out_shards.emplace_back(index_domain.shape().num_elements(), -1.0f);
    copy_buffers.push_back({out_shards.back().data(), dtype,
                            index_domain.shape(),
                            /*byte_strides=*/std::nullopt});
  }

  std::vector<Client::CopyArraysToHostBufferShardsSpec> copy_specs;
  copy_specs.push_back({
      /*array=*/arrays[0],
      /*buffers=*/std::move(copy_buffers),
  });

  ABSL_ASSIGN_OR_RETURN(
      std::vector<tsl::Future<>> futures,
      client->CopyArraysToHostBufferShards(absl::MakeSpan(copy_specs),
                                           ArrayCopySemantics::kAlwaysCopy));
  if (futures.size() != 1) {
    return absl::InternalError("Expected exactly 1 future.");
  }
  ABSL_RETURN_IF_ERROR(futures[0].Await());
  return out_shards;
}

TEST(ArrayImplTest,
     CopyArraysToHostBufferShardsFullyReplicatedWithNonAddressableDevice) {
  ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  std::vector<Device*> non_addressable_devices =
      GetNonAddressableDevices(client.get());
  if (non_addressable_devices.empty()) {
    GTEST_SKIP() << "Skipping test; needs at least 1 non-addressable device.";
  }

  Shape shape({2, 3});
  std::vector<Device*> devices = {non_addressable_devices.at(0),
                                  client->addressable_devices().at(0)};
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(devices));
  ShardingRef sharding =
      ConcreteEvenSharding::Create(std::move(device_list), MemoryKind(), shape,
                                   /*shard_shape=*/shape,
                                   /*is_fully_replicated=*/true);

  std::vector<float> data = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<float>> out_shards,
      MakeAndCopyArrayToHost(client.get(), shape, std::move(sharding), {data}));

  ASSERT_THAT(out_shards, SizeIs(1));
  EXPECT_THAT(out_shards[0], ElementsAre(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f));
}

TEST(ArrayImplTest,
     CopyArraysToHostBufferShardsFullyShardedWithNonAddressableDevice) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());

  std::vector<Device*> non_addressable_devices =
      GetNonAddressableDevices(client.get());
  if (non_addressable_devices.empty()) {
    GTEST_SKIP() << "Skipping test; needs at least 1 non-addressable device.";
  }

  Shape shape({2, 3});
  Shape shard_shape({1, 3});
  std::vector<Device*> devices = {non_addressable_devices.at(0),
                                  client->addressable_devices().at(0)};
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(devices));
  ShardingRef sharding = ConcreteSharding::Create(
      std::move(device_list), MemoryKind(), shape,
      /*shard_shapes=*/{shard_shape, shard_shape},
      /*index_domains=*/
      std::vector<IndexDomain>{IndexDomain(Index({0, 0}), shard_shape),
                               IndexDomain(Index({1, 0}), shard_shape)});

  std::vector<float> data1 = {3.0f, 4.0f, 5.0f};
  EXPECT_THAT(
      MakeAndCopyArrayToHost(client.get(), shape, std::move(sharding), {data1}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("has no addressable devices to fulfill host buffer")));
}

TEST(ArrayImplTest,
     CopyArraysToHostBufferShardsPartiallyReplicatedWithNonAddressableDevice) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());

  std::vector<Device*> non_addressable_devices =
      GetNonAddressableDevices(client.get());
  if (client->addressable_devices().size() < 2 ||
      non_addressable_devices.size() < 2) {
    GTEST_SKIP() << "Skipping test; needs at least 2 addressable and 2 "
                    "non-addressable devices.";
  }

  // 2x1 tiling with replication factor 2 across 4 devices:
  // Tile 0 replicas: devices[0] (non-addressable), devices[1] (addressable)
  // Tile 1 replicas: devices[2] (non-addressable), devices[3] (addressable)
  Shape shape({2, 3});
  Shape shard_shape({1, 3});
  std::vector<Device*> devices = {
      non_addressable_devices.at(0), client->addressable_devices().at(0),
      non_addressable_devices.at(1), client->addressable_devices().at(1)};
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(devices));
  ShardingRef sharding = ConcreteSharding::Create(
      std::move(device_list), MemoryKind(), shape,
      /*shard_shapes=*/{shard_shape, shard_shape, shard_shape, shard_shape},
      /*index_domains=*/
      std::vector<IndexDomain>{IndexDomain(Index({0, 0}), shard_shape),
                               IndexDomain(Index({0, 0}), shard_shape),
                               IndexDomain(Index({1, 0}), shard_shape),
                               IndexDomain(Index({1, 0}), shard_shape)});

  std::vector<float> data0 = {0.0f, 1.0f, 2.0f};
  std::vector<float> data1 = {3.0f, 4.0f, 5.0f};
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<float>> out_shards,
      MakeAndCopyArrayToHost(client.get(), shape, std::move(sharding),
                             {data0, data1}));

  ASSERT_THAT(out_shards, SizeIs(2));
  EXPECT_THAT(out_shards[0], ElementsAre(0.0f, 1.0f, 2.0f));
  EXPECT_THAT(out_shards[1], ElementsAre(3.0f, 4.0f, 5.0f));
}

TEST(ArrayImplTest, MakeArraysFromHostBufferShardsWithDifferentDevices) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices().size() < 2) {
    GTEST_SKIP() << "This test is relevant only for clients with devices that "
                    "have at least 2 devices";
  }

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  Shape shard_shape = shape;
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);

  ShardingRef sharding0 = SingleDeviceSharding::Create(
      client->addressable_devices()[0], MemoryKind());
  ShardingRef sharding1 = SingleDeviceSharding::Create(
      client->addressable_devices()[1], MemoryKind());

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
  // Create two arrays with different shardings.
  specs.push_back({
      /*buffers=*/{
          {{0},
           {data->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding0, /*layout=*/nullptr},
  });
  specs.push_back({
      /*buffers=*/{
          {{0},
           {data->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding1, /*layout=*/nullptr},
  });

  absl::Status status;
  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  auto result = client->MakeArraysFromHostBufferShards(
      absl::MakeSpan(specs),
      Client::HostBufferSemantics::kImmutableOnlyDuringCall);
  if (result.ok()) {
    // Implementations may poison outputs instead of immediately returning an
    // error.
    status = result->at(0)->GetReadyFuture().Await();
  } else {
    status = result.status();
  }
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, MakeArraysFromHostBufferShardsWithDifferentMemoryKinds) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices().front()->Memories().size() < 2) {
    GTEST_SKIP() << "This test is relevant only for clients with a device that "
                    "have at least 2 memories";
  }

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  Shape shard_shape = shape;
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);

  std::vector<MemoryKind> memory_kinds;
  for (const Memory* memory :
       client->addressable_devices().front()->Memories()) {
    memory_kinds.push_back(memory->Kind());
  }

  ShardingRef sharding0 = SingleDeviceSharding::Create(
      client->addressable_devices().front(), memory_kinds[0]);
  ShardingRef sharding1 = SingleDeviceSharding::Create(
      client->addressable_devices().front(), memory_kinds[1]);

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
  // Create two arrays with different shardings.
  specs.push_back({
      /*buffers=*/{
          {{0},
           {data->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding0, /*layout=*/nullptr},
  });
  specs.push_back({
      /*buffers=*/{
          {{0},
           {data->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding1, /*layout=*/nullptr},
  });

  absl::Status status;
  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  auto result = client->MakeArraysFromHostBufferShards(
      absl::MakeSpan(specs),
      Client::HostBufferSemantics::kImmutableOnlyDuringCall);
  if (result.ok()) {
    // Implementations may poison outputs instead of immediately returning an
    // error.
    status = result->at(0)->GetReadyFuture().Await();
  } else {
    status = result.status();
  }
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, MakeArraysFromHostBufferShardsWithLayout) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices()[0];

  std::shared_ptr<const xla::PjRtLayout> layout;
  int64_t expected_size;
  {
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<const xla::PjRtLayout> default_layout,
                         client->GetDefaultPjRtLayout(dtype, shape.dims(),
                                                      device, MemoryKind()));
    xla::Shape xla_shape =
        xla::ShapeUtil::MakeShape(xla::PrimitiveType::F32, shape.dims());
    *xla_shape.mutable_layout() = default_layout->xla_layout();
    // We assume that reversing the minor_to_major still gives a valid layout
    // for this shape.
    absl::c_reverse(*xla_shape.mutable_layout()->mutable_minor_to_major());
    layout = std::make_shared<xla::PjRtLayout>(xla_shape.layout());
    expected_size = xla::ShapeUtil::ArraySize(xla_shape);
  }

  ArrayRef array;
  {
    Client::HostBuffer host_buffer = {
        /*data=*/data.data(),
        /*dtype=*/dtype,
        /*shape=*/shape,
    };
    Client::MakeArraysFromHostBufferShardsSpec spec = {
        /*buffers=*/{{{0}, host_buffer}},
        /*array_spec=*/
        {
            /*dtype=*/dtype,
            /*shape=*/shape,
            /*sharding=*/
            SingleDeviceSharding::Create(device, MemoryKind()),
            /*layout=*/layout,
        },
    };
    TF_ASSERT_OK_AND_ASSIGN(
        std::vector<ArrayRef> arrays,
        client->MakeArraysFromHostBufferShards(
            absl::MakeSpan(&spec, 1),
            Client::HostBufferSemantics::kImmutableOnlyDuringCall));
    array = std::move(arrays.front());
  }

  TF_ASSERT_OK(array->GetReadyFuture().Await());

  std::shared_ptr<const xla::PjRtLayout> result_layout = array->pjrt_layout();
  ASSERT_NE(result_layout, nullptr);
  EXPECT_EQ(*result_layout, *layout);

  EXPECT_THAT(array->ByteSize(), IsOkAndHolds(Optional(expected_size)));
}

TEST(ArrayImplTest, MakeArrayFromHostBufferAndCopyToHostBufferWithString) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto string_devices = GetAddressableDevicesForString(client.get());
  if (string_devices.empty()) {
    GTEST_SKIP() << "This test is relevant only for clients with at least 1 "
                    "device that can store strings";
  }

  DType dtype(DType::kString);
  Shape shape({2, 3});
  auto cords = std::make_shared<std::vector<absl::Cord>>();
  cords->reserve(shape.num_elements());
  for (int64_t k = 0; k < shape.num_elements(); ++k) {
    cords->push_back(absl::Cord(absl::StrCat("string-", k)));
  }
  void* data_ptr = static_cast<void*>(cords->data());
  Device* device = string_devices.front();
  ShardingRef sharding = SingleDeviceSharding::Create(
      device,
      MemoryKind(absl::GetFlag(FLAGS_ifrt_test_memory_kind_for_string)));
  UserContextScope user_context_scope(test_util::MakeUserContext(100));

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(
          data_ptr, dtype, shape,
          /*byte_strides=*/std::nullopt, std::move(sharding),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableUntilTransferCompletes,
          /*host_buffer_hold=*/std::move(cords)));
  EXPECT_EQ(array->user_context()->Id(), UserContextId(100));

  std::vector<absl::Cord> out_data(shape.num_elements());
  auto future =
      array->CopyToHostBuffer(out_data.data(), /*byte_strides=*/std::nullopt,
                              ArrayCopySemantics::kAlwaysCopy);
  TF_ASSERT_OK(future.Await());
  for (int k = 0; k < shape.num_elements(); ++k) {
    EXPECT_EQ(out_data[k].Flatten(), absl::StrCat("string-", k))
        << "Unexpected data at element " << k;
  }
}

TEST(ArrayImplTest, StringArrayByteSizeReturnsNullopt) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  std::vector<Device*> string_devices =
      GetAddressableDevicesForString(client.get());
  if (string_devices.empty()) {
    GTEST_SKIP() << "This test requires at least 1 device that can store "
                    "strings.";
  }

  std::vector<absl::Cord> cords = {absl::Cord("hello"), absl::Cord("world")};
  ShardingRef sharding = SingleDeviceSharding::Create(
      string_devices.front(),
      MemoryKind(absl::GetFlag(FLAGS_ifrt_test_memory_kind_for_string)));
  ASSERT_OK_AND_ASSIGN(
      ArrayRef array, client->MakeArrayFromHostBuffer(
                          cords.data(), DType(DType::kString), Shape({2}),
                          /*byte_strides=*/std::nullopt, std::move(sharding),
                          /*layout=*/nullptr,
                          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                          /*on_done_with_host_buffer=*/nullptr));

  EXPECT_THAT(array->ByteSize(), IsOkAndHolds(std::nullopt));
}

TEST(ArrayImplTest,
     MakeArrayFromHostBufferWithStringReleasesCaptureDuringCall) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  std::vector<Device*> string_devices =
      GetAddressableDevicesForString(client.get());
  if (string_devices.empty()) {
    GTEST_SKIP() << "This test is relevant only for clients with at least 1 "
                    "device that can store strings";
  }

  DType dtype(DType::kString);
  Shape shape({2});
  std::shared_ptr<std::vector<absl::Cord>> cords =
      std::make_shared<std::vector<absl::Cord>>(
          std::vector<absl::Cord>{absl::Cord("hello"), absl::Cord("world")});
  const void* data_ptr = cords->data();
  ShardingRef sharding = SingleDeviceSharding::Create(
      string_devices.front(),
      MemoryKind(absl::GetFlag(FLAGS_ifrt_test_memory_kind_for_string)));
  int call_count = 0;

  ASSERT_OK_AND_ASSIGN(
      ArrayRef array,
      client->MakeArrayFromHostBuffer(
          data_ptr, dtype, shape, /*byte_strides=*/std::nullopt,
          std::move(sharding), /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          MakeSharedCleanup([cords, &call_count]() { ++call_count; })));
  EXPECT_EQ(call_count, 1);
  EXPECT_EQ(cords.use_count(), 1);

  std::vector<absl::Cord> out_data(shape.num_elements());
  ASSERT_OK(array
                ->CopyToHostBuffer(out_data.data(),
                                   /*byte_strides=*/std::nullopt,
                                   ArrayCopySemantics::kAlwaysCopy)
                .Await());
  EXPECT_THAT(out_data, ElementsAre("hello", "world"));
}

TEST(ArrayImplTest, MakeArrayFromHostBufferWithStringNullOnDone) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  std::vector<Device*> string_devices =
      GetAddressableDevicesForString(client.get());
  if (string_devices.empty()) {
    GTEST_SKIP() << "This test is relevant only for clients with at least 1 "
                    "device that can store strings";
  }

  DType dtype(DType::kString);
  Shape shape({2});
  std::vector<absl::Cord> cords = {absl::Cord("hello"), absl::Cord("world")};
  ShardingRef sharding = SingleDeviceSharding::Create(
      string_devices.front(),
      MemoryKind(absl::GetFlag(FLAGS_ifrt_test_memory_kind_for_string)));

  ASSERT_OK_AND_ASSIGN(
      ArrayRef array,
      client->MakeArrayFromHostBuffer(
          cords.data(), dtype, shape, /*byte_strides=*/std::nullopt,
          std::move(sharding), /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  std::vector<absl::Cord> out_data(shape.num_elements());
  ASSERT_OK(array
                ->CopyToHostBuffer(out_data.data(),
                                   /*byte_strides=*/std::nullopt,
                                   ArrayCopySemantics::kAlwaysCopy)
                .Await());
  EXPECT_THAT(out_data, ElementsAre("hello", "world"));
}

TEST(ArrayImplTest,
     MakeArraysFromHostBufferShardsAndCopyToHostBufferWithString) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto string_devices = GetAddressableDevicesForString(client.get());
  if (string_devices.size() < 2) {
    GTEST_SKIP() << "This test is relevant only for clients with at least 2 "
                    "devices that can store strings";
  }

  DType dtype(DType::kString);
  Shape shape({2, 3});
  Shape shard_shape({1, 3});

  auto cords0 = std::make_shared<std::vector<absl::Cord>>();
  cords0->reserve(shard_shape.num_elements());
  for (int64_t k = 0; k < shard_shape.num_elements(); ++k) {
    cords0->push_back(absl::Cord(absl::StrCat("string-", k)));
  }
  void* data_ptr0 = static_cast<void*>(cords0->data());

  auto cords1 = std::make_shared<std::vector<absl::Cord>>();
  cords1->reserve(shard_shape.num_elements());
  for (int64_t k = 0; k < shard_shape.num_elements(); ++k) {
    cords1->push_back(absl::Cord(absl::StrCat("string-", k + 100)));
  }
  void* data_ptr1 = static_cast<void*>(cords1->data());

  absl::Span<Device* const> devices =
      absl::MakeConstSpan(string_devices).subspan(0, 2);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList(devices));
  ShardingRef sharding = ConcreteEvenSharding::Create(
      device_list,
      MemoryKind(absl::GetFlag(FLAGS_ifrt_test_memory_kind_for_string)), shape,
      shard_shape, /*is_fully_replicated=*/false);

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
  // Create two arrays with the same sharding, but swapped host buffers (data0
  // and data1).
  specs.push_back({
      /*buffers=*/{
          {{0},
           {data_ptr0, dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/cords0}},
          {{1},
           {data_ptr1, dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/cords1}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });
  specs.push_back({
      /*buffers=*/{
          {{0},
           {data_ptr1, dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/cords1}},
          {{1},
           {data_ptr0, dtype, shard_shape, /*byte_strides=*/std::nullopt,
            /*hold=*/cords0}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });

  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  TF_ASSERT_OK_AND_ASSIGN(
      auto arrays,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(specs),
          Client::HostBufferSemantics::kImmutableUntilTransferCompletes));
  ASSERT_THAT(arrays, SizeIs(2));

  // Resetting these references does not necessarily destroy host buffers
  // immediately. The host buffer will be destroyed once the transfer also
  // finishes and `hold` is destroyed.
  //
  // There is no need to reset references, but doing so in this test may shorten
  // the lifetime of host buffers and help detect an incorrect API
  // implementation as a form of use-after-free if the implementation destroyed
  // `hold` prematurely.
  cords0 = nullptr;
  cords1 = nullptr;

  for (int i = 0; i < arrays.size(); ++i) {
    EXPECT_EQ(arrays[i]->user_context()->Id(), UserContextId(100));
    TF_ASSERT_OK_AND_ASSIGN(
        auto single_device_arrays,
        arrays[i]->DisassembleIntoSingleDeviceArrays(
            ArrayCopySemantics::kReuseInput,
            SingleDeviceShardSemantics::kAddressableShards));
    ASSERT_EQ(single_device_arrays.size(), devices.size());
    for (int j = 0; j < single_device_arrays.size(); ++j) {
      EXPECT_THAT(single_device_arrays[j]->sharding().devices()->devices(),
                  ElementsAre(devices[j]))
          << "Unexpected array sharding devices for array " << i << " shard "
          << j;

      std::vector<absl::Cord> out_data(shard_shape.num_elements());
      auto future = single_device_arrays[j]->CopyToHostBuffer(
          out_data.data(),
          /*byte_strides=*/std::nullopt, ArrayCopySemantics::kAlwaysCopy);
      TF_ASSERT_OK(future.Await());
      if ((i + j) % 2 == 0) {
        for (int k = 0; k < shard_shape.num_elements(); ++k) {
          EXPECT_EQ(out_data[k].Flatten(), absl::StrCat("string-", k))
              << "Unexpected data at array " << i << " shard " << j
              << " element " << k;
        }
      } else {
        for (int k = 0; k < shard_shape.num_elements(); ++k) {
          EXPECT_EQ(out_data[k].Flatten(), absl::StrCat("string-", k + 100))
              << "Unexpected data at array " << i << " shard " << j
              << " element " << k;
        }
      }
    }
  }
}

TEST(ArrayImplTest, HostBufferRoundTripAllMemoryKinds) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices()[0];

  for (Memory* const memory : device->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    ShardingRef sharding = SingleDeviceSharding::Create(device, memory->Kind());
    TF_ASSERT_OK_AND_ASSIGN(
        auto array,
        client->MakeArrayFromHostBuffer(
            data.data(), dtype, shape, /*byte_strides=*/std::nullopt, sharding,
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*host_buffer_hold=*/nullptr));

    EXPECT_EQ(array->dtype(), dtype);
    EXPECT_EQ(array->shape(), shape);
    EXPECT_EQ(array->sharding(), *sharding);
    TF_ASSERT_OK(array->GetReadyFuture().Await());

    std::vector<float> new_data(6);
    tsl::Future<> future = array->CopyToHostBuffer(
        static_cast<void*>(new_data.data()), /*byte_strides=*/std::nullopt,
        ArrayCopySemantics::kAlwaysCopy);
    TF_ASSERT_OK(future.Await());
    EXPECT_THAT(new_data, ElementsAreArray(data));
  }
}

TEST(ArrayImplTest, HostBufferInt4) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  TF_ASSERT_OK_AND_ASSIGN(
      DeviceListRef device_list,
      client->MakeDeviceList(client->addressable_devices()));
  ASSERT_GT(device_list->size(), 1);

  DType dtype(DType::kS4);
  Shape shape({2, 2});
  std::vector<int8_t> data = {1, 2, 3, 4};

  for (Memory* const memory : device_list->devices().front()->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    ShardingRef sharding = ConcreteEvenSharding::Create(
        device_list, memory->Kind(), shape,
        /*shard_shape=*/shape, /*is_fully_replicated=*/true);
    TF_ASSERT_OK_AND_ASSIGN(
        ArrayRef array,
        client->MakeArrayFromHostBuffer(
            data.data(), dtype, shape,
            /*byte_strides=*/std::nullopt, sharding,
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*host_buffer_hold=*/nullptr));
    TF_ASSERT_OK(array->GetReadyFuture().Await());

    std::vector<int8_t> out_data(4);
    tsl::Future<> future =
        array->CopyToHostBuffer(out_data.data(), /*byte_strides=*/std::nullopt,
                                ArrayCopySemantics::kAlwaysCopy);
    TF_ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAreArray(data));
  }
}

TEST(ArrayImplTest, HostBufferTokens) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  TF_ASSERT_OK_AND_ASSIGN(
      DeviceListRef device_list,
      client->MakeDeviceList(client->addressable_devices()));
  ASSERT_GT(device_list->size(), 1);

  xla::ifrt::DType dtype(xla::ifrt::DType::kToken);
  xla::ifrt::Shape shape({});

  for (Memory* const memory : device_list->devices().front()->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    ShardingRef sharding = ConcreteEvenSharding::Create(
        device_list, memory->Kind(), shape, /*shard_shape=*/shape,
        /*is_fully_replicated=*/true);

    {
      ASSERT_OK_AND_ASSIGN(
          auto array,
          client->MakeArrayFromHostBuffer(
              nullptr, dtype, shape, /*byte_strides=*/std::nullopt, sharding,
              /*layout=*/nullptr,
              xla::ifrt::Client::HostBufferSemantics::kImmutableOnlyDuringCall,
              /*host_buffer_hold=*/nullptr));

      tsl::Future<> future =
          array->CopyToHostBuffer(nullptr, /*byte_strides=*/std::nullopt,
                                  xla::ifrt::ArrayCopySemantics::kReuseInput);
      ASSERT_OK(future.Await());
    }

    {
      const absl::Status status = absl::InternalError("injected error");
      const xla::ifrt::ArraySpec array_spec = {
          /*dtype=*/dtype,
          /*shape=*/shape,
          /*sharding=*/sharding,
      };
      ASSERT_OK_AND_ASSIGN(auto arrays,
                           client->MakeErrorArrays(status, {array_spec}));
      ASSERT_EQ(arrays.size(), 1);

      tsl::Future<> future = arrays[0]->CopyToHostBuffer(
          nullptr, /*byte_strides=*/std::nullopt,
          xla::ifrt::ArrayCopySemantics::kReuseInput);
      EXPECT_THAT(future.Await(),
                  StatusIs(status.code(), HasSubstr(status.message())));
    }
  }
}

TEST(ArrayImplTest, TokenArrayByteSizeReturnsNullopt) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  Device* const device = client->addressable_devices().front();
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  absl::StatusOr<ArrayRef> token = client->MakeArrayFromHostBuffer(
      /*data=*/nullptr, DType(DType::kToken), Shape({}),
      /*byte_strides=*/std::nullopt, std::move(sharding), /*layout=*/nullptr,
      Client::HostBufferSemantics::kImmutableOnlyDuringCall,
      /*on_done_with_host_buffer=*/nullptr);
  if (absl::IsUnimplemented(token.status()) ||
      absl::IsInternal(token.status())) {
    GTEST_SKIP() << "Token arrays are not supported.";
  }
  ASSERT_OK(token.status());

  EXPECT_THAT((*token)->ByteSize(), IsOkAndHolds(std::nullopt));
}

TEST(ArrayImplTest, MakeErrorArrays) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  TF_ASSERT_OK_AND_ASSIGN(
      DeviceListRef device_list,
      client->MakeDeviceList(client->addressable_devices()));

  Shape shape({2, 2});
  ArraySpec array_spec = {
      /*dtype=*/DType(DType::kS8),
      /*shape=*/shape,
      /*sharding=*/
      ConcreteEvenSharding::Create(device_list, MemoryKind(), shape,
                                   /*shard_shape=*/shape,
                                   /*is_fully_replicated=*/true),
  };

  const absl::Status error = absl::InternalError("injected error");
  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<ArrayRef> arrays,
      client->MakeErrorArrays(error, {array_spec, array_spec}));
  ASSERT_EQ(arrays.size(), 2);

  EXPECT_EQ(arrays[0]->shape(), shape);
  EXPECT_EQ(arrays[1]->shape(), shape);
  EXPECT_THAT(arrays[0]->GetReadyFuture().Await(),
              StatusIs(_, HasSubstr("injected error")));
  EXPECT_THAT(arrays[1]->GetReadyFuture().Await(),
              StatusIs(_, HasSubstr("injected error")));
  EXPECT_EQ(arrays[0]->user_context()->Id(), UserContextId(100));
  EXPECT_EQ(arrays[1]->user_context()->Id(), UserContextId(100));
}

TEST(ArrayImplTest,
     MakeErrorArraysWithPartitionedShardingPreservesGlobalShape) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  absl::Span<Device* const> devices = client->addressable_devices();
  if (devices.size() < 2) {
    GTEST_SKIP() << "This test requires at least 2 addressable devices.";
  }

  ASSERT_OK_AND_ASSIGN(DeviceListRef two_devices,
                       client->MakeDeviceList(devices.subspan(0, 2)));
  Shape global_shape({4, 2});
  Shape shard_shape({2, 2});
  ArraySpec array_spec = {
      /*dtype=*/DType(DType::kF32),
      /*shape=*/global_shape,
      /*sharding=*/
      ConcreteEvenSharding::Create(std::move(two_devices), MemoryKind(),
                                   global_shape, shard_shape,
                                   /*is_fully_replicated=*/false),
  };

  absl::StatusOr<std::vector<ArrayRef>> arrays = client->MakeErrorArrays(
      absl::InternalError("injected error"), {array_spec});
  if (absl::IsUnimplemented(arrays.status())) {
    GTEST_SKIP() << "MakeErrorArrays is not supported.";
  }
  ASSERT_OK(arrays.status());
  ASSERT_THAT(*arrays, SizeIs(1));

  EXPECT_EQ((*arrays)[0]->shape(), global_shape);
  EXPECT_THAT((*arrays)[0]->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(ArrayImplTest, MakeErrorArraysWithOkStatusFails) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  Device* const device = client->addressable_devices().front();
  ArraySpec array_spec = {
      /*dtype=*/DType(DType::kF32),
      /*shape=*/Shape({2}),
      /*sharding=*/SingleDeviceSharding::Create(device, MemoryKind()),
  };

  absl::StatusOr<std::vector<ArrayRef>> arrays =
      client->MakeErrorArrays(absl::OkStatus(), {array_spec});
  if (absl::IsUnimplemented(arrays.status())) {
    GTEST_SKIP() << "MakeErrorArrays is not supported.";
  }

  EXPECT_THAT(arrays, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, MakeErrorArraysWithCustomLayout) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(client->addressable_devices()));

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  Device* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<const xla::PjRtLayout> default_layout,
      client->GetDefaultPjRtLayout(dtype, shape.dims(), device, MemoryKind()));
  xla::Layout xla_layout = default_layout->xla_layout();
  absl::c_reverse(*xla_layout.mutable_minor_to_major());
  auto layout = std::make_shared<const xla::PjRtLayout>(std::move(xla_layout));

  ArraySpec array_spec = {
      /*dtype=*/dtype,
      /*shape=*/shape,
      /*sharding=*/
      ConcreteEvenSharding::Create(std::move(device_list), MemoryKind(), shape,
                                   /*shard_shape=*/shape,
                                   /*is_fully_replicated=*/true),
      /*layout=*/layout,
  };

  const absl::Status error = absl::InternalError("injected error");
  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<ArrayRef> arrays,
      client->MakeErrorArrays(error, {array_spec, array_spec}));
  ASSERT_EQ(arrays.size(), 2);

  for (const ArrayRef& array : arrays) {
    EXPECT_THAT(array->GetReadyFuture().Await(),
                StatusIs(_, HasSubstr("injected error")));
    std::shared_ptr<const xla::PjRtLayout> result_layout = array->pjrt_layout();
    ASSERT_NE(result_layout, nullptr);
    EXPECT_EQ(*result_layout, *layout);
    EXPECT_EQ(array->user_context()->Id(), UserContextId(100));
  }
}

TEST(ArrayImplTest, MakeErrorArraysWithAddressableAndNonAddressableDevice) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  std::vector<Device*> non_addressable_devices =
      GetNonAddressableDevices(client.get());
  if (non_addressable_devices.empty()) {
    GTEST_SKIP() << "Skipping test; needs at least 1 non-addressable device.";
  }

  Shape shape({2, 2});

  std::vector<Device*> devices;
  devices.reserve(2);
  devices.push_back(client->addressable_devices().at(0));
  devices.push_back(non_addressable_devices.at(0));
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList(devices));
  ShardingRef sharding = ConcreteEvenSharding::Create(
      std::move(device_list), MemoryKind(), shape, /*shard_shape=*/shape,
      /*is_fully_replicated=*/true);

  ArraySpec array_spec = {/*dtype=*/DType(DType::kS8),
                          /*shape=*/shape,
                          /*sharding=*/sharding};

  const absl::Status error = absl::InternalError("injected error");
  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  TF_ASSERT_OK_AND_ASSIGN(
      const std::vector<ArrayRef> arrays,
      client->MakeErrorArrays(error, {array_spec, array_spec}));
  ASSERT_EQ(arrays.size(), 2);

  EXPECT_EQ(arrays[0]->shape(), shape);
  EXPECT_EQ(arrays[1]->shape(), shape);
  EXPECT_THAT(arrays[0]->GetReadyFuture().Await(),
              StatusIs(_, HasSubstr("injected error")));
  EXPECT_THAT(arrays[1]->GetReadyFuture().Await(),
              StatusIs(_, HasSubstr("injected error")));
  EXPECT_EQ(arrays[0]->user_context()->Id(), UserContextId(100));
  EXPECT_EQ(arrays[1]->user_context()->Id(), UserContextId(100));
}

TEST(ArrayImplTest, AssembleArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device0 = client->addressable_devices().at(0);
  ShardingRef sharding0 = SingleDeviceSharding::Create(device0, MemoryKind());
  Device* device1 = client->addressable_devices().at(1);
  ShardingRef sharding1 = SingleDeviceSharding::Create(device1, MemoryKind());

  TF_ASSERT_OK_AND_ASSIGN(
      auto array0, client->MakeArrayFromHostBuffer(
                       data.data(), dtype, shape,
                       /*byte_strides=*/std::nullopt, sharding0,
                       /*layout=*/nullptr,
                       Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                       /*host_buffer_hold=*/{}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto array1, client->MakeArrayFromHostBuffer(
                       data.data(), dtype, shape,
                       /*byte_strides=*/std::nullopt, sharding1,
                       /*layout=*/nullptr,
                       Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                       /*host_buffer_hold=*/{}));

  std::vector<ArrayRef> arrays({array0, array1});
  Shape assembled_shape({4, 3});
  TF_ASSERT_OK_AND_ASSIGN(
      DeviceListRef device_list,
      client->MakeDeviceList(
          {array0->sharding().devices()->devices().front(),
           array1->sharding().devices()->devices().front()}));
  ShardingRef assembled_sharding =
      OpaqueSharding::Create(std::move(device_list), MemoryKind());
  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  TF_ASSERT_OK_AND_ASSIGN(
      auto assembled_array,
      client->AssembleArrayFromSingleDeviceArrays(
          dtype, assembled_shape, assembled_sharding, absl::MakeSpan(arrays),
          ArrayCopySemantics::kAlwaysCopy,
          SingleDeviceShardSemantics::kAddressableShards));

  EXPECT_EQ(assembled_array->dtype(), dtype);
  EXPECT_EQ(assembled_array->shape(), assembled_shape);
  EXPECT_EQ(assembled_array->shared_ptr_sharding().get(),
            assembled_sharding.get());
  EXPECT_EQ(assembled_array->user_context()->Id(), UserContextId(100));
}

TEST(ArrayImplTest, AssembleAndDisassembleArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device0 = client->addressable_devices().at(0);
  ShardingRef sharding0 = SingleDeviceSharding::Create(device0, MemoryKind());
  Device* device1 = client->addressable_devices().at(1);
  ShardingRef sharding1 = SingleDeviceSharding::Create(device1, MemoryKind());

  // TODO(b/318709106): Make this broad `UserContextScope` to more specific to
  // assembly/diassembly calls once IFRT implementations stop reusing the input
  // single-device `Array` instance as-is when assembling/disassembling it.
  UserContextScope user_context_scope(test_util::MakeUserContext(100));

  TF_ASSERT_OK_AND_ASSIGN(
      auto array0, client->MakeArrayFromHostBuffer(
                       data.data(), dtype, shape,
                       /*byte_strides=*/std::nullopt, sharding0,
                       /*layout=*/nullptr,
                       Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                       /*host_buffer_hold=*/{}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto array1, client->MakeArrayFromHostBuffer(
                       data.data(), dtype, shape,
                       /*byte_strides=*/std::nullopt, sharding1,
                       /*layout=*/nullptr,
                       Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                       /*host_buffer_hold=*/{}));

  std::vector<ArrayRef> arrays({array0, array1});
  Shape assembled_shape({4, 3});
  TF_ASSERT_OK_AND_ASSIGN(
      DeviceListRef device_list,
      client->MakeDeviceList(
          {array0->sharding().devices()->devices().front(),
           array1->sharding().devices()->devices().front()}));
  ShardingRef assembled_sharding =
      ConcreteEvenSharding::Create(device_list, MemoryKind(), assembled_shape,
                                   shape, /*is_fully_replicated=*/false);
  TF_ASSERT_OK_AND_ASSIGN(
      auto assembled_array,
      client->AssembleArrayFromSingleDeviceArrays(
          dtype, assembled_shape, assembled_sharding, absl::MakeSpan(arrays),
          ArrayCopySemantics::kAlwaysCopy,
          SingleDeviceShardSemantics::kAddressableShards));

  TF_ASSERT_OK_AND_ASSIGN(auto single_device_arrays,
                          assembled_array->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kReuseInput,
                              SingleDeviceShardSemantics::kAddressableShards));

  ASSERT_THAT(single_device_arrays, SizeIs(2));
  EXPECT_EQ(single_device_arrays[0]->dtype(), array0->dtype());
  EXPECT_EQ(single_device_arrays[0]->shape(), array0->shape());
  EXPECT_THAT(single_device_arrays[0]->sharding().devices()->devices(),
              ElementsAreArray(array0->sharding().devices()->devices()));
  EXPECT_EQ(single_device_arrays[0]->user_context()->Id(), UserContextId(100));
  EXPECT_EQ(single_device_arrays[1]->dtype(), array1->dtype());
  EXPECT_EQ(single_device_arrays[1]->shape(), array1->shape());
  EXPECT_THAT(single_device_arrays[1]->sharding().devices()->devices(),
              ElementsAreArray(array1->sharding().devices()->devices()));
  EXPECT_EQ(single_device_arrays[1]->user_context()->Id(), UserContextId(100));
}

TEST(ArrayImplTest, AssembleAndDisassembleSingleDeviceArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());

  // TODO(b/318709106): Make this broad `UserContextScope` to more specific to
  // assembly/diassembly calls once IFRT implementations stop reusing the input
  // single-device `Array` instance as-is when assembling/disassembling it.
  UserContextScope user_context_scope(test_util::MakeUserContext(100));

  TF_ASSERT_OK_AND_ASSIGN(
      auto array, client->MakeArrayFromHostBuffer(
                      data.data(), dtype, shape,
                      /*byte_strides=*/std::nullopt, sharding,
                      /*layout=*/nullptr,
                      Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                      /*host_buffer_hold=*/{}));

  std::vector<ArrayRef> arrays({array});

  TF_ASSERT_OK_AND_ASSIGN(auto assembled_array,
                          client->AssembleArrayFromSingleDeviceArrays(
                              dtype, shape, sharding, absl::MakeSpan(arrays),
                              ArrayCopySemantics::kAlwaysCopy,
                              SingleDeviceShardSemantics::kAddressableShards));

  ASSERT_EQ(assembled_array->dtype(), array->dtype());
  ASSERT_EQ(assembled_array->shape(), array->shape());
  ASSERT_THAT(assembled_array->sharding().devices()->devices(),
              ElementsAreArray(array->sharding().devices()->devices()));

  TF_ASSERT_OK_AND_ASSIGN(auto single_device_arrays,
                          assembled_array->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kReuseInput,
                              SingleDeviceShardSemantics::kAddressableShards));

  ASSERT_THAT(single_device_arrays, SizeIs(1));
  ASSERT_EQ(single_device_arrays[0]->dtype(), array->dtype());
  ASSERT_EQ(single_device_arrays[0]->shape(), array->shape());
  EXPECT_THAT(single_device_arrays[0]->sharding().devices()->devices(),
              ElementsAreArray(array->sharding().devices()->devices()));
  EXPECT_EQ(single_device_arrays[0]->user_context()->Id(), UserContextId(100));
}

TEST(ArrayImplTest, CopyToSameDevices) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;
  UserContextScope user_context_scope(test_util::MakeUserContext(100));

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                      /*byte_strides=*/std::nullopt, sharding,
                                      /*layout=*/nullptr, semantics,
                                      /*host_buffer_hold=*/{}));

  TF_ASSERT_OK_AND_ASSIGN(
      auto new_arrays,
      client->CopyArrays(absl::MakeSpan(&array, 1), sharding->devices(),
                         MemoryKind(), ArrayCopySemantics::kAlwaysCopy));
  ASSERT_THAT(new_arrays, SizeIs(1));
  EXPECT_EQ(new_arrays[0]->user_context()->Id(), UserContextId(100));

  std::vector<float> out_data(6);
  auto future = new_arrays[0]->CopyToHostBuffer(
      out_data.data(),
      /*byte_strides=*/std::nullopt, ArrayCopySemantics::kAlwaysCopy);
  TF_ASSERT_OK(future.Await());
  EXPECT_THAT(out_data, ElementsAreArray(data));
}

TEST(ArrayImplTest, CopyToSameDevicesWithAddressableAndNonAddressableDevice) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  std::vector<Device*> non_addressable_devices =
      GetNonAddressableDevices(client.get());
  if (non_addressable_devices.empty()) {
    GTEST_SKIP() << "Skipping test; needs at least 1 non-addressable device.";
  }

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);

  // The non-addressable device comes first, so the position of the addressable
  // shard in the device list differs from its position among the shards that
  // this process holds.
  std::vector<Device*> devices;
  devices.reserve(2);
  devices.push_back(non_addressable_devices.at(0));
  devices.push_back(client->addressable_devices().at(0));
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList(devices));
  ShardingRef sharding =
      ConcreteEvenSharding::Create(std::move(device_list), MemoryKind(), shape,
                                   /*shard_shape=*/shape,
                                   /*is_fully_replicated=*/true);

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(
          data.data(), dtype, shape,
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  TF_ASSERT_OK_AND_ASSIGN(
      auto new_arrays,
      client->CopyArrays(absl::MakeSpan(&array, 1), /*devices=*/std::nullopt,
                         /*memory_kind=*/std::nullopt,
                         ArrayCopySemantics::kAlwaysCopy));
  ASSERT_THAT(new_arrays, SizeIs(1));
  EXPECT_EQ(*new_arrays[0]->sharding().devices(), *sharding->devices());

  TF_ASSERT_OK_AND_ASSIGN(auto shards,
                          new_arrays[0]->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kReuseInput,
                              SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_THAT(shards, SizeIs(1));
  std::vector<float> out_data(6);
  auto future = shards[0]->CopyToHostBuffer(out_data.data(),
                                            /*byte_strides=*/std::nullopt,
                                            ArrayCopySemantics::kAlwaysCopy);
  TF_ASSERT_OK(future.Await());
  EXPECT_THAT(out_data, ElementsAreArray(data));
}

TEST(ArrayImplTest, BitcastArrays) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices().size() < 2) {
    GTEST_SKIP() << "Skipping test; needs at least 2 addressable devices.";
  }

  DType dtype(DType::kF32);
  Shape shape({});
  Shape shard_shape({});
  std::vector<float> data(1);
  absl::c_iota(data, 3);
  absl::Span<Device* const> devices =
      client->addressable_devices().subspan(0, 2);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList(devices));
  ShardingRef sharding = ConcreteEvenSharding::Create(
      device_list, MemoryKind(), shape,
      /*shard_shape=*/shape, /*is_fully_replicated=*/true);

  TF_ASSERT_OK_AND_ASSIGN(
      auto array, client->MakeArrayFromHostBuffer(
                      data.data(), dtype, shape,
                      /*byte_strides=*/std::nullopt, sharding,
                      /*layout=*/nullptr,
                      Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                      /*host_buffer_hold=*/{}));

  // Bitcast a fully-replicated F32 [] array into a fully-partitioned F32 [1]
  // array.
  Shape new_shape({2});
  Shape new_shard_shape({1});
  ShardingRef new_sharding = ConcreteEvenSharding::Create(
      device_list, MemoryKind(), new_shape, new_shard_shape,
      /*is_fully_replicated=*/false);
  ArraySpec new_array_spec = {dtype, new_shape, new_sharding};

  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  absl::StatusOr<std::vector<ArrayRef>> new_arrays =
      client->BitcastArrays(absl::MakeSpan(&array, 1), {new_array_spec},
                            ArrayCopySemantics::kDonateInput);
  if (absl::IsUnimplemented(new_arrays.status())) {
    // This specific bitcast operation may not be supported by the runtime.
    GTEST_SKIP() << "Skipping test; bitcast is unimplemented.";
  }
  ASSERT_OK(new_arrays.status());
  ASSERT_THAT(*new_arrays, SizeIs(1));
  ASSERT_NE(new_arrays->front()->user_context(), nullptr);
  EXPECT_EQ(new_arrays->front()->user_context()->Id(), UserContextId(100));

  // The input array should have been donated and marked as deleted.
  EXPECT_TRUE(array->IsDeleted());

  // Some IFRT implementations that do not support bitcasting may not
  // immediately return `UnimplementedError` from `BitcastArrays`, but use an
  // error array because of asynchronous dispatch.
  absl::Status new_array_status = new_arrays->front()->GetReadyFuture().Await();
  if (absl::IsUnimplemented(new_array_status)) {
    GTEST_SKIP() << "Skipping test; bitcast is unimplemented.";
  }
  TF_ASSERT_OK(new_array_status);

  // If the bitcast was successful, the output array should have the new spec.
  ASSERT_EQ(new_arrays->front()->dtype(), new_array_spec.dtype);
  ASSERT_EQ(new_arrays->front()->shape(), new_array_spec.shape);
  ASSERT_EQ(new_arrays->front()->shared_ptr_sharding(),
            new_array_spec.sharding);
  std::shared_ptr<const PjRtLayout> actual_pjrt_layout =
      new_arrays->front()->pjrt_layout();
  ASSERT_EQ(actual_pjrt_layout, new_array_spec.layout);

  // The data in the new array should be retrievable using the new spec.
  TF_ASSERT_OK_AND_ASSIGN(
      auto single_device_arrays,
      new_arrays->front()->DisassembleIntoSingleDeviceArrays(
          ArrayCopySemantics::kReuseInput,
          SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_EQ(single_device_arrays.size(), devices.size());
  for (int i = 0; i < single_device_arrays.size(); ++i) {
    EXPECT_THAT(single_device_arrays[i]->sharding().devices()->devices(),
                ElementsAre(devices[i]));

    std::vector<float> out_data(1);
    auto future = single_device_arrays[i]->CopyToHostBuffer(
        out_data.data(),
        /*byte_strides=*/std::nullopt, ArrayCopySemantics::kAlwaysCopy);
    TF_ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAre(3));
  }
}

TEST(ArrayImplTest, BitcastArraysWithAlwaysCopyFails) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  Device* const device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  std::vector<float> data = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(
      ArrayRef array,
      client->MakeArrayFromHostBuffer(
          data.data(), DType(DType::kF32), Shape({2}),
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  ArraySpec spec = {DType(DType::kF32), Shape({2}), sharding};

  absl::StatusOr<std::vector<ArrayRef>> result = client->BitcastArrays(
      absl::MakeSpan(&array, 1), {spec}, ArrayCopySemantics::kAlwaysCopy);
  if (absl::IsUnimplemented(result.status())) {
    GTEST_SKIP() << "BitcastArrays is unimplemented.";
  }

  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, BitcastArraysWithMismatchedSpecsSizeFails) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  Device* const device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  std::vector<float> data = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(
      ArrayRef array,
      client->MakeArrayFromHostBuffer(
          data.data(), DType(DType::kF32), Shape({2}),
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  ArraySpec spec = {DType(DType::kF32), Shape({2}), sharding};

  absl::StatusOr<std::vector<ArrayRef>> result =
      client->BitcastArrays(absl::MakeSpan(&array, 1), {spec, spec},
                            ArrayCopySemantics::kDonateInput);
  if (absl::IsUnimplemented(result.status())) {
    GTEST_SKIP() << "BitcastArrays is unimplemented.";
  }

  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, BitcastArraysChangesDType) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  Device* const device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  std::vector<int32_t> s32_data = {absl::bit_cast<int32_t>(1.5f),
                                   absl::bit_cast<int32_t>(-2.25f)};
  ASSERT_OK_AND_ASSIGN(
      ArrayRef array,
      client->MakeArrayFromHostBuffer(
          s32_data.data(), DType(DType::kS32), Shape({2}),
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  ArraySpec new_spec = {DType(DType::kF32), Shape({2}), sharding};

  absl::StatusOr<std::vector<ArrayRef>> bitcast_arrays = client->BitcastArrays(
      absl::MakeSpan(&array, 1), {new_spec}, ArrayCopySemantics::kDonateInput);
  if (absl::IsUnimplemented(bitcast_arrays.status())) {
    GTEST_SKIP() << "BitcastArrays is unimplemented.";
  }
  ASSERT_OK(bitcast_arrays.status());
  ASSERT_THAT(*bitcast_arrays, SizeIs(1));
  absl::Status ready_status = (*bitcast_arrays)[0]->GetReadyFuture().Await();
  if (absl::IsUnimplemented(ready_status)) {
    GTEST_SKIP() << "BitcastArrays is unimplemented.";
  }
  ASSERT_OK(ready_status);

  EXPECT_EQ((*bitcast_arrays)[0]->dtype(), DType(DType::kF32));
  EXPECT_EQ((*bitcast_arrays)[0]->shape(), Shape({2}));
  std::vector<float> out_data(2);
  ASSERT_OK((*bitcast_arrays)[0]
                ->CopyToHostBuffer(out_data.data(),
                                   /*byte_strides=*/std::nullopt,
                                   ArrayCopySemantics::kAlwaysCopy)
                .Await());
  EXPECT_THAT(out_data, ElementsAre(1.5f, -2.25f));
}

TEST(ArrayImplTest, FullyReplicatedShardExtractsSingleDeviceArray) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  ASSERT_OK_AND_ASSIGN(DeviceListRef devices,
                       client->MakeDeviceList(client->addressable_devices()));
  Shape shape({2, 3});
  ShardingRef sharding = ConcreteEvenSharding::Create(
      std::move(devices), MemoryKind(), shape, /*shard_shape=*/shape,
      /*is_fully_replicated=*/true);
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  ASSERT_OK_AND_ASSIGN(
      ArrayRef array, client->MakeArrayFromHostBuffer(
                          data.data(), DType(DType::kF32), shape,
                          /*byte_strides=*/std::nullopt, std::move(sharding),
                          /*layout=*/nullptr,
                          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                          /*host_buffer_hold=*/nullptr));

  ASSERT_OK_AND_ASSIGN(ArrayRef shard, array->FullyReplicatedShard(
                                           ArrayCopySemantics::kReuseInput));

  EXPECT_EQ(shard->dtype(), DType(DType::kF32));
  EXPECT_EQ(shard->shape(), shape);
  EXPECT_EQ(shard->sharding().devices()->size(), 1);
  std::vector<float> out_data(6);
  ASSERT_OK(shard
                ->CopyToHostBuffer(out_data.data(),
                                   /*byte_strides=*/std::nullopt,
                                   ArrayCopySemantics::kAlwaysCopy)
                .Await());
  EXPECT_THAT(out_data, ElementsAreArray(data));
}

TEST(ArrayImplTest, FullyReplicatedShardOnPartitionedArrayFails) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  absl::Span<Device* const> devices = client->addressable_devices();
  if (devices.size() < 2) {
    GTEST_SKIP() << "This test requires at least 2 addressable devices.";
  }

  ASSERT_OK_AND_ASSIGN(DeviceListRef two_devices,
                       client->MakeDeviceList(devices.subspan(0, 2)));
  ShardingRef sharding = ConcreteEvenSharding::Create(
      std::move(two_devices), MemoryKind(), Shape({4}),
      /*shard_shape=*/Shape({2}), /*is_fully_replicated=*/false);
  std::vector<int32_t> shard0_data = {1, 2};
  std::vector<int32_t> shard1_data = {3, 4};
  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs = {{
      /*buffers=*/{{{0},
                    {shard0_data.data(), DType(DType::kS32), Shape({2}),
                     /*byte_strides=*/std::nullopt,
                     /*hold=*/nullptr}},
                   {{1},
                    {shard1_data.data(), DType(DType::kS32), Shape({2}),
                     /*byte_strides=*/std::nullopt,
                     /*hold=*/nullptr}}},
      /*array_spec=*/
      {DType(DType::kS32), Shape({4}), std::move(sharding), /*layout=*/nullptr},
  }};
  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> arrays,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(specs),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall));

  EXPECT_THAT(arrays[0]->FullyReplicatedShard(ArrayCopySemantics::kReuseInput),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, CopyToHostBufferOnDonatedCrossDeviceCopySourceFails) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  absl::Span<Device* const> devices = client->addressable_devices();
  if (devices.size() < 2) {
    GTEST_SKIP() << "This test requires at least 2 addressable devices.";
  }

  const MemoryKind memory_kind = devices[0]->Memories().front()->Kind();
  std::vector<float> data = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(
      ArrayRef src_array,
      client->MakeArrayFromHostBuffer(
          data.data(), DType(DType::kF32), Shape({2}),
          /*byte_strides=*/std::nullopt,
          SingleDeviceSharding::Create(devices[0], memory_kind),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  ASSERT_OK_AND_ASSIGN(DeviceListRef dst_devices,
                       client->MakeDeviceList({devices[1]}));
  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> copied,
      client->CopyArrays(absl::MakeSpan(&src_array, 1), std::move(dst_devices),
                         memory_kind, ArrayCopySemantics::kDonateInput));
  ASSERT_THAT(copied, SizeIs(1));

  EXPECT_TRUE(src_array->IsDeleted());
  EXPECT_THAT(src_array->GetReadyFuture().Await(), Not(IsOk()));
  std::vector<float> out_data(2);
  EXPECT_THAT(src_array
                  ->CopyToHostBuffer(out_data.data(),
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await(),
              Not(IsOk()));
}

TEST(ArrayImplTest, AssembleAndDisassembleNonAddressableArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  std::vector<Device*> non_addressable_devices =
      GetNonAddressableDevices(client.get());
  if (non_addressable_devices.size() < 2) {
    GTEST_SKIP() << "Skipping test; needs at least 2 non-addressable devices.";
  }

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device0 = client->addressable_devices().at(0);
  ShardingRef sharding0 = SingleDeviceSharding::Create(device0, MemoryKind());
  Device* device1 = client->addressable_devices().at(1);
  ShardingRef sharding1 = SingleDeviceSharding::Create(device1, MemoryKind());
  UserContextScope user_context_scope(test_util::MakeUserContext(100));

  std::vector<ArrayRef> arrays;
  Shape assembled_shape({4, 3});

  absl::flat_hash_set<DeviceId> addressable_device_ids;
  for (auto* device : client->addressable_devices()) {
    addressable_device_ids.insert(device->Id());
  }
  TF_ASSERT_OK_AND_ASSIGN(
      DeviceListRef device_list,
      client->MakeDeviceList(
          absl::MakeConstSpan(non_addressable_devices).subspan(0, 2)));
  ShardingRef assembled_sharding =
      ConcreteEvenSharding::Create(device_list, MemoryKind(), assembled_shape,
                                   shape, /*is_fully_replicated=*/false);

  TF_ASSERT_OK_AND_ASSIGN(
      auto assembled_array,
      client->AssembleArrayFromSingleDeviceArrays(
          dtype, assembled_shape, assembled_sharding, absl::MakeSpan(arrays),
          ArrayCopySemantics::kAlwaysCopy,
          SingleDeviceShardSemantics::kAddressableShards));
  EXPECT_EQ(assembled_array->user_context()->Id(), UserContextId(100));

  TF_ASSERT_OK_AND_ASSIGN(auto single_device_arrays,
                          assembled_array->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kReuseInput,
                              SingleDeviceShardSemantics::kAddressableShards));

  ASSERT_THAT(single_device_arrays, SizeIs(0));
}

TEST(ArrayImplTest, CopyToDifferentDevice) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  TF_ASSERT_OK_AND_ASSIGN(
      DeviceListRef devices,
      client->MakeDeviceList(client->addressable_devices()));

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;
  std::vector<ArrayRef> shards;
  for (auto* device : devices->devices()) {
    ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
    TF_ASSERT_OK_AND_ASSIGN(
        shards.emplace_back(),
        client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                        /*byte_strides=*/std::nullopt, sharding,
                                        /*layout=*/nullptr, semantics,
                                        /*host_buffer_hold=*/{}));
  }

  // Intentionally use different shardings to verify that each result array has
  // the correct sharding.
  std::vector<ArrayRef> arrays;
  {
    std::vector<Shape> shapes(shards.size(), shape);
    ShardingRef sharding =
        ConcreteSharding::Create(devices, MemoryKind(), shape, shapes);
    TF_ASSERT_OK_AND_ASSIGN(
        arrays.emplace_back(),
        client->AssembleArrayFromSingleDeviceArrays(
            dtype, shape, sharding, absl::MakeSpan(shards),
            ArrayCopySemantics::kAlwaysCopy,
            SingleDeviceShardSemantics::kAddressableShards));
  }
  {
    ShardingRef sharding = ConcreteEvenSharding::Create(
        devices, MemoryKind(), shape, /*shard_shape=*/shape,
        /*is_fully_replicated=*/true);
    TF_ASSERT_OK_AND_ASSIGN(
        arrays.emplace_back(),
        client->AssembleArrayFromSingleDeviceArrays(
            dtype, shape, sharding, absl::MakeSpan(shards),
            ArrayCopySemantics::kAlwaysCopy,
            SingleDeviceShardSemantics::kAddressableShards));
  }

  absl::InlinedVector<Device*, 1> new_devices;
  for (auto it = devices->devices().rbegin(); it != devices->devices().rend();
       ++it) {
    new_devices.push_back(*it);
  }
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList(new_devices));
  UserContextScope user_context_scope(test_util::MakeUserContext(100));
  TF_ASSERT_OK_AND_ASSIGN(
      auto new_arrays,
      client->CopyArrays(absl::MakeSpan(arrays), device_list, MemoryKind(),
                         ArrayCopySemantics::kAlwaysCopy));

  for (int i = 0; i < arrays.size(); ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto expected_sharding,
        arrays[i]->sharding().WithDeviceAssignment(device_list, MemoryKind()));
    EXPECT_EQ(new_arrays[i]->sharding(), *expected_sharding);
    EXPECT_EQ(new_arrays[i]->user_context()->Id(), UserContextId(100));

    TF_ASSERT_OK_AND_ASSIGN(
        auto shards, arrays[i]->DisassembleIntoSingleDeviceArrays(
                         ArrayCopySemantics::kReuseInput,
                         SingleDeviceShardSemantics::kAddressableShards));
    for (const auto& shard : shards) {
      std::vector<float> out_data(6);
      auto future = shard->CopyToHostBuffer(out_data.data(),
                                            /*byte_strides=*/std::nullopt,
                                            ArrayCopySemantics::kAlwaysCopy);
      TF_ASSERT_OK(future.Await());
      EXPECT_THAT(out_data, ElementsAreArray(data));
    }
  }
}

TEST(ArrayImplTest, CopyMixedSourceDevices) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;

  std::vector<ArrayRef> arrays;
  for (auto* device : client->addressable_devices()) {
    ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
    TF_ASSERT_OK_AND_ASSIGN(
        arrays.emplace_back(),
        client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                        /*byte_strides=*/std::nullopt, sharding,
                                        /*layout=*/nullptr, semantics,
                                        /*host_buffer_hold=*/{}));
  }

  Device* new_device = client->addressable_devices().at(1);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({new_device}));
  EXPECT_THAT(client
                  ->CopyArrays(absl::MakeSpan(arrays), std::move(device_list),
                               MemoryKind(), ArrayCopySemantics::kAlwaysCopy)
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  absl::StatusOr<std::vector<ArrayRef>> empty_copied =
      client->CopyArraysWithDonatedDst({}, {}, ArrayCopySemantics::kAlwaysCopy);
  if (!absl::IsUnimplemented(empty_copied.status())) {
    EXPECT_THAT(empty_copied, IsOkAndHolds(SizeIs(0)));
    EXPECT_THAT(
        client->CopyArraysWithDonatedDst(absl::MakeSpan(arrays),
                                         absl::MakeSpan(arrays).subspan(0, 1),
                                         ArrayCopySemantics::kAlwaysCopy),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(
        client->CopyArraysWithDonatedDst(absl::MakeSpan(arrays).subspan(0, 1),
                                         absl::MakeSpan(arrays).subspan(1, 1),
                                         ArrayCopySemantics::kReuseInput),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(
        client->CopyArraysWithDonatedDst(absl::MakeSpan(arrays).subspan(0, 1),
                                         absl::MakeSpan(arrays).subspan(0, 1),
                                         ArrayCopySemantics::kAlwaysCopy),
        StatusIs(absl::StatusCode::kInvalidArgument));
    std::vector<ArrayRef> dup_dst = {arrays[1], arrays[1]};
    EXPECT_THAT(client->CopyArraysWithDonatedDst(
                    absl::MakeSpan(arrays).subspan(0, 2),
                    absl::MakeSpan(dup_dst), ArrayCopySemantics::kAlwaysCopy),
                StatusIs(absl::StatusCode::kInvalidArgument));
    std::vector<ArrayRef> same_src = {arrays[0], arrays[0]};
    std::vector<ArrayRef> mixed_dst = {arrays[0], arrays[1]};
    EXPECT_THAT(client->CopyArraysWithDonatedDst(
                    absl::MakeSpan(same_src), absl::MakeSpan(mixed_dst),
                    ArrayCopySemantics::kAlwaysCopy),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(ArrayImplTest, CopyArraysDifferentDeviceLists) {
  ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});

  absl::Span<Device* const> devices = client->addressable_devices();
  if (devices.size() < 2) {
    GTEST_SKIP() << "This test requires at least 2 addressable devices.";
  }

  std::vector<std::vector<float>> expected_data(devices.size(),
                                                std::vector<float>(6));
  std::vector<ArrayRef> arrays;
  arrays.reserve(devices.size());

  for (int i = 0; i < devices.size(); ++i) {
    absl::c_iota(expected_data[i], i * 10);
    ShardingRef sharding =
        SingleDeviceSharding::Create(devices[i], MemoryKind());
    ASSERT_OK_AND_ASSIGN(
        arrays.emplace_back(),
        client->MakeArrayFromHostBuffer(
            expected_data[i].data(), dtype, shape,
            /*byte_strides=*/std::nullopt, std::move(sharding),
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*host_buffer_hold=*/nullptr));
  }

  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> reused,
      client->CopyArrays(absl::MakeSpan(arrays), /*devices=*/std::nullopt,
                         /*memory_kind=*/std::nullopt,
                         ArrayCopySemantics::kReuseInput));
  ASSERT_EQ(reused.size(), arrays.size());
  for (int i = 0; i < reused.size(); ++i) {
    EXPECT_EQ(*reused[i]->sharding().devices(),
              *arrays[i]->sharding().devices());
    EXPECT_EQ(reused[i]->sharding().memory_kind(),
              arrays[i]->sharding().memory_kind());

    std::vector<float> out_data(6);
    tsl::Future<> future = reused[i]->CopyToHostBuffer(
        out_data.data(), /*byte_strides=*/std::nullopt,
        ArrayCopySemantics::kAlwaysCopy);
    ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAreArray(expected_data[i]));
  }

  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> copied,
      client->CopyArrays(absl::MakeSpan(arrays), /*devices=*/std::nullopt,
                         MemoryKind("pinned_host"),
                         ArrayCopySemantics::kAlwaysCopy));
  ASSERT_EQ(copied.size(), arrays.size());
  for (int i = 0; i < copied.size(); ++i) {
    EXPECT_EQ(*copied[i]->sharding().devices(),
              *arrays[i]->sharding().devices());
    EXPECT_EQ(copied[i]->sharding().memory_kind(), MemoryKind("pinned_host"));

    std::vector<float> out_data(6);
    tsl::Future<> future = copied[i]->CopyToHostBuffer(
        out_data.data(), /*byte_strides=*/std::nullopt,
        ArrayCopySemantics::kAlwaysCopy);
    ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAreArray(expected_data[i]));
  }

  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> donated,
      client->CopyArrays(absl::MakeSpan(arrays), /*devices=*/std::nullopt,
                         /*memory_kind=*/std::nullopt,
                         ArrayCopySemantics::kDonateInput));
  ASSERT_EQ(donated.size(), arrays.size());
  for (int i = 0; i < donated.size(); ++i) {
    EXPECT_EQ(*donated[i]->sharding().devices(),
              *arrays[i]->sharding().devices());
    EXPECT_EQ(donated[i]->sharding().memory_kind(),
              arrays[i]->sharding().memory_kind());

    std::vector<float> out_data(6);
    tsl::Future<> future = donated[i]->CopyToHostBuffer(
        out_data.data(), /*byte_strides=*/std::nullopt,
        ArrayCopySemantics::kAlwaysCopy);
    ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, ElementsAreArray(expected_data[i]));
  }
}

TEST(ArrayImplTest, CopyMixedSourceMemoryKind) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices()[0]->Memories().size() <= 1) {
    GTEST_SKIP() << "This test is relevant only for clients with devices that "
                    "have more than one memory kind";
  }

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices().at(0);
  auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;

  std::vector<ArrayRef> arrays;
  for (auto* memory : device->Memories()) {
    ShardingRef sharding = SingleDeviceSharding::Create(device, memory->Kind());
    TF_ASSERT_OK_AND_ASSIGN(
        arrays.emplace_back(),
        client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                        /*byte_strides=*/std::nullopt, sharding,
                                        /*layout=*/nullptr, semantics,
                                        /*host_buffer_hold=*/{}));
  }

  Device* new_device = client->addressable_devices().at(1);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({new_device}));
  EXPECT_THAT(client
                  ->CopyArrays(absl::MakeSpan(arrays), std::move(device_list),
                               MemoryKind(), ArrayCopySemantics::kAlwaysCopy)
                  .status(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, CopyCrossMemoryKindWithDonateInput) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  Device* const src_device = client->addressable_devices().front();
  if (src_device->Memories().size() <= 1) {
    GTEST_SKIP() << "This test is relevant only for clients with devices that "
                    "have more than one memory kind";
  }

  const DType dtype(DType::kF32);
  const Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);

  Memory* const src_memory = src_device->Memories()[0];
  Memory* const dst_memory = src_device->Memories()[1];
  ASSERT_NE(src_memory->Kind(), dst_memory->Kind());

  for (const bool cross_device : {false, true}) {
    if (cross_device && client->addressable_devices().size() < 2) {
      continue;
    }
    ShardingRef sharding =
        SingleDeviceSharding::Create(src_device, src_memory->Kind());
    ASSERT_OK_AND_ASSIGN(
        ArrayRef src_array,
        client->MakeArrayFromHostBuffer(
            data.data(), dtype, shape, /*byte_strides=*/std::nullopt, sharding,
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*host_buffer_hold=*/{}));

    std::optional<DeviceListRef> dst_devices;
    if (cross_device) {
      ASSERT_OK_AND_ASSIGN(
          dst_devices,
          client->MakeDeviceList({client->addressable_devices()[1]}));
    }

    std::vector<ArrayRef> inputs = {src_array};
    ASSERT_OK_AND_ASSIGN(
        std::vector<ArrayRef> copied,
        client->CopyArrays(absl::MakeSpan(inputs), std::move(dst_devices),
                           dst_memory->Kind(),
                           ArrayCopySemantics::kDonateInput));
    ASSERT_EQ(copied.size(), 1);
    EXPECT_EQ(copied.front()->sharding().memory_kind(), dst_memory->Kind());

    std::vector<float> out_data(6);
    ASSERT_OK(copied.front()
                  ->CopyToHostBuffer(out_data.data(),
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await());
    EXPECT_THAT(out_data, ElementsAreArray(data));
  }
}

TEST(ArrayImplTest, CopyPreservesDefaultLayouts) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices()[0];

  for (Memory* const src_memory : device->Memories()) {
    for (Memory* const dst_memory : device->Memories()) {
      SCOPED_TRACE(
          absl::StrCat(src_memory->Kind(), " -> ", dst_memory->Kind()));

      ShardingRef sharding =
          SingleDeviceSharding::Create(device, src_memory->Kind());
      TF_ASSERT_OK_AND_ASSIGN(
          auto array, client->MakeArrayFromHostBuffer(
                          data.data(), dtype, shape,
                          /*byte_strides=*/std::nullopt, sharding,
                          /*layout=*/nullptr,
                          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                          /*host_buffer_hold=*/nullptr));
      TF_ASSERT_OK(array->GetReadyFuture().Await());

      std::shared_ptr<const xla::PjRtLayout> src_layout = array->pjrt_layout();
      // `layout` should be either nullptr or a concrete default layout.
      if (src_layout != nullptr) {
        TF_ASSERT_OK_AND_ASSIGN(
            auto src_default_layout,
            client->GetDefaultPjRtLayout(dtype, shape.dims(), device,
                                         src_memory->Kind()));
        EXPECT_EQ(*src_layout, *src_default_layout);
      }

      TF_ASSERT_OK_AND_ASSIGN(
          auto new_arrays, client->CopyArrays(absl::MakeSpan(&array, 1),
                                              std::nullopt, dst_memory->Kind(),
                                              ArrayCopySemantics::kAlwaysCopy));
      ASSERT_THAT(new_arrays, SizeIs(1));
      std::shared_ptr<const xla::PjRtLayout> dst_layout =
          new_arrays[0]->pjrt_layout();
      // `layout` should be either nullptr or a concrete default layout.
      if (dst_layout != nullptr) {
        TF_ASSERT_OK_AND_ASSIGN(
            auto dst_default_layout,
            client->GetDefaultPjRtLayout(dtype, shape.dims(), device,
                                         dst_memory->Kind()));
        EXPECT_EQ(*dst_layout, *dst_default_layout);
      }
    }
  }
}

TEST(ArrayImplTest, MakeAndCopyZeroSizedArrays) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  Device* const device = client->addressable_devices().front();
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({device}));

  DType dtype(DType::kF32);
  Shape shape({0, 1});

  for (Memory* const memory : device->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    ShardingRef sharding = ConcreteEvenSharding::Create(
        device_list, memory->Kind(), shape,
        /*shard_shape=*/shape, /*is_fully_replicated=*/true);
    TF_ASSERT_OK_AND_ASSIGN(
        ArrayRef array,
        client->MakeArrayFromHostBuffer(
            nullptr, dtype, shape,
            /*byte_strides=*/std::nullopt, sharding,
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*host_buffer_hold=*/nullptr));
    TF_ASSERT_OK(array->GetReadyFuture().Await());

    for (Device* const device : client->addressable_devices()) {
      TF_ASSERT_OK_AND_ASSIGN(DeviceListRef single_device_list,
                              client->MakeDeviceList({device}));
      TF_ASSERT_OK_AND_ASSIGN(
          auto copied,
          client->CopyArrays(absl::MakeSpan(&array, 1),
                             std::move(single_device_list), std::nullopt,
                             ArrayCopySemantics::kReuseInput));
      TF_ASSERT_OK(copied[0]->GetReadyFuture().Await());

      tsl::Future<> future =
          copied[0]->CopyToHostBuffer(nullptr, /*byte_strides=*/std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy);
      TF_ASSERT_OK(future.Await());
    }
  }
}

TEST(ArrayImplTest, PoisonedZeroSizedArrays) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  Device* const device = client->addressable_devices().front();
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({device}));

  DType dtype(DType::kF32);
  Shape shape({0, 1});
  const absl::Status error = absl::InternalError("injected error");

  for (Memory* const memory : device->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    ShardingRef sharding = ConcreteEvenSharding::Create(
        device_list, memory->Kind(), shape,
        /*shard_shape=*/shape, /*is_fully_replicated=*/true);
    TF_ASSERT_OK_AND_ASSIGN(
        std::vector<ArrayRef> arrays,
        client->MakeErrorArrays(error, {{
                                           /*dtype=*/dtype,
                                           /*shape=*/shape,
                                           /*sharding=*/sharding,
                                       }}));
    EXPECT_THAT(arrays[0]->GetReadyFuture().Await(),
                StatusIs(error.code(), HasSubstr(error.message())));

    for (Device* const device : client->addressable_devices()) {
      TF_ASSERT_OK_AND_ASSIGN(DeviceListRef single_device_list,
                              client->MakeDeviceList({device}));
      TF_ASSERT_OK_AND_ASSIGN(
          auto copied,
          client->CopyArrays(absl::MakeSpan(arrays),
                             std::move(single_device_list), std::nullopt,
                             ArrayCopySemantics::kReuseInput));
      EXPECT_THAT(copied[0]->GetReadyFuture().Await(),
                  StatusIs(error.code(), HasSubstr(error.message())));

      tsl::Future<> future =
          copied[0]->CopyToHostBuffer(nullptr, /*byte_strides=*/std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy);
      EXPECT_THAT(future.Await(),
                  StatusIs(error.code(), HasSubstr(error.message())));
    }
  }
}

TEST(ArrayImplTest, MakeAndCopyTokenArrays) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  Device* const device = client->addressable_devices().front();
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({device}));

  DType dtype(DType::kToken);
  Shape shape({});

  for (Memory* const memory : device->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    ShardingRef sharding = ConcreteEvenSharding::Create(
        device_list, memory->Kind(), shape,
        /*shard_shape=*/shape, /*is_fully_replicated=*/true);
    TF_ASSERT_OK_AND_ASSIGN(
        ArrayRef array,
        client->MakeArrayFromHostBuffer(
            nullptr, dtype, shape,
            /*byte_strides=*/std::nullopt, sharding,
            /*layout=*/nullptr,
            Client::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*host_buffer_hold=*/nullptr));
    TF_ASSERT_OK(array->GetReadyFuture().Await());

    for (Device* const device : client->addressable_devices()) {
      TF_ASSERT_OK_AND_ASSIGN(DeviceListRef single_device_list,
                              client->MakeDeviceList({device}));
      TF_ASSERT_OK_AND_ASSIGN(
          auto copied,
          client->CopyArrays(absl::MakeSpan(&array, 1),
                             std::move(single_device_list), std::nullopt,
                             ArrayCopySemantics::kReuseInput));
      TF_ASSERT_OK(copied[0]->GetReadyFuture().Await());

      tsl::Future<> future =
          copied[0]->CopyToHostBuffer(nullptr, /*byte_strides=*/std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy);
      TF_ASSERT_OK(future.Await());
    }
  }
}

TEST(ArrayImplTest, PoisonedTokenArrays) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  Device* const device = client->addressable_devices().front();
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({device}));

  DType dtype(DType::kToken);
  Shape shape({});
  const absl::Status error = absl::InternalError("injected error");

  for (Memory* const memory : device->Memories()) {
    SCOPED_TRACE(absl::StrCat(memory->Kind()));

    ShardingRef sharding = ConcreteEvenSharding::Create(
        device_list, memory->Kind(), shape,
        /*shard_shape=*/shape, /*is_fully_replicated=*/true);
    TF_ASSERT_OK_AND_ASSIGN(
        std::vector<ArrayRef> arrays,
        client->MakeErrorArrays(error, {{
                                           /*dtype=*/dtype,
                                           /*shape=*/shape,
                                           /*sharding=*/sharding,
                                       }}));
    EXPECT_THAT(arrays[0]->GetReadyFuture().Await(),
                StatusIs(error.code(), HasSubstr(error.message())));

    for (Device* const device : client->addressable_devices()) {
      TF_ASSERT_OK_AND_ASSIGN(DeviceListRef single_device_list,
                              client->MakeDeviceList({device}));
      TF_ASSERT_OK_AND_ASSIGN(
          auto copied,
          client->CopyArrays(absl::MakeSpan(arrays),
                             std::move(single_device_list), std::nullopt,
                             ArrayCopySemantics::kReuseInput));
      EXPECT_THAT(copied[0]->GetReadyFuture().Await(),
                  StatusIs(error.code(), HasSubstr(error.message())));

      tsl::Future<> future =
          copied[0]->CopyToHostBuffer(nullptr, /*byte_strides=*/std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy);
      EXPECT_THAT(future.Await(),
                  StatusIs(error.code(), HasSubstr(error.message())));
    }
  }
}

TEST(ArrayImplTest, CopyArraysExhaustive) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  Device* const src_device = client->addressable_devices().front();

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  std::vector<float> data2(6);
  absl::c_iota(data2, 10);

  for (Memory* const src_memory : src_device->Memories()) {
    for (Device* const dst_device : client->addressable_devices()) {
      for (Memory* const dst_memory : dst_device->Memories()) {
        SCOPED_TRACE(absl::StrCat(src_device->DebugString(), " ", src_memory,
                                  " -> ", dst_device->DebugString(), " ",
                                  dst_memory));

        ShardingRef sharding =
            SingleDeviceSharding::Create(src_device, src_memory->Kind());
        TF_ASSERT_OK_AND_ASSIGN(
            auto array,
            client->MakeArrayFromHostBuffer(
                data.data(), dtype, shape,
                /*byte_strides=*/std::nullopt, sharding,
                /*layout=*/nullptr,
                Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                /*host_buffer_hold=*/{}));
        EXPECT_EQ(array->sharding(), *sharding);

        ArrayRef new_array;
        {
          TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                                  client->MakeDeviceList({dst_device}));
          TF_ASSERT_OK_AND_ASSIGN(
              auto copied,
              client->CopyArrays(absl::MakeSpan(&array, 1),
                                 std::move(device_list), dst_memory->Kind(),
                                 ArrayCopySemantics::kAlwaysCopy));
          new_array = std::move(copied[0]);
        }
        EXPECT_THAT(new_array->sharding().devices()->devices(),
                    ElementsAre(dst_device));
        EXPECT_EQ(new_array->sharding().memory_kind(), dst_memory->Kind());

        std::vector<float> out_data(6);
        tsl::Future<void> future = new_array->CopyToHostBuffer(
            out_data.data(), /*byte_strides=*/std::nullopt,
            ArrayCopySemantics::kAlwaysCopy);
        TF_ASSERT_OK(future.Await());
        EXPECT_THAT(out_data, ElementsAreArray(data));

        ASSERT_OK_AND_ASSIGN(
            ArrayRef array2,
            client->MakeArrayFromHostBuffer(
                data2.data(), dtype, shape,
                /*byte_strides=*/std::nullopt, sharding,
                /*layout=*/nullptr,
                Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                /*host_buffer_hold=*/{}));
        ASSERT_OK_AND_ASSIGN(DeviceListRef dst_device_list,
                             client->MakeDeviceList({dst_device}));
        ASSERT_OK_AND_ASSIGN(
            std::vector<ArrayRef> copied2,
            client->CopyArrays(absl::MakeSpan(&array, 1),
                               std::move(dst_device_list), dst_memory->Kind(),
                               ArrayCopySemantics::kAlwaysCopy));
        std::vector<ArrayRef> src_batch = {array2, array};
        std::vector<ArrayRef> dst_batch = {new_array, std::move(copied2[0])};
        absl::StatusOr<std::vector<ArrayRef>> copied_with_donated_dst =
            client->CopyArraysWithDonatedDst(absl::MakeSpan(src_batch),
                                             absl::MakeSpan(dst_batch),
                                             ArrayCopySemantics::kDonateInput);
        if (!absl::IsUnimplemented(copied_with_donated_dst.status())) {
          ASSERT_OK(copied_with_donated_dst.status());
          EXPECT_TRUE(src_batch[0]->IsDeleted());
          EXPECT_TRUE(src_batch[1]->IsDeleted());
          EXPECT_TRUE(dst_batch[0]->IsDeleted());
          EXPECT_TRUE(dst_batch[1]->IsDeleted());
          ASSERT_THAT(*copied_with_donated_dst, SizeIs(2));
          for (int i = 0; i < 2; ++i) {
            ArrayRef donated_copy = std::move((*copied_with_donated_dst)[i]);
            EXPECT_THAT(donated_copy->sharding().devices()->devices(),
                        ElementsAre(dst_device));
            EXPECT_EQ(donated_copy->sharding().memory_kind(),
                      dst_memory->Kind());
            ASSERT_OK(donated_copy
                          ->CopyToHostBuffer(out_data.data(),
                                             /*byte_strides=*/std::nullopt,
                                             ArrayCopySemantics::kAlwaysCopy)
                          .Await());
            EXPECT_THAT(out_data, ElementsAreArray(i == 0 ? data2 : data));
            if (i == 0) {
              EXPECT_THAT(client->CopyArraysWithDonatedDst(
                              absl::MakeSpan(&donated_copy, 1),
                              absl::MakeSpan(&dst_batch[0], 1),
                              ArrayCopySemantics::kAlwaysCopy),
                          StatusIs(absl::StatusCode::kFailedPrecondition));
            }
          }
        }
      }
    }
  }
}

TEST(ArrayImplTest, CopyArraysSubByteDType) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  Device* const src_device = client->addressable_devices().front();

  DType dtype(DType::kS4);
  Shape shape({2, 3});
  std::vector<int8_t> data(6);
  absl::c_iota(data, 0);

  for (Memory* const src_memory : src_device->Memories()) {
    for (Device* const dst_device : client->addressable_devices()) {
      for (Memory* const dst_memory : dst_device->Memories()) {
        SCOPED_TRACE(absl::StrCat(src_device->DebugString(), " ", src_memory,
                                  " -> ", dst_device->DebugString(), " ",
                                  dst_memory));

        ShardingRef sharding =
            SingleDeviceSharding::Create(src_device, src_memory->Kind());
        TF_ASSERT_OK_AND_ASSIGN(
            auto array,
            client->MakeArrayFromHostBuffer(
                data.data(), dtype, shape,
                /*byte_strides=*/std::nullopt, sharding,
                /*layout=*/nullptr,
                Client::HostBufferSemantics::kImmutableOnlyDuringCall,
                /*host_buffer_hold=*/{}));
        EXPECT_EQ(array->sharding(), *sharding);

        ArrayRef new_array;
        {
          TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                                  client->MakeDeviceList({dst_device}));
          TF_ASSERT_OK_AND_ASSIGN(
              auto copied,
              client->CopyArrays(absl::MakeSpan(&array, 1),
                                 std::move(device_list), dst_memory->Kind(),
                                 ArrayCopySemantics::kAlwaysCopy));
          new_array = std::move(copied[0]);
        }
        EXPECT_THAT(new_array->sharding().devices()->devices(),
                    ElementsAre(dst_device));
        EXPECT_EQ(new_array->sharding().memory_kind(), dst_memory->Kind());

        std::vector<int8_t> out_data(6);
        auto future = new_array->CopyToHostBuffer(
            out_data.data(), /*byte_strides=*/std::nullopt,
            ArrayCopySemantics::kAlwaysCopy);
        TF_ASSERT_OK(future.Await());
        EXPECT_THAT(out_data, ElementsAreArray(data));
      }
    }
  }
}

TEST(ArrayImplTest, CopyPoisonedArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  Device* const src_device = client->addressable_devices().front();

  for (Memory* const src_memory : src_device->Memories()) {
    for (Device* const dst_device : client->addressable_devices()) {
      for (Memory* const dst_memory : dst_device->Memories()) {
        SCOPED_TRACE(absl::StrCat(src_device->DebugString(), " ", src_memory,
                                  " -> ", dst_device->DebugString(), " ",
                                  dst_memory));

        ArraySpec array_spec = {
            /*dtype=*/DType(DType::kF32),
            /*shape=*/Shape({2, 3}),
            /*sharding=*/
            SingleDeviceSharding::Create(src_device, src_memory->Kind()),
        };

        const absl::Status error = absl::InternalError("injected error");
        TF_ASSERT_OK_AND_ASSIGN(auto arrays,
                                client->MakeErrorArrays(error, {array_spec}));

        EXPECT_EQ(arrays.front()->dtype(), array_spec.dtype);
        EXPECT_EQ(arrays.front()->shape(), array_spec.shape);
        EXPECT_EQ(arrays.front()->sharding(), *array_spec.sharding);
        ASSERT_THAT(arrays.front()->GetReadyFuture().Await(),
                    StatusIs(error.code(), HasSubstr(error.message())));

        TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                                client->MakeDeviceList({dst_device}));
        TF_ASSERT_OK_AND_ASSIGN(
            auto copied,
            client->CopyArrays(absl::MakeSpan(arrays), std::move(device_list),
                               dst_memory->Kind(),
                               ArrayCopySemantics::kAlwaysCopy));
        ASSERT_EQ(copied.size(), 1);

        EXPECT_THAT(copied[0]->GetReadyFuture().Await(),
                    StatusIs(error.code(), HasSubstr(error.message())));
      }
    }
  }
}

TEST(ArrayImplTest, CopyArraysWithPartialReuse) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  absl::Span<Device* const> devices = client->addressable_devices();
  if (devices.size() < 4) {
    GTEST_SKIP() << "This test requires at least 4 devices";
  }

  TF_ASSERT_OK_AND_ASSIGN(
      auto src_devices,
      client->MakeDeviceList({devices[0], devices[1], devices[2], devices[3]}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto dst_devices,
      client->MakeDeviceList({devices[0], devices[2], devices[1], devices[3]}));

  DType dtype(DType::kS32);
  Shape shape({4, 3});
  Shape shard_shape({1, 3});
  ShardingRef sharding =
      ConcreteEvenSharding::Create(src_devices, MemoryKind(), shape,
                                   shard_shape, /*is_fully_replicated=*/false);

  std::vector<ArrayRef> src_arrays;
  {
    auto data0 = std::make_shared<std::vector<int32_t>>(3, 0);
    auto data1 = std::make_shared<std::vector<int32_t>>(3, 1);
    auto data2 = std::make_shared<std::vector<int32_t>>(3, 2);
    auto data3 = std::make_shared<std::vector<int32_t>>(3, 3);

    std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
    specs.push_back({
        /*buffers=*/{
            {{0},
             {data0->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
              /*hold=*/data0}},
            {{1},
             {data1->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
              /*hold=*/data1}},
            {{2},
             {data2->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
              /*hold=*/data2}},
            {{3},
             {data3->data(), dtype, shard_shape, /*byte_strides=*/std::nullopt,
              /*hold=*/data3}},
        },
        /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
    });
    TF_ASSERT_OK_AND_ASSIGN(
        src_arrays, client->MakeArraysFromHostBufferShards(
                        absl::MakeSpan(specs),
                        Client::HostBufferSemantics::kImmutableOnlyDuringCall));
    ASSERT_EQ(src_arrays.size(), 1);
  }

  TF_ASSERT_OK_AND_ASSIGN(
      auto copied,
      client->CopyArrays(absl::MakeSpan(src_arrays), dst_devices, MemoryKind(),
                         ArrayCopySemantics::kReuseInput));
  ASSERT_EQ(copied.size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(auto single_device_arrays,
                          copied[0]->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kReuseInput,
                              SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_EQ(single_device_arrays.size(), 4);

  for (int i = 0; i < single_device_arrays.size(); ++i) {
    EXPECT_THAT(single_device_arrays[i]->sharding().devices()->devices(),
                ElementsAre(dst_devices->devices()[i]));

    std::vector<int32_t> out_data(3);
    auto future = single_device_arrays[i]->CopyToHostBuffer(
        out_data.data(),
        /*byte_strides=*/std::nullopt, ArrayCopySemantics::kAlwaysCopy);
    TF_ASSERT_OK(future.Await());
    EXPECT_THAT(out_data, Each(i));
  }
}

TEST(ArrayImplTest, CopyArraysWithFewerDestinationDevicesFails) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  absl::Span<Device* const> devices = client->addressable_devices();
  if (devices.size() < 2) {
    GTEST_SKIP() << "This test requires at least 2 addressable devices.";
  }

  std::vector<float> data = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(DeviceListRef two_devices,
                       client->MakeDeviceList(devices.subspan(0, 2)));
  ASSERT_OK_AND_ASSIGN(DeviceListRef one_device,
                       client->MakeDeviceList(devices.subspan(0, 1)));
  ShardingRef sharding = ConcreteEvenSharding::Create(
      std::move(two_devices), MemoryKind(), Shape({2}),
      /*shard_shape=*/Shape({2}), /*is_fully_replicated=*/true);
  ASSERT_OK_AND_ASSIGN(
      ArrayRef two_device_array,
      client->MakeArrayFromHostBuffer(
          data.data(), DType(DType::kF32), Shape({2}),
          /*byte_strides=*/std::nullopt, std::move(sharding),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr));

  EXPECT_THAT(client->CopyArrays(absl::MakeSpan(&two_device_array, 1),
                                 std::move(one_device), MemoryKind(),
                                 ArrayCopySemantics::kAlwaysCopy),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, CopyArraysWithMoreDestinationDevicesFails) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  absl::Span<Device* const> devices = client->addressable_devices();
  if (devices.size() < 2) {
    GTEST_SKIP() << "This test requires at least 2 addressable devices.";
  }

  std::vector<float> data = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(DeviceListRef two_devices,
                       client->MakeDeviceList(devices.subspan(0, 2)));
  ShardingRef sharding = SingleDeviceSharding::Create(devices[0], MemoryKind());
  ASSERT_OK_AND_ASSIGN(
      ArrayRef single_device_array,
      client->MakeArrayFromHostBuffer(
          data.data(), DType(DType::kF32), Shape({2}),
          /*byte_strides=*/std::nullopt, std::move(sharding),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr));

  EXPECT_THAT(client->CopyArrays(absl::MakeSpan(&single_device_array, 1),
                                 std::move(two_devices), MemoryKind(),
                                 ArrayCopySemantics::kAlwaysCopy),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ArrayImplTest, CopyArraysAfterPoisonedArraySucceedsForHealthyArray) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  Device* const src_device = client->addressable_devices().front();
  Device* const dst_device = client->addressable_devices().back();
  ShardingRef src_sharding =
      SingleDeviceSharding::Create(src_device, MemoryKind());

  ArraySpec error_spec = {
      /*dtype=*/DType(DType::kF32),
      /*shape=*/Shape({2}),
      /*sharding=*/src_sharding,
  };
  absl::StatusOr<std::vector<ArrayRef>> poisoned_arrays =
      client->MakeErrorArrays(absl::InternalError("injected error"),
                              {error_spec});
  if (absl::IsUnimplemented(poisoned_arrays.status())) {
    GTEST_SKIP() << "MakeErrorArrays is not supported.";
  }
  ASSERT_OK(poisoned_arrays.status());

  std::vector<float> healthy_data = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(
      ArrayRef healthy_array,
      client->MakeArrayFromHostBuffer(
          healthy_data.data(), DType(DType::kF32), Shape({2}),
          /*byte_strides=*/std::nullopt, std::move(src_sharding),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr));
  ASSERT_OK_AND_ASSIGN(DeviceListRef dst_devices,
                       client->MakeDeviceList({dst_device}));

  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> copied_poisoned,
      client->CopyArrays(absl::MakeSpan(*poisoned_arrays), dst_devices,
                         MemoryKind(), ArrayCopySemantics::kAlwaysCopy));
  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> copied_healthy,
      client->CopyArrays(absl::MakeSpan(&healthy_array, 1), dst_devices,
                         MemoryKind(), ArrayCopySemantics::kAlwaysCopy));

  EXPECT_THAT(copied_poisoned[0]->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInternal));
  std::vector<float> out_data(2);
  ASSERT_OK(copied_healthy[0]
                ->CopyToHostBuffer(out_data.data(),
                                   /*byte_strides=*/std::nullopt,
                                   ArrayCopySemantics::kAlwaysCopy)
                .Await());
  EXPECT_THAT(out_data, ElementsAre(1.0f, 2.0f));
}

class ArrayImplHashTest : public ::testing::TestWithParam<Client::HashMode> {};

TEST_P(ArrayImplHashTest, HashValuesDifferentData) {
  ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices().size() < 2) {
    GTEST_SKIP() << "This test needs at least 2 devices";
  }
  Client::HashMode hash_mode = GetParam();

  DType dtype(DType::kF32);
  Shape shape({4});
  std::vector<float> data0 = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> data1 = {1.0f, 2.0f, 5.0f, 6.0f};

  absl::Span<Device* const> devices =
      client->addressable_devices().subspan(0, 2);
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(devices));

  std::vector<Shape> shard_shapes = {Shape({2}), Shape({2})};
  std::vector<IndexDomain> index_domains = {
      IndexDomain(Index({0}), shard_shapes[0]),
      IndexDomain(Index({2}), shard_shapes[1])};

  ShardingRef sharding = ConcreteSharding::Create(
      device_list, MemoryKind(), shape, shard_shapes, index_domains);

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs0;
  specs0.push_back({
      /*buffers=*/{{{0},
                    {data0.data(), dtype, shard_shapes[0],
                     /*byte_strides=*/std::nullopt, /*layout=*/nullptr}},
                   {{1},
                    {data0.data() + 2, dtype, shard_shapes[1],
                     /*byte_strides=*/std::nullopt, /*layout=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });
  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> arrays0,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(specs0),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  ArrayRef array0 = arrays0.front();

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs1;
  specs1.push_back({
      /*buffers=*/{{{0},
                    {data1.data(), dtype, shard_shapes[0],
                     /*byte_strides=*/std::nullopt, /*layout=*/nullptr}},
                   {{1},
                    {data1.data() + 2, dtype, shard_shapes[1],
                     /*byte_strides=*/std::nullopt, /*layout=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding, /*layout=*/nullptr},
  });
  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> arrays1,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(specs1),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  ArrayRef array1 = arrays1.front();

  absl::StatusOr<std::vector<uint64_t>> result0 =
      client->HashValues({array0}, hash_mode).Await();
  if (absl::IsUnimplemented(result0.status())) {
    GTEST_SKIP() << "HashValues not implemented";
  }
  ASSERT_OK(result0.status());

  ASSERT_OK_AND_ASSIGN(std::vector<uint64_t> result1,
                       client->HashValues({array1}, hash_mode).Await());

  EXPECT_NE(result0->front(), result1.front());
}

TEST_P(ArrayImplHashTest, HashValuesDifferentShardings) {
  ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices().size() < 2) {
    GTEST_SKIP() << "This test needs at least 2 devices";
  }
  Client::HashMode hash_mode = GetParam();

  DType dtype(DType::kF32);
  Shape shape({4});
  std::vector<float> data(4);
  absl::c_iota(data, 1.0f);

  // Array 0: Single device
  Device* device0 = client->addressable_devices().at(0);
  ShardingRef sharding0 = SingleDeviceSharding::Create(device0, MemoryKind());
  ASSERT_OK_AND_ASSIGN(
      ArrayRef array0,
      client->MakeArrayFromHostBuffer(
          data.data(), dtype, shape,
          /*byte_strides=*/std::nullopt, sharding0, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  // Array 1: Fully-replicated on 2 devices
  absl::Span<Device* const> devices =
      client->addressable_devices().subspan(0, 2);
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(devices));
  ShardingRef sharding1 = ConcreteEvenSharding::Create(
      device_list, MemoryKind(), shape, /*shard_shape=*/shape,
      /*is_fully_replicated=*/true);

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
  specs.push_back({
      /*buffers=*/{{{0},
                    {data.data(), dtype, shape,
                     /*byte_strides=*/std::nullopt, /*layout=*/nullptr}},
                   {{1},
                    {data.data(), dtype, shape,
                     /*byte_strides=*/std::nullopt, /*layout=*/nullptr}}},
      /*array_spec=*/{dtype, shape, sharding1, /*layout=*/nullptr},
  });

  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> arrays,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(specs),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  ArrayRef array1 = arrays.front();

  absl::StatusOr<std::vector<uint64_t>> result0 =
      client->HashValues({array0}, hash_mode).Await();
  if (absl::IsUnimplemented(result0.status())) {
    GTEST_SKIP() << "HashValues not implemented";
  }
  ASSERT_OK(result0.status());

  ASSERT_OK_AND_ASSIGN(std::vector<uint64_t> result1,
                       client->HashValues({array1}, hash_mode).Await());

  EXPECT_EQ(result0->front(), result1.front());
}

TEST_P(ArrayImplHashTest, HashValuesDifferentElementOrders) {
  ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  Client::HashMode hash_mode = GetParam();

  DType dtype(DType::kF32);
  Shape shape({4});
  std::vector<float> data0 = {1.0, 2.0, 3.0, 4.0};
  std::vector<float> data1 = {1.0, 3.0, 2.0, 4.0};

  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());

  ASSERT_OK_AND_ASSIGN(
      ArrayRef array0,
      client->MakeArrayFromHostBuffer(
          data0.data(), dtype, shape,
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      ArrayRef array1,
      client->MakeArrayFromHostBuffer(
          data1.data(), dtype, shape,
          /*byte_strides=*/std::nullopt, sharding, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  absl::StatusOr<std::vector<uint64_t>> result0 =
      client->HashValues({array0}, hash_mode).Await();
  if (absl::IsUnimplemented(result0.status())) {
    GTEST_SKIP() << "HashValues not implemented";
  }
  ASSERT_OK(result0.status());

  ASSERT_OK_AND_ASSIGN(std::vector<uint64_t> result1,
                       client->HashValues({array1}, hash_mode).Await());

  EXPECT_NE(result0->front(), result1.front());
}

TEST_P(ArrayImplHashTest, HashValuesInconsistentReplicas) {
  ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  if (client->addressable_devices().size() < 2) {
    GTEST_SKIP() << "This test needs at least 2 devices";
  }
  Client::HashMode hash_mode = GetParam();

  DType dtype(DType::kF32);
  Shape shape({4});
  std::vector<float> data0 = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> data1 = {1.0f, 2.0f, 3.0f, 5.0f};

  absl::Span<Device* const> devices =
      client->addressable_devices().subspan(0, 2);
  ASSERT_OK_AND_ASSIGN(
      auto array0,
      client->MakeArrayFromHostBuffer(
          data0.data(), dtype, shape, /*byte_strides=*/std::nullopt,
          SingleDeviceSharding::Create(devices[0], MemoryKind()),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto array1,
      client->MakeArrayFromHostBuffer(
          data1.data(), dtype, shape, /*byte_strides=*/std::nullopt,
          SingleDeviceSharding::Create(devices[1], MemoryKind()),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  std::vector<ArrayRef> arrays = {array0, array1};

  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(devices));
  ShardingRef sharding = ConcreteEvenSharding::Create(
      device_list, MemoryKind(), shape, /*shard_shape=*/shape,
      /*is_fully_replicated=*/true);

  ASSERT_OK_AND_ASSIGN(ArrayRef array,
                       client->AssembleArrayFromSingleDeviceArrays(
                           dtype, shape, sharding, absl::MakeSpan(arrays),
                           ArrayCopySemantics::kAlwaysCopy,
                           SingleDeviceShardSemantics::kAddressableShards));

  ASSERT_OK(array->GetReadyFuture().Await());

  absl::StatusOr<std::vector<uint64_t>> result =
      client->HashValues({array}, hash_mode).Await();
  if (absl::IsUnimplemented(result.status())) {
    GTEST_SKIP() << "HashValues not implemented";
  }
  EXPECT_THAT(result.status(), StatusIs(absl::StatusCode::kInvalidArgument));
}

INSTANTIATE_TEST_SUITE_P(
    ArrayImplHashTests, ArrayImplHashTest,
    ::testing::Values(Client::HashMode::kPhysical, Client::HashMode::kLogical),
    [](const ::testing::TestParamInfo<Client::HashMode>& info) {
      switch (info.param) {
        case Client::HashMode::kPhysical:
          return "Physical";
        case Client::HashMode::kLogical:
          return "Logical";
      }
    });

TEST(ArrayImplTest,
     LogicalHashMatchesAcrossSingleDeviceAndPartitionedShardings) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  if (client->addressable_devices().size() < 2) {
    GTEST_SKIP() << "This test needs at least 2 devices";
  }

  std::vector<float> full_data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> shard0_data = {1.0f, 2.0f};
  std::vector<float> shard1_data = {3.0f, 4.0f};

  absl::Span<Device* const> devices =
      client->addressable_devices().subspan(0, 2);
  ASSERT_OK_AND_ASSIGN(
      ArrayRef single_device_array,
      client->MakeArrayFromHostBuffer(
          full_data.data(), DType(DType::kF32), Shape({4}),
          /*byte_strides=*/std::nullopt,
          SingleDeviceSharding::Create(devices[0], MemoryKind()),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr));

  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList(devices));
  std::vector<IndexDomain> index_domains = {
      IndexDomain(Index({0}), Shape({2})),
      IndexDomain(Index({2}), Shape({2})),
  };
  ShardingRef partitioned_sharding = ConcreteSharding::Create(
      std::move(device_list), MemoryKind(), Shape({4}),
      /*shard_shapes=*/{Shape({2}), Shape({2})}, std::move(index_domains));
  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs = {{
      /*buffers=*/{{{0},
                    {shard0_data.data(), DType(DType::kF32), Shape({2}),
                     /*byte_strides=*/std::nullopt, /*hold=*/nullptr}},
                   {{1},
                    {shard1_data.data(), DType(DType::kF32), Shape({2}),
                     /*byte_strides=*/std::nullopt, /*hold=*/nullptr}}},
      /*array_spec=*/
      {DType(DType::kF32), Shape({4}), std::move(partitioned_sharding),
       /*layout=*/nullptr},
  }};
  ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> partitioned_arrays,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(specs),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall));

  std::vector<ValueRef> values = {single_device_array,
                                  partitioned_arrays.front()};
  absl::StatusOr<std::vector<uint64_t>> hashes =
      client->HashValues(values, Client::HashMode::kLogical).Await();
  if (absl::IsUnimplemented(hashes.status())) {
    GTEST_SKIP() << "HashValues not implemented";
  }
  ASSERT_OK(hashes.status());
  ASSERT_THAT(*hashes, SizeIs(2));
  EXPECT_EQ((*hashes)[0], (*hashes)[1]);
}

TEST(ArrayImplTest, GetReadyFuture) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                      /*byte_strides=*/std::nullopt, sharding,
                                      /*layout=*/nullptr, semantics,
                                      /*host_buffer_hold=*/{}));
  TF_EXPECT_OK(array->GetReadyFuture().Await());
}

TEST(ArrayImplTest, BatchedGetReadyFuture) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;

  std::vector<ValueRef> values;
  for (int i = 0; i < 4; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        values.emplace_back(),
        client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                        /*byte_strides=*/std::nullopt, sharding,
                                        /*layout=*/nullptr, semantics,
                                        /*host_buffer_hold=*/{}));
  }
  TF_EXPECT_OK(client->GetReadyFuture(values).Await());
  EXPECT_OK(client->GetReadyFuture({}).Await());
}

TEST(ArrayImplTest, BatchedGetReadyFuturePropagatesError) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  Device* const device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  ArraySpec error_spec = {
      /*dtype=*/DType(DType::kF32),
      /*shape=*/Shape({2}),
      /*sharding=*/sharding,
  };
  absl::StatusOr<std::vector<ArrayRef>> error_arrays = client->MakeErrorArrays(
      absl::InternalError("injected error"), {error_spec});
  if (absl::IsUnimplemented(error_arrays.status())) {
    GTEST_SKIP() << "MakeErrorArrays is not supported.";
  }
  ASSERT_OK(error_arrays.status());
  std::vector<float> data = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(
      ArrayRef healthy_array,
      client->MakeArrayFromHostBuffer(
          data.data(), DType(DType::kF32), Shape({2}),
          /*byte_strides=*/std::nullopt, std::move(sharding),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  std::vector<ValueRef> values = {healthy_array, error_arrays->front()};

  EXPECT_THAT(client->GetReadyFuture(values).Await(),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(ArrayImplTest, HashValuesOnEmptySpanReturnsEmptyVector) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());

  absl::StatusOr<std::vector<uint64_t>> hashes =
      client->HashValues({}, Client::HashMode::kLogical).Await();
  if (absl::IsUnimplemented(hashes.status())) {
    GTEST_SKIP() << "HashValues is not implemented.";
  }

  EXPECT_THAT(hashes, IsOkAndHolds(IsEmpty()));
}

TEST(ArrayImplTest, Delete) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                      /*byte_strides=*/std::nullopt, sharding,
                                      /*layout=*/nullptr, semantics,
                                      /*host_buffer_hold=*/{}));
  EXPECT_OK(array->Delete().Await());
  EXPECT_TRUE(array->IsDeleted());
}

TEST(ArrayImplTest, BatchedDelete) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  std::vector<ValueRef> values;
  for (int i = 0; i < 10; ++i) {
    DType dtype(DType::kF32);
    Shape shape({2, 3});
    std::vector<float> data(6);
    absl::c_iota(data, 0);
    Device* device = client->addressable_devices().at(0);
    ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
    auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;

    TF_ASSERT_OK_AND_ASSIGN(
        values.emplace_back(),
        client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                        /*byte_strides=*/std::nullopt, sharding,
                                        /*layout=*/nullptr, semantics,
                                        /*host_buffer_hold=*/{}));
  }

  // Delete the first value separately to test that Delete is idempotent.
  EXPECT_OK(values.front()->Delete().Await());
  EXPECT_OK(client->DeleteValues(absl::MakeSpan(values)).Await());

  for (const auto& value : values) {
    EXPECT_TRUE(value->IsDeleted());
  }
}

TEST(ArrayImplTest, DeleteIsIdempotent) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                      /*byte_strides=*/std::nullopt, sharding,
                                      /*layout=*/nullptr, semantics,
                                      /*host_buffer_hold=*/{}));

  auto future_1 = array->Delete();
  auto future_2 = array->Delete();

  TF_EXPECT_OK(future_1.Await());
  TF_EXPECT_OK(future_2.Await());
}

TEST(ArrayImplTest, IsDeleted) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  DType dtype(DType::kF32);
  Shape shape({2, 3});
  std::vector<float> data(6);
  absl::c_iota(data, 0);
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  auto semantics = Client::HostBufferSemantics::kImmutableOnlyDuringCall;

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->MakeArrayFromHostBuffer(data.data(), dtype, shape,
                                      /*byte_strides=*/std::nullopt, sharding,
                                      /*layout=*/nullptr, semantics,
                                      /*host_buffer_hold=*/{}));
  EXPECT_FALSE(array->IsDeleted());
  auto future = array->Delete();
  EXPECT_TRUE(array->IsDeleted());
  TF_EXPECT_OK(future.Await());
}

}  // namespace
}  // namespace ifrt
}  // namespace xla
