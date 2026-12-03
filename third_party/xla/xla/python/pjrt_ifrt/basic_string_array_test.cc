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

#include "xla/python/pjrt_ifrt/basic_string_array.h"

#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/array_spec.h"
#include "xla/python/ifrt/cleanup.h"
#include "xla/python/ifrt/client.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/layout.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt/test_util.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"

namespace xla {
namespace ifrt {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

// ////////////////////////////////////////////////////////////////////////////
//
// Common utility functions.
//

// Makes a simple single device sharded `BasicStringArray` from the
// user-supplied buffers and on_done_with_buffer callback by means of the
// factory method: `BasicStringArray::Create`. Uses the first device from the
// `client->addressable_devices()`.
absl::StatusOr<ArrayRef> CreateTestArray(
    Client* client, tsl::Future<BasicStringArray::Buffers> buffers,
    BasicStringArray::OnDoneWithBuffer on_done_with_buffer) {
  Shape shape({1});
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());

  return BasicStringArray::Create(client, shape, sharding, std::move(buffers),
                                  std::move(on_done_with_buffer),
                                  DType(DType::kString));
}

// Makes a single-sharded `BasicStringArray::Buffers` and its associated
// `BasicStringArray::OnDoneWithBuffer` from the given span of strings.
std::pair<BasicStringArray::Buffers, BasicStringArray::OnDoneWithBuffer>
MakeBuffersAndOnDoneWithBuffer(
    absl::Span<const absl::string_view> input_strings) {
  BasicStringArray::Buffers buffers;
  auto strings = std::make_shared<std::vector<absl::Cord>>();
  strings->reserve(input_strings.size());
  for (const auto input_str : input_strings) {
    strings->push_back(absl::Cord(input_str));
  }
  buffers.push_back(*strings);

  BasicStringArray::OnDoneWithBuffer on_done_with_buffer = std::move(strings);

  return std::make_pair(std::move(buffers), std::move(on_done_with_buffer));
}

// Makes a simple single device sharded `BasicStringArray` that is not ready at
// the time of creation. Returns a promise that can be set to make the array
// ready. If the callers set this promise with buffers (i.e., not an error),
// then they must ensure that the underlying strings live until the
// `on-host-buffer-done` callback they provided is run.
absl::StatusOr<std::pair<tsl::RCReference<BasicStringArray>,
                         tsl::Promise<BasicStringArray::Buffers>>>
CreateNonReadyTestArray(
    Client* client, Device* const device,
    BasicStringArray::OnDoneWithBuffer on_done_with_buffer) {
  auto [buffers_promise, buffers_future] =
      tsl::MakePromise<BasicStringArray::Buffers>();
  Shape shape({1});
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());

  ABSL_ASSIGN_OR_RETURN(auto array,
                   BasicStringArray::Create(
                       client, shape, sharding, std::move(buffers_future),
                       std::move(on_done_with_buffer), DType(DType::kString)));

  return std::make_pair(std::move(array), std::move(buffers_promise));
}

/////////////////////////////////////////////////////////////////////////////
//
// Tests related to BasicStringArray.
//

TEST(BasicStringArrayTest, CreateSuccess) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  BasicStringArray::Buffers buffers;
  buffers.push_back({absl::Cord("abc"), absl::Cord("def")});

  // This test implicitly tests that the on_done_with_buffer can be a nullptr,
  // and that the destruction of the BasicStringArray object completes
  // successfully (even when the callback is a nullptr).
  TF_EXPECT_OK(CreateTestArray(client.get(),
                               tsl::Future<BasicStringArray::Buffers>(buffers),
                               /*on_done_with_buffer=*/nullptr));
}

TEST(BasicStringArrayTest, CreateFailureWithInvalidFuture) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  // Create fails if with invalid future.
  EXPECT_THAT(
      CreateTestArray(client.get(), tsl::Future<BasicStringArray::Buffers>(),
                      /*on_done_with_buffer=*/nullptr),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BasicStringArrayTest, Destruction) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  BasicStringArray::Buffers buffers;
  buffers.push_back({absl::Cord("abc"), absl::Cord("def")});

  absl::Notification on_done_with_buffer_called;
  BasicStringArray::OnDoneWithBuffer on_done_with_buffer = MakeSharedCleanup(
      [&on_done_with_buffer_called]() { on_done_with_buffer_called.Notify(); });

  auto [array_creation_promise, array_creation_future] = tsl::MakePromise<>();

  tsl::Env::Default()->SchedClosure(
      ([&, promise = std::move(array_creation_promise)]() mutable {
        auto array = CreateTestArray(
            client.get(), tsl::Future<BasicStringArray::Buffers>(buffers),
            std::move(on_done_with_buffer));
        promise.Set(array.status());
        // `array` goes out of scope and gets destroyed.
      }));

  // Make sure that the array has been created successfully.
  TF_ASSERT_OK(array_creation_future.Await());

  // Destruction must release the buffer. That is, the `on_done_with_buffer`
  // callback must be called.
  on_done_with_buffer_called.WaitForNotification();
}

TEST(BasicStringArrayTest, InvalidBuffersAreHandledCorrectly) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 1);

  // Make a BasicStringArray::Buffer with two shards.
  auto shard0_data = std::make_shared<std::vector<absl::Cord>>();
  shard0_data->push_back(absl::Cord("abc"));
  auto shard1_data = std::make_shared<std::vector<absl::Cord>>();
  shard1_data->push_back(absl::Cord("def"));
  BasicStringArray::Buffers buffers;
  buffers.push_back(*shard0_data);
  buffers.push_back(*shard1_data);

  BasicStringArray::OnDoneWithBuffer on_done_with_buffer =
      MakeSharedCleanup([shard0_data = std::move(shard0_data),
                         shard1_data = std::move(shard1_data)]() {});

  // Make a single device array that is not ready at the time of creation.
  TF_ASSERT_OK_AND_ASSIGN(
      auto ret, CreateNonReadyTestArray(client.get(), devices[0],
                                        std::move(on_done_with_buffer)));
  auto& array = ret.first;
  auto& promise = ret.second;
  auto basic_string_array = dyn_cast<BasicStringArray>(array.get());

  // Buffers with two shards and a single-device array are inconsistent.
  tsl::Env::Default()->SchedClosure([&]() { promise.Set(buffers); });

  EXPECT_THAT(basic_string_array->GetReadyFuture().Await(),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));

  EXPECT_THAT(basic_string_array->buffers().Await(),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(BasicStringArrayTest, Delete) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  BasicStringArray::Buffers buffers;
  buffers.push_back({absl::Cord("abc"), absl::Cord("def")});
  absl::Notification on_done_with_buffer_called;
  BasicStringArray::OnDoneWithBuffer on_done_with_buffer = MakeSharedCleanup(
      [&on_done_with_buffer_called]() { on_done_with_buffer_called.Notify(); });

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));

  tsl::Env::Default()->SchedClosure([&]() { array->Delete(); });

  // Delete must have released the buffer by calling `on_done_with_buffer`.
  on_done_with_buffer_called.WaitForNotification();

  // IsDeleted should return true.
  EXPECT_TRUE(array->IsDeleted());
}

TEST(BasicStringArrayTest, DeleteReleasesOnDoneWithBufferImmediately) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client, test_util::GetClient());
  BasicStringArray::Buffers buffers;
  buffers.push_back({absl::Cord("abc"), absl::Cord("def")});
  auto hold = std::make_shared<int>(42);
  int call_count = 0;
  BasicStringArray::OnDoneWithBuffer on_done_with_buffer =
      MakeSharedCleanup([hold, &call_count]() { ++call_count; });

  ASSERT_OK_AND_ASSIGN(
      ArrayRef array,
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));
  ASSERT_OK(array->Delete().Await());
  EXPECT_EQ(call_count, 1);
  EXPECT_EQ(hold.use_count(), 1);
}

TEST(GetReadyFutureTest, SuccessCase) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  // Make a BasicStringArray with a future that is not ready.
  auto [promise, buffers_future] =
      tsl::MakePromise<BasicStringArray::Buffers>();
  TF_ASSERT_OK_AND_ASSIGN(auto array,
                          CreateTestArray(client.get(), buffers_future,
                                          /*on_done_with_buffer=*/nullptr));

  // Array should not be ready since the buffers future is not ready.
  auto ready_future = array->GetReadyFuture();
  EXPECT_FALSE(ready_future.IsKnownReady());

  // Make the buffers future ready asynchronously.
  BasicStringArray::Buffers buffers;
  buffers.push_back({absl::Cord("abc"), absl::Cord("def")});
  tsl::Env::Default()->SchedClosure(
      [&, promise = std::move(promise)]() mutable { promise.Set(buffers); });
  TF_EXPECT_OK(ready_future.Await());
}

TEST(GetReadyFutureTest, FailureCases) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  // Make a BasicStringArray with a future that is not ready.
  auto [promise, buffers_future] =
      tsl::MakePromise<BasicStringArray::Buffers>();
  TF_ASSERT_OK_AND_ASSIGN(auto array,
                          CreateTestArray(client.get(), buffers_future,
                                          /*on_done_with_buffer=*/nullptr));

  // Array should not be ready since the buffers future is not ready.
  auto ready_future = array->GetReadyFuture();
  EXPECT_FALSE(ready_future.IsKnownReady());

  // Make the buffers future ready with an error asynchronously
  tsl::Env::Default()->SchedClosure(
      [&, promise = std::move(promise)]() mutable {
        promise.Set(absl::InternalError("injected error"));
      });

  EXPECT_THAT(ready_future.Await(),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
}

TEST(MakeArrayFromHostBufferTest, SuccessCase) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  Shape shape({1});
  Device* device = client->addressable_devices().at(0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());

  auto strings = std::make_shared<std::vector<absl::Cord>>();
  strings->push_back(absl::Cord("abc"));
  strings->push_back(absl::Cord("def"));
  const void* data = strings->data();

  TF_ASSERT_OK(client->MakeArrayFromHostBuffer(
      data, DType(DType::kString), shape,
      /*byte_strides=*/std::nullopt, std::move(sharding),
      /*layout=*/nullptr, Client::HostBufferSemantics::kImmutableOnlyDuringCall,
      std::move(strings)));
}

TEST(MakeArrayFromHostBufferTest, FailureCases) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  Shape shape({1});
  Device* device = client->addressable_devices().at(0);
  ShardingRef single_device_sharding =
      SingleDeviceSharding::Create(device, MemoryKind());
  auto strings = std::make_shared<std::vector<absl::Cord>>();
  strings->push_back(absl::Cord("abc"));
  strings->push_back(absl::Cord("def"));
  const void* data = strings->data();

  // MakeArrayFromHostBuffer should check and fail if `byte_strides` in not
  // nullopt.
  EXPECT_THAT(
      client->MakeArrayFromHostBuffer(
          data, DType(DType::kString), shape,
          /*byte_strides=*/std::optional<absl::Span<const int64_t>>({8}),
          single_device_sharding,
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall, strings),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(strings.use_count(), 1);

  // MakeArrayFromHostBuffer should check and fail if the sharding is not a
  // SingleDeviceSharding.
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({device}));
  ShardingRef opaque_sharding =
      OpaqueSharding::Create(std::move(device_list), MemoryKind());
  EXPECT_THAT(
      client->MakeArrayFromHostBuffer(
          data, DType(DType::kString), shape,
          /*byte_strides=*/std::nullopt, opaque_sharding,
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall, strings),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(strings.use_count(), 1);

  // MakeArrayFromHostBuffer should check and fail if the requested
  // HostBufferSemantics is not supported.
  for (Client::HostBufferSemantics host_buffer_semantics :
       {Client::HostBufferSemantics::kImmutableZeroCopy,
        Client::HostBufferSemantics::kMutableZeroCopy}) {
    SCOPED_TRACE(
        absl::StrCat("host_buffer_semantics: ", host_buffer_semantics));
    EXPECT_THAT(client->MakeArrayFromHostBuffer(
                    data, DType(DType::kString), shape,
                    /*byte_strides=*/std::nullopt, single_device_sharding,
                    /*layout=*/nullptr, host_buffer_semantics, strings),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_EQ(strings.use_count(), 1);
  }
}

// Makes a single device sharded string ifrt::Array. Makes the necessary host
// string buffers.
absl::StatusOr<ArrayRef> MakeSingleDeviceStringTestArray(
    absl::Span<const std::string> contents, Client* client,
    Device* const device) {
  Shape shape(absl::MakeConstSpan({static_cast<int64_t>(contents.size())}));
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());

  auto strings = std::make_shared<std::vector<absl::Cord>>();
  for (const auto& content : contents) {
    strings->push_back(absl::Cord(content));
  }
  const void* data = strings->data();

  return client->MakeArrayFromHostBuffer(
      data, DType(DType::kString), shape,
      /*byte_strides=*/std::nullopt, std::move(sharding),
      /*layout=*/nullptr, Client::HostBufferSemantics::kImmutableOnlyDuringCall,
      std::move(strings));
}

// Makes a single device sharded test array containing floats on the given
// Device.
absl::StatusOr<ArrayRef> MakeSingleDeviceFloatTestArray(Client* client,
                                                        Device* const device) {
  DType dtype(DType::kF32);
  Shape shape({2, 3});
  auto data = std::make_unique<std::vector<float>>(6);
  absl::c_iota(*data, 0);
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());

  return client->MakeArrayFromHostBuffer(
      data->data(), dtype, shape,
      /*byte_strides=*/std::nullopt, sharding,
      /*layout=*/nullptr, Client::HostBufferSemantics::kImmutableOnlyDuringCall,
      /*host_buffer_hold=*/nullptr);
}

// Makes a sharded string array with four shards in total and two addressable
// shards. Uses the first two strings from the input `data`, one per shard.
absl::StatusOr<ArrayRef> MakeShardedStringTestArray(
    Client* client, absl::Span<const std::string> data,
    bool is_fully_replicated) {
  if (data.size() < 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Input data has too few strings. Need at least 2. got: ", data.size()));
  }

  std::vector<Device*> devices;
  absl::c_copy(client->addressable_devices().first(2),
               std::back_inserter(devices));
  if (devices.size() < 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Test client has too few addressable devices. Need 2, got:",
        devices.size()));
  }
  for (Device* const device : client->devices()) {
    if (device->ProcessIndex() != client->process_index()) {
      devices.push_back(device);
    }
    if (devices.size() == 4) {
      break;
    }
  }
  if (devices.size() != 4) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Test client has too few devices. Need 4, got:", devices.size()));
  }

  ABSL_ASSIGN_OR_RETURN(DeviceListRef device_list, client->MakeDeviceList(devices));
  const Shape shape = is_fully_replicated ? Shape({1}) : Shape({2, 1});
  ShardingRef sharding =
      ConcreteEvenSharding::Create(std::move(device_list), MemoryKind(), shape,
                                   Shape({1}), is_fully_replicated);

  std::vector<ArrayRef> arrays;
  for (int i = 0; i < 2; ++i) {
    ABSL_ASSIGN_OR_RETURN(auto array, MakeSingleDeviceStringTestArray(
                                     {data[i]}, client, devices[i]));
    arrays.push_back(std::move(array));
  }

  return client->AssembleArrayFromSingleDeviceArrays(
      DType(DType::kString), shape, std::move(sharding), absl::MakeSpan(arrays),
      ArrayCopySemantics::kAlwaysCopy,
      xla::ifrt::SingleDeviceShardSemantics::kAddressableShards);
}

TEST(AssembleArrayFromSingleDeviceArraysTest,
     SuccessWithReadySingleDeviceArrays) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  // Make a BasicStringArray with two underlying basic string arrays.
  const std::vector<std::string> per_shard_contents({"shard 0", "shard 1"});
  TF_ASSERT_OK_AND_ASSIGN(
      auto array, MakeShardedStringTestArray(client.get(), per_shard_contents,
                                             /*is_fully_replicated=*/false));
  auto basic_string_array = dyn_cast<BasicStringArray>(array.get());
  ASSERT_NE(basic_string_array, nullptr);
  TF_ASSERT_OK_AND_ASSIGN(auto buffers, basic_string_array->buffers().Await());
  EXPECT_EQ(buffers.size(), 2);

  for (int i = 0; i < buffers.size(); ++i) {
    SCOPED_TRACE(absl::StrCat("buffer #", i));
    auto buffer = buffers[i];
    EXPECT_THAT(buffer, ElementsAre(per_shard_contents[i]));
  }
}

TEST(AssembleArrayFromSingleDeviceArraysTest, FailsWithNonStringArrays) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({devices[0], devices[1]}));
  ShardingRef opaque_sharding =
      OpaqueSharding::Create(std::move(device_list), MemoryKind());

  std::vector<ArrayRef> arrays(2);
  TF_ASSERT_OK_AND_ASSIGN(
      arrays[0], MakeSingleDeviceFloatTestArray(client.get(), devices[0]));
  TF_ASSERT_OK_AND_ASSIGN(
      arrays[1], MakeSingleDeviceStringTestArray({"string_array_contents"},
                                                 client.get(), devices[1]));

  EXPECT_THAT(client->AssembleArrayFromSingleDeviceArrays(
                  DType(DType::kString), Shape({2}), std::move(opaque_sharding),
                  absl::MakeSpan(arrays), ArrayCopySemantics::kAlwaysCopy,
                  xla::ifrt::SingleDeviceShardSemantics::kAddressableShards),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AssembleArrayFromSingleDeviceArraysTest,
     FailsWithNonSingleDeviceStringArrays) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({devices[0], devices[1]}));
  ShardingRef opaque_sharding =
      OpaqueSharding::Create(std::move(device_list), MemoryKind());

  std::vector<ArrayRef> arrays(2);
  const std::vector<std::string> per_shard_contents({"abc", "def"});
  TF_ASSERT_OK_AND_ASSIGN(
      arrays[0], MakeShardedStringTestArray(client.get(), per_shard_contents,
                                            /*is_fully_replicated=*/false));
  TF_ASSERT_OK_AND_ASSIGN(
      arrays[1], MakeSingleDeviceStringTestArray({"string_array_contents"},
                                                 client.get(), devices[1]));

  EXPECT_THAT(client->AssembleArrayFromSingleDeviceArrays(
                  DType(DType::kString), Shape({2}), std::move(opaque_sharding),
                  absl::MakeSpan(arrays), ArrayCopySemantics::kAlwaysCopy,
                  xla::ifrt::SingleDeviceShardSemantics::kAddressableShards),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AssembleArrayFromSingleDeviceArraysTest,
     FromNonReadySingleDeviceArraysSuccess) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({devices[0], devices[1]}));
  ShardingRef opaque_sharding =
      OpaqueSharding::Create(std::move(device_list), MemoryKind());

  // Make two non-ready single device sharded arrays.
  std::vector<ArrayRef> arrays;
  std::vector<tsl::Promise<BasicStringArray::Buffers>> promises;
  arrays.reserve(2);
  auto buf_and_on_done_with_buffer = MakeBuffersAndOnDoneWithBuffer({"abc"});
  auto buffers0 = buf_and_on_done_with_buffer.first;
  auto on_done_with_buffer0 = buf_and_on_done_with_buffer.second;
  TF_ASSERT_OK_AND_ASSIGN(
      auto ret, CreateNonReadyTestArray(client.get(), devices[0],
                                        std::move(on_done_with_buffer0)));
  arrays.push_back(std::move(ret.first));
  promises.push_back(std::move(ret.second));

  buf_and_on_done_with_buffer = MakeBuffersAndOnDoneWithBuffer({"def"});
  auto buffers1 = buf_and_on_done_with_buffer.first;
  auto on_done_with_buffer1 = buf_and_on_done_with_buffer.second;
  TF_ASSERT_OK_AND_ASSIGN(
      ret, CreateNonReadyTestArray(client.get(), devices[1],
                                   std::move(on_done_with_buffer1)));
  arrays.push_back(std::move(ret.first));
  promises.push_back(std::move(ret.second));

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->AssembleArrayFromSingleDeviceArrays(
          DType(DType::kString), Shape({1}), std::move(opaque_sharding),
          absl::MakeSpan(arrays), ArrayCopySemantics::kAlwaysCopy,
          xla::ifrt::SingleDeviceShardSemantics::kAddressableShards));

  tsl::Env::Default()->SchedClosure(([&]() mutable {
    promises[0].Set(buffers0);
    promises[1].Set(buffers1);
  }));

  auto basic_string_array = dyn_cast<BasicStringArray>(array.get());
  ASSERT_NE(basic_string_array, nullptr);

  auto buffers_future = basic_string_array->buffers();
  TF_ASSERT_OK_AND_ASSIGN(auto buffers, buffers_future.Await());
  ASSERT_EQ(buffers.size(), 2);
  EXPECT_THAT(buffers[0], ElementsAre("abc"));
  EXPECT_THAT(buffers[1], ElementsAre("def"));
}

TEST(AssembleArrayFromSingleDeviceArraysTest,
     FromNonReadySingleDeviceArraysFailure) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({devices[0], devices[1]}));
  ShardingRef opaque_sharding =
      OpaqueSharding::Create(std::move(device_list), MemoryKind());

  // Make two non-ready single device sharded arrays.
  std::vector<ArrayRef> arrays;
  std::vector<tsl::Promise<BasicStringArray::Buffers>> promises;
  arrays.reserve(2);

  TF_ASSERT_OK_AND_ASSIGN(
      auto ret, CreateNonReadyTestArray(client.get(), devices[0],
                                        /*on_done_with_buffer=*/nullptr));
  arrays.push_back(std::move(ret.first));
  promises.push_back(std::move(ret.second));

  TF_ASSERT_OK_AND_ASSIGN(
      ret, CreateNonReadyTestArray(client.get(), devices[1],
                                   /*on_done_with_buffer=*/nullptr));
  arrays.push_back(std::move(ret.first));
  promises.push_back(std::move(ret.second));

  // Make a sharded BasicStringArray out of the single device arrays.
  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      client->AssembleArrayFromSingleDeviceArrays(
          DType(DType::kString), Shape({1}), std::move(opaque_sharding),
          absl::MakeSpan(arrays), ArrayCopySemantics::kAlwaysCopy,
          xla::ifrt::SingleDeviceShardSemantics::kAddressableShards));

  // Make the single device arrays become ready with an error.
  absl::Notification done_readying_single_device_arrays;
  tsl::Env::Default()->SchedClosure(([&]() mutable {
    promises[0].Set(absl::InternalError("injected from the test"));
    promises[1].Set(absl::InternalError("injected from the test"));
    done_readying_single_device_arrays.Notify();
  }));

  auto basic_string_array = dyn_cast<BasicStringArray>(array.get());
  ASSERT_NE(basic_string_array, nullptr);

  auto buffers_future = basic_string_array->buffers();
  EXPECT_THAT(buffers_future.Await(),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("injected from the test")));

  // Make sure to wait for the Closure to complete its work and set both
  // promises before returning from the test. The consequent destruction of the
  // promises can race with the Closure.
  done_readying_single_device_arrays.WaitForNotification();
}

TEST(DisassembleArrayIntoSingleDeviceArrays,
     SingleDeviceArrayDisassembleSuccess) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  auto [buffers, on_done_with_buffer] = MakeBuffersAndOnDoneWithBuffer({"abc"});

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));

  TF_ASSERT_OK_AND_ASSIGN(auto disassembled_arrays,
                          array->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kAlwaysCopy,
                              SingleDeviceShardSemantics::kAddressableShards));

  ASSERT_EQ(disassembled_arrays.size(), 1);
  auto basic_string_array =
      dyn_cast<BasicStringArray>(disassembled_arrays[0].get());

  TF_ASSERT_OK_AND_ASSIGN(auto new_buffers,
                          basic_string_array->buffers().Await());
  ASSERT_EQ(new_buffers.size(), 1);
  EXPECT_THAT(new_buffers[0], ElementsAre("abc"));
}

TEST(DisassembleArrayIntoSingleDeviceArrays, ShardedArrayDisassembleSuccess) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  const std::vector<std::string> per_shard_contents({"abc", "def"});
  TF_ASSERT_OK_AND_ASSIGN(
      auto array, MakeShardedStringTestArray(client.get(), per_shard_contents,
                                             /*is_fully_replicated=*/false));

  TF_ASSERT_OK_AND_ASSIGN(auto disassembled_arrays,
                          array->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kAlwaysCopy,
                              SingleDeviceShardSemantics::kAddressableShards));

  ASSERT_EQ(disassembled_arrays.size(), 2);

  for (int i = 0; i < disassembled_arrays.size(); ++i) {
    SCOPED_TRACE(absl::StrCat("dissembled array: ", i));
    auto basic_string_array =
        dyn_cast<BasicStringArray>(disassembled_arrays[i].get());
    TF_ASSERT_OK_AND_ASSIGN(auto buffer, basic_string_array->buffers().Await());
    ASSERT_EQ(buffer.size(), 1);
    EXPECT_THAT(buffer[0], ElementsAre(per_shard_contents[i]));
  }
}

TEST(DisassembleArrayIntoSingleDeviceArrays, FailsIfTheArrayHasBeenDeleted) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  auto [buffers, on_done_with_buffer] = MakeBuffersAndOnDoneWithBuffer({"abc"});

  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));

  array->Delete();

  EXPECT_THAT(array->DisassembleIntoSingleDeviceArrays(
                  ArrayCopySemantics::kAlwaysCopy,
                  SingleDeviceShardSemantics::kAddressableShards),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(CopyTest, SuccessSingleDeviceShardedArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);

  auto [buffers, on_done_with_buffer] = MakeBuffersAndOnDoneWithBuffer({"abc"});
  std::vector<ArrayRef> arrays;
  TF_ASSERT_OK_AND_ASSIGN(
      arrays.emplace_back(),
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));

  // CreateTestArray above would place the array on the first device. Use the
  // second one for the new array.
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({devices[1]}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto new_arrays,
      client->CopyArrays(absl::MakeSpan(arrays), std::move(device_list),
                         MemoryKind(), ArrayCopySemantics::kAlwaysCopy));

  auto new_basic_string_array = dyn_cast<BasicStringArray>(new_arrays[0].get());
  TF_ASSERT_OK_AND_ASSIGN(auto new_buffers,
                          new_basic_string_array->buffers().Await());
  ASSERT_EQ(new_buffers.size(), 1);
  EXPECT_THAT(new_buffers[0], ElementsAre("abc"));
}

TEST(CopyTest, SuccessMultiDeviceShardedArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  std::vector<Device*> devices;
  absl::c_copy(client->addressable_devices().subspan(2, 2),
               std::back_inserter(devices));
  ASSERT_EQ(devices.size(), 2);
  for (Device* const device : client->devices()) {
    if (device->ProcessIndex() != client->process_index()) {
      devices.push_back(device);
    }
    if (devices.size() == 4) {
      break;
    }
  }
  ASSERT_EQ(devices.size(), 4);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList(devices));

  const std::vector<std::string> per_shard_contents({"shard 0", "shard 1"});
  std::vector<ArrayRef> arrays;
  TF_ASSERT_OK_AND_ASSIGN(
      arrays.emplace_back(),
      MakeShardedStringTestArray(client.get(), per_shard_contents,
                                 /*is_fully_replicated=*/false));

  TF_ASSERT_OK_AND_ASSIGN(
      auto new_arrays,
      client->CopyArrays(absl::MakeSpan(arrays), std::move(device_list),
                         MemoryKind(), ArrayCopySemantics::kAlwaysCopy));

  auto new_basic_string_array = dyn_cast<BasicStringArray>(new_arrays[0].get());
  TF_ASSERT_OK_AND_ASSIGN(auto new_buffers,
                          new_basic_string_array->buffers().Await());
  ASSERT_EQ(new_buffers.size(), 2);
  EXPECT_THAT(new_buffers[0], ElementsAre("shard 0"));
  EXPECT_THAT(new_buffers[1], ElementsAre("shard 1"));
}

TEST(CopyTest, FailsAfterDeletion) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);

  auto [buffers, on_done_with_buffer] = MakeBuffersAndOnDoneWithBuffer({"abc"});
  std::vector<ArrayRef> arrays;
  TF_ASSERT_OK_AND_ASSIGN(
      arrays.emplace_back(),
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));

  arrays[0]->Delete();

  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({devices[1]}));
  EXPECT_THAT(client->CopyArrays(absl::MakeSpan(arrays), std::move(device_list),
                                 MemoryKind(), ArrayCopySemantics::kAlwaysCopy),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(CopyTest, FailsWithDifferentNumbersDevices) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);

  auto [buffers, on_done_with_buffer] = MakeBuffersAndOnDoneWithBuffer({"abc"});
  std::vector<ArrayRef> arrays;
  TF_ASSERT_OK_AND_ASSIGN(
      arrays.emplace_back(),
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));

  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({devices[0], devices[1]}));
  EXPECT_THAT(client->CopyArrays(absl::MakeSpan(arrays), std::move(device_list),
                                 MemoryKind(), ArrayCopySemantics::kAlwaysCopy),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CopyTest, NonReadySourceArraySuccessfullyBecomesReadyAfterCopy) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);

  auto buf_and_on_done_with_buffer = MakeBuffersAndOnDoneWithBuffer({"abc"});
  auto buffers = buf_and_on_done_with_buffer.first;
  auto on_done_with_buffer = buf_and_on_done_with_buffer.second;
  TF_ASSERT_OK_AND_ASSIGN(
      auto ret, CreateNonReadyTestArray(client.get(), devices[0],
                                        std::move(on_done_with_buffer)));
  std::vector<ArrayRef> arrays;
  arrays.push_back(std::move(ret.first));
  auto promise = std::move(ret.second);

  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({devices[1]}));
  TF_ASSERT_OK(client->CopyArrays(absl::MakeSpan(arrays),
                                  std::move(device_list), MemoryKind(),
                                  ArrayCopySemantics::kAlwaysCopy));

  absl::Notification done_readying_single_device_arrays;
  tsl::Env::Default()->SchedClosure(([&]() mutable {
    promise.Set(std::move(buffers));
    done_readying_single_device_arrays.Notify();
  }));

  auto basic_string_array = dyn_cast<BasicStringArray>(arrays[0].get());
  ASSERT_NE(basic_string_array, nullptr);

  TF_ASSERT_OK_AND_ASSIGN(auto new_buffers,
                          basic_string_array->buffers().Await());
  ASSERT_EQ(new_buffers.size(), 1);
  EXPECT_THAT(new_buffers[0], ElementsAre("abc"));

  // Make sure to wait for the Closure to complete its work and set both
  // promises before returning from the test. The consequent destruction of the
  // promises can race with the Closure.
  done_readying_single_device_arrays.WaitForNotification();
}

TEST(CopyTest, NonReadySourceArrayFailsToBecomeReadyAfterCopy) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);

  auto buf_and_on_done_with_buffer = MakeBuffersAndOnDoneWithBuffer({"abc"});
  auto on_done_with_buffer = buf_and_on_done_with_buffer.second;
  TF_ASSERT_OK_AND_ASSIGN(
      auto ret, CreateNonReadyTestArray(client.get(), devices[0],
                                        std::move(on_done_with_buffer)));
  std::vector<ArrayRef> arrays;
  arrays.push_back(std::move(ret.first));
  auto promise = std::move(ret.second);

  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                          client->MakeDeviceList({devices[1]}));
  TF_ASSERT_OK(client->CopyArrays(absl::MakeSpan(arrays),
                                  std::move(device_list), MemoryKind(),
                                  ArrayCopySemantics::kAlwaysCopy));

  absl::Notification done_readying_single_device_arrays;
  tsl::Env::Default()->SchedClosure(([&]() mutable {
    promise.Set(absl::InternalError("injected from the test"));
    done_readying_single_device_arrays.Notify();
  }));

  auto basic_string_array = dyn_cast<BasicStringArray>(arrays[0].get());
  ASSERT_NE(basic_string_array, nullptr);

  auto buffers_future = basic_string_array->buffers();
  EXPECT_THAT(buffers_future.Await(),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("injected from the test")));

  // Make sure to wait for the Closure to complete its work and set both
  // promises before returning from the test. The consequent destruction of the
  // promises can race with the Closure.
  done_readying_single_device_arrays.WaitForNotification();
}

TEST(FullyReplicatedShardTest, SuccessSingleDeviceShardedArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  constexpr char kContents[] = "abc";
  auto [buffers, on_done_with_buffer] =
      MakeBuffersAndOnDoneWithBuffer({kContents});
  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));

  TF_ASSERT_OK_AND_ASSIGN(
      auto relicated_shard,
      array->FullyReplicatedShard(ArrayCopySemantics::kAlwaysCopy));

  auto replicated_basic_string_array =
      dyn_cast<BasicStringArray>(relicated_shard.get());
  TF_ASSERT_OK_AND_ASSIGN(auto replicated_buffers,
                          replicated_basic_string_array->buffers().Await());
  ASSERT_EQ(replicated_buffers.size(), 1);
  EXPECT_THAT(replicated_buffers[0], ElementsAre(kContents));
}

TEST(FullyReplicatedShardTest, SuccessMultiDeviceShardedArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  constexpr char kReplicatedContents[] = "abc";
  const std::vector<std::string> per_shard_contents(
      {kReplicatedContents, kReplicatedContents});
  TF_ASSERT_OK_AND_ASSIGN(
      auto array, MakeShardedStringTestArray(client.get(), per_shard_contents,
                                             /*is_fully_replicated=*/true));

  TF_ASSERT_OK_AND_ASSIGN(
      auto replicated_shard,
      array->FullyReplicatedShard(ArrayCopySemantics::kAlwaysCopy));

  auto replicated_basic_string_array =
      dyn_cast<BasicStringArray>(replicated_shard.get());
  TF_ASSERT_OK_AND_ASSIGN(auto replicated_buffers,
                          replicated_basic_string_array->buffers().Await());
  ASSERT_EQ(replicated_buffers.size(), 1);
  EXPECT_THAT(replicated_buffers[0], ElementsAre(kReplicatedContents));
}

TEST(FullyReplicatedShardTest, FailsAfterDeletion) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  constexpr char kContents[] = "abc";
  auto [buffers, on_done_with_buffer] =
      MakeBuffersAndOnDoneWithBuffer({kContents});
  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));

  array->Delete();

  EXPECT_THAT(array->FullyReplicatedShard(ArrayCopySemantics::kAlwaysCopy),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(LayoutTest, Success) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  constexpr char kContents[] = "abc";
  auto [buffers, on_done_with_buffer] =
      MakeBuffersAndOnDoneWithBuffer({kContents});
  TF_ASSERT_OK_AND_ASSIGN(
      auto array, CreateTestArray(client.get(),
                                  tsl::Future<BasicStringArray::Buffers>(
                                      std::move(buffers)),
                                  std::move(on_done_with_buffer)));
}

TEST(LayoutTest, FailsAfterDeletion) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());

  constexpr char kContents[] = "abc";
  auto [buffers, on_done_with_buffer] =
      MakeBuffersAndOnDoneWithBuffer({kContents});
  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));

  array->Delete();
}

/////////////////////////////////////////////////////////////////////////////
//
// Tests related to CopyToHostBuffer
//

TEST(CopyToHostBufferTest, Success) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 1);
  std::vector<std::string> input_data = {"abc", "def"};
  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      MakeSingleDeviceStringTestArray(input_data, client.get(), devices[0]));

  auto data_read = std::make_unique<std::vector<absl::Cord>>(input_data.size());
  TF_ASSERT_OK(array
                   ->CopyToHostBuffer(data_read->data(),
                                      /*byte_strides=*/std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy)
                   .Await());
  EXPECT_THAT(*data_read, ElementsAreArray(input_data));
}

TEST(CopyToHostBufferTest, FailsAfterDeletion) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 1);
  std::vector<std::string> input_data = {"abc", "def"};
  TF_ASSERT_OK_AND_ASSIGN(
      auto array,
      MakeSingleDeviceStringTestArray(input_data, client.get(), devices[0]));

  TF_ASSERT_OK(array->Delete().Await());

  auto data_read = std::make_unique<std::vector<absl::Cord>>(input_data.size());
  EXPECT_THAT(array
                  ->CopyToHostBuffer(data_read->data(),
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(CopyToHostBufferTest, FailsWithMultiDeviceShardedArray) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 2);
  std::vector<std::string> per_shard_data = {"shard-0", "shard-1"};
  TF_ASSERT_OK_AND_ASSIGN(
      auto array, MakeShardedStringTestArray(client.get(), per_shard_data,
                                             /*is_fully_replicated=*/false));

  auto data_read =
      std::make_unique<std::vector<absl::Cord>>(per_shard_data.size());
  EXPECT_THAT(array
                  ->CopyToHostBuffer(data_read->data(),
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CopytoHostBufferTest,
     WorksWithNonReadySourceArrayThatSuccessfullyBecomesReadyAfterCreation) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 1);
  auto buf_and_on_done_with_buffer = MakeBuffersAndOnDoneWithBuffer({"abc"});
  auto buffers = buf_and_on_done_with_buffer.first;
  auto on_done_with_buffer = buf_and_on_done_with_buffer.second;
  TF_ASSERT_OK_AND_ASSIGN(
      auto ret, CreateNonReadyTestArray(client.get(), devices[0],
                                        std::move(on_done_with_buffer)));
  auto array = ret.first;
  auto promise = std::move(ret.second);

  auto data_read = std::make_unique<std::vector<absl::Cord>>(1);
  auto copy_completion_future =
      array->CopyToHostBuffer(data_read->data(), /*byte_strides=*/std::nullopt,
                              ArrayCopySemantics::kAlwaysCopy);

  absl::Notification done_readying_single_device_arrays;
  tsl::Env::Default()->SchedClosure(([&]() mutable {
    promise.Set(std::move(buffers));
    done_readying_single_device_arrays.Notify();
  }));

  done_readying_single_device_arrays.WaitForNotification();

  TF_ASSERT_OK(copy_completion_future.Await());
  EXPECT_THAT(*data_read, ElementsAre("abc"));
}

TEST(CopytoHostBufferTest,
     WorksWithNonReadySourceArrayThatFailsToBecomeReadyAfterCreation) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, test_util::GetClient());
  auto devices = client->addressable_devices();
  ASSERT_GE(devices.size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(
      auto ret, CreateNonReadyTestArray(client.get(), devices[0],
                                        /*on_done_with_buffer=*/nullptr));
  auto array = ret.first;
  auto promise = std::move(ret.second);

  auto data_read = std::make_unique<std::vector<absl::Cord>>(1);
  auto copy_completion_future =
      array->CopyToHostBuffer(data_read->data(), /*byte_strides=*/std::nullopt,
                              ArrayCopySemantics::kAlwaysCopy);

  absl::Notification done_readying_single_device_arrays;
  tsl::Env::Default()->SchedClosure(([&]() mutable {
    promise.Set(absl::InternalError("injected from the test"));
    done_readying_single_device_arrays.Notify();
  }));

  done_readying_single_device_arrays.WaitForNotification();

  EXPECT_THAT(copy_completion_future.Await(),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
}

TEST(CopyToHostBufferTest, FailsWhenAssembledShardExceedsShapeNumElements) {
  absl::StatusOr<std::shared_ptr<Client>> client = test_util::GetClient();
  ASSERT_THAT(client, absl_testing::IsOk());
  absl::Span<Device* const> devices = (*client)->addressable_devices();
  ASSERT_GE(devices.size(), 1);

  std::vector<std::string> shard_contents = {"abc", "def", "ghi"};
  absl::StatusOr<ArrayRef> single_device_array =
      MakeSingleDeviceStringTestArray(shard_contents, client->get(),
                                      devices[0]);
  ASSERT_THAT(single_device_array, absl_testing::IsOk());

  absl::StatusOr<DeviceListRef> device_list =
      (*client)->MakeDeviceList({devices[0]});
  ASSERT_THAT(device_list, absl_testing::IsOk());
  ShardingRef opaque_sharding =
      OpaqueSharding::Create(*std::move(device_list), MemoryKind());
  std::vector<ArrayRef> shards = {*std::move(single_device_array)};

  absl::StatusOr<ArrayRef> assembled =
      (*client)->AssembleArrayFromSingleDeviceArrays(
          DType(DType::kString), Shape({1}), std::move(opaque_sharding),
          absl::MakeSpan(shards), ArrayCopySemantics::kAlwaysCopy,
          SingleDeviceShardSemantics::kAddressableShards);
  ASSERT_THAT(assembled, absl_testing::IsOk());

  std::vector<absl::Cord> data_read = {absl::Cord("sentinel")};
  EXPECT_THAT((*assembled)
                  ->CopyToHostBuffer(data_read.data(),
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(data_read, ElementsAre("sentinel"));
}

TEST(CopyToHostBufferTest, FailsWhenShardHasFewerElementsThanShape) {
  absl::StatusOr<std::shared_ptr<Client>> client = test_util::GetClient();
  ASSERT_THAT(client, absl_testing::IsOk());
  absl::Span<Device* const> devices = (*client)->addressable_devices();
  ASSERT_GE(devices.size(), 1);

  auto [buffers, on_done_with_buffer] = MakeBuffersAndOnDoneWithBuffer({"abc"});
  ShardingRef sharding = SingleDeviceSharding::Create(devices[0], MemoryKind());
  absl::StatusOr<tsl::RCReference<BasicStringArray>> array =
      BasicStringArray::Create(
          client->get(), Shape({3}), std::move(sharding),
          tsl::Future<BasicStringArray::Buffers>(std::move(buffers)),
          std::move(on_done_with_buffer), DType(DType::kString));
  ASSERT_THAT(array, absl_testing::IsOk());

  std::vector<absl::Cord> data_read(3, absl::Cord("sentinel"));
  EXPECT_THAT((*array)
                  ->CopyToHostBuffer(data_read.data(),
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(data_read, ElementsAre("sentinel", "sentinel", "sentinel"));
}

TEST(CopyToHostBufferTest, ValidatesByteStridesAndNullHostBuffer) {
  absl::StatusOr<std::shared_ptr<Client>> client = test_util::GetClient();
  ASSERT_THAT(client, absl_testing::IsOk());
  absl::Span<Device* const> devices = (*client)->addressable_devices();
  ASSERT_GE(devices.size(), 1);

  absl::StatusOr<ArrayRef> non_empty_array =
      MakeSingleDeviceStringTestArray({"abc"}, client->get(), devices[0]);
  ASSERT_THAT(non_empty_array, absl_testing::IsOk());

  std::vector<absl::Cord> data_read(1);
  const int64_t strides[] = {16};
  EXPECT_THAT(
      (*non_empty_array)
          ->CopyToHostBuffer(data_read.data(), absl::MakeConstSpan(strides),
                             ArrayCopySemantics::kAlwaysCopy)
          .Await(),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT((*non_empty_array)
                  ->CopyToHostBuffer(/*data=*/nullptr,
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  absl::StatusOr<ArrayRef> empty_array =
      MakeSingleDeviceStringTestArray({}, client->get(), devices[0]);
  ASSERT_THAT(empty_array, absl_testing::IsOk());
  EXPECT_THAT((*empty_array)
                  ->CopyToHostBuffer(/*data=*/nullptr,
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await(),
              absl_testing::IsOk());
}

TEST(CopyToHostBufferTest, FailsWithNonAddressableSingleDeviceArray) {
  absl::StatusOr<std::shared_ptr<Client>> client = test_util::GetClient();
  ASSERT_THAT(client, absl_testing::IsOk());
  Device* non_addressable_device = nullptr;
  for (Device* const device : (*client)->devices()) {
    if (!device->IsAddressable()) {
      non_addressable_device = device;
      break;
    }
  }
  ASSERT_NE(non_addressable_device, nullptr);

  ShardingRef sharding =
      SingleDeviceSharding::Create(non_addressable_device, MemoryKind());
  absl::StatusOr<tsl::RCReference<BasicStringArray>> array =
      BasicStringArray::Create(
          client->get(), Shape({1}), std::move(sharding),
          tsl::Future<BasicStringArray::Buffers>(BasicStringArray::Buffers{}),
          /*on_done_with_buffer=*/nullptr, DType(DType::kString));
  ASSERT_THAT(array, absl_testing::IsOk());

  std::vector<absl::Cord> data_read = {absl::Cord("sentinel")};
  EXPECT_THAT((*array)
                  ->CopyToHostBuffer(data_read.data(),
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(data_read, ElementsAre("sentinel"));
}

TEST(BasicStringArrayTest, PjRtLayoutIsNullAndDefaultPjRtLayoutUnimplemented) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client,
                          test_util::GetClient());
  Device* const device = client->addressable_devices().at(0);

  auto [buffers, on_done_with_buffer] = MakeBuffersAndOnDoneWithBuffer({"a"});
  TF_ASSERT_OK_AND_ASSIGN(
      ArrayRef array,
      CreateTestArray(client.get(),
                      tsl::Future<BasicStringArray::Buffers>(buffers),
                      std::move(on_done_with_buffer)));
  EXPECT_EQ(array->pjrt_layout(), nullptr);

  EXPECT_THAT(client->GetDefaultPjRtLayout(DType(DType::kString), /*dims=*/{1},
                                           device, MemoryKind()),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(
      client->GetDefaultPjRtLayout(DType(DType::kString), /*dims=*/{1}, device,
                                   MemoryKind(UnpinnedHostMemorySpace::kKind)),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(client->GetDefaultPjRtLayout(DType(DType::kBytes), /*dims=*/{1},
                                           device, MemoryKind()),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(BasicStringArrayTest, BytesDTypePreservedAndRejectsMismatch) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client,
                          test_util::GetClient());
  Device* const device0 = client->addressable_devices().at(0);
  Device* const device1 = client->addressable_devices().at(1);

  std::vector<absl::Cord> raw_bytes = {
      absl::Cord(absl::string_view("\x00\xff\xfe\x80", 4)),
      absl::Cord(absl::string_view("raw\0bytes", 9)),
  };
  ShardingRef sharding0 = SingleDeviceSharding::Create(device0, MemoryKind());
  TF_ASSERT_OK_AND_ASSIGN(
      ArrayRef bytes_arr,
      client->MakeArrayFromHostBuffer(
          raw_bytes.data(), DType(DType::kBytes), Shape({2}),
          /*byte_strides=*/std::nullopt, sharding0, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  EXPECT_EQ(bytes_arr->dtype(), DType(DType::kBytes));

  std::vector<absl::Cord> read_back(2);
  TF_ASSERT_OK(bytes_arr
                   ->CopyToHostBuffer(read_back.data(),
                                      /*byte_strides=*/std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy)
                   .Await());
  EXPECT_EQ(read_back[0], raw_bytes[0]);
  EXPECT_EQ(read_back[1], raw_bytes[1]);

  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef device1_list,
                          client->MakeDeviceList({device1}));
  auto* bytes_basic_array = dyn_cast<BasicStringArray>(bytes_arr.get());
  ASSERT_NE(bytes_basic_array, nullptr);
  TF_ASSERT_OK_AND_ASSIGN(
      auto copied, bytes_basic_array->Copy(device1_list, MemoryKind(),
                                           ArrayCopySemantics::kAlwaysCopy));
  EXPECT_EQ(copied->dtype(), DType(DType::kBytes));

  // Replicated multi-device MakeArrayFromHostBuffer creates one buffer per
  // addressable device and preserves kBytes across FullyReplicatedShard and
  // DisassembleIntoSingleDeviceArrays.
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef both_devices,
                          client->MakeDeviceList({device0, device1}));
  ShardingRef replicated_sharding =
      ConcreteEvenSharding::Create(both_devices, MemoryKind(), Shape({2}),
                                   Shape({2}), /*is_fully_replicated=*/true);
  TF_ASSERT_OK_AND_ASSIGN(
      ArrayRef replicated_bytes,
      client->MakeArrayFromHostBuffer(
          raw_bytes.data(), DType(DType::kBytes), Shape({2}),
          /*byte_strides=*/std::nullopt, replicated_sharding,
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  EXPECT_EQ(replicated_bytes->dtype(), DType(DType::kBytes));
  TF_ASSERT_OK_AND_ASSIGN(
      ArrayRef shard,
      replicated_bytes->FullyReplicatedShard(ArrayCopySemantics::kAlwaysCopy));
  EXPECT_EQ(shard->dtype(), DType(DType::kBytes));
  TF_ASSERT_OK_AND_ASSIGN(std::vector<ArrayRef> disassembled,
                          replicated_bytes->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kAlwaysCopy,
                              SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_EQ(disassembled.size(), 2);
  EXPECT_EQ(disassembled[0]->dtype(), DType(DType::kBytes));
  EXPECT_EQ(disassembled[1]->dtype(), DType(DType::kBytes));

  // Assembling a kString shard into a kBytes array must fail fast.
  std::vector<absl::Cord> utf8 = {absl::Cord("hello"), absl::Cord("world")};
  TF_ASSERT_OK_AND_ASSIGN(
      ArrayRef string_arr,
      client->MakeArrayFromHostBuffer(
          utf8.data(), DType(DType::kString), Shape({2}),
          /*byte_strides=*/std::nullopt,
          SingleDeviceSharding::Create(device1, MemoryKind()),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  std::vector<ArrayRef> mixed = {bytes_arr, string_arr};
  ShardingRef opaque_sharding =
      OpaqueSharding::Create(both_devices, MemoryKind());
  EXPECT_THAT(client->AssembleArrayFromSingleDeviceArrays(
                  DType(DType::kBytes), Shape({4}), opaque_sharding,
                  absl::MakeSpan(mixed), ArrayCopySemantics::kAlwaysCopy,
                  SingleDeviceShardSemantics::kAddressableShards),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // BasicStringArray::DebugString includes dtype.
  EXPECT_THAT(bytes_arr->DebugString(), testing::HasSubstr("dtype=BYTES"));
  EXPECT_THAT(string_arr->DebugString(), testing::HasSubstr("dtype=STRING"));

  // Symmetric assembly mismatch (kBytes shard into kString) and
  // SingleDeviceSharding fast-path mismatch both fail fast.
  std::vector<ArrayRef> mixed_into_string = {string_arr, bytes_arr};
  EXPECT_THAT(
      client->AssembleArrayFromSingleDeviceArrays(
          DType(DType::kString), Shape({4}), opaque_sharding,
          absl::MakeSpan(mixed_into_string), ArrayCopySemantics::kAlwaysCopy,
          SingleDeviceShardSemantics::kAddressableShards),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  std::vector<ArrayRef> single_string = {string_arr};
  EXPECT_THAT(
      client->AssembleArrayFromSingleDeviceArrays(
          DType(DType::kBytes), Shape({2}),
          SingleDeviceSharding::Create(device1, MemoryKind()),
          absl::MakeSpan(single_string), ArrayCopySemantics::kAlwaysCopy,
          SingleDeviceShardSemantics::kAddressableShards),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // BasicStringArray::Create rejects non-string/bytes dtypes.
  auto [buffers, on_done_with_buffer] = MakeBuffersAndOnDoneWithBuffer({"a"});
  EXPECT_THAT(BasicStringArray::Create(
                  client.get(), Shape({1}), sharding0,
                  tsl::Future<BasicStringArray::Buffers>(buffers),
                  std::move(on_done_with_buffer), DType(DType::kF32)),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BasicStringArrayTest, BytesArrayMakeErrorArrays) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client,
                          test_util::GetClient());
  Device* const device0 = client->addressable_devices().at(0);
  ArraySpec spec = {
      /*dtype=*/DType(DType::kBytes),
      /*shape=*/Shape({2}),
      /*sharding=*/SingleDeviceSharding::Create(device0, MemoryKind()),
  };
  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> error_arrays,
      client->MakeErrorArrays(absl::InternalError("injected error"), {spec}));
  ASSERT_EQ(error_arrays.size(), 1);
  EXPECT_EQ(error_arrays[0]->dtype(), DType(DType::kBytes));
  EXPECT_THAT(error_arrays[0]->GetReadyFuture().Await(),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     testing::HasSubstr("injected error")));
  std::vector<absl::Cord> read_back(2);
  EXPECT_THAT(error_arrays[0]
                  ->CopyToHostBuffer(read_back.data(),
                                     /*byte_strides=*/std::nullopt,
                                     ArrayCopySemantics::kAlwaysCopy)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     testing::HasSubstr("injected error")));
}

TEST(BasicStringArrayTest, BytesArrayRejectsCustomLayoutAndNonAddressable) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client,
                          test_util::GetClient());
  Device* const device0 = client->addressable_devices().at(0);
  std::vector<absl::Cord> raw_bytes = {absl::Cord("a")};

  TF_ASSERT_OK_AND_ASSIGN(LayoutRef custom_layout, CompactLayout::Create({0}));
  EXPECT_THAT(
      client->MakeArrayFromHostBuffer(
          raw_bytes.data(), DType(DType::kBytes), Shape({1}),
          /*byte_strides=*/std::nullopt,
          SingleDeviceSharding::Create(device0, MemoryKind()), custom_layout,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  Device* non_addressable_device = nullptr;
  for (Device* const device : client->devices()) {
    if (!device->IsAddressable()) {
      non_addressable_device = device;
      break;
    }
  }
  ASSERT_NE(non_addressable_device, nullptr);
  // Passing data=nullptr verifies MakeStringArrayFromHostBuffer fails fast
  // before dereferencing data or releasing host_buffer_hold.
  EXPECT_THAT(
      client->MakeArrayFromHostBuffer(
          /*data=*/nullptr, DType(DType::kBytes), Shape({1}),
          /*byte_strides=*/std::nullopt,
          SingleDeviceSharding::Create(non_addressable_device, MemoryKind()),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BasicStringArrayTest, BytesArrayMakeArraysFromHostBufferShardsAndShapes) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Client> client,
                          test_util::GetClient());
  Device* const device0 = client->addressable_devices().at(0);
  Device* const device1 = client->addressable_devices().at(1);
  TF_ASSERT_OK_AND_ASSIGN(DeviceListRef both_devices,
                          client->MakeDeviceList({device0, device1}));

  // 0-D (scalar) and empty Shape({0}) kBytes round-trips.
  absl::Cord scalar_cord(absl::string_view("\x00\xfe", 2));
  ShardingRef sharding0 = SingleDeviceSharding::Create(device0, MemoryKind());
  TF_ASSERT_OK_AND_ASSIGN(
      ArrayRef scalar_arr,
      client->MakeArrayFromHostBuffer(
          &scalar_cord, DType(DType::kBytes), Shape({}),
          /*byte_strides=*/std::nullopt, sharding0, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  EXPECT_EQ(scalar_arr->dtype(), DType(DType::kBytes));
  absl::Cord scalar_out;
  TF_ASSERT_OK(scalar_arr
                   ->CopyToHostBuffer(&scalar_out,
                                      /*byte_strides=*/std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy)
                   .Await());
  EXPECT_EQ(scalar_out, scalar_cord);

  TF_ASSERT_OK_AND_ASSIGN(
      ArrayRef empty_arr,
      client->MakeArrayFromHostBuffer(
          /*data=*/nullptr, DType(DType::kBytes), Shape({0}),
          /*byte_strides=*/std::nullopt, sharding0, /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  EXPECT_EQ(empty_arr->dtype(), DType(DType::kBytes));
  TF_ASSERT_OK(empty_arr
                   ->CopyToHostBuffer(/*data=*/nullptr,
                                      /*byte_strides=*/std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy)
                   .Await());

  // MakeArraysFromHostBufferShards: replicated fast path + sharded assembly.
  std::vector<absl::Cord> rep_data = {
      absl::Cord(absl::string_view("\x00\x01", 2)),
      absl::Cord(absl::string_view("\xfe\xff", 2)),
  };
  std::vector<absl::Cord> shard0_data = {
      absl::Cord(absl::string_view("s0\x00", 3)),
  };
  std::vector<absl::Cord> shard1_data = {
      absl::Cord(absl::string_view("s1\xff", 3)),
  };
  ShardingRef replicated_sharding = ConcreteEvenSharding::Create(
      both_devices, MemoryKind(), Shape({2}), Shape({2}),
      /*is_fully_replicated=*/true);
  ShardingRef sharded_sharding = ConcreteEvenSharding::Create(
      both_devices, MemoryKind(), Shape({2}), Shape({1}),
      /*is_fully_replicated=*/false);

  std::vector<Client::MakeArraysFromHostBufferShardsSpec> specs;
  specs.push_back(Client::MakeArraysFromHostBufferShardsSpec{
      /*buffers=*/{{{0, 1},
                    Client::HostBuffer{rep_data.data(), DType(DType::kBytes),
                                       Shape({2}), std::nullopt, nullptr}}},
      /*array_spec=*/
      ArraySpec{DType(DType::kBytes), Shape({2}), replicated_sharding},
  });
  specs.push_back(Client::MakeArraysFromHostBufferShardsSpec{
      /*buffers=*/{{{0},
                    Client::HostBuffer{shard0_data.data(), DType(DType::kBytes),
                                       Shape({1}), std::nullopt, nullptr}},
                   {{1},
                    Client::HostBuffer{shard1_data.data(), DType(DType::kBytes),
                                       Shape({1}), std::nullopt, nullptr}}},
      /*array_spec=*/
      ArraySpec{DType(DType::kBytes), Shape({2}), sharded_sharding},
  });

  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> out_arrays,
      client->MakeArraysFromHostBufferShards(
          absl::MakeSpan(specs),
          Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  ASSERT_EQ(out_arrays.size(), 2);
  EXPECT_EQ(out_arrays[0]->dtype(), DType(DType::kBytes));
  EXPECT_EQ(out_arrays[1]->dtype(), DType(DType::kBytes));

  TF_ASSERT_OK_AND_ASSIGN(std::vector<ArrayRef> rep_shards,
                          out_arrays[0]->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kAlwaysCopy,
                              SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_EQ(rep_shards.size(), 2);
  for (const auto& rep_shard : rep_shards) {
    EXPECT_EQ(rep_shard->dtype(), DType(DType::kBytes));
    std::vector<absl::Cord> rep_read(2);
    TF_ASSERT_OK(rep_shard
                     ->CopyToHostBuffer(rep_read.data(), std::nullopt,
                                        ArrayCopySemantics::kAlwaysCopy)
                     .Await());
    EXPECT_EQ(rep_read, rep_data);
  }

  TF_ASSERT_OK_AND_ASSIGN(std::vector<ArrayRef> shards,
                          out_arrays[1]->DisassembleIntoSingleDeviceArrays(
                              ArrayCopySemantics::kAlwaysCopy,
                              SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_EQ(shards.size(), 2);
  EXPECT_EQ(shards[0]->dtype(), DType(DType::kBytes));
  EXPECT_EQ(shards[1]->dtype(), DType(DType::kBytes));
  std::vector<absl::Cord> s0_read(1);
  std::vector<absl::Cord> s1_read(1);
  TF_ASSERT_OK(shards[0]
                   ->CopyToHostBuffer(s0_read.data(), std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy)
                   .Await());
  TF_ASSERT_OK(shards[1]
                   ->CopyToHostBuffer(s1_read.data(), std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy)
                   .Await());
  EXPECT_EQ(s0_read, shard0_data);
  EXPECT_EQ(s1_read, shard1_data);
}

}  // namespace
}  // namespace ifrt
}  // namespace xla
