// Copyright 2023 The OpenXLA Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "xla/python/ifrt_proxy/client/array.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "google/protobuf/text_format.h"
#include "xla/layout_util.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/array_spec.h"
#include "xla/python/ifrt/basic_device_list.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/dtype.pb.h"
#include "xla/python/ifrt/layout.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/mock.h"
#include "xla/python/ifrt/remap_plan.h"
#include "xla/python/ifrt/serdes_version.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt/user_context.h"
#include "xla/python/ifrt_proxy/client/client_session.h"
#include "xla/python/ifrt_proxy/client/mock_client_session.h"
#include "xla/python/ifrt_proxy/client/mock_host_buffer.h"
#include "xla/python/ifrt_proxy/client/rpc_helper.h"
#include "xla/python/ifrt_proxy/common/array_util.h"
#include "xla/python/ifrt_proxy/common/ifrt_service.pb.h"
#include "xla/python/ifrt_proxy/common/test_utils.h"
#include "xla/python/ifrt_proxy/common/types.h"
#include "xla/python/ifrt_proxy/common/types.pb.h"
#include "xla/python/ifrt_proxy/common/versions.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "tsl/platform/protobuf.h"

using ::testing::_;
using ::testing::ElementsAre;
using ::testing::Return;
using ::tsl::protobuf::TextFormat;

namespace xla {
namespace ifrt {
namespace proxy {
namespace {

IfrtProxyVersion Version() {
  IfrtProxyVersion version;
  version.set_protocol_version(protocol_version::kClientMax);
  version.set_ifrt_serdes_version_number(
      SerDesVersion::current().version_number().value());
  return version;
}

class ArrayTest : public ::testing::Test {
 protected:
  ArrayTest()
      : session_(std::make_shared<MockClientSession>()),
        host_buffer_store_(std::make_shared<MockClientHostBufferStore>()),
        rpc_helper_(std::make_shared<RpcHelper>(Version(), session_)),
        mock_client_(std::make_shared<xla::ifrt::MockClient>()),
        mock_device_(std::make_shared<xla::ifrt::MockDevice>()),
        // Dummy layouts; they are not used in a consistent way to actual shard
        // shapes, but as placeholders.
        kLayout1(std::make_shared<xla::PjRtLayout>(
            xla::LayoutUtil::MakeDescendingLayout(1))),
        kLayout2(std::make_shared<xla::PjRtLayout>(
            xla::LayoutUtil::MakeDescendingLayout(5))) {
    rpc_helper_->set_host_buffer_store(host_buffer_store_);
  }

  void SetUp() override {
    // Default handler that ignores all uninteresting requests, but still
    // invokes the callback in order to avoid hanging the caller forever.
    EXPECT_CALL(*session_, Enqueue(_))
        .WillRepeatedly(Return(tsl::Future<ClientSession::Response>(
            absl::InternalError("Request has no mock handlers"))));
    EXPECT_CALL(*host_buffer_store_, Store(_, testing::An<absl::string_view>()))
        .WillRepeatedly(Return(tsl::Future<>(absl::OkStatus())));

    ON_CALL(*mock_client_, MakeDeviceList(_))
        .WillByDefault([](absl::Span<xla::ifrt::Device* const> devices) {
          return xla::ifrt::BasicDeviceList::Create(devices);
        });
    ON_CALL(*mock_device_, client()).WillByDefault(Return(mock_client_.get()));
    sharding_ = xla::ifrt::SingleDeviceSharding::Create(
        mock_device_.get(), xla::ifrt::MemoryKind());
  }

  std::shared_ptr<xla::ifrt::SingleDeviceSharding> sharding_;
  const std::shared_ptr<MockClientSession> session_;
  const std::shared_ptr<MockClientHostBufferStore> host_buffer_store_;
  const std::shared_ptr<RpcHelper> rpc_helper_;
  const std::shared_ptr<xla::ifrt::MockClient> mock_client_;
  const std::shared_ptr<xla::ifrt::MockDevice> mock_device_;
  const std::shared_ptr<xla::PjRtLayout> kLayout1;
  const std::shared_ptr<xla::PjRtLayout> kLayout2;
};

TEST_F(ArrayTest, Destruction) {
  // Destruction may not happen immediately because of batching at the
  // client-side. This test waits until destruction happens.
  TestQueue<IfrtRequest> requests_queue(/*pop_timeout=*/absl::Minutes(1));

  EXPECT_CALL(*session_,
              Enqueue(IfrtRequestOfType(IfrtRequest::kDestructArrayRequest)))
      .WillOnce(MockClientCaptureAndReturn(&requests_queue, IfrtResponse()));
  ON_CALL(*mock_client_, GetDefaultPjRtLayout).WillByDefault(Return(kLayout1));

  tsl::MakeRef<Array>(mock_client_.get(), rpc_helper_,
                      DType(DType::Kind::kBF16), Shape({}),
                      /*sharding=*/nullptr, ArrayHandle{1234},
                      /*layout=*/nullptr);

  auto destruct_array_request = requests_queue.Pop().destruct_array_request();
  EXPECT_THAT(destruct_array_request.array_handle(), ElementsAre(1234));
}

TEST_F(ArrayTest, FullyReplicatedShard) {
  IfrtResponse response;
  TestQueue<IfrtRequest> requests_queue(/*pop_timeout=*/absl::Minutes(1));
  ASSERT_TRUE(TextFormat::ParseFromString(
      R"pb(response_metadata {}
           fully_replicated_shard_response { array_handle: 1 })pb",
      &response));
  EXPECT_CALL(
      *session_,
      Enqueue(IfrtRequestOfType(IfrtRequest::kFullyReplicatedShardRequest)))
      .WillOnce(MockClientCaptureAndReturn(&requests_queue, response));
  ON_CALL(*mock_client_, GetDefaultPjRtLayout).WillByDefault(Return(kLayout1));

  auto array = tsl::MakeRef<Array>(
      mock_client_.get(), rpc_helper_, DType(DType::Kind::kBF16), Shape({}),
      sharding_, ArrayHandle{1234}, /*layout=*/nullptr);

  EXPECT_THAT(array->FullyReplicatedShard(ArrayCopySemantics::kAlwaysCopy),
              absl_testing::IsOk());
  auto req = requests_queue.Pop().fully_replicated_shard_request();
  EXPECT_EQ(req.array_handle(), 1234);
  EXPECT_EQ(req.result_handle(), 1);
}

TEST_F(ArrayTest, GetDefaultPjRtLayoutSuccess) {
  auto array = tsl::MakeRef<Array>(
      mock_client_.get(), rpc_helper_, DType(DType::Kind::kBF16), Shape({}),
      sharding_, ArrayHandle{1234}, /*layout=*/nullptr);
  EXPECT_EQ(array->pjrt_layout(), nullptr);
}

TEST_F(ArrayTest, GetCustomLayoutSuccess) {
  auto array = tsl::MakeRef<Array>(mock_client_.get(), rpc_helper_,
                                   DType(DType::Kind::kBF16), Shape({}),
                                   sharding_, ArrayHandle{1234}, kLayout1);
  std::shared_ptr<const xla::PjRtLayout> layout_1 = array->pjrt_layout();
  ASSERT_NE(layout_1, nullptr);
  EXPECT_EQ(*layout_1, *kLayout1);
}

TEST_F(ArrayTest, MakeArraysFromHostBufferShardsSuccess) {
  IfrtResponse response;
  const absl::string_view data = "test";
  ASSERT_TRUE(TextFormat::ParseFromString(
      R"pb(response_metadata {}
           make_arrays_from_host_buffer_shards_response {
             array_handles: 1
             array_handles: 2
           })pb",
      &response));
  EXPECT_CALL(*session_,
              Enqueue(IfrtRequestOfType(
                  IfrtRequest::kMakeArraysFromHostBufferShardsRequest)))
      .WillRepeatedly(MockClientSessionReturnResponse(response));
  std::vector<xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec> specs;
  xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec spec_1{
      /*buffers=*/{{/*shard_indices=*/{0}, xla::ifrt::Client::HostBuffer{
                                               /*data=*/(void*)data.data(),
                                               DType(DType::Kind::kBF16),
                                               Shape({}),
                                           }}},
      /*array_spec=*/xla::ifrt::ArraySpec{DType(DType::Kind::kBF16), Shape({}),
                                          sharding_, kLayout1}};
  xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec spec_2{
      /*buffers=*/{{/*shard_indices=*/{0},
                    /*host_buffer=*/xla::ifrt::Client::HostBuffer{
                        /*data=*/(void*)data.data(),
                        /*dtype=*/DType(DType::Kind::kBF16),
                        /*shape=*/Shape({}),
                    }}},
      /*array_spec=*/xla::ifrt::ArraySpec{DType(DType::Kind::kBF16), Shape({}),
                                          sharding_, kLayout2}};
  specs.push_back(spec_1);
  specs.push_back(spec_2);

  auto result = Array::MakeArraysFromHostBufferShards(
      mock_client_.get(), rpc_helper_, absl::MakeSpan(specs),
      xla::ifrt::Client::HostBufferSemantics::kImmutableOnlyDuringCall);
  TF_ASSERT_OK(result.status());
  std::shared_ptr<const xla::PjRtLayout> layout_1 =
      result.value().at(0)->pjrt_layout();
  ASSERT_NE(layout_1, nullptr);
  EXPECT_EQ(*layout_1, *kLayout1);
  std::shared_ptr<const xla::PjRtLayout> layout_2 =
      result.value().at(1)->pjrt_layout();
  ASSERT_NE(layout_2, nullptr);
  EXPECT_EQ(*layout_2, *kLayout2);
}

TEST_F(ArrayTest, MakeErrorArraysSuccess) {
  IfrtResponse response;
  ASSERT_TRUE(TextFormat::ParseFromString(
      R"pb(response_metadata {}
           make_error_arrays_response { array_handles: 1 })pb",
      &response));
  EXPECT_CALL(*session_,
              Enqueue(IfrtRequestOfType(IfrtRequest::kMakeErrorArraysRequest)))
      .WillOnce(MockClientSessionReturnResponse(response));
  std::vector<xla::ifrt::ArraySpec> specs;
  specs.push_back(xla::ifrt::ArraySpec{DType(DType::Kind::kBF16), Shape({}),
                                       sharding_, kLayout1});

  auto result = Array::MakeErrorArrays(mock_client_.get(), rpc_helper_,
                                       absl::InternalError("test error"),
                                       absl::MakeSpan(specs));
  TF_ASSERT_OK(result.status());
  std::shared_ptr<const xla::PjRtLayout> layout =
      result.value().at(0)->pjrt_layout();
  ASSERT_NE(layout, nullptr);
  EXPECT_EQ(*layout, *kLayout1);
}

TEST_F(ArrayTest, AssembleArrayFromSingleDeviceArraysSuccess) {
  IfrtResponse response;
  ASSERT_TRUE(
      TextFormat::ParseFromString(
          R"pb(response_metadata {}
               assemble_array_from_single_device_arrays_response {
                 array_handle: 1
               })pb",
          &response));
  EXPECT_CALL(*session_,
              Enqueue(IfrtRequestOfType(
                  IfrtRequest::kAssembleArrayFromSingleDeviceArraysRequest)))
      .WillOnce(MockClientSessionReturnResponse(response));

  auto array = tsl::MakeRef<Array>(mock_client_.get(), rpc_helper_,
                                   DType(DType::Kind::kBF16), Shape({}),
                                   sharding_, ArrayHandle{1234}, kLayout1);
  std::vector<tsl::RCReference<xla::ifrt::Array>> arrays;
  arrays.push_back(array);

  auto result = Array::AssembleArrayFromSingleDeviceArrays(
      mock_client_.get(), rpc_helper_, DType(DType::Kind::kBF16), Shape({}),
      sharding_, absl::MakeSpan(arrays), ArrayCopySemantics::kAlwaysCopy,
      SingleDeviceShardSemantics::kAllShards);
  TF_ASSERT_OK(result.status());
  std::shared_ptr<const xla::PjRtLayout> layout = result.value()->pjrt_layout();
  ASSERT_NE(layout, nullptr);
  EXPECT_EQ(*layout, *kLayout1);
}

TEST_F(ArrayTest, AssembleArrayFromSingleDeviceArraysDefaultPjRtLayoutSuccess) {
  IfrtResponse response;
  ASSERT_TRUE(
      TextFormat::ParseFromString(
          R"pb(response_metadata {}
               assemble_array_from_single_device_arrays_response {
                 array_handle: 1
               })pb",
          &response));
  EXPECT_CALL(*session_,
              Enqueue(IfrtRequestOfType(
                  IfrtRequest::kAssembleArrayFromSingleDeviceArraysRequest)))
      .WillOnce(MockClientSessionReturnResponse(response));
  ON_CALL(*mock_client_, GetDefaultPjRtLayout).WillByDefault(Return(kLayout1));

  auto array = tsl::MakeRef<Array>(
      mock_client_.get(), rpc_helper_, DType(DType::Kind::kBF16), Shape({}),
      sharding_, ArrayHandle{1234}, /*layout=*/nullptr);
  std::vector<tsl::RCReference<xla::ifrt::Array>> arrays;
  arrays.push_back(array);

  auto result = Array::AssembleArrayFromSingleDeviceArrays(
      mock_client_.get(), rpc_helper_, DType(DType::Kind::kBF16), Shape({}),
      sharding_, absl::MakeSpan(arrays), ArrayCopySemantics::kAlwaysCopy,
      SingleDeviceShardSemantics::kAllShards);
  TF_ASSERT_OK(result.status());
  EXPECT_EQ(result.value()->pjrt_layout(), nullptr);
}

TEST_F(ArrayTest, RemapArraysSuccess) {
  IfrtResponse response;
  ASSERT_TRUE(TextFormat::ParseFromString(
      R"pb(response_metadata {}
           remap_arrays_response { array_handles: 1 array_handles: 2 })pb",
      &response));
  EXPECT_CALL(*session_,
              Enqueue(IfrtRequestOfType(IfrtRequest::kRemapArraysRequest)))
      .WillOnce(MockClientSessionReturnResponse(response));

  auto array_1 = tsl::MakeRef<Array>(mock_client_.get(), rpc_helper_,
                                     DType(DType::Kind::kBF16), Shape({}),
                                     sharding_, ArrayHandle{1234}, kLayout1);
  auto array_2 = tsl::MakeRef<Array>(mock_client_.get(), rpc_helper_,
                                     DType(DType::Kind::kBF16), Shape({}),
                                     sharding_, ArrayHandle{1234}, kLayout2);
  std::vector<tsl::RCReference<xla::ifrt::Array>> arrays;
  arrays.push_back(array_1);
  arrays.push_back(array_2);
  absl::flat_hash_map<int, std::vector<RemapPlan::InputDeviceRange>>
      input_devices_for_output_map;
  input_devices_for_output_map[0].push_back(
      {/*in_array=*/1, sharding_->devices()});
  input_devices_for_output_map[1].push_back(
      {/*in_array=*/0, sharding_->devices()});
  std::vector<xla::ifrt::ArraySpec> input_specs;
  input_specs.push_back(xla::ifrt::ArraySpec{DType(DType::Kind::kBF16),
                                             Shape({}), sharding_, kLayout1});
  input_specs.push_back(xla::ifrt::ArraySpec{DType(DType::Kind::kBF16),
                                             Shape({}), sharding_, kLayout2});
  std::vector<xla::ifrt::ArraySpec> output_specs;
  output_specs.push_back(xla::ifrt::ArraySpec{DType(DType::Kind::kBF16),
                                              Shape({}), sharding_, kLayout2});
  output_specs.push_back(xla::ifrt::ArraySpec{DType(DType::Kind::kBF16),
                                              Shape({}), sharding_, kLayout1});
  RemapPlan plan(std::move(input_specs), std::move(output_specs),
                 std::move(input_devices_for_output_map));

  absl::StatusOr<std::vector<tsl::RCReference<xla::ifrt::Array>>> result =
      Array::RemapArrays(mock_client_.get(), rpc_helper_, plan,
                         absl::MakeSpan(arrays),
                         ArrayCopySemantics::kAlwaysCopy);

  TF_ASSERT_OK(result.status());
  std::shared_ptr<const xla::PjRtLayout> layout_1 =
      result.value().at(0)->pjrt_layout();
  ASSERT_NE(layout_1, nullptr);
  EXPECT_EQ(*layout_1, *kLayout2);
  std::shared_ptr<const xla::PjRtLayout> layout_2 =
      result.value().at(1)->pjrt_layout();
  ASSERT_NE(layout_2, nullptr);
  EXPECT_EQ(*layout_2, *kLayout1);
}

TEST_F(ArrayTest, BitcastArraysSuccess) {
  IfrtResponse response;
  ASSERT_TRUE(TextFormat::ParseFromString(
      R"pb(response_metadata {}
           bitcast_arrays_response { array_handles: 1 array_handles: 2 })pb",
      &response));
  EXPECT_CALL(*session_,
              Enqueue(IfrtRequestOfType(IfrtRequest::kBitcastArraysRequest)))
      .WillOnce(MockClientSessionReturnResponse(response));

  auto src_array = tsl::MakeRef<Array>(mock_client_.get(), rpc_helper_,
                                       DType(DType::Kind::kF32), Shape({}),
                                       sharding_, ArrayHandle{1234}, kLayout1);
  std::vector<tsl::RCReference<xla::ifrt::Array>> src_arrays{{src_array}};

  std::vector<xla::ifrt::ArraySpec> specs = {xla::ifrt::ArraySpec{
      DType(DType::Kind::kF32), Shape({1}), sharding_, kLayout2}};

  auto result = Array::BitcastArrays(mock_client_.get(), rpc_helper_,
                                     absl::MakeSpan(src_arrays), specs,
                                     ArrayCopySemantics::kDonateInput);

  TF_ASSERT_OK(result.status());
  EXPECT_EQ(result.value().at(0)->dtype(), DType(DType::Kind::kF32));
  EXPECT_EQ(result.value().at(0)->shape(), Shape({1}));
  std::shared_ptr<const xla::PjRtLayout> new_layout =
      result.value().at(0)->pjrt_layout();
  ASSERT_NE(new_layout, nullptr);
  EXPECT_EQ(*new_layout, *kLayout2);
}

TEST_F(ArrayTest, MakeBytesArrayRequiresProtocolVersion) {
  std::vector<absl::Cord> data = {
      absl::Cord(absl::string_view("\x00\xff", 2)),
  };

  IfrtProxyVersion old_version = Version();
  old_version.set_protocol_version(protocol_version::kBytesDType - 1);
  auto old_rpc_helper = std::make_shared<RpcHelper>(old_version, session_);
  old_rpc_helper->set_host_buffer_store(host_buffer_store_);

  EXPECT_CALL(*host_buffer_store_, Store(_, testing::An<absl::string_view>()))
      .Times(0);
  EXPECT_THAT(
      Array::MakeArrayFromHostBuffer(
          mock_client_.get(), old_rpc_helper, data.data(),
          DType(DType::Kind::kBytes), Shape({1}),
          /*byte_strides=*/std::nullopt, sharding_, /*layout=*/nullptr,
          xla::ifrt::Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented));

  // Non-null custom layout for kBytes is rejected synchronously before upload.
  TF_ASSERT_OK_AND_ASSIGN(LayoutRef custom_layout, CompactLayout::Create({0}));
  EXPECT_THAT(
      Array::MakeArrayFromHostBuffer(
          mock_client_.get(), rpc_helper_, data.data(),
          DType(DType::Kind::kBytes), Shape({1}),
          /*byte_strides=*/std::nullopt, sharding_, custom_layout,
          xla::ifrt::Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  std::string captured_payload;
  EXPECT_CALL(*host_buffer_store_, Store(_, testing::An<absl::string_view>()))
      .WillOnce(
          [&captured_payload](uint64_t /*handle*/, absl::string_view payload) {
            captured_payload = std::string(payload);
            return tsl::Future<>(absl::OkStatus());
          });
  IfrtResponse make_resp;
  make_resp.mutable_make_array_from_host_buffer_response()->set_array_handle(1);
  DTypeProto::Kind captured_dtype_kind = DTypeProto::KIND_UNSPECIFIED;
  EXPECT_CALL(
      *session_,
      Enqueue(IfrtRequestOfType(IfrtRequest::kMakeArrayFromHostBufferRequest)))
      .WillOnce(
          [&captured_dtype_kind, make_resp](std::shared_ptr<IfrtRequest> req) {
            captured_dtype_kind =
                req->make_array_from_host_buffer_request().dtype().kind();
            return tsl::Future<std::shared_ptr<IfrtResponse>>(
                std::make_shared<IfrtResponse>(make_resp));
          });
  TF_ASSERT_OK_AND_ASSIGN(
      ArrayRef array,
      Array::MakeArrayFromHostBuffer(
          mock_client_.get(), rpc_helper_, data.data(),
          DType(DType::Kind::kBytes), Shape({1}),
          /*byte_strides=*/std::nullopt, sharding_, /*layout=*/nullptr,
          xla::ifrt::Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));
  EXPECT_EQ(array->dtype(), DType(DType::Kind::kBytes));
  EXPECT_EQ(captured_dtype_kind, DTypeProto::KIND_BYTES);
  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<absl::Cord> deserialized,
      DeserializeStringHostBufferFromString(captured_payload));
  EXPECT_EQ(deserialized, data);
}

TEST_F(ArrayTest, BytesArrayCopyToHostBuffer) {
  const std::vector<absl::Cord> expected = {
      absl::Cord(absl::string_view("\x00\xff\xfe\x80", 4)),
      absl::Cord(absl::string_view("raw\0bytes", 9)),
  };
  TF_ASSERT_OK_AND_ASSIGN(auto serialized, SerializeStringHostBuffer(expected));

  IfrtResponse copy_resp;
  copy_resp.mutable_copy_to_host_buffer_response();
  EXPECT_CALL(*session_,
              Enqueue(IfrtRequestOfType(IfrtRequest::kCopyToHostBufferRequest)))
      .WillOnce(MockClientSessionReturnResponse(copy_resp));
  EXPECT_CALL(*host_buffer_store_, Lookup(_))
      .WillOnce(Return(tsl::Future<absl::Cord>(absl::Cord(*serialized))));
  EXPECT_CALL(*host_buffer_store_, Delete(_))
      .WillOnce(Return(tsl::Future<>(absl::OkStatus())));

  auto array = tsl::MakeRef<Array>(mock_client_.get(), rpc_helper_,
                                   DType(DType::Kind::kBytes), Shape({2}),
                                   sharding_, ArrayHandle{1234},
                                   /*layout=*/nullptr);
  std::vector<absl::Cord> read_back(2);
  TF_ASSERT_OK(array
                   ->CopyToHostBuffer(read_back.data(),
                                      /*byte_strides=*/std::nullopt,
                                      ArrayCopySemantics::kAlwaysCopy)
                   .Await());
  EXPECT_EQ(read_back, expected);
}

TEST_F(ArrayTest, MakeArraysFromHostBufferShardsBytesOldVersionFailsUpFront) {
  std::vector<float> f32_data = {1.0f};
  IfrtProxyVersion old_version = Version();
  old_version.set_protocol_version(protocol_version::kBytesDType - 1);
  auto old_rpc_helper = std::make_shared<RpcHelper>(old_version, session_);
  old_rpc_helper->set_host_buffer_store(host_buffer_store_);

  // Mixed batch: non-kBytes spec[0] followed by kBytes spec[1] with empty
  // buffers must fail up front without starting any Store() or Delete().
  EXPECT_CALL(*host_buffer_store_, Store(_, testing::An<absl::string_view>()))
      .Times(0);
  EXPECT_CALL(*host_buffer_store_, Delete(_)).Times(0);
  std::vector<xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec> old_specs =
      {
          {/*buffers=*/{{{0},
                         xla::ifrt::Client::HostBuffer{
                             f32_data.data(), DType(DType::Kind::kF32),
                             Shape({1}), std::nullopt, nullptr}}},
           /*array_spec=*/ArraySpec{DType(DType::Kind::kF32), Shape({1}),
                                    sharding_}},
          {/*buffers=*/{},
           /*array_spec=*/ArraySpec{DType(DType::Kind::kBytes), Shape({1}),
                                    sharding_}},
      };
  EXPECT_THAT(
      Array::MakeArraysFromHostBufferShards(
          mock_client_.get(), old_rpc_helper, absl::MakeSpan(old_specs),
          xla::ifrt::Client::HostBufferSemantics::kImmutableOnlyDuringCall),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(ArrayTest, MakeArraysFromHostBufferShardsBytesPayload) {
  std::vector<absl::Cord> bytes_data = {
      absl::Cord(absl::string_view("\x00\xff", 2)),
  };
  std::string captured_payload;
  EXPECT_CALL(*host_buffer_store_, Store(_, testing::An<absl::string_view>()))
      .WillOnce(
          [&captured_payload](uint64_t /*handle*/, absl::string_view payload) {
            captured_payload = std::string(payload);
            return tsl::Future<>(absl::OkStatus());
          });
  IfrtResponse shards_resp;
  shards_resp.mutable_make_arrays_from_host_buffer_shards_response()
      ->add_array_handles(1);
  DTypeProto::Kind captured_array_spec_kind = DTypeProto::KIND_UNSPECIFIED;
  DTypeProto::Kind captured_host_buffer_kind = DTypeProto::KIND_UNSPECIFIED;
  EXPECT_CALL(*session_,
              Enqueue(IfrtRequestOfType(
                  IfrtRequest::kMakeArraysFromHostBufferShardsRequest)))
      .WillOnce([&captured_array_spec_kind, &captured_host_buffer_kind,
                 shards_resp](std::shared_ptr<IfrtRequest> req) {
        const auto& spec_proto =
            req->make_arrays_from_host_buffer_shards_request().specs(0);
        captured_array_spec_kind = spec_proto.array_spec().dtype().kind();
        captured_host_buffer_kind = spec_proto.host_buffers(0).dtype().kind();
        return tsl::Future<std::shared_ptr<IfrtResponse>>(
            std::make_shared<IfrtResponse>(shards_resp));
      });
  std::vector<xla::ifrt::Client::MakeArraysFromHostBufferShardsSpec> new_specs =
      {
          {/*buffers=*/{{{0},
                         xla::ifrt::Client::HostBuffer{
                             bytes_data.data(), DType(DType::Kind::kBytes),
                             Shape({1}), std::nullopt, nullptr}}},
           /*array_spec=*/ArraySpec{DType(DType::Kind::kBytes), Shape({1}),
                                    sharding_}},
      };
  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<ArrayRef> arrays,
      Array::MakeArraysFromHostBufferShards(
          mock_client_.get(), rpc_helper_, absl::MakeSpan(new_specs),
          xla::ifrt::Client::HostBufferSemantics::kImmutableOnlyDuringCall));
  ASSERT_EQ(arrays.size(), 1);
  EXPECT_EQ(arrays[0]->dtype(), DType(DType::Kind::kBytes));
  EXPECT_EQ(captured_array_spec_kind, DTypeProto::KIND_BYTES);
  EXPECT_EQ(captured_host_buffer_kind, DTypeProto::KIND_BYTES);
  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<absl::Cord> deserialized,
      DeserializeStringHostBufferFromString(captured_payload));
  EXPECT_EQ(deserialized, bytes_data);
}

TEST_F(ArrayTest, BytesDTypeVersionGateAcrossArrayRpcs) {
  IfrtProxyVersion old_version = Version();
  old_version.set_protocol_version(protocol_version::kBytesDType - 1);
  auto old_rpc_helper = std::make_shared<RpcHelper>(old_version, session_);
  old_rpc_helper->set_host_buffer_store(host_buffer_store_);

  ArraySpec bytes_spec{DType(DType::Kind::kBytes), Shape({1}), sharding_};
  ArraySpec f32_spec{DType(DType::Kind::kF32), Shape({1}), sharding_};
  auto f32_array = tsl::MakeRef<Array>(mock_client_.get(), old_rpc_helper,
                                       DType(DType::Kind::kF32), Shape({1}),
                                       sharding_, ArrayHandle{1234}, kLayout1);
  std::vector<ArrayRef> single_arr = {f32_array};

  EXPECT_THAT(Array::MakeErrorArrays(mock_client_.get(), old_rpc_helper,
                                     absl::InternalError("boom"), {bytes_spec}),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));

  EXPECT_THAT(Array::AssembleArrayFromSingleDeviceArrays(
                  mock_client_.get(), old_rpc_helper,
                  DType(DType::Kind::kBytes), Shape({1}), sharding_,
                  absl::MakeSpan(single_arr), ArrayCopySemantics::kAlwaysCopy,
                  SingleDeviceShardSemantics::kAddressableShards),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));

  absl::flat_hash_map<int, std::vector<RemapPlan::InputDeviceRange>>
      input_devices_for_output_map;
  input_devices_for_output_map[0].push_back(
      {/*in_array=*/0, sharding_->devices()});
  RemapPlan remap_in_plan({bytes_spec}, {f32_spec},
                          input_devices_for_output_map);
  EXPECT_THAT(Array::RemapArrays(mock_client_.get(), old_rpc_helper,
                                 remap_in_plan, absl::MakeSpan(single_arr),
                                 ArrayCopySemantics::kReuseInput),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));

  RemapPlan remap_out_plan({f32_spec}, {bytes_spec},
                           input_devices_for_output_map);
  EXPECT_THAT(Array::RemapArrays(mock_client_.get(), old_rpc_helper,
                                 remap_out_plan, absl::MakeSpan(single_arr),
                                 ArrayCopySemantics::kReuseInput),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));

  std::vector<ArraySpec> bitcast_specs = {bytes_spec};
  EXPECT_THAT(Array::BitcastArrays(mock_client_.get(), old_rpc_helper,
                                   absl::MakeSpan(single_arr), bitcast_specs,
                                   ArrayCopySemantics::kDonateInput),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
}

}  // namespace
}  // namespace proxy
}  // namespace ifrt
}  // namespace xla
