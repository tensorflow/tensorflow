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

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/future.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/cpu/cpu_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

TEST(PjRtCopyToMemorySpaceTest, CopyWithoutDonation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dst_buffer,
      src_buffer->CopyToMemorySpace(client->memory_spaces()[0]));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> received_literal,
                       dst_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(literal, *received_literal));
}

TEST(PjRtCopyToMemorySpaceTest, CopyWithDonatedRawBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  Literal src_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  Literal initial_literal = LiteralUtil::CreateR1<int32_t>({0, 0, 0, 0});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(src_literal, client->memory_spaces()[0]));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> donated_buffer,
                       client->BufferFromHostLiteral(
                           initial_literal, client->memory_spaces()[0]));
  ASSERT_OK(donated_buffer->GetReadyFuture().Await());

  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef raw_alias,
      PjRtRawBuffer::CreateRawAliasOfBuffer(donated_buffer.get()));

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dst_buffer,
      common_src->CopyToMemorySpace(client->memory_spaces()[0], raw_alias));

  // Check that the destination buffer contains the copied data.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dst_received_literal,
                       dst_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, *dst_received_literal));

  // Check that dst_buffer reuses the exact raw buffer from donated_buffer.
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef dst_raw_alias,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(dst_buffer.get()));
  EXPECT_EQ(dst_raw_alias.get(), raw_alias.get());
}

TEST(PjRtCopyToMemorySpaceTest, CopyWithSelfDonatedRawBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  Literal src_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(src_literal, client->memory_spaces()[0]));

  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef raw_alias,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(src_buffer.get()));

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dst_buffer,
      common_src->CopyToMemorySpace(client->memory_spaces()[0], raw_alias));

  // Check that the destination buffer contains the correct data.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dst_received_literal,
                       dst_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, *dst_received_literal));

  // Check that dst_buffer reuses the same raw buffer as src_buffer.
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef dst_raw_alias,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(dst_buffer.get()));
  EXPECT_EQ(dst_raw_alias.get(), raw_alias.get());
}

TEST(PjRtCopyToMemorySpaceTest, CopyWithSelfDonatedPjRtBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  Literal src_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(src_literal, client->memory_spaces()[0]));

  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef raw_alias,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(src_buffer.get()));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dst_buffer,
                       src_buffer->CopyToMemorySpace(src_buffer.get()));

  // Check that src_buffer was donated / deleted.
  EXPECT_TRUE(src_buffer->IsDeleted());

  // Check that the destination buffer contains the correct data.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dst_received_literal,
                       dst_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, *dst_received_literal));

  // Check that dst_buffer reuses the exact raw buffer from src_buffer.
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef dst_raw_alias,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(dst_buffer.get()));
  EXPECT_EQ(dst_raw_alias.get(), raw_alias.get());
}

TEST(PjRtCopyToMemorySpaceTest, CopyFromCpuWithDonatedPjRtBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  Literal src_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  Literal initial_literal = LiteralUtil::CreateR1<int32_t>({0, 0, 0, 0});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(src_literal, client->memory_spaces()[0]));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> donated_buffer,
                       client->BufferFromHostLiteral(
                           initial_literal, client->memory_spaces()[0]));
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef raw_alias,
      PjRtRawBuffer::CreateRawAliasOfBuffer(donated_buffer.get()));

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dst_buffer,
      common_src->CopyFromCpuToMemorySpace(donated_buffer->on_device_shape(),
                                           donated_buffer->memory_space(),
                                           donated_buffer.get()));

  EXPECT_TRUE(donated_buffer->IsDeleted());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dst_received_literal,
                       dst_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, *dst_received_literal));

  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef dst_raw_alias,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(dst_buffer.get()));
  EXPECT_EQ(dst_raw_alias.get(), raw_alias.get());
}

TEST(PjRtCopyToMemorySpaceTest,
     CopyFromCpuDeletedSourcePreservesDonatedBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtMemorySpace* const memory_space = client->memory_spaces()[0];
  const Literal initial_literal = LiteralUtil::CreateR1<int32_t>({5, 6, 7, 8});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->CreateUninitializedBuffer(initial_literal.shape(), memory_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> donated_buffer,
      client->BufferFromHostLiteral(initial_literal, memory_space));
  src_buffer->Delete();

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  EXPECT_THAT(
      common_src->CopyFromCpuToMemorySpace(donated_buffer->on_device_shape(),
                                           memory_space, donated_buffer.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("deleted or donated")));

  EXPECT_FALSE(donated_buffer->IsDeleted());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> received_literal,
                       donated_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(initial_literal, *received_literal));
}

TEST(PjRtCopyToMemorySpaceTest,
     CopyFromCpuSizeMismatchPreservesDonatedBufferAndReleasesSource) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtMemorySpace* const memory_space = client->memory_spaces()[0];
  const Literal src_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  const Literal initial_literal = LiteralUtil::CreateR1<int32_t>({9, 8});
  const Literal overwrite_literal =
      LiteralUtil::CreateR1<int32_t>({5, 6, 7, 8});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(src_literal, memory_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> donated_buffer,
      client->BufferFromHostLiteral(initial_literal, memory_space));

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  EXPECT_THAT(
      common_src->CopyFromCpuToMemorySpace(src_buffer->on_device_shape(),
                                           memory_space, donated_buffer.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Invalid buffer passed to CommonCopyToMemorySpace")));

  EXPECT_FALSE(donated_buffer->IsDeleted());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> received_literal,
                       donated_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(initial_literal, *received_literal));

  // The unconsumed source usage event must be marked ready so subsequent
  // donations of `src_buffer` neither hang nor inherit the error.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> overwrite_buffer,
      client->BufferFromHostLiteral(overwrite_literal, memory_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> reused_buffer,
                       overwrite_buffer->CopyToMemorySpace(src_buffer.get()));
  EXPECT_OK(reused_buffer->GetReadyFuture().Await());
}

TEST(PjRtCopyToMemorySpaceTest,
     CopyFromCpuSelfDonationFailsAndPreservesBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtMemorySpace* const memory_space = client->memory_spaces()[0];

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buffer,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {4}), memory_space));

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  EXPECT_THAT(
      common_src->CopyFromCpuToMemorySpace(src_buffer->on_device_shape(),
                                           memory_space, src_buffer.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("same buffer as source")));

  EXPECT_FALSE(src_buffer->IsDeleted());
}

TEST(PjRtCopyToMemorySpaceTest,
     CopyFromCpuImmutableDonatedBufferFailsAndPreservesBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtMemorySpace* const memory_space = client->memory_spaces()[0];
  const Literal src_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  alignas(64) int32_t backing[4] = {5, 6, 7, 8};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(src_literal, memory_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> immutable_buffer,
                       client->CreateViewOfDeviceBuffer(
                           backing, src_literal.shape(), memory_space,
                           /*on_delete_callback=*/nullptr,
                           /*stream=*/std::nullopt,
                           /*is_mutable=*/false));

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  EXPECT_THAT(
      common_src->CopyFromCpuToMemorySpace(
          src_buffer->on_device_shape(), memory_space, immutable_buffer.get()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("immutable")));

  EXPECT_FALSE(immutable_buffer->IsDeleted());
  EXPECT_THAT(backing, ElementsAre(5, 6, 7, 8));
}

TEST(PjRtCopyToMemorySpaceTest,
     CopyFromCpuNullRawErrorDonatedBufferPropagatesErrorWithoutAllocating) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  auto* common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  ASSERT_NE(common_client, nullptr);
  PjRtMemorySpace* const memory_space = client->memory_spaces()[0];
  const Literal src_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(src_literal, memory_space));
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef err_event,
      common_client->CreateDeviceEvent(
          memory_space, Future<>(absl::DataLossError("predetermined dst"))));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> donated_buffer,
      common_client->DefineBuffer(src_literal.shape(), memory_space,
                                  /*raw_buffer=*/{}, {std::move(err_event)}));

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dst_buffer,
      common_src->CopyFromCpuToMemorySpace(src_literal.shape(), memory_space,
                                           donated_buffer.get()));

  EXPECT_TRUE(donated_buffer->IsDeleted());
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef dst_raw_alias,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(dst_buffer.get()));
  EXPECT_EQ(dst_raw_alias, nullptr);
  EXPECT_THAT(
      dst_buffer->GetReadyFuture().Await(),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("predetermined dst")));
}

TEST(PjRtCopyToMemorySpaceTest,
     CopyFromCpuNullRawDonatedBufferWithoutErrorFailsWithInternal) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  auto* common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  ASSERT_NE(common_client, nullptr);
  PjRtMemorySpace* const memory_space = client->memory_spaces()[0];
  const Shape shape = ShapeUtil::MakeShape(S32, {4});

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buffer,
                       client->CreateUninitializedBuffer(shape, memory_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> donated_buffer,
      common_client->DefineBuffer(shape, memory_space, /*raw_buffer=*/{}, {}));

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dst_buffer,
                       common_src->CopyFromCpuToMemorySpace(
                           shape, memory_space, donated_buffer.get()));

  EXPECT_TRUE(donated_buffer->IsDeleted());
  EXPECT_THAT(dst_buffer->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("raw_buffer is nullptr")));
}

TEST(PjRtCopyToMemorySpaceTest,
     CopyFromCpuMismatchedMemorySpaceFailsAndPreservesDonatedBuffer) {
  CpuClientOptions options;
  options.cpu_device_count = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(options));
  auto* common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  ASSERT_NE(common_client, nullptr);
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem1,
      client->addressable_devices()[1]->default_memory_space());
  const Shape shape = ShapeUtil::MakeShape(S32, {4});

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buffer,
                       client->CreateUninitializedBuffer(shape, mem0));
  // Use a null-backed buffer so a missing up-front check cannot be masked by
  // DefineBuffer's raw_buffer memory-space check.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> donated_buffer,
      common_client->DefineBuffer(shape, mem1, /*raw_buffer=*/{}, {}));

  auto* common_src = dynamic_cast<CommonPjRtBufferImpl*>(src_buffer.get());
  ASSERT_NE(common_src, nullptr);
  EXPECT_THAT(
      common_src->CopyFromCpuToMemorySpace(shape, mem0, donated_buffer.get()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("memory space")));
  EXPECT_FALSE(donated_buffer->IsDeleted());
}

}  // namespace
}  // namespace xla
