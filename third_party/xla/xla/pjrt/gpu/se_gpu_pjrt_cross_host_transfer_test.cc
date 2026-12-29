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

#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/distributed/client.h"
#include "xla/pjrt/distributed/distributed.h"
#include "xla/pjrt/distributed/service.h"
#include "xla/pjrt/gpu/se_gpu_pjrt_client.h"
#include "xla/pjrt/gpu/se_gpu_pjrt_client_test_helper.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/plugin/xla_gpu/xla_gpu_client_options.h"
#include "xla/pjrt/se/local_device_state.h"
#include "xla/pjrt/se/pjrt_stream_executor_client.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

struct CrossHostRecv {
  std::vector<std::unique_ptr<PjRtBuffer>> buffers;
  PjRtCrossHostRecvState state;
};

absl::StatusOr<CrossHostRecv> MakeCrossHostRecv(PjRtClient& client,
                                                absl::Span<const Shape> shapes,
                                                PjRtDevice* device) {
  absl::Notification done;
  absl::StatusOr<PjRtCrossHostRecvState> recv_state;
  ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<PjRtBuffer>> buffers,
                   client.MakeCrossHostReceiveBuffers(
                       shapes, device,
                       [&](absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
                         recv_state = std::move(descriptors);
                         done.Notify();
                       }));
  done.WaitForNotification();
  ABSL_RETURN_IF_ERROR(recv_state.status());
  if (buffers.size() != shapes.size() ||
      recv_state->descriptors.size() != shapes.size() ||
      recv_state->cancel_notifier == nullptr) {
    return absl::InternalError(
        "Unexpected buffer count, descriptor count, or null cancel_notifier");
  }
  for (const PjRtCrossHostRecvDescriptors& desc : recv_state->descriptors) {
    if (desc.serialized_descriptors.size() != 1) {
      return absl::InternalError(
          "Expected exactly one serialized descriptor per buffer");
    }
  }
  return CrossHostRecv{
      .buffers = std::move(buffers),
      .state = *std::move(recv_state),
  };
}

Future<> CancelBufferAsync(const PjRtCrossHostRecvState& recv_state, int index,
                           absl::Status reason) {
  auto [promise, future] = MakePromise();
  auto shared_promise = std::make_shared<Promise<>>(std::move(promise));
  recv_state.cancel_notifier(
      recv_state.descriptors[index].serialized_descriptors[0],
      std::move(reason),
      [shared_promise](absl::Status s) { shared_promise->Set(std::move(s)); });
  return std::move(future);
}

TEST(StreamExecutorGpuClientTest, CrossHostTransferSendRecv) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  auto* const src_device = client->addressable_devices()[0];
  auto* const dst_device = client->addressable_devices()[1];

  Literal input_literal0 =
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f});
  Literal input_literal1 =
      LiteralUtil::CreateR1<float>({5.0f, 6.0f, 7.0f, 8.0f});
  ASSERT_OK_AND_ASSIGN(auto* const src_memory_space,
                       src_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(auto src_buffer0, client->BufferFromHostLiteral(
                                             input_literal0, src_memory_space));
  ASSERT_OK_AND_ASSIGN(auto src_buffer1, client->BufferFromHostLiteral(
                                             input_literal1, src_memory_space));

  std::vector<Promise<std::string>> desc_promises;
  std::vector<Future<std::string>> desc_futures;
  for (int i = 0; i < 2; ++i) {
    std::tie(desc_promises.emplace_back(), desc_futures.emplace_back()) =
        MakePromise<std::string>();
  }

  ASSERT_OK_AND_ASSIGN(
      auto buffers,
      client->MakeCrossHostReceiveBuffers(
          {input_literal0.shape(), input_literal1.shape()}, dst_device,
          [&](absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
            CHECK_OK(descriptors);
            CHECK_EQ(descriptors->descriptors.size(), desc_promises.size());

            for (int i = 0; i < descriptors->descriptors.size(); ++i) {
              const auto& desc = descriptors->descriptors[i];
              CHECK_EQ(desc.serialized_descriptors.size(), 1);
              desc_promises[i].Set(desc.serialized_descriptors[0]);
            }
          }));
  ASSERT_EQ(buffers.size(), 2);

  src_buffer0->CopyToRemoteDevice(desc_futures[0],
                                  [&](absl::Status s, bool dispatched) {
                                    ASSERT_TRUE(dispatched);
                                    ASSERT_OK(s);
                                  });
  src_buffer1->CopyToRemoteDevice(desc_futures[1],
                                  [&](absl::Status s, bool dispatched) {
                                    ASSERT_TRUE(dispatched);
                                    ASSERT_OK(s);
                                  });

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> recv_literal0,
                       buffers[0]->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(input_literal0, *recv_literal0));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> recv_literal1,
                       buffers[1]->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(input_literal1, *recv_literal1));
}

TEST(StreamExecutorGpuClientTest, CrossHostTransferCancellation) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  auto* const dst_device = client->addressable_devices()[1];

  Shape shape = ShapeUtil::MakeShape(F32, {4});
  absl::Notification done;
  PjRtCrossHostRecvState recv_state;
  ASSERT_OK_AND_ASSIGN(
      auto buffers,
      client->MakeCrossHostReceiveBuffers(
          {shape}, dst_device,
          [&](absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
            CHECK_OK(descriptors.status());
            recv_state = *std::move(descriptors);
            done.Notify();
          }));
  done.WaitForNotification();

  ASSERT_EQ(recv_state.descriptors.size(), 1);
  ASSERT_NE(recv_state.cancel_notifier, nullptr);

  absl::Notification cancel_done;
  absl::Status cancel_result;
  recv_state.cancel_notifier(
      recv_state.descriptors[0].serialized_descriptors[0],
      absl::CancelledError("test cancellation"), [&](absl::Status s) {
        cancel_result = s;
        cancel_done.Notify();
      });
  cancel_done.WaitForNotification();
  EXPECT_OK(cancel_result);

  ASSERT_EQ(buffers.size(), 1);
  auto literal_or = buffers[0]->ToLiteral().Await();
  EXPECT_THAT(literal_or.status(), StatusIs(absl::StatusCode::kCancelled));
}

TEST(StreamExecutorGpuClientTest, CrossHostTransferPartialCancellation) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  auto* const src_device = client->addressable_devices()[0];
  auto* const dst_device = client->addressable_devices()[1];

  Shape shape = ShapeUtil::MakeShape(F32, {4});
  absl::Notification done;
  PjRtCrossHostRecvState recv_state;
  ASSERT_OK_AND_ASSIGN(
      auto buffers,
      client->MakeCrossHostReceiveBuffers(
          {shape, shape}, dst_device,
          [&](absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
            CHECK_OK(descriptors.status());
            recv_state = *std::move(descriptors);
            done.Notify();
          }));
  done.WaitForNotification();

  ASSERT_EQ(recv_state.descriptors.size(), 2);
  ASSERT_NE(recv_state.cancel_notifier, nullptr);

  Literal input_literal =
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f});
  ASSERT_OK_AND_ASSIGN(auto* const src_memory_space,
                       src_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(auto src_buffer, client->BufferFromHostLiteral(
                                            input_literal, src_memory_space));
  src_buffer->CopyToRemoteDevice(
      recv_state.descriptors[0].serialized_descriptors[0],
      [&](absl::Status s, bool dispatched) {
        CHECK(dispatched);
        CHECK_OK(s);
      });

  absl::Notification cancel_done;
  absl::Status cancel_result;
  recv_state.cancel_notifier(
      recv_state.descriptors[1].serialized_descriptors[0],
      absl::CancelledError("test cancellation"), [&](absl::Status s) {
        cancel_result = s;
        cancel_done.Notify();
      });
  cancel_done.WaitForNotification();
  EXPECT_OK(cancel_result);

  ASSERT_EQ(buffers.size(), 2);

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> recv_literal0,
                       buffers[0]->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(input_literal, *recv_literal0));

  EXPECT_THAT(buffers[1]->ToLiteral().Await().status(),
              StatusIs(absl::StatusCode::kCancelled));
}

TEST(StreamExecutorGpuClientTest, CrossHostTransferPoisonedDescriptor) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  auto* const src_device = client->addressable_devices()[0];

  ASSERT_OK_AND_ASSIGN(auto* src_memory_space,
                       src_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buffer,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(F32, {4}), src_memory_space));

  auto [promise, future] = MakePromise<std::string>();

  absl::Notification send_done;
  absl::Status send_status;
  bool send_dispatched = true;
  src_buffer->CopyToRemoteDevice(future, [&](absl::Status s, bool dispatched) {
    send_status = s;
    send_dispatched = dispatched;
    send_done.Notify();
  });

  promise.Set(absl::InternalError("poisoned descriptor"));

  send_done.WaitForNotification();

  EXPECT_THAT(send_status,
              StatusIs(absl::StatusCode::kInternal, "poisoned descriptor"));
  EXPECT_FALSE(send_dispatched);
}

TEST(StreamExecutorGpuClientTest, CrossHostTransferSourceBufferError) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  auto* const src_device = client->addressable_devices()[0];
  auto* const dst_device = client->addressable_devices()[1];

  Shape shape = ShapeUtil::MakeShape(F32, {4});
  absl::Notification done;
  PjRtCrossHostRecvState recv_state;
  ASSERT_OK_AND_ASSIGN(
      auto buffers,
      client->MakeCrossHostReceiveBuffers(
          {shape}, dst_device,
          [&](absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
            CHECK_OK(descriptors.status());
            recv_state = *std::move(descriptors);
            done.Notify();
          }));
  done.WaitForNotification();

  ASSERT_EQ(recv_state.descriptors.size(), 1);
  ASSERT_NE(recv_state.cancel_notifier, nullptr);

  ASSERT_OK_AND_ASSIGN(auto* src_memory_space,
                       src_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      auto src_buffer,
      client->CreateErrorBuffer(absl::InternalError("source buffer error"),
                                shape, src_memory_space));

  absl::Notification send_done;
  absl::Status send_status;
  bool send_dispatched = true;
  src_buffer->CopyToRemoteDevice(
      recv_state.descriptors[0].serialized_descriptors[0],
      [&](absl::Status s, bool dispatched) {
        send_status = s;
        send_dispatched = dispatched;
        send_done.Notify();
      });
  send_done.WaitForNotification();

  EXPECT_THAT(send_status,
              StatusIs(absl::StatusCode::kInternal, "source buffer error"));
  EXPECT_FALSE(send_dispatched);

  absl::Notification cancel_done;
  absl::Status cancel_result;
  recv_state.cancel_notifier(
      recv_state.descriptors[0].serialized_descriptors[0], send_status,
      [&](absl::Status s) {
        cancel_result = s;
        cancel_done.Notify();
      });
  cancel_done.WaitForNotification();
  EXPECT_OK(cancel_result);

  EXPECT_THAT(buffers[0]->ToLiteral().Await().status(),
              StatusIs(absl::StatusCode::kInternal, "source buffer error"));
}

TEST(StreamExecutorGpuClientTest, CrossHostTransferSendRecvZeroSizedBuffer) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  auto* const src_device = client->addressable_devices()[0];
  auto* const dst_device = client->addressable_devices()[1];

  ASSERT_OK_AND_ASSIGN(auto input_literal,
                       Literal::Make(ShapeUtil::MakeShape(F32, {0})));
  ASSERT_OK_AND_ASSIGN(auto* const src_memory_space,
                       src_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(auto src_buffer, client->BufferFromHostLiteral(
                                            input_literal, src_memory_space));

  auto [desc_promise, desc_future] = MakePromise<std::string>();

  ASSERT_OK_AND_ASSIGN(
      auto buffers,
      client->MakeCrossHostReceiveBuffers(
          {input_literal.shape()}, dst_device,
          [&](absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
            CHECK_OK(descriptors);
            CHECK_EQ(descriptors->descriptors.size(), 1);

            const auto& desc = descriptors->descriptors[0];
            CHECK_EQ(desc.serialized_descriptors.size(), 1);
            desc_promise.Set(desc.serialized_descriptors[0]);
          }));
  ASSERT_EQ(buffers.size(), 1);

  src_buffer->CopyToRemoteDevice(desc_future,
                                 [&](absl::Status s, bool dispatched) {
                                   ASSERT_TRUE(dispatched);
                                   ASSERT_OK(s);
                                 });

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> recv_literal,
                       buffers[0]->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(input_literal, *recv_literal));
}

TEST(StreamExecutorGpuClientTest,
     CrossHostTransferChainedRemoteRecvToLocalD2D) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  auto* const src_device = client->addressable_devices()[0];
  auto* const dst_device = client->addressable_devices()[1];

  Literal input_literal =
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f});
  ASSERT_OK_AND_ASSIGN(auto* const src_memory_space,
                       src_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(auto src_buffer, client->BufferFromHostLiteral(
                                            input_literal, src_memory_space));

  auto [desc_promise, desc_future] = MakePromise<std::string>();

  // 1. Prepare cross-host receive on dst_device.
  ASSERT_OK_AND_ASSIGN(
      auto recv_buffers,
      client->MakeCrossHostReceiveBuffers(
          {input_literal.shape()}, dst_device,
          [&](absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
            CHECK_OK(descriptors);
            CHECK_EQ(descriptors->descriptors.size(), 1);
            desc_promise.Set(
                descriptors->descriptors[0].serialized_descriptors[0]);
          }));
  ASSERT_EQ(recv_buffers.size(), 1);

  // 2. Dispatch cross-host send from src_device to dst_device.
  src_buffer->CopyToRemoteDevice(desc_future,
                                 [&](absl::Status s, bool dispatched) {
                                   ASSERT_TRUE(dispatched);
                                   ASSERT_OK(s);
                                 });

  // 3. Immediately chain a local D2D transfer from dst_device back to
  // src_device.
  ASSERT_OK_AND_ASSIGN(auto chained_buffer,
                       recv_buffers[0]->CopyToMemorySpace(src_memory_space));

  // 4. Verify that chained buffer contains the correct transferred data.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> chained_literal,
                       chained_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(input_literal, *chained_literal));
}

TEST(StreamExecutorGpuClientTest,
     CrossHostTransferChainedLocalD2DToRemoteSend) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  auto* const src_device = client->addressable_devices()[0];
  auto* const dst_device = client->addressable_devices()[1];

  Literal input_literal =
      LiteralUtil::CreateR1<float>({10.0f, 20.0f, 30.0f, 40.0f});
  ASSERT_OK_AND_ASSIGN(auto* const src_memory_space,
                       src_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(auto* const dst_memory_space,
                       dst_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      auto initial_buffer,
      client->BufferFromHostLiteral(input_literal, src_memory_space));

  // 1. Local D2D copy from initial_buffer (src_memory_space) to a local staged
  // buffer on dst_memory_space.
  ASSERT_OK_AND_ASSIGN(auto staged_buffer,
                       initial_buffer->CopyToMemorySpace(dst_memory_space));

  auto [desc_promise, desc_future] = MakePromise<std::string>();

  // 2. Prepare cross-host receive buffer on src_device.
  ASSERT_OK_AND_ASSIGN(
      auto buffers,
      client->MakeCrossHostReceiveBuffers(
          {input_literal.shape()}, src_device,
          [&](absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
            CHECK_OK(descriptors);
            CHECK_EQ(descriptors->descriptors.size(), 1);
            desc_promise.Set(
                descriptors->descriptors[0].serialized_descriptors[0]);
          }));
  ASSERT_EQ(buffers.size(), 1);

  // 3. Send staged_buffer (which depends on local D2D) to remote src_device.
  staged_buffer->CopyToRemoteDevice(desc_future,
                                    [&](absl::Status s, bool dispatched) {
                                      ASSERT_TRUE(dispatched);
                                      ASSERT_OK(s);
                                    });

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> recv_literal,
                       buffers[0]->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(input_literal, *recv_literal));
}

TEST(StreamExecutorGpuClientTest, CrossHostTransferRelayEcho) {
  constexpr int kNumPairs = 16;
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  auto* const d0 = client->addressable_devices()[0];
  auto* const d1 = client->addressable_devices()[1];

  ASSERT_OK_AND_ASSIGN(auto* const d0_memory_space, d0->default_memory_space());

  Literal input_literal =
      LiteralUtil::CreateR1<float>({42.0f, 43.0f, 44.0f, 45.0f});
  ASSERT_OK_AND_ASSIGN(auto d0_src_buffer, client->BufferFromHostLiteral(
                                               input_literal, d0_memory_space));

  std::vector<Promise<std::string>> d0_recv_desc_promises;
  d0_recv_desc_promises.reserve(kNumPairs);
  std::vector<Future<std::string>> d0_recv_desc_futures;
  d0_recv_desc_futures.reserve(kNumPairs);

  std::vector<Promise<std::string>> d1_recv_desc_promises;
  d1_recv_desc_promises.reserve(kNumPairs);
  std::vector<Future<std::string>> d1_recv_desc_futures;
  d1_recv_desc_futures.reserve(kNumPairs);

  for (int i = 0; i < kNumPairs; ++i) {
    auto [d0_p, d0_f] = MakePromise<std::string>();
    d0_recv_desc_promises.push_back(std::move(d0_p));
    d0_recv_desc_futures.push_back(std::move(d0_f));

    auto [d1_p, d1_f] = MakePromise<std::string>();
    d1_recv_desc_promises.push_back(std::move(d1_p));
    d1_recv_desc_futures.push_back(std::move(d1_f));
  }

  std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> d0_recv_buffers(
      kNumPairs);
  std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> d1_recv_buffers(
      kNumPairs);

  // 1. Prepare and chain the entire ping-pong relay (16 pairs of send/recv):
  //    send on d0 -> recv on d1 -> send on d1 -> recv on d0 -> ...
  for (int i = 0; i < kNumPairs; ++i) {
    // Device 1 receives from Device 0.
    ASSERT_OK_AND_ASSIGN(
        d1_recv_buffers[i],
        client->MakeCrossHostReceiveBuffers(
            {input_literal.shape()}, d1,
            [p = std::make_shared<Promise<std::string>>(
                 std::move(d1_recv_desc_promises[i]))](
                absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
              CHECK_OK(descriptors);
              CHECK_EQ(descriptors->descriptors.size(), 1);
              p->Set(descriptors->descriptors[0].serialized_descriptors[0]);
            }));
    ASSERT_EQ(d1_recv_buffers[i].size(), 1);

    // Device 1 echoes the received buffer back to Device 0.
    d1_recv_buffers[i][0]->CopyToRemoteDevice(
        d0_recv_desc_futures[i], [](absl::Status s, bool dispatched) {
          ASSERT_TRUE(dispatched);
          ASSERT_OK(s);
        });

    // Device 0 receives the echoed buffer from Device 1.
    ASSERT_OK_AND_ASSIGN(
        d0_recv_buffers[i],
        client->MakeCrossHostReceiveBuffers(
            {input_literal.shape()}, d0,
            [p = std::make_shared<Promise<std::string>>(
                 std::move(d0_recv_desc_promises[i]))](
                absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
              CHECK_OK(descriptors);
              CHECK_EQ(descriptors->descriptors.size(), 1);
              p->Set(descriptors->descriptors[0].serialized_descriptors[0]);
            }));
    ASSERT_EQ(d0_recv_buffers[i].size(), 1);

    // If there is a next pair in the chain, Device 0 forwards the echoed buffer
    // back to Device 1.
    if (i + 1 < kNumPairs) {
      d0_recv_buffers[i][0]->CopyToRemoteDevice(
          d1_recv_desc_futures[i + 1], [](absl::Status s, bool dispatched) {
            ASSERT_TRUE(dispatched);
            ASSERT_OK(s);
          });
    }
  }

  // 2. Dispatch the very first send in the chain (d0_src_buffer -> d1_recv[0])
  // after all pairs in the chain have already been prepared and chained.
  d0_src_buffer->CopyToRemoteDevice(d1_recv_desc_futures[0],
                                    [](absl::Status s, bool dispatched) {
                                      ASSERT_TRUE(dispatched);
                                      ASSERT_OK(s);
                                    });

  // 3. Await completion of the full 16-pair round-trip chain on Device 0.
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result_literal,
                       d0_recv_buffers[kNumPairs - 1][0]->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(input_literal, *result_literal));
}

TEST(StreamExecutorGpuClientTest,
     CrossHostReceiveWaitsForComputeStreamAllocationSyncPoint) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> pjrt_client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_GE(pjrt_client->devices().size(), 2);

  PjRtDevice* const src_device = pjrt_client->addressable_devices()[0];
  PjRtDevice* const dst_device = pjrt_client->addressable_devices()[1];

  auto* common_client = absl::down_cast<CommonPjRtClient*>(pjrt_client.get());
  auto* raw_client =
      common_client->raw_client()->down_cast<PjRtStreamExecutorRawClient>();
  ASSERT_OK_AND_ASSIGN(
      LocalDeviceState* const dst_local_device_state,
      raw_client->GetLocalDeviceState(dst_device->local_device_id()));
  ASSERT_EQ(dst_local_device_state->allocation_model(),
            LocalDeviceState::kComputeSynchronized);

  Literal input_literal =
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f});
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace* const src_memory_space,
                       src_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      pjrt_client->BufferFromHostLiteral(input_literal, src_memory_space));

  // Block dst_device's compute stream to simulate an in-flight kernel whose
  // freed buffer is reused by MakeCrossHostReceiveBuffers.
  absl::Notification compute_callback_started;
  absl::Notification unblock_compute_stream;
  std::atomic<bool> compute_stream_finished = false;
  ASSERT_OK(dst_local_device_state->compute_stream()->DoHostCallback([&]() {
    compute_callback_started.Notify();
    unblock_compute_stream.WaitForNotification();
    compute_stream_finished.store(true);
  }));
  compute_callback_started.WaitForNotification();

  const size_t sync_point =
      dst_local_device_state->GetNextComputeStreamSyncPoint();
  auto [desc_promise, desc_future] = MakePromise<std::string>();
  auto desc_promise_ptr =
      std::make_shared<Promise<std::string>>(std::move(desc_promise));
  absl::Notification notifier_called;
  std::atomic<bool> compute_finished_before_notifier = false;

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<PjRtBuffer>> recv_buffers,
      pjrt_client->MakeCrossHostReceiveBuffers(
          {input_literal.shape()}, dst_device,
          [&, desc_promise_ptr](
              absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
            CHECK_OK(descriptors);
            CHECK_EQ(descriptors->descriptors.size(), 1);
            compute_finished_before_notifier.store(
                compute_stream_finished.load());
            desc_promise_ptr->Set(
                descriptors->descriptors[0].serialized_descriptors[0]);
            notifier_called.Notify();
          }));
  ASSERT_EQ(recv_buffers.size(), 1);

  // The allocation sync point event is recorded synchronously when
  // MakeCrossHostReceiveBuffers is scheduled, and the notifier must not fire
  // while prior work on dst_device's compute stream is still in flight.
  EXPECT_EQ(dst_local_device_state->GetNextComputeStreamSyncPoint(),
            sync_point + 1);
  EXPECT_FALSE(
      notifier_called.WaitForNotificationWithTimeout(absl::Milliseconds(50)));

  src_buffer->CopyToRemoteDevice(desc_future,
                                 [](absl::Status s, bool dispatched) {
                                   ASSERT_TRUE(dispatched);
                                   ASSERT_OK(s);
                                 });

  unblock_compute_stream.Notify();
  notifier_called.WaitForNotification();
  EXPECT_TRUE(compute_finished_before_notifier.load());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> recv_literal,
                       recv_buffers[0]->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(input_literal, *recv_literal));
}

TEST(StreamExecutorGpuClientTest, CrossHostTransferWithoutPreallocate) {
  GpuClientOptions options = GetTestGpuClientOptions(2);
  options.allocator_config.preallocate = false;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->devices().size(), 2);

  PjRtDevice* const src_device = client->addressable_devices()[0];
  PjRtDevice* const dst_device = client->addressable_devices()[1];

  Literal input_literal =
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f});
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace* const src_memory_space,
                       src_device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(input_literal, src_memory_space));

  auto [desc_promise, desc_future] = MakePromise<std::string>();
  auto desc_promise_ptr =
      std::make_shared<Promise<std::string>>(std::move(desc_promise));
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<PjRtBuffer>> recv_buffers,
      client->MakeCrossHostReceiveBuffers(
          {input_literal.shape()}, dst_device,
          [desc_promise_ptr](
              absl::StatusOr<PjRtCrossHostRecvState> descriptors) {
            CHECK_OK(descriptors);
            CHECK_EQ(descriptors->descriptors.size(), 1);
            desc_promise_ptr->Set(
                descriptors->descriptors[0].serialized_descriptors[0]);
          }));
  ASSERT_EQ(recv_buffers.size(), 1);

  src_buffer->CopyToRemoteDevice(desc_future,
                                 [](absl::Status s, bool dispatched) {
                                   ASSERT_TRUE(dispatched);
                                   ASSERT_OK(s);
                                 });

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> recv_literal,
                       recv_buffers[0]->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(input_literal, *recv_literal));
}

TEST(StreamExecutorGpuClientTest,
     CrossHostTransferCancelAfterAsyncGetErrorSucceeds) {
  const std::string address =
      absl::StrCat("127.0.0.1:", tsl::testing::PickUnusedPortOrDie());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<DistributedRuntimeService> service,
      GetDistributedRuntimeService(
          address, CoordinationServiceImpl::Options{.num_nodes = 1}));
  DistributedRuntimeClient::Options dist_options = {
      .node_id = 0,
      .init_timeout = absl::Seconds(30),
      .missed_heartbeat_callback = [](const absl::Status&) {},
  };
  std::shared_ptr<DistributedRuntimeClient> dist_client =
      GetDistributedRuntimeClient(address, dist_options);
  ASSERT_OK(dist_client->Connect());
  GpuClientOptions options = GetTestGpuClientOptions(1);
  options.kv_store = GetDistributedKeyValueStore(dist_client, "test/");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->addressable_devices().size(), 1);
  ASSERT_OK_AND_ASSIGN(
      CrossHostRecv recv,
      MakeCrossHostRecv(*client, {ShapeUtil::MakeShape(F32, {4})},
                        client->addressable_devices()[0]));
  ASSERT_OK(dist_client->Shutdown());
  ASSERT_THAT(recv.buffers[0]->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kCancelled));

  EXPECT_OK(CancelBufferAsync(recv.state, 0, absl::InternalError("send failed"))
                .Await());
  EXPECT_THAT(dist_client->KeyValueDirGet("test"), IsOkAndHolds(IsEmpty()));
}

TEST(StreamExecutorGpuClientTest,
     CrossHostTransferDuplicateCancellationReturnsInternalError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions(1)));
  ASSERT_GE(client->addressable_devices().size(), 1);
  ASSERT_OK_AND_ASSIGN(
      CrossHostRecv recv,
      MakeCrossHostRecv(*client, {ShapeUtil::MakeShape(F32, {4})},
                        client->addressable_devices()[0]));
  ASSERT_OK(
      CancelBufferAsync(recv.state, 0, absl::CancelledError("first cancel"))
          .Await());

  EXPECT_THAT(
      CancelBufferAsync(recv.state, 0, absl::CancelledError("second cancel"))
          .Await(),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("multiple cancellations")));
}

}  // namespace
}  // namespace xla
