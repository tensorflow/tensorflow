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

#include "xla/pjrt/extensions/cross_host_transfers/pjrt_c_api_cross_host_transfers_extension.h"

#include <cstddef>
#include <memory>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "xla/future.h"
#include "xla/literal_util.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_wrapper_impl.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"

namespace pjrt {
namespace {

// What `PJRT_Transfers_PJRT_Buffer_CopyToRemoteDevice`'s `on_done` reported.
struct OnDoneResult {
  absl::Notification called;
  // Whether it reported an error, which the extension destroys afterwards.
  bool failed = false;
  bool sends_were_enqueued = true;
};

void RecordOnDone(PJRT_Error* error, bool sends_were_enqueued, void* user_arg) {
  auto* result = static_cast<OnDoneResult*>(user_arg);
  result->failed = error != nullptr;
  result->sends_were_enqueued = sends_were_enqueued;
  result->called.Notify();
}

// A descriptor that fails (e.g. because the receiver never sent it) cancels
// the transfer, as `PjRtBuffer::CopyToRemoteDevice` specifies, rather than
// crashing: `on_done` reports an error, and the event is destroyed.
TEST(CrossHostTransfersExtensionTest, CopyToRemoteDeviceWithFailedDescriptor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      xla::PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> buffer,
      client->BufferFromHostLiteral(
          xla::LiteralUtil::CreateR1<float>({1.0f, 2.0f}), memory_space));
  PJRT_Buffer c_buffer{std::move(buffer), /*client=*/nullptr};
  // The extension destroys the event, and frees the descriptor data with the
  // default destructor.
  auto [descriptor_promise, descriptor_future] = xla::MakePromise<>();
  auto* event = new PJRT_Event{std::move(descriptor_future),
                               std::move(descriptor_promise)};
  OnDoneResult result;
  PJRT_Transfers_PJRT_Buffer_CopyToRemoteDevice_Args args;
  args.struct_size =
      PJRT_Transfers_PJRT_Buffer_CopyToRemoteDevice_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = &c_buffer;
  args.event = event;
  args.serialized_descriptor = new char*(nullptr);
  args.serialized_descriptor_size = new size_t(0);
  args.on_done.user_arg = &result;
  args.on_done.on_done = &RecordOnDone;
  args.descriptor_destructor = nullptr;
  PJRT_CrossHostTransfers_Extension extension =
      CreateCrossHostTransfersExtension(/*next=*/nullptr);

  extension.PJRT_Transfers_PJRT_Buffer_CopyToRemoteDevice(&args);
  // Moved out of the event first: setting it destroys the event.
  xla::Promise<> promise = std::move(event->promise);
  promise.Set(absl::UnavailableError("The descriptor never arrived"));

  ASSERT_TRUE(result.called.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_TRUE(result.failed);
  EXPECT_FALSE(result.sends_were_enqueued);
}

}  // namespace
}  // namespace pjrt
