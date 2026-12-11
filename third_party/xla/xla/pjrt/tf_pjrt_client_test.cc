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

#include "xla/pjrt/tf_pjrt_client.h"

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/compiled_memory_stats.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

TEST(TfClientTest, ExecuteAndHloSnapshot) {
  constexpr char kProgram[] = R"(
    HloModule add
    ENTRY add {
      x = f32[3,2] parameter(0)
      y = f32[3,2] parameter(1)
      ROOT add = f32[3,2] add(x, y)
    })";

  xla::CpuClientOptions cpu_options{.asynchronous = true};
  TF_ASSERT_OK_AND_ASSIGN(auto client, xla::GetXlaPjrtCpuClient(cpu_options));
  client = TfPjRtClient::CreateTfPjRtClient(std::move(client));
  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));

  std::string dir = tsl::testing::TmpDir();
  xla::CompileOptions options;
  auto* debug_opts = options.executable_build_options.mutable_debug_options();
  debug_opts->set_xla_dump_to(dir);
  debug_opts->set_xla_dump_hlo_snapshots(true);
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, options));

  auto* device = client->addressable_devices()[0];

  std::vector<float> data1{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::vector<float> data2{10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
  Shape shape = ShapeUtil::MakeShape(F32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer1,
      client->BufferFromHostBuffer(
          data1.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          *device->default_memory_space(), /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer2,
      client->BufferFromHostBuffer(
          data2.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          *device->default_memory_space(), /*device_layout=*/nullptr));

  auto result = pjrt_executable->Execute(
      /*argument_handles=*/{{buffer1.get(), buffer2.get()}},
      /*options=*/{});
  ASSERT_TRUE(result.ok());

  tsl::FileSystem* fs;
  ASSERT_TRUE(tsl::Env::Default()->GetFileSystemForFile(dir, &fs).ok());

  std::vector<std::string> paths;
  ASSERT_TRUE(fs->GetMatchingPaths(dir + "/*.snapshot.*.pb", &paths).ok());
  ASSERT_EQ(paths.size(), 1);

  HloSnapshot snapshot;
  ASSERT_TRUE(
      tsl::ReadBinaryProto(tsl::Env::Default(), paths[0], &snapshot).ok());

  ASSERT_EQ(*Literal::CreateFromProto(snapshot.arguments(0)),
            LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}}));
  ASSERT_EQ(
      *Literal::CreateFromProto(snapshot.arguments(1)),
      LiteralUtil::CreateR2<float>({{10.0, 20.0}, {30.0, 40.0}, {50.0, 60.0}}));
  ASSERT_EQ(
      *Literal::CreateFromProto(snapshot.result()),
      LiteralUtil::CreateR2<float>({{11.0, 22.0}, {33.0, 44.0}, {55.0, 66.0}}));

  auto* tf_pjrt_client = absl::down_cast<TfPjRtClient*>(client.get());
  tf_pjrt_client->DestroyWrappedBuffersAndClient();
}

TEST(TfClientTest, ForwardsGetExecutableAndGetCompiledMemoryStats) {
  constexpr char kProgram[] = R"hlo(
    HloModule add
    ENTRY add {
      x = f32[3,2] parameter(0)
      y = f32[3,2] parameter(1)
      ROOT add = f32[3,2] add(x, y)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions{}));
  std::unique_ptr<TfPjRtClient> client =
      TfPjRtClient::CreateTfPjRtClient(std::move(cpu_client));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> pjrt_executable,
                       client->CompileAndLoad(xla_computation, {}));

  auto* tf_executable =
      absl::down_cast<TfPjRtExecutable*>(pjrt_executable.get());
  ASSERT_NE(tf_executable, nullptr);
  EXPECT_NE(pjrt_executable->GetExecutable(), nullptr);
  EXPECT_EQ(pjrt_executable->GetExecutable(),
            tf_executable->wrapped()->GetExecutable());

  ASSERT_OK_AND_ASSIGN(CompiledMemoryStats stats,
                       pjrt_executable->GetCompiledMemoryStats());
  ASSERT_OK_AND_ASSIGN(CompiledMemoryStats wrapped_stats,
                       tf_executable->wrapped()->GetCompiledMemoryStats());
  EXPECT_EQ(stats.generated_code_size_in_bytes,
            wrapped_stats.generated_code_size_in_bytes);
  EXPECT_EQ(stats.argument_size_in_bytes, wrapped_stats.argument_size_in_bytes);
  EXPECT_EQ(stats.output_size_in_bytes, wrapped_stats.output_size_in_bytes);

  client->DestroyWrappedBuffersAndClient();
}

TEST(TfClientTest, UntrackAfterDestroyWrappedBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions{}));
  std::unique_ptr<TfPjRtClient> client =
      TfPjRtClient::CreateTfPjRtClient(std::move(cpu_client));

  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  std::vector<float> data{1.0f, 2.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          memory_space, /*device_layout=*/nullptr));

  auto* tf_buffer = absl::down_cast<TfPjRtBuffer*>(buffer.get());
  tf_buffer->DestroyWrappedBuffer();
  EXPECT_EQ(tf_buffer->wrapped(), nullptr);
  buffer.reset();

  // Must not dereference the destroyed TfPjRtBuffer from alive_buffers_.
  client->DestroyWrappedBuffersAndClient();
}

TEST(TfClientTest, DestroyBuffersAfterClientTeardown) {
  xla::CpuClientOptions cpu_options{.asynchronous = true,
                                    .cpu_device_count = 4};
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(cpu_options));
  std::unique_ptr<TfPjRtClient> client =
      TfPjRtClient::CreateTfPjRtClient(std::move(cpu_client));

  std::vector<float> data{1.0f, 2.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2});
  std::vector<std::unique_ptr<PjRtBuffer>> buffers;
  for (PjRtDevice* device : client->addressable_devices()) {
    ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                         device->default_memory_space());
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> buffer,
        client->BufferFromHostBuffer(
            data.data(), shape.element_type(), shape.dimensions(),
            /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
            memory_space, /*device_layout=*/nullptr));
    buffers.push_back(std::move(buffer));
  }

  client->DestroyWrappedBuffersAndClient();
  EXPECT_EQ(client->wrapped(), nullptr);
  for (const auto& buffer : buffers) {
    EXPECT_EQ(absl::down_cast<TfPjRtBuffer*>(buffer.get())->wrapped(), nullptr);
  }

  // Destroying surviving TfPjRtBuffers after client teardown must not touch
  // destroyed client or device state.
  buffers.clear();
}

TEST(TfClientTest, TeardownWaitsForInFlightDestructionWithoutDeadlock) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions{}));
  std::unique_ptr<TfPjRtClient> client =
      TfPjRtClient::CreateTfPjRtClient(std::move(cpu_client));

  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  alignas(64) std::array<float, 4> data = {1.0f, 2.0f, 3.0f, 4.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> same_shard_buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          memory_space, /*device_layout=*/nullptr));

  absl::Notification destroy_started;
  absl::Notification allow_destroy_finish;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> blocking_buffer,
                       client->CreateViewOfDeviceBuffer(
                           data.data(), shape, memory_space,
                           [&]() {
                             // Re-entrantly destroy another buffer on the same
                             // shard to verify wrapped buffer destruction runs
                             // outside the shard lock.
                             same_shard_buffer.reset();
                             destroy_started.Notify();
                             allow_destroy_finish.WaitForNotification();
                           },
                           /*stream=*/std::nullopt, /*is_mutable=*/true));

  std::unique_ptr<tsl::Thread> destroy_thread(tsl::Env::Default()->StartThread(
      {}, "destroy_buffer", [&]() { blocking_buffer.reset(); }));
  destroy_started.WaitForNotification();

  absl::Notification teardown_finished;
  std::unique_ptr<tsl::Thread> teardown_thread(
      tsl::Env::Default()->StartThread({}, "teardown_client", [&]() {
        client->DestroyWrappedBuffersAndClient();
        teardown_finished.Notify();
      }));

  EXPECT_FALSE(
      teardown_finished.WaitForNotificationWithTimeout(absl::Milliseconds(50)));
  allow_destroy_finish.Notify();
  teardown_finished.WaitForNotification();
  destroy_thread.reset();
  teardown_thread.reset();
  EXPECT_EQ(client->wrapped(), nullptr);
}

TEST(TfClientTest, LateTrackBufferAfterTeardownDestroysWrappedBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions{}));
  std::unique_ptr<TfPjRtClient> client =
      TfPjRtClient::CreateTfPjRtClient(std::move(cpu_client));
  client->DestroyWrappedBuffersAndClient();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> other_client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions{}));
  alignas(64) std::array<float, 4> data = {1.0f, 2.0f, 3.0f, 4.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  absl::Notification deleted;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> raw_buffer,
                       other_client->CreateViewOfDeviceBuffer(
                           data.data(), shape, other_client->memory_spaces()[0],
                           [&]() { deleted.Notify(); }, /*stream=*/std::nullopt,
                           /*is_mutable=*/true));

  TfPjRtBuffer late_buffer(client.get(), std::move(raw_buffer));
  EXPECT_EQ(late_buffer.wrapped(), nullptr);
  EXPECT_TRUE(deleted.HasBeenNotified());
}

TEST(TfClientTest, TrackBufferBlocksClientResetUntilRejectedDestroyCompletes) {
  xla::CpuClientOptions cpu_options{.asynchronous = true,
                                    .cpu_device_count = 2};
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(cpu_options));
  std::unique_ptr<TfPjRtClient> client =
      TfPjRtClient::CreateTfPjRtClient(std::move(cpu_client));

  alignas(64) std::array<float, 4> data = {1.0f, 2.0f, 3.0f, 4.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});

  absl::Notification loop1_done;
  absl::Notification late_destroy_started;
  absl::Notification allow_late_destroy;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> sentinel_buffer,
                       client->CreateViewOfDeviceBuffer(
                           data.data(), shape, client->memory_spaces()[1],
                           [&]() {
                             // Runs after Loop 1 marks all shards destroyed and
                             // before Loop 2 closes track_mu gates.
                             loop1_done.Notify();
                             late_destroy_started.WaitForNotification();
                           },
                           /*stream=*/std::nullopt, /*is_mutable=*/true));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> other_client,
                       xla::GetXlaPjrtCpuClient(cpu_options));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> nested_raw_buffer,
      other_client->CreateViewOfDeviceBuffer(
          data.data(), shape, other_client->memory_spaces()[0], []() {},
          /*stream=*/std::nullopt, /*is_mutable=*/true));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> raw_buffer,
                       other_client->CreateViewOfDeviceBuffer(
                           data.data(), shape, other_client->memory_spaces()[0],
                           [&]() {
                             // Re-entrantly enter TrackBuffer() on the same
                             // thread to verify track_mu is not held while
                             // destroying the rejected buffer.
                             TfPjRtBuffer nested(client.get(),
                                                 std::move(nested_raw_buffer));
                             EXPECT_EQ(nested.wrapped(), nullptr);
                             late_destroy_started.Notify();
                             allow_late_destroy.WaitForNotification();
                           },
                           /*stream=*/std::nullopt, /*is_mutable=*/true));

  absl::Notification teardown_finished;
  std::unique_ptr<tsl::Thread> teardown_thread(
      tsl::Env::Default()->StartThread({}, "teardown_client", [&]() {
        client->DestroyWrappedBuffersAndClient();
        teardown_finished.Notify();
      }));
  loop1_done.WaitForNotification();

  std::unique_ptr<TfPjRtBuffer> late_buffer;
  std::unique_ptr<tsl::Thread> late_track_thread(
      tsl::Env::Default()->StartThread({}, "late_track", [&]() {
        late_buffer =
            std::make_unique<TfPjRtBuffer>(client.get(), std::move(raw_buffer));
      }));
  late_destroy_started.WaitForNotification();

  // Teardown must wait for the in-flight rejected-buffer destruction before
  // resetting wrapped_.
  EXPECT_FALSE(
      teardown_finished.WaitForNotificationWithTimeout(absl::Milliseconds(50)));

  allow_late_destroy.Notify();
  teardown_finished.WaitForNotification();
  teardown_thread.reset();
  late_track_thread.reset();
  EXPECT_EQ(late_buffer->wrapped(), nullptr);
  EXPECT_EQ(client->wrapped(), nullptr);
}

TEST(TfClientTest, ConcurrentDestroyAndTeardown) {
  xla::CpuClientOptions cpu_options{.asynchronous = true,
                                    .cpu_device_count = 4};
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(cpu_options));
  std::unique_ptr<TfPjRtClient> client =
      TfPjRtClient::CreateTfPjRtClient(std::move(cpu_client));

  constexpr int kNumWorkers = 4;
  constexpr int kBuffersPerWorker = 16;
  std::vector<float> data{1.0f, 2.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2});
  std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> per_worker(kNumWorkers);
  for (int w = 0; w < kNumWorkers; ++w) {
    for (int i = 0; i < kBuffersPerWorker; ++i) {
      PjRtDevice* device =
          client->addressable_devices()[(w + i) %
                                        client->addressable_device_count()];
      ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                           device->default_memory_space());
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<PjRtBuffer> buffer,
          client->BufferFromHostBuffer(
              data.data(), shape.element_type(), shape.dimensions(),
              /*byte_strides=*/std::nullopt,
              PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
              nullptr, memory_space, /*device_layout=*/nullptr));
      per_worker[w].push_back(std::move(buffer));
    }
  }

  absl::Notification start;
  std::vector<std::unique_ptr<tsl::Thread>> threads;
  for (int w = 0; w < kNumWorkers; ++w) {
    threads.emplace_back(tsl::Env::Default()->StartThread(
        {}, "destroy_worker", [w, &start, &per_worker]() {
          start.WaitForNotification();
          for (int i = 0; i < kBuffersPerWorker; ++i) {
            if (i % 2 == 0) {
              absl::down_cast<TfPjRtBuffer*>(per_worker[w][i].get())
                  ->DestroyWrappedBuffer();
            }
            per_worker[w][i].reset();
          }
        }));
  }
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back(tsl::Env::Default()->StartThread(
        {}, "teardown_worker", [&start, &client]() {
          start.WaitForNotification();
          client->DestroyWrappedBuffersAndClient();
        }));
  }

  start.Notify();
  threads.clear();
  EXPECT_EQ(client->wrapped(), nullptr);
}

TEST(TfClientTest, WrapBufferReturnsErrorForNullAndPostTeardown) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions{}));
  std::unique_ptr<TfPjRtClient> client =
      TfPjRtClient::CreateTfPjRtClient(std::move(cpu_client));

  EXPECT_THAT(client->WrapBuffer(std::unique_ptr<PjRtBuffer>(nullptr)),
              absl_testing::StatusIs(absl::StatusCode::kInternal));

  client->DestroyWrappedBuffersAndClient();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> other_client,
                       xla::GetXlaPjrtCpuClient(xla::CpuClientOptions{}));
  alignas(64) std::array<float, 4> data = {1.0f, 2.0f, 3.0f, 4.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  absl::Notification deleted;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> raw_buffer,
                       other_client->CreateViewOfDeviceBuffer(
                           data.data(), shape, other_client->memory_spaces()[0],
                           [&]() { deleted.Notify(); }, /*stream=*/std::nullopt,
                           /*is_mutable=*/true));

  EXPECT_THAT(client->WrapBuffer(std::move(raw_buffer)),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_TRUE(deleted.HasBeenNotified());
}

TEST(TfClientTest, BufferCreationAndExecuteReturnErrorDuringTeardown) {
  constexpr char kConstProgram[] = R"hlo(
    HloModule const_out
    ENTRY const_out {
      a = f32[2] constant({1.0, 2.0})
      b = f32[2] constant({3.0, 4.0})
      ROOT out = (f32[2], f32[2]) tuple(a, b)
    }
  )hlo";

  xla::CpuClientOptions cpu_options{.asynchronous = true,
                                    .cpu_device_count = 2};
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> cpu_client,
                       xla::GetXlaPjrtCpuClient(cpu_options));
  std::unique_ptr<TfPjRtClient> client =
      TfPjRtClient::CreateTfPjRtClient(std::move(cpu_client));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kConstProgram, {}));
  XlaComputation computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, {}));
  CompileOptions portable_options;
  portable_options.compile_portable_executable = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> portable_executable,
      client->CompileAndLoad(computation, portable_options));

  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  PjRtMemorySpace* dst_memory_space = client->memory_spaces()[1];
  alignas(64) std::array<float, 4> data = {1.0f, 2.0f, 3.0f, 4.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          memory_space, /*device_layout=*/nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> copied_buffer,
                       src_buffer->CopyToMemorySpace(dst_memory_space));
  EXPECT_NE(absl::down_cast<TfPjRtBuffer*>(copied_buffer.get())->wrapped(),
            nullptr);

  // Before teardown, execution succeeds and fills the returned future.
  std::optional<Future<>> returned_future;
  ASSERT_THAT(executable->ExecuteSharded(/*argument_handles=*/{}, device,
                                         /*options=*/{}, returned_future),
              absl_testing::IsOk());
  EXPECT_TRUE(returned_future.has_value());
  returned_future.reset();
  ASSERT_THAT(
      portable_executable->ExecutePortable(
          /*argument_handles=*/{}, device, /*options=*/{}, returned_future),
      absl_testing::IsOk());
  EXPECT_TRUE(returned_future.has_value());
  returned_future.reset();

  absl::Notification in_teardown;
  absl::Notification allow_teardown_finish;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> sentinel_buffer,
                       client->CreateViewOfDeviceBuffer(
                           data.data(), shape, dst_memory_space,
                           [&]() {
                             // Runs after shards are marked destroyed while
                             // client->wrapped() is still alive.
                             in_teardown.Notify();
                             allow_teardown_finish.WaitForNotification();
                           },
                           /*stream=*/std::nullopt, /*is_mutable=*/true));

  std::unique_ptr<tsl::Thread> teardown_thread(tsl::Env::Default()->StartThread(
      {}, "teardown_client",
      [&]() { client->DestroyWrappedBuffersAndClient(); }));
  in_teardown.WaitForNotification();

  EXPECT_THAT(client->BufferFromHostBuffer(
                  data.data(), shape.element_type(), shape.dimensions(),
                  /*byte_strides=*/std::nullopt,
                  PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
                  nullptr, memory_space, /*device_layout=*/nullptr),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(executable->Execute(/*argument_handles=*/{{}}, /*options=*/{}),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
  // During teardown, the returned future is left unmodified on error.
  EXPECT_THAT(executable->ExecuteSharded(/*argument_handles=*/{}, device,
                                         /*options=*/{}, returned_future),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_FALSE(returned_future.has_value());
  EXPECT_THAT(
      portable_executable->ExecutePortable(
          /*argument_handles=*/{}, device, /*options=*/{}, returned_future),
      absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_FALSE(returned_future.has_value());

  allow_teardown_finish.Notify();
  teardown_thread.reset();
  EXPECT_EQ(client->wrapped(), nullptr);
}

}  // namespace
}  // namespace xla
