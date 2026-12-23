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

#include "xla/pjrt/pjrt_client_test.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/error_spec.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/test.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/pjrt/transpose.h"
#include "xla/runtime/device_id.h"
#include "xla/service/device_assignment.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/statusor.h"

namespace xla {
namespace {

class TestClientFactory {
 public:
  void Register(
      std::function<absl::StatusOr<std::unique_ptr<PjRtClient>>()> factory) {
    absl::MutexLock lock(mu_);
    CHECK(!factory_);
    factory_ = std::move(factory);
  }

  std::function<absl::StatusOr<std::unique_ptr<PjRtClient>>()> Get() const {
    absl::MutexLock lock(mu_);
    return factory_;
  }

 private:
  mutable absl::Mutex mu_;
  std::function<absl::StatusOr<std::unique_ptr<PjRtClient>>()> factory_
      ABSL_GUARDED_BY(mu_);
};

TestClientFactory& GetGlobalTestClientFactory() {
  static auto* const factory = new TestClientFactory;
  return *factory;
}

absl::StatusOr<std::unique_ptr<PjRtClient>> GetClient() {
  return GetGlobalTestClientFactory().Get()();
}

}  // namespace

void RegisterTestClientFactory(
    std::function<absl::StatusOr<std::unique_ptr<PjRtClient>>()> factory) {
  GetGlobalTestClientFactory().Register(std::move(factory));
}

namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

std::unique_ptr<PjRtLoadedExecutable> MakeIncrementProgram(
    PjRtClient* client, bool alias, int device, bool tuplize_arg = false) {
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  XlaBuilder builder("inc");
  if (tuplize_arg) {
    shape = ShapeUtil::MakeTupleShape({shape});
  }
  auto inp = Parameter(&builder, 0, shape, "inp");
  if (tuplize_arg) {
    inp = GetTupleElement(inp, 0);
  }
  auto one = ConstantR0<int32_t>(&builder, 1);
  auto inc = Add(inp, one);
  if (alias) {
    builder.SetUpAlias({}, 0, {});
  }
  XlaComputation computation = builder.Build(inc).value();
  DeviceAssignment assignment(1, 1);
  assignment(0, 0) = device;
  CompileOptions options;
  options.parameter_is_tupled_arguments = tuplize_arg;
  options.executable_build_options.set_device_assignment(assignment);
  return client->CompileAndLoad(computation, options).value();
}

class PjRtClientTest
    : public ::testing::TestWithParam<ExecuteOptions::ExecutionMode> {};

TEST_P(PjRtClientTest, Execute) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  auto executable =
      MakeIncrementProgram(client.get(), /*alias=*/false, /*device=*/0);

  std::vector<int32_t> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ExecuteOptions options;
  options.execution_mode = GetParam();

  TF_ASSERT_OK_AND_ASSIGN(auto results,
                          executable->Execute({{buffer.get()}}, options));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(auto literal, results[0][0]->ToLiteral().Await());

  std::vector<int32_t> expected(4, 1);
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST_P(PjRtClientTest, ExecuteWithImmutableUntilTransferCompletes) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  auto executable =
      MakeIncrementProgram(client.get(), /*alias=*/false, /*device=*/0);

  std::vector<int32_t> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          nullptr, client->memory_spaces()[0], /*device_layout=*/nullptr));

  ExecuteOptions options;
  options.execution_mode = GetParam();

  TF_ASSERT_OK_AND_ASSIGN(auto results,
                          executable->Execute({{buffer.get()}}, options));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(auto literal, results[0][0]->ToLiteral().Await());

  std::vector<int32_t> expected(4, 1);
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST_P(PjRtClientTest, ExecuteWithTupleZeroCopy) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  auto executable = MakeIncrementProgram(client.get(), /*alias=*/false,
                                         /*device=*/0, /*tuplize_arg=*/true);

  std::vector<int32_t> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer, client->BufferFromHostBuffer(
                       data.data(), shape.element_type(), shape.dimensions(),
                       /*byte_strides=*/std::nullopt,
                       // Use kZeroCopy to test the correctness of
                       // `on_done_with_host_buffer`.
                       PjRtClient::HostBufferSemantics::kImmutableZeroCopy,
                       /*on_done_with_host_buffer=*/
                       [&data]() {
                         // Deliberately modifying the content of `data`. A
                         // correct implementation of PjRt should not use `data`
                         // after `on_done_with_host_buffer` is called.
                         std::fill(data.begin(), data.end(), 1);
                       },
                       client->memory_spaces()[0], /*device_layout=*/nullptr));

  ExecuteOptions options;
  options.execution_mode = GetParam();

  TF_ASSERT_OK_AND_ASSIGN(auto results,
                          executable->Execute({{buffer.get()}}, options));
  // Immediately release the input buffer. A correct implementation will not
  // invoke `on_done_with_host_buffer` until the execution, which can be in a
  // separate thread, finishes.
  buffer.reset();

  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(auto literal, results[0][0]->ToLiteral().Await());

  std::vector<int32_t> expected(4, 1);
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST_P(PjRtClientTest, ExecuteWithDonation) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  auto executable =
      MakeIncrementProgram(client.get(), /*alias=*/true, /*device=*/0);

  std::vector<int32_t> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableZeroCopy, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ExecuteOptions options;
  options.execution_mode = GetParam();

  TF_ASSERT_OK_AND_ASSIGN(auto results,
                          executable->Execute({{buffer.get()}}, options));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(auto literal, results[0][0]->ToLiteral().Await());

  std::vector<int32_t> expected(4, 1);
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST_P(PjRtClientTest, ExecuteWithDonationAbort) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  if (client->platform_id() == CpuId()) {
    // The CPU platform currently copies donated buffers if there is an
    // external reference.
    return;
  }
  auto executable =
      MakeIncrementProgram(client.get(), /*alias=*/true, /*device=*/0);

  std::vector<int32_t> data(4, 0);
  auto shared_data = std::make_shared<std::vector<int32_t>>(data);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          shared_data->data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableZeroCopy,
          [shared_data]() {}, client->memory_spaces()[0],
          /*device_layout=*/nullptr));

  auto external_reference = buffer->AcquireExternalReference();

  ExecuteOptions options;
  options.execution_mode = GetParam();

  auto resultsor = executable->Execute({{buffer.get()}}, options);
  ASSERT_FALSE(resultsor.ok());
  EXPECT_THAT(resultsor.status().message(),
              ::testing::HasSubstr(
                  "Donation requested for buffer with external reference"));
}

TEST_P(PjRtClientTest, ExecuteWithConcurrentUsage) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  auto executable =
      MakeIncrementProgram(client.get(), /*alias=*/false, /*device=*/0);

  std::vector<int32_t> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ExecuteOptions options;
  options.execution_mode = GetParam();

  constexpr int kNumThreads = 4;
  tsl::thread::ThreadPool thread_pool(
      tsl::Env::Default(), "ExecuteWithConcurrentUsage", kNumThreads);

  constexpr int kConcurrency = 16;
  absl::BlockingCounter blocking_counter(kConcurrency);
  std::vector<std::unique_ptr<PjRtBuffer>> results(kConcurrency);
  for (int i = 0; i < kConcurrency; ++i) {
    thread_pool.Schedule([&, &result = results[i]]() {
      auto results = executable->Execute({{buffer.get()}}, options).value();
      CHECK_EQ(results.size(), 1);
      CHECK_EQ(results[0].size(), 1);
      result = std::move(results[0][0]);
      blocking_counter.DecrementCount();
    });
  }

  blocking_counter.Wait();

  std::vector<int32_t> expected(4, 1);
  for (const auto& result : results) {
    TF_ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());
    EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                       *literal));
  }
}

TEST_P(PjRtClientTest, ExecuteWithConcurrentUsageAndDonation) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  auto executable =
      MakeIncrementProgram(client.get(), /*alias=*/false, /*device=*/0);
  auto executable_with_donation =
      MakeIncrementProgram(client.get(), /*alias=*/true, /*device=*/0);

  std::vector<int32_t> data(4, 0);
  std::vector<int32_t> expected(4, 1);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableZeroCopy, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ExecuteOptions options;
  options.execution_mode = GetParam();

  constexpr int kNumThreads = 4;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(),
                                      "ExecuteWithConcurrentUsageAndDonation",
                                      kNumThreads);

  constexpr int kConcurrentUsage = 16;
  absl::BlockingCounter blocking_counter(kConcurrentUsage + 1);

  for (int i = 0; i < kConcurrentUsage; ++i) {
    thread_pool.Schedule([&]() {
      auto results_or = executable->Execute({{buffer.get()}}, options);
      // For this test, we don't care whether this execution will fail or not,
      // as this test is to test donation logic. But if the execution succeeds,
      // the result should be correct.
      if (results_or.ok()) {
        auto& results = *results_or;
        CHECK_EQ(results.size(), 1);
        CHECK_EQ(results[0].size(), 1);
        auto literal_or = results[0][0]->ToLiteral().Await();
        if (literal_or.ok()) {
          CHECK(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                       *literal_or.value()));
        }
      }
      blocking_counter.DecrementCount();
    });
  }

  std::unique_ptr<PjRtBuffer> result;
  // The donation must succeed with concurrent usages.
  thread_pool.Schedule([&]() {
    auto results =
        executable_with_donation->Execute({{buffer.get()}}, options).value();
    CHECK_EQ(results.size(), 1);
    CHECK_EQ(results[0].size(), 1);
    result = std::move(results[0][0]);
    blocking_counter.DecrementCount();
  });

  blocking_counter.Wait();

  TF_ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST_P(PjRtClientTest, ExecuteWithWrongNumArgs) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  auto executable =
      MakeIncrementProgram(client.get(), /*alias=*/false, /*device=*/0);

  std::vector<int32_t> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ExecuteOptions options;
  options.execution_mode = GetParam();

  // Expected 1 argument, but passing 2.
  {
    auto results_or =
        executable->Execute({{buffer.get(), buffer.get()}}, options);
    EXPECT_FALSE(results_or.ok());
    EXPECT_THAT(
        results_or.status().message(),
        ::testing::HasSubstr(
            "Execution supplied 2 arguments but compiled program expected 1"));
  }

  // Expected 1 argument, but passing 0.
  {
    auto results_or = executable->Execute({{}}, options);
    EXPECT_FALSE(results_or.ok());
    EXPECT_THAT(
        results_or.status().message(),
        ::testing::HasSubstr(
            "Execution supplied 0 arguments but compiled program expected 1"));
  }
}

INSTANTIATE_TEST_SUITE_P(
    PjRtClientTestSuite, PjRtClientTest,
    ::testing::Values(ExecuteOptions::ExecutionMode::kSynchronous,
                      ExecuteOptions::ExecutionMode::kAsynchronous));

TEST(PjRtClientTest, CopyToDevice) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  ASSERT_GT(client->addressable_devices().size(), 1);

  std::vector<int32_t> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  auto* device_1 = client->addressable_devices()[1];

  TF_ASSERT_OK_AND_ASSIGN(auto result, buffer->CopyToMemorySpace(
                                           *device_1->default_memory_space()));

  TF_ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());

  std::vector<int32_t> expected(4, 0);
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(PjRtClientTest, CopyToDeviceWithDest) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  ASSERT_GT(client->addressable_devices().size(), 1);

  std::vector<int32_t> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(S32, {4});

  TF_ASSERT_OK_AND_ASSIGN(
      auto scratchpad0,
      client->CreateUninitializedBuffer(shape, client->memory_spaces()[0]));

  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          scratchpad0.get(), /*device_layout=*/nullptr));

  auto* device_1 = client->addressable_devices()[1];

  TF_ASSERT_OK_AND_ASSIGN(
      auto scratchpad1,
      client->CreateUninitializedBuffer(buffer->on_device_shape(),
                                        *device_1->default_memory_space()));

  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          buffer->CopyToMemorySpace(scratchpad1.get()));

  TF_ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());

  std::vector<int32_t> expected(4, 0);
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

void ExpectDonatedCopyIgnoresPendingFailedReader(PjRtClient& client,
                                                 PjRtMemorySpace* src_space,
                                                 PjRtMemorySpace* dst_space) {
  constexpr int64_t kNumElems = 1024;
  const Literal src_literal =
      LiteralUtil::CreateR1<int32_t>(std::vector<int32_t>(kNumElems, 7));
  const Literal dst_literal =
      LiteralUtil::CreateR1<int32_t>(std::vector<int32_t>(kNumElems, 1));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src,
                       client.BufferFromHostLiteral(src_literal, src_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> donated_dst,
                       client.BufferFromHostLiteral(dst_literal, dst_space));
  ASSERT_OK(src->GetReadyFuture().Await());
  ASSERT_OK(donated_dst->GetReadyFuture().Await());

  auto [dst_promise, dst_future] = MakePromise<void*>();
  Future<> d2h_future = donated_dst->CopyRawToHostFuture(
      std::move(dst_future), /*offset=*/0,
      /*transfer_size=*/kNumElems * sizeof(int32_t));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> result,
                       src->CopyToMemorySpace(donated_dst.get()));
  EXPECT_TRUE(donated_dst->IsDeleted());
  EXPECT_FALSE(result->GetReadyFuture().IsReady());

  dst_promise.Set(absl::CancelledError("d2h cancelled"));
  EXPECT_THAT(d2h_future.Await(), StatusIs(absl::StatusCode::kCancelled));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                       result->ToLiteral().Await());
  EXPECT_EQ(*out, src_literal);
}

TEST(PjRtClientTest, CopyToMemorySpaceDonatedDstIgnoresPendingFailedReader) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_GT(client->addressable_devices().size(), 1);
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * src_space,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * dst_space,
      client->addressable_devices()[1]->default_memory_space());
  ExpectDonatedCopyIgnoresPendingFailedReader(*client, src_space, dst_space);
}

TEST(PjRtClientTest, CopyToDeviceAsync) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  ASSERT_GT(client->addressable_devices().size(), 1);

  std::vector<int32_t> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  auto* device_1 = client->addressable_devices()[1];

  constexpr int kNumThreads = 4;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "CopyToDeviceAsync",
                                      kNumThreads);

  constexpr int kConcurrentCopy = 16;
  std::vector<std::unique_ptr<PjRtBuffer>> results(kConcurrentCopy);
  for (int i = 0; i < kConcurrentCopy; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(results[i], buffer->CopyToMemorySpace(
                                            *device_1->default_memory_space()));
  }

  // The destructor of PjRtCpuBuffer should wait for outstanding copy.
  buffer.reset();

  for (const auto& result : results) {
    ASSERT_TRUE(result);
    TF_ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());

    std::vector<int32_t> expected(4, 0);
    EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                       *literal));
  }
}

TEST(PjRtClientTest, CopyToDeviceAsyncExternalCpuOnly) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  ASSERT_GT(client->addressable_devices().size(), 1);

  // Skip non-CPU platforms.
  if (client->platform_id() != CpuId()) {
    GTEST_SKIP() << "This test is for CPU only.";
  }

  alignas(cpu::MinAlign()) std::array<int32_t, 4> data;
  data.fill(0);
  auto* data_ptr = data.data();
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->CreateViewOfDeviceBuffer(
          data_ptr, shape, client->memory_spaces()[0],
          /*on_delete_callback=*/[data = std::move(data)]() mutable {
            (void)data;
          }));

  auto* device_1 = client->addressable_devices()[1];

  constexpr int kNumThreads = 4;
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(),
                                      "CopyToDeviceAsyncExternal", kNumThreads);

  constexpr int kConcurrentCopy = 16;
  std::vector<std::unique_ptr<PjRtBuffer>> results(kConcurrentCopy);
  for (int i = 0; i < kConcurrentCopy; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(results[i], buffer->CopyToMemorySpace(
                                            *device_1->default_memory_space()));
  }

  // The destructor of PjRtCpuBuffer should wait for outstanding copy.
  buffer.reset();

  for (const auto& result : results) {
    ASSERT_TRUE(result);
    TF_ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());

    std::vector<int32_t> expected(4, 0);
    EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                       *literal));
  }
}

TEST(PjRtClientTest, CreateViewOfUnalignedBufferReturnsErrorCpuOnly) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  ASSERT_GT(client->addressable_devices().size(), 1);

  // Skip non-CPU platforms.
  if (client->platform_id() != CpuId()) {
    GTEST_SKIP() << "This test is for CPU only.";
  }

  alignas(cpu::MinAlign()) std::array<int32_t, 5> data;
  auto* data_ptr = data.data();

  // Pointer to the second element is always unaligned, because it's shifted by
  // 4 bytes (size of int32_t) from the original pointer.
  auto* unaligned_ptr = data_ptr + 1;

  // Shape with a size smaller than the original data vector, because the
  // 'unaligned_ptr' points to the second element.
  Shape shape = ShapeUtil::MakeShape(S32, {4});

  // Attempt to create a view of the unaligned buffer. Expect an error and that
  // `on_delete_callback` is destroyed without being invoked.
  bool deleted = false;
  auto destroyed = std::make_shared<int>(0);
  std::weak_ptr<int> weak_destroyed = destroyed;
  auto result = client->CreateViewOfDeviceBuffer(
      unaligned_ptr, shape, client->memory_spaces()[0],
      /*on_delete_callback=*/
      [&deleted, destroyed = std::move(destroyed)]() { deleted = true; });

  ASSERT_FALSE(result.ok());
  EXPECT_FALSE(deleted);
  EXPECT_TRUE(weak_destroyed.expired());
  EXPECT_THAT(result.status().message(),
              ::testing::HasSubstr("unaligned data"));
}

TEST(PjRtClientTest, FulfillAliasBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());

  std::vector<int32_t> data{1, 2, 3, 4, 5, 6};
  Shape shape = ShapeUtil::MakeShape(S32, {2, 3});
  TF_ASSERT_OK_AND_ASSIGN(
      *shape.mutable_layout(),
      client->GetDefaultLayout(shape.element_type(), shape.dimensions()));
  TF_ASSERT_OK_AND_ASSIGN(
      auto alias_buffer,
      client->CreateAliasBuffer(shape, client->memory_spaces()[0]));
  auto future = alias_buffer.first->ToLiteral();

  TF_ASSERT_OK_AND_ASSIGN(
      auto param,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ASSERT_NE(alias_buffer.second, nullptr);
  TF_ASSERT_OK(std::move(alias_buffer.second)(param.get()));
  TF_ASSERT_OK_AND_ASSIGN(auto shared_literal, future.Await());

  std::vector<int32_t> expected = {1, 2, 3, 4, 5, 6};
  EXPECT_EQ(shared_literal->data<int32_t>(), expected);
}

TEST(PjRtClientTest, Bitcast) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());

  std::vector<int32_t> data{3};
  Shape shape = ShapeUtil::MakeShape(S32, {});
  TF_ASSERT_OK_AND_ASSIGN(
      *shape.mutable_layout(),
      client->GetDefaultLayout(shape.element_type(), shape.dimensions()));

  Shape new_shape = ShapeUtil::MakeShape(S32, {1});
  TF_ASSERT_OK_AND_ASSIGN(*new_shape.mutable_layout(),
                          client->GetDefaultLayout(new_shape.element_type(),
                                                   new_shape.dimensions()));
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  TF_ASSERT_OK_AND_ASSIGN(
      auto bitcast_buffer,
      buffer->Bitcast(new_shape.element_type(), new_shape.dimensions(),
                      &new_shape.layout()));
  EXPECT_TRUE(buffer->IsDeleted());
  ASSERT_EQ(bitcast_buffer->on_device_shape(), new_shape);

  auto future = bitcast_buffer->ToLiteral();
  TF_ASSERT_OK_AND_ASSIGN(auto shared_literal, future.Await());
  std::vector<int32_t> expected = {3};
  EXPECT_EQ(shared_literal->data<int32_t>(), expected);
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>> MakeFloatBuffer(
    PjRtClient* client, const std::vector<float>& data,
    absl::Span<const int64_t> dimensions) {
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  return client->BufferFromHostBuffer(
      data.data(), shape.element_type(), shape.dimensions(),
      /*byte_strides=*/std::nullopt,
      PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
      client->memory_spaces()[0], /*device_layout=*/nullptr);
}

TEST(PjRtClientTest, DuplicateDonationError) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  constexpr char kProgram[] =
      R"(HloModule DuplicateDonationError, input_output_alias={ {0}: (1, {}, must-alias), {1}: (2, {}, must-alias) }
ENTRY DuplicateDonationError() -> (f32[2, 2], f32[2, 2]) {
    %input0 = f32[2, 2] parameter(0)
    %input1 = f32[2, 2] parameter(1) // donated
    %input2 = f32[2, 2] parameter(2) // donated
    %input3 = f32[2, 2] parameter(3)
    %tmp1 = f32[2, 2] add(%input0, %input1)
    %tmp2 = f32[2, 2] add(%input2, %input3)
    ROOT %result = (f32[2, 2], f32[2, 2]) tuple(%tmp1, %tmp2)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, {}));

  std::vector<float> data(4, 0);
  TF_ASSERT_OK_AND_ASSIGN(auto buffer0,
                          MakeFloatBuffer(client.get(), data, {2, 2}));
  TF_ASSERT_OK_AND_ASSIGN(auto buffer1,
                          MakeFloatBuffer(client.get(), data, {2, 2}));
  TF_ASSERT_OK_AND_ASSIGN(auto buffer2,
                          MakeFloatBuffer(client.get(), data, {2, 2}));

  xla::ExecuteOptions options;
  {
    auto result = pjrt_executable->Execute(/*argument_handles=*/{{
                                               buffer0.get(),
                                               buffer1.get(),
                                               buffer1.get(),
                                               buffer0.get(),
                                           }},
                                           /*options=*/options);
    ASSERT_FALSE(result.ok());
    EXPECT_THAT(result.status().message(),
                ::testing::HasSubstr("f(donate(a), donate(a))"));
  }
  {
    auto result = pjrt_executable->Execute(/*argument_handles=*/{{
                                               buffer1.get(),
                                               buffer1.get(),
                                               buffer2.get(),
                                               buffer0.get(),
                                           }},
                                           /*options=*/options);
    ASSERT_FALSE(result.ok());
    EXPECT_THAT(result.status().message(),
                ::testing::HasSubstr("f(a, donate(a))"));
  }
  {
    auto result = pjrt_executable->Execute(/*argument_handles=*/{{
                                               buffer0.get(),
                                               buffer1.get(),
                                               buffer2.get(),
                                               buffer2.get(),
                                           }},
                                           /*options=*/options);
    ASSERT_FALSE(result.ok());
    EXPECT_THAT(result.status().message(),
                ::testing::HasSubstr("f(donate(a), a)"));
  }
}

TEST(PjRtClientTest, RuntimeDonationDenialMustAliasFails) {
  static constexpr char kProgram[] =
      R"(
HloModule RuntimeDonationDenialMustAliasFails,
          input_output_alias={ {}: (0, {}, must-alias) }

ENTRY RuntimeDonationDenialMustAliasFails() -> f32[2, 2] {
    ROOT %param = f32[2, 2] parameter(0)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, {}));

  std::vector<float> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ExecuteOptions options;
  options.non_donatable_input_indices.insert(0);
  auto result =
      pjrt_executable->Execute(/*argument_handles=*/{{buffer.get()}}, options);
  ASSERT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              ::testing::HasSubstr(
                  "An input was configured to be must-alias at compile time "
                  "but not donated at runtime"));
}

TEST(PjRtClientTest, GetDefaultLayout) {}

TEST(PjRtClientTest, IsCApiTest) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  EXPECT_FALSE(client->IsCApi());
}

TEST(PjRtClientTest, ClearPeakMemory) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  PjRtDevice* device = client->addressable_devices()[0];

  if (absl::IsUnimplemented(device->ClearMemoryStats())) {
    GTEST_SKIP() << "ClearMemoryStats not supported on this platform.";
  }

  TF_ASSERT_OK_AND_ASSIGN(auto initial_stats, device->GetAllocatorStats());

  // alloc
  const int64_t kAllocSize = 16 * 1024;
  const int64_t num_elements = kAllocSize / sizeof(float);
  const std::vector<float> data(num_elements, 1.0f);
  const Shape shape = ShapeUtil::MakeShape(F32, {num_elements});

  TF_ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                          device->default_memory_space());

  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));

  ASSERT_OK(buffer->GetReadyFuture().Await());

  TF_ASSERT_OK_AND_ASSIGN(auto alloc_stats, device->GetAllocatorStats());
  ASSERT_EQ(alloc_stats.bytes_in_use, initial_stats.bytes_in_use + kAllocSize);
  ASSERT_EQ(alloc_stats.peak_bytes_in_use,
            initial_stats.peak_bytes_in_use + kAllocSize);
  ASSERT_EQ(alloc_stats.bytes_in_use, alloc_stats.peak_bytes_in_use);
  ASSERT_EQ(alloc_stats.peak_allocated_bytes,
            initial_stats.peak_allocated_bytes + kAllocSize);

  // dealloc
  buffer.reset();

  TF_ASSERT_OK_AND_ASSIGN(auto dealloc_stats, device->GetAllocatorStats());
  ASSERT_EQ(initial_stats.bytes_in_use, dealloc_stats.bytes_in_use);
  ASSERT_EQ(dealloc_stats.peak_bytes_in_use, alloc_stats.peak_bytes_in_use);
  ASSERT_EQ(dealloc_stats.peak_allocated_bytes,
            alloc_stats.peak_allocated_bytes);

  absl::Status clear_status = device->ClearMemoryStats();
  if (!absl::IsUnimplemented(clear_status)) {
    ASSERT_OK(clear_status);
    TF_ASSERT_OK_AND_ASSIGN(auto clear_stats, device->GetAllocatorStats());
    EXPECT_EQ(clear_stats.bytes_in_use, dealloc_stats.bytes_in_use);
    EXPECT_EQ(clear_stats.peak_bytes_in_use, dealloc_stats.bytes_in_use);
    EXPECT_EQ(clear_stats.peak_allocated_bytes,
              dealloc_stats.bytes_in_use + dealloc_stats.bytes_reserved);
  }
}
struct LinearizePackTestParam {
  PjRtClient::HostBufferSemantics host_buffer_semantics;
  bool need_transpose;
  std::string test_name;
};

inline std::string PrintLinearizePackTestParam(
    const ::testing::TestParamInfo<LinearizePackTestParam>& info) {
  return info.param.test_name;
}

class PjRtClientLinearizePackTest
    : public ::testing::TestWithParam<LinearizePackTestParam> {};

TEST_P(PjRtClientLinearizePackTest, PackSubbyteType) {
  const LinearizePackTestParam& param = GetParam();
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());

  std::vector<int8_t> data{1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S4, {2, 2});

  ASSERT_GE(client->addressable_devices().size(), 1);
  auto device = client->addressable_devices()[0];
  auto* memory_space = *device->default_memory_space();

  std::optional<absl::Span<int64_t const>> byte_strides;
  std::vector<int64_t> custom_strides;
  if (param.need_transpose) {
    custom_strides = {1, 2};
    byte_strides = custom_strides;
  }

  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer, client->BufferFromHostBuffer(
                       data.data(), shape.element_type(), shape.dimensions(),
                       byte_strides, param.host_buffer_semantics, nullptr,
                       memory_space, /*device_layout=*/nullptr));

  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());

  std::vector<s4> expected;
  if (param.need_transpose) {
    expected = {s4(1), s4(3), s4(2), s4(4)};
  } else {
    expected = {s4(1), s4(2), s4(3), s4(4)};
  }
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR2<s4>(
          {{expected[0], expected[1]}, {expected[2], expected[3]}}),
      *literal));
}

INSTANTIATE_TEST_SUITE_P(
    PjRtClientLinearizePackTestSuite, PjRtClientLinearizePackTest,
    ::testing::Values(
        LinearizePackTestParam{
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, false,
            "ImmutableOnlyDuringCall_NoTranspose"},
        LinearizePackTestParam{
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, true,
            "ImmutableOnlyDuringCall_Transpose"},
        LinearizePackTestParam{
            PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
            false, "ImmutableUntilTransferCompletes_NoTranspose"},
        LinearizePackTestParam{
            PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
            true, "ImmutableUntilTransferCompletes_Transpose"}),
    PrintLinearizePackTestParam);

absl::StatusOr<std::shared_ptr<Literal>> RoundTripHostBuffer(
    PjRtClient* client, PjRtMemorySpace* memory_space, const void* data,
    const Shape& shape,
    std::optional<absl::Span<int64_t const>> byte_strides = std::nullopt,
    PjRtClient::HostBufferSemantics semantics =
        PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
    const Layout* device_layout = nullptr) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(data, shape.element_type(),
                                   shape.dimensions(), byte_strides, semantics,
                                   /*on_done_with_host_buffer=*/nullptr,
                                   memory_space, device_layout));
  ABSL_RETURN_IF_ERROR(buffer->GetReadyFuture().Await());
  return buffer->ToLiteral().Await();
}

TEST(PjRtClientTest, ChunkedLinearizeAndDelinearizeRoundTrip) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  auto* common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  if (common_client == nullptr) {
    GTEST_SKIP() << "Requires CommonPjRtClient.";
  }
  ASSERT_FALSE(client->addressable_devices().empty());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  constexpr int64_t kTargetChunkBytes = 2LL << 20;  // 2 MiB
  const int64_t prev_chunk_bytes =
      common_client->chunked_transfer_target_bytes();
  if (IsTpuId(common_client->platform_id())) {
    common_client->set_chunked_transfer_target_bytes(kTargetChunkBytes);
  }
  absl::Cleanup restore_chunk_bytes = [&] {
    common_client->set_chunked_transfer_target_bytes(prev_chunk_bytes);
  };

  Shape probe_host = ShapeUtil::MakeShape(F32, {4, 512, 512});
  Shape probe_dev = probe_host;
  probe_dev.mutable_layout()->mutable_tiles()->assign({Tile({8, 128})});
  std::shared_ptr<TransposePlan> probe_plan =
      common_client->CreateChunkedTransposePlan(
          /*is_h2d=*/true, probe_host, /*host_byte_strides=*/std::nullopt,
          probe_dev);
  if (probe_plan == nullptr) {
    ASSERT_FALSE(IsTpuId(common_client->platform_id()));
    GTEST_SKIP() << "Backend does not support chunked transpose plans.";
  }
  // Verify plan caching returns the same shared_ptr instance.
  EXPECT_EQ(probe_plan, common_client->CreateChunkedTransposePlan(
                            /*is_h2d=*/true, probe_host,
                            /*host_byte_strides=*/std::nullopt, probe_dev));

  // 1. 2D shapes exceeding 8 MiB (4 * 2 MiB target chunk size) with partial
  // trailing chunks across F32, BF16, and S8 (plus sub-byte S4 falling back to
  // unchunked), including non-DMA-aligned (element-aligned) host addresses and
  // mixed chunked/unchunked H2D and D2H.
  for (const Shape& shape : {
           ShapeUtil::MakeShape(F32, {2048, 1025}),
           ShapeUtil::MakeShape(BF16, {2048, 2050}),
           ShapeUtil::MakeShape(S8, {2048, 4100}),
           ShapeUtil::MakeShape(S4, {2048, 8200}),
       }) {
    SCOPED_TRACE(shape.ToString(true));
    ASSERT_OK_AND_ASSIGN(Literal src_literal, MakeFakeLiteral(shape));
    for (PjRtClient::HostBufferSemantics semantics :
         {PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes}) {
      ASSERT_OK_AND_ASSIGN(
          std::shared_ptr<Literal> dst_literal,
          RoundTripHostBuffer(client.get(), memory_space,
                              src_literal.untyped_data(), shape,
                              /*byte_strides=*/std::nullopt, semantics));
      EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, *dst_literal));
    }

    if (shape.element_type() != S4) {
      const size_t elem_bytes =
          ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
      const size_t byte_size = src_literal.size_bytes();
      std::vector<uint8_t> src_storage(byte_size + 64, 0);
      std::vector<uint8_t> dst_storage(byte_size + 64, 0xCD);
      auto unaligned_ptr = [&](std::vector<uint8_t>& storage) {
        uintptr_t base = reinterpret_cast<uintptr_t>(storage.data());
        uintptr_t aligned8 = (base + 7) & ~uintptr_t{7};
        return reinterpret_cast<uint8_t*>(aligned8 + elem_bytes);
      };
      uint8_t* odd_src = unaligned_ptr(src_storage);
      uint8_t* odd_dst = unaligned_ptr(dst_storage);
      ASSERT_EQ(reinterpret_cast<uintptr_t>(odd_src) % elem_bytes, 0u);
      ASSERT_EQ(reinterpret_cast<uintptr_t>(odd_dst) % elem_bytes, 0u);
      ASSERT_NE(reinterpret_cast<uintptr_t>(odd_src) % 8, 0u);
      ASSERT_NE(reinterpret_cast<uintptr_t>(odd_dst) % 8, 0u);
      std::memcpy(odd_src, src_literal.untyped_data(), byte_size);

      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<PjRtBuffer> odd_buffer,
          client->BufferFromHostBuffer(
              odd_src, shape.element_type(), shape.dimensions(),
              /*byte_strides=*/std::nullopt,
              PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
              /*on_done_with_host_buffer=*/nullptr, memory_space,
              /*device_layout=*/nullptr));
      MutableBorrowingLiteral borrowing_dst(reinterpret_cast<char*>(odd_dst),
                                            shape);
      ASSERT_OK(odd_buffer->ToLiteral(&borrowing_dst).Await());
      EXPECT_EQ(std::memcmp(odd_src, odd_dst, byte_size), 0);
      // Re-read into a fresh literal to verify D2H into `odd_dst` did not
      // corrupt the device buffer.
      ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> verify_literal,
                           odd_buffer->ToLiteral().Await());
      EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, *verify_literal));
    }
  }

  if (IsTpuId(common_client->platform_id())) {
    Shape mix_shape = ShapeUtil::MakeShape(F32, {2048, 1025});
    ASSERT_OK_AND_ASSIGN(Literal mix_src, MakeFakeLiteral(mix_shape));

    // (a) Chunked H2D (2 MiB chunks) -> unchunked D2H (target = 0).
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> chunked_h2d_buf,
        client->BufferFromHostBuffer(
            mix_src.untyped_data(), mix_shape.element_type(),
            mix_shape.dimensions(), /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/nullptr, memory_space,
            /*device_layout=*/nullptr));
    ASSERT_OK(chunked_h2d_buf->GetReadyFuture().Await());

    // Verify a tiny positive target chunk size clamps the chunk count to
    // <= 1024 instead of overflowing int or creating millions of chunks.
    common_client->set_chunked_transfer_target_bytes(1);
    std::shared_ptr<TransposePlan> clamped_plan =
        common_client->CreateChunkedTransposePlan(
            /*is_h2d=*/true, mix_shape,
            /*host_byte_strides=*/std::nullopt,
            chunked_h2d_buf->on_device_shape());
    ASSERT_NE(clamped_plan, nullptr);
    EXPECT_GT(clamped_plan->Parallelism(), 1);
    EXPECT_LE(clamped_plan->Parallelism(), 1024);

    common_client->set_chunked_transfer_target_bytes(0);
    EXPECT_EQ(common_client->CreateChunkedTransposePlan(
                  /*is_h2d=*/false, probe_host,
                  /*host_byte_strides=*/std::nullopt, probe_dev),
              nullptr);
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> unchunked_d2h_lit,
                         chunked_h2d_buf->ToLiteral().Await());
    EXPECT_TRUE(LiteralTestUtil::Equal(mix_src, *unchunked_d2h_lit));

    // (b) Unchunked H2D (target = 0) -> chunked D2H (2 MiB chunks).
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> unchunked_h2d_buf,
        client->BufferFromHostBuffer(
            mix_src.untyped_data(), mix_shape.element_type(),
            mix_shape.dimensions(), /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/nullptr, memory_space,
            /*device_layout=*/nullptr));
    ASSERT_OK(unchunked_h2d_buf->GetReadyFuture().Await());
    common_client->set_chunked_transfer_target_bytes(kTargetChunkBytes);
    EXPECT_NE(common_client->CreateChunkedTransposePlan(
                  /*is_h2d=*/false, probe_host,
                  /*host_byte_strides=*/std::nullopt, probe_dev),
              nullptr);
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> chunked_d2h_lit,
                         unchunked_h2d_buf->ToLiteral().Await());
    EXPECT_TRUE(LiteralTestUtil::Equal(mix_src, *chunked_d2h_lit));
  }

  // 2. Custom host byte strides: column-major and row-padded host buffers
  // across F32 (unpacked) and packed BF16/S8.
  constexpr int64_t kRows = 2048;
  constexpr int64_t kCols = 1536;
  constexpr int64_t kPaddedCols = kCols + 64;
  for (PrimitiveType elem_type : {F32, BF16, S8}) {
    SCOPED_TRACE(PrimitiveType_Name(elem_type));
    const int64_t elem_bytes = ShapeUtil::ByteSizeOfPrimitiveType(elem_type);
    Shape col_major_shape =
        ShapeUtil::MakeShapeWithDenseLayout(elem_type, {kRows, kCols}, {0, 1});
    ASSERT_OK_AND_ASSIGN(Literal col_major_literal,
                         MakeFakeLiteral(col_major_shape));
    Literal expected_literal =
        col_major_literal.Relayout(LayoutUtil::MakeDescendingLayout(2));

    const std::vector<int64_t> col_major_strides = {elem_bytes,
                                                    kRows * elem_bytes};
    ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Literal> dst_col_major,
        RoundTripHostBuffer(client.get(), memory_space,
                            col_major_literal.untyped_data(),
                            expected_literal.shape(), col_major_strides));
    EXPECT_TRUE(LiteralTestUtil::Equal(expected_literal, *dst_col_major));

    std::vector<uint8_t> padded_host(kRows * kPaddedCols * elem_bytes, 0x7f);
    const auto* src_row_major =
        static_cast<const uint8_t*>(expected_literal.untyped_data());
    for (int64_t r = 0; r < kRows; ++r) {
      std::memcpy(&padded_host[r * kPaddedCols * elem_bytes],
                  &src_row_major[r * kCols * elem_bytes], kCols * elem_bytes);
    }
    const std::vector<int64_t> padded_strides = {kPaddedCols * elem_bytes,
                                                 elem_bytes};
    ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Literal> dst_padded,
        RoundTripHostBuffer(client.get(), memory_space, padded_host.data(),
                            expected_literal.shape(), padded_strides));
    EXPECT_TRUE(LiteralTestUtil::Equal(expected_literal, *dst_padded));

    // Also verify `CreateChunkedTransposePlan` -> `ExecuteChunk` directly on a
    // packed tiled device layout (`T(8,128)` for F32, `T(8,128)(2,1)` for BF16,
    // `T(32,128)(4,1)` for S8).
    Shape strided_device_shape = expected_literal.shape();
    const int64_t pf = 4 / elem_bytes;
    TileVector* strided_tiles =
        strided_device_shape.mutable_layout()->mutable_tiles();
    strided_tiles->assign({Tile({8 * pf, 128})});
    if (pf > 1) {
      strided_tiles->push_back(Tile({pf, 1}));
    }
    const size_t strided_dev_bytes = ShapeUtil::ArraySize(strided_device_shape);
    auto run_h2d_chunks =
        [&](const void* src, std::optional<absl::Span<int64_t const>> strides) {
          std::shared_ptr<TransposePlan> plan =
              common_client->CreateChunkedTransposePlan(
                  /*is_h2d=*/true, expected_literal.shape(), strides,
                  strided_device_shape);
          CHECK_NE(plan, nullptr);
          std::vector<uint8_t> out(strided_dev_bytes, 0xAB);
          for (int i = 0; i < plan->Parallelism(); ++i) {
            plan->ExecuteChunk(i, src,
                               out.data() + plan->OutputChunkOffsetBytes(i),
                               /*input_is_global=*/true,
                               /*output_is_global=*/false);
          }
          return out;
        };
    const std::vector<uint8_t> ref_dev = run_h2d_chunks(
        expected_literal.untyped_data(), /*strides=*/std::nullopt);
    EXPECT_EQ(
        run_h2d_chunks(col_major_literal.untyped_data(), col_major_strides),
        ref_dev);
    EXPECT_EQ(run_h2d_chunks(padded_host.data(), padded_strides), ref_dev);
  }

  // 3. 3D and 4D shapes exceeding 2 MiB: host-only byte-for-byte comparison of
  // chunked ExecuteChunk output against Execute and
  // CommonPjRtClient::Linearize across TPU layouts (including partial tiles),
  // plus device round-trips.
  struct TiledLayoutCase {
    Shape shape;
    std::vector<Tile> tiles;
    bool run_device_round_trip = true;
  };
  const std::vector<TiledLayoutCase> layout_cases = {
      // T(8,128) with partial minor tile.
      {ShapeUtil::MakeShape(F32, {4, 512, 1025}), {Tile({8, 128})}},
      // T(8,128) with partial 2nd-minor and minor tiles ({4, 18, 130, 200}).
      {ShapeUtil::MakeShape(F32, {4, 18, 130, 200}), {Tile({8, 128})}},
      // T(8,128)(2,1) with partial minor tile.
      {ShapeUtil::MakeShape(BF16, {4, 16, 128, 257}),
       {Tile({8, 128}), Tile({2, 1})}},
      // T(8,128)(2,1) with partial 2nd-minor and minor tiles ({4, 18, 130,
      // 200}).
      {ShapeUtil::MakeShape(BF16, {4, 18, 130, 200}),
       {Tile({8, 128}), Tile({2, 1})}},
      // T(32,128)(4,1)
      {ShapeUtil::MakeShape(S8, {4, 16, 128, 513}),
       {Tile({32, 128}), Tile({4, 1})},
       /*run_device_round_trip=*/false},
      // Non-default minor_to_major device layouts.
      {ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 512, 1025}, {1, 2, 0}),
       {Tile({8, 128})}},
      {ShapeUtil::MakeShapeWithDenseLayout(BF16, {4, 16, 129, 256},
                                           {2, 3, 0, 1}),
       {Tile({8, 128}), Tile({2, 1})}},
  };

  int partial_tile_cases = 0;
  for (const TiledLayoutCase& tc : layout_cases) {
    Shape host_shape =
        ShapeUtil::MakeShape(tc.shape.element_type(), tc.shape.dimensions());
    const Layout* device_layout =
        tc.shape.layout() != host_shape.layout() ? &tc.shape.layout() : nullptr;
    ASSERT_OK_AND_ASSIGN(Shape device_shape,
                         common_client->MakeDefaultShapeForMemorySpace(
                             memory_space, host_shape, device_layout));
    device_shape.mutable_layout()->mutable_tiles()->assign(tc.tiles.begin(),
                                                           tc.tiles.end());
    device_shape.mutable_layout()->set_element_size_in_bits(0);
    SCOPED_TRACE(device_shape.ToString(true));

    std::shared_ptr<TransposePlan> lin_plan =
        common_client->CreateChunkedTransposePlan(
            /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
            device_shape);
    ASSERT_NE(lin_plan, nullptr);
    ASSERT_OK_AND_ASSIGN(Literal src_literal, MakeFakeLiteral(host_shape));
    const int num_chunks = lin_plan->Parallelism();
    EXPECT_GT(num_chunks, 1);
    const size_t array_bytes = ShapeUtil::ArraySize(device_shape);
    EXPECT_EQ(lin_plan->OutputChunkOffsetBytes(num_chunks - 1) +
                  lin_plan->OutputChunkSizeBytes(num_chunks - 1),
              array_bytes);

    std::vector<uint8_t> actual(array_bytes, 0xAB);
    if (lin_plan->InputNumElems() < lin_plan->OutputNumElems()) {
      ++partial_tile_cases;
    }
    for (int i = 0; i < num_chunks; ++i) {
      uint8_t* slot = actual.data() + lin_plan->OutputChunkOffsetBytes(i);
      lin_plan->ExecuteChunk(i, src_literal.untyped_data(), slot,
                             /*input_is_global=*/true,
                             /*output_is_global=*/false);
    }
    std::vector<uint8_t> expected_plan(array_bytes, 0xCD);
    lin_plan->Execute(src_literal.untyped_data(), expected_plan.data());
    EXPECT_EQ(actual, expected_plan);

    if (IsTpuId(common_client->platform_id())) {
      struct alignas(64) Aligned64 {
        uint8_t bytes[64];
      };
      std::vector<Aligned64> expected_lin(
          (array_bytes + sizeof(Aligned64) - 1) / sizeof(Aligned64));
      uint8_t* expected_ptr = expected_lin[0].bytes;
      std::memset(expected_ptr, 0xCD, array_bytes);
      ASSERT_OK(common_client->Linearize(
          absl::MakeSpan(expected_ptr, array_bytes), src_literal.untyped_data(),
          /*byte_strides=*/{}, device_shape, /*dynamic_sizes=*/{},
          memory_space));
      EXPECT_EQ(absl::MakeConstSpan(actual).first(array_bytes),
                absl::MakeConstSpan(expected_ptr, array_bytes));
    }

    std::shared_ptr<TransposePlan> delin_plan =
        common_client->CreateChunkedTransposePlan(
            /*is_h2d=*/false, host_shape, /*host_byte_strides=*/std::nullopt,
            device_shape);
    ASSERT_NE(delin_plan, nullptr);
    const int delin_chunks = delin_plan->Parallelism();
    EXPECT_GT(delin_chunks, 1);
    EXPECT_EQ(delin_plan->InputChunkOffsetBytes(delin_chunks - 1) +
                  delin_plan->InputChunkSizeBytes(delin_chunks - 1),
              array_bytes);
    ASSERT_OK_AND_ASSIGN(Literal delin_literal, Literal::Make(host_shape));
    for (int i = 0; i < delin_chunks; ++i) {
      delin_plan->ExecuteChunk(
          i, actual.data() + delin_plan->InputChunkOffsetBytes(i),
          delin_literal.untyped_data(),
          /*input_is_global=*/false, /*output_is_global=*/true);
    }
    EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, delin_literal));

    if (tc.run_device_round_trip) {
      for (PjRtClient::HostBufferSemantics semantics :
           {PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            PjRtClient::HostBufferSemantics::
                kImmutableUntilTransferCompletes}) {
        ASSERT_OK_AND_ASSIGN(
            std::shared_ptr<Literal> dst_literal,
            RoundTripHostBuffer(client.get(), memory_space,
                                src_literal.untyped_data(), host_shape,
                                /*byte_strides=*/std::nullopt, semantics,
                                device_layout));
        EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, *dst_literal));
      }
    }
  }
  EXPECT_GE(partial_tile_cases, 4);

  // 4. Fallback conditions: <= 2 MiB tensor, unaligned metadata prefix, rank-1
  // shape with 2D tile, non-128 minor tile, and invalid layout fields (plus
  // unaligned sublane dim accepted on H2D).
  auto make_bf16_tiled = [&](const Shape& logical,
                             const Layout* layout = nullptr) {
    absl::StatusOr<Shape> dev = common_client->MakeDefaultShapeForMemorySpace(
        memory_space, logical, layout);
    CHECK_OK(dev.status());
    if (dev->layout().tiles().empty()) {
      dev->mutable_layout()->mutable_tiles()->assign(
          {Tile({8, 128}), Tile({2, 1})});
    }
    return *std::move(dev);
  };
  Shape small_host_shape = ShapeUtil::MakeShape(BF16, {256, 4096});  // 2 MiB
  EXPECT_EQ(common_client->CreateChunkedTransposePlan(
                /*is_h2d=*/true, small_host_shape,
                /*host_byte_strides=*/std::nullopt,
                make_bf16_tiled(small_host_shape)),
            nullptr);

  Shape unaligned_sublane = ShapeUtil::MakeShapeWithDenseLayout(
      BF16, {2, 16, 128, 257}, {2, 3, 0, 1});
  Shape host_shape = ShapeUtil::MakeShape(BF16, {2, 16, 128, 257});
  EXPECT_NE(common_client->CreateChunkedTransposePlan(
                /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
                make_bf16_tiled(host_shape, &unaligned_sublane.layout())),
            nullptr);

  Shape valid_device_shape = make_bf16_tiled(host_shape);
  auto plan_for_device_shape = [&](auto mutate_fn) {
    Shape s = valid_device_shape;
    mutate_fn(s);
    return common_client->CreateChunkedTransposePlan(
        /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt, s);
  };
  EXPECT_NE(
      plan_for_device_shape([](Shape& s) { s.set_dynamic_dimension(0, true); }),
      nullptr);
  EXPECT_NE(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->set_dynamic_shape_metadata_prefix_bytes(1024);
            }),
            nullptr);
  // Unaligned prefix falls back cleanly to nullptr.
  EXPECT_EQ(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->set_dynamic_shape_metadata_prefix_bytes(32);
            }),
            nullptr);
  EXPECT_NE(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->set_tail_padding_alignment_in_elements(256);
            }),
            nullptr);
  EXPECT_EQ(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->add_split_configs(SplitConfig(0, {1}));
            }),
            nullptr);
  EXPECT_NE(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->mutable_tiles()->assign(
                  {Tile({8, 32}), Tile({2, 1})});
            }),
            nullptr);
  EXPECT_NE(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->mutable_tiles()->assign(
                  {Tile({8, 128}), Tile({2, 1}), Tile({1, 1})});
            }),
            nullptr);
  EXPECT_NE(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->mutable_tiles()->assign(
                  {Tile({8, 128}), Tile({2, 2})});
            }),
            nullptr);
  EXPECT_NE(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->mutable_tiles()->assign(
                  {Tile({Tile::kMatchDimension, 128})});
            }),
            nullptr);
  EXPECT_NE(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->mutable_tiles()->assign({Tile({8, 128})});
            }),
            nullptr);
  EXPECT_NE(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->mutable_tiles()->assign(
                  {Tile({8, 128}), Tile({4, 1})});
            }),
            nullptr);
  EXPECT_EQ(plan_for_device_shape([](Shape& s) {
              s.mutable_layout()->mutable_tiles()->assign({Tile({8, 128})});
              s.mutable_layout()->set_element_size_in_bits(32);
            }),
            nullptr);

  Shape rank1_host = ShapeUtil::MakeShape(F32, {1024 * 1024});
  Shape rank1_device = rank1_host;
  rank1_device.mutable_layout()->mutable_tiles()->assign({Tile({8, 128})});
  EXPECT_NE(common_client->CreateChunkedTransposePlan(
                /*is_h2d=*/true, rank1_host, /*host_byte_strides=*/std::nullopt,
                rank1_device),
            nullptr);

  Shape tiled_host_shape = host_shape;
  tiled_host_shape.mutable_layout()->mutable_tiles()->assign({Tile({8, 128})});
  for (bool is_h2d : {true, false}) {
    EXPECT_EQ(common_client->CreateChunkedTransposePlan(
                  is_h2d, tiled_host_shape,
                  /*host_byte_strides=*/std::nullopt, valid_device_shape),
              nullptr);
  }

  Shape mismatched_host_shape = ShapeUtil::MakeShape(F32, {2, 16, 128, 257});
  EXPECT_EQ(common_client->CreateChunkedTransposePlan(
                /*is_h2d=*/false, mismatched_host_shape,
                /*host_byte_strides=*/std::nullopt, valid_device_shape),
            nullptr);

  Shape no_layout_host = host_shape;
  no_layout_host.clear_layout();
  EXPECT_EQ(common_client->CreateChunkedTransposePlan(
                /*is_h2d=*/true, no_layout_host,
                /*host_byte_strides=*/std::nullopt, valid_device_shape),
            nullptr);

  if (IsTpuId(common_client->platform_id())) {
    Shape aligned_dma_device = valid_device_shape;
    aligned_dma_device.mutable_layout()->mutable_tiles()->assign(
        {Tile({2, 128}), Tile({2, 1})});
    EXPECT_NE(common_client->CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host_shape,
                  /*host_byte_strides=*/std::nullopt, aligned_dma_device),
              nullptr);
    Shape unaligned_dma_host = ShapeUtil::MakeShape(BF16, {2, 15, 126, 257});
    Shape unaligned_dma_device =
        make_bf16_tiled(unaligned_dma_host, &unaligned_dma_host.layout());
    unaligned_dma_device.mutable_layout()->mutable_tiles()->assign(
        {Tile({2, 128}), Tile({2, 1})});
    std::shared_ptr<TransposePlan> aligned_split_plan =
        common_client->CreateChunkedTransposePlan(
            /*is_h2d=*/true, unaligned_dma_host,
            /*host_byte_strides=*/std::nullopt, unaligned_dma_device);
    ASSERT_NE(aligned_split_plan, nullptr);
    EXPECT_EQ(aligned_split_plan->Parallelism(), 2);
    for (int c = 0; c < aligned_split_plan->Parallelism(); ++c) {
      EXPECT_EQ(aligned_split_plan->OutputChunkOffsetBytes(c) % 1024, 0);
      EXPECT_EQ(aligned_split_plan->OutputChunkSizeBytes(c) % 1024, 0);
    }
  }

  ASSERT_OK_AND_ASSIGN(Literal src_literal, MakeFakeLiteral(host_shape));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> dst_literal,
      RoundTripHostBuffer(
          client.get(), memory_space, src_literal.untyped_data(), host_shape,
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          &unaligned_sublane.layout()));
  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, *dst_literal));
}

TEST(PjRtClientTest, ChunkedMultiPlaneRoundTrip) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  auto* common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  if (common_client == nullptr || !IsTpuId(common_client->platform_id())) {
    GTEST_SKIP() << "Requires TPU CommonPjRtClient.";
  }
  ASSERT_FALSE(client->addressable_devices().empty());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  const int64_t prev_chunk_bytes =
      common_client->chunked_transfer_target_bytes();
  common_client->set_chunked_transfer_target_bytes(2LL << 20);
  absl::Cleanup restore_chunk_bytes = [&] {
    common_client->set_chunked_transfer_target_bytes(prev_chunk_bytes);
  };

  for (PrimitiveType type : {S64, C64, F64, C128}) {
    SCOPED_TRACE(PrimitiveType_Name(type));
    Shape wide_shape = ShapeUtil::MakeShape(type, {8, 8, 65, 257});
    ASSERT_OK_AND_ASSIGN(Shape wide_device_shape,
                         common_client->MakeDefaultShapeForMemorySpace(
                             memory_space, wide_shape, /*layout=*/nullptr));
    const int expected_planes = type == C128 ? 4 : 2;
    for (bool is_h2d : {true, false}) {
      std::shared_ptr<TransposePlan> wide_plan =
          common_client->CreateChunkedTransposePlan(
              is_h2d, wide_shape, /*host_byte_strides=*/std::nullopt,
              wide_device_shape);
      ASSERT_NE(wide_plan, nullptr);
      EXPECT_EQ(wide_plan->NumChunkPlanes(), expected_planes);
    }
    ASSERT_OK_AND_ASSIGN(Literal wide_src, MakeFakeLiteral(wide_shape));
    ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Literal> wide_dst,
        RoundTripHostBuffer(
            client.get(), memory_space, wide_src.untyped_data(), wide_shape,
            /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall));
    if (type == F64 || type == C128) {
      EXPECT_TRUE(LiteralTestUtil::Near(wide_src, *wide_dst, ErrorSpec(1e-12)));
    } else {
      EXPECT_TRUE(LiteralTestUtil::Equal(wide_src, *wide_dst));
    }
    if (type == S64) {
      if (absl::StatusOr<PjRtMemorySpace*> swap_space =
              client->addressable_devices()[0]->memory_space_by_kind(
                  SwapMemorySpace::kKind);
          swap_space.ok()) {
        ASSERT_OK_AND_ASSIGN(
            std::shared_ptr<Literal> swap_dst,
            RoundTripHostBuffer(
                client.get(), *swap_space, wide_src.untyped_data(), wide_shape,
                /*byte_strides=*/std::nullopt,
                PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall));
        EXPECT_TRUE(LiteralTestUtil::Equal(wide_src, *swap_dst));
      }
    }
  }
}

TEST(PjRtClientTest, ChunkedDynamicShapeRoundTrip) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  auto* common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  if (common_client == nullptr || !IsTpuId(common_client->platform_id())) {
    GTEST_SKIP() << "Requires TPU CommonPjRtClient.";
  }
  ASSERT_FALSE(client->addressable_devices().empty());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  const int64_t prev_chunk_bytes =
      common_client->chunked_transfer_target_bytes();
  common_client->set_chunked_transfer_target_bytes(2LL << 20);
  absl::Cleanup restore_chunk_bytes = [&] {
    common_client->set_chunked_transfer_target_bytes(prev_chunk_bytes);
  };

  // Shrunk major and non-major dynamic dims across single-plane and
  // multi-plane types.
  for (PrimitiveType type : {F32, BF16, C128}) {
    for (int dyn_dim : {0, 1}) {
      SCOPED_TRACE(PrimitiveType_Name(type));
      SCOPED_TRACE(dyn_dim);
      Shape dyn_shape = ShapeUtil::MakeShape(type, {16, 16, 65, 257});
      dyn_shape.set_dynamic_dimension(dyn_dim, true);
      ASSERT_OK_AND_ASSIGN(Shape dyn_device_shape,
                           common_client->MakeDefaultShapeForMemorySpace(
                               memory_space, dyn_shape, /*layout=*/nullptr));
      EXPECT_NE(common_client->CreateChunkedTransposePlan(
                    /*is_h2d=*/true,
                    ShapeUtil::MakeShape(type, dyn_shape.dimensions()),
                    /*host_byte_strides=*/std::nullopt, dyn_device_shape),
                nullptr);
      ASSERT_OK_AND_ASSIGN(Literal dyn_src, MakeFakeLiteral(dyn_shape));
      dyn_src.SetDynamicSize(dyn_dim, 10);
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<PjRtBuffer> dyn_buf,
          client->BufferFromHostLiteral(dyn_src, memory_space));
      ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dyn_dst,
                           dyn_buf->ToLiteral().Await());
      if (type == C128) {
        EXPECT_TRUE(LiteralTestUtil::Near(dyn_src.ToStatic(), *dyn_dst,
                                          ErrorSpec(1e-12)));
      } else {
        EXPECT_TRUE(LiteralTestUtil::Equal(dyn_src.ToStatic(), *dyn_dst));
      }
    }
  }
  // Shrunk 2nd-minor dynamic dimension to 3 (changes compact tile from
  // T(8,128) to T(4,128) on TPU while staying >2 MiB for chunked transfer).
  {
    Shape dyn_2d = ShapeUtil::MakeShape(F32, {16, 262145});
    dyn_2d.set_dynamic_dimension(0, true);
    ASSERT_OK_AND_ASSIGN(Literal dyn_src, MakeFakeLiteral(dyn_2d));
    dyn_src.SetDynamicSize(0, 3);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dyn_buf,
                         client->BufferFromHostLiteral(dyn_src, memory_space));
    ASSERT_OK_AND_ASSIGN(Shape logical_shape,
                         dyn_buf->logical_on_device_shape());
    EXPECT_NE(logical_shape.layout().tiles(),
              dyn_buf->on_device_shape().layout().tiles());
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dyn_dst,
                         dyn_buf->ToLiteral().Await());
    EXPECT_TRUE(LiteralTestUtil::Equal(dyn_src.ToStatic(), *dyn_dst));
  }
  for (int64_t dyn_size : {1, 0}) {
    Shape shrunk_f64 = ShapeUtil::MakeShape(F64, {4, 4, 65, 257});
    shrunk_f64.set_dynamic_dimension(0, true);
    ASSERT_OK_AND_ASSIGN(Literal dyn_src, MakeFakeLiteral(shrunk_f64));
    dyn_src.SetDynamicSize(0, dyn_size);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dyn_buf,
                         client->BufferFromHostLiteral(dyn_src, memory_space));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dyn_dst,
                         dyn_buf->ToLiteral().Await());
    EXPECT_TRUE(
        LiteralTestUtil::Near(dyn_src.ToStatic(), *dyn_dst, ErrorSpec(1e-12)));
  }
  // Verify TPU compacted multi-plane dynamic layout across H2D -> Execute ->
  // D2H on a >2 MiB shrunk F64 tensor.
  {
    constexpr absl::string_view kProgram = R"(
      HloModule dynamic_f64_add
      ENTRY main {
        p0 = f64[<=8, 129, 257] parameter(0)
        ROOT out = f64[<=8, 129, 257] add(p0, p0)
      })";
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseAndReturnUnverifiedModule(kProgram, {}));
    XlaComputation xla_computation(hlo_module->ToProto());
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                         client->CompileAndLoad(xla_computation, {}));
    Shape dyn_f64 = ShapeUtil::MakeShape(F64, {8, 129, 257});
    dyn_f64.set_dynamic_dimension(0, true);
    ASSERT_OK_AND_ASSIGN(Literal dyn_src, MakeFakeLiteral(dyn_f64));
    dyn_src.SetDynamicSize(0, 6);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dyn_buf,
                         client->BufferFromHostLiteral(dyn_src, memory_space));
    ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> outputs,
        executable->Execute({{dyn_buf.get()}}, /*options=*/{}));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dyn_dst,
                         outputs[0][0]->ToLiteral().Await());
    Literal expected = dyn_src.ToStatic();
    for (double& v : expected.data<double>()) {
      v += v;
    }
    EXPECT_TRUE(LiteralTestUtil::Near(expected, *dyn_dst, ErrorSpec(1e-12)));
  }
  if (absl::StatusOr<PjRtMemorySpace*> swap_space =
          client->addressable_devices()[0]->memory_space_by_kind(
              SwapMemorySpace::kKind);
      swap_space.ok()) {
    Shape swap_dyn_shape = ShapeUtil::MakeShape(F32, {16, 16, 65, 257});
    swap_dyn_shape.set_dynamic_dimension(0, true);
    ASSERT_OK_AND_ASSIGN(Literal swap_dyn_src, MakeFakeLiteral(swap_dyn_shape));
    swap_dyn_src.SetDynamicSize(0, 10);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> swap_dyn_buf,
        client->BufferFromHostLiteral(swap_dyn_src, *swap_space));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> swap_dyn_dst,
                         swap_dyn_buf->ToLiteral().Await());
    EXPECT_TRUE(LiteralTestUtil::Equal(swap_dyn_src.ToStatic(), *swap_dyn_dst));
  }
}

TEST(PjRtClientTest, ShrunkDynamicShapeZeroFillsBoundedTail) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  auto* common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  if (common_client == nullptr || !IsTpuId(common_client->platform_id())) {
    GTEST_SKIP() << "Requires TPU CommonPjRtClient.";
  }
  ASSERT_FALSE(client->addressable_devices().empty());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  const int64_t prev_chunk_bytes =
      common_client->chunked_transfer_target_bytes();
  common_client->set_chunked_transfer_target_bytes(4096);
  absl::Cleanup restore_chunk_bytes = [&] {
    common_client->set_chunked_transfer_target_bytes(prev_chunk_bytes);
  };

  Shape dyn_shape = ShapeUtil::MakeShape(F32, {48, 128});
  dyn_shape.set_dynamic_dimension(0, true);
  ASSERT_OK_AND_ASSIGN(Shape dev_shape,
                       common_client->MakeDefaultShapeForMemorySpace(
                           memory_space, dyn_shape, /*layout=*/nullptr));
  const int64_t prefix_bytes =
      dev_shape.layout().dynamic_shape_metadata_prefix_bytes();
  const size_t total_bytes = prefix_bytes + ShapeUtil::ArraySize(dev_shape);
  ASSERT_OK_AND_ASSIGN(Literal src, MakeFakeLiteral(dyn_shape));
  struct alignas(64) Aligned64 {
    uint8_t bytes[64];
  };
  for (uint32_t dyn_size : {0u, 3u, 17u}) {
    SCOPED_TRACE(dyn_size);
    Shape runtime_shape = dev_shape;
    runtime_shape.set_dimensions(0, dyn_size);
    runtime_shape.clear_dynamic_dimensions();
    ASSERT_OK_AND_ASSIGN(
        runtime_shape, common_client->UpdateLayoutForDynamicShapes(
                           memory_space->kind_id(), std::move(runtime_shape)));
    const size_t runtime_bytes =
        prefix_bytes + ShapeUtil::ArraySize(runtime_shape);
    ASSERT_LT(runtime_bytes, total_bytes);

    std::vector<Aligned64> storage((total_bytes + sizeof(Aligned64) - 1) /
                                   sizeof(Aligned64));
    absl::Span<uint8_t> dest(storage[0].bytes, total_bytes);
    absl::c_fill(dest, 0xAB);
    ASSERT_OK(common_client->Linearize(dest, src.untyped_data(),
                                       /*byte_strides=*/{}, dev_shape,
                                       {dyn_size, 128u}, memory_space));
    EXPECT_TRUE(absl::c_all_of(dest.subspan(runtime_bytes),
                               [](uint8_t b) { return b == 0; }));

    src.SetDynamicSize(0, dyn_size);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buf,
                         client->BufferFromHostLiteral(src, memory_space));
    std::vector<uint8_t> tail(total_bytes - runtime_bytes, 0xAB);
    ASSERT_OK(
        buf->CopyRawToHost(tail.data(), runtime_bytes, tail.size()).Await());
    EXPECT_TRUE(absl::c_all_of(tail, [](uint8_t b) { return b == 0; }));
  }
}

TEST(PjRtClientTest, ChunkedTailPaddingRoundTrip) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  auto* common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  if (common_client == nullptr || !IsTpuId(common_client->platform_id())) {
    GTEST_SKIP() << "Requires TPU CommonPjRtClient.";
  }
  ASSERT_FALSE(client->addressable_devices().empty());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  const int64_t prev_chunk_bytes =
      common_client->chunked_transfer_target_bytes();
  common_client->set_chunked_transfer_target_bytes(2LL << 20);
  absl::Cleanup restore_chunk_bytes = [&] {
    common_client->set_chunked_transfer_target_bytes(prev_chunk_bytes);
  };

  // 9 MiB tiled (5 chunks, > kMaxStages) padded to 10 MiB (> 8 MiB swap
  // slab), exercising tail-padding zeroing on both HBM and multi-slab swap.
  Shape tail_shape = ShapeUtil::MakeShape(BF16, {6, 16, 128, 257});
  ASSERT_OK_AND_ASSIGN(Shape default_device_shape,
                       common_client->MakeDefaultShapeForMemorySpace(
                           memory_space, tail_shape, /*layout=*/nullptr));
  Layout tail_layout = default_device_shape.layout();
  tail_layout.set_tail_padding_alignment_in_elements(1024 * 1024);
  ASSERT_OK_AND_ASSIGN(Literal tail_src, MakeFakeLiteral(tail_shape));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> tail_buf,
      client->BufferFromHostBuffer(
          tail_src.untyped_data(), tail_shape.element_type(),
          tail_shape.dimensions(), /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space, &tail_layout));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> tail_dst,
                       tail_buf->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(tail_src, *tail_dst));
  Shape untail_shape = tail_buf->on_device_shape();
  untail_shape.mutable_layout()->set_tail_padding_alignment_in_elements(1);
  const int64_t tiled_bytes = ShapeUtil::ArraySize(untail_shape);
  const int64_t padded_bytes =
      ShapeUtil::ArraySize(tail_buf->on_device_shape());
  ASSERT_GT(padded_bytes, tiled_bytes);
  std::vector<uint8_t> tail_bytes(padded_bytes - tiled_bytes, 0xAB);
  ASSERT_OK(
      tail_buf->CopyRawToHost(tail_bytes.data(), tiled_bytes, tail_bytes.size())
          .Await());
  EXPECT_TRUE(absl::c_all_of(tail_bytes, [](uint8_t b) { return b == 0; }));

  if (absl::StatusOr<PjRtMemorySpace*> swap_space =
          client->addressable_devices()[0]->memory_space_by_kind(
              SwapMemorySpace::kKind);
      swap_space.ok()) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> swap_tail_buf,
        client->BufferFromHostBuffer(
            tail_src.untyped_data(), tail_shape.element_type(),
            tail_shape.dimensions(), /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/nullptr, *swap_space, &tail_layout));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> swap_tail_dst,
                         swap_tail_buf->ToLiteral().Await());
    EXPECT_TRUE(LiteralTestUtil::Equal(tail_src, *swap_tail_dst));
    std::fill(tail_bytes.begin(), tail_bytes.end(), 0xAB);
    ASSERT_OK(
        swap_tail_buf
            ->CopyRawToHost(tail_bytes.data(), tiled_bytes, tail_bytes.size())
            .Await());
    EXPECT_TRUE(absl::c_all_of(tail_bytes, [](uint8_t b) { return b == 0; }));
  }
}

class DelegatingTestMemorySpace : public PjRtMemorySpace {
 public:
  explicit DelegatingTestMemorySpace(PjRtMemorySpace* underlying)
      : underlying_(underlying) {}

  PJRT_Memory* ToCApiPtr() override { return underlying_->ToCApiPtr(); }
  PjRtClient* client() const override { return underlying_->client(); }
  absl::Span<PjRtDevice* const> devices() const override {
    return underlying_->devices();
  }
  int id() const override { return underlying_->id(); }
  absl::string_view kind() const override { return underlying_->kind(); }
  int kind_id() const override { return underlying_->kind_id(); }
  absl::string_view DebugString() const override {
    return underlying_->DebugString();
  }
  absl::string_view ToString() const override {
    return underlying_->ToString();
  }

 private:
  PjRtMemorySpace* underlying_;
};

TEST(PjRtClientTest, MemorySpaceFfiContext) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  ASSERT_FALSE(client->memory_spaces().empty());
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];

  static constexpr char kKeyA = 0;
  static constexpr char kKeyB = 0;
  auto ctx1 = std::make_shared<int>(123);
  auto ctx2 = std::make_shared<int>(456);

  EXPECT_EQ(SetFfiContext(memory_space, nullptr, ctx1).code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(GetFfiContext(nullptr, &kKeyA), nullptr);
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyA), nullptr);

  // Registering under kKeyA succeeds, is idempotent for the same object, and
  // does not collide with kKeyB.
  TF_ASSERT_OK(SetFfiContext(memory_space, &kKeyA, ctx1));
  TF_ASSERT_OK(SetFfiContext(memory_space, &kKeyA, ctx1));
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyA).get(), ctx1.get());
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyB), nullptr);

  TF_ASSERT_OK(SetFfiContext(memory_space, &kKeyB, ctx2));
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyA).get(), ctx1.get());
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyB).get(), ctx2.get());

  // Conflicting registration while ctx1 is alive fails with AlreadyExistsError.
  EXPECT_EQ(SetFfiContext(memory_space, &kKeyA, ctx2).code(),
            absl::StatusCode::kAlreadyExists);
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyA).get(), ctx1.get());

  // Conditional UnsetFfiContext ignores non-matching expected_context and
  // unregisters when expected_context matches.
  UnsetFfiContext(memory_space, &kKeyA, /*expected_context=*/ctx2.get());
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyA).get(), ctx1.get());
  UnsetFfiContext(memory_space, &kKeyA, /*expected_context=*/ctx1.get());
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyA), nullptr);

  // Automatic expiration when the shared_ptr owner is destroyed (including
  // when a custom deleter re-entrantly calls UnsetFfiContext).
  {
    std::shared_ptr<int> transient(new int(789), [memory_space](int* p) {
      UnsetFfiContext(memory_space, &kKeyA, p);
      delete p;
    });
    TF_ASSERT_OK(SetFfiContext(memory_space, &kKeyA, transient));
    EXPECT_EQ(GetFfiContext(memory_space, &kKeyA).get(), transient.get());
  }
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyA), nullptr);

  // C-API wrapper PjRtMemorySpace shares the underlying PJRT_Memory* user_data.
  DelegatingTestMemorySpace wrapper(memory_space);
  TF_ASSERT_OK(SetFfiContext(&wrapper, &kKeyA, ctx1));
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyA).get(), ctx1.get());
  EXPECT_EQ(GetFfiContext(&wrapper, &kKeyA).get(), ctx1.get());
  UnsetFfiContext(&wrapper, &kKeyA, ctx1.get());
  EXPECT_EQ(GetFfiContext(memory_space, &kKeyA), nullptr);

  // Concurrent multi-thread reader/writer stress across independent keys.
  auto* common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  if (common_client != nullptr) {
    constexpr int kNumThreads = 4;
    constexpr int kIterations = 200;
    absl::BlockingCounter done(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      common_client->async_work_runner()->Execute([&, t]() {
        for (int i = 0; i < kIterations; ++i) {
          if (t == 0) {
            auto loop_ctx = std::make_shared<int>(i);
            CHECK_OK(SetFfiContext(memory_space, &kKeyA, loop_ctx));
            std::shared_ptr<void> locked = GetFfiContext(memory_space, &kKeyA);
            CHECK_EQ(locked.get(), loop_ctx.get());
            UnsetFfiContext(memory_space, &kKeyA, loop_ctx.get());
          } else {
            std::shared_ptr<void> locked_b =
                GetFfiContext(memory_space, &kKeyB);
            CHECK_EQ(locked_b.get(), ctx2.get());
            std::shared_ptr<void> locked_a =
                GetFfiContext(memory_space, &kKeyA);
            if (locked_a != nullptr) {
              CHECK_GE(*static_cast<int*>(locked_a.get()), 0);
            }
          }
        }
        done.DecrementCount();
      });
    }
    done.Wait();
  }
  UnsetFfiContext(memory_space, &kKeyB, ctx2.get());
}

absl::StatusOr<MaybeOwningMlirModule> ParseSwapTestMlirModule(
    absl::string_view mlir_src) {
  auto context = std::make_unique<mlir::MLIRContext>();
  context->loadDialect<mlir::func::FuncDialect, mlir::mhlo::MhloDialect>();
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_src, context.get());
  if (!mlir_module) {
    return absl::InvalidArgumentError("Failed to parse MLIR module.");
  }
  return MaybeOwningMlirModule(std::move(context), std::move(mlir_module));
}

TEST(PjRtClientTest, SwapMemorySpacePropertiesAndDeviceDescription) {
  using ::testing::Contains;
  using ::testing::ElementsAre;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];
  absl::StatusOr<PjRtMemorySpace*> swap_space =
      device->memory_space_by_kind(SwapMemorySpace::kKind);
  if (!swap_space.ok()) {
    GTEST_SKIP() << "Client does not support swap memory space.";
  }
  EXPECT_EQ((*swap_space)->kind(), SwapMemorySpace::kKind);
  EXPECT_EQ((*swap_space)->kind_id(), SwapMemorySpace::kKindId);
  EXPECT_THAT((*swap_space)->devices(), ElementsAre(device));

  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_buf,
                       client->CreateUninitializedBuffer(shape, *swap_space));
  EXPECT_FALSE(swap_buf->IsOnCpu());

  absl::Span<const PjRtMemorySpaceDescription* const> descs =
      device->description().memory_spaces();
  if (!descs.empty()) {
    auto desc_it =
        absl::c_find_if(descs, [](const PjRtMemorySpaceDescription* d) {
          return d->kind() == SwapMemorySpace::kKind;
        });
    ASSERT_NE(desc_it, descs.end());
    EXPECT_EQ((*desc_it)->kind_id(), SwapMemorySpace::kKindId);
  }

  absl::StatusOr<const PjRtTopologyDescription*> topology =
      client->GetTopologyDescription();
  if (topology.ok()) {
    EXPECT_THAT((*topology)->GetMemorySpaceKindIds(),
                Contains(SwapMemorySpace::kKindId));
    EXPECT_FALSE((*topology)->IsMemorySpaceOnCpu(SwapMemorySpace::kKindId));
  }
}

TEST(PjRtClientTest, SwapMemorySpaceTransfersAcrossMemorySpacesAndDevices) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device0 = client->addressable_devices()[0];
  absl::StatusOr<PjRtMemorySpace*> swap0 =
      device0->memory_space_by_kind(SwapMemorySpace::kKind);
  if (!swap0.ok()) {
    GTEST_SKIP() << "Client does not support swap memory space.";
  }
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dev0_space,
                       device0->default_memory_space());

  // Multi-chunk (> 16 MiB) round-trip across device, swap, pinned_host, and
  // unpinned_host, including donated destination CopyToMemorySpace.
  const int64_t num_elements = (16 * 1024 * 1024 + 8192) / sizeof(int32_t);
  std::vector<int32_t> data(num_elements);
  std::iota(data.begin(), data.end(), 100);
  Literal expected = LiteralUtil::CreateR1<int32_t>(data);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dev_buf,
                       client->BufferFromHostLiteral(expected, dev0_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_buf,
                       dev_buf->CopyToMemorySpace(*swap0));
  EXPECT_EQ(swap_buf->memory_space(), *swap0);
  EXPECT_TRUE(
      Layout::Equal().IgnoreMemorySpace()(swap_buf->on_device_shape().layout(),
                                          dev_buf->on_device_shape().layout()));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_copy,
                       swap_buf->CopyToMemorySpace(*swap0));
  PjRtBuffer* current = swap_copy.get();
  std::unique_ptr<PjRtBuffer> pinned_buf;
  std::unique_ptr<PjRtBuffer> swap_from_pinned;
  if (absl::StatusOr<PjRtMemorySpace*> pinned_space =
          device0->memory_space_by_kind(PinnedHostMemorySpace::kKind);
      pinned_space.ok()) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> pinned_dst,
                         client->CreateUninitializedBuffer(
                             swap_copy->on_device_shape(), *pinned_space));
    ASSERT_OK_AND_ASSIGN(pinned_buf,
                         swap_copy->CopyToMemorySpace(pinned_dst.get()));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_dst,
                         client->CreateUninitializedBuffer(
                             pinned_buf->on_device_shape(), *swap0));
    ASSERT_OK_AND_ASSIGN(swap_from_pinned,
                         pinned_buf->CopyToMemorySpace(swap_dst.get()));
    current = swap_from_pinned.get();
  }

  if (absl::StatusOr<PjRtMemorySpace*> unpinned_space =
          device0->memory_space_by_kind(UnpinnedHostMemorySpace::kKind);
      unpinned_space.ok()) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> unpinned_buf,
                         current->CopyToMemorySpace(*unpinned_space));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_from_unpinned,
                         unpinned_buf->CopyToMemorySpace(*swap0));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> unpinned_lit,
                         swap_from_unpinned->ToLiteral().Await());
    EXPECT_EQ(*unpinned_lit, expected);
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> roundtrip_dev,
                       current->CopyToMemorySpace(dev0_space));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> actual,
                       roundtrip_dev->ToLiteral().Await());
  EXPECT_EQ(*actual, expected);

  // Zero-element buffer round-trip on swap.
  Literal empty_lit = LiteralUtil::CreateR1<int32_t>({});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> empty_swap,
                       client->BufferFromHostLiteral(empty_lit, *swap0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> empty_dev,
                       empty_swap->CopyToMemorySpace(dev0_space));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> empty_actual,
                       empty_dev->ToLiteral().Await());
  EXPECT_EQ(*empty_actual, empty_lit);

  // Cross-device swap <-> device and swap <-> swap transfers when >= 2 devices
  // are addressable.
  if (client->addressable_devices().size() >= 2) {
    PjRtDevice* device1 = client->addressable_devices()[1];
    ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dev1_space,
                         device1->default_memory_space());
    ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * swap1,
                         device1->memory_space_by_kind(SwapMemorySpace::kKind));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dev1_from_swap0,
                         swap_buf->CopyToMemorySpace(dev1_space));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap1_from_dev1,
                         dev1_from_swap0->CopyToMemorySpace(swap1));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> cross_actual,
                         swap1_from_dev1->ToLiteral().Await());
    EXPECT_EQ(*cross_actual, expected);
  }
}

TEST(PjRtClientTest, SwapMemorySpaceSupportsHostTransfersAndBufferApis) {
  using ::absl_testing::StatusIs;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];
  absl::StatusOr<PjRtMemorySpace*> swap_space =
      device->memory_space_by_kind(SwapMemorySpace::kKind);
  if (!swap_space.ok()) {
    GTEST_SKIP() << "Client does not support swap memory space.";
  }

  // Verify `kImmutableZeroCopy` does not alias caller memory (copies into
  // chunked SwapRawBuffer storage even on CPU).
  alignas(64) std::array<int32_t, 4> zero_copy_src = {10, 20, 30, 40};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> from_zero_copy,
      client->BufferFromHostBuffer(
          zero_copy_src.data(), S32, {4}, /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableZeroCopy,
          /*on_done_with_host_buffer=*/nullptr, *swap_space,
          /*device_layout=*/nullptr));
  EXPECT_OK(from_zero_copy->GetReadyFuture().Await());
  zero_copy_src[0] = 9999;
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> zero_copy_lit,
                       from_zero_copy->ToLiteral().Await());
  EXPECT_EQ(zero_copy_lit->data<int32_t>(),
            absl::MakeConstSpan({10, 20, 30, 40}));

  // Multi-chunk (> 8 MiB) `kImmutableUntilTransferCompletes` and
  // `CopyRawToHost`.
  const int64_t large_elems = (8 * 1024 * 1024 + 4096) / sizeof(int32_t);
  std::vector<int32_t> large_host(large_elems);
  std::iota(large_host.begin(), large_host.end(), 7);
  absl::Notification host_done;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> large_swap,
      client->BufferFromHostBuffer(
          large_host.data(), S32, {large_elems}, /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          [&host_done]() { host_done.Notify(); }, *swap_space,
          /*device_layout=*/nullptr));
  host_done.WaitForNotification();
  ASSERT_OK_AND_ASSIGN(int64_t on_device_bytes,
                       large_swap->GetOnDeviceSizeInBytes());
  std::vector<uint8_t> raw_bytes(on_device_bytes, 0);
  EXPECT_OK(
      large_swap->CopyRawToHost(raw_bytes.data(), /*offset=*/0, on_device_bytes)
          .Await());

  Shape small_shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> txm,
      client->CreateBuffersForAsyncHostToDevice({small_shape}, *swap_space));
  std::unique_ptr<PjRtBuffer> async_buf = txm->RetrieveBuffer(0);
  Literal async_lit = LiteralUtil::CreateR1<int32_t>({5, 6, 7, 8});
  EXPECT_OK(txm->TransferLiteralToBuffer(0, async_lit, []() {}));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> async_actual,
                       async_buf->ToLiteral().Await());
  EXPECT_EQ(*async_actual, async_lit);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> err_buf,
                       client->CreateErrorBuffer(absl::InternalError("boom"),
                                                 small_shape, *swap_space));
  EXPECT_THAT(err_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInternal));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> bitcasted,
      from_zero_copy->Bitcast(U32, {4}, /*device_layout=*/nullptr));
  EXPECT_EQ(bitcasted->memory_space(), *swap_space);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> bitcast_lit,
                       bitcasted->ToLiteral().Await());
  EXPECT_EQ(bitcast_lit->data<uint32_t>(),
            absl::MakeConstSpan({10u, 20u, 30u, 40u}));

  Shape bitcast_shape = bitcasted->on_device_shape();
  EXPECT_THAT(client->CreateAliasBuffer(bitcast_shape, *swap_space),
              StatusIs(absl::StatusCode::kInvalidArgument));

  auto [dep_promise, dep_future] = MakePromise();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> controlled,
      async_buf->DonateWithControlDependency(std::move(dep_future)));
  EXPECT_TRUE(async_buf->IsDeleted());
  EXPECT_FALSE(controlled->GetReadyFuture().IsReady());
  dep_promise.Set();
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> controlled_lit,
                       controlled->ToLiteral().Await());
  EXPECT_EQ(*controlled_lit, async_lit);
}

TEST(PjRtClientTest, SwapMemorySpaceRejectsCompilationAndExecution) {
  using ::absl_testing::StatusIs;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];
  if (!device->memory_space_by_kind(SwapMemorySpace::kKind).ok()) {
    GTEST_SKIP() << "Client does not support swap memory space.";
  }

  static constexpr char kMlirArgSwap[] = R"(
    module {
      func.func public @main(%arg0: tensor<4xi32> {mhlo.memory_kind = "swap"})
          -> tensor<4xi32> {
        return %arg0 : tensor<4xi32>
      }
    })";
  ASSERT_OK_AND_ASSIGN(MaybeOwningMlirModule arg_mod,
                       ParseSwapTestMlirModule(kMlirArgSwap));
  EXPECT_THAT(client->Compile(std::move(arg_mod), CompileOptions()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  static constexpr char kMlirOutSwap[] = R"(
    module {
      func.func public @main(%arg0: tensor<4xi32>)
          -> (tensor<4xi32> {mhlo.memory_kind = "swap"}) {
        return %arg0 : tensor<4xi32>
      }
    })";
  ASSERT_OK_AND_ASSIGN(MaybeOwningMlirModule out_mod,
                       ParseSwapTestMlirModule(kMlirOutSwap));
  EXPECT_THAT(client->CompileAndLoad(std::move(out_mod), CompileOptions()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  XlaBuilder builder("identity");
  Parameter(&builder, 0, ShapeUtil::MakeShape(S32, {4}), "x");
  ASSERT_OK_AND_ASSIGN(XlaComputation computation, builder.Build());
  CompileOptions exec_compile_opts;
  exec_compile_opts.executable_build_options.set_num_replicas(1);
  exec_compile_opts.executable_build_options.set_num_partitions(1);
  ASSERT_OK_AND_ASSIGN(DeviceAssignment device_assignment,
                       client->GetDefaultDeviceAssignment(1, 1));
  exec_compile_opts.executable_build_options.set_device_assignment(
      device_assignment);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      client->CompileAndLoad(computation, std::move(exec_compile_opts)));

  PjRtDevice* assigned_device = executable->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * assigned_swap,
      assigned_device->memory_space_by_kind(SwapMemorySpace::kKind));
  Literal lit = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_arg,
                       client->BufferFromHostLiteral(lit, assigned_swap));
  EXPECT_THAT(executable->Execute({{swap_arg.get()}}, ExecuteOptions()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(executable->ExecuteSharded({swap_arg.get()}, assigned_device,
                                         ExecuteOptions()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(executable->ExecutePortable({swap_arg.get()}, assigned_device,
                                          ExecuteOptions()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PjRtClientTest, SwapMemorySpaceRejectsUnsupportedApis) {
  using ::absl_testing::StatusIs;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];
  absl::StatusOr<PjRtMemorySpace*> swap_space =
      device->memory_space_by_kind(SwapMemorySpace::kKind);
  if (!swap_space.ok()) {
    GTEST_SKIP() << "Client does not support swap memory space.";
  }

  Shape shape = ShapeUtil::MakeShape(S32, {4});
  alignas(4096) std::array<int32_t, 4> external_data = {1, 2, 3, 4};
  EXPECT_THAT(client->CreateViewOfDeviceBuffer(external_data.data(), shape,
                                               *swap_space, []() {}),
              StatusIs(absl::StatusCode::kUnimplemented));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_buf,
                       client->CreateUninitializedBuffer(shape, *swap_space));
  EXPECT_THAT(client->UnsafeBufferPointer(swap_buf.get()),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(swap_buf->AcquireExternalReference(),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(swap_buf->ReleaseDeviceMemoryOwnership(
                  /*wait_for_operations_to_complete=*/true),
              StatusIs(absl::StatusCode::kUnimplemented));

  absl::Status remote_status;
  swap_buf->CopyToRemoteDevice(
      Future<std::string>("desc"),
      [&](absl::Status status, bool sends_were_enqueued) {
        remote_status = std::move(status);
        EXPECT_FALSE(sends_were_enqueued);
      });
  EXPECT_THAT(remote_status, StatusIs(absl::StatusCode::kUnimplemented));

  EXPECT_THAT(
      client->CrossHostSendBuffers({swap_buf.get()}, {GlobalDeviceId(1)},
                                   {CrossHostTransferKey(0)}),
      StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(PjRtClientTest, SwapMemorySpaceCopySliceAndUpdateSlice) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];
  absl::StatusOr<PjRtMemorySpace*> swap_space =
      device->memory_space_by_kind(SwapMemorySpace::kKind);
  if (!swap_space.ok()) {
    GTEST_SKIP() << "Client does not support swap memory space.";
  }

  // Use 1024-element chunks so both 1D S32 shapes share the same unpadded
  // physical layout (T(1024) on TPU, untiled on CPU and GPU).
  constexpr int64_t kTileElems = 1024;
  constexpr int64_t kTotalElems = 4 * kTileElems;
  constexpr int64_t kSliceElems = 2 * kTileElems;
  std::vector<int32_t> src_values(kTotalElems);
  std::iota(src_values.begin(), src_values.end(), 0);
  Literal src_literal = LiteralUtil::CreateR1<int32_t>(src_values);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_buf,
                       client->BufferFromHostLiteral(src_literal, *swap_space));

  // Gather tiles 0 and 2 with a 2-tile stride.
  constexpr int64_t kTileBytes = kTileElems * sizeof(int32_t);
  constexpr int64_t kTotalBytes = kTotalElems * sizeof(int32_t);
  StridedGather gather(StridedGather::Spec{
      .element_size = kTileBytes,
      .counts = {2},
      .src_byte_offset = 0,
      .src_byte_size = kTotalBytes,
      .src_byte_strides = {2 * kTileBytes},
  });
  Shape slice_shape = ShapeUtil::MakeShape(S32, {kSliceElems});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> copied_slice,
                       swap_buf->CopySlice(gather, slice_shape, *swap_space));
  EXPECT_EQ(copied_slice->memory_space(), *swap_space);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> copied_literal,
                       copied_slice->ToLiteral().Await());
  std::vector<int32_t> expected_slice(kSliceElems);
  std::copy_n(src_values.begin(), kTileElems, expected_slice.begin());
  std::copy_n(src_values.begin() + 2 * kTileElems, kTileElems,
              expected_slice.begin() + kTileElems);
  EXPECT_EQ(copied_literal->data<int32_t>(), expected_slice);

  // Scatter an updated 2-tile slice back into tiles 0 and 2 via `UpdateSlice`.
  std::vector<int32_t> patch_values(kSliceElems);
  std::iota(patch_values.begin(), patch_values.end(), 10000);
  Literal patch_literal = LiteralUtil::CreateR1<int32_t>(patch_values);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> patch_buf,
      client->BufferFromHostLiteral(patch_literal, *swap_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> updated_buf,
                       swap_buf->UpdateSlice(gather, patch_buf.get()));
  EXPECT_TRUE(swap_buf->IsDeleted());
  EXPECT_FALSE(patch_buf->IsDeleted());
  EXPECT_EQ(updated_buf->memory_space(), *swap_space);

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> updated_literal,
                       updated_buf->ToLiteral().Await());
  std::vector<int32_t> expected_updated = src_values;
  std::copy_n(patch_values.begin(), kTileElems, expected_updated.begin());
  std::copy_n(patch_values.begin() + kTileElems, kTileElems,
              expected_updated.begin() + 2 * kTileElems);
  EXPECT_EQ(updated_literal->data<int32_t>(), expected_updated);
}

class PjRtClientSwapCrossMemorySliceTest
    : public ::testing::TestWithParam<
          std::pair<absl::string_view, absl::string_view>> {};

TEST_P(PjRtClientSwapCrossMemorySliceTest, CopySlice) {
  const auto [src_kind, dst_kind] = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];
  absl::StatusOr<PjRtMemorySpace*> src_space =
      device->memory_space_by_kind(src_kind);
  absl::StatusOr<PjRtMemorySpace*> dst_space =
      device->memory_space_by_kind(dst_kind);
  if (!src_space.ok() || !dst_space.ok()) {
    GTEST_SKIP() << "Client does not support required memory spaces.";
  }

  // Use 1024-element chunks so both 1D S32 shapes share the same unpadded
  // physical layout (T(1024) on TPU, untiled on CPU and GPU).
  constexpr int64_t kTileElems = 1024;
  constexpr int64_t kTotalElems = 4 * kTileElems;
  constexpr int64_t kSliceElems = 2 * kTileElems;
  constexpr int64_t kTileBytes = kTileElems * sizeof(int32_t);
  std::vector<int32_t> src_values(kTotalElems);
  std::iota(src_values.begin(), src_values.end(), 0);
  Literal src_literal = LiteralUtil::CreateR1<int32_t>(src_values);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buf,
                       client->BufferFromHostLiteral(src_literal, *src_space));
  StridedGather::Spec spec = {
      .element_size = kTileBytes,
      .counts = {2},
      .src_byte_offset = 0,
      .src_byte_size = kTotalElems * sizeof(int32_t),
      .src_byte_strides = {2 * kTileBytes},
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> copied_slice,
      src_buf->CopySlice(StridedGather(spec),
                         ShapeUtil::MakeShape(S32, {kSliceElems}), *dst_space));

  EXPECT_EQ(copied_slice->memory_space(), *dst_space);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> copied_literal,
                       copied_slice->ToLiteral().Await());
  std::vector<int32_t> expected_slice(kSliceElems);
  std::copy_n(src_values.begin(), kTileElems, expected_slice.begin());
  std::copy_n(src_values.begin() + 2 * kTileElems, kTileElems,
              expected_slice.begin() + kTileElems);
  EXPECT_EQ(copied_literal->data<int32_t>(), expected_slice);
}

TEST_P(PjRtClientSwapCrossMemorySliceTest, UpdateSlice) {
  const auto [src_kind, dst_kind] = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];
  absl::StatusOr<PjRtMemorySpace*> slice_space =
      device->memory_space_by_kind(src_kind);
  absl::StatusOr<PjRtMemorySpace*> target_space =
      device->memory_space_by_kind(dst_kind);
  if (!slice_space.ok() || !target_space.ok()) {
    GTEST_SKIP() << "Client does not support required memory spaces.";
  }

  constexpr int64_t kTileElems = 1024;
  constexpr int64_t kTotalElems = 4 * kTileElems;
  constexpr int64_t kSliceElems = 2 * kTileElems;
  constexpr int64_t kTileBytes = kTileElems * sizeof(int32_t);
  std::vector<int32_t> target_values(kTotalElems);
  std::iota(target_values.begin(), target_values.end(), 0);
  Literal target_literal = LiteralUtil::CreateR1<int32_t>(target_values);
  std::vector<int32_t> patch_values(kSliceElems);
  std::iota(patch_values.begin(), patch_values.end(), 10000);
  Literal patch_literal = LiteralUtil::CreateR1<int32_t>(patch_values);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buf,
      client->BufferFromHostLiteral(target_literal, *target_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> patch_buf,
      client->BufferFromHostLiteral(patch_literal, *slice_space));
  StridedGather::Spec spec = {
      .element_size = kTileBytes,
      .counts = {2},
      .src_byte_offset = 0,
      .src_byte_size = kTotalElems * sizeof(int32_t),
      .src_byte_strides = {2 * kTileBytes},
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> updated_buf,
      target_buf->UpdateSlice(StridedGather(spec), patch_buf.get()));

  EXPECT_TRUE(target_buf->IsDeleted());
  EXPECT_FALSE(patch_buf->IsDeleted());
  EXPECT_EQ(updated_buf->memory_space(), *target_space);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> updated_literal,
                       updated_buf->ToLiteral().Await());
  std::vector<int32_t> expected_updated = target_values;
  std::copy_n(patch_values.begin(), kTileElems, expected_updated.begin());
  std::copy_n(patch_values.begin() + kTileElems, kTileElems,
              expected_updated.begin() + 2 * kTileElems);
  EXPECT_EQ(updated_literal->data<int32_t>(), expected_updated);
}

INSTANTIATE_TEST_SUITE_P(
    PinnedHostAndSwap, PjRtClientSwapCrossMemorySliceTest,
    ::testing::Values(
        std::make_pair(PinnedHostMemorySpace::kKind, SwapMemorySpace::kKind),
        std::make_pair(SwapMemorySpace::kKind, PinnedHostMemorySpace::kKind)),
    [](const ::testing::TestParamInfo<
        PjRtClientSwapCrossMemorySliceTest::ParamType>& info) {
      return std::string(info.param.first) + "_to_" +
             std::string(info.param.second);
    });

absl::StatusOr<PjRtMemorySpace*> ResolveTestMemorySpace(
    PjRtDevice* device, absl::string_view kind) {
  if (kind == "default") {
    return device->default_memory_space();
  }
  return device->memory_space_by_kind(kind);
}

class PjRtClientFailedReaderMemorySpaceTest
    : public ::testing::TestWithParam<
          std::pair<absl::string_view, absl::string_view>> {};

TEST_P(PjRtClientFailedReaderMemorySpaceTest,
       CopyToMemorySpaceDonatedDstIgnoresPendingFailedReader) {
  const auto [src_kind, dst_kind] = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];
  absl::StatusOr<PjRtMemorySpace*> src_space =
      ResolveTestMemorySpace(device, src_kind);
  absl::StatusOr<PjRtMemorySpace*> dst_space =
      ResolveTestMemorySpace(device, dst_kind);
  if (!src_space.ok() || !dst_space.ok()) {
    GTEST_SKIP() << "Client does not support required memory spaces.";
  }
  ExpectDonatedCopyIgnoresPendingFailedReader(*client, *src_space, *dst_space);
}

TEST_P(PjRtClientFailedReaderMemorySpaceTest,
       UpdateSliceIgnoresPendingFailedReader) {
  const auto [src_kind, dst_kind] = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];
  absl::StatusOr<PjRtMemorySpace*> slice_space =
      ResolveTestMemorySpace(device, src_kind);
  absl::StatusOr<PjRtMemorySpace*> target_space =
      ResolveTestMemorySpace(device, dst_kind);
  if (!slice_space.ok() || !target_space.ok()) {
    GTEST_SKIP() << "Client does not support required memory spaces.";
  }

  constexpr int64_t kTileElems = 1024;
  constexpr int64_t kTotalElems = 2 * kTileElems;
  constexpr int64_t kTileBytes = kTileElems * sizeof(int32_t);
  std::vector<int32_t> target_values(kTotalElems, 1);
  std::vector<int32_t> patch_values(kTileElems, 42);
  const Literal target_literal = LiteralUtil::CreateR1<int32_t>(target_values);
  const Literal patch_literal = LiteralUtil::CreateR1<int32_t>(patch_values);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buf,
      client->BufferFromHostLiteral(target_literal, *target_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> patch_buf,
      client->BufferFromHostLiteral(patch_literal, *slice_space));
  ASSERT_OK(target_buf->GetReadyFuture().Await());
  ASSERT_OK(patch_buf->GetReadyFuture().Await());

  auto [dst_promise, dst_future] = MakePromise<void*>();
  Future<> d2h_future = target_buf->CopyRawToHostFuture(
      std::move(dst_future), /*offset=*/0, /*transfer_size=*/kTileBytes);

  StridedGather::Spec spec = {
      .element_size = kTileBytes,
      .counts = {1},
      .src_byte_offset = kTileBytes,
      .src_byte_size = kTotalElems * sizeof(int32_t),
      .src_byte_strides = {kTileBytes},
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> updated_buf,
      target_buf->UpdateSlice(StridedGather(spec), patch_buf.get()));
  EXPECT_FALSE(updated_buf->GetReadyFuture().IsReady());

  dst_promise.Set(absl::CancelledError("d2h cancelled"));
  EXPECT_THAT(d2h_future.Await(), StatusIs(absl::StatusCode::kCancelled));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> updated_literal,
                       updated_buf->ToLiteral().Await());
  std::vector<int32_t> expected = target_values;
  std::copy_n(patch_values.begin(), kTileElems, expected.begin() + kTileElems);
  EXPECT_EQ(updated_literal->data<int32_t>(), expected);
}

INSTANTIATE_TEST_SUITE_P(
    MemorySpaces, PjRtClientFailedReaderMemorySpaceTest,
    ::testing::Values(
        std::make_pair(absl::string_view("default"), SwapMemorySpace::kKind),
        std::make_pair(SwapMemorySpace::kKind, absl::string_view("default")),
        std::make_pair(SwapMemorySpace::kKind, PinnedHostMemorySpace::kKind)),
    [](const ::testing::TestParamInfo<
        PjRtClientFailedReaderMemorySpaceTest::ParamType>& info) {
      return std::string(info.param.first) + "_to_" +
             std::string(info.param.second);
    });

struct PrefixDynamicLayoutTestCase {
  std::string name;
  bool expect_prefix_on_param;
  Shape input_shape;
  bool expect_ok;
};

Shape MakePrefixDynamicTestShape(bool dynamic_dim0, int64_t dim0,
                                 absl::Span<const int64_t> minor_to_major,
                                 int64_t prefix_bytes = 0,
                                 std::optional<Tile> tile = std::nullopt) {
  Shape s = ShapeUtil::MakeShapeWithDenseLayout(
      F32, {dim0, 128}, minor_to_major,
      tile ? std::vector<Tile>{*tile} : std::vector<Tile>{});
  if (dynamic_dim0) {
    s.set_dynamic_dimension(0, true);
  }
  if (prefix_bytes != 0) {
    s.mutable_layout()->set_dynamic_shape_metadata_prefix_bytes(prefix_bytes);
  }
  return s;
}

class PrefixDynamicLayoutTest
    : public ::testing::TestWithParam<PrefixDynamicLayoutTestCase> {};

TEST_P(PrefixDynamicLayoutTest, Compatibility) {
  const PrefixDynamicLayoutTestCase& test_case = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  if (!IsTpuId(client->platform_id())) {
    GTEST_SKIP() << "Requires TPU client for prefix dynamic shapes.";
  }
  ASSERT_FALSE(client->addressable_devices().empty());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  constexpr absl::string_view kPrefixedHlo = R"hlo(
    HloModule dynamic_prefixed
    ENTRY main {
      p0 = f32[<=16,128]{1,0} parameter(0)
      d0 = s32[] parameter(1)
      ROOT out = s32[] add(d0, d0)
    }
  )hlo";
  constexpr absl::string_view kUnprefixedPadRealToStaticHlo = R"hlo(
    HloModule pad_real_to_static
    ENTRY main {
      p0 = f32[<=16,128]{1,0} parameter(0)
      d0 = s32[] parameter(1)
      d1 = s32[] constant(128)
      padded = f32[16,128]{1,0} custom-call(p0, d0, d1),
          custom_call_target="PadRealToStatic"
      static_rows = s32[] constant(16)
      ROOT out = f32[16,128]{1,0} set-dimension-size(padded, static_rows),
          dimensions={0}
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(test_case.expect_prefix_on_param
                                         ? kPrefixedHlo
                                         : kUnprefixedPadRealToStaticHlo,
                                     {}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> exec,
                       client->CompileAndLoad(XlaComputation(module->ToProto()),
                                              CompileOptions{}));
  ASSERT_OK_AND_ASSIGN(std::vector<std::shared_ptr<const PjRtLayout>> layouts,
                       exec->GetParameterLayouts());
  ASSERT_EQ(layouts.size(), 2);
  if (test_case.expect_prefix_on_param) {
    ASSERT_GT(layouts[0]->xla_layout().dynamic_shape_metadata_prefix_bytes(),
              0);
  } else {
    ASSERT_EQ(layouts[0]->xla_layout().dynamic_shape_metadata_prefix_bytes(),
              0);
  }

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> input_buf,
      client->CreateUninitializedBuffer(test_case.input_shape, memory_space));
  int32_t size_4 = 4;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> size_4_buf,
      client->BufferFromHostBuffer(
          &size_4, S32, {}, /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));

  auto results =
      exec->Execute({{input_buf.get(), size_4_buf.get()}}, ExecuteOptions{});
  if (test_case.expect_ok) {
    ASSERT_OK(results.status());
    ASSERT_OK((*results)[0][0]->GetReadyFuture().Await());
  } else {
    EXPECT_THAT(results.status(),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                         ::testing::HasSubstr("layout")));
  }
}

INSTANTIATE_TEST_SUITE_P(
    PrefixDynamicLayout, PrefixDynamicLayoutTest,
    ::testing::Values(
        PrefixDynamicLayoutTestCase{
            "MatchingPrefixedDynamic",
            /*expect_prefix_on_param=*/true,
            MakePrefixDynamicTestShape(/*dynamic_dim0=*/true, 16, {1, 0}),
            /*expect_ok=*/true},
        // Static M(0) with T(4,128) into M(1024) T(8,128) dynamic parameter
        // covers both prefix compatibility and tile-ignoring equality.
        PrefixDynamicLayoutTestCase{
            "UnprefixedStaticForPrefixedDynamic",
            /*expect_prefix_on_param=*/true,
            MakePrefixDynamicTestShape(/*dynamic_dim0=*/false, 4, {1, 0}),
            /*expect_ok=*/true},
        // Prefixed dynamic buffer (bound 32 > 16) into M(0) PadRealToStatic
        // parameter strips the prefix and keeps runtime bounds checks external.
        PrefixDynamicLayoutTestCase{
            "PrefixedDynamicForUnprefixedPadRealToStatic",
            /*expect_prefix_on_param=*/false,
            MakePrefixDynamicTestShape(/*dynamic_dim0=*/true, 32, {1, 0}),
            /*expect_ok=*/true},
        // Prefixed static buffers are not sliced by PrepareArguments.
        PrefixDynamicLayoutTestCase{
            "RejectsPrefixedStaticForUnprefixedDynamic",
            /*expect_prefix_on_param=*/false,
            MakePrefixDynamicTestShape(/*dynamic_dim0=*/false, 4, {1, 0}, 1024,
                                       Tile({8, 128})),
            /*expect_ok=*/false},
        PrefixDynamicLayoutTestCase{
            "RejectsMismatchedPrefixedStaticForPrefixedDynamic",
            /*expect_prefix_on_param=*/true,
            MakePrefixDynamicTestShape(/*dynamic_dim0=*/false, 4, {1, 0}, 512,
                                       Tile({8, 128})),
            /*expect_ok=*/false},
        // Non-prefix layout mismatches are still rejected.
        PrefixDynamicLayoutTestCase{
            "RejectsMinorToMajorMismatchOnStaticInput",
            /*expect_prefix_on_param=*/true,
            MakePrefixDynamicTestShape(/*dynamic_dim0=*/false, 4, {0, 1}),
            /*expect_ok=*/false},
        PrefixDynamicLayoutTestCase{
            "RejectsMinorToMajorMismatchOnDynamicInput",
            /*expect_prefix_on_param=*/false,
            MakePrefixDynamicTestShape(/*dynamic_dim0=*/true, 16, {0, 1}),
            /*expect_ok=*/false}),
    [](const ::testing::TestParamInfo<PrefixDynamicLayoutTestCase>& info) {
      return info.param.name;
    });

TEST(PjRtClientTest, CopySliceWithDynamicMetadataPrefixReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  if (!IsTpuId(client->platform_id())) {
    GTEST_SKIP() << "Requires TPU client for prefix dynamic shapes.";
  }
  ASSERT_FALSE(client->addressable_devices().empty());
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * pinned_space,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           PinnedHostMemorySpace::kKind));
  // Both static shapes occupy 8192 bytes and share layout {1,0:T(8,128)},
  // differing only in the 4096-byte dynamic shape metadata prefix.
  Shape unprefixed_shape = MakePrefixDynamicTestShape(
      /*dynamic_dim0=*/false, 16, {1, 0}, /*prefix_bytes=*/0, Tile({8, 128}));
  Shape prefixed_shape = MakePrefixDynamicTestShape(
      /*dynamic_dim0=*/false, 8, {1, 0}, /*prefix_bytes=*/4096, Tile({8, 128}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> unprefixed_buf,
      client->CreateUninitializedBuffer(unprefixed_shape, pinned_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> prefixed_buf,
      client->CreateUninitializedBuffer(prefixed_shape, pinned_space));
  constexpr int64_t kBufferBytes = 16 * 128 * sizeof(float);
  StridedGather::Spec spec = {
      .element_size = kBufferBytes,
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = kBufferBytes,
      .src_byte_strides = {kBufferBytes},
  };

  EXPECT_THAT(unprefixed_buf->CopySlice(StridedGather(spec), prefixed_shape,
                                        pinned_space),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("dynamic shape metadata prefix")));
  EXPECT_THAT(prefixed_buf->CopySlice(StridedGather(spec), unprefixed_shape,
                                      pinned_space),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("dynamic shape metadata prefix")));
}

TEST(PjRtClientTest,
     UpdateSliceWithDynamicMetadataPrefixReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetClient());
  if (!IsTpuId(client->platform_id())) {
    GTEST_SKIP() << "Requires TPU client for prefix dynamic shapes.";
  }
  ASSERT_FALSE(client->addressable_devices().empty());
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * pinned_space,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           PinnedHostMemorySpace::kKind));
  // Both static shapes occupy 8192 bytes and share layout {1,0:T(8,128)},
  // differing only in the 4096-byte dynamic shape metadata prefix.
  Shape unprefixed_shape = MakePrefixDynamicTestShape(
      /*dynamic_dim0=*/false, 16, {1, 0}, /*prefix_bytes=*/0, Tile({8, 128}));
  Shape prefixed_shape = MakePrefixDynamicTestShape(
      /*dynamic_dim0=*/false, 8, {1, 0}, /*prefix_bytes=*/4096, Tile({8, 128}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> unprefixed_buf,
      client->CreateUninitializedBuffer(unprefixed_shape, pinned_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> prefixed_buf,
      client->CreateUninitializedBuffer(prefixed_shape, pinned_space));
  constexpr int64_t kBufferBytes = 16 * 128 * sizeof(float);
  StridedGather::Spec spec = {
      .element_size = kBufferBytes,
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = kBufferBytes,
      .src_byte_strides = {kBufferBytes},
  };

  EXPECT_THAT(
      unprefixed_buf->UpdateSlice(StridedGather(spec), prefixed_buf.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("dynamic shape metadata prefix")));
  EXPECT_FALSE(unprefixed_buf->IsDeleted());
  EXPECT_THAT(
      prefixed_buf->UpdateSlice(StridedGather(spec), unprefixed_buf.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("dynamic shape metadata prefix")));
  EXPECT_FALSE(prefixed_buf->IsDeleted());
}

}  // namespace
}  // namespace xla
