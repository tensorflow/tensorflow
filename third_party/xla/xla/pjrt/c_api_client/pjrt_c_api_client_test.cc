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
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/types/span.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "stablehlo/dialect/Version.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/ffi/ffi.h"
#include "xla/ffi/ffi_api.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_cpu_internal.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_api.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::Pair;
using ::testing::VariantWith;

namespace xla {
namespace {

static void SetUpCpuPjRtApi() {
  std::string device_type = "cpu";
  auto status = ::pjrt::PjrtApi(device_type);
  if (!status.ok()) {
    TF_ASSERT_OK(
        pjrt::SetPjrtApi(device_type, ::pjrt::cpu_plugin::GetCpuPjrtApi()));
  }
}

TEST(PjRtCApiClientTest, FulfillAliasBuffer) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  std::vector<int32_t> data{1, 2, 3, 4, 5, 6};
  Shape shape = ShapeUtil::MakeShape(S32, {2, 3});
  ASSERT_OK_AND_ASSIGN(
      auto alias_buffer,
      client->CreateAliasBuffer(shape, client->memory_spaces()[0]));

  // Create a buffer from host data.
  ASSERT_OK_AND_ASSIGN(
      auto param,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  // Define a simple "add one" kernel.
  XlaBuilder builder("add_one");
  auto input = Parameter(&builder, 0, shape, "input");
  auto one = ConstantR0<int32_t>(&builder, 1);
  auto add = Add(input, one);
  auto computation = builder.Build(add).value();

  // Compile and load the executable.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, CompileOptions()));

  // Execute the kernel.
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
      executable->Execute({{param.get()}}, ExecuteOptions()));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);
  std::unique_ptr<PjRtBuffer>& result_buffer = results[0][0];

  // Wait for the result buffer to be ready.
  TF_ASSERT_OK(result_buffer->GetReadyFuture().Await());

  // Fulfill the alias buffer with the result of the add one kernel.
  ASSERT_NE(alias_buffer.second, nullptr);
  TF_ASSERT_OK(std::move(alias_buffer.second)(result_buffer.get()));
  ASSERT_OK_AND_ASSIGN(auto alias_literal,
                       alias_buffer.first->ToLiteral().Await());

  // Expected result: data + 1
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR2<int32_t>({{2, 3, 4}, {5, 6, 7}}), *alias_literal));
}

TEST(PjRtCApiClientTest, CreateErrorBuffer) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  absl::Status error = absl::InternalError("Test Error");
  error.SetPayload("test_key", absl::Cord("test_payload_value"));
  Shape shape = ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 3}, {0, 1});
  Layout default_layout = LayoutUtil::MakeDescendingLayout(2);
  Layout custom_layout = LayoutUtil::MakeAscendingLayout(2);

  ASSERT_OK_AND_ASSIGN(
      auto error_buffer,
      client->CreateErrorBuffer(error, shape, client->memory_spaces()[0]));

  absl::Status awaited_status = error_buffer->GetReadyFuture().Await();
  EXPECT_TRUE(absl::IsInternal(awaited_status));
  EXPECT_THAT(awaited_status.message(), HasSubstr("Test Error"));
  EXPECT_EQ(awaited_status.GetPayload("test_key"),
            absl::Cord("test_payload_value"));
  EXPECT_EQ(error_buffer->layout()->xla_layout(), default_layout);

  ASSERT_OK_AND_ASSIGN(
      auto custom_layout_error_buffer,
      client->CreateErrorBuffer(error, shape, client->memory_spaces()[0],
                                &custom_layout));
  EXPECT_EQ(custom_layout_error_buffer->layout()->xla_layout(), custom_layout);

  Layout invalid_layout = LayoutUtil::MakeLayout({0});
  EXPECT_THAT(client->CreateErrorBuffer(
                  error, shape, client->memory_spaces()[0], &invalid_layout),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(
      client->CreateErrorBuffer(error, ShapeUtil::MakeTupleShape({shape}),
                                client->memory_spaces()[0]),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  Shape token_shape = ShapeUtil::MakeTokenShape();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> token_error_buffer,
                       client->CreateErrorBuffer(error, token_shape,
                                                 client->memory_spaces()[0]));
  EXPECT_EQ(token_error_buffer->on_device_shape(), token_shape);
  EXPECT_THAT(token_error_buffer->GetReadyFuture().Await(),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("Test Error")));
  EXPECT_THAT(
      client->CreateErrorBuffer(error, token_shape, client->memory_spaces()[0],
                                &custom_layout),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PjRtCApiClientTest, ConcurrentGetReadyFuture) {
  const PJRT_Api* c_api = ::pjrt::cpu_plugin::GetCpuPjrtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       WrapClientAroundCApi(c_api));

  constexpr int kNumThreads = 4;
  tsl::thread::ThreadPool thread_pool(
      tsl::Env::Default(), "GetReadyWithConcurrentUsage", kNumThreads);

  std::vector<int32_t> data{1, 2, 3, 4, 5, 6};
  Shape shape = ShapeUtil::MakeShape(S32, {2, 3});

  // Create a buffer from host data.
  ASSERT_OK_AND_ASSIGN(
      auto param,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  // Define a simple "add one" kernel.
  XlaBuilder builder("add_one");
  auto input = Parameter(&builder, 0, shape, "input");
  auto one = ConstantR0<int32_t>(&builder, 1);
  auto add = Add(input, one);
  auto computation = builder.Build(add).value();

  // Compile and load the executable.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, CompileOptions()));
  for (size_t i = 0; i < 100; ++i) {
    ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
        executable->Execute({{param.get()}}, ExecuteOptions()));
    auto buffer = std::move(results[0][0]);

    absl::BlockingCounter blocking_counter(kNumThreads);
    for (size_t j = 0; j < kNumThreads; ++j) {
      thread_pool.Schedule([&, buffer = buffer.get()]() {
        TF_EXPECT_OK(buffer->GetReadyFuture().Await());
        blocking_counter.DecrementCount();
      });
    }
    blocking_counter.Wait();
  }
}

TEST(PjRtCApiClientTest, ConcurrentAcquireExternalReference) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  std::vector<int32_t> data{1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));
  ASSERT_OK(buffer->GetReadyFuture().Await());

  constexpr int kNumThreads = 8;
  constexpr int kNumIterations = 1000;
  tsl::thread::ThreadPool thread_pool(
      tsl::Env::Default(), "ConcurrentAcquireExternalReference", kNumThreads);

  absl::BlockingCounter blocking_counter(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    thread_pool.Schedule([&]() {
      for (int j = 0; j < kNumIterations; ++j) {
        if (absl::StatusOr<std::unique_ptr<PjRtBuffer::ExternalReference>> ref =
                buffer->AcquireExternalReference();
            ref.ok()) {
          EXPECT_NE((*ref)->OpaqueDeviceMemoryDataPointer(), nullptr);
        } else {
          EXPECT_OK(ref);
        }
      }
      blocking_counter.DecrementCount();
    });
  }
  blocking_counter.Wait();
}

TEST(PjRtCApiClientTest, GetReadyFutureDeletedBuffer) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  std::vector<int32_t> data{1};
  Shape shape = ShapeUtil::MakeShape(S32, {});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  buffer->Delete();
  EXPECT_TRUE(buffer->IsDeleted());

  auto future = buffer->GetReadyFuture();
  EXPECT_THAT(future.Await(), StatusIs(absl::StatusCode::kInvalidArgument,
                                       HasSubstr("deleted or donated")));
}

TEST(PjRtCApiClientTest, IsDynamicDimension) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  // Prepare input buffer and executable.
  std::vector<int32_t> data0{1, 2, 3, 4, 5, 6};
  Shape shape0 = ShapeUtil::MakeShape(S32, {2, 3});
  ASSERT_OK_AND_ASSIGN(
      auto param0,
      client->BufferFromHostBuffer(
          data0.data(), shape0.element_type(), shape0.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));
  std::vector<int32_t> data1{2};
  Shape shape1 = ShapeUtil::MakeShape(S32, {});
  ASSERT_OK_AND_ASSIGN(
      auto param1,
      client->BufferFromHostBuffer(
          data1.data(), shape1.element_type(), shape1.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));
  XlaBuilder builder("DynamicReshape");
  auto inp_0 = Parameter(&builder, 0, shape0, "input0");
  auto inp_1 = Parameter(&builder, 1, shape1, "input1");
  std::vector<bool> dims_are_dynamic = {false, true};
  auto reshaped =
      DynamicReshape(inp_0, {inp_1, inp_1}, {2, 3}, dims_are_dynamic);
  auto computation = builder.Build(reshaped).value();
  std::unique_ptr<PjRtLoadedExecutable> executable =
      client->CompileAndLoad(computation, CompileOptions()).value();
  ExecuteOptions execute_options;
  execute_options.non_donatable_input_indices = {0};
  std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results =
      executable->Execute({{param0.get(), param1.get()}}, execute_options)
          .value();
  ASSERT_EQ(results[0].size(), 1);
  auto* result_buffer = results[0][0].get();

  auto is_dynamic_dimension = result_buffer->is_dynamic_dimension();

  EXPECT_THAT(is_dynamic_dimension,
              ::testing::ElementsAreArray(dims_are_dynamic));
  EXPECT_EQ(result_buffer->on_device_shape(),
            ShapeUtil::MakeShape(S32, {2, 3}, {false, true}));
  EXPECT_EQ(*result_buffer->logical_on_device_shape(),
            ShapeUtil::MakeShape(S32, {2, 2}, {false, true}));
}

TEST(PjRtCApiClientTest, DynamicShapesPipeline) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  // Computation 1: static F32[15] -> dynamic F32[<=15] (runtime size = input1)
  Shape shape0 = ShapeUtil::MakeShape(F32, {15});
  Shape shape1 = ShapeUtil::MakeShape(S32, {});

  XlaBuilder builder1("Module1");
  auto inp_0 = Parameter(&builder1, 0, shape0, "input0");
  auto inp_1 = Parameter(&builder1, 1, shape1, "input1");
  std::vector<bool> dims_are_dynamic1 = {true};
  auto reshaped = DynamicReshape(inp_0, {inp_1}, {15}, dims_are_dynamic1);
  ASSERT_OK_AND_ASSIGN(auto computation1, builder1.Build(reshaped));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable1,
                       client->CompileAndLoad(computation1, CompileOptions()));

  // Computation 2: dynamic F32[<=10] -> dynamic F32[<=10] (Identity)
  Shape shape_expected = ShapeUtil::MakeShape(F32, {10}, {true});
  XlaBuilder builder2("Module2");
  auto inp_m2 = Parameter(&builder2, 0, shape_expected, "input");
  ASSERT_OK_AND_ASSIGN(auto computation2, builder2.Build(inp_m2));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable2,
                       client->CompileAndLoad(computation2, CompileOptions()));

  // 1. Prepare input buffer (static F32[15], all 1.0f)
  std::vector<float> input_data(15, 1.0f);
  ASSERT_OK_AND_ASSIGN(
      auto param0,
      client->BufferFromHostBuffer(
          input_data.data(), shape0.element_type(), shape0.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  // 2. Prepare dynamic size (we want the runtime size to be 4)
  int32_t dynamic_size = 4;
  ASSERT_OK_AND_ASSIGN(
      auto param1,
      client->BufferFromHostBuffer(
          &dynamic_size, shape1.element_type(), shape1.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  // 3. Run Computation 1 -> returns dynamic buffer (runtime size 4, bound 15)
  ASSERT_OK_AND_ASSIGN(
      auto results1,
      executable1->Execute({{param0.get(), param1.get()}}, ExecuteOptions()));
  ASSERT_EQ(results1[0].size(), 1);
  auto* dynamic_buffer = results1[0][0].get();

  // Since we are on CPU (kSuffix), this must be REJECTED by
  // CheckBufferCompatibilities.
  auto status2 = executable2->Execute({{dynamic_buffer}}, ExecuteOptions());
  EXPECT_THAT(status2.status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("E0102: RuntimeProgramInputMismatch")));
}

TEST(PjRtCApiClientTest, OnDeviceShape) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  std::vector<int32_t> data{1, 2, 3, 4, 5, 6};
  for (PrimitiveType t : {F32, F16, S8, BF16}) {
    Shape shape = ShapeUtil::MakeShape(t, {3, 2});
    ASSERT_OK_AND_ASSIGN(
        auto buffer,
        client->BufferFromHostBuffer(
            data.data(), shape.element_type(), shape.dimensions(),
            /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
            client->memory_spaces()[0], /*device_layout=*/nullptr));
    EXPECT_EQ(buffer->on_device_shape(), shape);
    EXPECT_EQ(*buffer->logical_on_device_shape(), shape);
  }
}

TEST(PjRtCApiClientTest, ClientPlatformIdAndName) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  EXPECT_EQ(client->platform_name(), xla::CpuName());
  EXPECT_EQ(client->platform_id(), xla::CpuId());
}

TEST(PjRtCApiClientTest, TopologyPlatformIdAndName) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());

  ASSERT_NE(topology, nullptr);
  EXPECT_EQ(topology->platform_name(), xla::CpuName());
  EXPECT_EQ(topology->platform_id(), xla::CpuId());
}

// Regression test: the client and its topology must report the same
// platform_version. A mismatch causes cross-compilation to skip the real
// backend, which can lead to timeouts and hangs.
TEST(PjRtCApiClientTest, ClientAndTopologyPlatformVersionMatch) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());
  ASSERT_NE(topology, nullptr);

  EXPECT_EQ(client->platform_version(), topology->platform_version());
}

TEST(PjRtCApiClientTest, TopologyGetDefaultLayout) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());
  ASSERT_NE(topology, nullptr);

  std::vector<int64_t> dims = {2, 3, 4};
  ASSERT_OK_AND_ASSIGN(Layout layout,
                       topology->GetDefaultLayout(PrimitiveType::F32, dims));

  Layout expected_layout = LayoutUtil::MakeDescendingLayout(dims.size());
  EXPECT_EQ(layout, expected_layout);
}

TEST(PjRtCApiClientTest, TopologyFingerprint) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());

  ASSERT_NE(topology, nullptr);
  ASSERT_OK_AND_ASSIGN(uint64_t fingerprint, topology->Fingerprint());
  EXPECT_NE(fingerprint, 0);
}

TEST(PjRtCApiClientTest, NonEmptyExecutableFingerprint) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  Shape shape = ShapeUtil::MakeShapeWithType<float>({4});
  XlaBuilder builder("sum");
  auto inp_0 = Parameter(&builder, 0, shape, "input0");
  auto inp_1 = Parameter(&builder, 1, shape, "input1");
  auto sum = Add(inp_0, inp_1);
  builder.SetUpAlias({}, 0, {});
  auto computation = builder.Build(sum).value();
  std::unique_ptr<PjRtLoadedExecutable> executable =
      client->CompileAndLoad(computation, CompileOptions()).value();

  PjRtCApiClient* c_client = dynamic_cast<PjRtCApiClient*>(client.get());
  ASSERT_NE(c_client, nullptr);
  if (c_client->pjrt_c_api()->pjrt_api_version.minor_version >= 58) {
    EXPECT_TRUE(executable->FingerprintExecutable().ok());
  } else if (c_client->pjrt_c_api()->pjrt_api_version.minor_version >= 35) {
    EXPECT_FALSE(executable->FingerprintExecutable().ok());
  } else {
    // TODO(yeounoh): To be removed after 01/20/2024.
    EXPECT_EQ(executable->FingerprintExecutable().status().code(),
              absl::StatusCode::kUnimplemented);
  }
}

TEST(PjRtCApiClientTest, GetCompileOptions) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  Shape shape = ShapeUtil::MakeShapeWithType<float>({4});
  XlaBuilder builder("sum");
  auto inp_0 = Parameter(&builder, 0, shape, "input0");
  auto inp_1 = Parameter(&builder, 1, shape, "input1");
  auto sum = Add(inp_0, inp_1);
  builder.SetUpAlias({}, 0, {});
  auto computation = builder.Build(sum).value();

  CompileOptions options;
  options.compile_portable_executable = !options.compile_portable_executable;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, options));

  ASSERT_OK_AND_ASSIGN(CompileOptions retrieved_options,
                       executable->GetCompileOptions());
  EXPECT_EQ(retrieved_options.compile_portable_executable,
            options.compile_portable_executable);
}

TEST(PjRtCApiClientTest, CreateBuffersForAsyncHostToDeviceWithShape) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  xla::Shape host_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::F32, /*dimensions=*/{2, 2, 2},
      /*minor_to_major=*/{1, 0, 2});
  std::vector<xla::Shape> host_shapes = {host_shape};
  auto status_or_transfer_manager = client->CreateBuffersForAsyncHostToDevice(
      absl::MakeSpan(host_shapes), client->memory_spaces()[0]);
  EXPECT_TRUE(status_or_transfer_manager.ok())
      << status_or_transfer_manager.status();
}

TEST(PjRtClientTest, CreateViewAndCopyToDeviceAsyncExternalCpuOnly) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  ASSERT_GT(client->addressable_devices().size(), 1);
  alignas(cpu::MinAlign()) std::array<int32_t, 4> data;
  data.fill(0);
  auto* data_ptr = data.data();
  Shape shape = ShapeUtil::MakeShape(S32, {4});

  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->CreateViewOfDeviceBuffer(
          data_ptr, shape, client->memory_spaces()[0],
          /*on_delete_callback=*/[data = std::move(data)]() mutable {
            (void)data;
          }));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> result,
                       buffer->CopyToMemorySpace(client->memory_spaces()[1]));
  buffer.reset();
  ASSERT_TRUE(result);
  ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());

  std::vector<int32_t> expected(4, 0);
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(PjRtClientTest, CreateViewOfDeviceBufferMutabilityCpuOnly) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  static constexpr char kProgram[] = R"(
HloModule DonateView, input_output_alias={ {}: (0, {}, may-alias) }

ENTRY DonateView() -> f32[2, 2] {
  %param = f32[2, 2] parameter(0)
  %one = f32[] constant(1.0)
  %one_bcast = f32[2, 2] broadcast(%one), dimensions={}
  ROOT %result = f32[2, 2] add(%param, %one_bcast)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(xla_computation, {}));

  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  Literal expected = LiteralUtil::CreateR2<float>({{2.0f, 3.0f}, {4.0f, 5.0f}});

  // Default (is_mutable=false) does not mutate caller memory on donation.
  alignas(cpu::MinAlign()) std::array<float, 4> immutable_data = {1.0f, 2.0f,
                                                                  3.0f, 4.0f};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> immutable_buffer,
      client->CreateViewOfDeviceBuffer(immutable_data.data(), shape,
                                       client->memory_spaces()[0],
                                       /*on_delete_callback=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> immutable_result,
      executable->Execute({{immutable_buffer.get()}}, /*options=*/{}));
  ASSERT_EQ(immutable_result.size(), 1);
  ASSERT_EQ(immutable_result[0].size(), 1);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> immutable_literal,
                       immutable_result[0][0]->ToLiteral().Await());
  EXPECT_EQ(*immutable_literal, expected);
  EXPECT_THAT(immutable_data, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));

  // Explicit is_mutable=true mutates caller memory in place on donation.
  alignas(cpu::MinAlign()) std::array<float, 4> mutable_data = {1.0f, 2.0f,
                                                                3.0f, 4.0f};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> mutable_buffer,
      client->CreateViewOfDeviceBuffer(
          mutable_data.data(), shape, client->memory_spaces()[0],
          /*on_delete_callback=*/nullptr, /*stream=*/std::nullopt,
          /*is_mutable=*/true));
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> mutable_result,
      executable->Execute({{mutable_buffer.get()}}, /*options=*/{}));
  ASSERT_EQ(mutable_result.size(), 1);
  ASSERT_EQ(mutable_result[0].size(), 1);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> mutable_literal,
                       mutable_result[0][0]->ToLiteral().Await());
  EXPECT_EQ(*mutable_literal, expected);
  EXPECT_THAT(mutable_data, ElementsAre(2.0f, 3.0f, 4.0f, 5.0f));
}

TEST(PjRtClientTest, CompileUsesStableHloVersion) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(const PJRT_Api* c_api, pjrt::PjrtApi("cpu"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  static auto PJRT_Client_Compile_Orig = c_api->PJRT_Client_Compile;
  constexpr char kProgram[] = "func.func @main() {return}";
  auto context = std::make_unique<mlir::MLIRContext>();
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModuleString(kProgram, *context));
  const_cast<PJRT_Api*>(c_api)->PJRT_Client_Compile =
      [](PJRT_Client_Compile_Args* args) -> PJRT_Error* {
    mlir::vhlo::Version version = mlir::vhlo::Version::getCurrentVersion();
    std::string version_string = absl::StrFormat(
        "%d.%d.%d", version.getMajor(), version.getMinor(), version.getPatch());
    // MLIR doesn't have any functionality for retrieving the producer of
    // bytecode files, so just scan the raw string.
    EXPECT_TRUE(llvm::StringRef(args->program->code, args->program->code_size)
                    .contains(version_string));
    return PJRT_Client_Compile_Orig(args);
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      client->CompileAndLoad(
          MaybeOwningMlirModule(std::move(context), std::move(module)),
          CompileOptions()));
  const_cast<PJRT_Api*>(c_api)->PJRT_Client_Compile = PJRT_Client_Compile_Orig;
}

TEST(PjRtClientTest, CompilerCompileWithoutClientUsesStableHloVersion) {
  const PJRT_Api* c_api = ::pjrt::cpu_plugin::GetCpuPjrtApi();
  ASSERT_NE(c_api, nullptr);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       WrapClientAroundCApi(c_api));
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());
  ASSERT_NE(topology, nullptr);
  PJRT_Api custom_c_api = *c_api;
  custom_c_api.PJRT_Compile = [](PJRT_Compile_Args* args) -> PJRT_Error* {
    mlir::vhlo::Version version = mlir::vhlo::Version::getCurrentVersion();
    std::string version_string = absl::StrFormat(
        "%d.%d.%d", version.getMajor(), version.getMinor(), version.getPatch());
    EXPECT_TRUE(llvm::StringRef(args->program->code, args->program->code_size)
                    .contains(version_string));
    return ::pjrt::cpu_plugin::GetCpuPjrtApi()->PJRT_Compile(args);
  };
  PjRtCApiCompiler compiler(&custom_c_api);
  constexpr char kProgram[] = "func.func @main() {return}";
  auto context = std::make_unique<mlir::MLIRContext>();
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModuleString(kProgram, *context));
  ASSERT_OK_AND_ASSIGN(
      PjRtExecutableRef executable,
      compiler.Compile(
          CompileOptions(),
          MaybeOwningMlirModule(std::move(context), std::move(module)),
          *topology, /*client=*/nullptr));
  EXPECT_NE(executable, nullptr);
}

TEST(PjRtClientTest,
     CompilerAsPhaseCompilerReturnsNullptrWithoutCallbacksOrExtension) {
  // No callbacks registered for phased compilation, so exercises that path.
  const PJRT_Api* c_api = ::pjrt::cpu_plugin::GetCpuPjrtApi();
  ASSERT_NE(c_api, nullptr);

  {
    PjRtCApiCompiler compiler(c_api);
    EXPECT_EQ(compiler.AsPhaseCompiler(), nullptr);
    const PjRtCApiCompiler& const_compiler = compiler;
    EXPECT_EQ(const_compiler.AsPhaseCompiler(), nullptr);
  }

  // Try a client with no extensions at all.
  PJRT_Api c_api_no_extension = *c_api;
  c_api_no_extension.extension_start = nullptr;

  {
    PjRtCApiCompiler compiler(&c_api_no_extension);
    EXPECT_EQ(compiler.AsPhaseCompiler(), nullptr);
    const PjRtCApiCompiler& const_compiler = compiler;
    EXPECT_EQ(const_compiler.AsPhaseCompiler(), nullptr);
  }

  // Test a totally null compiler.
  PjRtCApiCompiler null_compiler(nullptr);
  EXPECT_EQ(null_compiler.AsPhaseCompiler(), nullptr);
}

TEST(PjRtClientTest, CompileWorksInplace) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  constexpr char kProgram[] = "func.func @main() {return}";
  auto context = std::make_unique<mlir::MLIRContext>();
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModuleString(kProgram, *context));
  CompileOptions options;
  options.allow_in_place_mlir_modification = true;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      client->CompileAndLoad(
          MaybeOwningMlirModule(std::move(context), std::move(module)),
          options));
  EXPECT_NE(executable.get(), nullptr);
}

TEST(PjRtClientTest, CompileMlirModule) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  constexpr char kProgram[] = "func.func @main() {return}";
  auto context = std::make_unique<mlir::MLIRContext>();
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModuleString(kProgram, *context));
  CompileOptions options;
  ASSERT_OK_AND_ASSIGN(PjRtExecutableRef executable,
                       client->Compile(MaybeOwningMlirModule(std::move(context),
                                                             std::move(module)),
                                       options));
  EXPECT_NE(executable.get(), nullptr);
}

TEST(PjRtClientTest, CompileXlaComputation) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  XlaBuilder builder("add_one");
  auto input = Parameter(&builder, 0, shape, "input");
  auto one = ConstantR0<int32_t>(&builder, 1);
  auto add = Add(input, one);
  ASSERT_OK_AND_ASSIGN(XlaComputation computation, builder.Build(add));

  CompileOptions options;
  ASSERT_OK_AND_ASSIGN(PjRtExecutableRef executable,
                       client->Compile(computation, options));
  EXPECT_NE(executable.get(), nullptr);
}

TEST(PjRtCApiClientTest, LoadExecutable) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  constexpr char kProgram[] = "func.func @main() {return}";
  auto context = std::make_unique<mlir::MLIRContext>();
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModuleString(kProgram, *context));
  CompileOptions options;
  ASSERT_OK_AND_ASSIGN(PjRtExecutableRef executable,
                       client->Compile(MaybeOwningMlirModule(std::move(context),
                                                             std::move(module)),
                                       options));
  ASSERT_NE(executable.get(), nullptr);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> loaded_executable,
                       client->Load(std::move(executable), LoadOptions{}));
  ASSERT_NE(loaded_executable.get(), nullptr);

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
      loaded_executable->Execute(/*argument_handles=*/{{}}, ExecuteOptions()));
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].size(), 0);
}

TEST(PjRtCApiClientTest, LoadSameExecutableTwice) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  constexpr char kProgram[] = "func.func @main() {return}";
  auto context = std::make_unique<mlir::MLIRContext>();
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModuleString(kProgram, *context));
  CompileOptions options;
  ASSERT_OK_AND_ASSIGN(const PjRtExecutableRef executable,
                       client->Compile(MaybeOwningMlirModule(std::move(context),
                                                             std::move(module)),
                                       options));
  ASSERT_NE(executable.get(), nullptr);

  // Load the executable twice.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtLoadedExecutable> loaded_executable,
        client->Load(executable, LoadOptions{}));
    ASSERT_NE(loaded_executable.get(), nullptr);

    ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
        loaded_executable->Execute(/*argument_handles=*/{{}},
                                   ExecuteOptions()));
    ASSERT_EQ(results.size(), 1);
    EXPECT_EQ(results[0].size(), 0);
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtLoadedExecutable> loaded_executable,
        client->Load(executable, LoadOptions{}));
    ASSERT_NE(loaded_executable.get(), nullptr);

    ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
        loaded_executable->Execute(/*argument_handles=*/{{}},
                                   ExecuteOptions()));
    ASSERT_EQ(results.size(), 1);
    EXPECT_EQ(results[0].size(), 0);
  }
}

TEST(PjRtClientTest, CanQueryMemoryDescriptions) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());
  std::vector<std::unique_ptr<const PjRtDeviceDescription>> devices =
      topology->DeviceDescriptions();
  for (std::unique_ptr<const PjRtDeviceDescription>& device : devices) {
    for (const PjRtMemorySpaceDescription* memory : device->memory_spaces()) {
      // TODO: CPU doesn't currently have memory descriptions, so the
      //       code below doesn't get triggered yet.
      EXPECT_NE(memory, nullptr);
      EXPECT_GT(memory->kind().size(), 0);
      EXPECT_GE(memory->kind_id(), 0);
    }
  }
}

TEST(PjRtCApiClientTest, GetDeviceAssignment) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  ASSERT_GT(client->addressable_devices().size(), 1);

  XlaBuilder builder("Identity");
  Shape shape = ShapeUtil::MakeShape(S32, {2, 3});
  auto input = Parameter(&builder, 0, shape, "input");
  auto computation = builder.Build(input).value();

  DeviceAssignment device_assignment(1, 2);
  device_assignment(0, 0) = 0;
  device_assignment(0, 1) = 1;

  CompileOptions options;
  options.executable_build_options.set_device_assignment(device_assignment);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, options));

  const DeviceAssignment& retrieved_assignment =
      executable->device_assignment();
  EXPECT_EQ(retrieved_assignment.replica_count(), 1);
  EXPECT_EQ(retrieved_assignment.computation_count(), 2);
  EXPECT_EQ(retrieved_assignment(0, 0), 0);
  EXPECT_EQ(retrieved_assignment(0, 1), 1);
}

TEST(PjRtCApiClientTest, WrapClientAroundCApi) {
  const PJRT_Api* c_api = ::pjrt::cpu_plugin::GetCpuPjrtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       WrapClientAroundCApi(c_api));
  EXPECT_EQ(client->platform_name(), xla::CpuName());
  EXPECT_EQ(client->platform_id(), xla::CpuId());
}

// User-defined data type to be passed to FFI handler via the execute context
// side channel.
struct MemsetValue {
  explicit MemsetValue(float value) : value(value) {}
  float value;
};

static absl::Status MemsetFromValue(
    ffi::Result<ffi::BufferR1<PrimitiveType::F32>> result,
    MemsetValue* memset_value) {
  for (size_t i = 0; i < result->element_count(); ++i) {
    result->typed_data()[i] = memset_value->value;
  }
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kMemsetFromValue, MemsetFromValue,
                       ffi::Ffi::Bind()
                           .Ret<ffi::BufferR1<PrimitiveType::F32>>()
                           .Ctx<ffi::UserData<MemsetValue>>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "MemsetFromValue", "HOST",
                         kMemsetFromValue);

TEST(PjRtCApiClientTest, ForwardExecuteContext) {
  static constexpr char const* kProgram = R"(
    HloModule ffi_handler
    ENTRY main {
      ROOT %custom-call = f32[4] custom-call(),
                          custom_call_target="MemsetFromValue",
                          api_version=API_VERSION_TYPED_FFI
    })";

  const PJRT_Api* c_api = ::pjrt::cpu_plugin::GetCpuPjrtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       WrapClientAroundCApi(c_api));

  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  ASSERT_OK_AND_ASSIGN(
      auto executable,
      client->CompileAndLoad(XlaComputation(hlo_module->ToProto()), {}));

  ExecuteContext context;
  TF_ASSERT_OK(context.ffi_context().Emplace<MemsetValue>(42.0f));

  ExecuteOptions options;
  options.context = &context;

  ASSERT_OK_AND_ASSIGN(auto result,
                       executable->Execute(/*argument_handles=*/{{}}, options));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                       result.at(0).at(0)->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<float>({42.0f, 42.0f, 42.0f, 42.0f}),
      *result_literal));
}

TEST(PjRtClientTest, DeserializeExecutableWithDifferentDeviceAssignment) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  ASSERT_GT(client->addressable_devices().size(), 1);

  XlaBuilder builder("Identity");
  Shape shape = ShapeUtil::MakeShape(S32, {2, 3});
  auto input = Parameter(&builder, 0, shape, "input");
  auto computation = builder.Build(input).value();

  auto compile_options_for_device = [](int id) -> xla::CompileOptions {
    xla::DeviceAssignment device_assignment(1, 1);
    device_assignment(0, 0) = id;
    xla::CompileOptions options;
    options.executable_build_options.set_device_assignment(device_assignment);
    return options;
  };

  // Compile the executable for device 0 and serialize it.
  std::unique_ptr<PjRtLoadedExecutable> executable =
      client->CompileAndLoad(computation, compile_options_for_device(0))
          .value();
  ASSERT_OK_AND_ASSIGN(std::string serialized_executable,
                       executable->SerializeExecutable());

  // Deserialize the executable for device 1.
  ASSERT_OK_AND_ASSIGN(
      auto deserialized_executable,
      client->LoadSerializedExecutable(
          serialized_executable, compile_options_for_device(1), LoadOptions{}));

  // Check that the executable's compile options were overridden
  // with device id 1.
  EXPECT_EQ(
      deserialized_executable->addressable_devices()[0]->global_device_id(), 1);
}

TEST(PjRtCApiClientTest, GetOutputShapes) {
  static constexpr char const* kProgram = R"(
    HloModule ffi_handler
    ENTRY main {
      ROOT %custom-call = f32[4] custom-call(),
                          custom_call_target="MemsetFromValue",
                          api_version=API_VERSION_TYPED_FFI
    })";

  const PJRT_Api* c_api = ::pjrt::cpu_plugin::GetCpuPjrtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       WrapClientAroundCApi(c_api));

  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  ASSERT_OK_AND_ASSIGN(
      auto executable,
      client->CompileAndLoad(XlaComputation(hlo_module->ToProto()), {}));

  ASSERT_OK_AND_ASSIGN(std::vector<Shape> output_shapes,
                       executable->GetOutputShapes());
  EXPECT_EQ(output_shapes.size(), 1);
  Shape expected_shape = ShapeUtil::MakeShape(F32, {4});
  EXPECT_EQ(output_shapes[0], expected_shape);
}

TEST(PjRtCApiClientTest, GetParameterAndOutputShardings) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  Shape shape = ShapeUtil::MakeShapeWithType<float>({4});
  XlaBuilder builder("sum");
  auto inp_0 = Parameter(&builder, 0, shape, "input0");
  auto inp_1 = Parameter(&builder, 1, shape, "input1");
  auto sum = Add(inp_0, inp_1);
  auto computation = builder.Build(sum).value();

  CompileOptions options;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, options));

  // CPU usually returns nullopt for shardings if not explicitly set.
  auto parameter_shardings = executable->GetParameterShardings();
  auto output_shardings = executable->GetOutputShardings();

  // We expect them to be either nullopt or some default shardings.
  // For CPU with default options, they are typically nullopt.
  if (parameter_shardings.has_value()) {
    EXPECT_EQ(parameter_shardings->size(), 2);
  }
  if (output_shardings.has_value()) {
    EXPECT_EQ(output_shardings->size(), 1);
  }
}

TEST(PjRtCApiClientTest, GetParameterAndOutputLayouts) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  Shape shape = ShapeUtil::MakeShapeWithType<float>({4});
  XlaBuilder builder("sum");
  auto inp_0 = Parameter(&builder, 0, shape, "input0");
  auto inp_1 = Parameter(&builder, 1, shape, "input1");
  auto sum = Add(inp_0, inp_1);
  auto computation = builder.Build(sum).value();

  CompileOptions options;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, options));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::shared_ptr<const PjRtLayout>> parameter_layouts,
      executable->GetParameterLayouts());
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::shared_ptr<const PjRtLayout>> output_layouts,
      executable->GetOutputLayouts());

  ASSERT_OK_AND_ASSIGN(
      xla::Layout expected_layout,
      client->GetDefaultLayout(shape.element_type(), shape.dimensions()));

  // We expect parameter and output layouts to be a default layout because we
  // didn't specify any layouts in the HLO.
  EXPECT_EQ(parameter_layouts.size(), 2);
  for (const std::shared_ptr<const PjRtLayout>& parameter_layout :
       parameter_layouts) {
    EXPECT_EQ(parameter_layout->xla_layout(), expected_layout);
  }
  EXPECT_EQ(output_layouts.size(), 1);
  for (const std::shared_ptr<const PjRtLayout>& output_layout :
       output_layouts) {
    EXPECT_EQ(output_layout->xla_layout(), expected_layout);
  }
}

TEST(PjRtClientTest, BufferFromLiteralInt4) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  xla::Shape shape = xla::ShapeUtil::MakeShape(S4, {128, 256});
  ASSERT_OK_AND_ASSIGN(auto literal, xla::MakeFakeLiteral(shape));
  ASSERT_OK_AND_ASSIGN(auto buffer, client->BufferFromHostLiteral(
                                        literal, client->memory_spaces()[0]));
  ASSERT_OK_AND_ASSIGN(auto received_literal, buffer->ToLiteral().Await());
  EXPECT_THAT(received_literal->data<s4>(),
              ElementsAreArray(literal.data<s4>()));
}

TEST(PjRtCApiClientTest, BufferFromHostLiteralAndBufferToken) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  PjRtMemorySpace* const memory_space = client->memory_spaces()[0];

  const xla::Literal token_literal = xla::LiteralUtil::CreateToken();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(token_literal, memory_space));
  EXPECT_EQ(buffer->element_type(), TOKEN);
  EXPECT_EQ(buffer->on_device_shape(), xla::ShapeUtil::MakeTokenShape());
  EXPECT_THAT(buffer->GetReadyFuture().Await(), absl_testing::IsOk());
  EXPECT_THAT(buffer->GetOnDeviceSizeInBytes(),
              absl_testing::IsOkAndHolds(size_t{0}));

  bool on_done_called = false;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> raw_token_buffer,
      client->BufferFromHostBuffer(
          /*data=*/nullptr, TOKEN, /*dims=*/{}, /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/
          [&on_done_called]() { on_done_called = true; }, memory_space,
          /*device_layout=*/nullptr));
  EXPECT_TRUE(on_done_called);
  EXPECT_EQ(raw_token_buffer->on_device_shape(),
            xla::ShapeUtil::MakeTokenShape());
  EXPECT_THAT(raw_token_buffer->GetReadyFuture().Await(), absl_testing::IsOk());

  const xla::Literal tuple_literal =
      xla::LiteralUtil::MakeTupleOwned(xla::LiteralUtil::CreateR0<int32_t>(1));
  EXPECT_THAT(client->BufferFromHostLiteral(tuple_literal, memory_space),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("array or token")));
}

TEST(PjRtCApiClientTest, AsyncHostToDeviceTransferManagerTransferLiteral) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  xla::Shape shape = xla::ShapeUtil::MakeShapeWithType<int32_t>({4});
  std::vector<int32_t> data = {1, 2, 3, 4};
  xla::Literal literal = xla::LiteralUtil::CreateR1<int32_t>(data);

  std::vector<xla::Shape> host_shapes = {shape};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager>
          transfer_manager,
      client->CreateBuffersForAsyncHostToDevice(absl::MakeSpan(host_shapes),
                                                client->memory_spaces()[0]));

  xla::Future<> future = transfer_manager->TransferLiteralToBuffer(
      /*buffer_index=*/0, literal, /*on_done=*/[]() {});
  TF_ASSERT_OK(future.Await());

  std::unique_ptr<PjRtBuffer> buffer =
      transfer_manager->RetrieveBuffer(/*buffer_index=*/0);

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                       buffer->ToLiteral().Await());

  EXPECT_TRUE(LiteralTestUtil::Equal(literal, *result_literal));
}

TEST(PjRtCApiClientTest, CopyRawToHostFuture) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> recv_data(4);
  Shape shape = ShapeUtil::MakeShape(F32, {4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));
  auto [dst_promise, dst_future] = MakePromise<void*>();
  ASSERT_OK_AND_ASSIGN(int64_t size, buffer->GetOnDeviceSizeInBytes());
  auto result = buffer->CopyRawToHostFuture(dst_future, 0, size);

  // Fulfill the promise with a valid host buffer.
  dst_promise.Set(recv_data.data());
  EXPECT_OK(result.Await());
  ASSERT_EQ(recv_data.size(), data.size());
  EXPECT_THAT(recv_data, ElementsAreArray(data));

  // Test error case.
  auto [error_dst_promise, error_dst_future] = MakePromise<void*>();
  result = buffer->CopyRawToHostFuture(error_dst_future, 0, size);
  error_dst_promise.Set(absl::InternalError("Future error"));
  absl::Status status = result.Await();
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal, "Future error"));
}

TEST(PjRtCApiClientTest, PoisonExecution) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnUnverifiedModule(R"(
HloModule Identity
ENTRY Identity() -> f32[2, 2] {
    ROOT %result = f32[2, 2] parameter(0)
})",
                                                                       {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                       client->CompileAndLoad(xla_computation, {}));

  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                       client->CreateBuffersForAsyncHostToDevice(
                           {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);

  const int32_t kLaunchId = 123;
  ExecuteOptions opts;
  opts.launch_id = kLaunchId;
  // PoisonExecution only works for asynchronous executions. Synchronous
  // executions are executed inline and will not be poisonable.
  opts.execution_mode = ExecuteOptions::ExecutionMode::kAsynchronous;

  auto result =
      pjrt_executable->Execute(/*argument_handles=*/{{buffer.get()}}, opts);
  ASSERT_OK(result);

  // Poisoning the execution should succeed because the execution has not
  // started with the input buffer not defined yet.
  absl::Status poison_status = absl::InternalError("foobar1");
  poison_status.SetPayload("test_key", absl::Cord("test_payload_value"));

  auto poison_result = client->addressable_devices().front()->PoisonExecution(
      kLaunchId, poison_status);
  ASSERT_THAT(poison_result, IsOkAndHolds(true));

  // The buffer is expected to be poisoned with the error.
  ASSERT_EQ(result->size(), 1);
  ASSERT_EQ(result->at(0).size(), 1);
  absl::Status status = result->at(0).at(0)->ToLiteral().Await().status();
  EXPECT_THAT(status,
              StatusIs(absl::StatusCode::kInternal, HasSubstr("foobar1")));
  EXPECT_EQ(status.GetPayload("test_key"), absl::Cord("test_payload_value"));

  // A later error (propagated from the input buffer) would not affect the
  // already poisoned output buffer.
  transfer_manager->SetBufferError(0, Internal("foobar2"));

  EXPECT_THAT(result->at(0).at(0)->ToLiteral().Await(),
              StatusIs(tsl::error::INTERNAL, HasSubstr("foobar1")));

  // Attempting to poison a non-existent execution should fail.
  poison_result = client->addressable_devices().front()->PoisonExecution(
      kLaunchId + 12, Internal("foobar3"));
  EXPECT_THAT(poison_result, IsOkAndHolds(false));
}

TEST(PjRtCApiClientTest, Bitcast) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  std::vector<int32_t> data{3};
  Shape shape = ShapeUtil::MakeShape(S32, {});
  ASSERT_OK_AND_ASSIGN(
      *shape.mutable_layout(),
      client->GetDefaultLayout(shape.element_type(), shape.dimensions()));

  Shape new_shape = ShapeUtil::MakeShape(S32, {1});
  ASSERT_OK_AND_ASSIGN(*new_shape.mutable_layout(),
                       client->GetDefaultLayout(new_shape.element_type(),
                                                new_shape.dimensions()));
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto bitcast_buffer,
      buffer->Bitcast(new_shape.element_type(), new_shape.dimensions(),
                      &new_shape.layout()));
  EXPECT_TRUE(buffer->IsDeleted());
  ASSERT_EQ(bitcast_buffer->on_device_shape(), new_shape);

  auto future = bitcast_buffer->ToLiteral();
  ASSERT_OK_AND_ASSIGN(auto shared_literal, future.Await());
  std::vector<int32_t> expected = {3};
  EXPECT_EQ(shared_literal->data<int32_t>(), expected);
}

TEST(PjRtCApiClientTest, MakeCanonicalShapeForMemorySpace) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));

  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());
  ASSERT_NE(topology, nullptr);

  Shape input_shape = ShapeUtil::MakeShape(F32, {10, 20});
  ASSERT_OK_AND_ASSIGN(
      Shape canonical_shape,
      topology->MakeCanonicalShapeForMemorySpace(
          /*memory_space_kind_id=*/0, input_shape, /*layout=*/nullptr));
  EXPECT_TRUE(canonical_shape.has_layout());

  Layout specific_layout = LayoutUtil::MakeLayout({0, 1});
  ASSERT_OK_AND_ASSIGN(
      Shape canonical_shape_specific,
      topology->MakeCanonicalShapeForMemorySpace(
          /*memory_space_kind_id=*/0, input_shape, &specific_layout));
  EXPECT_TRUE(canonical_shape_specific.has_layout());
  EXPECT_EQ(canonical_shape_specific.layout().minor_to_major(),
            specific_layout.minor_to_major());

  Shape token_shape = ShapeUtil::MakeTokenShape();
  EXPECT_THAT(topology->MakeCanonicalShapeForMemorySpace(
                  /*memory_space_kind_id=*/0, token_shape, /*layout=*/nullptr),
              IsOkAndHolds(token_shape));
  EXPECT_THAT(topology->MakeCanonicalShapeForMemorySpace(
                  /*memory_space_kind_id=*/0, token_shape, &specific_layout),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(
      topology->MakeCanonicalShapeForMemorySpace(
          /*memory_space_kind_id=*/0, ShapeUtil::MakeTupleShape({input_shape}),
          /*layout=*/nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PjRtCApiClientTest, IsCApi) {
  SetUpCpuPjRtApi();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu"));
  EXPECT_TRUE(client->IsCApi());
}

TEST(PjRtCApiClientTest, GetHloModulesAllowsTrimmedConstantLiteral) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(R"(
HloModule TrimmedConstant
ENTRY main() -> f32[4] {
  ROOT %c = f32[4] constant({1, 2, 3, 4})
})"));
  HloModuleProtoWithConfig proto = module->ToProtoWithConfig();
  bool cleared = false;
  for (HloComputationProto& comp :
       *proto.mutable_hlo_module()->mutable_computations()) {
    for (HloInstructionProto& inst : *comp.mutable_instructions()) {
      if (inst.opcode() == HloOpcodeString(HloOpcode::kConstant)) {
        inst.clear_literal();
        cleared = true;
      }
    }
  }
  ASSERT_TRUE(cleared);

  std::string serialized_proto = proto.SerializeAsString();

  PJRT_Api mock_api = *::pjrt::cpu_plugin::GetCpuPjrtApi();
  mock_api.PJRT_Executable_Destroy =
      +[](PJRT_Executable_Destroy_Args* /*args*/) -> PJRT_Error* {
    return nullptr;
  };
  mock_api.PJRT_Executable_OptimizedProgram =
      +[](PJRT_Executable_OptimizedProgram_Args* args) -> PJRT_Error* {
    const std::string* serialized_proto =
        reinterpret_cast<const std::string*>(args->executable);
    args->program->format = ::pjrt::kHloWithConfigFormat.data();
    args->program->format_size = ::pjrt::kHloWithConfigFormat.size();
    args->program->code_size = serialized_proto->size();
    if (args->program->code != nullptr) {
      std::memcpy(args->program->code, serialized_proto->data(),
                  serialized_proto->size());
    }
    return nullptr;
  };

  auto executable = tsl::MakeRef<PjRtCApiExecutable>(
      &mock_api, reinterpret_cast<PJRT_Executable*>(&serialized_proto));
  ASSERT_OK_AND_ASSIGN(std::vector<std::shared_ptr<HloModule>> modules,
                       executable->GetHloModules());
  ASSERT_EQ(modules.size(), 1);
  const HloInstruction* root =
      modules[0]->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kConstant);
  EXPECT_FALSE(Cast<HloConstantInstruction>(root)->HasLiteral());
}

TEST(PjRtCApiClientTest, DeviceAttributesSupportBool) {
  static PJRT_Api mock_api = *::pjrt::cpu_plugin::GetCpuPjrtApi();
  mock_api.PJRT_Device_GetAttributes =
      +[](PJRT_Device_GetAttributes_Args* args) -> PJRT_Error* {
    static constexpr char kTrueName[] = "bool_true";
    static constexpr char kFalseName[] = "bool_false";
    static const std::array<PJRT_NamedValue, 2> kAttrs = []() {
      PJRT_NamedValue attr_true{};
      attr_true.struct_size = PJRT_NamedValue_STRUCT_SIZE;
      attr_true.name = kTrueName;
      attr_true.name_size = sizeof(kTrueName) - 1;
      attr_true.type = PJRT_NamedValue_Type::PJRT_NamedValue_kBool;
      attr_true.bool_value = true;
      attr_true.value_size = 1;

      PJRT_NamedValue attr_false{};
      attr_false.struct_size = PJRT_NamedValue_STRUCT_SIZE;
      attr_false.name = kFalseName;
      attr_false.name_size = sizeof(kFalseName) - 1;
      attr_false.type = PJRT_NamedValue_Type::PJRT_NamedValue_kBool;
      attr_false.bool_value = false;
      attr_false.value_size = 1;
      return std::array<PJRT_NamedValue, 2>{attr_true, attr_false};
    }();
    args->num_attributes = kAttrs.size();
    args->attributes = kAttrs.data();
    args->device_attributes = nullptr;
    args->attributes_deleter = +[](PJRT_Device_Attributes*) {};
    return nullptr;
  };

  ASSERT_OK(pjrt::SetPjrtApi("cpu_bool_attrs_test", &mock_api));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetCApiClient("cpu_bool_attrs_test"));
  ASSERT_GE(client->devices().size(), 1);
  EXPECT_THAT(client->devices()[0]->Attributes(),
              Contains(Pair("bool_true", VariantWith<bool>(true))));
  EXPECT_THAT(client->devices()[0]->Attributes(),
              Contains(Pair("bool_false", VariantWith<bool>(false))));
}

}  // namespace
}  // namespace xla
