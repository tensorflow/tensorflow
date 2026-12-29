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

#include "xla/backends/gpu/runtime/custom_call_thunk.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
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
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/ffi/ffi.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_buffer_requests.h"
#include "xla/backends/gpu/runtime/command_state.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_test_utils.h"
#include "xla/custom_options.h"
#include "xla/executable_run_options.h"
#include "xla/ffi/api/kernel_api.h"
#include "xla/ffi/api/kernel_c_api.h"
#include "xla/ffi/api/record_api.h"
#include "xla/ffi/api/record_c_api.h"
#include "xla/ffi/attribute_map.h"
#include "xla/ffi/execution_state.h"
#include "xla/ffi/ffi.h"
#include "xla/ffi/kernel_registry_ffi.h"
#include "xla/ffi/record_ffi.h"
#include "xla/ffi/type_registry.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/runtime/device_id.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_test_kernels_fatbin.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
struct TestState {
  std::string value;
};

struct NonSerializableTestState {
  int value;
};

struct FailingSerializableTestState {
  int value;
};

struct FailingDeserializableTestState {
  int value;
};
}  // namespace xla::gpu

namespace xla::ffi {
template <>
struct TypeRegistry::SerDes<xla::gpu::TestState> : public std::true_type {
  static absl::StatusOr<std::string> Serialize(
      const xla::gpu::TestState& value) {
    return value.value;
  }
  static absl::StatusOr<std::unique_ptr<xla::gpu::TestState>> Deserialize(
      absl::string_view data) {
    return std::make_unique<xla::gpu::TestState>(
        xla::gpu::TestState{std::string(data)});
  }
};

template <>
struct TypeRegistry::SerDes<xla::gpu::FailingSerializableTestState>
    : public std::true_type {
  static absl::StatusOr<std::string> Serialize(
      const xla::gpu::FailingSerializableTestState& value) {
    return absl::InternalError("Serialization failed");
  }
  static absl::StatusOr<std::unique_ptr<xla::gpu::FailingSerializableTestState>>
  Deserialize(absl::string_view data) {
    return std::make_unique<xla::gpu::FailingSerializableTestState>(
        xla::gpu::FailingSerializableTestState{0});
  }
};

template <>
struct TypeRegistry::SerDes<xla::gpu::FailingDeserializableTestState>
    : public std::true_type {
  static absl::StatusOr<std::string> Serialize(
      const xla::gpu::FailingDeserializableTestState& value) {
    return "some state";
  }
  static absl::StatusOr<
      std::unique_ptr<xla::gpu::FailingDeserializableTestState>>
  Deserialize(absl::string_view data) {
    return absl::InternalError("Deserialization failed");
  }
};
}  // namespace xla::ffi

namespace xla::gpu {
namespace {
using absl_testing::IsOk;
using absl_testing::IsOkAndHolds;
using absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Pair;
namespace ffi = ::xla::ffi;

static absl::StatusOr<se::StreamExecutor*> GpuExecutor() {
  ABSL_ASSIGN_OR_RETURN(auto name, PlatformUtil::CanonicalPlatformName("gpu"));
  ABSL_ASSIGN_OR_RETURN(auto* platform, se::PlatformManager::PlatformWithName(name));
  return platform->ExecutorForDevice(0);
}

// A simple callback function that always returns an error.
absl::Status ReturnError() {
  return absl::UnknownError("Custom call was executed!");
}

XLA_FFI_DEFINE_HANDLER(kReturnError, ReturnError, ffi::Ffi::Bind(),
                       {ffi::Traits::kCmdBufferCompatible});

constexpr absl::string_view kReturnErrorCustomCallName =
    "__xla_test$$return_error";

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kReturnErrorCustomCallName,
                         "CUDA", kReturnError);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kReturnErrorCustomCallName,
                         "ROCM", kReturnError);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kReturnErrorCustomCallName,
                         "SYCL", kReturnError);

TEST(CustomCallThunkTest, ToStringIncludesPdlOnlyWhenEnabled) {
  for (bool use_pdl : {false, true}) {
    ASSERT_OK_AND_ASSIGN(
        auto thunk,
        CustomCallThunk::Create(
            Thunk::ThunkInfo(), std::string(kReturnErrorCustomCallName),
            /*operands=*/{}, /*results=*/{}, /*attributes=*/{},
            /*called_computation=*/nullptr, /*platform_name=*/"CUDA",
            se::GpuComputeCapability(), /*execution_state=*/nullptr,
            /*cpu_target_machine_options=*/std::nullopt, use_pdl));
    EXPECT_EQ(thunk->ToString(0),
              use_pdl ? "kCustomCall, use_pdl=true" : "kCustomCall");
  }
}

TEST(CustomCallThunkTest, ResolvesFFICustomCall) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(),
          /*target_name=*/std::string(kReturnErrorCustomCallName),
          /*operands=*/{},
          /*results=*/{}, /*attributes=*/{},
          /*called_computation=*/nullptr,
          /*platform_name=*/executor->GetPlatform()->Name(),
          /*gpu_compute_capability=*/
          stream->parent()->GetDeviceDescription().gpu_compute_capability()));

  stream_executor::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations empty_unused_allocations({}, 0, &allocator);
  TestThunkParams thunk_params(executor, &empty_unused_allocations,
                               stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get());
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();
  EXPECT_THAT(thunk->ExecuteOnStream(params),
              StatusIs(absl::StatusCode::kUnknown,
                       HasSubstr("Custom call was executed!")));
}

TEST(CustomCallThunkTest, CustomCallWithOwnedHandlers) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());
  auto options = std::make_shared<const xla::CustomOptions>(
      xla::CustomOptions::Map{{"value", int64_t{42}}});
  int instantiate_calls = 0;
  int prepare_calls = 0;
  int initialize_calls = 0;
  int execute_calls = 0;
  CustomCallThunk::OwnedHandlerBundle bundle;
  bundle.instantiate = ffi::Ffi::Bind<ffi::ExecutionStage::kInstantiate>()
                           .Ctx<ffi::CustomOptions>()
                           .To([&](ffi::Dictionary options) {
                             EXPECT_TRUE(options.empty());
                             ++instantiate_calls;
                             return absl::OkStatus();
                           });
  bundle.prepare = ffi::Ffi::Bind<ffi::ExecutionStage::kPrepare>()
                       .Ctx<ffi::CustomOptions>()
                       .To([&](ffi::Dictionary options) {
                         EXPECT_THAT(options.get<int64_t>("value"),
                                     absl_testing::IsOkAndHolds(42));
                         ++prepare_calls;
                         return absl::OkStatus();
                       });
  bundle.initialize = ffi::Ffi::Bind<ffi::ExecutionStage::kInitialize>()
                          .Ctx<ffi::CustomOptions>()
                          .To([&](ffi::Dictionary options) {
                            EXPECT_THAT(options.get<int64_t>("value"),
                                        absl_testing::IsOkAndHolds(42));
                            ++initialize_calls;
                            return absl::OkStatus();
                          });
  bundle.execute = ffi::Ffi::Bind<ffi::ExecutionStage::kExecute>()
                       .Ctx<ffi::CustomOptions>()
                       .To([&](ffi::Dictionary options) {
                         EXPECT_THAT(options.get<int64_t>("value"),
                                     absl_testing::IsOkAndHolds(42));
                         ++execute_calls;
                         return absl::OkStatus();
                       });

  ServiceExecutableRunOptions run_options;
  run_options.mutable_run_options()->set_stream(stream.get());
  run_options.mutable_run_options()->set_custom_options(options);
  ASSERT_OK_AND_ASSIGN(
      CollectiveParams collective_params,
      CollectiveParams::Create(run_options, /*async_streams=*/{},
                               LocalDeviceId(executor->device_ordinal())));

  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations buffer_allocations({}, 0, &allocator);

  TestThunkParams thunk_params(executor, &buffer_allocations, stream.get());
  thunk_params.WithRunOptions(&run_options)
      .WithCommandBufferTraceStream(stream.get())
      .WithCollectiveParams(&collective_params)
      .WithCustomOptions(options.get())
      .WithExecutionScopedState(nullptr);
  Thunk::PrepareParams prepare_params = thunk_params.PrepareParams();
  thunk_params.WithCollectiveParams(nullptr);
  Thunk::InitializeParams initialize_params = thunk_params.InitializeParams();
  Thunk::ExecuteParams execute_params = thunk_params.ExecuteParams();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(), "target_name", std::move(bundle),
          /*operands=*/{},
          /*results=*/{}, /*attributes=*/{},
          /*called_computation=*/nullptr, se::GpuComputeCapability()));
  EXPECT_EQ(instantiate_calls, 1);
  EXPECT_EQ(prepare_calls, 0);
  EXPECT_EQ(initialize_calls, 0);
  EXPECT_EQ(execute_calls, 0);

  EXPECT_THAT(thunk->Prepare(prepare_params), IsOk());
  EXPECT_EQ(instantiate_calls, 1);
  EXPECT_EQ(prepare_calls, 1);
  EXPECT_EQ(initialize_calls, 0);
  EXPECT_EQ(execute_calls, 0);

  EXPECT_THAT(thunk->Initialize(initialize_params), IsOk());
  EXPECT_EQ(instantiate_calls, 1);
  EXPECT_EQ(prepare_calls, 1);
  EXPECT_EQ(initialize_calls, 1);
  EXPECT_EQ(execute_calls, 0);

  EXPECT_THAT(thunk->ExecuteOnStream(execute_params), IsOk());
  EXPECT_EQ(initialize_calls, 1);
  EXPECT_EQ(instantiate_calls, 1);
  EXPECT_EQ(prepare_calls, 1);
  EXPECT_EQ(execute_calls, 1);
}

TEST(CustomCallThunkTest, ForwardsLogicalDeviceInfoToAllRuntimeStages) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  int prepare_calls = 0;
  int initialize_calls = 0;
  int execute_calls = 0;
  int record_calls = 0;
  auto check_device_info = [](int& calls) {
    return [&calls](ffi::LogicalDeviceInfo info) {
      ++calls;
      EXPECT_EQ(info.replica_id, 1);
      EXPECT_EQ(info.partition_id, 2);
      EXPECT_EQ(info.replica_count, 2);
      EXPECT_EQ(info.partition_count, 3);
      return absl::OkStatus();
    };
  };
  CustomCallThunk::OwnedHandlerBundle bundle;
  bundle.prepare = ffi::Ffi::BindPrepare().Ctx<ffi::LogicalDeviceInfo>().To(
      check_device_info(prepare_calls));
  bundle.initialize =
      ffi::Ffi::BindInitialize().Ctx<ffi::LogicalDeviceInfo>().To(
          check_device_info(initialize_calls));
  bundle.execute = ffi::Ffi::BindExecute().Ctx<ffi::LogicalDeviceInfo>().To(
      check_device_info(execute_calls));
  bundle.record = ffi::Ffi::BindRecord().Ctx<ffi::LogicalDeviceInfo>().To(
      check_device_info(record_calls));
  ASSERT_OK_AND_ASSIGN(
      auto thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(), "logical_device_info", std::move(bundle),
          /*operands=*/{}, /*results=*/{}, /*attributes=*/{},
          /*called_computation=*/nullptr, se::GpuComputeCapability()));

  DeviceAssignment assignment(/*replica_count=*/2, /*computation_count=*/3);
  assignment(0, 0) = 9;
  assignment(0, 1) = 4;
  assignment(0, 2) = 8;
  assignment(1, 0) = 3;
  assignment(1, 1) = 6;
  assignment(1, 2) = 7;
  GpuExecutableRunOptions gpu_options;
  gpu_options.set_gpu_global_device_ids(GpuExecutableRunOptions::DeviceIdMap{
      {LocalDeviceId(executor->device_ordinal()), GlobalDeviceId(7)}});
  ServiceExecutableRunOptions run_options;
  run_options.mutable_run_options()->set_stream(stream.get());
  run_options.mutable_run_options()->set_device_assignment(&assignment);
  run_options.mutable_run_options()->set_gpu_executable_run_options(
      &gpu_options);
  ASSERT_OK_AND_ASSIGN(
      CollectiveParams collective_params,
      CollectiveParams::Create(run_options, /*async_streams=*/{},
                               LocalDeviceId(executor->device_ordinal())));

  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations buffer_allocations({}, executor->device_ordinal(),
                                       &allocator);
  TestThunkParams thunk_params(executor, &buffer_allocations, stream.get());
  thunk_params.WithRunOptions(&run_options)
      .WithCommandBufferTraceStream(stream.get())
      .WithCollectiveParams(&collective_params);
  ASSERT_OK(thunk->Prepare(thunk_params.PrepareParams()));
  EXPECT_EQ(prepare_calls, 1);

  ASSERT_OK(thunk->Initialize(thunk_params.InitializeParams()));
  EXPECT_EQ(initialize_calls, 1);

  Thunk::ExecuteParams execute_params = thunk_params.ExecuteParams();
  ASSERT_OK(thunk->ExecuteOnStream(execute_params));
  EXPECT_EQ(execute_calls, 1);

  CommandStateManager state;
  Command::RecordParams record_params = {state};
  ASSERT_OK_AND_ASSIGN(
      auto command_buffer,
      executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
  ASSERT_OK(thunk->Record(execute_params, record_params,
                          Command::RecordCreate{/*dependencies=*/{}},
                          command_buffer.get()));
  EXPECT_EQ(record_calls, 1);
  EXPECT_EQ(execute_calls, 1);
}

TEST(CustomCallThunkTest, CustomCallWithOwnedHandlersWithoutOptionalOnes) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());
  int execute_calls = 0;
  CustomCallThunk::OwnedHandlerBundle bundle;
  bundle.execute = ffi::Ffi::Bind().To([&]() {
    ++execute_calls;
    return absl::OkStatus();
  });

  ServiceExecutableRunOptions run_options;
  run_options.mutable_run_options()->set_stream(stream.get());
  ASSERT_OK_AND_ASSIGN(
      CollectiveParams collective_params,
      CollectiveParams::Create(run_options, /*async_streams=*/{},
                               LocalDeviceId(executor->device_ordinal())));

  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations buffer_allocations({}, 0, &allocator);

  TestThunkParams thunk_params(executor, &buffer_allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithCollectiveParams(&collective_params);
  Thunk::PrepareParams prepare_params = thunk_params.PrepareParams();
  Thunk::InitializeParams initialize_params = thunk_params.InitializeParams();
  Thunk::ExecuteParams execute_params = thunk_params.ExecuteParams();

  // Optional handlers are null and shouldn't be invoked.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(), "target_name", std::move(bundle),
          /*operands=*/{},
          /*results=*/{}, /*attributes=*/{},
          /*called_computation=*/nullptr, se::GpuComputeCapability()));
  EXPECT_THAT(thunk->Prepare(prepare_params), IsOk());
  EXPECT_THAT(thunk->Initialize(initialize_params), IsOk());
  EXPECT_THAT(thunk->ExecuteOnStream(execute_params), IsOk());
  EXPECT_EQ(execute_calls, 1);
}

TEST(CustomCallThunkTest, CustomCallWithOwnedHandlersWithoutExecute) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());
  CustomCallThunk::OwnedHandlerBundle bundle;  // all handlers null

  EXPECT_THAT(CustomCallThunk::Create(
                  Thunk::ThunkInfo(), "target_name", std::move(bundle),
                  /*operands=*/{},
                  /*results=*/{}, /*attributes=*/{},
                  /*called_computation=*/nullptr, se::GpuComputeCapability()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// A simple callback function that expects specific arguments.
absl::Status VerifyCallbackArguments(int my_attribute,
                                     ffi::AnyBuffer my_operand,
                                     ffi::Result<ffi::AnyBuffer> my_result,
                                     const HloComputation* called_computation,
                                     xla::gpu::TestState* state) {
  EXPECT_EQ(my_attribute, 42);
  EXPECT_EQ(my_operand.element_type(), xla::PrimitiveType::U8);
  EXPECT_EQ(
      reinterpret_cast<std::uintptr_t>(my_operand.device_memory().opaque()),
      static_cast<std::uintptr_t>(0xDEADBEEF));
  EXPECT_EQ(my_result->element_type(), xla::PrimitiveType::U16);
  EXPECT_EQ(
      reinterpret_cast<std::uintptr_t>(my_result->device_memory().opaque()),
      static_cast<std::uintptr_t>(0xABCDEF));
  EXPECT_EQ(called_computation->name(), "test_computation");
  EXPECT_EQ(state->value, "some state");
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kVerifyCallbackArguments, VerifyCallbackArguments,
                       ffi::Ffi::Bind()
                           .Attr<int>("my_attribute")
                           .Arg<ffi::AnyBuffer>()
                           .Ret<ffi::AnyBuffer>()
                           .Ctx<ffi::CalledComputation>()
                           .Ctx<ffi::State<xla::gpu::TestState>>(),
                       {ffi::Traits::kCmdBufferCompatible});

constexpr absl::string_view kVerifyCallbackArgumentsCustomCallName =
    "__xla_test$$verify_callback_arguments";
constexpr absl::string_view kTestPlatformName = "TEST_PLATFORM";

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         kVerifyCallbackArgumentsCustomCallName,
                         kTestPlatformName, kVerifyCallbackArguments);

TEST(CustomCallThunkTest, ProtoConversion) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  HloModuleConfig config;
  HloModule hlo_module("test_module", config);
  HloComputation::Builder builder("test_computation");
  // This instruction is pretty arbitrary, we just need a non-empty computation.
  builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(U32, {42}), "parameter"));
  hlo_module.AddEntryComputation(builder.Build());

  BufferAllocation alloc0{0, 1024, 0};
  BufferAllocation alloc1{1, 1024, 0};
  ShapedSlice operand_slice{BufferAllocation::Slice{&alloc0, 0, 1024},
                            ShapeUtil::MakeShape(U8, {1024})};
  ShapedSlice result_slice{BufferAllocation::Slice{&alloc1, 0, 1024},
                           ShapeUtil::MakeShape(U16, {512})};

  auto execution_state = std::make_unique<ffi::ExecutionState>();
  ASSERT_THAT(execution_state->Set(
                  std::make_unique<TestState>(TestState{"some state"})),
              IsOk());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> original_thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(),
          /*target_name=*/std::string(kVerifyCallbackArgumentsCustomCallName),
          /*operands=*/{operand_slice},
          /*results=*/{result_slice}, /*attributes=*/{{"my_attribute", 42}},
          hlo_module.entry_computation(),
          /*platform_name=*/kTestPlatformName,
          /*gpu_compute_capability=*/{}, std::move(execution_state)));
  ASSERT_OK_AND_ASSIGN(ThunkProto proto, original_thunk->ToProto());
  ASSERT_TRUE(proto.has_custom_call_thunk());
  ASSERT_TRUE(proto.custom_call_thunk().has_execution_state());
  original_thunk.reset();

  std::array allocations = {alloc0, alloc1};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> new_thunk,
      CustomCallThunk::FromProto(Thunk::ThunkInfo(), proto.custom_call_thunk(),
                                 allocations, &hlo_module, kTestPlatformName,
                                 /*target_compute_capability=*/{},
                                 /*cpu_target_machine_options=*/std::nullopt));

  stream_executor::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations device_allocations(
      {stream_executor::DeviceAddressBase(
           absl::bit_cast<void*>(static_cast<intptr_t>(0xDEADBEEF)), 1024),
       stream_executor::DeviceAddressBase(
           absl::bit_cast<void*>(static_cast<intptr_t>(0xABCDEF)), 1024)},
      0, &allocator);
  TestThunkParams thunk_params(executor, &device_allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get());
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();
  EXPECT_THAT(new_thunk->ExecuteOnStream(params), IsOk());
}

TEST(CustomCallThunkTest, DeserializationFailsWithMissingHloModule) {
  CustomCallThunkProto proto =
      tsl::proto_testing::ParseTextProtoOrDie<CustomCallThunkProto>(
          R"pb(
            target_name: "__xla_test$$verify_callback_arguments"
            api_version: API_VERSION_TYPED_FFI
            called_computation: "called_computation"
          )pb");

  HloModuleConfig config;
  HloModule hlo_module("test_module", config);
  HloComputation::Builder builder("not_called_computation");
  // This instruction is pretty arbitrary, we just need a non-empty computation.
  builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(U32, {42}), "parameter"));
  hlo_module.AddEntryComputation(builder.Build());

  EXPECT_THAT(
      CustomCallThunk::FromProto(Thunk::ThunkInfo(), proto,
                                 /*buffer_allocations=*/{}, &hlo_module,
                                 /*platform_name=*/kTestPlatformName,
                                 /*target_compute_capability=*/{},
                                 /*cpu_target_machine_options=*/std::nullopt),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CustomCallThunkTest, DeserializationFailsGracefully) {
  // We use a custom call name that is registered (so that finding the handler
  // succeeds) but we provide an execution state that fails deserialization.
  // The thunk creation should succeed, but the execution state should be null.
  CustomCallThunkProto proto =
      tsl::proto_testing::ParseTextProtoOrDie<CustomCallThunkProto>(
          R"pb(
            target_name: "__xla_test$$verify_callback_arguments"
            api_version: API_VERSION_TYPED_FFI
            called_computation: "called_computation"
            execution_state {
              type_name: "xla::gpu::FailingDeserializableTestState"
              state: "some state"
            }
          )pb");

  HloModuleConfig config;
  HloModule hlo_module("test_module", config);
  HloComputation::Builder builder("called_computation");
  builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(U32, {42}), "parameter"));
  hlo_module.AddEntryComputation(builder.Build());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> thunk,
      CustomCallThunk::FromProto(Thunk::ThunkInfo(), proto,
                                 /*buffer_allocations=*/{}, &hlo_module,
                                 /*platform_name=*/kTestPlatformName,
                                 /*target_compute_capability=*/{},
                                 /*cpu_target_machine_options=*/std::nullopt));
  // If deserialization fails, we fall back to an empty execution state.
  EXPECT_NE(thunk->execution_state(), nullptr);
  EXPECT_FALSE(thunk->execution_state()->IsSet());
}

TEST(CustomCallThunkTest, RoundtripWithNonSerializableExecutionState) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  HloModuleConfig config;
  HloModule hlo_module("test_module", config);
  HloComputation::Builder builder("test_computation");
  builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(U32, {42}), "parameter"));
  hlo_module.AddEntryComputation(builder.Build());

  auto execution_state = std::make_unique<ffi::ExecutionState>();
  ASSERT_THAT(execution_state->Set(std::make_unique<NonSerializableTestState>(
                  NonSerializableTestState{42})),
              IsOk());
  EXPECT_FALSE(execution_state->IsSerializable());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> original_thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(),
          /*target_name=*/std::string(kVerifyCallbackArgumentsCustomCallName),
          /*operands=*/{},
          /*results=*/{}, /*attributes=*/{}, hlo_module.entry_computation(),
          /*platform_name=*/kTestPlatformName,
          /*gpu_compute_capability=*/{}, std::move(execution_state)));

  ASSERT_OK_AND_ASSIGN(ThunkProto proto, original_thunk->ToProto());
  ASSERT_TRUE(proto.has_custom_call_thunk());
  EXPECT_FALSE(proto.custom_call_thunk().has_execution_state());

  original_thunk.reset();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> new_thunk,
      CustomCallThunk::FromProto(
          Thunk::ThunkInfo(), proto.custom_call_thunk(),
          /*buffer_allocations=*/{}, &hlo_module, kTestPlatformName,
          se::TargetGpuComputeCapability::DefaultForDevice(
              executor->GetDeviceDescription().gpu_compute_capability()),
          /*cpu_target_machine_options=*/std::nullopt));

  EXPECT_NE(new_thunk->execution_state(), nullptr);
  EXPECT_FALSE(new_thunk->execution_state()->IsSet());
}

TEST(CustomCallThunkTest, SerializationFails) {
  HloModuleConfig config;
  HloModule hlo_module("test_module", config);
  HloComputation::Builder builder("test_computation");
  builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(U32, {42}), "parameter"));
  hlo_module.AddEntryComputation(builder.Build());

  auto execution_state = std::make_unique<ffi::ExecutionState>();
  ASSERT_OK(execution_state->Set(std::make_unique<FailingSerializableTestState>(
      FailingSerializableTestState{42})));
  EXPECT_TRUE(execution_state->IsSerializable());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(),
          /*target_name=*/std::string(kVerifyCallbackArgumentsCustomCallName),
          /*operands=*/{},
          /*results=*/{}, /*attributes=*/{}, hlo_module.entry_computation(),
          /*platform_name=*/kTestPlatformName,
          /*gpu_compute_capability=*/{}, std::move(execution_state)));

  EXPECT_THAT(thunk->ToProto(), StatusIs(absl::StatusCode::kInternal,
                                         HasSubstr("Serialization failed")));
}

TEST(CustomCallThunkTest, ParseFFIProtoWithNonUtf8Attribute) {
  // This test ensures that FFI attributes can contain non-UTF-8 data, and
  // these will be correctly parsed (and not fail).

  CustomCallThunkProto proto =
      tsl::proto_testing::ParseTextProtoOrDie<CustomCallThunkProto>(
          R"pb(
            target_name: "__xla_test$$return_error"
            api_version: API_VERSION_TYPED_FFI
            attributes {
              attrs {
                key: "my_string_attr"
                value { str: "\xfe" }
              }
            }
          )pb");

  std::string serialized_to_wire_format;
  proto.SerializeToString(&serialized_to_wire_format);

  CustomCallThunkProto reconstructed_proto;
  EXPECT_TRUE(reconstructed_proto.ParseFromString(serialized_to_wire_format));
}

static bool passes_cpu_target_machine_options_instantiate_called = false;

absl::Status VerifyCpuTargetMachineOptionsInstantiate(
    const xla::cpu::TargetMachineOptions* opts) {
  passes_cpu_target_machine_options_instantiate_called = true;
  EXPECT_NE(opts, nullptr);
  if (opts != nullptr) {
    EXPECT_EQ(opts->triple(), "test-triple");
    EXPECT_EQ(opts->cpu(), "test-cpu");
  }
  return absl::OkStatus();
}

// Execute stage is required for CustomCallThunk, so we do an empty one.
absl::Status VerifyCpuTargetMachineOptionsExecute() { return absl::OkStatus(); }

XLA_FFI_DEFINE_HANDLER(kVerifyCpuTargetMachineOptionsExecute,
                       VerifyCpuTargetMachineOptionsExecute, ffi::Ffi::Bind());

XLA_FFI_DEFINE_HANDLER(kVerifyCpuTargetMachineOptionsInstantiate,
                       VerifyCpuTargetMachineOptionsInstantiate,
                       ffi::Ffi::Bind<ffi::ExecutionStage::kInstantiate>()
                           .Ctx<ffi::CpuTargetMachineOptions>());

constexpr absl::string_view kVerifyCpuTargetMachineOptionsCustomCallName =
    "__xla_test$$verify_cpu_target_machine_options";

XLA_FFI_REGISTER_HANDLER(
    ffi::GetXlaFfiApi(), kVerifyCpuTargetMachineOptionsCustomCallName, "CUDA",
    {kVerifyCpuTargetMachineOptionsInstantiate, nullptr, nullptr,
     kVerifyCpuTargetMachineOptionsExecute},
    static_cast<uint32_t>(ffi::Traits::kCmdBufferCompatible));
XLA_FFI_REGISTER_HANDLER(
    ffi::GetXlaFfiApi(), kVerifyCpuTargetMachineOptionsCustomCallName, "ROCM",
    {kVerifyCpuTargetMachineOptionsInstantiate, nullptr, nullptr,
     kVerifyCpuTargetMachineOptionsExecute},
    static_cast<uint32_t>(ffi::Traits::kCmdBufferCompatible));
XLA_FFI_REGISTER_HANDLER(
    ffi::GetXlaFfiApi(), kVerifyCpuTargetMachineOptionsCustomCallName, "SYCL",
    {kVerifyCpuTargetMachineOptionsInstantiate, nullptr, nullptr,
     kVerifyCpuTargetMachineOptionsExecute},
    static_cast<uint32_t>(ffi::Traits::kCmdBufferCompatible));

TEST(CustomCallThunkTest, PassesCpuTargetMachineOptionsToInstantiate) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  xla::cpu::TargetMachineOptions options("test-triple", "test-cpu", "");
  passes_cpu_target_machine_options_instantiate_called = false;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(),
          /*target_name=*/
          std::string(kVerifyCpuTargetMachineOptionsCustomCallName),
          /*operands=*/{},
          /*results=*/{}, /*attributes=*/{},
          /*called_computation=*/nullptr, executor->GetPlatform()->Name(),
          se::GpuComputeCapability(),
          /*execution_state=*/nullptr,
          /*cpu_target_machine_options=*/options));

  EXPECT_TRUE(passes_cpu_target_machine_options_instantiate_called);

  // Also check that FromProto restores the CPU target machine options.
  // We clear the execution state from the proto to force a re-instantiation.
  passes_cpu_target_machine_options_instantiate_called = false;
  ASSERT_OK_AND_ASSIGN(ThunkProto proto, thunk->ToProto());
  proto.mutable_custom_call_thunk()->clear_execution_state();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> new_thunk,
      CustomCallThunk::FromProto(
          Thunk::ThunkInfo(), proto.custom_call_thunk(),
          /*buffer_allocations=*/{},
          /*hlo_module=*/nullptr, executor->GetPlatform()->Name(),
          se::TargetGpuComputeCapability::DefaultForDevice(
              executor->GetDeviceDescription().gpu_compute_capability()),
          /*cpu_target_machine_options=*/options));

  EXPECT_TRUE(passes_cpu_target_machine_options_instantiate_called);
}

//===----------------------------------------------------------------------===//
// Command buffer tests (Record)
//===----------------------------------------------------------------------===//

// Cmd-buffer-compatible FFI handler that copies `src` to `dst` by issuing a
// D2D memcpy on the provided stream. Used by the Record tests below so that
// TracedCommand::Record can trace real device work onto the command buffer.
static absl::Status CmdBufferMemcpy(se::Stream* stream, ffi::AnyBuffer src,
                                    ffi::Result<ffi::AnyBuffer> dst) {
  se::DeviceAddressBase dst_mem = dst->device_memory();
  se::DeviceAddressBase src_mem = src.device_memory();
  return stream->MemcpyD2D(&dst_mem, src_mem, src_mem.size());
}

XLA_FFI_DEFINE_HANDLER(kCmdBufferMemcpy, CmdBufferMemcpy,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::AnyBuffer>()
                           .Ret<ffi::AnyBuffer>(),
                       {ffi::Traits::kCmdBufferCompatible});

constexpr absl::string_view kCmdBufferMemcpyCustomCallName =
    "__xla_test$$cmd_buffer_memcpy";

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kCmdBufferMemcpyCustomCallName,
                         "CUDA", kCmdBufferMemcpy);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kCmdBufferMemcpyCustomCallName,
                         "ROCM", kCmdBufferMemcpy);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kCmdBufferMemcpyCustomCallName,
                         "SYCL", kCmdBufferMemcpy);

// Builds a CustomCallThunk that copies operand 0 into result 0.
static absl::StatusOr<std::unique_ptr<CustomCallThunk>> MakeMemcpyCustomCall(
    se::StreamExecutor* executor, const BufferAllocation& src_alloc,
    const BufferAllocation& dst_alloc, int64_t byte_length) {
  ShapedSlice src_slice{BufferAllocation::Slice{&src_alloc, 0, byte_length},
                        ShapeUtil::MakeShape(U8, {byte_length})};
  ShapedSlice dst_slice{BufferAllocation::Slice{&dst_alloc, 0, byte_length},
                        ShapeUtil::MakeShape(U8, {byte_length})};
  return CustomCallThunk::Create(
      Thunk::ThunkInfo(),
      /*target_name=*/std::string(kCmdBufferMemcpyCustomCallName),
      /*operands=*/{src_slice},
      /*results=*/{dst_slice}, /*attributes=*/{},
      /*called_computation=*/nullptr,
      /*platform_name=*/executor->GetPlatform()->Name(),
      /*gpu_compute_capability=*/
      executor->GetDeviceDescription().gpu_compute_capability());
}

TEST(CustomCallThunkTest, RecordCommandBuffer) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  constexpr int64_t kByteLength = 16;
  se::DeviceAddress<uint8_t> src =
      executor->AllocateArray<uint8_t>(kByteLength, 0);
  se::DeviceAddress<uint8_t> dst =
      executor->AllocateArray<uint8_t>(kByteLength, 0);
  std::vector<uint8_t> host_src(kByteLength, 0x5A);
  ASSERT_OK(stream->Memcpy(&src, host_src.data(), kByteLength));
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation src_alloc{0, kByteLength, 0};
  BufferAllocation dst_alloc{1, kByteLength, 0};
  ASSERT_OK_AND_ASSIGN(
      auto thunk,
      MakeMemcpyCustomCall(executor, src_alloc, dst_alloc, kByteLength));

  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations buffer_allocations({src, dst}, 0, &allocator);

  TestThunkParams thunk_params(executor, &buffer_allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get());
  ASSERT_OK(thunk->Initialize(thunk_params.InitializeParams()));

  Thunk::ExecuteParams execute_params = thunk_params.ExecuteParams();

  CommandStateManager state;
  Command::RecordParams record_params = {state};

  ASSERT_OK_AND_ASSIGN(
      auto command_buffer,
      executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
  ASSERT_OK_AND_ASSIGN(const se::CommandBuffer::Command* cmd,
                       thunk->Record(execute_params, record_params,
                                     Command::RecordCreate{/*dependencies=*/{}},
                                     command_buffer.get()));
  ASSERT_NE(cmd, nullptr);
  ASSERT_OK(command_buffer->Finalize());
  ASSERT_OK(command_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::vector<uint8_t> host_dst(kByteLength, 0);
  ASSERT_OK(stream->Memcpy(host_dst.data(), dst, kByteLength));
  EXPECT_EQ(host_dst, host_src);
}

TEST(CustomCallThunkTest, RecordCommandBufferUpdate) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  constexpr int64_t kByteLength = 16;
  se::DeviceAddress<uint8_t> src =
      executor->AllocateArray<uint8_t>(kByteLength, 0);
  se::DeviceAddress<uint8_t> dst_first =
      executor->AllocateArray<uint8_t>(kByteLength, 0);
  se::DeviceAddress<uint8_t> dst_second =
      executor->AllocateArray<uint8_t>(kByteLength, 0);
  std::vector<uint8_t> host_src(kByteLength, 0x3C);
  ASSERT_OK(stream->Memcpy(&src, host_src.data(), kByteLength));
  ASSERT_OK(stream->MemZero(&dst_first, kByteLength));
  ASSERT_OK(stream->MemZero(&dst_second, kByteLength));

  BufferAllocation src_alloc{0, kByteLength, 0};
  BufferAllocation dst_alloc{1, kByteLength, 0};
  ASSERT_OK_AND_ASSIGN(
      auto thunk,
      MakeMemcpyCustomCall(executor, src_alloc, dst_alloc, kByteLength));

  se::StreamExecutorAddressAllocator allocator(executor);

  BufferAllocations allocs_first({src, dst_first}, 0, &allocator);
  TestThunkParams thunk_params(executor, &allocs_first, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get());
  ASSERT_OK(thunk->Initialize(thunk_params.InitializeParams()));

  Thunk::ExecuteParams params_first = thunk_params.ExecuteParams();

  CommandStateManager state;
  Command::RecordParams record_params = {state};

  ASSERT_OK_AND_ASSIGN(
      auto command_buffer,
      executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
  ASSERT_OK_AND_ASSIGN(const se::CommandBuffer::Command* cmd,
                       thunk->Record(params_first, record_params,
                                     Command::RecordCreate{/*dependencies=*/{}},
                                     command_buffer.get()));
  ASSERT_NE(cmd, nullptr);
  ASSERT_OK(command_buffer->Finalize());
  ASSERT_OK(command_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::vector<uint8_t> host_first(kByteLength, 0);
  ASSERT_OK(stream->Memcpy(host_first.data(), dst_first, kByteLength));
  EXPECT_EQ(host_first, host_src);

  // Update with a different destination allocation and re-submit.
  BufferAllocations allocs_second({src, dst_second}, 0, &allocator);
  Thunk::ExecuteParams params_second =
      thunk_params.WithBufferAllocations(&allocs_second).ExecuteParams();

  ASSERT_OK(command_buffer->Update());
  ASSERT_OK_AND_ASSIGN(
      const se::CommandBuffer::Command* updated_cmd,
      thunk->Record(params_second, record_params, Command::RecordUpdate{cmd},
                    command_buffer.get()));
  EXPECT_EQ(updated_cmd, cmd);
  ASSERT_OK(command_buffer->Finalize());
  ASSERT_OK(command_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::vector<uint8_t> host_second(kByteLength, 0);
  ASSERT_OK(stream->Memcpy(host_second.data(), dst_second, kByteLength));
  EXPECT_EQ(host_second, host_src);
}

absl::StatusOr<CustomCallThunk::OwnedHandlerBundle> MakeAddI32RecordBundle(
    se::StreamExecutor* executor, bool with_empty_command) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<uint8_t> fatbin,
      se::gpu::GetGpuTestKernelsFatbin(executor->GetPlatform()->Name()));
  auto registered_kernel = std::make_shared<const XLA_FFI_Kernel*>(nullptr);
  CustomCallThunk::OwnedHandlerBundle bundle;
  bundle.initialize = ffi::Ffi::BindInitialize().Ctx<ffi::KernelRegistry>().To(
      [registered_kernel, fatbin = std::move(fatbin)](
          ffi::InitializeKernelRegistry registry) -> absl::Status {
        ABSL_ASSIGN_OR_RETURN(
            ffi::RegisterResult registered,
            registry.Register("AddI32", fatbin.data(), fatbin.size(),
                              ffi::SourceFormat::kCubin, /*uses_pdl=*/false,
                              ffi::RequiredFeatures::None()));
        *registered_kernel = registered.kernel;
        return absl::OkStatus();
      });
  bundle.execute =
      ffi::Ffi::BindExecute().To([]() { return absl::OkStatus(); });
  bundle.record =
      ffi::Ffi::BindRecord()
          .Ctx<ffi::Extension<ffi::RecordExtension>>()
          .Arg<ffi::AnyBuffer>()
          .Arg<ffi::AnyBuffer>()
          .Ret<ffi::AnyBuffer>()
          .To([registered_kernel, with_empty_command](
                  ffi::RecordContext record_ctx, ffi::AnyBuffer input_0,
                  ffi::AnyBuffer input_1,
                  ffi::Result<ffi::AnyBuffer> result) -> absl::Status {
            const std::array<void*, 3> args = {input_0.untyped_data(),
                                               input_1.untyped_data(),
                                               (*result).untyped_data()};
            if (record_ctx.action() == ffi::RecordAction::kCreate) {
              ABSL_ASSIGN_OR_RETURN(const XLA_FFI_Command* cmd_a,
                               record_ctx.CreateLaunch(
                                   *registered_kernel,
                                   /*launch_dims=*/{{1, 1, 1}, {1, 1, 1}},
                                   /*shared_mem_bytes=*/0, args));
              if (with_empty_command) {
                ABSL_ASSIGN_OR_RETURN(const XLA_FFI_Command* cmd_b,
                                 record_ctx.CreateLaunch(
                                     *registered_kernel,
                                     /*launch_dims=*/{{1, 1, 1}, {1, 1, 1}},
                                     /*shared_mem_bytes=*/0, args));
                const XLA_FFI_Command* const deps[] = {cmd_a, cmd_b};
                ABSL_RETURN_IF_ERROR(
                    record_ctx.CreateEmptyCommand(absl::MakeSpan(deps))
                        .status());
              }
              return absl::OkStatus();
            }
            if (record_ctx.action() == ffi::RecordAction::kUpdate) {
              ABSL_RETURN_IF_ERROR(
                  record_ctx.UpdateLaunch(record_ctx.commands()[0], args));
              if (with_empty_command) {
                ABSL_RETURN_IF_ERROR(
                    record_ctx.UpdateLaunch(record_ctx.commands()[1], args));
              }
            }
            return absl::OkStatus();
          });
  return bundle;
}

struct RecordTestAlloc {
  static constexpr int64_t kLength = 1;
  static constexpr int64_t kByteLength = sizeof(int32_t) * kLength;

  std::vector<se::DeviceAddress<int32_t>> operand_dev_ptrs;
  std::vector<se::DeviceAddress<int32_t>> result_dev_ptrs;
  std::vector<BufferAllocation> operand_buffer_allocs;
  std::vector<BufferAllocation> result_buffer_allocs;

  std::vector<se::DeviceAddressBase> device_addresses;
  std::unique_ptr<BufferAllocations> buffer_allocations;

  explicit RecordTestAlloc(se::StreamExecutor* executor) {
    operand_dev_ptrs.push_back(executor->AllocateArray<int32_t>(kLength, 0));
    operand_dev_ptrs.push_back(executor->AllocateArray<int32_t>(kLength, 0));
    result_dev_ptrs.push_back(executor->AllocateArray<int32_t>(kLength, 0));
    operand_buffer_allocs.emplace_back(/*index=*/0, kByteLength, /*color=*/0);
    operand_buffer_allocs.emplace_back(/*index=*/1, kByteLength, /*color=*/0);
    result_buffer_allocs.emplace_back(/*index=*/2, kByteLength, /*color=*/0);

    se::StreamExecutorAddressAllocator allocator(executor);
    device_addresses = {operand_dev_ptrs[0], operand_dev_ptrs[1],
                        result_dev_ptrs[0]};
    buffer_allocations =
        std::make_unique<BufferAllocations>(device_addresses,
                                            /*device_ordinal=*/0, &allocator);
  }
};

using Slices = std::pair<std::vector<NullableShapedSlice>,
                         std::vector<NullableShapedSlice>>;

absl::StatusOr<Slices> AllocateAndCopy(se::Stream& stream,
                                       RecordTestAlloc& alloc,
                                       absl::Span<const int32_t> host_srcs,
                                       absl::Span<const int32_t> result_inits) {
  for (int i = 0; i < alloc.operand_dev_ptrs.size(); ++i) {
    ABSL_RETURN_IF_ERROR(stream.Memcpy(&alloc.operand_dev_ptrs[i], &host_srcs[i],
                                  RecordTestAlloc::kByteLength));
  }
  for (int i = 0; i < alloc.result_dev_ptrs.size(); ++i) {
    ABSL_RETURN_IF_ERROR(stream.Memcpy(&alloc.result_dev_ptrs[i], &result_inits[i],
                                  RecordTestAlloc::kByteLength));
  }
  std::vector<NullableShapedSlice> operand_slices;
  operand_slices.reserve(alloc.operand_dev_ptrs.size());
  for (int i = 0; i < alloc.operand_dev_ptrs.size(); ++i) {
    operand_slices.push_back(
        ShapedSlice{BufferAllocation::Slice(&alloc.operand_buffer_allocs[i], 0,
                                            RecordTestAlloc::kByteLength),
                    ShapeUtil::MakeShape(S32, {RecordTestAlloc::kLength})});
  }
  std::vector<NullableShapedSlice> result_slices;
  result_slices.reserve(alloc.result_dev_ptrs.size());
  for (int i = 0; i < alloc.result_buffer_allocs.size(); ++i) {
    result_slices.push_back(
        ShapedSlice{BufferAllocation::Slice(&alloc.result_buffer_allocs[i], 0,
                                            RecordTestAlloc::kByteLength),
                    ShapeUtil::MakeShape(S32, {RecordTestAlloc::kLength})});
  }
  return std::make_pair(operand_slices, result_slices);
}

struct FfiRecordTestSetup {
  // Declared first so its owned FfiKernelRegistry outlives thunk and commands.
  TestThunkParams thunk_params;
  std::unique_ptr<se::Stream> stream;
  std::unique_ptr<RecordTestAlloc> alloc;
  std::unique_ptr<CustomCallThunk> thunk;
  std::unique_ptr<CommandStateManager> state;
  std::optional<Thunk::ExecuteParams> execute_params;
  std::optional<Command::RecordParams> record_params;

  static absl::StatusOr<std::unique_ptr<FfiRecordTestSetup>> Create(
      se::StreamExecutor* executor, CustomCallThunk::OwnedHandlerBundle bundle,
      absl::string_view target_name, std::vector<int32_t> inputs,
      std::vector<int32_t> outputs_init) {
    auto setup = std::make_unique<FfiRecordTestSetup>();
    ABSL_ASSIGN_OR_RETURN(setup->stream, executor->CreateStream());
    setup->alloc = std::make_unique<RecordTestAlloc>(executor);

    ABSL_ASSIGN_OR_RETURN(auto slices, AllocateAndCopy(*setup->stream, *setup->alloc,
                                                  inputs, outputs_init));

    ABSL_ASSIGN_OR_RETURN(
        setup->thunk,
        CustomCallThunk::Create(Thunk::ThunkInfo(), std::string(target_name),
                                std::move(bundle), slices.first, slices.second,
                                /*attributes=*/{},
                                /*called_computation=*/nullptr,
                                setup->stream->parent()
                                    ->GetDeviceDescription()
                                    .gpu_compute_capability()));

    setup->thunk_params.WithExecutor(executor)
        .WithBufferAllocations(setup->alloc->buffer_allocations.get())
        .WithStream(setup->stream.get())
        .WithCommandBufferTraceStream(setup->stream.get());
    ABSL_RETURN_IF_ERROR(
        setup->thunk->Initialize(setup->thunk_params.InitializeParams()));

    setup->execute_params = setup->thunk_params.ExecuteParams();

    setup->state = std::make_unique<CommandStateManager>();
    setup->record_params.emplace(Command::RecordParams{*setup->state});

    return setup;
  }

  absl::StatusOr<std::pair<int32_t, int32_t>> RunRecordCreateAndUpdate(
      se::StreamExecutor* executor) {
    ABSL_ASSIGN_OR_RETURN(auto cb, executor->CreateCommandBuffer(
                                  se::CommandBuffer::Mode::kPrimary));
    ABSL_ASSIGN_OR_RETURN(
        const se::CommandBuffer::Command* cmd,
        thunk->Record(*execute_params, *record_params,
                      Command::RecordCreate{/*dependencies=*/{}}, cb.get()));
    if (cmd == nullptr) {
      return absl::InternalError("RecordCreate returned null command");
    }
    ABSL_RETURN_IF_ERROR(cb->Finalize());
    ABSL_RETURN_IF_ERROR(cb->Submit(stream.get()));
    ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

    int32_t host_c = 0;
    ABSL_RETURN_IF_ERROR(
        stream->Memcpy(&host_c, alloc->result_dev_ptrs[0], sizeof(int32_t)));

    ABSL_RETURN_IF_ERROR(cb->Update());
    RecordTestAlloc alloc1(executor);
    ABSL_RETURN_IF_ERROR(AllocateAndCopy(*stream, alloc1, {40, 50}, {0}).status());
    Thunk::ExecuteParams execute_params_update =
        Thunk::ExecuteParams::CloneWithNewAllocations(
            *execute_params, *alloc1.buffer_allocations);

    ABSL_RETURN_IF_ERROR(thunk
                        ->Record(execute_params_update, *record_params,
                                 Command::RecordUpdate{cmd}, cb.get())
                        .status());
    ABSL_RETURN_IF_ERROR(cb->Finalize());
    ABSL_RETURN_IF_ERROR(cb->Submit(stream.get()));
    ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

    int32_t host_update = 0;
    ABSL_RETURN_IF_ERROR(stream->Memcpy(&host_update, alloc1.result_dev_ptrs[0],
                                   sizeof(int32_t)));
    return std::make_pair(host_c, host_update);
  }
};

TEST(CustomCallThunkTest, RecordCommandBufferFfiRecord) {
  ASSERT_OK_AND_ASSIGN(auto executor, GpuExecutor());

  ASSERT_OK_AND_ASSIGN(
      CustomCallThunk::OwnedHandlerBundle bundle,
      MakeAddI32RecordBundle(executor, /*with_empty_command=*/false));

  ASSERT_OK_AND_ASSIGN(
      auto setup, FfiRecordTestSetup::Create(executor, std::move(bundle),
                                             "add_i32_ffi", {10, 20}, {0}));
  EXPECT_THAT(setup->RunRecordCreateAndUpdate(executor),
              IsOkAndHolds(Pair(30, 90)));
}

TEST(CustomCallThunkTest, RecordCommandBufferFfiRecordWithEmptyCommand) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());

  ASSERT_OK_AND_ASSIGN(
      CustomCallThunk::OwnedHandlerBundle bundle,
      MakeAddI32RecordBundle(executor, /*with_empty_command=*/true));

  ASSERT_OK_AND_ASSIGN(auto setup, FfiRecordTestSetup::Create(
                                       executor, std::move(bundle),
                                       "add_i32_ffi_barrier", {10, 20}, {0}));
  EXPECT_THAT(setup->RunRecordCreateAndUpdate(executor),
              IsOkAndHolds(Pair(30, 90)));
}

TEST(CustomCallThunkTest, RecordCommandBufferMultipleRecordsInSameBuffer) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());

  ASSERT_OK_AND_ASSIGN(
      CustomCallThunk::OwnedHandlerBundle bundle,
      MakeAddI32RecordBundle(executor, /*with_empty_command=*/false));

  ASSERT_OK_AND_ASSIGN(auto setup, FfiRecordTestSetup::Create(
                                       executor, std::move(bundle),
                                       "add_i32_ffi_unroll", {10, 20}, {0}));

  RecordTestAlloc alloc_iter1_create(executor);
  ASSERT_OK_AND_ASSIGN(
      auto slices_iter1_create,
      AllocateAndCopy(*setup->stream, alloc_iter1_create, {1, 2}, {0}));
  Thunk::ExecuteParams execute_params_iter1_create =
      Thunk::ExecuteParams::CloneWithNewAllocations(
          *setup->execute_params, *alloc_iter1_create.buffer_allocations);

  ASSERT_OK_AND_ASSIGN(auto cb, executor->CreateCommandBuffer(
                                    se::CommandBuffer::Mode::kPrimary));

  // Record two iterations of the same CustomCallThunk into the same command
  // buffer using the same CommandStateManager (as unrolled WhileThunk does).
  ASSERT_OK_AND_ASSIGN(
      const se::CommandBuffer::Command* cmd_0,
      setup->thunk->Record(*setup->execute_params, *setup->record_params,
                           Command::RecordCreate{/*dependencies=*/{}},
                           cb.get()));
  ASSERT_OK_AND_ASSIGN(
      const se::CommandBuffer::Command* cmd_1,
      setup->thunk->Record(execute_params_iter1_create, *setup->record_params,
                           Command::RecordCreate{/*dependencies=*/{cmd_0}},
                           cb.get()));
  ASSERT_NE(cmd_0, cmd_1);

  ASSERT_OK(cb->Finalize());
  ASSERT_OK(cb->Submit(setup->stream.get()));
  ASSERT_OK(setup->stream->BlockHostUntilDone());

  // Update both recorded nodes with new buffer allocations.
  ASSERT_OK(cb->Update());
  RecordTestAlloc alloc_iter0_update(executor);
  ASSERT_OK_AND_ASSIGN(
      auto slices_iter0_update,
      AllocateAndCopy(*setup->stream, alloc_iter0_update, {40, 50}, {0}));
  Thunk::ExecuteParams execute_params_iter0_update =
      Thunk::ExecuteParams::CloneWithNewAllocations(
          *setup->execute_params, *alloc_iter0_update.buffer_allocations);

  RecordTestAlloc alloc_iter1_update(executor);
  ASSERT_OK_AND_ASSIGN(
      auto slices_iter1_update,
      AllocateAndCopy(*setup->stream, alloc_iter1_update, {100, 200}, {0}));
  Thunk::ExecuteParams execute_params_iter1_update =
      Thunk::ExecuteParams::CloneWithNewAllocations(
          *setup->execute_params, *alloc_iter1_update.buffer_allocations);

  ASSERT_OK(setup->thunk->Record(execute_params_iter0_update,
                                 *setup->record_params,
                                 Command::RecordUpdate{cmd_0}, cb.get()));
  ASSERT_OK(setup->thunk->Record(execute_params_iter1_update,
                                 *setup->record_params,
                                 Command::RecordUpdate{cmd_1}, cb.get()));
  ASSERT_OK(cb->Finalize());
  ASSERT_OK(cb->Submit(setup->stream.get()));
  ASSERT_OK(setup->stream->BlockHostUntilDone());

  int32_t out_0 = 0;
  int32_t out_1 = 0;
  ASSERT_OK(setup->stream->Memcpy(&out_0, alloc_iter0_update.result_dev_ptrs[0],
                                  sizeof(int32_t)));
  ASSERT_OK(setup->stream->Memcpy(&out_1, alloc_iter1_update.result_dev_ptrs[0],
                                  sizeof(int32_t)));
  EXPECT_EQ(out_0, 90);
  EXPECT_EQ(out_1, 300);
}

TEST(CustomCallThunkTest, PrepareSetsCommandBufferRequiresWarmup) {
  static_assert(
      ffi::internal::IsStageCompatibleCtx<
          ffi::CommandBufferRequests, ffi::ExecutionStage::kPrepare>::value);
  static_assert(
      !ffi::internal::IsStageCompatibleCtx<
          ffi::CommandBufferRequests, ffi::ExecutionStage::kInitialize>::value);
  static_assert(
      !ffi::internal::IsStageCompatibleCtx<
          ffi::CommandBufferRequests, ffi::ExecutionStage::kExecute>::value);
  static_assert(
      !ffi::internal::IsStageCompatibleCtx<
          ffi::CommandBufferRequests, ffi::ExecutionStage::kRecord>::value);

  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());

  std::optional<bool> request_warmup = std::nullopt;
  CustomCallThunk::OwnedHandlerBundle bundle;
  bundle.prepare = ffi::Ffi::BindPrepare().Ctx<ffi::CommandBufferRequests>().To(
      [&request_warmup](CommandBufferRequests* reqs) -> absl::Status {
        if (reqs != nullptr && request_warmup.has_value()) {
          reqs->SetRequiresWarmup(*request_warmup);
        }
        return absl::OkStatus();
      });
  bundle.execute =
      ffi::Ffi::BindExecute().To([]() { return absl::OkStatus(); });
  bundle.record = ffi::Ffi::BindRecord().To([]() { return absl::OkStatus(); });

  ASSERT_OK_AND_ASSIGN(
      auto thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(), "prepare_sets_requires_warmup", std::move(bundle),
          /*operands=*/{},
          /*results=*/{}, /*attributes=*/{},
          /*called_computation=*/nullptr,
          executor->GetDeviceDescription().gpu_compute_capability()));
  // Before Prepare runs, requires_warmup() defaults to true.
  EXPECT_TRUE(thunk->requires_warmup());

  BufferAllocations buffer_allocations({}, 0, nullptr);

  // 0. Prepare does not call SetRequiresWarmup -> requires_warmup(thunk)
  // remains std::nullopt so callers fall back to thunk->requires_warmup().
  {
    request_warmup = std::nullopt;
    TestThunkParams thunk_params(executor, &buffer_allocations);
    EXPECT_THAT(thunk->Prepare(thunk_params.PrepareParams()),
                absl_testing::IsOk());
    EXPECT_EQ(
        thunk_params.command_buffer_requests().requires_warmup(thunk.get()),
        std::nullopt);
  }

  // 1. Prepare sets SetRequiresWarmup(false) -> command_buffer_requests records
  // requires_warmup == false for this thunk.
  {
    request_warmup = false;
    TestThunkParams thunk_params(executor, &buffer_allocations);
    EXPECT_THAT(thunk->Prepare(thunk_params.PrepareParams()),
                absl_testing::IsOk());
    EXPECT_EQ(
        thunk_params.command_buffer_requests().requires_warmup(thunk.get()),
        false);
  }

  // 2. Next execution: Prepare sets SetRequiresWarmup(true) ->
  // command_buffer_requests records requires_warmup == true for this thunk.
  {
    request_warmup = true;
    TestThunkParams thunk_params(executor, &buffer_allocations);
    EXPECT_THAT(thunk->Prepare(thunk_params.PrepareParams()),
                absl_testing::IsOk());
    EXPECT_EQ(
        thunk_params.command_buffer_requests().requires_warmup(thunk.get()),
        true);
  }
}

TEST(CustomCallThunkTest, KernelRegistryInitializeExecuteAndRecord) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());

  const XLA_FFI_Kernel* registered_kernel = nullptr;
  ASSERT_OK_AND_ASSIGN(
      std::vector<uint8_t> fatbin,
      se::gpu::GetGpuTestKernelsFatbin(executor->GetPlatform()->Name()));

  CustomCallThunk::OwnedHandlerBundle bundle;
  bundle.initialize = ffi::Ffi::BindInitialize().Ctx<ffi::KernelRegistry>().To(
      [&](ffi::InitializeKernelRegistry registry) -> absl::Status {
        ABSL_ASSIGN_OR_RETURN(
            ffi::RegisterResult registered,
            registry.Register(
                "AddI32", reinterpret_cast<const char*>(fatbin.data()),
                fatbin.size(), ffi::SourceFormat::kCubin,
                /*uses_pdl=*/false, ffi::RequiredFeatures::None()));
        registered_kernel = registered.kernel;
        return absl::OkStatus();
      });
  bundle.execute =
      ffi::Ffi::BindExecute()
          .Ctx<ffi::KernelRegistry>()
          .Arg<ffi::AnyBuffer>()
          .Arg<ffi::AnyBuffer>()
          .Ret<ffi::AnyBuffer>()
          .To([&](ffi::ExecuteKernelRegistry registry, ffi::AnyBuffer input_0,
                  ffi::AnyBuffer input_1, ffi::Result<ffi::AnyBuffer> result) {
            const std::vector<void*> args = {input_0.untyped_data(),
                                             input_1.untyped_data(),
                                             (*result).untyped_data()};
            return registry.Launch(registered_kernel,
                                   /*launch_dims=*/{{1, 1, 1}, {1, 1, 1}},
                                   /*shared_mem_bytes=*/0, args);
          });
  bundle.record =
      ffi::Ffi::BindRecord()
          .Ctx<ffi::Extension<ffi::RecordExtension>>()
          .Arg<ffi::AnyBuffer>()
          .Arg<ffi::AnyBuffer>()
          .Ret<ffi::AnyBuffer>()
          .To([&](ffi::RecordExtension::Type record_ctx, ffi::AnyBuffer input_0,
                  ffi::AnyBuffer input_1,
                  ffi::Result<ffi::AnyBuffer> result) -> absl::Status {
            const std::vector<void*> args = {input_0.untyped_data(),
                                             input_1.untyped_data(),
                                             (*result).untyped_data()};
            if (record_ctx.action() == ffi::RecordAction::kCreate) {
              return record_ctx
                  .CreateLaunch(registered_kernel,
                                /*launch_dims=*/{{1, 1, 1}, {1, 1, 1}},
                                /*shared_mem_bytes=*/0, args)
                  .status();
            }
            return record_ctx.UpdateLaunch(record_ctx.commands()[0], args);
          });

  ASSERT_OK_AND_ASSIGN(
      auto setup,
      FfiRecordTestSetup::Create(executor, std::move(bundle),
                                 "add_i32_kernel_registry", {10, 20}, {0}));
  ASSERT_NE(registered_kernel, nullptr);

  // 1. Test ExecuteOnStream using the registered kernel.
  ASSERT_OK(setup->thunk->ExecuteOnStream(*setup->execute_params));
  ASSERT_OK(setup->stream->BlockHostUntilDone());
  int32_t host_exec = 0;
  ASSERT_OK(setup->stream->Memcpy(&host_exec, setup->alloc->result_dev_ptrs[0],
                                  sizeof(int32_t)));
  EXPECT_EQ(host_exec, 30);

  // 2. Test Record (Create + Update) using the registered kernel.
  ASSERT_OK(setup->stream->MemZero(&setup->alloc->result_dev_ptrs[0],
                                   sizeof(int32_t)));
  EXPECT_THAT(setup->RunRecordCreateAndUpdate(executor),
              IsOkAndHolds(Pair(30, 90)));
}

TEST(CustomCallThunkTest, KernelRegistryPrepareAndExecute) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());

  const XLA_FFI_Kernel* registered_kernel = nullptr;
  ASSERT_OK_AND_ASSIGN(
      std::vector<uint8_t> fatbin,
      se::gpu::GetGpuTestKernelsFatbin(executor->GetPlatform()->Name()));

  CustomCallThunk::OwnedHandlerBundle bundle;
  bundle.prepare = ffi::Ffi::BindPrepare().Ctx<ffi::KernelRegistry>().To(
      [&](ffi::PrepareKernelRegistry registry) -> absl::Status {
        ABSL_ASSIGN_OR_RETURN(
            ffi::RegisterResult registered,
            registry.Register(
                "AddI32", reinterpret_cast<const char*>(fatbin.data()),
                fatbin.size(), ffi::SourceFormat::kCubin,
                /*uses_pdl=*/false, ffi::RequiredFeatures::None()));
        registered_kernel = registered.kernel;
        return absl::OkStatus();
      });
  bundle.execute =
      ffi::Ffi::BindExecute()
          .Ctx<ffi::KernelRegistry>()
          .Arg<ffi::AnyBuffer>()
          .Arg<ffi::AnyBuffer>()
          .Ret<ffi::AnyBuffer>()
          .To([&](ffi::ExecuteKernelRegistry registry, ffi::AnyBuffer input_0,
                  ffi::AnyBuffer input_1, ffi::Result<ffi::AnyBuffer> result) {
            const std::vector<void*> args = {input_0.untyped_data(),
                                             input_1.untyped_data(),
                                             (*result).untyped_data()};
            return registry.Launch(registered_kernel,
                                   /*launch_dims=*/{{1, 1, 1}, {1, 1, 1}},
                                   /*shared_mem_bytes=*/0, args);
          });

  ASSERT_OK_AND_ASSIGN(
      auto setup,
      FfiRecordTestSetup::Create(executor, std::move(bundle),
                                 "add_i32_prepare_registry", {7, 8}, {0}));

  ASSERT_OK(setup->thunk->Prepare(setup->thunk_params.PrepareParams()));
  ASSERT_NE(registered_kernel, nullptr);

  ASSERT_OK(setup->thunk->ExecuteOnStream(*setup->execute_params));
  ASSERT_OK(setup->stream->BlockHostUntilDone());
  int32_t host_exec = 0;
  ASSERT_OK(setup->stream->Memcpy(&host_exec, setup->alloc->result_dev_ptrs[0],
                                  sizeof(int32_t)));
  EXPECT_EQ(host_exec, 15);
}

TEST(CustomCallThunkTest, RecordReceivesPreparedAndInitializedState) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  constexpr int kPreparedValue = 101;
  constexpr int kInitializedValue = 202;

  std::vector<ffi::RecordAction> actions;
  std::vector<std::pair<int, int>> observed_values;

  CustomCallThunk::OwnedHandlerBundle bundle;
  bundle.prepare = ffi::Ffi::BindPrepare().To(
      []() -> absl::StatusOr<std::unique_ptr<NonSerializableTestState>> {
        return std::make_unique<NonSerializableTestState>(
            NonSerializableTestState{kPreparedValue});
      });
  bundle.initialize = ffi::Ffi::BindInitialize().To(
      []() -> absl::StatusOr<std::unique_ptr<NonSerializableTestState>> {
        return std::make_unique<NonSerializableTestState>(
            NonSerializableTestState{kInitializedValue});
      });
  bundle.execute =
      ffi::Ffi::BindExecute().To([]() { return absl::OkStatus(); });
  bundle.record =
      ffi::Ffi::BindRecord()
          .Ctx<ffi::Extension<ffi::RecordExtension>>()
          .Ctx<ffi::Prepared<NonSerializableTestState>>()
          .Ctx<ffi::Initialized<NonSerializableTestState>>()
          .To([&actions, &observed_values](
                  ffi::RecordExtension::Type record_ctx,
                  NonSerializableTestState* prepared,
                  NonSerializableTestState* initialized) -> absl::Status {
            actions.push_back(record_ctx.action());
            observed_values.emplace_back(prepared->value, initialized->value);
            if (record_ctx.action() == ffi::RecordAction::kCreate) {
              return record_ctx.CreateEmptyCommand({}).status();
            }
            return absl::OkStatus();
          });

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CustomCallThunk> thunk,
      CustomCallThunk::Create(
          Thunk::ThunkInfo(), "ffi_record_scoped_state", std::move(bundle),
          /*operands=*/{}, /*results=*/{}, /*attributes=*/{},
          /*called_computation=*/nullptr,
          executor->GetDeviceDescription().gpu_compute_capability()));

  BufferAllocations buffer_allocations({}, 0, nullptr);
  TestThunkParams thunk_params(executor, &buffer_allocations, stream.get());
  ASSERT_OK(thunk->Prepare(thunk_params.PrepareParams()));
  ASSERT_OK(thunk->Initialize(thunk_params.InitializeParams()));

  Thunk::ExecuteParams execute_params = thunk_params.ExecuteParams();
  CommandStateManager state;
  Command::RecordParams record_params = {state};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<se::CommandBuffer> cb,
      executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
  ASSERT_OK_AND_ASSIGN(
      const se::CommandBuffer::Command* cmd,
      thunk->Record(execute_params, record_params,
                    Command::RecordCreate{/*dependencies=*/{}}, cb.get()));
  ASSERT_NE(cmd, nullptr);
  ASSERT_OK(cb->Finalize());
  ASSERT_OK(cb->Update());
  EXPECT_THAT(thunk->Record(execute_params, record_params,
                            Command::RecordUpdate{cmd}, cb.get()),
              IsOkAndHolds(cmd));
  EXPECT_THAT(cb->Finalize(), IsOk());

  EXPECT_THAT(actions, ElementsAre(ffi::RecordAction::kCreate,
                                   ffi::RecordAction::kUpdate));
  EXPECT_THAT(observed_values,
              ElementsAre(Pair(kPreparedValue, kInitializedValue),
                          Pair(kPreparedValue, kInitializedValue)));
}

}  // namespace
}  // namespace xla::gpu
