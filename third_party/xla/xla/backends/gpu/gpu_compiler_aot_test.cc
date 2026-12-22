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
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/escaping.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/bytes/string_writer.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/gpu_executable.pb.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/tests/literal_test_util.h"
#include "xla/util/split_proto/split_executable_and_options_writer.h"
#include "xla/util/split_proto/split_proto_reader.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
using ::testing::IsEmpty;
using ::testing::Not;

class GpuAotCompilationTest : public HloPjRtGpuTestBase {
 protected:
  void SetUp() override {
    HloPjRtGpuTestBase::SetUp();
    debug_options_ = GetDebugOptionsForTest();
  }

  DebugOptions debug_options_;
};

TEST_F(GpuAotCompilationTest, ExportAndLoadExecutable) {
  const absl::string_view hlo_string = R"hlo(
    HloModule Test

    ENTRY main {
      a = f32[100, 200]parameter(0)
      ROOT b = f32[100, 200] copy(a)
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  // Compile AOT.
  AotCompilationOptions aot_options(stream_executor_platform_id());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("", gpu_target_config()));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler()->CompileAheadOfTime(std::move(module), aot_options));

  // Serialize-deserialize AOT compilation result.
  ASSERT_OK_AND_ASSIGN(std::string serialized_aot_result,
                       aot_results[0]->SerializeAsString());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CompiledModule> aot_result,
      compiler()->LoadAotCompilationResult(serialized_aot_result));

  // Load Executable from AOT compilation result.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      std::move(*aot_result)
          .LoadExecutable(stream_executor_platform_id(), device_description(),
                          debug_options_));

  auto* gpu_executable = dynamic_cast<GpuExecutable*>(executable.get());
  ASSERT_NE(gpu_executable, nullptr);
  EXPECT_THAT(gpu_executable->buffer_allocations_debug_summary(),
              Not(IsEmpty()));
}

TEST_F(GpuAotCompilationTest, AotCompilationWithoutGpuDevice) {
  const absl::string_view hlo_string = R"hlo(
    HloModule Test

    ENTRY main {
      a = f32[100, 200] parameter(0)
      ROOT b = f32[100, 200] copy(a)
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  // Stream executor is not passed as an option.
  AotCompilationOptions aot_options(stream_executor_platform_id());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("", gpu_target_config()));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler()->CompileAheadOfTime(std::move(module), aot_options));

  // Serialize-deserialize AOT compilation result.
  ASSERT_OK_AND_ASSIGN(std::string serialized_aot_result,
                       aot_results[0]->SerializeAsString());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CompiledModule> aot_result,
      compiler()->LoadAotCompilationResult(serialized_aot_result));

  // Load Executable from AOT compilation result.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      std::move(*aot_result)
          .LoadExecutable(stream_executor_platform_id(), device_description(),
                          debug_options_));
}

namespace {

using ::mlir::ArrayRef;
using ::mlir::NamedAttribute;

std::string CreateTritonCustomCallBackendConfig() {
  mlir::MLIRContext context_;
  mlir::Builder builder(&context_);

  // Create the backend_config for the triton custom call.
  const std::string kMLIRText = R"mlir(
    module {
      tt.func public @add_one(%arg0: !tt.ptr<f32> {tt.divisibility = 32 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 32 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 32 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 32 : i32}) {
        %0 = tt.get_program_id x : i32
        %1 = tt.load %arg0 {cache = 1 : i32, evict = 1 : i32, isVolatile = false} : !tt.ptr<f32>
        %2 = tt.load %arg1 {cache = 1 : i32, evict = 1 : i32, isVolatile = false} : !tt.ptr<f32>
        %cst = arith.constant 1.000000e+00 : f32
        %3 = arith.addf %1, %cst : f32
        tt.store %arg2, %3 {cache = 1 : i32, evict = 1 : i32} : !tt.ptr<f32>
        tt.store %arg3, %2 {cache = 1 : i32, evict = 1 : i32} : !tt.ptr<f32>
        tt.return
      }
    }
  )mlir";

  NamedAttribute name =
      builder.getNamedAttr("name", builder.getStringAttr("add_one"));
  NamedAttribute ir =
      builder.getNamedAttr("ir", builder.getStringAttr(kMLIRText));
  NamedAttribute num_stages =
      builder.getNamedAttr("num_stages", builder.getI32IntegerAttr(3));
  NamedAttribute num_warps =
      builder.getNamedAttr("num_warps", builder.getI32IntegerAttr(4));
  NamedAttribute grid_x =
      builder.getNamedAttr("grid_x", builder.getI32IntegerAttr(1));
  NamedAttribute grid_y =
      builder.getNamedAttr("grid_y", builder.getI32IntegerAttr(1));
  NamedAttribute grid_z =
      builder.getNamedAttr("grid_z", builder.getI32IntegerAttr(1));
  NamedAttribute debug =
      builder.getNamedAttr("debug", builder.getBoolAttr(false));

  std::vector<NamedAttribute> attributes = {
      name, ir, num_stages, num_warps, grid_x, grid_y, grid_z, debug};
  ArrayRef<NamedAttribute> attributesRef(attributes);
  mlir::DictionaryAttr backend_config =
      mlir::DictionaryAttr::get(&context_, attributesRef);

  // Parse the backend_config into a string.
  std::string backend_config_str;
  llvm::raw_string_ostream(backend_config_str) << backend_config;

  return backend_config_str;
}

}  // namespace

TEST_F(GpuAotCompilationTest, ExportAndLoadExecutableWithTriton) {
  auto triton_support = EnsureTritonSupportsComputeCapability(
      device_description().gpu_compute_capability());
  if (!triton_support.ok()) {
    GTEST_SKIP() << triton_support;
  }

  const absl::string_view hlo_string_template = R"hlo(
    HloModule Test

    ENTRY main {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT c = (f32[],f32[]) custom-call(a, b), custom_call_target="__gpu$xla.gpu.triton", backend_config="%s"
    }
    )hlo";

  std::string hlo_string =
      absl::StrFormat(hlo_string_template,
                      absl::CEscape(CreateTritonCustomCallBackendConfig()));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  // Compile AOT.
  AotCompilationOptions aot_options(stream_executor_platform_id());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("", gpu_target_config()));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler()->CompileAheadOfTime(std::move(module), aot_options));

  // Serialize-deserialize AOT compilation result.
  ASSERT_OK_AND_ASSIGN(std::string serialized_aot_result,
                       aot_results[0]->SerializeAsString());

  // Load and execute via PjRt test runner.
  ExecutableAndOptionsProto proto;
  *proto.mutable_serialized_executable() = std::move(serialized_aot_result);
  proto.set_pjrt_client_name("PjRtStreamExecutorClient");
  proto.mutable_compile_options()
      ->mutable_executable_build_options()
      ->set_num_replicas(1);
  proto.mutable_compile_options()
      ->mutable_executable_build_options()
      ->set_num_partitions(1);
  std::string serialized_split_proto;
  ASSERT_OK(WriteSplitExecutableAndOptions(
      proto,
      std::make_unique<riegeli::StringWriter<>>(&serialized_split_proto)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> executable,
      test_runner().DeserializeExecutable(serialized_split_proto));

  const xla::Literal literal_1 = xla::LiteralUtil::CreateR0<float>(1.0f);
  const xla::Literal literal_2 = xla::LiteralUtil::CreateR0<float>(2.0f);
  const xla::Literal literal_3 = xla::LiteralUtil::CreateR0<float>(3.0f);

  ASSERT_OK_AND_ASSIGN(Literal result,
                       test_runner().ExecuteWithExecutable(
                           executable.get(), {&literal_1, &literal_3}));

  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::MakeTuple({&literal_2, &literal_3}), result));
}

TEST_F(GpuAotCompilationTest, ExportAndLoadExecutableWithRngGetAndUpdateState) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule RngAotTest

    async_rng {
      ROOT s = u64[2]{0} rng-get-and-update-state(), delta=65536
    }

    ENTRY main {
      first = u64[2]{0} rng-get-and-update-state(), delta=131072
      second = u64[2]{0} call(), to_apply=async_rng,
        frontend_attributes={_xla_stream_annotation="1",inlineable="false"}
      ROOT tuple = (u64[2]{0}, u64[2]{0}) tuple(first, second)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  AotCompilationOptions aot_options(stream_executor_platform_id());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("", gpu_target_config()));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler()->CompileAheadOfTime(std::move(module), aot_options));
  ASSERT_OK_AND_ASSIGN(std::string serialized_aot_result,
                       aot_results[0]->SerializeAsString());

  // Verify the AOT result emits RngGetAndUpdateStateThunkProto (both at top
  // level and inside the annotated AsyncStartThunk) with no device binary.
  GpuExecutableProto gpu_exec_proto;
  ASSERT_OK(ReadSplitProto(
      std::make_unique<riegeli::StringReader<>>(serialized_aot_result),
      gpu_exec_proto));
  EXPECT_THAT(gpu_exec_proto.binary(), IsEmpty());
  int top_level_rng_thunks = 0;
  int async_rng_thunks = 0;
  for (const ThunkProto& thunk : gpu_exec_proto.thunks()) {
    if (thunk.has_rng_get_and_update_state_thunk()) {
      ++top_level_rng_thunks;
    } else if (thunk.has_async_start_thunk()) {
      for (const ThunkProto& inner :
           thunk.async_start_thunk().thunks().thunks()) {
        if (inner.has_rng_get_and_update_state_thunk()) {
          ++async_rng_thunks;
        }
      }
    }
  }
  EXPECT_EQ(top_level_rng_thunks, 1);
  EXPECT_EQ(async_rng_thunks, 1);

  ExecutableAndOptionsProto proto;
  *proto.mutable_serialized_executable() = std::move(serialized_aot_result);
  proto.set_pjrt_client_name("PjRtStreamExecutorClient");
  proto.mutable_compile_options()
      ->mutable_executable_build_options()
      ->set_num_replicas(1);
  proto.mutable_compile_options()
      ->mutable_executable_build_options()
      ->set_num_partitions(1);
  std::string serialized_split_proto;
  ASSERT_OK(WriteSplitExecutableAndOptions(
      proto,
      std::make_unique<riegeli::StringWriter<>>(&serialized_split_proto)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> executable,
      test_runner().DeserializeExecutable(serialized_split_proto));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> other_executable,
      test_runner().DeserializeExecutable(serialized_split_proto));

  constexpr uint64_t kInit = 0x7012395ULL;
  constexpr uint64_t kDeltaFirst = 131072ULL;
  constexpr uint64_t kDeltaSecond = 65536ULL;
  auto expect_run = [](Literal& result, uint64_t base) {
    std::vector<Literal> outputs = result.DecomposeTuple();
    ASSERT_EQ(outputs.size(), 2);
    EXPECT_EQ(outputs[0].Get<uint64_t>({1}), 0ULL);
    EXPECT_EQ(outputs[1].Get<uint64_t>({1}), 0ULL);
    if (outputs[0].Get<uint64_t>({0}) == base) {
      EXPECT_EQ(outputs[1].Get<uint64_t>({0}), base + kDeltaFirst);
    } else {
      EXPECT_EQ(outputs[1].Get<uint64_t>({0}), base);
      EXPECT_EQ(outputs[0].Get<uint64_t>({0}), base + kDeltaSecond);
    }
  };

  ASSERT_OK_AND_ASSIGN(Literal result1,
                       test_runner().ExecuteWithExecutable(
                           executable.get(), absl::Span<const Literal>{}));
  expect_run(result1, kInit);

  ASSERT_OK_AND_ASSIGN(Literal result2,
                       test_runner().ExecuteWithExecutable(
                           executable.get(), absl::Span<const Literal>{}));
  expect_run(result2, kInit + kDeltaFirst + kDeltaSecond);

  // A separately deserialized executable maintains its own RngState.
  ASSERT_OK_AND_ASSIGN(
      Literal other_result,
      test_runner().ExecuteWithExecutable(other_executable.get(),
                                          absl::Span<const Literal>{}));
  expect_run(other_result, kInit);
}

}  // namespace gpu
}  // namespace xla
