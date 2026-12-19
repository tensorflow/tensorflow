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

#include "xla/pjrt/gpu/se_gpu_pjrt_compiler.h"

#include <array>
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
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "riegeli/bytes/string_reader.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/test.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/gpu/se_gpu_pjrt_client.h"
#include "xla/pjrt/gpu/se_gpu_topology_description.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mock_pjrt_client.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_gpu/xla_gpu_client_options.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/proto/topology_description.pb.h"
#include "xla/pjrt/se/stream_executor_executable.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/mock_compiled_module.h"
#include "xla/service/mock_compiler.h"
#include "xla/service/platform_util.h"
#include "xla/shape_layout.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/util/split_proto/split_proto_reader.h"

namespace xla {
namespace {
using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AllOf;
using ::testing::ByMove;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsNull;
using ::testing::Optional;
using ::testing::Property;
using ::testing::Return;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::Partially;

constexpr absl::string_view kFakeDeviceName = "Fake_device";
constexpr absl::string_view kFakePlatformVersion = "cuda 12030";

constexpr absl::string_view kProgram = R"(HloModule Computation

ENTRY Computation() -> s32[] {
  ROOT result = s32[] constant(2)
})";

constexpr absl::string_view mlir_str = R"mlir(
  module {
    func.func @main() -> tensor<i32> {
      %0 = mhlo.constant dense<2> : tensor<i32>
      return %0 : tensor<i32>
    }
  })mlir";

constexpr absl::string_view kMlirProgramWithAutoLayout = R"mlir(
  module {
    func.func @main(%arg0 : tensor<8xi32> {
      mhlo.layout_mode = "auto"}) -> tensor<i32> {
      %c = stablehlo.constant dense<0> : tensor<i32>
      %0 = stablehlo.reduce(%arg0 init: %c)
        applies stablehlo.add across dimensions = [0]
            : (tensor<8xi32>, tensor<i32>) -> tensor<i32>
      return %0 : tensor<i32>
    }
  })mlir";

absl::StatusOr<xla::XlaComputation> GetXlaComputation(
    absl::string_view program) {
  ABSL_ASSIGN_OR_RETURN(auto hlo_module,
                   xla::ParseAndReturnUnverifiedModule(program, {}));

  return XlaComputation(hlo_module->ToProto());
}

std::shared_ptr<xla::GpuTopology> GetGpuTopology(
    absl::string_view platform_version, int num_partitions,
    int num_hosts_per_partition, int num_devices_per_host,
    int core_count_per_chip) {
  return std::make_shared<xla::GpuTopology>(platform_version, num_partitions,
                                            num_hosts_per_partition,
                                            num_devices_per_host);
}

TEST(StreamExecutorGpuCompilerTest, NoClientXla) {
  StreamExecutorGpuCompiler compiler(CudaId());
  StreamExecutorGpuTopologyDescription topology(
      CudaId(), CudaName(), kFakePlatformVersion,
      GetGpuTopology(kFakeDeviceName, 1, 1, 2, 10));

  TF_ASSERT_OK_AND_ASSIGN(auto computation, GetXlaComputation(kProgram));
  EXPECT_THAT(compiler.Compile(xla::CompileOptions(), computation, topology,
                               /*client=*/nullptr),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(StreamExecutorGpuCompilerTest, TopologyNotSameXla) {
  StreamExecutorGpuCompiler compiler(CudaId());
  StreamExecutorGpuTopologyDescription target_topology(
      CudaId(), CudaName(), kFakePlatformVersion,
      GetGpuTopology(/*platform_version=*/"", /*num_partitions=*/1,
                     /*num_hosts_per_partition=*/4,
                     /*num_devices_per_host=*/4, /*core_count_per_chip=*/10));

  GpuClientOptions client_options;
  client_options.allowed_devices = {0};
  client_options.num_nodes = 3;
  client_options.enable_mock_nccl = true;
  client_options.mock_gpu_topology = "1x3x1";
  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetStreamExecutorGpuClient(client_options));
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* compile_time_topology,
                       client->GetTopologyDescription());
  ASSERT_THAT(compile_time_topology->ChipBounds(),
              IsOkAndHolds(PjRtDeviceDimensions{1, 3, 1}));

  TF_ASSERT_OK_AND_ASSIGN(auto computation, GetXlaComputation(kProgram));
  ASSERT_OK_AND_ASSIGN(xla::PjRtExecutableRef executable,
                       compiler.Compile(xla::CompileOptions(), computation,
                                        target_topology, client.get()));

  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());
  ASSERT_OK_AND_ASSIGN(ExecutableAndOptionsProto proto,
                       SerializedGpuExecutableFromString(serialized));
  gpu::GpuExecutableProto gpu_executable_proto;
  ASSERT_THAT(ReadSplitProto(std::make_unique<riegeli::StringReader<>>(
                                 proto.serialized_executable()),
                             gpu_executable_proto),
              IsOk());
  EXPECT_THAT(gpu_executable_proto.gpu_topology(),
              Partially(EqualsProto(target_topology.gpu_topology().ToProto())));
}

TEST(StreamExecutorGpuCompilerTest, SuccessXla) {
  StreamExecutorGpuCompiler compiler(CudaId());

  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetStreamExecutorGpuClient(GpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto computation, GetXlaComputation(kProgram));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
      client->CompileAndLoad(computation, xla::CompileOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          loaded_executable->Execute(
                              /*argument_handles=*/{{}}, /*options=*/{}));

  ASSERT_EQ(result.size(), 1);
  std::vector<std::unique_ptr<xla::PjRtBuffer>>& result_buffers = result[0];
  ASSERT_EQ(result_buffers.size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          result_buffers[0]->ToLiteral().Await());
  EXPECT_TRUE(
      LiteralTestUtil::Equal(LiteralUtil::CreateR0(2), *result_literal));
}

TEST(StreamExecutorGpuCompilerTest, NoClientMlir) {
  StreamExecutorGpuCompiler compiler(CudaId());

  auto context = std::make_unique<mlir::MLIRContext>();
  context->loadDialect<mlir::mhlo::MhloDialect, mlir::func::FuncDialect>();

  auto mlir_module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_str, context.get());

  StreamExecutorGpuTopologyDescription topology(
      CudaId(), CudaName(), kFakePlatformVersion,
      GetGpuTopology(kFakeDeviceName, 1, 1, 2, 10));

  EXPECT_THAT(compiler.Compile(xla::CompileOptions(),
                               MaybeOwningMlirModule(std::move(context),
                                                     std::move(mlir_module)),
                               topology,
                               /*client=*/nullptr),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(StreamExecutorGpuCompilerTest, TopologyNotSameMlir) {
  StreamExecutorGpuCompiler compiler(CudaId());

  auto context = std::make_unique<mlir::MLIRContext>();
  context->loadDialect<mlir::mhlo::MhloDialect, mlir::func::FuncDialect>();

  auto mlir_module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_str, context.get());

  StreamExecutorGpuTopologyDescription target_topology(
      CudaId(), CudaName(), kFakePlatformVersion,
      GetGpuTopology(/*platform_version=*/"", /*num_partitions=*/1,
                     /*num_hosts_per_partition=*/4,
                     /*num_devices_per_host=*/4, /*core_count_per_chip=*/10));

  GpuClientOptions client_options;
  client_options.allowed_devices = {0};
  client_options.num_nodes = 3;
  client_options.enable_mock_nccl = true;
  client_options.mock_gpu_topology = "1x3x1";
  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetStreamExecutorGpuClient(client_options));
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* compile_time_topology,
                       client->GetTopologyDescription());
  ASSERT_THAT(compile_time_topology->ChipBounds(),
              IsOkAndHolds(PjRtDeviceDimensions{1, 3, 1}));

  ASSERT_OK_AND_ASSIGN(
      xla::PjRtExecutableRef executable,
      compiler.Compile(
          xla::CompileOptions(),
          MaybeOwningMlirModule(std::move(context), std::move(mlir_module)),
          target_topology, client.get()));

  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());
  ASSERT_OK_AND_ASSIGN(ExecutableAndOptionsProto proto,
                       SerializedGpuExecutableFromString(serialized));
  gpu::GpuExecutableProto gpu_executable_proto;
  ASSERT_THAT(ReadSplitProto(std::make_unique<riegeli::StringReader<>>(
                                 proto.serialized_executable()),
                             gpu_executable_proto),
              IsOk());
  EXPECT_THAT(gpu_executable_proto.gpu_topology(),
              Partially(EqualsProto(target_topology.gpu_topology().ToProto())));
}

TEST(StreamExecutorGpuCompilerTest, SuccessMlir) {
  StreamExecutorGpuCompiler compiler(CudaId());

  auto context = std::make_unique<mlir::MLIRContext>();
  context->loadDialect<mlir::mhlo::MhloDialect, mlir::func::FuncDialect>();

  auto mlir_module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_str, context.get());

  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetStreamExecutorGpuClient(GpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
      client->CompileAndLoad(
          MaybeOwningMlirModule(std::move(context), std::move(mlir_module)),
          xla::CompileOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          loaded_executable->Execute(
                              /*argument_handles=*/{{}}, /*options=*/{}));

  ASSERT_EQ(result.size(), 1);
  std::vector<std::unique_ptr<xla::PjRtBuffer>>& result_buffers = result[0];
  ASSERT_EQ(result_buffers.size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          result_buffers[0]->ToLiteral().Await());
  EXPECT_TRUE(
      LiteralTestUtil::Equal(LiteralUtil::CreateR0(2), *result_literal));
}

TEST(StreamExecutorGpuCompilerTest, SuccessMlirCanBeSerialized) {
  StreamExecutorGpuCompiler compiler(CudaId());

  auto context = std::make_unique<mlir::MLIRContext>();
  context->loadDialect<mlir::mhlo::MhloDialect, mlir::func::FuncDialect>();

  auto mlir_module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_str, context.get());

  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetStreamExecutorGpuClient(GpuClientOptions()));

  StreamExecutorGpuTopologyDescription topology(
      CudaId(), CudaName(), kFakePlatformVersion,
      GetGpuTopology(kFakeDeviceName, 1, 1, 2, 10));

  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtExecutableRef executable,
      compiler.Compile(
          xla::CompileOptions(),
          MaybeOwningMlirModule(std::move(context), std::move(mlir_module)),
          topology, client.get()));

  TF_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          executable->SerializeExecutable());
  ASSERT_FALSE(serialized.empty());

  TF_ASSERT_OK_AND_ASSIGN(auto loaded_executable_from_serialized,
                          client->LoadSerializedExecutable(
                              serialized, std::nullopt, xla::LoadOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          loaded_executable_from_serialized->Execute(
                              /*argument_handles=*/{{}}, /*options=*/{}));

  ASSERT_EQ(result.size(), 1);
  std::vector<std::unique_ptr<xla::PjRtBuffer>>& result_buffers = result[0];
  ASSERT_EQ(result_buffers.size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          result_buffers[0]->ToLiteral().Await());
  EXPECT_TRUE(
      LiteralTestUtil::Equal(LiteralUtil::CreateR0(2), *result_literal));
}

TEST(StreamExecutorGpuCompilerTest, PlatformId) {
  constexpr PjRtPlatformId kPlatformId = PjRtPlatformId(1234);
  StreamExecutorGpuCompiler compiler(kPlatformId);
  EXPECT_EQ(compiler.pjrt_platform_id(), kPlatformId);
}

TEST(StreamExecutorGpuCompilerTest, GetTargetRuntimeAbiVersion) {
  absl::StatusOr<std::string> platform_name =
      xla::PlatformUtil::CanonicalPlatformName("gpu");
  if (!platform_name.ok() || *platform_name != "cuda") {
    GTEST_SKIP() << "GetTargetRuntimeAbiVersion is only supported for CUDA.";
  }

  // We compile a minimal program and check whether the executable's ABI version
  // is compatible with the runtime's ABI version.
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(auto computation, GetXlaComputation(kProgram));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
      client->CompileAndLoad(computation, xla::CompileOptions()));

  StreamExecutorGpuCompiler compiler(CudaId());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtRuntimeAbiVersion> runtime_abi_version,
      compiler.GetTargetRuntimeAbiVersion());
  EXPECT_EQ(runtime_abi_version->platform_id(), CudaId());

  ASSERT_OK_AND_ASSIGN(auto executable_abi_version,
                       loaded_executable->GetExecutable()->GetAbiVersion());
  EXPECT_OK(runtime_abi_version->IsCompatibleWith(*executable_abi_version));
}

std::vector<std::unique_ptr<CompiledModule>> MakeMockCompiledModule(
    std::shared_ptr<HloModule> hlo_module =
        std::make_shared<HloModule>("name", HloModuleConfig())) {
  auto mock_compiled_module = std::make_unique<MockCompiledModule>();
  EXPECT_CALL(*mock_compiled_module, shared_optimized_module())
      .WillRepeatedly(Return(hlo_module));
  std::vector<std::unique_ptr<CompiledModule>> aot_results;
  aot_results.push_back(std::move(mock_compiled_module));
  return aot_results;
}

TEST(StreamExecutorGpuCompilerTest, DevicelessCompilation) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  MockCompiler& mock_compiler_ref = *mock_compiler;

  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(auto gpu_target_config_proto,
                       gpu::GetGpuTargetConfig(gpu::GpuModel::H100_SXM));
  ASSERT_OK_AND_ASSIGN(auto gpu_target_config, gpu::GpuTargetConfig::FromProto(
                                                   gpu_target_config_proto));
  auto gpu_topology = std::make_shared<GpuTopology>(
      GetSingleDeviceGpuTopology(CudaName(), gpu_target_config));

  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, gpu_topology);

  auto hlo_module = std::make_shared<HloModule>("name", HloModuleConfig());

  // We expect that the underlying compiler is called with no executor given.
  EXPECT_CALL(mock_compiler_ref, PlatformId)
      .WillRepeatedly(Return(stream_executor::cuda::kCudaPlatformId));
  EXPECT_CALL(mock_compiler_ref, Compile).Times(0);
  EXPECT_CALL(mock_compiler_ref,
              CompileAheadOfTime(
                  _, Property(&AotCompilationOptions::executor, IsNull())))
      .WillOnce(Return(ByMove(MakeMockCompiledModule(hlo_module))));

  ASSERT_OK_AND_ASSIGN(XlaComputation computation, GetXlaComputation(kProgram));
  ASSERT_OK_AND_ASSIGN(
      PjRtExecutableRef executable,
      pjrt_compiler.Compile(CompileOptions(), computation, topology_description,
                            /*client=*/nullptr));
  EXPECT_THAT(executable->GetHloModules(),
              IsOkAndHolds(ElementsAre(hlo_module)));
}

TEST(StreamExecutorGpuCompilerTest, CrossCompilation) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  MockCompiler& mock_compiler_ref = *mock_compiler;

  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(auto gpu_target_config_proto,
                       gpu::GetGpuTargetConfig(gpu::GpuModel::H100_SXM));
  ASSERT_OK_AND_ASSIGN(auto gpu_target_config, gpu::GpuTargetConfig::FromProto(
                                                   gpu_target_config_proto));
  cpu::TargetMachineOptions host_target_machine_options(
      "some_triple", "some_cpu", "+some_feature,-some_other_feature");
  auto gpu_topology = std::make_shared<GpuTopology>(GetSingleDeviceGpuTopology(
      CudaName(), gpu_target_config, host_target_machine_options));

  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, gpu_topology);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  auto common_client = dynamic_cast<CommonPjRtClient*>(client.get());
  ASSERT_NE(common_client, nullptr);

  se::StreamExecutor* stream_executor =
      common_client->raw_client()
          ->down_cast<PjRtStreamExecutorRawClient>()
          ->client()
          ->backend()
          .default_stream_executor();

  auto hlo_module = std::make_shared<HloModule>("name", HloModuleConfig());

  // We expect that the underlying compiler is called with the executor from the
  // PjRt client.
  EXPECT_CALL(mock_compiler_ref, PlatformId)
      .WillRepeatedly(Return(stream_executor::cuda::kCudaPlatformId));
  EXPECT_CALL(mock_compiler_ref, Compile).Times(0);
  EXPECT_CALL(
      mock_compiler_ref,
      CompileAheadOfTime(
          _,
          ::testing::AllOf(
              Property(&AotCompilationOptions::executor, stream_executor),
              Property(&AotCompilationOptions::gpu_topology,
                       Optional(::testing::AllOf(
                           Property(&GpuTopology::host_target_machine_options,
                                    Optional(host_target_machine_options)),
                           Property(&GpuTopology::num_partitions, 1),
                           Property(&GpuTopology::num_hosts_per_partition, 1),
                           Property(&GpuTopology::num_devices_per_host, 1)))))))
      .WillOnce(Return(ByMove(MakeMockCompiledModule(hlo_module))));

  ASSERT_OK_AND_ASSIGN(XlaComputation computation, GetXlaComputation(kProgram));
  ASSERT_OK_AND_ASSIGN(
      PjRtExecutableRef executable,
      pjrt_compiler.Compile(CompileOptions(), computation, topology_description,
                            client.get()));
  EXPECT_THAT(executable->GetHloModules(),
              IsOkAndHolds(ElementsAre(hlo_module)));
}

absl::StatusOr<std::shared_ptr<GpuTopology>> GetSampleH100basedGpuTopology() {
  ABSL_ASSIGN_OR_RETURN(auto gpu_target_config_proto,
                   gpu::GetGpuTargetConfig(gpu::GpuModel::H100_SXM));
  ABSL_ASSIGN_OR_RETURN(auto gpu_target_config,
                   gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));
  cpu::TargetMachineOptions host_target_machine_options(
      "some_triple", "some_cpu", "+some_feature,-some_other_feature");
  return std::make_shared<GpuTopology>(GetSingleDeviceGpuTopology(
      CudaName(), gpu_target_config, host_target_machine_options));
}

MaybeOwningMlirModule GetMlirModuleWithAutoLayout() {
  auto context = std::make_unique<mlir::MLIRContext>();
  context->loadDialect<mlir::mhlo::MhloDialect, mlir::func::FuncDialect,
                       mlir::stablehlo::StablehloDialect>();
  auto mlir_module = mlir::parseSourceString<mlir::ModuleOp>(
      kMlirProgramWithAutoLayout, context.get());
  return MaybeOwningMlirModule(std::move(context), std::move(mlir_module));
}

TEST(StreamExecutorGpuCompilerTest, AutoLayoutIsPropagatedInCrossCompilation) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  MockCompiler& mock_compiler_ref = *mock_compiler;

  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<GpuTopology> gpu_topology,
                       GetSampleH100basedGpuTopology());

  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, gpu_topology);

  EXPECT_CALL(mock_compiler_ref, PlatformId)
      .WillRepeatedly(Return(stream_executor::cuda::kCudaPlatformId));
  EXPECT_CALL(mock_compiler_ref, Compile).Times(0);

  std::shared_ptr<HloModule> hlo_module;
  EXPECT_CALL(mock_compiler_ref, CompileAheadOfTime)
      .WillOnce([&](std::unique_ptr<HloModule> module,
                    const AotCompilationOptions& options) {
        hlo_module = std::move(module);
        return MakeMockCompiledModule(hlo_module);
      });

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtExecutableRef executable,
      pjrt_compiler.Compile(CompileOptions(), GetMlirModuleWithAutoLayout(),
                            topology_description, client.get()));
  ASSERT_NE(hlo_module, nullptr);
  EXPECT_THAT(hlo_module->entry_computation_layout().parameter_layouts(),
              ::testing::Each(::testing::Property(&ShapeLayout::AnyLayoutIsSet,
                                                  ::testing::IsFalse())))
      << "Expected no argument layouts on the following computation layout: "
      << hlo_module->entry_computation_layout().ToString();
}

TEST(StreamExecutorGpuCompilerTest,
     AutoLayoutIsPropagatedInDevicelessCompilation) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  MockCompiler& mock_compiler_ref = *mock_compiler;

  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<GpuTopology> gpu_topology,
                       GetSampleH100basedGpuTopology());

  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, std::move(gpu_topology));

  EXPECT_CALL(mock_compiler_ref, PlatformId)
      .WillRepeatedly(Return(stream_executor::cuda::kCudaPlatformId));
  EXPECT_CALL(mock_compiler_ref, Compile).Times(0);

  std::shared_ptr<HloModule> hlo_module;
  EXPECT_CALL(mock_compiler_ref, CompileAheadOfTime)
      .WillOnce([&](std::unique_ptr<HloModule> module,
                    const AotCompilationOptions& options) {
        hlo_module = std::move(module);
        return MakeMockCompiledModule(hlo_module);
      });

  ASSERT_OK_AND_ASSIGN(
      PjRtExecutableRef executable,
      pjrt_compiler.Compile(CompileOptions(), GetMlirModuleWithAutoLayout(),
                            topology_description, nullptr));
  ASSERT_NE(hlo_module, nullptr);
  EXPECT_THAT(hlo_module->entry_computation_layout().parameter_layouts(),
              ::testing::Each(::testing::Property(&ShapeLayout::AnyLayoutIsSet,
                                                  ::testing::IsFalse())))
      << "Expected no argument layouts on the following computation layout: "
      << hlo_module->entry_computation_layout().ToString();
}

TEST(StreamExecutorGpuCompilerTest,
     AutoLayoutIsPropagatedInEarlyExitCompilation) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  MockCompiler& mock_compiler_ref = *mock_compiler;

  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<GpuTopology> gpu_topology,
                       GetSampleH100basedGpuTopology());

  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, std::move(gpu_topology));

  EXPECT_CALL(mock_compiler_ref, PlatformId)
      .WillRepeatedly(Return(stream_executor::cuda::kCudaPlatformId));
  EXPECT_CALL(mock_compiler_ref, Compile).Times(0);

  std::shared_ptr<HloModule> hlo_module;
  EXPECT_CALL(mock_compiler_ref, CompileAheadOfTime)
      .WillOnce([&](std::unique_ptr<HloModule> module,
                    const AotCompilationOptions& options) {
        hlo_module = std::move(module);
        return MakeMockCompiledModule(hlo_module);
      });

  CompileOptions options{};
  options.executable_build_options.mutable_debug_options()
      ->set_xla_early_exit_with_layouts(true);

  ASSERT_OK_AND_ASSIGN(
      PjRtExecutableRef executable,
      pjrt_compiler.Compile(options, GetMlirModuleWithAutoLayout(),
                            topology_description, nullptr));
  ASSERT_NE(hlo_module, nullptr);
  EXPECT_THAT(hlo_module->entry_computation_layout().parameter_layouts(),
              ::testing::Each(::testing::Property(&ShapeLayout::AnyLayoutIsSet,
                                                  ::testing::IsFalse())))
      << "Expected no argument layouts on the following computation layout: "
      << hlo_module->entry_computation_layout().ToString();
}

TEST(StreamExecutorGpuCompilerTest, DisjointDeviceAssignmentCompile) {
  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetStreamExecutorGpuClient(GpuClientOptions()));
  if (client->platform_id() != CudaId()) {
    GTEST_SKIP() << "Test requires CUDA GPU client";
  }

  StreamExecutorGpuCompiler pjrt_compiler(CudaId());

  auto gpu_topology =
      std::make_shared<GpuTopology>(/*platform_version=*/"",
                                    /*num_partitions=*/1,
                                    /*num_hosts_per_partition=*/2,
                                    /*num_devices_per_host=*/1,
                                    /*gpu_target_config=*/std::nullopt);
  StreamExecutorGpuTopologyDescription topology(
      CudaId(), CudaName(), kFakePlatformVersion, gpu_topology);

  xla::CompileOptions options;
  xla::DeviceAssignment assignment(1, 1);
  assignment(0, 0) = 1;
  options.executable_build_options.set_device_assignment(assignment);

  ASSERT_OK_AND_ASSIGN(XlaComputation computation, GetXlaComputation(kProgram));

  EXPECT_THAT(
      pjrt_compiler.Compile(options, computation, topology, client.get()),
      absl_testing::IsOk());
}

TEST(StreamExecutorGpuCompilerTest, DeserializePjRtTopologyDescriptionSuccess) {
  StreamExecutorGpuTopologyDescription topology(
      CudaId(), CudaName(), kFakePlatformVersion,
      GetGpuTopology(kFakeDeviceName, 1, 1, 2, 10));
  ASSERT_OK_AND_ASSIGN(auto proto, topology.ToProto());

  std::string serialized_proto;
  ASSERT_TRUE(proto.SerializeToString(&serialized_proto));

  StreamExecutorGpuCompiler compiler(CudaId());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtTopologyDescription> deserialized_topology,
      compiler.DeserializePjRtTopologyDescription(serialized_proto));

  EXPECT_EQ(deserialized_topology->platform_name(), topology.platform_name());
  EXPECT_EQ(deserialized_topology->platform_id(), topology.platform_id());
  EXPECT_EQ(deserialized_topology->platform_version(), kFakePlatformVersion);
  EXPECT_EQ(deserialized_topology->DeviceDescriptions().size(),
            topology.DeviceDescriptions().size());
}

TEST(StreamExecutorGpuCompilerTest, DeserializeInvalidProtobufPayloadFails) {
  StreamExecutorGpuCompiler compiler(CudaId());
  auto status_or = compiler.DeserializePjRtTopologyDescription(
      "invalid_non_proto_binary_string");
  EXPECT_THAT(status_or,
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  ::testing::HasSubstr(
                      "Failed to parse StreamExecutorGpuTopologyDescription")));
}

TEST(StreamExecutorGpuCompilerTest, DeserializeMismatchedPlatformFails) {
  PjRtTopologyDescriptionProto cpu_proto;
  cpu_proto.set_platform_id(CpuId());
  cpu_proto.set_platform_name(CpuName());

  std::string serialized_cpu_proto;
  ASSERT_TRUE(cpu_proto.SerializeToString(&serialized_cpu_proto));

  StreamExecutorGpuCompiler compiler(CudaId());
  auto status_or =
      compiler.DeserializePjRtTopologyDescription(serialized_cpu_proto);
  EXPECT_THAT(status_or,
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  ::testing::HasSubstr("The platform is not a GPU platform")));
}

TEST(StreamExecutorGpuCompilerTest,
     DeserializeMissingPlatformSpecificTopologyFails) {
  PjRtTopologyDescriptionProto missing_payload_proto;
  missing_payload_proto.set_platform_id(CudaId());
  missing_payload_proto.set_platform_name(CudaName());

  std::string serialized_proto;
  ASSERT_TRUE(missing_payload_proto.SerializeToString(&serialized_proto));

  StreamExecutorGpuCompiler compiler(CudaId());
  auto status_or =
      compiler.DeserializePjRtTopologyDescription(serialized_proto);
  EXPECT_THAT(
      status_or,
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::HasSubstr(
              "The platform_specific_topology is not a GpuTopologyProto")));
}

TEST(StreamExecutorGpuCompilerTest,
     EarlyExitAfterConfigAssignmentIsPropagated) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  MockCompiler& mock_compiler_ref = *mock_compiler;

  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<GpuTopology> gpu_topology,
                       GetSampleH100basedGpuTopology());

  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, std::move(gpu_topology));

  EXPECT_CALL(mock_compiler_ref, PlatformId)
      .WillRepeatedly(Return(stream_executor::cuda::kCudaPlatformId));
  EXPECT_CALL(mock_compiler_ref, Compile).Times(0);

  std::shared_ptr<HloModule> hlo_module;
  AotCompilationOptions::EarlyExitPoint early_exit_point =
      AotCompilationOptions::EarlyExitPoint::kNone;
  EXPECT_CALL(mock_compiler_ref, CompileAheadOfTime)
      .WillOnce([&](std::unique_ptr<HloModule> module,
                    const AotCompilationOptions& options) {
        hlo_module = std::move(module);
        early_exit_point = options.early_exit_point();
        return MakeMockCompiledModule(hlo_module);
      });

  CompileOptions options{};
  options.executable_build_options.mutable_debug_options()
      ->set_xla_gpu_experimental_early_exit(
          DebugOptions::EARLY_EXIT_POINT_AFTER_CONFIG_ASSIGNMENT);

  ASSERT_OK_AND_ASSIGN(
      PjRtExecutableRef executable,
      pjrt_compiler.Compile(options, GetMlirModuleWithAutoLayout(),
                            topology_description, nullptr));
  ASSERT_NE(hlo_module, nullptr);
  EXPECT_EQ(early_exit_point,
            AotCompilationOptions::EarlyExitPoint::kAfterConfigAssignment);
}

TEST(StreamExecutorGpuCompilerTest, MutuallyExclusiveEarlyExitFlagsError) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<GpuTopology> gpu_topology,
                       GetSampleH100basedGpuTopology());

  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, std::move(gpu_topology));

  CompileOptions options{};
  options.executable_build_options.mutable_debug_options()
      ->set_xla_early_exit_with_layouts(true);
  options.executable_build_options.mutable_debug_options()
      ->set_xla_gpu_experimental_early_exit(
          DebugOptions::EARLY_EXIT_POINT_AFTER_CONFIG_ASSIGNMENT);

  EXPECT_THAT(
      pjrt_compiler.Compile(options, GetMlirModuleWithAutoLayout(),
                            topology_description, nullptr),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("mutually exclusive")));
}

TEST(StreamExecutorGpuCompilerTest,
     DevicelessCompilationRemapsInstructionIdsInProtoOrder) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  MockCompiler& mock_compiler_ref = *mock_compiler;

  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<GpuTopology> gpu_topology,
                       GetSampleH100basedGpuTopology());
  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, std::move(gpu_topology));

  EXPECT_CALL(mock_compiler_ref, PlatformId)
      .WillRepeatedly(Return(stream_executor::cuda::kCudaPlatformId));
  EXPECT_CALL(mock_compiler_ref, Compile).Times(0);

  std::shared_ptr<HloModule> hlo_module;
  EXPECT_CALL(mock_compiler_ref, CompileAheadOfTime)
      .WillOnce([&](std::unique_ptr<HloModule> module,
                    const AotCompilationOptions& options) {
        hlo_module = std::move(module);
        return MakeMockCompiledModule(hlo_module);
      });

  constexpr absl::string_view kTwoConstantsProgram = R"hlo(
HloModule Computation

ENTRY Computation() -> s32[] {
  a = s32[] constant(1)
  b = s32[] constant(2)
  ROOT result = s32[] add(a, b)
})hlo";
  ASSERT_OK_AND_ASSIGN(XlaComputation computation,
                       GetXlaComputation(kTwoConstantsProgram));
  HloModuleProto proto = computation.proto();
  ASSERT_EQ(proto.computations_size(), 1);
  HloComputationProto* entry = proto.mutable_computations(0);
  ASSERT_EQ(entry->instructions_size(), 3);

  // Assign sparse, reversed local IDs relative to proto.instructions() order so
  // preserving IDs and remapping them sequentially produce different orders.
  constexpr std::array<int32_t, 3> kNewLocalIds = {100, 50, 200};
  const std::string first_name = entry->instructions(0).name();
  const std::string second_name = entry->instructions(1).name();
  const std::string root_name = entry->instructions(2).name();
  absl::flat_hash_map<int64_t, int64_t> old_to_new_id;
  for (int i = 0; i < 3; ++i) {
    int64_t new_id = HloInstruction::CalculateUniqueId(
        static_cast<int32_t>(entry->id()), kNewLocalIds[i]);
    old_to_new_id[entry->instructions(i).id()] = new_id;
    entry->mutable_instructions(i)->set_id(new_id);
  }
  for (HloInstructionProto& instr : *entry->mutable_instructions()) {
    for (int64_t& operand_id : *instr.mutable_operand_ids()) {
      operand_id = old_to_new_id.at(operand_id);
    }
  }
  entry->set_root_id(old_to_new_id.at(entry->root_id()));

  ASSERT_OK(pjrt_compiler
                .Compile(CompileOptions(), XlaComputation(std::move(proto)),
                         topology_description, /*client=*/nullptr)
                .status());
  ASSERT_NE(hlo_module, nullptr);
  EXPECT_THAT(hlo_module->entry_computation()->instructions(),
              ElementsAre(AllOf(Property(&HloInstruction::name, first_name),
                                Property(&HloInstruction::local_id, 0)),
                          AllOf(Property(&HloInstruction::name, second_name),
                                Property(&HloInstruction::local_id, 1)),
                          AllOf(Property(&HloInstruction::name, root_name),
                                Property(&HloInstruction::local_id, 2))));
}

TEST(StreamExecutorGpuCompilerTest,
     DevicelessCompilationRejectsInvalidHloModule) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  MockCompiler& mock_compiler_ref = *mock_compiler;

  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<GpuTopology> gpu_topology,
                       GetSampleH100basedGpuTopology());

  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, std::move(gpu_topology));

  EXPECT_CALL(mock_compiler_ref, Compile).Times(0);
  EXPECT_CALL(mock_compiler_ref, CompileAheadOfTime).Times(0);

  constexpr absl::string_view kInvalidSelectAndScatter = R"hlo(
    HloModule InvalidSelectAndScatter

    select {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT cmp = pred[] compare(lhs, rhs), direction=GE
    }

    scatter {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY main {
      operand = f32[4] constant({1.0, 2.0, 3.0, 4.0})
      source = f32[3,5] parameter(0)
      init = f32[] constant(0.0)
      ROOT sas = f32[4] select-and-scatter(operand, source, init),
        window={size=2 stride=1}, select=select, scatter=scatter
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(XlaComputation computation,
                       GetXlaComputation(kInvalidSelectAndScatter));
  EXPECT_THAT(pjrt_compiler.Compile(CompileOptions(), computation,
                                    topology_description, /*client=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Source shape does not match")));
}

TEST(StreamExecutorGpuCompilerTest,
     DevicelessCompilationForwardsRunBackendOnlyFlag) {
  auto mock_compiler = std::make_unique<MockCompiler>();
  MockCompiler& mock_compiler_ref = *mock_compiler;

  StreamExecutorGpuCompiler pjrt_compiler(CudaId(), std::move(mock_compiler));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<GpuTopology> gpu_topology,
                       GetSampleH100basedGpuTopology());

  StreamExecutorGpuTopologyDescription topology_description(
      CudaId(), CudaName(), kFakePlatformVersion, std::move(gpu_topology));

  constexpr absl::string_view kMixedPrecisionAdd = R"hlo(
    HloModule MixedPrecisionAdd

    ENTRY main {
      p0 = f16[4] parameter(0)
      p1 = f16[4] parameter(1)
      ROOT add = f32[4] add(p0, p1)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(XlaComputation computation,
                       GetXlaComputation(kMixedPrecisionAdd));

  EXPECT_CALL(mock_compiler_ref, Compile).Times(0);
  EXPECT_CALL(mock_compiler_ref, CompileAheadOfTime).Times(0);

  CompileOptions default_options{};
  EXPECT_THAT(
      pjrt_compiler.Compile(default_options, computation, topology_description,
                            /*client=*/nullptr),
      StatusIs(
          absl::StatusCode::kInternal,
          HasSubstr("Expected instruction to have shape equal to f16[4]")));

  EXPECT_CALL(mock_compiler_ref, PlatformId)
      .WillRepeatedly(Return(stream_executor::cuda::kCudaPlatformId));
  EXPECT_CALL(mock_compiler_ref, CompileAheadOfTime)
      .WillOnce([&](std::unique_ptr<HloModule> module,
                    const AotCompilationOptions& options) {
        return MakeMockCompiledModule(std::move(module));
      });

  CompileOptions run_backend_only_options{};
  run_backend_only_options.executable_build_options.set_run_backend_only(true);
  EXPECT_THAT(pjrt_compiler.Compile(run_backend_only_options, computation,
                                    topology_description, /*client=*/nullptr),
              IsOk());
}

}  // namespace
}  // namespace xla
