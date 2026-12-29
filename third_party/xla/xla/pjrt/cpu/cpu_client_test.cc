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

#include <array>
#include <numeric>

#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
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
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/collectives/in_process_collectives.h"
#include "xla/ffi/ffi.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/cpu/cpu_client.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/host_to_device_transfer_manager.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_execute_options.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"

#define EIGEN_USE_THREADS
#include "unsupported/Eigen/CXX11/Tensor"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::IsFalse;
using ::testing::Ne;
using ::testing::Not;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

static absl::Status TestError(ffi::AnyBuffer, ffi::Result<ffi::AnyBuffer>,
                              ffi::Result<ffi::AnyBuffer>) {
  return absl::InternalError("test error.");
}

XLA_FFI_DEFINE_HANDLER(kTestError, TestError,
                       ffi::Ffi::Bind()
                           .Arg<ffi::AnyBuffer>()  // in
                           .Ret<ffi::AnyBuffer>()  // out0
                           .Ret<ffi::AnyBuffer>()  // out1
);

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test$$TestError", "Host",
                         kTestError);

TEST(PjRtCpuClientTest, MemorySpace) {
  CpuClientOptions options;
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(std::move(options)));
  ASSERT_GE(client->devices().size(), 1);

  ASSERT_EQ(client->memory_spaces().size(),
            client->addressable_devices().size() * 4);
  for (auto* device : client->devices()) {
    TF_ASSERT_OK_AND_ASSIGN(auto* default_memory_space,
                            device->default_memory_space());
    EXPECT_EQ(default_memory_space->kind(), CpuDeviceMemorySpace::kKind);
    EXPECT_EQ(default_memory_space->kind_id(), CpuDeviceMemorySpace::kKindId);
    EXPECT_THAT(device->memory_space_by_kind(CpuDeviceMemorySpace::kKind),
                absl_testing::IsOkAndHolds(default_memory_space));

    TF_ASSERT_OK_AND_ASSIGN(
        auto cpu_device_memory_space,
        device->memory_space_by_kind(CpuDeviceMemorySpace::kKind));
    TF_ASSERT_OK_AND_ASSIGN(
        auto pinned_host_memory_space,
        device->memory_space_by_kind(PinnedHostMemorySpace::kKind));
    TF_ASSERT_OK_AND_ASSIGN(
        auto unpinned_host_memory_space,
        device->memory_space_by_kind(UnpinnedHostMemorySpace::kKind));
    ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * swap_memory_space,
                         device->memory_space_by_kind(SwapMemorySpace::kKind));
    EXPECT_THAT(device->memory_spaces(),
                ElementsAre(cpu_device_memory_space, pinned_host_memory_space,
                            unpinned_host_memory_space, swap_memory_space));
  }
}

TEST(PjRtCpuClientTest, DonationWithExecutionError) {
  static constexpr char kProgram[] =
      R"(
HloModule DonationWithExecutionError,
          input_output_alias={ {}: (0, {}, must-alias) }

ENTRY DonationWithExecutionError() -> f32[2, 2] {
    %input = f32[2, 2] parameter(0)
    %custom-call = (f32[2, 2], u8[0]) custom-call(%input),
                      custom_call_target="__xla_test$$TestError",
                      api_version=API_VERSION_TYPED_FFI,
                      output_to_operand_aliasing={{0}: (0, {})}
    ROOT %result = f32[2, 2] get-tuple-element(%custom-call), index=0
})";

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, {}));

  TF_ASSERT_OK_AND_ASSIGN(auto fingerprint,
                          pjrt_executable->FingerprintExecutable());
  ASSERT_TRUE(!fingerprint.empty());

  std::vector<float> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  auto result = pjrt_executable->Execute(/*argument_handles=*/{{buffer.get()}},
                                         /*options=*/{});
  ASSERT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(), HasSubstr("test error."));

  result = pjrt_executable->Execute(/*argument_handles=*/{{buffer.get()}},
                                    /*options=*/{});
  ASSERT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("Buffer has been deleted or donated."));
}

TEST(PjRtCpuClientTest, RuntimeDonationDenial) {
  static constexpr char kProgram[] =
      R"(
HloModule RuntimeDonationDenial,
          input_output_alias={ {}: (0, {}, may-alias) }

ENTRY RuntimeDonationDenial() -> f32[2, 2] {
    ROOT %param = f32[2, 2] parameter(0)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, {}));

  TF_ASSERT_OK_AND_ASSIGN(auto fingerprint,
                          pjrt_executable->FingerprintExecutable());
  ASSERT_TRUE(!fingerprint.empty());

  std::vector<float> data(4, 0);
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  {
    ExecuteOptions options;
    options.non_donatable_input_indices.insert(0);
    auto result = pjrt_executable->Execute(
        /*argument_handles=*/{{buffer.get()}}, options);
    TF_ASSERT_OK(result);

    EXPECT_FALSE(buffer->IsDeleted());
  }

  {
    ExecuteOptions options;
    auto result = pjrt_executable->Execute(
        /*argument_handles=*/{{buffer.get()}}, options);
    TF_ASSERT_OK(result);

    EXPECT_TRUE(buffer->IsDeleted());
  }
}

TEST(PjRtCpuClientTest, DonateWithExternalReference) {
  static constexpr char kProgram[] =
      R"(
HloModule DonateWithExternalReference,
          input_output_alias={ {}: (0, {}, may-alias) }

ENTRY DonateWithExternalReference() -> f32[2, 2] {
    %param = f32[2, 2] parameter(0)
    %one = f32[] constant(1.0)
    %one_bcast = f32[2, 2] broadcast(%one), dimensions={}
    ROOT %result = f32[2, 2] add(%param, %one_bcast)
})";

  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                       client->CompileAndLoad(xla_computation, {}));

  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, client->memory_spaces()[0],
          /*device_layout=*/nullptr));

  ASSERT_OK_AND_ASSIGN(auto external_ref, buffer->AcquireExternalReference());
  const float* ext_data =
      static_cast<const float*>(external_ref->OpaqueDeviceMemoryDataPointer());

  ASSERT_OK_AND_ASSIGN(auto result, pjrt_executable->Execute(
                                        /*argument_handles=*/{{buffer.get()}},
                                        /*options=*/{}));
  // Even though an external reference prevented in-place buffer reuse and
  // forced a fallback copy, the donated PjRtBuffer itself must be marked
  // deleted while the external reference's underlying memory remains intact.
  EXPECT_TRUE(buffer->IsDeleted());
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 1);
  ASSERT_OK_AND_ASSIGN(auto result_literal, result[0][0]->ToLiteral().Await());
  EXPECT_EQ(*result_literal,
            LiteralUtil::CreateR2<float>({{2.0f, 3.0f}, {4.0f, 5.0f}}));
  EXPECT_THAT(absl::MakeConstSpan(ext_data, 4),
              ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
}

TEST(PjRtCpuClientTest, DonateMutableViewOfDeviceBuffer) {
  static constexpr char kProgram[] = R"hlo(
HloModule DonateMutableViewOfDeviceBuffer,
  input_output_alias={ {}: (0, {}, may-alias) }

ENTRY DonateMutableViewOfDeviceBuffer() -> f32[2, 2] {
  %param = f32[2, 2] parameter(0)
  %one = f32[] constant(1.0)
  %one_bcast = f32[2, 2] broadcast(%one), dimensions={}
  ROOT %result = f32[2, 2] add(%param, %one_bcast)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> pjrt_executable,
                       client->CompileAndLoad(xla_computation, {}));

  alignas(64) std::array<float, 4> data = {1.0f, 2.0f, 3.0f, 4.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  absl::Notification deleted;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->CreateViewOfDeviceBuffer(
          data.data(), shape, client->memory_spaces()[0],
          [&deleted]() { deleted.Notify(); }, /*stream=*/std::nullopt,
          /*is_mutable=*/true));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
      pjrt_executable->Execute(/*argument_handles=*/{{buffer.get()}},
                               /*options=*/{}));
  EXPECT_TRUE(buffer->IsDeleted());
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 1);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result_literal,
                       result[0][0]->ToLiteral().Await());
  EXPECT_EQ(*result_literal,
            LiteralUtil::CreateR2<float>({{2.0f, 3.0f}, {4.0f, 5.0f}}));
  EXPECT_THAT(client->UnsafeBufferPointer(result[0][0].get()),
              IsOkAndHolds(absl::bit_cast<std::uintptr_t>(data.data())));
  EXPECT_THAT(data, ElementsAre(2.0f, 3.0f, 4.0f, 5.0f));
  EXPECT_FALSE(deleted.HasBeenNotified());

  result.clear();
  buffer.reset();
  deleted.WaitForNotification();
}

TEST(PjRtCpuClientTest, DonateImmutableViewOfDeviceBuffer) {
  static constexpr char kProgram[] = R"hlo(
HloModule DonateImmutableViewOfDeviceBuffer,
  input_output_alias={ {}: (0, {}, may-alias) }

ENTRY DonateImmutableViewOfDeviceBuffer() -> f32[2, 2] {
  %param = f32[2, 2] parameter(0)
  %one = f32[] constant(1.0)
  %one_bcast = f32[2, 2] broadcast(%one), dimensions={}
  ROOT %result = f32[2, 2] add(%param, %one_bcast)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> pjrt_executable,
                       client->CompileAndLoad(xla_computation, {}));

  alignas(64) std::array<float, 4> data = {1.0f, 2.0f, 3.0f, 4.0f};
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  absl::Notification deleted;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->CreateViewOfDeviceBuffer(
                           data.data(), shape, client->memory_spaces()[0],
                           [&deleted]() { deleted.Notify(); }));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
      pjrt_executable->Execute(/*argument_handles=*/{{buffer.get()}},
                               /*options=*/{}));
  EXPECT_TRUE(buffer->IsDeleted());
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 1);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result_literal,
                       result[0][0]->ToLiteral().Await());
  EXPECT_EQ(*result_literal,
            LiteralUtil::CreateR2<float>({{2.0f, 3.0f}, {4.0f, 5.0f}}));
  EXPECT_THAT(client->UnsafeBufferPointer(result[0][0].get()),
              IsOkAndHolds(Ne(absl::bit_cast<std::uintptr_t>(data.data()))));
  EXPECT_THAT(data, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));

  buffer.reset();
  deleted.WaitForNotification();
}

TEST(PjRtCpuClientTest, ArgumentMemorySpace) {
  static constexpr char kProgram[] = R"(
    HloModule add
    ENTRY add {
      x = f32[3,2] parameter(0)
      y = f32[3,2] parameter(1)
      ROOT add = f32[3,2] add(x, y)
    })";

  CpuClientOptions cpu_options;
  cpu_options.cpu_device_count = 1;
  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetPjRtCpuClient(std::move(cpu_options)));
  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));

  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, {}));

  for (auto* const memory_space : client->devices()[0]->memory_spaces()) {
    auto arg0 =
        LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}});
    auto arg1 = LiteralUtil::CreateR2<float>(
        {{10.0, 20.0}, {30.0, 40.0}, {50.0, 60.0}});
    TF_ASSERT_OK_AND_ASSIGN(auto buffer1,
                            client->BufferFromHostLiteral(arg0, memory_space));
    TF_ASSERT_OK_AND_ASSIGN(auto buffer2,
                            client->BufferFromHostLiteral(arg1, memory_space));

    if (memory_space->kind_id() == SwapMemorySpace::kKindId) {
      EXPECT_THAT(pjrt_executable->Execute(
                      /*argument_handles=*/{{buffer1.get(), buffer2.get()}},
                      /*options=*/{}),
                  StatusIs(absl::StatusCode::kInvalidArgument));
      continue;
    }

    TF_ASSERT_OK_AND_ASSIGN(
        auto result, pjrt_executable->Execute(
                         /*argument_handles=*/{{buffer1.get(), buffer2.get()}},
                         /*options=*/{}));
    ASSERT_EQ(result.size(), 1);
    ASSERT_EQ(result[0].size(), 1);

    TF_ASSERT_OK_AND_ASSIGN(auto result_literal,
                            result[0][0]->ToLiteral().Await());
    EXPECT_EQ(*result_literal, LiteralUtil::CreateR2<float>(
                                   {{11.0, 22.0}, {33.0, 44.0}, {55.0, 66.0}}));
  }
}

TEST(PjRtCpuClientTest, HloSnapshot) {
  static constexpr char kProgram[] = R"(
    HloModule add
    ENTRY add {
      x = f32[3,2] parameter(0)
      y = f32[3,2] parameter(1)
      ROOT add = f32[3,2] add(x, y)
    })";

  CpuClientOptions cpu_options;
  cpu_options.cpu_device_count = 1;
  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetPjRtCpuClient(std::move(cpu_options)));
  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));

  std::string dir = tsl::io::JoinPath(tsl::testing::TmpDir(), "HloSnapshot");
  xla::CompileOptions options;
  auto* debug_opts = options.executable_build_options.mutable_debug_options();
  debug_opts->set_xla_dump_to(dir);
  debug_opts->set_xla_dump_hlo_snapshots(true);
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, options));

  std::vector<float> data1{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::vector<float> data2{10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
  Shape shape = ShapeUtil::MakeShape(F32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer1,
      client->BufferFromHostBuffer(
          data1.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer2,
      client->BufferFromHostBuffer(
          data2.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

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
}

TEST(PjRtCpuClientTest, UnoptimizedHloSnapshot) {
  static constexpr absl::string_view kProgram = R"(
    module {
      func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<3x2xf32>) -> tensor<3x2xf32> {
        %0 = mhlo.add %arg0, %arg1 : tensor<3x2xf32>
        return %0 : tensor<3x2xf32>
      }
    })";

  CpuClientOptions cpu_options;
  cpu_options.cpu_device_count = 1;
  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetPjRtCpuClient(std::move(cpu_options)));

  std::string dir =
      tsl::io::JoinPath(tsl::testing::TmpDir(), "UnoptimizedHloSnapshot");
  xla::CompileOptions options;
  auto* debug_opts = options.executable_build_options.mutable_debug_options();
  debug_opts->set_xla_dump_to(dir);
  debug_opts->set_xla_dump_hlo_snapshots(true);
  debug_opts->set_xla_dump_hlo_unoptimized_snapshots(true);

  auto context = std::make_unique<mlir::MLIRContext>();
  context->loadDialect<mlir::func::FuncDialect, mlir::mhlo::MhloDialect>();
  auto mlir_module =
      mlir::parseSourceString<mlir::ModuleOp>(kProgram, context.get());

  TF_ASSERT_OK_AND_ASSIGN(
      auto pjrt_executable,
      client->CompileAndLoad(
          MaybeOwningMlirModule(std::move(context), std::move(mlir_module)),
          options));

  std::vector<float> data1{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::vector<float> data2{10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
  Shape shape = ShapeUtil::MakeShape(F32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer1,
      client->BufferFromHostBuffer(
          data1.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer2,
      client->BufferFromHostBuffer(
          data2.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  auto result = pjrt_executable->Execute(
      /*argument_handles=*/{{buffer1.get(), buffer2.get()}},
      /*options=*/{});
  ASSERT_TRUE(result.ok());

  tsl::FileSystem* fs;
  ASSERT_TRUE(tsl::Env::Default()->GetFileSystemForFile(dir, &fs).ok());

  std::vector<std::string> paths;
  ASSERT_TRUE(
      fs->GetMatchingPaths(dir + "/*.hlo_unoptimized_snapshot.*", &paths).ok());
  ASSERT_EQ(paths.size(), 1);

  HloUnoptimizedSnapshot snapshot;
  ASSERT_TRUE(
      tsl::ReadBinaryProto(tsl::Env::Default(), paths[0], &snapshot).ok());

  ASSERT_EQ(*Literal::CreateFromProto(snapshot.partitions(0).arguments(0)),
            LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}}));
  ASSERT_EQ(
      *Literal::CreateFromProto(snapshot.partitions(0).arguments(1)),
      LiteralUtil::CreateR2<float>({{10.0, 20.0}, {30.0, 40.0}, {50.0, 60.0}}));
}

TEST(PjRtCpuClientTest, DumpOnDeserialize) {
  static constexpr char kProgram[] = R"(
    HloModule add
    ENTRY add {
      x = f32[3,2] parameter(0)
      y = f32[3,2] parameter(1)
      ROOT add = f32[3,2] add(x, y)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());

  tsl::Env* env = tsl::Env::Default();
  EXPECT_TRUE(env);
  std::string compile_dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&compile_dump_dir));
  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_to(compile_dump_dir);
  TF_ASSERT_OK_AND_ASSIGN(
      auto executable,
      client->CompileAndLoad(xla_computation, compile_options));
  std::string compile_dump_name, compile_dump_contents;
  {
    std::vector<std::string> matches;
    TF_ASSERT_OK(env->GetMatchingPaths(
        tsl::io::JoinPath(compile_dump_dir, "*after_optimizations.txt"),
        &matches));
    EXPECT_THAT(matches, ::testing::SizeIs(1));
    compile_dump_name = std::move(matches.front());
    TF_ASSERT_OK(
        tsl::ReadFileToString(env, compile_dump_name, &compile_dump_contents));
  }

  TF_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          executable->SerializeExecutable());

  std::string deserialize_dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&deserialize_dump_dir));
  EXPECT_NE(compile_dump_dir, deserialize_dump_dir);
  CompileOptions deserialize_options;
  deserialize_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_to(deserialize_dump_dir);
  LoadOptions load_options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> reloaded_executable,
      client->LoadSerializedExecutable(serialized, deserialize_options,
                                       load_options));
  std::string deserialize_dump_name, deserialize_dump_contents;
  {
    std::vector<std::string> matches;
    TF_ASSERT_OK(env->GetMatchingPaths(
        tsl::io::JoinPath(deserialize_dump_dir, "*after_optimizations.txt"),
        &matches));
    EXPECT_THAT(matches, ::testing::SizeIs(1));
    deserialize_dump_name = std::move(matches.front());
    TF_ASSERT_OK(tsl::ReadFileToString(env, deserialize_dump_name,
                                       &deserialize_dump_contents));
  }
  EXPECT_EQ(compile_dump_contents, deserialize_dump_contents);
}

struct SnapshotLiterals {
  std::vector<Literal> arguments;
  Literal result;
};

absl::Status ExecuteSingleOutput(PjRtLoadedExecutable& executable,
                                 PjRtBuffer* arg0, PjRtBuffer* arg1) {
  absl::StatusOr<std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>> result =
      executable.Execute({{arg0, arg1}}, /*options=*/{});
  if (!result.ok()) {
    return result.status();
  }
  if (result->size() != 1) {
    return Internal("Expected 1 replica/device result, got %d.",
                    result->size());
  }
  if ((*result)[0].size() != 1) {
    return Internal("Expected 1 output buffer, got %d.", (*result)[0].size());
  }
  return (*result)[0][0]->GetReadyFuture().Await();
}

absl::StatusOr<std::vector<std::string>> GetSnapshotPaths(
    tsl::Env* env, absl::string_view dir) {
  std::vector<std::string> paths;
  absl::Status status =
      env->GetMatchingPaths(tsl::io::JoinPath(dir, "*.snapshot.*.pb"), &paths);
  if (!status.ok()) {
    return status;
  }
  return paths;
}

absl::StatusOr<SnapshotLiterals> ReadSnapshotLiterals(tsl::Env* env,
                                                      absl::string_view path) {
  HloSnapshot snapshot;
  absl::Status status = tsl::ReadBinaryProto(env, path, &snapshot);
  if (!status.ok()) {
    return status;
  }
  SnapshotLiterals literals;
  literals.arguments.reserve(snapshot.arguments_size());
  for (const LiteralProto& arg_proto : snapshot.arguments()) {
    absl::StatusOr<Literal> arg = Literal::CreateFromProto(arg_proto);
    if (!arg.ok()) {
      return arg.status();
    }
    literals.arguments.push_back(*std::move(arg));
  }
  absl::StatusOr<Literal> result = Literal::CreateFromProto(snapshot.result());
  if (!result.ok()) {
    return result.status();
  }
  literals.result = *std::move(result);
  return literals;
}

struct AddSnapshotTestContext {
  std::unique_ptr<PjRtClient> client;
  tsl::testing::TemporaryDirectory temp_dir;
  std::string compile_dir;
  std::string deserialize_dir;
  std::string serialized_executable;
  std::unique_ptr<PjRtBuffer> arg0;
  std::unique_ptr<PjRtBuffer> arg1;
};

SnapshotLiterals ExpectedAddSnapshotLiterals() {
  SnapshotLiterals expected;
  expected.arguments.reserve(2);
  expected.arguments.push_back(
      LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}}));
  expected.arguments.push_back(
      LiteralUtil::CreateR2<float>({{10.0, 20.0}, {30.0, 40.0}, {50.0, 60.0}}));
  expected.result =
      LiteralUtil::CreateR2<float>({{11.0, 22.0}, {33.0, 44.0}, {55.0, 66.0}});
  return expected;
}

absl::StatusOr<AddSnapshotTestContext> PrepareSerializedAddForSnapshotTest(
    CompileOptions compile_options) {
  constexpr absl::string_view kProgram = R"(
    HloModule add
    ENTRY add {
      x = f32[3,2] parameter(0)
      y = f32[3,2] parameter(1)
      ROOT add = f32[3,2] add(x, y)
    })";
  absl::StatusOr<std::unique_ptr<PjRtClient>> client =
      GetPjRtCpuClient(CpuClientOptions());
  if (!client.ok()) {
    return client.status();
  }
  absl::StatusOr<std::unique_ptr<HloModule>> hlo_module =
      ParseAndReturnUnverifiedModule(kProgram, {});
  if (!hlo_module.ok()) {
    return hlo_module.status();
  }
  XlaComputation xla_computation((*hlo_module)->ToProto());

  absl::StatusOr<tsl::testing::TemporaryDirectory> temp_dir =
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase();
  if (!temp_dir.ok()) {
    return temp_dir.status();
  }
  tsl::Env* env = tsl::Env::Default();
  std::string compile_dir = tsl::io::JoinPath(temp_dir->path(), "compile");
  std::string deserialize_dir =
      tsl::io::JoinPath(temp_dir->path(), "deserialize");
  if (absl::Status status = env->CreateDir(compile_dir); !status.ok()) {
    return status;
  }
  if (absl::Status status = env->CreateDir(deserialize_dir); !status.ok()) {
    return status;
  }

  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_to(compile_dir);
  absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> executable =
      (*client)->CompileAndLoad(xla_computation, compile_options);
  if (!executable.ok()) {
    return executable.status();
  }
  absl::StatusOr<std::string> serialized_executable =
      (*executable)->SerializeExecutable();
  if (!serialized_executable.ok()) {
    return serialized_executable.status();
  }

  std::vector<float> arg0_values{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::vector<float> arg1_values{10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
  Shape shape = ShapeUtil::MakeShape(F32, {3, 2});
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> arg0 =
      (*client)->BufferFromHostBuffer(
          arg0_values.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          (*client)->memory_spaces()[0], /*device_layout=*/nullptr);
  if (!arg0.ok()) {
    return arg0.status();
  }
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> arg1 =
      (*client)->BufferFromHostBuffer(
          arg1_values.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          (*client)->memory_spaces()[0], /*device_layout=*/nullptr);
  if (!arg1.ok()) {
    return arg1.status();
  }

  return AddSnapshotTestContext{
      std::move(*client),
      std::move(*temp_dir),
      std::move(compile_dir),
      std::move(deserialize_dir),
      std::move(*serialized_executable),
      std::move(*arg0),
      std::move(*arg1),
  };
}

TEST(PjRtCpuClientTest, HloSnapshotDeserializeEnableOverride) {
  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_hlo_snapshots(false);
  ASSERT_OK_AND_ASSIGN(
      AddSnapshotTestContext context,
      PrepareSerializedAddForSnapshotTest(std::move(compile_options)));

  CompileOptions deserialize_options;
  DebugOptions* deserialize_debug =
      deserialize_options.executable_build_options.mutable_debug_options();
  deserialize_debug->set_xla_dump_to(context.deserialize_dir);
  deserialize_debug->set_xla_dump_hlo_snapshots(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> reloaded_executable,
      context.client->LoadSerializedExecutable(
          context.serialized_executable, deserialize_options, LoadOptions()));

  ASSERT_OK(ExecuteSingleOutput(*reloaded_executable, context.arg0.get(),
                                context.arg1.get()));
  tsl::Env* env = tsl::Env::Default();
  EXPECT_THAT(GetSnapshotPaths(env, context.compile_dir),
              IsOkAndHolds(IsEmpty()));
  ASSERT_OK_AND_ASSIGN(std::vector<std::string> paths,
                       GetSnapshotPaths(env, context.deserialize_dir));
  ASSERT_THAT(paths, SizeIs(1));
  ASSERT_OK_AND_ASSIGN(SnapshotLiterals actual,
                       ReadSnapshotLiterals(env, paths[0]));
  SnapshotLiterals expected = ExpectedAddSnapshotLiterals();
  ASSERT_THAT(actual.arguments, SizeIs(2));
  EXPECT_EQ(actual.arguments[0], expected.arguments[0]);
  EXPECT_EQ(actual.arguments[1], expected.arguments[1]);
  EXPECT_EQ(actual.result, expected.result);
}

TEST(PjRtCpuClientTest, HloSnapshotDeserializeEnvOptionOverride) {
  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_hlo_snapshots(false);
  ASSERT_OK_AND_ASSIGN(
      AddSnapshotTestContext context,
      PrepareSerializedAddForSnapshotTest(std::move(compile_options)));

  CompileOptions deserialize_options;
  deserialize_options.env_option_overrides = {
      {"xla_dump_to", context.deserialize_dir},
      {"xla_dump_hlo_snapshots", true},
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> reloaded_executable,
      context.client->LoadSerializedExecutable(
          context.serialized_executable, deserialize_options, LoadOptions()));

  ASSERT_OK(ExecuteSingleOutput(*reloaded_executable, context.arg0.get(),
                                context.arg1.get()));
  tsl::Env* env = tsl::Env::Default();
  EXPECT_THAT(GetSnapshotPaths(env, context.compile_dir),
              IsOkAndHolds(IsEmpty()));
  ASSERT_OK_AND_ASSIGN(std::vector<std::string> paths,
                       GetSnapshotPaths(env, context.deserialize_dir));
  ASSERT_THAT(paths, SizeIs(1));
  ASSERT_OK_AND_ASSIGN(SnapshotLiterals actual,
                       ReadSnapshotLiterals(env, paths[0]));
  SnapshotLiterals expected = ExpectedAddSnapshotLiterals();
  ASSERT_THAT(actual.arguments, SizeIs(2));
  EXPECT_EQ(actual.arguments[0], expected.arguments[0]);
  EXPECT_EQ(actual.arguments[1], expected.arguments[1]);
  EXPECT_EQ(actual.result, expected.result);
}

TEST(PjRtCpuClientTest, HloSnapshotDeserializeDisableOverride) {
  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_hlo_snapshots(true);
  ASSERT_OK_AND_ASSIGN(
      AddSnapshotTestContext context,
      PrepareSerializedAddForSnapshotTest(std::move(compile_options)));

  CompileOptions deserialize_options;
  DebugOptions* deserialize_debug =
      deserialize_options.executable_build_options.mutable_debug_options();
  deserialize_debug->set_xla_dump_to(context.deserialize_dir);
  deserialize_debug->set_xla_dump_hlo_snapshots(false);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> reloaded_executable,
      context.client->LoadSerializedExecutable(
          context.serialized_executable, deserialize_options, LoadOptions()));

  ASSERT_OK(ExecuteSingleOutput(*reloaded_executable, context.arg0.get(),
                                context.arg1.get()));
  tsl::Env* env = tsl::Env::Default();
  EXPECT_THAT(GetSnapshotPaths(env, context.compile_dir),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(GetSnapshotPaths(env, context.deserialize_dir),
              IsOkAndHolds(IsEmpty()));
}

TEST(PjRtCpuClientTest, HloSnapshotDeserializeRedirectOverride) {
  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_hlo_snapshots(true);
  ASSERT_OK_AND_ASSIGN(
      AddSnapshotTestContext context,
      PrepareSerializedAddForSnapshotTest(std::move(compile_options)));

  CompileOptions deserialize_options;
  DebugOptions* deserialize_debug =
      deserialize_options.executable_build_options.mutable_debug_options();
  deserialize_debug->set_xla_dump_to(context.deserialize_dir);
  deserialize_debug->set_xla_dump_hlo_snapshots(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> reloaded_executable,
      context.client->LoadSerializedExecutable(
          context.serialized_executable, deserialize_options, LoadOptions()));

  ASSERT_OK(ExecuteSingleOutput(*reloaded_executable, context.arg0.get(),
                                context.arg1.get()));
  tsl::Env* env = tsl::Env::Default();
  EXPECT_THAT(GetSnapshotPaths(env, context.compile_dir),
              IsOkAndHolds(IsEmpty()));
  ASSERT_OK_AND_ASSIGN(std::vector<std::string> paths,
                       GetSnapshotPaths(env, context.deserialize_dir));
  ASSERT_THAT(paths, SizeIs(1));
  ASSERT_OK_AND_ASSIGN(SnapshotLiterals actual,
                       ReadSnapshotLiterals(env, paths[0]));
  SnapshotLiterals expected = ExpectedAddSnapshotLiterals();
  ASSERT_THAT(actual.arguments, SizeIs(2));
  EXPECT_EQ(actual.arguments[0], expected.arguments[0]);
  EXPECT_EQ(actual.arguments[1], expected.arguments[1]);
  EXPECT_EQ(actual.result, expected.result);
}

TEST(PjRtCpuClientTest, HloSnapshotDeserializeModuleFilterSuppresses) {
  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_hlo_snapshots(true);
  ASSERT_OK_AND_ASSIGN(
      AddSnapshotTestContext context,
      PrepareSerializedAddForSnapshotTest(std::move(compile_options)));

  CompileOptions deserialize_options;
  DebugOptions* deserialize_debug =
      deserialize_options.executable_build_options.mutable_debug_options();
  deserialize_debug->set_xla_dump_to(context.deserialize_dir);
  deserialize_debug->set_xla_dump_hlo_snapshots(true);
  deserialize_debug->set_xla_dump_hlo_module_re("other_module");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> reloaded_executable,
      context.client->LoadSerializedExecutable(
          context.serialized_executable, deserialize_options, LoadOptions()));

  ASSERT_OK(ExecuteSingleOutput(*reloaded_executable, context.arg0.get(),
                                context.arg1.get()));
  tsl::Env* env = tsl::Env::Default();
  EXPECT_THAT(GetSnapshotPaths(env, context.compile_dir),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(GetSnapshotPaths(env, context.deserialize_dir),
              IsOkAndHolds(IsEmpty()));
}

TEST(PjRtCpuClientTest, HloSnapshotDeserializeModuleFilterEnables) {
  CompileOptions compile_options;
  DebugOptions* compile_debug =
      compile_options.executable_build_options.mutable_debug_options();
  compile_debug->set_xla_dump_hlo_snapshots(true);
  compile_debug->set_xla_dump_hlo_module_re("other_module");
  ASSERT_OK_AND_ASSIGN(
      AddSnapshotTestContext context,
      PrepareSerializedAddForSnapshotTest(std::move(compile_options)));

  CompileOptions deserialize_options;
  DebugOptions* deserialize_debug =
      deserialize_options.executable_build_options.mutable_debug_options();
  deserialize_debug->set_xla_dump_to(context.deserialize_dir);
  deserialize_debug->set_xla_dump_hlo_snapshots(true);
  deserialize_debug->set_xla_dump_hlo_module_re("add");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> reloaded_executable,
      context.client->LoadSerializedExecutable(
          context.serialized_executable, deserialize_options, LoadOptions()));

  ASSERT_OK(ExecuteSingleOutput(*reloaded_executable, context.arg0.get(),
                                context.arg1.get()));
  tsl::Env* env = tsl::Env::Default();
  EXPECT_THAT(GetSnapshotPaths(env, context.compile_dir),
              IsOkAndHolds(IsEmpty()));
  ASSERT_OK_AND_ASSIGN(std::vector<std::string> paths,
                       GetSnapshotPaths(env, context.deserialize_dir));
  ASSERT_THAT(paths, SizeIs(1));
  ASSERT_OK_AND_ASSIGN(SnapshotLiterals actual,
                       ReadSnapshotLiterals(env, paths[0]));
  SnapshotLiterals expected = ExpectedAddSnapshotLiterals();
  ASSERT_THAT(actual.arguments, SizeIs(2));
  EXPECT_EQ(actual.arguments[0], expected.arguments[0]);
  EXPECT_EQ(actual.arguments[1], expected.arguments[1]);
  EXPECT_EQ(actual.result, expected.result);
}

TEST(PjRtCpuClientTest, AsyncTransferRawData) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_THAT(ready_future.IsReady(), IsFalse());
  constexpr size_t raw_data_size = 3 * 2 * 4;
  char raw_data[raw_data_size];
  std::fill(raw_data, raw_data + raw_data_size, 0x42);
  absl::string_view raw_data_view(raw_data, raw_data_size);
  TF_ASSERT_OK(transfer_manager->TransferRawDataToBuffer(
      0, absl::string_view(raw_data, raw_data_size), []() {}));
  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  ASSERT_EQ(literal->element_count(), 3 * 2);
  EXPECT_THAT(literal->data<uint32_t>(), Each(0x42424242));
}

TEST(PjRtCpuClientTest, AsyncTransferWithSpecs) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  PjRtClient::ShapeSpec shape_spec{U32, {3, 2}};
  TF_ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      client->CreateBuffersForAsyncHostToDevice({shape_spec}, std::nullopt,
                                                client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_THAT(ready_future.IsReady(), IsFalse());
  constexpr size_t raw_data_size = 3 * 2 * 4;
  char raw_data[raw_data_size];
  std::fill(raw_data, raw_data + raw_data_size, 0x42);
  absl::string_view raw_data_view(raw_data, raw_data_size);
  TF_ASSERT_OK(transfer_manager->TransferRawDataToBuffer(
      0, absl::string_view(raw_data, raw_data_size), []() {}));
  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  ASSERT_EQ(literal->element_count(), 3 * 2);
  EXPECT_THAT(literal->data<uint32_t>(), Each(0x42424242));
}

TEST(PjRtCpuClientTest, AsyncTransferDonatedBuffers) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  PjRtClient::ShapeSpec shape_spec{U32, {3, 2}};
  constexpr size_t raw_data_size = 3 * 2 * 4;
  TF_ASSERT_OK_AND_ASSIGN(
      auto raw_buffer,
      absl::down_cast<CommonPjRtClient*>(client.get())
          ->AllocateRawBuffer(client->memory_spaces()[0], raw_data_size,
                              /*retry_on_oom=*/true, {}));

  std::vector<PjRtRawBufferRef> donated_buffers = {raw_buffer};
  TF_ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      CreateAsyncHostToDeviceTransferManager({shape_spec}, std::nullopt,
                                             client->memory_spaces()[0],
                                             absl::MakeSpan(donated_buffers)));

  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_THAT(ready_future.IsReady(), IsFalse());

  char raw_data[raw_data_size];
  std::fill(raw_data, raw_data + raw_data_size, 0x42);
  TF_ASSERT_OK(transfer_manager->TransferRawDataToBuffer(
      0, absl::string_view(raw_data, raw_data_size), []() {}));
  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  ASSERT_EQ(literal->element_count(), 3 * 2);
  EXPECT_THAT(literal->data<uint32_t>(), Each(0x42424242));
}

TEST(PjRtCpuClientTest, AsyncTransferDonatedBuffersSizeMismatch) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  PjRtClient::ShapeSpec shape_spec{U32, {3, 2}};
  constexpr size_t wrong_size = 3 * 2 * 4 + 10;
  TF_ASSERT_OK_AND_ASSIGN(
      auto raw_buffer,
      absl::down_cast<CommonPjRtClient*>(client.get())
          ->AllocateRawBuffer(client->memory_spaces()[0], wrong_size,
                              /*retry_on_oom=*/true, {}));

  std::vector<PjRtRawBufferRef> donated_buffers = {raw_buffer};
  EXPECT_THAT(CreateAsyncHostToDeviceTransferManager(
                  {shape_spec}, std::nullopt, client->memory_spaces()[0],
                  absl::MakeSpan(donated_buffers)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PjRtCpuClientTest, AsyncTransferDonatedBuffersCountMismatch) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  PjRtClient::ShapeSpec shape_spec{U32, {3, 2}};
  std::vector<PjRtRawBufferRef> donated_buffers = {};
  EXPECT_THAT(CreateAsyncHostToDeviceTransferManager(
                  {shape_spec}, std::nullopt, client->memory_spaces()[0],
                  absl::MakeSpan(donated_buffers)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PjRtCpuClientTest, AsyncTransferLiteral) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = xla::ShapeUtil::MakeShape(F32, {128, 256});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_THAT(ready_future.IsReady(), IsFalse());
  TF_ASSERT_OK_AND_ASSIGN(auto literal, xla::MakeFakeLiteral(shape));
  TF_ASSERT_OK(transfer_manager->TransferLiteralToBuffer(0, literal, []() {}));
  TF_ASSERT_OK_AND_ASSIGN(auto received_literal, buffer->ToLiteral().Await());
  EXPECT_THAT(received_literal->data<float>(),
              ElementsAreArray(literal.data<float>()));
}

TEST(PjRtCpuClientTest, AsyncTransferLiteralInt4) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = xla::ShapeUtil::MakeShape(S4, {128, 256});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_THAT(ready_future.IsReady(), IsFalse());
  TF_ASSERT_OK_AND_ASSIGN(auto literal, xla::MakeFakeLiteral(shape));
  TF_ASSERT_OK(transfer_manager->TransferLiteralToBuffer(0, literal, []() {}));
  TF_ASSERT_OK_AND_ASSIGN(auto received_literal, buffer->ToLiteral().Await());
  EXPECT_THAT(received_literal->data<s4>(),
              ElementsAreArray(literal.data<s4>()));
}

TEST(PjRtCpuClientTest, LinearizeRejectsOutOfBoundDynamicSize) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  Shape shape = ShapeUtil::MakeShape(F32, {10}, {true});
  std::vector<float> data(10, 0.0f);
  // Enough room for the data plus the int32 size metadata; only the dynamic
  // size itself is invalid.
  std::vector<uint8_t> dest(44);
  std::vector<uint32_t> oversize = {11};
  EXPECT_THAT(common_client->Linearize(absl::MakeSpan(dest), data.data(),
                                       /*byte_strides=*/{}, shape, oversize,
                                       client->memory_spaces()[0]),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds its bound")));
  // Negative int32 garbage (e.g. from uninitialized metadata) cast to uint32.
  std::vector<uint32_t> negative_garbage = {static_cast<uint32_t>(-1)};
  EXPECT_THAT(
      common_client->Linearize(absl::MakeSpan(dest), data.data(),
                               /*byte_strides=*/{}, shape, negative_garbage,
                               client->memory_spaces()[0]),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("exceeds its bound")));
  // A size equal to the bound is valid.
  std::vector<uint32_t> at_bound = {10};
  TF_EXPECT_OK(common_client->Linearize(absl::MakeSpan(dest), data.data(),
                                        /*byte_strides=*/{}, shape, at_bound,
                                        client->memory_spaces()[0]));
  // In a mixed shape, static dimensions carry their static size and must
  // match it; pass explicit host strides matching the padded literal layout.
  Shape mixed_shape = ShapeUtil::MakeShape(F32, {2, 5}, {false, true});
  std::vector<int64_t> mixed_strides(2);
  TF_ASSERT_OK(
      ShapeUtil::ByteStrides(mixed_shape, absl::MakeSpan(mixed_strides)));
  std::vector<uint8_t> mixed_dest(48);
  std::vector<uint32_t> mixed_sizes = {2, 3};
  TF_EXPECT_OK(common_client->Linearize(absl::MakeSpan(mixed_dest), data.data(),
                                        mixed_strides, mixed_shape, mixed_sizes,
                                        client->memory_spaces()[0]));
  std::vector<uint32_t> mismatched_static_sizes = {1, 3};
  EXPECT_THAT(common_client->Linearize(absl::MakeSpan(mixed_dest), data.data(),
                                       mixed_strides, mixed_shape,
                                       mismatched_static_sizes,
                                       client->memory_spaces()[0]),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("static dimension")));
  // Dynamic sizes exceeding INT32_MAX must be rejected even when within bound.
  Shape large_bound_shape = ShapeUtil::MakeShape(
      U8, {0, int64_t{std::numeric_limits<int32_t>::max()} + 2}, {false, true});
  std::vector<uint8_t> large_bound_dest(8);
  std::vector<uint32_t> over_int32_max = {
      0, static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1};
  EXPECT_THAT(common_client->Linearize(absl::MakeSpan(large_bound_dest),
                                       /*data=*/nullptr, /*byte_strides=*/{},
                                       large_bound_shape, over_int32_max,
                                       client->memory_spaces()[0]),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds INT32_MAX")));
}

TEST(PjRtCpuClientTest, BufferFromHostLiteralDynamicShape) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  Literal literal(ShapeUtil::MakeShape(F32, {10}, {true}));
  absl::Span<float> data = literal.data<float>();
  std::iota(data.begin(), data.end(), 0.0f);
  literal.SetDynamicSize(0, 3);
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  TF_ASSERT_OK_AND_ASSIGN(auto received, buffer->ToLiteral().Await());
  EXPECT_EQ(received->shape(), ShapeUtil::MakeShape(F32, {3}));
  EXPECT_THAT(received->data<float>(), ElementsAre(0, 1, 2));
}

TEST(PjRtCpuClientTest, BufferFromHostLiteralDynamicShapeMixedDims) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  Literal literal(ShapeUtil::MakeShape(F32, {2, 3}, {false, true}));
  absl::Span<float> data = literal.data<float>();
  std::iota(data.begin(), data.end(), 0.0f);
  literal.SetDynamicSize(1, 2);
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  TF_ASSERT_OK_AND_ASSIGN(auto received, buffer->ToLiteral().Await());
  EXPECT_EQ(received->shape().dimensions(1), 2);
  EXPECT_THAT(received->data<float>(), ElementsAre(0, 1, 3, 4));
}

TEST(PjRtCpuClientTest, ToLiteralWithLayout) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  Literal literal = LiteralUtil::CreateR2<int8_t>({{1, 2}, {3, 4}});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  Literal new_literal(ShapeUtil::MakeShapeWithDenseLayout(S8, {2, 2}, {0, 1}));
  TF_ASSERT_OK(buffer->ToLiteral(&new_literal).Await());
  EXPECT_THAT(new_literal.data<int8_t>(), ElementsAre(1, 3, 2, 4));
}

TEST(PjRtCpuClientTest, ToLiteralWithLayoutInt4) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  Literal literal = LiteralUtil::CreateR2<s4>({{s4(1), s4(2)}, {s4(3), s4(4)}});
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  Literal new_literal(ShapeUtil::MakeShapeWithDenseLayout(S4, {2, 2}, {0, 1}));
  TF_ASSERT_OK(buffer->ToLiteral(&new_literal).Await());
  EXPECT_THAT(new_literal.data<s4>(), ElementsAre(s4(1), s4(3), s4(2), s4(4)));
}

TEST(PjRtCpuClientTest, ToLiteralToken) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  xla::Literal literal = xla::LiteralUtil::CreateToken();

  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  TF_ASSERT_OK(buffer->GetReadyFuture().Await());

  xla::Literal new_literal = xla::LiteralUtil::CreateToken();
  TF_ASSERT_OK(buffer->ToLiteral(&new_literal).Await());
}

TEST(PjRtCpuClientTest, AsyncTransferToken) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeTokenShape();
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_FALSE(ready_future.IsReady());

  TF_ASSERT_OK(transfer_manager->TransferRawDataToBuffer(0, absl::string_view(),
                                                         []() {}));

  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  EXPECT_TRUE(literal->shape().IsToken());
}

TEST(PjRtCpuClientTest, BufferFromLiteralInt4) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = xla::ShapeUtil::MakeShape(S4, {128, 256});
  TF_ASSERT_OK_AND_ASSIGN(auto literal, xla::MakeFakeLiteral(shape));
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  TF_ASSERT_OK_AND_ASSIGN(auto received_literal, buffer->ToLiteral().Await());
  EXPECT_THAT(received_literal->data<s4>(),
              ElementsAreArray(literal.data<s4>()));
}

TEST(PjRtCpuClientTest, CopyToMemorySpace) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = xla::ShapeUtil::MakeShape(S32, {128, 256});
  TF_ASSERT_OK_AND_ASSIGN(auto literal, xla::MakeFakeLiteral(shape));
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  TF_ASSERT_OK_AND_ASSIGN(buffer,
                          buffer->CopyToMemorySpace(buffer->memory_space()));
  TF_ASSERT_OK_AND_ASSIGN(auto received_literal, buffer->ToLiteral().Await());
  EXPECT_THAT(received_literal->data<int32_t>(),
              ElementsAreArray(literal.data<int32_t>()));
}

TEST(PjRtCpuClientTest, CopyToMemorySpaceWithCustomLayout) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = xla::ShapeUtil::MakeShape(S32, {128, 256});
  ASSERT_OK_AND_ASSIGN(auto literal, xla::MakeFakeLiteral(shape));
  Layout device_layout = LayoutUtil::MakeAscendingLayout(2);
  for (auto* memory_space : client->memory_spaces()) {
    ASSERT_OK_AND_ASSIGN(
        auto buffer,
        client->BufferFromHostLiteral(literal, memory_space, &device_layout));
    ASSERT_OK_AND_ASSIGN(buffer,
                         buffer->CopyToMemorySpace(buffer->memory_space()));
    EXPECT_EQ(buffer->layout()->xla_layout(), device_layout);
    ASSERT_OK_AND_ASSIGN(auto received_literal, buffer->ToLiteral().Await());
    EXPECT_EQ(*received_literal, literal);
  }
}

TEST(PjRtCpuClientTest, CopyTokenToDevice) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  auto* device = client->addressable_devices()[0];

  xla::Literal literal = xla::LiteralUtil::CreateToken();
  TF_ASSERT_OK_AND_ASSIGN(
      auto src_buffer,
      client->BufferFromHostLiteral(literal, *device->default_memory_space()));

  TF_ASSERT_OK_AND_ASSIGN(auto dst_buffer, src_buffer->CopyToMemorySpace(
                                               src_buffer->memory_space()));

  xla::Literal received_literal = xla::LiteralUtil::CreateToken();
  TF_ASSERT_OK(dst_buffer->ToLiteral(&received_literal).Await());
  EXPECT_TRUE(received_literal.shape().IsToken());
}

TEST(PjRtCpuClientTest, CopyErrorTokenToDevice) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  auto* device = client->addressable_devices()[0];

  xla::Shape shape = ShapeUtil::MakeTokenShape();
  TF_ASSERT_OK_AND_ASSIGN(
      auto src_buffer,
      client->CreateErrorBuffer(absl::InternalError("token error"), shape,
                                *device->default_memory_space()));

  TF_ASSERT_OK_AND_ASSIGN(auto dst_buffer, src_buffer->CopyToMemorySpace(
                                               src_buffer->memory_space()));

  EXPECT_THAT(dst_buffer->ToLiteral().Await(),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("token error")));
}

TEST(PjRtCpuClientTest, AsyncTransferCallsOnDone) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(F32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_THAT(ready_future.IsReady(), IsFalse());
  char raw_data[3 * 2 * 4] = {0};
  absl::string_view raw_data_view(raw_data, sizeof(raw_data));
  absl::Notification done;
  auto mark_done = [&]() { done.Notify(); };
  TF_ASSERT_OK(
      transfer_manager->TransferRawDataToBuffer(0, raw_data_view, mark_done));
  done.WaitForNotification();
}

TEST(PjRtCpuClientTest, AsyncTransferNeverTransferred) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  transfer_manager.reset();
  EXPECT_THAT(
      buffer->ToLiteral().Await(),
      absl_testing::StatusIs(tsl::error::INTERNAL,
                             HasSubstr("Async transfer object was deleted "
                                       "before transfers completed.")));
}

TEST(PjRtCpuClientTest, AsyncTransferBufferCount) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  EXPECT_EQ(transfer_manager->buffer_count(), 1);
  TF_ASSERT_OK_AND_ASSIGN(transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape, shape}, client->memory_spaces()[0]));
  EXPECT_EQ(transfer_manager->buffer_count(), 2);
}

TEST(PjRtCpuClientTest, AsyncTransferBufferSize) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  EXPECT_EQ(transfer_manager->buffer_size(0), 3 * 2 * 4);
}

TEST(PjRtCpuClientTest, AsyncTransferDevice) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  auto* device = client->addressable_devices()[0];
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, *device->default_memory_space()));
  EXPECT_EQ(transfer_manager->device(), device);
}

TEST(PjRtCpuClientTest, AsyncTransferSetBufferError) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  transfer_manager->SetBufferError(0, Internal("foobar"));
  EXPECT_THAT(
      buffer->ToLiteral().Await(),
      absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar")));
}

TEST(PjRtCpuClientTest, CreateErrorBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  for (PjRtMemorySpace* memory_space : client->memory_spaces()) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto buffer,
        client->CreateErrorBuffer(Internal("foobar"), shape, memory_space));
    EXPECT_THAT(
        buffer->ToLiteral().Await(),
        absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar")));
    EXPECT_EQ(buffer->memory_space(), memory_space);
  }
}

TEST(PjRtCpuClientTest, CreateErrorBufferWithCustomLayout) {
  ASSERT_OK_AND_ASSIGN(auto client, GetXlaPjrtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShapeWithDenseLayout(U32, {3, 2}, {0, 1});
  *shape.mutable_layout()->add_tiles() = Tile({2, 2});
  Layout default_layout = LayoutUtil::MakeDescendingLayout(2);
  Layout custom_layout = LayoutUtil::MakeAscendingLayout(2);
  Layout invalid_layout = LayoutUtil::MakeLayout({0});
  for (PjRtMemorySpace* memory_space : client->memory_spaces()) {
    // Without an explicit layout argument, `shape.layout()` is ignored and the
    // default layout is used.
    ASSERT_OK_AND_ASSIGN(
        auto default_layout_buffer,
        client->CreateErrorBuffer(Internal("foobar"), shape, memory_space));
    EXPECT_EQ(default_layout_buffer->layout()->xla_layout(), default_layout);

    // With an explicit layout argument, the custom layout is used and any
    // pre-existing layout fields on `shape` are cleared.
    ASSERT_OK_AND_ASSIGN(
        auto custom_layout_buffer,
        client->CreateErrorBuffer(Internal("foobar"), shape, memory_space,
                                  &custom_layout));
    EXPECT_THAT(
        custom_layout_buffer->ToLiteral().Await(),
        absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar")));
    EXPECT_EQ(custom_layout_buffer->memory_space(), memory_space);
    EXPECT_EQ(custom_layout_buffer->layout()->xla_layout(), custom_layout);

    // An invalid layout for `shape` is rejected.
    EXPECT_THAT(client->CreateErrorBuffer(Internal("foobar"), shape,
                                          memory_space, &invalid_layout),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

    // Tuple shapes are rejected.
    EXPECT_THAT(client->CreateErrorBuffer(Internal("foobar"),
                                          ShapeUtil::MakeTupleShape({shape}),
                                          memory_space),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(PjRtCpuClientTest, CreateErrorBufferToken) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeTokenShape();
  for (PjRtMemorySpace* memory_space : client->memory_spaces()) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto buffer,
        client->CreateErrorBuffer(Internal("foobar"), shape, memory_space));
    EXPECT_THAT(
        buffer->ToLiteral().Await(),
        absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar")));
    EXPECT_EQ(buffer->memory_space(), memory_space);
  }
}

TEST(PjRtCpuClientTest, AsyncTransferRawDataToSubBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_THAT(ready_future.IsReady(), IsFalse());
  constexpr size_t raw_data_size = 3 * 2 * 4;
  char raw_data[raw_data_size];
  std::fill(raw_data, raw_data + raw_data_size, 0x42);
  absl::string_view raw_data_view(raw_data, raw_data_size);
  TF_ASSERT_OK(transfer_manager->TransferRawDataToSubBuffer(
      0, raw_data_view.data(), 0, raw_data_size - 1, /*is_last_transfer=*/false,
      []() {}));
  TF_ASSERT_OK(transfer_manager->TransferRawDataToSubBuffer(
      0, raw_data_view.data(), raw_data_size - 1, 1, /*is_last_transfer=*/true,
      []() {}));
  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  ASSERT_EQ(literal->element_count(), 3 * 2);
  EXPECT_THAT(literal->data<uint32_t>(), Each(0x42424242));
}

TEST(PjRtCpuClientTest, PoisonOutputBufferWithCreateErrorBuffer) {
  static constexpr char kProgram[] =
      R"(
HloModule Identity
ENTRY Identity() -> f32[2, 2] {
    ROOT %result = f32[2, 2] parameter(0)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, {}));

  TF_ASSERT_OK_AND_ASSIGN(auto fingerprint,
                          pjrt_executable->FingerprintExecutable());
  ASSERT_TRUE(!fingerprint.empty());

  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      auto* memory_space,
      client->addressable_devices()[0]->default_memory_space());
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->CreateErrorBuffer(Internal("foobar"), shape, memory_space));

  auto result = pjrt_executable->Execute(/*argument_handles=*/{{buffer.get()}},
                                         /*options=*/{});
  // Enqueueing the execution should succeed.
  ASSERT_THAT(result, absl_testing::StatusIs(tsl::error::OK));
  // However, the buffer is expected to be poisoned.
  EXPECT_THAT(
      result->at(0).at(0)->ToLiteral().Await(),
      absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar")));
}

TEST(PjRtCpuClientTest, PoisonOutputBufferWithAsyncTransferSetBufferError) {
  static constexpr char kProgram[] =
      R"(
HloModule Identity
ENTRY Identity() -> f32[2, 2] {
    ROOT %result = f32[2, 2] parameter(0)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, {}));

  TF_ASSERT_OK_AND_ASSIGN(auto fingerprint,
                          pjrt_executable->FingerprintExecutable());
  ASSERT_TRUE(!fingerprint.empty());

  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  transfer_manager->SetBufferError(0, Internal("foobar"));

  auto result = pjrt_executable->Execute(/*argument_handles=*/{{buffer.get()}},
                                         /*options=*/{});
  // Enqueueing the execution should succeed.
  ASSERT_THAT(result, absl_testing::StatusIs(tsl::error::OK));
  // However, the buffer is expected to be poisoned.
  ASSERT_EQ(result->size(), 1);
  ASSERT_EQ(result->at(0).size(), 1);
  EXPECT_THAT(
      result->at(0).at(0)->ToLiteral().Await(),
      absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar")));
}

TEST(PjRtCpuClientTest, FailedExecutionDoesNotPoisonSubsequentExecution) {
  static constexpr char kProgram[] =
      R"(
HloModule Identity
ENTRY Identity() -> f32[2, 2] {
    ROOT %result = f32[2, 2] parameter(0)
})";

  CpuClientOptions options;
  options.asynchronous = true;
  options.max_inflight_computations_per_device = 32;
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(options));

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, {}));

  TF_ASSERT_OK_AND_ASSIGN(auto fingerprint,
                          pjrt_executable->FingerprintExecutable());
  ASSERT_TRUE(!fingerprint.empty());

  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      auto* memory_space,
      client->addressable_devices()[0]->default_memory_space());

  std::vector<float> data(4, 0);
  TF_ASSERT_OK_AND_ASSIGN(
      auto valid_buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          memory_space, /*device_layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(
      auto error_buffer,
      client->CreateErrorBuffer(Internal("foobar"), shape, memory_space));

  int kNumExecutions = 10;
  std::vector<std::unique_ptr<PjRtBuffer>> output_buffers;
  output_buffers.reserve(kNumExecutions);
  for (int i = 0; i < kNumExecutions; ++i) {
    PjRtBuffer* buffer = i % 2 == 0 ? valid_buffer.get() : error_buffer.get();
    auto result = pjrt_executable->Execute(/*argument_handles=*/{{buffer}},
                                           /*options=*/{});
    ASSERT_THAT(result, absl_testing::StatusIs(tsl::error::OK));
    ASSERT_EQ(result->size(), 1);
    ASSERT_EQ(result->at(0).size(), 1);
    output_buffers.push_back(std::move(result->at(0).at(0)));
  }
  for (int i = 0; i < output_buffers.size(); ++i) {
    if (i % 2 == 0) {
      EXPECT_THAT(output_buffers[i]->ToLiteral().Await(),
                  absl_testing::StatusIs(tsl::error::OK));
    } else {
      EXPECT_THAT(
          output_buffers[i]->ToLiteral().Await(),
          absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar")));
    }
  }
}

TEST(PjRtCpuClientTest, PoisonExecution) {
  static constexpr char kProgram[] =
      R"(
HloModule Identity
ENTRY Identity() -> f32[2, 2] {
    ROOT %result = f32[2, 2] parameter(0)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_executable,
                          client->CompileAndLoad(xla_computation, {}));

  TF_ASSERT_OK_AND_ASSIGN(auto fingerprint,
                          pjrt_executable->FingerprintExecutable());
  ASSERT_TRUE(!fingerprint.empty());

  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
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
  TF_ASSERT_OK(result);

  // Poisoning the execution should succeed because the execution has not
  // started with the input buffer not defined yet.
  auto poison_result = client->addressable_devices().front()->PoisonExecution(
      kLaunchId, Internal("foobar1"));
  EXPECT_THAT(poison_result, absl_testing::IsOkAndHolds(true));

  // The buffer is expected to be poisoned with the error.
  ASSERT_EQ(result->size(), 1);
  ASSERT_EQ(result->at(0).size(), 1);
  EXPECT_THAT(
      result->at(0).at(0)->ToLiteral().Await(),
      absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar1")));

  // A later error (propagated from the input buffer) would not affect the
  // already poisoned output buffer.
  transfer_manager->SetBufferError(0, Internal("foobar2"));

  EXPECT_THAT(
      result->at(0).at(0)->ToLiteral().Await(),
      absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar1")));

  // Attempting to poison a non-existent execution should fail.
  poison_result = client->addressable_devices().front()->PoisonExecution(
      kLaunchId + 12, Internal("foobar3"));
  EXPECT_THAT(poison_result, absl_testing::IsOkAndHolds(false));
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

TEST(PjRtCpuClientTest, ForwardUserDataToFfiHandler) {
  static constexpr char const* kProgram = R"(
    HloModule ffi_handler
    ENTRY main {
      ROOT %custom-call = f32[4] custom-call(),
                          custom_call_target="MemsetFromValue",
                          api_version=API_VERSION_TYPED_FFI
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          client->CompileAndLoad(xla_computation, {}));

  ExecuteContext context;
  TF_ASSERT_OK(context.ffi_context().Emplace<MemsetValue>(42.0f));

  ExecuteOptions opts;
  opts.context = &context;

  auto result = executable->Execute(/*argument_handles=*/{{}}, opts);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          result->at(0).at(0)->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<float>({42.0f, 42.0f, 42.0f, 42.0f}),
      *result_literal));
}

absl::Status CheckLogicalDeviceIds(ffi::LogicalDeviceInfo info,
                                   ffi::BufferR0<U32> replica,
                                   ffi::BufferR0<U32> partition,
                                   ffi::Result<ffi::BufferR0<S32>> ordinal) {
  EXPECT_EQ(info.replica_id, *replica.typed_data());
  EXPECT_EQ(info.partition_id, *partition.typed_data());
  EXPECT_EQ(info.replica_count, 2);
  EXPECT_EQ(info.partition_count, 2);
  *ordinal->typed_data() =
      info.replica_id * info.partition_count + info.partition_id;
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kCheckLogicalDeviceIds, CheckLogicalDeviceIds,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::LogicalDeviceInfo>()
                           .Arg<ffi::BufferR0<U32>>()
                           .Arg<ffi::BufferR0<U32>>()
                           .Ret<ffi::BufferR0<S32>>());
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test$$CheckLogicalDeviceIds", "Host",
                         kCheckLogicalDeviceIds);

TEST(PjRtCpuClientTest, LogicalDeviceInfoMatchesReplicaAndPartitionIds) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule placement
    ENTRY main {
      replica = u32[] replica-id(), sharding={manual}
      partition = u32[] partition-id(), sharding={manual}
      ROOT ordinal = s32[] custom-call(replica, partition),
        custom_call_target="__xla_test$$CheckLogicalDeviceIds",
        api_version=API_VERSION_TYPED_FFI, sharding={manual}
    })hlo";
  CpuClientOptions cpu_options;
  cpu_options.cpu_device_count = 4;
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetXlaPjrtCpuClient(std::move(cpu_options)));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo, {}));
  CompileOptions options;
  options.executable_build_options.set_num_replicas(2);
  options.executable_build_options.set_num_partitions(2);
  options.executable_build_options.set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(auto executable,
                       client->CompileAndLoad(XlaComputation(module->ToProto()),
                                              std::move(options)));
  ASSERT_OK_AND_ASSIGN(auto outputs, executable->Execute({{}, {}, {}, {}}, {}));
  std::vector<int32_t> ordinals;
  for (const auto& output : outputs) {
    ASSERT_EQ(output.size(), 1);
    ASSERT_OK_AND_ASSIGN(auto literal, output[0]->ToLiteral().Await());
    ordinals.push_back(literal->Get<int32_t>({}));
  }
  EXPECT_THAT(ordinals, UnorderedElementsAre(0, 1, 2, 3));
}

absl::Status ReadOverrideReplica(ffi::Context ctx, bool* request_placement,
                                 ffi::Result<ffi::BufferR0<S32>> out) {
  if (!*request_placement) {
    *out->typed_data() = -1;
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(auto info, ctx.get<ffi::LogicalDeviceInfo>());
  *out->typed_data() = info.replica_id;
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kReadOverrideReplica, ReadOverrideReplica,
                       ffi::Ffi::Bind()
                           .Ctx()
                           .Ctx<ffi::UserData<bool>>()
                           .Ret<ffi::BufferR0<S32>>());
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test$$ReadOverrideReplica",
                         "Host", kReadOverrideReplica);

constexpr absl::string_view kReadOverrideReplicaHlo = R"hlo(
  HloModule process_index_override
  ENTRY main {
    ROOT result = s32[] custom-call(),
      custom_call_target="__xla_test$$ReadOverrideReplica",
      api_version=API_VERSION_TYPED_FFI
  })hlo";

TEST(PjRtCpuClientTest, LogicalDeviceInfoUsesProcessIndexOverride) {
  CpuClientOptions cpu_options;
  cpu_options.collectives = std::make_shared<cpu::InProcessCollectives>();
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetXlaPjrtCpuClient(std::move(cpu_options)));
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnUnverifiedModule(kReadOverrideReplicaHlo, {}));
  DeviceAssignment assignment(/*replica_count=*/3, /*computation_count=*/1);
  assignment(0, 0) = PackCpuDeviceId(2, 0).value();
  assignment(1, 0) = PackCpuDeviceId(0, 0).value();
  assignment(2, 0) = PackCpuDeviceId(1, 0).value();
  CompileOptions compile_options;
  compile_options.executable_build_options.set_num_replicas(3);
  compile_options.executable_build_options.set_device_assignment(assignment);
  ASSERT_OK_AND_ASSIGN(auto executable,
                       client->CompileAndLoad(XlaComputation(module->ToProto()),
                                              compile_options));

  auto execute = [&](int process_index,
                     bool request_placement = true) -> absl::StatusOr<int32_t> {
    CpuExecuteContext context;
    context.process_index() = process_index;
    ABSL_RETURN_IF_ERROR(context.ffi_context().Emplace<bool>(request_placement));
    ExecuteOptions options;
    options.context = &context;
    ABSL_ASSIGN_OR_RETURN(auto outputs, executable->Execute({{}}, options));
    ABSL_ASSIGN_OR_RETURN(auto literal, outputs[0][0]->ToLiteral().Await());
    return literal->Get<int32_t>({});
  };

  EXPECT_THAT(execute(0), IsOkAndHolds(1));
  EXPECT_THAT(execute(1), IsOkAndHolds(2));
  EXPECT_THAT(execute(2), IsOkAndHolds(0));
  EXPECT_THAT(execute(3, /*request_placement=*/false), IsOkAndHolds(-1));
  EXPECT_THAT(execute(3), StatusIs(absl::StatusCode::kInternal,
                                   HasSubstr("doesn't appear")));
}

TEST(PjRtCpuClientTest, PortableLogicalDeviceInfoWithProcessIndexOverride) {
  ASSERT_OK_AND_ASSIGN(auto client, GetXlaPjrtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnUnverifiedModule(kReadOverrideReplicaHlo, {}));
  CompileOptions compile_options;
  compile_options.compile_portable_executable = true;
  ASSERT_OK_AND_ASSIGN(auto executable,
                       client->CompileAndLoad(XlaComputation(module->ToProto()),
                                              compile_options));
  CpuExecuteContext context;
  context.process_index() = 1;
  ASSERT_OK(context.ffi_context().Emplace<bool>(true));
  ExecuteOptions options;
  options.context = &context;
  ASSERT_OK_AND_ASSIGN(auto outputs,
                       executable->ExecutePortable(
                           {}, client->addressable_devices()[0], options));
  ASSERT_OK_AND_ASSIGN(auto literal, outputs[0]->ToLiteral().Await());
  EXPECT_EQ(literal->Get<int32_t>({}), 0);
}

static absl::Status MemsetFromAttr(
    float attr, ffi::Result<ffi::BufferR1<PrimitiveType::F32>> result) {
  for (size_t i = 0; i < result->element_count(); ++i) {
    result->typed_data()[i] = attr;
  }
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kMemsetFromAttr, MemsetFromAttr,
                       ffi::Ffi::Bind()
                           .Attr<float>("attr")
                           .Ret<ffi::BufferR1<PrimitiveType::F32>>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "MemsetFromAttr", "HOST",
                         kMemsetFromAttr);

TEST(PjRtCpuClientTest, PassAttrToFfiHandler) {
  static constexpr char const* kProgram = R"(
    HloModule ffi_handler
    ENTRY main {
      ROOT %custom-call = f32[4] custom-call(),
          custom_call_target="MemsetFromAttr",
          api_version=API_VERSION_TYPED_FFI,
          backend_config={"custom_call_config": {"attributes": "{attr = 3.0 : f32}"}}
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          client->CompileAndLoad(xla_computation, {}));

  ExecuteOptions opts;
  auto result = executable->Execute(/*argument_handles=*/{{}}, opts);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          result->at(0).at(0)->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<float>({3.0f, 3.0f, 3.0f, 3.0f}), *result_literal));
}

TEST(PjRtCpuClientTest, CopyRawToHost) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              {shape}, client->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_THAT(ready_future.IsReady(), IsFalse());
  constexpr size_t raw_data_size = 3 * 2 * 4;
  char raw_data[raw_data_size];
  std::fill(raw_data, raw_data + raw_data_size, 0x42);
  absl::string_view raw_data_view(raw_data, raw_data_size);
  TF_ASSERT_OK(transfer_manager->TransferRawDataToBuffer(
      0, absl::string_view(raw_data, raw_data_size), []() {}));

  char raw_data_result[raw_data_size];
  TF_ASSERT_OK(
      buffer->CopyRawToHost(&raw_data_result[0], 0, raw_data_size).Await());

  ASSERT_EQ(absl::string_view(raw_data, raw_data_size),
            absl::string_view(raw_data_result, raw_data_size));
}

TEST(PjRtCpuClientTest, AcquireExternalDmaAccessIsUnimplemented) {
  // The CPU backend does not expose its memory as a dma-buf, so the default
  // PjRtRawBuffer implementation must report Unimplemented.
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  TF_ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef raw_buffer,
                          PjRtRawBuffer::CreateRawAliasOfBuffer(buffer.get()));

  auto access = raw_buffer->AcquireExternalDmaAccess();
  ASSERT_TRUE(access.IsError());
  EXPECT_THAT(access.GetError(), StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(PjRtCpuClientTest, SubByteLiteralToBufferRoundtrip) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                          GetXlaPjrtCpuClient(CpuClientOptions()));
  ASSERT_NE(client->addressable_device_count(), 0)
      << "No addressable devices available.";
  PjRtDevice* const device = client->addressable_devices().front();
  ASSERT_NE(device, nullptr) << "Found device but it is null.";
  TF_ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                          device->default_memory_space());

  const Literal literal =
      LiteralUtil::CreateR1<s4>({s4(0), s4(1), s4(2), s4(-8)});
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                          client->BufferFromHostLiteral(literal, memory_space));
  TF_ASSERT_OK(buffer->GetReadyFuture().Await());
  TF_ASSERT_OK_AND_ASSIGN(const size_t on_device_size,
                          buffer->GetOnDeviceSizeInBytes());
  EXPECT_EQ(on_device_size, 2);

  Literal literal_result(literal.shape());
  TF_ASSERT_OK(buffer->ToLiteralSync(&literal_result));

  EXPECT_TRUE(LiteralTestUtil::Equal(literal, literal_result));
}

class FixedHostMemoryAllocator final : public HostMemoryAllocator {
 public:
  FixedHostMemoryAllocator(void* data, size_t capacity,
                           absl::Notification* freed = nullptr)
      : data_(static_cast<uint8_t*>(data)),
        capacity_(capacity),
        freed_(freed) {}

  OwnedPtr Allocate(size_t size, const AllocateOptions& options) override {
    if (size == 0 || size > capacity_) {
      return nullptr;
    }
    return OwnedPtr(data_,
                    Deleter{
                        .deleter = [](void*, void* arg) {
                          if (arg != nullptr) {
                            static_cast<absl::Notification*>(arg)->Notify();
                          }
                        },
                        .arg = freed_,
                    });
  }

 private:
  uint8_t* const data_;
  const size_t capacity_;
  absl::Notification* const freed_;
};

TEST(PjRtCpuClientTest, CustomHostMemoryAllocator) {
  alignas(cpu::MinAlign()) std::array<int32_t, 4> data = {};
  absl::Notification freed;
  HostMemoryAllocator* custom_allocator = nullptr;
  CpuClientOptions options;
  options.host_memory_allocator_factory =
      [&](HostMemoryAllocator::Options allocator_options) {
        EXPECT_EQ(allocator_options.alignment, cpu::MinAlign());
        EXPECT_EQ(allocator_options.map_fn, nullptr);
        EXPECT_EQ(allocator_options.unmap_fn, nullptr);
        auto allocator = std::make_unique<FixedHostMemoryAllocator>(
            data.data(), sizeof(data), &freed);
        custom_allocator = allocator.get();
        return allocator;
      };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(std::move(options)));
  EXPECT_EQ(client->GetHostMemoryAllocator(), custom_allocator);

  Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  EXPECT_THAT(data, ElementsAre(1, 2, 3, 4));
  EXPECT_FALSE(freed.HasBeenNotified());

  buffer.reset();
  client.reset();
  EXPECT_TRUE(freed.HasBeenNotified());
}

TEST(PjRtCpuClientTest, CustomHostMemoryAllocatorReturnsNull) {
  CpuClientOptions options;
  options.host_memory_allocator_factory =
      [](HostMemoryAllocator::Options allocator_options) {
        return std::make_unique<FixedHostMemoryAllocator>(nullptr, 0);
      };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(std::move(options)));
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  EXPECT_THAT(client->CreateUninitializedBuffer(ShapeUtil::MakeShape(S32, {4}),
                                                memory_space),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("custom host memory allocator")));

  Literal empty = LiteralUtil::CreateR1<int32_t>({});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> empty_buffer,
                       client->BufferFromHostLiteral(empty, memory_space));
  EXPECT_OK(empty_buffer->ToLiteral().Await());
}

TEST(PjRtCpuClientTest, SerializeYnnFusions) {
  constexpr absl::string_view kProgram = R"(
    HloModule add_and_multiply

    ynn_fusion {
      %lhs = f32[100] parameter(0)
      %rhs = f32[100] parameter(1)
      %add = f32[100] add(%lhs, %rhs)
      ROOT %mul = f32[100] multiply(%add, %add)
    }

    ENTRY entry {
      %p0 = f32[100] parameter(0)
      %p1 = f32[100] parameter(1)
      ROOT %fusion = f32[100] fusion(%p0, %p1), kind=kCustom, calls=ynn_fusion,
        backend_config={"fusion_config": {kind: "__ynn_fusion"}}
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnUnverifiedModule(kProgram, {}));

  XlaComputation xla_computation(m->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          client->CompileAndLoad(xla_computation, {}));

  std::vector<float> literal_data(100);
  std::iota(literal_data.begin(), literal_data.end(), 1.0f);

  std::vector<float> literal_data_x2_squared(literal_data);
  for (float& i : literal_data_x2_squared) {
    i = 4 * i * i;
  }

  Literal literal = LiteralUtil::CreateR1<float>(literal_data);
  TF_ASSERT_OK_AND_ASSIGN(auto buf, client->BufferFromHostLiteral(
                                        literal, client->memory_spaces()[0]));

  ExecuteOptions opts;
  auto result = executable->Execute({{buf.get(), buf.get()}}, opts);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          result->at(0).at(0)->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<float>(literal_data_x2_squared), *result_literal));

  // Check that serialized/deserialized executable works and produces the same
  // result.
  TF_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          executable->SerializeExecutable());
  TF_ASSERT_OK_AND_ASSIGN(
      auto reloaded_executable,
      client->LoadSerializedExecutable(serialized, std::nullopt, {}));

  result = executable->Execute({{buf.get(), buf.get()}}, opts);
  TF_ASSERT_OK_AND_ASSIGN(result_literal,
                          result->at(0).at(0)->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<float>(literal_data_x2_squared), *result_literal));
}

TEST(PjRtCpuClientTest, TupleInputWithErrorBuffer) {
  static constexpr char kProgram[] = R"(
    HloModule TupleInput
    ENTRY TupleInput {
      t = (f32[2], f32[2]) parameter(0)
      p0 = f32[2] get-tuple-element(t), index=0
      p1 = f32[2] get-tuple-element(t), index=1
      ROOT add = f32[2] add(p0, p1)
    })";

  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));

  XlaComputation xla_computation(hlo_module->ToProto());
  CompileOptions compile_options;
  compile_options.parameter_is_tupled_arguments = true;
  ASSERT_OK_AND_ASSIGN(
      auto pjrt_executable,
      client->CompileAndLoad(xla_computation, compile_options));

  std::vector<float> data(2, 1.0f);
  Shape shape = ShapeUtil::MakeShape(F32, {2});
  ASSERT_OK_AND_ASSIGN(
      auto normal_buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      auto error_buffer,
      client->CreateErrorBuffer(absl::InternalError("forced error"), shape,
                                client->memory_spaces()[0]));

  // The executable expects a single tuple parameter which we supply as
  // independent leaf buffers.
  // One of the leaf buffers is an error buffer.
  auto result = pjrt_executable->Execute(
      /*argument_handles=*/{{normal_buffer.get(), error_buffer.get()}},
      /*options=*/{});

  ASSERT_THAT(result, absl_testing::StatusIs(tsl::error::OK));
  ASSERT_EQ(result->size(), 1);
  ASSERT_EQ(result->at(0).size(), 1);
  EXPECT_THAT(
      result->at(0).at(0)->ToLiteral().Await(),
      absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("forced error")));
}

// Regression test: CpuClient has supports_two_phase_launch()==false, so the
// multi-device Execute path does not take the two-phase barrier. A Prepare
// failure on any device must still propagate as an error rather than fall
// through to ExecuteLaunch with an unpopulated launch_args (null executable).
TEST(PjRtCpuClientTest, MultiDevicePrepareFailurePropagatesError) {
  constexpr int kNumDevices = 2;
  CpuClientOptions cpu_options;
  cpu_options.cpu_device_count = kNumDevices;
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetXlaPjrtCpuClient(std::move(cpu_options)));
  ASSERT_EQ(client->addressable_devices().size(), kNumDevices);

  static constexpr char kProgram[] = R"(
    HloModule m
    ENTRY e {
      ROOT p = f32[] parameter(0)
    })";
  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  CompileOptions compile_options;
  compile_options.executable_build_options.set_num_replicas(kNumDevices);
  ASSERT_OK_AND_ASSIGN(
      auto executable,
      client->CompileAndLoad(xla_computation, std::move(compile_options)));
  ASSERT_EQ(executable->addressable_devices().size(), kNumDevices);

  // Device 0 gets a correctly-shaped scalar; device 1 gets a wrong-size
  // buffer so ExecutePrepare fails in CheckBufferCompatibilities before
  // launch_args.executable is populated.
  std::vector<float> scalar = {1.0f};
  std::vector<float> vec = {1.0f, 2.0f};
  ASSERT_OK_AND_ASSIGN(
      auto ok_buf,
      client->BufferFromHostBuffer(
          scalar.data(), F32, /*dims=*/{}, /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          *client->addressable_devices()[0]->default_memory_space(),
          /*device_layout=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      auto wrong_buf,
      client->BufferFromHostBuffer(
          vec.data(), F32, /*dims=*/{2}, /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          *client->addressable_devices()[1]->default_memory_space(),
          /*device_layout=*/nullptr));

  auto result = executable->Execute(
      /*argument_handles=*/{{ok_buf.get()}, {wrong_buf.get()}},
      /*options=*/{});
  // Without the fix this crashes (null unique_ptr deref in ExecuteLaunch);
  // with it, the Prepare status propagates.
  ASSERT_FALSE(result.ok());
  // Asserting the specific Prepare-path rejection guards against the test
  // going vacuous if a future top-level validation rejects the arguments
  // before the per-device Prepare runs.
  EXPECT_THAT(result.status().message(), HasSubstr("incompatible size"));
}

TEST(PjRtCpuClientTest, DonateWithControlDependency) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  auto literal = LiteralUtil::CreateR2<float>({{1, 2, 3}, {4, 5, 6}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0],
                                    /*device_layout=*/nullptr));

  auto [promise, future] = MakePromise<>();
  ASSERT_OK_AND_ASSIGN(auto blocked_buffer,
                       buffer->DonateWithControlDependency(future));
  EXPECT_TRUE(buffer->IsDeleted());

  buffer.reset();
  auto result_literal = std::make_shared<Literal>(
      ShapeUtil::DeviceShapeToHostShape(blocked_buffer->on_device_shape()));
  absl::Notification done;
  blocked_buffer->ToLiteral(result_literal.get()).OnReady([&](absl::Status s) {
    TF_ASSERT_OK(s);
    done.Notify();
  });
  blocked_buffer.reset();

  EXPECT_FALSE(done.HasBeenNotified());

  promise.Set();
  EXPECT_TRUE(future.IsReady());

  done.WaitForNotification();

  EXPECT_TRUE(LiteralTestUtil::Equal(literal, *result_literal));
}

TEST(PjRtCpuClientTest, DonateWithControlDependencyError) {
  ASSERT_OK_AND_ASSIGN(auto client, GetPjRtCpuClient(CpuClientOptions()));
  auto literal = LiteralUtil::CreateR2<float>({{1, 2, 3}, {4, 5, 6}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0],
                                    /*device_layout=*/nullptr));

  auto [promise, future] = MakePromise<>();
  ASSERT_OK_AND_ASSIGN(auto blocked_buffer,
                       buffer->DonateWithControlDependency(future));
  EXPECT_TRUE(buffer->IsDeleted());

  buffer.reset();
  auto result_literal = std::make_shared<Literal>(
      ShapeUtil::DeviceShapeToHostShape(blocked_buffer->on_device_shape()));
  absl::Notification done;
  absl::Status to_literal_status;
  blocked_buffer->ToLiteral(result_literal.get()).OnReady([&](absl::Status s) {
    to_literal_status = s;
    done.Notify();
  });
  blocked_buffer.reset();

  EXPECT_FALSE(done.HasBeenNotified());

  promise.Set(absl::InternalError("control dependency failed"));
  EXPECT_TRUE(future.IsReady());

  done.WaitForNotification();

  EXPECT_THAT(to_literal_status,
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("control dependency failed")));
}

TEST(PjRtCpuClientTest, PjRtBufferCopySliceSingleChunk) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * unpinned_space,
      device->memory_space_by_kind(UnpinnedHostMemorySpace::kKind));

  std::vector<PjRtMemorySpace*> memory_spaces = {pinned_space, unpinned_space};

  for (PjRtMemorySpace* memory_space : memory_spaces) {
    Literal literal =
        LiteralUtil::CreateR1<int32_t>({10, 11, 12, 13, 14, 15, 16, 17});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> src_buffer,
        client->BufferFromHostLiteral(literal, memory_space,
                                      /*device_layout=*/nullptr));

    // Slice 4 elements (16 bytes) starting at element 2 (byte offset 8).
    StridedGather::Spec spec = {
        /*element_size=*/16,
        /*counts=*/{1},
        /*src_byte_offset=*/8,
        /*src_byte_size=*/32,
        /*src_byte_strides=*/{16},
    };
    StridedGather gather(spec);
    ASSERT_EQ(gather.num_chunks(), 1);
    ASSERT_EQ(gather.chunk_size(), 16);

    Shape dst_shape = ShapeUtil::MakeShape(S32, {4});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> sliced_buffer,
        src_buffer->CopySlice(gather, dst_shape, memory_space));
    EXPECT_EQ(sliced_buffer->on_device_shape(), dst_shape);
    EXPECT_EQ(sliced_buffer->memory_space(), memory_space);

    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result_literal,
                         sliced_buffer->ToLiteral().Await());
    EXPECT_THAT(result_literal->data<int32_t>(),
                ::testing::ElementsAre(12, 13, 14, 15));
  }
}

TEST(PjRtCpuClientTest, PjRtBufferCopySliceMultiChunkWithTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * unpinned_space,
      device->memory_space_by_kind(UnpinnedHostMemorySpace::kKind));

  std::vector<PjRtMemorySpace*> memory_spaces = {pinned_space, unpinned_space};

  for (PjRtMemorySpace* memory_space : memory_spaces) {
    Literal literal =
        LiteralUtil::CreateR2<int32_t>({{10, 11, 12}, {20, 21, 22}});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> src_buffer,
        client->BufferFromHostLiteral(literal, memory_space,
                                      /*device_layout=*/nullptr));

    // Slice columns 1 and 2 transposed: counts={2, 2}, strides={4, 12},
    // offset=4.
    StridedGather::Spec spec = {
        /*element_size=*/sizeof(int32_t),
        /*counts=*/{2, 2},
        /*src_byte_offset=*/sizeof(int32_t),
        /*src_byte_size=*/6 * sizeof(int32_t),
        /*src_byte_strides=*/{sizeof(int32_t), 3 * sizeof(int32_t)},
    };
    StridedGather gather(spec);
    ASSERT_GT(gather.num_chunks(), 1);

    Shape dst_shape = ShapeUtil::MakeShape(S32, {2, 2});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> sliced_buffer,
        src_buffer->CopySlice(gather, dst_shape, memory_space));
    EXPECT_EQ(sliced_buffer->on_device_shape(), dst_shape);
    EXPECT_EQ(sliced_buffer->memory_space(), memory_space);

    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result_literal,
                         sliced_buffer->ToLiteral().Await());
    EXPECT_THAT(result_literal->data<int32_t>(),
                ::testing::ElementsAre(11, 21, 12, 22));
  }
}

TEST(PjRtCpuClientTest, PjRtBufferCopySliceZeroSizedGather) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  Literal literal = LiteralUtil::CreateR1<int32_t>({10, 11, 12, 13});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(literal, pinned_space,
                                    /*device_layout=*/nullptr));

  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{0},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{4},
  };
  StridedGather gather(spec);
  ASSERT_EQ(gather.num_chunks(), 0);

  Shape dst_shape = ShapeUtil::MakeShape(S32, {0});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> sliced_buffer,
                       src_buffer->CopySlice(gather, dst_shape, pinned_space));
  EXPECT_EQ(sliced_buffer->on_device_shape(), dst_shape);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result_literal,
                       sliced_buffer->ToLiteral().Await());
  EXPECT_EQ(result_literal->element_count(), 0);
}

TEST(PjRtCpuClientTest, PjRtBufferCopySliceDelayedReadiness) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  Literal literal = LiteralUtil::CreateR1<int32_t>({10, 11, 12, 13});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(literal, pinned_space,
                                    /*device_layout=*/nullptr));

  auto [promise, future] = MakePromise<>();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> blocked_buffer,
                       src_buffer->DonateWithControlDependency(future));

  StridedGather::Spec spec = {
      /*element_size=*/8,
      /*counts=*/{1},
      /*src_byte_offset=*/4,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{8},
  };
  StridedGather gather(spec);

  Shape dst_shape = ShapeUtil::MakeShape(S32, {2});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> sliced_buffer,
      blocked_buffer->CopySlice(gather, dst_shape, pinned_space));

  Future<> ready_future = sliced_buffer->GetReadyFuture();
  EXPECT_FALSE(ready_future.IsReady());

  promise.Set();
  EXPECT_THAT(ready_future.Await(), ::absl_testing::IsOk());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result_literal,
                       sliced_buffer->ToLiteral().Await());
  EXPECT_THAT(result_literal->data<int32_t>(), ::testing::ElementsAre(11, 12));
}

TEST(PjRtCpuClientTest, PjRtBufferCopySliceControlDependencyError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  Literal literal = LiteralUtil::CreateR1<int32_t>({10, 11, 12, 13});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(literal, pinned_space,
                                    /*device_layout=*/nullptr));

  auto [promise, future] = MakePromise<>();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> blocked_buffer,
                       src_buffer->DonateWithControlDependency(future));

  StridedGather::Spec spec = {
      /*element_size=*/8,
      /*counts=*/{1},
      /*src_byte_offset=*/4,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{8},
  };
  StridedGather gather(spec);

  Shape dst_shape = ShapeUtil::MakeShape(S32, {2});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> sliced_buffer,
      blocked_buffer->CopySlice(gather, dst_shape, pinned_space));

  Future<> ready_future = sliced_buffer->GetReadyFuture();
  EXPECT_FALSE(ready_future.IsReady());

  promise.Set(absl::InternalError("control dependency failed"));

  EXPECT_THAT(ready_future.Await(),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kInternal,
                  ::testing::HasSubstr("control dependency failed")));
}

TEST(PjRtCpuClientTest, PjRtBufferCopySliceInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, pinned_space,
                                    /*device_layout=*/nullptr));

  // Case 1a: src_byte_size exceeds buffer size (32 > 16).
  {
    StridedGather::Spec spec = {
        /*element_size=*/4,
        /*counts=*/{1},
        /*src_byte_offset=*/0,
        /*src_byte_size=*/32,
        /*src_byte_strides=*/{4},
    };
    StridedGather gather(spec);
    Shape dst_shape = ShapeUtil::MakeShape(S32, {1});
    EXPECT_THAT(buffer->CopySlice(gather, dst_shape, pinned_space),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Case 1b: max accessed byte offset exceeds buffer size (20 > 16).
  {
    StridedGather::Spec spec = {
        /*element_size=*/4,
        /*counts=*/{1},
        /*src_byte_offset=*/16,
        /*src_byte_size=*/16,
        /*src_byte_strides=*/{4},
    };
    StridedGather gather(spec);
    Shape dst_shape = ShapeUtil::MakeShape(S32, {1});
    EXPECT_THAT(buffer->CopySlice(gather, dst_shape, pinned_space),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Case 2: dst_shape byte size does not match slice size (8 != 4).
  {
    StridedGather::Spec spec = {
        /*element_size=*/4,
        /*counts=*/{1},
        /*src_byte_offset=*/0,
        /*src_byte_size=*/16,
        /*src_byte_strides=*/{4},
    };
    StridedGather gather(spec);
    Shape mismatched_dst_shape =
        ShapeUtil::MakeShape(S32, {2});  // 8 bytes != 4 bytes
    EXPECT_THAT(buffer->CopySlice(gather, mismatched_dst_shape, pinned_space),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Case 3: CopySlice called on a deleted buffer.
  {
    buffer->Delete();
    StridedGather::Spec spec = {
        /*element_size=*/4,
        /*counts=*/{1},
        /*src_byte_offset=*/0,
        /*src_byte_size=*/16,
        /*src_byte_strides=*/{4},
    };
    StridedGather gather(spec);
    Shape dst_shape = ShapeUtil::MakeShape(S32, {1});
    EXPECT_THAT(buffer->CopySlice(gather, dst_shape, pinned_space),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(PjRtCpuClientTest, CopySliceWithNullMemorySpaceReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      client->addressable_devices().front()->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {4}), pinned_space));
  StridedGather::Spec spec = {
      .element_size = 4,
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = 16,
      .src_byte_strides = {4},
  };

  EXPECT_THAT(
      buffer->CopySlice(StridedGather(spec), ShapeUtil::MakeShape(S32, {1}),
                        /*dst_memory_space=*/nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
}

TEST(PjRtCpuClientTest,
     CopySliceWithCrossClientMemorySpaceReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> other_client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      client->addressable_devices().front()->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * other_pinned_space,
      other_client->addressable_devices().front()->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {4}), pinned_space));
  StridedGather::Spec spec = {
      .element_size = 4,
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = 16,
      .src_byte_strides = {4},
  };

  EXPECT_THAT(
      buffer->CopySlice(StridedGather(spec), ShapeUtil::MakeShape(S32, {1}),
                        other_pinned_space),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("same client")));
}

TEST(PjRtCpuClientTest, CopySliceWithMismatchedLayoutReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      client->addressable_devices().front()->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->CreateUninitializedBuffer(
          ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 2}, {1, 0}),
          pinned_space));
  StridedGather::Spec spec = {
      .element_size = 4 * sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {4 * sizeof(int32_t)},
  };
  Shape col_major_shape =
      ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 2}, {0, 1});

  EXPECT_THAT(
      buffer->CopySlice(StridedGather(spec), col_major_shape, pinned_space),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("same layout")));
}

TEST(PjRtCpuClientTest, CopySliceWithDynamicShapeReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      client->addressable_devices().front()->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  // Both shapes occupy 16 bytes on CPU (s32[<=3] adds a 4-byte size suffix).
  Shape static_shape = ShapeUtil::MakeShape(S32, {4});
  Shape dynamic_shape =
      ShapeUtil::MakeShape(S32, {3}, /*dynamic_dimensions=*/{true});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> static_buffer,
      client->CreateUninitializedBuffer(static_shape, pinned_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dynamic_buffer,
      client->CreateUninitializedBuffer(dynamic_shape, pinned_space));
  StridedGather::Spec spec = {
      .element_size = 4 * sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {4 * sizeof(int32_t)},
  };

  EXPECT_THAT(
      static_buffer->CopySlice(StridedGather(spec), dynamic_shape,
                               pinned_space),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("dynamic shape")));
  EXPECT_THAT(
      dynamic_buffer->CopySlice(StridedGather(spec), static_shape,
                                pinned_space),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("dynamic shape")));
}

TEST(PjRtCpuClientTest, PjRtBufferUpdateSliceSingleChunk) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  Literal target_literal = LiteralUtil::CreateR1<int32_t>({10, 20, 30, 40});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buffer,
      client->BufferFromHostLiteral(target_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  Literal slice_literal = LiteralUtil::CreateR1<int32_t>({99, 100});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> slice_buffer,
      client->BufferFromHostLiteral(slice_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{2},
      /*src_byte_offset=*/4,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{4},
  };
  StridedGather gather(spec);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> updated_buffer,
                       target_buffer->UpdateSlice(gather, slice_buffer.get()));

  EXPECT_TRUE(target_buffer->IsDeleted());
  EXPECT_FALSE(slice_buffer->IsDeleted());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out_literal,
                       updated_buffer->ToLiteral().Await());
  EXPECT_EQ(*out_literal, LiteralUtil::CreateR1<int32_t>({10, 99, 100, 40}));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> slice_out_literal,
                       slice_buffer->ToLiteral().Await());
  EXPECT_EQ(*slice_out_literal, LiteralUtil::CreateR1<int32_t>({99, 100}));
}

TEST(PjRtCpuClientTest, PjRtBufferUpdateSliceMultiChunk) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  Literal target_literal = LiteralUtil::CreateR2<int32_t>({
      {1, 2, 3, 4},
      {5, 6, 7, 8},
      {9, 10, 11, 12},
      {13, 14, 15, 16},
  });
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buffer,
      client->BufferFromHostLiteral(target_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  Literal slice_literal =
      LiteralUtil::CreateR2<int32_t>({{60, 70}, {100, 110}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> slice_buffer,
      client->BufferFromHostLiteral(slice_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  // Update a 2x2 sub-block at row 1, col 1:
  // Offsets are: row 1 (16 + 4 = 20) and row 2 (32 + 4 = 36).
  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{2, 2},
      /*src_byte_offset=*/20,
      /*src_byte_size=*/64,
      /*src_byte_strides=*/{16, 4},
  };
  StridedGather gather(spec);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> updated_buffer,
                       target_buffer->UpdateSlice(gather, slice_buffer.get()));

  EXPECT_TRUE(target_buffer->IsDeleted());
  EXPECT_FALSE(slice_buffer->IsDeleted());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out_literal,
                       updated_buffer->ToLiteral().Await());
  Literal expected_literal = LiteralUtil::CreateR2<int32_t>({
      {1, 2, 3, 4},
      {5, 60, 70, 8},
      {9, 100, 110, 12},
      {13, 14, 15, 16},
  });
  EXPECT_EQ(*out_literal, expected_literal);
}

TEST(PjRtCpuClientTest, PjRtBufferUpdateSliceZeroSizedGather) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  Literal target_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buffer,
      client->BufferFromHostLiteral(target_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  Literal slice_literal = LiteralUtil::CreateR1<int32_t>({});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> slice_buffer,
      client->BufferFromHostLiteral(slice_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{0},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/12,
      /*src_byte_strides=*/{4},
  };
  StridedGather gather(spec);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> updated_buffer,
                       target_buffer->UpdateSlice(gather, slice_buffer.get()));

  EXPECT_TRUE(target_buffer->IsDeleted());
  EXPECT_FALSE(slice_buffer->IsDeleted());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out_literal,
                       updated_buffer->ToLiteral().Await());
  EXPECT_EQ(*out_literal, LiteralUtil::CreateR1<int32_t>({1, 2, 3}));
}

TEST(PjRtCpuClientTest, PjRtBufferUpdateSliceDelayedReadiness) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  Literal target_literal = LiteralUtil::CreateR1<int32_t>({10, 20, 30, 40});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buffer,
      client->BufferFromHostLiteral(target_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  Literal slice_literal = LiteralUtil::CreateR1<int32_t>({77, 88});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> slice_buffer,
      client->BufferFromHostLiteral(slice_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  auto [target_promise, target_future] = MakePromise<>();
  auto [slice_promise, slice_future] = MakePromise<>();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> delayed_target,
      target_buffer->DonateWithControlDependency(target_future));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> delayed_slice,
                       slice_buffer->DonateWithControlDependency(slice_future));

  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{2},
      /*src_byte_offset=*/4,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{4},
  };
  StridedGather gather(spec);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> updated_buffer,
      delayed_target->UpdateSlice(gather, delayed_slice.get()));

  Future<> ready_future = updated_buffer->GetReadyFuture();
  EXPECT_FALSE(ready_future.IsReady());

  slice_promise.Set();
  EXPECT_FALSE(ready_future.IsReady());

  target_promise.Set();
  EXPECT_THAT(ready_future.Await(), ::absl_testing::IsOk());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out_literal,
                       updated_buffer->ToLiteral().Await());
  EXPECT_EQ(*out_literal, LiteralUtil::CreateR1<int32_t>({10, 77, 88, 40}));
}

TEST(PjRtCpuClientTest, PjRtBufferUpdateSliceControlDependencyError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{1},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/8,
      /*src_byte_strides=*/{4},
  };
  StridedGather gather(spec);

  // Case 1: Target buffer dependency transitions to error.
  {
    Literal target_literal = LiteralUtil::CreateR1<int32_t>({1, 2});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> target_buffer,
        client->BufferFromHostLiteral(target_literal, pinned_space,
                                      /*device_layout=*/nullptr));
    Literal slice_literal = LiteralUtil::CreateR1<int32_t>({99});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> slice_buffer,
        client->BufferFromHostLiteral(slice_literal, pinned_space,
                                      /*device_layout=*/nullptr));

    auto [promise, future] = MakePromise<>();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> delayed_target,
                         target_buffer->DonateWithControlDependency(future));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> updated_buffer,
        delayed_target->UpdateSlice(gather, slice_buffer.get()));

    promise.Set(absl::InternalError("target dependency failed"));
    EXPECT_THAT(updated_buffer->GetReadyFuture().Await(),
                ::absl_testing::StatusIs(
                    absl::StatusCode::kInternal,
                    ::testing::HasSubstr("target dependency failed")));
  }

  // Case 2: Slice buffer dependency transitions to error.
  {
    Literal target_literal = LiteralUtil::CreateR1<int32_t>({1, 2});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> target_buffer,
        client->BufferFromHostLiteral(target_literal, pinned_space,
                                      /*device_layout=*/nullptr));
    Literal slice_literal = LiteralUtil::CreateR1<int32_t>({99});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> slice_buffer,
        client->BufferFromHostLiteral(slice_literal, pinned_space,
                                      /*device_layout=*/nullptr));

    auto [promise, future] = MakePromise<>();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> delayed_slice,
                         slice_buffer->DonateWithControlDependency(future));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> updated_buffer,
        target_buffer->UpdateSlice(gather, delayed_slice.get()));

    promise.Set(absl::InternalError("slice dependency failed"));
    EXPECT_THAT(updated_buffer->GetReadyFuture().Await(),
                ::absl_testing::StatusIs(
                    absl::StatusCode::kInternal,
                    ::testing::HasSubstr("slice dependency failed")));
  }
}

TEST(PjRtCpuClientTest, PjRtBufferUpdateSliceInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  Literal target_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buffer,
      client->BufferFromHostLiteral(target_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  Literal slice_literal = LiteralUtil::CreateR1<int32_t>({99});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> slice_buffer,
      client->BufferFromHostLiteral(slice_literal, pinned_space,
                                    /*device_layout=*/nullptr));

  StridedGather::Spec valid_spec = {
      /*element_size=*/4,
      /*counts=*/{1},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{4},
  };
  StridedGather valid_gather(valid_spec);

  // Case 1: slice == nullptr.
  EXPECT_THAT(target_buffer->UpdateSlice(valid_gather, nullptr),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Case 2: slice == this.
  EXPECT_THAT(target_buffer->UpdateSlice(valid_gather, target_buffer.get()),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Case 3a: src_byte_size exceeds target buffer size (32 > 16).
  {
    StridedGather::Spec out_of_bounds_spec = {
        /*element_size=*/4,
        /*counts=*/{1},
        /*src_byte_offset=*/0,
        /*src_byte_size=*/32,
        /*src_byte_strides=*/{4},
    };
    StridedGather out_of_bounds_gather(out_of_bounds_spec);
    EXPECT_THAT(
        target_buffer->UpdateSlice(out_of_bounds_gather, slice_buffer.get()),
        ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Case 3b: max accessed byte offset exceeds target buffer size (20 > 16).
  {
    StridedGather::Spec out_of_bounds_spec = {
        /*element_size=*/4,
        /*counts=*/{1},
        /*src_byte_offset=*/16,
        /*src_byte_size=*/16,
        /*src_byte_strides=*/{4},
    };
    StridedGather out_of_bounds_gather(out_of_bounds_spec);
    EXPECT_THAT(
        target_buffer->UpdateSlice(out_of_bounds_gather, slice_buffer.get()),
        ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Case 4: slice byte size does not match gather slice size (4 != 8).
  {
    StridedGather::Spec mismatched_spec = {
        /*element_size=*/4,
        /*counts=*/{2},
        /*src_byte_offset=*/0,
        /*src_byte_size=*/16,
        /*src_byte_strides=*/{4},
    };
    StridedGather mismatched_gather(mismatched_spec);
    EXPECT_THAT(
        target_buffer->UpdateSlice(mismatched_gather, slice_buffer.get()),
        ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Case 5: Deleted slice buffer. Target buffer must remain usable and NOT
  // donated.
  {
    Literal temp_slice_literal = LiteralUtil::CreateR1<int32_t>({88});
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> temp_slice,
        client->BufferFromHostLiteral(temp_slice_literal, pinned_space,
                                      /*device_layout=*/nullptr));
    temp_slice->Delete();

    EXPECT_THAT(target_buffer->UpdateSlice(valid_gather, temp_slice.get()),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_FALSE(target_buffer->IsDeleted());

    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out_literal,
                         target_buffer->ToLiteral().Await());
    EXPECT_EQ(*out_literal, LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4}));
  }

  // Case 6: Target buffer is deleted.
  {
    target_buffer->Delete();
    EXPECT_THAT(target_buffer->UpdateSlice(valid_gather, slice_buffer.get()),
                ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(PjRtCpuClientTest, PjRtBufferUpdateSliceRejectsCrossClientSlice) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> other_client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      client->addressable_devices().front()->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * other_pinned_space,
      other_client->addressable_devices().front()->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> target_buffer,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {3}), pinned_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> other_slice,
                       other_client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {1}), other_pinned_space));

  StridedGather::Spec spec = {
      .element_size = sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = 3 * sizeof(int32_t),
      .src_byte_strides = {sizeof(int32_t)},
  };
  EXPECT_THAT(
      target_buffer->UpdateSlice(StridedGather(spec), other_slice.get()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("same client")));
  EXPECT_FALSE(target_buffer->IsDeleted());
}

TEST(PjRtCpuClientTest, UpdateSliceWithMismatchedLayoutReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      client->addressable_devices().front()->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buffer,
      client->CreateUninitializedBuffer(
          ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 2}, {1, 0}),
          pinned_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> col_major_slice,
      client->CreateUninitializedBuffer(
          ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 2}, {0, 1}),
          pinned_space));
  StridedGather::Spec spec = {
      .element_size = 4 * sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {4 * sizeof(int32_t)},
  };

  EXPECT_THAT(
      target_buffer->UpdateSlice(StridedGather(spec), col_major_slice.get()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("same layout")));
  EXPECT_FALSE(target_buffer->IsDeleted());
}

TEST(PjRtCpuClientTest, UpdateSliceWithDynamicShapeReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      client->addressable_devices().front()->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  // Both shapes occupy 16 bytes on CPU (s32[<=3] adds a 4-byte size suffix).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> static_buffer,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {4}), pinned_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dynamic_buffer,
      client->CreateUninitializedBuffer(
          ShapeUtil::MakeShape(S32, {3}, /*dynamic_dimensions=*/{true}),
          pinned_space));
  StridedGather::Spec spec = {
      .element_size = 4 * sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {4 * sizeof(int32_t)},
  };

  EXPECT_THAT(
      static_buffer->UpdateSlice(StridedGather(spec), dynamic_buffer.get()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("dynamic shape")));
  EXPECT_FALSE(static_buffer->IsDeleted());
  EXPECT_THAT(
      dynamic_buffer->UpdateSlice(StridedGather(spec), static_buffer.get()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("dynamic shape")));
  EXPECT_FALSE(dynamic_buffer->IsDeleted());
}

class PjRtCpuCrossMemorySliceTest
    : public ::testing::TestWithParam<
          std::pair<absl::string_view, absl::string_view>> {};

TEST_P(PjRtCpuCrossMemorySliceTest, CopySliceAcrossMemorySpaces) {
  const auto [src_kind, dst_kind] = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * src_space,
                       device->memory_space_by_kind(src_kind));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dst_space,
                       device->memory_space_by_kind(dst_kind));

  Literal src_literal =
      LiteralUtil::CreateR2<int32_t>({{10, 11, 12}, {20, 21, 22}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(src_literal, src_space,
                                    /*device_layout=*/nullptr));

  StridedGather::Spec spec = {
      .element_size = 2 * sizeof(int32_t),
      .counts = {2},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 6 * sizeof(int32_t),
      .src_byte_strides = {3 * sizeof(int32_t)},
  };
  Shape dst_shape = ShapeUtil::MakeShape(S32, {2, 2});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> sliced,
      src_buffer->CopySlice(StridedGather(spec), dst_shape, dst_space));
  EXPECT_EQ(sliced->memory_space(), dst_space);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result,
                       sliced->ToLiteral().Await());
  EXPECT_THAT(result->data<int32_t>(), ElementsAre(11, 12, 21, 22));
}

TEST_P(PjRtCpuCrossMemorySliceTest, UpdateSliceAcrossMemorySpaces) {
  const auto [src_kind, dst_kind] = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(CpuClientOptions()));
  PjRtDevice* device = client->addressable_devices().front();
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * slice_space,
                       device->memory_space_by_kind(src_kind));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * target_space,
                       device->memory_space_by_kind(dst_kind));

  Literal target_literal =
      LiteralUtil::CreateR2<int32_t>({{10, 11, 12}, {20, 21, 22}});
  Literal slice_literal = LiteralUtil::CreateR2<int32_t>({{81, 82}, {91, 92}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buffer,
      client->BufferFromHostLiteral(target_literal, target_space,
                                    /*device_layout=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> slice_buffer,
      client->BufferFromHostLiteral(slice_literal, slice_space,
                                    /*device_layout=*/nullptr));

  StridedGather::Spec spec = {
      .element_size = 2 * sizeof(int32_t),
      .counts = {2},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 6 * sizeof(int32_t),
      .src_byte_strides = {3 * sizeof(int32_t)},
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> updated,
      target_buffer->UpdateSlice(StridedGather(spec), slice_buffer.get()));
  EXPECT_TRUE(target_buffer->IsDeleted());
  EXPECT_FALSE(slice_buffer->IsDeleted());
  EXPECT_EQ(updated->memory_space(), target_space);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result,
                       updated->ToLiteral().Await());
  EXPECT_THAT(result->data<int32_t>(), ElementsAre(10, 81, 82, 20, 91, 92));
}

INSTANTIATE_TEST_SUITE_P(
    CrossMemorySpacePairs, PjRtCpuCrossMemorySliceTest,
    ::testing::Values(
        std::make_pair(PinnedHostMemorySpace::kKind,
                       UnpinnedHostMemorySpace::kKind),
        std::make_pair(CpuDeviceMemorySpace::kKind, SwapMemorySpace::kKind),
        std::make_pair(SwapMemorySpace::kKind, PinnedHostMemorySpace::kKind)),
    [](const ::testing::TestParamInfo<PjRtCpuCrossMemorySliceTest::ParamType>&
           info) {
      return std::string(info.param.first) + "_to_" +
             std::string(info.param.second);
    });

TEST(PjRtCpuClientTest, CopySliceAcrossAddressableDevices) {
  CpuClientOptions options;
  options.cpu_device_count = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(std::move(options)));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dev0_pinned,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dev1_swap,
                       client->addressable_devices()[1]->memory_space_by_kind(
                           SwapMemorySpace::kKind));
  Literal src_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src,
      client->BufferFromHostLiteral(src_literal, dev0_pinned,
                                    /*device_layout=*/nullptr));
  StridedGather::Spec spec = {
      .element_size = 2 * sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {2 * sizeof(int32_t)},
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> copied,
      src->CopySlice(StridedGather(spec), ShapeUtil::MakeShape(S32, {2}),
                     dev1_swap));

  EXPECT_EQ(copied->memory_space(), dev1_swap);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> copied_literal,
                       copied->ToLiteral().Await());
  EXPECT_THAT(copied_literal->data<int32_t>(), ElementsAre(2, 3));
}

TEST(PjRtCpuClientTest, UpdateSliceAcrossAddressableDevices) {
  CpuClientOptions options;
  options.cpu_device_count = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(std::move(options)));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dev0_pinned,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dev1_swap,
                       client->addressable_devices()[1]->memory_space_by_kind(
                           SwapMemorySpace::kKind));
  Literal target_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target,
      client->BufferFromHostLiteral(target_literal, dev0_pinned,
                                    /*device_layout=*/nullptr));
  Literal patch_literal = LiteralUtil::CreateR1<int32_t>({20, 30});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> patch,
      client->BufferFromHostLiteral(patch_literal, dev1_swap,
                                    /*device_layout=*/nullptr));
  StridedGather::Spec spec = {
      .element_size = 2 * sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {2 * sizeof(int32_t)},
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> updated,
                       target->UpdateSlice(StridedGather(spec), patch.get()));

  EXPECT_EQ(updated->memory_space(), dev0_pinned);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> updated_literal,
                       updated->ToLiteral().Await());
  EXPECT_THAT(updated_literal->data<int32_t>(), ElementsAre(1, 20, 30, 4));
}

class CountingThreadPool : public Eigen::ThreadPoolInterface {
 public:
  explicit CountingThreadPool(int num_threads)
      : pool_(tsl::Env::Default(), "CountingPool", num_threads) {}

  void Schedule(std::function<void()> fn) override {
    schedule_count_.fetch_add(1, std::memory_order_relaxed);
    pool_.AsEigenThreadPool()->Schedule(std::move(fn));
  }

  void ScheduleWithHint(std::function<void()> fn, int start, int end) override {
    schedule_count_.fetch_add(1, std::memory_order_relaxed);
    pool_.AsEigenThreadPool()->ScheduleWithHint(std::move(fn), start, end);
  }

  void Cancel() override { pool_.AsEigenThreadPool()->Cancel(); }

  int NumThreads() const override {
    return pool_.AsEigenThreadPool()->NumThreads();
  }

  int CurrentThreadId() const override {
    return pool_.AsEigenThreadPool()->CurrentThreadId();
  }

  int schedule_count() const {
    return schedule_count_.load(std::memory_order_relaxed);
  }

 private:
  tsl::thread::ThreadPool pool_;
  std::atomic<int> schedule_count_{0};
};

TEST(PjRtCpuClientTest, CustomIntraOpThreadPoolInClientOptions) {
  static constexpr char kProgram[] = R"hlo(
HloModule ParallelElementwise
ENTRY main {
  p0 = f32[524288] parameter(0)
  ROOT out = f32[524288] add(p0, p0)
}
)hlo";

  CountingThreadPool custom_pool(4);
  Eigen::ThreadPoolDevice custom_device(&custom_pool, custom_pool.NumThreads());

  CpuClientOptions options;
  options.asynchronous = false;
  options.intra_op_device = &custom_device;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(options));

  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtCpuRawClient>();
  EXPECT_EQ(raw_client->eigen_intraop_device(), &custom_device);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(xla_computation, {}));

  Shape shape = ShapeUtil::MakeShape(F32, {524288});
  std::vector<float> input_data(524288, 1.0f);
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> input_buffer,
      client->BufferFromHostBuffer(
          input_data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          memory_space, /*device_layout=*/nullptr));

  EXPECT_EQ(custom_pool.schedule_count(), 0);
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
      executable->Execute({{input_buffer.get()}}, /*options=*/{}));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out_literal,
                       result[0][0]->ToLiteral().Await());
  EXPECT_GT(custom_pool.schedule_count(), 0);
  EXPECT_FLOAT_EQ(out_literal->Get<float>({0}), 2.0f);
}

TEST(PjRtCpuClientTest, CustomIntraOpThreadPoolInExecuteContext) {
  static constexpr char kProgram[] = R"hlo(
HloModule ParallelElementwise
ENTRY main {
  p0 = f32[524288] parameter(0)
  ROOT out = f32[524288] add(p0, p0)
}
)hlo";

  CountingThreadPool client_pool(4);
  Eigen::ThreadPoolDevice client_device(&client_pool, client_pool.NumThreads());
  CountingThreadPool override_pool(4);
  Eigen::ThreadPoolDevice override_device(&override_pool,
                                          override_pool.NumThreads());

  CpuClientOptions options;
  options.asynchronous = false;
  options.intra_op_device = &client_device;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(options));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(xla_computation, {}));

  Shape shape = ShapeUtil::MakeShape(F32, {524288});
  std::vector<float> input_data(524288, 1.0f);
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> input_buffer,
      client->BufferFromHostBuffer(
          input_data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          memory_space, /*device_layout=*/nullptr));

  // Execute with an override intra-op thread pool in CpuExecuteContext.
  CpuExecuteContext execute_context;
  execute_context.set_intra_op_thread_pool(&override_device);
  ExecuteOptions execute_options;
  execute_options.context = &execute_context;

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> override_result,
      executable->Execute({{input_buffer.get()}}, execute_options));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> override_literal,
                       override_result[0][0]->ToLiteral().Await());
  EXPECT_GT(override_pool.schedule_count(), 0);
  EXPECT_EQ(client_pool.schedule_count(), 0);
  EXPECT_FLOAT_EQ(override_literal->Get<float>({0}), 2.0f);

  // Execute with an unset intra-op thread pool in CpuExecuteContext; execution
  // should fall back to the client's intra-op device.
  int override_count_before = override_pool.schedule_count();
  CpuExecuteContext empty_context;
  execute_options.context = &empty_context;

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> fallback_result,
      executable->Execute({{input_buffer.get()}}, execute_options));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> fallback_literal,
                       fallback_result[0][0]->ToLiteral().Await());
  EXPECT_EQ(override_pool.schedule_count(), override_count_before);
  EXPECT_GT(client_pool.schedule_count(), 0);
  EXPECT_FLOAT_EQ(fallback_literal->Get<float>({0}), 2.0f);

  // Execute with a single-threaded Eigen::ThreadPoolDevice (getPool() ==
  // nullptr); execution should run inline without dereferencing a null pool.
  int client_count_before = client_pool.schedule_count();
  Eigen::ThreadPoolDevice single_thread_device(/*pool=*/nullptr,
                                               /*num_cores=*/1);
  CpuExecuteContext single_thread_context;
  single_thread_context.set_intra_op_thread_pool(&single_thread_device);
  execute_options.context = &single_thread_context;

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> single_result,
      executable->Execute({{input_buffer.get()}}, execute_options));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> single_literal,
                       single_result[0][0]->ToLiteral().Await());
  EXPECT_EQ(override_pool.schedule_count(), override_count_before);
  EXPECT_EQ(client_pool.schedule_count(), client_count_before);
  EXPECT_FLOAT_EQ(single_literal->Get<float>({0}), 2.0f);
}

TEST(PjRtCpuClientTest, ZeroParameterExecutableHasNonEmptyFingerprint) {
  static constexpr char kProgram[] = R"hlo(
HloModule ZeroParameterIota
ENTRY main {
  ROOT out = s32[8] iota(), iota_dimension=0
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(xla_computation, {}));

  ASSERT_OK_AND_ASSIGN(std::string fingerprint,
                       executable->FingerprintExecutable());
  EXPECT_THAT(fingerprint, Not(IsEmpty()));

  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> deserialized,
      client->LoadSerializedExecutable(serialized, /*options=*/std::nullopt,
                                       LoadOptions()));
  EXPECT_THAT(deserialized->FingerprintExecutable(), IsOkAndHolds(fingerprint));
}

TEST(PjRtCpuClientTest,
     ExecutableFingerprintIsMetadataIndependentAcrossSerialization) {
  // `dot` stays in `ENTRY main` (`stack_frame_id=1`) while `add` and `multiply`
  // (`stack_frame_id=2`) are fused into a callee subcomputation that serializes
  // before `ENTRY main`, causing `HloModule::CanonicalizeStackFrameIds` to
  // renumber stack frame IDs upon deserialization.
  static constexpr char kProgram[] = R"hlo(
HloModule StackFrameSerialization

FileNames
1 "test.py"

FunctionNames
1 "matmul"
2 "scale"

FileLocations
1 {file_name_id=1 function_name_id=1 line=10 end_line=10 column=1 end_column=10}
2 {file_name_id=1 function_name_id=2 line=20 end_line=20 column=1 end_column=10}

StackFrames
1 {file_location_id=1 parent_frame_id=1}
2 {file_location_id=2 parent_frame_id=1}

ENTRY main {
  p0 = f32[4,4] parameter(0)
  p1 = f32[4,4] parameter(1)
  dot = f32[4,4] dot(p0, p0), lhs_contracting_dims={1}, rhs_contracting_dims={0}, metadata={op_name="matmul" stack_frame_id=1}
  sum = f32[4,4] add(p1, p1), metadata={op_name="scale" stack_frame_id=2}
  scaled = f32[4,4] multiply(sum, p1), metadata={op_name="scale" stack_frame_id=2}
  ROOT out = (f32[4,4], f32[4,4]) tuple(dot, scaled)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation xla_computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(xla_computation, {}));
  ASSERT_OK_AND_ASSIGN(std::string compiled_fingerprint,
                       executable->FingerprintExecutable());
  EXPECT_THAT(compiled_fingerprint, Not(IsEmpty()));

  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> deserialized,
      client->LoadSerializedExecutable(serialized, /*options=*/std::nullopt,
                                       LoadOptions()));
  EXPECT_THAT(deserialized->FingerprintExecutable(),
              IsOkAndHolds(compiled_fingerprint));
}

TEST(CpuClientTest, SubnormalsPreservedWhenFtzDisabled) {
  static constexpr char kProgram[] = R"(
HloModule SubnormalTest
ENTRY main {
  p = f32[4] parameter(0)
  half = f32[] constant(0.5)
  half_bcast = f32[4] broadcast(half), dimensions={}
  ROOT mul = f32[4] multiply(p, half_bcast)
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram));
  XlaComputation xla_computation(hlo_module->ToProto());

  // Input normal/subnormal values: 1e-44f * 0.5f = 5e-45f (subnormal).
  std::vector<float> input_data = {1e-44f, -1e-44f, 2.0f, 1e-38f};
  Shape shape = ShapeUtil::MakeShape(F32, {4});
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> input_buffer,
      client->BufferFromHostBuffer(
          input_data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          memory_space, /*device_layout=*/nullptr));

  // With xla_cpu_ftz=true (default), subnormals are flushed to zero.
  {
    CompileOptions compile_options;
    compile_options.executable_build_options.mutable_debug_options()
        ->set_xla_cpu_ftz(true);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtLoadedExecutable> executable,
        client->CompileAndLoad(xla_computation, compile_options));
    ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
        executable->Execute({{input_buffer.get()}}, {}));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                         result[0][0]->ToLiteral().Await());
    EXPECT_EQ(literal->Get<float>({0}), 0.0f);
    EXPECT_EQ(literal->Get<float>({1}), 0.0f);
    EXPECT_FLOAT_EQ(literal->Get<float>({2}), 1.0f);
  }

  // With xla_cpu_ftz=false, subnormals are preserved.
  {
    CompileOptions compile_options;
    compile_options.executable_build_options.mutable_debug_options()
        ->set_xla_cpu_ftz(false);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtLoadedExecutable> executable,
        client->CompileAndLoad(xla_computation, compile_options));
    ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
        executable->Execute({{input_buffer.get()}}, {}));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                         result[0][0]->ToLiteral().Await());
    EXPECT_EQ(literal->Get<float>({0}), 1e-44f * 0.5f);
    EXPECT_EQ(literal->Get<float>({1}), -1e-44f * 0.5f);
    EXPECT_FLOAT_EQ(literal->Get<float>({2}), 1.0f);
    EXPECT_EQ(literal->Get<float>({3}), 1e-38f * 0.5f);
  }

  // Single-threaded Eigen::ThreadPoolDevice with a null pool should work
  // without crashing and still preserve subnormals when xla_cpu_ftz=false.
  {
    Eigen::ThreadPoolDevice null_pool_device(/*pool=*/nullptr, /*num_cores=*/1);
    CpuClientOptions null_pool_options;
    null_pool_options.intra_op_device = &null_pool_device;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> single_client,
                         GetPjRtCpuClient(std::move(null_pool_options)));
    PjRtDevice* single_device = single_client->addressable_devices()[0];
    ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * single_memory_space,
                         single_device->default_memory_space());
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> single_input,
        single_client->BufferFromHostBuffer(
            input_data.data(), shape.element_type(), shape.dimensions(),
            /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
            single_memory_space, /*device_layout=*/nullptr));
    CompileOptions compile_options;
    compile_options.executable_build_options.mutable_debug_options()
        ->set_xla_cpu_ftz(false);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtLoadedExecutable> executable,
        single_client->CompileAndLoad(xla_computation, compile_options));
    ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
        executable->Execute({{single_input.get()}}, {}));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                         result[0][0]->ToLiteral().Await());
    EXPECT_EQ(literal->Get<float>({0}), 1e-44f * 0.5f);
    EXPECT_EQ(literal->Get<float>({1}), -1e-44f * 0.5f);
    EXPECT_FLOAT_EQ(literal->Get<float>({2}), 1.0f);
    EXPECT_EQ(literal->Get<float>({3}), 1e-38f * 0.5f);
  }

  // Verify that a computation partitioned across multiple intra-op worker
  // threads preserves subnormals on every worker thread.
  {
    static constexpr int64_t kDim = 256;
    static constexpr char kParallelProgram[] = R"(
HloModule SubnormalParallelTest
ENTRY main {
  lhs = f32[256,256] parameter(0)
  rhs = f32[256,256] parameter(1)
  ROOT dot = f32[256,256] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "test_intra_op", 4);
    Eigen::ThreadPoolDevice intra_op_device(pool.AsEigenThreadPool(),
                                            pool.NumThreads());
    CpuClientOptions parallel_options;
    parallel_options.intra_op_device = &intra_op_device;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> parallel_client,
                         GetPjRtCpuClient(std::move(parallel_options)));
    PjRtDevice* parallel_device = parallel_client->addressable_devices()[0];
    ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * parallel_memory_space,
                         parallel_device->default_memory_space());

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> large_hlo,
                         ParseAndReturnUnverifiedModule(kParallelProgram, {}));
    XlaComputation large_comp(large_hlo->ToProto());
    CompileOptions compile_options;
    compile_options.executable_build_options.mutable_debug_options()
        ->set_xla_cpu_ftz(false);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtLoadedExecutable> executable,
        parallel_client->CompileAndLoad(large_comp, compile_options));
    Shape mat_shape = ShapeUtil::MakeShape(F32, {kDim, kDim});
    const float subnormal = 1e-44f;
    std::vector<float> lhs_in(kDim * kDim, subnormal);
    std::vector<float> rhs_in(kDim * kDim, 0.0f);
    for (int64_t i = 0; i < kDim; ++i) {
      rhs_in[i * kDim + i] = 0.5f;
    }
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> lhs_buf,
        parallel_client->BufferFromHostBuffer(
            lhs_in.data(), mat_shape.element_type(), mat_shape.dimensions(),
            /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
            parallel_memory_space, /*device_layout=*/nullptr));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> rhs_buf,
        parallel_client->BufferFromHostBuffer(
            rhs_in.data(), mat_shape.element_type(), mat_shape.dimensions(),
            /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
            parallel_memory_space, /*device_layout=*/nullptr));

    ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
        executable->Execute({{lhs_buf.get(), rhs_buf.get()}}, {}));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                         result[0][0]->ToLiteral().Await());
    absl::Span<const float> out = literal->data<float>();
    ASSERT_EQ(out.size(), kDim * kDim);
    const float expected = subnormal * 0.5f;
    for (int64_t i = 0; i < kDim * kDim; ++i) {
      ASSERT_EQ(out[i], expected) << "Flushed at index " << i;
    }

    // Also verify a per-execution CpuExecuteContext intra-op thread pool
    // override wraps worker tasks so subnormals are preserved.
    tsl::thread::ThreadPool override_pool(tsl::Env::Default(),
                                          "test_override_intra_op", 4);
    Eigen::ThreadPoolDevice override_device(override_pool.AsEigenThreadPool(),
                                            override_pool.NumThreads());
    CpuExecuteContext override_context;
    override_context.set_intra_op_thread_pool(&override_device);
    ExecuteOptions execute_options;
    execute_options.context = &override_context;
    ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> override_result,
        executable->Execute({{lhs_buf.get(), rhs_buf.get()}}, execute_options));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> override_literal,
                         override_result[0][0]->ToLiteral().Await());
    absl::Span<const float> override_out = override_literal->data<float>();
    ASSERT_EQ(override_out.size(), kDim * kDim);
    for (int64_t i = 0; i < kDim * kDim; ++i) {
      ASSERT_EQ(override_out[i], expected)
          << "Flushed at index " << i << " with CpuExecuteContext override";
    }
  }
}

TEST(PjRtCpuClientTest,
     ShardyManualComputationPartitionMismatchReportsCompileDiagnostic) {
  constexpr absl::string_view kShardedManualProgram = R"mlir(
    module @shmap_mismatch {
      sdy.mesh @mesh = <["x"=2]>
      func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
        %0 = sdy.manual_computation(%arg0)
            in_shardings=[<@mesh, [{"x"}]>]
            out_shardings=[<@mesh, [{"x"}]>]
            manual_axes={"x"} (%arg1: tensor<4xf32>) {
          %1 = stablehlo.add %arg1, %arg1 : tensor<4xf32>
          sdy.return %1 : tensor<4xf32>
        } : (tensor<8xf32>) -> tensor<8xf32> loc("shmap_repro.py":42:7)
        return %0 : tensor<8xf32>
      }
    })mlir";

  CpuClientOptions cpu_options;
  cpu_options.cpu_device_count = 4;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetPjRtCpuClient(std::move(cpu_options)));

  auto compile_mlir = [&](absl::string_view program, int num_replicas,
                          int num_partitions, bool use_tuple_args,
                          bool enable_hlo_sharding_v3)
      -> absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> {
    auto context = std::make_unique<mlir::MLIRContext>();
    ABSL_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> mlir_module,
                     ParseMlirModuleString(program, *context));
    CompileOptions options;
    options.parameter_is_tupled_arguments = use_tuple_args;
    ExecutableBuildOptions& build_options = options.executable_build_options;
    build_options.set_num_replicas(num_replicas);
    build_options.set_num_partitions(num_partitions);
    build_options.set_use_spmd_partitioning(true);
    build_options.set_use_shardy_partitioner(true);
    build_options.mutable_debug_options()->set_xla_enable_hlo_sharding_v3(
        enable_hlo_sharding_v3);
    DeviceAssignment device_assignment(num_replicas, num_partitions);
    for (int r = 0; r < num_replicas; ++r) {
      for (int p = 0; p < num_partitions; ++p) {
        device_assignment(r, p) = r * num_partitions + p;
      }
    }
    build_options.set_device_assignment(device_assignment);
    return client->CompileAndLoad(
        MaybeOwningMlirModule(std::move(context), std::move(mlir_module)),
        options);
  };

  for (bool use_tuple_args : {false, true}) {
    for (bool enable_v3 : {false, true}) {
      absl::string_view expected_mesh =
          enable_v3 ? "sharding={mesh['x'=2], manual}"
                    : "xla.sdy.meshes={mesh = #sdy.mesh<[\"x\"=2]>}";
      // Single-partition compile (`num_partitions=1`) with a 2-device manual
      // computation fails in ShardyXLA with a partition mismatch diagnostic
      // rather than a backend custom-call error.
      EXPECT_THAT(
          compile_mlir(kShardedManualProgram, /*num_replicas=*/1,
                       /*num_partitions=*/1, use_tuple_args, enable_v3),
          StatusIs(
              absl::StatusCode::kInvalidArgument,
              AllOf(HasSubstr("Shardy manual computation (shard_map)"),
                    HasSubstr("Shardy sharding propagation is disabled"),
                    HasSubstr(expected_mesh), HasSubstr("num_partitions=1"),
                    HasSubstr("global shape f32[8] -> local shape f32[4]"),
                    HasSubstr("shmap_repro.py:42"),
                    Not(HasSubstr("Custom call")),
                    Not(HasSubstr("Custom emitter")))));

      // Multi-replica single-partition compile (`replica_count=2`,
      // `num_partitions=1`) reports both counts.
      EXPECT_THAT(
          compile_mlir(kShardedManualProgram, /*num_replicas=*/2,
                       /*num_partitions=*/1, use_tuple_args, enable_v3),
          StatusIs(absl::StatusCode::kInvalidArgument,
                   AllOf(HasSubstr(expected_mesh),
                         HasSubstr("num_partitions=1 and replica_count=2"))));
    }
  }

  // Multi-partition compile (`num_partitions=4`) with a replicated 2-device
  // manual computation also fails with a mesh vs partition count diagnostic.
  constexpr absl::string_view kReplicatedManualProgram = R"mlir(
    module @replicated_shmap_mismatch {
      sdy.mesh @mesh = <["x"=2]>
      func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
        %0 = sdy.manual_computation(%arg0)
            in_shardings=[<@mesh, [{}]>]
            out_shardings=[<@mesh, [{}]>]
            manual_axes={"x"} (%arg1: tensor<8xf32>) {
          sdy.return %arg1 : tensor<8xf32>
        } : (tensor<8xf32>) -> tensor<8xf32>
        return %0 : tensor<8xf32>
      }
    })mlir";
  for (bool enable_v3 : {false, true}) {
    EXPECT_THAT(
        compile_mlir(kReplicatedManualProgram, /*num_replicas=*/1,
                     /*num_partitions=*/4, /*use_tuple_args=*/false, enable_v3),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("Shardy manual computation (shard_map)"),
                       HasSubstr("mesh #sdy.mesh<[\"x\"=2]> with 2 devices"),
                       HasSubstr("num_partitions=4"))));
  }
}

}  // namespace

//===----------------------------------------------------------------------===//
// Performance benchmarks below
//===----------------------------------------------------------------------===//

static void BM_CreateZeroCopyBuffer(benchmark::State& state) {
  auto client = GetPjRtCpuClient({});
  PjRtDevice* device = (*client)->devices().front();
  PjRtMemorySpace* memory_space = *device->default_memory_space();

  alignas(32) float value = 1.0f;

  for (auto _ : state) {
    auto buffer = (*client)->BufferFromHostBuffer(
        &value, PrimitiveType::F32, {}, std::nullopt,
        PjRtClient::HostBufferSemantics::kImmutableZeroCopy, nullptr,
        memory_space, /*device_layout=*/nullptr);
    CHECK_OK(buffer) << "Failed to create a buffer from a host buffer";
  }
}

BENCHMARK(BM_CreateZeroCopyBuffer);

}  // namespace xla
