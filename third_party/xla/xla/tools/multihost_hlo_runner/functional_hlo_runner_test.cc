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

#include "xla/tools/multihost_hlo_runner/functional_hlo_runner.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "xla/tests/xla_test_backend_predicates.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/client/executable_build_options.h"
#include "xla/debug_options_flags.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/compiled_memory_stats.h"
#include "xla/pjrt/distributed/in_memory_key_value_store.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/pjrt/gpu/allocator_config.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/mock_pjrt_client.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_gpu/xla_gpu_client_options.h"
#include "xla/pjrt/scoped_async_tracking_event.h"
#include "xla/primitive_util.h"
#include "xla/runtime/chip_id.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/large_hlo_snapshot_serialization/serialization.h"
#include "xla/service/computation_layout.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/platform_util.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/tests/test_utils.h"
#include "xla/tools/multihost_hlo_runner/create_client.h"
#include "xla/tools/multihost_hlo_runner/hlo_input_output_format.h"
#include "xla/tools/multihost_hlo_runner/hlo_runner_profiler.h"
#include "xla/tools/multihost_hlo_runner/profiler_interface.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/file_system_helper.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/subprocess.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/profiler/utils/group_events.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/tsl/util/command_line_flags.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace {

using ::testing::_;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Lt;
using ::testing::Not;
using ::testing::Pair;
using ::testing::Property;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;
using HloModuleAndArguments = ::xla::FunctionalHloRunner::HloModuleAndArguments;

constexpr absl::string_view kStablehloModuleStr = R"mlir(
  module {
    func.func @main(%arg0: tensor<4xi32>) -> tensor<4xi32> {
      %0 = stablehlo.constant dense<0> : tensor<4xi32>
      %1 = stablehlo.add %arg0, %0 : tensor<4xi32>
      func.return %1 : tensor<4xi32>
    }
  }
  )mlir";

std::string GetHloPath(std::string file_name) {
  return tsl::io::JoinPath(tsl::testing::XlaSrcRoot(), "tools",
                           "multihost_hlo_runner", "data", file_name);
}

absl::StatusOr<std::unique_ptr<xla::PjRtClient>> GetPjRtClient() {
  if (test::DeviceTypeIs(test::kCpu)) {
    return CreateHostClient();
  }
  return CreateGpuClient({});
}

using FunctionalHloRunnerTest = ::testing::Test;

TEST_F(FunctionalHloRunnerTest, SingleDeviceHlo) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  // Options corresponding to --num_replicas=1 --num_partitions=1
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 1;
  FunctionalHloRunner::RunningOptions running_options;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText));
}

TEST_F(FunctionalHloRunnerTest, SingleDeviceStableHlo) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  xla::CompileOptions compile_options;
  *compile_options.executable_build_options.mutable_debug_options() =
      GetDebugOptionsFromFlags();
  compile_options.executable_build_options.set_num_replicas(1);
  compile_options.executable_build_options.set_num_partitions(1);
  FunctionalHloRunner::RunningOptions running_options;
  auto context = std::make_unique<mlir::MLIRContext>();
  TF_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> stablehlo_module,
      xla::ParseMlirModuleString(kStablehloModuleStr, *context));
  TF_EXPECT_OK(FunctionalHloRunner::CompileAndRun(
      *client, preproc_options, compile_options, running_options,
      MaybeOwningMlirModule(std::move(context), std::move(stablehlo_module)),
      /*arguments=*/{}, /*engine=*/nullptr));
}

// TODO(b/475218574): Re-enable once the test is fixed.
TEST_F(FunctionalHloRunnerTest, DISABLED_SingleDevicePinnedHostZeroInputs) {
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "This test is specialized for GPU platform!";
  }

  TF_ASSERT_OK_AND_ASSIGN(std::string platform_name,
                          PlatformUtil::CanonicalPlatformName("gpu"));

  TF_ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                          se::PlatformManager::PlatformWithName(
                              absl::AsciiStrToUpper(platform_name)));

  TF_ASSERT_OK_AND_ASSIGN(auto executors,
                          PlatformUtil::GetStreamExecutors(platform));
  EXPECT_TRUE(!executors.empty());
  const auto& desc = executors[0]->GetDeviceDescription();
  if (platform_name == "rocm") {
    if (!desc.rocm_compute_capability().has_fp8_support()) {
      GTEST_SKIP() << "This test requires fp8 support!";
    }
  }

  GpuClientOptions gpu_opts;
  gpu_opts.allocator_config.kind = GpuAllocatorConfig::Kind::kPlatform;
  gpu_opts.should_stage_host_to_device_transfers = false;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          CreateGpuClient(gpu_opts));

  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 1;

  auto set_host_memory_space = [](ShapeLayout* layout) {
    Shape shape = layout->shape();
    ShapeUtil::ForEachMutableSubshape(&shape, [](Shape* subshape,
                                                 const ShapeIndex& index) {
      if (subshape->IsArray()) {
        subshape->mutable_layout()->set_memory_space(Layout::kHostMemorySpace);
      }
    });
    *layout = ShapeLayout(shape);
  };

  TF_ASSERT_OK_AND_ASSIGN(
      auto hlo_module_and_arguments,
      FunctionalHloRunner::LoadHloModuleAndArguments(
          {GetHloPath("fp8_gemm_loop.hlo")}, InputFormat::kText));
  auto hlo_module = std::move(hlo_module_and_arguments.hlo_module);

  auto& entry_layout =
      *hlo_module->mutable_config().mutable_entry_computation_layout();

  FunctionalHloRunner::PerDeviceLiteralVecType arguments;
  auto& args_vector = arguments[0];

  const auto& params =
      hlo_module->entry_computation()->parameter_instructions();
  args_vector.resize(params.size());
  for (size_t i = 0; i < params.size(); ++i) {
    const auto& shape = params[i]->shape();
    EXPECT_TRUE(shape.IsArray());
    Literal literal(shape);
    primitive_util::ArrayTypeSwitch(
        [&](auto prim_const) {
          using T = primitive_util::NativeTypeOf<prim_const>;
          int idx = 0;
          for (auto& val : literal.data<T>()) {
            // Zero-out all input arguments except for the matrix B
            val = static_cast<T>(i == 1 ? 0.05f + (idx + 1) / 100.f : 0.0f);
          }
          idx++;
        },
        shape.element_type());
    args_vector[i] = std::move(literal);
  }

  EXPECT_EQ(entry_layout.parameter_count(), 3);
  // Allocate the matrix C in pinned mem that would make the loading slow
  set_host_memory_space(entry_layout.mutable_parameter_layout(2));

  FunctionalHloRunner::RunningOptions running_options;
  TF_ASSERT_OK_AND_ASSIGN(
      CompileOptions compile_options,
      FunctionalHloRunner::CreateCompileOptions(*client, raw_compile_options));

  TF_ASSERT_OK_AND_ASSIGN(auto output,
                          FunctionalHloRunner::CompileAndRun(
                              *client, preproc_options, compile_options,
                              running_options, hlo_module.get(), arguments));

  for (const auto& [dev, vec] : output) {
    for (const auto& item : vec) {
      bool res = item.EachCellUntilFailure<float>(
          [](absl::Span<const int64_t> indices, auto value) -> bool {
            return Eigen::numext::isfinite(value) &&
                   Eigen::numext::abs(value) < 1e-8;
          });
      EXPECT_TRUE(res);
    }
  }
}

TEST_F(FunctionalHloRunnerTest, SingleDeviceHloWithRandomEngine) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  // Options corresponding to --num_replicas=1 --num_partitions=1
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 1;
  FunctionalHloRunner::RunningOptions running_options;
  std::minstd_rand0 engine(42);

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText,
      /*dump_output_to=*/"", /*task_id=*/0, /*num_nodes=*/1,
      /*kv_store=*/nullptr, /*engine=*/&engine));
}

TEST_F(FunctionalHloRunnerTest, SingleDeviceHloThroughStableHlo) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  preproc_options.compile_as_stablehlo = true;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 1;
  FunctionalHloRunner::RunningOptions running_options;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText));
}

TEST_F(FunctionalHloRunnerTest, SingleDeviceStableHloThroughStableHlo) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       GetPjRtClient());

  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  preproc_options.compile_as_stablehlo = true;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 1;
  FunctionalHloRunner::RunningOptions running_options;

  EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("single_device.stablehlo")}, InputFormat::kStableHlo));
}

TEST_F(FunctionalHloRunnerTest, SingleDeviceHloWithExecutionProfile) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());
  std::vector<ExecutionProfile> profiles;
  FunctionalHloRunner::RunningOptions running_options;
  running_options.num_repeats = 2;
  running_options.execution_profiles = &profiles;
  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client,
      /* preproc_options= */ {},
      /* raw_compile_options = */ {}, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText));
  ASSERT_EQ(profiles.size(), 2);
  if (client->platform_name() == "cuda") {
    // CPU backend does not fill the profile at the moment.
    EXPECT_GT(profiles[0].compute_time_ns(), 0);
    EXPECT_GT(profiles[1].compute_time_ns(), 0);
  }
}

TEST_F(FunctionalHloRunnerTest, GPUProfilerWithEmptyDumpPathReturnsError) {
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "GPU-only test";
  }
  std::string empty_profile_dump_path = "";
  EXPECT_THAT(
      HLORunnerProfiler::Create(empty_profile_dump_path, /*keep_xspace=*/true),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(FunctionalHloRunnerTest, GPUProfilerKeepXSpaceReturnsNonNullXSpace) {
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "GPU-only test";
  }
  std::string profile_dump_path =
      tsl::io::JoinPath(testing::TempDir(), "xspace.pb");
  tsl::Env* env = tsl::Env::Default();
  tsl::FileSystem* fs = nullptr;
  TF_ASSERT_OK(env->GetFileSystemForFile(profile_dump_path, &fs));

  FunctionalHloRunner::RunningOptions running_options;
  TF_ASSERT_OK_AND_ASSIGN(
      auto profiler,
      HLORunnerProfiler::Create(profile_dump_path, /*keep_xspace=*/true));
  running_options.profiler = profiler.get();

  profiler->CreateSession();
  profiler->UploadSession();
  EXPECT_NE(profiler->GetXSpace(), nullptr);
  EXPECT_GT(profiler->GetXSpace()->planes_size(), 0);
  TF_EXPECT_OK(env->FileExists(profile_dump_path));
}

TEST_F(FunctionalHloRunnerTest, GPUProfilerMultipleSessionsSaveUniqueFiles) {
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "GPU-only test";
  }
  std::string profile_dump_path =
      tsl::io::JoinPath(testing::TempDir(), "multi_xspace.pb");
  std::string second_profile_dump_path =
      tsl::io::JoinPath(testing::TempDir(), "multi_xspace_1.pb");
  std::string third_profile_dump_path =
      tsl::io::JoinPath(testing::TempDir(), "multi_xspace_2.pb");
  tsl::Env* env = tsl::Env::Default();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HLORunnerProfiler> profiler,
      HLORunnerProfiler::Create(profile_dump_path, /*keep_xspace=*/false));

  profiler->CreateSession();
  profiler->UploadSession();
  EXPECT_OK(env->FileExists(profile_dump_path));

  profiler->CreateSession();
  profiler->UploadSession();
  EXPECT_OK(env->FileExists(second_profile_dump_path));

  profiler->CreateSession();
  profiler->UploadSession();
  EXPECT_OK(env->FileExists(third_profile_dump_path));
}

TEST_F(FunctionalHloRunnerTest,
       SingleDeviceHloWithGPUProfilerSavesXSpaceToDisk) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());
  std::string profile_dump_path =
      tsl::io::JoinPath(testing::TempDir(), "xspace.pb");

  std::unique_ptr<HLORunnerProfiler> profiler;
  FunctionalHloRunner::RunningOptions running_options;
  TF_ASSERT_OK_AND_ASSIGN(
      profiler,
      HLORunnerProfiler::Create(profile_dump_path, /*keep_xspace=*/true));
  running_options.profiler = profiler.get();

  running_options.num_repeats = 2;
  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client,
      /* preproc_options= */ {},
      /* raw_compile_options = */ {}, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText));

  if (client->platform_name() == "cuda") {
    EXPECT_NE(profiler->GetXSpace(), nullptr);
    EXPECT_GT(profiler->GetXSpace()->planes_size(), 0);
  }
}

TEST_F(FunctionalHloRunnerTest, MultiRepeatProfilingEmitsStepMarkers) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       GetPjRtClient());
  std::string profile_dump_path =
      tsl::io::JoinPath(testing::TempDir(), "multi_repeat_xspace.pb");

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HLORunnerProfiler> profiler,
      HLORunnerProfiler::Create(profile_dump_path, /*keep_xspace=*/true));
  FunctionalHloRunner::RunningOptions running_options;
  running_options.profiler = profiler.get();
  running_options.num_repeats = 3;
  running_options.num_repeats_with_profiler = 2;
  running_options.recreate_buffers_between_repeats = false;
  running_options.recreate_profiler_session_between_repeats = false;

  ASSERT_THAT(FunctionalHloRunner::LoadAndRunAndDump(
                  *client, /*preproc_options=*/{}, /*raw_compile_options=*/{},
                  running_options, {GetHloPath("single_device.hlo")},
                  InputFormat::kText),
              absl_testing::IsOk());
  ASSERT_NE(profiler->GetXSpace(), nullptr);

  tensorflow::profiler::XSpace xspace = *profiler->GetXSpace();
  tsl::profiler::EventForest event_forest;
  tsl::profiler::GroupTfEvents(&xspace, &event_forest);

  // GPU device_tracer is not linked in this test target, so verify host
  // step-marker grouping directly on the collected XSpace.
  EXPECT_THAT(
      event_forest.GetGroupMetadataMap(),
      UnorderedElementsAre(
          Pair(_, Field(&tsl::profiler::GroupMetadata::name, "TraceContext 1")),
          Pair(_,
               Field(&tsl::profiler::GroupMetadata::name, "TraceContext 2"))));
}

TEST_F(FunctionalHloRunnerTest, Sharded2Devices) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  constexpr int kRequiredDeviceCount = 2;
  const int kDeviceCount = client->device_count();
  if (kDeviceCount < kRequiredDeviceCount) {
    GTEST_SKIP() << "Requires " << kRequiredDeviceCount
                 << " devices, but found only " << kDeviceCount;
    return;
  }

  // Options corresponding to:
  // --num_replicas=1 --num_partitions=2
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 2;
  FunctionalHloRunner::RunningOptions running_options;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("sharded_2_devices.hlo")}, InputFormat::kText));
}

TEST_F(FunctionalHloRunnerTest, ExecutionProfileIsNotWrittenByMultipleDevices) {
#ifndef ABSL_HAVE_THREAD_SANITIZER
  GTEST_SKIP() << "TSan-only regression test";
#endif

  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "GPU-only test";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       GetPjRtClient());

  constexpr int kRequiredDeviceCount = 2;
  const int kDeviceCount = client->device_count();
  if (kDeviceCount < kRequiredDeviceCount) {
    GTEST_SKIP() << "Requires " << kRequiredDeviceCount
                 << " devices, but found only " << kDeviceCount;
  }

  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 2;
  std::vector<ExecutionProfile> profiles;
  FunctionalHloRunner::RunningOptions running_options;
  running_options.execution_profiles = &profiles;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUninitialized;

  EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client,
      /*preproc_options=*/{}, raw_compile_options, running_options,
      {GetHloPath("sharded_2_devices.hlo")}, InputFormat::kText));
  ASSERT_EQ(profiles.size(), 1);
  EXPECT_GT(profiles[0].compute_time_ns(), 0);
}

TEST_F(FunctionalHloRunnerTest, UseZerosAsInputs) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  constexpr int kRequiredDeviceCount = 2;
  const int kDeviceCount = client->device_count();
  if (kDeviceCount < kRequiredDeviceCount) {
    GTEST_SKIP() << "Requires " << kRequiredDeviceCount
                 << " devices, but found only " << kDeviceCount;
    return;
  }

  // Options corresponding to:
  // --num_replicas=1 --num_partitions=2
  // --hlo_argument_mode=use_zeros_as_input
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 2;
  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseZerosAsInput;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("sharded_2_devices.hlo")}, InputFormat::kText));
}

TEST_F(FunctionalHloRunnerTest, UseUninitializedInputs) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  constexpr int kRequiredDeviceCount = 2;
  const int kDeviceCount = client->device_count();
  if (kDeviceCount < kRequiredDeviceCount) {
    GTEST_SKIP() << "Requires " << kRequiredDeviceCount
                 << " devices, but found only " << kDeviceCount;
    return;
  }

  // Options corresponding to:
  // --num_replicas=1 --num_partitions=2
  // --hlo_argument_mode=uninitialized
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 2;
  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUninitialized;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("sharded_2_devices.hlo")}, InputFormat::kText));
}

// ROCM Error:
// E0000 00:00:1737155629.780742  137227 pjrt_stream_executor_client.cc:3045]
// Execution of replica 0 failed: INTERNAL: Failed to end stream capture:
// hipError_t(901)
TEST_F(FunctionalHloRunnerTest, ShardedComputationUnderStreamCapture) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  constexpr int kRequiredDeviceCount = 2;
  const int kDeviceCount = client->device_count();
  if (kDeviceCount < kRequiredDeviceCount) {
    GTEST_SKIP() << "Requires " << kRequiredDeviceCount
                 << " devices, but found only " << kDeviceCount;
    return;
  }

  // NOTE: debug_options sent to FunctionalHloRunner::LoadAndRunAndDump() get
  // lost during the creating of XlaComputation from HloModuleProto in
  // FunctionalHloRunner::Compile
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.spmd_mode =
      FunctionalHloRunner::SpmdMode::kUseSpmdPartitioning;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 2;
  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("sharded_computation.hlo")}, InputFormat::kText));
}

TEST_F(FunctionalHloRunnerTest, UseUninitializedInputsWithTupledArguments) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  // Options corresponding to:
  // --num_replicas=1 --num_partitions=1
  // --hlo_argument_mode=uninitialized
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.spmd_mode =
      FunctionalHloRunner::SpmdMode::kUseSpmdPartitioning;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 1;
  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUninitialized;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("single_device_tupled.hlo")}, InputFormat::kText));
}

void CompileAndFilecheck(
    absl::string_view hlo_file, absl::string_view pattern,
    const FunctionalHloRunner::PreprocessingOptions& preproc_options,
    const FunctionalHloRunner::HloPassesMode hlo_passes_mode,
    const int num_partitions = 1) {
  tsl::Env* env = tsl::Env::Default();
  std::string dump_dir;
  ASSERT_TRUE(env->LocalTempFilename(&dump_dir));
  tsl::FileSystem* fs = nullptr;
  TF_ASSERT_OK(env->GetFileSystemForFile(dump_dir, &fs));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());
  FunctionalHloRunner::RawCompileOptions opts;
  opts.hlo_passes_mode = hlo_passes_mode;
  opts.num_partitions = num_partitions;
  opts.spmd_mode = FunctionalHloRunner::SpmdMode::kUseSpmdPartitioning;
  opts.xla_dump_to = dump_dir;
  opts.debug_options.set_xla_dump_emitter_re(".*");
  TF_EXPECT_OK(FunctionalHloRunner::LoadAndCompile(
                   *client, preproc_options, opts, hlo_file, InputFormat::kText)
                   .status());

  {
    std::vector<std::string> after_opt_hlo_paths;
    TF_ASSERT_OK(
        fs->GetMatchingPaths(fs->JoinPath(dump_dir, "*after_optimizations.txt"),
                             &after_opt_hlo_paths));
    ASSERT_THAT(after_opt_hlo_paths, SizeIs(1));
    std::string after_opt_hlo;
    TF_ASSERT_OK(
        tsl::ReadFileToString(env, after_opt_hlo_paths[0], &after_opt_hlo));
    EXPECT_THAT(RunFileCheck(after_opt_hlo, pattern),
                absl_testing::IsOkAndHolds(true));
  }

  // Check that the LLVM IR has been generated.
  if (!test::DeviceTypeIs(test::kCpu)) {
    std::vector<std::string> ir_paths;
    TF_ASSERT_OK(fs->GetMatchingPaths(fs->JoinPath(dump_dir, "*ir-no-opt.ll"),
                                      &ir_paths));
    ASSERT_THAT(ir_paths, SizeIs(testing::Ge(1)));
  }
}

TEST_F(FunctionalHloRunnerTest, KeepLayoutsFromHloModule) {
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  preproc_options.use_layouts_from_hlo_module = true;

  CompileAndFilecheck(GetHloPath("single_device.hlo"),
                      // Check that non-standard layouts are preserved.
                      R"(
// CHECK: entry_computation_layout={(f32[2,2]{0,1})->f32[2,2]{0,1}}
// CHECK: f32[2,2]{0,1} parameter(0)
// CHECK: ROOT {{.*}} = f32[2,2]{0,1}
)",
                      preproc_options,
                      FunctionalHloRunner::HloPassesMode::kStandardCompile,
                      /*num_partitions=*/1);
}

TEST_F(FunctionalHloRunnerTest, AutoLayoutAssignsNonDefaultLayout) {
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "CPU doesn't support auto-layout yet.";
  }
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  preproc_options.use_layouts_from_hlo_module = true;
  CompileAndFilecheck(
      GetHloPath("auto_layout.hlo"),
      // Makes batch dimension major.
      "// CHECK: entry_computation_layout={(bf16[4096,64,8]{1,0,2}",
      preproc_options, FunctionalHloRunner::HloPassesMode::kStandardCompile,
      /*num_partitions=*/1);
}

TEST_F(FunctionalHloRunnerTest, FixedLayoutAssignsNonDefaultLayout) {
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "CPU doesn't support auto-layout yet.";
  }
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  preproc_options.force_auto_layout = true;
  CompileAndFilecheck(
      GetHloPath("fixed_layout.hlo"),
      // Makes batch dimension major.
      "// CHECK: entry_computation_layout={(bf16[4096,64,8]{1,0,2}",
      preproc_options, FunctionalHloRunner::HloPassesMode::kStandardCompile,
      /*num_partitions=*/1);
}

TEST_F(FunctionalHloRunnerTest, CanCompileWithoutHavingEnoughGpus) {
  CompileAndFilecheck(GetHloPath("sharded_16_devices.hlo"),
                      // Check that the sharding was done correctly.
                      R"(
      // CHECK: param{{.*}} = f32[16,1]{1,0}
      // CHECK: add{{.*}} = f32[16,1]{1,0}
    )",
                      /*preproc_options=*/{},
                      FunctionalHloRunner::HloPassesMode::kStandardCompile,
                      /*num_partitions=*/16);
}

TEST_F(FunctionalHloRunnerTest, WhileKnownTripCountGetsCapped) {
  FunctionalHloRunner::PreprocessingOptions opts;
  opts.while_execution_count = 5;
  opts.annotate_while_loop_trip_count = true;
  CompileAndFilecheck(GetHloPath("while_with_known_trip_count.hlo"),
                      R"(
      // CHECK: constant(5)
      // CHECK: "known_trip_count":{"n":"5"}
    )",
                      opts,
                      FunctionalHloRunner::HloPassesMode::kRunXLABackendOnly);
}

namespace {
absl::StatusOr<std::string> GetExpectedBackendFingerprint() {
  ABSL_ASSIGN_OR_RETURN(std::string platform_name,
                   PlatformUtil::CanonicalPlatformName("gpu"));
  if (platform_name == "rocm") {
    return "3128633344";
  }
  return "3718979401";
}
}  // namespace

// Name of the test binary.
static const char* binary_name;
constexpr int kNumNodes = 2;

TEST_F(FunctionalHloRunnerTest, ShardedAutotuningWorks) {
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "GPU-only test.";
  }

  TF_ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());

  tsl::setenv("TF_CPP_VMODULE", "autotuner_pass=2,autotuner=2",
              /*overwrite=*/true);
  // Pick the coordination service port dynamically: a hard-coded port makes
  // the test fail whenever anything else on the machine happens to hold it.
  const int coordination_port = tsl::testing::PickUnusedPortOrDie();

  tsl::SubProcess child[kNumNodes];
  for (int node_id = 0; node_id < kNumNodes; ++node_id) {
    std::vector<std::string> argv;
    argv.push_back(binary_name);
    argv.push_back("--xla_gpu_shard_autotuning");
    argv.push_back(absl::StrFormat("--node_id=%d", node_id));
    argv.push_back(
        absl::StrFormat("--coordination_port=%d", coordination_port));
    if (!tsl::kIsOpenSource) {
      argv.push_back("--logtostderr");
      argv.push_back("--vmodule=autotuner_pass=2,autotuner=2");
    }
    child[node_id].SetProgram(binary_name, argv);
    child[node_id].SetChannelAction(tsl::CHAN_STDOUT, tsl::ACTION_PIPE);
    child[node_id].SetChannelAction(tsl::CHAN_STDERR, tsl::ACTION_PIPE);
    ASSERT_TRUE(child[node_id].Start()) << "node " << node_id;
  }
  for (int node_id = 0; node_id < kNumNodes; ++node_id) {
    std::string stdout_str;
    std::string stderr_str;
    int child_status =
        child[node_id].Communicate(nullptr, &stdout_str, &stderr_str);
    EXPECT_EQ(child_status, 0) << " node " << node_id << "\nstdout:\n"
                               << stdout_str << "\nstderr:\n"
                               << stderr_str;
  }
}

absl::Status ShardedAutotuningWorksTestBody(const int node_id,
                                            const int coordination_port) {
  GpuClientOptions gpu_options;
  gpu_options.node_id = node_id;
  gpu_options.num_nodes = kNumNodes;
  gpu_options.allowed_devices = {node_id};
  ABSL_ASSIGN_OR_RETURN(
      PjRtEnvironment env,
      xla::GetPjRtEnvironmentForGpu(
          absl::StrFormat("127.0.0.1:%d", coordination_port), gpu_options,
          /*init_timeout=*/absl::Seconds(120)));
  TF_RET_CHECK(env.kv_store != nullptr);
  TF_RET_CHECK(env.client->device_count() == kNumNodes);
  TF_RET_CHECK(env.client->addressable_device_count() == 1);

  // The logic for exchanging autotuning results is tested using mocks in
  // autotuner_test.cc. Here, we just check that compilation
  // actually succeeds, and that the autotuner runs correctly ends up storing
  // results for each node in the key-value store.
  ABSL_RETURN_IF_ERROR(
      FunctionalHloRunner::LoadAndCompile(
          *env.client, FunctionalHloRunner::PreprocessingOptions{},
          FunctionalHloRunner::RawCompileOptions{.num_replicas = kNumNodes},
          GetHloPath("multiple_gemm_fusions.hlo"), InputFormat::kText, node_id,
          kNumNodes, /*kv_store=*/nullptr,
          /*use_gpu_count_workaround=*/false)
          .status());
  if (node_id == 0) {
    ABSL_ASSIGN_OR_RETURN(std::string backend_fp, GetExpectedBackendFingerprint());
    bool use_new_format =
        xla::GetDebugOptionsFromFlags().xla_gpu_use_new_autotune_cache_format();
    std::string key_prefix =
        use_new_format ? "autotune_cache_" : "autotune_results_";
    ABSL_ASSIGN_OR_RETURN(
        std::string results0,
        env.kv_store->Get(
            absl::StrCat(key_prefix, "fda6faffd312182b0b13b647233621fc_",
                         backend_fp, "_0"),
            absl::Seconds(1)));
    CHECK(!results0.empty());
    ABSL_ASSIGN_OR_RETURN(
        std::string results1,
        env.kv_store->Get(
            absl::StrCat(key_prefix, "fda6faffd312182b0b13b647233621fc_",
                         backend_fp, "_1"),
            absl::Seconds(1)));
    CHECK(!results1.empty());
    // The nodes autotune different fusions.
    CHECK_NE(results0, results1);
  }
  return absl::OkStatus();
}

absl::Status RunShardedHloWithClient(xla::PjRtClient& client) {
  // This method corresponds to:
  // --num_replicas=1 --num_partitions=16
  xla::DebugOptions debug_options;
  debug_options.set_xla_gpu_autotune_level(0);
  debug_options.set_xla_gpu_libnvjitlink_mode(
      xla::DebugOptions::LIB_NV_JIT_LINK_MODE_DISABLED);
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.debug_options = debug_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 16;

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseZerosAsInput;

  return FunctionalHloRunner::LoadAndRunAndDump(
      client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("sharded_16_devices.hlo")}, InputFormat::kText);
}

TEST_F(FunctionalHloRunnerTest, PreservesAutoLayout) {
  TF_ASSERT_OK_AND_ASSIGN(
      HloModuleAndArguments hlo_module_and_arguments,
      FunctionalHloRunner::LoadHloModuleAndArguments(
          GetHloPath("single_gemm_fusion.hlo"), InputFormat::kText));
  const ComputationLayout& layout =
      hlo_module_and_arguments.hlo_module->config().entry_computation_layout();
  EXPECT_EQ(layout.parameter_count(), 2);
  EXPECT_FALSE(layout.parameter_layouts()[0].AnyLayoutIsSet());
  EXPECT_TRUE(layout.parameter_layouts()[1].AnyLayoutIsSet());
  EXPECT_FALSE(layout.result_layout().AnyLayoutIsSet());
}

TEST_F(FunctionalHloRunnerTest, MakeFakeLiteralWithSameValue) {
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "GPU-only test";
  }

  TF_ASSERT_OK_AND_ASSIGN(
      HloModuleAndArguments hlo_module_and_arguments,
      FunctionalHloRunner::LoadHloModuleAndArguments(
          GetHloPath("dynamic_shaped_arguments.hlo"), InputFormat::kText));

  const auto params = hlo_module_and_arguments.hlo_module->entry_computation()
                          ->parameter_instructions();

  for (const auto& param : params) {
    LOG(INFO) << "param: " << param->ToString();
    CHECK_EQ(param->shape().is_dynamic(), true);
  }

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  // Options corresponding to --num_replicas=1 --num_partitions=1
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  CompileOptions compile_options;
  *compile_options.executable_build_options.mutable_debug_options() =
      GetDebugOptionsFromFlags();
  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseDeviceIdAsInput;

  std::minstd_rand0 engine(42);
  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRun(
      *client, preproc_options, compile_options, running_options,
      {GetHloPath("dynamic_shaped_arguments.hlo")}, InputFormat::kText,
      /*arguments=*/{}, /*engine=*/&engine));
}

TEST_F(FunctionalHloRunnerTest, CanRunWithMockCollectives) {
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "GPU-only test";
  }
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          CreateMockGpuClient(16));

  TF_EXPECT_OK(RunShardedHloWithClient(*client));
}

TEST_F(FunctionalHloRunnerTest, CanCreateMockClientInPjRtEnv) {
  // Tests that the GPU options are propagated correctly to initialize a mock
  // client.
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "GPU-only test";
  }

  GpuClientOptions gpu_options;
  gpu_options.node_id = 0;
  gpu_options.num_nodes = 16;
  gpu_options.enable_mock_nccl = true;
  TF_ASSERT_OK_AND_ASSIGN(
      xla::PjRtEnvironment env,
      GetPjRtEnvironmentForGpu("", gpu_options, absl::Seconds(120)));

  TF_EXPECT_OK(RunShardedHloWithClient(*env.client));
}

TEST_F(FunctionalHloRunnerTest, Sharded2DevicesHloUnoptimizedSnapshot) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  constexpr int kRequiredDeviceCount = 2;
  int device_count = client->device_count();
  if (device_count < kRequiredDeviceCount) {
    GTEST_SKIP() << "Requires " << kRequiredDeviceCount
                 << " devices, but found only " << device_count;
    return;
  }

  // Options corresponding to:
  // --num_replicas=1 --num_partitions=2
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 2;
  raw_compile_options.spmd_mode =
      FunctionalHloRunner::SpmdMode::kUseSpmdPartitioning;
  FunctionalHloRunner::RunningOptions running_options;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("sharded_unoptimized_hlo_snapshot.pbtxt")},
      InputFormat::kUnoptimizedSnapshotProtoText,
      tsl::io::JoinPath(std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"),
                        "dump.txt")));
  tsl::Env* env = tsl::Env::Default();
  tsl::FileSystem* fs = nullptr;
  TF_ASSERT_OK(env->GetFileSystemForFile(
      std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"), &fs));

  std::vector<std::string> filenames;
  TF_ASSERT_OK(fs->GetMatchingPaths(
      tsl::io::JoinPath(std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"), "dump.*"),
      &filenames));

  // The test is sharded, so we expect two dump files with the same result.
  ASSERT_THAT(filenames, SizeIs(2));
  std::string result;
  std::string exp_result = R"(s64[8,1] {
  {0},
  {2},
  {4},
  {6},
  {8},
  {10},
  {12},
  {14}
})";
  for (const auto& filename : filenames) {
    TF_ASSERT_OK(tsl::ReadFileToString(env, filename, &result));
    CHECK_EQ(result, exp_result);
  }
}

TEST_F(FunctionalHloRunnerTest, ReadHloUnoptimizedSnapshotCustomSerialization) {
  std::string path_to_text_hlo =
      GetHloPath("sharded_unoptimized_hlo_snapshot.pbtxt");
  std::string path_to_binary_hlo = tsl::io::JoinPath(
      std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"),
      "sharded_unoptimized_hlo_snapshot_custom_serialization.pb");
  tsl::Env* env = tsl::Env::Default();

  // Read the text proto
  HloUnoptimizedSnapshot message;
  TF_ASSERT_OK(tsl::ReadTextProto(env, path_to_text_hlo, &message));

  // Dump message in the custom binary format
  std::unique_ptr<tsl::WritableFile> file;
  TF_ASSERT_OK(env->NewWritableFile(path_to_binary_hlo, &file));

  tsl::WritableFileCopyingOutputStream output(file.get());

  tsl::protobuf::io::CopyingOutputStreamAdaptor adaptor(&output);
  TF_ASSERT_OK(SerializeHloUnoptimizedSnapshot(message, &adaptor));
  adaptor.Flush();

  TF_ASSERT_OK(file->Close());

  // Read HloModuleAndArguments from text dump.
  TF_ASSERT_OK_AND_ASSIGN(
      HloModuleAndArguments hlo_module_and_arguments_from_text,
      FunctionalHloRunner::LoadHloModuleAndArguments(
          path_to_text_hlo, InputFormat::kUnoptimizedSnapshotProtoText));
  // Read HloModuleAndArguments from binary dump.
  TF_ASSERT_OK_AND_ASSIGN(
      HloModuleAndArguments hlo_module_and_arguments_from_binary,
      FunctionalHloRunner::LoadHloModuleAndArguments(
          path_to_binary_hlo, InputFormat::kUnoptimizedSnapshotProtoBinary));

  // Compare
  CHECK_EQ(hlo_module_and_arguments_from_binary.arguments.size(), 2);

  CHECK_EQ(hlo_module_and_arguments_from_text.hlo_module->ToString(),
           hlo_module_and_arguments_from_binary.hlo_module->ToString());

  CHECK_EQ(hlo_module_and_arguments_from_text.arguments.size(),
           hlo_module_and_arguments_from_binary.arguments.size());
}

TEST_F(FunctionalHloRunnerTest, ReadHloUnoptimizedSnapshot) {
  std::string path_to_text_hlo =
      GetHloPath("sharded_unoptimized_hlo_snapshot.pbtxt");
  std::string path_to_binary_hlo =
      tsl::io::JoinPath(std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"),
                        "sharded_unoptimized_hlo_snapshot.pb");
  tsl::Env* env = tsl::Env::Default();

  // Read the text proto
  HloUnoptimizedSnapshot message;
  TF_ASSERT_OK(tsl::ReadTextProto(env, path_to_text_hlo, &message));

  // Dump message in the custom binary format
  std::unique_ptr<tsl::WritableFile> file;
  TF_ASSERT_OK(env->NewWritableFile(path_to_binary_hlo, &file));

  tsl::WritableFileCopyingOutputStream output(file.get());

  tsl::protobuf::io::CopyingOutputStreamAdaptor adaptor(&output);
  EXPECT_TRUE(message.SerializeToZeroCopyStream(&adaptor));
  adaptor.Flush();

  TF_ASSERT_OK(file->Close());

  // Read HloModuleAndArguments from text dump.
  TF_ASSERT_OK_AND_ASSIGN(
      HloModuleAndArguments hlo_module_and_arguments_from_text,
      FunctionalHloRunner::LoadHloModuleAndArguments(
          path_to_text_hlo, InputFormat::kUnoptimizedSnapshotProtoText));
  // Read HloModuleAndArguments from binary dump.
  TF_ASSERT_OK_AND_ASSIGN(
      HloModuleAndArguments hlo_module_and_arguments_from_binary,
      FunctionalHloRunner::LoadHloModuleAndArguments(
          path_to_binary_hlo, InputFormat::kUnoptimizedSnapshotProtoBinary));

  // Compare
  CHECK_EQ(hlo_module_and_arguments_from_binary.arguments.size(), 2);

  CHECK_EQ(hlo_module_and_arguments_from_text.hlo_module->ToString(),
           hlo_module_and_arguments_from_binary.hlo_module->ToString());

  CHECK_EQ(hlo_module_and_arguments_from_text.arguments.size(),
           hlo_module_and_arguments_from_binary.arguments.size());
}

TEST_F(FunctionalHloRunnerTest,
       ReadHloModuleProtoDoesNotPreserveInstructionIds) {
  std::string path_to_text_hlo =
      GetHloPath("sharded_unoptimized_hlo_snapshot.pbtxt");

  tsl::Env* env = tsl::Env::Default();

  // Read the text proto
  HloUnoptimizedSnapshot message;
  TF_ASSERT_OK(tsl::ReadTextProto(env, path_to_text_hlo, &message));

  // Manually modify instruction ids in the proto.
  int64_t instruction_id_offset = 1000;
  for (HloComputationProto& computation :
       *message.mutable_hlo_module()->mutable_computations()) {
    for (HloInstructionProto& instruction :
         *computation.mutable_instructions()) {
      instruction.set_id(instruction.id() + instruction_id_offset);
      for (int64_t& operand_id : *instruction.mutable_operand_ids()) {
        operand_id += instruction_id_offset;
      }
    }
    computation.set_root_id(computation.root_id() + instruction_id_offset);
  }

  // Dump message in the custom binary format
  std::string path_to_binary_hlo =
      tsl::io::JoinPath(std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"),
                        "sharded_unoptimized_hlo_snapshot_modified_ids.pb");

  std::unique_ptr<tsl::WritableFile> file;
  TF_ASSERT_OK(env->NewWritableFile(path_to_binary_hlo, &file));

  tsl::WritableFileCopyingOutputStream output(file.get());

  tsl::protobuf::io::CopyingOutputStreamAdaptor adaptor(&output);
  EXPECT_TRUE(message.SerializeToZeroCopyStream(&adaptor));
  adaptor.Flush();

  TF_ASSERT_OK(file->Close());

  // Read HloModuleAndArguments from binary dump.
  TF_ASSERT_OK_AND_ASSIGN(
      HloModuleAndArguments hlo_module_and_arguments_from_binary,
      FunctionalHloRunner::LoadHloModuleAndArguments(
          path_to_binary_hlo, InputFormat::kUnoptimizedSnapshotProtoBinary));

  // Check if ids have been re-assigned in a compact way
  HloComputation* entry_computation =
      hlo_module_and_arguments_from_binary.hlo_module->entry_computation();

  EXPECT_THAT(entry_computation->instructions(),
              ElementsAre(Property(&HloInstruction::local_id, Eq(0)),
                          Property(&HloInstruction::local_id, Eq(1)),
                          Property(&HloInstruction::local_id, Eq(2)),
                          Property(&HloInstruction::local_id, Eq(3))));

  // Check that all operand ids are also within the re-assigned range.
  EXPECT_THAT(entry_computation->instructions(),
              Each(Property(&HloInstruction::operands,
                            Each(Property(&HloInstruction::local_id, Lt(4))))));

  EXPECT_THAT(entry_computation->root_instruction()->local_id(), Eq(3));
}

TEST_F(FunctionalHloRunnerTest, FixFakeArguments) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  // Options corresponding to --num_replicas=1 --num_partitions=1
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  CompileOptions compile_options;
  *compile_options.executable_build_options.mutable_debug_options() =
      GetDebugOptionsFromFlags();
  FunctionalHloRunner::RunningOptions running_options;

  std::minstd_rand0 engine(42);
  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRun(
      *client, preproc_options, compile_options, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText,
      /*arguments=*/{}, /*engine=*/&engine));
}

TEST(FunctionalHloRunnerTest, TestHloUnoptimizedSnapshotDeSerialization) {
  std::string path_to_text_hlo =
      GetHloPath("sharded_unoptimized_hlo_snapshot.pbtxt");

  // Read the text proto
  HloUnoptimizedSnapshot snapshot;
  TF_ASSERT_OK(
      tsl::ReadTextProto(tsl::Env::Default(), path_to_text_hlo, &snapshot));

  // Serialize the snapshot to string
  std::string output;
  tsl::protobuf::io::StringOutputStream output_stream(&output);
  TF_ASSERT_OK(SerializeHloUnoptimizedSnapshot(snapshot, &output_stream));

  // Read the snapshot back from the string
  tsl::protobuf::io::ArrayInputStream input_stream(output.data(),
                                                   output.size());
  auto maybe_deserialized_snapshot =
      DeserializeHloUnoptimizedSnapshot(&input_stream);
  ASSERT_TRUE(maybe_deserialized_snapshot.ok());

  EXPECT_EQ(snapshot.SerializeAsString(),
            maybe_deserialized_snapshot->SerializeAsString());
}

TEST(FunctionalHloRunnerTest, TestDebugOptionsAreNotOverwrittenByRawOptions) {
  // If xla_dump_to is set in the raw options, then the debug options are
  // overridden in `CreateCompileOptions` and we lose the dumping debug options.
  // This test checks that we don't overwrite if we don't set xla_dump_to in the
  // raw options, or if `execution_options` has debug options set.
  xla::DebugOptions debug_options;
  debug_options.set_xla_dump_to("test_dump_to");
  debug_options.set_xla_dump_hlo_as_text(true);
  debug_options.set_xla_dump_hlo_as_proto(true);
  debug_options.set_xla_dump_hlo_as_dot(true);
  debug_options.set_xla_dump_hlo_as_url(true);
  debug_options.set_xla_dump_hlo_as_riegeli(true);
  debug_options.set_xla_dump_hlo_as_html(true);
  debug_options.set_xla_dump_hlo_pass_re(".*");
  debug_options.set_xla_dump_hlo_module_re(".*");
  debug_options.set_xla_dump_emitter_re(".*");
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.debug_options = debug_options;
  ExecutionOptions execution_options;
  execution_options.mutable_debug_options()->set_xla_dump_to("cns_path");
  raw_compile_options.execution_options = execution_options;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  TF_ASSERT_OK_AND_ASSIGN(
      CompileOptions compile_options,
      FunctionalHloRunner::CreateCompileOptions(*client, raw_compile_options,
                                                /*task_id=*/0, /*num_nodes=*/1,
                                                /*kv_store=*/nullptr));
  EXPECT_TRUE(compile_options.executable_build_options.debug_options()
                  .xla_dump_hlo_as_text());
  EXPECT_TRUE(compile_options.executable_build_options.debug_options()
                  .xla_dump_hlo_as_proto());
  EXPECT_TRUE(compile_options.executable_build_options.debug_options()
                  .xla_dump_hlo_as_dot());
  EXPECT_TRUE(compile_options.executable_build_options.debug_options()
                  .xla_dump_hlo_as_url());
  EXPECT_TRUE(compile_options.executable_build_options.debug_options()
                  .xla_dump_hlo_as_riegeli());
  EXPECT_TRUE(compile_options.executable_build_options.debug_options()
                  .xla_dump_hlo_as_html());
  EXPECT_EQ(compile_options.executable_build_options.debug_options()
                .xla_dump_hlo_pass_re(),
            ".*");
  EXPECT_EQ(compile_options.executable_build_options.debug_options()
                .xla_dump_hlo_module_re(),
            ".*");
  EXPECT_EQ(compile_options.executable_build_options.debug_options()
                .xla_dump_emitter_re(),
            ".*");
  EXPECT_EQ(
      compile_options.executable_build_options.debug_options().xla_dump_to(),
      "test_dump_to");
}

// Check that xla_dump_to in execution_options is cleared by default (if not
// set in flags).
TEST(FunctionalHloRunnerTest, TestDebugOptionsDumpToIsClearedByDefault) {
  ExecutionOptions execution_options;
  execution_options.mutable_debug_options()->set_xla_dump_to("cns_path");

  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.execution_options = execution_options;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  TF_ASSERT_OK_AND_ASSIGN(
      CompileOptions compile_options,
      FunctionalHloRunner::CreateCompileOptions(*client, raw_compile_options,
                                                /*task_id=*/0, /*num_nodes=*/1,
                                                /*kv_store=*/nullptr));
  EXPECT_EQ(
      compile_options.executable_build_options.debug_options().xla_dump_to(),
      "");
}

// Check that xla_dump_to in execution_options is cleared if debug_options has
// xla_dump_to set to empty string (explicitly disabling it).
TEST(FunctionalHloRunnerTest, TestDebugOptionsDumpToIsClearedIfEmptyInFlags) {
  ExecutionOptions execution_options;
  execution_options.mutable_debug_options()->set_xla_dump_to("cns_path");

  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.execution_options = execution_options;
  raw_compile_options.debug_options.set_xla_dump_to("");

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  TF_ASSERT_OK_AND_ASSIGN(
      CompileOptions compile_options,
      FunctionalHloRunner::CreateCompileOptions(*client, raw_compile_options,
                                                /*task_id=*/0, /*num_nodes=*/1,
                                                /*kv_store=*/nullptr));
  EXPECT_EQ(
      compile_options.executable_build_options.debug_options().xla_dump_to(),
      "");
}

TEST(FunctionalHloRunnerTest, RespectUseSpmdPartitioning) {
  // Respect disabled SPMD partitioning if #partitions is > 1.
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.spmd_mode =
      FunctionalHloRunner::SpmdMode::kNotUseSpmdPartitioning;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 16;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());
  TF_ASSERT_OK_AND_ASSIGN(
      CompileOptions compile_options,
      FunctionalHloRunner::CreateCompileOptions(*client, raw_compile_options,
                                                /*task_id=*/0, /*num_nodes=*/1,
                                                /*kv_store=*/nullptr));
  EXPECT_FALSE(
      compile_options.executable_build_options.use_spmd_partitioning());
}

TEST(FunctionalHloRunnerTest, CreateCompileOptionsFromTopologyMatchesClient) {
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 1;
  raw_compile_options.hlo_passes_mode =
      FunctionalHloRunner::HloPassesMode::kRunXLABackendOnly;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                       GetPjRtClient());
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());

  ASSERT_OK_AND_ASSIGN(
      CompileOptions from_client,
      FunctionalHloRunner::CreateCompileOptions(*client, raw_compile_options));
  ASSERT_OK_AND_ASSIGN(CompileOptions from_topology,
                       FunctionalHloRunner::CreateCompileOptions(
                           *topology, raw_compile_options));

  const ExecutableBuildOptions& client_build_options =
      from_client.executable_build_options;
  const ExecutableBuildOptions& topology_build_options =
      from_topology.executable_build_options;
  EXPECT_EQ(topology_build_options.num_replicas(),
            client_build_options.num_replicas());
  EXPECT_EQ(topology_build_options.num_partitions(),
            client_build_options.num_partitions());
  EXPECT_TRUE(topology_build_options.run_backend_only());
  ASSERT_TRUE(client_build_options.has_device_assignment());
  ASSERT_TRUE(topology_build_options.has_device_assignment());
  EXPECT_EQ(topology_build_options.device_assignment().ToString(),
            client_build_options.device_assignment().ToString());
}

TEST_F(FunctionalHloRunnerTest, DumpsUnoptimizedHLOInUnoptimizedSnapshot) {
  // Unoptimized snapshots are only supported in the GPU PjRt plugins.
  if (test::DeviceTypeIs(test::kCpu)) {
    GTEST_SKIP() << "GPU-only test";
  }

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  DebugOptions debug_options = xla::DefaultDebugOptionsIgnoringFlags();
  debug_options.set_xla_dump_to(std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"));
  debug_options.set_xla_dump_hlo_as_proto(true);
  debug_options.set_xla_dump_hlo_unoptimized_snapshots(true);
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RunningOptions running_options;
  CompileOptions compile_options;
  *compile_options.executable_build_options.mutable_debug_options() =
      debug_options;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRun(
      *client, preproc_options, compile_options, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText));

  tsl::Env* env = tsl::Env::Default();

  std::vector<std::string> output_files;
  TF_ASSERT_OK(env->GetChildren(std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"),
                                &output_files));

  std::vector<std::string> matching_files;
  for (const auto& filename : output_files) {
    if (absl::EndsWith(filename, ".hlo_unoptimized_snapshot.pb")) {
      matching_files.push_back(tsl::io::JoinPath(
          std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"), filename));
    }
  }

  // There should be exactly one hlo_unoptimized_snapshot.pb file.
  ASSERT_THAT(matching_files, SizeIs(1));

  std::string output;
  TF_ASSERT_OK(ReadFileToString(env, matching_files[0], &output));

  tsl::protobuf::io::ArrayInputStream input_stream(output.data(),
                                                   output.size());

  TF_ASSERT_OK_AND_ASSIGN(HloUnoptimizedSnapshot snapshot,
                          DeserializeHloUnoptimizedSnapshot(&input_stream));

  // The HLO module should be unoptimized, therefore it should not have a
  // schedule.
  EXPECT_FALSE(snapshot.hlo_module().has_schedule());
}

class MockProfiler : public ProfilerInterface {
 public:
  MOCK_METHOD(void, CreateSession, (), (override));
  MOCK_METHOD(void, UploadSession, (), (override));
};

TEST_F(FunctionalHloRunnerTest, ProfileMultipleRepeatsSingleSession) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  CompileOptions compile_options;
  *compile_options.executable_build_options.mutable_debug_options() =
      GetDebugOptionsFromFlags();

  FunctionalHloRunner::RunningOptions running_options;
  MockProfiler mock_profiler;
  running_options.profiler = &mock_profiler;
  running_options.num_repeats = 5;
  running_options.num_repeats_with_profiler = 3;
  running_options.recreate_profiler_session_between_repeats = false;

  EXPECT_CALL(mock_profiler, CreateSession()).Times(1);
  EXPECT_CALL(mock_profiler, UploadSession()).Times(1);

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRun(
      *client, preproc_options, compile_options, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText));
}

TEST_F(FunctionalHloRunnerTest, ProfileMultipleRepeatsSessionPerRepeat) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());
  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  CompileOptions compile_options;
  *compile_options.executable_build_options.mutable_debug_options() =
      GetDebugOptionsFromFlags();

  FunctionalHloRunner::RunningOptions running_options;
  MockProfiler mock_profiler;
  running_options.profiler = &mock_profiler;
  running_options.num_repeats = 5;
  running_options.num_repeats_with_profiler = 3;
  running_options.recreate_profiler_session_between_repeats = true;

  EXPECT_CALL(mock_profiler, CreateSession()).Times(3);
  EXPECT_CALL(mock_profiler, UploadSession()).Times(3);

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRun(
      *client, preproc_options, compile_options, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText));
}

TEST_F(FunctionalHloRunnerTest, SingleDeviceHloWithRandomData) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                          GetPjRtClient());

  xla::DebugOptions debug_options;
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  FunctionalHloRunner::RawCompileOptions raw_compile_options;
  raw_compile_options.num_replicas = 1;
  raw_compile_options.num_partitions = 1;
  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomNormalInputs;

  TF_EXPECT_OK(FunctionalHloRunner::LoadAndRunAndDump(
      *client, preproc_options, raw_compile_options, running_options,
      {GetHloPath("single_device.hlo")}, InputFormat::kText));
}

class FakeReadyFuturePjRtBuffer : public PjRtBuffer {
 public:
  explicit FakeReadyFuturePjRtBuffer(Future<> ready_future)
      : ready_future_(std::move(ready_future)) {}

  const Shape& on_device_shape() const override { return shape_; }
  PjRtMemorySpace* memory_space() const override { return nullptr; }
  PjRtDevice* device() const override { return nullptr; }
  PjRtClient* client() const override { return nullptr; }
  absl::StatusOr<std::unique_ptr<ExternalReference>> AcquireExternalReference()
      override {
    return absl::UnimplementedError("Not implemented");
  }
  Future<> ToLiteral(MutableLiteralBase* literal) override {
    return Future<>(absl::UnimplementedError("Not implemented"));
  }
  Future<> LazyToLiteral(
      absl::AnyInvocable<Future<MutableLiteralBase*>() &&> generator) override {
    return Future<>(absl::UnimplementedError("Not implemented"));
  }
  absl::StatusOr<size_t> GetOnDeviceSizeInBytes() const override { return 0; }
  Future<> CopyRawToHost(void* dst, int64_t offset,
                         int64_t transfer_size) override {
    return Future<>(absl::UnimplementedError("Not implemented"));
  }
  void Delete() override {}
  absl::StatusOr<std::unique_ptr<ExternalReference>>
  ReleaseDeviceMemoryOwnership(bool wait_for_operations_to_complete) override {
    return absl::UnimplementedError("Not implemented");
  }
  bool IsDeleted() const override { return false; }
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CopyToMemorySpace(
      PjRtMemorySpace* dst_memory_space) override {
    return absl::UnimplementedError("Not implemented");
  }
  void CopyToRemoteDevice(Future<std::string> serialized_descriptor,
                          RemoteSendCallback on_done) override {}
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> Bitcast(
      xla::PrimitiveType element_type, absl::Span<const int64_t> dims,
      const Layout* device_layout) override {
    return absl::UnimplementedError("Not implemented");
  }
  Future<> GetReadyFuture() override { return ready_future_; }
  bool IsOnCpu() const override { return true; }

 private:
  Shape shape_;
  Future<> ready_future_;
};

class HostLiteralMockPjRtClient : public MockPjRtClient {
 public:
  HostLiteralMockPjRtClient() {
    ON_CALL(*this, platform_id).WillByDefault(::testing::Return(CpuId()));
  }

  MOCK_METHOD(absl::StatusOr<std::unique_ptr<PjRtBuffer>>,
              BufferFromHostLiteral,
              (const LiteralSlice& literal, PjRtMemorySpace* memory_space,
               const Layout* device_layout),
              (override));
  MOCK_METHOD(absl::StatusOr<std::unique_ptr<PjRtBuffer>>,
              CreateUninitializedBuffer,
              (const Shape& shape, PjRtMemorySpace* memory_space), (override));
};

// Compiles and loads a StableHLO MLIR module string on `client` for the given
// `num_replicas`.
absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> CompileStablehloModule(
    PjRtClient& client, absl::string_view mlir_module, int num_replicas = 1) {
  auto context = std::make_unique<mlir::MLIRContext>();
  ABSL_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> stablehlo_module,
                   xla::ParseMlirModuleString(mlir_module, *context));
  xla::CompileOptions compile_options;
  *compile_options.executable_build_options.mutable_debug_options() =
      GetDebugOptionsFromFlags();
  compile_options.executable_build_options.set_num_replicas(num_replicas);
  compile_options.executable_build_options.set_num_partitions(1);
  return client.CompileAndLoad(
      MaybeOwningMlirModule(std::move(context), std::move(stablehlo_module)),
      compile_options);
}

TEST_F(FunctionalHloRunnerTest,
       CopyArgumentsToDeviceWaitsForPendingTransfersOnError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       GetPjRtClient());
  constexpr absl::string_view kTwoArgStablehlo = R"mlir(
    module {
      func.func @main(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>)
          -> tensor<4xi32> {
        %0 = stablehlo.add %arg0, %arg1 : tensor<4xi32>
        func.return %0 : tensor<4xi32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileStablehloModule(*real_client, kTwoArgStablehlo));

  HostLiteralMockPjRtClient mock_client;
  absl::Notification second_arg_reached;
  std::atomic<bool> first_arg_transfer_finished{false};
  std::unique_ptr<tsl::Thread> transfer_thread;

  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .WillOnce([&](const LiteralSlice& literal, PjRtMemorySpace* memory_space,
                    const Layout* device_layout)
                    -> absl::StatusOr<std::unique_ptr<PjRtBuffer>> {
        absl::Span<const int32_t> host_data = literal.data<int32_t>();
        auto [promise, future] = MakePromise<>();
        transfer_thread.reset(tsl::Env::Default()->StartThread(
            tsl::ThreadOptions(), "async_h2d_transfer",
            [&second_arg_reached, &first_arg_transfer_finished, host_data,
             promise = std::move(promise)]() mutable {
              second_arg_reached.WaitForNotification();
              // Read from `host_data` to verify the caller kept the host
              // Literal alive until this transfer's ready future completed.
              int32_t sum = 0;
              for (int32_t v : host_data) {
                sum += v;
              }
              CHECK_GE(sum, 0);
              first_arg_transfer_finished.store(true);
              promise.Set(absl::OkStatus());
            }));
        return std::make_unique<FakeReadyFuturePjRtBuffer>(std::move(future));
      })
      .WillOnce([&](const LiteralSlice& literal, PjRtMemorySpace* memory_space,
                    const Layout* device_layout)
                    -> absl::StatusOr<std::unique_ptr<PjRtBuffer>> {
        second_arg_reached.Notify();
        return absl::ResourceExhaustedError("Staging buffer allocation failed");
      });

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseZerosAsInput;
  EXPECT_THAT(FunctionalHloRunner::Run(mock_client, executable.get(),
                                       /*arguments=*/{}, running_options),
              absl_testing::StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(first_arg_transfer_finished.load());
}

class CloneTrackingPjRtBuffer : public FakeReadyFuturePjRtBuffer {
 public:
  CloneTrackingPjRtBuffer(PjRtMemorySpace* memory_space,
                          std::atomic<int>* same_space_clones,
                          std::atomic<int>* cross_space_clones, bool allow_copy)
      : FakeReadyFuturePjRtBuffer(Future<>(absl::OkStatus())),
        memory_space_(memory_space),
        same_space_clones_(same_space_clones),
        cross_space_clones_(cross_space_clones),
        allow_copy_(allow_copy) {}

  PjRtMemorySpace* memory_space() const override { return memory_space_; }

  absl::StatusOr<std::unique_ptr<PjRtBuffer>> CopyToMemorySpace(
      PjRtMemorySpace* dst_memory_space) override {
    if (!allow_copy_) {
      return absl::UnimplementedError("CopyToMemorySpace disabled");
    }
    if (dst_memory_space == memory_space_) {
      same_space_clones_->fetch_add(1);
    } else {
      cross_space_clones_->fetch_add(1);
    }
    return std::make_unique<CloneTrackingPjRtBuffer>(
        dst_memory_space, same_space_clones_, cross_space_clones_, allow_copy_);
  }

 private:
  PjRtMemorySpace* memory_space_;
  std::atomic<int>* same_space_clones_;
  std::atomic<int>* cross_space_clones_;
  bool allow_copy_;
};

class MismatchedGlobalIdPjRtDevice : public PjRtDevice {
 public:
  MismatchedGlobalIdPjRtDevice(PjRtDevice* inner, GlobalDeviceId global_id)
      : inner_(inner), global_id_(global_id) {}

  PjRtClient* client() const override { return inner_->client(); }
  bool IsAddressable() const override { return inner_->IsAddressable(); }
  const PjRtDeviceDescription& description() const override {
    return inner_->description();
  }
  GlobalDeviceId global_device_id() const override { return global_id_; }
  LocalDeviceId local_device_id() const override {
    return inner_->local_device_id();
  }
  LocalChipId local_hardware_id() const override {
    return inner_->local_hardware_id();
  }
  std::unique_ptr<ScopedAsyncTrackingEvent> CreateAsyncTrackingEvent(
      absl::string_view description) const override {
    return inner_->CreateAsyncTrackingEvent(description);
  }
  absl::Status TransferToInfeed(const LiteralSlice& literal) override {
    return inner_->TransferToInfeed(literal);
  }
  absl::Status TransferFromOutfeed(MutableBorrowingLiteral literal) override {
    return inner_->TransferFromOutfeed(std::move(literal));
  }
  absl::Span<PjRtMemorySpace* const> memory_spaces() const override {
    return inner_->memory_spaces();
  }
  absl::StatusOr<PjRtMemorySpace*> default_memory_space() const override {
    return inner_->default_memory_space();
  }
  absl::StatusOr<PjRtMemorySpace*> memory_space_by_kind(
      absl::string_view memory_space_kind) const override {
    return inner_->memory_space_by_kind(memory_space_kind);
  }

 private:
  PjRtDevice* inner_;
  GlobalDeviceId global_id_;
};

class NoOpExecutingLoadedExecutable : public PjRtLoadedExecutable {
 public:
  explicit NoOpExecutingLoadedExecutable(
      PjRtLoadedExecutable* inner,
      std::vector<PjRtDevice*> custom_addressable_devices = {})
      : inner_(inner),
        custom_addressable_devices_(std::move(custom_addressable_devices)) {}

  PjRtClient* client() const override { return inner_->client(); }
  const DeviceAssignment& device_assignment() const override {
    return inner_->device_assignment();
  }
  PjRtExecutable* GetExecutable() const override {
    return inner_->GetExecutable();
  }
  absl::Span<PjRtDevice* const> addressable_devices() const override {
    if (!custom_addressable_devices_.empty()) {
      return custom_addressable_devices_;
    }
    return inner_->addressable_devices();
  }
  absl::StatusOr<std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>> Execute(
      absl::Span<const std::vector<PjRtBuffer*>> argument_handles,
      const ExecuteOptions& /*options*/,
      std::optional<std::vector<Future<>>>& returned_futures) const override {
    if (returned_futures.has_value()) {
      returned_futures->assign(argument_handles.size(),
                               Future<>(absl::OkStatus()));
    }
    return std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>(
        argument_handles.size());
  }
  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> ExecuteSharded(
      absl::Span<PjRtBuffer* const> /*argument_handles*/,
      PjRtDevice* /*device*/, const ExecuteOptions& /*options*/,
      std::optional<Future<>>& /*returned_future*/,
      bool /*fill_future*/) const override {
    return absl::UnimplementedError("Not implemented");
  }
  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> ExecutePortable(
      absl::Span<PjRtBuffer* const> /*argument_handles*/,
      PjRtDevice* /*device*/, const ExecuteOptions& /*options*/,
      std::optional<Future<>>& /*returned_future*/,
      bool /*fill_future*/) const override {
    return absl::UnimplementedError("Not implemented");
  }
  void Delete() override {}
  bool IsDeleted() const override { return false; }

 private:
  PjRtLoadedExecutable* inner_;
  std::vector<PjRtDevice*> custom_addressable_devices_;
};

struct ScopedFakeArgumentCacheReset {
  ScopedFakeArgumentCacheReset() { ClearFakeArgumentCacheForTest(); }
  ~ScopedFakeArgumentCacheReset() { ClearFakeArgumentCacheForTest(); }
};

constexpr absl::string_view kFourLargeArgsStablehlo = R"mlir(
  module {
    func.func @main(%arg0: tensor<128x256xf32>, %arg1: tensor<128x256xf32>,
                    %arg2: tensor<128x256xf32>, %arg3: tensor<128x256xf32>)
        -> tensor<128x256xf32> {
      %0 = stablehlo.add %arg0, %arg1 : tensor<128x256xf32>
      %1 = stablehlo.add %arg2, %arg3 : tensor<128x256xf32>
      %2 = stablehlo.add %0, %1 : tensor<128x256xf32>
      func.return %2 : tensor<128x256xf32>
    }
  }
)mlir";

constexpr absl::string_view kDiffCheckStablehlo = R"mlir(
  module {
    func.func @main(%arg0: tensor<128x256xf32>, %arg1: tensor<128x256xf32>,
                    %arg2: tensor<128x256xf32>, %arg3: tensor<128x256xf32>)
        -> (tensor<128x256xf32>, tensor<128x256xf32>, tensor<128x256xf32>) {
      %d02 = stablehlo.subtract %arg0, %arg2 : tensor<128x256xf32>
      %d13 = stablehlo.subtract %arg1, %arg3 : tensor<128x256xf32>
      %d01 = stablehlo.subtract %arg0, %arg1 : tensor<128x256xf32>
      func.return %d02, %d13, %d01
          : tensor<128x256xf32>, tensor<128x256xf32>, tensor<128x256xf32>
    }
  }
)mlir";

// Verifies that when `CopyToMemorySpace` is supported across multiple devices,
// `CopyArgumentsToDevice` distributes the 2 distinct host-to-device
// `BufferFromHostLiteral` transfers round-robin across devices (1 on device 0,
// 1 on device 1) and uses cross-memory-space `CopyToMemorySpace` for all
// remaining replicas and repeated layer parameters (`same_space_clones == 0`).
TEST_F(FunctionalHloRunnerTest,
       ClonesDuplicateAndCrossDeviceLargeArgumentsViaCopyToMemorySpace) {
  ScopedFakeArgumentCacheReset cache_reset;
  constexpr int kNumReplicas = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/kNumReplicas));
  ASSERT_EQ(real_client->device_count(), kNumReplicas);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kFourLargeArgsStablehlo,
                             kNumReplicas));
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * dev0_mem,
      real_exec->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * dev1_mem,
      real_exec->addressable_devices()[1]->default_memory_space());

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;

  HostLiteralMockPjRtClient mock_client;
  std::atomic<int> dev0_h2d{0};
  std::atomic<int> dev1_h2d{0};
  std::atomic<int> same_space_clones{0};
  std::atomic<int> cross_space_clones{0};
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(2)
      .WillRepeatedly([&](const LiteralSlice& /*literal*/,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        if (memory_space == dev0_mem) {
          dev0_h2d.fetch_add(1);
        } else if (memory_space == dev1_mem) {
          dev1_h2d.fetch_add(1);
        }
        return std::make_unique<CloneTrackingPjRtBuffer>(
            memory_space, &same_space_clones, &cross_space_clones,
            /*allow_copy=*/true);
      });
  ASSERT_OK_AND_ASSIGN(
      FunctionalHloRunner::PerDeviceLiteralVecType results,
      FunctionalHloRunner::Run(mock_client, &wrapped_exec, /*arguments=*/{},
                               running_options));
  EXPECT_TRUE(results.empty());
  EXPECT_EQ(dev0_h2d.load(), 1);
  EXPECT_EQ(dev1_h2d.load(), 1);
  EXPECT_EQ(same_space_clones.load(), 0);
  EXPECT_EQ(cross_space_clones.load(), 6);
}

// Verifies that cross-device cloning in `CopyArgumentsToDevice` succeeds when
// `addressable_devices[i]->global_device_id()` differs from the local index.
TEST_F(FunctionalHloRunnerTest,
       ClonesCrossDeviceArgumentsWhenDeviceIdDiffersFromGlobalDeviceId) {
  ScopedFakeArgumentCacheReset cache_reset;
  constexpr int kNumReplicas = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/kNumReplicas));
  ASSERT_EQ(real_client->device_count(), kNumReplicas);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kFourLargeArgsStablehlo,
                             kNumReplicas));

  // Wrap addressable devices so `device->global_device_id()` is (4, 5) rather
  // than local index (0, 1).
  ASSERT_EQ(real_exec->addressable_devices().size(), 2);
  MismatchedGlobalIdPjRtDevice dev0(real_exec->addressable_devices()[0],
                                    GlobalDeviceId(4));
  MismatchedGlobalIdPjRtDevice dev1(real_exec->addressable_devices()[1],
                                    GlobalDeviceId(5));
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get(), {&dev0, &dev1});

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;

  HostLiteralMockPjRtClient mock_client;
  std::atomic<int> same_space_clones{0};
  std::atomic<int> cross_space_clones{0};
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(2)
      .WillRepeatedly([&](const LiteralSlice& /*literal*/,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        return std::make_unique<CloneTrackingPjRtBuffer>(
            memory_space, &same_space_clones, &cross_space_clones,
            /*allow_copy=*/true);
      });
  ASSERT_OK_AND_ASSIGN(
      FunctionalHloRunner::PerDeviceLiteralVecType results,
      FunctionalHloRunner::Run(mock_client, &wrapped_exec, /*arguments=*/{},
                               running_options));
  EXPECT_TRUE(results.empty());
  EXPECT_EQ(same_space_clones.load(), 0);
  EXPECT_EQ(cross_space_clones.load(), 6);
}

// Verifies that when `CopyToMemorySpace` returns `Unimplemented`,
// `CopyArgumentsToDevice` falls back to `BufferFromHostLiteral` and shares
// device 0's host literal pointers across devices when `engine == nullptr`.
TEST_F(
    FunctionalHloRunnerTest,
    FallsBackToHostLiteralAndSharesPointersWhenCopyToMemorySpaceUnsupported) {
  ScopedFakeArgumentCacheReset cache_reset;
  constexpr int kNumReplicas = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/kNumReplicas));
  ASSERT_EQ(real_client->device_count(), kNumReplicas);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kFourLargeArgsStablehlo,
                             kNumReplicas));
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * dev0_mem,
      real_exec->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * dev1_mem,
      real_exec->addressable_devices()[1]->default_memory_space());

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;

  HostLiteralMockPjRtClient mock_client;
  std::atomic<int> same_space_clones{0};
  std::atomic<int> cross_space_clones{0};
  std::vector<const void*> dev0_ptrs;
  std::vector<const void*> dev1_ptrs;
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(4 * kNumReplicas)
      .WillRepeatedly([&](const LiteralSlice& literal,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        if (memory_space == dev0_mem) {
          dev0_ptrs.push_back(literal.untyped_data());
        } else if (memory_space == dev1_mem) {
          dev1_ptrs.push_back(literal.untyped_data());
        }
        return std::make_unique<CloneTrackingPjRtBuffer>(
            memory_space, &same_space_clones, &cross_space_clones,
            /*allow_copy=*/false);
      });
  ASSERT_OK_AND_ASSIGN(
      FunctionalHloRunner::PerDeviceLiteralVecType results,
      FunctionalHloRunner::Run(mock_client, &wrapped_exec, /*arguments=*/{},
                               running_options));
  EXPECT_TRUE(results.empty());
  ASSERT_EQ(dev0_ptrs.size(), 4);
  ASSERT_EQ(dev1_ptrs.size(), 4);
  for (int arg_i = 0; arg_i < 4; ++arg_i) {
    EXPECT_EQ(dev0_ptrs[arg_i], dev1_ptrs[arg_i]) << "arg_i=" << arg_i;
  }
}

// Verifies that single-device execution skips same-memory-space
// `CopyToMemorySpace` on TPU (avoiding D2H + H2D host bounce buffers) while
// preserving same-memory-space cloning on non-TPU backends.
TEST_F(FunctionalHloRunnerTest,
       SkipsSameMemorySpaceCloneOnTpuWhileKeepingSingleDeviceCloneOnNonTpu) {
  ScopedFakeArgumentCacheReset cache_reset;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/1));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kFourLargeArgsStablehlo,
                             /*num_replicas=*/1));
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get());

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;

  // Non-TPU single-device client: clones arg2 and arg3 within the same space.
  {
    HostLiteralMockPjRtClient cpu_mock;
    std::atomic<int> same_space_clones{0};
    std::atomic<int> cross_space_clones{0};
    EXPECT_CALL(cpu_mock, BufferFromHostLiteral)
        .Times(2)
        .WillRepeatedly([&](const LiteralSlice& /*literal*/,
                            PjRtMemorySpace* memory_space,
                            const Layout* /*device_layout*/) {
          return std::make_unique<CloneTrackingPjRtBuffer>(
              memory_space, &same_space_clones, &cross_space_clones,
              /*allow_copy=*/true);
        });
    ASSERT_THAT(FunctionalHloRunner::Run(cpu_mock, &wrapped_exec,
                                         /*arguments=*/{}, running_options),
                absl_testing::IsOk());
    EXPECT_EQ(same_space_clones.load(), 2);
    EXPECT_EQ(cross_space_clones.load(), 0);
  }

  // TPU single-device client: avoids same-memory-space CopyToMemorySpace and
  // issues direct H2D transfers from the cached host literals.
  {
    HostLiteralMockPjRtClient tpu_mock;
    ON_CALL(tpu_mock, platform_id).WillByDefault(::testing::Return(TpuId()));
    std::atomic<int> same_space_clones{0};
    std::atomic<int> cross_space_clones{0};
    EXPECT_CALL(tpu_mock, BufferFromHostLiteral)
        .Times(4)
        .WillRepeatedly([&](const LiteralSlice& /*literal*/,
                            PjRtMemorySpace* memory_space,
                            const Layout* /*device_layout*/) {
          return std::make_unique<CloneTrackingPjRtBuffer>(
              memory_space, &same_space_clones, &cross_space_clones,
              /*allow_copy=*/true);
        });
    ASSERT_THAT(FunctionalHloRunner::Run(tpu_mock, &wrapped_exec,
                                         /*arguments=*/{}, running_options),
                absl_testing::IsOk());
    EXPECT_EQ(same_space_clones.load(), 0);
    EXPECT_EQ(cross_space_clones.load(), 0);
  }
}

class EventLoggingProfiler : public ProfilerInterface {
 public:
  explicit EventLoggingProfiler(std::vector<std::string>* events,
                                const absl::Duration* total_run_time = nullptr)
      : events_(events), total_run_time_(total_run_time) {}

  void CreateSession() override {
    events_->push_back("CreateSession");
    active_session_ = true;
    session_start_ = absl::Now();
  }

  void UploadSession() override {
    if (active_session_) {
      total_profiled_window_ += absl::Now() - session_start_;
      active_session_ = false;
    }
    if (total_run_time_ != nullptr) {
      run_time_at_last_upload_ = *total_run_time_;
    }
    events_->push_back("UploadSession");
  }

  bool active_session() const { return active_session_; }
  absl::Duration total_profiled_window() const {
    return total_profiled_window_;
  }
  absl::Duration run_time_at_last_upload() const {
    return run_time_at_last_upload_;
  }

 private:
  std::vector<std::string>* events_;
  const absl::Duration* total_run_time_;
  bool active_session_ = false;
  absl::Time session_start_ = absl::InfinitePast();
  absl::Duration total_profiled_window_ = absl::ZeroDuration();
  absl::Duration run_time_at_last_upload_ = absl::ZeroDuration();
};

class EventLoggingLoadedExecutable : public NoOpExecutingLoadedExecutable {
 public:
  EventLoggingLoadedExecutable(PjRtLoadedExecutable* inner,
                               std::vector<std::string>* events)
      : NoOpExecutingLoadedExecutable(inner), events_(events) {}

  absl::StatusOr<std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>> Execute(
      absl::Span<const std::vector<PjRtBuffer*>> argument_handles,
      const ExecuteOptions& options,
      std::optional<std::vector<Future<>>>& returned_futures) const override {
    events_->push_back("Execute");
    return NoOpExecutingLoadedExecutable::Execute(argument_handles, options,
                                                  returned_futures);
  }

 private:
  std::vector<std::string>* events_;
};

// Verifies that `RunningOptions::profiler` starts strictly after argument
// generation/H2D transfers and `after_arguments_ready_callback` complete and
// uploads immediately after `Execute` finishes, and that
// `RunningOptions::total_run_time` excludes input loading and synchronization.
TEST_F(FunctionalHloRunnerTest,
       ProfilerSessionAndTotalRunTimeExcludeArgumentLoading) {
  ScopedFakeArgumentCacheReset cache_reset;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/1));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kFourLargeArgsStablehlo,
                             /*num_replicas=*/1));

  std::vector<std::string> events;
  std::vector<bool> active_during_argument_setup;
  std::vector<absl::Duration> run_time_during_argument_setup;
  absl::Duration total_run_time = absl::InfiniteDuration();
  EventLoggingLoadedExecutable wrapped_exec(real_exec.get(), &events);
  EventLoggingProfiler profiler(&events, &total_run_time);

  HostLiteralMockPjRtClient mock_client;
  std::atomic<int> same_space_clones{0};
  std::atomic<int> cross_space_clones{0};
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(2)
      .WillRepeatedly([&](const LiteralSlice& /*literal*/,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        active_during_argument_setup.push_back(profiler.active_session());
        run_time_during_argument_setup.push_back(total_run_time);
        events.push_back("BufferFromHostLiteral");
        return std::make_unique<CloneTrackingPjRtBuffer>(
            memory_space, &same_space_clones, &cross_space_clones,
            /*allow_copy=*/true);
      });

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
  running_options.num_repeats = 2;
  running_options.num_repeats_with_profiler = 2;
  running_options.profiler = &profiler;
  running_options.total_run_time = &total_run_time;
  running_options.after_arguments_ready_callback =
      [&](size_t step) -> absl::Status {
    active_during_argument_setup.push_back(profiler.active_session());
    run_time_during_argument_setup.push_back(total_run_time);
    events.push_back(absl::StrCat("AfterArgumentsReady:", step));
    return absl::OkStatus();
  };

  ASSERT_THAT(FunctionalHloRunner::Run(mock_client, &wrapped_exec,
                                       /*arguments=*/{}, running_options),
              absl_testing::IsOk());

  EXPECT_THAT(active_during_argument_setup, Each(false));
  EXPECT_THAT(run_time_during_argument_setup, Each(absl::ZeroDuration()));
  EXPECT_THAT(events,
              ElementsAre("BufferFromHostLiteral", "BufferFromHostLiteral",
                          "AfterArgumentsReady:0", "CreateSession", "Execute",
                          "Execute", "UploadSession"));
  EXPECT_GE(total_run_time, absl::ZeroDuration());
  EXPECT_LE(total_run_time, profiler.total_profiled_window());
}

// Verifies that when `recreate_buffers_between_repeats` is enabled with
// multi-repeat profiling, the active profiler session is uploaded/closed before
// every repeat's buffer recreation so argument generation and transfers never
// occur inside an active profiler session or `total_run_time`.
TEST_F(FunctionalHloRunnerTest,
       RecreateBuffersBetweenRepeatsClosesProfilerBeforeEachArgumentLoad) {
  ScopedFakeArgumentCacheReset cache_reset;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/1));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kFourLargeArgsStablehlo,
                             /*num_replicas=*/1));

  std::vector<std::string> events;
  std::vector<bool> active_during_argument_setup;
  std::vector<bool> run_time_unchanged_since_upload;
  absl::Duration total_run_time = absl::InfiniteDuration();
  EventLoggingLoadedExecutable wrapped_exec(real_exec.get(), &events);
  EventLoggingProfiler profiler(&events, &total_run_time);

  HostLiteralMockPjRtClient mock_client;
  std::atomic<int> same_space_clones{0};
  std::atomic<int> cross_space_clones{0};
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(6)
      .WillRepeatedly([&](const LiteralSlice& /*literal*/,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        active_during_argument_setup.push_back(profiler.active_session());
        run_time_unchanged_since_upload.push_back(
            total_run_time == profiler.run_time_at_last_upload());
        events.push_back("BufferFromHostLiteral");
        return std::make_unique<CloneTrackingPjRtBuffer>(
            memory_space, &same_space_clones, &cross_space_clones,
            /*allow_copy=*/true);
      });

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
  running_options.num_repeats = 3;
  running_options.num_repeats_with_profiler = 3;
  running_options.recreate_buffers_between_repeats = true;
  running_options.recreate_profiler_session_between_repeats = false;
  running_options.profiler = &profiler;
  running_options.total_run_time = &total_run_time;
  running_options.after_arguments_ready_callback =
      [&](size_t step) -> absl::Status {
    active_during_argument_setup.push_back(profiler.active_session());
    run_time_unchanged_since_upload.push_back(
        total_run_time == profiler.run_time_at_last_upload());
    events.push_back(absl::StrCat("AfterArgumentsReady:", step));
    return absl::OkStatus();
  };

  ASSERT_THAT(FunctionalHloRunner::Run(mock_client, &wrapped_exec,
                                       /*arguments=*/{}, running_options),
              absl_testing::IsOk());

  EXPECT_THAT(active_during_argument_setup, Each(false));
  EXPECT_THAT(run_time_unchanged_since_upload, Each(true));
  EXPECT_THAT(events,
              ElementsAre("BufferFromHostLiteral", "BufferFromHostLiteral",
                          "AfterArgumentsReady:0", "CreateSession", "Execute",
                          "UploadSession", "BufferFromHostLiteral",
                          "BufferFromHostLiteral", "AfterArgumentsReady:1",
                          "CreateSession", "Execute", "UploadSession",
                          "BufferFromHostLiteral", "BufferFromHostLiteral",
                          "AfterArgumentsReady:2", "CreateSession", "Execute",
                          "UploadSession"));
  EXPECT_GE(total_run_time, absl::ZeroDuration());
  EXPECT_LE(total_run_time, profiler.total_profiled_window());
}

// Verifies that an error returned by `after_arguments_ready_callback` aborts
// before profiler session creation or device execution.
TEST_F(FunctionalHloRunnerTest,
       AfterArgumentsReadyCallbackErrorAbortsBeforeProfilingAndExecute) {
  ScopedFakeArgumentCacheReset cache_reset;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/1));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kFourLargeArgsStablehlo,
                             /*num_replicas=*/1));

  std::vector<std::string> events;
  EventLoggingLoadedExecutable wrapped_exec(real_exec.get(), &events);
  EventLoggingProfiler profiler(&events);

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseZerosAsInput;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
  running_options.profiler = &profiler;
  running_options.after_arguments_ready_callback =
      [&](size_t step) -> absl::Status {
    events.push_back(absl::StrCat("AfterArgumentsReady:", step));
    return absl::AbortedError("peer host failed argument initialization");
  };

  EXPECT_THAT(FunctionalHloRunner::Run(*real_client, &wrapped_exec,
                                       /*arguments=*/{}, running_options),
              absl_testing::StatusIs(
                  absl::StatusCode::kAborted,
                  HasSubstr("peer host failed argument initialization")));
  EXPECT_THAT(events, ElementsAre("AfterArgumentsReady:0"));
}

// Verifies that `sync_before_repeat_launch_callback` is invoked before every
// repeat even when `recreate_buffers_between_repeats` is false (unlike
// `after_arguments_ready_callback`), runs after
// `after_arguments_ready_callback` when both are set, and runs before profiling
// and device execution.
TEST_F(FunctionalHloRunnerTest,
       SyncBeforeRepeatLaunchCallbackRunsBeforeEveryRepeat) {
  ScopedFakeArgumentCacheReset cache_reset;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/1));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kFourLargeArgsStablehlo,
                             /*num_replicas=*/1));

  std::vector<std::string> events;
  EventLoggingLoadedExecutable wrapped_exec(real_exec.get(), &events);
  EventLoggingProfiler profiler(&events);

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseZerosAsInput;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
  running_options.num_repeats = 3;
  running_options.num_repeats_with_profiler = 1;
  running_options.recreate_buffers_between_repeats = false;
  running_options.profiler = &profiler;
  running_options.after_arguments_ready_callback =
      [&](size_t step) -> absl::Status {
    events.push_back(absl::StrCat("AfterArgumentsReady:", step));
    return absl::OkStatus();
  };
  int sync_call_count = 0;
  running_options.sync_before_repeat_launch_callback = [&]() -> absl::Status {
    events.push_back(
        absl::StrCat("SyncBeforeRepeatLaunch:", sync_call_count++));
    return absl::OkStatus();
  };

  ASSERT_THAT(FunctionalHloRunner::Run(*real_client, &wrapped_exec,
                                       /*arguments=*/{}, running_options),
              absl_testing::IsOk());
  EXPECT_THAT(events,
              ElementsAre("AfterArgumentsReady:0", "SyncBeforeRepeatLaunch:0",
                          "Execute", "SyncBeforeRepeatLaunch:1", "Execute",
                          "SyncBeforeRepeatLaunch:2", "CreateSession",
                          "Execute", "UploadSession"));
}

// Verifies that an error returned by `sync_before_repeat_launch_callback`
// aborts `Run`, propagates the error, and skips profiling and execution for the
// failing repeat and any subsequent repeats.
TEST_F(FunctionalHloRunnerTest,
       SyncBeforeRepeatLaunchCallbackErrorAbortsRunAndPropagatesError) {
  ScopedFakeArgumentCacheReset cache_reset;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/1));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kFourLargeArgsStablehlo,
                             /*num_replicas=*/1));

  std::vector<std::string> events;
  EventLoggingLoadedExecutable wrapped_exec(real_exec.get(), &events);
  EventLoggingProfiler profiler(&events);

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseZerosAsInput;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
  running_options.num_repeats = 3;
  running_options.num_repeats_with_profiler = 2;
  running_options.recreate_buffers_between_repeats = false;
  running_options.profiler = &profiler;
  int sync_call_count = 0;
  running_options.sync_before_repeat_launch_callback = [&]() -> absl::Status {
    const int call_index = sync_call_count++;
    events.push_back(absl::StrCat("SyncBeforeRepeatLaunch:", call_index));
    if (call_index == 1) {
      return absl::AbortedError("global barrier failed");
    }
    return absl::OkStatus();
  };

  EXPECT_THAT(FunctionalHloRunner::Run(*real_client, &wrapped_exec,
                                       /*arguments=*/{}, running_options),
              absl_testing::StatusIs(absl::StatusCode::kAborted,
                                     HasSubstr("global barrier failed")));
  EXPECT_THAT(events, ElementsAre("SyncBeforeRepeatLaunch:0", "Execute",
                                  "SyncBeforeRepeatLaunch:1"));
}

// Verifies that `CanCloneArgumentBuffer` checks element types in addition to
// raw byte sizes and payloads, preventing an `f16` zero buffer from being
// cloned for a `bf16` parameter of the same dimensions.
TEST_F(FunctionalHloRunnerTest,
       DoesNotCloneAcrossDifferentFloatElementTypesWithIdenticalZeroBytes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/1));

  constexpr absl::string_view kMixedFloatTypesStablehlo = R"mlir(
    module {
      func.func @main(%arg0: tensor<256x256xf16>, %arg1: tensor<256x256xbf16>)
          -> tensor<256x256xf32> {
        %0 = stablehlo.convert %arg0 : (tensor<256x256xf16>) -> tensor<256x256xf32>
        %1 = stablehlo.convert %arg1 : (tensor<256x256xbf16>) -> tensor<256x256xf32>
        %2 = stablehlo.add %0, %1 : tensor<256x256xf32>
        func.return %2 : tensor<256x256xf32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> mixed_exec,
      CompileStablehloModule(*real_client, kMixedFloatTypesStablehlo));
  NoOpExecutingLoadedExecutable wrapped_mixed(mixed_exec.get());

  HostLiteralMockPjRtClient mock_client;
  std::atomic<int> same_space_clones{0};
  std::atomic<int> cross_space_clones{0};
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(2)
      .WillRepeatedly([&](const LiteralSlice& /*literal*/,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        return std::make_unique<CloneTrackingPjRtBuffer>(
            memory_space, &same_space_clones, &cross_space_clones,
            /*allow_copy=*/true);
      });
  FunctionalHloRunner::RunningOptions zero_opts;
  zero_opts.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseZerosAsInput;
  zero_opts.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
  ASSERT_OK_AND_ASSIGN(FunctionalHloRunner::PerDeviceLiteralVecType results,
                       FunctionalHloRunner::Run(mock_client, &wrapped_mixed,
                                                /*arguments=*/{}, zero_opts));
  EXPECT_EQ(same_space_clones.load(), 0);
  EXPECT_EQ(cross_space_clones.load(), 0);
}

// Verifies that under `kUseRandomInputs` with `engine == nullptr`, device 0's
// generated arguments are shared across replicas, while repeated parameters on
// the same device still receive distinct cached variants (`p0 == p2`, `p1 ==
// p3`, `p0 != p1`).
TEST_F(FunctionalHloRunnerTest,
       MultiDeviceRandomInputsShareAcrossDevicesWhenEngineNull) {
  ScopedFakeArgumentCacheReset cache_reset;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> host_client,
                       CreateHostClient(/*cpu_device_count=*/2));
  ASSERT_EQ(host_client->device_count(), 2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileStablehloModule(*host_client, kDiffCheckStablehlo,
                                              /*num_replicas=*/2));

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;

  ASSERT_OK_AND_ASSIGN(
      FunctionalHloRunner::PerDeviceLiteralVecType shared_results,
      FunctionalHloRunner::Run(*host_client, executable.get(), /*arguments=*/{},
                               running_options, /*engine=*/nullptr));
  ASSERT_EQ(shared_results.size(), 2);
  const int dev0_id =
      executable->addressable_devices()[0]->global_device_id().value();
  const int dev1_id =
      executable->addressable_devices()[1]->global_device_id().value();
  ASSERT_EQ(shared_results.at(dev0_id).size(), 3);
  ASSERT_EQ(shared_results.at(dev1_id).size(), 3);
  EXPECT_TRUE(shared_results.at(dev0_id)[0].IsAllFloat(0.0f));
  EXPECT_TRUE(shared_results.at(dev0_id)[1].IsAllFloat(0.0f));
  EXPECT_FALSE(shared_results.at(dev0_id)[2].IsAllFloat(0.0f));
  EXPECT_EQ(shared_results.at(dev0_id)[2], shared_results.at(dev1_id)[2]);
}

// Verifies that when an explicit `std::minstd_rand0` engine is supplied under
// `kUseRandomInputs`, each replica receives distinct random inputs.
TEST_F(FunctionalHloRunnerTest,
       MultiDeviceRandomInputsDifferAcrossDevicesWhenEngineProvided) {
  ScopedFakeArgumentCacheReset cache_reset;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> host_client,
                       CreateHostClient(/*cpu_device_count=*/2));
  ASSERT_EQ(host_client->device_count(), 2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileStablehloModule(*host_client, kDiffCheckStablehlo,
                                              /*num_replicas=*/2));

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;

  const int dev0_id =
      executable->addressable_devices()[0]->global_device_id().value();
  const int dev1_id =
      executable->addressable_devices()[1]->global_device_id().value();
  std::minstd_rand0 engine(99);
  ASSERT_OK_AND_ASSIGN(
      FunctionalHloRunner::PerDeviceLiteralVecType distinct_results,
      FunctionalHloRunner::Run(*host_client, executable.get(), /*arguments=*/{},
                               running_options, &engine));
  ASSERT_EQ(distinct_results.size(), 2);
  EXPECT_TRUE(distinct_results.at(dev0_id)[0].IsAllFloat(0.0f));
  EXPECT_TRUE(distinct_results.at(dev1_id)[0].IsAllFloat(0.0f));
  EXPECT_NE(distinct_results.at(dev0_id)[2], distinct_results.at(dev1_id)[2]);
}

// Runs VerifyExecutableFingerprintAcrossProcesses concurrently for one process
// per fingerprint, where process i reports `fingerprints[i]`, and returns the
// results by process index.
std::vector<absl::Status> VerifyFingerprintsConcurrently(
    const std::vector<std::string>& fingerprints) {
  const int process_count = fingerprints.size();
  InMemoryKeyValueStore kv_store(/*allow_overwrite=*/false);
  std::vector<absl::Status> results(process_count);
  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "verify_fingerprints",
                                 process_count);
    for (int i = 0; i < process_count; ++i) {
      pool.Schedule([&, i] {
        results[i] =
            FunctionalHloRunner::VerifyExecutableFingerprintAcrossProcesses(
                kv_store, "test/", /*process_index=*/i, process_count,
                fingerprints[i], /*timeout=*/absl::Minutes(1));
      });
    }
  }  // The destructor of `pool` waits until all processes are done.
  return results;
}

TEST(VerifyExecutableFingerprintAcrossProcessesTest,
     SucceedsIfAllFingerprintsMatch) {
  EXPECT_THAT(VerifyFingerprintsConcurrently({"abc", "abc", "abc"}),
              Each(absl_testing::IsOk()));
}

TEST(VerifyExecutableFingerprintAcrossProcessesTest,
     FailsOnAllProcessesIfFingerprintsDiffer) {
  EXPECT_THAT(
      VerifyFingerprintsConcurrently({"abc", "def", "abc"}),
      Each(absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition,
                                  AllOf(HasSubstr("abc on process(es) 0, 2"),
                                        HasSubstr("def on process(es) 1")))));
}

TEST(VerifyExecutableFingerprintAcrossProcessesTest,
     SucceedsIfAFingerprintIsUnknown) {
  EXPECT_THAT(VerifyFingerprintsConcurrently({"abc", ""}),
              Each(absl_testing::IsOk()));
}

TEST(VerifyExecutableFingerprintAcrossProcessesTest,
     FailsIfAProcessDoesNotReportItsFingerprint) {
  InMemoryKeyValueStore kv_store;
  // InMemoryKeyValueStore returns NotFound if `Get` times out.
  EXPECT_THAT(FunctionalHloRunner::VerifyExecutableFingerprintAcrossProcesses(
                  kv_store, "test/", /*process_index=*/0, /*process_count=*/2,
                  "abc", /*timeout=*/absl::ZeroDuration()),
              absl_testing::StatusIs(absl::StatusCode::kNotFound,
                                     HasSubstr("process 1")));
}

TEST(VerifyExecutableFingerprintAcrossProcessesTest,
     FailsForInvalidProcessIndex) {
  InMemoryKeyValueStore kv_store;
  EXPECT_THAT(FunctionalHloRunner::VerifyExecutableFingerprintAcrossProcesses(
                  kv_store, "test/", /*process_index=*/2, /*process_count=*/2,
                  "abc", /*timeout=*/absl::ZeroDuration()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

// A key-value store that simulates the other processes of a multi-process
// setup. `Get` returns `peer_value` if it's set, or otherwise the value of the
// last `Set` call, i.e. the other processes report the same value as the
// process under test.
class FakePeersKeyValueStore : public InMemoryKeyValueStore {
 public:
  explicit FakePeersKeyValueStore(
      std::optional<std::string> peer_value = std::nullopt)
      : peer_value_(std::move(peer_value)) {}

  absl::StatusOr<std::string> Get(absl::string_view key,
                                  absl::Duration timeout) override {
    absl::MutexLock lock(mu_);
    return peer_value_.value_or(last_set_value_);
  }

  absl::Status Set(absl::string_view key, absl::string_view value) override {
    absl::MutexLock lock(mu_);
    last_set_value_ = std::string(value);
    return absl::OkStatus();
  }

  std::string last_set_value() {
    absl::MutexLock lock(mu_);
    return last_set_value_;
  }

 private:
  const std::optional<std::string> peer_value_;
  absl::Mutex mu_;
  std::string last_set_value_ ABSL_GUARDED_BY(mu_);
};

// Compiles a module as process 0 of 2 processes, which exchange the
// fingerprints of their executables through `kv_store`.
absl::Status CompileAsFirstOfTwoProcesses(
    std::shared_ptr<KeyValueStoreInterface> kv_store,
    const FunctionalHloRunner::PreprocessingOptions& preproc_options) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtClient> client, GetPjRtClient());
  ABSL_ASSIGN_OR_RETURN(HloModuleAndArguments hlo_module_and_arguments,
                   FunctionalHloRunner::LoadHloModuleAndArguments(
                       GetHloPath("single_device.hlo"), InputFormat::kText));
  CompileOptions compile_options;
  ExecutableBuildOptions& build_options =
      compile_options.executable_build_options;
  *build_options.mutable_debug_options() = GetDebugOptionsFromFlags();
  // The fake key-value store can't exchange autotuning results.
  build_options.mutable_debug_options()->set_xla_gpu_shard_autotuning(false);
  build_options.set_process_count(2);
  build_options.set_key_value_store(std::move(kv_store));
  return FunctionalHloRunner::Compile(*client,
                                      hlo_module_and_arguments.hlo_module.get(),
                                      preproc_options, compile_options)
      .status();
}

TEST_F(FunctionalHloRunnerTest,
       CompileSucceedsIfAllProcessesCompiledTheSameExecutable) {
  auto kv_store = std::make_shared<FakePeersKeyValueStore>();
  EXPECT_OK(CompileAsFirstOfTwoProcesses(
      kv_store, FunctionalHloRunner::PreprocessingOptions{}));
  // The process published the fingerprint of its executable.
  EXPECT_THAT(kv_store->last_set_value(), Not(IsEmpty()));
}

TEST_F(FunctionalHloRunnerTest,
       CompileFailsIfProcessesCompiledDifferentExecutables) {
  auto kv_store = std::make_shared<FakePeersKeyValueStore>("other_fingerprint");
  EXPECT_THAT(
      CompileAsFirstOfTwoProcesses(kv_store,
                                   FunctionalHloRunner::PreprocessingOptions{}),
      absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition,
                             HasSubstr("other_fingerprint on process(es) 1")));
}

TEST_F(FunctionalHloRunnerTest, CompileDoesNotVerifyFingerprintsIfDisabled) {
  auto kv_store = std::make_shared<FakePeersKeyValueStore>("other_fingerprint");
  FunctionalHloRunner::PreprocessingOptions preproc_options;
  preproc_options.verify_executable_fingerprint_across_processes = false;
  EXPECT_OK(CompileAsFirstOfTwoProcesses(kv_store, preproc_options));
}

// Verifies that in modules with a large parameter footprint (>= 256 MiB),
// `CreateArgumentsOnDevice` scales `min_cached_argument_bytes` up so small
// repeated per-layer weight matrices (such as 256 KiB `bf16[4096,32]` MoE
// router gates) remain distinct across layers while bulk weights stay cached.
TEST_F(FunctionalHloRunnerTest,
       LargeModuleKeepsSmallRouterMatricesDistinctWhileCachingBulkWeights) {
  ScopedFakeArgumentCacheReset cache_reset;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/1));

  // 3 * 96 MiB (`bf16[48,1048576]`) + 3 * 256 KiB (`bf16[4096,32]`) = 288.75
  // MiB total parameter bytes -> `min_cached_argument_bytes` > 1 MiB.
  constexpr absl::string_view kLargeModuleWithRoutersStablehlo = R"mlir(
    module {
      func.func @main(%w0: tensor<48x1048576xbf16>,
                      %w1: tensor<48x1048576xbf16>,
                      %w2: tensor<48x1048576xbf16>,
                      %r0: tensor<4096x32xbf16>,
                      %r1: tensor<4096x32xbf16>,
                      %r2: tensor<4096x32xbf16>) -> tensor<1x1xbf16> {
        %s0 = stablehlo.slice %w0 [0:1, 0:1]
            : (tensor<48x1048576xbf16>) -> tensor<1x1xbf16>
        %s1 = stablehlo.slice %r0 [0:1, 0:1]
            : (tensor<4096x32xbf16>) -> tensor<1x1xbf16>
        %out = stablehlo.add %s0, %s1 : tensor<1x1xbf16>
        func.return %out : tensor<1x1xbf16>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kLargeModuleWithRoutersStablehlo,
                             /*num_replicas=*/1));
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get());

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;

  HostLiteralMockPjRtClient mock_client;
  std::atomic<int> bulk_h2d{0};
  std::atomic<int> same_space_clones{0};
  std::atomic<int> cross_space_clones{0};
  absl::Mutex router_mu;
  std::vector<Literal> router_literals;
  // 2 H2D transfers for the 3 cached 96 MiB bulk weights + 3 H2D transfers for
  // the 3 distinct 256 KiB router matrices = 5 total H2D calls.
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(5)
      .WillRepeatedly([&](const LiteralSlice& literal,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        if (literal.size_bytes() == 256 * 1024) {
          absl::MutexLock lock(router_mu);
          router_literals.push_back(literal.Clone());
        } else {
          bulk_h2d.fetch_add(1);
        }
        return std::make_unique<CloneTrackingPjRtBuffer>(
            memory_space, &same_space_clones, &cross_space_clones,
            /*allow_copy=*/true);
      });

  ASSERT_THAT(FunctionalHloRunner::Run(mock_client, &wrapped_exec,
                                       /*arguments=*/{}, running_options),
              absl_testing::IsOk());
  EXPECT_EQ(bulk_h2d.load(), 2);
  EXPECT_EQ(same_space_clones.load(), 1);
  EXPECT_EQ(cross_space_clones.load(), 0);
  ASSERT_EQ(router_literals.size(), 3);
  EXPECT_NE(router_literals[0], router_literals[1]);
  EXPECT_NE(router_literals[0], router_literals[2]);
  EXPECT_NE(router_literals[1], router_literals[2]);
}

TEST_F(FunctionalHloRunnerTest, ShardyUseTupleArgsWithFlattenedArguments) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule sdy_tuple_args, frontend_attributes={xla.sdy.use_tuple_args="t"}

ENTRY %main (p0: f32[2], p1: f32[2]) -> f32[2] {
  %p0 = f32[2]{0} parameter(0)
  %p1 = f32[2]{0} parameter(1)
  ROOT %sum = f32[2]{0} add(%p0, %p1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  const std::string hlo_path = tsl::io::JoinPath(temp_dir.path(), "m.hlo");
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), hlo_path, kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client, GetPjRtClient());

  FunctionalHloRunner::PreprocessingOptions preproc_options;
  preproc_options.use_layouts_from_hlo_module = true;
  FunctionalHloRunner::RawCompileOptions raw_options;
  raw_options.spmd_mode = FunctionalHloRunner::SpmdMode::kUseShardyPartitioning;
  ASSERT_OK_AND_ASSIGN(
      CompileOptions compile_options,
      FunctionalHloRunner::CreateCompileOptions(*client, raw_options));

  const int dev0_id =
      client->addressable_devices()[0]->global_device_id().value();
  FunctionalHloRunner::PerDeviceLiteralVecType arguments;
  arguments[dev0_id].push_back(LiteralUtil::CreateR1<float>({1.0f, 2.0f}));
  arguments[dev0_id].push_back(LiteralUtil::CreateR1<float>({3.0f, 4.0f}));

  ASSERT_OK_AND_ASSIGN(
      FunctionalHloRunner::PerDeviceLiteralVecType results,
      FunctionalHloRunner::LoadAndRun(*client, preproc_options, compile_options,
                                      FunctionalHloRunner::RunningOptions{},
                                      hlo_path, InputFormat::kText, arguments));
  EXPECT_THAT(results.at(dev0_id)[0].data<float>(), ElementsAre(4.0f, 6.0f));
}

TEST_F(FunctionalHloRunnerTest, UninitializedInputsUsePinnedHostMemorySpace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/1));
  constexpr absl::string_view kTwoArgStablehlo = R"mlir(
    module {
      func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)
          -> tensor<4xf32> {
        %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
        func.return %0 : tensor<4xf32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> real_exec,
                       CompileStablehloModule(*real_client, kTwoArgStablehlo));
  ASSERT_OK_AND_ASSIGN(std::vector<std::shared_ptr<HloModule>> modules,
                       real_exec->GetHloModules());
  ASSERT_EQ(modules.size(), 1);
  // Mark parameter 1 as residing in pinned host memory (S(5)), mirroring host
  // offloaded parameters in TPU/GPU executables.
  auto& entry_layout =
      *modules[0]->mutable_config().mutable_entry_computation_layout();
  Shape host_shape = entry_layout.parameter_shape(1);
  host_shape.mutable_layout()->set_memory_space(Layout::kHostMemorySpace);
  *entry_layout.mutable_parameter_layout(1) = ShapeLayout(host_shape);

  PjRtDevice* real_device = real_client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * default_space,
                       real_device->default_memory_space());
  PinnedHostMemorySpace pinned_host_space(/*id=*/99, real_device);

  class PinnedHostDevice : public MismatchedGlobalIdPjRtDevice {
   public:
    PinnedHostDevice(PjRtDevice* inner, PjRtMemorySpace* pinned_host)
        : MismatchedGlobalIdPjRtDevice(inner, inner->global_device_id()),
          pinned_host_(pinned_host) {}
    absl::StatusOr<PjRtMemorySpace*> memory_space_by_kind(
        absl::string_view memory_space_kind) const override {
      if (memory_space_kind == PinnedHostMemorySpace::kKind) {
        return pinned_host_;
      }
      return MismatchedGlobalIdPjRtDevice::memory_space_by_kind(
          memory_space_kind);
    }

   private:
    PjRtMemorySpace* pinned_host_;
  };
  PinnedHostDevice wrapped_device(real_device, &pinned_host_space);
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get(),
                                             {&wrapped_device});

  HostLiteralMockPjRtClient mock_client;
  std::vector<PjRtMemorySpace*> allocated_spaces;
  EXPECT_CALL(mock_client, CreateUninitializedBuffer)
      .Times(2)
      .WillRepeatedly(
          [&](const Shape& /*shape*/, PjRtMemorySpace* memory_space) {
            allocated_spaces.push_back(memory_space);
            return std::make_unique<FakeReadyFuturePjRtBuffer>(
                Future<>(absl::OkStatus()));
          });

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUninitialized;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;

  ASSERT_OK(FunctionalHloRunner::Run(mock_client, &wrapped_exec,
                                     /*arguments=*/{}, running_options));
  EXPECT_THAT(allocated_spaces, ElementsAre(default_space, &pinned_host_space));
}

TEST_F(FunctionalHloRunnerTest,
       FlattenedSingleTupleArgumentsShareZeroCopyCachedHostPointers) {
  ScopedFakeArgumentCacheReset cache_reset;
  constexpr int kNumReplicas = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/kNumReplicas));
  ASSERT_EQ(real_client->device_count(), kNumReplicas);

  constexpr absl::string_view kTupleHlo = R"hlo(
HloModule SingleTupleZeroCopy

ENTRY main {
  ROOT tup = (f32[128,256], f32[128,256], f32[128,256], f32[128,256]) parameter(0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  const std::string hlo_path =
      tsl::io::JoinPath(temp_dir.path(), "single_tuple_zero_copy.hlo");
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), hlo_path, kTupleHlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      FunctionalHloRunner::LoadAndCompile(
          *real_client, FunctionalHloRunner::PreprocessingOptions{},
          FunctionalHloRunner::RawCompileOptions{.num_replicas = kNumReplicas,
                                                 .num_partitions = 1},
          hlo_path, InputFormat::kText));
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * dev0_mem,
      real_exec->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * dev1_mem,
      real_exec->addressable_devices()[1]->default_memory_space());

  HostLiteralMockPjRtClient mock_client;
  std::vector<const void*> dev0_ptrs;
  std::vector<const void*> dev1_ptrs;
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(4 * kNumReplicas)
      .WillRepeatedly([&](const LiteralSlice& literal,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        if (memory_space == dev0_mem) {
          dev0_ptrs.push_back(literal.untyped_data());
        } else if (memory_space == dev1_mem) {
          dev1_ptrs.push_back(literal.untyped_data());
        }
        return std::make_unique<FakeReadyFuturePjRtBuffer>(
            Future<>(absl::OkStatus()));
      });

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
  std::minstd_rand0 engine(77);
  ASSERT_THAT(
      FunctionalHloRunner::Run(mock_client, &wrapped_exec,
                               /*arguments=*/{}, running_options, &engine),
      absl_testing::IsOk());
  ASSERT_EQ(dev0_ptrs.size(), 4);
  ASSERT_EQ(dev1_ptrs.size(), 4);
  const void* v0 = dev0_ptrs[0];
  const void* v1 = dev0_ptrs[1];
  EXPECT_NE(v0, v1);
  EXPECT_THAT(dev0_ptrs, ElementsAre(v0, v1, v0, v1));
  const void* w0 = dev1_ptrs[0];
  const void* w1 = dev1_ptrs[1];
  EXPECT_NE(w0, w1);
  EXPECT_THAT(dev1_ptrs, ElementsAre(w0, w1, w0, w1));
}

TEST_F(FunctionalHloRunnerTest,
       RunWithExplicitArgumentsLooksUpByGlobalDeviceId) {
  constexpr int kNumReplicas = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/kNumReplicas));
  constexpr absl::string_view kSingleArgStablehlo = R"mlir(
    module {
      func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
        func.return %arg0 : tensor<4xf32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kSingleArgStablehlo, kNumReplicas));
  ASSERT_EQ(real_exec->addressable_devices().size(), 2);
  MismatchedGlobalIdPjRtDevice dev0(real_exec->addressable_devices()[0],
                                    GlobalDeviceId(4));
  MismatchedGlobalIdPjRtDevice dev1(real_exec->addressable_devices()[1],
                                    GlobalDeviceId(5));
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get(), {&dev0, &dev1});
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dev0_mem, dev0.default_memory_space());
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dev1_mem, dev1.default_memory_space());

  FunctionalHloRunner::PerDeviceLiteralVecType arguments;
  arguments[4].push_back(
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f}));
  arguments[5].push_back(
      LiteralUtil::CreateR1<float>({5.0f, 6.0f, 7.0f, 8.0f}));

  HostLiteralMockPjRtClient mock_client;
  std::optional<Literal> dev0_literal;
  std::optional<Literal> dev1_literal;
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(2)
      .WillRepeatedly([&](const LiteralSlice& literal,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        if (memory_space == dev0_mem) {
          dev0_literal = literal.Clone();
        } else if (memory_space == dev1_mem) {
          dev1_literal = literal.Clone();
        }
        return std::make_unique<FakeReadyFuturePjRtBuffer>(
            Future<>(absl::OkStatus()));
      });

  FunctionalHloRunner::RunningOptions running_options;
  running_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
  ASSERT_THAT(FunctionalHloRunner::Run(mock_client, &wrapped_exec, arguments,
                                       running_options),
              absl_testing::IsOk());
  ASSERT_TRUE(dev0_literal.has_value());
  ASSERT_TRUE(dev1_literal.has_value());
  EXPECT_THAT(dev0_literal->data<float>(), ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  EXPECT_THAT(dev1_literal->data<float>(), ElementsAre(5.0f, 6.0f, 7.0f, 8.0f));
}

TEST_F(FunctionalHloRunnerTest,
       RunWithExplicitArgumentsRejectsMismatchedDeviceCount) {
  constexpr int kNumReplicas = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/kNumReplicas));
  constexpr absl::string_view kSingleArgStablehlo = R"mlir(
    module {
      func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
        func.return %arg0 : tensor<4xf32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kSingleArgStablehlo, kNumReplicas));
  MismatchedGlobalIdPjRtDevice dev0(real_exec->addressable_devices()[0],
                                    GlobalDeviceId(4));
  MismatchedGlobalIdPjRtDevice dev1(real_exec->addressable_devices()[1],
                                    GlobalDeviceId(5));
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get(), {&dev0, &dev1});

  FunctionalHloRunner::PerDeviceLiteralVecType arguments;
  arguments[4].push_back(
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f}));

  HostLiteralMockPjRtClient mock_client;
  EXPECT_THAT(FunctionalHloRunner::Run(mock_client, &wrapped_exec, arguments,
                                       FunctionalHloRunner::RunningOptions{}),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("does not match the number of logical devices")));
}

TEST_F(FunctionalHloRunnerTest,
       RunWithExplicitArgumentsRejectsMissingGlobalDeviceId) {
  constexpr int kNumReplicas = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> real_client,
                       CreateHostClient(/*cpu_device_count=*/kNumReplicas));
  constexpr absl::string_view kSingleArgStablehlo = R"mlir(
    module {
      func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
        func.return %arg0 : tensor<4xf32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> real_exec,
      CompileStablehloModule(*real_client, kSingleArgStablehlo, kNumReplicas));
  MismatchedGlobalIdPjRtDevice dev0(real_exec->addressable_devices()[0],
                                    GlobalDeviceId(4));
  MismatchedGlobalIdPjRtDevice dev1(real_exec->addressable_devices()[1],
                                    GlobalDeviceId(5));
  NoOpExecutingLoadedExecutable wrapped_exec(real_exec.get(), {&dev0, &dev1});

  // Keyed by local indices (0, 1) instead of global device IDs (4, 5).
  FunctionalHloRunner::PerDeviceLiteralVecType arguments;
  arguments[0].push_back(
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f}));
  arguments[1].push_back(
      LiteralUtil::CreateR1<float>({5.0f, 6.0f, 7.0f, 8.0f}));

  HostLiteralMockPjRtClient mock_client;
  EXPECT_THAT(FunctionalHloRunner::Run(mock_client, &wrapped_exec, arguments,
                                       FunctionalHloRunner::RunningOptions{}),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("does not contain arguments for device: 4")));
}

TEST_F(FunctionalHloRunnerTest,
       SharedRandomInputsWithEngineSharesPointersAndUncachedTensors) {
  ScopedFakeArgumentCacheReset cache_reset;
  constexpr int kNumReplicas = 2;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> host_client,
                       CreateHostClient(/*cpu_device_count=*/kNumReplicas));
  ASSERT_EQ(host_client->device_count(), kNumReplicas);

  constexpr absl::string_view kCachedAndUncachedStablehlo = R"mlir(
    module {
      func.func @main(%cached: tensor<128x256xf32>, %uncached: tensor<16xi32>)
          -> (tensor<128x256xf32>, tensor<16xi32>) {
        func.return %cached, %uncached : tensor<128x256xf32>, tensor<16xi32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      CompileStablehloModule(*host_client, kCachedAndUncachedStablehlo,
                             kNumReplicas));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * dev0_mem,
      executable->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * dev1_mem,
      executable->addressable_devices()[1]->default_memory_space());

  // 1. Verify identical host data pointers across devices for both the cached
  // bulk tensor and the uncached integer tensor.
  NoOpExecutingLoadedExecutable wrapped_exec(executable.get());
  HostLiteralMockPjRtClient mock_client;
  std::vector<const void*> dev0_ptrs;
  std::vector<const void*> dev1_ptrs;
  EXPECT_CALL(mock_client, BufferFromHostLiteral)
      .Times(2 * kNumReplicas)
      .WillRepeatedly([&](const LiteralSlice& literal,
                          PjRtMemorySpace* memory_space,
                          const Layout* /*device_layout*/) {
        if (memory_space == dev0_mem) {
          dev0_ptrs.push_back(literal.untyped_data());
        } else if (memory_space == dev1_mem) {
          dev1_ptrs.push_back(literal.untyped_data());
        }
        return std::make_unique<FakeReadyFuturePjRtBuffer>(
            Future<>(absl::OkStatus()));
      });

  FunctionalHloRunner::RunningOptions mock_options;
  mock_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseSharedRandomInputs;
  mock_options.module_output_mode =
      FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
  std::minstd_rand0 mock_engine(42);
  ASSERT_THAT(
      FunctionalHloRunner::Run(mock_client, &wrapped_exec, /*arguments=*/{},
                               mock_options, &mock_engine),
      absl_testing::IsOk());
  ASSERT_EQ(dev0_ptrs.size(), 2);
  ASSERT_EQ(dev1_ptrs.size(), 2);
  EXPECT_EQ(dev0_ptrs[0], dev1_ptrs[0]);
  EXPECT_EQ(dev0_ptrs[1], dev1_ptrs[1]);

  // 2. Verify end-to-end execution on the CPU client produces identical cached
  // and uncached tensors on every device.
  FunctionalHloRunner::RunningOptions cpu_options;
  cpu_options.module_argument_mode =
      FunctionalHloRunner::ModuleArgumentMode::kUseSharedRandomInputs;
  std::minstd_rand0 cpu_engine(42);
  ASSERT_OK_AND_ASSIGN(
      FunctionalHloRunner::PerDeviceLiteralVecType results,
      FunctionalHloRunner::Run(*host_client, executable.get(), /*arguments=*/{},
                               cpu_options, &cpu_engine));
  const int dev0_id =
      executable->addressable_devices()[0]->global_device_id().value();
  const int dev1_id =
      executable->addressable_devices()[1]->global_device_id().value();
  ASSERT_EQ(results.at(dev0_id).size(), 2);
  ASSERT_EQ(results.at(dev1_id).size(), 2);
  EXPECT_EQ(results.at(dev0_id)[0], results.at(dev1_id)[0]);
  EXPECT_EQ(results.at(dev0_id)[1], results.at(dev1_id)[1]);
}

constexpr absl::string_view kDoubleStablehlo = R"mlir(
  module {
    func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
      %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
      func.return %0 : tensor<4xf32>
    }
  }
)mlir";

class RotateBuffersTestExecutable : public NoOpExecutingLoadedExecutable {
 public:
  RotateBuffersTestExecutable(
      PjRtLoadedExecutable* inner, std::vector<PjRtBuffer*>* recorded_arg0_ptrs,
      std::optional<CompiledMemoryStats> memory_stats = std::nullopt)
      : NoOpExecutingLoadedExecutable(inner),
        real_inner_(inner),
        recorded_arg0_ptrs_(recorded_arg0_ptrs),
        memory_stats_(std::move(memory_stats)) {}

  MOCK_METHOD(void, OnExecute, (), (const));

  absl::StatusOr<CompiledMemoryStats> GetCompiledMemoryStats() const override {
    if (memory_stats_.has_value()) {
      return *memory_stats_;
    }
    return real_inner_->GetCompiledMemoryStats();
  }

  absl::StatusOr<std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>> Execute(
      absl::Span<const std::vector<PjRtBuffer*>> argument_handles,
      const ExecuteOptions& options,
      std::optional<std::vector<Future<>>>& returned_futures) const override {
    CHECK(!argument_handles.empty() && !argument_handles[0].empty());
    recorded_arg0_ptrs_->push_back(argument_handles[0][0]);
    if (memory_stats_.has_value()) {
      OnExecute();
      return NoOpExecutingLoadedExecutable::Execute(argument_handles, options,
                                                    returned_futures);
    }
    return real_inner_->Execute(argument_handles, options, returned_futures);
  }

 private:
  PjRtLoadedExecutable* real_inner_;
  std::vector<PjRtBuffer*>* recorded_arg0_ptrs_;
  std::optional<CompiledMemoryStats> memory_stats_;
};

struct RotateBuffersRunResult {
  std::vector<PjRtBuffer*> arg0_ptrs;
  std::vector<size_t> prep_steps;
  std::vector<float> output;
};

absl::StatusOr<RotateBuffersRunResult> RunRotateBuffersTest(
    absl::string_view stablehlo_module,
    FunctionalHloRunner::RunningOptions options,
    std::optional<CompiledMemoryStats> mock_memory_stats = std::nullopt) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtClient> real_client,
                   CreateHostClient(/*cpu_device_count=*/1));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtLoadedExecutable> executable,
                   CompileStablehloModule(*real_client, stablehlo_module));

  RotateBuffersRunResult out;
  const int dev0_id =
      executable->addressable_devices()[0]->global_device_id().value();
  FunctionalHloRunner::PerDeviceLiteralVecType arguments;
  arguments[dev0_id].push_back(
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f}));
  options.after_arguments_ready_callback = [&](size_t step) {
    out.prep_steps.push_back(step);
    return absl::OkStatus();
  };

  if (mock_memory_stats.has_value()) {
    const int64_t temp_size_in_bytes = mock_memory_stats->temp_size_in_bytes;
    RotateBuffersTestExecutable wrapped_exec(executable.get(), &out.arg0_ptrs,
                                             std::move(*mock_memory_stats));
    HostLiteralMockPjRtClient mock_client;
    EXPECT_CALL(mock_client, BufferFromHostLiteral)
        .Times(2)
        .WillRepeatedly(
            [](const LiteralSlice&, PjRtMemorySpace*, const Layout*) {
              return std::make_unique<FakeReadyFuturePjRtBuffer>(
                  Future<>(absl::OkStatus()));
            });
    ::testing::InSequence seq;
    for (int i = 0; i < options.num_repeats; ++i) {
      EXPECT_CALL(
          mock_client,
          CreateUninitializedBuffer(
              ShapeUtil::MakeShape(U8, {temp_size_in_bytes}), ::testing::_))
          .WillOnce([](const Shape&, PjRtMemorySpace*) {
            return std::make_unique<FakeReadyFuturePjRtBuffer>(
                Future<>(absl::OkStatus()));
          });
      EXPECT_CALL(wrapped_exec, OnExecute());
    }
    options.module_output_mode =
        FunctionalHloRunner::ModuleOutputMode::kNotReturnOutputs;
    ABSL_RETURN_IF_ERROR(
        FunctionalHloRunner::Run(mock_client, &wrapped_exec, arguments, options)
            .status());
    return out;
  }

  RotateBuffersTestExecutable wrapped_exec(executable.get(), &out.arg0_ptrs);
  ABSL_ASSIGN_OR_RETURN(FunctionalHloRunner::PerDeviceLiteralVecType results,
                   FunctionalHloRunner::Run(*real_client, &wrapped_exec,
                                            arguments, options));
  CHECK_EQ(results.at(dev0_id).size(), 1);
  absl::Span<const float> data = results.at(dev0_id)[0].data<float>();
  out.output.assign(data.begin(), data.end());
  return out;
}

TEST_F(FunctionalHloRunnerTest,
       RotateBuffersBetweenRepeatsAlternatesTwoLiveBufferSets) {
  FunctionalHloRunner::RunningOptions options;
  options.num_repeats = 4;
  options.rotate_buffers_between_repeats =
      FunctionalHloRunner::RotateBuffersMode::kInputOutput;

  ASSERT_OK_AND_ASSIGN(RotateBuffersRunResult result,
                       RunRotateBuffersTest(kDoubleStablehlo, options));

  EXPECT_THAT(result.prep_steps, ElementsAre(0, 1));
  ASSERT_THAT(result.arg0_ptrs, SizeIs(4));
  EXPECT_NE(result.arg0_ptrs[0], result.arg0_ptrs[1]);
  EXPECT_EQ(result.arg0_ptrs[2], result.arg0_ptrs[0]);
  EXPECT_EQ(result.arg0_ptrs[3], result.arg0_ptrs[1]);
  EXPECT_THAT(result.output, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
}

TEST_F(FunctionalHloRunnerTest,
       RotateBuffersBetweenRepeatsPreservesPerSlotAliasing) {
  constexpr absl::string_view kAliasedIncrementStablehlo = R"mlir(
    module {
      func.func @main(%arg0: tensor<4xf32> {tf.aliasing_output = 0 : i32})
          -> tensor<4xf32> {
        %c1 = stablehlo.constant dense<1.0> : tensor<4xf32>
        %0 = stablehlo.add %arg0, %c1 : tensor<4xf32>
        func.return %0 : tensor<4xf32>
      }
    }
  )mlir";
  FunctionalHloRunner::RunningOptions options;
  options.num_repeats = 3;
  options.rotate_buffers_between_repeats =
      FunctionalHloRunner::RotateBuffersMode::kInputOutput;

  ASSERT_OK_AND_ASSIGN(
      RotateBuffersRunResult result,
      RunRotateBuffersTest(kAliasedIncrementStablehlo, options));

  ASSERT_THAT(result.arg0_ptrs, SizeIs(3));
  EXPECT_NE(result.arg0_ptrs[0], result.arg0_ptrs[1]);
  EXPECT_NE(result.arg0_ptrs[1], result.arg0_ptrs[2]);
  EXPECT_THAT(result.output, ElementsAre(3.0f, 4.0f, 5.0f, 6.0f));
}

TEST_F(FunctionalHloRunnerTest,
       RotateBuffersBetweenRepeatsInputOutputAndTempMode) {
  FunctionalHloRunner::RunningOptions options;
  options.num_repeats = 3;
  options.rotate_buffers_between_repeats =
      FunctionalHloRunner::RotateBuffersMode::kInputOutputAndTemp;
  CompiledMemoryStats stats;
  stats.temp_size_in_bytes = 256;

  ASSERT_OK_AND_ASSIGN(RotateBuffersRunResult result,
                       RunRotateBuffersTest(kDoubleStablehlo, options, stats));

  ASSERT_THAT(result.arg0_ptrs, SizeIs(3));
  EXPECT_NE(result.arg0_ptrs[0], result.arg0_ptrs[1]);
  EXPECT_EQ(result.arg0_ptrs[2], result.arg0_ptrs[0]);
}

TEST_F(FunctionalHloRunnerTest,
       RotateBuffersBetweenRepeatsSkipsUnusedSlotForSingleRepeatAndRecreate) {
  FunctionalHloRunner::RunningOptions options;
  options.rotate_buffers_between_repeats =
      FunctionalHloRunner::RotateBuffersMode::kInputOutput;
  options.num_repeats = 1;
  ASSERT_OK_AND_ASSIGN(RotateBuffersRunResult single_result,
                       RunRotateBuffersTest(kDoubleStablehlo, options));
  EXPECT_THAT(single_result.prep_steps, ElementsAre(0));

  options.num_repeats = 3;
  options.recreate_buffers_between_repeats = true;
  ASSERT_OK_AND_ASSIGN(RotateBuffersRunResult recreate_result,
                       RunRotateBuffersTest(kDoubleStablehlo, options));
  EXPECT_THAT(recreate_result.prep_steps, ElementsAre(0, 1, 2));
  ASSERT_THAT(recreate_result.arg0_ptrs, SizeIs(3));
  EXPECT_NE(recreate_result.arg0_ptrs[0], recreate_result.arg0_ptrs[1]);
  EXPECT_NE(recreate_result.arg0_ptrs[1], recreate_result.arg0_ptrs[2]);
}

}  // namespace
}  // namespace xla

int main(int argc, char* argv[]) {
  // Save name of binary so that it may invoke itself.
  xla::binary_name = argv[0];
  int node_id = -1;
  int coordination_port = 0;
  std::vector<tsl::Flag> flag_list = {
      tsl::Flag("node_id", &node_id,
                "Node ID for ShardedAutotuningWorks test."),
      tsl::Flag("coordination_port", &coordination_port,
                "Coordination service port for ShardedAutotuningWorks test."),
  };
  xla::AppendDebugOptionsFlags(&flag_list);
  [[maybe_unused]] std::string usage = tsl::Flags::Usage(argv[0], flag_list);
  tsl::Flags::Parse(&argc, argv, flag_list);
  testing::InitGoogleTest(&argc, argv);
  if (node_id >= 0) {
    absl::Status status =
        xla::ShardedAutotuningWorksTestBody(node_id, coordination_port);
    if (!status.ok()) {
      LOG(ERROR) << status;
      return 1;
    }
    return 0;
  }
  return RUN_ALL_TESTS();
}
