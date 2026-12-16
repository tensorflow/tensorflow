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

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/service/symbol_repository.h"
#include "xla/service/xla_compile_result.pb.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/tools/xla_compile_lib.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"
#include "tsl/platform/path.h"

namespace xla {
namespace {

using ::testing::IsEmpty;
using ::testing::Not;

absl::StatusOr<Compiler::GpuTargetConfig> GetGpuTargetConfig() {
  const std::string spec_file = [&] {
    const std::string platform_name =
        PlatformUtil::CanonicalPlatformName("gpu").value_or("");
    if (platform_name == "rocm") {
      return "mi200.txtpb";
    }
    if (platform_name == "sycl") {
      return "bmg_g21.txtpb";
    }
    return "h100_sxm.txtpb";
  }();
  const std::string target_config_path =
      tsl::io::JoinPath(tsl::testing::XlaSrcRoot(),
                        "backends/gpu/target_config/specs", spec_file);
  stream_executor::GpuTargetConfigProto target_config_proto;
  ABSL_RETURN_IF_ERROR(tsl::ReadTextProto(tsl::Env::Default(), target_config_path,
                                     &target_config_proto));
  return Compiler::GpuTargetConfig::FromProto(target_config_proto);
}

class XlaDevicelessCompileLibTest : public testing::TestWithParam<bool> {};

TEST_F(XlaDevicelessCompileLibTest, CompilesForGpuWithoutDevice) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(R"hlo(
    HloModule module
    ENTRY entry_computation {
      a = f32[2,10] parameter(0)
      b = bf16[10,2] parameter(1)
      b_f32 = f32[10,2] convert(b)
      ROOT dot = f32[2,2] dot(a, b_f32), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })hlo"));

  TF_ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                          GetGpuTargetConfig());

  CompilationResult result;
  ASSERT_THAT(
      CompileExecutable(std::move(module), BackendType::kGpu, target_config,
                        /*cpu_target_config=*/std::nullopt,
                        /*num_partitions=*/1, /*num_replicas=*/1, result),
      absl_testing::IsOkAndHolds(Not(IsEmpty())));
  EXPECT_TRUE(result.has_hlo_module()) << result.DebugString();
}

TEST_F(XlaDevicelessCompileLibTest, CompilesWithModuleConfig) {
  std::string hlo_string = R"hlo(
    HloModule module
    ENTRY entry_computation {
      p = f32[2,2] parameter(0)
      zero = f32[2,2] constant(0)
      ROOT add = f32[2,2] add(p, zero)
    })hlo";

  std::string tmp_dir = tsl::testing::TmpDir();
  std::string hlo_path = tsl::io::JoinPath(tmp_dir, "module.hlo");
  ASSERT_THAT(tsl::WriteStringToFile(tsl::Env::Default(), hlo_path, hlo_string),
              absl_testing::IsOk());

  HloModuleConfigProto config_proto;
  config_proto.mutable_debug_options()->add_xla_disable_hlo_passes(
      "priority-fusion");
  config_proto.mutable_debug_options()->add_xla_disable_hlo_passes(
      "multi_output_fusion");
  std::string config_path = tsl::io::JoinPath(tmp_dir, "config.txtpb");
  ASSERT_THAT(
      tsl::WriteTextProto(tsl::Env::Default(), config_path, config_proto),
      absl_testing::IsOk());

  ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                       GetGpuTargetConfig());
  std::string target_config_path =
      tsl::io::JoinPath(tmp_dir, "gpu_target_config_2.txtpb");
  ASSERT_THAT(tsl::WriteTextProto(tsl::Env::Default(), target_config_path,
                                  target_config.ToProto()),
              absl_testing::IsOk());

  XlaCompileOptions options;
  options.module_path = hlo_path;
  options.module_config_path = config_path;
  options.platform = "gpu";
  options.gpu_options.gpu_target_config_path = target_config_path;
  options.result_output_file = tsl::io::JoinPath(tmp_dir, "result_disabled.pb");

  ASSERT_THAT(XlaCompileMain(options), absl_testing::IsOk());

  std::string result_str;
  ASSERT_THAT(tsl::ReadFileToString(tsl::Env::Default(),
                                    options.result_output_file, &result_str),
              absl_testing::IsOk());
  CompilationResult result;
  ASSERT_TRUE(result.ParseFromString(result_str));
  ASSERT_TRUE(result.has_hlo_module());

  ASSERT_OK_AND_ASSIGN(
      ProgramShape shape,
      ProgramShape::FromProto(result.hlo_module().host_program_shape()));
  HloModuleConfig config(shape);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> out_module,
                       HloModule::CreateFromProto(result.hlo_module(), config));
  const HloInstruction* root =
      out_module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCopy);
}

constexpr absl::string_view kAllReduceAcross16Partitions = R"hlo(
    HloModule module, num_partitions=16

    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }

    ENTRY entry_computation {
      p = f32[1024] parameter(0)
      ROOT ar = f32[1024] all-reduce(p), channel_id=1,
        replica_groups={{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}},
        use_global_device_ids=true, to_apply=add
    })hlo";

absl::StatusOr<std::string> CompileAllReduceAcross16Partitions(
    std::optional<GpuTopology> gpu_topology, CompilationResult& result) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(kAllReduceAcross16Partitions));
  ABSL_ASSIGN_OR_RETURN(gpu::GpuTargetConfig target_config, GetGpuTargetConfig());
  return CompileExecutable(std::move(module), BackendType::kGpu, target_config,
                           /*cpu_target_config=*/std::nullopt,
                           /*num_partitions=*/16, /*num_replicas=*/1, result,
                           /*target_platform_version=*/"",
                           /*use_attached_device=*/false,
                           /*cpu_sanitizer_options=*/{},
                           std::move(gpu_topology));
}

class GpuTopologyCompileTest : public testing::TestWithParam<std::string> {};

TEST_P(GpuTopologyCompileTest, CompilesMultiHostAllReduceWithoutDevice) {
  std::optional<GpuTopology> gpu_topology;
  if (!GetParam().empty()) {
    ASSERT_OK_AND_ASSIGN(gpu_topology, ParseGpuTopology(GetParam()));
  }
  CompilationResult result;
  ASSERT_THAT(CompileAllReduceAcross16Partitions(gpu_topology, result),
              absl_testing::IsOkAndHolds(Not(IsEmpty())));
  ASSERT_TRUE(result.has_hlo_module()) << result.DebugString();
  bool has_all_reduce = false;
  for (const HloComputationProto& computation :
       result.hlo_module().computations()) {
    for (const HloInstructionProto& instruction : computation.instructions()) {
      has_all_reduce |= absl::StartsWith(instruction.opcode(), "all-reduce");
    }
  }
  EXPECT_TRUE(has_all_reduce) << result.hlo_module().DebugString();
}

INSTANTIATE_TEST_SUITE_P(GpuTopology, GpuTopologyCompileTest,
                         testing::Values("", "1x1x16", "1x2x8", "2x1x8",
                                         "1x4x4"));

TEST(GpuTopologyCompileErrorTest, RejectsTopologyWithOtherDeviceCount) {
  // 8 devices for a module that runs on 16.
  ASSERT_OK_AND_ASSIGN(GpuTopology gpu_topology, ParseGpuTopology("1x2x4"));
  CompilationResult result;
  EXPECT_THAT(CompileAllReduceAcross16Partitions(gpu_topology, result),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     testing::HasSubstr("runs on 16 devices")));
}

TEST(GpuTopologyCompileErrorTest, RejectsTopologyWithoutTargetConfig) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(kAllReduceAcross16Partitions));
  ASSERT_OK_AND_ASSIGN(GpuTopology gpu_topology, ParseGpuTopology("1x2x8"));
  CompilationResult result;
  EXPECT_THAT(
      CompileExecutable(std::move(module), BackendType::kGpu,
                        /*gpu_target_config=*/std::nullopt,
                        /*cpu_target_config=*/std::nullopt,
                        /*num_partitions=*/16, /*num_replicas=*/1, result,
                        /*target_platform_version=*/"",
                        /*use_attached_device=*/false,
                        /*cpu_sanitizer_options=*/{}, gpu_topology),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

absl::StatusOr<std::string> CompileAllReduceAcross16PartitionsForPlatform(
    GpuTopology gpu_topology, absl::string_view target_platform_version,
    CompilationResult& result) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(kAllReduceAcross16Partitions));
  return CompileExecutable(std::move(module), BackendType::kGpu,
                           /*gpu_target_config=*/std::nullopt,
                           /*cpu_target_config=*/std::nullopt,
                           /*num_partitions=*/16, /*num_replicas=*/1, result,
                           target_platform_version,
                           /*use_attached_device=*/false,
                           /*cpu_sanitizer_options=*/{},
                           std::move(gpu_topology));
}

TEST(GpuTopologyPlatformTest, TakesPlatformFromTargetPlatformVersion) {
  if (PlatformUtil::CanonicalPlatformName("gpu").value_or("") != "cuda") {
    GTEST_SKIP() << "The platform names used here are CUDA GPUs.";
  }
  CompilationResult result;
  EXPECT_THAT(CompileAllReduceAcross16PartitionsForPlatform(
                  GpuTopology(/*platform_version=*/"", /*num_partitions=*/1,
                              /*num_hosts_per_partition=*/2,
                              /*num_devices_per_host=*/8),
                  "h100", result),
              absl_testing::IsOkAndHolds(Not(IsEmpty())));
}

TEST(GpuTopologyPlatformTest, KeepsTopologyNamingSamePlatform) {
  if (PlatformUtil::CanonicalPlatformName("gpu").value_or("") != "cuda") {
    GTEST_SKIP() << "The platform names used here are CUDA GPUs.";
  }
  ASSERT_OK_AND_ASSIGN(GpuTopology gpu_topology,
                       ParseGpuTopology("h100:1x2x8"));
  CompilationResult result;
  EXPECT_THAT(CompileAllReduceAcross16PartitionsForPlatform(
                  gpu_topology, "nvidia_h100", result),
              absl_testing::IsOkAndHolds(Not(IsEmpty())));
}

TEST(GpuTopologyCompileErrorTest, RejectsTopologyForOtherPlatform) {
  ASSERT_OK_AND_ASSIGN(GpuTopology gpu_topology,
                       ParseGpuTopology("b200:1x2x8"));
  CompilationResult result;
  EXPECT_THAT(CompileAllReduceAcross16PartitionsForPlatform(gpu_topology,
                                                            "h100", result),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     testing::HasSubstr("platform 'b200'")));
}

class XlaCompileMainGpuTopologyTest : public testing::Test {
 protected:
  void SetUp() override {
    std::string tmp_dir = tsl::testing::TmpDir();
    options_.module_path = tsl::io::JoinPath(tmp_dir, "multi_host.hlo");
    ASSERT_THAT(
        tsl::WriteStringToFile(tsl::Env::Default(), options_.module_path,
                               kAllReduceAcross16Partitions),
        absl_testing::IsOk());
    options_.platform = "gpu";
    options_.num_partitions = 16;
    options_.output_file = tsl::io::JoinPath(tmp_dir, "multi_host.executable");
    options_.result_output_file =
        tsl::io::JoinPath(tmp_dir, "multi_host_result.pb");
  }

  void UseTargetConfigFile() {
    ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                         GetGpuTargetConfig());
    options_.gpu_options.gpu_target_config_path = tsl::io::JoinPath(
        tsl::testing::TmpDir(), "multi_host_target_config.txtpb");
    ASSERT_THAT(tsl::WriteTextProto(tsl::Env::Default(),
                                    options_.gpu_options.gpu_target_config_path,
                                    target_config.ToProto()),
                absl_testing::IsOk());
  }

  void ExpectExecutableWritten() {
    std::string executable;
    ASSERT_THAT(tsl::ReadFileToString(tsl::Env::Default(), options_.output_file,
                                      &executable),
                absl_testing::IsOk());
    EXPECT_THAT(executable, Not(IsEmpty()));
  }

  XlaCompileOptions options_;
};

TEST_F(XlaCompileMainGpuTopologyTest, AcceptsInlineSpec) {
  UseTargetConfigFile();
  options_.gpu_options.gpu_topology = "1x2x8";
  ASSERT_THAT(XlaCompileMain(options_), absl_testing::IsOk());
  ExpectExecutableWritten();
}

TEST_F(XlaCompileMainGpuTopologyTest, AcceptsTopologyFile) {
  UseTargetConfigFile();
  options_.gpu_options.gpu_topology =
      tsl::io::JoinPath(tsl::testing::TmpDir(), "multi_host_topology.txtpb");
  ASSERT_THAT(tsl::WriteTextProto(tsl::Env::Default(),
                                  options_.gpu_options.gpu_topology,
                                  GpuTopology(/*platform_version=*/"",
                                              /*num_partitions=*/2,
                                              /*num_hosts_per_partition=*/1,
                                              /*num_devices_per_host=*/8)
                                      .ToProto()),
              absl_testing::IsOk());
  ASSERT_THAT(XlaCompileMain(options_), absl_testing::IsOk());
  ExpectExecutableWritten();
}

TEST_F(XlaCompileMainGpuTopologyTest, TakesPlatformFromTargetPlatformVersion) {
  if (PlatformUtil::CanonicalPlatformName("gpu").value_or("") != "cuda") {
    GTEST_SKIP() << "The platform names used here are CUDA GPUs.";
  }
  options_.gpu_options.gpu_topology = "1x2x8";
  options_.gpu_options.target_platform_version = "h100";
  ASSERT_THAT(XlaCompileMain(options_), absl_testing::IsOk());
  ExpectExecutableWritten();
}

TEST_F(XlaCompileMainGpuTopologyTest, AcceptsSamePlatformSpelledDifferently) {
  if (PlatformUtil::CanonicalPlatformName("gpu").value_or("") != "cuda") {
    GTEST_SKIP() << "The platform names used here are CUDA GPUs.";
  }
  options_.gpu_options.gpu_topology = "h100:1x2x8";
  options_.gpu_options.target_platform_version = "nvidia_h100";
  ASSERT_THAT(XlaCompileMain(options_), absl_testing::IsOk());
  ExpectExecutableWritten();
}

TEST_F(XlaCompileMainGpuTopologyTest, RejectsDifferentTargetPlatformVersion) {
  options_.gpu_options.gpu_topology = "b200:1x2x8";
  options_.gpu_options.target_platform_version = "h100";
  EXPECT_THAT(XlaCompileMain(options_),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     testing::HasSubstr("platform 'b200'")));
}

}  // namespace
}  // namespace xla
