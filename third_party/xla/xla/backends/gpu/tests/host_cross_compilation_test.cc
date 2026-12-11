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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "riegeli/bytes/string_reader.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.pb.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.pb.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/backends/gpu/ffi/ffi.h"
#include "xla/backends/gpu/libraries/cub/cub_sort_test_utils.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/ffi/ffi.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/cuda/compiled_cuda_architectures.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/util/split_proto/split_proto_reader.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {
using ::absl_testing::StatusIs;

absl::StatusOr<std::unique_ptr<Compiler>> GetGpuCompiler() {
  ABSL_ASSIGN_OR_RETURN(std::string platform_name,
                   PlatformUtil::CanonicalPlatformName("gpu"));
  ABSL_ASSIGN_OR_RETURN(stream_executor::PlatformId platform_id,
                   PlatformUtil::GetPlatformIdFromCanonicalName(platform_name));
  return Compiler::GetForPlatform(platform_id);
}

absl::StatusOr<GpuModel> GetTestTargetGpuModel() {
  ABSL_ASSIGN_OR_RETURN(std::string platform_name,
                   PlatformUtil::CanonicalPlatformName("gpu"));
  if (platform_name == "cuda") {
    return GpuModel::A6000;
  }
  if (platform_name == "rocm") {
    return GpuModel::MI200;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unsupported GPU platform: ", platform_name));
}

absl::StatusOr<std::unique_ptr<HloModule>> GetHloModule() {
  constexpr absl::string_view hlo_text = {R"(
      HloModule m

      ENTRY test_computation {
        ROOT root = u32[] custom-call(),
          custom_call_target="__xla_test$$verify_cpu_target_machine_options",
          api_version=API_VERSION_TYPED_FFI
      }
    )"};
  auto hlo_module = std::make_unique<VerifiedHloModule>("m", HloModuleConfig(),
                                                        false, false, nullptr);
  ABSL_RETURN_IF_ERROR(hlo_module->ParseHloStringAndVerifyModule(hlo_text));
  return hlo_module;
}

static bool passes_cpu_target_machine_options_instantiate_called = false;

absl::Status VerifyCpuTargetMachineOptionsInstantiate(
    const xla::cpu::TargetMachineOptions* opts) {
  passes_cpu_target_machine_options_instantiate_called = true;
  if (opts == nullptr) {
    return absl::InvalidArgumentError(
        "No CPU target machine options passed in.");
  }
  if (opts->triple() != "test-triple") {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected triple to be test-triple, but got ", opts->triple()));
  }
  if (opts->cpu() != "test-cpu") {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected cpu to be test-cpu, but got ", opts->cpu()));
  }
  return absl::OkStatus();
}

// Execute stage is required for CustomCallThunk, so we do an empty one.
absl::Status VerifyCpuTargetMachineOptionsExecute(
    ffi::Result<ffi::BufferR0<U32>> output) {
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kVerifyCpuTargetMachineOptionsExecute,
                       VerifyCpuTargetMachineOptionsExecute,
                       ffi::Ffi::Bind().Ret<ffi::BufferR0<U32>>());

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

// We have 4 versions to test:
// 1. Compile
// 1a. TargetMachineOptions passed in CompileOptions
// 1b. TargetMachineOptions passed in GpuTopology
// 2. CompileAheadOfTime
// 2a. TargetMachineOptions passed in AotCompilationOptions.gpu_topology
// 3. CompileAheadOfTime with xla_gpu_experimental_aot_compiled_thunks=false aka
//    LegacyCompileAheadOfTime
// 3a. TargetMachineOptions passed in AotCompilationOptions.gpu_topology
//
// We also test whether passing invalid TargetMachineOptions fails compilation
// to mak sure the FFI handlers are actually getting called.

TEST(HostCrossCompilationTest,
     CompileCallConsidersTargetMachineOptionsInCompileOptions) {
  passes_cpu_target_machine_options_instantiate_called = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module, GetHloModule());

  ASSERT_OK_AND_ASSIGN(GpuModel gpu_model, GetTestTargetGpuModel());

  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      GetGpuTargetConfig(gpu_model));
  ASSERT_OK_AND_ASSIGN(
      gpu::GpuTargetConfig gpu_target_config,
      gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));

  Compiler::CompileOptions options;
  options.gpu_topology = GetSingleDeviceGpuTopology("gpu", gpu_target_config);
  options.cpu_target_config =
      Compiler::CpuTargetConfig{cpu::TargetMachineOptions{
          /*triple=*/"test-triple",
          /*cpu=*/"test-cpu",
          /*features=*/"",
      }};

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());
  EXPECT_OK(compiler->Compile(std::move(hlo_module), /*stream_exec=*/{nullptr},
                              options));
  EXPECT_TRUE(passes_cpu_target_machine_options_instantiate_called);
}

TEST(HostCrossCompilationTest,
     CompileCallReturnsErrorIfTargetMachineOptionsIsInvalid) {
  passes_cpu_target_machine_options_instantiate_called = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module, GetHloModule());

  ASSERT_OK_AND_ASSIGN(GpuModel gpu_model, GetTestTargetGpuModel());

  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      GetGpuTargetConfig(gpu_model));
  ASSERT_OK_AND_ASSIGN(
      gpu::GpuTargetConfig gpu_target_config,
      gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));

  Compiler::CompileOptions options;
  options.gpu_topology = GetSingleDeviceGpuTopology("gpu", gpu_target_config);
  options.cpu_target_config =
      Compiler::CpuTargetConfig{cpu::TargetMachineOptions{
          /*triple=*/"some-invalid-triple",
          /*cpu=*/"test-cpu",
          /*features=*/"",
      }};

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());
  EXPECT_THAT(compiler->Compile(std::move(hlo_module),
                                /*stream_exec=*/{nullptr}, options),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(passes_cpu_target_machine_options_instantiate_called);
}

TEST(HostCrossCompilationTest,
     CompileCallConsidersTargetMachineOptionsInGpuTopology) {
  passes_cpu_target_machine_options_instantiate_called = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module, GetHloModule());

  ASSERT_OK_AND_ASSIGN(GpuModel gpu_model, GetTestTargetGpuModel());

  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      GetGpuTargetConfig(gpu_model));
  ASSERT_OK_AND_ASSIGN(
      gpu::GpuTargetConfig gpu_target_config,
      gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));

  Compiler::CompileOptions options;
  options.gpu_topology =
      GetSingleDeviceGpuTopology("gpu", gpu_target_config,
                                 cpu::TargetMachineOptions{
                                     /*triple=*/"test-triple",
                                     /*cpu=*/"test-cpu",
                                     /*features=*/"",
                                 });

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());
  EXPECT_OK(compiler->Compile(std::move(hlo_module), /*stream_exec=*/{nullptr},
                              options));
  EXPECT_TRUE(passes_cpu_target_machine_options_instantiate_called);
}

TEST(HostCrossCompilationTest,
     LegacyCompileAheadOfTimeCallConsidersTargetMachineOptionsInGpuTopology) {
  passes_cpu_target_machine_options_instantiate_called = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module, GetHloModule());

  ASSERT_OK_AND_ASSIGN(GpuModel gpu_model, GetTestTargetGpuModel());

  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      GetGpuTargetConfig(gpu_model));
  ASSERT_OK_AND_ASSIGN(
      gpu::GpuTargetConfig gpu_target_config,
      gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());
  AotCompilationOptions options(compiler->PlatformId());
  options.set_gpu_topology(
      GetSingleDeviceGpuTopology("gpu", gpu_target_config,
                                 cpu::TargetMachineOptions{
                                     /*triple=*/"test-triple",
                                     /*cpu=*/"test-cpu",
                                     /*features=*/"",
                                 }));

  EXPECT_OK(compiler->CompileAheadOfTime(std::move(hlo_module), options));
  EXPECT_TRUE(passes_cpu_target_machine_options_instantiate_called);
}

TEST(HostCrossCompilationTest,
     LegacyCompileAheadOfTimeReturnsErrorIfTargetMachineOptionsIsInvalid) {
  passes_cpu_target_machine_options_instantiate_called = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module, GetHloModule());

  ASSERT_OK_AND_ASSIGN(GpuModel gpu_model, GetTestTargetGpuModel());

  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      GetGpuTargetConfig(gpu_model));
  ASSERT_OK_AND_ASSIGN(
      gpu::GpuTargetConfig gpu_target_config,
      gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());
  AotCompilationOptions options(compiler->PlatformId());
  options.set_gpu_topology(
      GetSingleDeviceGpuTopology("gpu", gpu_target_config,
                                 cpu::TargetMachineOptions{
                                     /*triple=*/"some-invalid-triple",
                                     /*cpu=*/"test-cpu",
                                     /*features=*/"",
                                 }));

  EXPECT_THAT(compiler->CompileAheadOfTime(std::move(hlo_module), options),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(passes_cpu_target_machine_options_instantiate_called);
}

TEST(HostCrossCompilationTest,
     CompileAheadOfTimeCallConsidersTargetMachineOptionsInGpuTopology) {
  passes_cpu_target_machine_options_instantiate_called = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module, GetHloModule());

  ASSERT_OK_AND_ASSIGN(GpuModel gpu_model, GetTestTargetGpuModel());

  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      GetGpuTargetConfig(gpu_model));
  ASSERT_OK_AND_ASSIGN(
      gpu::GpuTargetConfig gpu_target_config,
      gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());
  AotCompilationOptions options(compiler->PlatformId());
  options.set_gpu_topology(
      GetSingleDeviceGpuTopology("gpu", gpu_target_config,
                                 cpu::TargetMachineOptions{
                                     /*triple=*/"test-triple",
                                     /*cpu=*/"test-cpu",
                                     /*features=*/"",
                                 }));

  EXPECT_OK(compiler->CompileAheadOfTime(std::move(hlo_module), options));
  EXPECT_TRUE(passes_cpu_target_machine_options_instantiate_called);
}

TEST(HostCrossCompilationTest,
     CompileAheadOfTimeCallReturnsErrorIfTargetMachineOptionsIsInvalid) {
  passes_cpu_target_machine_options_instantiate_called = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module, GetHloModule());

  ASSERT_OK_AND_ASSIGN(GpuModel gpu_model, GetTestTargetGpuModel());

  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      GetGpuTargetConfig(gpu_model));
  ASSERT_OK_AND_ASSIGN(
      gpu::GpuTargetConfig gpu_target_config,
      gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());
  AotCompilationOptions options(compiler->PlatformId());
  options.set_gpu_topology(
      GetSingleDeviceGpuTopology("gpu", gpu_target_config,
                                 cpu::TargetMachineOptions{
                                     /*triple=*/"some-invalid-triple",
                                     /*cpu=*/"test-cpu",
                                     /*features=*/"",
                                 }));

  EXPECT_THAT(compiler->CompileAheadOfTime(std::move(hlo_module), options),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(passes_cpu_target_machine_options_instantiate_called);
}

absl::StatusOr<std::unique_ptr<HloModule>> ParseTestModule(
    absl::string_view hlo_text) {
  auto hlo_module = std::make_unique<VerifiedHloModule>("m", HloModuleConfig(),
                                                        false, false, nullptr);
  ABSL_RETURN_IF_ERROR(hlo_module->ParseHloStringAndVerifyModule(hlo_text));
  return hlo_module;
}

struct CubSortCrossCompileTarget {
  std::string name;
  GpuModel gpu_model;
};

struct ResolvedCubSortTarget {
  std::optional<gpu::GpuTargetConfig> gpu_target_config;
  std::string skip_reason;
};

class HostCrossCompilationCubSortTest
    : public ::testing::TestWithParam<CubSortCrossCompileTarget> {
 protected:
  absl::StatusOr<ResolvedCubSortTarget> ResolveTarget(
      bool cuda_only = false) const {
    ABSL_ASSIGN_OR_RETURN(std::string platform_name,
                     PlatformUtil::CanonicalPlatformName("gpu"));
    if (cuda_only && platform_name != "cuda") {
      return ResolvedCubSortTarget{
          /*gpu_target_config=*/std::nullopt,
          /*skip_reason=*/"Embedded CUDA CUB sort thunks are CUDA-only."};
    }
    ABSL_ASSIGN_OR_RETURN(
        stream_executor::GpuTargetConfigProto gpu_target_config_proto,
        GetGpuTargetConfig(GetParam().gpu_model));
    ABSL_ASSIGN_OR_RETURN(gpu::GpuTargetConfig gpu_target_config,
                     gpu::GpuTargetConfig::FromProto(gpu_target_config_proto));
    const stream_executor::GpuComputeCapability& gpu_cc =
        gpu_target_config.device_description.gpu_compute_capability();
    if (platform_name == "cuda") {
      if (!gpu_cc.IsCuda()) {
        return ResolvedCubSortTarget{
            /*gpu_target_config=*/std::nullopt,
            absl::StrCat("Target ", GetParam().name,
                         " is not compatible with platform cuda.")};
      }
      if (stream_executor::cuda::CompiledCudaArchitectures().empty()) {
        return absl::FailedPreconditionError(
            "CompiledCudaArchitectures() is empty on CUDA platform.");
      }
      if (!IsCubSortTargetCompiled(*gpu_cc.cuda_compute_capability())) {
        return ResolvedCubSortTarget{
            /*gpu_target_config=*/std::nullopt,
            absl::StrCat("Build is not configured to compile CUDA kernels for ",
                         GetParam().name, " (",
                         gpu_cc.cuda_compute_capability()->ToString(), ").")};
      }
    } else if (platform_name == "rocm") {
      if (!gpu_cc.IsRocm()) {
        return ResolvedCubSortTarget{
            /*gpu_target_config=*/std::nullopt,
            absl::StrCat("Target ", GetParam().name,
                         " is not compatible with platform rocm.")};
      }
    } else {
      return absl::FailedPreconditionError(
          absl::StrCat("Unsupported GPU platform: ", platform_name));
    }
    return ResolvedCubSortTarget{std::move(gpu_target_config),
                                 /*skip_reason=*/""};
  }
};

TEST_P(HostCrossCompilationCubSortTest,
       CubSortKeysCustomCallSupportsCrossCompilation) {
  ASSERT_OK_AND_ASSIGN(ResolvedCubSortTarget target, ResolveTarget());
  if (!target.gpu_target_config.has_value()) {
    GTEST_SKIP() << target.skip_reason;
  }

  constexpr absl::string_view kHloText = R"hlo(
      HloModule m

      ENTRY main {
        %keys = f32[1024]{0} parameter(0)
        %sort = (f32[1024]{0}, u8[10240]{0}) custom-call(%keys),
            custom_call_target="xla.gpu.ext.cub_sort_keys",
            api_version=API_VERSION_TYPED_FFI,
            backend_config={descending = false, batch_size = 1 : i64}
        ROOT %gte = f32[1024]{0} get-tuple-element(%sort), index=0
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> compile_module,
                       ParseTestModule(kHloText));
  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology("gpu", *target.gpu_target_config);
  EXPECT_OK(compiler->Compile(std::move(compile_module),
                              /*stream_exec=*/{nullptr}, compile_options));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> aot_module,
                       ParseTestModule(kHloText));
  AotCompilationOptions aot_options(compiler->PlatformId());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("gpu", *target.gpu_target_config));
  EXPECT_OK(compiler->CompileAheadOfTime(std::move(aot_module), aot_options));
}

TEST_P(HostCrossCompilationCubSortTest,
       CubSortPairsCustomCallSupportsCrossCompilation) {
  ASSERT_OK_AND_ASSIGN(ResolvedCubSortTarget target, ResolveTarget());
  if (!target.gpu_target_config.has_value()) {
    GTEST_SKIP() << target.skip_reason;
  }

  constexpr absl::string_view kHloText = R"hlo(
      HloModule m

      ENTRY main {
        %keys = f32[1024]{0} parameter(0)
        %values = u32[1024]{0} parameter(1)
        ROOT %sort = (f32[1024]{0}, u32[1024]{0}, u8[20480]{0})
            custom-call(%keys, %values),
            custom_call_target="xla.gpu.ext.cub_sort_pairs",
            api_version=API_VERSION_TYPED_FFI,
            backend_config={descending = false, batch_size = 1 : i64}
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseTestModule(kHloText));
  AotCompilationOptions aot_options(compiler->PlatformId());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("gpu", *target.gpu_target_config));
  EXPECT_OK(compiler->CompileAheadOfTime(std::move(hlo_module), aot_options));
}

struct CubSortThunkCounts {
  int custom_kernels = 0;
  int segmented_custom_kernels = 0;
  int custom_calls = 0;
};

void AccumulateCubSortThunkCounts(const ThunkProto& thunk,
                                  CubSortThunkCounts& counts) {
  if (thunk.has_custom_kernel_thunk()) {
    const CustomKernelProto& custom_kernel =
        thunk.custom_kernel_thunk().custom_kernel();
    const std::string& name = custom_kernel.spec().name();
    if (absl::StartsWith(name, "cub_sort_")) {
      ++counts.custom_kernels;
      if (absl::StartsWith(name, "cub_sort_segmented_")) {
        ++counts.segmented_custom_kernels;
      }
    }
  } else if (thunk.has_custom_call_thunk()) {
    if (absl::StrContains(thunk.custom_call_thunk().target_name(),
                          "cub_sort")) {
      ++counts.custom_calls;
    }
  } else if (thunk.has_sequential_thunk()) {
    for (const ThunkProto& nested_thunk : thunk.sequential_thunk().thunks()) {
      AccumulateCubSortThunkCounts(nested_thunk, counts);
    }
  }
}

absl::StatusOr<CubSortThunkCounts> CountCubSortThunks(
    const CompiledModule& compiled_module) {
  ABSL_ASSIGN_OR_RETURN(std::string serialized, compiled_module.SerializeAsString());
  GpuExecutableProto exec_proto;
  ABSL_RETURN_IF_ERROR(ReadSplitProto(
      std::make_unique<riegeli::StringReader<>>(serialized), exec_proto));
  CubSortThunkCounts counts;
  for (const ThunkProto& thunk : exec_proto.thunks()) {
    AccumulateCubSortThunkCounts(thunk, counts);
  }
  return counts;
}

TEST_P(HostCrossCompilationCubSortTest,
       EndToEndDevicelessCubRadixSortCrossCompilation) {
  ASSERT_OK_AND_ASSIGN(ResolvedCubSortTarget target,
                       ResolveTarget(/*cuda_only=*/true));
  if (!target.gpu_target_config.has_value()) {
    GTEST_SKIP() << target.skip_reason;
  }

  constexpr absl::string_view kSortPairsHlo = R"hlo(
      HloModule m

      compare {
        %lhs_key = f32[] parameter(0)
        %rhs_key = f32[] parameter(1)
        %lhs_val = s32[] parameter(2)
        %rhs_val = s32[] parameter(3)
        ROOT %lt = pred[] compare(%lhs_key, %rhs_key), direction=LT
      }

      ENTRY main {
        %keys = f32[65536] parameter(0)
        %values = s32[65536] parameter(1)
        ROOT %sorted = (f32[65536], s32[65536]) sort(%keys, %values),
            dimensions={0}, to_apply=compare
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseTestModule(kSortPairsHlo));
  AotCompilationOptions aot_options(compiler->PlatformId());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("gpu", *target.gpu_target_config));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> compiled_modules,
      compiler->CompileAheadOfTime(std::move(hlo_module), aot_options));
  ASSERT_FALSE(compiled_modules.empty());
  ASSERT_NE(compiled_modules.front()->optimized_module(), nullptr);
  EXPECT_TRUE(absl::StrContains(
      compiled_modules.front()->optimized_module()->ToString(),
      "xla.gpu.ext.cub_sort_pairs"));

  // Verify the AOT-compiled GpuExecutableProto lowers CUDA CUB sort to
  // embedded CustomKernelThunks rather than runtime CustomCallThunks.
  ASSERT_OK_AND_ASSIGN(const CubSortThunkCounts counts,
                       CountCubSortThunks(*compiled_modules.front()));
  EXPECT_GT(counts.custom_kernels, 0);
  EXPECT_EQ(counts.custom_calls, 0);
}

TEST_P(HostCrossCompilationCubSortTest,
       EndToEndDevicelessBatchedUntabulatedCubSortCrossCompilation) {
  ASSERT_OK_AND_ASSIGN(ResolvedCubSortTarget target,
                       ResolveTarget(/*cuda_only=*/true));
  if (!target.gpu_target_config.has_value()) {
    GTEST_SKIP() << target.skip_reason;
  }

  constexpr absl::string_view kBatchedSortHlo = R"hlo(
      HloModule m

      compare {
        %lhs_key = f32[] parameter(0)
        %rhs_key = f32[] parameter(1)
        %lhs_val = s32[] parameter(2)
        %rhs_val = s32[] parameter(3)
        ROOT %gt = pred[] compare(%lhs_key, %rhs_key), direction=GT
      }

      ENTRY main {
        %keys = f32[160,10000] parameter(0)
        %values = s32[160,10000] parameter(1)
        ROOT %sorted = (f32[160,10000], s32[160,10000]) sort(%keys, %values),
            dimensions={1}, to_apply=compare
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler, GetGpuCompiler());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseTestModule(kBatchedSortHlo));

  AotCompilationOptions aot_options(compiler->PlatformId());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("gpu", *target.gpu_target_config));
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> compiled_modules,
      compiler->CompileAheadOfTime(std::move(hlo_module), aot_options));
  ASSERT_FALSE(compiled_modules.empty());
  ASSERT_OK_AND_ASSIGN(const CubSortThunkCounts counts,
                       CountCubSortThunks(*compiled_modules.front()));
  EXPECT_GT(counts.segmented_custom_kernels, 0);
  EXPECT_EQ(counts.custom_calls, 0);
}

INSTANTIATE_TEST_SUITE_P(
    GpuModels, HostCrossCompilationCubSortTest,
    ::testing::Values(CubSortCrossCompileTarget{"A6000", GpuModel::A6000},
                      CubSortCrossCompileTarget{"A100_SXM_40",
                                                GpuModel::A100_SXM_40},
                      CubSortCrossCompileTarget{"H100_SXM", GpuModel::H100_SXM},
                      CubSortCrossCompileTarget{"B200", GpuModel::B200},
                      CubSortCrossCompileTarget{"GB300", GpuModel::GB300},
                      CubSortCrossCompileTarget{"MI200", GpuModel::MI200}),
    [](const ::testing::TestParamInfo<CubSortCrossCompileTarget>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace xla::gpu
