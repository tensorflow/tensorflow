/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/core/autotuner/fission_backend.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/time.h"
#include "xla/autotune_results.pb.h"
#include "xla/autotuning.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#if GOOGLE_CUDA
#include "xla/backends/gpu/core/autotuner/cublaslt.h"
#elif TENSORFLOW_USE_ROCM
#include "xla/backends/gpu/core/autotuner/hipblaslt.h"
#endif
#include "xla/backends/gpu/core/autotuner/gpu_codegen_backend.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/transforms/dot_algorithm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/gemm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/scaled_dot_rewriter.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

namespace {

using absl_testing::IsOk;
using absl_testing::IsOkAndHolds;
using absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::testing::SizeIs;

// Returns the default platform.
se::Platform* GetDefaultPlatform() {
  absl::StatusOr<se::Platform*> platform = PlatformUtil::GetDefaultPlatform();
  CHECK_OK(platform.status());
  return *platform;
}

// Returns the compiler registered for `platform`.
std::unique_ptr<Compiler> GetCompilerForPlatform(se::Platform* platform) {
  absl::StatusOr<std::unique_ptr<Compiler>> compiler =
      Compiler::GetForPlatform(platform->id());
  CHECK_OK(compiler.status());
  return *std::move(compiler);
}

// Returns the first device executor of `platform`.
se::StreamExecutor* GetStreamExecutor(se::Platform* platform) {
  absl::StatusOr<se::StreamExecutor*> stream_executor =
      platform->ExecutorForDevice(0);
  CHECK_OK(stream_executor.status());
  return *stream_executor;
}

const char kTritonFusionHlo[] = R"(
  HloModule module

  computation {
    p0 = bf16[1024,1024]{1,0} parameter(0)
    convert0 = f32[1024,1024]{1,0} convert(p0)
    p1 = s8[1024,1024]{1,0} parameter(1)
    convert1 = f32[1024,1024]{1,0} convert(p1)
    ROOT dot = f32[1024,1024]{1,0} dot(convert0, convert1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }

  ENTRY main {
    p0 = bf16[1024,1024]{1,0} parameter(0)
    p1 = s8[1024,1024]{1,0} parameter(1)
    ROOT fusion = f32[1024,1024]{1,0} fusion(p0, p1),
      kind=kCustom, calls=computation,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })";

const char kF8TritonFusionHlo[] = R"(
HloModule o

gemm_fusion {
  p0 = f8e4m3fn[64,6144]{1,0} parameter(0)
  p1 = f8e4m3fn[64,6144]{1,0} parameter(1)
  ROOT %dot.0 = f32[64,64]{1,0} dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={1}
}

ENTRY main {
  p0 = f8e4m3fn[64,6144]{1,0} parameter(0)
  p1 = f8e4m3fn[64,6144]{1,0} parameter(1)
  ROOT %dot.0 = f32[64,64]{1,0} fusion(p0, p1), kind=kCustom, calls=gemm_fusion, backend_config={"operation_queue_id":"0","fusion_backend_config":{"kind":"__triton_gemm"},"force_earliest_schedule":false}
})";

const char kScaledDotFusionHlo[] = R"(
HloModule module

fusion_computation {
  p0 = f32[1024,1024] parameter(0)
  p1 = f32[1024,1024] parameter(1)
  p0_scale = f32[1024,8] parameter(2)
  p1_scale = f32[8,1024] parameter(3)
  ROOT r = f32[1024,1024] scaled-dot(p0, p1, p0_scale, p1_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY e {
  p0 = f32[1024,1024] parameter(0)
  p1 = f32[1024,1024] parameter(1)
  p0_scale = f32[1024,8] parameter(2)
  p1_scale = f32[8,1024] parameter(3)
  ROOT r = f32[1024,1024] fusion(p0, p1, p0_scale, p1_scale),
    kind=kCustom, calls=fusion_computation
})";

const char kUnsupportedFusionHlo[] = R"(
  HloModule module
  computation {
    p0 = bf16[1024,1024]{1,0} parameter(0)
    convert0 = f32[1024,1024]{1,0} convert(p0)
    p1 = s8[1024,1024]{1,0} parameter(1)
    convert1 = f32[1024,1024]{1,0} convert(p1)
    ROOT add = f32[1024,1024]{1,0} add(convert0, convert1)
  }

  ENTRY main {
    p0 = bf16[1024,1024]{1,0} parameter(0)
    p1 = s8[1024,1024]{1,0} parameter(1)
    ROOT fusion = f32[1024,1024]{1,0} fusion(p0, p1),
      kind=kCustom, calls=computation
  })";

const char kPureDotFusionHlo[] = R"(
  HloModule module
  computation {
    p0 = f32[1024,1024]{1,0} parameter(0)
    p1 = f32[1024,1024]{1,0} parameter(1)
    ROOT dot = f32[1024,1024]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }
  ENTRY main {
    p0 = f32[1024,1024]{1,0} parameter(0)
    p1 = f32[1024,1024]{1,0} parameter(1)
    ROOT fusion = f32[1024,1024]{1,0} fusion(p0, p1),
      kind=kCustom, calls=computation,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })";

const char kEpilogueFusionHlo[] = R"(
  HloModule module
  computation {
    p0 = f32[1024,1024]{1,0} parameter(0)
    p1 = f32[1024,1024]{1,0} parameter(1)
    p2 = f32[1024,1024]{1,0} parameter(2)
    dot = f32[1024,1024]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    exp = f32[1024,1024]{1,0} exponential(dot)
    ROOT add = f32[1024,1024]{1,0} add(exp, p2)
  }
  ENTRY main {
    p0 = f32[1024,1024]{1,0} parameter(0)
    p1 = f32[1024,1024]{1,0} parameter(1)
    p2 = f32[1024,1024]{1,0} parameter(2)
    ROOT fusion = f32[1024,1024]{1,0} fusion(p0, p1, p2),
      kind=kCustom, calls=computation,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })";

const char kPrologueAndEpilogueFusionHlo[] = R"(
  HloModule module
  computation {
    p0 = bf16[1024,1024]{1,0} parameter(0)
    c0 = f32[1024,1024]{1,0} convert(p0)
    neg0 = f32[1024,1024]{1,0} negate(c0)
    p1 = s8[1024,1024]{1,0} parameter(1)
    c1 = f32[1024,1024]{1,0} convert(p1)
    neg1 = f32[1024,1024]{1,0} negate(c1)
    p2 = f32[1024,1024]{1,0} parameter(2)
    dot = f32[1024,1024]{1,0} dot(neg0, neg1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    exp = f32[1024,1024]{1,0} exponential(dot)
    ROOT add = f32[1024,1024]{1,0} add(exp, p2)
  }
  ENTRY main {
    p0 = bf16[1024,1024]{1,0} parameter(0)
    p1 = s8[1024,1024]{1,0} parameter(1)
    p2 = f32[1024,1024]{1,0} parameter(2)
    ROOT fusion = f32[1024,1024]{1,0} fusion(p0, p1, p2),
      kind=kCustom, calls=computation,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })";

std::unique_ptr<HloPassPipeline> GetCublasRewriterPipeline(
    const se::DeviceDescription& device_description) {
  auto pipeline = std::make_unique<HloPassPipeline>("fission_pipeline");
  pipeline->AddPass(std::make_unique<ScaledDotRewriter>());
  pipeline->AddPass(std::make_unique<DotAlgorithmRewriter>(
      device_description.gpu_compute_capability()));
  for (GemmRewriterOptions::DType dtype :
       {GemmRewriterOptions::DType::kFp8Only,
        GemmRewriterOptions::DType::kNonFp8Only}) {
    auto gemm_rewriter = std::make_unique<GemmRewriter>(
        device_description.gpu_compute_capability(),
        device_description.runtime_version(), GemmRewriterOptions{dtype});
    pipeline->AddPass(std::move(gemm_rewriter));
  }
  return pipeline;
}

std::unique_ptr<GpuCodegenBackend> CreateCublasLtBackend(
    se::StreamExecutor* stream_executor, const DebugOptions* debug_options,
    Compiler* compiler, const Compiler::GpuTargetConfig* target_config,
    SymbolicExprContextPool* symbolic_expr_context_pool) {
#if GOOGLE_CUDA
  return std::make_unique<CublasLtBackend>(stream_executor, debug_options,
                                           compiler, target_config,
                                           symbolic_expr_context_pool);
#elif TENSORFLOW_USE_ROCM
  return std::make_unique<HipblasLtBackend>(stream_executor, debug_options,
                                            compiler, target_config);
#endif
  LOG(FATAL) << "Neither CUDA nor ROCm is enabled.";
}

bool IsRocm(se::StreamExecutor* stream_executor) {
  return stream_executor->GetDeviceDescription()
      .gpu_compute_capability()
      .IsRocm();
}

struct FissionTestParams {
  std::string test_name;
  std::string hlo_string;
  // Factory function to create the rewriter pipeline.
  std::function<std::unique_ptr<HloPassPipeline>(
      const se::DeviceDescription& device_description)>
      pipeline_factory;
  // Factory function to create the underlying codegen backend.
  std::function<std::unique_ptr<GpuCodegenBackend>(
      se::StreamExecutor*, const DebugOptions*, Compiler*,
      const Compiler::GpuTargetConfig*, SymbolicExprContextPool*)>
      backend_factory;
  // Substrings expected to be in the module after ApplyConfig.
  std::function<std::vector<std::string>(
      const se::DeviceDescription& device_description)>
      expected_module_substrings_fn;
  std::string expected_backend_name;
};

class FissionTest : public HloHardwareIndependentTestBase,
                    public ::testing::WithParamInterface<FissionTestParams> {
 protected:
  DebugOptions debug_options_;
  se::Platform* platform_;
  se::StreamExecutor* stream_executor_;
  std::unique_ptr<Compiler> compiler_;
  Compiler::GpuTargetConfig target_config_;
  se::DeviceDescription device_description_;
  std::unique_ptr<HloPassPipeline> rewriter_pipeline_;
  SymbolicExprContextPool symbolic_expr_context_pool_ =
      CreateSymbolicExprContextPool();
  std::unique_ptr<GpuCodegenBackend> base_codegen_backend_;
  GpuAliasInfo alias_info_;
  std::unique_ptr<FissionBackend> fission_backend_;

  FissionTest()
      : debug_options_(
            HloHardwareIndependentTestBase::GetDebugOptionsForTest()),
        platform_(GetDefaultPlatform()),
        stream_executor_(GetStreamExecutor(platform_)),
        compiler_(GetCompilerForPlatform(platform_)),
        target_config_(stream_executor_),
        device_description_(stream_executor_->GetDeviceDescription()),
        rewriter_pipeline_(GetParam().pipeline_factory(device_description_)),
        base_codegen_backend_(GetParam().backend_factory(
            stream_executor_, &debug_options_, compiler_.get(), &target_config_,
            &symbolic_expr_context_pool_)),
        alias_info_(device_description_),
        fission_backend_(std::make_unique<FissionBackend>(
            &debug_options_, compiler_.get(), &target_config_,
            std::move(base_codegen_backend_), std::move(rewriter_pipeline_),
            &alias_info_, &symbolic_expr_context_pool_, stream_executor_)) {}
};

TEST_P(FissionTest, CanCreateFissionBackend) {
  const std::string& test_name = GetParam().test_name;
  if (IsRocm(stream_executor_) && test_name == "TritonFusion_CustomKernel") {
    GTEST_SKIP() << test_name << " is not supported on ROCm";
  }

  std::string expected_name = GetParam().expected_backend_name;
  if (IsRocm(stream_executor_) && expected_name == "CUBLASLT_FISSION") {
    expected_name = "HIPBLASLT_FISSION";
  }
  EXPECT_EQ(fission_backend_->name(), expected_name);
  EXPECT_FALSE(fission_backend_->CanProduceWrongResults());
}

TEST_P(FissionTest, GetSupportedConfigs) {
  const std::string& test_name = GetParam().test_name;
  if (IsRocm(stream_executor_)) {
    if (test_name == "TritonFusion_CustomKernel") {
      GTEST_SKIP() << test_name << " is not supported on ROCm";
    }
    if (test_name == "CublasFallbackForBf16Bf16F32Algorithm") {
      GTEST_SKIP() << test_name << " is not supported on ROCm";
    }
    // TODO: fix failing test
    if (test_name == "TritonFusion_CublasLt_F8") {
      GTEST_SKIP()
          << test_name
          << " hipblaslt returns 0 algorithms for this particular case";
    }
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().hlo_string));
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      fission_backend_->GetSupportedConfigs(
          (*module->entry_computation()->root_instruction()));
  // ROCm returns multiple algorithm configurations, so we check for at least 1.
  EXPECT_THAT(configs, IsOkAndHolds(testing::SizeIs(testing::Ge(1))));
}

TEST_P(FissionTest, EstimateConfigs) {
  if (IsRocm(stream_executor_)) {
    GTEST_SKIP() << "HipblasLtBackend does not support config estimates.";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().hlo_string));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(*fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  std::vector<const BackendConfig*> config_ptrs;
  config_ptrs.reserve(configs.size());
  for (const auto& config : configs) {
    config_ptrs.push_back(config.get());
  }
  EXPECT_THAT(fission_backend_->EstimateConfigs(*fusion, config_ptrs),
              IsOkAndHolds(AllOf(SizeIs(configs.size()),
                                 Each(Optional(Gt(absl::ZeroDuration()))))));
}

TEST_P(FissionTest, GetSupportedConfigsUnsupportedFusion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kUnsupportedFusionHlo));
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      fission_backend_->GetSupportedConfigs(
          (*module->entry_computation()->root_instruction()));
  EXPECT_THAT(configs, IsOkAndHolds(testing::IsEmpty()));
}

TEST_P(FissionTest, GetSupportedConfigsWithNullStreamExecutor) {
  const std::string& test_name = GetParam().test_name;
  if (IsRocm(stream_executor_) && (test_name == "TritonFusion_CublasLt_F8" ||
                                   test_name == "TritonFusion_CustomKernel")) {
    GTEST_SKIP() << test_name << " is not supported on ROCm";
  }

  std::unique_ptr<GpuCodegenBackend> backend_without_stream_executor =
      GetParam().backend_factory(/*stream_executor=*/nullptr, &debug_options_,
                                 compiler_.get(), &target_config_,
                                 &symbolic_expr_context_pool_);
  std::unique_ptr<HloPassPipeline> rewriter_pipeline =
      GetParam().pipeline_factory(device_description_);
  FissionBackend fission_backend_without_stream_executor(
      &debug_options_, compiler_.get(), &target_config_,
      std::move(backend_without_stream_executor), std::move(rewriter_pipeline),
      &alias_info_, &symbolic_expr_context_pool_);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().hlo_string));
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      fission_backend_without_stream_executor.GetSupportedConfigs(
          (*module->entry_computation()->root_instruction()));
  EXPECT_TRUE(configs.ok() ||
              configs.status().code() == absl::StatusCode::kInvalidArgument);
}

TEST_P(FissionTest, GetDefaultConfig) {
  const std::string& test_name = GetParam().test_name;
  if (IsRocm(stream_executor_) && (test_name == "TritonFusion_CublasLt_F8" ||
                                   test_name == "TritonFusion_CustomKernel")) {
    GTEST_SKIP() << test_name << " is not supported on ROCm";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().hlo_string));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  EXPECT_THAT(fission_backend_->GetDefaultConfig(*fusion),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_P(FissionTest, Compile) {
  const std::string& test_name = GetParam().test_name;
  if (IsRocm(stream_executor_) && (test_name == "TritonFusion_CublasLt_F8" ||
                                   test_name == "TritonFusion_CustomKernel")) {
    GTEST_SKIP() << test_name << " is not supported on ROCm";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().hlo_string));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(*fusion));

  ASSERT_THAT(configs, Not(IsEmpty()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       fission_backend_->Compile(*fusion, *configs[0]));
  EXPECT_NE(executable, nullptr);
}

TEST_P(FissionTest, ApplyConfig) {
  const std::string& test_name = GetParam().test_name;
  if (IsRocm(stream_executor_) && (test_name == "TritonFusion_CublasLt_F8" ||
                                   test_name == "TritonFusion_CustomKernel")) {
    GTEST_SKIP() << test_name << " is not supported on ROCm";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().hlo_string));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(*fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  EXPECT_THAT(fission_backend_->ApplyConfig(*fusion, *configs[0]), IsOk());
  std::string module_str = module->ToString();
  for (const std::string& expected_substr :
       GetParam().expected_module_substrings_fn(device_description_)) {
    EXPECT_THAT(module_str, HasSubstr(expected_substr));
  }
}

INSTANTIATE_TEST_SUITE_P(
    FissionTests, FissionTest,
    ::testing::ValuesIn<FissionTestParams>({
        {"TritonFusion_CublasLt", kTritonFusionHlo, &GetCublasRewriterPipeline,
         &CreateCublasLtBackend,
         /*expected_module_substrings_fn=*/
         [](const se::DeviceDescription& device_description) {
           return std::vector<std::string>{
               "custom_call_target=\"__cublas$lt$matmul\"",
               "\"selected_algorithm\":\"0\""};
         },
         /*expected_backend_name=*/"CUBLASLT_FISSION"},
        {"TritonFusion_CublasLt_F8", kF8TritonFusionHlo,
         &GetCublasRewriterPipeline, &CreateCublasLtBackend,
         /*expected_module_substrings_fn=*/
         [](const se::DeviceDescription& device_description) {
           const auto& comp = device_description.gpu_compute_capability();
           bool is_hopper = !comp.IsRocm() &&
                            comp.cuda_compute_capability()->IsAtLeastHopper();
           return std::vector<std::string>{
               is_hopper ? "custom_call_target=\"__cublas$lt$matmul$f8\""
                         : "custom_call_target=\"__cublas$lt$matmul\"",
               "\"selected_algorithm\":\"0\""};
         },
         /*expected_backend_name=*/"CUBLASLT_FISSION"},
        {"ScaledDotFusion_Cublas", kScaledDotFusionHlo,
         &GetCublasRewriterPipeline, &CreateCublasLtBackend,
         /*expected_module_substrings_fn=*/
         [](const se::DeviceDescription& device_description) {
           return std::vector<std::string>{
               "custom_call_target=\"__cublas$lt$matmul\"",
               "\"selected_algorithm\":\"0\""};
         },
         /*expected_backend_name=*/"CUBLASLT_FISSION"},
    }),
    [](const ::testing::TestParamInfo<FissionTest::ParamType>& info) {
      return info.param.test_name;
    });

class CublasFissionBackendTest : public HloHardwareIndependentTestBase {
 protected:
  DebugOptions debug_options_;
  se::Platform* platform_;
  se::StreamExecutor* stream_executor_;
  std::unique_ptr<Compiler> compiler_;
  Compiler::GpuTargetConfig target_config_;
  se::DeviceDescription device_description_;
  GpuAliasInfo alias_info_;
  SymbolicExprContextPool symbolic_expr_context_pool_ =
      CreateSymbolicExprContextPool();
  std::unique_ptr<FissionBackend> fission_backend_;

  CublasFissionBackendTest()
      : debug_options_(
            HloHardwareIndependentTestBase::GetDebugOptionsForTest()),
        platform_(GetDefaultPlatform()),
        stream_executor_(GetStreamExecutor(platform_)),
        compiler_(GetCompilerForPlatform(platform_)),
        target_config_(stream_executor_),
        device_description_(stream_executor_->GetDeviceDescription()),
        alias_info_(device_description_),
        fission_backend_(std::make_unique<FissionBackend>(
            &debug_options_, compiler_.get(), &target_config_,
            CreateCublasLtBackend(stream_executor_, &debug_options_,
                                  compiler_.get(), &target_config_,
                                  &symbolic_expr_context_pool_),
            GetCublasRewriterPipeline(device_description_), &alias_info_,
            &symbolic_expr_context_pool_, stream_executor_)) {}

  absl::StatusOr<absl::Duration> GetFirstEstimate(
      absl::string_view hlo_string) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo_string));
    HloInstruction* root = module->entry_computation()->root_instruction();
    BackendConfig gemm_config;
    gemm_config.mutable_gemm()->set_algorithm(0);
    ABSL_ASSIGN_OR_RETURN(std::vector<std::optional<absl::Duration>> estimates,
                     fission_backend_->EstimateConfigs(*root, {&gemm_config}));
    if (estimates.empty() || !estimates[0].has_value()) {
      return absl::NotFoundError("No estimate returned");
    }
    return *estimates[0];
  }
};

TEST_F(CublasFissionBackendTest, ApplyConfigReplacesFusionWithControlDeps) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  c {
    p0 = bf16[1024,1024] parameter(0)
    p1 = bf16[1024,1024] parameter(1)
    dot = bf16[1024,1024] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }

  main {
    p0 = bf16[1024,1024] parameter(0)
    p1 = bf16[1024,1024] parameter(1)
    a = bf16[1024,1024] add(p0, p0)
    f = bf16[1024,1024] fusion(p0, p1),
      kind=kCustom, calls=c, control-predecessors={a},
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })"));
  HloInstruction& fusion = *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  EXPECT_OK(fission_backend_->ApplyConfig(fusion, *configs[0]));
  EXPECT_THAT(module->ToString(), testing::Not(HasSubstr("__triton_gemm")));
}

// The scales of a cuDNN scaled dot fusion are pre-swizzled, so decomposing it
// would be wrong.
TEST_F(CublasFissionBackendTest, ScaledDotCudnnFusionIsNotSupported) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  c {
    lhs = f8e4m3fn[256,128] parameter(0)
    rhs = f8e4m3fn[384,128] parameter(1)
    lhs_scale = f8e8m0fnu[256,4] parameter(2)
    rhs_scale = f8e8m0fnu[384,4] parameter(3)
    ROOT dot = f32[256,384] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
        lhs_contracting_dims={1}, rhs_contracting_dims={1}
  }

  main {
    lhs = f8e4m3fn[256,128] parameter(0)
    rhs = f8e4m3fn[384,128] parameter(1)
    lhs_scale = f8e8m0fnu[256,4] parameter(2)
    rhs_scale = f8e8m0fnu[384,4] parameter(3)
    ROOT f = f32[256,384] fusion(lhs, rhs, lhs_scale, rhs_scale),
      kind=kCustom, calls=c,
      backend_config={"fusion_backend_config":{"kind":"__cudnn$fusion"}}
  })"));
  HloInstruction& fusion = *module->entry_computation()->root_instruction();
  EXPECT_FALSE(fission_backend_->IsSupported(fusion));
  EXPECT_THAT(fission_backend_->GetSupportedConfigs(fusion),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(fission_backend_->ApplyConfig(fusion, BackendConfig{}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support")));
}

// A Triton GEMM fusion whose dynamic-slice was annotated with a loop-dependent
// `DynamicSliceConfig` while it was inside a while loop.
constexpr absl::string_view kLoopDependentDynamicSliceFusionHlo = R"(
  gemm_fusion {
    act = bf16[4096,128]{0,1} parameter(0)
    weights = bf16[4,128,128]{2,1,0} parameter(1)
    layer = s32[] parameter(2)
    c0 = s32[] constant(0)
    ds = bf16[1,128,128]{2,1,0} dynamic-slice(weights, layer, c0, c0),
        dynamic_slice_sizes={1,128,128},
        backend_config={"dynamic_slice_config":{"loop_index":"0",
          "linear":{"byte_offset":"0","byte_stride":"32768"}}}
    w = bf16[128,128]{1,0} bitcast(ds)
    dot = bf16[128,4096]{0,1} dot(w, act),
        lhs_contracting_dims={0}, rhs_contracting_dims={1}
    ROOT out = bf16[4096,128]{1,0} bitcast(dot)
  }

  ENTRY main {
    act = bf16[4096,128]{0,1} parameter(0)
    weights = bf16[4,128,128]{2,1,0} parameter(1)
    layer = s32[] parameter(2)
    ROOT fusion = bf16[4096,128]{1,0} fusion(act, weights, layer),
        kind=kCustom, calls=gemm_fusion,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })";

// The autotuner compiles the fusion outside of its enclosing while loop, so the
// candidate must compute slice offsets from the offset operands instead of the
// loop iteration (b/581519944).
TEST_F(CublasFissionBackendTest,
       CompileIgnoresLoopDependentDynamicSliceConfig) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kLoopDependentDynamicSliceFusionHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(*fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       fission_backend_->Compile(*fusion, *configs[0]));
  auto* gpu_executable = dynamic_cast<GpuExecutable*>(executable.get());
  ASSERT_NE(gpu_executable, nullptr);
  EXPECT_THAT(gpu_executable->thunk_executor().thunks().ToString(0),
              Not(HasSubstr("kDynamicSliceFusion")));
}

// Applying the config to the original module keeps the annotation, since the
// instruction stays inside its enclosing while loop.
TEST_F(CublasFissionBackendTest,
       ApplyConfigKeepsLoopDependentDynamicSliceConfig) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kLoopDependentDynamicSliceFusionHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(*fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));

  ASSERT_OK(fission_backend_->ApplyConfig(*fusion, *configs[0]));
  EXPECT_THAT(module->ToString(), HasSubstr("\"dynamic_slice_config\""));
}

TEST_F(CublasFissionBackendTest, ApplyConfigRemovesComputation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kTritonFusionHlo));
  EXPECT_EQ(module->computation_count(), 2);
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(*fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  EXPECT_THAT(fission_backend_->ApplyConfig(*fusion, *configs[0]), IsOk());
  EXPECT_EQ(module->computation_count(), 1);
}

// A Triton GEMM fusion whose FP8 dequantization was normalized to f32 (as
// FloatNormalization does for a bf16 multiply on platforms without bf16
// arithmetic) must still be rewritten into an FP8 GEMM by the fission backend.
TEST_F(CublasFissionBackendTest, ApplyConfigRewritesNormalizedBf16DequantToF8) {
  const auto& comp = device_description_.gpu_compute_capability();
  absl::string_view fp8_type;
  if (comp.IsRocm()) {
    const auto& rocm = *comp.rocm_compute_capability();
    if (rocm.has_nanoo_fp8_support()) {
      fp8_type = "f8e4m3fnuz";
    } else if (rocm.has_ocp_fp8_support()) {
      fp8_type = "f8e4m3fn";
    }
  } else if (comp.cuda_compute_capability()->IsAtLeastAda()) {
    fp8_type = "f8e4m3fn";
  }
  if (fp8_type.empty()) {
    GTEST_SKIP() << "Requires FP8 support.";
  }
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(absl::Substitute(R"(
  gemm_fusion {
    x = $0[256,256] parameter(0)
    y = $0[256,256] parameter(1)
    x_scale = bf16[] parameter(2)
    y_scale = bf16[] parameter(3)
    x_f32 = f32[256,256] convert(x)
    y_f32 = f32[256,256] convert(y)
    x_scale_bcast = bf16[256,256] broadcast(x_scale), dimensions={}
    y_scale_bcast = bf16[256,256] broadcast(y_scale), dimensions={}
    x_scale_f32 = f32[256,256] convert(x_scale_bcast)
    y_scale_f32 = f32[256,256] convert(y_scale_bcast)
    x_dq = f32[256,256] multiply(x_f32, x_scale_f32)
    y_dq = f32[256,256] multiply(y_f32, y_scale_f32)
    x_bf16 = bf16[256,256] convert(x_dq)
    y_bf16 = bf16[256,256] convert(y_dq)
    ROOT dot = bf16[256,256] dot(x_bf16, y_bf16),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }

  ENTRY main {
    x = $0[256,256] parameter(0)
    y = $0[256,256] parameter(1)
    x_scale = bf16[] parameter(2)
    y_scale = bf16[] parameter(3)
    ROOT fusion = bf16[256,256] fusion(x, y, x_scale, y_scale),
      kind=kCustom, calls=gemm_fusion,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })",
                                                    fp8_type)));
  HloInstruction& fusion = *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  EXPECT_OK(fission_backend_->ApplyConfig(fusion, *configs[0]));
  // The rewritten call takes the fusion's scales, not unit scales.
  const HloInstruction* f8_gemm = nullptr;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->IsCustomCall("__cublas$lt$matmul$f8")) {
      f8_gemm = instr;
    }
  }
  ASSERT_NE(f8_gemm, nullptr) << module->ToString();
  ASSERT_GE(f8_gemm->operand_count(), 4);
  EXPECT_NE(f8_gemm->operand(2)->opcode(), HloOpcode::kConstant);
  EXPECT_NE(f8_gemm->operand(3)->opcode(), HloOpcode::kConstant);
}

TEST_F(CublasFissionBackendTest, CublasFallbackForTf32Tf32F32X3Algorithm) {
  if (device_description_.gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "Not supported on ROCm";
  }
  constexpr absl::string_view kHloDotFusionWithAlgorithm = R"(
    HloModule module

    computation {
      p0 = f32[1024,1024] parameter(0)
      p1 = f32[1024,1024] parameter(1)
      ROOT r = f32[1024,1024] dot(p0, p1),
        algorithm=$0,
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }

    ENTRY main {
      p0 = f32[1024,1024] parameter(0)
      p1 = f32[1024,1024] parameter(1)
      ROOT computation = f32[1024,1024] fusion(f32[1024,1024] p0,f32[1024,1024] p1),
        kind=kCustom,
        calls=computation
    }
  )";

  std::string hlo_string =
      absl::Substitute(kHloDotFusionWithAlgorithm, "dot_tf32_tf32_f32_x3");
  auto module_statusor = ParseAndReturnVerifiedModule(hlo_string);
  ASSERT_TRUE(module_statusor.ok());
  auto module = std::move(module_statusor).value();

  auto configs_statusor = fission_backend_->GetSupportedConfigs(
      *module->entry_computation()->root_instruction());
  ASSERT_TRUE(configs_statusor.ok());
  auto configs = std::move(configs_statusor).value();

  auto hasCublasConfig = [&](const auto& configs) {
    for (const auto& config : configs) {
      if (config->has_gemm()) {
        return true;
      }
    }
    return false;
  };

  EXPECT_TRUE(hasCublasConfig(configs))
      << "There is dot_algorithm_rewrite that supports fallback to cublas "
         "implementation for dot_tf32_tf32_f32_x3.";
}

TEST_F(CublasFissionBackendTest, CublasFallbackForBf16Bf16F32Algorithm) {
  constexpr absl::string_view kHloDotFusionWithAlgorithm = R"(
    HloModule module

    computation {
      p0 = f32[1024,1024] parameter(0)
      p1 = f32[1024,1024] parameter(1)
      ROOT r = f32[1024,1024] dot(p0, p1),
        algorithm=$0,
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }

    ENTRY main {
      p0 = f32[1024,1024] parameter(0)
      p1 = f32[1024,1024] parameter(1)
      ROOT computation = f32[1024,1024] fusion(f32[1024,1024] p0,f32[1024,1024] p1),
        kind=kCustom,
        calls=computation
    }
  )";

  std::string hlo_string =
      absl::Substitute(kHloDotFusionWithAlgorithm, "dot_bf16_bf16_f32");
  auto module_statusor = ParseAndReturnVerifiedModule(hlo_string);
  ASSERT_TRUE(module_statusor.ok());
  auto module = std::move(module_statusor).value();

  auto configs_statusor = fission_backend_->GetSupportedConfigs(
      *module->entry_computation()->root_instruction());
  ASSERT_TRUE(configs_statusor.ok());
  auto configs = std::move(configs_statusor).value();

  auto hasCublasConfig = [&](const auto& configs) {
    for (const auto& config : configs) {
      if (config->has_gemm()) {
        return true;
      }
    }
    return false;
  };

  const auto& comp = device_description_.gpu_compute_capability();

  if (!comp.IsRocm()) {
    auto cc = comp.cuda_compute_capability();
    // Ampere (8.0) and newer should have fallback.
    if (cc->IsAtLeastAmpere()) {
      EXPECT_TRUE(hasCublasConfig(configs))
          << "There should be a cublas fallback for dot_bf16_bf16_f32";
    } else {
      EXPECT_FALSE(hasCublasConfig(configs));
    }
  }
}

// Verifies that user-defined DebugOptions are propagated into the module
// extracted by GetFissionedAndRewrittenModule, so that the rewriter pipeline
// observes the correct flag values rather than
// DefaultDebugOptionsIgnoringFlags.
//
// Concretely, DefaultDebugOptionsIgnoringFlags sets
// xla_gpu_gemm_rewrite_size_threshold = 100, while the test fixture's
// default-constructed DebugOptions proto has the field at its proto default
// value of 0 (meaning: rewrite ALL GEMMs regardless of size).
//
// The tiny 5×5 dot has a "combined size" of (5+5)*5 = 50:
//   • Without the fix: the extracted module inherits threshold=100, so 50 < 100
//     → the dot is treated as "tiny" and skipped by GemmRewriter, yielding no
//     cuBLAS custom call and therefore no supported configs.
//   • With the fix: the module gets the user's threshold=0, so 50 < 0 is false
//     → the dot is NOT tiny → rewritten to a cuBLAS custom call → configs
//     returned.
TEST_F(CublasFissionBackendTest,
       GetSupportedConfigsRespectsUserGemmRewriteSizeThreshold) {
  // Set the fixture's debug options threshold to 0, which differs from
  // DefaultDebugOptionsIgnoringFlags() that sets it to 100.
  debug_options_.set_xla_gpu_gemm_rewrite_size_threshold(0);
  EXPECT_EQ(debug_options_.xla_gpu_gemm_rewrite_size_threshold(), 0);

  // A tiny f32 fusion whose dot's combined size is 50 < 100
  // (the DefaultDebugOptionsIgnoringFlags threshold).
  constexpr absl::string_view kTinyF32DotFusion = R"(
    HloModule module

    computation {
      p0 = f32[5,5]{1,0} parameter(0)
      p1 = f32[5,5]{1,0} parameter(1)
      ROOT dot = f32[5,5]{1,0} dot(p0, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY main {
      p0 = f32[5,5]{1,0} parameter(0)
      p1 = f32[5,5]{1,0} parameter(1)
      ROOT fusion = f32[5,5]{1,0} fusion(p0, p1),
        kind=kCustom, calls=computation
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kTinyF32DotFusion));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  // With user's threshold=0, the tiny dot is NOT considered "too small" and
  // must be rewritten to a cuBLAS (or hipBLASLt on ROCm) custom call.
  // GetSupportedConfigs must therefore return at least one config.
  ASSERT_OK_AND_ASSIGN(auto configs,
                       fission_backend_->GetSupportedConfigs(*fusion));
  EXPECT_THAT(configs, testing::Not(testing::IsEmpty()));
}

// A scaled E5M2 x E4M3 dot with an E4M3 output needs no D-scaled kernels, so
// hipBLASLt fuses its FP8 output instead of leaving a much slower Triton GEMM.
TEST_F(CublasFissionBackendTest, HipblasLtConfigsForMixedFp8OutputFusion) {
  const auto* rocm_cc =
      device_description_.gpu_compute_capability().rocm_compute_capability();
  if (rocm_cc == nullptr || !rocm_cc->has_ocp_fp8_support()) {
    GTEST_SKIP() << "Requires a ROCm GPU with OCP FP8 support.";
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  computation {
    x = f8e5m2[64,128]{1,0} parameter(0)
    y = f8e4m3fn[128,64]{1,0} parameter(1)
    x_scale = f32[] parameter(2)
    y_scale = f32[] parameter(3)
    z_scale = f32[] parameter(4)
    x_f32 = f32[64,128]{1,0} convert(x)
    y_f32 = f32[128,64]{1,0} convert(y)
    x_scale_bcast = f32[64,128]{1,0} broadcast(x_scale), dimensions={}
    y_scale_bcast = f32[128,64]{1,0} broadcast(y_scale), dimensions={}
    x_unscaled = f32[64,128]{1,0} multiply(x_f32, x_scale_bcast)
    y_unscaled = f32[128,64]{1,0} multiply(y_f32, y_scale_bcast)
    dot = f32[64,64]{1,0} dot(x_unscaled, y_unscaled), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    z_scale_bcast = f32[64,64]{1,0} broadcast(z_scale), dimensions={}
    dot_scaled = f32[64,64]{1,0} divide(dot, z_scale_bcast)
    c1 = f32[] constant(-448)
    c1_bcast = f32[64,64]{1,0} broadcast(c1), dimensions={}
    c2 = f32[] constant(448)
    c2_bcast = f32[64,64]{1,0} broadcast(c2), dimensions={}
    dot_clamped = f32[64,64]{1,0} clamp(c1_bcast, dot_scaled, c2_bcast)
    ROOT out = f8e4m3fn[64,64]{1,0} convert(dot_clamped)
  }

  ENTRY main {
    x = f8e5m2[64,128]{1,0} parameter(0)
    y = f8e4m3fn[128,64]{1,0} parameter(1)
    x_scale = f32[] parameter(2)
    y_scale = f32[] parameter(3)
    z_scale = f32[] parameter(4)
    ROOT fusion = f8e4m3fn[64,64]{1,0} fusion(x, y, x_scale, y_scale, z_scale),
      kind=kCustom, calls=computation,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })"));
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(
                           *module->entry_computation()->root_instruction()));
  EXPECT_THAT(configs, Not(IsEmpty()));
}

TEST_F(CublasFissionBackendTest,
       EstimateConfigsComposesPrologueEpilogueAndGemm) {
  if (IsRocm(stream_executor_)) {
    GTEST_SKIP() << "HipblasLtBackend does not support config estimates.";
  }

  ASSERT_OK_AND_ASSIGN(absl::Duration pure_dot_time,
                       GetFirstEstimate(kPureDotFusionHlo));
  ASSERT_OK_AND_ASSIGN(absl::Duration epilogue_time,
                       GetFirstEstimate(kEpilogueFusionHlo));
  ASSERT_OK_AND_ASSIGN(absl::Duration prologue_and_epilogue_time,
                       GetFirstEstimate(kPrologueAndEpilogueFusionHlo));

  EXPECT_LT(pure_dot_time, epilogue_time);
  EXPECT_LT(epilogue_time, prologue_and_epilogue_time);
}

TEST_F(CublasFissionBackendTest,
       EstimateConfigsSupportsUntileableEpilogueFusion) {
  if (IsRocm(stream_executor_)) {
    GTEST_SKIP() << "HipblasLtBackend does not support config estimates.";
  }
  constexpr absl::string_view kUntileableFusionHlo = R"(
    HloModule module
    computation {
      p0 = f32[1024,1024]{1,0} parameter(0)
      p1 = f32[1024,1024]{1,0} parameter(1)
      dot = f32[1024,1024]{1,0} dot(p0, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
      c0 = f32[] constant(0)
      c1 = f32[] constant(1)
      rng = f32[1024,1024]{1,0} rng(c0, c1), distribution=rng_uniform
      ROOT add = f32[1024,1024]{1,0} add(dot, rng)
    }
    ENTRY main {
      p0 = f32[1024,1024]{1,0} parameter(0)
      p1 = f32[1024,1024]{1,0} parameter(1)
      ROOT fusion = f32[1024,1024]{1,0} fusion(p0, p1),
        kind=kCustom, calls=computation,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kUntileableFusionHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  BackendConfig gemm_config;
  gemm_config.mutable_gemm()->set_algorithm(0);
  EXPECT_THAT(fission_backend_->EstimateConfigs(*fusion, {&gemm_config}),
              IsOkAndHolds(ElementsAre(Optional(Gt(absl::ZeroDuration())))));
}

TEST_F(CublasFissionBackendTest,
       EstimateConfigsUsesTiledEstimateForSlowTransposePrologue) {
  if (IsRocm(stream_executor_)) {
    GTEST_SKIP() << "HipblasLtBackend does not support config estimates.";
  }
  constexpr absl::string_view kPureDotHlo = R"(
    HloModule module
    computation {
      lhs = f32[3072,512]{1,0} parameter(0)
      rhs = f32[512,512]{1,0} parameter(1)
      ROOT dot = f32[3072,512]{1,0} dot(lhs, rhs),
          lhs_contracting_dims={1}, rhs_contracting_dims={1}
    }
    ENTRY main {
      lhs = f32[3072,512]{1,0} parameter(0)
      rhs = f32[512,512]{1,0} parameter(1)
      ROOT fusion = f32[3072,512]{1,0} fusion(lhs, rhs),
        kind=kCustom, calls=computation,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
    })";
  constexpr absl::string_view kPureTransposePrologueHlo = R"(
    HloModule module
    computation {
      p0 = f32[512,1024,3]{2,1,0} parameter(0)
      t = f32[3,1024,512]{2,1,0} transpose(p0), dimensions={2,1,0}
      lhs = f32[3072,512]{1,0} bitcast(t)
      rhs = f32[512,512]{1,0} parameter(1)
      ROOT dot = f32[3072,512]{1,0} dot(lhs, rhs),
          lhs_contracting_dims={1}, rhs_contracting_dims={1}
    }
    ENTRY main {
      p0 = f32[512,1024,3]{2,1,0} parameter(0)
      rhs = f32[512,512]{1,0} parameter(1)
      ROOT fusion = f32[3072,512]{1,0} fusion(p0, rhs),
        kind=kCustom, calls=computation,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
    })";
  constexpr absl::string_view kFusedNegateTransposePrologueHlo = R"(
    HloModule module
    computation {
      p0 = f32[512,1024,3]{2,1,0} parameter(0)
      neg = f32[512,1024,3]{2,1,0} negate(p0)
      t = f32[3,1024,512]{2,1,0} transpose(neg), dimensions={2,1,0}
      lhs = f32[3072,512]{1,0} bitcast(t)
      rhs = f32[512,512]{1,0} parameter(1)
      ROOT dot = f32[3072,512]{1,0} dot(lhs, rhs),
          lhs_contracting_dims={1}, rhs_contracting_dims={1}
    }
    ENTRY main {
      p0 = f32[512,1024,3]{2,1,0} parameter(0)
      rhs = f32[512,512]{1,0} parameter(1)
      ROOT fusion = f32[3072,512]{1,0} fusion(p0, rhs),
        kind=kCustom, calls=computation,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
    })";

  ASSERT_OK_AND_ASSIGN(absl::Duration pure_dot_time,
                       GetFirstEstimate(kPureDotHlo));
  ASSERT_OK_AND_ASSIGN(absl::Duration tiled_transpose_time,
                       GetFirstEstimate(kPureTransposePrologueHlo));
  ASSERT_OK_AND_ASSIGN(absl::Duration loop_transpose_time,
                       GetFirstEstimate(kFusedNegateTransposePrologueHlo));
  // GetDefaultBackend assigns the pure slow transpose prologue to the
  // block-level emitter, whose tiled estimate avoids the uncoalesced
  // minor-dim-3 kLoop read and is several times smaller than the kLoop
  // transpose estimate.
  EXPECT_LT(2 * (tiled_transpose_time - pure_dot_time),
            loop_transpose_time - pure_dot_time);
}

TEST_F(CublasFissionBackendTest, EstimateConfigsWorksWithoutDevice) {
  if (IsRocm(stream_executor_)) {
    GTEST_SKIP() << "HipblasLtBackend does not support config estimates.";
  }

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kPrologueAndEpilogueFusionHlo));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();

  BackendConfig gemm_config;
  gemm_config.mutable_gemm()->set_algorithm(0);

  FissionBackend deviceless_fission(
      &debug_options_, compiler_.get(), &target_config_,
      CreateCublasLtBackend(/*stream_executor=*/nullptr, &debug_options_,
                            compiler_.get(), &target_config_,
                            &symbolic_expr_context_pool_),
      GetCublasRewriterPipeline(device_description_), &alias_info_,
      &symbolic_expr_context_pool_, /*stream_executor=*/nullptr);
  EXPECT_THAT(deviceless_fission.EstimateConfigs(fusion, {&gemm_config}),
              IsOkAndHolds(ElementsAre(Optional(Gt(absl::ZeroDuration())))));
}

TEST_F(CublasFissionBackendTest,
       EstimateConfigsReturnsErrorForUnsupportedInputs) {
  if (IsRocm(stream_executor_)) {
    GTEST_SKIP() << "HipblasLtBackend does not support config estimates.";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kPureDotFusionHlo));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();

  BackendConfig gemm_config;
  gemm_config.mutable_gemm()->set_algorithm(0);
  BackendConfig wrong_kind;
  wrong_kind.mutable_triton()->set_block_m(64);
  EXPECT_THAT(
      fission_backend_->EstimateConfigs(fusion, {&gemm_config, &wrong_kind}),
      StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unsupported_module,
                       ParseAndReturnVerifiedModule(kUnsupportedFusionHlo));
  EXPECT_THAT(fission_backend_->EstimateConfigs(
                  *unsupported_module->entry_computation()->root_instruction(),
                  {&gemm_config}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

bool ModuleContainsOpcode(const HloModule& module, HloOpcode opcode) {
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instr : computation->instructions()) {
      if (instr->opcode() == opcode) {
        return true;
      }
    }
  }
  return false;
}

TEST_F(CublasFissionBackendTest,
       ApplyConfigRemovesNoOpReducePrecisionPrologue) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  gemm_fusion {
    p0 = bf16[256,256]{1,0} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    rp = bf16[256,256]{1,0} reduce-precision(p0), exponent_bits=8, mantissa_bits=7
    ROOT dot = bf16[256,256]{1,0} dot(rp, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }
  ENTRY main {
    p0 = bf16[256,256]{1,0} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    ROOT fusion = bf16[256,256]{1,0} fusion(p0, p1),
        kind=kCustom, calls=gemm_fusion,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })"));
  HloInstruction& fusion = *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  ASSERT_OK(fission_backend_->ApplyConfig(fusion, *configs[0]));
  EXPECT_FALSE(ModuleContainsOpcode(*module, HloOpcode::kReducePrecision));
  EXPECT_FALSE(ModuleContainsOpcode(*module, HloOpcode::kFusion));
  EXPECT_EQ(module->computation_count(), 1);
}

TEST_F(CublasFissionBackendTest,
       ApplyConfigRemovesNoOpReducePrecisionEpilogue) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  gemm_fusion {
    p0 = bf16[256,256]{1,0} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    dot = bf16[256,256]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    ROOT rp = bf16[256,256]{1,0} reduce-precision(dot), exponent_bits=8, mantissa_bits=7
  }
  ENTRY main {
    p0 = bf16[256,256]{1,0} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    ROOT fusion = bf16[256,256]{1,0} fusion(p0, p1),
        kind=kCustom, calls=gemm_fusion,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })"));
  HloInstruction& fusion = *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  ASSERT_OK(fission_backend_->ApplyConfig(fusion, *configs[0]));
  EXPECT_FALSE(ModuleContainsOpcode(*module, HloOpcode::kReducePrecision));
  EXPECT_FALSE(ModuleContainsOpcode(*module, HloOpcode::kFusion));
  EXPECT_EQ(module->computation_count(), 1);
}

TEST_F(CublasFissionBackendTest, ApplyConfigRemovesChainedNoOpReducePrecision) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  gemm_fusion {
    p0 = bf16[256,256]{1,0} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    rp1 = bf16[256,256]{1,0} reduce-precision(p0), exponent_bits=8, mantissa_bits=7
    rp2 = bf16[256,256]{1,0} reduce-precision(rp1), exponent_bits=8, mantissa_bits=7
    ROOT dot = bf16[256,256]{1,0} dot(rp2, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }
  ENTRY main {
    p0 = bf16[256,256]{1,0} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    ROOT fusion = bf16[256,256]{1,0} fusion(p0, p1),
        kind=kCustom, calls=gemm_fusion,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })"));
  HloInstruction& fusion = *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  ASSERT_OK(fission_backend_->ApplyConfig(fusion, *configs[0]));
  EXPECT_FALSE(ModuleContainsOpcode(*module, HloOpcode::kReducePrecision));
  EXPECT_FALSE(ModuleContainsOpcode(*module, HloOpcode::kFusion));
  EXPECT_EQ(module->computation_count(), 1);
}

TEST_F(CublasFissionBackendTest, ApplyConfigPreservesNonNoOpReducePrecision) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  gemm_fusion {
    p0 = f32[256,256]{1,0} parameter(0)
    p1 = f32[256,256]{1,0} parameter(1)
    rp = f32[256,256]{1,0} reduce-precision(p0), exponent_bits=8, mantissa_bits=7
    ROOT dot = f32[256,256]{1,0} dot(rp, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }
  ENTRY main {
    p0 = f32[256,256]{1,0} parameter(0)
    p1 = f32[256,256]{1,0} parameter(1)
    ROOT fusion = f32[256,256]{1,0} fusion(p0, p1),
        kind=kCustom, calls=gemm_fusion,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })"));
  HloInstruction& fusion = *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  ASSERT_OK(fission_backend_->ApplyConfig(fusion, *configs[0]));
  EXPECT_TRUE(ModuleContainsOpcode(*module, HloOpcode::kReducePrecision));
  EXPECT_TRUE(ModuleContainsOpcode(*module, HloOpcode::kCustomCall));
}

TEST_F(CublasFissionBackendTest,
       ApplyConfigPreservesLayoutChangingReducePrecision) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  gemm_fusion {
    p0 = bf16[256,256]{0,1} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    rp = bf16[256,256]{1,0} reduce-precision(p0), exponent_bits=8, mantissa_bits=7
    ROOT dot = bf16[256,256]{1,0} dot(rp, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }
  ENTRY main {
    p0 = bf16[256,256]{0,1} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    ROOT fusion = bf16[256,256]{1,0} fusion(p0, p1),
        kind=kCustom, calls=gemm_fusion,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })"));
  HloInstruction& fusion = *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  ASSERT_OK(fission_backend_->ApplyConfig(fusion, *configs[0]));
  EXPECT_TRUE(ModuleContainsOpcode(*module, HloOpcode::kReducePrecision));
  EXPECT_TRUE(ModuleContainsOpcode(*module, HloOpcode::kCustomCall));
}

TEST_F(CublasFissionBackendTest,
       ApplyConfigPreservesControlDependentReducePrecision) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  gemm_fusion {
    p0 = bf16[256,256]{1,0} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    rp = bf16[256,256]{1,0} reduce-precision(p0),
        exponent_bits=8, mantissa_bits=7, control-predecessors={p1}
    ROOT dot = bf16[256,256]{1,0} dot(rp, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }
  ENTRY main {
    p0 = bf16[256,256]{1,0} parameter(0)
    p1 = bf16[256,256]{1,0} parameter(1)
    ROOT fusion = bf16[256,256]{1,0} fusion(p0, p1),
        kind=kCustom, calls=gemm_fusion,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })"));
  HloInstruction& fusion = *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  ASSERT_OK(fission_backend_->ApplyConfig(fusion, *configs[0]));
  EXPECT_TRUE(ModuleContainsOpcode(*module, HloOpcode::kReducePrecision));
  EXPECT_TRUE(ModuleContainsOpcode(*module, HloOpcode::kCustomCall));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
