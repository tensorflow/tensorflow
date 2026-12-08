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

#include "xla/backends/gpu/core/autotuner/cublaslt.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/time.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/gpu/nvptx_compiler.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/platform_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/cuda/cublas_lt_matmul_algorithm.pb.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/gpu/blas_lt_matmul_algorithm.pb.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::Gt;
using ::testing::IsEmpty;
using ::testing::Lt;
using ::testing::Not;
using ::testing::Optional;
using ::testing::SizeIs;

using CublasLtBackendConfig = AutotuneResult::GemmKey;

// Returns the first device executor of the default platform.
se::StreamExecutor* GetDefaultStreamExecutor() {
  absl::StatusOr<se::Platform*> platform = PlatformUtil::GetDefaultPlatform();
  CHECK_OK(platform.status());
  absl::StatusOr<se::StreamExecutor*> stream_executor =
      (*platform)->ExecutorForDevice(0);
  CHECK_OK(stream_executor.status());
  return *stream_executor;
}

const char kCublasLtCustomCallHlo[] = R"(
HloModule module

ENTRY main {
  p0 = f32[100,100] parameter(0)
  p1 = f32[100,100] parameter(1)
  %custom-call.1 = (f32[100,100]{1,0}, s8[4194304]{0}) custom-call(p0, p1),
    custom_call_target="__cublas$lt$matmul",
    backend_config={
      "gemm_backend_config":{
        "selected_algorithm":"0",
        "alpha_real":1,
        "beta":0,
        "dot_dimension_numbers":{
          "lhs_contracting_dimensions":["1"],
          "rhs_contracting_dimensions":["0"],
          "lhs_batch_dimensions":[],
          "rhs_batch_dimensions":[]
        },
        "alpha_imag":0,
        "precision_config":{
          "operand_precision":["DEFAULT","DEFAULT"],
          "algorithm":"ALG_UNSET"
        },
        "epilogue":"DEFAULT",
        "lhs_stride":"10000",
        "rhs_stride":"10000",
        "grad_x":false,
        "grad_y":false,
        "damax_output":false
      }
    }
  ROOT %get-tuple-element = f32[100,100]{1,0} get-tuple-element(%custom-call.1), index=0
})";

const char kUnsupportedHlo[] = R"(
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

class CublasLtBackendTest : public HloHardwareIndependentTestBase {
 protected:
  DebugOptions debug_options_;
  NVPTXCompiler compiler_;
  se::StreamExecutor* stream_executor_;
  Compiler::GpuTargetConfig target_config_;
  mlir::MLIRContext mlir_context_;
  CublasLtBackend backend_;

  CublasLtBackendTest()
      : debug_options_(
            HloHardwareIndependentTestBase::GetDebugOptionsForTest()),
        stream_executor_(GetDefaultStreamExecutor()),
        target_config_(stream_executor_),
        backend_(stream_executor_, &debug_options_, &compiler_, &target_config_,
                 &mlir_context_) {}

  CublasLtBackendConfig ExpectedDefaultAlgorithm() {
    auto config = AutotuneResult::GemmKey();
    config.set_algorithm(se::blas::kDefaultAlgorithm);
    return config;
  }
};

TEST_F(CublasLtBackendTest, CanCreateCublasBackend) {
  ASSERT_NE(nullptr, &backend_);
}

TEST_F(CublasLtBackendTest, GetSupportedConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kCublasLtCustomCallHlo));

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *hlo_module->entry_computation()->root_instruction()->operand(0));
  ASSERT_THAT(configs,
              absl_testing::IsOkAndHolds(testing::SizeIs(testing::Gt(0))));
  EXPECT_TRUE((*configs)[0]->gemm().has_algorithm_proto());
  EXPECT_TRUE((*configs)[0]->gemm().algorithm_proto().has_cublaslt());
}

TEST_F(CublasLtBackendTest, GetSupportedConfigsReturnsErrorForDeviceless) {
  CublasLtBackend backend_without_stream_executor(
      /*stream_executor=*/nullptr, &debug_options_, &compiler_,
      &target_config_);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kCublasLtCustomCallHlo));
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_without_stream_executor.GetSupportedConfigs(
          *hlo_module->entry_computation()->root_instruction()->operand(0));
  EXPECT_THAT(configs,
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(CublasLtBackendTest,
       GetSupportedConfigsReturnsEmptyVectorForNonCublasLtCustomCall) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kUnsupportedHlo));

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *hlo_module->entry_computation()->root_instruction());
  EXPECT_THAT(configs, absl_testing::IsOkAndHolds(testing::SizeIs(0)));
}

TEST_F(CublasLtBackendTest, GetDefaultConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasLtCustomCallHlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BackendConfig> config,
      backend_.GetDefaultConfig(
          *module->entry_computation()->root_instruction()->operand(0)));
  ASSERT_TRUE(config->has_gemm());
  CublasLtBackendConfig config_proto = config->gemm();
  EXPECT_THAT(config_proto.algorithm(), 0);
  EXPECT_THAT(config_proto.autotune_workspace_size(), 4194304);
  EXPECT_FALSE(config_proto.has_algorithm_proto());
}

TEST_F(CublasLtBackendTest, GetDefaultConfigFailsWithoutACublasLtCustomCall) {
  std::string hlo = R"(
    HloModule module

    ENTRY main {
      p0 = f32[1024,1024]{1,0} parameter(0)
      p1 = f32[1024,1024]{1,0} parameter(1)
      ROOT dot = f32[1024,1024]{1,0} dot(p0, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  absl::StatusOr<std::unique_ptr<BackendConfig>> config =
      backend_.GetDefaultConfig(
          (*module->entry_computation()->root_instruction()));
  EXPECT_THAT(config,
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(CublasLtBackendTest, ApplyConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kCublasLtCustomCallHlo));
  CublasLtBackendConfig config;
  config.set_algorithm(2);
  config.set_autotune_workspace_size(42);
  config.mutable_algorithm_proto()->mutable_cublaslt()->set_algo_id(123);
  BackendConfig backend_config;
  *backend_config.mutable_gemm() = config;
  HloInstruction* instr = hlo_module->entry_computation()
                              ->root_instruction()
                              ->mutable_operands()
                              .at(0);
  EXPECT_OK(backend_.ApplyConfig(*instr, backend_config));
  EXPECT_TRUE(ShapeUtil::Equal(
      instr->shape(),
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {100, 100}),
                                 ShapeUtil::MakeShape(S8, {42})})));
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig applied_gpu_config,
                       instr->backend_config<GpuBackendConfig>());
  const GemmBackendConfig& gemm_config =
      applied_gpu_config.gemm_backend_config();
  EXPECT_EQ(gemm_config.selected_algorithm(), 2);
  EXPECT_EQ(gemm_config.autotune_workspace_size(), 42);
  EXPECT_EQ(gemm_config.algorithm_proto().cublaslt().algo_id(), 123);

  // Applying a config without algorithm_proto should clear any pre-existing
  // algorithm_proto on the instruction.
  backend_config.mutable_gemm()->clear_algorithm_proto();
  backend_config.mutable_gemm()->set_algorithm(3);
  EXPECT_OK(backend_.ApplyConfig(*instr, backend_config));
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       instr->backend_config<GpuBackendConfig>());
  EXPECT_EQ(gpu_config.gemm_backend_config().selected_algorithm(), 3);
  EXPECT_FALSE(gpu_config.gemm_backend_config().has_algorithm_proto());
}

TEST_F(CublasLtBackendTest, CompileFp8SwapOperands) {
  if (!stream_executor_->GetDeviceDescription()
           .cuda_compute_capability()
           .IsAtLeast(8, 9)) {
    GTEST_SKIP() << "FP8 requires compute capability 8.9 or higher";
  }
  // CuBLASLt requires the operands to be in a specific layout (transposed /
  // non-transposed) for FP8 matrix multiplication. This HLO defines a
  // row-major output which forces the backend to swap operands, implicitly
  // satisfying the layout requirements.
  const char kFp8MatmulWithSwapHlo[] = R"(
  HloModule module

  ENTRY %main (lhs: f8e4m3fn[16,16], rhs: f8e4m3fn[16,16], lhs_scale: f32[], rhs_scale: f32[]) -> f32[16,16] {
    %lhs = f8e4m3fn[16,16]{1,0} parameter(0)
    %rhs = f8e4m3fn[16,16]{1,0} parameter(1)
    %lhs_scale = f32[] parameter(2)
    %rhs_scale = f32[] parameter(3)

    %custom-call = (f32[16,16]{1,0}, s8[100]{0}) custom-call(%lhs, %rhs, %lhs_scale, %rhs_scale),
      custom_call_target="__cublas$lt$matmul$f8",
      backend_config={"gemm_backend_config":{
        "dot_dimension_numbers":{
          "lhs_contracting_dimensions":["1"],
          "rhs_contracting_dimensions":["0"],
          "lhs_batch_dimensions":[],
          "rhs_batch_dimensions":[]
        },
        "alpha_real": 1,
        "beta": 0
      }}
    ROOT %get-tuple-element = f32[16,16]{1,0} get-tuple-element(%custom-call), index=0
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kFp8MatmulWithSwapHlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BackendConfig> config,
      backend_.GetDefaultConfig(
          *(module->entry_computation()->root_instruction()->operand(0))));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      backend_.Compile(
          *(module->entry_computation()->root_instruction()->operand(0)),
          *config));
  const ProgramShape& program_shape =
      (executable)->compute_computation_layout().ComputeProgramShape();
  EXPECT_EQ(program_shape.parameters_size(), 4);
  EXPECT_FALSE(program_shape.result().IsTuple());
}

TEST_F(CublasLtBackendTest, CompileFor3TupleOutput) {
  const char kHloWith3TupleOutput[] = R"(
HloModule module
  ENTRY main {
    p0 = f32[2,512]{1,0} parameter(0)
    p1 = f32[512,512]{1,0} parameter(1)
    %cublas-lt-matmul = (f32[2,512]{1,0}, f32[2,512]{1,0}, s8[4194304]{0}) custom-call(p0, p1),
      custom_call_target="__cublas$lt$matmul",
      backend_config={
        "operation_queue_id":"0",
        "gemm_backend_config":{
          "alpha_real":1,
          "beta":0,
          "dot_dimension_numbers":{
            "lhs_contracting_dimensions":["1"],
            "rhs_contracting_dimensions":["0"],
            "lhs_batch_dimensions":[],
            "rhs_batch_dimensions":[]
          },
          "alpha_imag":0,
          "precision_config":{
            "operand_precision":["DEFAULT","DEFAULT"],
            "algorithm":"ALG_UNSET"
          },
          "epilogue":"GELU_AUX",
          "lhs_stride":"8",
          "rhs_stride":"2048",
          "grad_x":false,
          "grad_y":false,
          "damax_output":false,
          "autotune_workspace_size":"0",
          "scale_mode":0
        },
        "force_earliest_schedule":false,
        "reification_cost":[],
        "device_type":"DEVICE_TYPE_INVALID"
      }
    %get-tuple-element.0 = f32[2,512]{1,0} get-tuple-element(%cublas-lt-matmul), index=0
    ROOT %get-tuple-element.1 = f32[2,512]{1,0} get-tuple-element(%cublas-lt-matmul), index=1
  }
 )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloWith3TupleOutput));
  HloInstruction* cublas_lt_matmul =
      module->entry_computation()->GetInstructionWithName("cublas-lt-matmul");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> config,
                       backend_.GetDefaultConfig(*cublas_lt_matmul));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       backend_.Compile(*cublas_lt_matmul, *config));
  const ProgramShape& program_shape =
      executable->compute_computation_layout().ComputeProgramShape();
  EXPECT_EQ(program_shape.parameters_size(), 2);
  EXPECT_TRUE(program_shape.result().IsTuple());
}

TEST_F(CublasLtBackendTest, EstimateConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kCublasLtCustomCallHlo));
  const HloInstruction& instr =
      *hlo_module->entry_computation()->root_instruction()->operand(0);

  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(instr));
  ASSERT_THAT(configs, Not(IsEmpty()));
  std::vector<const BackendConfig*> config_ptrs;
  config_ptrs.reserve(configs.size());
  for (const auto& config : configs) {
    config_ptrs.push_back(config.get());
  }

  CublasLtBackend deviceless_backend(/*stream_executor=*/nullptr,
                                     &debug_options_, &compiler_,
                                     &target_config_, &mlir_context_);
  EXPECT_THAT(deviceless_backend.EstimateConfigs(instr, config_ptrs),
              IsOkAndHolds(AllOf(SizeIs(configs.size()),
                                 Each(Optional(Gt(absl::ZeroDuration()))))));
}

// A cuBLASLt GEMM (lhs [m, k], rhs [k, n]) and its runtime in microseconds on
// H100 and B200 as a median of 3 autotuner runs using the first algorithm.
struct MeasuredGemm {
  absl::string_view type;
  int m;
  int n;
  int k;
  absl::string_view epilogue;
  std::optional<double> h100_us;
  std::optional<double> b200_us;
};

constexpr MeasuredGemm kMeasuredGemms[] = {
    // dtype, m, n, k, epilogue, h100_us, b200_us
    {"bf16", 8, 8, 8, "DEFAULT", 5.70,
     std::nullopt},  // No autotuner measurement on B200
    {"bf16", 16, 16, 16, "DEFAULT", 5.71,
     std::nullopt},  // No autotuner measurement on B200
    {"f16", 2912, 512, 256, "DEFAULT", 9.12, 8.86},
    {"bf16", 128, 4096, 4096, "DEFAULT", 23.32, 16.39},
    {"bf16", 1024, 1024, 1024, "DEFAULT", 10.74, 10.21},
    {"bf16", 2048, 2048, 2048, "GELU", 30.34, 26.28},
    {"f32", 2048, 2048, 2048, "DEFAULT", 51.73, 33.41},
    {"bf16", 4096, 4096, 4096, "DEFAULT", 175.52, 96.91},
    {"f16", 59904, 1024, 256, "DEFAULT", 67.67, 39.90},
    {"bf16", 8192, 8192, 4096, "DEFAULT", 665.48, 320.15},
};

TEST_F(CublasLtBackendTest, EstimateConfigsMatchesMeasured) {
  constexpr absl::string_view kMeasuredGemmHlo = R"hlo(
    HloModule module

    ENTRY main {
      lhs = $0[$1,$3] parameter(0)
      rhs = $0[$3,$2] parameter(1)
      gemm = ($0[$1,$2], s8[33554432]) custom-call(lhs, rhs),
        custom_call_target="__cublas$$lt$$matmul",
        backend_config={"gemm_backend_config":{
          "alpha_real":1,
          "dot_dimension_numbers":{
            "lhs_contracting_dimensions":["1"],
            "rhs_contracting_dimensions":["0"]},
          "epilogue":"$4"}}
      ROOT result = $0[$1,$2] get-tuple-element(gemm), index=0
    })hlo";

  // The estimate is an adjusted Triton estimate, not a model of cuBLASLt, so
  // it only has to be within a factor of 1.6 of the measured runtime.
  constexpr float kTolerance = 1.6;
  BackendConfig gemm_config;
  gemm_config.mutable_gemm()->set_algorithm(0);

  for (GpuModel gpu_model : {GpuModel::H100_SXM, GpuModel::B200}) {
    ASSERT_OK_AND_ASSIGN(se::GpuTargetConfigProto proto,
                         GetGpuTargetConfig(gpu_model));
    ASSERT_OK_AND_ASSIGN(Compiler::GpuTargetConfig target_config,
                         Compiler::GpuTargetConfig::FromProto(proto));
    CublasLtBackend backend(/*stream_executor=*/nullptr, &debug_options_,
                            &compiler_, &target_config, &mlir_context_);

    for (const MeasuredGemm& gemm : kMeasuredGemms) {
      const std::optional<double> measured_us =
          gpu_model == GpuModel::H100_SXM ? gemm.h100_us : gemm.b200_us;
      if (!measured_us.has_value()) {
        continue;
      }
      const std::string hlo = absl::Substitute(
          kMeasuredGemmHlo, gemm.type, gemm.m, gemm.n, gemm.k, gemm.epilogue);
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                           ParseAndReturnVerifiedModule(hlo));
      ASSERT_OK_AND_ASSIGN(
          std::vector<std::optional<absl::Duration>> estimates,
          backend.EstimateConfigs(
              *module->entry_computation()->root_instruction()->operand(0),
              {&gemm_config}));
      ASSERT_EQ(estimates.size(), 1);
      EXPECT_THAT(
          estimates[0],
          Optional(AllOf(Gt(absl::Microseconds(*measured_us / kTolerance)),
                         Lt(absl::Microseconds(*measured_us * kTolerance)))));
    }
  }
}

TEST_F(CublasLtBackendTest, EstimateConfigsReturnsErrorForUnsupportedInputs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kCublasLtCustomCallHlo));
  const HloInstruction& instr =
      *hlo_module->entry_computation()->root_instruction()->operand(0);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> gemm_config,
                       backend_.GetDefaultConfig(instr));

  BackendConfig wrong_kind;
  wrong_kind.mutable_triton()->set_block_m(64);
  EXPECT_THAT(backend_.EstimateConfigs(instr, {gemm_config.get(), &wrong_kind}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unsupported_module,
                       ParseAndReturnVerifiedModule(kUnsupportedHlo));
  EXPECT_THAT(backend_.EstimateConfigs(
                  *unsupported_module->entry_computation()->root_instruction(),
                  {gemm_config.get()}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(CublasLtBackendTest, EstimateConfigsFailsWithoutMlirContext) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kCublasLtCustomCallHlo));
  const HloInstruction& instr =
      *hlo_module->entry_computation()->root_instruction()->operand(0);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> gemm_config,
                       backend_.GetDefaultConfig(instr));

  CublasLtBackend backend_without_mlir(/*stream_executor=*/nullptr,
                                       &debug_options_, &compiler_,
                                       &target_config_);
  EXPECT_THAT(backend_without_mlir.EstimateConfigs(instr, {gemm_config.get()}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}
}  // namespace
}  // namespace gpu
}  // namespace xla
