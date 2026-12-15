/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/backends/gpu/nvptx_compiler.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/transforms/block_scaling_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_hlo_schedule.h"
#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_latency_hiding_scheduler.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/logical_buffer.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::Contains;

int64_t CountCopies(const HloComputation& computation) {
  int64_t count = 0;
  for (const auto& instruction : computation.instructions()) {
    if (instruction->opcode() == HloOpcode::kCopy) {
      count++;
    }
  }
  return count;
}

int64_t CountCopies(const HloModule& module) {
  int64_t count = 0;
  for (const auto& computation : module.computations()) {
    count += CountCopies(*computation);
  }
  return count;
}

class NVPTXCompilerTest : public HloPjRtGpuTestBase {
 public:
  absl::StatusOr<std::unique_ptr<BufferAssignment>> AssignBuffers(
      HloModule* module) {
    constexpr uint64_t pointer_size = 4;
    const se::DeviceDescription& gpu_device_info = device_description();
    NVPTXCompiler compiler;
    std::unique_ptr<GpuAliasInfo> alias_info =
        compiler.GetAliasInfo(gpu_device_info);
    ABSL_RETURN_IF_ERROR(ScheduleGpuModule(module, pointer_size, gpu_device_info,
                                      &mlir_context_, alias_info.get())
                        .status());

    auto buffer_size_bytes_function =
        [](const BufferValue& buffer_value) -> int64_t {
      return ShapeSizeBytesFunction(pointer_size)(buffer_value.shape());
    };

    return BufferAssigner::Run(
        module, std::make_unique<SequentialHloOrdering>(module->schedule()),
        buffer_size_bytes_function, alias_info.get(),
        /*color_alignment=*/
        [](LogicalBuffer::Color) { return kXlaAllocatedBufferAlignBytes; },
        BufferAssigner::Options{});
  }

 protected:
  mlir::MLIRContext mlir_context_;
};

class NVPTXCompilerTestTriton : public NVPTXCompilerTest {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = NVPTXCompilerTest::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_cublas_fallback(false);
    return debug_options;
  }
};

constexpr absl::string_view kScaledDotHlo = R"hlo(
  ENTRY e {
    lhs = f8e4m3fn[256,128] parameter(0)
    rhs = f8e4m3fn[256,128] parameter(1)
    lhs_scale = f8e8m0fnu[8,128] parameter(2)
    rhs_scale = f8e8m0fnu[8,128] parameter(3)
    ROOT dot = bf16[128,128] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
        lhs_contracting_dims={0}, rhs_contracting_dims={0}
  })hlo";

class NVPTXCompilerScaledDotTest : public NVPTXCompilerTest {
 public:
  void SetUp() override {
    NVPTXCompilerTest::SetUp();
    if (!CudnnScaledDotHelper::IsAvailable(device_description())) {
      GTEST_SKIP() << "cuDNN scaled dot requires Blackwell and cuDNN 9.10+.";
    }
  }

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = NVPTXCompilerTest::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_scaled_dot_with_triton(false);
    debug_options.set_xla_gpu_autotune_level(0);
    return debug_options;
  }

  absl::StatusOr<std::unique_ptr<HloModule>> CompileScaledDot(
      bool disable_binary_libraries) {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options()
        .set_xla_gpu_experimental_disable_binary_libraries(
            disable_binary_libraries);
    return GetOptimizedModule(kScaledDotHlo, config);
  }

  // `triangular-solve` constrains its RHS (`dot`) to M-minor `{0,1}` layout.
  absl::StatusOr<std::unique_ptr<HloModule>> CompileMMinorScaledDot(
      absl::string_view scale_shape) {
    std::string hlo = absl::Substitute(R"hlo(
      ENTRY e {
        a = f32[128,128] parameter(0)
        lhs = f4e2m1fn[128,256] parameter(1)
        rhs = f4e2m1fn[128,256] parameter(2)
        lhs_scale = $0 parameter(3)
        rhs_scale = $0 parameter(4)
        dot = f32[128,128] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
            lhs_contracting_dims={1}, rhs_contracting_dims={1}
        ROOT trsm = f32[128,128] triangular-solve(a, dot),
            lower=true, unit_diagonal=true, transpose_a=NO_TRANSPOSE
      })hlo",
                                       scale_shape);
    return GetOptimizedModule(hlo, GetModuleConfigForTest());
  }
};

// ContainsInstrWithOpcode recurses into called computations.
bool HasScaledDot(const HloModule& module) {
  return hlo_query::ContainsInstrWithOpcode(module.entry_computation(),
                                            {HloOpcode::kScaledDot});
}

bool HasDot(const HloModule& module) {
  return hlo_query::ContainsInstrWithOpcode(module.entry_computation(),
                                            {HloOpcode::kDot});
}

bool HasCublasLtMatmul(const HloModule& module) {
  return absl::c_any_of(module.computations(), [](const HloComputation* comp) {
    return absl::c_any_of(comp->instructions(), [](const HloInstruction* hlo) {
      return IsCublasLtMatmul(*hlo);
    });
  });
}

bool HasCudnnFusion(const HloModule& module) {
  return absl::c_any_of(
      module.entry_computation()->instructions(),
      [](const HloInstruction* instr) { return IsCudnnFusion(*instr); });
}

TEST_F(NVPTXCompilerScaledDotTest, ScaledDotIsLoweredToCudnnFusion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       CompileScaledDot(/*disable_binary_libraries=*/false));
  EXPECT_TRUE(HasCudnnFusion(*module));
  EXPECT_TRUE(HasScaledDot(*module));
  EXPECT_FALSE(absl::c_any_of(module->entry_computation()->instructions(),
                              HloPredicateIsOp<HloOpcode::kScaledDot>));
}

TEST_F(NVPTXCompilerScaledDotTest,
       ScaledDotIsDecomposedWithoutBinaryLibraries) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       CompileScaledDot(/*disable_binary_libraries=*/true));
  EXPECT_FALSE(HasCudnnFusion(*module));
  EXPECT_FALSE(HasScaledDot(*module));
  EXPECT_TRUE(HasDot(*module));
}

TEST_F(NVPTXCompilerScaledDotTest, MMinorMxfp4FallsBackToCublasLt) {
  // NVFP4 accepts M-minor output, confirming `dot` survives pre-layout and gets
  // `{0,1}` layout; CUDNN_FISSION rejects M-minor MXFP4, so CUBLASLT_FISSION
  // lowers it to a GEMM.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> nvfp4_module,
                       CompileMMinorScaledDot("f8e4m3fn[128,16]"));
  EXPECT_TRUE(HasCudnnFusion(*nvfp4_module));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mxfp4_module,
                       CompileMMinorScaledDot("f8e8m0fnu[128,8]"));
  EXPECT_FALSE(HasCudnnFusion(*mxfp4_module));
  EXPECT_FALSE(HasScaledDot(*mxfp4_module));
  EXPECT_TRUE(HasCublasLtMatmul(*mxfp4_module));
}

TEST_F(NVPTXCompilerScaledDotTest,
       ScaledDotIsDecomposedWhenCudnnFissionExcludedFromAutotuneBackends) {
  HloModuleConfig config = GetModuleConfigForTest();
  auto* backends =
      config.mutable_debug_options().mutable_xla_config_assigner_backends();
  backends->Clear();
  backends->Add(autotuner::Backend::CUBLASLT);
  backends->Add(autotuner::Backend::CUBLASLT_FISSION);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kScaledDotHlo, config));
  EXPECT_FALSE(HasCudnnFusion(*module));
  EXPECT_FALSE(HasScaledDot(*module));
  EXPECT_TRUE(HasCublasLtMatmul(*module));
}

// Plain CUDNN only tunes kDot fusions (not kScaledDot), so when TRITON is
// excluded by autotune_backends or disabled by deterministic mode, the scaled
// dot must decompose pre-layout.
TEST_F(NVPTXCompilerScaledDotTest,
       ScaledDotIsDecomposedWhenTritonDisabledByAutotuneFlags) {
  auto make_config = [&]() {
    HloModuleConfig config = GetModuleConfigForTest();
    DebugOptions& opts = config.mutable_debug_options();
    opts.set_xla_gpu_experimental_scaled_dot_with_triton(true);
    opts.set_xla_gpu_cudnn_gemm_fusion_level(2);
    opts.clear_xla_config_assigner_backends();
    opts.add_xla_config_assigner_backends(autotuner::Backend::CUDNN);
    return config;
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> excluded_module,
                       GetOptimizedModule(kScaledDotHlo, make_config()));
  EXPECT_FALSE(HasScaledDot(*excluded_module));
  EXPECT_TRUE(HasCudnnFusion(*excluded_module));

  HloModuleConfig deterministic = make_config();
  deterministic.mutable_debug_options().add_xla_config_assigner_backends(
      autotuner::Backend::TRITON);
  deterministic.mutable_debug_options().set_xla_gpu_deterministic_ops(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> deterministic_module,
                       GetOptimizedModule(kScaledDotHlo, deterministic));
  EXPECT_FALSE(HasScaledDot(*deterministic_module));
  EXPECT_TRUE(HasCudnnFusion(*deterministic_module));
}

// Without GemmFusion, neither Triton nor CUDNN_FISSION can see the scaled dot.
TEST_F(NVPTXCompilerScaledDotTest, ScaledDotIsDecomposedWithoutTritonGemm) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_enable_triton_gemm(false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kScaledDotHlo, config));
  EXPECT_FALSE(HasCudnnFusion(*module));
  EXPECT_FALSE(HasScaledDot(*module));
  EXPECT_TRUE(HasCublasLtMatmul(*module));
}

// Deviceless cuDNN compilation is off unless explicitly set to AUTO or ALWAYS,
// so the scaled dot must decompose before reaching CUDNN_FISSION.
TEST_F(NVPTXCompilerScaledDotTest,
       ScaledDotIsDecomposedInDevicelessCompilation) {
  for (auto mode : {DebugOptions::CUDNN_DEVICELESS_COMPILATION_UNSET,
                    DebugOptions::CUDNN_DEVICELESS_COMPILATION_DISABLED}) {
    SCOPED_TRACE(DebugOptions::CudnnDevicelessCompilationMode_Name(mode));
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options()
        .set_xla_gpu_cudnn_deviceless_compilation_mode(mode);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> parsed,
                         ParseAndReturnVerifiedModule(kScaledDotHlo, config));
    Compiler::CompileOptions options;
    options.gpu_topology = GetSingleDeviceGpuTopology("", gpu_target_config());
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        compiler()->RunHloPasses(std::move(parsed),
                                 /*executor=*/nullptr, options));
    EXPECT_FALSE(HasCudnnFusion(*module));
    EXPECT_FALSE(HasScaledDot(*module));
    EXPECT_TRUE(HasDot(*module));
  }
}

TEST_F(NVPTXCompilerScaledDotTest, Nvfp4ScaledDotSurvivesWhenTritonEnabled) {
  constexpr absl::string_view kNvfp4Hlo = R"hlo(
    ENTRY e {
      lhs = f4e2m1fn[128,256] parameter(0)
      rhs = f4e2m1fn[128,256] parameter(1)
      lhs_scale = f8e4m3fn[128,16] parameter(2)
      rhs_scale = f8e4m3fn[128,16] parameter(3)
      ROOT dot = bf16[128,128] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
          lhs_contracting_dims={1}, rhs_contracting_dims={1}
    })hlo";
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options()
      .set_xla_gpu_experimental_scaled_dot_with_triton(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kNvfp4Hlo, config));
  EXPECT_TRUE(HasScaledDot(*module));
  EXPECT_FALSE(HasCublasLtMatmul(*module));
}

TEST_F(NVPTXCompilerScaledDotTest, ScaledDotAutotunesBetweenTritonAndCudnn) {
  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions& opts = config.mutable_debug_options();
  opts.set_xla_gpu_experimental_scaled_dot_with_triton(true);
  opts.set_xla_gpu_autotune_level(4);
  opts.set_xla_gpu_crash_on_verification_failures(true);
  opts.set_xla_gpu_cublas_fallback(false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(kScaledDotHlo, config));
  EXPECT_TRUE(HasScaledDot(*module));
  EXPECT_FALSE(HasCublasLtMatmul(*module));
}

TEST_F(NVPTXCompilerTest, AllReducePerformedInplace) {
  const absl::string_view hlo_string = R"(
HloModule Module, input_output_alias={ {}: (0, {}, may-alias) }

summit {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY entry {
  param0 = f32[128] parameter(0)
  ROOT allreduce = f32[128] all-reduce(param0),
    replica_groups={}, to_apply=summit
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(auto buffer_assignment, AssignBuffers(module.get()));

  HloInstruction* all_reduce = module->entry_computation()->root_instruction();
  EXPECT_TRUE(buffer_assignment->SharesTopLevelSlice(all_reduce,
                                                     all_reduce->operand(0)));
}

TEST_F(NVPTXCompilerTest, AllReducePerformedInplaceTwoOperands) {
  const absl::string_view hlo_string = R"(
HloModule Module,
  input_output_alias={ {0}: (0, {}, may-alias), {1}: (1, {}, may-alias) }

summit {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY entry {
  param0 = f32[128] parameter(0)
  param1 = f32[128] parameter(1)
  ROOT allreduce = (f32[128], f32[128]) all-reduce(param0, param1),
    replica_groups={}, to_apply=summit
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(auto buffer_assignment, AssignBuffers(module.get()));

  HloInstruction* all_reduce = module->entry_computation()->root_instruction();
  EXPECT_TRUE(buffer_assignment->SharesSliceAtIndex(
      all_reduce, {0}, all_reduce->operand(0), {}));
  EXPECT_TRUE(buffer_assignment->SharesSliceAtIndex(
      all_reduce, {1}, all_reduce->operand(1), {}));
}

TEST_F(NVPTXCompilerTestTriton,
       DotDimensionAreSortedBeforePaddingForCublasEnablingTritonFusion) {
  const absl::string_view hlo_string = R"(
ENTRY e {
 p0 = f16[11,22,33,44] parameter(0)
 p1 = s8[11,22,33,44] parameter(1)
 p1c = f16[11,22,33,44] convert(p1)
 ROOT d = f16[11,22,44,44] dot(p0, p1c),
  lhs_batch_dims={0,1}, lhs_contracting_dims={2},
  rhs_batch_dims={0,1}, rhs_contracting_dims={2}
})";

  se::CudaComputeCapability cc = device_description().cuda_compute_capability();

  if (cc.IsAtLeastAmpere()) {
    MatchOptimizedHlo(hlo_string, R"(
; CHECK: ENTRY
; CHECK: __triton_nested_gemm_fusion
    )");
  } else {
    MatchOptimizedHlo(hlo_string, R"(
; CHECK-NOT: triton
    )");
  }
}

TEST_F(NVPTXCompilerTest, RemovesUnnecessaryCopyInPostSchedulingPipelines) {
  const absl::string_view hlo_text = R"(
HloModule all_gather_overlapping, is_scheduled=true

condition {
  input_tuple = (f32[1,128], f32[2,128], pred[]) parameter(0)
  ROOT cond = pred[] get-tuple-element(input_tuple), index=2
}

body {
  c0 = f32[] constant(0)
  splat_c0 = f32[1,128] broadcast(c0), dimensions={}
  input_tuple = (f32[1,128], f32[2,128], pred[]) parameter(0)
  param_0 = f32[1,128] get-tuple-element(input_tuple), index=0
  add = f32[1,128] add(splat_c0, param_0)
  param_1 = f32[2,128] get-tuple-element(input_tuple), index=1

  c1_s32 = s32[] constant(1)
  c0_s32 = s32[] constant(0)
  dynamic-slice = f32[1,128] dynamic-slice(param_1, c1_s32, c0_s32), dynamic_slice_sizes={1,128}

  // If a schedule was chosen where the all-gather and the dynamic-slice are not
  // intertwined, we can get rid of the copy.
  all-gather-start = (f32[1,128], f32[2,128]) all-gather-start(add), channel_id=1337, replica_groups={{0,1}}, dimensions={0}, use_global_device_ids=true
  all-gather-done = f32[2,128] all-gather-done(all-gather-start)
  copy = f32[2,128] copy(all-gather-done)

  cond = pred[] get-tuple-element(input_tuple), index=2
  ROOT output_tuple = (f32[1,128], f32[2,128], pred[]) tuple(dynamic-slice, copy, cond)
}

ENTRY main {
  param_0 = f32[1,128] parameter(0)
  param_1 = f32[2,128] parameter(1)
  param_2 = pred[] parameter(2)
  copy_param_0 = f32[1,128] copy(param_0)
  copy_param_1 = f32[2,128] copy(param_1)
  tuple = (f32[1,128], f32[2,128], pred[]) tuple(copy_param_0, copy_param_1, param_2)
  while = (f32[1,128], f32[2,128], pred[]) while(tuple), condition=condition, body=body
  get-tuple-element = f32[1,128]{1,0} get-tuple-element((f32[1,128]{1,0}, f32[2,128]{1,0}, pred[]) while), index=0
  get-tuple-element.1 = f32[2,128]{1,0} get-tuple-element((f32[1,128]{1,0}, f32[2,128]{1,0}, pred[]) while), index=1
  get-tuple-element.2 = pred[] get-tuple-element((f32[1,128]{1,0}, f32[2,128]{1,0}, pred[]) while), index=2
  copy.3 = pred[] copy(pred[] get-tuple-element.2)
  ROOT tuple.2 = (f32[1,128]{1,0}, f32[2,128]{1,0}, pred[]) tuple(f32[1,128]{1,0} get-tuple-element, f32[2,128]{1,0} get-tuple-element.1, pred[] copy.3)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  EXPECT_EQ(CountCopies(*module), 4);

  const HloInstruction* while_op = hlo_query::GetFirstInstructionWithOpcode(
      *module->entry_computation(), HloOpcode::kWhile);
  EXPECT_EQ(while_op->while_body()->root_instruction()->operand(1)->opcode(),
            HloOpcode::kCopy);

  NVPTXCompiler compiler;
  std::unique_ptr<GpuAliasInfo> alias_info =
      compiler.GetAliasInfo(device_description());
  GpuTopology gpu_topology =
      GpuTopology(/*platform_version=*/"", 1, 1, 1, gpu_target_config());
  EXPECT_OK(compiler.RunPostSchedulingPipelines(
      module.get(), 100000, gpu_topology, alias_info.get()));
  EXPECT_EQ(CountCopies(*module), 3);
  while_op = hlo_query::GetFirstInstructionWithOpcode(
      *module->entry_computation(), HloOpcode::kWhile);
  // Make sure that the copy of the all-gather has been removed.
  EXPECT_EQ(while_op->while_body()->root_instruction()->operand(1)->opcode(),
            HloOpcode::kAllGather);
}

TEST_F(NVPTXCompilerTest,
       PostSchedulingRematerializationRespectsInPlaceDusFusion) {
  const absl::string_view hlo_text = R"hlo(
HloModule remat_inplace_dus, is_scheduled=true

%slice_fusion (p: f32[4096]) -> f32[2048] {
  %p = f32[4096]{0} parameter(0)
  ROOT %s = f32[2048]{0} slice(%p), slice={[0:2048]}
}

%concat_fusion (p: f32[4096]) -> f32[8192] {
  %p = f32[4096]{0} parameter(0)
  ROOT %c = f32[8192]{0} concatenate(%p, %p), dimensions={0}
}

%dus_fusion_body (p0: f32[4096], p1: f32[2048], p2: s32[]) -> f32[4096] {
  %p0 = f32[4096]{0} parameter(0)
  %p1 = f32[2048]{0} parameter(1)
  %p2 = s32[] parameter(2)
  ROOT %d = f32[4096]{0} dynamic-update-slice(%p0, %p1, %p2)
}

%dus_fusion_body_2 (p0: f32[4096], p1: f32[2048], p2: s32[]) -> f32[4096] {
  %p0 = f32[4096]{0} parameter(0)
  %p1 = f32[2048]{0} parameter(1)
  %p2 = s32[] parameter(2)
  ROOT %d = f32[4096]{0} dynamic-update-slice(%p0, %p1, %p2)
}

%true_branch (arg: (f32[4096])) -> (f32[4096]) {
  %arg = (f32[4096]{0}) parameter(0)
  %h = f32[4096]{0} get-tuple-element(%arg), index=0
  %zero_idx = s32[] constant(0)
  %small_reader = f32[2048]{0} fusion(%h), kind=kLoop, calls=%slice_fusion
  %big_reader = f32[8192]{0} fusion(%h), kind=kLoop, calls=%concat_fusion
  %upd = f32[2048]{0} custom-call(%small_reader, %big_reader), custom_call_target="Gemm"
  %dus_fusion = f32[4096]{0} fusion(%h, %upd, %zero_idx), kind=kLoop, calls=%dus_fusion_body
  %mid = f32[1024]{0} custom-call(%dus_fusion), custom_call_target="Mid"
  %peak = f32[8192]{0} custom-call(%mid), custom_call_target="Peak"
  %peak_summary = f32[] custom-call(%peak), custom_call_target="PeakSummary"
  %sink = f32[2048]{0} custom-call(%peak_summary, %small_reader, %big_reader), custom_call_target="Matmul"
  %dus_fusion_2 = f32[4096]{0} fusion(%dus_fusion, %sink, %zero_idx), kind=kLoop, calls=%dus_fusion_body_2
  ROOT %out = (f32[4096]{0}) tuple(%dus_fusion_2)
}

%false_branch (arg_false: (f32[4096])) -> (f32[4096]) {
  ROOT %arg_false = (f32[4096]{0}) parameter(0)
}

ENTRY %entry {
  %cond_pred = pred[] parameter(0)
  %x = f32[4096]{0} parameter(1)
  %copy_x = f32[4096]{0} copy(%x)
  %arg = (f32[4096]{0}) tuple(%copy_x)
  %cond = (f32[4096]{0}) conditional(%cond_pred, %arg, %arg), true_computation=%true_branch, false_computation=%false_branch
  ROOT %res = f32[4096]{0} get-tuple-element(%cond), index=0
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));

  NVPTXCompiler compiler;
  std::unique_ptr<GpuAliasInfo> alias_info =
      compiler.GetAliasInfo(device_description());
  GpuTopology gpu_topology(/*platform_version=*/"", 1, 1, 1,
                           gpu_target_config());
  ASSERT_OK(compiler.RunPostSchedulingPipelines(
      module.get(), /*scheduler_mem_limit=*/80 * 1024, gpu_topology,
      alias_info.get()));

  HloComputation* true_branch = module->GetComputationWithName("true_branch");
  ASSERT_NE(true_branch, nullptr);
  const HloInstruction* h = true_branch->GetInstructionWithName("h");
  const HloInstruction* dus_fusion =
      true_branch->GetInstructionWithName("dus_fusion");
  const HloInstruction* dus_fusion_2 =
      true_branch->GetInstructionWithName("dus_fusion_2");
  const HloInstruction* sink = true_branch->GetInstructionWithName("sink");
  ASSERT_NE(h, nullptr);
  ASSERT_NE(dus_fusion, nullptr);
  ASSERT_NE(dus_fusion_2, nullptr);
  ASSERT_NE(sink, nullptr);

  // In-place DUS fusion must stay pinned and not be cloned.
  EXPECT_EQ(dus_fusion_2->operand(0), dus_fusion);
  // Small reader must not be rematerialized after the in-place overwrite.
  EXPECT_EQ(sink->operand(1)->name(), "small_reader");
  // Large reader is rematerialized from a saved copy ordered before
  // %dus_fusion.
  const HloInstruction* big_remat = sink->operand(2);
  EXPECT_EQ(big_remat->name(), "big_reader.remat");
  const HloInstruction* saved_copy = big_remat->operand(0);
  EXPECT_EQ(saved_copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(saved_copy->operand(0), h);
  EXPECT_THAT(saved_copy->control_successors(), Contains(dus_fusion));

  // Verify no reader of %h is scheduled after %dus_fusion.
  const HloInstructionSequence& sequence =
      module->schedule().sequence(true_branch);
  auto position = [&](const HloInstruction* instr) {
    return absl::c_find(sequence.instructions(), instr) -
           sequence.instructions().begin();
  };
  for (const HloInstruction* user : h->users()) {
    EXPECT_LE(position(user), position(dus_fusion))
        << user->name() << " reads %h after %dus_fusion overwrote it:\n"
        << true_branch->ToString();
  }
}

}  // namespace
}  // namespace gpu
}  // namespace xla
