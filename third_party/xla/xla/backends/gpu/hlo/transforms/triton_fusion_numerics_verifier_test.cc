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

#include "xla/backends/gpu/hlo/transforms/triton_fusion_numerics_verifier.h"

#include <memory>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/core/autotuner/profiler.h"
#include "xla/backends/gpu/core/autotuner/gpu_profiler.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::mlir::MLIRContext;

class TritonFusionNumericsVerifierTest
    : public HloTestBase,
      public ::testing::WithParamInterface<PrimitiveType> {
 public:
  void SetUp() override {
    HloTestBase::SetUp();
    se::Platform* platform = PlatformUtil::GetPlatform("gpu").value();
    auto executors_or = PlatformUtil::GetStreamExecutors(platform);
    EXPECT_OK(executors_or);
    stream_executor_ = executors_or->at(0);
    allocator_ =
        std::make_unique<se::StreamExecutorAddressAllocator>(stream_executor_);
    alias_info_ = std::make_unique<GpuAliasInfo>(
        stream_executor_->GetDeviceDescription());
  }
  DebugOptions GetDebugOptionsForTest() const override {
    auto options = HloTestBase::GetDebugOptionsForTest();
    options.set_xla_gpu_verify_triton_fusion_numerics(true);
    // TODO: b/509502550 - remove the flag and disable tests that use
    // multi-output fusions when removing the feature.
    options.set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
    return options;
  }

 protected:
  std::unique_ptr<xla::HloModule> Module(absl::string_view hlo_text_template,
                                         absl::string_view type,
                                         int value = 0) {
    auto m = ParseAndReturnVerifiedModule(
        absl::Substitute(hlo_text_template, type, value),
        GetModuleConfigForTest());
    EXPECT_OK(m);
    return std::move(m.value());
  }

  const HloFusionInstruction* TritonFusion(const xla::HloModule& module) {
    const HloFusionInstruction* fusion_result = nullptr;

    absl::Status res =
        triton_fusion_numerics_pass_internal::ForAllTritonFusions(
            module, /*execution_threads=*/{},
            [&](const HloFusionInstruction& fusion) -> absl::Status {
              EXPECT_EQ(fusion_result, nullptr);
              fusion_result = &fusion;
              return absl::OkStatus();
            });
    return fusion_result;
  }

  MLIRContext mlir_context_;
  se::StreamExecutor* stream_executor_;
  std::unique_ptr<se::DeviceAddressAllocator> allocator_;
  std::unique_ptr<GpuAliasInfo> alias_info_;
};

constexpr absl::string_view kSoftmaxHlo = R"(
HloModule softmax
max_computation {
  arg_0 = $0[] parameter(0)
  arg_1 = $0[] parameter(1)
  ROOT maximum = $0[] maximum(arg_0, arg_1)
}
add_computation {
  arg_0.1 = $0[] parameter(0)
  arg_1.1 = $0[] parameter(1)
  ROOT add = $0[] add(arg_0.1, arg_1.1)
}
triton_softmax_computation {
  param_0 = $0[127,125]{1,0} parameter(0)
  constant_neg_inf = $0[] constant(-inf)
  reduce = $0[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = $0[127,125]{1,0} broadcast(reduce), dimensions={0}
  subtract = $0[127,125]{1,0} subtract(param_0, broadcast)
  exponential = $0[127,125]{1,0} exponential(subtract)
  constant_zero = $0[] constant(0)
  second_reduce = $0[127]{0} reduce(exponential, constant_zero), dimensions={1}, to_apply=add_computation
  second_broadcast = $0[127,125]{1,0} broadcast(second_reduce), dimensions={0}
  ROOT divide = $0[127,125]{1,0} divide(exponential, second_broadcast)
}
ENTRY main{
  p = $0[127,125] parameter(0)
  ROOT triton_softmax = $0[127,125] fusion(p), kind=kCustom,
    calls=triton_softmax_computation, backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1","125"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1"}}}
})";

TEST_P(TritonFusionNumericsVerifierTest, Softmax) {
  auto module = Module(kSoftmaxHlo,
                       primitive_util::LowercasePrimitiveTypeName(GetParam()));

  EXPECT_NE(TritonFusion(*module), nullptr);
  auto verifier = TritonFusionNumericsVerifier(
      *stream_executor_, allocator_.get(), alias_info_.get(), &mlir_context_);
  EXPECT_OK(verifier.Run(module.get(), /*execution_threads=*/{}));
}

TEST_P(TritonFusionNumericsVerifierTest, DotAlgorithms) {
  if (GetParam() == F64) {
    // 'Algorithm not supported by the ElementalDotEmitter:
    // ALG_DOT_F64_F64_F64'.
    GTEST_SKIP() << "Skipping test for F64.";
  }
  constexpr absl::string_view kHlo = R"hlo(
fdot {
  fdot.p0 = $0[16,16] parameter(0)
  fdot.p1 = $0[16,16] parameter(1)
  abs = $0[16,16] abs(fdot.p1)
  ROOT fdot.root = $0[16,16]{1,0} dot(fdot.p0, abs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_$0_$0_$0,
    backend_config={"sizes":["16"]}
}

ENTRY entry {
  entry.p0 = $0[16,16] parameter(0)
  entry.p1 = $0[16,16] parameter(1)
  ROOT fusion = $0[16,16] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fdot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["16","16"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})hlo";
  auto module =
      Module(kHlo, primitive_util::LowercasePrimitiveTypeName(GetParam()));

  EXPECT_NE(TritonFusion(*module), nullptr);
  auto verifier = TritonFusionNumericsVerifier(
      *stream_executor_, allocator_.get(), alias_info_.get(), &mlir_context_);
  EXPECT_OK(verifier.Run(module.get(), /*execution_threads=*/{}));
}

// TODO: b/502910372 - support multi-output fusions.
TEST_P(TritonFusionNumericsVerifierTest, DISABLED_MultiOutput) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m
fusion_computation {
  param_0 = $0[127,125]{1,0} parameter(0)
  exponential = $0[127,125]{1,0} exponential(param_0)
  negate = $0[127,125]{1,0} negate(exponential)
  ROOT res = ($0[127,125]{1,0}, $0[127,125]{1,0}) tuple(exponential, negate)
}

ENTRY main{
  p = $0[127,125] parameter(0)
  ROOT result = ($0[127,125], $0[127,125]) fusion(p), kind=kCustom,
    calls=fusion_computation, backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1","125"]}, {"sizes":["1","125"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1"}}}
})hlo";
  auto module =
      Module(kHlo, primitive_util::LowercasePrimitiveTypeName(GetParam()));

  EXPECT_NE(TritonFusion(*module), nullptr);
  auto verifier = TritonFusionNumericsVerifier(
      *stream_executor_, allocator_.get(), alias_info_.get(), &mlir_context_);
  EXPECT_OK(verifier.Run(module.get(), /*execution_threads=*/{}));
}

TEST_P(TritonFusionNumericsVerifierTest, DotOfConcatenate) {
  constexpr absl::string_view kMultiOutputFusionHloText = R"(
HloModule m
gemm_computation (p0: bf16[128,512], p1: bf16[256,512], p2: bf16[512,512]) -> bf16[384,512] {
  p0 = bf16[128,512]{1,0} parameter(0)
  p1 = bf16[256,512]{1,0} parameter(1)
  p2 = bf16[512,512]{1,0} parameter(2)
  concat = bf16[384,512]{1,0} concatenate(p0, p1), dimensions={0}
  ROOT dot = bf16[384,512]{1,0} dot(concat, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={"sizes":["32"]}
}

ENTRY main (p0: bf16[128,512], p1: bf16[256,512], p2: bf16[512,512]) -> bf16[384,512] {
  p0 = bf16[128,512]{1,0} parameter(0)
  p1 = bf16[256,512]{1,0} parameter(1)
  p2 = bf16[512,512]{1,0} parameter(2)
  ROOT gemm_f = bf16[384,512]{1,0} fusion(p0, p1, p2),
    kind=kCustom, calls=gemm_computation, backend_config={
    "operation_queue_id":"0",
    "fusion_backend_config":{
      "kind":"__triton_nested_gemm_fusion",
      "block_level_fusion_config":{
        "num_warps":"8",
        "output_tiles":[{"sizes":["128","256"]}],
        "num_ctas":1,
        "num_stages":$1,
        "is_tma_allowed":false}}}
}
)";
  se::Platform* platform = PlatformUtil::GetPlatform("gpu").value();
  int num_stages = platform->id() == se::rocm::kROCmPlatformId ? 2 : 4;
  auto module = Module(kMultiOutputFusionHloText,
                       primitive_util::LowercasePrimitiveTypeName(GetParam()),
                       num_stages);

  EXPECT_NE(TritonFusion(*module), nullptr);
  auto verifier = TritonFusionNumericsVerifier(
      *stream_executor_, allocator_.get(), alias_info_.get(), &mlir_context_);
  EXPECT_OK(verifier.Run(module.get(), /*execution_threads=*/{}));
}

TEST_F(TritonFusionNumericsVerifierTest, DetectMismatch) {
  // This test intentionally compares two different Triton modules. This is to
  // test that the verifier functions correctly catch and report mismatches.
  //
  // Note that as part of computing the two modules below, the numerics verifier
  // pass also runs individually for each module. These runs compare the
  // modules to the corresponding emitters generated version, which matches. In
  // that sense this test covers what is being tested by `Softmax`. But
  // `Softmax` is minimal and will be easier to debug if it fails.

  auto module_f64 = Module(kSoftmaxHlo, "f64");
  auto fusion_f64 = TritonFusion(*module_f64);
  EXPECT_NE(fusion_f64, nullptr);

  auto module_f32 = Module(kSoftmaxHlo, "f32");
  auto fusion_f32 = TritonFusion(*module_f32);
  EXPECT_NE(fusion_f32, nullptr);

  const DebugOptions& debug_options = GetDebugOptionsForTest();
  ProfileOptions profile_options;
  profile_options.redzone_padding_bytes =
      debug_options.xla_gpu_redzone_padding_bytes();
  profile_options.should_init_buffers = true;

  auto profile_util =
      GpuProfiler::Create(stream_executor_, profile_options, allocator_.get());
  ASSERT_NE(profile_util, nullptr);

  auto f64_result = triton_fusion_numerics_pass_internal::CompileAndRunFusion(
      *profile_util, *fusion_f64, debug_options,
      /*disable_triton=*/false, *stream_executor_, allocator_.get(),
      alias_info_.get(), &mlir_context_);
  ASSERT_OK(f64_result);

  auto f32_result = triton_fusion_numerics_pass_internal::CompileAndRunFusion(
      *profile_util, *fusion_f32, debug_options,
      /*disable_triton=*/false, *stream_executor_, allocator_.get(),
      alias_info_.get(), &mlir_context_);
  ASSERT_OK(f32_result);

  // Compare the fusions from the different modules, triggering a mismatch.
  EXPECT_THAT(profile_util->CheckOutputBuffer(
                  *f64_result, *f32_result, debug_options.xla_autotune_rtol()),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
}

// By default, AutotunerCompileUtil filters out kernels that cause registers to
// spill. Verify that the numerics verifier still runs on those kernels.
TEST_F(TritonFusionNumericsVerifierTest,
       CompilationSucceedsEvenIfKernelWillSpillRegisters) {
  auto module = Module(R"(
HloModule m

add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

triton_softmax_computation {
  param_0 = f32[16,256000] parameter(0)
  constant_0 = f32[] constant(0)
  reduce_0 = f32[16]{0} reduce(param_0, constant_0), dimensions={1}, to_apply=add
  broadcast_0 = f32[16,256000]{1,0} broadcast(reduce_0), dimensions={0}
  ROOT multiply = f32[16,256000]{1,0} multiply(param_0, broadcast_0)
}

ENTRY main {
  param_0 = f32[16,256000] parameter(0)
  ROOT triton_softmax = f32[16,256000]{1,0} fusion(param_0), kind=kCustom,
    calls=triton_softmax_computation, backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["1","256000"]}],
          "num_warps":"16",
          "num_ctas":"1",
          "num_stages":"1"}}}
})",
                       "");

  auto verifier = TritonFusionNumericsVerifier(
      *stream_executor_, allocator_.get(), alias_info_.get(), &mlir_context_);
  EXPECT_OK(verifier.Run(module.get(), /*execution_threads=*/{}));
  auto fusion = TritonFusion(*module);
  EXPECT_NE(fusion, nullptr);

  ProfileOptions profile_options;
  profile_options.redzone_padding_bytes =
      GetDebugOptionsForTest().xla_gpu_redzone_padding_bytes();
  profile_options.should_init_buffers = true;

  auto profile_util =
      GpuProfiler::Create(stream_executor_, profile_options, allocator_.get());
  ASSERT_NE(profile_util, nullptr);

  auto compilation_result =
      triton_fusion_numerics_pass_internal::CompileAndRunFusion(
          *profile_util, *fusion, GetDebugOptionsForTest(),
          /*disable_triton=*/false, *stream_executor_, allocator_.get(),
          alias_info_.get(), &mlir_context_);

  // Verify that the compilation with default flags fails. The compilation
  // fails, because the kernel will spill registers, but the error is
  // overwritten inside the autotuner utils and returns a generic error.
  EXPECT_FALSE(compilation_result.ok());
  EXPECT_THAT(compilation_result.status(),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(compilation_result.status().message(),
              ::testing::HasSubstr("Failed to compile Triton fusion"));
}

TEST_F(TritonFusionNumericsVerifierTest, CacheIsUsed) {
  absl::string_view hlo_text = R"(
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

max {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] maximum(p0, p1)
}

reduce_0 {
  p = f32[16,16] parameter(0)
  c = f32[] constant(0)
  ROOT reduce_0 = f32[16]{0} reduce(p, c), dimensions={1}, to_apply=add
}

reduce_1 {
  p = f32[16,16] parameter(0)
  c = f32[] constant(0)
  ROOT reduce_0 = f32[16]{0} reduce(p, c), dimensions={1}, to_apply=max
}

// Identical to reduce_0.
reduce_2 {
  p = f32[16,16] parameter(0)
  c = f32[] constant(0)
  ROOT reduce_0 = f32[16]{0} reduce(p, c), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[16,16] parameter(0)
  p1 = f32[16,16] parameter(1)
  p2 = f32[16,16] parameter(2)
  r0 = f32[16] fusion(p0), kind=kCustom, calls=reduce_0, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["16"]}],"num_warps":"1","num_ctas":"1","num_stages":"1"}}}
  r1 = f32[16] fusion(p1), kind=kCustom, calls=reduce_1, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["16"]}],"num_warps":"1","num_ctas":"1","num_stages":"1"}}}
  r2 = f32[16] fusion(p2), kind=kCustom, calls=reduce_2, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["16"]}],"num_warps":"1","num_ctas":"1","num_stages":"1"}}}
  add_0_1 = f32[16] add(r0, r1)
  ROOT add_0_2 = f32[16] add(add_0_1, r2)
}
  )";

  std::unique_ptr<HloModule> module = Module(hlo_text, "");
  auto verifier = TritonFusionNumericsVerifier(
      *stream_executor_, allocator_.get(), alias_info_.get(), &mlir_context_);
  EXPECT_OK(verifier.Run(module.get(), /*execution_threads=*/{}));
  EXPECT_EQ(verifier.CacheHitsForTestingOnly(), 1);
}

TEST_F(TritonFusionNumericsVerifierTest, VerifyThatDisablingTritonIsFast) {
  // This computation results in a single Triton fusion. If that fusion is
  // compiled without Triton and without rerunning the fusion pass, the
  // resulting kernel is extremely slow and the test will timeout. This test
  // ensures that the fusion pass is rerun.
  absl::string_view hlo_text = R"(
max {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT max = f32[] maximum(p0, p1)
}

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

triton_softmax_computation {
  p0 = f32[16384,16384] parameter(0)
  reshape1 = f32[1,1,16384,16384] reshape(p0)
  reshape2 = f32[1,16384,16384] reshape(p0)
  constant3 = f32[] constant(-inf)
  reduce0 = f32[1,16384] reduce(reshape2, constant3), dimensions={2}, to_apply=max
  broadcast3 = f32[1,1,16384,16384] broadcast(reduce0), dimensions={1,2}
  sub = f32[1,1,16384,16384] subtract(reshape1, broadcast3)
  exp = f32[1,1,16384,16384] exponential(sub)
  reshape3 = f32[1,16384,16384] reshape(exp)
  constant4 = f32[] constant(0)
  reduce1 = f32[1,16384] reduce(reshape3, constant4), dimensions={2}, to_apply=add
  broadcast4 = f32[1,1,16384,16384] broadcast(reduce1), dimensions={1,2}
  ROOT div = f32[1,1,16384,16384] divide(exp, broadcast4)
}

ENTRY main {
  p = f32[16384,16384] parameter(0)
  ROOT triton_softmax = f32[1,1,16384,16384] fusion(p), kind=kCustom,
    calls=triton_softmax_computation, backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1","1","1","16384"]}],
        "num_warps":"16",
        "num_ctas":"1",
        "num_stages":"1"}}}
}
  )";
  auto module = Module(hlo_text, "");
  EXPECT_NE(TritonFusion(*module), nullptr);
  auto verifier = TritonFusionNumericsVerifier(
      *stream_executor_, allocator_.get(), alias_info_.get(), &mlir_context_);
  EXPECT_OK(verifier.Run(module.get(), /*execution_threads=*/{}));
}

INSTANTIATE_TEST_SUITE_P(TritonFusionNumericsVerifierTestSuite,
                         TritonFusionNumericsVerifierTest,
                         ::testing::Values(F32, F64));

}  // namespace
}  // namespace xla::gpu
