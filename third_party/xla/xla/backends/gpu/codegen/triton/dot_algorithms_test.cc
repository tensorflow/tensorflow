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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "xla/array2d.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/gpu/codegen/triton/test_utils.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/profiler/kernel_name_tracer.h"
#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/dump.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tests/hlo_pjrt_interpreter_reference_mixin.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

class AlgorithmTest : public HloInterpreterReferenceMixin<GpuPjRtCodegenTest> {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = GpuPjRtCodegenTest::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_autotune_level(0);
    return debug_options;
  }

  std::string HloModuleTestName() const {
    auto test_info = ::testing::UnitTest::GetInstance()->current_test_info();
    return absl::StrReplaceAll(
        absl::StrCat(test_info->test_suite_name(), "_", test_info->name()),
        {{"/", "_"}});
  }

  stream_executor::CudaComputeCapability GetCudaComputeCapability() {
    return device_description().cuda_compute_capability();
  }

  const stream_executor::GpuComputeCapability& GpuComputeComp() {
    return device_description().gpu_compute_capability();
  }

  absl::Status CreateTritonIrFromHloTextAndFileCheckForDot(
      absl::string_view hlo_text, absl::string_view triton_fusion_name,
      absl::string_view filecheck_pattern) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo_text));
    return CreateTritonIrAndFileCheckForDot(module.get(), triton_fusion_name,
                                            filecheck_pattern);
  }
};

// In these tests, we depend on "algorithm" annotations for selecting the 6XBF16
// algorithm.
class Triton6xBF16GemmTest : public AlgorithmTest {
 protected:
  void SetUp() override {
    if (!SupportsBF16(GpuComputeComp())) {
      GTEST_SKIP() << "BF16 not supported.";
    }
  }
};

class BlasAlgorithmTest : public AlgorithmTest {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = AlgorithmTest::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_enable_triton_gemm(false);
    return debug_options;
  }
};

using TritonAlgorithmTest = AlgorithmTest;

TEST_F(AlgorithmTest, Algorithm3xBF16) {
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm3xBF16

    ENTRY e {
      p0 = f32[128,128] parameter(0)
      p1 = f32[128,128] parameter(1)
      ROOT dot = f32[128,128] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32_x3
    }
  )";
  EXPECT_TRUE(
      RunAndCompare(kHloText, ErrorSpec{/*aabs=*/0.001, /*arel=*/0.001}));
}

TEST_F(AlgorithmTest, Algorithm6xBF16) {
  if (GpuComputeComp().IsRocm() &&
      GpuComputeComp().rocm_compute_capability()->gfx9_mi200()) {
    GTEST_SKIP() << "ALG_DOT_BF16_BF16_F32_X6 not supported on MI200.";
  }
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm6xBF16

    ENTRY e {
      p0 = f32[128,128] parameter(0)
      p1 = f32[128,128] parameter(1)
      ROOT dot = f32[128,128] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32_x6
    }
  )";
  EXPECT_TRUE(
      RunAndCompare(kHloText, ErrorSpec{/*aabs=*/0.001, /*arel=*/0.001}));
}

double ComputeMse(absl::Span<const float> actual,
                  absl::Span<const double> expected) {
  CHECK_EQ(actual.size(), expected.size());
  double sum = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double d = actual[i] - expected[i];
    sum += d * d;
  }
  return sum / actual.size();
}

// Compares ALG_DOT_BF16_BF16_F32, FP8X3 and FP8X4 against an exact F64 dot of
// the same inputs, mirroring MatmulTest.Fp8xNEmulationAccuracy on TPU.
TEST_F(AlgorithmTest, AlgorithmFp8x3AndFp8x4) {
  if (!GpuComputeComp().IsCuda() ||
      !GetCudaComputeCapability().IsAtLeast(8, 9)) {
    GTEST_SKIP() << "FP8xN dot algorithms require CUDA >= 8.9.";
  }
  constexpr absl::string_view kFp8x3Hlo = R"(
    HloModule AlgorithmFp8x3Lowering
    ENTRY e {
      p0 = bf16[128,256] parameter(0)
      p1 = bf16[256,128] parameter(1)
      ROOT dot = f32[128,128] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_fp8x3
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_x3,
                       GetOptimizedModule(kFp8x3Hlo));
  ASSERT_OK_AND_ASSIGN(
      bool filecheck_ok,
      RunFileCheck(
          optimized_x3->ToString(),
          R"(CHECK-COUNT-3: custom_call_target="__cublas$lt$matmul$f8"{{.*}}"operand_precision":["HIGHEST","HIGHEST"])"));
  EXPECT_TRUE(filecheck_ok);

  constexpr int kM = 128;
  constexpr int kK = 256;
  constexpr int kN = 128;
  for (absl::string_view dtype : {"bf16", "f32"}) {
    for (auto [scale_a, scale_b] :
         {std::pair{1.0f, 1.0f}, {100.0f, 0.01f}, {0.01f, 100.0f}}) {
      Array2D<float> a(kM, kK);
      Array2D<float> b(kK, kN);
      a.FillRandom(scale_a * 0.05f, 0.0, 42);
      b.FillRandom(scale_b * 0.05f, 0.0, 43);
      Literal x = LiteralUtil::CreateR2FromArray2D(a);
      Literal y = LiteralUtil::CreateR2FromArray2D(b);
      if (dtype == "bf16") {
        ASSERT_OK_AND_ASSIGN(x, x.Convert(BF16));
        ASSERT_OK_AND_ASSIGN(y, y.Convert(BF16));
      }
      ASSERT_OK_AND_ASSIGN(Literal x64, x.Convert(F64));
      ASSERT_OK_AND_ASSIGN(Literal y64, y.Convert(F64));
      std::vector<double> ref(kM * kN, 0.0);
      for (int m = 0; m < kM; ++m) {
        for (int n = 0; n < kN; ++n) {
          for (int k = 0; k < kK; ++k) {
            ref[m * kN + n] +=
                x64.Get<double>({m, k}) * y64.Get<double>({k, n});
          }
        }
      }
      auto run = [&](absl::string_view alg) -> absl::StatusOr<Literal> {
        ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(absl::StrFormat(
                             R"(
                HloModule AlgorithmFp8xN
                ENTRY e {
                  p0 = %1$s[%2$d,%3$d] parameter(0)
                  p1 = %1$s[%3$d,%4$d] parameter(1)
                  ROOT dot = f32[%2$d,%4$d] dot(p0, p1),
                    lhs_contracting_dims={1}, rhs_contracting_dims={0},
                    algorithm=dot_bf16_bf16_%5$s
                })",
                             dtype, kM, kK, kN, alg)));
        return Execute(std::move(module), {&x, &y});
      };
      ASSERT_OK_AND_ASSIGN(Literal bf16, run("f32"));
      ASSERT_OK_AND_ASSIGN(Literal fp8x3, run("fp8x3"));
      ASSERT_OK_AND_ASSIGN(Literal fp8x4, run("fp8x4"));
      const double bf16_mse = ComputeMse(bf16.data<float>(), ref);
      const double fp8x3_mse = ComputeMse(fp8x3.data<float>(), ref);
      const double fp8x4_mse = ComputeMse(fp8x4.data<float>(), ref);
      const std::string tag =
          absl::StrFormat("%s inputs=%s scale_a=%g scale_b=%g",
                          device_description().name(), dtype, scale_a, scale_b);
      EXPECT_LT(fp8x4_mse, fp8x3_mse) << tag;
      ASSERT_OK_AND_ASSIGN(
          Literal expected,
          LiteralUtil::CreateR1<double>(ref).Reshape({kM, kN}));
      ASSERT_OK_AND_ASSIGN(Literal fp8x3_f64, fp8x3.Convert(F64));
      ASSERT_OK_AND_ASSIGN(Literal fp8x4_f64, fp8x4.Convert(F64));
      if (dtype == "bf16") {
        if (GetCudaComputeCapability().IsAtLeastBlackwell()) {
          // Two F8E4M3FN slices hold a BF16 mantissa exactly, so with full F32
          // accumulation on Blackwell FP8X4 matches an F32 accumulated BF16
          // dot. FP8X3 drops A_low * B_low.
          EXPECT_LT(fp8x4_mse, bf16_mse) << tag;
          EXPECT_LT(fp8x4_mse, 1e-17) << tag;
          EXPECT_TRUE(LiteralTestUtil::Near(
              expected, fp8x4_f64, ErrorSpec{/*aabs=*/5e-8, /*arel=*/1e-5}))
              << tag;
        } else {
          // Hopper cuBLASLt FP8 uses a reduced precision WGMMA accumulator
          // (see b/576656261 for Triton lowering).
          EXPECT_LT(fp8x4_mse, 1e-11) << tag;
          EXPECT_TRUE(LiteralTestUtil::Near(
              expected, fp8x4_f64, ErrorSpec{/*aabs=*/1e-5, /*arel=*/1e-4}))
              << tag;
        }
        EXPECT_GT(fp8x3_mse, 2e-10) << tag;
        EXPECT_LT(fp8x3_mse, 4e-9) << tag;
        EXPECT_TRUE(LiteralTestUtil::Near(
            expected, fp8x3_f64, ErrorSpec{/*aabs=*/3e-4, /*arel=*/1e-2}))
            << tag;
      } else {
        // F32 inputs keep mantissa bits below the two slices, which both
        // algorithms drop, so they only beat a BF16 dot by rounding less.
        EXPECT_LT(fp8x4_mse, bf16_mse) << tag;
        EXPECT_LT(fp8x3_mse, bf16_mse) << tag;
        EXPECT_LT(fp8x4_mse, 3e-9) << tag;
        EXPECT_LT(fp8x3_mse, 4e-9) << tag;
        EXPECT_TRUE(LiteralTestUtil::Near(
            expected, fp8x4_f64, ErrorSpec{/*aabs=*/3e-4, /*arel=*/1e-2}))
            << tag;
        EXPECT_TRUE(LiteralTestUtil::Near(
            expected, fp8x3_f64, ErrorSpec{/*aabs=*/3e-4, /*arel=*/1e-2}))
            << tag;
      }
    }
  }
}

TEST_F(BlasAlgorithmTest, Algorithm_BF16_BF16_F32) {
  // We check that the algorithm is propagated to the BLAS call.
  // We also check that the kernel name matches the algorithm for Ampere.
  // The algorithm for Hopper is not the one we expect because it uses TF32.

  if (!SupportsBF16(GpuComputeComp())) {
    GTEST_SKIP() << "BF16 not supported.";
  }
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_BF16_BF16_F32

    ENTRY main {
      lhs = f32[8512,256]{1,0} parameter(0)
      rhs = f32[256,8512]{1,0} parameter(1)
      ROOT dot = f32[8512,8512]{1,0} dot(lhs, rhs),
          algorithm=dot_bf16_bf16_f32,
          lhs_contracting_dims={1},
          rhs_contracting_dims={0}
    }
  )";
  constexpr absl::string_view kPattern = R"(
    CHECK:  %convert{{.*}} = bf16[
    CHECK:  %convert{{.*}} = bf16[
  )";
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module->ToString(), kPattern));
  ASSERT_TRUE(ok);

  absl::StatusOr<std::unique_ptr<KernelNameTracer>> tracer =
      KernelNameTracer::Create(stream_executor_platform_id());
  if (!tracer.ok()) {
    GTEST_SKIP() << "KernelNameTracer is not implemented.";
  }
  (*tracer)->start();
  EXPECT_TRUE(Run(std::move(module), /*run_hlo_passes=*/false));
  auto kernel_names = (*tracer)->stop();

  auto cc = GetCudaComputeCapability();
  using CudaComputeCapabilities =
      stream_executor::CudaComputeCapability::CudaComputeCapabilities;
  switch (cc.major) {
    case CudaComputeCapabilities::kBlackwell:
      EXPECT_THAT(kernel_names, ::testing::UnorderedElementsAre(
                                    ::testing::HasSubstr("wrapped_convert"),
                                    ::testing::HasSubstr("wrapped_convert"),
                                    ::testing::HasSubstr("nvjet")));
      break;
    case CudaComputeCapabilities::kAmpere:
      EXPECT_THAT(kernel_names, ::testing::UnorderedElementsAre(
                                    ::testing::HasSubstr("wrapped_convert"),
                                    ::testing::HasSubstr("wrapped_convert"),
                                    ::testing::HasSubstr("gemm_bf16_")));
      break;
    case CudaComputeCapabilities::kHopper:
      // Convert to bf16+cublas works faster than dot with algorithm.
      EXPECT_THAT(kernel_names,
                  ::testing::Contains(::testing::HasSubstr("wrapped_convert"))
                      .Times(2));
      break;
    default:
      GTEST_SKIP() << "Unsupported compute capability: " << cc.major
                   << " has the kernel name: " << kernel_names[0];
  }
}

TEST_F(AlgorithmTest, Algorithm_BF16_BF16_F32_on_BF16_input_for_multiply) {
  if (!SupportsBF16(GpuComputeComp())) {
    GTEST_SKIP() << "BF16 not supported.";
  }
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_BF16_BF16_F32_with_BF16_input

    ENTRY main {
      lhs = bf16[256,8512] parameter(0)
      rhs = bf16[256,8512] parameter(1)
      ROOT dot = f32[256] dot(lhs, rhs),
          algorithm=dot_bf16_bf16_f32,
          lhs_batch_dims={0},
          rhs_batch_dims={0},
          lhs_contracting_dims={1},
          rhs_contracting_dims={1}
    }
  )";
  // Multiply on a100 operates with f32, h100 operates with bf16.
  const std::string pattern = R"(
    CHECK:    %[[multiply:.*]] = [[type:.*]][256,8512]{1,0} multiply([[type]]
    CHECK:    %[[reduce:.*]] = f32[256]{0} reduce(
  )";
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(
      auto ok,
      RunFileCheck(
          module->ToString(HloPrintOptions().set_print_operand_shape(true)),
          pattern));
  ASSERT_TRUE(ok);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), ErrorSpec{/*aabs=*/1e-7, /*arel=*/1e-7}));
}

TEST_F(BlasAlgorithmTest, Algorithm_BF16_BF16_F32_X3) {
  if (!SupportsBF16(GpuComputeComp())) {
    GTEST_SKIP() << "BF16 not supported.";
  }
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_BF16_BF16_F32_X3

    ENTRY main {
      lhs = f32[8512,256]{1,0} parameter(0)
      rhs = f32[256,8512]{1,0} parameter(1)
      ROOT dot = f32[8512,8512]{1,0} dot(lhs, rhs),
          algorithm=dot_bf16_bf16_f32_x3,
          lhs_contracting_dims={1},
          rhs_contracting_dims={0}
    }
  )";
  // Single dot was replaced with 3 dots.
  constexpr absl::string_view kPattern = R"(
    CHECK-COUNT-3: custom_call_target="__cublas${{gemm|lt\$matmul}}"
  )";

  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module->ToString(), kPattern));
  ASSERT_TRUE(ok);

  absl::StatusOr<std::unique_ptr<KernelNameTracer>> tracer =
      KernelNameTracer::Create(stream_executor_platform_id());
  if (!tracer.ok()) {
    GTEST_SKIP() << "KernelNameTracer is not implemented.";
  }
  (*tracer)->start();
  EXPECT_TRUE(Run(std::move(module), /*run_hlo_passes=*/false));
  auto kernel_names = (*tracer)->stop();

  auto cc = GetCudaComputeCapability();
  using CudaComputeCapabilities =
      stream_executor::CudaComputeCapability::CudaComputeCapabilities;
  switch (cc.major) {
    case CudaComputeCapabilities::kBlackwell:
      EXPECT_THAT(kernel_names, ::testing::UnorderedElementsAre(
                                    ::testing::HasSubstr("loop_convert_fusion"),
                                    ::testing::HasSubstr("loop_convert_fusion"),
                                    ::testing::HasSubstr("loop_select_fusion"),
                                    ::testing::HasSubstr("nvjet"),
                                    ::testing::HasSubstr("nvjet"),
                                    ::testing::HasSubstr("nvjet")));
      break;
    case CudaComputeCapabilities::kAmpere:
      EXPECT_THAT(kernel_names, ::testing::UnorderedElementsAre(
                                    ::testing::HasSubstr("loop_convert_fusion"),
                                    ::testing::HasSubstr("loop_convert_fusion"),
                                    ::testing::HasSubstr("loop_select_fusion"),
                                    ::testing::HasSubstr("gemm_bf16_"),
                                    ::testing::HasSubstr("gemm_bf16_"),
                                    ::testing::HasSubstr("gemm_bf16_")));
      break;
    case CudaComputeCapabilities::kHopper:
      EXPECT_THAT(kernel_names,
                  ::testing::Contains(::testing::Eq("loop_convert_fusion_1")));
      break;
    default:
      GTEST_SKIP() << "Unsupported compute capability: " << cc.major
                   << " has the kernel name: " << kernel_names[0];
  }
}

TEST_F(BlasAlgorithmTest, Algorithm_BF16_BF16_F32_X6) {
  if (!SupportsBF16(GpuComputeComp())) {
    GTEST_SKIP() << "BF16 not supported.";
  }
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_BF16_BF16_F32_X6

    ENTRY main {
      lhs = f32[8512,256]{1,0} parameter(0)
      rhs = f32[256,8512]{1,0} parameter(1)
      ROOT dot = f32[8512,8512]{1,0} dot(lhs, rhs),
          algorithm=dot_bf16_bf16_f32_x6,
          lhs_contracting_dims={1},
          rhs_contracting_dims={0}
    }
  )";
  // Single dot was replaced with 3 dots.
  constexpr absl::string_view kPattern = R"(
    CHECK-COUNT-6: custom_call_target="__cublas${{gemm|lt\$matmul}}"
  )";

  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module->ToString(), kPattern));
  ASSERT_TRUE(ok);

  absl::StatusOr<std::unique_ptr<KernelNameTracer>> tracer =
      KernelNameTracer::Create(stream_executor_platform_id());
  if (!tracer.ok()) {
    GTEST_SKIP() << "KernelNameTracer is not implemented.";
  }
  (*tracer)->start();
  EXPECT_TRUE(Run(std::move(module), /*run_hlo_passes=*/false));
  auto kernel_names = (*tracer)->stop();

  auto cc = GetCudaComputeCapability();
  using CudaComputeCapabilities =
      stream_executor::CudaComputeCapability::CudaComputeCapabilities;
  switch (cc.major) {
    case CudaComputeCapabilities::kBlackwell:
      EXPECT_THAT(
          kernel_names,
          ::testing::UnorderedElementsAre(
              ::testing::HasSubstr("loop_convert_fusion"),
              ::testing::HasSubstr("loop_convert_fusion"),
              ::testing::HasSubstr("loop_select_fusion"),
              ::testing::HasSubstr("nvjet"), ::testing::HasSubstr("nvjet"),
              ::testing::HasSubstr("nvjet"), ::testing::HasSubstr("nvjet"),
              ::testing::HasSubstr("nvjet"), ::testing::HasSubstr("nvjet")));
      break;
    case CudaComputeCapabilities::kAmpere:
      EXPECT_THAT(kernel_names, ::testing::UnorderedElementsAre(
                                    ::testing::HasSubstr("loop_convert_fusion"),
                                    ::testing::HasSubstr("loop_convert_fusion"),
                                    ::testing::HasSubstr("loop_select_fusion"),
                                    ::testing::HasSubstr("gemm_bf16_"),
                                    ::testing::HasSubstr("gemm_bf16_"),
                                    ::testing::HasSubstr("gemm_bf16_"),
                                    ::testing::HasSubstr("gemm_bf16_"),
                                    ::testing::HasSubstr("gemm_bf16_"),
                                    ::testing::HasSubstr("gemm_bf16_")));
      break;
    case CudaComputeCapabilities::kHopper:
      EXPECT_THAT(
          kernel_names,
          ::testing::Contains(::testing::HasSubstr("loop_convert_fusion")));
      break;
    default:
      GTEST_SKIP() << "Unsupported compute capability: " << cc.major
                   << " has the kernel name: " << kernel_names[0];
  }
}

TEST_F(BlasAlgorithmTest, Algorithm_TF32_TF32_F32_X3) {
  // We check that the algorithm is propagated to the BLAS call.
  // We also check that the kernel name matches the algorithm for Ampere.

  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_TF32_TF32_F32_X3

    ENTRY main {
      lhs = f32[8512,256]{1,0} parameter(0)
      rhs = f32[256,8512]{1,0} parameter(1)
      ROOT dot = f32[8512,8512]{1,0} dot(lhs, rhs),
          algorithm=dot_tf32_tf32_f32_x3,
          lhs_contracting_dims={1},
          rhs_contracting_dims={0}
    }
  )";
  constexpr absl::string_view kPattern = R"(
      CHECK: custom_call_target="__cublas${{gemm|lt\$matmul}}"{{.*}}"algorithm":"ALG_DOT_TF32_TF32_F32"
      CHECK: custom_call_target="__cublas${{gemm|lt\$matmul}}"{{.*}}"algorithm":"ALG_DOT_TF32_TF32_F32"
      CHECK: custom_call_target="__cublas${{gemm|lt\$matmul}}"{{.*}}"algorithm":"ALG_DOT_TF32_TF32_F32"
  )";
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module->ToString(), kPattern));
  ASSERT_TRUE(ok);

  absl::StatusOr<std::unique_ptr<KernelNameTracer>> tracer =
      KernelNameTracer::Create(stream_executor_platform_id());
  if (!tracer.ok()) {
    GTEST_SKIP() << "KernelNameTracer is not implemented.";
  }
  (*tracer)->start();
  EXPECT_TRUE(Run(std::move(module), /*run_hlo_passes=*/false));
  auto kernel_names = (*tracer)->stop();

  auto cc = GetCudaComputeCapability();
  using CudaComputeCapabilities =
      stream_executor::CudaComputeCapability::CudaComputeCapabilities;
  switch (cc.major) {
    case CudaComputeCapabilities::kBlackwell:
      EXPECT_THAT(kernel_names, ::testing::UnorderedElementsAre(
                                    ::testing::HasSubstr("loop_and_subtract"),
                                    ::testing::HasSubstr("loop_and_subtract"),
                                    ::testing::HasSubstr("loop_select_fusion"),
                                    ::testing::HasSubstr("tf32gemm"),
                                    ::testing::HasSubstr("tf32gemm"),
                                    ::testing::HasSubstr("tf32gemm")));
      break;
    case CudaComputeCapabilities::kAmpere:
      EXPECT_THAT(kernel_names, ::testing::UnorderedElementsAre(
                                    ::testing::HasSubstr("loop_and_subtract"),
                                    ::testing::HasSubstr("loop_and_subtract"),
                                    ::testing::HasSubstr("loop_select_fusion"),
                                    ::testing::HasSubstr("cutlass_80"),
                                    ::testing::HasSubstr("cutlass_80"),
                                    ::testing::HasSubstr("cutlass_80")));
      break;
    case CudaComputeCapabilities::kHopper: {
      DebugOptions debug_options = GetDebugOptionsForTest();
      ::testing::Matcher<const std::string&> dot_kernel_matcher =
          ::testing::HasSubstr("tf32f32");
      if (debug_options.xla_gpu_enable_cublaslt()) {
        dot_kernel_matcher =
            ::testing::AnyOf(::testing::HasSubstr("cutlass_80"),
                             ::testing::HasSubstr("sm90_xmma_gemm"));
      }
      EXPECT_THAT(kernel_names, ::testing::UnorderedElementsAre(
                                    ::testing::HasSubstr("loop_and_subtract"),
                                    ::testing::HasSubstr("loop_and_subtract"),
                                    ::testing::HasSubstr("loop_select_fusion"),
                                    dot_kernel_matcher, dot_kernel_matcher,
                                    dot_kernel_matcher));
      break;
    }
    default:
      GTEST_SKIP() << "Unsupported compute capability: " << cc.major
                   << " has the kernel name: " << kernel_names[0];
  }
}

TEST_F(Triton6xBF16GemmTest, Emit6xBF16GemmWhenBothInputsAreF32) {
  constexpr absl::string_view kHloText = R"(
    HloModule Emit6xBF16GemmWhenBothInputsAreF32

    triton_dot {
      p0 = f32[5,7] parameter(0)
      p1 = f32[7,33] parameter(1)
      ROOT dot = f32[5,33] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32_x6,
        backend_config={sizes:[32]}
    }

    ENTRY e {
      p0 = f32[5,7]{1,0} parameter(0)
      p1 = f32[7,33]{1,0} parameter(1)
      ROOT _ = f32[5,33] fusion(p0, p1), kind=kCustom, calls=triton_dot,
        backend_config={"fusion_backend_config": {
          kind: "__triton_nested_gemm_fusion",
          block_level_fusion_config: {
            "output_tiles":[{"sizes":["32","32"]}],
            "num_stages":1,"num_warps":1,"num_ctas":1}}}
    }
  )";
  ASSERT_OK(
      CreateTritonIrFromHloTextAndFileCheckForDot(kHloText, "triton_dot", R"(
CHECK:          %[[INFINITY:.*]] = arith.constant dense<0x7F800000> : tensor<32x32xf32>
CHECK:          %[[C0:.*]] = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
CHECK:          %[[LHS_HI_BF16:.*]] = arith.truncf %[[LHS_INPUT:.*]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK:          %[[LHS_HI_F32:.*]] = arith.extf %[[LHS_HI_BF16]] : tensor<32x32xbf16> to tensor<32x32xf32>
CHECK:          %[[LHS_MED_INPUT_F32:.*]] = arith.subf %[[LHS_INPUT]], %[[LHS_HI_F32]] : tensor<32x32xf32>
CHECK:          %[[LHS_MED_BF16:.*]] = arith.truncf %[[LHS_MED_INPUT_F32]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK:          %[[LHS_MED_F32:.*]] = arith.extf %[[LHS_MED_BF16]] : tensor<32x32xbf16> to tensor<32x32xf32>
CHECK:          %[[LHS_LOW_INPUT_F32:.*]] = arith.subf %[[LHS_MED_INPUT_F32]], %[[LHS_MED_F32]] : tensor<32x32xf32>
CHECK:          %[[LHS_LOW_BF16:.*]] = arith.truncf %[[LHS_LOW_INPUT_F32]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK:          %[[RHS_HI_BF16:.*]] = arith.truncf %[[RHS_INPUT:.*]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK:          %[[RHS_HI_F32:.*]] = arith.extf %[[RHS_HI_BF16]] : tensor<32x32xbf16> to tensor<32x32xf32>
CHECK:          %[[RHS_MED_INPUT_F32:.*]] = arith.subf %[[RHS_INPUT]], %[[RHS_HI_F32]] : tensor<32x32xf32>
CHECK:          %[[RHS_MED_BF16:.*]] = arith.truncf %[[RHS_MED_INPUT_F32]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK:          %[[RHS_MED_F32:.*]] = arith.extf %[[RHS_MED_BF16]] : tensor<32x32xbf16> to tensor<32x32xf32>
CHECK:          %[[RHS_LOW_INPUT_F32:.*]] = arith.subf %[[RHS_MED_INPUT_F32]], %[[RHS_MED_F32]] : tensor<32x32xf32>
CHECK:          %[[RHS_LOW_BF16:.*]] = arith.truncf %[[RHS_LOW_INPUT_F32]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK-COUNT-5:  %{{.*}} = tt.dot %{{.*}}, %{{.*}}, %{{.*}} : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x
CHECK:          %[[ABS:.*]] = math.absf
CHECK:          %[[CMP:.*]] = arith.cmpf ogt, %[[INFINITY]], %[[ABS]] : tensor<32x32xf32>
CHECK:          %[[SELECT:.*]] = arith.select %[[CMP]], %{{.*}}, %[[C0]] : tensor<32x32xi1>, tensor<32x32xf32>
CHECK:          %[[DOT_LAST:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[SELECT]] : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
CHECK:          %[[ACC:.*]] = arith.addf %[[DOT_LAST]], %[[C0]] : tensor<32x32xf32>
    )"));

  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, ErrorSpec{/*aabs=*/1e-6,
                                                           /*arel=*/1e-6}));
}

TEST_F(Triton6xBF16GemmTest, Triton6xBF16GemmWorksForLongContractingDimension) {
  constexpr absl::string_view kHloText = R"(
    HloModule Triton6xBF16GemmWorksForLongContractingDimension

    triton_dot {
      p0 = f32[5,2048] parameter(0)
      p1 = f32[2048,33] parameter(1)
      ROOT dot = f32[5,33] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32_x6,
        backend_config={sizes:[32]}
    }

    ENTRY e {
      p0 = f32[5,2048]{1,0} parameter(0)
      p1 = f32[2048,33]{1,0} parameter(1)
      ROOT _ = f32[5,33] fusion(p0, p1), kind=kCustom, calls=triton_dot,
        backend_config={"fusion_backend_config": {
          kind: "__triton_nested_gemm_fusion",
          block_level_fusion_config: {
            "output_tiles":[{"sizes":["64","32"]}],
            "num_stages":1,"num_warps":4, "num_ctas":1}}}
    }
  )";
  ASSERT_OK(
      CreateTritonIrFromHloTextAndFileCheckForDot(kHloText, "triton_dot", R"(
CHECK-COUNT-6:  %{{.*}} = tt.dot %{{.*}}, %{{.*}}, %{{.*}} : tensor<64x32xbf16> * tensor<32x32xbf16> -> tensor<64x32xf32>
    )"));
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, ErrorSpec{/*aabs=*/1e-5,
                                                           /*arel=*/1e-5}));
}

TEST_F(Triton6xBF16GemmTest, Emit6xBF16GemmEndToEnd) {
  if (GpuComputeComp().IsRocm()) {
    GTEST_SKIP() << "ALG_DOT_BF16_BF16_F32_X6 not supported on ROCM.";
  }
  constexpr absl::string_view kHloText = R"(
    HloModule Emit6xBF16GemmEndToEnd

    ENTRY e {
      p0 = f32[5,32] parameter(0)
      p1 = f32[32,7] parameter(1)
      ROOT dot = f32[5,7] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32_x6
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> verified_module,
                       ParseAndReturnVerifiedModule(kHloText));
  CompileAndOptionallyVerifyPtx(std::move(verified_module),
                                R"(
CHECK: mma.sync.aligned.{{.*}}.row.col.f32.bf16.bf16.f32
CHECK-NOT: mma.sync.aligned.{{.*}}.row.col.f32.tf32.tf32.f32
)");
  EXPECT_TRUE(RunAndCompare(kHloText, ErrorSpec{/*aabs=*/1e-6,
                                                /*arel=*/1e-6}));
}

// In these tests, we depend on "algorithm" annotations for selecting the 3XBF16
// algorithm.
using Triton3xBF16GemmTest = AlgorithmTest;

TEST_F(Triton3xBF16GemmTest, Emit3xBF16GemmWhenBothInputsAreF32) {
  constexpr absl::string_view kHloText = R"(
    HloModule Emit3xBF16GemmWhenBothInputsAreF32

    triton_dot {
      p0 = f32[5,7] parameter(0)
      p1 = f32[7,33] parameter(1)
      ROOT dot = f32[5,33] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32_x3,
        backend_config={sizes:[32]}
    }

    ENTRY e {
      p0 = f32[5,7]{1,0} parameter(0)
      p1 = f32[7,33]{1,0} parameter(1)
      ROOT _ = f32[5,33] fusion(p0, p1), kind=kCustom, calls=triton_dot,
        backend_config={"fusion_backend_config": {
          kind: "__triton_nested_gemm_fusion",
          block_level_fusion_config: {
            "output_tiles":[{"sizes":["32","32"]}],
            "num_stages":1,"num_warps":1,"num_ctas":1}}}
    }
  )";
  ASSERT_OK(
      CreateTritonIrFromHloTextAndFileCheckForDot(kHloText, "triton_dot", R"(
CHECK:          %[[INFINITY:.*]] = arith.constant dense<0x7F800000> : tensor<32x32xf32>
CHECK:          %[[C0:.*]] = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
CHECK:          %[[LHS_HI_BF16:.*]] = arith.truncf %[[LHS_INPUT:.*]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK:          %[[LHS_HI_F32:.*]] = arith.extf %[[LHS_HI_BF16]] : tensor<32x32xbf16> to tensor<32x32xf32>
CHECK:          %[[LHS_LOW_INPUT_F32:.*]] = arith.subf %[[LHS_INPUT]], %[[LHS_HI_F32]] : tensor<32x32xf32>
CHECK:          %[[LHS_LOW_BF16:.*]] = arith.truncf %[[LHS_LOW_INPUT_F32]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK:          %[[RHS_HI_BF16:.*]] = arith.truncf %[[RHS_INPUT:.*]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK:          %[[RHS_HI_F32:.*]] = arith.extf %[[RHS_HI_BF16]] : tensor<32x32xbf16> to tensor<32x32xf32>
CHECK:          %[[RHS_LOW_INPUT_F32:.*]] = arith.subf %[[RHS_INPUT]], %[[RHS_HI_F32]] : tensor<32x32xf32>
CHECK:          %[[RHS_LOW_BF16:.*]] = arith.truncf %[[RHS_LOW_INPUT_F32]] : tensor<32x32xf32> to tensor<32x32xbf16>
CHECK-COUNT-2:  %{{.*}} = tt.dot %{{.*}}, %{{.*}}, %{{.*}} : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
CHECK:          %[[ABS:.*]] = math.absf
CHECK:          %[[CMP:.*]] = arith.cmpf ogt, %[[INFINITY]], %[[ABS]] : tensor<32x32xf32>
CHECK:          %[[SELECT:.*]] = arith.select %[[CMP]], %{{.*}}, %[[C0]] : tensor<32x32xi1>, tensor<32x32xf32>
CHECK:          %[[DOT_LAST:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[SELECT]] : tensor<32x32xbf16> * tensor<32x32xbf16> -> tensor<32x32xf32>
CHECK:          %[[ACC:.*]] = arith.addf %[[DOT_LAST]], %[[C0]] : tensor<32x32xf32>
    )"));

  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, ErrorSpec{/*aabs=*/1e-5,
                                                           /*arel=*/1e-5}));
}

TEST_F(Triton3xBF16GemmTest, Triton3xBF16GemmWorksForLongContractingDimension) {
  constexpr absl::string_view kHloText = R"(
    HloModule Triton3xBF16GemmWorksForLongContractingDimension

    triton_dot {
      p0 = f32[5,2048] parameter(0)
      p1 = f32[2048,33] parameter(1)
      ROOT dot = f32[5,33] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32_x3,
        backend_config={sizes:[32]}
    }

    ENTRY e {
      p0 = f32[5,2048]{1,0} parameter(0)
      p1 = f32[2048,33]{1,0} parameter(1)
      ROOT _ = f32[5,33] fusion(p0, p1), kind=kCustom, calls=triton_dot,
        backend_config={"fusion_backend_config": {
          kind: "__triton_nested_gemm_fusion",
          block_level_fusion_config: {
            "output_tiles":[{"sizes":["64","32"]}],
            "num_stages":1,"num_warps":4, "num_ctas":1}}}
    }
  )";
  ASSERT_OK(
      CreateTritonIrFromHloTextAndFileCheckForDot(kHloText, "triton_dot", R"(
CHECK-COUNT-3:  %{{.*}} = tt.dot %{{.*}}, %{{.*}}, %{{.*}} : tensor<64x32xbf16> * tensor<32x32xbf16> -> tensor<64x32xf32>
    )"));
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, ErrorSpec{/*aabs=*/1e-4,
                                                           /*arel=*/1e-4}));
}

TEST_F(Triton3xBF16GemmTest, Emit3xBF16GemmEndToEnd) {
  if (GpuComputeComp().IsRocm()) {
    GTEST_SKIP() << "ALG_DOT_BF16_BF16_F32_X3 not supported on ROCM.";
  }
  constexpr absl::string_view kHloText = R"(
    HloModule Emit3xBF16GemmEndToEnd

    ENTRY e {
      p0 = f32[5,32] parameter(0)
      p1 = f32[32,7] parameter(1)
      ROOT dot = f32[5,7] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32_x3
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> verified_module,
                       ParseAndReturnVerifiedModule(kHloText));
  CompileAndOptionallyVerifyPtx(std::move(verified_module),
                                R"(
CHECK: mma.sync.aligned.{{.*}}.row.col.f32.bf16.bf16.f32
CHECK-NOT: mma.sync.aligned.{{.*}}.row.col.f32.tf32.tf32.f32
)");
  EXPECT_TRUE(RunAndCompare(kHloText, ErrorSpec{/*aabs=*/1e-5,
                                                /*arel=*/1e-5}));
}

TEST_F(TritonAlgorithmTest, Algorithm_BF16_BF16_F32_X3) {
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_BF16_BF16_F32_X3

    ENTRY main {
      lhs = f32[8512,64]{1,0} parameter(0)
      rhs = f32[64,8512]{1,0} parameter(1)
      ROOT dot = f32[8512,8512]{1,0} dot(lhs, rhs),
          algorithm=dot_bf16_bf16_f32_x3,
          lhs_contracting_dims={1},
          rhs_contracting_dims={0}
    }
  )";
  constexpr absl::string_view kPattern =
      R"(CHECK: "kind":"__triton_nested_gemm_fusion")";
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module->ToString(), kPattern));
  EXPECT_TRUE(ok);
}

TEST_F(TritonAlgorithmTest, Algorithm_BF16_BF16_F32_X6) {
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_BF16_BF16_F32_X6

    ENTRY main {
      lhs = f32[8512,64]{1,0} parameter(0)
      rhs = f32[64,8512]{1,0} parameter(1)
      ROOT dot = f32[8512,8512]{1,0} dot(lhs, rhs),
          algorithm=dot_bf16_bf16_f32_x6,
          lhs_contracting_dims={1},
          rhs_contracting_dims={0}
    }
  )";
  constexpr absl::string_view kPattern =
      R"(CHECK: "kind":"__triton_nested_gemm_fusion")";
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module->ToString(), kPattern));
  EXPECT_TRUE(ok);
}

TEST_F(TritonAlgorithmTest, Algorithm_TF32_TF32_F32) {
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_TF32_TF32_F32

    ENTRY main {
      lhs = f32[128,256]{1,0} parameter(0)
      rhs = f32[256,128]{1,0} parameter(1)
      ROOT dot = f32[128,128]{1,0} dot(lhs, rhs),
          algorithm=dot_tf32_tf32_f32,
          lhs_contracting_dims={1},
          rhs_contracting_dims={0}
    }
  )";
  constexpr absl::string_view kPattern = R"(
    CHECK: algorithm=dot_tf32_tf32_f32
    CHECK: "kind":"__triton_nested_gemm_fusion"
  )";
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module->ToString(), kPattern));
  EXPECT_TRUE(ok);
}

TEST_F(TritonAlgorithmTest, Algorithm_TF32_TF32_F32_X3) {
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_TF32_TF32_F32_X3

    ENTRY main {
      lhs = f32[8512,64]{1,0} parameter(0)
      rhs = f32[64,8512]{1,0} parameter(1)
      ROOT dot = f32[8512,8512]{1,0} dot(lhs, rhs),
          algorithm=dot_tf32_tf32_f32_x3,
          lhs_contracting_dims={1},
          rhs_contracting_dims={0}
    }
  )";
  constexpr absl::string_view kPattern =
      R"(CHECK: "kind":"__triton_nested_gemm_fusion")";
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module->ToString(), kPattern));
  EXPECT_TRUE(ok);
}

TEST_F(TritonAlgorithmTest, Algorithm_BF16_BF16_F32) {
  if (!SupportsBF16(GpuComputeComp())) {
    GTEST_SKIP() << "BF16 not supported.";
  }
  constexpr absl::string_view kHloText = R"(
    HloModule Algorithm_BF16_BF16_F32

    ENTRY main {
      lhs = f32[8512,64]{1,0} parameter(0)
      rhs = f32[64,8512]{1,0} parameter(1)
      ROOT dot = f32[8512,8512]{1,0} dot(lhs, rhs),
          algorithm=dot_bf16_bf16_f32,
          lhs_contracting_dims={1},
          rhs_contracting_dims={0}
    }
  )";
  constexpr absl::string_view kPattern =
      R"(CHECK: "kind":"__triton_nested_gemm_fusion")";
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module->ToString(), kPattern));
  EXPECT_TRUE(ok);
}

TEST_F(TritonAlgorithmTest, Dot_BF16_X6_WithConst) {
  constexpr absl::string_view kHloText = R"(
    HloModule Dot_BF16_X6_WithConst

    triton_fusion_dot {
      p0 = f32[258,1] parameter(0)
      constant_lhs = f32[] constant(-1.22474492)
      broadcast_lhs = f32[1,1] broadcast(constant_lhs)
      dot = f32[1,258] dot(broadcast_lhs, p0),
          lhs_contracting_dims={0},
          rhs_contracting_dims={1},
          algorithm=dot_bf16_bf16_f32_x6,
          backend_config={sizes:[16]}
      constant = f32[] constant(0.282094777)
      broadcast = f32[1,258] broadcast(constant), dimensions={}
      ROOT root = f32[1,258] multiply(dot, broadcast)
    }

    ENTRY entry_computation {
      p0 = f32[258,1] parameter(0)
      ROOT root = f32[1,258] fusion(p0),
        kind=kCustom,
        calls=triton_fusion_dot,
        backend_config={
          "fusion_backend_config":{
            "kind":"__triton_nested_gemm_fusion",
            "block_level_fusion_config":{
              "output_tiles": [{"sizes": ["16","256"]}],
              "num_stages":4,
              "num_warps":4,
              "num_ctas":1
            }},
          "force_earliest_schedule":false
        }
    }
  )";
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      kHloText, ErrorSpec{/*aabs=*/1e-6, /*arel=*/1e-6}));
}

TEST_F(TritonAlgorithmTest, UnsetAlgorithmToBF16) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule UnsetAlgorithmToBF16

    triton_fusion_dot {
      p0 = f32[256,256] parameter(0)
      p1 = f32[256,256] parameter(1)
      ROOT dot = f32[256,256] dot(p0, p1),
          lhs_contracting_dims={0},
          rhs_contracting_dims={1},
          backend_config={sizes:[16]}
    }

    ENTRY entry_computation {
      p0 = f32[256,256] parameter(0)
      p1 = f32[256,256] parameter(1)
      ROOT root = f32[256,256] fusion(p0, p1),
        kind=kCustom,
        calls=triton_fusion_dot,
        backend_config={
          "fusion_backend_config":{
            "kind":"__triton_nested_gemm_fusion",
            "block_level_fusion_config":{
              "output_tiles": [{"sizes": ["256","16"]}],
              "num_stages":4,
              "num_warps":4,
              "num_ctas":1
            }},
          "force_earliest_schedule":false
        }
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_default_to_alg_dot_bf16_bf16_f32(true);
  EXPECT_OK(
      CreateTritonIrAndFileCheckForDot(module.get(), "triton_fusion_dot", R"(
      CHECK: tt.dot{{.*}}tensor<256x16xbf16> * tensor<16x16xbf16> -> tensor<256x16xf32>
    )"))
      << "Arguments should be converted to BF16.";
}

using PC = PrecisionConfig;
using ::testing::TestParamInfo;
using ::testing::WithParamInterface;

std::string AlgorithmTestParamToString(
    const TestParamInfo<PC::Algorithm>& info) {
  return AlgorithmToString(info.param);
}

class NumericTestsArguments {
 public:
  NumericTestsArguments() {
    InitInfinityArguments();
    InitNaNArguments();
    InitLargeExponentArguments();
  }
  std::vector<Literal*> infinity_arguments_ptrs() {
    return to_pointers(infinity_arguments_);
  }
  const std::vector<Literal>& infinity_arguments() {
    return infinity_arguments_;
  }
  std::vector<Literal*> nan_arguments_ptrs() {
    return to_pointers(nan_arguments_);
  }
  const std::vector<Literal>& nan_arguments() { return nan_arguments_; }
  std::vector<Literal*> large_exponent_arguments_ptr() {
    return to_pointers(large_exponent_arguments_);
  }
  const std::vector<Literal>& large_exponent_arguments() {
    return large_exponent_arguments_;
  }

  static constexpr float kLargeExponentFloat = 0x1.0103p72f;

 private:
  void InitInfinityArguments() {
    auto inf = +std::numeric_limits<float>::infinity();
    infinity_arguments_.push_back(LiteralUtil::CreateR2<float>(
        {{inf, inf, inf, inf, inf, inf, inf, inf},
         {inf, inf, inf, inf, inf, inf, inf, inf},
         {inf, inf, inf, inf, inf, inf, inf, inf},
         {inf, inf, inf, inf, inf, inf, inf, inf},
         {inf, inf, inf, inf, inf, inf, inf, inf},
         {inf, inf, inf, inf, inf, inf, inf, inf},
         {inf, inf, inf, inf, inf, inf, inf, inf},
         {inf, inf, inf, inf, inf, inf, inf, inf}}));
    auto one = 1.0f;
    infinity_arguments_.push_back(LiteralUtil::CreateR2<float>(
        {{one, one, one, one, one, one, one, one},
         {one, one, one, one, one, one, one, one},
         {one, one, one, one, one, one, one, one},
         {one, one, one, one, one, one, one, one},
         {one, one, one, one, one, one, one, one},
         {one, one, one, one, one, one, one, one},
         {one, one, one, one, one, one, one, one},
         {one, one, one, one, one, one, one, one}}));
  }
  void InitNaNArguments() {
    auto nan = std::numeric_limits<float>::quiet_NaN();
    auto inf = +std::numeric_limits<float>::infinity();
    auto one = 1.0f;
    nan_arguments_.push_back(LiteralUtil::CreateR2<float>(
        {{nan, nan, nan, nan, nan, nan, nan, nan},
         {nan, nan, nan, nan, nan, nan, nan, nan},
         {nan, nan, nan, nan, nan, nan, nan, nan},
         {nan, nan, nan, nan, nan, nan, nan, nan},
         {nan, nan, nan, nan, nan, nan, nan, nan},
         {nan, nan, nan, nan, nan, nan, nan, nan},
         {nan, nan, nan, nan, nan, nan, nan, nan},
         {nan, nan, nan, nan, nan, nan, nan, nan}}));
    nan_arguments_.push_back(LiteralUtil::CreateR2<float>(
        {{one, inf, inf, inf, inf, inf, inf, inf},
         {one, inf, inf, inf, inf, inf, inf, inf},
         {one, inf, inf, inf, inf, inf, inf, inf},
         {one, inf, inf, inf, inf, inf, inf, inf},
         {one, inf, inf, inf, inf, inf, inf, inf},
         {one, inf, inf, inf, inf, inf, inf, inf},
         {one, inf, inf, inf, inf, inf, inf, inf},
         {one, inf, inf, inf, inf, inf, inf, inf}}));
  }

  void InitLargeExponentArguments() {
    auto le = kLargeExponentFloat;
    auto one = 1.0f;
    large_exponent_arguments_.push_back(LiteralUtil::CreateR2<float>(
        {{le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one}}));
    large_exponent_arguments_.push_back(LiteralUtil::CreateR2<float>(
        {{le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one},
         {-le, one, one, one, one, one, one, one}}));
  }

  std::vector<Literal*> to_pointers(const std::vector<Literal>& literals) {
    std::vector<Literal*> result;
    absl::c_transform(
        literals, std::back_inserter(result),
        [](const Literal& literal) { return const_cast<Literal*>(&literal); });
    return result;
  }

  std::vector<Literal> infinity_arguments_;
  std::vector<Literal> nan_arguments_;
  std::vector<Literal> large_exponent_arguments_;
};

class NumericTestsForBlas : public BlasAlgorithmTest,
                            public NumericTestsArguments,
                            public WithParamInterface<PC::Algorithm> {
 public:
  NumericTestsForBlas() : BlasAlgorithmTest() {
    algorithm_ = AlgorithmToString(GetParam());
  }

  std::string HloText() const {
    return absl::StrFormat(kHloTextTemplate, HloModuleTestName(), algorithm_);
  }

  static constexpr absl::string_view kCheckTritionNestedGemm =
      R"(CHECK: __cublas${{gemm|lt\$matmul}})";

  static constexpr absl::string_view kReferenceHloText = R"(
    HloModule %s

    ENTRY e {
      p0 = f32[8,8] parameter(0)
      p1 = f32[8,8] parameter(1)
      ROOT dot = f32[8,8] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }
  )";

  // Takes the reference hlo and compiles it for cublas.
  std::unique_ptr<HloModule> GetReferenceModuleForCublas() {
    auto reference_options = GetDebugOptionsForTest();
    reference_options.set_xla_gpu_triton_gemm_any(false);
    reference_options.set_xla_gpu_enable_triton_gemm(false);
    reference_options.set_xla_gpu_cublas_fallback(true);

    HloModuleConfig config;
    config.set_debug_options(reference_options);
    config.set_replica_count(1);
    config.set_num_partitions(1);

    auto optimized_module = GetOptimizedModule(kReferenceHloText, config);
    CHECK_OK(optimized_module.status());
    return std::move(optimized_module.value());
  }

 private:
  static constexpr absl::string_view kHloTextTemplate = R"(
    HloModule %s

    ENTRY e {
      p0 = f32[8,8] parameter(0)
      p1 = f32[8,8] parameter(1)
      ROOT dot = f32[8,8] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0},
        algorithm=%s
    }
  )";

 protected:
  void SetUp() override {
    PC::Algorithm algorithm = GetParam();
    if (GpuComputeComp().IsRocm() &&
        GpuComputeComp().rocm_compute_capability()->gfx9_mi200() &&
        (algorithm == PC::ALG_DOT_BF16_BF16_F32_X3 ||
         algorithm == PC::ALG_DOT_BF16_BF16_F32_X6 ||
         algorithm == PC::ALG_DOT_BF16_BF16_F32_X9)) {
      GTEST_SKIP() << AlgorithmToString(GetParam())
                   << " not supported on MI200.";
    }
  }

  std::string algorithm_;
};

class NumericTestsForTriton : public TritonAlgorithmTest,
                              public NumericTestsArguments,
                              public WithParamInterface<PC::Algorithm> {
 public:
  NumericTestsForTriton() : TritonAlgorithmTest() {
    algorithm_ = AlgorithmToString(GetParam());
  }

  std::string HloText() const {
    return absl::StrFormat(kHloTextTemplate, HloModuleTestName(), algorithm_);
  }

  static constexpr absl::string_view kPattern =
      R"(CHECK: __triton_nested_gemm_fusion)";

 private:
  static constexpr absl::string_view kHloTextTemplate = R"(
    HloModule %s

    triton_dot {
      p0 = f32[8,8] parameter(0)
      p1 = f32[8,8] parameter(1)
      ROOT dot = f32[8,8] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        algorithm=%s
    }

    ENTRY e {
      p0 = f32[8,8]{1, 0} parameter(0)
      p1 = f32[8,8]{1, 0} parameter(1)
      ROOT _ = f32[8,8] fusion(p0, p1), kind=kCustom, calls=triton_dot,
        backend_config={"fusion_backend_config": {kind: "__triton_gemm",
        triton_gemm_config: {"block_m":32,"block_n":32,"block_k":32,
        "num_stages":1,"num_warps":1, "num_ctas":1}}}
    }
  )";
  std::string algorithm_;
};

TEST_P(NumericTestsForBlas, Infinity) {
  // hipBLASLt emulates TF32 on gfx950 and returns NaN for inf*1.
  if (GetParam() == PC::ALG_DOT_TF32_TF32_F32_X3 && GpuComputeComp().IsRocm() &&
      GpuComputeComp().rocm_compute_capability()->gfx9_mi350()) {
    GTEST_SKIP() << "hipBLASLt FAST_TF32 inf*1 returns NaN on MI350 ";
  }
  std::string hlo_text = HloText();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo_text));
  auto module_text = module->ToString();
  ASSERT_OK_AND_ASSIGN(auto ok,
                       RunFileCheck(module_text, kCheckTritionNestedGemm));
  ASSERT_TRUE(ok);

  auto reference_module = GetReferenceModuleForCublas();

  EXPECT_TRUE(RunAndCompareTwoModulesReplicated(
      std::move(reference_module), std::move(module), infinity_arguments(),
      /*run_hlo_passes=*/false,
      /*use_threads=*/false, ErrorSpec{/*aabs=*/0, /*arel=*/0}))
      << " failed for module hlo: \n"
      << module_text;
}

TEST_P(NumericTestsForBlas, NaN) {
  std::string hlo_text = HloText();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo_text));
  auto module_text = module->ToString();
  ASSERT_OK_AND_ASSIGN(auto ok,
                       RunFileCheck(module_text, kCheckTritionNestedGemm));
  ASSERT_TRUE(ok);

  auto reference_module = GetReferenceModuleForCublas();

  EXPECT_TRUE(RunAndCompareTwoModulesReplicated(
      std::move(reference_module), std::move(module), nan_arguments(),
      /*run_hlo_passes=*/false,
      /*use_threads=*/false, ErrorSpec{/*aabs=*/0, /*arel=*/0}))
      << " failed for module hlo: \n"
      << module_text;
}

TEST_P(NumericTestsForBlas, InputsWithLargeExponent) {
  std::string hlo_text = HloText();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo_text));
  auto module_text = module->ToString();
  ASSERT_OK_AND_ASSIGN(auto ok,
                       RunFileCheck(module_text, kCheckTritionNestedGemm));
  ASSERT_TRUE(ok);

  auto reference_module = GetReferenceModuleForCublas();

  EXPECT_TRUE(RunAndCompareTwoModulesReplicated(
      std::move(reference_module), std::move(module),
      large_exponent_arguments(),
      /*run_hlo_passes=*/false,
      /*use_threads=*/false,
      ErrorSpec{/*aabs=*/kLargeExponentFloat * 1e-4, /*arel=*/1e-6}))
      << " failed for module hlo: \n"
      << module_text;
}

TEST_P(NumericTestsForBlas, PrecisionCheck) {
  std::string hlo_text = HloText();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo_text));
  auto module_text = module->ToString();
  ASSERT_OK_AND_ASSIGN(auto ok,
                       RunFileCheck(module_text, kCheckTritionNestedGemm));
  ASSERT_TRUE(ok);

  auto reference_module = GetReferenceModuleForCublas();

  // No specific inputs are needed for this test.
  EXPECT_TRUE(RunAndCompareTwoModulesReplicated(
      std::move(reference_module), std::move(module),
      /*run_hlo_passes=*/false,
      /*use_threads=*/false, ErrorSpec{/*aabs=*/1e-4, /*arel=*/1e-4}))
      << " failed for module hlo: \n"
      << module_text;
}

TEST_P(NumericTestsForTriton, Infinity) {
  // The test proves that Triton can handle dot for one x infinity inputs.
  // It is the tricky cases for X3 and X6 algorithms. They should mask the NaN
  // intermediate results.
  std::string hlo_text = HloText();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo_text));
  auto module_text = module->ToString();
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module_text, kPattern));
  ASSERT_TRUE(ok);
  EXPECT_TRUE(RunAndCompareNoHloPasses(std::move(module),
                                       infinity_arguments_ptrs(),
                                       ErrorSpec{/*aabs=*/0, /*arel=*/0}))
      << " failed for module hlo: \n"
      << module_text;
}

TEST_P(NumericTestsForTriton, NaN) {
  std::string hlo_text = HloText();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo_text));

  auto module_text = module->ToString();
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module_text, kPattern));
  ASSERT_TRUE(ok);
  EXPECT_TRUE(RunAndCompareNoHloPasses(std::move(module), nan_arguments_ptrs(),
                                       ErrorSpec{/*aabs=*/0, /*arel=*/0}))
      << " failed for module hlo: \n"
      << module_text;
}

TEST_P(NumericTestsForTriton, InputsWithLargeExponent) {
  std::string hlo_text = HloText();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       GetOptimizedModule(hlo_text));
  auto module_text = module->ToString();
  ASSERT_OK_AND_ASSIGN(auto ok, RunFileCheck(module_text, kPattern));
  ASSERT_TRUE(ok);

  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), large_exponent_arguments_ptr(),
      ErrorSpec{/*aabs=*/kLargeExponentFloat * 1e-4, /*arel=*/1e-6}))
      << " failed for module hlo: \n"
      << module_text;
}

INSTANTIATE_TEST_SUITE_P(NumericTestsForBlas, NumericTestsForBlas,
                         ::testing::ValuesIn({PC::ALG_DOT_TF32_TF32_F32_X3,
                                              PC::ALG_DOT_BF16_BF16_F32_X3,
                                              PC::ALG_DOT_BF16_BF16_F32_X6,
                                              PC::ALG_DOT_BF16_BF16_F32_X9}),
                         AlgorithmTestParamToString);

INSTANTIATE_TEST_SUITE_P(NumericTestsForTriton, NumericTestsForTriton,
                         ::testing::ValuesIn({PC::ALG_DOT_BF16_BF16_F32_X3,
                                              PC::ALG_DOT_BF16_BF16_F32_X6,
                                              PC::ALG_DOT_BF16_BF16_F32_X9,
                                              PC::ALG_DOT_TF32_TF32_F32_X3}),
                         AlgorithmTestParamToString);

// Collects the results of a test. The results can be dumped in CSV format.
class CSVWriter {
 public:
  // Appends a value to the current row. If there is no current row, creates a
  // new one.
  template <typename V>
  void appendValue(V v) {
    if (results_.empty()) {
      results_.emplace_back();
    }
    results_.back().push_back(absl::StrCat(v));
  }

  // Appends a new empty row.
  void nextRow() { results_.emplace_back(); }

  // Appends a row with the given values.
  template <typename V>
  void appendRow(std::vector<V> v) {
    results_.emplace_back();
    for (const auto& v : v) {
      results_.back().push_back(absl::StrCat(v));
    }
  }

  // Returns the results in CSV format.
  std::string GetResult(absl::string_view title,
                        absl::string_view delimiter = ", ",
                        bool separate_first_row = true) const {
    std::vector<size_t> sizes;
    size_t columns = 0;
    for (const auto& row : results_) {
      columns = std::max(columns, row.size());
      sizes.resize(columns);
      for (int i = 0; i < row.size(); ++i) {
        sizes[i] = std::max(sizes[i], row[i].size());
      }
    }
    std::string result = absl::StrCat(title, "\n");
    bool first_row = true;
    for (const auto& row : results_) {
      for (int i = 0; i < row.size(); ++i) {
        auto format = absl::StrFormat("%%%ds", sizes[i]);
        auto format_runtime = absl::ParsedFormat<'s'>::New(format);
        absl::StrAppend(&result, absl::StrFormat(*format_runtime, row[i]),
                        delimiter);
      }
      result += "\n";
      if (first_row && separate_first_row) {
        first_row = false;
        auto total_size = delimiter.size() * (columns - 1);
        for (const auto& size : sizes) {
          total_size += size;
        }
        result += std::string(total_size, '-');
        result += "\n";
      }
    }
    return result;
  }

 private:
  std::vector<std::vector<std::string>> results_;
};

// The tests builds a matrix of MxN for different tensor sizes with the values
// Yes/No/Fail for triton and blas and dumps the results in CSV format to the
// test output.
class TritonAndBlasSupportForDifferentTensorSizes
    : public WithParamInterface<PC::Algorithm>,
      public AlgorithmTest {
 public:
  static auto GetModuleConfig(const DebugOptions& debug_options) {
    HloModuleConfig config;
    config.set_debug_options(debug_options);
    config.set_replica_count(1);
    config.set_num_partitions(1);
    return config;
  }

  absl::StatusOr<std::unique_ptr<HloModule>> GetModule(
      absl::string_view hlo_template,
      const std::vector<std::pair<std::string, std::string>>& args,
      const DebugOptions& options) {
    auto config = GetModuleConfig(options);
    auto hlo_text = absl::StrReplaceAll(hlo_template, args);

    static int counter = 0;

    DumpToFileInDirOrStdout(options, ++counter, GetTestName("_"), "",
                            "hlo_text.before_passes.txt", hlo_text);
    auto module_or = GetOptimizedModule(hlo_text, config);
    if (!module_or.ok()) {
      LOG(ERROR) << "Failed to compile module: " << module_or.status();
    }
    DumpToFileInDirOrStdout(options, counter, GetTestName("_"), "",
                            "hlo_text.after_passes.txt",
                            module_or.ok() ? module_or.value()->ToString()
                                           : module_or.status().message());
    return module_or;
  };

 protected:
  void SetUp() override {
    AlgorithmTest::SetUp();
    debug_options_ = GetDebugOptionsForTest();

    triton_options_ = debug_options_;

    blas_options_ = debug_options_;
    blas_options_.set_xla_gpu_enable_triton_gemm(false);

    algorithm_ = AlgorithmToString(GetParam());
  }

  std::string GetTestName(absl::string_view delimiter) const {
    auto test_info = ::testing::UnitTest::GetInstance()->current_test_info();
    auto suite_name = test_info->test_suite_name();
    std::string test_name = test_info->name();
    return absl::StrReplaceAll(absl::StrCat(suite_name, delimiter, test_name),
                               {{"/", "_"}});
  }

  void DumpResults(const CSVWriter& csv, absl::string_view suffix) {
    auto title = absl::StrCat("Test name: ", GetTestName("."));
    auto result = csv.GetResult(title, ", ");
    LOG(ERROR) << "result: \n" << result;

    auto test_name = GetTestName("_");
    DumpToFileInDirOrStdout(debug_options_, 0, test_name, "", suffix, result);
  }

  DebugOptions debug_options_;

  DebugOptions triton_options_;

  DebugOptions blas_options_;

  std::string algorithm_;

  static constexpr absl::string_view kBlasPattern =
      "__cublas${{gemm|lt\\$matmul}}";
  static constexpr absl::string_view kTritonGemmPattern = "__triton_gemm";
  static constexpr int kMaxSize = 8192;
  static constexpr int kStepSize = 8;
  static constexpr int kMaxK = kMaxSize;
};

// The test does not fail. It just dumps the results in CSV format.
TEST_P(TritonAndBlasSupportForDifferentTensorSizes,
       DotThatWillBeConvertedToMultiply) {
  constexpr absl::string_view kHloText = R"(
    HloModule ${module_name}

    ENTRY e {
      p0 = f32[${b},${k}] parameter(0)
      p1 = f32[${b},${k}] parameter(1)
      ROOT dot = f32[${b}] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={1},
        lhs_batch_dims={0},
        rhs_batch_dims={0},
        algorithm=${algorithm}
    }
  )";
  CSVWriter csv;
  csv.appendValue("M/N");
  for (int k = 1; k <= kMaxSize; k *= kStepSize) {
    csv.appendValue(k);
  }
  for (int b = 1; b <= kMaxSize; b *= kStepSize) {
    csv.nextRow();
    csv.appendValue(b);
    for (int k = 1; k <= kMaxSize; k *= kStepSize) {
      auto run = [&](absl::string_view backend, absl::string_view pattern,
                     const DebugOptions& options) -> absl::string_view {
        auto test_name = absl::StrReplaceAll(TestName(), {{"/", "_"}});
        auto module_name =
            absl::StrCat(test_name, "_", backend, "_", b, "_", k);
        auto module = GetModule(kHloText,
                                {{"${module_name}", module_name},
                                 {"${algorithm}", algorithm_},
                                 {"${b}", absl::StrCat(b)},
                                 {"${k}", absl::StrCat(k)}},
                                options);
        if (!module.ok()) {
          return "Fail";
        }
        return absl::StrContains(module.value()->ToString(), pattern) ? " Yes"
                                                                      : "  No";
      };

      csv.appendValue(absl::StrCat(
          "('triton': ", run("triton", kTritonGemmPattern, triton_options_),
          ", 'blas': ", run("blas", kBlasPattern, blas_options_), ")"));
    }
  }
  DumpResults(csv, "backend_support_matrix");
}

// The test does not fail. It just dumps the results in CSV format.
TEST_P(TritonAndBlasSupportForDifferentTensorSizes, Regular2DDot) {
  constexpr absl::string_view kHloText = R"(
    HloModule ${module_name}

    ENTRY e {
      p0 = f32[${m},${k}] parameter(0)
      p1 = f32[${k},${n}] parameter(1)
      ROOT dot = f32[${m},${n}] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0},
        algorithm=${algorithm}
    }
  )";
  CSVWriter csv;
  csv.appendValue("M/N");
  for (int n = 1; n <= kMaxSize; n *= kStepSize) {
    csv.appendValue(n);
  }
  for (int m = 1; m <= kMaxSize; m *= kStepSize) {
    csv.nextRow();
    csv.appendValue(m);
    for (int n = 1; n <= kMaxSize; n *= kStepSize) {
      LOG(INFO) << "Running test for m=" << m << ", n=" << n;
      auto run = [&](std::string backend, absl::string_view pattern,
                     const DebugOptions& options) -> absl::string_view {
        auto test_name = absl::StrReplaceAll(TestName(), {{"/", "_"}});
        auto module_name = absl::StrCat(test_name, "_", backend, "_", m, "_",
                                        kMaxK, "_", n, "_", algorithm_);
        auto module = GetModule(kHloText,
                                {{"${module_name}", module_name},
                                 {"${algorithm}", algorithm_},
                                 {"${m}", absl::StrCat(m)},
                                 {"${n}", absl::StrCat(n)},
                                 {"${k}", absl::StrCat(kMaxK)}},
                                options);
        if (!module.ok()) {
          return "Fail";
        }
        return absl::StrContains(module.value()->ToString(), pattern) ? " Yes"
                                                                      : "  No";
      };

      csv.appendValue(absl::StrCat(
          "('triton': ", run("triton", kTritonGemmPattern, triton_options_),
          ", 'blas': ", run("blas", kBlasPattern, blas_options_), ")"));
    }
  }
  DumpResults(csv, "backend_support_matrix");
}

TEST_P(TritonAndBlasSupportForDifferentTensorSizes,
       IsDotAlgorithmSupportedByTriton) {
  // Here we test which dot algorithm is supported by triton.
  // In case of a change you need to update the expected results.
  constexpr absl::string_view kHloText = R"(
    HloModule ${module_name}

    ENTRY e {
      p0 = f32[${m},${k}] parameter(0)
      p1 = f32[${k},${n}] parameter(1)
      ROOT dot = f32[${m},${n}] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0},
        algorithm=${algorithm}
    }
  )";
  auto m = 128;
  auto n = 128;
  auto k = 128;
  auto run = [&](std::string backend,
                 const DebugOptions& options) -> absl::StatusOr<bool> {
    auto test_name = absl::StrReplaceAll(TestName(), {{"/", "_"}});
    auto module_name = absl::StrCat(test_name, "_", backend, "_", m, "_", kMaxK,
                                    "_", n, "_", algorithm_);
    auto module = GetModule(kHloText,
                            {{"${module_name}", module_name},
                             {"${algorithm}", algorithm_},
                             {"${m}", absl::StrCat(m)},
                             {"${n}", absl::StrCat(n)},
                             {"${k}", absl::StrCat(k)}},
                            options);
    if (!module.ok()) {
      return module.status();
    }
    std::string module_text = module.value()->ToString();
    if (!Run(std::move(module.value()), false)) {
      return absl::InternalError("failed to run module");
    }
    return absl::StrContains(module_text, kTritonNestedGemmFusionKind);
  };

  auto result_or_status = run("triton", triton_options_);
  switch (GetParam()) {
    case PC::ALG_UNSET:
    case PC::ALG_DOT_TF32_TF32_F32:
    case PC::ALG_DOT_TF32_TF32_F32_X3:
    case PC::ALG_DOT_BF16_BF16_F32:
    case PC::ALG_DOT_BF16_BF16_F32_X3:
    case PC::ALG_DOT_F32_F32_F32:
      ASSERT_TRUE(result_or_status.status().ok())
          << "failed to compile " << algorithm_;
      EXPECT_TRUE(result_or_status.value())
          << "wrong result for " << algorithm_;
      break;
    case PC::ALG_DOT_BF16_BF16_F32_X6:
    case PC::ALG_DOT_BF16_BF16_F32_X9:
      ASSERT_TRUE(result_or_status.status().ok())
          << "failed to compile " << algorithm_;
      EXPECT_TRUE(result_or_status.value())
          << "wrong result for " << algorithm_;
      break;
    case PC::ALG_DOT_F64_F64_F64:
      EXPECT_EQ(result_or_status.status().code(),
                absl::StatusCode::kUnimplemented);
      break;
    default:
      EXPECT_TRUE(false) << "Uncovered algorithm. Please fix: " << algorithm_;
      break;
  }
}

// Applies elementwise absolute value to all arguments to make them
// non-negative.
void MakeNonNegative(std::vector<Literal>& fake_arguments) {
  for (Literal& literal : fake_arguments) {
    absl::Span<float> data = literal.data<float>();
    for (int i = 0; i < data.size(); ++i) {
      data[i] = std::abs(data[i]);
    }
  }
}

std::vector<const Literal*> GetLiteralPointers(
    const std::vector<Literal>& fake_arguments) {
  std::vector<const Literal*> fake_argument_ptrs;
  fake_argument_ptrs.reserve(fake_arguments.size());
  for (const Literal& literal : fake_arguments) {
    fake_argument_ptrs.push_back(&literal);
  }
  return fake_argument_ptrs;
}

enum class Backend { kTriton, kBlas };

std::string BackendToString(Backend backend) {
  switch (backend) {
    case Backend::kTriton:
      return "triton";
    case Backend::kBlas:
      return "blas";
    default:
      CHECK(false) << "Uncovered backend. Please fix.";
  }
}

// Returns the maximum relative error for the algorithm, assuming that the
// majority of the error comes from rounding to narrower type, and not error
// due to floating point arithmetic calculation. I.e., we assume that:
//    <contracting dimension> << <narrowing error> / <fp arithmetic error>
// E.g., for BF16xBF16 -> F32, this would mean k << 2^-7 / 2^-23 = 64k
double GetMaxRelErrorForSmallContractingDim(Backend backend,
                                            PC::Algorithm algorithm) {
  // With `ulp` denoting the "unit in the last place", and proper floating point
  // implementation, the test does k multiplications and then k-1 additions per
  // output element. However, we also get an initial error per element due to
  // rounding to bf16, or tf32, depending on the algorithm.
  //
  // Our total error then ends up being k*ulp_f32 + 2*ulp_bf16/tf32.  We can
  // look at an example of a dot product of 2-value vectors [a,b] and [x,y], to
  // get an intuition for it:
  //  (1+ulp_f32)((1+ulp_f32)((1+ulp_bf16)a * (1+ulp_bf16)x)
  //      + (1+ulp_f32)((1+ulp_bf16)b * (1+ulp_bf16)y))
  //   = (1+ulp_f32)(1+ulp_f32)(1+ulp_bf16)(1+ulp_bf16)(ax+by)
  //  ~= (1+2ulp_f32+2ulp_bf16)(ax+by)
  //
  // In the last equality we discard any higher-order errors because they are
  // orders of magnitude smaller than the 1st-order term.
  //
  // Thus, we get 2*ulp_bf16 because the multiplication adds up the errors of
  // the factors, and addition just factors a single error term out. Then we get
  // k*ulp_f32 because each "layer" of operations adds another rounding error
  // (and we have 1 layer of multiplications and k-1 layers of additions).
  //
  // If we have a small k, such as k=8 then the error bounds are:
  //
  // BF16xBF16 -> F32: 8*2^-23 + 2*2^-7 = 2^-20 + 2^-6 ~= 1.6e-2
  // TF32xTF32 -> F32: 8*2^-23 + 2*2^-10 = 2^-20 + 2^-9 ~= 2.0e-3
  //
  // Thus, they do not actually depend on k, since f32 has much higher precision
  // than the rounding mode.
  const absl::flat_hash_map<PC::Algorithm, double> kMaxAbsRelErrorTriton = {
      {PC::ALG_UNSET, 3.3e-3},
      {PC::ALG_DOT_BF16_BF16_F32, 3.3e-3},
      {PC::ALG_DOT_TF32_TF32_F32, 2.0e-3},
      // TODO: b/407744579 - Understand what the expected error is with various
      // precision-recovering algorithms. For now we just use the errors that
      // we got assuming that the implementation is correct.
      {PC::ALG_DOT_BF16_BF16_F32_X3, 7.9e-6},
      {PC::ALG_DOT_BF16_BF16_F32_X6, 1.3e-7},
      {PC::ALG_DOT_BF16_BF16_F32_X9, 1.2e-7},
      {PC::ALG_DOT_TF32_TF32_F32_X3, 5e-7},
      {PC::ALG_DOT_F32_F32_F32, 2e-07}};

  const absl::flat_hash_map<PC::Algorithm, double> kMaxAbsRelErrorBlas = {
      {PC::ALG_UNSET, 3.3e-3},
      {PC::ALG_DOT_BF16_BF16_F32, 3.3e-3},
      {PC::ALG_DOT_TF32_TF32_F32, 4.1e-4},
      {PC::ALG_DOT_BF16_BF16_F32_X3, 2.4e-5},
      {PC::ALG_DOT_TF32_TF32_F32_X3, 5e-7},
      {PC::ALG_DOT_BF16_BF16_F32_X6, 1.6e-7},
      {PC::ALG_DOT_BF16_BF16_F32_X9, 6e-8},
      {PC::ALG_DOT_F32_F32_F32, 2e-07}};
  if (backend == Backend::kTriton) {
    auto max_rel_error_it = kMaxAbsRelErrorTriton.find(algorithm);
    CHECK(max_rel_error_it != kMaxAbsRelErrorTriton.end());
    return max_rel_error_it->second;
  }

  if (backend == Backend::kBlas) {
    auto max_rel_error_it = kMaxAbsRelErrorBlas.find(algorithm);
    CHECK(max_rel_error_it != kMaxAbsRelErrorBlas.end());
    return max_rel_error_it->second;
  }

  CHECK(false) << "Uncovered backend. Please fix.";
}

INSTANTIATE_TEST_SUITE_P(
    TritonAndBlasSupportForDifferentTensorSizes,
    TritonAndBlasSupportForDifferentTensorSizes,
    ::testing::ValuesIn(
        {PC::ALG_DOT_BF16_BF16_F32, PC::ALG_DOT_BF16_BF16_F32_X3,
         PC::ALG_DOT_BF16_BF16_F32_X6, PC::ALG_DOT_BF16_BF16_F32_X9,
         PC::ALG_DOT_F32_F32_F32, PC::ALG_DOT_TF32_TF32_F32,
         PC::ALG_DOT_TF32_TF32_F32_X3, PC::ALG_DOT_F64_F64_F64, PC::ALG_UNSET}),
    AlgorithmTestParamToString);

template <typename... Args>
void Log(absl::string_view name, const absl::FormatSpec<Args...>& format,
         const Args&... args) {
  std::cerr << "stats: " << name << " " << absl::StrFormat(format, args...)
            << "\n";
}

double CalculateStdDev(absl::Span<const double> values, double mean) {
  double sum = 0.0;
  for (int i = 0; i < values.size(); ++i) {
    sum += (values[i] - mean) * (values[i] - mean);
  }
  return std::sqrt(sum / values.size());
}

template <typename T>
std::vector<double> CalculateRelErrors(absl::Span<T> values,
                                       const std::vector<double>& ref_values) {
  std::vector<double> rel_errors;
  rel_errors.reserve(values.size());
  for (int i = 0; i < values.size(); ++i) {
    double value = values[i];
    double ref_value = ref_values[i];
    double rel_error = (value - ref_value) / ref_value;
    rel_errors.push_back(rel_error);
  }
  return rel_errors;
}

template <typename T>
void PrintStats(absl::string_view name, absl::Span<T> values,
                const std::vector<double>& expected_values) {
  // Build the histogram of the relative differences.
  std::vector<double> rel_errors = CalculateRelErrors(values, expected_values);
  double max_rel_error =
      *std::max_element(rel_errors.begin(), rel_errors.end());
  double min_rel_error =
      *std::min_element(rel_errors.begin(), rel_errors.end());
  double rel_error_range = max_rel_error - min_rel_error;
  double rel_error_sum =
      std::accumulate(rel_errors.begin(), rel_errors.end(), 0.0);
  double mean_rel_error = rel_error_sum / rel_errors.size();
  double std_dev_rel_error = CalculateStdDev(rel_errors, mean_rel_error);

  int num_bins = std::ceil(std::log2(values.size() + 1));
  double bin_width = rel_error_range / num_bins;
  std::vector<int> histogram(num_bins, 0);
  int samples_count = rel_errors.size();
  for (int i = 0; i < rel_errors.size(); ++i) {
    int bin = static_cast<int>((rel_errors[i] - min_rel_error) / bin_width);
    if (bin >= num_bins) {
      bin = num_bins - 1;
    }
    histogram[bin]++;
  }
  int max_bin_size = *std::max_element(histogram.begin(), histogram.end());
  constexpr int kMaxBarHeight = 100;
  int64_t samples = 0;
  bool median_found = false;
  std::tuple<int, double, double> median_bin;
  for (int i = 0; i < num_bins; ++i) {
    samples += histogram[i];
    double bin_start = min_rel_error + i * bin_width;
    double bin_end = min_rel_error + (i + 1) * bin_width;
    int bar_size = histogram[i] * kMaxBarHeight / max_bin_size;
    std::string bar =
        absl::StrCat(std::string(bar_size, '*'), " ", bar_size, " ");
    if (!median_found && samples >= samples_count / 2) {
      median_bin = std::make_tuple(i, bin_start, bin_end);
      median_found = true;
      bar += " <--- median";
    }
    if (mean_rel_error >= bin_start && mean_rel_error < bin_end) {
      bar += " <--- mean";
    }
    if (bin_start <= 0.0 && bin_end >= 0.0) {
      bar += " <--- zero";
    }
    std::string line =
        absl::StrFormat("%2d: [% 1.3e, % 1.3e) %7d %s\n", i, bin_start, bin_end,
                        histogram[i], bar.c_str());
    std::cerr << "hist: " << line;
  }
  double max_abs_rel_error =
      std::max(std::abs(min_rel_error), std::abs(max_rel_error));
  Log(name, "min(rel_errors), %1.3e", min_rel_error);
  Log(name, "max(rel_errors), %1.3e", max_rel_error);
  Log(name, "max(abs(rel_errors)), %1.3e", max_abs_rel_error);
  Log(name, "mean(rel_errors), %1.3e", mean_rel_error);
  Log(name, "std_dev(rel_errors), %1.3e", std_dev_rel_error);
  Log(name, "CV(rel_errors) = %1.3f", std_dev_rel_error / mean_rel_error);
  Log(name, "range(rel_errors), %1.3e", rel_error_range);
  Log(name, "median bin, %d [%1.3e - %1.3e)", std::get<0>(median_bin),
      std::get<1>(median_bin), std::get<2>(median_bin));
}

class PrecisionTests
    : public AlgorithmTest,
      public NumericTestsArguments,
      public WithParamInterface<::testing::tuple<PC::Algorithm, Backend>> {
 public:
 protected:
  std::vector<double> RunReferenceDot(
      const std::vector<const Literal*>& fake_argument_ptrs, int m_size,
      int n_size, int k_size) {
    absl::Time start = absl::Now();
    std::vector<double> ref_result(m_size * n_size, 0.0);
    auto lhs = fake_argument_ptrs[0]->data<float>();
    auto rhs = fake_argument_ptrs[1]->data<float>();
    for (int m = 0; m < m_size; ++m) {
      for (int n = 0; n < n_size; ++n) {
        for (int k = 0; k < k_size; ++k) {
          double lhs_val = lhs[m * k_size + k];
          double rhs_val = rhs[n * k_size + k];
          ref_result[m * n_size + n] += lhs_val * rhs_val;
        }
      }
    }
    auto duration = absl::Now() - start;
    std::cerr << "Reference dot took " << duration << " for " << m_size << "x"
              << n_size << "x" << k_size << "\n";
    return ref_result;
  }

  absl::Status CheckGemmPattern(const HloModule& module,
                                absl::string_view pattern) {
    ABSL_ASSIGN_OR_RETURN(bool ok, RunFileCheck(module.ToString(), pattern));
    if (!ok) {
      return absl::InternalError(
          absl::StrCat("The module does not contain the pattern: ", pattern));
    }
    return absl::OkStatus();
  }

  absl::StatusOr<std::unique_ptr<HloModule>> GetSimpleDotModule(
      int lhs_outer_dim, int rhs_outer_dim, int contracting_dim,
      PC::Algorithm algorithm, Backend backend) {
    std::string hlo_text = absl::StrReplaceAll(
        kHloTextPattern, {{"${test_name}", HloModuleTestName()},
                          {"${m}", absl::StrCat(lhs_outer_dim)},
                          {"${n}", absl::StrCat(rhs_outer_dim)},
                          {"${k}", absl::StrCat(contracting_dim)},
                          {"${algorithm}", AlgorithmToString(algorithm)}});
    HloModuleConfig config = GetModuleConfigForTest();
    auto debug_options = config.debug_options();
    if (algorithm == PC::ALG_UNSET) {
      // Here we test that the default algorithm for f32 dots is
      // ALG_DOT_BF16_BF16_F32 if the flag is set.
      debug_options.set_xla_gpu_default_to_alg_dot_bf16_bf16_f32(true);
    }
    if (backend == Backend::kTriton) {
      debug_options.set_xla_gpu_enable_triton_gemm(true);
      debug_options.set_xla_gpu_cublas_fallback(false);
    } else if (backend == Backend::kBlas) {
      debug_options.set_xla_gpu_enable_triton_gemm(false);
      debug_options.set_xla_gpu_cublas_fallback(true);
    } else {
      return absl::InvalidArgumentError("Invalid backend");
    }
    config.set_debug_options(debug_options);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     GetOptimizedModule(hlo_text, config));
    if (backend == Backend::kTriton) {
      ABSL_RETURN_IF_ERROR(CheckGemmPattern(
          *module, "CHECK: {{__triton_gemm|__triton_nested_gemm_fusion}}"));
    } else if (backend == Backend::kBlas) {
      ABSL_RETURN_IF_ERROR(
          CheckGemmPattern(*module, "CHECK: __cublas${{gemm|lt\\$matmul}}"));
    } else {
      return absl::InvalidArgumentError("Invalid backend");
    }
    return module;
  }

 private:
  static constexpr absl::string_view kHloTextPattern = R"(
    HloModule ${test_name}

    ENTRY main {
      p0 = f32[${m},${k}]{1,0} parameter(0)
      p1 = f32[${n},${k}]{1,0} parameter(1)
      ROOT %dot = f32[${m},${n}]{1,0} dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={1},
        algorithm=${algorithm}
    }
  )";
};

using ::testing::Combine;
using ::testing::Values;

std::string AlgorithmAndBackendTestParamToString(
    const TestParamInfo<::testing::tuple<PC::Algorithm, Backend>>& info) {
  PC::Algorithm algorithm = std::get<0>(info.param);
  Backend backend = std::get<1>(info.param);
  return absl::StrCat(BackendToString(backend), "_",
                      AlgorithmToString(algorithm));
}

MATCHER_P(RelativeDifferenceIsWithin, max_rel_difference, "") {
  double got = std::get<0>(arg);
  double expected = std::get<1>(arg);
  double rel_difference = std::abs((got - expected) / expected);
  *result_listener << "has relative difference " << rel_difference << " = ("
                   << got << " - " << expected << ") / " << expected
                   << " that should be within " << max_rel_difference;
  return rel_difference <= max_rel_difference;
}

TEST_P(PrecisionTests, PrecisionCheck) {
  if (GpuComputeComp().IsRocm()) {
    GTEST_SKIP() << "Precision tests is unknown for ROCM.";
  }

  PC::Algorithm algorithm = std::get<0>(GetParam());
  Backend backend = std::get<1>(GetParam());
  if (backend == Backend::kBlas && algorithm == PC::ALG_DOT_F32_F32_F32) {
    auto desc = device_description();
    std::cerr << "platform version: " << desc.platform_version();
    std::cerr << "driver version: " << desc.driver_version();
    std::cerr << "runtime version: " << desc.runtime_version();
    std::cerr << "compile_time_toolkit_version: "
              << desc.compile_time_toolkit_version();
    std::cerr << "Name: " << desc.name();
    EXPECT_THAT(absl::string_view(getenv("CUBLAS_EMULATE_SINGLE_PRECISION")),
                ::testing::Eq("1"))
        << "For F32 precision and BLAS, we want to test single precision "
           "emulation with BF16x9 cublas algorithm. It was introduced in "
           "cublas 12.9.";
    EXPECT_THAT(absl::string_view(getenv("CUBLAS_EMULATION_STRATEGY")),
                ::testing::Eq("performant"));
  }
  // Use small contracting dimensions to avoid false-negatives due to changing
  // contracting dimension tiling factors.
  constexpr int kLhsOuterDim = 1024;
  constexpr int kRhsOuterDim = 1024;
  constexpr int kContractingDim = 8;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> test_module,
                       GetSimpleDotModule(kLhsOuterDim, kRhsOuterDim,
                                          kContractingDim, algorithm, backend));
  FakeArgumentsOptions options;
  options.max_bits_of_precision = 23;
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> fake_arguments,
                       MakeFakeArguments(test_module.get(), options));
  // Ensure there are no negative arguments to avoid unbounded relative errors
  // due to subtracting two similarly large numbers.
  MakeNonNegative(fake_arguments);
  std::vector<double> ref_result =
      RunReferenceDot(GetLiteralPointers(fake_arguments), kLhsOuterDim,
                      kRhsOuterDim, kContractingDim);
  ASSERT_OK_AND_ASSIGN(auto executable, test_runner().CreateExecutable(
                                            std::move(test_module), false));
  ASSERT_OK_AND_ASSIGN(
      Literal test_result,
      test_runner().ExecuteWithExecutable(executable.get(), fake_arguments));
  std::vector<uint64_t> profile_times;
  profile_times.reserve(100);
  for (int i = 0; i < 100; ++i) {
    auto start = absl::Now();
    ASSERT_OK_AND_ASSIGN(
        Literal iter_result,
        test_runner().ExecuteWithExecutable(executable.get(), fake_arguments));
    auto elapsed = absl::Now() - start;
    profile_times.push_back(absl::ToInt64Nanoseconds(elapsed));
  }
  auto min_time = *std::min_element(profile_times.begin(), profile_times.end());
  std::cerr << "\n";
  auto name =
      absl::StrCat(BackendToString(backend), "_", AlgorithmToString(algorithm));
  PrintStats(name, test_result.data<float>(), ref_result);
  std::cerr << "stats: " << name << " min execution time, " << min_time
            << "ns\n";
  std::cerr << "stats: \n";
  EXPECT_THAT(llvm::zip(test_result.data<float>(), ref_result),
              ::testing::Each(RelativeDifferenceIsWithin(
                  GetMaxRelErrorForSmallContractingDim(backend, algorithm))));
}

TEST_P(PrecisionTests, CheckPrecisionDegradationAlongKDimension) {
  // The goal of this test is to show the precision degradation along the
  // contracting dimension. We want to check how much the relative error
  // increases as we increase the size of the contracting dimension.
  if (!VLOG_IS_ON(1)) {
    GTEST_SKIP()
        << "Precision degradation is only tested with vlog level > 0.\n"
        << "To run the test, set --v=1 and rerun the test.\n"
        << "The test is quite slow and produces output for manual inspection.";
  }
  if (GpuComputeComp().IsRocm()) {
    GTEST_SKIP() << "Precision tests is unknown for ROCM.";
  }
  Backend backend = std::get<1>(GetParam());
  if (backend == Backend::kBlas) {
    GTEST_SKIP() << "Precision degradation is only tested for Triton.";
  }
  PC::Algorithm algorithm = std::get<0>(GetParam());
  // Use small m and n and go over a range of k.
  constexpr int kMSize = 32;
  constexpr int kNSize = 32;
  constexpr int kMinKSize = 64;
  constexpr int kMaxKSize = 1024 * 1024;
  CSVWriter csv_writer;
  csv_writer.appendRow<std::string>(
      {"iterations_along_k", "max(abs(rel_errors))", "std_dev(rel_errors)"});
  for (int k = kMinKSize; k <= kMaxKSize; k *= 2) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> test_module,
        GetSimpleDotModule(kMSize, kNSize, k, algorithm, backend));
    FakeArgumentsOptions options;
    options.max_bits_of_precision = 23;
    ASSERT_OK_AND_ASSIGN(std::vector<Literal> fake_arguments,
                         MakeFakeArguments(test_module.get(), options));
    // Ensure there are no negative arguments to avoid unbounded relative errors
    // due to subtracting two similarly large numbers.
    MakeNonNegative(fake_arguments);
    std::vector<const Literal*> fake_argument_ptrs =
        GetLiteralPointers(fake_arguments);
    std::vector<double> ref_result =
        RunReferenceDot(fake_argument_ptrs, kMSize, kNSize, k);
    ASSERT_OK_AND_ASSIGN(auto executable, test_runner().CreateExecutable(
                                              std::move(test_module), false));
    ASSERT_OK_AND_ASSIGN(
        Literal test_result,
        test_runner().ExecuteWithExecutable(executable.get(), fake_arguments));
    std::vector<double> rel_errors =
        CalculateRelErrors(test_result.data<float>(), ref_result);
    double max_rel_error =
        *std::max_element(rel_errors.begin(), rel_errors.end());
    double min_rel_error =
        *std::min_element(rel_errors.begin(), rel_errors.end());
    double max_abs_rel_error =
        std::max(std::abs(min_rel_error), std::abs(max_rel_error));
    double mean_rel_error =
        std::accumulate(rel_errors.begin(), rel_errors.end(), 0.0) /
        rel_errors.size();
    double std_dev_rel_error = CalculateStdDev(rel_errors, mean_rel_error);
    csv_writer.nextRow();
    csv_writer.appendValue(k / kMinKSize);
    csv_writer.appendValue(absl::StrFormat("%1.3e", max_abs_rel_error));
    csv_writer.appendValue(absl::StrFormat("%1.3e", std_dev_rel_error));
  }
  auto name =
      absl::StrCat(BackendToString(backend), "_", AlgorithmToString(algorithm));
  std::cerr << csv_writer.GetResult(name);
}

INSTANTIATE_TEST_SUITE_P(
    PrecisionTests, PrecisionTests,
    Combine(Values(PC::ALG_UNSET, PC::ALG_DOT_TF32_TF32_F32,
                   PC::ALG_DOT_TF32_TF32_F32_X3, PC::ALG_DOT_BF16_BF16_F32,
                   PC::ALG_DOT_BF16_BF16_F32_X3, PC::ALG_DOT_BF16_BF16_F32_X6,
                   PC::ALG_DOT_BF16_BF16_F32_X9, PC::ALG_DOT_F32_F32_F32),
            Values(Backend::kTriton, Backend::kBlas)),
    AlgorithmAndBackendTestParamToString);

TEST_F(TritonAlgorithmTest, Tf32PrecisionForExactOperands) {
  if (!GpuComputeComp().IsCuda() ||
      !GetCudaComputeCapability().IsAtLeast(8, 0)) {
    GTEST_SKIP() << "TF32 Triton precision test requires CUDA >= 8.0.";
  }

  constexpr int kM = 128;
  constexpr int kK = 16;
  constexpr int kN = 128;
  // Both-exact operands incur only f32 accumulation rounding (no TF32 input
  // truncation loss); mixed f32 x exact rounds only one operand via RNA
  // (worst-case ~2^-11 + 16 * 2^-23 ~= 4.90e-4, vs. ~9.78e-4 if truncated).
  constexpr double kExactOperandMaxRelError = 1e-5;
  constexpr double kMixedOperandMaxRelError = 5e-4;
  constexpr absl::string_view kNoRoundingPtxPattern = R"(
CHECK: .visible .entry
CHECK-NOT: cvt.rna.tf32.f32
)";
  constexpr absl::string_view kRoundingPtxPattern = R"(
CHECK: cvt.rna.tf32.f32
)";

  struct Case {
    absl::string_view name;
    absl::string_view lhs_hlo_type;
    absl::string_view rhs_hlo_type;
    PrimitiveType lhs_type;
    PrimitiveType rhs_type;
    double max_rel_error;
    bool expect_tf32_rounding;
  };
  const std::vector<Case> cases = {
      {"bf16_x_bf16", "bf16", "bf16", BF16, BF16, kExactOperandMaxRelError,
       false},
      {"f16_x_f16", "f16", "f16", F16, F16, kExactOperandMaxRelError, false},
      {"s8_x_s8", "s8", "s8", S8, S8, kExactOperandMaxRelError, false},
      {"pred_x_bf16", "pred", "bf16", PRED, BF16, kExactOperandMaxRelError,
       false},
      {"f32_x_bf16", "f32", "bf16", F32, BF16, kMixedOperandMaxRelError, true},
      {"f32_x_s8", "f32", "s8", F32, S8, kMixedOperandMaxRelError, true},
  };

  auto make_positive_literal = [](int rows, int cols, PrimitiveType type,
                                  int seed) -> absl::StatusOr<Literal> {
    if (type == PRED) {
      Array2D<bool> arr(rows, cols);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          arr(r, c) = ((r + c + seed) % 2) == 0;
        }
      }
      return LiteralUtil::CreateR2FromArray2D(arr);
    }
    if (type == S8) {
      Array2D<int8_t> arr(rows, cols);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          arr(r, c) = static_cast<int8_t>(1 + ((r * 7 + c * 13 + seed) % 100));
        }
      }
      return LiteralUtil::CreateR2FromArray2D(arr);
    }
    Array2D<float> arr(rows, cols);
    arr.FillRandom(0.5f, 1.5f, seed);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        arr(r, c) = std::abs(arr(r, c)) + 0.5f;
      }
    }
    Literal lit = LiteralUtil::CreateR2FromArray2D(arr);
    if (type != F32) {
      return lit.Convert(type);
    }
    return lit;
  };

  using ::testing::Each;
  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.name);
    std::string lhs_def =
        tc.lhs_type == F32
            ? ""
            : absl::StrFormat("  lhs = f32[%d,%d] convert(p0)\n", kM, kK);
    std::string rhs_def =
        tc.rhs_type == F32
            ? ""
            : absl::StrFormat("  rhs = f32[%d,%d] convert(p1)\n", kK, kN);
    std::string hlo_text = absl::StrFormat(
        R"(HloModule tf32_exact_%s
ENTRY main {
  p0 = %s[%d,%d] parameter(0)
  p1 = %s[%d,%d] parameter(1)
%s%s  ROOT dot = f32[%d,%d] dot(%s, %s),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_tf32_tf32_f32
}
)",
        tc.name, tc.lhs_hlo_type, kM, kK, tc.rhs_hlo_type, kK, kN, lhs_def,
        rhs_def, kM, kN, tc.lhs_type == F32 ? "p0" : "lhs",
        tc.rhs_type == F32 ? "p1" : "rhs");

    HloModuleConfig config = GetModuleConfigForTest();
    DebugOptions debug_options = config.debug_options();
    debug_options.set_xla_gpu_enable_triton_gemm(true);
    debug_options.set_xla_gpu_cublas_fallback(false);
    config.set_debug_options(debug_options);

    ASSERT_OK_AND_ASSIGN(auto module_and_executable,
                         GetOptimizedModuleForExecutable(hlo_text, config));
    ASSERT_OK_AND_ASSIGN(
        bool is_triton,
        RunFileCheck(module_and_executable.first->ToString(),
                     "CHECK: {{__triton_gemm|__triton_nested_gemm_fusion}}"));
    ASSERT_TRUE(is_triton) << module_and_executable.first->ToString();

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> ptx_module,
                         ParseAndReturnVerifiedModule(hlo_text, config));
    CompileAndOptionallyVerifyPtx(
        std::move(ptx_module),
        tc.expect_tf32_rounding ? kRoundingPtxPattern : kNoRoundingPtxPattern);

    ASSERT_OK_AND_ASSIGN(Literal x,
                         make_positive_literal(kM, kK, tc.lhs_type, 42));
    ASSERT_OK_AND_ASSIGN(Literal y,
                         make_positive_literal(kK, kN, tc.rhs_type, 43));
    ASSERT_OK_AND_ASSIGN(Literal x64, x.Convert(F64));
    ASSERT_OK_AND_ASSIGN(Literal y64, y.Convert(F64));
    std::vector<double> ref(kM * kN, 0.0);
    for (int m = 0; m < kM; ++m) {
      for (int n = 0; n < kN; ++n) {
        for (int k = 0; k < kK; ++k) {
          ref[m * kN + n] += x64.Get<double>({m, k}) * y64.Get<double>({k, n});
        }
      }
    }

    ASSERT_OK_AND_ASSIGN(Literal result,
                         test_runner().ExecuteWithExecutable(
                             module_and_executable.second.get(), {&x, &y}));
    EXPECT_THAT(llvm::zip(result.data<float>(), ref),
                Each(RelativeDifferenceIsWithin(tc.max_rel_error)));
  }
}

}  // namespace
}  // namespace xla::gpu
