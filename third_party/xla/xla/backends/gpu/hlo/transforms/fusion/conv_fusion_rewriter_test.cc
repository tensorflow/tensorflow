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

#include "xla/backends/gpu/hlo/transforms/fusion/conv_fusion_rewriter.h"

#include <array>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/conv_kind_assignment.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/pattern_matcher.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

namespace m = match;

using ::testing::HasSubstr;
using ::testing::Not;

static const std::initializer_list<absl::string_view> kf16f32{"f16", "f32"};

#define MAYBE_SKIP_TEST(CAUSE)                                    \
  do {                                                            \
    if (absl::string_view(CAUSE) == "F8" && IsCuda() &&           \
        GetToolkitVersion() < se::SemanticVersion{12, 0, 0}) {    \
      GTEST_SKIP() << "FP8 convolutions require CUDA 12.";        \
    }                                                             \
    if (!IsCuda()) {                                              \
      GTEST_SKIP() << CAUSE " fusion is only supported on CUDA."; \
    }                                                             \
  } while (0)

// Explanation of Convolution Layouts in these tests:
//
// Layouts describe how dimensions are ordered in memory, from major to minor.
// In XLA HLO text, if a layout is omitted, it defaults to major-to-minor
// (dimension index N-1 is most minor/contiguous, index 0 is most major).
//
// Here are two examples showing how shape and dim_labels combine to create
// different physical layouts by default:
//
// 1. NHWC (Channels-Last):
//    Shape: `s8[1,9,9,17]`
//    dim_labels = b01f  (Batch, Height, Width, Channels)
//    - Logical dimensions: Batch=1, Height=9, Width=9, Channels=17.
//    - Default layout makes Channels (dim 3) the most minor.
//    - This corresponds to physical NHWC layout.
//
// 2. NCHW (Channels-First):
//    Shape: `s8[1,17,9,9]`
//    dim_labels = bf01  (Batch, Channels, Height, Width)
//    - Logical dimensions: Batch=1, Channels=17, Height=9, Width=9.
//    - Default layout makes Width (dim 3) the most minor.
//    - This corresponds to physical NCHW layout.

// This class performs isolated unit testing of the ConvFusionRewriter pass.
// It verifies that specific HLO patterns are correctly recognized and
// rewritten into custom fusions.
class ConvFusionRewriterUnitTest : public HloPjRtGpuTestBase {
 public:
  bool IsCuda() const {
    return device_description().gpu_compute_capability().IsCuda();
  }
  se::CudaComputeCapability GetCudaComputeCapability() const {
    return device_description().cuda_compute_capability();
  }
  stream_executor::dnn::VersionInfo GetDnnVersion() const {
    auto version = device_description().dnn_version();
    return stream_executor::dnn::VersionInfo(version.major_version(),
                                             version.minor_version(),
                                             version.patch_version());
  }

  se::SemanticVersion GetToolkitVersion() const {
    return device_description().runtime_version();
  }

  ConvKindAssignment GetConvKindAssignment(
      const se::DeviceDescription& device_info) const {
    const se::CudaComputeCapability* cuda_cc =
        device_info.gpu_compute_capability().cuda_compute_capability();
    se::CudaComputeCapability cc =
        cuda_cc != nullptr ? *cuda_cc : GetCudaComputeCapability();
    return ConvKindAssignment(cc, GetDnnVersion());
  }
  template <typename Pattern>
  void RunAndMatch(
      absl::string_view hlo_string, Pattern&& fusion_matcher,
      bool run_algebraic_simplifier = false,
      std::optional<se::DeviceDescription> device_info = std::nullopt) {
    ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));

    se::DeviceDescription default_device;
    default_device.set_gpu_compute_capability(
        se::CudaComputeCapability::Ampere());
    const se::DeviceDescription& effective_device_info =
        device_info.has_value() ? *device_info
                                : (GetCudaComputeCapability().IsAtLeastAmpere()
                                       ? device_description()
                                       : default_device);

    ConvKindAssignment assigner = GetConvKindAssignment(effective_device_info);
    ASSERT_OK(RunHloPass(&assigner, m.get()).status());

    ConvFusionRewriter rewriter(effective_device_info);
    ASSERT_OK(RunHloPass(&rewriter, m.get()).status());

    if (run_algebraic_simplifier) {
      AlgebraicSimplifier algsimp(AlgebraicSimplifierOptions{});
      ASSERT_OK(RunHloPass(&algsimp, m.get()).status());
    }

    SCOPED_TRACE(m->ToString());
    EXPECT_THAT(m->entry_computation()->root_instruction(),
                GmockMatch(std::forward<Pattern>(fusion_matcher)));
  }

  ConvFusionRewriterUnitTest()
      : HloPjRtGpuTestBase(
            HloTestBaseOptions{/*verifier_layout_sensitive=*/false,
                               /*allow_mixed_precision_in_hlo_verifier=*/false,
                               /*instruction_can_change_layout_func=*/{}}) {}
};

TEST_F(ConvFusionRewriterUnitTest, TestConvInt8ToFloat) {
  MAYBE_SKIP_TEST("I8");
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = s8[1,9,9,17] parameter(0)
      filter = s8[3,3,17,32] parameter(1)

      inputs32 = s32[1,9,9,17] convert(input)
      filters32 = s32[3,3,17,32] convert(filter)

      conv = s32[1,9,9,32] convolution(inputs32, filters32),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_01io->b01f

      ROOT convert = f32[1,9,9,32] convert(conv)
    })",
              m::Fusion()
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(F32, {1, 9, 9, 32}));
}

TEST_F(ConvFusionRewriterUnitTest, AsymmetricConvertPrologueNotFused) {
  // Only one of the conv inputs is preceded by a convert. The rewriter must
  // leave that convert outside the fusion: cuDNN's conv requires both inputs
  // to share a dtype, and the compiler's consume-convert path would otherwise
  // feed the conv mismatched f32 / f16 inputs.
  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input_f32 = f32[4,48,96,64] parameter(0)
      input_f16 = f16[4,48,96,64] convert(input_f32)
      filter = f16[128,3,3,64] parameter(1)
      bias = f16[4,24,48,128] parameter(2)
      conv = f16[4,24,48,128] convolution(input_f16, filter),
               window={size=3x3 stride=2x2 pad=0_1x0_1},
               dim_labels=b01f_o01i->b01f
      ROOT add = f16[4,24,48,128] add(conv, bias)
    })",
      m::Fusion(m::Convert(m::Parameter(0)), m::Parameter(1), m::Parameter(2))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(F16, {4, 24, 48, 128}));
}

TEST_F(ConvFusionRewriterUnitTest, MismatchedConvertSourceTypesNotFused) {
  // Both conv inputs are converts, but the source types differ (fp8e4m3 vs.
  // fp8e5m2). Consuming both converts would still leave the conv with
  // mismatched input dtypes, so neither should be fused into the prologue.
  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      input_f8e4m3 = f8e4m3fn[1,17,9,9] parameter(0)
      input_f16 = f16[1,17,9,9] convert(input_f8e4m3)
      filter_f8e5m2 = f8e5m2[3,3,17,32] parameter(1)
      filter_f16 = f16[3,3,17,32] convert(filter_f8e5m2)
      ROOT conv = f16[1,32,9,9] convolution(input_f16, filter_f16),
                    window={size=3x3 pad=1_1x1_1},
                    dim_labels=bf01_01io->bf01
    })",
      m::Fusion(m::Convert(m::Parameter(0)), m::Convert(m::Parameter(1)))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(F16, {1, 32, 9, 9}));
}

TEST_F(ConvFusionRewriterUnitTest, ConvertPrologueNotFusedOnVolta) {
  // Conversions before convolution should not be fused into the prologue on
  // Volta GPUs, because cuDNN only supports fused converts starting from
  // Ampere.
  se::DeviceDescription volta_device;
  volta_device.set_gpu_compute_capability(se::CudaComputeCapability::Volta());

  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      input_bf16 = bf16[4,48,96,64] parameter(0)
      input_f32 = f32[4,48,96,64] convert(input_bf16)
      filter_bf16 = bf16[128,3,3,64] parameter(1)
      filter_f32 = f32[128,3,3,64] convert(filter_bf16)
      ROOT conv = f32[4,24,48,128] convolution(input_f32, filter_f32),
                    window={size=3x3 stride=2x2 pad=0_1x0_1},
                    dim_labels=b01f_o01i->b01f
    })",
      m::Fusion(m::Convert(m::Parameter(0)), m::Convert(m::Parameter(1)))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(F32, {4, 24, 48, 128}),
      /*run_algebraic_simplifier=*/false, volta_device);
}

TEST_F(ConvFusionRewriterUnitTest, ConvertEpilogueBf16NotFusedOnVolta) {
  // Conversions from f32 to bf16 in the epilogue should not be fused on Volta
  // GPUs because cuDNN only supports BF16 conversions starting from Ampere.
  se::DeviceDescription volta_device;
  volta_device.set_gpu_compute_capability(se::CudaComputeCapability::Volta());

  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      input_f32 = f32[4,48,96,64] parameter(0)
      filter_f32 = f32[128,3,3,64] parameter(1)
      conv = f32[4,24,48,128] convolution(input_f32, filter_f32),
               window={size=3x3 stride=2x2 pad=0_1x0_1},
               dim_labels=b01f_o01i->b01f
      ROOT convert_out = bf16[4,24,48,128] convert(conv)
    })",
      m::Convert(m::Fusion(m::Parameter(0), m::Parameter(1))
                     .WithFusionKind(HloInstruction::FusionKind::kCustom)
                     .WithShape(F32, {4, 24, 48, 128})),
      /*run_algebraic_simplifier=*/false, volta_device);
}

TEST_F(ConvFusionRewriterUnitTest, ConvertEpilogueBf16FusedOnAmpere) {
  // Conversions from f32 to bf16 in the epilogue should be fused on Ampere
  // GPUs.
  se::DeviceDescription ampere_device;
  ampere_device.set_gpu_compute_capability(se::CudaComputeCapability::Ampere());

  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      input_f32 = f32[4,48,96,64] parameter(0)
      filter_f32 = f32[128,3,3,64] parameter(1)
      conv = f32[4,24,48,128] convolution(input_f32, filter_f32),
               window={size=3x3 stride=2x2 pad=0_1x0_1},
               dim_labels=b01f_o01i->b01f
      ROOT convert_out = bf16[4,24,48,128] convert(conv)
    })",
      m::Fusion(m::Parameter(0), m::Parameter(1))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(BF16, {4, 24, 48, 128}),
      /*run_algebraic_simplifier=*/false, ampere_device);
}

TEST_F(ConvFusionRewriterUnitTest, ConvertS32ToF32PrologueNotFused) {
  // Conversions from s32 to f32 before an f32 convolution should not be fused
  // into the cuDNN prologue because cuDNN does not support s32 inputs for
  // single-precision convolutions.
  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      input_s32 = s32[4,48,96,64] parameter(0)
      input_f32 = f32[4,48,96,64] convert(input_s32)
      filter_s32 = s32[128,3,3,64] parameter(1)
      filter_f32 = f32[128,3,3,64] convert(filter_s32)
      ROOT conv = f32[4,24,48,128] convolution(input_f32, filter_f32),
                    window={size=3x3 stride=2x2 pad=0_1x0_1},
                    dim_labels=b01f_o01i->b01f
    })",
      m::Fusion(m::Convert(m::Parameter(0)), m::Convert(m::Parameter(1)))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(F32, {4, 24, 48, 128}),
      /*run_algebraic_simplifier=*/false);
}

TEST_F(ConvFusionRewriterUnitTest, ConvertS8ToF32PrologueNotFused) {
  // Conversions from s8 to f32 before an f32 convolution should not be fused
  // into the cuDNN prologue because cuDNN only supports s8 inputs with s32
  // convolution compute.
  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      input_s8 = s8[4,48,96,64] parameter(0)
      input_f32 = f32[4,48,96,64] convert(input_s8)
      filter_s8 = s8[128,3,3,64] parameter(1)
      filter_f32 = f32[128,3,3,64] convert(filter_s8)
      ROOT conv = f32[4,24,48,128] convolution(input_f32, filter_f32),
                    window={size=3x3 stride=2x2 pad=0_1x0_1},
                    dim_labels=b01f_o01i->b01f
    })",
      m::Fusion(m::Convert(m::Parameter(0)), m::Convert(m::Parameter(1)))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(F32, {4, 24, 48, 128}),
      /*run_algebraic_simplifier=*/false);
}

TEST_F(ConvFusionRewriterUnitTest,
       ConvertF16ToF32WithoutDowncastPrologueNotFused) {
  // Conversions from f16 to f32 before an f32 convolution should not be fused
  // into the cuDNN prologue if the conv output remains f32 (no downcast).
  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      input_f16 = f16[4,48,96,64] parameter(0)
      input_f32 = f32[4,48,96,64] convert(input_f16)
      filter_f16 = f16[128,3,3,64] parameter(1)
      filter_f32 = f32[128,3,3,64] convert(filter_f16)
      ROOT conv = f32[4,24,48,128] convolution(input_f32, filter_f32),
                    window={size=3x3 stride=2x2 pad=0_1x0_1},
                    dim_labels=b01f_o01i->b01f
    })",
      m::Fusion(m::Convert(m::Parameter(0)), m::Convert(m::Parameter(1)))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(F32, {4, 24, 48, 128}),
      /*run_algebraic_simplifier=*/false);
}

TEST_F(ConvFusionRewriterUnitTest, TestConvInt8ToInt8BiasSideInput) {
  MAYBE_SKIP_TEST("I8");
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = s32[1,9,9,17] convert(s8[1,9,9,17] parameter(0))
      filter = s32[3,3,17,32] convert(s8[3,3,17,32] parameter(1))
      bias = f32[1,9,9,32] broadcast(f32[32] parameter(2)), dimensions={3}
      side_input = f32[1,9,9,32] convert(s8[1,9,9,32] parameter(3))

      conv = s32[1,9,9,32] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_01io->b01f
      conv_f32 = f32[1,9,9,32] convert(conv)
      ROOT root = s8[1,9,9,32] convert(clamp(f32[1,9,9,32] broadcast(f32[] constant(-128)),
                                              add(add(conv_f32, bias), side_input),
                                              f32[1,9,9,32] broadcast(f32[] constant(127))))
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(2),
                        m::Parameter(3))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(S8, {1, 9, 9, 32}),
              /*run_algebraic_simplifier=*/true);
}

TEST_F(ConvFusionRewriterUnitTest,
       TestConvInt8ToInt8BiasSideInputWithoutClamp) {
  MAYBE_SKIP_TEST("I8");
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = s32[1,9,9,17] convert(s8[1,9,9,17] parameter(0))
      filter = s32[3,3,17,32] convert(s8[3,3,17,32] parameter(1))
      bias = f32[1,9,9,32] broadcast(f32[32] parameter(2)), dimensions={3}
      side_input = f32[1,9,9,32] convert(s8[1,9,9,32] parameter(3))

      conv = s32[1,9,9,32] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_01io->b01f
      conv_f32 = f32[1,9,9,32] convert(conv)
      ROOT root = s8[1,9,9,32] convert(add(add(conv_f32, bias), side_input))
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(2),
                        m::Parameter(3))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(S8, {1, 9, 9, 32}),
              /*run_algebraic_simplifier=*/true);
}

TEST_F(ConvFusionRewriterUnitTest, TestReluAfterConvert) {
  MAYBE_SKIP_TEST("I8");
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = s32[1,9,9,17] convert(s8[1,9,9,17] parameter(0))
      filter = s32[3,3,17,32] convert(s8[3,3,17,32] parameter(1))

      conv = s32[1,9,9,32] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_01io->b01f
      conv_s8 = s8[1,9,9,32] convert(clamp(s32[1,9,9,32] broadcast(s32[] constant(-128)),
                                           conv,
                                           s32[1,9,9,32] broadcast(s32[] constant(127))))
      zeros = s8[1,9,9,32] broadcast(s8[] constant(0)), dimensions={}
      ROOT root = s8[1,9,9,32] maximum(conv_s8, zeros)
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(S8, {1, 9, 9, 32}),
              /*run_algebraic_simplifier=*/true);
}

TEST_F(ConvFusionRewriterUnitTest, TestConvInt8ToFloatBiasSideInput) {
  MAYBE_SKIP_TEST("I8");
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = s8[1,9,9,17] parameter(0)
      filter = s8[3,3,17,32] parameter(1)
      bias = f32[32] parameter(2)
      bias_broadcast = f32[1,9,9,32] broadcast(bias), dimensions={3}
      side_input_f32 = f32[1,9,9,32] parameter(3)

      inputs32 = s32[1,9,9,17] convert(input)
      filters32 = s32[3,3,17,32] convert(filter)

      conv = s32[1,9,9,32] convolution(inputs32, filters32),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_01io->b01f
      conv_f32 = f32[1,9,9,32] convert(conv)
      sum1 = add(conv_f32, bias_broadcast)
      ROOT sum2 = add(sum1, side_input_f32)
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(2),
                        m::Parameter(3))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(F32, {1, 9, 9, 32}),
              /*run_algebraic_simplifier=*/true);
}

TEST_F(ConvFusionRewriterUnitTest, TestConvNCHWAddNotFused) {
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      input = f32[1,17,9,9] parameter(0)
      filter = f32[3,3,17,32] parameter(1)
      bias = f32[32] parameter(2)
      bias_broadcast = f32[1,32,9,9] broadcast(bias), dimensions={1}

      conv = f32[1,32,9,9] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=bf01_01io->bf01
      ROOT sum = add(conv, bias_broadcast)
    })",
              m::Add(m::Fusion(m::Parameter(0), m::Parameter(1))
                         .WithFusionKind(HloInstruction::FusionKind::kCustom),
                     m::Broadcast()));
}

TEST_F(ConvFusionRewriterUnitTest, TestConvAddFused) {
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = f32[1,9,9,17] parameter(0)
      filter = f32[32,3,3,17] parameter(1)
      bias = f32[32] parameter(2)
      bias_broadcast = f32[1,9,9,32] broadcast(bias), dimensions={3}

      conv = f32[1,9,9,32] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f
      ROOT sum = add(conv, bias_broadcast)
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(2))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(F32, {1, 9, 9, 32}));
}

TEST_F(ConvFusionRewriterUnitTest, Test1DBiasBroadcastFusedWithRelu) {
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = f32[1,9,9,17] parameter(0)
      filter = f32[32,3,3,17] parameter(1)
      bias = f32[32] parameter(2)
      bias_broadcast = f32[1,9,9,32] broadcast(bias), dimensions={3}
      zero = f32[] constant(0)
      zeros = f32[1,9,9,32] broadcast(zero), dimensions={}

      conv = f32[1,9,9,32] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f
      sum = add(conv, bias_broadcast)
      ROOT relu = maximum(sum, zeros)
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(2))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(F32, {1, 9, 9, 32}));
}

TEST_F(ConvFusionRewriterUnitTest, Test1DBiasBroadcastFusedF16) {
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = f16[1,9,9,17] parameter(0)
      filter = f16[32,3,3,17] parameter(1)
      bias = f16[32] parameter(2)
      bias_broadcast = f16[1,9,9,32] broadcast(bias), dimensions={3}

      conv = f16[1,9,9,32] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f
      ROOT sum = add(conv, bias_broadcast)
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(2))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(F16, {1, 9, 9, 32}));
}

TEST_F(ConvFusionRewriterUnitTest, Test1DBiasBroadcastSharedWithMultipleConvs) {
  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      input1 = f16[1,9,9,17] parameter(0)
      filter1 = f16[32,3,3,17] parameter(1)
      filter2 = f16[32,3,3,32] parameter(2)
      bias = f16[32] parameter(3)
      bias_broadcast = f16[1,9,9,32] broadcast(bias), dimensions={3}
      zero = f16[] constant(0)
      zeros = f16[1,9,9,32] broadcast(zero), dimensions={}

      conv1 = f16[1,9,9,32] convolution(input1, filter1),
                window={size=3x3 pad=1_1x1_1},
                dim_labels=b01f_o01i->b01f
      sum1 = add(conv1, bias_broadcast)
      relu1 = maximum(sum1, zeros)

      conv2 = f16[1,9,9,32] convolution(relu1, filter2),
                window={size=3x3 pad=1_1x1_1},
                dim_labels=b01f_o01i->b01f
      sum2 = add(conv2, bias_broadcast)
      ROOT relu2 = maximum(sum2, zeros)
    })",
      m::Fusion(m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(3)),
                m::Parameter(2), m::Parameter(3))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(F16, {1, 9, 9, 32}));
}

TEST_F(ConvFusionRewriterUnitTest, FuseAlpha) {
  MAYBE_SKIP_TEST("I8");
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = s8[1,9,9,17] parameter(0)
      filter = s8[3,3,17,32] parameter(1)
      inputs32 = s32[1,9,9,17] convert(input)
      filters32 = s32[3,3,17,32] convert(filter)
      alpha = f32[] constant(42)
      alpha_broadcast = f32[1,9,9,32] broadcast(alpha), dimensions={}

      conv = s32[1,9,9,32] convolution(inputs32, filters32),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_01io->b01f
      convert = f32[1,9,9,32] convert(conv)
      ROOT root = multiply(convert, alpha_broadcast)
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(F32, {1, 9, 9, 32}));
}

TEST_F(ConvFusionRewriterUnitTest, FuseRelu) {
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      inputs = f32[1,9,9,17] parameter(0)
      filters = f32[3,3,17,32] parameter(1)
      bias = f32[32] parameter(2)
      bias_broadcast = f32[1,9,9,32] broadcast(bias), dimensions={3}
      zero = f32[] constant(0)
      zeros = f32[1,9,9,32] broadcast(zero), dimensions={}
      conv = f32[1,9,9,32] convolution(inputs, filters),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_01io->b01f
      sum = add(conv, bias_broadcast)
      ROOT relu = maximum(sum, zeros)
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(2))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(F32, {1, 9, 9, 32}));
}

TEST_F(ConvFusionRewriterUnitTest, GroupedConvEpilogueNotFused) {
  RunAndMatch(
      R"(
    HloModule Test

    ENTRY Test {
      inputs = f32[8,32,28,32] parameter(0)
      filters = f32[32,3,3,1] parameter(1)
      bias = f32[32] parameter(2)
      bias_broadcast = f32[8,32,28,32] broadcast(bias), dimensions={1}
      zero = f32[] constant(0)
      zeros = f32[8,32,28,32] broadcast(zero), dimensions={}
      conv = f32[8,32,28,32] convolution(inputs, filters),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f,
               feature_group_count=32
      sum = add(conv, bias_broadcast)
      ROOT relu = maximum(sum, zeros)
    })",
      m::Maximum(
          m::Add(m::Fusion(m::Parameter(0), m::Parameter(1))
                     .WithFusionKind(HloInstruction::FusionKind::kCustom),
                 m::Op()),
          m::Op()));
}

TEST_F(ConvFusionRewriterUnitTest, SumReduceEpilogueNotFused) {
  // The cuDNN fusion compiler can only emit AMAX reductions, so a reduce
  // with a different reducer has to stay outside the fusion.
  RunAndMatch(
      R"(
    HloModule Test

    add {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT c = f32[] add(a, b)
    }

    ENTRY Test {
      x = f32[4,5,5,2] parameter(0)
      w = f32[3,3,3,2] parameter(1)
      conv = f32[4,3,3,3] convolution(x, w), window={size=3x3},
               dim_labels=b01f_o01i->b01f
      zero = f32[] constant(0)
      ROOT sum = f32[] reduce(conv, zero), dimensions={0,1,2,3}, to_apply=add
    })",
      m::Reduce(m::Fusion(m::Parameter(0), m::Parameter(1))
                    .WithFusionKind(HloInstruction::FusionKind::kCustom),
                m::Constant()));
}

TEST_F(ConvFusionRewriterUnitTest, MaxReduceWithoutAbsNotFused) {
  RunAndMatch(
      R"(
    HloModule Test

    max {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT c = f32[] maximum(a, b)
    }

    ENTRY Test {
      x = f32[4,5,5,2] parameter(0)
      w = f32[3,3,3,2] parameter(1)
      conv = f32[4,3,3,3] convolution(x, w), window={size=3x3},
               dim_labels=b01f_o01i->b01f
      init = f32[] constant(-inf)
      ROOT max = f32[] reduce(conv, init), dimensions={0,1,2,3}, to_apply=max
    })",
      m::Reduce(m::Fusion(m::Parameter(0), m::Parameter(1))
                    .WithFusionKind(HloInstruction::FusionKind::kCustom),
                m::Constant()));
}

TEST_F(ConvFusionRewriterUnitTest, AmaxReduceWithPositiveInitNotFused) {
  RunAndMatch(
      R"(
    HloModule Test

    max {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT c = f32[] maximum(a, b)
    }

    ENTRY Test {
      x = f32[4,5,5,2] parameter(0)
      w = f32[3,3,3,2] parameter(1)
      conv = f32[4,3,3,3] convolution(x, w), window={size=3x3},
               dim_labels=b01f_o01i->b01f
      abs = f32[4,3,3,3] abs(conv)
      init = f32[] constant(1)
      ROOT amax = f32[] reduce(abs, init), dimensions={0,1,2,3}, to_apply=max
    })",
      m::Reduce(m::Fusion(m::Parameter(0), m::Parameter(1))
                    .WithFusionKind(HloInstruction::FusionKind::kCustom),
                m::Constant()));
}

TEST_F(ConvFusionRewriterUnitTest, AmaxReduceBf16NotFused) {
  // The fusion compiler computes AMAX in f32; a bf16 amax does not compile.
  RunAndMatch(
      R"(
    HloModule Test

    max {
      a = bf16[] parameter(0)
      b = bf16[] parameter(1)
      ROOT c = bf16[] maximum(a, b)
    }

    ENTRY Test {
      x = bf16[4,5,5,2] parameter(0)
      w = bf16[3,3,3,2] parameter(1)
      conv = bf16[4,3,3,3] convolution(x, w), window={size=3x3},
               dim_labels=b01f_o01i->b01f
      abs = bf16[4,3,3,3] abs(conv)
      init = bf16[] constant(-inf)
      ROOT amax = bf16[] reduce(abs, init), dimensions={0,1,2,3}, to_apply=max
    })",
      m::Reduce(m::Fusion(m::Parameter(0), m::Parameter(1))
                    .WithFusionKind(HloInstruction::FusionKind::kCustom),
                m::Constant()));
}

TEST_F(ConvFusionRewriterUnitTest, AmaxReduceFused) {
  RunAndMatch(
      R"(
    HloModule Test

    max {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT c = f32[] maximum(a, b)
    }

    ENTRY Test {
      x = f32[4,5,5,2] parameter(0)
      w = f32[3,3,3,2] parameter(1)
      conv = f32[4,3,3,3] convolution(x, w), window={size=3x3},
               dim_labels=b01f_o01i->b01f
      abs = f32[4,3,3,3] abs(conv)
      init = f32[] constant(-inf)
      ROOT amax = f32[] reduce(abs, init), dimensions={0,1,2,3}, to_apply=max
    })",
      m::Fusion(m::Parameter(0), m::Parameter(1))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(F32, {}));
}

TEST_F(ConvFusionRewriterUnitTest, StrengthReduceF32ToF16) {
  RunAndMatch(R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      inputs = f16[1,9,9,17] parameter(0)
      filters = f16[3,3,17,32] parameter(1)
      bias = f16[32] parameter(2)
      side_input = f16[1,9,9,32] parameter(3)

      inputs_f32 = f32[1,9,9,17] convert(inputs)
      filters_f32 = f32[3,3,17,32] convert(filters)
      bias_f32 = f32[32] convert(bias)
      bias_broadcast = f32[1,9,9,32] broadcast(bias_f32), dimensions={3}
      side_input_f32 = f32[1,9,9,32] convert(side_input)
      conv = f32[1,9,9,32] convolution(inputs_f32, filters_f32),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_01io->b01f
      sum = add(conv, side_input_f32)
      sum2 = add(sum, bias_broadcast)
      ROOT conv_f16 = f16[1,9,9,32] convert(sum2)
    })",
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(3),
                        m::Parameter(2))
                  .WithShape(F16, {1, 9, 9, 32}));
}

TEST_F(ConvFusionRewriterUnitTest, NoopIfConvKindNotAssigned) {
  absl::string_view hlo_string = R"(
    HloModule Test

    ENTRY Test {
      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = f32[1,9,9,17] parameter(0)
      filter = f32[32,3,3,17] parameter(1)
      bias = f32[32] parameter(2)
      bias_broadcast = f32[1,9,9,32] broadcast(bias), dimensions={3}

      conv = f32[1,9,9,32] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f
      ROOT sum = add(conv, bias_broadcast)
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));

  se::DeviceDescription default_device;
  default_device.set_gpu_compute_capability(
      se::CudaComputeCapability::Ampere());
  const se::DeviceDescription& effective_device_info =
      GetCudaComputeCapability().IsAtLeastAmpere() ? device_description()
                                                   : default_device;

  ConvFusionRewriter rewriter(effective_device_info);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&rewriter, m.get()));
  EXPECT_FALSE(changed);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Add(m::Convolution(), m::Broadcast())));
}

// This class performs end-to-end integration testing of the ConvFusionRewriter.
// It verifies that the rewriter works correctly within the full GPU
// optimization pipeline and produces numerically correct results on hardware.
class ConvFusionRewriterIntegrationTest
    : public HloInterpreterReferenceMixin<HloPjRtGpuTestBase> {
 public:
  bool IsCuda() const {
    return device_description().gpu_compute_capability().IsCuda();
  }
  se::CudaComputeCapability GetCudaComputeCapability() const {
    return device_description().cuda_compute_capability();
  }
  stream_executor::dnn::VersionInfo GetDnnVersion() const {
    auto version = device_description().dnn_version();
    return stream_executor::dnn::VersionInfo(version.major_version(),
                                             version.minor_version(),
                                             version.patch_version());
  }

  stream_executor::SemanticVersion GetToolkitVersion() const {
    return device_description().runtime_version();
  }

  ConvFusionRewriterIntegrationTest()
      : HloInterpreterReferenceMixin<HloPjRtGpuTestBase>(
            HloTestBaseOptions{/*verifier_layout_sensitive=*/false,
                               /*allow_mixed_precision_in_hlo_verifier=*/false,
                               /*instruction_can_change_layout_func=*/{}}) {}

 protected:
  std::string GetOptimizedHlo(absl::string_view hlo_string) {
    // cudnn_vectorize_convolutions transforms convolutions, making it hard to
    // match them here in this test.  What's worse, the transforms it does
    // depends on the GPU that's available!  So just disable them for this
    // function that gets the optimized HLO.  When we actually run the module
    // we'll still have this pass enabled.
    HloModuleConfig config = GetModuleConfigForTest();
    DebugOptions debug_opts = config.debug_options();
    debug_opts.add_xla_disable_hlo_passes("cudnn_vectorize_convolutions");
    debug_opts.set_xla_gpu_use_runtime_fusion(true);
    debug_opts.set_xla_gpu_experimental_enable_conv_fusion(true);
    config.set_debug_options(debug_opts);

    absl::StatusOr<std::unique_ptr<HloModule>> module_or_status =
        GetOptimizedModule(hlo_string, config);
    if (!module_or_status.ok()) {
      EXPECT_OK(module_or_status.status());
      return "";
    }
    std::unique_ptr<HloModule> module = std::move(module_or_status.value());
    HloPrintOptions print_opts;
    print_opts.set_print_operand_shape(false);
    return module->ToString(print_opts);
  }

  void TestMatchWithAllTypes(absl::string_view hlo_string) {
    for (absl::string_view type : kf16f32) {
      const std::string hlo_with_new_type =
          absl::StrReplaceAll(hlo_string, {{"TYPE", type}});
      std::string optimized_hlo_string = GetOptimizedHlo(hlo_with_new_type);
      EXPECT_THAT(optimized_hlo_string, HasSubstr(kCuDnnFusionKind));

      ASSERT_OK_AND_ASSIGN(auto module,
                           ParseAndReturnVerifiedModule(hlo_with_new_type));
      DebugOptions debug_opts = module->config().debug_options();
      debug_opts.set_xla_gpu_use_runtime_fusion(true);
      debug_opts.set_xla_gpu_experimental_enable_conv_fusion(true);
      module->mutable_config().set_debug_options(debug_opts);
      EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{0.01, 0.01}))
          << optimized_hlo_string;
    }
  }

  void TestClamp(absl::string_view pre_hlo_string,
                 absl::string_view post_hlo_string) {
    std::string optimized_hlo_string = GetOptimizedHlo(pre_hlo_string);
    EXPECT_THAT(optimized_hlo_string, HasSubstr(kCuDnnFusionKind));

    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(pre_hlo_string));
    DebugOptions debug_opts = module->config().debug_options();
    debug_opts.set_xla_gpu_experimental_enable_conv_fusion(true);
    module->mutable_config().set_debug_options(debug_opts);

    EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{0.01, 0.01}))
        << pre_hlo_string;

    absl::StatusOr<bool> filecheck_result =
        RunFileCheck(optimized_hlo_string, post_hlo_string);
    ASSERT_TRUE(filecheck_result.ok()) << filecheck_result.status();
    EXPECT_TRUE(*filecheck_result);
  }

  void TestNotMatchWithAllTypes(absl::string_view hlo_string) {
    for (absl::string_view type : kf16f32) {
      const std::string hlo_with_new_type =
          absl::StrReplaceAll(hlo_string, {{"TYPE", type}});
      std::string optimized_hlo_string = GetOptimizedHlo(hlo_with_new_type);
      SCOPED_TRACE(optimized_hlo_string);
      EXPECT_THAT(optimized_hlo_string, HasSubstr(kCuDnnFusionKind));
    }
  }

  void TestF8(std::string pre_hlo_string, std::string fusion_string,
              std::string fusion_comp_string) {
    if (!IsCuda()) {
      return;
    }

    bool fp8_supported = GetDnnVersion() >= se::dnn::VersionInfo{9, 8, 0}
                             ? GetCudaComputeCapability().IsAtLeastAda()
                             : GetCudaComputeCapability().IsAtLeastHopper();
    LOG(INFO) << "RRR fp8_supported: " << fp8_supported;
    if (fp8_supported) {
      // On Ada/Hopper and newer architectures, test numerical correctness and
      // verify the HLO of the Custom Call with operand and return layouts and
      // the serialized graph based on the full compiler pipeline.
      std::string optimized_hlo_string = GetOptimizedHlo(pre_hlo_string);
      EXPECT_THAT(optimized_hlo_string, Not(HasSubstr("Convert")));
      EXPECT_THAT(optimized_hlo_string, HasSubstr(kCuDnnFusionKind));

      ASSERT_OK_AND_ASSIGN(auto module,
                           ParseAndReturnVerifiedModule(pre_hlo_string));
      DebugOptions debug_opts = module->config().debug_options();
      debug_opts.set_xla_gpu_experimental_enable_conv_fusion(true);
      module->mutable_config().set_debug_options(debug_opts);
      EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{0.15, 0.15}))
          << pre_hlo_string;
      absl::StatusOr<bool> filecheck_result =
          RunFileCheck(optimized_hlo_string, fusion_string);
      ASSERT_TRUE(filecheck_result.ok()) << filecheck_result.status();
      EXPECT_TRUE(*filecheck_result);

      filecheck_result = RunFileCheck(optimized_hlo_string, fusion_comp_string);
      ASSERT_TRUE(filecheck_result.ok()) << filecheck_result.status();
      EXPECT_TRUE(*filecheck_result);
    }
  }

  void TestF8Parameterized(std::string template_pre_hlo_string,
                           std::string template_fusion_string,
                           std::string template_fusion_comp_string) {
    std::array<absl::string_view, 2> types = {"f8e4m3fn", "f8e5m2"};
    std::array<absl::string_view, 2> clamp_lower = {"-448.", "-57344."};
    std::array<absl::string_view, 2> clamp_upper = {"448.", "57344."};
    absl::flat_hash_map<absl::string_view, absl::string_view> replacements;
    for (int i = 0; i < 2; ++i) {
      replacements["<<InputType>>"] = types[i];
      for (int j = 0; j < 2; ++j) {
        replacements["<<FilterType>>"] = types[j];
        for (int k = 0; k < 2; ++k) {
          replacements["<<OutputType>>"] = types[k];
          replacements["<<ClampLower>>"] = clamp_lower[k];
          replacements["<<ClampUpper>>"] = clamp_upper[k];
          TestF8(
              absl::StrReplaceAll(template_pre_hlo_string, replacements),
              absl::StrReplaceAll(template_fusion_string, replacements),
              absl::StrReplaceAll(template_fusion_comp_string, replacements));
        }
      }
    }
  }
};

// TODO(b/542582954): Re-enable once cuDNN supports FP32 convolution with
// highest precision.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_FP32ConvolutionHighestPrecision) {
  MAYBE_SKIP_TEST("F32");
  const char* hlo_text = R"(
HloModule TestModule

ENTRY %conv_computation (x: f32[16,40,40,64], y: f32[3,3,64,64]) -> f32[16,40,40,64] {
  %x = f32[16,40,40,64] parameter(0)
  %y = f32[3,3,64,64] parameter(1)
  ROOT %result = f32[16,40,40,64] convolution(x, y), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, operand_precision={highest, highest}
}
)";

  std::string optimized_hlo_string = GetOptimizedHlo(hlo_text);
  EXPECT_THAT(optimized_hlo_string, HasSubstr(kCuDnnFusionKind));

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  DebugOptions debug_opts = module->config().debug_options();
  debug_opts.set_xla_gpu_use_runtime_fusion(true);
  debug_opts.set_xla_gpu_experimental_enable_conv_fusion(true);
  module->mutable_config().set_debug_options(debug_opts);

  EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-4, 1e-4}))
      << optimized_hlo_string;
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvOnly) {
  // max(0, conv(x, w));
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,32,9,9] broadcast(zero), dimensions={}

      input = TYPE[1,17,9,9] parameter(0)
      filter = TYPE[3,3,17,32] parameter(1)

      conv = TYPE[1,32,9,9] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
      ROOT relu = TYPE[1,32,9,9] maximum(zeros, conv)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestBias) {
  // max(0, conv(x, w) + bias);
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,3,64] broadcast(zero), dimensions={}

      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      bias = TYPE[64] parameter(2)

      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      broadcasted_bias = TYPE[1,3,3,64] broadcast(bias), dimensions={3}
      add1 = TYPE[1,3,3,64] add(conv, broadcasted_bias)
      ROOT relu = TYPE[1,3,3,64] maximum(zeros, add1)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_Test3D) {
  // max(0, conv(x, w) + bias);
  std::string body = R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,5,7,64] broadcast(zero), dimensions={}

      // NHWC layout (implied by b012f) enables epilogue fusion.
      input = TYPE[1,3,5,7,64] parameter(0)
      filter = TYPE[3,3,3,64,64] parameter(1)
      bias = TYPE[64] parameter(2)

      conv = TYPE[1,3,5,7,64] convolution(input, filter), window={size=3x3x3 pad=1_1x1_1x1_1}, dim_labels=b012f_012io->b012f, feature_group_count=1
      broadcasted_bias = TYPE[1,3,5,7,64] broadcast(bias), dimensions={4}
      add1 = TYPE[1,3,5,7,64] add(conv, broadcasted_bias)
    )";

  std::string relu = R"(
      ROOT relu = TYPE[1,3,5,7,64] maximum(zeros, add1)
    })";

  std::string elu = R"(
      cmp = pred[1,3,5,7,64] compare(add1, zeros), direction=GT
      expm1 = TYPE[1,3,5,7,64] exponential-minus-one(add1)
      ROOT elu = TYPE[1,3,5,7,64] select(cmp, add1, expm1)
    })";

  TestMatchWithAllTypes(body + relu);
  if (!IsCuda()) {
    TestMatchWithAllTypes(body + elu);
  }
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestBiasMultiCall) {
  // max(0, conv(x, w) + bias);
  std::string code = R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,<<<format>>>,64] broadcast(zero), dimensions={}

      // NHWC layout (implied by b01f) enables epilogue fusion.
      input = TYPE[1,<<<format>>>,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      bias = TYPE[64] parameter(2)

      conv = TYPE[1,<<<format>>>,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      broadcasted_bias = TYPE[1,<<<format>>>,64] broadcast(bias), dimensions={3}
      add1 = TYPE[1,<<<format>>>,64] add(conv, broadcasted_bias)
      ROOT relu = TYPE[1,<<<format>>>,64] maximum(zeros, add1)
    })";
  absl::flat_hash_map<absl::string_view, absl::string_view> replacements;
  replacements["<<<format>>>"] = "3,3";
  TestMatchWithAllTypes(absl::StrReplaceAll(code, replacements));
  replacements["<<<format>>>"] = "5,5";
  TestMatchWithAllTypes(absl::StrReplaceAll(code, replacements));
  replacements["<<<format>>>"] = "3,3";
  TestMatchWithAllTypes(absl::StrReplaceAll(code, replacements));
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestBiasNoRelu) {
  // conv(x, w) + bias;
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      bias = TYPE[64] parameter(2)

      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      broadcasted_bias = TYPE[1,3,3,64] broadcast(bias), dimensions={3}
      ROOT add1 = TYPE[1,3,3,64] add(conv, broadcasted_bias)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestElu) {
  // sum = conv(x, w) + bias
  // select(compare(sum, 0, GT), sum, exponential-minus-one(sum));
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,3,64] broadcast(zero), dimensions={}

      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      bias = TYPE[64] parameter(2)

      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      broadcasted_bias = TYPE[1,3,3,64] broadcast(bias), dimensions={3}
      sum = TYPE[1,3,3,64] add(conv, broadcasted_bias)
      cmp = pred[1,3,3,64] compare(sum, zeros), direction=GT
      expm1 = TYPE[1,3,3,64] exponential-minus-one(sum)
      ROOT elu = TYPE[1,3,3,64] select(cmp, sum, expm1)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestRelu6) {
  if (IsCuda() && !GetCudaComputeCapability().IsAtLeast(
                      se::CudaComputeCapability::kAmpere)) {
    GTEST_SKIP() << "Conv-Bias-Relu6 fusion is supported and recommended with "
                    "the Nvidia Ampere+ GPUs.";
  }
  // sum = conv(x, w) + bias
  // clamp(0, sum, 6);
  TestMatchWithAllTypes(R"(
    HloModule Test
    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,3,64] broadcast(zero), dimensions={}
      six = TYPE[] constant(6)
      sixes = TYPE[1,3,3,64] broadcast(six), dimensions={}
      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      bias = TYPE[64] parameter(2)
      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      broadcasted_bias = TYPE[1,3,3,64] broadcast(bias), dimensions={3}
      sum = TYPE[1,3,3,64] add(conv, broadcasted_bias)
      ROOT relu6 = TYPE[1,3,3,64] clamp(zeros, sum, sixes)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
// At time of writing, cudnn runtime fusion cannot handle f16 convs with an odd
// number of input/output channels.  Check that we don't try to run this conv
// with runtime fusion (or, if we do, that it works!).
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestRelu6OddChannels) {
  if (IsCuda() && !GetCudaComputeCapability().IsAtLeast(
                      se::CudaComputeCapability::kAmpere)) {
    GTEST_SKIP() << "Conv-Bias-Relu6 fusion is supported and recommended with "
                    "the Nvidia Ampere+ GPUs.";
  }
  TestMatchWithAllTypes(R"(
    HloModule Test
    ENTRY Test {
      zeros = TYPE[1,384,1024,32] broadcast(TYPE[] constant(0)), dimensions={}
      sixes = TYPE[1,384,1024,32] broadcast(TYPE[] constant(6)), dimensions={}
      input = TYPE[1,769,2049,3] parameter(0)
      filter = TYPE[32,3,3,3] parameter(1)
      bias = TYPE[32] parameter(2)
      conv = TYPE[1,384,1024,32] convolution(input, filter), window={size=3x3 stride=2x2}, dim_labels=b01f_o01i->b01f
      broadcasted_bias = TYPE[1,384,1024,32] broadcast(bias), dimensions={3}
      sum = add(conv, broadcasted_bias)
      ROOT relu6 = clamp(zeros, sum, sixes)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestLeakyRelu) {
  if (IsCuda() && !GetCudaComputeCapability().IsAtLeast(
                      se::CudaComputeCapability::kAmpere)) {
    GTEST_SKIP()
        << "Conv-Bias-LeakyRelu fusion is supported and recommended with "
           "the Nvidia Ampere+ GPUs.";
  }
  // sum = conv(x, w) + bias
  // select(compare(sum, 0, GT), sum, multiply(sum, alpha));
  TestMatchWithAllTypes(R"(
    HloModule Test
    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,3,64] broadcast(zero), dimensions={}
      alpha = TYPE[] constant(0.2)
      alphas = TYPE[1,3,3,64] broadcast(alpha), dimensions={}
      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      bias = TYPE[64] parameter(2)
      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      broadcasted_bias = TYPE[1,3,3,64] broadcast(bias), dimensions={3}
      sum = TYPE[1,3,3,64] add(conv, broadcasted_bias)
      cmp = pred[1,3,3,64] compare(sum, zeros), direction=GT
      mul = TYPE[1,3,3,64] multiply(sum, alphas)
      ROOT elu = TYPE[1,3,3,64] select(cmp, sum, mul)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestSideInputOnly) {
  // max(0, conv(x, w) + side_input);
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,3,64] broadcast(zero), dimensions={}

      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      side_input = TYPE[1,3,3,64] parameter(2)

      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      add1 = TYPE[1,3,3,64] add(conv, side_input)
      ROOT relu = TYPE[1,3,3,64] maximum(zeros, add1)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestBiasAndSideInput) {
  // max(0, conv(x, w) + side_input + bias);
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,3,64] broadcast(zero), dimensions={}

      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      side_input = TYPE[1,3,3,64] parameter(2)
      bias = TYPE[64] parameter(3)

      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      broadcasted_bias = TYPE[1,3,3,64] broadcast(bias), dimensions={3}
      add1 = TYPE[1,3,3,64] add(conv, broadcasted_bias)
      add2 = TYPE[1,3,3,64] add(add1, side_input)
      ROOT relu = TYPE[1,3,3,64] maximum(zeros, add2)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestScaledConv) {
  // max(0, 0.999994934 * conv(x, w));
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,32,9,9] broadcast(zero), dimensions={}
      alpha_conv_scalar = TYPE[] constant(0.999994934)

      input = TYPE[1,17,9,9] parameter(0)
      filter = TYPE[3,3,17,32] parameter(1)

      conv = TYPE[1,32,9,9] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
      alpha_conv = TYPE[1,32,9,9] broadcast(alpha_conv_scalar), dimensions={}
      scaled_conv = TYPE[1,32,9,9] multiply(conv, alpha_conv)
      ROOT relu = TYPE[1,32,9,9] maximum(zeros, scaled_conv)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestNoCrashOnInf) {
  EXPECT_TRUE(RunAndCompare(R"(
    HloModule Test

    ENTRY Test {
      zero = f32[] constant(inf)
      zeros = f32[1,32,9,9] broadcast(zero), dimensions={}
      alpha_conv_scalar = f32[] constant(0.999994934)

      input = f32[1,17,9,9] parameter(0)
      filter = f32[3,3,17,32] parameter(1)

      conv = f32[1,32,9,9] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
      alpha_conv = f32[1,32,9,9] broadcast(alpha_conv_scalar), dimensions={}
      scaled_conv = f32[1,32,9,9] multiply(conv, alpha_conv)
      ROOT relu = f32[1,32,9,9] maximum(zeros, scaled_conv)
    })",
                            ErrorSpec{0.01}));
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvAndScaledSideInput) {
  // max(0, conv(x, w) + 0.899994934 * side_input);
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,3,64] broadcast(zero), dimensions={}
      alpha_side_input_scalar = TYPE[] constant(0.899994934)
      alpha_side_input = TYPE[1,3,3,64] broadcast(alpha_side_input_scalar), dimensions={}

      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      side_input = TYPE[1,3,3,64] parameter(2)

      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      scaled_side_input = TYPE[1,3,3,64] multiply(side_input, alpha_side_input)
      add1 = TYPE[1,3,3,64] add(conv, scaled_side_input)
      ROOT relu = TYPE[1,3,3,64] maximum(zeros, add1)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestScaledConvAndScaledSideInput) {
  // max(0, 0.999994934 * conv(x, w) + 0.899994934 * side_input);
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,3,64] broadcast(zero), dimensions={}
      alpha_conv_scalar = TYPE[] constant(0.999994934)
      alpha_conv = TYPE[1,3,3,64] broadcast(alpha_conv_scalar), dimensions={}
      alpha_side_input_scalar = TYPE[] constant(0.899994934)
      alpha_side_input = TYPE[1,3,3,64] broadcast(alpha_side_input_scalar), dimensions={}

      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      side_input = TYPE[1,3,3,64] parameter(2)

      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      scaled_conv = TYPE[1,3,3,64] multiply(conv, alpha_conv)
      scaled_side_input = TYPE[1,3,3,64] multiply(side_input, alpha_side_input)
      add1 = TYPE[1,3,3,64] add(scaled_conv, scaled_side_input)
      ROOT relu = TYPE[1,3,3,64] maximum(zeros, add1)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestScaledConvAndScaledSideInputWithBias) {
  // max(0, 0.999994934 * conv(x, w) + 0.899994934 * side_input + bias);
  TestMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      zero = TYPE[] constant(0)
      zeros = TYPE[1,3,3,64] broadcast(zero), dimensions={}
      alpha_conv_scalar = TYPE[] constant(0.999994934)
      alpha_conv = TYPE[1,3,3,64] broadcast(alpha_conv_scalar), dimensions={}
      alpha_side_input_scalar = TYPE[] constant(0.899994934)
      alpha_side_input = TYPE[1,3,3,64] broadcast(alpha_side_input_scalar), dimensions={}

      input = TYPE[1,3,3,64] parameter(0)
      filter = TYPE[3,3,64,64] parameter(1)
      side_input = TYPE[1,3,3,64] parameter(2)
      bias = TYPE[64] parameter(3)

      conv = TYPE[1,3,3,64] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1
      scaled_conv = TYPE[1,3,3,64] multiply(conv, alpha_conv)
      scaled_side_input = TYPE[1,3,3,64] multiply(side_input, alpha_side_input)
      broadcasted_bias = TYPE[1,3,3,64] broadcast(bias), dimensions={3}
      add1 = TYPE[1,3,3,64] add(scaled_conv, broadcasted_bias)
      add2 = TYPE[1,3,3,64] add(add1, scaled_side_input)
      ROOT relu = TYPE[1,3,3,64] maximum(zeros, add2)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestMatchMaxZeroOnly) {
  // max(0.1, conv(x, w)) shouldn't match.
  TestNotMatchWithAllTypes(R"(
    HloModule Test

    ENTRY Test {
      point_one = TYPE[] constant(0.1)
      point_ones = TYPE[1,32,9,9] broadcast(point_one), dimensions={}

      input = TYPE[1,17,9,9] parameter(0)
      filter = TYPE[3,3,17,32] parameter(1)

      conv = TYPE[1,32,9,9] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
      ROOT relu = TYPE[1,32,9,9] maximum(point_ones, conv)
    })");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestPreservesFeatureGroupCount) {
  // The convolution below would crash if feature_count is not preserved.
  const char* kHloString = R"(
    HloModule jaxpr_computation__6.19

    primitive_computation__1.4 {
      parameter.5 = f32[] parameter(0)
      parameter.6 = f32[] parameter(1)
      ROOT add.7 = f32[] add(parameter.5, parameter.6)
    }

    ENTRY jaxpr_computation__7.8 {
      parameter.11 = f32[2,64,64,53]{3,2,1,0} parameter(1)
      parameter.10 = f32[3,3,1,53]{3,2,1,0} parameter(0)
      convolution.12 = f32[2,64,64,53]{3,2,1,0} convolution(parameter.11, parameter.10), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=53
      constant.13 = f32[] constant(0)
      broadcast.14 = f32[2,64,64,53]{3,2,1,0} broadcast(constant.13), dimensions={}
      maximum.15 = f32[2,64,64,53]{3,2,1,0} maximum(convolution.12, broadcast.14)
      ROOT reduce.17 = f32[] reduce(maximum.15, constant.13), dimensions={0,1,2,3}, to_apply=primitive_computation__1.4
    }
  )";
  EXPECT_TRUE(RunAndCompare(kHloString, ErrorSpec{0.01}));
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       ROOT conv_a = f8e4m3fn[1,16,6,6] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1

    })",
      // fusion
      R"(
// CHECK: [[fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvScaledOutputF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale = f32[] parameter(2)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_scaled = f32[1,16,6,6] multiply(conv_a, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped)

    })",
      // fusion
      R"(
// CHECK: [[fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: multiply(
// CHECK: clamp(
// CHECK: convert(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvInvscaledOutputF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale = f32[] parameter(2)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_scaled = f32[1,16,6,6] divide(conv_a, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped)

    })",
      // fusion
      R"(
// CHECK: [[fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: divide(
// CHECK: clamp(
// CHECK: convert(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestConvScaledF8Parameterized) {
  MAYBE_SKIP_TEST("F8");
  TestF8Parameterized(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = <<InputType>>[1,128,6,6] parameter(0)
       filter = <<FilterType>>[3,3,128,16] parameter(1)
       input_scale = f32[] parameter(2)
       input_scale_bcast = f32[1,128,6,6] broadcast(input_scale), dimensions={}
       filter_scale = f32[] parameter(3)
       filter_scale_bcast = f32[3,3,128,16] broadcast(filter_scale), dimensions={}
       input_f32 = f32[1,128,6,6] convert(input)
       input_unscaled = f32[1,128,6,6] multiply(input_f32, input_scale_bcast)
       filter_f32 = f32[3,3,128,16] convert(filter)
       filter_unscaled = f32[3,3,128,16] multiply(filter_f32, filter_scale_bcast)
       z_scale = f32[] parameter(4)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_unscaled, filter_unscaled), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_scaled = f32[1,16,6,6] multiply(conv_a, z_scale_bcast)
       c1 = f32[] constant(<<ClampLower>>)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(<<ClampUpper>>)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled, c2_bcast)
       ROOT conv_f8 = <<OutputType>>[1,16,6,6] convert(conv_a_clamped)

    })",
      // fusion
      R"(
// CHECK: [[fusion:%[^ ]+]] = <<OutputType>>[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]])
      )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: multiply(
// CHECK: clamp(
// CHECK: convert(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvScaledBiasF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_scale = f32[] parameter(2)
       input_scale_bcast = f32[1,128,6,6] broadcast(input_scale), dimensions={}
       filter_scale = f32[] parameter(3)
       filter_scale_bcast = f32[3,3,128,16] broadcast(filter_scale), dimensions={}
       input_f32 = f32[1,128,6,6] convert(input)
       input_unscaled = f32[1,128,6,6] multiply(input_f32, input_scale_bcast)
       filter_f32 = f32[3,3,128,16] convert(filter)
       filter_unscaled = f32[3,3,128,16] multiply(filter_f32, filter_scale_bcast)
       bias = f32[1,16,6,6] parameter(4)
       z_scale = f32[] parameter(5)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_unscaled, filter_unscaled), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_bias = f32[1,16,6,6] add(conv_a, bias)
       conv_a_scaled = f32[1,16,6,6] multiply(conv_a_bias, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped)

    })",
      // fusion
      R"(
// CHECK: [[fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]], [[OPERAND3:%[^ ]+]])
      )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: add(
// CHECK: multiply(
// CHECK: convert(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvScaledReluF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale = f32[] parameter(2)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       c = f32[] constant(0)
       c_bcast = f32[1,16,6,6] broadcast(c), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       relu_a = f32[1,16,6,6] maximum(conv_a, c_bcast)
       relu_a_scaled = f32[1,16,6,6] multiply(relu_a, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       relu_a_clamped = f32[1,16,6,6] clamp(c1_bcast, relu_a_scaled, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(relu_a_clamped)

    })",
      // fusion
      R"(
// CHECK: [[fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: maximum(
// CHECK: multiply(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvScaledRelu6F8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale = f32[] parameter(2)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       c0 = f32[] constant(0)
       c0_bcast = f32[1,16,6,6] broadcast(c0), dimensions={}
       c6 = f32[] constant(6)
       c6_bcast = f32[1,16,6,6] broadcast(c6), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       relu6_a = f32[1,16,6,6] clamp(c0_bcast, conv_a, c6_bcast)
       relu6_a_scaled = f32[1,16,6,6] multiply(relu6_a, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       relu6_a_clamped = f32[1,16,6,6] clamp(c1_bcast, relu6_a_scaled, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(relu6_a_clamped)

    })",
      // fusion
      R"(
// CHECK: [[fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: clamp(
// CHECK: multiply(
// CHECK: clamp(
// CHECK: convert(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvScaledEluF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale = f32[] parameter(2)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       c0 = f32[] constant(0)
       c0_bcast = f32[1,16,6,6] broadcast(c0), dimensions={}
       alpha = f32[] constant(0.2)
       alpha_bcast = f32[1,16,6,6] broadcast(alpha), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_compare = compare(conv_a, c0_bcast), direction=GT
       expm1_a = exponential-minus-one(conv_a)
       elu_a = select(conv_a_compare, conv_a, expm1_a)
       elu_a_scaled = f32[1,16,6,6] multiply(elu_a, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       elu_a_clamped = f32[1,16,6,6] clamp(c1_bcast, elu_a_scaled, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(elu_a_clamped)

    })",
      // fusion
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: compare(
// CHECK: select(
// CHECK: multiply(
// CHECK: clamp(
// CHECK: convert(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvScaledLeakyReluF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale = f32[] parameter(2)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       c0 = f32[] constant(0)
       c0_bcast = f32[1,16,6,6] broadcast(c0), dimensions={}
       alpha = f32[] constant(0.2)
       alpha_bcast = f32[1,16,6,6] broadcast(alpha), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_compare = compare(conv_a, c0_bcast), direction=GT
       conv_a_alpha = multiply(conv_a, alpha_bcast)
       lrelu_a = select(conv_a_compare, conv_a, conv_a_alpha)
       lrelu_a_scaled = f32[1,16,6,6] multiply(lrelu_a, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       lrelu_a_clamped = f32[1,16,6,6] clamp(c1_bcast, lrelu_a_scaled, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(lrelu_a_clamped)

    })",
      // fusion
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: compare(
// CHECK: select(
// CHECK: multiply(
// CHECK: clamp(
// CHECK: convert(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvAmaxF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    apply {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT c = f32[] maximum(a, b)
    }

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_scale = f32[] parameter(2)
       input_scale_bcast = f32[1,16,6,6] broadcast(input_scale), dimensions={}
       filter_scale = f32[] parameter(3)
       filter_scale_bcast = f32[1,16,6,6] broadcast(filter_scale), dimensions={}
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_input_scaled = f32[1,16,6,6] multiply(conv_a, input_scale_bcast)
       conv_a_filter_scaled = f32[1,16,6,6] multiply(conv_a_input_scaled, filter_scale_bcast)
       z_scale = f32[] parameter(4)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       conv_a_scaled = f32[1,16,6,6] multiply(conv_a_filter_scaled, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled, c2_bcast)
       conv_a_clamped_f8 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped)
       abs_conv_a = f32[1,16,6,6] abs(conv_a_filter_scaled)
       c0 = f32[] constant(-inf)
       amax = f32[] reduce(abs_conv_a, c0), dimensions={0,1,2,3}, to_apply=apply
       ROOT conv_f8 = (f8e4m3fn[1,16,6,6], f32[]) tuple(conv_a_clamped_f8, amax)
    })",
      // fusion
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = (f8e4m3fn[1,6,6,16]{3,2,1,0}, f32[]) fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]], [[OPERAND3:%[^ ]+]], [[OPERAND4:%[^ ]+]])
    )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: multiply(
// CHECK: multiply(
// CHECK: abs(
// CHECK: reduce(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvReluAmaxF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    apply {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT c = f32[] maximum(a, b)
    }

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_scale = f32[] parameter(2)
       input_scale_bcast = f32[1,16,6,6] broadcast(input_scale), dimensions={}
       filter_scale = f32[] parameter(3)
       filter_scale_bcast = f32[1,16,6,6] broadcast(filter_scale), dimensions={}
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       c = f32[] constant(0)
       c_bcast = f32[1,16,6,6] broadcast(c), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_input_scaled = f32[1,16,6,6] multiply(conv_a, input_scale_bcast)
       conv_a_filter_scaled = f32[1,16,6,6] multiply(conv_a_input_scaled, filter_scale_bcast)
       relu_a = f32[1,16,6,6] maximum(conv_a_filter_scaled, c_bcast)
       z_scale = f32[] parameter(4)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       relu_a_scaled = f32[1,16,6,6] multiply(relu_a, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       relu_a_clamped = f32[1,16,6,6] clamp(c1_bcast, relu_a_scaled, c2_bcast)
       relu_a_clamped_f8 = f8e4m3fn[1,16,6,6] convert(relu_a_clamped)
       abs_relu_a = f32[1,16,6,6] abs(relu_a)
       c0 = f32[] constant(-inf)
       amax = f32[] reduce(abs_relu_a, c0), dimensions={0,1,2,3}, to_apply=apply
       ROOT conv_f8 = (f8e4m3fn[1,16,6,6], f32[]) tuple(relu_a_clamped_f8, amax)
    })",
      // fusion
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = (f8e4m3fn[1,6,6,16]{3,2,1,0}, f32[]) fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]], [[OPERAND3:%[^ ]+]], [[OPERAND4:%[^ ]+]])
    )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: multiply(
// CHECK: multiply(
// CHECK: maximum(
// CHECK: reduce(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestConvScaledOutputMultipleUsersF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale0 = f32[] parameter(2)
       z_scale0_bcast = f32[1,16,6,6] broadcast(z_scale0), dimensions={}
       z_scale1 = f32[] parameter(3)
       z_scale1_bcast = f32[1,16,6,6] broadcast(z_scale1), dimensions={}
       z_scale2 = f32[] parameter(4)
       z_scale2_bcast = f32[1,16,6,6] broadcast(z_scale2), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_scaled0 = f32[1,16,6,6] multiply(conv_a, z_scale0_bcast)
       conv_a_scaled1 = f32[1,16,6,6] multiply(conv_a_scaled0, z_scale1_bcast)
       conv_a_scaled2 = f32[1,16,6,6] multiply(conv_a_scaled0, z_scale2_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped0 = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled1, c2_bcast)
       conv_a_clamped1 = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled2, c2_bcast)
       conv_a_convert0 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped0)
       conv_a_convert1 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped1)
       ROOT conv_f8 = (f8e4m3fn[1,16,6,6], f8e4m3fn[1,16,6,6]) tuple(conv_a_convert0, conv_a_convert1)

    })",
      // fusion
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = f32[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: multiply({{.*}}
// CHECK-NEXT: }
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestConvScaledOutputMultipleUsersInGraphAddF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale0 = f32[] parameter(2)
       z_scale0_bcast = f32[1,16,6,6] broadcast(z_scale0), dimensions={}
       z_scale1 = f32[] parameter(3)
       z_scale1_bcast = f32[1,16,6,6] broadcast(z_scale1), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_scaled0 = f32[1,16,6,6] multiply(conv_a, z_scale0_bcast)
       conv_a_scaled1 = f32[1,16,6,6] multiply(conv_a, z_scale1_bcast)
       conv_a_scaled_sum = f32[1,16,6,6] add(conv_a_scaled0, conv_a_scaled1)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled_sum, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped)
    })",
      // fusion
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]], [[OPERAND3:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: multiply(
// CHECK: multiply(
// CHECK: add(
// CHECK: clamp(
// CHECK: convert({{.*}}
// CHECK-NEXT: }
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestConvScaledOutputMultipleUsersInGraphDoubleAddF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale0 = f32[] parameter(2)
       z_scale0_bcast = f32[1,16,6,6] broadcast(z_scale0), dimensions={}
       z_scale1 = f32[] parameter(3)
       z_scale1_bcast = f32[1,16,6,6] broadcast(z_scale1), dimensions={}
       z_scale2 = f32[] parameter(4)
       z_scale2_bcast = f32[1,16,6,6] broadcast(z_scale2), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_scaled0 = f32[1,16,6,6] multiply(conv_a, z_scale0_bcast)
       conv_a_scaled1 = f32[1,16,6,6] multiply(conv_a, z_scale1_bcast)
       conv_a_scaled_sum0 = f32[1,16,6,6] add(conv_a_scaled0, conv_a_scaled1)
       conv_a_scaled2 = f32[1,16,6,6] multiply(conv_a, z_scale2_bcast)
       conv_a_scaled_sum1 = f32[1,16,6,6] add(conv_a_scaled_sum0, conv_a_scaled2)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled_sum1, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped)
    })",
      // fusion
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]], [[OPERAND3:%[^ ]+]], [[OPERAND4:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: multiply(
// CHECK: multiply(
// CHECK: add(
// CHECK: multiply(
// CHECK: add(
// CHECK: clamp(
// CHECK: convert({{.*}}
// CHECK-NEXT: }
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestConvScaledOutputMultipleUsersInGraphTripleAddF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale0 = f32[] parameter(2)
       z_scale0_bcast = f32[1,16,6,6] broadcast(z_scale0), dimensions={}
       z_scale1 = f32[] parameter(3)
       z_scale1_bcast = f32[1,16,6,6] broadcast(z_scale1), dimensions={}
       z_scale2 = f32[] parameter(4)
       z_scale2_bcast = f32[1,16,6,6] broadcast(z_scale2), dimensions={}
       z_scale3 = f32[] parameter(5)
       z_scale3_bcast = f32[1,16,6,6] broadcast(z_scale3), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_scaled0 = f32[1,16,6,6] multiply(conv_a, z_scale0_bcast)
       conv_a_scaled1 = f32[1,16,6,6] multiply(conv_a, z_scale1_bcast)
       conv_a_scaled_sum0 = f32[1,16,6,6] add(conv_a_scaled0, conv_a_scaled1)
       conv_a_scaled2 = f32[1,16,6,6] multiply(conv_a, z_scale2_bcast)
       conv_a_scaled3 = f32[1,16,6,6] multiply(conv_a, z_scale3_bcast)
       conv_a_scaled_sum1 = f32[1,16,6,6] add(conv_a_scaled2, conv_a_scaled3)
       conv_a_scaled_sum2 = f32[1,16,6,6] add(conv_a_scaled_sum0, conv_a_scaled_sum1)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled_sum2, c2_bcast)
       ROOT conv_f8 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped)

    })",
      // custom_call
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = f8e4m3fn[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]], [[OPERAND3:%[^ ]+]], [[OPERAND4:%[^ ]+]], /*index=5*/[[OPERAND5:%[^ ]+]])
  )",
      // serialized_graph
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: multiply(
// CHECK: multiply(
// CHECK: add(
// CHECK: multiply(
// CHECK: multiply(
// CHECK: add(
// CHECK: add(
// CHECK: clamp(
// CHECK: convert({{.*}}
// CHECK-NEXT: }
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestConvScaledOutputUnsupportedUserF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       z_scale = f32[] parameter(2)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_tr = f32[1,16,6,6] transpose(conv_a), dimensions={0,1,2,3}
       conv_a_scaled = f32[1,16,6,6] multiply(conv_a, z_scale_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled, c2_bcast)
       conv_a_convert = f8e4m3fn[1,16,6,6] convert(conv_a_clamped)
       ROOT conv_f8 = (f8e4m3fn[1,16,6,6], f32[1,16,6,6]) tuple(conv_a_convert, conv_a_tr)

    })",
      // fusion
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = f32[1,6,6,16]{3,2,1,0} fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]])
  )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution({{.*}}
// CHECK-NEXT: }
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestConvAddOperandReachableFromAmaxF8) {
  MAYBE_SKIP_TEST("F8");
  TestF8(
      // pre_hlo
      R"(
    HloModule Test

    apply {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT c = f32[] maximum(a, b)
    }

    ENTRY Test {
       input = f8e4m3fn[1,128,6,6] parameter(0)
       filter = f8e4m3fn[3,3,128,16] parameter(1)
       input_scale = f32[] parameter(2)
       input_scale_bcast = f32[1,16,6,6] broadcast(input_scale), dimensions={}
       filter_scale = f32[] parameter(3)
       filter_scale_bcast = f32[1,16,6,6] broadcast(filter_scale), dimensions={}
       input_f32 = f32[1,128,6,6] convert(input)
       filter_f32 = f32[3,3,128,16] convert(filter)
       conv_a = f32[1,16,6,6] convolution(input_f32, filter_f32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
       conv_a_0 = f32[1,16,6,6] multiply(conv_a, input_scale_bcast)
       conv_a_1 = f32[1,16,6,6] multiply(conv_a_0, filter_scale_bcast)
       z_scale = f32[] parameter(4)
       z_scale_bcast = f32[1,16,6,6] broadcast(z_scale), dimensions={}
       conv_a_scaled = f32[1,16,6,6] multiply(conv_a_1, z_scale_bcast)
       abs_conv_a = f32[1,16,6,6] abs(conv_a_1)
       c0 = f32[] constant(-inf)
       amax = f32[] reduce(abs_conv_a, c0), dimensions={0,1,2,3}, to_apply=apply
       amax_bcast = f32[1,16,6,6] broadcast(amax), dimensions={}
       conv_a_scaled_amax = f32[1,16,6,6] add(conv_a_scaled, amax_bcast)
       c1 = f32[] constant(-448.)
       c1_bcast = f32[1,16,6,6] broadcast(c1), dimensions={}
       c2 = f32[] constant(448.)
       c2_bcast = f32[1,16,6,6] broadcast(c2), dimensions={}
       conv_a_clamped = f32[1,16,6,6] clamp(c1_bcast, conv_a_scaled_amax, c2_bcast)
       conv_a_clamped_f8 = f8e4m3fn[1,16,6,6] convert(conv_a_clamped)
       ROOT conv_f8 = (f8e4m3fn[1,16,6,6], f32[]) tuple(conv_a_clamped_f8, amax)
    })",
      // fusion
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = (f32[1,6,6,16]{3,2,1,0}, f32[]) fusion([[OPERAND0:%[^ ]+]], [[OPERAND1:%[^ ]+]], [[OPERAND2:%[^ ]+]], [[OPERAND3:%[^ ]+]], [[OPERAND4:%[^ ]+]])
    )",
      // fusion_comp
      R"(
// CHECK: conv_fprop_fusion_comp{{.*}} {
// CHECK: convolution(
// CHECK: multiply(
// CHECK: multiply(
// CHECK: multiply(
// CHECK: reduce(
// CHECK: ENTRY
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestConvInt8ToInt8) {
  MAYBE_SKIP_TEST("I8");
  // max(0, clamp(conv(x, w)))); for int8_t
  TestClamp(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
      zero = s8[] constant(0)
      zeros = s8[1,32,9,9] broadcast(zero), dimensions={}

      input = s8[1,17,9,9] parameter(0)
      filter = s8[3,3,17,32] parameter(1)

      inputs32 = s32[1,17,9,9] convert(input)
      filters32 = s32[3,3,17,32] convert(filter)

      conv = s32[1,32,9,9] convolution(inputs32, filters32), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1

      lower = s32[] constant(-128)
      lowers = s32[1,32,9,9] broadcast(lower), dimensions={}
      upper = s32[] constant(127)
      uppers = s32[1,32,9,9] broadcast(upper), dimensions={}

      clamp = s32[1,32,9,9] clamp(lowers, conv, uppers)

      ROOT convert = s8[1,32,9,9] convert(clamp)
    })",
      // post_hlo
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = s8[1,9,9,32]{3,2,1,0} fusion([[fusion_2_1:%[^ ]+]], [[fusion_1_2:%[^ ]+]])
      )");
}

// Disabled per b/190854862 or nvbugs/3326122.
TEST_F(ConvFusionRewriterIntegrationTest, DISABLED_TestFusedConvInt8ToFloat) {
  MAYBE_SKIP_TEST("I8");
  // max(0, convert<float>(conv<int32_t>(int8_x),
  // conv<int32_t>(int8_w))+float_bias)); int8_t to float via bias.
  TestClamp(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
      zero = f32[] constant(0)
      zeros = f32[1,3,3,64] broadcast(zero), dimensions={}

      input = s8[1,3,3,64] parameter(0)
      filter = s8[3,3,64,64] parameter(1)
      bias = f32[64] parameter(2)

      inputs32 = s32[1,3,3,64] convert(input)
      filters32 = s32[3,3,64,64] convert(filter)

      conv = s32[1,3,3,64] convolution(inputs32, filters32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1

      convfloat = f32[1,3,3,64] convert(conv)
      broadcasted_bias = f32[1,3,3,64] broadcast(bias), dimensions={3}
      add1 = f32[1,3,3,64] add(convfloat, broadcasted_bias)
      ROOT relu = f32[1,3,3,64] maximum(zeros, add1)
    })",
      // post_hlo
      R"(
      ; CHECK-LABEL: ENTRY %Test (input: s8[1,3,3,64], filter: s8[3,3,64,64], bias: f32[64]) -> f32[1,3,3,64] {
      ; CHECK:  [[custom_call_0:%[^ ]+]]{{(\.[0-9])?}} = (f32[1,3,3,64]{3,2,1,0}, u8[{{[0-9]*}}]{0}) custom-call([[input_1:%[^ ]+]], [[copy_2:%[^ ]+]]{{(\.[0-9])?}}, [[bias_3:%[^ ]+]]), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, custom_call_target="__cudnn$convBiasActivationForward", backend_config=
      ; CHECK-NEXT:  ROOT [[get_tuple_element_4:%[^ ]+]]{{(\.[0-9])?}} = f32[1,3,3,64]{3,2,1,0} get-tuple-element([[custom_call_0]]{{(\.[0-9])?}}), index=0
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestFusedConvWithScaledInt8SideInputBiasInt8ToInt8) {
  MAYBE_SKIP_TEST("I8");
  // clamp(max(0, alpha_conv * conv(x, w) + alpha_side *
  // convert<int32_t>(int8_side_input) + bias)); for int8_t
  TestClamp(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
      zero = f32[] constant(0)
      zeros = f32[1,3,3,64] broadcast(zero), dimensions={}
      alpha_conv_scalar = f32[] constant(0.999994934)
      alpha_conv = f32[1,3,3,64] broadcast(alpha_conv_scalar), dimensions={}
      alpha_side_input_scalar = f32[] constant(0.899994934)
      alpha_side_input = f32[1,3,3,64] broadcast(alpha_side_input_scalar), dimensions={}

      input = s8[1,3,3,64] parameter(0)
      filter = s8[3,3,64,64] parameter(1)
      side_input = s8[1,3,3,64] parameter(2)
      bias = f32[64] parameter(3)

      inputs32 = s32[1,3,3,64] convert(input)
      filters32 = s32[3,3,64,64] convert(filter)
      side_input_f32 = f32[1,3,3,64] convert(side_input)

      conv = s32[1,3,3,64] convolution(inputs32, filters32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1

      convfloat = f32[1,3,3,64] convert(conv)
      scaled_conv = f32[1,3,3,64] multiply(convfloat, alpha_conv)
      scaled_side_input = f32[1,3,3,64] multiply(side_input_f32, alpha_side_input)
      broadcasted_bias = f32[1,3,3,64] broadcast(bias), dimensions={3}
      add1 = f32[1,3,3,64] add(scaled_conv, broadcasted_bias)
      add2 = f32[1,3,3,64] add(add1, scaled_side_input)
      relu = f32[1,3,3,64] maximum(zeros, add2)

      lower = f32[] constant(-128)
      lowers = f32[1,3,3,64] broadcast(lower), dimensions={}
      upper = f32[] constant(127)
      uppers = f32[1,3,3,64] broadcast(upper), dimensions={}

      clamp = f32[1,3,3,64] clamp(lowers, relu, uppers)

      ROOT convert = s8[1,3,3,64] convert(clamp)
    })",
      // post_hlo
      R"(
// CHECK: [[conv_fusion:%[^ ]+]] = s8[1,3,3,64]{3,2,1,0} fusion([[input_1:%[^ ]+]], [[transpose_2:%[^ ]+]], [[bias_3:%[^ ]+]], [[side_input_4:%[^ ]+]])
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestFusedConvWithScaledFloatSideInputBiasInt8ToInt8) {
  MAYBE_SKIP_TEST("I8");
  // From:
  // convert<int8_t>(clamp(max(0, alpha_conv * conv(x, w) + alpha_side *
  // float_side_input + bias))); To: convert<int8_t>(clamp(conv(int8_x, int8_w,
  // float_alpha_side, float_side_input, float_bias)));
  TestClamp(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
      zero = f32[] constant(0)
      zeros = f32[1,3,3,64] broadcast(zero), dimensions={}
      alpha_conv_scalar = f32[] constant(0.999994934)
      alpha_conv = f32[1,3,3,64] broadcast(alpha_conv_scalar), dimensions={}
      alpha_side_input_scalar = f32[] constant(0.899994934)
      alpha_side_input = f32[1,3,3,64] broadcast(alpha_side_input_scalar), dimensions={}

      input = s8[1,3,3,64] parameter(0)
      filter = s8[3,3,64,64] parameter(1)
      side_input = f32[1,3,3,64] parameter(2)
      bias = f32[64] parameter(3)

      inputs32 = s32[1,3,3,64] convert(input)
      filters32 = s32[3,3,64,64] convert(filter)

      conv = s32[1,3,3,64] convolution(inputs32, filters32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1

      convfloat = f32[1,3,3,64] convert(conv)
      scaled_conv = f32[1,3,3,64] multiply(convfloat, alpha_conv)
      scaled_side_input = f32[1,3,3,64] multiply(side_input, alpha_side_input)
      broadcasted_bias = f32[1,3,3,64] broadcast(bias), dimensions={3}
      add1 = f32[1,3,3,64] add(scaled_conv, broadcasted_bias)
      add2 = f32[1,3,3,64] add(add1, scaled_side_input)
      relu = f32[1,3,3,64] maximum(zeros, add2)

      lower = f32[] constant(-128)
      lowers = f32[1,3,3,64] broadcast(lower), dimensions={}
      upper = f32[] constant(127)
      uppers = f32[1,3,3,64] broadcast(upper), dimensions={}

      clamp = f32[1,3,3,64] clamp(lowers, relu, uppers)

      ROOT convert = s8[1,3,3,64] convert(clamp)
    })",
      //  post_hlo
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = s8[1,3,3,64]{3,2,1,0} fusion([[input_1:%[^ ]+]], [[transpose_2:%[^ ]+]], [[bias_3:%[^ ]+]], [[side_input_4:%[^ ]+]])
      )");
}

// TODO(b/485220832) Re-enable this test once e2e conv fusion pipeline is
// finalized.
TEST_F(ConvFusionRewriterIntegrationTest,
       DISABLED_TestFusedConvWithScaledInt8SideInputBiasInt8ToFloat) {
  MAYBE_SKIP_TEST("I8");
  // From:
  // clamp(max(0, alpha_conv * conv(x, w) + alpha_side *
  // convert<float>(int8_side_input) + bias)); To: clamp(conv(int8_x, int8_w,
  // float_alpha_side, convert<float>(int8_side_input), float_bias));
  TestClamp(
      // pre_hlo
      R"(
    HloModule Test

    ENTRY Test {
      zero = f32[] constant(0)
      zeros = f32[1,3,3,64] broadcast(zero), dimensions={}
      alpha_conv_scalar = f32[] constant(0.999994934)
      alpha_conv = f32[1,3,3,64] broadcast(alpha_conv_scalar), dimensions={}
      alpha_side_input_scalar = f32[] constant(0.899994934)
      alpha_side_input = f32[1,3,3,64] broadcast(alpha_side_input_scalar), dimensions={}

      input = s8[1,3,3,64] parameter(0)
      filter = s8[3,3,64,64] parameter(1)
      side_input = s8[1,3,3,64] parameter(2)
      bias = f32[64] parameter(3)

      inputs32 = s32[1,3,3,64] convert(input)
      filters32 = s32[3,3,64,64] convert(filter)
      side_input_f32 = f32[1,3,3,64] convert(side_input)

      conv = s32[1,3,3,64] convolution(inputs32, filters32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, feature_group_count=1

      convfloat = f32[1,3,3,64] convert(conv)
      scaled_conv = f32[1,3,3,64] multiply(convfloat, alpha_conv)
      scaled_side_input = f32[1,3,3,64] multiply(side_input_f32, alpha_side_input)
      broadcasted_bias = f32[1,3,3,64] broadcast(bias), dimensions={3}
      add1 = f32[1,3,3,64] add(scaled_conv, broadcasted_bias)
      add2 = f32[1,3,3,64] add(add1, scaled_side_input)
      relu = f32[1,3,3,64] maximum(zeros, add2)

      lower = f32[] constant(-128)
      lowers = f32[1,3,3,64] broadcast(lower), dimensions={}
      upper = f32[] constant(127)
      uppers = f32[1,3,3,64] broadcast(upper), dimensions={}

      ROOT clamp = f32[1,3,3,64] clamp(lowers, relu, uppers)
    })",
      // post_hlo
      R"(
// CHECK: [[cudnn_fusion:%[^ ]+]] = f32[1,3,3,64]{3,2,1,0} fusion([[input_1:%[^ ]+]], [[transpose_2:%[^ ]+]], [[bias_3:%[^ ]+]], [[fusion_1_4:%[^ ]+]])
      )");
}

TEST_F(ConvFusionRewriterUnitTest, EpilogueNotFusedOnPreAmpere) {
  const char* const hlo_string = R"(
    HloModule Test

    ENTRY Test {
      input = f16[1,16,16,16] parameter(0)
      filter = f16[3,3,16,32] parameter(1)
      conv = f16[1,16,16,32] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_01io->b01f
      bias = f16[32] parameter(2)
      bcast = f16[1,16,16,32] broadcast(bias), dimensions={3}
      ROOT add = f16[1,16,16,32] add(conv, bcast)
    })";

  se::DeviceDescription volta_device;
  volta_device.set_gpu_compute_capability(se::CudaComputeCapability::Volta());

  // On Volta (SM70), epilogue should NOT be fused into the custom fusion.
  RunAndMatch(hlo_string,
              m::Add(m::Fusion(m::Parameter(0), m::Parameter(1))
                         .WithFusionKind(HloInstruction::FusionKind::kCustom),
                     m::Broadcast(m::Parameter(2))),
              /*run_algebraic_simplifier=*/false, volta_device);

  se::DeviceDescription ampere_device;
  ampere_device.set_gpu_compute_capability(se::CudaComputeCapability::Ampere());

  // On Ampere+ (SM80+), epilogue SHOULD be fused into the custom fusion.
  RunAndMatch(hlo_string,
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(2))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom)
                  .WithShape(F16, {1, 16, 16, 32}),
              /*run_algebraic_simplifier=*/false, ampere_device);
}

TEST_F(ConvFusionRewriterUnitTest, NonChannel1DBroadcastNotFusedIntoCudnn) {
  const char* const hlo_string = R"(
    HloModule Test

    ENTRY Test {
      input = f32[4,8,8,32] parameter(0)
      filter = f32[3,3,3,32] parameter(1)
      conv = f32[4,8,8,3] convolution(input, filter),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f
      scale = f32[4] parameter(2)
      bcast = f32[4,8,8,3] broadcast(scale), dimensions={0}
      ROOT mul = f32[4,8,8,3] multiply(conv, bcast)
    })";

  se::DeviceDescription ampere_device;
  ampere_device.set_gpu_compute_capability(se::CudaComputeCapability::Ampere());

  RunAndMatch(
      hlo_string,
      m::Fusion(m::Parameter(0), m::Parameter(1), m::Broadcast(m::Parameter(2)))
          .WithFusionKind(HloInstruction::FusionKind::kCustom)
          .WithShape(F32, {4, 8, 8, 3}),
      /*run_algebraic_simplifier=*/false, ampere_device);
}

TEST_F(ConvFusionRewriterUnitTest,
       UnnormalizedNHWC1DBroadcastUsesOutputFeatureDim) {
  se::DeviceDescription ampere_device;
  ampere_device.set_gpu_compute_capability(se::CudaComputeCapability::Ampere());

  constexpr absl::string_view kHloTemplate = R"(
    HloModule Test
    ENTRY Test {
      input = f32[1,4,5,5]{1,3,2,0} parameter(0)
      filter = f32[3,3,4,8]{2,1,0,3} parameter(1)
      conv = f32[1,8,5,5]{1,3,2,0} convolution(input, filter),
               window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01
      vec = f32[SIZE] parameter(2)
      bcast = f32[1,8,5,5]{1,3,2,0} broadcast(vec), dimensions={DIM}
      ROOT add = f32[1,8,5,5]{1,3,2,0} add(conv, bcast)
    })";
  // Spatial dim 3 is not fused; output feature dim 1 is fused.
  RunAndMatch(
      absl::StrReplaceAll(kHloTemplate, {{"SIZE", "5"}, {"DIM", "3"}}),
      m::Fusion(m::Parameter(0), m::Parameter(1), m::Broadcast(m::Parameter(2)))
          .WithFusionKind(HloInstruction::FusionKind::kCustom),
      /*run_algebraic_simplifier=*/false, ampere_device);
  RunAndMatch(absl::StrReplaceAll(kHloTemplate, {{"SIZE", "8"}, {"DIM", "1"}}),
              m::Fusion(m::Parameter(0), m::Parameter(1), m::Parameter(2))
                  .WithFusionKind(HloInstruction::FusionKind::kCustom),
              /*run_algebraic_simplifier=*/false, ampere_device);
}

TEST_F(ConvFusionRewriterIntegrationTest,
       ConvEpilogueWithNonChannel1DBroadcasts) {
  MAYBE_SKIP_TEST("F32");
  if (!GetCudaComputeCapability().IsAtLeastAmpere()) {
    GTEST_SKIP() << "Conv fusion epilogue requires Ampere+.";
  }

  auto run_case = [&](absl::string_view name, absl::string_view hlo_text) {
    SCOPED_TRACE(name);
    EXPECT_THAT(GetOptimizedHlo(hlo_text), HasSubstr(kCuDnnFusionKind));
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
    DebugOptions debug_opts = module->config().debug_options();
    debug_opts.set_xla_gpu_use_runtime_fusion(true);
    debug_opts.set_xla_gpu_experimental_enable_conv_fusion(true);
    module->mutable_config().set_debug_options(debug_opts);
    EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-2, 1e-2}));
  };

  run_case("BatchBroadcastC3", R"(
    HloModule BatchBroadcastC3
    ENTRY e {
      x = f32[4,8,8,32] parameter(0)
      w = f32[3,3,3,32] parameter(1)
      conv = f32[4,8,8,3] convolution(x, w),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f
      s = f32[4] parameter(2)
      sb = f32[4,8,8,3] broadcast(s), dimensions={0}
      ROOT out = f32[4,8,8,3] multiply(conv, sb)
    })");

  run_case("BatchBroadcastC8", R"(
    HloModule BatchBroadcastC8
    ENTRY e {
      x = f32[2,4,4,8] parameter(0)
      w = f32[8,3,3,8] parameter(1)
      conv = f32[2,4,4,8] convolution(x, w),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f
      s = f32[2] parameter(2)
      sb = f32[2,4,4,8] broadcast(s), dimensions={0}
      ROOT out = f32[2,4,4,8] multiply(conv, sb)
    })");

  run_case("SpatialBroadcastH", R"(
    HloModule SpatialBroadcastH
    ENTRY e {
      x = f32[2,4,4,8] parameter(0)
      w = f32[8,3,3,8] parameter(1)
      conv = f32[2,4,4,8] convolution(x, w),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f
      s = f32[4] parameter(2)
      sb = f32[2,4,4,8] broadcast(s), dimensions={1}
      ROOT out = f32[2,4,4,8] multiply(conv, sb)
    })");

  run_case("ChannelBiasAndBatchBroadcastEpilogue", R"(
    HloModule ChannelBiasAndBatchBroadcastEpilogue
    ENTRY e {
      p0 = f32[4,8,8,32] parameter(0)
      p1 = f32[3,3,3,32] parameter(1)
      p2 = f32[3] parameter(2)
      p3 = f32[4] parameter(3)
      p4 = f32[4,8,8,3] parameter(4)
      p5_raw = f32[4] parameter(5)
      c2 = f32[] constant(2.0)
      c2b = f32[4] broadcast(c2), dimensions={}
      p5 = f32[4] add(p5_raw, c2b)
      p6 = f32[4] parameter(6)
      p7 = f32[4] parameter(7)

      b7 = f32[4,8,8,3] broadcast(p7), dimensions={0}
      mul1 = f32[4,8,8,3] multiply(b7, p4)
      b6 = f32[4,8,8,3] broadcast(p6), dimensions={0}
      conv = f32[4,8,8,3] convolution(p0, p1),
               window={size=3x3 pad=1_1x1_1},
               dim_labels=b01f_o01i->b01f
      b2 = f32[4,8,8,3] broadcast(p2), dimensions={3}
      add0 = f32[4,8,8,3] add(conv, b2)
      b3 = f32[4,8,8,3] broadcast(p3), dimensions={0}
      mul2 = f32[4,8,8,3] multiply(add0, b3)
      sub0 = f32[4,8,8,3] subtract(mul2, p4)
      b5 = f32[4,8,8,3] broadcast(p5), dimensions={0}
      div0 = f32[4,8,8,3] divide(sub0, b5)
      mul3 = f32[4,8,8,3] multiply(b6, div0)
      ROOT out = f32[4,8,8,3] add(mul1, mul3)
    })");
}

TEST_F(ConvFusionRewriterIntegrationTest, ScalarReduceEpiloguesAfterConv) {
  MAYBE_SKIP_TEST("F32");
  if (!GetCudaComputeCapability().IsAtLeastAmpere()) {
    GTEST_SKIP() << "Conv fusion epilogue requires Ampere+.";
  }

  // x = -1 and w = 1 make every conv output -18, so sum (-1944), max (0, the
  // init) and min (-18) are exact and all differ from max(abs(conv)) = 18.
  Literal x = LiteralUtil::CreateFull<float>({4, 5, 5, 2}, -1.0f);
  Literal w = LiteralUtil::CreateFull<float>({3, 3, 3, 2}, 1.0f);

  auto run_case = [&](absl::string_view reducer) {
    SCOPED_TRACE(reducer);
    const std::string hlo_text = absl::StrReplaceAll(R"(
    HloModule Test

    reducer {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT c = f32[] $reducer(a, b)
    }

    ENTRY e {
      x = f32[4,5,5,2] parameter(0)
      w = f32[3,3,3,2] parameter(1)
      conv = f32[4,3,3,3] convolution(x, w), window={size=3x3},
               dim_labels=b01f_o01i->b01f
      init = f32[] constant(0)
      ROOT r = f32[] reduce(conv, init), dimensions={0,1,2,3}, to_apply=reducer
    })",
                                                     {{"$reducer", reducer}});
    EXPECT_THAT(GetOptimizedHlo(hlo_text), HasSubstr(kCuDnnFusionKind));
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
    DebugOptions debug_opts = module->config().debug_options();
    debug_opts.set_xla_gpu_use_runtime_fusion(true);
    debug_opts.set_xla_gpu_experimental_enable_conv_fusion(true);
    module->mutable_config().set_debug_options(debug_opts);
    EXPECT_TRUE(
        RunAndCompare(std::move(module), {&x, &w}, ErrorSpec{1e-3, 1e-3}));
  };

  run_case("add");
  run_case("maximum");
  run_case("minimum");
}

}  // namespace
}  // namespace gpu
}  // namespace xla
