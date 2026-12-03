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

#include "xla/backends/gpu/hlo/transforms/conv_kind_assignment.h"

#include <optional>
#include <string>

#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/array4d.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/literal_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/pattern_matcher.h"
#include "xla/service/shape_inference.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/window_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

namespace m = ::xla::match;

constexpr se::CudaComputeCapability kDefaultCC =
    se::CudaComputeCapability::Volta();

class ConvKindAssignmentTest : public HloHardwareIndependentTestBase {
 public:
  ConvKindAssignmentTest()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/true,
            /*allow_mixed_precision_in_hlo_verifier=*/false) {
    for (int i = 0; i < 2; ++i) {
      WindowDimension* window_dim = default_conv_window_.add_dimensions();
      window_dim->set_size(1);
      window_dim->set_stride(1);
      window_dim->set_padding_low(0);
      window_dim->set_padding_high(0);
      window_dim->set_window_dilation(1);
      window_dim->set_base_dilation(1);
    }
    // TF data shapes are by default in the NHWC order, and filter shape is by
    // default in HWIO order. For backward filter convolution, we need to swap
    // the batch and feature dimension in the activations, and treat the batch
    // dimension in gradients as the input feature dimension in the filter.
    //
    // TODO(jingyue): Add more tests on NCHW input order, which TF also
    // supports.
    tf_default_dnums_for_backward_filter_.set_input_batch_dimension(3);
    tf_default_dnums_for_backward_filter_.set_input_feature_dimension(0);
    tf_default_dnums_for_backward_filter_.add_input_spatial_dimensions(1);
    tf_default_dnums_for_backward_filter_.add_input_spatial_dimensions(2);
    tf_default_dnums_for_backward_filter_.set_kernel_input_feature_dimension(0);
    tf_default_dnums_for_backward_filter_.set_kernel_output_feature_dimension(
        3);
    tf_default_dnums_for_backward_filter_.add_kernel_spatial_dimensions(1);
    tf_default_dnums_for_backward_filter_.add_kernel_spatial_dimensions(2);
    tf_default_dnums_for_backward_filter_.add_output_spatial_dimensions(0);
    tf_default_dnums_for_backward_filter_.add_output_spatial_dimensions(1);
    tf_default_dnums_for_backward_filter_.set_output_batch_dimension(2);
    tf_default_dnums_for_backward_filter_.set_output_feature_dimension(3);

    tf_default_dnums_for_backward_input_.set_input_batch_dimension(0);
    tf_default_dnums_for_backward_input_.set_output_batch_dimension(0);
    tf_default_dnums_for_backward_input_.set_input_feature_dimension(3);
    tf_default_dnums_for_backward_input_.set_output_feature_dimension(3);
    tf_default_dnums_for_backward_input_.add_input_spatial_dimensions(1);
    tf_default_dnums_for_backward_input_.add_output_spatial_dimensions(1);
    tf_default_dnums_for_backward_input_.add_input_spatial_dimensions(2);
    tf_default_dnums_for_backward_input_.add_output_spatial_dimensions(2);
    tf_default_dnums_for_backward_input_.set_kernel_input_feature_dimension(3);
    tf_default_dnums_for_backward_input_.set_kernel_output_feature_dimension(2);
    tf_default_dnums_for_backward_input_.add_kernel_spatial_dimensions(0);
    tf_default_dnums_for_backward_input_.add_kernel_spatial_dimensions(1);
  }

 protected:
  bool RunPass(HloModule* module) {
    return ConvKindAssignment(kDefaultCC).Run(module).value();
  }

  // A convolution window with stride 1 and zero padding. The size fields are
  // not set.
  Window default_conv_window_;
  ConvolutionDimensionNumbers tf_default_dnums_for_backward_filter_;
  ConvolutionDimensionNumbers tf_default_dnums_for_backward_input_;
};

TEST_F(ConvKindAssignmentTest, BackwardFilterConvolve) {
  HloComputation::Builder builder(TestName());
  HloInstruction* activations =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1, 1, 3, 1}), "activations"));
  HloInstruction* gradients =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {1, 1, 2, 1}), "gradients"));
  Window conv_window = default_conv_window_;
  conv_window.mutable_dimensions(1)->set_size(2);
  conv_window.mutable_dimensions(1)->set_window_dilation(2);
  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeInference::InferConvolveShape(
          activations->shape(), gradients->shape(), /*feature_group_count=*/1,
          /*batch_group_count=*/1, conv_window,
          tf_default_dnums_for_backward_filter_,
          /*sparsity_config=*/{}, /*preferred_element_type=*/std::nullopt)
          .value(),
      {activations, gradients}, /*feature_group_count=*/1,
      /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_filter_, DefaultPrecisionConfig(2)));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_WGRAD);
}

TEST_F(ConvKindAssignmentTest,
       BackwardFilterConvolveEquivalentToForwardConvolution) {
  HloComputation::Builder builder(TestName());
  HloInstruction* activations =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1, 1, 3, 1}), "activations"));
  HloInstruction* gradients =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {1, 1, 3, 1}), "gradients"));
  Window conv_window = default_conv_window_;
  conv_window.mutable_dimensions(1)->set_size(3);
  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeInference::InferConvolveShape(
          activations->shape(), gradients->shape(), /*feature_group_count=*/1,
          /*batch_group_count=*/1, conv_window,
          tf_default_dnums_for_backward_filter_,
          /*sparsity_config=*/{}, /*preferred_element_type=*/std::nullopt)
          .value(),
      {activations, gradients}, /*feature_group_count=*/1,
      /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_filter_, DefaultPrecisionConfig(2)));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_FPROP);
}

// Extracted from block35 training.
TEST_F(ConvKindAssignmentTest, BackwardFilterConvolveWithPaddedActivations) {
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* activations =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {20, 35, 35, 32}), "activations"));
  HloInstruction* gradients =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {20, 35, 35, 32}), "gradients"));

  Window conv_window = default_conv_window_;
  for (int i = 0; i < 2; ++i) {
    conv_window.mutable_dimensions(i)->set_size(35);
    conv_window.mutable_dimensions(i)->set_padding_low(1);
    conv_window.mutable_dimensions(i)->set_padding_high(1);
  }
  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeUtil::MakeShape(F32, {3, 3, 32, 32}), {activations, gradients},
      /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_filter_, DefaultPrecisionConfig(2)));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());

  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_WGRAD);
}

// Extracted from inception v3 training.
TEST_F(ConvKindAssignmentTest, BackwardFilterConvolveWithPaddedGradients) {
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* activations =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {20, 10, 10, 192}), "activations"));
  HloInstruction* gradients =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {20, 4, 4, 320}), "gradients"));

  Window conv_window = default_conv_window_;
  for (int i = 0; i < 2; ++i) {
    conv_window.mutable_dimensions(i)->set_size(4);
    conv_window.mutable_dimensions(i)->set_padding_high(-1);
    conv_window.mutable_dimensions(i)->set_window_dilation(2);
  }
  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeUtil::MakeShape(F32, {3, 3, 192, 320}), {activations, gradients},
      /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_filter_, DefaultPrecisionConfig(2)));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_WGRAD);
}

TEST_F(ConvKindAssignmentTest, BackwardFilterConvolveWithUnevenPadding) {
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* activations =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {20, 35, 35, 32}), "activations"));
  HloInstruction* gradients =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {20, 35, 35, 32}), "gradients"));

  Window conv_window = default_conv_window_;
  for (int i = 0; i < 2; ++i) {
    conv_window.mutable_dimensions(i)->set_size(35);
    // Uneven padding: padding_low=0, padding_high=1
    conv_window.mutable_dimensions(i)->set_padding_high(1);
  }
  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeUtil::MakeShape(F32, {2, 2, 32, 32}), {activations, gradients},
      /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_filter_, DefaultPrecisionConfig(2)));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_WGRAD);
}

TEST_F(ConvKindAssignmentTest, BackwardInputConvolveEvenPadding) {
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* output =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {4, 5, 16, 16}), "output"));
  HloInstruction* kernel =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {5, 3, 7, 7}), "kernel"));
  HloInstruction* reverse_kernel = builder.AddInstruction(
      HloInstruction::CreateReverse(kernel->shape(), kernel, {2, 3}));

  Window conv_window = default_conv_window_;
  for (int i = 0; i < 2; ++i) {
    conv_window.mutable_dimensions(i)->set_size(7);
    conv_window.mutable_dimensions(i)->set_padding_low(3);
    conv_window.mutable_dimensions(i)->set_padding_high(3);
  }
  ConvolutionDimensionNumbers conv_dnums;
  conv_dnums.set_input_batch_dimension(0);
  conv_dnums.set_output_batch_dimension(0);
  conv_dnums.set_input_feature_dimension(1);
  conv_dnums.set_output_feature_dimension(1);
  conv_dnums.add_input_spatial_dimensions(2);
  conv_dnums.add_output_spatial_dimensions(2);
  conv_dnums.add_input_spatial_dimensions(3);
  conv_dnums.add_output_spatial_dimensions(3);
  conv_dnums.set_kernel_input_feature_dimension(0);
  conv_dnums.set_kernel_output_feature_dimension(1);
  conv_dnums.add_kernel_spatial_dimensions(2);
  conv_dnums.add_kernel_spatial_dimensions(3);

  HloInstruction* conv = builder.AddInstruction(
      HloInstruction::CreateConvolve(ShapeUtil::MakeShape(F32, {4, 3, 16, 16}),
                                     {/*lhs=*/output,
                                      /*rhs=*/reverse_kernel},
                                     /*feature_group_count=*/1,
                                     /*batch_group_count=*/1, conv_window,
                                     conv_dnums, DefaultPrecisionConfig(2)));
  // Verify the convolution's shape is consistent with ShapeInference.
  CHECK(ShapeUtil::Compatible(
      conv->shape(), ShapeInference::InferConvolveShape(
                         output->shape(), reverse_kernel->shape(),
                         /*feature_group_count=*/1, /*batch_group_count=*/1,
                         conv_window, conv_dnums, /*sparsity_config=*/{},
                         /*preferred_element_type=*/std::nullopt)
                         .value()));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));

  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_DGRAD);
}

// Convolve([abc], [x], base_dilation=2)
//   = Convolve([abc], Reverse([x]), base_dilation=2)
//   = BackwardInputConvolve([abc], [x], stride=2)
TEST_F(ConvKindAssignmentTest, BackwardInputConvolve1x1Filter) {
  auto builder = HloComputation::Builder(TestName());
  // NHWC dimension order.
  HloInstruction* output =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1, 1, 3, 1}), "output"));
  // HWOI dimension order.
  HloInstruction* kernel =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {1, 1, 1, 1}), "kernel"));

  Window conv_window = default_conv_window_;
  conv_window.mutable_dimensions(1)->set_base_dilation(2);

  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeInference::InferConvolveShape(
          output->shape(), kernel->shape(),
          /*feature_group_count=*/1,
          /*batch_group_count=*/1, conv_window,
          tf_default_dnums_for_backward_input_,
          /*sparsity_config=*/{}, /*preferred_element_type=*/std::nullopt)
          .value(),
      {/*lhs=*/output, /*rhs=*/kernel}, /*feature_group_count=*/1,
      /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_input_, DefaultPrecisionConfig(2)));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_DGRAD);
}

// BackwardInputConvolve([abc], [x], stride=1) is equivalent to
// ForwardConvolve([abc], [x], stride=1). No need to fold it into backward input
// convolution.
TEST_F(ConvKindAssignmentTest,
       BackwardInputConvolve1x1FilterEquivalentToForwardConvolve) {
  auto builder = HloComputation::Builder(TestName());
  // NHWC dimension order.
  HloInstruction* output =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1, 1, 3, 1}), "output"));
  // HWOI dimension order.
  HloInstruction* kernel =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {1, 1, 1, 1}), "kernel"));

  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeInference::InferConvolveShape(
          output->shape(), kernel->shape(), /*feature_group_count=*/1,
          /*batch_group_count=*/1, default_conv_window_,
          tf_default_dnums_for_backward_input_,
          /*sparsity_config=*/{}, /*preferred_element_type=*/std::nullopt)
          .value(),
      {/*lhs=*/output, /*rhs=*/kernel}, /*feature_group_count=*/1,
      /*batch_group_count=*/1, default_conv_window_,
      tf_default_dnums_for_backward_input_, DefaultPrecisionConfig(2)));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_FPROP);
}

// Extracted from Inception V3 training.
//
//                                  filter(HWIO)
//                                  3x3x192x320
//                                      |
//                                      v
//      gradients(NHWC)              reverse
//        20x4x4x320               3x3x192x320
//                    \            /
//                     \          /
//  conv (NHWC) with padding (low=2,high=3,interior=1)
//                     20x10x10x192
//
// Gradients are padded unevenly.
TEST_F(ConvKindAssignmentTest, BackwardInputConvolveUnevenPaddingOnGradients) {
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* output =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {20, 4, 4, 320}), "output"));
  HloInstruction* kernel =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {3, 3, 192, 320}), "kernel"));
  HloInstruction* reverse_kernel = builder.AddInstruction(
      HloInstruction::CreateReverse(kernel->shape(), kernel, {0, 1}));

  Window conv_window = default_conv_window_;
  for (int i = 0; i < 2; ++i) {
    conv_window.mutable_dimensions(i)->set_size(3);
    conv_window.mutable_dimensions(i)->set_padding_low(2);
    conv_window.mutable_dimensions(i)->set_padding_high(3);
    // Interior padding = 1.
    conv_window.mutable_dimensions(i)->set_base_dilation(2);
  }
  HloInstruction* conv = builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeUtil::MakeShape(F32, {20, 10, 10, 192}), {output, reverse_kernel},
      /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_input_, DefaultPrecisionConfig(2)));
  // Verify the convolution's shape is consistent with ShapeInference.
  CHECK(ShapeUtil::Compatible(
      conv->shape(),
      ShapeInference::InferConvolveShape(
          output->shape(), reverse_kernel->shape(),
          /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
          tf_default_dnums_for_backward_input_,
          /*sparsity_config=*/{}, /*preferred_element_type=*/std::nullopt)
          .value()));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_DGRAD);
}

// Similar to BackwardInputConvolveUnevenPadding, but the low padding of the
// gradients exceeds kernel_size - 1. Therefore, this pattern cannot be fused.
TEST_F(ConvKindAssignmentTest, BackwardInputConvolveLowPaddingTooLarge) {
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* output =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {20, 4, 4, 320}), "output"));
  HloInstruction* kernel =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {3, 3, 192, 320}), "kernel"));
  HloInstruction* reverse_kernel = builder.AddInstruction(
      HloInstruction::CreateReverse(kernel->shape(), kernel, {0, 1}));

  Window conv_window = default_conv_window_;
  for (int i = 0; i < 2; ++i) {
    conv_window.mutable_dimensions(i)->set_size(3);
    conv_window.mutable_dimensions(i)->set_padding_low(3);
    conv_window.mutable_dimensions(i)->set_padding_high(2);
    conv_window.mutable_dimensions(i)->set_base_dilation(2);
  }
  HloInstruction* conv = builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeUtil::MakeShape(F32, {20, 10, 10, 192}), {output, reverse_kernel},
      /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_input_, DefaultPrecisionConfig(2)));
  // Verify the convolution's shape is consistent with ShapeInference.
  CHECK(ShapeUtil::Compatible(
      conv->shape(),
      ShapeInference::InferConvolveShape(
          output->shape(), reverse_kernel->shape(),
          /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
          tf_default_dnums_for_backward_input_,
          /*sparsity_config=*/{}, /*preferred_element_type=*/std::nullopt)
          .value()));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_FPROP);
}

// Extracted from Resnet-50.
//
// For simplicity, we focus on the column dimension and ignore other dimensions.
// We use [?] to represent the shape instead of the content.
//
// Suppose operator FC does
//   [4] = conv([14], [3], stride=2, padding_high=1)  // Padding::kSame
//
// BC = BackwardInput(FC) does:
//   [14] = conv([7], reverse([3]),
//               padding_low=2, padding_high=1, base_dilation=2)
//
// We should fuse BC even though padding on activations is uneven, because
// GpuConvPaddingLegalization will canonicalize the fusion HLO.
TEST_F(ConvKindAssignmentTest,
       BackwardInputConvolveUnevenPaddingOnActivations) {
  auto builder = HloComputation::Builder(TestName());
  // The gradients are in NCHW layout.
  HloInstruction* output =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1, 1, 7, 1}), "output"));
  // The kernel is in HWIO layout.
  HloInstruction* kernel =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {1, 3, 1, 1}), "kernel"));
  HloInstruction* reverse_kernel = builder.AddInstruction(
      HloInstruction::CreateReverse(kernel->shape(), kernel, {0, 1}));

  Window conv_window = default_conv_window_;
  WindowDimension* forward_conv_col_dim = conv_window.mutable_dimensions(1);
  forward_conv_col_dim->set_size(3);
  forward_conv_col_dim->set_padding_low(2);
  forward_conv_col_dim->set_padding_high(1);
  forward_conv_col_dim->set_base_dilation(2);
  HloInstruction* conv = builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeUtil::MakeShape(F32, {1, 1, 14, 1}), {output, reverse_kernel},
      /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_input_, DefaultPrecisionConfig(2)));
  // Verify the convolution's shape is consistent with ShapeInference.
  CHECK(ShapeUtil::Compatible(
      conv->shape(),
      ShapeInference::InferConvolveShape(
          output->shape(), reverse_kernel->shape(),
          /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
          tf_default_dnums_for_backward_input_,
          /*sparsity_config=*/{}, /*preferred_element_type=*/std::nullopt)
          .value()));

  auto module = CreateNewVerifiedModule();
  const HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_DGRAD);
}

// For simplicity, we focus on the column dimension and ignore other dimensions.
// We use [?] to represent the shape instead of the content.
//
// Suppose operator FC does
//   [3] = conv([4], [2], padding_low=1, padding_high=-1)
//
// BC = BackwardInput(FC) does:
//   [4] = conv([3], reverse([2]), padding_high=2)
//
// We currently don't fuse BC because GpuConvPaddingLegalization
// doesn't support negative padding on the gradients of backward convolution
// (b/32744257).
TEST_F(ConvKindAssignmentTest,
       BackwardInputConvolveNegativePaddingHighOnActivations) {
  auto builder = HloComputation::Builder(TestName());
  // The gradients are in NCHW layout.
  HloInstruction* output =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1, 1, 3, 1}), "output"));
  // The kernel is in HWIO layout.
  HloInstruction* kernel =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {1, 2, 1, 1}), "kernel"));
  HloInstruction* reverse_kernel = builder.AddInstruction(
      HloInstruction::CreateReverse(kernel->shape(), kernel, {0, 1}));

  Window conv_window = default_conv_window_;
  WindowDimension* forward_conv_col_dim = conv_window.mutable_dimensions(1);
  forward_conv_col_dim->set_size(2);
  forward_conv_col_dim->set_padding_high(2);
  HloInstruction* conv = builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeUtil::MakeShape(F32, {1, 1, 4, 1}), {output, reverse_kernel},
      /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
      tf_default_dnums_for_backward_input_, DefaultPrecisionConfig(2)));
  // Verify the convolution's shape is consistent with ShapeInference.
  CHECK(ShapeUtil::Compatible(
      conv->shape(),
      ShapeInference::InferConvolveShape(
          output->shape(), reverse_kernel->shape(),
          /*feature_group_count=*/1, /*batch_group_count=*/1, conv_window,
          tf_default_dnums_for_backward_input_,
          /*sparsity_config=*/{}, /*preferred_element_type=*/std::nullopt)
          .value()));

  auto module = CreateNewVerifiedModule();
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());
  EXPECT_TRUE(RunPass(module.get()));
  EXPECT_THAT(
      DynCast<HloConvolutionInstruction>(entry_computation->root_instruction())
          ->convolution_kind(),
      CONVOLUTION_KIND_FPROP);
}

// Check that we will materialize a reversed version of a constant in order to
// pattern-match a backwards input convolution.
TEST_F(ConvKindAssignmentTest, BackwardInputConvolveConstantFilter) {
  Array4D<float> constant_arr(4, 4, 2, 2);
  constant_arr.FillIota(0);
  std::string constant_str =
      LiteralUtil::CreateR4FromArray4D(constant_arr).ToStringWithoutShape();

  const std::string module_str = absl::StrFormat(R"(
    HloModule test

    ENTRY entry_computation {
      param0 = f32[128,2,16,16]{3,2,1,0} parameter(0)
      constant = f32[4,4,2,2]{3,2,1,0} constant(%s)
      ROOT convolution = f32[128,2,32,32]{3,2,1,0} convolution(param0, constant),
          window={size=4x4 pad=2_2x2_2 lhs_dilate=2x2},
          dim_labels=bf01_01oi->bf01, feature_group_count=1
    })",
                                                 constant_str);
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Convolution(m::Parameter(), m::Reverse(m::Constant()))));
  EXPECT_THAT(DynCast<HloConvolutionInstruction>(
                  m->entry_computation()->root_instruction())
                  ->convolution_kind(),
              CONVOLUTION_KIND_DGRAD);
}

TEST_F(ConvKindAssignmentTest, TestBackwardFilterPatternMatch) {
  // All filter dimensions are larger than the corresponding output dimensions.
  // This must be a backward filter convolution.
  const std::string module_str = absl::StrFormat(R"(
    HloModule Test

    ENTRY Test {
      input = f32[8,120,256,256] parameter(0)
      filter = f32[8,120,256,256] parameter(1)

      ROOT conv = f32[120,120,3,3] convolution(input, filter), window={size=256x256 pad=1_1x1_1}, dim_labels=fb01_io01->fb01
    })");
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  EXPECT_THAT(DynCast<HloConvolutionInstruction>(
                  m->entry_computation()->root_instruction())
                  ->convolution_kind(),
              CONVOLUTION_KIND_WGRAD);
}

TEST_F(ConvKindAssignmentTest, TestBackwardFilterPatternNoMatch) {
  // At least one filter dimension is smaller than the corresponding output
  // dimension. This must be a forward convolution.
  const std::string module_str = absl::StrFormat(R"(
    HloModule Test

    ENTRY Test {
      input = f32[8,128,2,32] parameter(0)
      filter = f32[3,3,128,128] parameter(1)

      ROOT conv = f32[8,128,2,32] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01
    })");
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  EXPECT_THAT(DynCast<HloConvolutionInstruction>(
                  m->entry_computation()->root_instruction())
                  ->convolution_kind(),
              CONVOLUTION_KIND_FPROP);
}

TEST_F(ConvKindAssignmentTest, TransposedConvBackwardFilter) {
  const std::string module_str = R"(
    HloModule Test

    ENTRY Test {
      x = bf16[1024,12,12,256] parameter(0)
      dy = bf16[1024,24,24,192] parameter(1)
      ROOT conv = bf16[5,5,256,192] convolution(x, dy), window={size=24x24 pad=3_2x3_2 lhs_dilate=2x2}, dim_labels=f01b_i01o->01bf
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  const HloInstruction* conv = nullptr;
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reverse(
                  m::Convolution(&conv, m::Parameter(1), m::Parameter(0)))));
  EXPECT_THAT(m->entry_computation()->root_instruction()->dimensions(),
              ::testing::ElementsAre(0, 1));
  EXPECT_EQ(Cast<HloConvolutionInstruction>(conv)->convolution_kind(),
            CONVOLUTION_KIND_WGRAD);
  EXPECT_EQ(window_util::ToString(conv->window()),
            "size=12x12 pad=1_2x1_2 rhs_dilate=2x2");
  EXPECT_EQ(ConvolutionDimensionNumbersToString(
                conv->convolution_dimension_numbers()),
            "f01b_i01o->01fb");
}

// The forward pass of a transposed convolution is not a backward filter
// convolution and must remain a forward convolution.
TEST_F(ConvKindAssignmentTest, TransposedConvForwardIsNotBackwardFilter) {
  const std::string module_str = R"(
    HloModule Test

    ENTRY Test {
      x = bf16[1024,12,12,256] parameter(0)
      w = bf16[5,5,256,192] parameter(1)
      ROOT conv = bf16[1024,24,24,192] convolution(x, w), window={size=5x5 pad=3_2x3_2 lhs_dilate=2x2}, dim_labels=b01f_01io->b01f
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  EXPECT_THAT(DynCast<HloConvolutionInstruction>(
                  m->entry_computation()->root_instruction())
                  ->convolution_kind(),
              CONVOLUTION_KIND_FPROP);
}

// If swapping the operands would result in negative padding (padding larger
// than the filter size), fall back to a forward convolution.
TEST_F(ConvKindAssignmentTest,
       TransposedConvBackwardFilterWithNegativePaddingNoMatch) {
  const std::string module_str = R"(
    HloModule Test

    ENTRY Test {
      x = bf16[1024,12,12,256] parameter(0)
      dy = bf16[1024,26,26,192] parameter(1)
      ROOT conv = bf16[5,5,256,192] convolution(x, dy), window={size=26x26 pad=5_2x5_2 lhs_dilate=2x2}, dim_labels=f01b_i01o->01bf
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  EXPECT_THAT(DynCast<HloConvolutionInstruction>(
                  m->entry_computation()->root_instruction())
                  ->convolution_kind(),
              CONVOLUTION_KIND_FPROP);
}

TEST_F(ConvKindAssignmentTest, TestConv1dBackwardFilterPatternMatch) {
  // There exist one kernel dimension equal to output dimension, regard
  // it as backward filter if conv is 1d.
  const std::string module_str = absl::StrFormat(R"(
    HloModule Test

    ENTRY Test {
      input = f32[8,256,128] parameter(0)
      filter = f32[8,254,128] parameter(1)
      reshape.1 = f32[8,1,256,128] reshape(input)
      reshape.2 = f32[8,1,254,128] reshape(filter)
      ROOT conv = f32[1,3,128,128] convolution(reshape.1, reshape.2), window={size=1x254}, dim_labels=f01b_i01o->01bf
    })");
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  EXPECT_THAT(DynCast<HloConvolutionInstruction>(
                  m->entry_computation()->root_instruction())
                  ->convolution_kind(),
              CONVOLUTION_KIND_WGRAD);
}

TEST_F(ConvKindAssignmentTest, TestConv1dBackwardInputPatternMatch) {
  // For conv1d backward input, filter may reverse first and then reshape.
  const std::string module_str = absl::StrFormat(R"(
    HloModule Test

    ENTRY Test {
      input = f32[8,254,128] parameter(0)
      filter = f32[3,128,128] parameter(1)
      reverse = f32[3,128,128] reverse(filter), dimensions={0}
      reshape.1 = f32[8,1,254,128] reshape(input)
      reshape.2 = f32[1,3,128,128] reshape(reverse)
      ROOT conv = f32[8,1,256,128] convolution(reshape.1, reshape.2), window={size=1x3 pad=0_0x2_2}, dim_labels=b01f_01oi->b01f
    })");
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  EXPECT_THAT(DynCast<HloConvolutionInstruction>(
                  m->entry_computation()->root_instruction())
                  ->convolution_kind(),
              CONVOLUTION_KIND_DGRAD);
}

TEST_F(ConvKindAssignmentTest, ForwardConvolutionWithWindowDilation) {
  // Forward convolution with window dilation should be preserved and not
  // misclassified as backward filter convolution.
  const std::string module_str = absl::StrFormat(R"(
    HloModule Test

    ENTRY Test {
      input = f32[8,128,32,32] parameter(0)
      filter = f32[3,3,128,128] parameter(1)
      ROOT conv = f32[8,128,32,32] convolution(input, filter), window={size=3x3 pad=2_2x2_2 rhs_dilate=2x2}, dim_labels=bf01_01io->bf01
    })");
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  EXPECT_THAT(DynCast<HloConvolutionInstruction>(
                  m->entry_computation()->root_instruction())
                  ->convolution_kind(),
              CONVOLUTION_KIND_FPROP);
}

TEST_F(ConvKindAssignmentTest, BatchGroupedConvolution) {
  const std::string module_str = R"(
    HloModule Test

    ENTRY Test {
      input = bf16[4,4,4,1] parameter(0)
      filter = bf16[2,2,1,2] parameter(1)
      ROOT conv = bf16[2,2,2,2] convolution(input, filter), window={size=2x2 stride=2x2}, dim_labels=b01f_01io->b01f, batch_group_count=2
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  EXPECT_TRUE(RunPass(m.get()));
  for (const HloComputation* comp : m->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      if (inst->opcode() == HloOpcode::kConvolution) {
        EXPECT_NE(DynCast<HloConvolutionInstruction>(inst)->convolution_kind(),
                  CONVOLUTION_KIND_UNSET);
      }
    }
  }
}

TEST_F(ConvKindAssignmentTest, TestInvalidTypes) {
  const std::string module_str = absl::StrFormat(R"(
    HloModule Test

    ENTRY Test {
      input = TYPE[1,17,9,9] parameter(0)
      filter = TYPE[3,3,17,32] parameter(1)
      ROOT conv = TYPE[1,32,9,9] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
    })");

  // Test complex types
  for (absl::string_view type : {"c64", "c128"}) {
    const std::string module_with_type =
        absl::StrReplaceAll(module_str, {{"TYPE", type}});
    ASSERT_OK_AND_ASSIGN(auto m,
                         ParseAndReturnVerifiedModule(module_with_type));

    absl::Status s = ConvKindAssignment(kDefaultCC).Run(m.get()).status();
    EXPECT_THAT(
        s, absl_testing::StatusIs(
               absl::StatusCode::kUnimplemented,
               ::testing::HasSubstr("Convolutions must have floating-point or "
                                    "integral operands/outputs")));
  }

  // Test FP8 type on unsupported GPUs
  std::string module_with_type =
      absl::StrReplaceAll(module_str, {{"TYPE", "f8e4m3fn"}});
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_with_type));
  absl::Status s = ConvKindAssignment(se::CudaComputeCapability::Ampere())
                       .Run(m.get())
                       .status();
  EXPECT_THAT(s, absl_testing::StatusIs(
                     absl::StatusCode::kUnimplemented,
                     ::testing::HasSubstr(
                         "FP8 convolutions are only supported on CUDA "
                         "GPUs with compute capability at least 9.0")));
  s = ConvKindAssignment(
          se::GpuComputeCapability{se::RocmComputeCapability{"gfx942"}})
          .Run(m.get())
          .status();
  EXPECT_THAT(s, absl_testing::StatusIs(
                     absl::StatusCode::kUnimplemented,
                     ::testing::HasSubstr(
                         "FP8 convolutions are only supported on CUDA GPUs")));

  // Test unsupported FP8 type
  module_with_type = absl::StrReplaceAll(module_str, {{"TYPE", "f8e4m3fnuz"}});
  ASSERT_OK_AND_ASSIGN(m, ParseAndReturnVerifiedModule(module_with_type));
  s = ConvKindAssignment(kDefaultCC).Run(m.get()).status();
  EXPECT_THAT(s,
              absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  ::testing::HasSubstr("The only FP8 types supported in "
                                       "convolutions are f8e5m2 and f8e4m3")));
}

TEST_F(ConvKindAssignmentTest, Int8ConvolutionPreAmpere) {
  // cuDNN graph API does not have engine execution plans for INT8 convolutions
  // on pre-Ampere GPUs. Verify that ConvKindAssignment does not assign a conv
  // kind on pre-Ampere GPUs (e.g. Volta), but succeeds on Ampere.
  const std::string kInt8ToInt8Module = R"(
    HloModule Test

    ENTRY Test {
      input = s8[1,17,9,9] parameter(0)
      filter = s8[3,3,17,32] parameter(1)
      ROOT conv = s8[1,32,9,9] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
    })";

  const std::string kInt8ToInt32Module = R"(
    HloModule Test

    ENTRY Test {
      input = s8[1,17,9,9] parameter(0)
      filter = s8[3,3,17,32] parameter(1)
      ROOT conv = s32[1,32,9,9] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
    })";

  const std::string kUInt8ToUInt8Module = R"(
    HloModule Test

    ENTRY Test {
      input = u8[1,17,9,9] parameter(0)
      filter = u8[3,3,17,32] parameter(1)
      ROOT conv = u8[1,32,9,9] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->bf01, feature_group_count=1
    })";

  for (const std::string& module_str :
       {kInt8ToInt8Module, kInt8ToInt32Module, kUInt8ToUInt8Module}) {
    // Pre-Ampere GPU (e.g. Volta) -> conv kind should not be assigned.
    {
      ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));
      ASSERT_OK_AND_ASSIGN(
          bool changed,
          ConvKindAssignment(se::CudaComputeCapability::Volta()).Run(m.get()));
      EXPECT_FALSE(changed);
      EXPECT_EQ(DynCast<HloConvolutionInstruction>(
                    m->entry_computation()->root_instruction())
                    ->convolution_kind(),
                CONVOLUTION_KIND_UNSET);
    }

    // Ampere GPU -> conv kind should be assigned.
    {
      ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));
      ASSERT_OK_AND_ASSIGN(
          bool changed,
          ConvKindAssignment(se::CudaComputeCapability::Ampere()).Run(m.get()));
      EXPECT_TRUE(changed);
      EXPECT_EQ(DynCast<HloConvolutionInstruction>(
                    m->entry_computation()->root_instruction())
                    ->convolution_kind(),
                CONVOLUTION_KIND_FPROP);
    }
  }
}

TEST_F(ConvKindAssignmentTest, FoldsInt8ConvertsIntoInt32Convolution) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    HloModule Test

    ENTRY Test {
      input = s8[1,9,9,16] parameter(0)
      filter = s8[3,3,16,32] parameter(1)
      input_s32 = s32[1,9,9,16] convert(input)
      filter_s32 = s32[3,3,16,32] convert(filter)
      ROOT conv = s32[1,9,9,32] convolution(input_s32, filter_s32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    })"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      ConvKindAssignment(se::CudaComputeCapability::Ampere()).Run(m.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* conv;
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Convolution(&conv, m::Parameter(0), m::Parameter(1))
                             .WithShape(S32, {1, 9, 9, 32})));
  EXPECT_EQ(DynCast<HloConvolutionInstruction>(conv)->convolution_kind(),
            CONVOLUTION_KIND_FPROP);
}

TEST_F(ConvKindAssignmentTest, FoldsSharedInt8Converts) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    HloModule Test

    ENTRY Test {
      input = s8[1,9,9,16] parameter(0)
      filter0 = s8[3,3,16,32] parameter(1)
      filter1 = s8[1,1,16,32] parameter(2)
      input_s32 = s32[1,9,9,16] convert(input)
      filter0_s32 = s32[3,3,16,32] convert(filter0)
      filter1_s32 = s32[1,1,16,32] convert(filter1)
      conv0 = s32[1,9,9,32] convolution(input_s32, filter0_s32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
      conv1 = s32[1,9,9,32] convolution(input_s32, filter1_s32), window={size=1x1}, dim_labels=b01f_01io->b01f
      ROOT tuple = (s32[1,9,9,32], s32[1,9,9,32]) tuple(conv0, conv1)
    })"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      ConvKindAssignment(se::CudaComputeCapability::Ampere()).Run(m.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(
          m::Convolution(m::Parameter(0), m::Parameter(1)).WithElementType(S32),
          m::Convolution(m::Parameter(0), m::Parameter(2))
              .WithElementType(S32))));
}

TEST_F(ConvKindAssignmentTest,
       DoesNotAssignKindToIntegerConvWithoutInt8Source) {
  for (absl::string_view module_str : {
           // The input is not an 8-bit integer.
           R"(
    HloModule Test

    ENTRY Test {
      input = s32[1,9,9,16] parameter(0)
      filter = s8[3,3,16,32] parameter(1)
      filter_s32 = s32[3,3,16,32] convert(filter)
      ROOT conv = s32[1,9,9,32] convolution(input, filter_s32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    })",
           // Mixed s8 and u8 inputs.
           R"(
    HloModule Test

    ENTRY Test {
      input = s8[1,9,9,16] parameter(0)
      filter = u8[3,3,16,32] parameter(1)
      input_s32 = s32[1,9,9,16] convert(input)
      filter_s32 = s32[3,3,16,32] convert(filter)
      ROOT conv = s32[1,9,9,32] convolution(input_s32, filter_s32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    })",
           // Signed-to-unsigned converts don't preserve values.
           R"(
    HloModule Test

    ENTRY Test {
      input = s8[1,9,9,16] parameter(0)
      filter = s8[3,3,16,32] parameter(1)
      input_u32 = u32[1,9,9,16] convert(input)
      filter_u32 = u32[3,3,16,32] convert(filter)
      ROOT conv = u32[1,9,9,32] convolution(input_u32, filter_u32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    })",
       }) {
    ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));
    ASSERT_OK_AND_ASSIGN(
        bool changed,
        ConvKindAssignment(se::CudaComputeCapability::Ampere()).Run(m.get()));
    EXPECT_FALSE(changed);
    EXPECT_EQ(DynCast<HloConvolutionInstruction>(
                  m->entry_computation()->root_instruction())
                  ->convolution_kind(),
              CONVOLUTION_KIND_UNSET);
  }
}

TEST_F(ConvKindAssignmentTest, DoesNotFoldInt8ConvertsPreAmpere) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    HloModule Test

    ENTRY Test {
      input = s8[1,9,9,16] parameter(0)
      filter = s8[3,3,16,32] parameter(1)
      input_s32 = s32[1,9,9,16] convert(input)
      filter_s32 = s32[3,3,16,32] convert(filter)
      ROOT conv = s32[1,9,9,32] convolution(input_s32, filter_s32), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
    })"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      ConvKindAssignment(se::CudaComputeCapability::Volta()).Run(m.get()));
  EXPECT_FALSE(changed);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Convolution(m::Convert(m::Parameter(0)),
                                        m::Convert(m::Parameter(1)))));
}

}  // anonymous namespace
}  // namespace gpu
}  // namespace xla
