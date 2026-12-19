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

#include "xla/hlo/ir/hlo_instruction.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/hash/hash.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/comparison_util.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/stack_frames.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/literal_util.h"
#include "xla/printer.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Property;
using ::testing::UnorderedElementsAre;

using HloInstructionTest = HloHardwareIndependentTestBase;

TEST_F(HloInstructionTest, SparsityConfigToString_RHSOnly) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder("main");
  // Add a dummy convolution to test sparsity config.
  // convolution(256x256, 256x256), dim_labels=bf_io->bf
  HloInstruction* lhs = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(BF16, {256, 256}), "lhs"));
  HloInstruction* rhs = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(BF16, {64, 256}), "rhs"));
  HloInstruction* rhs_indices =
      builder.AddInstruction(HloInstruction::CreateParameter(
          2, ShapeUtil::MakeShape(S32, {64, 256}), "rhs_indices"));
  SparsityConfig sparsity_config;
  sparsity_config.mutable_rhs()->set_block_size(4);
  sparsity_config.mutable_rhs()->set_num_non_zero(1);
  sparsity_config.mutable_rhs()->set_dimension(0);
  sparsity_config.mutable_rhs()->set_stride(1);
  sparsity_config.mutable_rhs()->set_idx(2);
  ConvolutionDimensionNumbers dnums;
  dnums.set_input_batch_dimension(0);
  dnums.set_input_feature_dimension(1);
  dnums.set_kernel_input_feature_dimension(0);
  dnums.set_kernel_output_feature_dimension(1);
  dnums.set_output_batch_dimension(0);
  dnums.set_output_feature_dimension(1);
  HloInstruction* conv = builder.AddInstruction(HloInstruction::CreateConvolve(
      /*shape=*/ShapeUtil::MakeShape(BF16, {256, 256}),
      {/*lhs=*/lhs,
       /*rhs=*/rhs,
       /*rhs_indices=*/rhs_indices},
      /*feature_group_count=*/1,
      /*batch_group_count=*/1,
      /*window=*/Window(),
      /*dimension_numbers=*/dnums,
      /*precision_config=*/PrecisionConfig(),
      /*sparsity_config=*/sparsity_config));
  module->AddEntryComputation(builder.Build());

  EXPECT_EQ(
      conv->ToString(),
      R"(%convolution = bf16[256,256]{1,0} convolution(%lhs, %rhs, %rhs_indices), dim_labels=bf_io->bf, sparsity_config={rhs={sparsity=1x4 dimension=0 stride=1 idx=2}})");
}

TEST_F(HloInstructionTest, SparsityConfigToString_LHSAndRHS) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder("main");
  // Add a dummy convolution to test sparsity config.
  // convolution(256x256, 256x256), dim_labels=bf_io->bf
  HloInstruction* lhs = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(BF16, {256, 256}), "lhs"));
  HloInstruction* rhs = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(BF16, {64, 256}), "rhs"));
  HloInstruction* lhs_indices =
      builder.AddInstruction(HloInstruction::CreateParameter(
          2, ShapeUtil::MakeShape(S32, {256, 256}), "lhs_indices"));
  HloInstruction* rhs_indices =
      builder.AddInstruction(HloInstruction::CreateParameter(
          3, ShapeUtil::MakeShape(S32, {64, 256}), "rhs_indices"));
  SparsityConfig sparsity_config;
  sparsity_config.mutable_rhs()->set_block_size(4);
  sparsity_config.mutable_rhs()->set_num_non_zero(1);
  sparsity_config.mutable_rhs()->set_dimension(0);
  sparsity_config.mutable_rhs()->set_stride(1);
  sparsity_config.mutable_rhs()->set_idx(3);
  sparsity_config.mutable_lhs()->set_block_size(4);
  sparsity_config.mutable_lhs()->set_num_non_zero(1);
  sparsity_config.mutable_lhs()->set_dimension(0);
  sparsity_config.mutable_lhs()->set_stride(1);
  sparsity_config.mutable_lhs()->set_idx(2);
  ConvolutionDimensionNumbers dnums;
  dnums.set_input_batch_dimension(0);
  dnums.set_input_feature_dimension(1);
  dnums.set_kernel_input_feature_dimension(0);
  dnums.set_kernel_output_feature_dimension(1);
  dnums.set_output_batch_dimension(0);
  dnums.set_output_feature_dimension(1);
  HloInstruction* conv = builder.AddInstruction(HloInstruction::CreateConvolve(
      /*shape=*/ShapeUtil::MakeShape(BF16, {256, 256}),
      {/*lhs=*/lhs,
       /*rhs=*/rhs,
       /*lhs_indices=*/lhs_indices,
       /*rhs_indices=*/rhs_indices},
      /*feature_group_count=*/1,
      /*batch_group_count=*/1,
      /*window=*/Window(),
      /*dimension_numbers=*/dnums,
      /*precision_config=*/PrecisionConfig(),
      /*sparsity_config=*/sparsity_config));
  module->AddEntryComputation(builder.Build());

  EXPECT_EQ(
      conv->ToString(),
      R"(%convolution = bf16[256,256]{1,0} convolution(%lhs, %rhs, %lhs_indices, %rhs_indices), dim_labels=bf_io->bf, sparsity_config={lhs={sparsity=1x4 dimension=0 stride=1 idx=2} rhs={sparsity=1x4 dimension=0 stride=1 idx=3}})");
}

TEST_F(HloInstructionTest, BlockScalingConfigToString) {
  {
    BlockScalingConfig config;
    EXPECT_EQ(BlockScalingConfigToString(config), "");
  }
  {
    BlockScalingConfig config;
    config.mutable_lhs()->set_scale_idx(2);
    // Unpopulated zero_idx, strides, steps
    EXPECT_EQ(BlockScalingConfigToString(config), "lhs={scale_idx=2}");
  }
  {
    BlockScalingConfig config;
    config.mutable_lhs()->set_scale_idx(2);
    config.mutable_lhs()->set_zero_idx(0);
    // zero_idx set to 0 should be printed when has_zero_idx() is true.
    EXPECT_EQ(BlockScalingConfigToString(config),
              "lhs={scale_idx=2 zero_idx=0}");
  }
  {
    BlockScalingConfig config;
    config.mutable_lhs()->set_scale_idx(2);
    config.mutable_lhs()->set_zero_idx(3);
    config.mutable_lhs()->add_strides(1);
    config.mutable_lhs()->add_strides(4);
    config.mutable_lhs()->add_steps(1);
    config.mutable_lhs()->add_steps(2);
    EXPECT_EQ(BlockScalingConfigToString(config),
              "lhs={scale_idx=2 zero_idx=3 strides=1x4 steps=1x2}");
  }
  {
    BlockScalingConfig config;
    config.mutable_rhs()->set_scale_idx(3);
    config.mutable_rhs()->add_strides(2);
    config.mutable_rhs()->add_strides(4);
    EXPECT_EQ(BlockScalingConfigToString(config),
              "rhs={scale_idx=3 strides=2x4}");
  }
  {
    BlockScalingConfig config;
    config.mutable_lhs()->set_scale_idx(2);
    config.mutable_lhs()->set_zero_idx(0);
    config.mutable_lhs()->add_strides(1);
    config.mutable_rhs()->set_scale_idx(3);
    config.mutable_rhs()->set_zero_idx(1);
    config.mutable_rhs()->add_strides(2);
    config.mutable_rhs()->add_steps(4);
    EXPECT_EQ(
        BlockScalingConfigToString(config),
        "lhs={scale_idx=2 zero_idx=0 strides=1} rhs={scale_idx=3 zero_idx=1 "
        "strides=2 steps=4}");
  }
}

TEST_F(HloInstructionTest, DotBlockScalingAndSparsityToString) {
  HloComputation::Builder builder("main");
  auto lhs = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(BF16, {64, 64}), "lhs"));
  auto rhs = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(BF16, {128, 64}), "rhs"));
  auto lhs_scale = builder.AddInstruction(HloInstruction::CreateParameter(
      2, ShapeUtil::MakeShape(F8E8M0FNU, {64, 2}), "lhs_scale"));
  auto lhs_indices = builder.AddInstruction(HloInstruction::CreateParameter(
      3, ShapeUtil::MakeShape(S8, {64, 16}), "lhs_indices"));

  DotDimensionNumbers dnums;
  dnums.add_lhs_contracting_dimensions(1);
  dnums.add_rhs_contracting_dimensions(0);
  PrecisionConfig precision_config;

  SparsityConfig sp;
  sp.mutable_lhs()->set_idx(3);
  sp.mutable_lhs()->set_num_non_zero(2);
  sp.mutable_lhs()->set_block_size(4);
  sp.mutable_lhs()->set_dimension(1);
  sp.mutable_lhs()->set_stride(1);

  BlockScalingConfig bs;
  bs.mutable_lhs()->set_scale_idx(2);
  bs.mutable_lhs()->add_strides(1);
  bs.mutable_lhs()->add_strides(32);
  bs.mutable_lhs()->add_steps(1);
  bs.mutable_lhs()->add_steps(1);

  auto dot = builder.AddInstruction(HloInstruction::CreateDot(
      ShapeUtil::MakeShape(BF16, {64, 64}), {lhs, rhs, lhs_scale, lhs_indices},
      dnums, precision_config, sp, bs));

  EXPECT_EQ(
      dot->ToString(),
      R"(%dot = bf16[64,64]{1,0} dot(%lhs, %rhs, %lhs_scale, %lhs_indices), lhs_contracting_dims={1}, rhs_contracting_dims={0}, sparsity_config={lhs={sparsity=2x4 dimension=1 stride=1 idx=3}}, block_scaling_config={lhs={scale_idx=2 strides=1x32 steps=1x1}})");
}

TEST_F(HloInstructionTest, BlockScalingConfigToStringWithQuantizationConfig) {
  BlockScalingConfig config;
  config.mutable_lhs()->add_strides(0);
  config.mutable_lhs()->add_strides(128);
  config.mutable_lhs()->add_steps(0);
  config.mutable_lhs()->add_steps(8);
  config.mutable_lhs()->add_block_sizes(1);
  config.mutable_lhs()->add_block_sizes(16);
  config.mutable_lhs()->mutable_quantization_config()->set_scales_type(
      F8E8M0FNU);
  config.mutable_lhs()->mutable_quantization_config()->set_values_type(
      F8E4M3FN);
  config.mutable_lhs()->mutable_quantization_config()->set_computation_idx(0);
  EXPECT_EQ(BlockScalingConfigToString(config),
            "lhs={strides=0x128 steps=0x8 block_sizes=1x16 "
            "quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn "
            "computation_idx=0}}");
}

TEST_F(HloInstructionTest,
       BlockQuantizedConvolutionCanonicalFingerprintCloneAndIdentical) {
  constexpr absl::string_view kHloA = R"(
HloModule m_a
%scale_alpha (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY %main {
  %input = bf16[16,256] parameter(0)
  %filter = f8e4m3fn[256,16] parameter(1)
  ROOT %conv = f32[16,16] convolution(%input, %filter),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_alpha}}}
})";
  constexpr absl::string_view kHloB = R"(
HloModule m_b
%scale_beta (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY %main {
  %input = bf16[16,256] parameter(0)
  %filter = f8e4m3fn[256,16] parameter(1)
  ROOT %conv = f32[16,16] convolution(%input, %filter),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_beta}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_a,
                       ParseAndReturnVerifiedModule(kHloA));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_b,
                       ParseAndReturnVerifiedModule(kHloB));

  // Canonical() on the entry computation / convolution and module Fingerprint()
  // must ignore scale_fn computation names.
  EXPECT_EQ(
      module_a->entry_computation()->ToString(HloPrintOptions::Canonical()),
      module_b->entry_computation()->ToString(HloPrintOptions::Canonical()));
  EXPECT_EQ(module_a->ToString(HloPrintOptions::Fingerprint()),
            module_b->ToString(HloPrintOptions::Fingerprint()));

  const HloInstruction* conv_a =
      module_a->entry_computation()->root_instruction();
  const HloInstruction* conv_b =
      module_b->entry_computation()->root_instruction();
  EXPECT_TRUE(conv_a->Identical(
      *conv_b,
      [](const HloInstruction* a, const HloInstruction* b) {
        return ShapeUtil::Equal(a->shape(), b->shape());
      },
      [](const HloComputation* a, const HloComputation* b) {
        return a->Equal(*b, /*is_layout_sensitive=*/true);
      }));

  // Different scale_fn bodies make Identical() return false.
  constexpr absl::string_view kHloC = R"(
HloModule m_c
%scale_gamma (amax: bf16[]) -> bf16[] {
  %amax = bf16[] parameter(0)
  %two = bf16[] constant(2.0)
  ROOT %out = bf16[] multiply(%amax, %two)
}
ENTRY %main {
  %input = bf16[16,256] parameter(0)
  %filter = f8e4m3fn[256,16] parameter(1)
  ROOT %conv = f32[16,16] convolution(%input, %filter),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_gamma}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_c,
                       ParseAndReturnVerifiedModule(kHloC));
  const HloInstruction* conv_c =
      module_c->entry_computation()->root_instruction();
  EXPECT_FALSE(conv_a->Identical(
      *conv_c,
      [](const HloInstruction* a, const HloInstruction* b) {
        return ShapeUtil::Equal(a->shape(), b->shape());
      },
      [](const HloComputation* a, const HloComputation* b) {
        return a->Equal(*b, /*is_layout_sensitive=*/true);
      }));

  // Cloning preserves and remaps called_computations into the cloned module.
  std::unique_ptr<HloModule> cloned = module_a->Clone();
  const HloInstruction* cloned_conv =
      cloned->entry_computation()->root_instruction();
  ASSERT_EQ(cloned_conv->called_computations().size(), 1);
  EXPECT_EQ(cloned_conv->called_computations()[0]->parent(), cloned.get());
  EXPECT_NE(cloned_conv->called_computations()[0],
            conv_a->called_computations()[0]);

  // RemoveUnusedComputations retains the convolution's scale_fn.
  ASSERT_OK(cloned->RemoveUnusedComputations());
  EXPECT_EQ(cloned->computation_count(), 2);
}

TEST_F(HloInstructionTest, GetStackTraceStringFromStackFrameId) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder("main");
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {1}), "p"));
  auto sqrt = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {1}), HloOpcode::kSqrt, param));
  module->AddEntryComputation(builder.Build());

  // Add stack frames to the module
  StackFrameIndexProto index;
  index.add_file_names("file1.py");
  index.add_file_names("file2.py");
  index.add_function_names("func1");
  index.add_function_names("func2");

  auto loc1 = index.add_file_locations();
  loc1->set_file_name_id(1);
  loc1->set_function_name_id(1);
  loc1->set_line(10);
  loc1->set_column(5);

  auto loc2 = index.add_file_locations();
  loc2->set_file_name_id(2);
  loc2->set_function_name_id(2);
  loc2->set_line(20);
  loc2->set_column(1);

  auto frame1 = index.add_stack_frames();
  frame1->set_file_location_id(1);
  frame1->set_parent_frame_id(0);

  auto frame2 = index.add_stack_frames();
  frame2->set_file_location_id(2);
  frame2->set_parent_frame_id(1);

  module->set_stack_frames(StackFrames::FromProto(index).value());

  // Set metadata on the instruction
  OpMetadata metadata;
  metadata.set_stack_frame_id(2);
  sqrt->set_metadata(metadata);

  std::string stack_trace = sqrt->GetStackTraceStringFromMetadata(4);

  EXPECT_THAT(stack_trace, HasSubstr("    file1.py:10:5 [func1]"));
  EXPECT_THAT(stack_trace, HasSubstr("    file2.py:20:1 [func2]"));
}

TEST_F(HloInstructionTest, GetStackTraceString1BasedIndexing) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder("main");
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {1}), "p"));
  auto sqrt = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {1}), HloOpcode::kSqrt, param));
  module->AddEntryComputation(builder.Build());

  // Add stack frames to the module using 1-based indexing
  StackFrameIndexProto index;
  index.add_file_names("file.py");
  index.add_function_names("func");

  auto loc = index.add_file_locations();
  loc->set_file_name_id(1);      // 1-based
  loc->set_function_name_id(1);  // 1-based
  loc->set_line(100);

  auto frame = index.add_stack_frames();
  frame->set_file_location_id(1);  // 1-based
  frame->set_parent_frame_id(0);   // 0 means no parent

  module->set_stack_frames(StackFrames::FromProto(index).value());

  // Set metadata on the instruction
  OpMetadata metadata;
  metadata.set_stack_frame_id(1);  // Points to frame 1
  sqrt->set_metadata(metadata);

  std::string stack_trace = sqrt->GetStackTraceStringFromMetadata(4);
  EXPECT_THAT(stack_trace, HasSubstr("    file.py:100 [func]"));

  // Test invalid frame ID (0)
  metadata.set_stack_frame_id(0);
  sqrt->set_metadata(metadata);
  EXPECT_THAT(sqrt->GetStackTraceStringFromMetadata(4),
              HasSubstr("<no source information>"));

  // Test out-of-bounds frame ID
  metadata.set_stack_frame_id(42);
  sqrt->set_metadata(metadata);
  EXPECT_THAT(sqrt->GetStackTraceStringFromMetadata(4),
              HasSubstr("<no source information>"));
}

TEST_F(HloInstructionTest, GetStackTraceStringFromSourceInfo) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder("main");
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {1}), "p"));
  auto sqrt = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {1}), HloOpcode::kSqrt, param));
  module->AddEntryComputation(builder.Build());

  // Set metadata with direct source info (no stack frames)
  OpMetadata metadata;
  metadata.set_source_file("direct_file.py");
  metadata.set_source_line(42);
  sqrt->set_metadata(metadata);

  std::string stack_trace = sqrt->GetStackTraceStringFromMetadata(4);

  EXPECT_THAT(stack_trace, HasSubstr("    direct_file.py:42"));
}

TEST_F(HloInstructionTest, GetStackTraceStringCombined) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder("main");
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {1}), "p"));
  auto sqrt = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {1}), HloOpcode::kSqrt, param));
  module->AddEntryComputation(builder.Build());

  // Add stack frames
  StackFrameIndexProto index;
  index.add_file_names("frame_file.py");
  index.add_function_names("frame_func");
  auto loc = index.add_file_locations();
  loc->set_file_name_id(1);
  loc->set_function_name_id(1);
  loc->set_line(10);
  auto frame = index.add_stack_frames();
  frame->set_file_location_id(1);
  frame->set_parent_frame_id(0);
  module->set_stack_frames(StackFrames::FromProto(index).value());

  // Set both stack_frame_id and source_info
  OpMetadata metadata;
  metadata.set_stack_frame_id(1);
  metadata.set_source_file("source_file.py");
  metadata.set_source_line(20);
  sqrt->set_metadata(metadata);

  std::string stack_trace = sqrt->GetStackTraceStringFromMetadata(4);

  EXPECT_THAT(stack_trace, HasSubstr("    frame_file.py:10 [frame_func]"));
  EXPECT_THAT(stack_trace, Not(HasSubstr("source_file.py:20")));
}

TEST_F(HloInstructionTest, GetStackTraceStringNoSourceInfo) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder("main");
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {1}), "p"));
  auto sqrt = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {1}), HloOpcode::kSqrt, param));
  module->AddEntryComputation(builder.Build());

  // Set no metadata on the instruction
  std::string stack_trace = sqrt->GetStackTraceStringFromMetadata(4);

  EXPECT_THAT(stack_trace, HasSubstr("    <no source information>"));
}

TEST_F(HloInstructionTest, PostOrderDFSDataflowErrorLocation) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder("main");
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {1}), "p"));
  auto sqrt = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {1}), HloOpcode::kSqrt, param));
  module->AddEntryComputation(builder.Build());

  // Add stack frames to the module
  StackFrameIndexProto index;
  index.add_file_names("file.py");
  index.add_function_names("func");
  auto loc = index.add_file_locations();
  loc->set_file_name_id(1);
  loc->set_function_name_id(1);
  loc->set_line(100);
  auto frame = index.add_stack_frames();
  frame->set_file_location_id(1);
  frame->set_parent_frame_id(0);
  ASSERT_OK_AND_ASSIGN(auto stack_frames, StackFrames::FromProto(index));
  module->set_stack_frames(std::move(stack_frames));

  // Set metadata on the instruction
  OpMetadata metadata;
  metadata.set_stack_frame_id(1);
  sqrt->set_metadata(metadata);

  class FailingVisitor : public DfsHloVisitorWithDefault {
   public:
    absl::Status DefaultAction(HloInstruction* hlo) override {
      if (hlo->opcode() == HloOpcode::kSqrt) {
        return absl::Status(absl::StatusCode::kInvalidArgument,
                            "Injected error");
      }
      return absl::OkStatus();
    }
  };

  FailingVisitor visitor;
  absl::Status status = sqrt->Accept(&visitor);

  EXPECT_THAT(status.message(), HasSubstr("Injected error"));
  EXPECT_THAT(status.message(), HasSubstr("Python Code Location:"));
  EXPECT_THAT(status.message(), HasSubstr("file.py:100 [func]"));
}

TEST_F(HloInstructionTest, SetFrontendAttribute) {
  HloConstantInstruction instr(ShapeUtil::MakeShape(U32, {3, 2}));
  instr.set_frontend_attribute("key1", "value1");
  EXPECT_EQ(instr.get_frontend_attribute("key1").value(), "value1");
  instr.set_frontend_attribute("key1", "value2");
  EXPECT_EQ(instr.get_frontend_attribute("key1").value(), "value2");
}

TEST_F(HloInstructionTest, AddFrontendAttribute) {
  HloConstantInstruction instr(ShapeUtil::MakeShape(U32, {3, 2}));
  EXPECT_TRUE(instr.add_frontend_attribute("key1", "value1"));
  EXPECT_EQ(instr.get_frontend_attribute("key1").value(), "value1");
  EXPECT_FALSE(instr.add_frontend_attribute("key1", "value2"));
  EXPECT_EQ(instr.get_frontend_attribute("key1").value(), "value1");
}

TEST_F(HloInstructionTest, SetFrontendAttributes) {
  HloConstantInstruction instr(ShapeUtil::MakeShape(U32, {3, 2}));
  instr.add_frontend_attribute("key1", "value1");
  FrontendAttributes attributes;
  attributes.mutable_map()->insert({"key1", "value2"});
  attributes.mutable_map()->insert({"key2", "value2"});
  instr.set_frontend_attributes(attributes);
  EXPECT_EQ(instr.get_frontend_attribute("key1").value(), "value2")
      << "key1 should be overwritten";
  EXPECT_EQ(instr.get_frontend_attribute("key2").value(), "value2");
}

TEST_F(HloInstructionTest, HasFrontendAttribute) {
  HloConstantInstruction instr(ShapeUtil::MakeShape(U32, {3, 2}));
  EXPECT_FALSE(instr.has_frontend_attribute("key1"));
  EXPECT_FALSE(instr.has_any_frontend_attribute({"key1", "key2"}));
  EXPECT_FALSE(instr.has_any_frontend_attribute({}));

  instr.set_frontend_attribute("key1", "value1");
  EXPECT_TRUE(instr.has_frontend_attribute("key1"));
  EXPECT_FALSE(instr.has_frontend_attribute("key2"));

  EXPECT_TRUE(instr.has_any_frontend_attribute({"key1", "key2"}));
  EXPECT_TRUE(instr.has_any_frontend_attribute({"key2", "key1"}));
  EXPECT_FALSE(instr.has_any_frontend_attribute({"key2", "key3"}));
  EXPECT_FALSE(instr.has_any_frontend_attribute({}));
}

TEST_F(HloInstructionTest, EraseFrontendAttribute) {
  HloConstantInstruction instr(ShapeUtil::MakeShape(U32, {3, 2}));
  EXPECT_FALSE(instr.erase_frontend_attribute("key1"));
  EXPECT_FALSE(instr.has_frontend_attributes());

  instr.set_frontend_attribute("key1", "value1");
  instr.set_frontend_attribute("key2", "value2");
  EXPECT_TRUE(instr.erase_frontend_attribute("key1"));
  EXPECT_FALSE(instr.erase_frontend_attribute("key1"));
  EXPECT_FALSE(instr.has_frontend_attribute("key1"));
  EXPECT_EQ(instr.get_frontend_attribute("key2").value(), "value2");
}

TEST_F(HloInstructionTest, AddFrontendAttributes) {
  HloConstantInstruction instr(ShapeUtil::MakeShape(U32, {3, 2}));
  instr.add_frontend_attribute("key1", "value1");
  FrontendAttributes attributes;
  attributes.mutable_map()->insert({"key1", "value2"});
  attributes.mutable_map()->insert({"key2", "value2"});
  EXPECT_EQ(instr.add_frontend_attributes(attributes), 1)
      << "only key2 should be added";
  EXPECT_EQ(instr.add_frontend_attributes(attributes), 0);
  EXPECT_EQ(instr.get_frontend_attribute("key1").value(), "value1")
      << "key1 should not be overwritten";
  EXPECT_EQ(instr.get_frontend_attribute("key2").value(), "value2");
}

TEST_F(HloInstructionTest, DisjointReadWriteRegionsAttributes) {
  HloConstantInstruction instr(ShapeUtil::MakeShape(U32, {3, 2}));
  EXPECT_FALSE(frontend::HasDisjointReadWriteRegionsAttr(&instr));
  EXPECT_FALSE(frontend::HasDisjointReadWriteRegionsAttr(nullptr));
  frontend::SetDisjointReadWriteRegionsAttr(
      nullptr);  // Should be a no-op and not crash.

  frontend::SetDisjointReadWriteRegionsAttr(&instr);
  EXPECT_TRUE(frontend::HasDisjointReadWriteRegionsAttr(&instr));

  // Test different key variations and case-insensitive values.
  for (absl::string_view key : {frontend::kXlaDisjointReadWriteRegions,
                                "xla.disjoint_read_write_regions"}) {
    for (absl::string_view val : {"true", "True", "1", "yes", "YES"}) {
      HloConstantInstruction test_instr(ShapeUtil::MakeShape(U32, {3, 2}));
      test_instr.set_frontend_attribute(key, val);
      EXPECT_TRUE(frontend::HasDisjointReadWriteRegionsAttr(&test_instr))
          << "Failed for key: " << key << " and val: " << val;
    }
    for (absl::string_view val : {"false", "0", "no", "invalid", ""}) {
      HloConstantInstruction test_instr(ShapeUtil::MakeShape(U32, {3, 2}));
      test_instr.set_frontend_attribute(key, val);
      EXPECT_FALSE(frontend::HasDisjointReadWriteRegionsAttr(&test_instr))
          << "Expected false for key: " << key << " and val: " << val;
    }
  }

  frontend::EraseDisjointReadWriteRegionsAttr(nullptr);
  HloConstantInstruction empty_instr(ShapeUtil::MakeShape(U32, {3, 2}));
  frontend::EraseDisjointReadWriteRegionsAttr(&empty_instr);
  EXPECT_FALSE(empty_instr.has_frontend_attributes());

  HloConstantInstruction erase_instr(ShapeUtil::MakeShape(U32, {3, 2}));
  erase_instr.set_frontend_attribute(frontend::kXlaDisjointReadWriteRegions,
                                     "true");
  erase_instr.set_frontend_attribute("xla.disjoint_read_write_regions", "true");
  erase_instr.set_frontend_attribute("other_attr", "keep");
  frontend::EraseDisjointReadWriteRegionsAttr(&erase_instr);
  EXPECT_FALSE(frontend::HasDisjointReadWriteRegionsAttr(&erase_instr));
  EXPECT_EQ(erase_instr.get_frontend_attribute(
                frontend::kXlaDisjointReadWriteRegions),
            std::nullopt);
  EXPECT_EQ(
      erase_instr.get_frontend_attribute("xla.disjoint_read_write_regions"),
      std::nullopt);
  EXPECT_EQ(erase_instr.get_frontend_attribute("other_attr"), "keep");
}

TEST_F(HloInstructionTest, CustomCallInstructionStorage) {
  HloCustomCallInstruction instr(ShapeUtil::MakeShape(U32, {3, 2}),
                                 /*operands=*/{}, "custom_call_target",
                                 /*opaque=*/"",
                                 CustomCallApiVersion::API_VERSION_ORIGINAL);
  EXPECT_EQ(instr.GetPerInstructionStorage(), nullptr);
  auto* storage1 = new HloCustomCallInstruction::PerInstructionStorage();
  auto* storage2 = new HloCustomCallInstruction::PerInstructionStorage();

  instr.SetPerInstructionStorage(
      std::unique_ptr<HloCustomCallInstruction::PerInstructionStorage>(
          storage1));
  instr.SetPerInstructionStorage(
      std::unique_ptr<HloCustomCallInstruction::PerInstructionStorage>(
          storage2));

  EXPECT_EQ(instr.GetPerInstructionStorage(), storage1);
}

TEST_F(HloInstructionTest, DeriveComputeTypeAttribute) {
  HloConstantInstruction instr0(ShapeUtil::MakeShape(U32, {3, 2}));
  instr0.add_frontend_attribute(kXlaComputeTypeAttr, kXlaComputeTypeHost);
  HloConstantInstruction instr1(ShapeUtil::MakeShape(U32, {3, 2}));
  instr0.SetupDerivedInstruction(&instr1);
  EXPECT_FALSE(instr1.has_frontend_attributes());
}

TEST_F(HloInstructionTest, BackendConfigContentIdChangesWithBackendConfig) {
  auto set_algorithm = [](HloInstruction& instr,
                          PrecisionConfig::Algorithm algorithm) {
    return instr.MutateBackendConfig<PrecisionConfig>(
        [algorithm](PrecisionConfig* config) {
          config->set_algorithm(algorithm);
          return absl::OkStatus();
        });
  };
  HloConstantInstruction instr(ShapeUtil::MakeShape(U32, {3, 2}));
  PrecisionConfig config;
  config.set_algorithm(PrecisionConfig::ALG_DOT_F16_F16_F32);
  ASSERT_OK(instr.set_backend_config(config));
  const uint64_t initial_id = instr.backend_config_content_id();
  EXPECT_EQ(instr.backend_config_content_id(), initial_id);

  HloConstantInstruction sharing(ShapeUtil::MakeShape(U32, {3, 2}));
  sharing.CopyBackendConfigFrom(&instr);
  EXPECT_EQ(sharing.backend_config_content_id(), initial_id);

  // A shared backend config is copied before it is mutated.
  ASSERT_OK(set_algorithm(instr, PrecisionConfig::ALG_DOT_BF16_BF16_F32));
  const uint64_t copied_id = instr.backend_config_content_id();
  EXPECT_NE(copied_id, initial_id);
  EXPECT_EQ(sharing.backend_config_content_id(), initial_id);

  // An unshared backend config is mutated in place.
  ASSERT_OK(set_algorithm(instr, PrecisionConfig::ALG_DOT_F16_F16_F16));
  const uint64_t in_place_id = instr.backend_config_content_id();
  EXPECT_NE(in_place_id, copied_id);

  instr.set_raw_backend_config_string("{}");
  EXPECT_NE(instr.backend_config_content_id(), in_place_id);
}

TEST_F(HloInstructionTest, BackendConfigContentIdsAreUniqueAcrossModules) {
  constexpr absl::string_view kHlo = R"(
HloModule m
ENTRY e {
  p = f32[2] parameter(0)
  ROOT c = f32[2] custom-call(p), custom_call_target="t", backend_config="a"
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> other_module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* call = module->entry_computation()->root_instruction();
  const HloInstruction* other_call =
      other_module->entry_computation()->root_instruction();
  // Ids are not drawn per module: memos keyed by them stay correct when
  // instructions move between modules.
  EXPECT_NE(call->backend_config_content_id(),
            other_call->backend_config_content_id());

  // A clone in another module shares the backend config, and with it the id.
  std::unique_ptr<HloModule> clone = module->Clone();
  EXPECT_EQ(clone->entry_computation()
                ->root_instruction()
                ->backend_config_content_id(),
            call->backend_config_content_id());
}

TEST_F(HloInstructionTest, CloneImplScheduledAsyncOp) {
  constexpr absl::string_view kHlo = R"(
HloModule main, is_scheduled=true

ENTRY main {
  arg.0 = s32[] parameter(0)
  call-start.0 = ((s32[]), s32[], s32[]) call-start(arg.0), to_apply={
    arg.0 = s32[] parameter(0)
    ROOT abs.0 = abs(arg.0)
  }, async_execution_thread="thread"
  ROOT call-done.0 = s32[] call-done(call-start.0)
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_TRUE(module->has_schedule());
  TF_ASSERT_OK(module->schedule().Verify());

  HloInstruction* async_done = module->entry_computation()->root_instruction();
  ASSERT_EQ(async_done->opcode(), HloOpcode::kAsyncDone);
  HloInstruction* async_start = async_done->async_chain_start();
  HloInstruction* clone = module->entry_computation()->AddInstruction(
      async_start->CloneWithNewOperands(async_start->shape(),
                                        {async_start->mutable_operand(0)}));
  TF_ASSERT_OK(async_start->ReplaceAllUsesWith(clone));

  // Cleanup the main thread.
  TF_ASSERT_OK(HloDCE()
                   .Run(module.get(), {HloInstruction::kMainExecutionThread})
                   .status());
  TF_ASSERT_OK(
      module->schedule().Update({HloInstruction::kMainExecutionThread}));

  // The schedule for the entire module should still be valid.
  TF_EXPECT_OK(module->schedule().Verify());
}

TEST_F(HloInstructionTest, CreateVariadicAsyncUpdate) {
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  arg.0 = s32[] parameter(0)
  call-start.0 = ((s32[]), s32[], s32[]) call-start(arg.0), to_apply={
    arg.0 = s32[] parameter(0)
    ROOT abs.0 = abs(arg.0)
  }, async_execution_thread="thread"
  ROOT call-done.0 = s32[] call-done(call-start.0)
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));

  HloComputation* entry = module->entry_computation();
  HloInstruction* async_done = entry->root_instruction();
  HloInstruction* async_start = async_done->async_chain_start();

  // Test 1 operand case
  std::unique_ptr<HloInstruction> update1 = HloInstruction::CreateAsyncUpdate(
      async_start->shape(), std::vector<HloInstruction*>{async_start});
  EXPECT_EQ(update1->opcode(), HloOpcode::kAsyncUpdate);
  EXPECT_EQ(update1->operand_count(), 1);

  // Test 2 operands case
  HloInstruction* const_op = entry->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<std::int32_t>(42)));

  std::unique_ptr<HloInstruction> update2 = HloInstruction::CreateAsyncUpdate(
      async_start->shape(),
      std::vector<HloInstruction*>{async_start, const_op});
  EXPECT_EQ(update2->opcode(), HloOpcode::kAsyncUpdate);
  EXPECT_EQ(update2->operand_count(), 2);
  EXPECT_EQ(update2->operand(1), const_op);

  // Test Cloning
  std::unique_ptr<HloInstruction> clone1 =
      update1->CloneWithNewOperands(update1->shape(), update1->operands());
  EXPECT_EQ(clone1->operand_count(), 1);

  std::unique_ptr<HloInstruction> clone2 =
      update2->CloneWithNewOperands(update2->shape(), update2->operands());
  EXPECT_EQ(clone2->operand_count(), 2);
  EXPECT_EQ(clone2->operand(1), const_op);
}

TEST_F(HloInstructionTest, CloneImplCollectivePermuteOp) {
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  arg.0 = f32[32,32]{1,0} parameter(0)
  ROOT collective-permute.0 = (f32[32,32]{1,0}, f32[32,32]{1,0}) collective-permute(arg.0, arg.0), channel_id=388, source_target_pairs={{0,0},{4,1}}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloInstruction* cp = module->entry_computation()->root_instruction();
  ASSERT_EQ(cp->opcode(), HloOpcode::kCollectivePermute);
  auto clone = cp->CloneWithNewOperands(cp->shape(), cp->operands());
  EXPECT_EQ(clone->operand_count(), 2);
}

TEST_F(HloInstructionTest, CloneCallPreservesIsComposite) {
  constexpr absl::string_view kHlo = R"(
HloModule main

decomposition {
  ROOT p = f32[2] parameter(0)
}

ENTRY main {
  arg = f32[2] parameter(0)
  ROOT call = f32[2] call(arg), to_apply=decomposition, is_composite=true, frontend_attributes={composite.name="foo.bar"}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* call = module->entry_computation()->root_instruction();
  ASSERT_EQ(call->opcode(), HloOpcode::kCall);
  ASSERT_TRUE(call->is_composite());
  auto clone = call->CloneWithNewOperands(call->shape(), call->operands());
  EXPECT_TRUE(clone->is_composite());
}

TEST_F(HloInstructionTest, PrintCompareOpWorksIfDead) {
  const char* const kModuleStr = R"(
    HloModule m
    ENTRY main {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT result = pred[] compare(p0, p1), direction=GT, order=TOTAL
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->ToString(),
            "%result = pred[] compare(%p0, %p1), direction=GT, order=TOTAL");
  module->entry_computation()->set_root_instruction(
      root->mutable_operand(0), /*accept_different_shape=*/true);
  root->DetachFromOperandsAndUsers();
  EXPECT_EQ(
      root->ToString(),
      "%result = pred[] compare(null , null ), direction=GT, order=TOTAL");
  TF_ASSERT_OK(module->entry_computation()->RemoveInstruction(root));
  EXPECT_EQ(root->ToString(),
            "%result = pred[] compare(), direction=GT, order=TOTAL");
  *module->mutable_entry_computation_layout() =
      module->compute_computation_layout();
}

TEST_F(HloInstructionTest, CanonicalPrintingSupportsInt64) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        R"(
    HloModule m
    ENTRY main {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT result = pred[] compare(p0, p1), direction=GT, order=TOTAL
    }
  )"));

  xla::HloPrintOptions hlo_print_options =
      xla::HloPrintOptions(xla::HloPrintOptions::Canonical());
  hlo_print_options.set_is_in_nested_computation(true);

  xla::CanonicalNameMap new_map;
  xla::StringPrinter printer;
  // Param 0
  module->entry_computation()
      ->parameter_instruction(0)
      ->PrintWithCanonicalNameMap(&printer, hlo_print_options, &new_map);
  std::string param1_to_string = std::move(printer).ToString();

  printer = StringPrinter();
  // Param 1
  module->entry_computation()
      ->parameter_instruction(1)
      ->PrintWithCanonicalNameMap(&printer, hlo_print_options, &new_map);
  std::string param2_to_string = std::move(printer).ToString();

  printer = StringPrinter();
  // Result Root Instruction
  module->entry_computation()->root_instruction()->PrintWithCanonicalNameMap(
      &printer, hlo_print_options, &new_map);
  std::string param3_to_string = std::move(printer).ToString();

  EXPECT_EQ(param1_to_string, "tmp_0 = f32[] parameter(0)");
  EXPECT_EQ(param2_to_string, "tmp_1 = f32[] parameter(1)");
  EXPECT_EQ(param3_to_string,
            "tmp_2 = pred[] compare(f32[] tmp_0, f32[] tmp_1), direction=GT, "
            "order=TOTAL");
}

TEST_F(HloInstructionTest, CanonicalPrintingSupportsCustomCall) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        R"(
    HloModule custom_call_with_comp

    max_F32 {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT maximum = f32[] maximum(lhs, rhs)
    }

    ENTRY CustomCall {
      constant = f32[1]{0} constant({12345})
      ROOT custom-call = f32[1,2,3]{0,2,1} custom-call(constant), custom_call_target="foo\"bar", called_computations={max_F32}
    }
  )"));

  xla::HloPrintOptions hlo_print_options =
      xla::HloPrintOptions(xla::HloPrintOptions::Canonical());
  hlo_print_options.set_is_in_nested_computation(true);

  xla::CanonicalNameMap new_map;
  xla::StringPrinter printer;
  module->entry_computation()
      ->root_instruction()
      ->operand(0)
      ->PrintWithCanonicalNameMap(&printer, hlo_print_options, &new_map);
  std::string param1_to_string = std::move(printer).ToString();

  printer = StringPrinter();
  // CustomCall Root Instruction
  module->entry_computation()->root_instruction()->PrintWithCanonicalNameMap(
      &printer, hlo_print_options, &new_map);
  std::string param2_to_string = std::move(printer).ToString();

  EXPECT_EQ(param1_to_string, "tmp_0 = f32[1]{0} constant({12345})");
  EXPECT_EQ(param2_to_string,
            "tmp_1 = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} tmp_0), "
            "custom_call_target=\"foo\\\"bar\", called_computations={\n{\n  "
            "tmp_0 = f32[] parameter(0)\n  tmp_1 = f32[] parameter(1)\n  ROOT "
            "tmp_2 = f32[] maximum(f32[] tmp_0, f32[] tmp_1)\n}\n}");
}

TEST_F(HloInstructionTest, MapUnaryOutputDimToOperandDimConvert) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 20});
  auto param = HloInstruction::CreateParameter(0, shape, "p");
  auto convert = HloInstruction::CreateConvert(shape, param.get());
  EXPECT_EQ(convert->MapUnaryOutputDimToOperandDim(0), 0);
  EXPECT_EQ(convert->MapUnaryOutputDimToOperandDim(1), 1);
}

TEST_F(HloInstructionTest, MapUnaryOutputDimToOperandDimBroadcastScalar) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 20});
  Shape scalar_shape = ShapeUtil::MakeShape(F32, {});
  auto scalar_param = HloInstruction::CreateParameter(0, scalar_shape, "p");
  auto broadcast =
      HloInstruction::CreateBroadcast(shape, scalar_param.get(), {});
  EXPECT_EQ(broadcast->MapUnaryOutputDimToOperandDim(0), std::nullopt);
  EXPECT_EQ(broadcast->MapUnaryOutputDimToOperandDim(1), std::nullopt);
}

TEST_F(HloInstructionTest, MapUnaryOutputDimToOperandDimBroadcastVector) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 20});
  Shape vector_shape = ShapeUtil::MakeShape(F32, {10});
  auto vector_param = HloInstruction::CreateParameter(0, vector_shape, "p");
  auto broadcast_vector =
      HloInstruction::CreateBroadcast(shape, vector_param.get(), {0});
  EXPECT_EQ(broadcast_vector->MapUnaryOutputDimToOperandDim(0), 0);
  EXPECT_EQ(broadcast_vector->MapUnaryOutputDimToOperandDim(1), std::nullopt);
}

TEST_F(HloInstructionTest,
       MapUnaryOutputDimToOperandDimReshapeInsertDimensions) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 20});
  auto param = HloInstruction::CreateParameter(0, shape, "p");
  Shape shape_1_10_1_20 = ShapeUtil::MakeShape(F32, {1, 10, 1, 20});
  auto reshape_insert =
      HloInstruction::CreateReshape(shape_1_10_1_20, param.get());
  EXPECT_EQ(reshape_insert->MapUnaryOutputDimToOperandDim(0), std::nullopt);
  EXPECT_EQ(reshape_insert->MapUnaryOutputDimToOperandDim(1), 0);
  EXPECT_EQ(reshape_insert->MapUnaryOutputDimToOperandDim(2), std::nullopt);
  EXPECT_EQ(reshape_insert->MapUnaryOutputDimToOperandDim(3), 1);
}

TEST_F(HloInstructionTest,
       MapUnaryOutputDimToOperandDimReshapeDeleteDimensions) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 20});
  Shape shape_1_10_1_20 = ShapeUtil::MakeShape(F32, {1, 10, 1, 20});
  auto param = HloInstruction::CreateParameter(0, shape_1_10_1_20, "p");
  auto reshape_delete = HloInstruction::CreateReshape(shape, param.get());
  EXPECT_EQ(reshape_delete->MapUnaryOutputDimToOperandDim(0), 1);
  EXPECT_EQ(reshape_delete->MapUnaryOutputDimToOperandDim(1), 3);
}

TEST_F(HloInstructionTest, MapUnaryOutputDimToOperandDimReshapeNonTrivial) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 20});
  auto param = HloInstruction::CreateParameter(0, shape, "p");
  Shape shape_200 = ShapeUtil::MakeShape(F32, {200});
  auto reshape_non_trivial =
      HloInstruction::CreateReshape(shape_200, param.get());
  EXPECT_EQ(reshape_non_trivial->MapUnaryOutputDimToOperandDim(0),
            std::nullopt);
}

TEST_F(HloInstructionTest, MapUnaryOutputDimToOperandDimReshapeMixed) {
  Shape input_shape = ShapeUtil::MakeShape(F32, {1, 10, 20});
  auto param = HloInstruction::CreateParameter(0, input_shape, "p");
  Shape output_shape = ShapeUtil::MakeShape(F32, {10, 1, 20});

  auto reshape = HloInstruction::CreateReshape(output_shape, param.get());

  EXPECT_EQ(reshape->MapUnaryOutputDimToOperandDim(0), 1);
  EXPECT_EQ(reshape->MapUnaryOutputDimToOperandDim(1), std::nullopt);
  EXPECT_EQ(reshape->MapUnaryOutputDimToOperandDim(2), 2);
}

TEST_F(HloInstructionTest, AddCallOperandWithoutChainPropagation) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  abs = f32[2,3] abs(p0)
  ROOT tuple = (f32[2,3]) tuple(abs)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((f32[2,3]), f32[2,3], s32[]) async-start(p0), calls=async_computation
  ROOT update = ((f32[2,3]), f32[2,3], s32[]) async-update(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloAsyncStartInstruction* start =
      Cast<HloAsyncStartInstruction>(FindInstruction(module.get(), "start"));
  HloInstruction* update = FindInstruction(module.get(), "update");

  Shape old_update_shape = update->shape();
  HloInstruction* dummy_param = module->entry_computation()->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0f)));
  start->AddCallOperand(dummy_param);

  EXPECT_EQ(update->shape(), old_update_shape);
  EXPECT_NE(update->shape(), start->shape());
}

TEST_F(HloInstructionTest, PrecisionConfigMethodConsistency) {
  // 1. Test a valid opcode (kParameter) that does not have PrecisionConfig.
  std::unique_ptr<HloInstruction> param = HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {}), "param");
  EXPECT_FALSE(param->SupportsPrecisionConfig());
  EXPECT_DEATH(param->precision_config(), "");
  EXPECT_DEATH(param->mutable_precision_config(), "");

  // 2. Test an opcode (kDot) that does have PrecisionConfig.
  std::unique_ptr<HloInstruction> lhs = HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 2}), "lhs");
  std::unique_ptr<HloInstruction> rhs = HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(F32, {2, 2}), "rhs");
  DotDimensionNumbers dnums;
  std::unique_ptr<HloInstruction> dot =
      HloInstruction::CreateDot(ShapeUtil::MakeShape(F32, {2, 2}), lhs.get(),
                                rhs.get(), dnums, PrecisionConfig());
  EXPECT_TRUE(dot->SupportsPrecisionConfig());
}

TEST_F(HloInstructionTest, IdenticalTreatsEmptyAndDefaultPrecisionConfigEqual) {
  // Guard against new fields being added to PrecisionConfig without updating
  // PrecisionConfigsIdentical and HashPrecisionConfig.
  EXPECT_EQ(PrecisionConfig::descriptor()->field_count(), 2)
      << "PrecisionConfig changed; update PrecisionConfigsIdentical, "
         "HashPrecisionConfig, and this test.";

  const Shape mat_shape = ShapeUtil::MakeShape(F32, {2, 2});
  std::unique_ptr<HloInstruction> lhs =
      HloInstruction::CreateParameter(0, mat_shape, "lhs");
  std::unique_ptr<HloInstruction> rhs =
      HloInstruction::CreateParameter(1, mat_shape, "rhs");
  std::unique_ptr<HloInstruction> group_sizes =
      HloInstruction::CreateParameter(2, ShapeUtil::MakeShape(S32, {1}), "gs");
  std::unique_ptr<HloInstruction> lhs_scale =
      HloInstruction::CreateParameter(3, mat_shape, "lhs_scale");
  std::unique_ptr<HloInstruction> rhs_scale =
      HloInstruction::CreateParameter(4, mat_shape, "rhs_scale");

  PrecisionConfig empty_pc;
  PrecisionConfig default_pc;
  default_pc.add_operand_precision(PrecisionConfig::DEFAULT);
  default_pc.add_operand_precision(PrecisionConfig::DEFAULT);

  PrecisionConfig high_short_pc;
  high_short_pc.add_operand_precision(PrecisionConfig::HIGH);
  PrecisionConfig high_padded_pc;
  high_padded_pc.add_operand_precision(PrecisionConfig::HIGH);
  high_padded_pc.add_operand_precision(PrecisionConfig::DEFAULT);
  PrecisionConfig default_high_pc;
  default_high_pc.add_operand_precision(PrecisionConfig::DEFAULT);
  default_high_pc.add_operand_precision(PrecisionConfig::HIGH);

  PrecisionConfig algo_empty_pc;
  algo_empty_pc.set_algorithm(PrecisionConfig::ALG_DOT_BF16_BF16_F32);
  PrecisionConfig algo_default_pc = default_pc;
  algo_default_pc.set_algorithm(PrecisionConfig::ALG_DOT_BF16_BF16_F32);

  DotDimensionNumbers dnums;
  dnums.add_lhs_contracting_dimensions(1);
  dnums.add_rhs_contracting_dimensions(0);

  // kDot
  std::unique_ptr<HloInstruction> dot_empty = HloInstruction::CreateDot(
      mat_shape, lhs.get(), rhs.get(), dnums, empty_pc);
  std::unique_ptr<HloInstruction> dot_default = HloInstruction::CreateDot(
      mat_shape, lhs.get(), rhs.get(), dnums, default_pc);
  std::unique_ptr<HloInstruction> dot_high_short = HloInstruction::CreateDot(
      mat_shape, lhs.get(), rhs.get(), dnums, high_short_pc);
  std::unique_ptr<HloInstruction> dot_high_padded = HloInstruction::CreateDot(
      mat_shape, lhs.get(), rhs.get(), dnums, high_padded_pc);
  std::unique_ptr<HloInstruction> dot_default_high = HloInstruction::CreateDot(
      mat_shape, lhs.get(), rhs.get(), dnums, default_high_pc);
  std::unique_ptr<HloInstruction> dot_algo_empty = HloInstruction::CreateDot(
      mat_shape, lhs.get(), rhs.get(), dnums, algo_empty_pc);
  std::unique_ptr<HloInstruction> dot_algo_default = HloInstruction::CreateDot(
      mat_shape, lhs.get(), rhs.get(), dnums, algo_default_pc);

  EXPECT_TRUE(dot_empty->Identical(*dot_default));
  EXPECT_TRUE(dot_default->Identical(*dot_empty));
  EXPECT_EQ(absl::HashOf(*dot_empty), absl::HashOf(*dot_default));
  EXPECT_TRUE(dot_high_short->Identical(*dot_high_padded));
  EXPECT_EQ(absl::HashOf(*dot_high_short), absl::HashOf(*dot_high_padded));
  EXPECT_FALSE(dot_empty->Identical(*dot_high_padded));
  EXPECT_FALSE(dot_high_padded->Identical(*dot_default_high));
  EXPECT_FALSE(dot_empty->Identical(*dot_algo_empty));
  EXPECT_TRUE(dot_algo_empty->Identical(*dot_algo_default));
  EXPECT_EQ(absl::HashOf(*dot_algo_empty), absl::HashOf(*dot_algo_default));

  // kDotGeneral
  auto dot_gen_empty = std::make_unique<HloDotGeneralInstruction>(
      mat_shape, std::vector<HloInstruction*>{lhs.get(), rhs.get()}, dnums,
      empty_pc, SparsityConfig(), BlockScalingConfig());
  auto dot_gen_default = std::make_unique<HloDotGeneralInstruction>(
      mat_shape, std::vector<HloInstruction*>{lhs.get(), rhs.get()}, dnums,
      default_pc, SparsityConfig(), BlockScalingConfig());
  auto dot_gen_high_short = std::make_unique<HloDotGeneralInstruction>(
      mat_shape, std::vector<HloInstruction*>{lhs.get(), rhs.get()}, dnums,
      high_short_pc, SparsityConfig(), BlockScalingConfig());
  auto dot_gen_high = std::make_unique<HloDotGeneralInstruction>(
      mat_shape, std::vector<HloInstruction*>{lhs.get(), rhs.get()}, dnums,
      high_padded_pc, SparsityConfig(), BlockScalingConfig());
  EXPECT_TRUE(dot_gen_empty->Identical(*dot_gen_default));
  EXPECT_EQ(absl::HashOf(*dot_gen_empty), absl::HashOf(*dot_gen_default));
  EXPECT_TRUE(dot_gen_high_short->Identical(*dot_gen_high));
  EXPECT_EQ(absl::HashOf(*dot_gen_high_short), absl::HashOf(*dot_gen_high));
  EXPECT_FALSE(dot_gen_empty->Identical(*dot_gen_high));

  // kConvolution
  Window window;
  ConvolutionDimensionNumbers conv_dnums;
  std::unique_ptr<HloInstruction> conv_empty = HloInstruction::CreateConvolve(
      mat_shape, {lhs.get(), rhs.get()}, /*feature_group_count=*/1,
      /*batch_group_count=*/1, window, conv_dnums, empty_pc);
  std::unique_ptr<HloInstruction> conv_default = HloInstruction::CreateConvolve(
      mat_shape, {lhs.get(), rhs.get()}, /*feature_group_count=*/1,
      /*batch_group_count=*/1, window, conv_dnums, default_pc);
  std::unique_ptr<HloInstruction> conv_high = HloInstruction::CreateConvolve(
      mat_shape, {lhs.get(), rhs.get()}, /*feature_group_count=*/1,
      /*batch_group_count=*/1, window, conv_dnums, high_padded_pc);
  EXPECT_TRUE(conv_empty->Identical(*conv_default));
  EXPECT_EQ(absl::HashOf(*conv_empty), absl::HashOf(*conv_default));
  EXPECT_FALSE(conv_empty->Identical(*conv_high));

  // kCustomCall
  std::unique_ptr<HloInstruction> cc_empty = HloInstruction::CreateCustomCall(
      mat_shape, {lhs.get(), rhs.get()}, "my_target");
  std::unique_ptr<HloInstruction> cc_default = HloInstruction::CreateCustomCall(
      mat_shape, {lhs.get(), rhs.get()}, "my_target");
  *cc_default->mutable_precision_config() = default_pc;
  std::unique_ptr<HloInstruction> cc_high = HloInstruction::CreateCustomCall(
      mat_shape, {lhs.get(), rhs.get()}, "my_target");
  *cc_high->mutable_precision_config() = high_padded_pc;
  EXPECT_TRUE(cc_empty->Identical(*cc_default));
  EXPECT_EQ(absl::HashOf(*cc_empty), absl::HashOf(*cc_default));
  EXPECT_FALSE(cc_empty->Identical(*cc_high));

  // kRaggedDot
  RaggedDotDimensionNumbers ragged_dnums;
  *ragged_dnums.mutable_dot_dimension_numbers() = dnums;
  auto rdot_empty = std::make_unique<HloRaggedDotInstruction>(
      mat_shape, lhs.get(), rhs.get(), group_sizes.get(), ragged_dnums,
      empty_pc);
  auto rdot_default = std::make_unique<HloRaggedDotInstruction>(
      mat_shape, lhs.get(), rhs.get(), group_sizes.get(), ragged_dnums,
      default_pc);
  auto rdot_high = std::make_unique<HloRaggedDotInstruction>(
      mat_shape, lhs.get(), rhs.get(), group_sizes.get(), ragged_dnums,
      high_padded_pc);
  EXPECT_TRUE(rdot_empty->Identical(*rdot_default));
  EXPECT_EQ(absl::HashOf(*rdot_empty), absl::HashOf(*rdot_default));
  EXPECT_FALSE(rdot_empty->Identical(*rdot_high));

  // kScaledDot
  auto sdot_empty = std::make_unique<HloScaledDotInstruction>(
      mat_shape, lhs.get(), rhs.get(), lhs_scale.get(), rhs_scale.get(), dnums,
      empty_pc);
  auto sdot_default = std::make_unique<HloScaledDotInstruction>(
      mat_shape, lhs.get(), rhs.get(), lhs_scale.get(), rhs_scale.get(), dnums,
      default_pc);
  auto sdot_high = std::make_unique<HloScaledDotInstruction>(
      mat_shape, lhs.get(), rhs.get(), lhs_scale.get(), rhs_scale.get(), dnums,
      high_padded_pc);
  EXPECT_TRUE(sdot_empty->Identical(*sdot_default));
  EXPECT_EQ(absl::HashOf(*sdot_empty), absl::HashOf(*sdot_default));
  EXPECT_FALSE(sdot_empty->Identical(*sdot_high));
}

TEST_F(HloInstructionTest, DetachFromOperandsWithDuplicateOperands) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder("main");
  HloInstruction* p0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p0"));
  // Create a tuple that uses p0 twice.
  HloInstruction* tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({p0, p0}));
  module->AddEntryComputation(builder.Build());

  // DetachFromOperands should not crash when operands are duplicated.
  tuple->DetachFromOperands();

  EXPECT_EQ(tuple->operand_count(), 0);
  EXPECT_EQ(p0->user_count(), 0);

  // Clean up the module to satisfy the HloVerifier on destruction.
  module->entry_computation()->set_root_instruction(
      p0, /*accept_different_shape=*/true);
  *module->mutable_entry_computation_layout()->mutable_result_layout() =
      ShapeLayout(p0->shape());
  EXPECT_OK(module->entry_computation()->RemoveInstruction(tuple));
}

// Each aliasing entry keeps naming the same operand: the entry on the second
// x moves to the x that stays, and the entry on y follows y down a slot.
TEST_F(HloInstructionTest, DeduplicateFusionOperandsRemapsAliasing) {
  constexpr absl::string_view kHlo = R"(
HloModule m

f {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  p2 = f32[8] parameter(2)
  a = f32[8] add(p0, p1)
  b = f32[8] add(p1, p2)
  ROOT t = (f32[8], f32[8]) tuple(a, b)
}

ENTRY e {
  x = f32[8] parameter(0)
  y = f32[8] parameter(1)
  ROOT fusion = (f32[8], f32[8]) fusion(x, x, y), kind=kLoop, output_to_operand_aliasing={{0}: (1, {}), {1}: (2, {})}, calls=f
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* fusion = Cast<HloFusionInstruction>(
      module->entry_computation()->root_instruction());
  ASSERT_OK(fusion->DeduplicateFusionOperands());
  ASSERT_EQ(fusion->operand_count(), 2);
  const std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>>
      expected = {{{0}, {0, {}}}, {{1}, {1, {}}}};
  EXPECT_EQ(fusion->output_to_operand_aliasing(), expected);
}

TEST_F(HloInstructionTest, AsyncChainTraversalAndShapesWithIntermediaries) {
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[2,4] parameter(0)
  p1 = f32[2,4] parameter(1)
  ROOT add = f32[2,4] add(p0, p1)
}

ENTRY main {
  p0 = f32[2,4] parameter(0)
  p1 = f32[2,4] parameter(1)
  start = ((f32[2,4]), (), s32[]) call-start(p0), to_apply=async_comp
  barrier1 = ((f32[2,4]), (), s32[]) opt-barrier(start)
  tup1 = (((f32[2,4]), (), s32[])) tuple(barrier1)
  gte1 = ((f32[2,4]), (), s32[]) get-tuple-element(tup1), index=0
  sharding_cc = ((f32[2,4]), (), s32[]) custom-call(gte1), custom_call_target="Sharding"
  copy1 = ((f32[2,4]), (), s32[]) copy(sharding_cc)
  update = ((f32[2,4], f32[2,4]), f32[2,4], ()) call-update(copy1, p1)
  barrier2 = ((f32[2,4], f32[2,4]), f32[2,4], ()) opt-barrier(update)
  tup2 = (((f32[2,4], f32[2,4]), f32[2,4], ())) tuple(barrier2)
  gte2 = ((f32[2,4], f32[2,4]), f32[2,4], ()) get-tuple-element(tup2), index=0
  ROOT done = f32[2,4] call-done(gte2)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* update = FindInstruction(module.get(), "update");
  HloInstruction* done = FindInstruction(module.get(), "done");

  auto* async_start = Cast<HloAsyncInstruction>(start);
  auto* async_update = Cast<HloAsyncInstruction>(update);
  auto* async_done = Cast<HloAsyncInstruction>(done);

  // Invariant navigation across intermediaries.
  EXPECT_EQ(async_start->async_chain_done(), async_done);
  EXPECT_EQ(async_start->async_chain_next(), async_update);
  EXPECT_EQ(async_start->async_chain_start(), async_start);

  EXPECT_EQ(async_update->async_chain_done(), async_done);
  EXPECT_EQ(async_update->async_chain_next(), async_done);
  EXPECT_EQ(async_update->async_chain_start(), async_start);

  EXPECT_EQ(async_done->async_chain_done(), async_done);
  EXPECT_EQ(async_done->async_chain_next(), nullptr);
  EXPECT_EQ(async_done->async_chain_start(), async_start);

  std::vector<HloAsyncInstruction*> chain = async_start->GetAsyncChain();
  EXPECT_EQ(chain.size(), 3);
  EXPECT_EQ(chain[0], async_start);
  EXPECT_EQ(chain[1], async_update);
  EXPECT_EQ(chain[2], async_done);

  // UpdateChainShapes propagating through intermediaries.
  Shape new_start_shape = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {4, 8}),
                                  ShapeUtil::MakeShape(F32, {4, 8})}),
       ShapeUtil::MakeShape(F32, {4, 8}), ShapeUtil::MakeShape(S32, {})});
  *async_start->mutable_shape() = new_start_shape;
  async_start->UpdateChainShapes();

  EXPECT_EQ(update->shape(), new_start_shape);
  EXPECT_EQ(done->shape(), ShapeUtil::MakeShape(F32, {4, 8}));

  // Invariants preserved across module cloning.
  std::unique_ptr<HloModule> cloned = module->Clone();
  auto* cloned_start =
      Cast<HloAsyncInstruction>(FindInstruction(cloned.get(), "start"));
  auto* cloned_done =
      Cast<HloAsyncInstruction>(FindInstruction(cloned.get(), "done"));
  EXPECT_EQ(cloned_start->async_chain_done(), cloned_done);
  EXPECT_EQ(cloned_done->async_chain_start(), cloned_start);
}

TEST_F(HloInstructionTest, AsyncChainStartThroughWhileBodyWithTwoCallers) {
  // Passes can briefly leave a cloned while next to the original, so the body
  // has two while callers. The chain must still resolve through either one.
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[2,4] parameter(0)
  ROOT neg = f32[2,4] negate(p0)
}

body {
  p = (s32[], ((f32[2,4]), f32[2,4], s32[])) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  state = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=1
  done = f32[2,4] call-done(state)
  one = s32[] constant(1)
  next = s32[] add(i, one)
  ROOT t = (s32[], ((f32[2,4]), f32[2,4], s32[])) tuple(next, state)
}

cond {
  p = (s32[], ((f32[2,4]), f32[2,4], s32[])) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  p0 = f32[2,4] parameter(0)
  zero = s32[] constant(0)
  start = ((f32[2,4]), f32[2,4], s32[]) call-start(p0), to_apply=async_comp
  init = (s32[], ((f32[2,4]), f32[2,4], s32[])) tuple(zero, start)
  w0 = (s32[], ((f32[2,4]), f32[2,4], s32[])) while(init), condition=cond, body=body
  w1 = (s32[], ((f32[2,4]), f32[2,4], s32[])) while(init), condition=cond, body=body
  ROOT r = ((s32[], ((f32[2,4]), f32[2,4], s32[])), (s32[], ((f32[2,4]), f32[2,4], s32[]))) tuple(w0, w1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  auto* start =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "start"));
  auto* done = Cast<HloAsyncInstruction>(FindInstruction(module.get(), "done"));
  ASSERT_EQ(done->parent()->caller_instructions(HloOpcode::kWhile).size(), 2);

  EXPECT_EQ(done->async_chain_start(), start);
  ASSERT_NE(done->async_wrapped_instruction(), nullptr);
  EXPECT_EQ(done->async_wrapped_instruction(),
            start->async_wrapped_instruction());
  EXPECT_FALSE(done->HasSideEffect());
}

TEST_F(HloInstructionTest, AsyncChainStartThroughRebuiltContextTuple) {
  // Two async dynamic slices (`small` of shape f32[2,4] and `big` of shape
  // f32[4,4]) read the same input buffer `buf`. Before entering the while loop,
  // `big`'s async context tuple `ctx` is rebuilt from individual elements:
  //   - Element 0 (`ops`, the input operand subtuple) takes `buf` through
  //     `small`'s operand slot `{0, 0}`, which aliases the same `buf`.
  //   - Elements 1 and 2 (`big_out` and `big_flag`) come from `big`.
  // Both HloVerifier (via TraceAsyncDataflow) and HloAsyncInstruction chain
  // queries must pair `done` inside the while body with `big`, and `small_done`
  // (separated by an opt-barrier to exercise the non-direct forward walk) with
  // `small`.
  constexpr absl::string_view kHlo = R"(
HloModule test

slice_big {
  p0 = f32[8,4] parameter(0)
  i0 = s32[] parameter(1)
  z0 = s32[] parameter(2)
  ROOT ds = f32[4,4] dynamic-slice(p0, i0, z0), dynamic_slice_sizes={4,4}
}

slice_small {
  p0 = f32[8,4] parameter(0)
  i0 = s32[] parameter(1)
  z0 = s32[] parameter(2)
  ROOT ds = f32[2,4] dynamic-slice(p0, i0, z0), dynamic_slice_sizes={2,4}
}

body {
  p = (s32[], ((f32[8,4], s32[], s32[]), f32[4,4], s32[])) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  state = ((f32[8,4], s32[], s32[]), f32[4,4], s32[]) get-tuple-element(p), index=1
  state_ops = (f32[8,4], s32[], s32[]) get-tuple-element(state), index=0
  body_buf = f32[8,4] get-tuple-element(state_ops), index=0
  done = f32[4,4] async-done(state)
  zero = s32[] constant(0)
  one = s32[] constant(1)
  next = s32[] add(i, one)
  next_big = ((f32[8,4], s32[], s32[]), f32[4,4], s32[]) async-start(body_buf, next, zero), calls=slice_big
  ROOT t = (s32[], ((f32[8,4], s32[], s32[]), f32[4,4], s32[])) tuple(next, next_big)
}

cond {
  p = (s32[], ((f32[8,4], s32[], s32[]), f32[4,4], s32[])) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  buf = f32[8,4] parameter(0)
  zero = s32[] constant(0)
  two = s32[] constant(2)
  small = ((f32[8,4], s32[], s32[]), f32[2,4], s32[]) async-start(buf, two, zero), calls=slice_small
  big = ((f32[8,4], s32[], s32[]), f32[4,4], s32[]) async-start(buf, zero, zero), calls=slice_big
  small_ops = (f32[8,4], s32[], s32[]) get-tuple-element(small), index=0
  small_buf = f32[8,4] get-tuple-element(small_ops), index=0
  big_ops = (f32[8,4], s32[], s32[]) get-tuple-element(big), index=0
  big_i = s32[] get-tuple-element(big_ops), index=1
  big_z = s32[] get-tuple-element(big_ops), index=2
  ops = (f32[8,4], s32[], s32[]) tuple(small_buf, big_i, big_z)
  big_out = f32[4,4] get-tuple-element(big), index=1
  big_flag = s32[] get-tuple-element(big), index=2
  ctx = ((f32[8,4], s32[], s32[]), f32[4,4], s32[]) tuple(ops, big_out, big_flag)
  init = (s32[], ((f32[8,4], s32[], s32[]), f32[4,4], s32[])) tuple(zero, ctx)
  w = (s32[], ((f32[8,4], s32[], s32[]), f32[4,4], s32[])) while(init), condition=cond, body=body
  epi_state = ((f32[8,4], s32[], s32[]), f32[4,4], s32[]) get-tuple-element(w), index=1
  epi_done = f32[4,4] async-done(epi_state)
  small_barrier = ((f32[8,4], s32[], s32[]), f32[2,4], s32[]) opt-barrier(small)
  small_done = f32[2,4] async-done(small_barrier)
  ROOT r = (f32[2,4], f32[4,4]) tuple(small_done, epi_done)
}
)";

  // ParseAndReturnVerifiedModule runs HloVerifier, checking that HloParser and
  // ShapeVerifier::CheckAsyncDoneOperands also resolve `done` and `epi_done` to
  // `slice_big` (f32[4,4]) rather than `slice_small` (f32[2,4]).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* small =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "small"));
  auto* small_done =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "small_done"));
  auto* big = Cast<HloAsyncInstruction>(FindInstruction(module.get(), "big"));
  auto* next_big =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "next_big"));
  auto* done = Cast<HloAsyncInstruction>(FindInstruction(module.get(), "done"));
  auto* epi_done =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "epi_done"));

  // 1. Backward walk from `done` inside the while body traces `state -> p ->
  //    init -> ctx`: it must skip the shared operand in `ctx` element 0 and
  //    resolve to the prologue `big` (`slice_big`, {4,4}), never `small`.
  EXPECT_EQ(done->async_chain_start(), big);
  EXPECT_EQ(done->async_wrapped_computation(),
            big->async_wrapped_computation());
  ASSERT_NE(done->async_wrapped_instruction(), nullptr);
  EXPECT_EQ(done->async_wrapped_instruction(),
            big->async_wrapped_instruction());

  // 2. Backward walk from the post loop epilogue `epi_done` in ENTRY traces
  //    `w#1 -> body ROOT t#1 -> next_big`.
  EXPECT_EQ(epi_done->async_chain_start(), next_big);
  EXPECT_EQ(epi_done->async_wrapped_computation(),
            next_big->async_wrapped_computation());

  // 3. Forward walk from `small` across `small_barrier` in ENTRY must pair
  //    `small` with `small_done` and not get diverted into `w` along `{0, 0}`.
  EXPECT_EQ(small->async_chain_done(), small_done);
  EXPECT_EQ(small_done->async_chain_start(), small);
}

TEST_F(HloInstructionTest, AsyncChainStartMemoizesDeepWhileDiamond) {
  // Each while loop branches to its operand twice during backward traversal:
  // once through `body` root -> parameter -> while operand, and once directly
  // through the while operand. Chaining `kDepth` loops without permanent
  // `(instruction, ShapeIndex)` memoization explores 2^kDepth paths before
  // reaching `start` on operand 0 of the rebuilt context tuple `ctx`.
  // `async_chain_start()` does not expose a predicate callback for a visit
  // counter, so keep depth high enough that a memoization regression cannot
  // silently pass within the test runtime.
  constexpr int kDepth = 45;
  std::string hlo = R"(
HloModule test

async_comp {
  p0 = f32[] parameter(0)
  ROOT r = f32[] copy(p0)
}

cond {
  p = (s32[], f32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}
)";
  for (int i = 0; i < kDepth; ++i) {
    absl::StrAppend(&hlo, "\nbody_", i, R"( {
  p = (s32[], f32[]) parameter(0)
  idx = s32[] get-tuple-element(p), index=0
  val = f32[] get-tuple-element(p), index=1
  ROOT r = (s32[], f32[]) tuple(idx, val)
}
)");
  }
  absl::StrAppend(&hlo, R"(
ENTRY main {
  p0 = f32[] parameter(0)
  zero = s32[] constant(0)
  start = ((f32[]), f32[], s32[]) async-start(p0), calls=async_comp
  start_ops = (f32[]) get-tuple-element(start), index=0
  w_init = (s32[], f32[]) tuple(zero, p0)
)");
  for (int i = 0; i < kDepth; ++i) {
    const std::string prev = (i == 0) ? "w_init" : absl::StrCat("w_", i - 1);
    absl::StrAppend(&hlo, "  w_", i, " = (s32[], f32[]) while(", prev,
                    "), condition=cond, body=body_", i, "\n");
  }
  absl::StrAppend(&hlo, "  dead_val = f32[] get-tuple-element(w_", kDepth - 1,
                  R"(), index=1
  ctx = ((f32[]), f32[], s32[]) tuple(start_ops, dead_val, zero)
  done = f32[] async-done(ctx)
  ROOT r = f32[] copy(done)
}
)");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  auto* start =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "start"));
  auto* done = Cast<HloAsyncInstruction>(FindInstruction(module.get(), "done"));
  EXPECT_EQ(done->async_chain_start(), start);
  EXPECT_EQ(start->async_chain_done(), done);
}

TEST_F(HloInstructionTest, AsyncChainStartThroughLoopCarriedSlotShift) {
  // The while body shifts async context slot {1} into slot {0} each iteration.
  // Backward traversal from `done` visits `(p, {0})`, misses on `dummy` in
  // `init{0}`, follows the body root backedge to `slot1`, and must re-enter
  // `p` at `{1}` to resolve `init_start`.
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[2,4] parameter(0)
  ROOT r = f32[2,4] copy(p0)
}

body {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=0
  slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=1
  i = s32[] get-tuple-element(p), index=2
  done = f32[2,4] async-done(slot0)
  next_start = ((f32[2,4]), f32[2,4], s32[]) async-start(done), calls=async_comp
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  ROOT t = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(slot1, next_start, next_i)
}

cond {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=2
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  buf = f32[2,4] parameter(0)
  dummy = ((f32[2,4]), f32[2,4], s32[]) parameter(1)
  zero = s32[] constant(0)
  init_start = ((f32[2,4]), f32[2,4], s32[]) async-start(buf), calls=async_comp
  init = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(dummy, init_start, zero)
  w = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) while(init), condition=cond, body=body
  epi_slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(w), index=1
  ROOT epi_done = f32[2,4] async-done(epi_slot1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* init_start =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "init_start"));
  auto* next_start =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "next_start"));
  auto* done = Cast<HloAsyncInstruction>(FindInstruction(module.get(), "done"));
  auto* epi_done =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "epi_done"));
  EXPECT_EQ(done->async_chain_start(), init_start);
  EXPECT_EQ(epi_done->async_chain_start(), next_start);
  // Forward chain traversal follows users without entering while bodies, so
  // `init_start` does not pair forward to `done` (leaving `done` out of its
  // own `GetAsyncChain()`).
  EXPECT_EQ(init_start->async_chain_done(), nullptr);
  EXPECT_THAT(done->GetAsyncChain(), ElementsAre(init_start));
}

TEST_F(HloInstructionTest, AsyncChainStartThroughAsymmetricNestedTuple) {
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[] parameter(0)
  ROOT r = f32[] copy(p0)
}

ENTRY main {
  p0 = f32[] parameter(0)
  zero = s32[] constant(0)
  start = ((f32[]), f32[], s32[]) async-start(p0), calls=async_comp
  pair = (((f32[]), f32[], s32[]), s32[]) tuple(start, zero)
  outer = (f32[], (((f32[]), f32[], s32[]), s32[])) tuple(p0, pair)
  inner = (((f32[]), f32[], s32[]), s32[]) get-tuple-element(outer), index=1
  leaf = ((f32[]), f32[], s32[]) get-tuple-element(inner), index=0
  ROOT done = f32[] async-done(leaf)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* start =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "start"));
  auto* done = Cast<HloAsyncInstruction>(FindInstruction(module.get(), "done"));
  EXPECT_EQ(done->async_chain_start(), start);
}

TEST_F(HloInstructionTest, AsyncChainStartMemoizesDistinctTupleSlots) {
  // Failing at `(shared, {1})` via `from_slot1` must not block `(shared, {0})`
  // via `from_slot0` when tracing `ctx`.
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[] parameter(0)
  ROOT r = f32[] copy(p0)
}

ENTRY main {
  p0 = f32[] parameter(0)
  zero = s32[] constant(0)
  start = ((f32[]), f32[], s32[]) async-start(p0), calls=async_comp
  start_ops = (f32[]) get-tuple-element(start), index=0
  shared = ((f32[]), f32[]) tuple(start_ops, p0)
  from_slot0 = (f32[]) get-tuple-element(shared), index=0
  from_slot1 = f32[] get-tuple-element(shared), index=1
  ctx = ((f32[]), f32[], s32[]) tuple(from_slot0, from_slot1, zero)
  ROOT done = f32[] async-done(ctx)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* start =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "start"));
  auto* done = Cast<HloAsyncInstruction>(FindInstruction(module.get(), "done"));
  EXPECT_EQ(done->async_chain_start(), start);
}

TEST_F(HloInstructionTest, AsyncChainStartTerminatesOnMalformedCyclicWhile) {
  // Guards the IsValidReverseShapeIndex termination bound against unbounded
  // LIFO ShapeIndex growth under `(instr, ShapeIndex)` memoization on
  // unverified cyclic while bodies with mismatched tuple depths.
  constexpr absl::string_view kHlo = R"(
HloModule test

body {
  p = ((f32[])) parameter(0)
  g = (f32[]) get-tuple-element(p), index=0
  done = f32[] call-done(g)
  ROOT r = (f32[]) get-tuple-element(p), index=0
}

cond {
  p = ((f32[])) parameter(0)
  ROOT c = pred[] constant(false)
}

ENTRY main {
  init = ((f32[])) parameter(0)
  ROOT w = ((f32[])) while(init), condition=cond, body=body
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  auto* done = Cast<HloAsyncInstruction>(FindInstruction(module.get(), "done"));
  EXPECT_EQ(done->async_chain_start(), nullptr);
}

TEST_F(HloInstructionTest,
       AsyncChainStartAndWrappedComputationTerminateOnRotatingWhileCycle) {
  // With explicit `calls=`, HloVerifier accepts a rotating `while` body whose
  // `async-update` traces back to itself because `IsCarriedAcrossWhileLoop` is
  // true. `async_chain_start()` must detect the cycle and return nullptr.
  constexpr absl::string_view kWithCallsHlo = R"(
HloModule test

async_comp {
  p0 = f32[2,4] parameter(0)
  ROOT r = f32[2,4] copy(p0)
}

body {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=0
  slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=1
  i = s32[] get-tuple-element(p), index=2
  u0 = ((f32[2,4]), f32[2,4], s32[]) async-update(slot0), calls=async_comp
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  ROOT t = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(slot1, u0, next_i)
}

cond {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=2
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  dummy0 = ((f32[2,4]), f32[2,4], s32[]) parameter(0)
  dummy1 = ((f32[2,4]), f32[2,4], s32[]) parameter(1)
  zero = s32[] constant(0)
  init = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(dummy0, dummy1, zero)
  w = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) while(init), condition=cond, body=body
  ROOT epi_slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(w), index=0
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> with_calls_module,
                       ParseAndReturnVerifiedModule(kWithCallsHlo));
  auto* u0_with_calls =
      Cast<HloAsyncInstruction>(FindInstruction(with_calls_module.get(), "u0"));
  EXPECT_EQ(u0_with_calls->async_chain_start(), nullptr);
  EXPECT_EQ(u0_with_calls->async_wrapped_computation(),
            with_calls_module->GetComputationWithName("async_comp"));
  EXPECT_THAT(u0_with_calls->GetAsyncChain(), IsEmpty());

  // Without `calls=`, `async_wrapped_computation()` walks upstream producers
  // and must return nullptr instead of hanging (causing HloVerifier to reject).
  constexpr absl::string_view kNoCallsSelfLoopHlo = R"(
HloModule test

body {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=0
  slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=1
  i = s32[] get-tuple-element(p), index=2
  u0 = ((f32[2,4]), f32[2,4], s32[]) call-update(slot0)
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  ROOT t = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(slot1, u0, next_i)
}

cond {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=2
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  dummy0 = ((f32[2,4]), f32[2,4], s32[]) parameter(0)
  dummy1 = ((f32[2,4]), f32[2,4], s32[]) parameter(1)
  zero = s32[] constant(0)
  init = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(dummy0, dummy1, zero)
  w = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) while(init), condition=cond, body=body
  ROOT epi_slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(w), index=0
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> no_calls_module,
                       ParseAndReturnUnverifiedModule(kNoCallsSelfLoopHlo));
  auto* u0_no_calls =
      Cast<HloAsyncInstruction>(FindInstruction(no_calls_module.get(), "u0"));
  ASSERT_THAT(u0_no_calls->called_computations(), IsEmpty());
  EXPECT_EQ(u0_no_calls->async_chain_start(), nullptr);
  EXPECT_EQ(u0_no_calls->async_wrapped_computation(), nullptr);
  EXPECT_THAT(verifier().Run(no_calls_module.get()),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("wrapped async computation")));

  // Two-update rotating cycle (`upd0 -> upd1 -> upd0`) with a downstream
  // `call-done` lasso exercises the `visited` set guard (not just
  // `producer == this`).
  constexpr absl::string_view kNoCallsTwoCycleHlo = R"(
HloModule test

body {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=0
  slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=1
  i = s32[] get-tuple-element(p), index=2
  upd0 = ((f32[2,4]), f32[2,4], s32[]) call-update(slot0)
  upd1 = ((f32[2,4]), f32[2,4], s32[]) call-update(slot1)
  done = f32[2,4] call-done(upd0)
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  ROOT t = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(upd1, upd0, next_i)
}

cond {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=2
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  dummy0 = ((f32[2,4]), f32[2,4], s32[]) parameter(0)
  dummy1 = ((f32[2,4]), f32[2,4], s32[]) parameter(1)
  zero = s32[] constant(0)
  init = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(dummy0, dummy1, zero)
  w = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) while(init), condition=cond, body=body
  ROOT epi_slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(w), index=0
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> two_cycle_module,
                       ParseAndReturnUnverifiedModule(kNoCallsTwoCycleHlo));
  auto* cycle_upd0 = Cast<HloAsyncInstruction>(
      FindInstruction(two_cycle_module.get(), "upd0"));
  auto* cycle_done = Cast<HloAsyncInstruction>(
      FindInstruction(two_cycle_module.get(), "done"));
  ASSERT_THAT(cycle_upd0->called_computations(), IsEmpty());
  EXPECT_EQ(cycle_upd0->async_chain_start(), nullptr);
  EXPECT_EQ(cycle_upd0->async_wrapped_computation(), nullptr);
  EXPECT_EQ(cycle_done->async_chain_start(), nullptr);
  EXPECT_EQ(cycle_done->async_wrapped_computation(), nullptr);
}

TEST_F(HloInstructionTest, AsyncPredicates) {
  const char* const kHlo = R"(
HloModule async_predicates_test

async_comp {
  p0 = f32[2,4] parameter(0)
  p1 = f32[2,4] parameter(1)
  ROOT add = f32[2,4] add(p0, p1)
}

ENTRY main {
  p0 = f32[2,4] parameter(0)
  p1 = f32[2,4] parameter(1)
  start = ((f32[2,4]), (), s32[]) call-start(p0), to_apply=async_comp
  update = ((f32[2,4], f32[2,4]), f32[2,4], ()) call-update(start, p1)
  done = f32[2,4] call-done(update)
  ag_start = (f32[2,4], f32[4,4]) all-gather-start(p0), dimensions={0}
  ag_done = f32[4,4] all-gather-done(ag_start)
  ROOT non_async = f32[2,4] copy(p0)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* update = FindInstruction(module.get(), "update");
  HloInstruction* done = FindInstruction(module.get(), "done");
  HloInstruction* ag_start = FindInstruction(module.get(), "ag_start");
  HloInstruction* ag_done = FindInstruction(module.get(), "ag_done");
  HloInstruction* non_async = FindInstruction(module.get(), "non_async");

  struct ExpectedPredicates {
    bool is_producer;
    bool is_start;
    bool is_done;
    bool is_consumer;
  };

  const std::vector<std::pair<const HloInstruction*, ExpectedPredicates>>
      tests = {
          {start,
           {/*is_producer=*/true, /*is_start=*/true, /*is_done=*/false,
            /*is_consumer=*/false}},
          {update,
           {/*is_producer=*/true, /*is_start=*/false, /*is_done=*/false,
            /*is_consumer=*/true}},
          {done,
           {/*is_producer=*/false, /*is_start=*/false, /*is_done=*/true,
            /*is_consumer=*/true}},
          {ag_start,
           {/*is_producer=*/true, /*is_start=*/true, /*is_done=*/false,
            /*is_consumer=*/false}},
          {ag_done,
           {/*is_producer=*/false, /*is_start=*/false, /*is_done=*/true,
            /*is_consumer=*/true}},
          {non_async,
           {/*is_producer=*/false, /*is_start=*/false, /*is_done=*/false,
            /*is_consumer=*/false}},
      };

  for (const auto& [instr, expected] : tests) {
    EXPECT_EQ(instr->IsAsyncProducer(), expected.is_producer)
        << instr->ToString();
    EXPECT_EQ(instr->IsAsyncStart(), expected.is_start) << instr->ToString();
    EXPECT_EQ(instr->IsAsyncDone(), expected.is_done) << instr->ToString();
    EXPECT_EQ(instr->IsAsyncConsumer(), expected.is_consumer)
        << instr->ToString();
  }
}

TEST_F(HloInstructionTest, CompareProtoRoundTripWithOrder) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  Shape shape = ShapeUtil::MakeShape(F32, {4});
  HloInstruction* p0 =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "p0"));
  HloInstruction* p1 =
      builder.AddInstruction(HloInstruction::CreateParameter(1, shape, "p1"));
  HloInstruction* cmp = builder.AddInstruction(HloInstruction::CreateCompare(
      ShapeUtil::MakeShape(PRED, {4}), p0, p1, ComparisonDirection::kLt,
      ComparisonOrder::kTotal));
  module->AddEntryComputation(builder.Build());
  HloInstructionProto proto = cmp->ToProto();
  EXPECT_EQ(proto.comparison_direction(), "LT");
  EXPECT_EQ(proto.comparison_order(), "TOTAL");
  absl::flat_hash_map<int64_t, HloInstruction*> instruction_map;
  instruction_map[p0->unique_id()] = p0;
  instruction_map[p1->unique_id()] = p1;

  ASSERT_OK_AND_ASSIGN(auto clone,
                       HloInstruction::CreateFromProto(proto, instruction_map));
  EXPECT_EQ(clone->opcode(), HloOpcode::kCompare);
  const auto* compare_clone =
      static_cast<const HloCompareInstruction*>(clone.get());
  EXPECT_EQ(compare_clone->direction(), ComparisonDirection::kLt);
  EXPECT_EQ(compare_clone->order(), ComparisonOrder::kTotal);
}

TEST_F(HloInstructionTest, CreateFromProtoRejectsInvalidOriginalValueIndex) {
  constexpr absl::string_view kHloString = R"(
HloModule OriginalValueShapeIndex

ENTRY %main (p0: f32[], p1: f32[]) -> (f32[], f32[]) {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %tuple = (f32[], f32[]) tuple(%p0, %p1), origin={({"p0"}, {"p1"})}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));
  HloModuleProto proto = module->ToProto();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> roundtrip_module,
                       HloModule::CreateFromProto(proto, module->config()));
  EXPECT_NE(roundtrip_module->entry_computation()
                ->root_instruction()
                ->original_value(),
            nullptr);

  OriginalValueElementProto* element = nullptr;
  for (HloInstructionProto& instruction :
       *proto.mutable_computations(0)->mutable_instructions()) {
    if (instruction.has_original_value()) {
      element = instruction.mutable_original_value()->mutable_elements(0);
    }
  }
  ASSERT_NE(element, nullptr);
  ASSERT_EQ(element->shape_index_size(), 1);

  // The tuple has only two elements.
  element->set_shape_index(0, 2);
  EXPECT_THAT(
      HloModule::CreateFromProto(proto, module->config()),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("has shape index {2} that is invalid")));

  // The elements of the tuple are not tuples.
  element->set_shape_index(0, 0);
  element->add_shape_index(0);
  EXPECT_THAT(HloModule::CreateFromProto(proto, module->config()),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("has shape index {0,0} that is invalid")));
}

TEST_F(HloInstructionTest, CreateFromProtoRejectsInvalidDeviceList) {
  std::unique_ptr<HloInstruction> operand = HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2}), "operand");
  absl::flat_hash_map<int64_t, HloInstruction*> instruction_map = {
      {0, operand.get()}};

  HloInstructionProto proto;
  proto.set_opcode("all-gather");
  proto.set_name("ag");
  *proto.mutable_shape() = ShapeUtil::MakeShape(F32, {4}).ToProto();
  proto.add_operand_ids(0);
  proto.add_dimensions(0);

  IotaReplicaGroupListProto* iota_proto =
      proto.mutable_iota_collective_device_list();
  iota_proto->set_num_replica_groups(2);
  iota_proto->set_num_devices_per_group(2);
  iota_proto->add_iota_reshape_dims(3);
  iota_proto->add_iota_transpose_perm(0);
  EXPECT_THAT(HloInstruction::CreateFromProto(proto, instruction_map),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Product of iota reshape_dims")));

  proto.clear_iota_collective_device_list();
  MeshAxesReplicaGroupListProto* mesh_axes_proto =
      proto.mutable_mesh_axes_replica_group_list();
  auto* axis = mesh_axes_proto->mutable_mesh()->add_axes();
  axis->set_name("a");
  axis->set_size(2);
  mesh_axes_proto->add_axes()->set_mesh_axis_index(1);
  EXPECT_THAT(
      HloInstruction::CreateFromProto(proto, instruction_map),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Axis index must be less than number of axes")));
}

// Deserializes an in-place collective-permute proto with `operand_count`
// operands and the given flat `slice_sizes`, and returns the slice sizes of the
// resulting instruction. The buffer operands have shape `buffer_shape` and the
// start indices operands have shape `indices_shape`.
absl::StatusOr<std::vector<std::vector<int64_t>>>
InPlaceCollectivePermuteSliceSizesFromProto(
    const Shape& buffer_shape, const Shape& indices_shape,
    const std::vector<int64_t>& slice_sizes, int operand_count = 4) {
  const Shape operand_shapes[] = {buffer_shape, buffer_shape, indices_shape,
                                  indices_shape};
  HloInstructionProto proto;
  proto.set_opcode("collective-permute");
  proto.set_name("permute");
  *proto.mutable_shape() = buffer_shape.ToProto();
  std::vector<std::unique_ptr<HloInstruction>> operands;
  absl::flat_hash_map<int64_t, HloInstruction*> instruction_map;
  for (int i = 0; i < operand_count; ++i) {
    operands.push_back(
        HloInstruction::CreateParameter(i, operand_shapes[i], "operand"));
    instruction_map[i] = operands.back().get();
    proto.add_operand_ids(i);
  }
  for (int64_t slice_size : slice_sizes) {
    proto.add_dynamic_slice_sizes(slice_size);
  }
  absl::StatusOr<std::unique_ptr<HloInstruction>> permute =
      HloInstruction::CreateFromProto(proto, instruction_map);
  if (!permute.ok()) {
    return permute.status();
  }
  return (*permute)->dynamic_slice_sizes_list();
}

TEST_F(HloInstructionTest, InPlaceCollectivePermuteFromProto) {
  const Shape buffer = ShapeUtil::MakeShape(F32, {8, 8});
  const Shape buffers = ShapeUtil::MakeTupleShape({buffer, buffer});
  const Shape index = ShapeUtil::MakeShape(S32, {});
  const Shape indices = ShapeUtil::MakeTupleShape({index, index});
  const Shape two_indices = ShapeUtil::MakeTupleShape({indices, indices});

  // One buffer with one slice.
  EXPECT_THAT(
      InPlaceCollectivePermuteSliceSizesFromProto(buffer, indices, {1, 2}),
      IsOkAndHolds(ElementsAre(ElementsAre(1, 2))));

  // One buffer with two slices.
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(buffer, two_indices,
                                                          {1, 2, 3, 4}),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 2), ElementsAre(3, 4))));

  // Two buffers with one slice each.
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(buffers, two_indices,
                                                          {1, 2, 3, 4}),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 2), ElementsAre(3, 4))));

  // Two buffers with two slices each.
  EXPECT_THAT(
      InPlaceCollectivePermuteSliceSizesFromProto(
          buffers, ShapeUtil::MakeTupleShape({two_indices, two_indices}),
          {1, 2, 3, 4, 5, 6, 7, 8}),
      IsOkAndHolds(ElementsAre(ElementsAre(1, 2), ElementsAre(3, 4),
                               ElementsAre(5, 6), ElementsAre(7, 8))));
}

TEST_F(HloInstructionTest, MalformedInPlaceCollectivePermuteFromProto) {
  const Shape buffer = ShapeUtil::MakeShape(F32, {8, 8});
  const Shape buffers = ShapeUtil::MakeTupleShape({buffer, buffer});
  const Shape index = ShapeUtil::MakeShape(S32, {});
  const Shape indices = ShapeUtil::MakeTupleShape({index, index});
  const Shape two_indices = ShapeUtil::MakeTupleShape({indices, indices});
  const Shape nil = ShapeUtil::MakeNil();
  const auto internal_error = [](absl::string_view message) {
    return StatusIs(absl::StatusCode::kInternal, HasSubstr(message));
  };

  // Too few operands.
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  buffer, indices, {1, 2}, /*operand_count=*/3),
              internal_error("should have 4 operands but sees 3"));

  // Fewer slice sizes than the operand shapes require.
  constexpr absl::string_view kTooFewSliceSizes =
      "proto_index < proto.dynamic_slice_sizes_size()";
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(buffer, indices, {1}),
              internal_error(kTooFewSliceSizes));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(buffer, two_indices,
                                                          {1, 2, 3}),
              internal_error(kTooFewSliceSizes));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  buffer, ShapeUtil::MakeTupleShape({nil, nil}), {1}),
              internal_error(kTooFewSliceSizes));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(buffers, two_indices,
                                                          {1, 2, 3}),
              internal_error(kTooFewSliceSizes));
  EXPECT_THAT(
      InPlaceCollectivePermuteSliceSizesFromProto(
          buffers, ShapeUtil::MakeTupleShape({two_indices, two_indices}),
          {1, 2, 3, 4, 5, 6, 7}),
      internal_error(kTooFewSliceSizes));

  // Start indices that are not non-empty tuples.
  constexpr absl::string_view kInvalidStartIndices = "invalid start indices";
  EXPECT_THAT(
      InPlaceCollectivePermuteSliceSizesFromProto(buffer, index, {1, 2}),
      internal_error(kInvalidStartIndices));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(buffer, nil, {1, 2}),
              internal_error(kInvalidStartIndices));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(buffers, indices,
                                                          {1, 2, 3, 4}),
              internal_error(kInvalidStartIndices));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  buffers, ShapeUtil::MakeTupleShape({nil, nil}), {1, 2, 3, 4}),
              internal_error(kInvalidStartIndices));

  // Start indices for fewer buffers than there are (both single-slice and
  // multi-slice).
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  buffers, ShapeUtil::MakeTupleShape({indices}), {1, 2, 3, 4}),
              internal_error(kInvalidStartIndices));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  buffers, ShapeUtil::MakeTupleShape({two_indices}),
                  {1, 2, 3, 4, 5, 6, 7, 8}),
              internal_error(kInvalidStartIndices));

  // Mismatched slice counts or nesting across buffers.
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  buffers,
                  ShapeUtil::MakeTupleShape(
                      {ShapeUtil::MakeTupleShape({indices}), two_indices}),
                  {1, 2, 3, 4, 5, 6}),
              internal_error(kInvalidStartIndices));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  buffers,
                  ShapeUtil::MakeTupleShape(
                      {two_indices, ShapeUtil::MakeTupleShape({indices})}),
                  {1, 2, 3, 4, 5, 6}),
              internal_error(kInvalidStartIndices));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  buffers, ShapeUtil::MakeTupleShape({indices, two_indices}),
                  {1, 2, 3, 4, 5, 6}),
              internal_error(kInvalidStartIndices));

  // Surplus dynamic_slice_sizes entries.
  EXPECT_THAT(
      InPlaceCollectivePermuteSliceSizesFromProto(buffer, indices, {1, 2, 3}),
      internal_error("invalid dynamic slice sizes"));

  // Buffers that are not arrays.
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  ShapeUtil::MakeTokenShape(), indices, {1, 2}),
              internal_error("invalid input buffer"));
  EXPECT_THAT(InPlaceCollectivePermuteSliceSizesFromProto(
                  ShapeUtil::MakeTupleShape({buffers}),
                  ShapeUtil::MakeTupleShape({indices}), {1, 2}),
              internal_error("invalid input buffers"));
}

TEST_F(HloInstructionTest,
       AsyncUpdatePreservesOutputToOperandAliasingRoundTrip) {
  constexpr absl::string_view kHloString = R"(
HloModule AsyncUpdateAliasing

%async_computation (param_0: f32[10]) -> f32[10] {
  %param_0 = f32[10] parameter(0)
  ROOT %neg = f32[10] negate(%param_0)
}

ENTRY %main (p0: f32[10]) -> f32[10] {
  %p0 = f32[10] parameter(0)
  %async-start = ((f32[10]), f32[10], u32[]) async-start(%p0), calls=%async_computation
  %async-update = ((f32[10]), f32[10], u32[]) async-update(%async-start), output_to_operand_aliasing={{2}: (0, {2})}
  ROOT %async-done = f32[10] async-done(%async-update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  HloInstruction* async_update =
      module->entry_computation()->root_instruction()->mutable_operand(0);
  ASSERT_EQ(async_update->opcode(), HloOpcode::kAsyncUpdate);
  ASSERT_FALSE(async_update->output_operand_aliasing().empty());

  HloModuleProto proto = module->ToProto();
  ASSERT_OK_AND_ASSIGN(auto roundtrip_module,
                       HloModule::CreateFromProto(proto, module->config()));
  HloInstruction* roundtrip_async_update = roundtrip_module->entry_computation()
                                               ->root_instruction()
                                               ->mutable_operand(0);
  ASSERT_EQ(roundtrip_async_update->opcode(), HloOpcode::kAsyncUpdate);
  EXPECT_EQ(roundtrip_async_update->output_operand_aliasing(),
            async_update->output_operand_aliasing());
}

TEST_F(HloInstructionTest,
       CreateFromProtoPreservesCalledComputationForAsyncUpdateAndDone) {
  constexpr absl::string_view kHloString = R"hlo(
HloModule CrossBoundaryAsyncRoundTrip

%async_computation (param_0: f32[10]) -> f32[10] {
  %param_0 = f32[10] parameter(0)
  ROOT %neg = f32[10] negate(%param_0)
}, execution_thread="custom_thread"

ENTRY %main (ctx0: ((f32[10]), f32[10], u32[]), ctx1: ((f32[10]), f32[10], u32[]), p: f32[10]) -> (((f32[10]), f32[10], u32[]), f32[10], f32[10]) {
  %ctx0 = ((f32[10]), f32[10], u32[]) parameter(0)
  %ctx1 = ((f32[10]), f32[10], u32[]) parameter(1)
  %p = f32[10] parameter(2)
  %cross_update = ((f32[10]), f32[10], u32[]) async-update(%ctx0), calls=%async_computation
  %cross_done = f32[10] async-done(%ctx1), calls=%async_computation
  %same_start = ((f32[10]), f32[10], u32[]) async-start(%p), calls=%async_computation, async_execution_thread="custom_thread"
  %same_update = ((f32[10]), f32[10], u32[]) async-update(%same_start)
  %same_done = f32[10] async-done(%same_update)
  ROOT %out = (((f32[10]), f32[10], u32[]), f32[10], f32[10]) tuple(%cross_update, %cross_done, %same_done)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloString));

  HloModuleProto proto = module->ToProto();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> roundtrip_module,
                       HloModule::CreateFromProto(proto, module->config()));

  const HloComputation* rt_async_comp =
      roundtrip_module->GetComputationWithName("async_computation");
  ASSERT_NE(rt_async_comp, nullptr);

  const HloInstruction* rt_cross_update =
      FindInstruction(roundtrip_module.get(), "cross_update");
  ASSERT_NE(rt_cross_update, nullptr);
  EXPECT_THAT(rt_cross_update->called_computations(),
              ElementsAre(rt_async_comp));
  EXPECT_EQ(rt_cross_update->async_wrapped_computation(), rt_async_comp);
  EXPECT_EQ(rt_cross_update->async_wrapped_opcode(), HloOpcode::kNegate);
  EXPECT_EQ(rt_cross_update->async_execution_thread(), "custom_thread");

  const HloInstruction* rt_cross_done =
      FindInstruction(roundtrip_module.get(), "cross_done");
  ASSERT_NE(rt_cross_done, nullptr);
  EXPECT_THAT(rt_cross_done->called_computations(), ElementsAre(rt_async_comp));
  EXPECT_EQ(rt_cross_done->async_wrapped_computation(), rt_async_comp);
  EXPECT_EQ(rt_cross_done->async_wrapped_opcode(), HloOpcode::kNegate);
  EXPECT_EQ(rt_cross_done->async_execution_thread(), "custom_thread");

  const HloInstruction* rt_same_update =
      FindInstruction(roundtrip_module.get(), "same_update");
  ASSERT_NE(rt_same_update, nullptr);
  EXPECT_THAT(rt_same_update->called_computations(), IsEmpty());
  EXPECT_EQ(rt_same_update->async_wrapped_computation(), rt_async_comp);

  const HloInstruction* rt_same_done =
      FindInstruction(roundtrip_module.get(), "same_done");
  ASSERT_NE(rt_same_done, nullptr);
  EXPECT_THAT(rt_same_done->called_computations(), IsEmpty());
  EXPECT_EQ(rt_same_done->async_wrapped_computation(), rt_async_comp);
}

TEST_F(HloInstructionTest,
       CreateFromProtoRejectsMultipleCalledComputationsForAsyncUpdateAndDone) {
  constexpr absl::string_view kHloString = R"hlo(
HloModule InvalidAsyncCalledComputations

%async_computation (param_0: f32[10]) -> f32[10] {
  %param_0 = f32[10] parameter(0)
  ROOT %neg = f32[10] negate(%param_0)
}

ENTRY %main (ctx0: ((f32[10]), f32[10], u32[]), ctx1: ((f32[10]), f32[10], u32[])) -> (((f32[10]), f32[10], u32[]), f32[10]) {
  %ctx0 = ((f32[10]), f32[10], u32[]) parameter(0)
  %ctx1 = ((f32[10]), f32[10], u32[]) parameter(1)
  %cross_update = ((f32[10]), f32[10], u32[]) async-update(%ctx0), calls=%async_computation
  %cross_done = f32[10] async-done(%ctx1), calls=%async_computation
  ROOT %out = (((f32[10]), f32[10], u32[]), f32[10]) tuple(%cross_update, %cross_done)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloString));

  for (absl::string_view target_name : {"cross_update", "cross_done"}) {
    HloModuleProto proto = module->ToProto();
    bool mutated = false;
    for (auto& comp : *proto.mutable_computations()) {
      for (auto& inst : *comp.mutable_instructions()) {
        if (inst.name() == target_name) {
          ASSERT_EQ(inst.called_computation_ids_size(), 1);
          inst.add_called_computation_ids(inst.called_computation_ids(0));
          mutated = true;
        }
      }
    }
    ASSERT_TRUE(mutated);
    EXPECT_THAT(HloModule::CreateFromProto(proto, module->config()),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("at most one called computation")));
  }
}

TEST_F(HloInstructionTest,
       CreateFromProtoRejectsMalformedAsyncCalledComputationsWithoutCrashing) {
  constexpr absl::string_view kHloString = R"hlo(
HloModule MalformedAsyncCalledComputations

%async_computation (param_0: f32[10]) -> f32[10] {
  %param_0 = f32[10] parameter(0)
  ROOT %neg = f32[10] negate(%param_0)
}

ENTRY %main (ctx0: ((f32[10]), f32[10], u32[])) -> f32[10] {
  %ctx0 = ((f32[10]), f32[10], u32[]) parameter(0)
  %update0 = ((f32[10]), f32[10], u32[]) async-update(%ctx0), calls=%async_computation
  %update1 = ((f32[10]), f32[10], u32[]) async-update(%update0)
  ROOT %done = f32[10] async-done(%update1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloString));

  // Case 1: Upstream async-update has no wrapped computation, while a
  // downstream async-update or async-done explicitly attaches one.
  for (absl::string_view downstream_name : {"update1", "done"}) {
    HloModuleProto proto = module->ToProto();
    int64_t async_comp_id = -1;
    bool cleared_update0 = false;
    bool set_downstream = false;
    for (auto& comp : *proto.mutable_computations()) {
      for (auto& inst : *comp.mutable_instructions()) {
        if (inst.name() == "update0") {
          ASSERT_EQ(inst.called_computation_ids_size(), 1);
          async_comp_id = inst.called_computation_ids(0);
          inst.clear_called_computation_ids();
          cleared_update0 = true;
        }
      }
    }
    ASSERT_TRUE(cleared_update0);
    for (auto& comp : *proto.mutable_computations()) {
      for (auto& inst : *comp.mutable_instructions()) {
        if (inst.name() == downstream_name) {
          inst.add_called_computation_ids(async_comp_id);
          set_downstream = true;
        }
      }
    }
    ASSERT_TRUE(set_downstream);
    EXPECT_THAT(HloModule::CreateFromProto(proto, module->config()),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("should have nullptr")));
  }

  // Case 2: 64-bit called_computation_id whose lower 32 bits match an existing
  // computation ID must be rejected cleanly instead of throwing out_of_range.
  {
    HloModuleProto proto = module->ToProto();
    bool mutated = false;
    for (auto& comp : *proto.mutable_computations()) {
      for (auto& inst : *comp.mutable_instructions()) {
        if (inst.name() == "update0") {
          ASSERT_EQ(inst.called_computation_ids_size(), 1);
          int64_t valid_id = inst.called_computation_ids(0);
          inst.set_called_computation_ids(0, valid_id | (int64_t{1} << 32));
          mutated = true;
        }
      }
    }
    ASSERT_TRUE(mutated);
    EXPECT_THAT(HloModule::CreateFromProto(proto, module->config()),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("references invalid computation id")));
  }
}

TEST_F(HloInstructionTest, DefuseRelaysControlDependencies) {
  constexpr absl::string_view kHloString = R"(
HloModule DefuseControlDeps

%fused_comp (p: f32[8]) -> f32[8] {
  %p = f32[8] parameter(0)
  %cp = f32[8] copy(%p)
  ROOT %bc = f32[8] bitcast(%cp)
}

ENTRY %main (x: f32[8], y: f32[8]) -> f32[8] {
  %x = f32[8] parameter(0)
  %y = f32[8] parameter(1)
  %ctrl_pred = f32[8] negate(%y)
  %fus = f32[8] fusion(%x), kind=kLoop, calls=%fused_comp, control-predecessors={%ctrl_pred}
  ROOT %out = f32[8] add(%fus, %ctrl_pred), control-predecessors={%fus}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  HloComputation* entry = module->entry_computation();
  HloInstruction* ctrl_pred = entry->GetInstructionWithName("ctrl_pred");
  HloInstruction* fus = entry->GetInstructionWithName("fus");
  HloInstruction* out = entry->GetInstructionWithName("out");
  ASSERT_OK(fus->Defuse());
  HloInstruction* defused_root = out->mutable_operand(0);
  ASSERT_EQ(defused_root->opcode(), HloOpcode::kBitcast);
  HloInstruction* defused_copy = defused_root->mutable_operand(0);
  ASSERT_EQ(defused_copy->opcode(), HloOpcode::kCopy);
  EXPECT_THAT(defused_copy->control_predecessors(),
              ::testing::ElementsAre(ctrl_pred));
  EXPECT_THAT(out->control_predecessors(),
              ::testing::ElementsAre(defused_root));
}

TEST_F(HloInstructionTest, DefusePreservesControlDependencies) {
  constexpr absl::string_view kHlo = R"(
HloModule m

fused {
  p = f32[8,16] parameter(0)
  c = f32[8,16] copy(p)
  ROOT b = f32[128] bitcast(c)
}

ENTRY e {
  p0 = f32[8,16] parameter(0)
  before = f32[8,16] negate(p0)
  fus = f32[128] fusion(p0), kind=kLoop, calls=fused, control-predecessors={before}
  after = f32[8,16] exponential(p0), control-predecessors={fus}
  ROOT t = (f32[8,16], f32[128], f32[8,16]) tuple(before, fus, after)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fus = FindInstruction(module.get(), "fus");
  HloInstruction* before = FindInstruction(module.get(), "before");
  HloInstruction* after = FindInstruction(module.get(), "after");
  ASSERT_OK(fus->Defuse());

  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction* defused_root = root->mutable_operand(1);
  ASSERT_EQ(defused_root->opcode(), HloOpcode::kBitcast);
  HloInstruction* defused_copy = defused_root->mutable_operand(0);
  ASSERT_EQ(defused_copy->opcode(), HloOpcode::kCopy);
  EXPECT_THAT(before->control_successors(),
              ::testing::UnorderedElementsAre(defused_copy, defused_root));
  EXPECT_THAT(defused_root->control_successors(),
              ::testing::ElementsAre(after));
}

TEST_F(HloInstructionTest, NestedAsyncStartPreservesExecutionThread) {
  constexpr absl::string_view kHloString = R"(
HloModule NestedAsyncThreads

%inner_comp (p0: f32[8]) -> f32[8] {
  %p0 = f32[8] parameter(0)
  ROOT %neg = f32[8] negate(%p0)
}, execution_thread="inner_thread"

%fused_comp (fp0: f32[8]) -> f32[8] {
  %fp0 = f32[8] parameter(0)
  %inner_start = ((f32[8]), f32[8]) call-start(%fp0),
    to_apply=%inner_comp, async_execution_thread="inner_thread"
  %inner_done = f32[8] call-done(%inner_start)
  ROOT %add = f32[8] add(%fp0, %inner_done)
}

%outer_async_comp (ap0: f32[8]) -> f32[8] {
  %ap0 = f32[8] parameter(0)
  ROOT %fus = f32[8] fusion(%ap0), kind=kCustom, calls=%fused_comp
}

ENTRY %main (x: f32[8]) -> f32[8] {
  %x = f32[8] parameter(0)
  %outer_start = ((f32[8]), f32[8]) async-start(%x), calls=%outer_async_comp
  ROOT %outer_done = f32[8] async-done(%outer_start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));

  auto verify_threads = [](const HloModule& m) {
    const HloInstruction* outer_done =
        m.entry_computation()->root_instruction();
    const HloInstruction* outer_start = outer_done->operand(0);
    EXPECT_EQ(outer_start->async_execution_thread(),
              HloInstruction::kMainExecutionThread);
    EXPECT_EQ(outer_start->async_wrapped_computation()->execution_thread(),
              HloInstruction::kMainExecutionThread);

    const HloInstruction* fus = outer_start->async_wrapped_instruction();
    const HloComputation* fused_comp = fus->fused_instructions_computation();
    EXPECT_EQ(fused_comp->execution_thread(),
              HloInstruction::kMainExecutionThread);

    const HloInstruction* inner_done =
        fused_comp->root_instruction()->operand(1);
    const HloInstruction* inner_start = inner_done->operand(0);
    EXPECT_EQ(inner_start->async_execution_thread(), "inner_thread");
    EXPECT_EQ(inner_done->async_execution_thread(), "inner_thread");
    EXPECT_EQ(inner_start->async_wrapped_computation()->execution_thread(),
              "inner_thread");
    EXPECT_EQ(inner_start->async_wrapped_instruction()
                  ->to_apply()
                  ->execution_thread(),
              "inner_thread");
  };

  verify_threads(*module);

  std::unique_ptr<HloModule> cloned = module->Clone();
  verify_threads(*cloned);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> roundtrip,
      HloModule::CreateFromProto(module->ToProto(), module->config()));
  verify_threads(*roundtrip);

  HloInstruction* cloned_fus = cloned->entry_computation()
                                   ->root_instruction()
                                   ->mutable_operand(0)
                                   ->async_wrapped_instruction();
  Cast<HloCallableInstruction>(cloned_fus)
      ->RecursivelySetComputationsThreadName("parallel");
  EXPECT_EQ(cloned_fus->fused_instructions_computation()->execution_thread(),
            "parallel");
  const HloInstruction* cloned_inner_start =
      cloned_fus->fused_instructions_computation()
          ->root_instruction()
          ->operand(1)
          ->operand(0);
  EXPECT_EQ(cloned_inner_start->async_execution_thread(), "inner_thread");
  EXPECT_EQ(cloned_inner_start->async_wrapped_computation()->execution_thread(),
            "inner_thread");

  HloInstruction* outer_done = module->entry_computation()->root_instruction();
  HloInstruction* outer_start = outer_done->mutable_operand(0);
  outer_start->set_async_execution_thread("parallel");
  outer_done->set_async_execution_thread("parallel");
  EXPECT_EQ(outer_start->async_wrapped_instruction()
                ->fused_instructions_computation()
                ->execution_thread(),
            "parallel");
  const HloInstruction* inner_start = outer_start->async_wrapped_instruction()
                                          ->fused_instructions_computation()
                                          ->root_instruction()
                                          ->operand(1)
                                          ->operand(0);
  EXPECT_EQ(inner_start->async_execution_thread(), "inner_thread");
  EXPECT_EQ(inner_start->async_wrapped_computation()->execution_thread(),
            "inner_thread");
}

TEST_F(HloInstructionTest, ReplaceAllUsesWithDifferentShapeAllUsers) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p0 = f32[4] parameter(0)
  p1 = f32[2,2] parameter(1)
  n0 = f32[4] negate(p0)
  n1 = f32[4] negate(p0)
  n2 = f32[4] negate(p0)
  n3 = f32[4] negate(p0)
  n4 = f32[4] negate(p0)
  ROOT t = (f32[4], f32[4], f32[4], f32[4], f32[4]) tuple(n0, n1, n2, n3, n4)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  HloComputation* entry = module->entry_computation();
  HloInstruction* p0 = entry->parameter_instruction(0);
  HloInstruction* p1 = entry->parameter_instruction(1);
  HloInstruction* n0 = FindInstruction(module.get(), "n0");
  HloInstruction* n1 = FindInstruction(module.get(), "n1");
  HloInstruction* n2 = FindInstruction(module.get(), "n2");
  HloInstruction* n3 = FindInstruction(module.get(), "n3");
  HloInstruction* n4 = FindInstruction(module.get(), "n4");
  const std::vector<HloInstruction*> all_users = {n0, n1, n2, n3, n4};

  ASSERT_OK(p0->ReplaceAllUsesWithDifferentShape(p1));
  EXPECT_THAT(p0->users(), IsEmpty());
  EXPECT_THAT(p1->users(), UnorderedElementsAre(n0, n1, n2, n3, n4));
  EXPECT_THAT(all_users,
              Each(Property(&HloInstruction::operands, ElementsAre(p1))));
}

TEST_F(HloInstructionTest, ReplaceAllUsesWithDifferentShapeSpanSubsetOfUsers) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p0 = f32[4] parameter(0)
  p1 = f32[2,2] parameter(1)
  n0 = f32[4] negate(p0)
  n1 = f32[4] negate(p0)
  n2 = f32[4] negate(p0)
  n3 = f32[4] negate(p0)
  n4 = f32[4] negate(p0)
  ROOT t = (f32[4], f32[4], f32[4], f32[4], f32[4]) tuple(n0, n1, n2, n3, n4)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  HloComputation* entry = module->entry_computation();
  HloInstruction* p0 = entry->parameter_instruction(0);
  HloInstruction* p1 = entry->parameter_instruction(1);
  HloInstruction* n0 = FindInstruction(module.get(), "n0");
  HloInstruction* n1 = FindInstruction(module.get(), "n1");
  HloInstruction* n2 = FindInstruction(module.get(), "n2");
  HloInstruction* n3 = FindInstruction(module.get(), "n3");
  HloInstruction* n4 = FindInstruction(module.get(), "n4");

  ASSERT_OK(p0->ReplaceAllUsesWithDifferentShape({n0, n1}, p1));
  EXPECT_THAT(p0->users(), UnorderedElementsAre(n2, n3, n4));
  EXPECT_THAT(p1->users(), UnorderedElementsAre(n0, n1));
  EXPECT_THAT(std::vector<HloInstruction*>({n0, n1}),
              Each(Property(&HloInstruction::operands, ElementsAre(p1))));
  EXPECT_THAT(std::vector<HloInstruction*>({n2, n3, n4}),
              Each(Property(&HloInstruction::operands, ElementsAre(p0))));
}

TEST_F(HloInstructionTest, ReplaceAllUsesWithDifferentShapeSpanManyUsers) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p0 = f32[4] parameter(0)
  p1 = f32[2,2] parameter(1)
  n0 = f32[4] negate(p0)
  n1 = f32[4] negate(p0)
  n2 = f32[4] negate(p0)
  n3 = f32[4] negate(p0)
  n4 = f32[4] negate(p0)
  ROOT t = (f32[4], f32[4], f32[4], f32[4], f32[4]) tuple(n0, n1, n2, n3, n4)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  HloComputation* entry = module->entry_computation();
  HloInstruction* p0 = entry->parameter_instruction(0);
  HloInstruction* p1 = entry->parameter_instruction(1);
  HloInstruction* n0 = FindInstruction(module.get(), "n0");
  HloInstruction* n1 = FindInstruction(module.get(), "n1");
  HloInstruction* n2 = FindInstruction(module.get(), "n2");
  HloInstruction* n3 = FindInstruction(module.get(), "n3");
  HloInstruction* n4 = FindInstruction(module.get(), "n4");
  const std::vector<HloInstruction*> all_users = {n0, n1, n2, n3, n4};

  ASSERT_OK(p0->ReplaceAllUsesWithDifferentShape(p0->users(), p1));
  EXPECT_THAT(p0->users(), IsEmpty());
  EXPECT_THAT(p1->users(), UnorderedElementsAre(n0, n1, n2, n3, n4));
  EXPECT_THAT(all_users,
              Each(Property(&HloInstruction::operands, ElementsAre(p1))));
}

TEST_F(HloInstructionTest, DefuseMultiOperandFusion) {
  constexpr absl::string_view kHlo = R"(
HloModule m

fused_comp {
  fp0 = f32[4] parameter(0)
  fp1 = f32[4] parameter(1)
  fp2 = f32[4] parameter(2)
  fadd = f32[4] add(fp0, fp1)
  ftup = (f32[4], f32[4], f32[4]) tuple(fadd, fp1, fp2)
  fgte = f32[4] get-tuple-element(ftup), index=2
  ROOT froot = ((f32[4], f32[4], f32[4]), f32[4]) tuple(ftup, fgte)
}

ENTRY e {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  p2 = f32[4] parameter(2)
  ROOT fus = ((f32[4], f32[4], f32[4]), f32[4]) fusion(p0, p1, p2), kind=kLoop, calls=fused_comp
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloComputation* entry = module->entry_computation();
  HloInstruction* p0 = entry->parameter_instruction(0);
  HloInstruction* p1 = entry->parameter_instruction(1);
  HloInstruction* p2 = entry->parameter_instruction(2);
  HloInstruction* fus = entry->root_instruction();

  ASSERT_OK(fus->Defuse());

  HloInstruction* defused_root = entry->root_instruction();
  ASSERT_EQ(defused_root->opcode(), HloOpcode::kTuple);
  ASSERT_EQ(defused_root->operand_count(), 2);

  const HloInstruction* defused_ftup = defused_root->operand(0);
  const HloInstruction* defused_fgte = defused_root->operand(1);
  ASSERT_EQ(defused_ftup->opcode(), HloOpcode::kTuple);
  ASSERT_EQ(defused_fgte->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_THAT(defused_fgte->operands(), ::testing::ElementsAre(defused_ftup));

  ASSERT_EQ(defused_ftup->operand_count(), 3);
  const HloInstruction* defused_fadd = defused_ftup->operand(0);
  EXPECT_EQ(defused_fadd->opcode(), HloOpcode::kAdd);
  EXPECT_THAT(defused_fadd->operands(), ::testing::ElementsAre(p0, p1));
  EXPECT_THAT(defused_ftup->operands(),
              ::testing::ElementsAre(defused_fadd, p1, p2));
}

TEST_F(HloInstructionTest, FuseInstructionRemovesDuplicateOperandSlots) {
  constexpr absl::string_view kHlo = R"(
HloModule m

fused_comp {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  p2 = f32[8] parameter(2)
  sum = f32[8] add(p0, p1)
  ROOT out = f32[8] multiply(sum, p2)
}

ENTRY e {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  neg = f32[8] negate(p0)
  ROOT fusion = f32[8] fusion(neg, neg, p1), kind=kLoop, calls=fused_comp
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloComputation* entry = module->entry_computation();
  HloInstruction* neg = FindInstruction(module.get(), "neg");
  HloInstruction* fusion = entry->root_instruction();

  fusion->FuseInstruction(neg);
  ASSERT_OK(entry->RemoveInstruction(neg));

  EXPECT_THAT(fusion->operands(), ElementsAre(entry->parameter_instruction(1),
                                              entry->parameter_instruction(0)));
  const HloInstruction* root = fusion->fused_expression_root();
  EXPECT_EQ(root->operand(1), fusion->fused_parameter(0));
  EXPECT_EQ(root->operand(0)->operand(0), root->operand(0)->operand(1));
  EXPECT_EQ(root->operand(0)->operand(0)->opcode(), HloOpcode::kNegate);
}
}  // namespace
}  // namespace xla
