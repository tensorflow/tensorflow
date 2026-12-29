/* Copyright 2018 The OpenXLA Authors.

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
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::ElementsAre;
using ::testing::Optional;
using ::testing::UnorderedElementsAre;

absl::StatusOr<se::DeviceDescription> MakeDeviceDescription() {
  ABSL_ASSIGN_OR_RETURN(stream_executor::DeviceDescription device_description,
                   stream_executor::DeviceDescription::FromProto(
                       stream_executor::GpuDeviceInfoProto{}));
  device_description.set_threads_per_warp(32);
  return device_description;
}

se::DeviceDescription B200WithCUDA129() {
  se::DeviceDescription result = TestGpuDeviceInfo::B200SXMDeviceInfo();
  result.set_compile_time_toolkit_version(
      stream_executor::SemanticVersion(12, 9, 0));
  return result;
}

se::DeviceDescription DeviceInfoForCc(int major, int minor,
                                      bool with_cuda_129) {
  se::DeviceDescription result = TestGpuDeviceInfo::B200SXMDeviceInfo(
      se::CudaComputeCapability(major, minor));
  result.set_compile_time_toolkit_version(with_cuda_129
                                              ? se::SemanticVersion(12, 9, 0)
                                              : se::SemanticVersion(12, 8, 0));
  return result;
}

se::DeviceDescription AMDMI300WithCUDA129() {
  se::DeviceDescription result = TestGpuDeviceInfo::AMDMI300DeviceInfo();
  result.set_compile_time_toolkit_version(se::SemanticVersion(12, 9, 0));
  return result;
}

class GpuFusibleTest : public HloHardwareIndependentTestBase {
 public:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(device_description_, MakeDeviceDescription());
    alias_info_ = std::make_unique<GpuAliasInfo>(device_description_);
  }

  DebugOptions GetDebugOptionsForTest() const override {
    auto debug_options = GetDebugOptionsFromFlags();
    debug_options.set_xla_gpu_experimental_max_unroll_factor(32);
    return debug_options;
  }

  bool IsReduceInputFusion(const HloInstruction& instr) const {
    return ::xla::gpu::IsReduceInputFusion(instr, device_description_);
  }

  bool IsInputFusibleReduction(const HloInstruction& instr) const {
    return ::xla::gpu::IsInputFusibleReduction(instr, device_description_);
  }

  FusionDecision IsProducerMultiOutputFusible(
      const HloInstruction& producer) const {
    return ::xla::gpu::IsProducerMultiOutputFusible(producer, alias_info_.get(),
                                                    device_description_);
  }

  bool IsFusibleAsMultiOutputFusionRoot(const HloInstruction& instr) const {
    return ::xla::gpu::IsFusibleAsMultiOutputFusionRoot(instr,
                                                        device_description_);
  }

  FusionDecision FusionHeroesAreCompatible(const HloInstruction* hero1,
                                           const HloInstruction* hero2) const {
    return ::xla::gpu::FusionHeroesAreCompatible(hero1, hero2,
                                                 device_description_);
  }

  FusionDecision ShapesCompatibleForMultiOutputFusion(
      const HloInstruction& instr1, const HloInstruction& instr2) const {
    return ::xla::gpu::ShapesCompatibleForMultiOutputFusion(
        instr1, instr2, device_description_);
  }

  const se::DeviceDescription& device_description() const {
    return device_description_;
  }

 private:
  se::DeviceDescription device_description_;
  std::unique_ptr<GpuAliasInfo> alias_info_;
};

const char kModulePrefix[] = R"(
    HloModule test_module
    scalar_add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    })";

TEST_F(GpuFusibleTest, IsPhysicallyTransposing_ElementwiseProducer) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY entry {
      p0 = f32[2,2,2]{2,1,0} parameter(0)
      c0 = f32[] constant(0)
      exp = f32[2,2,2]{2,1,0} exponential(p0)
      ROOT reduce = f32[2,2]{1,0} reduce(exp, c0), dimensions={2}, to_apply=scalar_add
    })"))
                    .value();
  SCOPED_TRACE(module->ToString());
  const HloInstruction* exp =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(exp->opcode(), HloOpcode::kExp);
  EXPECT_FALSE(IsPhysicallyTransposing(*exp));
}

TEST_F(GpuFusibleTest, IsPhysicallyTransposing_MixedLayoutProducer) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    mixed_input_layouts_computation {
      p0.1 = f16[128,1024,32,32]{1,3,2,0} parameter(0)
      p1.1 = f16[128,1024,32,32]{3,2,1,0} parameter(1)
      copy = f16[128,1024,32,32]{1,3,2,0} copy(p1.1)
      c0 = f16[] constant(0)
      broadcast = f16[128,1024,32,32]{1,3,2,0} broadcast(c0), dimensions={}
      greater-than = pred[128,1024,32,32]{1,3,2,0} compare(copy, broadcast), direction=GT
      ROOT root = f16[128,1024,32,32]{1,3,2,0} select(greater-than, p0.1, broadcast)
    }
    fused_reduce {
      p0.2 = f16[128,1024,32,32]{1,3,2,0} parameter(0)
      convert = f32[128,1024,32,32]{1,3,2,0} convert(p0.2)
      c0.2 = f32[] constant(0)
      ROOT reduce = f32[1024]{0} reduce(convert, c0.2), dimensions={0,2,3}, to_apply=scalar_add
    }
    ENTRY entry {
      p0 = f16[128,1024,32,32]{1,3,2,0} parameter(0)
      p1 = f16[128,1024,32,32]{3,2,1,0} parameter(1)
      loop_fusion = f16[128,1024,32,32]{1,3,2,0} fusion(p0, p1), kind=kLoop, calls=mixed_input_layouts_computation
      reduce_fusion = f32[1024]{0} fusion(loop_fusion), kind=kInput, calls=fused_reduce
      ROOT root = (f32[1024]{0}, f16[128,1024,32,32]{1,3,2,0}) tuple(reduce_fusion, loop_fusion)
    })"))
                    .value();
  SCOPED_TRACE(module->ToString());
  const HloInstruction* loop_fusion =
      module->entry_computation()->root_instruction()->operand(1);
  ASSERT_EQ(loop_fusion->fused_expression_root()->opcode(), HloOpcode::kSelect);
  EXPECT_TRUE(IsPhysicallyTransposing(*loop_fusion));
}

TEST_F(GpuFusibleTest,
       IsPhysicallyTransposing_MixedLayoutProducerWithTrivialDim) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    mixed_input_layouts_computation {
      p0.1 = f16[128,1,32,32]{1,3,2,0} parameter(0)
      p1.1 = f16[128,1,32,32]{3,2,1,0} parameter(1)
      bitcast = f16[128,1,32,32]{1,3,2,0} bitcast(p1.1)
      c0 = f16[] constant(0)
      broadcast = f16[128,1,32,32]{1,3,2,0} broadcast(c0), dimensions={}
      greater-than = pred[128,1,32,32]{1,3,2,0} compare(bitcast, broadcast), direction=GT
      ROOT root = f16[128,1,32,32]{1,3,2,0} select(greater-than, p0.1, broadcast)
    }
    fused_reduce {
      p0.2 = f16[128,1,32,32]{1,3,2,0} parameter(0)
      convert = f32[128,1,32,32]{1,3,2,0} convert(p0.2)
      c0.2 = f32[] constant(0)
      ROOT reduce = f32[1]{0} reduce(convert, c0.2), dimensions={0,2,3}, to_apply=scalar_add
    }
    ENTRY entry {
      p0 = f16[128,1,32,32]{1,3,2,0} parameter(0)
      p1 = f16[128,1,32,32]{3,2,1,0} parameter(1)
      loop_fusion = f16[128,1,32,32]{1,3,2,0} fusion(p0, p1), kind=kLoop, calls=mixed_input_layouts_computation
      reduce_fusion = f32[1]{0} fusion(loop_fusion), kind=kInput, calls=fused_reduce
      ROOT root = (f32[1]{0}, f16[128,1,32,32]{1,3,2,0}) tuple(reduce_fusion, loop_fusion)
    })"))
                    .value();
  SCOPED_TRACE(module->ToString());
  const HloInstruction* loop_fusion =
      module->entry_computation()->root_instruction()->operand(1);
  ASSERT_EQ(loop_fusion->fused_expression_root()->opcode(), HloOpcode::kSelect);
  EXPECT_FALSE(IsPhysicallyTransposing(*loop_fusion));
}

TEST_F(GpuFusibleTest, IsPhysicallyTransposing_CopyProducer) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduce {
      p0.1 = f32[128,1024,32,32]{1,3,2,0} parameter(0)
      c0.1 = f32[] constant(0)
      ROOT reduce = f32[1024]{0} reduce(p0.1, c0.1), dimensions={0,2,3}, to_apply=scalar_add
    }
    ENTRY entry {
      p0 = f16[128,1024,32,32]{3,2,1,0} parameter(0)
      copy = f32[128,1024,32,32]{1,3,2,0} copy(p0)
      ROOT reduce_fusion = f32[1024]{0} fusion(copy), kind=kInput, calls=fused_reduce
    })"))
                    .value();
  SCOPED_TRACE(module->ToString());
  const HloInstruction* copy =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(copy->opcode(), HloOpcode::kCopy);
  EXPECT_TRUE(IsPhysicallyTransposing(*copy));
}

TEST_F(GpuFusibleTest, IsPhysicallyTransposing_PhysicalTranspose) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduce {
      p0.1 = f32[1024,128,32,32]{3,2,1,0} parameter(0)
      c0.1 = f32[] constant(0)
      ROOT reduce = f32[1024]{0} reduce(p0.1, c0.1), dimensions={1,2,3}, to_apply=scalar_add
    }
    ENTRY entry {
      p0 = f16[128,1024,32,32]{3,2,1,0} parameter(0)
      copy = f32[1024,128,32,32]{3,2,1,0} transpose(p0), dimensions={1,0,2,3}
      ROOT reduce_fusion = f32[1024]{0} fusion(copy), kind=kInput, calls=fused_reduce
    })"))
                    .value();
  SCOPED_TRACE(module->ToString());
  const HloInstruction* transpose =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(transpose->opcode(), HloOpcode::kTranspose);
  EXPECT_TRUE(IsPhysicallyTransposing(*transpose));
}

TEST_F(GpuFusibleTest, IsPhysicallyTransposing_LayoutChangingFusionProducer) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    layout_changing_computation {
      p0.1 = f16[128,1024,32,32]{3,2,1,0} parameter(0)
      p1.1 = f16[128,1024,32,32]{3,2,1,0} parameter(1)
      c0 = f16[] constant(0)
      broadcast = f16[128,1024,32,32]{3,2,1,0} broadcast(c0), dimensions={}
      greater-than = pred[128,1024,32,32]{3,2,1,0} compare(p1.1, broadcast), direction=GT
      select = f16[128,1024,32,32]{3,2,1,0} select(greater-than, p0.1, broadcast)
      ROOT root = f16[128,1024,32,32]{1,3,2,0} copy(select)
    }
    fused_reduce {
      p0.2 = f16[128,1024,32,32]{1,3,2,0} parameter(0)
      convert = f32[128,1024,32,32]{1,3,2,0} convert(p0.2)
      c0.2 = f32[] constant(0)
      ROOT reduce = f32[1024]{0} reduce(convert, c0.2), dimensions={0,2,3}, to_apply=scalar_add
    }
    ENTRY entry {
      p0 = f16[128,1024,32,32]{3,2,1,0} parameter(0)
      p1 = f16[128,1024,32,32]{3,2,1,0} parameter(1)
      loop_fusion = f16[128,1024,32,32]{1,3,2,0} fusion(p0, p1), kind=kLoop, calls=layout_changing_computation
      ROOT reduce_fusion = f32[1024]{0} fusion(loop_fusion), kind=kInput, calls=fused_reduce
    })"))
                    .value();
  SCOPED_TRACE(module->ToString());
  const HloInstruction* loop_fusion =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(loop_fusion->fused_expression_root()->opcode(), HloOpcode::kCopy);
  EXPECT_TRUE(IsPhysicallyTransposing(*loop_fusion));
}

TEST_F(GpuFusibleTest,
       IsPhysicallyTransposing_ConsiderMaximumTrueRanksParamsOnly) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    broadcasting_computation {
      p0.1 = f32[128,1024,32,32]{1,3,2,0} parameter(0)
      p1.1 = f32[1,128,1,1]{3,2,1,0} parameter(1)
      reshape = f32[128]{0} reshape(p1.1)
      broadcast = f32[128,1024,32,32]{1,3,2,0} broadcast(reshape), dimensions={0}
      ROOT add = f32[128,1024,32,32]{1,3,2,0} add(p0.1, broadcast)
    }
    ENTRY entry {
      p0 = f32[128,1024,32,32]{1,3,2,0} parameter(0)
      p1 = f32[1,128,1,1]{3,2,1,0} parameter(1)
      loop_fusion = f32[128,1024,32,32]{1,3,2,0} fusion(p0, p1), kind=kLoop, calls=broadcasting_computation
      c0.2 = f32[] constant(0)
      ROOT reduce = f32[1024]{0} reduce(loop_fusion, c0.2), dimensions={0,2,3}, to_apply=scalar_add
    })"))
                    .value();
  SCOPED_TRACE(module->ToString());
  const HloInstruction* loop_fusion =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(loop_fusion->fused_expression_root()->opcode(), HloOpcode::kAdd);
  EXPECT_FALSE(IsPhysicallyTransposing(*loop_fusion));
}

TEST_F(GpuFusibleTest, TransposesMinorDimension) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY entry {
      default_layout = f32[10,20,30,40]{3,2,1,0} parameter(0)
      non_default_layout = f32[10,20,30,40]{1,2,3,0} parameter(1)

      transpose_minor_default = f32[10,20,40,30]{3,2,1,0} transpose(default_layout), dimensions={0,1,3,2}
      no_transpose_minor_default = f32[10,20,40,30]{2,3,1,0} transpose(default_layout), dimensions={0,1,3,2}
      transpose_major_default = f32[10,30,20,40]{3,2,1,0} transpose(default_layout), dimensions={0,2,1,3}

      transpose_minor_non_default = f32[10,30,20,40]{1,2,3,0} transpose(non_default_layout), dimensions={0,2,1,3}
      no_transpose_minor_non_default = f32[10,20,40,30]{1,2,0,3} transpose(non_default_layout), dimensions={0,1,3,2}
      transpose_major_non_default = f32[10,20,40,30]{1,2,3,0} transpose(non_default_layout), dimensions={0,1,3,2}

      ROOT r = tuple(transpose_minor_default, no_transpose_minor_default, transpose_major_default,
                     transpose_minor_non_default, no_transpose_minor_non_default, transpose_major_non_default)
    })"));

  auto* tuple = (*module)->entry_computation()->root_instruction();
  EXPECT_TRUE(TransposesMinorDimension(tuple->operand(0)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(1)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(2)));
  EXPECT_TRUE(TransposesMinorDimension(tuple->operand(3)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(4)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(5)));
}

TEST_F(GpuFusibleTest, TransposesMinorDimensionSkipTrivialDimensions) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY entry {
      default_layout = f32[10,20,1,1]{3,2,1,0} parameter(0)
      non_default_layout = f32[10,20,1,1]{1,2,3,0} parameter(1)

      // Only trivial dimensions are swapped.
      transpose_minor_default = f32[10,20,1,1]{3,2,1,0} transpose(default_layout), dimensions={0,1,3,2}
      // The first non-trivial dimension is still the same in input and output.
      transpose_nontrivial_minor_default = f32[10,1,20,1]{3,2,1,0} transpose(default_layout), dimensions={0,2,1,3}
      no_transpose_minor_default = f32[10,20,1,1]{2,3,1,0} transpose(default_layout), dimensions={0,1,3,2}
      // We swap the most major dimension with a trivial dimension.
      transpose_one_major_default = f32[1,20,10,1]{3,2,1,0} transpose(default_layout), dimensions={2,1,0,3}
      // The first two non-trivial dimensions are swapped.
      transpose_two_major_default = f32[20,10,1,1]{3,2,1,0} transpose(default_layout), dimensions={1,0,2,3}

      transpose_minor_non_default = f32[10,1,20,1]{1,2,3,0} transpose(non_default_layout), dimensions={0,2,1,3}
      no_transpose_minor_non_default = f32[10,20,1,1]{1,2,0,3} transpose(non_default_layout), dimensions={0,1,3,2}
      transpose_major_non_default = f32[10,20,1,1]{1,2,3,0} transpose(non_default_layout), dimensions={0,1,3,2}

      ROOT r = tuple(transpose_minor_default, transpose_nontrivial_minor_default, no_transpose_minor_default, transpose_one_major_default, transpose_two_major_default,
                     transpose_minor_non_default, no_transpose_minor_non_default, transpose_major_non_default)
    })"));

  auto* tuple = (*module)->entry_computation()->root_instruction();
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(0)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(1)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(2)));
  EXPECT_TRUE(TransposesMinorDimension(tuple->operand(3)));
  EXPECT_TRUE(TransposesMinorDimension(tuple->operand(4)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(5)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(6)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(7)));
}

TEST_F(GpuFusibleTest, CopyTransposesMinorDimension) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY entry {
      default_layout = f32[10,20,30,40]{3,2,1,0} parameter(0)
      non_default_layout = f32[10,20,30,40]{1,2,3,0} parameter(1)

      copy_transpose_minor_default = f32[10,20,30,40]{2,3,1,0} copy(default_layout)
      copy_no_transpose_minor_default = f32[10,20,30,40]{3,2,1,0} copy(default_layout)

      copy_transpose_minor_non_default = f32[10,20,30,40]{2,1,3,0} copy(non_default_layout)
      copy_no_transpose_minor_non_default = f32[10,20,30,40]{1,2,3,0} copy(non_default_layout)

      ROOT r = tuple(copy_transpose_minor_default, copy_no_transpose_minor_default,
                     copy_transpose_minor_non_default, copy_no_transpose_minor_non_default)
    })"));

  auto* tuple = (*module)->entry_computation()->root_instruction();
  EXPECT_TRUE(TransposesMinorDimension(tuple->operand(0)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(1)));
  EXPECT_TRUE(TransposesMinorDimension(tuple->operand(2)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(3)));
}

TEST_F(GpuFusibleTest, CopyTransposesMinorDimensionSkipTrivialDimensions) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY entry {
      default_layout = f32[10,20,1,1]{3,2,1,0} parameter(0)
      non_default_layout = f32[10,20,1,1]{1,2,3,0} parameter(1)

      copy_transpose_minor_default = f32[10,20,1,1]{2,3,1,0} copy(default_layout)
      copy_no_transpose_minor_default = f32[10,20,1,1]{3,2,1,0} copy(default_layout)

      copy_transpose_minor_non_default = f32[10,20,1,1]{2,0,3,1} copy(non_default_layout)
      copy_no_transpose_minor_non_default = f32[10,20,1,1]{1,2,3,0} copy(non_default_layout)

      ROOT r = tuple(copy_transpose_minor_default, copy_no_transpose_minor_default,
                     copy_transpose_minor_non_default, copy_no_transpose_minor_non_default)
    })"));

  auto* tuple = (*module)->entry_computation()->root_instruction();
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(0)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(1)));
  EXPECT_TRUE(TransposesMinorDimension(tuple->operand(2)));
  EXPECT_FALSE(TransposesMinorDimension(tuple->operand(3)));
}

TEST_F(GpuFusibleTest, IsReduceInputFusion_ReductionToVector) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY entry {
      c0 = f32[] parameter(0)
      p1 = f32[128,512,28,28]{3,2,1,0} parameter(1)
      // Reduction-to-vector lowered by IrEmitterUnnested.
      ROOT reduce = f32[512]{0} reduce(p1, c0), dimensions={0,2,3}, to_apply=scalar_add
    })"))
                    .value();
  SCOPED_TRACE(module->ToString());
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(reduce->opcode(), HloOpcode::kReduce);
  EXPECT_FALSE(IsReduceInputFusion(*reduce));
  EXPECT_TRUE(IsInputFusibleReduction(*reduce));
}

TEST_F(GpuFusibleTest, IsReduceInputFusion_ElementalReduction) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY entry {
      c0 = f32[] parameter(0)
      p1 = f32[8,512,5,16,1,1]{5,4,3,2,1,0} parameter(1)
      ROOT reduce = f32[512,5,1,1]{3,2,1,0} reduce(p1, c0), dimensions={3,0},
        to_apply=scalar_add
    })"))
                    .value();
  SCOPED_TRACE(module->ToString());
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(reduce->opcode(), HloOpcode::kReduce);
  EXPECT_FALSE(IsReduceInputFusion(*reduce));
  EXPECT_FALSE(IsInputFusibleReduction(*reduce));
}

TEST_F(GpuFusibleTest, IsReduceInputFusion_SingleOutputInputReduceFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduction {
      c0 = f32[] constant(0)
      p1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      ROOT reduce = f32[128,512]{1,0} reduce(p1, c0), dimensions={2,3}, to_apply=scalar_add
    }
    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      ROOT fusion = f32[128,512]{1,0} fusion(p0), kind=kInput, calls=fused_reduction
    })"))
                    .value();
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(reduce->opcode(), HloOpcode::kFusion);
  EXPECT_TRUE(IsReduceInputFusion(*reduce));
  EXPECT_TRUE(IsInputFusibleReduction(*reduce));
}

TEST_F(GpuFusibleTest, IsReduceInputFusion_SingleOutputLoopReduceFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduction {
      c0 = f32[] constant(0)
      p1 = f32[8,512,5,16,1,1]{5,4,3,2,1,0} parameter(0)
      ROOT reduce = f32[8,5,1,1]{3,2,1,0} reduce(p1, c0), dimensions={1,3}, to_apply=scalar_add
    }
    ENTRY entry {
      p0 = f32[8,512,5,16,1,1]{5,4,3,2,1,0} parameter(0)
      ROOT fusion = f32[8,5,1,1]{3,2,1,0} fusion(p0), kind=kLoop, calls=fused_reduction
    })"))
                    .value();
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(reduce->opcode(), HloOpcode::kFusion);
  EXPECT_FALSE(IsReduceInputFusion(*reduce));
  EXPECT_FALSE(IsInputFusibleReduction(*reduce));
}

TEST_F(GpuFusibleTest, IsReduceInputFusion_MultiOutputInputReduceFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduction {
      c0 = f32[] constant(0)
      p1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      reduce.0 = f32[128,512]{1,0} reduce(p1, c0), dimensions={2,3}, to_apply=scalar_add
      reduce.1 = f32[128,512]{1,0} reduce(p1, c0), dimensions={2,3}, to_apply=scalar_add
      ROOT root = (f32[128,512]{1,0}, f32[128,512]{1,0}) tuple(reduce.0, reduce.1)
    }
    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      ROOT fusion = (f32[128,512]{1,0}, f32[128,512]{1,0}) fusion(p0), kind=kInput, calls=fused_reduction
    })"))
                    .value();
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(reduce->opcode(), HloOpcode::kFusion);
  EXPECT_TRUE(IsReduceInputFusion(*reduce));
  EXPECT_TRUE(IsInputFusibleReduction(*reduce));
}

TEST_F(GpuFusibleTest,
       IsReduceInputFusion_MultiOutputInputReduceFusionWithExtraOutputs) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduction {
      c0 = f32[] constant(0)
      p1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      reduce = f32[128,512]{1,0} reduce(p1, c0), dimensions={2,3}, to_apply=scalar_add
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1, p1)
      ROOT root = (f32[128,512]{1,0}, f32[128,512,28,28]{3,2,1,0}) tuple(reduce, mul)
    }
    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      ROOT fusion = (f32[128,512]{1,0}, f32[128,512,28,28]{3,2,1,0}) fusion(p0), kind=kInput, calls=fused_reduction
    })"))
                    .value();
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(reduce->opcode(), HloOpcode::kFusion);
  EXPECT_TRUE(IsReduceInputFusion(*reduce));
  EXPECT_TRUE(IsInputFusibleReduction(*reduce));
}

TEST_F(GpuFusibleTest, IsReduceInputFusion_MultiOutputLoopReduceFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduction {
      c0 = f32[] constant(0)
      p1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      reduce.0 = f32[512,28]{1,0} reduce(p1, c0), dimensions={0,2}, to_apply=scalar_add
      reduce.1 = f32[512,28]{1,0} reduce(p1, c0), dimensions={0,2}, to_apply=scalar_add
      ROOT root = (f32[512,28]{1,0}, f32[512,28]{1,0}) tuple(reduce.0, reduce.1)
    }
    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      ROOT fusion = (f32[512,28]{1,0}, f32[512,28]{1,0}) fusion(p0), kind=kLoop, calls=fused_reduction
    })"))
                    .value();
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(reduce->opcode(), HloOpcode::kFusion);
  EXPECT_FALSE(IsReduceInputFusion(*reduce));
  EXPECT_FALSE(IsInputFusibleReduction(*reduce));
}

TEST_F(GpuFusibleTest,
       IsReduceInputFusion_MultiOutputLoopFusionReduceAndElementwiseOp) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduction {
      c0 = f32[] constant(0)
      p1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      reduce = f32[512,28]{1,0} reduce(p1, c0), dimensions={0,2}, to_apply=scalar_add
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1, p1)
      ROOT root = (f32[512,28]{1,0}, f32[128,512,28,28]{3,2,1,0}) tuple(reduce, mul)
    }
    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      ROOT fusion = (f32[512,28]{1,0}, f32[128,512,28,28]{3,2,1,0}) fusion(p0), kind=kLoop, calls=fused_reduction
    })"))
                    .value();
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(reduce->opcode(), HloOpcode::kFusion);
  EXPECT_FALSE(IsReduceInputFusion(*reduce));
  EXPECT_FALSE(IsInputFusibleReduction(*reduce));
}

TEST_F(GpuFusibleTest, CustomFusionIsNotFusibleAsConsumer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
triton_fusion {
  p = s32[20,3] parameter(0)
  ROOT neg = s32[20,3] negate(p)
}

ENTRY e {
  p = s32[20,3] parameter(0)
  ROOT r = s32[20,3] fusion(p), kind=kCustom, calls=triton_fusion
})"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsFusibleAsMultiOutputFusionRoot(*root));
}

TEST_F(GpuFusibleTest, CustomFusionIsNotMultiOutputFusibleAsProducer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
triton_fusion {
  p = s32[20,3] parameter(0)
  ROOT neg = s32[20,3] negate(p)
}

ENTRY e {
  p = s32[20,3] parameter(0)
  ROOT r = s32[20,3] fusion(p), kind=kCustom, calls=triton_fusion
})"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsProducerMultiOutputFusible(*root));
}

TEST_F(GpuFusibleTest, FusionHeroesAreCompatible_TransposeFusionCompatible) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation_1 {
      p0.1 = f32[64,32]{1,0} parameter(0)
      neg = f32[64,32]{1,0} negate(p0.1)
      ROOT transpose = f32[32,64]{1,0} transpose(neg), dimensions={1,0}
    }

    fused_computation_2 {
      p0.2 = f32[32,64]{1,0} parameter(0)
      neg = f32[32,64]{1,0} negate(p0.2)
      ROOT add = f32[32,64]{1,0} add(neg, neg)
    }

    ENTRY entry {
      p0 = f32[64,32]{1,0} parameter(0)
      fusion.1 = f32[32,64]{1,0} fusion(p0), kind=kLoop, calls=fused_computation_1
      ROOT fusion.2 = f32[32,64]{1,0} fusion(fusion.1), kind=kLoop, calls=fused_computation_2
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction();
  const HloInstruction* fusion_2 = fusion_1->operand(0);
  EXPECT_TRUE(FusionHeroesAreCompatible(fusion_1->fused_expression_root(),
                                        fusion_2->fused_expression_root()));
  EXPECT_TRUE(FusionHeroesAreCompatible(fusion_2->fused_expression_root(),
                                        fusion_1->fused_expression_root()));
}

TEST_F(GpuFusibleTest, FusionHeroesAreCompatible_TransposeFusionNotCompatible) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation_1 {
      p0.1 = f32[64,32]{1,0} parameter(0)
      neg = f32[64,32]{1,0} negate(p0.1)
      ROOT transpose = f32[32,64]{1,0} transpose(neg), dimensions={1,0}
    }

    fused_computation_2 {
      p0.2 = f32[32,64]{1,0} parameter(0)
      broadcast = f32[32,64,4]{2,1,0} broadcast(p0.2), dimensions={0,1}
      ROOT add = f32[32,64,4]{2,1,0} add(broadcast, broadcast)
    }

    ENTRY entry {
      p0 = f32[64,32]{1,0} parameter(0)
      fusion.1 = f32[32,64]{1,0} fusion(p0), kind=kLoop, calls=fused_computation_1
      ROOT fusion.2 = f32[32,64,4]{2,1,0} fusion(fusion.1), kind=kLoop, calls=fused_computation_2
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction();
  const HloInstruction* fusion_2 = fusion_1->operand(0);
  EXPECT_FALSE(FusionHeroesAreCompatible(fusion_1->fused_expression_root(),
                                         fusion_2->fused_expression_root()));
  EXPECT_FALSE(FusionHeroesAreCompatible(fusion_2->fused_expression_root(),
                                         fusion_1->fused_expression_root()));
}

TEST_F(GpuFusibleTest, ShapesCompatibleForMultiOutputFusion_LoopFusions) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation_1 {
      p0.1 = f32[6400]{0} parameter(0)
      ROOT mul = f32[6400]{0} multiply(p0.1, p0.1)
    }

    fused_computation_2 {
      p0.2 = f32[6400]{0} parameter(0)
      const.2 = f32[] constant(1)
      broadcast = f32[6400]{0} broadcast(const.2), dimensions={}
      ROOT div = f32[6400]{0} divide(p0.2, broadcast)
    }

    ENTRY entry {
      p0 = f32[6400]{0} parameter(0)
      fusion.1 = f32[6400]{0} fusion(p0), kind=kLoop, calls=fused_computation_1
      fusion.2 = f32[6400]{0} fusion(p0), kind=kLoop, calls=fused_computation_2
      ROOT root = (f32[6400]{0}, f32[6400]{0}) tuple(fusion.1, fusion.2)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest, ShapesCompatibleForMultiOutputFusion_IgnoreFpPrecision) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation_1 {
      p0.1 = f32[6400]{0} parameter(0)
      ROOT mul = f32[6400]{0} multiply(p0.1, p0.1)
    }

    fused_computation_2 {
      p0.2 = f32[6400]{0} parameter(0)
      ROOT convert = f16[6400]{0} convert(p0.2)
    }

    ENTRY entry {
      p0 = f32[6400]{0} parameter(0)
      fusion.1 = f32[6400]{0} fusion(p0), kind=kLoop, calls=fused_computation_1
      fusion.2 = f16[6400]{0} fusion(p0), kind=kLoop, calls=fused_computation_2
      ROOT root = (f32[6400]{0}, f16[6400]{0}) tuple(fusion.1, fusion.2)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest, ShapesCompatibleForMultiOutputFusion_BitcastCompatible) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation_1 {
      p0.1 = f32[6400]{0} parameter(0)
      ROOT mul = f32[6400]{0} multiply(p0.1, p0.1)
    }

    fused_computation_2 {
      p0.2 = f32[6400]{0} parameter(0)
      bitcast = f32[1,6400]{1,0} bitcast(p0.2)
      ROOT convert = f16[1,6400]{1,0} convert(bitcast)
    }

    ENTRY entry {
      p0 = f32[6400]{0} parameter(0)
      fusion.1 = f32[6400]{0} fusion(p0), kind=kLoop, calls=fused_computation_1
      fusion.2 = f16[1,6400]{1,0} fusion(p0), kind=kLoop, calls=fused_computation_2
      ROOT root = (f32[6400]{0}, f16[1,6400]{1,0}) tuple(fusion.1, fusion.2)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest, ShapesCompatibleForMultiOutputFusion_Reduce) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation_1 {
      p0.1 = f32[6400]{0} parameter(0)
      ROOT mul = f32[6400]{0} multiply(p0.1, p0.1)
    }

    ENTRY entry {
      p0 = f32[6400]{0} parameter(0)
      fusion.1 = f32[6400]{0} fusion(p0), kind=kLoop, calls=fused_computation_1
      const.2 = f32[] constant(0)
      reduce = f32[] reduce(p0, const.2), dimensions={0}, to_apply=scalar_add
      ROOT root = (f32[6400]{0}, f32[]) tuple(fusion.1, reduce)
    })"))
                    .value();
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion, *reduce));
}

TEST_F(GpuFusibleTest, ShapesCompatibleForMultiOutputFusion_Elementwise) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation_1 {
      p0.1 = f32[6400]{0} parameter(0)
      ROOT mul = f32[6400]{0} multiply(p0.1, p0.1)
    }

    ENTRY entry {
      p0 = f32[6400]{0} parameter(0)
      fusion.1 = f32[6400]{0} fusion(p0), kind=kLoop, calls=fused_computation_1
      const.2 = f32[] constant(1)
      broadcast = f32[6400]{0} broadcast(const.2), dimensions={}
      div = f32[6400]{0} divide(p0, broadcast)
      ROOT root = (f32[6400]{0}, f32[6400]{0}) tuple(fusion.1, div)
    })"))
                    .value();
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* div =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion, *div));
}

TEST_F(GpuFusibleTest,
       ShapesCompatibleForMultiOutputFusion_MultiOutputLoopFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation_1 {
      p0.1 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} parameter(0)
      mul = f32[8,1,5,16,1,1]{5,4,3,2,1,0} multiply(p0.1, p0.1)
      exp = f32[8,1,5,16,1,1]{5,4,3,2,1,0} exponential(p0.1)
      ROOT tuple = (f32[8,1,5,16,1,1]{5,4,3,2,1,0}, f32[8,1,5,16,1,1]{5,4,3,2,1,0}) tuple(mul, exp)
    }

    fused_computation_2 {
      p0.2 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} parameter(0)
      const.2 = f32[] constant(0)
      broadcast = f32[8,1,5,16,1,1]{5,4,3,2,1,0} broadcast(const.2), dimensions={}
      ROOT add = f32[8,1,5,16,1,1]{5,4,3,2,1,0} add(p0.2, broadcast)
    }

    ENTRY entry {
      p0 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} parameter(0)
      fusion.1 = (f32[8,1,5,16,1,1]{5,4,3,2,1,0}, f32[8,1,5,16,1,1]{5,4,3,2,1,0}) fusion(p0), kind=kLoop, calls=fused_computation_1
      fusion.2 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} fusion(p0), kind=kLoop, calls=fused_computation_2
      gte0 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} get-tuple-element(fusion.1), index=0
      gte1 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} get-tuple-element(fusion.1), index=1
      ROOT root = (f32[8,1,5,16,1,1]{5,4,3,2,1,0}, f32[8,1,5,16,1,1]{5,4,3,2,1,0}, f32[8,1,5,16,1,1]{5,4,3,2,1,0}) tuple(gte0, gte1, fusion.2)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(2);
  EXPECT_NE(fusion_1, fusion_2);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest,
       ShapesCompatibleForMultiOutputFusion_DifferentElementType) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation_1 {
      p0.1 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} parameter(0)
      mul = f32[8,1,5,16,1,1]{5,4,3,2,1,0} multiply(p0.1, p0.1)
      exp = f32[8,1,5,16,1,1]{5,4,3,2,1,0} exponential(p0.1)
      ROOT tuple = (f32[8,1,5,16,1,1]{5,4,3,2,1,0}, f32[8,1,5,16,1,1]{5,4,3,2,1,0}) tuple(mul, exp)
    }

    fused_computation_2 {
      p0.2 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} parameter(0)
      const.2 = f32[] constant(0)
      broadcast = f32[8,1,5,16,1,1]{5,4,3,2,1,0} broadcast(const.2), dimensions={}
      add = f32[8,1,5,16,1,1]{5,4,3,2,1,0} add(p0.2, broadcast)
      ROOT convert = s32[8,1,5,16,1,1]{5,4,3,2,1,0} convert(add)
    }

    ENTRY entry {
      p0 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} parameter(0)
      fusion.1 = (f32[8,1,5,16,1,1]{5,4,3,2,1,0}, f32[8,1,5,16,1,1]{5,4,3,2,1,0}) fusion(p0), kind=kLoop, calls=fused_computation_1
      fusion.2 = s32[8,1,5,16,1,1]{5,4,3,2,1,0} fusion(p0), kind=kLoop, calls=fused_computation_2
      gte0 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} get-tuple-element(fusion.1), index=0
      gte1 = f32[8,1,5,16,1,1]{5,4,3,2,1,0} get-tuple-element(fusion.1), index=1
      ROOT root = (f32[8,1,5,16,1,1]{5,4,3,2,1,0}, f32[8,1,5,16,1,1]{5,4,3,2,1,0}, s32[8,1,5,16,1,1]{5,4,3,2,1,0}) tuple(gte0, gte1, fusion.2)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(2);
  EXPECT_NE(fusion_1, fusion_2);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest, ShapesCompatibleForMultiOutputFusion_UnfusedOps) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY reduce {
      p0 = f32[32,32,32]{2,1,0} parameter(0)
      c0 = f32[] constant(0)
      exp = f32[32,32,32]{2,1,0} exponential(p0)
      reduce = f32[32,32]{1,0} reduce(exp, c0), dimensions={2},
        to_apply=scalar_add
      ROOT root = (f32[32,32]{1,0}, f32[32,32,32]{2,1,0}) tuple(reduce, exp)
    })"))
                    .value();
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* exp =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*reduce, *exp));
}

TEST_F(GpuFusibleTest, ShapesCompatibleForMultiOutputFusion_DifferentLayouts) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY reduce {
      p0 = f32[2,2,2]{2,1,0} parameter(0)
      p1 = f32[2,2,2]{0,1,2} parameter(1)
      c0 = f32[] constant(0)
      exp = f32[2,2,2]{2,1,0} exponential(p0)
      reduce = f32[2,2]{0,1} reduce(p1, c0), dimensions={2}, to_apply=scalar_add
      ROOT root = (f32[2,2]{0,1}, f32[2,2,2]{2,1,0}) tuple(reduce, exp)
    })"))
                    .value();
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* exp =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_FALSE(ShapesCompatibleForMultiOutputFusion(*reduce, *exp));
}

TEST_F(
    GpuFusibleTest,
    ShapesCompatibleForMultiOutputFusion_SiblingTransposeFusionsNotCompatible) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_021_transpose {
      param_0 = f32[20,20,20]{2,1,0} parameter(0)
      transpose = f32[20,20,20]{2,1,0} transpose(param_0), dimensions={0,2,1}
      ROOT bitcast = f32[8000]{0} bitcast(transpose)
    }

    fused_220_transpose {
      param_0 = f32[20,20,20]{2,1,0} parameter(0)
      transpose = f32[20,20,20]{2,1,0} transpose(param_0), dimensions={2,1,0}
      ROOT bitcast = f32[8000]{0} bitcast(transpose)
    }

    ENTRY reduce {
      p0 = f32[20,20,20]{2,1,0} parameter(0)
      fusion = f32[8000]{0} fusion(p0), kind=kInput, calls=fused_021_transpose
      fusion.1 = f32[8000]{0} fusion(p0), kind=kInput, calls=fused_220_transpose
      ROOT root = (f32[8000]{0}, f32[8000]{0}) tuple(fusion, fusion.1)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_FALSE(
      FusionHeroesAreCompatible(fusion_1->fused_expression_root()->operand(0),
                                fusion_2->fused_expression_root()->operand(0)));
  EXPECT_FALSE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest,
       ShapesCompatibleForMultiOutputFusion_SiblingTransposeFusionsCompatible) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_1230_transpose {
      param_0 = f32[1,20,20]{2,1,0} parameter(0)
      bitcast.1 = f32[20,2,2,5]{3,2,1,0} bitcast(param_0)
      transpose = f32[2,2,5,20]{3,2,1,0} transpose(bitcast.1), dimensions={1,2,3,0}
      ROOT bitcast.2 = f32[400]{0} bitcast(transpose)
    }

    fused_021_transpose {
      param_0 = f32[1,20,20]{2,1,0} parameter(0)
      transpose = f32[1,20,20]{2,1,0} transpose(param_0), dimensions={0,2,1}
      ROOT bitcast = f32[400]{0} bitcast(transpose)
    }

    ENTRY reduce {
      p0 = f32[1,20,20]{2,1,0} parameter(0)
      fusion = f32[400]{0} fusion(p0), kind=kInput, calls=fused_1230_transpose
      fusion.1 = f32[400]{0} fusion(p0), kind=kInput, calls=fused_021_transpose
      ROOT root = (f32[400]{0}, f32[400]{0}) tuple(fusion, fusion.1)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest,
       ShapesCompatibleForMultiOutputFusion_MultiOutputReduceFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_select {
      p1.1 = f32[2,2,2]{2,1,0} parameter(1)
      c0 = f32[] constant(0)
      broadcast = f32[2,2,2]{2,1,0} broadcast(f32[] c0), dimensions={}
      greater-than = pred[2,2,2]{2,1,0} compare(f32[2,2,2]{2,1,0} p1.1, f32[2,2,2]{2,1,0} broadcast), direction=GT
      p0.1 = f32[2,2,2]{2,1,0} parameter(0)
      ROOT select = f32[2,2,2]{2,1,0} select(pred[2,2,2]{2,1,0} greater-than, f32[2,2,2]{2,1,0} p0.1, f32[2,2,2]{2,1,0} broadcast)
    }

    fused_reduce {
      p0.2 = f32[2,2,2]{2,1,0} parameter(0)
      c1 = f32[] constant(0)
      r1 = f32[2,2]{1,0} reduce(p0.2, c1), dimensions={2}, to_apply=scalar_add
      mul = f32[2,2,2]{2,1,0} multiply(p0.2, p0.2)
      r2 = f32[2,2]{1,0} reduce(mul, c1), dimensions={2}, to_apply=scalar_add
      ROOT tuple = (f32[2,2]{1,0}, f32[2,2]{1,0}) tuple(r1, r2)
    }

    ENTRY reduce {
      p0 = f32[2,2,2]{2,1,0} parameter(0)
      p1 = f32[2,2,2]{2,1,0} parameter(1)
      select = f32[2,2,2]{2,1,0} fusion(p0, p1), kind=kLoop, calls=fused_select
      fusion = (f32[2,2]{1,0}, f32[2,2]{1,0}) fusion(select), kind=kInput, calls=fused_reduce
      gte0 = f32[2,2]{1,0} get-tuple-element(fusion), index=0
      gte1 = f32[2,2]{1,0} get-tuple-element(fusion), index=1
      ROOT root = (f32[2,2]{1,0}, f32[2,2]{1,0}, f32[2,2,2]{2,1,0}) tuple(gte1, gte1, select)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(1)->operand(0);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest, ShapesCompatibleForMultiOutputFusion_ReduceFusions) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduce_1 {
      p0.1 = f32[2,2,2]{2,1,0} parameter(0)
      c0 = f32[] constant(0)
      ROOT reduce = f32[2,2]{1,0} reduce(f32[2,2,2]{2,1,0} p0.1, f32[] c0), dimensions={0}, to_apply=scalar_add
    }

    fused_reduce_2 {
      p0.2 = f32[2,2,2]{2,1,0} parameter(0)
      mul = f32[2,2,2]{2,1,0} multiply(f32[2,2,2]{2,1,0} p0.2, f32[2,2,2]{2,1,0} p0.2)
      c1 = f32[] constant(0)
      ROOT reduce = f32[2,2]{1,0} reduce(f32[2,2,2]{2,1,0} mul, f32[] c1), dimensions={0}, to_apply=scalar_add
    }

    ENTRY reduce {
      p0 = f32[2,2,2]{2,1,0} parameter(0)
      p1 = f32[2,2,2]{2,1,0} parameter(1)
      reduce_1 = f32[2,2]{1,0} fusion(p0), kind=kLoop, calls=fused_reduce_1
      reduce_2 = f32[2,2]{1,0} fusion(p1), kind=kLoop, calls=fused_reduce_2
      ROOT root = (f32[2,2]{1,0}, f32[2,2]{1,0}) tuple(reduce_1, reduce_2)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest,
       ShapesCompatibleForMultiOutputFusion_DifferentReduceDimensions) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduce_1 {
      p0.1 = f32[32,32,32]{2,1,0} parameter(0)
      c0 = f32[] constant(0)
      ROOT reduce = f32[32,32]{1,0} reduce(f32[32,32,32]{2,1,0} p0.1, f32[] c0),
        dimensions={0}, to_apply=scalar_add
    }

    fused_reduce_2 {
      p0.2 = f32[32,32,32]{2,1,0} parameter(0)
      mul = f32[32,32,32]{2,1,0} multiply(f32[32,32,32]{2,1,0} p0.2,
        f32[32,32,32]{2,1,0} p0.2)
      c1 = f32[] constant(0)
      ROOT reduce = f32[32,32]{1,0} reduce(f32[32,32,32]{2,1,0} mul, f32[] c1),
        dimensions={2}, to_apply=scalar_add
    }

    ENTRY reduce {
      p0 = f32[32,32,32]{2,1,0} parameter(0)
      p1 = f32[32,32,32]{2,1,0} parameter(1)
      reduce_1 = f32[32,32]{1,0} fusion(p0), kind=kLoop, calls=fused_reduce_1
      reduce_2 = f32[32,32]{1,0} fusion(p1), kind=kLoop, calls=fused_reduce_2
      ROOT root = (f32[32,32]{1,0}, f32[32,32]{1,0}) tuple(reduce_1, reduce_2)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_FALSE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest,
       ShapesCompatibleForMultiOutputFusion_NoReductionToVector) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_element_wise {
      p0.1 = f32[32,32,32]{2,1,0} parameter(0)
      p1.1 = f32[32,32,32]{2,1,0} parameter(1)
      ROOT add = f32[32,32,32]{2,1,0} add(p0.1, p1.1)
    }

    fused_reduce {
      p0.2 = f32[32,32,32]{2,1,0} parameter(0)
      mul = f32[32,32,32]{2,1,0} multiply(f32[32,32,32]{2,1,0} p0.2,
        f32[32,32,32]{2,1,0} p0.2)
      broadcast = f32[32,32,32,32]{3,2,1,0} broadcast(mul), dimensions={3,2,1}
      c1 = f32[] constant(0)
      // Note that reduce is not a reduction-to-vector.
      ROOT reduce = f32[32,32]{1,0} reduce(f32[32,32,32,32]{3,2,1,0} broadcast,
        f32[] c1), dimensions={1,3}, to_apply=scalar_add
    }

    ENTRY reduce {
      p0 = f32[32,32,32]{2,1,0} parameter(0)
      p1 = f32[32,32,32]{2,1,0} parameter(1)
      element_wise = f32[32,32,32]{2,1,0} fusion(p0, p1), kind=kLoop,
        calls=fused_element_wise
      fusion = f32[32,32]{1,0} fusion(element_wise),
        kind=kLoop, calls=fused_reduce
      ROOT root = (f32[32,32]{1,0}, f32[32,32,32]{2,1,0})
        tuple(fusion, element_wise)
    })"))
                    .value();
  const HloInstruction* fusion_1 =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* fusion_2 =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_FALSE(ShapesCompatibleForMultiOutputFusion(*fusion_1, *fusion_2));
}

TEST_F(GpuFusibleTest, IsFusibleAsMultiOutputFusionRoot) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    ENTRY add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    })")
                    .value();

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_TRUE(IsFusibleAsMultiOutputFusionRoot(*root));
}

TEST_F(GpuFusibleTest, ScatterIsNotFusibleAsMultiOutputFusionRoot) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    add {
      lhs = s32[] parameter(0)
      rhs = s32[] parameter(1)
      ROOT add = s32[] add(lhs, rhs)
    }

    ENTRY Scatter {
      p0 = s32[3,3] parameter(0)
      operand = s32[3,3] add(p0, p0)
      p1 = s32[2] parameter(1)
      indices = s32[2] add(p1, p1)
      p2 = s32[2,3] parameter(2)
      updates = s32[2,3] add(p2, p2)
      ROOT scatter = s32[3,3] scatter(operand, indices, updates),
          to_apply=add,
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1
    })")
                    .value();

  const HloInstruction* scatter_inst =
      module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsFusibleAsMultiOutputFusionRoot(*scatter_inst));
}

TEST_F(GpuFusibleTest, ProducerConsumerFusionElementwiseAndReduce) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    ENTRY reduce {
      p0 = f32[32,32,32]{2,1,0} parameter(0)
      c0 = f32[] constant(0)
      exp = f32[32,32,32]{2,1,0} exponential(p0)
      reduce = f32[32,32]{1,0} reduce(exp, c0), dimensions={2},
        to_apply=scalar_add
      ROOT root = (f32[32,32]{1,0}, f32[32,32,32]{2,1,0}) tuple(reduce, exp)
    })"))
                    .value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* consumer = root->operand(0);
  const HloInstruction* producer = root->operand(1);
  EXPECT_TRUE(IsProducerMultiOutputFusible(*producer));
  EXPECT_TRUE(IsFusibleAsMultiOutputFusionRoot(*consumer));
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*producer, *consumer));
}

TEST_F(GpuFusibleTest, ProducerConsumerFusionLoopFusionAndReduce) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_add {
      p0.1 = f32[32,32,32]{2,1,0} parameter(0)
      p1.1 = f32[32,32,32]{2,1,0} parameter(1)
      ROOT add = f32[32,32,32]{2,1,0} add(p0.1, p1.1)
    }

    ENTRY reduce {
      p0 = f32[32,32,32]{2,1,0} parameter(0)
      p1 = f32[32,32,32]{2,1,0} parameter(1)
      c0 = f32[] constant(0)
      add = f32[32,32,32]{2,1,0} fusion(p0, p1), kind=kLoop, calls=fused_add
      reduce = f32[32,32]{1,0} reduce(add, c0), dimensions={2},
        to_apply=scalar_add
      ROOT root = (f32[32,32]{1,0}, f32[32,32,32]{2,1,0}) tuple(reduce, add)
    })"))
                    .value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* consumer = root->operand(0);
  const HloInstruction* producer = root->operand(1);
  EXPECT_TRUE(IsProducerMultiOutputFusible(*producer));
  EXPECT_TRUE(IsFusibleAsMultiOutputFusionRoot(*consumer));
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*producer, *consumer));
}

TEST_F(GpuFusibleTest, ProducerConsumerFusionLoopFusionAndReduceFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_select {
      p1.1 = f32[32,32,32]{2,1,0} parameter(1)
      c0 = f32[] constant(0)
      broadcast = f32[32,32,32]{2,1,0} broadcast(f32[] c0), dimensions={}
      greater-than = pred[32,32,32]{2,1,0} compare(f32[32,32,32]{2,1,0} p1.1,
        f32[32,32,32]{2,1,0} broadcast), direction=GT
      p0.1 = f32[32,32,32]{2,1,0} parameter(0)
      ROOT select = f32[32,32,32]{2,1,0} select(pred[32,32,32]{2,1,0}
        greater-than, f32[32,32,32]{2,1,0} p0.1, f32[32,32,32]{2,1,0} broadcast)
    }

    fused_reduce {
      p0.2 = f32[32,32,32]{2,1,0} parameter(0)
      c1 = f32[] constant(0)
      r1 = f32[32,32]{1,0} reduce(p0.2, c1), dimensions={2},
        to_apply=scalar_add
      mul = f32[32,32,32]{2,1,0} multiply(p0.2, p0.2)
      r2 = f32[32,32]{1,0} reduce(mul, c1), dimensions={2},
        to_apply=scalar_add
      ROOT tuple = (f32[32,32]{1,0}, f32[32,32]{1,0}) tuple(r1, r2)
    }

    ENTRY reduce {
      p0 = f32[32,32,32]{2,1,0} parameter(0)
      p1 = f32[32,32,32]{2,1,0} parameter(1)
      select = f32[32,32,32]{2,1,0} fusion(p0, p1), kind=kLoop, calls=fused_select
      fusion = (f32[32,32]{1,0}, f32[32,32]{1,0}) fusion(select), kind=kInput,
        calls=fused_reduce
      ROOT root = ((f32[32,32]{1,0}, f32[32,32]{1,0}), f32[32,32,32]{2,1,0}) tuple(fusion, select)
    })"))
                    .value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* consumer = root->operand(0);
  const HloInstruction* producer = root->operand(1);
  EXPECT_TRUE(IsProducerMultiOutputFusible(*producer));
  EXPECT_TRUE(IsFusibleAsMultiOutputFusionRoot(*consumer));
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*producer, *consumer));
}

TEST_F(GpuFusibleTest, ProducerConsumerFusionDoNotFuseLoopReduceFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_element_wise {
      p0.1 = f32[2,2,2]{2,1,0} parameter(0)
      p1.1 = f32[2,2,2]{2,1,0} parameter(1)
      ROOT root = f32[2,2,2]{2,1,0} add(p0.1, p1.1)
    }

    fused_reduce {
      p0.2 = f32[2,2,2]{2,1,0} parameter(0)
      mul = f32[2,2,2]{2,1,0} multiply(f32[2,2,2]{2,1,0} p0.2,
        f32[2,2,2]{2,1,0} p0.2)
      broadcast = f32[2,2,2,2]{3,2,1,0} broadcast(mul), dimensions={3,2,1}
      c1 = f32[] constant(0)
      ROOT reduce = f32[2,2]{1,0} reduce(f32[2,2,2,2]{3,2,1,0} broadcast,
        f32[] c1), dimensions={1,3}, to_apply=scalar_add
    }

    ENTRY reduce {
      p0 = f32[2,2,2]{2,1,0} parameter(0)
      p1 = f32[2,2,2]{2,1,0} parameter(1)
      element_wise = f32[2,2,2]{2,1,0} fusion(p0, p1), kind=kLoop, calls=fused_element_wise
      fusion = f32[2,2]{1,0} fusion(element_wise), kind=kLoop, calls=fused_reduce
      ROOT root = (f32[2,2]{1,0}, f32[2,2,2]{2,1,0}) tuple(fusion, element_wise)
    })"))
                    .value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* consumer = root->operand(0);
  const HloInstruction* producer = root->operand(1);
  EXPECT_TRUE(IsProducerMultiOutputFusible(*producer));
  EXPECT_TRUE(IsFusibleAsMultiOutputFusionRoot(*consumer));
  EXPECT_FALSE(ShapesCompatibleForMultiOutputFusion(*producer, *consumer));
}

TEST_F(GpuFusibleTest, ProducerConsumerFusionReduceUnfriendlyLoopFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    mixed_input_layouts_computation {
      p0.1 = f16[128,1024,32,32]{1,3,2,0} parameter(0)
      p1.1 = f16[128,1024,33,33]{3,2,1,0} parameter(1)
      copy = f16[128,1024,33,33]{1,3,2,0} copy(p1.1)
      slice = f16[128,1024,32,32]{1,3,2,0} slice(copy), slice={[0:128],[0:1024],[0:32],[0:32]}
      c0 = f16[] constant(0)
      broadcast = f16[128,1024,32,32]{1,3,2,0} broadcast(c0), dimensions={}
      greater-than = pred[128,1024,32,32]{1,3,2,0} compare(slice, broadcast), direction=GT
      ROOT root = f16[128,1024,32,32]{1,3,2,0} select(greater-than, p0.1, broadcast)
    }
    fused_reduce {
      p0.2 = f16[128,1024,32,32]{1,3,2,0} parameter(0)
      convert = f32[128,1024,32,32]{1,3,2,0} convert(p0.2)
      c0.2 = f32[] constant(0)
      ROOT reduce = f32[1024]{0} reduce(convert, c0.2), dimensions={0,2,3}, to_apply=scalar_add
    }
    ENTRY reduce {
      p0 = f16[128,1024,32,32]{1,3,2,0} parameter(0)
      p1 = f16[128,1024,33,33]{3,2,1,0} parameter(1)
      loop_fusion = f16[128,1024,32,32]{1,3,2,0} fusion(p0, p1), kind=kLoop, calls=mixed_input_layouts_computation
      reduce_fusion = f32[1024]{0} fusion(loop_fusion), kind=kInput, calls=fused_reduce
      ROOT root = (f32[1024]{0}, f16[128,1024,32,32]{1,3,2,0}) tuple(reduce_fusion, loop_fusion)
    })"))
                    .value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* consumer = root->operand(0);
  const HloInstruction* producer = root->operand(1);
  EXPECT_FALSE(IsProducerMultiOutputFusible(*producer));
  EXPECT_TRUE(IsFusibleAsMultiOutputFusionRoot(*consumer));
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*producer, *consumer));
}

TEST_F(GpuFusibleTest, ProducerConsumerFusionInPlaceOperation) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    %fusion {
      %param_0 = s32[4,4]{1,0} parameter(0)
      %copy = s32[4,4]{0,1} copy(%param_0)
      ROOT %transpose = s32[4,4]{1,0} transpose(%copy), dimensions={1,0}
    }

    ENTRY %main {
      %param_0 = s32[4,4]{1,0} parameter(0)
      %constant_0 = s32[] constant(0)
      %constant_1 = s32[] constant(1)
      %constant_1x1_1 = s32[1,1] constant({ {1} })
      %updated = s32[4,4]{1,0} dynamic-update-slice(%param_0, %constant_1x1_1, %constant_1, %constant_0)
      %transpose = s32[4,4]{0,1} fusion(%updated), kind=kLoop, calls=fusion
      ROOT %tuple = tuple(%updated, %transpose)
    })"))
                    .value();
  const HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  const HloInstruction* dus = tuple->operand(0);
  EXPECT_EQ(dus->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* transpose = tuple->operand(1);
  EXPECT_EQ(transpose->opcode(), HloOpcode::kFusion);
  EXPECT_FALSE(IsProducerMultiOutputFusible(*dus));
  EXPECT_TRUE(IsFusibleAsMultiOutputFusionRoot(*transpose));
  EXPECT_TRUE(ShapesCompatibleForMultiOutputFusion(*dus, *transpose));
}

TEST_F(GpuFusibleTest, BitwidthChangingBitcastIsNotFusible) {
  auto module = ParseAndReturnVerifiedModule(R"(
e {
  a = s32[7,2]{1,0} parameter(0)
  b = s16[7]{0} bitcast(a)
})")
                    .value();
  EXPECT_FALSE(IsProducerMultiOutputFusible(
      *module->entry_computation()->root_instruction()));
}

TEST_F(GpuFusibleTest, ChooseFusionKind) {
  auto module = ParseAndReturnVerifiedModule(R"(
HloModule module

ENTRY computation {
    p = f32[5000,6000]{1,0} parameter(0)
    c = f32[6000,5000] transpose(p), dimensions={1,0}
    ROOT r = f32[300,20,5000] reshape(c)
}
)")
                    .value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* producer = root->operand(0);
  EXPECT_EQ(ChooseFusionKind(*producer, *root, device_description()),
            HloInstruction::FusionKind::kInput);
}

TEST_F(GpuFusibleTest, GetFusionRoots1) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    fusion {
      p0 = s32[] parameter(0)
      custom-call = (bf16[], s32[]) custom-call(p0), custom_call_target="my_custom_call"
      get-tuple-element.0 = bf16[] get-tuple-element(custom-call), index=0
      get-tuple-element.1 = s32[] get-tuple-element(custom-call), index=1
      ROOT tuple = (bf16[], s32[], s32[]) tuple(get-tuple-element.0, get-tuple-element.1, p0)
    }

    ENTRY entry{
      p0 = s32[] parameter(0)
      ROOT fusion = (bf16[], s32[], s32[]) fusion(p0), kind=kCustom, calls=fusion
    }
  )")
                    .value();
  auto called_computations =
      module->entry_computation()->root_instruction()->called_computations();
  ASSERT_EQ(called_computations.size(), 1);
  auto fusion = called_computations.front();
  auto roots = GetFusionRoots(*fusion);
  auto custom_call = fusion->root_instruction()->operand(0)->operand(0);
  auto parameter = fusion->root_instruction()->operand(2);
  std::vector<const HloInstruction*> expected_roots{custom_call, custom_call,
                                                    parameter};
  EXPECT_EQ(roots, expected_roots);
}

TEST_F(GpuFusibleTest, GetFusionRoots2) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    fusion {
      p0 = s32[] parameter(0)
      custom-call.1 = bf16[] custom-call(p0), custom_call_target="my_custom_call1"
      custom-call.2 = bf16[] custom-call(p0), custom_call_target="my_custom_call2"
      ROOT tuple = (bf16[], bf16[], s32[]) tuple(custom-call.1, custom-call.2, p0)
    }

    ENTRY entry{
      p0 = s32[] parameter(0)
      ROOT fusion = (bf16[], bf16[], s32[]) fusion(p0), kind=kCustom, calls=fusion
    }
  )")
                    .value();
  auto called_computations =
      module->entry_computation()->root_instruction()->called_computations();
  ASSERT_EQ(called_computations.size(), 1);
  auto fusion = called_computations.front();
  auto roots = GetFusionRoots(*fusion);
  auto custom_call1 = fusion->root_instruction()->operand(0);
  auto custom_call2 = fusion->root_instruction()->operand(1);
  auto parameter = fusion->root_instruction()->operand(2);
  std::vector<const HloInstruction*> expected_roots{custom_call1, custom_call2,
                                                    parameter};
  EXPECT_EQ(roots, expected_roots);
}

TEST_F(GpuFusibleTest, GetFusionRoots3) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    fusion {
      p0 = s32[] parameter(0)
      custom-call = (bf16[], s32[]) custom-call(p0), custom_call_target="my_custom_call"
      get-tuple-element.0 = bf16[] get-tuple-element(custom-call), index=0
      custom-call.2 = bf16[] custom-call(p0), custom_call_target="my_custom_call2"
      get-tuple-element.1 = s32[] get-tuple-element(custom-call), index=1
      ROOT tuple = (bf16[], bf16[], s32[], s32[]) tuple(get-tuple-element.0, custom-call.2, get-tuple-element.1, p0)
    }

    ENTRY entry{
      p0 = s32[] parameter(0)
      ROOT fusion = (bf16[], bf16[], s32[], s32[]) fusion(p0), kind=kCustom, calls=fusion
    }
  )")
                    .value();
  auto called_computations =
      module->entry_computation()->root_instruction()->called_computations();
  ASSERT_EQ(called_computations.size(), 1);
  auto fusion = called_computations.front();
  auto roots = GetFusionRoots(*fusion);
  auto custom_call1 = fusion->root_instruction()->operand(0)->operand(0);
  auto custom_call2 = fusion->root_instruction()->operand(1);
  auto parameter = fusion->root_instruction()->operand(3);
  std::vector<const HloInstruction*> expected_roots{custom_call1, custom_call2,
                                                    custom_call1, parameter};
  EXPECT_EQ(roots, expected_roots);
}

TEST_F(GpuFusibleTest, GetFusionRootsWithGTEMakeTupleSequence) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    fusion {
      p0 = s32[] parameter(0)
      p1 = s32[32] parameter(1)
      custom-call = (bf16[], s32[], u32[]) custom-call(p1), custom_call_target="my_custom_call"
      get-tuple-element.0 = bf16[] get-tuple-element(custom-call), index=0
      get-tuple-element.1 = s32[] get-tuple-element(custom-call), index=1
      bitcast = s32[1] bitcast(get-tuple-element.1)
      dynamic-update-slice = s32[32] dynamic-update-slice(p1, bitcast, p0)
      get-tuple-element.2 = u32[] get-tuple-element(custom-call), index=2
      ROOT tuple = (bf16[], s32[32], u32[]) tuple(get-tuple-element.0, dynamic-update-slice, get-tuple-element.2)
    }

    ENTRY entry{
      p0 = s32[] parameter(0)
      bitcast = s32[32] bitcast(p0)
      ROOT fusion = (bf16[], s32[32], u32[]) fusion(p0, bitcast), kind=kCustom, calls=fusion
    }
  )")
                    .value();

  auto called_computations =
      module->entry_computation()->root_instruction()->called_computations();
  ASSERT_EQ(called_computations.size(), 1);
  auto fusion = called_computations.front();
  auto roots = GetFusionRoots(*fusion);
  auto custom_call = fusion->root_instruction()->operand(0)->operand(0);
  auto dus = fusion->root_instruction()->operand(1);
  std::vector<const HloInstruction*> expected_result{custom_call, dus,
                                                     custom_call};
  EXPECT_EQ(roots, expected_result);
}

TEST_F(GpuFusibleTest, GetFusionRootsWithMakeTupleGTESequence) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    fusion {
      p0 = s32[] parameter(0)
      p1 = s32[32] parameter(1)
      custom-call = (bf16[], s32[], u32[]) custom-call(p1), custom_call_target="my_custom_call"
      get-tuple-element.0 = bf16[] get-tuple-element(custom-call), index=0
      get-tuple-element.1 = s32[] get-tuple-element(custom-call), index=1
      bitcast = s32[1] bitcast(get-tuple-element.1)
      dynamic-update-slice = s32[32] dynamic-update-slice(p1, bitcast, p0)
      get-tuple-element.2 = u32[] get-tuple-element(custom-call), index=2
      tuple = (bf16[], s32[32], u32[]) tuple(get-tuple-element.0, dynamic-update-slice, get-tuple-element.2)
      get-tuple-element.3 = bf16[] get-tuple-element(tuple), index=0
      get-tuple-element.4 = u32[] get-tuple-element(tuple), index=2
      ROOT tuple2 = (bf16[], s32[32], u32[]) tuple(get-tuple-element.3, dynamic-update-slice, get-tuple-element.4)
    }

    ENTRY entry{
      p0 = s32[] parameter(0)
      bitcast = s32[32] bitcast(p0)
      ROOT fusion = (bf16[], s32[32], u32[]) fusion(p0, bitcast), kind=kCustom, calls=fusion
    }
  )")
                    .value();

  auto called_computations =
      module->entry_computation()->root_instruction()->called_computations();
  ASSERT_EQ(called_computations.size(), 1);
  auto fusion = called_computations.front();
  auto roots = GetFusionRoots(*fusion);
  auto tuple_inst = fusion->root_instruction()->operand(0)->operand(0);
  auto custom_call = tuple_inst->operand(0)->operand(0);
  auto dus = fusion->root_instruction()->operand(1);
  std::vector<const HloInstruction*> expected_result{custom_call, dus,
                                                     custom_call};
  EXPECT_EQ(roots, expected_result);
}

TEST_F(GpuFusibleTest, GetFusionRootsWithTupleMultipleSameOperands) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    fusion {
      p1 = s32[32] parameter(0)
      add0 = s32[32] add(p1, p1)
      ROOT _ = (s32[32], s32[32]) tuple(add0, add0)
    }

    ENTRY entry {
      p0 = s32[32] parameter(0)
      ROOT fusion = (s32[32], s32[32]) fusion(p0), kind=kCustom, calls=fusion
    }
  )")
                    .value();

  auto called_computations =
      module->entry_computation()->root_instruction()->called_computations();
  ASSERT_EQ(called_computations.size(), 1);

  auto fusion = called_computations.front();
  auto roots = GetFusionRoots(*fusion);
  auto add0 = fusion->root_instruction()->operand(0);
  EXPECT_THAT(GetFusionRoots(*fusion), ElementsAre(add0, add0));
}

TEST_F(GpuFusibleTest, GetFusibleComputations) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_reduce {
      p0 = f32[128,1024] parameter(0)
      c0 = f32[] constant(0)
      ROOT reduce = f32[128]{0} reduce(p0, c0), dimensions={1}, to_apply=scalar_add
    }
    body_a {
      p0 = f32[128,1024] parameter(0)
      ROOT reduce_fusion = f32[128] fusion(p0), kind=kInput, calls=fused_reduce
    }
    body_b {
      p0 = f32[128,1024] parameter(0)
      c0 = f32[] constant(0)
      ROOT bc = f32[128] broadcast(c0), dimensions={}
    }
    body_c {
      p0 = f32[128,1024] parameter(0)
      c0 = f32[] constant(0)
      ROOT bc = f32[128] broadcast(c0), dimensions={}
    }
    ENTRY main {
      p0 = s32[] parameter(0)
      p1 = f32[128,1024] parameter(1)
      called = f32[128] call(p1), to_apply=body_c,
        frontend_attributes={_xla_stream_annotation="1"}
      ROOT conditional = f32[128] conditional(p0, p1, p1),
        branch_computations={body_a, body_b}
    })"))
                    .value();

  // fused_reduce is already fused, scalar_add is not fusible.
  auto fusible = GetFusibleComputations(*module, {});
  EXPECT_THAT(fusible,
              UnorderedElementsAre(module->GetComputationWithName("body_c"),
                                   // From the conditional
                                   module->GetComputationWithName("body_a"),
                                   module->GetComputationWithName("body_b"),
                                   module->entry_computation()));
}

TEST_F(GpuFusibleTest, GetSharedMemoryUsage) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    wrapped_transpose {
      p0 = f32[128,1024,2]{2,1,0} parameter(0)
      ROOT transpose = f32[1024,128,2]{2,1,0} transpose(p0), dimensions={1,0,2}
    }
    ENTRY main {
      p = f32[128,1024,2] parameter(0)
      ROOT res = f32[1024,128,2]{2,1,0} fusion(p), kind=kInput, calls=wrapped_transpose
    })"))
                    .value();
  FusionInfoCache cache(device_description());
  auto fusion = module->entry_computation()->root_instruction();
  EXPECT_EQ(cache.GetSharedMemoryUsage(*fusion), 32 * 33 * 2 * 4);
}

TEST_F(GpuFusibleTest, GetSharedMemoryUsageForPackedTranspose) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    wrapped_transpose {
      p0 = s8[128,64,10,6] parameter(0)
      ROOT transpose = s8[128,6,10,64] transpose(p0), dimensions={0,3,2,1}
    }
    ENTRY main {
      p0 = s8[128,64,10,6] parameter(0)
      ROOT res = s8[128,6,10,64] fusion(p0), kind=kInput, calls=wrapped_transpose
    })"))
                    .value();
  FusionInfoCache cache(device_description());
  auto fusion = module->entry_computation()->root_instruction();
  EXPECT_EQ(cache.GetSharedMemoryUsage(*fusion), 32 * 32 * 4 * 4);
}

TEST_F(GpuFusibleTest, GetSharedMemoryUsageVariadicReduction) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
        reducer {
          p0 = pred[] parameter(0)
          p1 = s32[] parameter(1)
          p2 = pred[] parameter(2)
          p3 = s32[] parameter(3)
          ROOT %tuple.20.0 = (pred[], s32[]) tuple(p2, p3)
        }
        reduce {
          p0 = pred[4,128,128] parameter(0)
          p1 = s32[4,128,128] parameter(1)
          cfalse = pred[] constant(false)
          c0 = s32[] constant(0)
          ROOT reduce = (pred[4,128], s32[4,128]) reduce(p0, p1, cfalse, c0),
            dimensions={1}, to_apply=reducer
        }
        ENTRY main {
          p0 = pred[4,128,128] parameter(0)
          p1 = s32[4,128,128] parameter(1)
          ROOT fusion = (pred[4,128], s32[4,128]) fusion(p0, p1),
            kind=kInput, calls=reduce
        })")));
  FusionInfoCache cache(device_description());
  auto fusion = module->entry_computation()->root_instruction();
  constexpr int kMaxVectorSize = 4;
  EXPECT_EQ(
      cache.GetSharedMemoryUsage(*fusion),
      (sizeof(int8_t) + sizeof(int32_t)) * 32 * (32 * kMaxVectorSize + 1));
}

TEST_F(GpuFusibleTest, IsConsumerTheOnlyNonRootUser) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
e {
  p = s8[] parameter(0)
  n = s8[] negate(p)
  b = s8[1] bitcast(p)
  t = tuple(b, n)
})"));

  const HloInstruction& p =
      *module->entry_computation()->parameter_instruction(0);
  const HloInstruction& n = *p.users().front();
  EXPECT_TRUE(IsConsumerTheOnlyNonRootUser(p, n));
}

TEST_F(GpuFusibleTest, MayCausePerformanceDropIfUnrolledSmallReduceWindowIsOk) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  lhs = f16[] parameter(0)
  rhs = f16[] parameter(1)
  ROOT result = f16[] add(lhs, rhs)
}

ENTRY main {
  p0 = f16[2048,5,40,2048]{3,2,1,0} parameter(0)
  constant_0 = f16[] constant(0)
  ROOT reduce_window_sum = f16[2048,5,5,2048]{3,2,1,0} reduce-window(p0, constant_0), window={size=1x1x8x1 stride=1x1x8x1}, to_apply=add
}
)"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  EXPECT_FALSE(MayCausePerformanceDropIfUnrolled(*fusion_adaptor));
}

TEST_F(GpuFusibleTest,
       MayCausePerformanceDropIfUnrolledLargerReduceWindowIsNotOk) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  lhs = f16[] parameter(0)
  rhs = f16[] parameter(1)
  ROOT result = f16[] add(lhs, rhs)
}

ENTRY main {
  p0 = f16[2048,10,40,2048]{3,2,1,0} parameter(0)
  constant_0 = f16[] constant(0)
  ROOT reduce_window_sum = f16[2048,5,5,2048]{3,2,1,0} reduce-window(p0, constant_0), window={size=1x2x8x1 stride=1x2x8x1}, to_apply=add
}
)"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  EXPECT_TRUE(MayCausePerformanceDropIfUnrolled(*fusion_adaptor));
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfig) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY main {
  p0 = f16[2048,1024]{1,0} parameter(0)
  ROOT res = f16[2048,1024]{1,0} negate(p0)
}
)"));
  const HloInstruction& root = *module->entry_computation()->root_instruction();
  EXPECT_EQ(
      ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                                  root, TestGpuDeviceInfo::H100SXMDeviceInfo()),
                              root.shape()),
      8);

  EXPECT_EQ(
      ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                                  root, TestGpuDeviceInfo::B200SXMDeviceInfo()),
                              root.shape()),
      8);

  EXPECT_EQ(
      ComputeLoopFusionConfig(
          HloFusionAnalysis::Create(root, B200WithCUDA129()), root.shape()),
      16);

  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(
                    root, DeviceInfoForCc(9, 0, /*with_cuda_129=*/true)),
                root.shape()),
            8);
  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(
                    root, TestGpuDeviceInfo::AMDMI300DeviceInfo()),
                root.shape()),
            4);
  EXPECT_EQ(
      ComputeLoopFusionConfig(
          HloFusionAnalysis::Create(root, AMDMI300WithCUDA129()), root.shape()),
      4);

  constexpr std::array<std::pair<int, int>, 6> kComputeCapabilities = {{
      {10, 3},
      {10, 7},
      {11, 0},
      {12, 0},
      {12, 1},
      {13, 0},
  }};
  for (auto [major, minor] : kComputeCapabilities) {
    SCOPED_TRACE(absl::StrCat("sm_", major, "_", minor));
    EXPECT_EQ(ComputeLoopFusionConfig(
                  HloFusionAnalysis::Create(
                      root, DeviceInfoForCc(major, minor,
                                            /*with_cuda_129=*/false)),
                  root.shape()),
              8);
    EXPECT_EQ(ComputeLoopFusionConfig(
                  HloFusionAnalysis::Create(
                      root, DeviceInfoForCc(major, minor,
                                            /*with_cuda_129=*/true)),
                  root.shape()),
              16);
  }
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfig32Bit) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY main {
  p0 = f32[2048,1024]{1,0} parameter(0)
  ROOT res = f32[2048,1024]{1,0} negate(p0)
}
)"));
  const HloInstruction& root = *module->entry_computation()->root_instruction();
  EXPECT_EQ(
      ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                                  root, TestGpuDeviceInfo::H100SXMDeviceInfo()),
                              root.shape()),
      4);

  EXPECT_EQ(
      ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                                  root, TestGpuDeviceInfo::B200SXMDeviceInfo()),
                              root.shape()),
      4);

  EXPECT_EQ(
      ComputeLoopFusionConfig(
          HloFusionAnalysis::Create(root, B200WithCUDA129()), root.shape()),
      8);

  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(
                    root, DeviceInfoForCc(9, 0, /*with_cuda_129=*/true)),
                root.shape()),
            4);
  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(
                    root, TestGpuDeviceInfo::AMDMI300DeviceInfo()),
                root.shape()),
            4);
  EXPECT_EQ(
      ComputeLoopFusionConfig(
          HloFusionAnalysis::Create(root, AMDMI300WithCUDA129()), root.shape()),
      4);

  constexpr std::array<std::pair<int, int>, 6> kComputeCapabilities = {{
      {10, 3},
      {10, 7},
      {11, 0},
      {12, 0},
      {12, 1},
      {13, 0},
  }};
  for (auto [major, minor] : kComputeCapabilities) {
    SCOPED_TRACE(absl::StrCat("sm_", major, "_", minor));
    EXPECT_EQ(ComputeLoopFusionConfig(
                  HloFusionAnalysis::Create(
                      root, DeviceInfoForCc(major, minor,
                                            /*with_cuda_129=*/false)),
                  root.shape()),
              4);
    EXPECT_EQ(ComputeLoopFusionConfig(
                  HloFusionAnalysis::Create(
                      root, DeviceInfoForCc(major, minor,
                                            /*with_cuda_129=*/true)),
                  root.shape()),
              8);
  }
}

TEST_F(GpuFusibleTest, FourBitTypeUnrolled16or32xOnBlackwell) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
e {
  n = s4[1024000] negate(s4[1024000] parameter(0))
})"));
  const HloInstruction& root = *module->entry_computation()->root_instruction();
  EXPECT_EQ(
      ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                                  root, TestGpuDeviceInfo::H100SXMDeviceInfo()),
                              root.shape()),
      4);
  EXPECT_EQ(
      ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                                  root, TestGpuDeviceInfo::B200SXMDeviceInfo()),
                              root.shape()),
      16);
  EXPECT_EQ(
      ComputeLoopFusionConfig(
          HloFusionAnalysis::Create(root, B200WithCUDA129()), root.shape()),
      32);
  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(
                    root, DeviceInfoForCc(12, 0, /*with_cuda_129=*/false)),
                root.shape()),
            16);
  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(
                    root, DeviceInfoForCc(12, 0, /*with_cuda_129=*/true)),
                root.shape()),
            32);
}

TEST_F(GpuFusibleTest, FourBitConcatenationUnrolled16or32xOnBlackwell) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
e {
  ROOT c = s4[2048000] concatenate(s4[1024000] parameter(0), s4[1024000] parameter(1)), dimensions={0}
})"));
  const HloInstruction& root = *module->entry_computation()->root_instruction();
  EXPECT_EQ(
      ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                                  root, TestGpuDeviceInfo::H100SXMDeviceInfo()),
                              root.shape()),
      4);
  EXPECT_EQ(
      ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                                  root, TestGpuDeviceInfo::B200SXMDeviceInfo()),
                              root.shape()),
      16);
  EXPECT_EQ(
      ComputeLoopFusionConfig(
          HloFusionAnalysis::Create(root, B200WithCUDA129()), root.shape()),
      32);
  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(
                    root, DeviceInfoForCc(12, 0, /*with_cuda_129=*/false)),
                root.shape()),
            16);
  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(
                    root, DeviceInfoForCc(12, 0, /*with_cuda_129=*/true)),
                root.shape()),
            32);
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfigForLoopReduce) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

max {
  p0 = f16[] parameter(0)
  p1 = f16[] parameter(1)
  ROOT add = f16[] maximum(p0, p1)
}

ENTRY main {
  p0 = f16[303104,8]{1,0} parameter(0)
  neg_inf = f16[] constant(-inf)
  ROOT res = f16[303104]{0} reduce(p0, neg_inf), dimensions={1}, to_apply=max
}
)"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  se::DeviceDescription device_info_h100{
      TestGpuDeviceInfo::H100SXMDeviceInfo()};
  auto analysis = HloFusionAnalysis::Create(*root, device_info_h100);
  auto config = ComputeLoopFusionConfig(analysis, root->shape());
  EXPECT_EQ(config, 4);

  se::DeviceDescription device_info_b200{
      TestGpuDeviceInfo::B200SXMDeviceInfo()};
  analysis = HloFusionAnalysis::Create(*root, device_info_b200);
  config = ComputeLoopFusionConfig(analysis, root->shape());
  EXPECT_EQ(config, 4);
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfigForLoopReduceWithSmallerOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT sum = f32[] add(p0, p1)
}

ENTRY main {
  p0 = f32[8,256,512]{2,1,0} parameter(0)
  zero = f32[] constant(0)
  ROOT res = f32[256,512]{1,0} reduce(p0, zero), dimensions={0}, to_apply=add
}
)"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  se::DeviceDescription device_info_h100{
      TestGpuDeviceInfo::H100SXMDeviceInfo()};
  HloFusionAnalysis analysis =
      HloFusionAnalysis::Create(*root, device_info_h100);
  EXPECT_EQ(ComputeLoopFusionConfig(analysis, root->shape()), 4);

  se::DeviceDescription device_info_b200{
      TestGpuDeviceInfo::B200SXMDeviceInfo()};
  analysis = HloFusionAnalysis::Create(*root, device_info_b200);
  EXPECT_EQ(ComputeLoopFusionConfig(analysis, root->shape()), 4);
}

TEST_F(GpuFusibleTest,
       ComputeLoopFusionConfigSkipsUnrollForSmallOutputOrSmallReduceInput) {
  se::DeviceDescription device_info_h100{
      TestGpuDeviceInfo::H100SXMDeviceInfo()};
  // Output elements (8,192) < min_threads (16,896 on H100), even though reduce
  // input elements (524,288) >= n_threads_max (270,336).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> small_output_module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT sum = f32[] add(p0, p1)
}

ENTRY main {
  p0 = f32[64,8192]{1,0} parameter(0)
  zero = f32[] constant(0)
  ROOT res = f32[8192]{0} reduce(p0, zero), dimensions={0}, to_apply=add
}
)"));
  const HloInstruction* small_output_root =
      small_output_module->entry_computation()->root_instruction();
  HloFusionAnalysis small_output_analysis =
      HloFusionAnalysis::Create(*small_output_root, device_info_h100);
  EXPECT_EQ(ComputeLoopFusionConfig(small_output_analysis,
                                    small_output_root->shape()),
            1);

  // Reduce input elements (131,072) < n_threads_max (270,336 on H100).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> small_input_module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT sum = f32[] add(p0, p1)
}

ENTRY main {
  p0 = f32[2,65536]{1,0} parameter(0)
  zero = f32[] constant(0)
  ROOT res = f32[65536]{0} reduce(p0, zero), dimensions={0}, to_apply=add
}
)"));
  const HloInstruction* small_input_root =
      small_input_module->entry_computation()->root_instruction();
  HloFusionAnalysis small_input_analysis =
      HloFusionAnalysis::Create(*small_input_root, device_info_h100);
  EXPECT_EQ(
      ComputeLoopFusionConfig(small_input_analysis, small_input_root->shape()),
      1);
}

TEST_F(GpuFusibleTest, GetMaxReduceInputElements) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> no_reduce_module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

fused_add {
  p0 = f32[128]{0} parameter(0)
  p1 = f32[128]{0} parameter(1)
  ROOT sum = f32[128]{0} add(p0, p1)
}

ENTRY main {
  p0 = f32[128]{0} parameter(0)
  p1 = f32[128]{0} parameter(1)
  ROOT fusion = f32[128]{0} fusion(p0, p1), kind=kLoop, calls=fused_add
}
)"));
  std::unique_ptr<HloFusionAdaptor> no_reduce_fusion =
      HloFusionAdaptor::ForInstruction(
          no_reduce_module->entry_computation()->root_instruction());
  EXPECT_EQ(GetMaxReduceInputElements(*no_reduce_fusion), std::nullopt);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> multi_reduce_module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT sum = f32[] add(p0, p1)
}

fused_reduces {
  p0 = f32[4,256]{1,0} parameter(0)
  p1 = f32[16,256]{1,0} parameter(1)
  zero = f32[] constant(0)
  r0 = f32[256]{0} reduce(p0, zero), dimensions={0}, to_apply=add
  r1 = f32[256]{0} reduce(p1, zero), dimensions={0}, to_apply=add
  ROOT sum = f32[256]{0} add(r0, r1)
}

ENTRY main {
  p0 = f32[4,256]{1,0} parameter(0)
  p1 = f32[16,256]{1,0} parameter(1)
  ROOT fusion = f32[256]{0} fusion(p0, p1), kind=kLoop, calls=fused_reduces
}
)"));
  std::unique_ptr<HloFusionAdaptor> multi_reduce_fusion =
      HloFusionAdaptor::ForInstruction(
          multi_reduce_module->entry_computation()->root_instruction());
  EXPECT_THAT(GetMaxReduceInputElements(*multi_reduce_fusion), Optional(4096));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unbounded_reduce_module,
                       ParseAndReturnUnverifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT sum = f32[] add(p0, p1)
}

fused_unbounded_reduce {
  p0 = f32[?,256]{1,0} parameter(0)
  zero = f32[] constant(0)
  ROOT r0 = f32[256]{0} reduce(p0, zero), dimensions={0}, to_apply=add
}

ENTRY main {
  p0 = f32[?,256]{1,0} parameter(0)
  ROOT fusion = f32[256]{0} fusion(p0), kind=kLoop, calls=fused_unbounded_reduce
}
)"));
  std::unique_ptr<HloFusionAdaptor> unbounded_reduce_fusion =
      HloFusionAdaptor::ForInstruction(
          unbounded_reduce_module->entry_computation()->root_instruction());
  EXPECT_EQ(GetMaxReduceInputElements(*unbounded_reduce_fusion), std::nullopt);
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfigForLoopPadFusion) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY main {
  param_0 = s8[512,128,128,6]{3,2,1,0} parameter(0)
  zero = s8[] constant(0)
  ROOT pad = s8[512,129,129,6]{3,2,1,0} pad(param_0, zero), padding=0_0x0_1x0_1x0_0
}
)"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  se::DeviceDescription device_info_h100{
      TestGpuDeviceInfo::H100SXMDeviceInfo()};
  auto analysis = HloFusionAnalysis::Create(*root, device_info_h100);
  auto config = ComputeLoopFusionConfig(analysis, root->shape());
  EXPECT_EQ(config, 8);

  se::DeviceDescription device_info_b200{
      TestGpuDeviceInfo::B200SXMDeviceInfo()};
  analysis = HloFusionAnalysis::Create(*root, device_info_b200);
  config = ComputeLoopFusionConfig(analysis, root->shape());
  // As we often cannot vectorize the loads, unrolling to more than factor 8
  // usually doesn't help and in fact we may hit register pressure.
  EXPECT_EQ(config, 8);
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfigForLoopTransposeSmallMinorDim) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY main {
  p0 = f16[256,2048,4]{2,1,0} parameter(0)
  ROOT res = f16[2048,256,4]{2,1,0} transpose(p0), dimensions={1,0,2}
}
)"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  se::DeviceDescription device_info_h100{
      TestGpuDeviceInfo::H100SXMDeviceInfo()};
  auto analysis = HloFusionAnalysis::Create(*root, device_info_h100);
  auto config = ComputeLoopFusionConfig(analysis, root->shape());
  EXPECT_EQ(config, 8);

  se::DeviceDescription device_info_b200{
      TestGpuDeviceInfo::B200SXMDeviceInfo()};
  analysis = HloFusionAnalysis::Create(*root, device_info_b200);
  config = ComputeLoopFusionConfig(analysis, root->shape());
  EXPECT_EQ(config, 8);
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfigForLoopTransposeLargerMinorDim) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY main {
  p0 = f16[256,2048,8]{2,1,0} parameter(0)
  ROOT res = f16[2048,256,8]{2,1,0} transpose(p0), dimensions={1,0,2}
}
)"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  se::DeviceDescription device_info_h100{
      TestGpuDeviceInfo::H100SXMDeviceInfo()};
  auto analysis = HloFusionAnalysis::Create(*root, device_info_h100);
  auto config = ComputeLoopFusionConfig(analysis, root->shape());
  EXPECT_EQ(config, 8);

  se::DeviceDescription device_info_b200{
      TestGpuDeviceInfo::B200SXMDeviceInfo()};
  analysis = HloFusionAnalysis::Create(*root, device_info_b200);
  config = ComputeLoopFusionConfig(analysis, root->shape());
  EXPECT_EQ(config, 8);
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfigForTransposeWithStridedLoads) {
  struct TestCase {
    absl::string_view type;
    int64_t input_minor_dim;
    int expected_h100;
    int expected_b200;
  };
  constexpr TestCase kTestCases[] = {
      // The store is limited to 64 bits or 4 elements.
      {"f32", 4, 4, 4},
      {"bf16", 4, 4, 4},
      {"s8", 4, 8, 8},
      // A large input minor dimension does not limit the store.
      {"bf16", 64, 8, 16},
  };
  for (const auto& [type, input_minor_dim, expected_h100, expected_b200] :
       kTestCases) {
    SCOPED_TRACE(absl::StrCat(type, " with input minor dim ", input_minor_dim));
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(absl::Substitute(
                             R"(
ENTRY main {
  p0 = $0[4096,8192,$1] parameter(0)
  ROOT res = $0[4096,$1,8192] transpose(p0), dimensions={0,2,1}
})",
                             type, input_minor_dim)));
    const HloInstruction& root =
        *module->entry_computation()->root_instruction();
    EXPECT_EQ(ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                  root, TestGpuDeviceInfo::H100SXMDeviceInfo())),
              expected_h100);
    EXPECT_EQ(ComputeLoopFusionConfig(
                  HloFusionAnalysis::Create(root, B200WithCUDA129())),
              expected_b200);
  }
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfigIgnoresScalarParams) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
ENTRY main {
  p0 = s8[4096,64,4096] parameter(0)
  i = s32[] parameter(1)
  zero = s32[] constant(0)
  ROOT slice = s8[4096,8,4096] dynamic-slice(p0, zero, i, zero), dynamic_slice_sizes={4096,8,4096}
})"));
  const HloInstruction& root = *module->entry_computation()->root_instruction();
  EXPECT_EQ(ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                root, TestGpuDeviceInfo::H100SXMDeviceInfo())),
            16);
  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(root, B200WithCUDA129())),
            32);
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfigForConcatWithShortOperands) {
  // A warp reads all 6 operands.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
ENTRY main {
  p0 = bf16[180224,44] parameter(0)
  p1 = bf16[180224,42] parameter(1)
  ROOT concat = bf16[180224,256] concatenate(p0, p0, p1, p1, p1, p1), dimensions={1}
})"));
  const HloInstruction& root = *module->entry_computation()->root_instruction();
  EXPECT_EQ(ComputeLoopFusionConfig(HloFusionAnalysis::Create(
                root, TestGpuDeviceInfo::H100SXMDeviceInfo())),
            4);
  EXPECT_EQ(ComputeLoopFusionConfig(
                HloFusionAnalysis::Create(root, B200WithCUDA129())),
            4);
}

TEST_F(GpuFusibleTest, ComputeLoopFusionConfigForConcatWithFewOperandsPerWarp) {
  constexpr absl::string_view kModules[] = {
      // Long operands.
      R"(
ENTRY main {
  p0 = bf16[22528,410] parameter(0)
  p1 = bf16[22528,408] parameter(1)
  ROOT concat = bf16[22528,2048] concatenate(p0, p0, p0, p0, p1), dimensions={1}
})",
      // Short operands, but only 2 of them. Two concatenates in the fusion
      // prevent the use of the concatenate emitter.
      R"(
fused {
  p0 = bf16[4194304,1] parameter(0)
  p1 = bf16[4194304,1] parameter(1)
  concat0 = bf16[4194304,2] concatenate(p0, p1), dimensions={1}
  concat1 = bf16[4194304,2] concatenate(p1, p0), dimensions={1}
  ROOT add = bf16[4194304,2] add(concat0, concat1)
}
ENTRY main {
  p0 = bf16[4194304,1] parameter(0)
  p1 = bf16[4194304,1] parameter(1)
  ROOT f = bf16[4194304,2] fusion(p0, p1), kind=kLoop, calls=fused
})",
      // Concatenate of the major dimension.
      R"(
ENTRY main {
  p0 = bf16[1,1048576] parameter(0)
  ROOT concat = bf16[6,1048576] concatenate(p0, p0, p0, p0, p0, p0), dimensions={0}
})"};
  const se::DeviceDescription device_info =
      TestGpuDeviceInfo::H100SXMDeviceInfo();
  for (absl::string_view hlo : kModules) {
    SCOPED_TRACE(hlo);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    auto analysis = HloFusionAnalysis::Create(
        *module->entry_computation()->root_instruction(), device_info);
    EXPECT_EQ(analysis.emitter_fusion_kind(),
              HloFusionAnalysis::EmitterFusionKind::kLoop);
    EXPECT_EQ(ComputeLoopFusionConfig(analysis), 8);
  }
}

TEST_F(GpuFusibleTest,
       ComputeLoopFusionConfigForLoopTransposeNonDefaultLayout) {
  HloModuleConfig module_config = GetModuleConfigForTest();
  module_config.mutable_debug_options()
      .set_xla_gpu_experimental_max_unroll_factor(16);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY main {
  p0 = s8[8,256,2048,2]{3,0,2,1} parameter(0)
  ROOT res = s8[8,2048,256,2]{3,0,2,1} transpose(p0), dimensions={0,2,1,3}
}
)",
                                                    module_config));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  se::DeviceDescription device_info_b200{
      TestGpuDeviceInfo::B200SXMDeviceInfo()};
  auto analysis = HloFusionAnalysis::Create(*root, device_info_b200);
  EXPECT_EQ(ComputeLoopFusionConfig(analysis, root->shape()), 16);
}

TEST_F(GpuFusibleTest,
       ComputeLoopFusionConfigForLoopTransposeEffectiveLargerMinorDim) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY main {
  p0 = f16[256,2048,4,2]{3,2,1,0} parameter(0)
  ROOT res = f16[2048,256,4,2]{3,2,1,0} transpose(p0), dimensions={1,0,2,3}
}
)"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  se::DeviceDescription device_info_h100{
      TestGpuDeviceInfo::H100SXMDeviceInfo()};
  auto analysis = HloFusionAnalysis::Create(*root, device_info_h100);
  auto config = ComputeLoopFusionConfig(analysis, root->shape());
  EXPECT_EQ(config, 8);

  se::DeviceDescription device_info_b200{
      TestGpuDeviceInfo::B200SXMDeviceInfo()};
  analysis = HloFusionAnalysis::Create(*root, device_info_b200);
  config = ComputeLoopFusionConfig(analysis, root->shape());
  EXPECT_EQ(config, 8);
}

TEST_F(GpuFusibleTest, ContainsScan) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  add = f32[] add(p0, p1)
  ROOT t = (f32[], f32[]) tuple(add, add)
}

scan_computation.1 {
  p0.1 = f32[10] parameter(0)
  c0.1 = f32[] constant(0)
  scan.1 = (f32[10], f32[]) scan(p0.1, c0.1), dimensions={0}, num_carries=1, to_apply=add
  ROOT gte.1 = f32[10] get-tuple-element(scan.1), index=0
}

scan_computation.2 {
  p0.2 = f32[10] parameter(0)
  c0.2 = f32[] constant(0)
  scan.2 = (f32[10], f32[]) scan(p0.2, c0.2), dimensions={0}, num_carries=1, to_apply=add
  ROOT gte.2 = f32[10] get-tuple-element(scan.2), index=0
}

nested_scan_computation {
  p0.3 = f32[10] parameter(0)
  ROOT nested_scan = f32[10] fusion(p0.3), kind=kLoop, calls=scan_computation.2
}

loop_computation {
  p0.4 = f32[10] parameter(0)
  ROOT mul = f32[10] multiply(p0.4, p0.4)
}

ENTRY main {
  p0 = f32[10] parameter(0)
  c = f32[] constant(0)
  scan_direct = (f32[10], f32[]) scan(p0, c), dimensions={0}, num_carries=1, to_apply=add
  scan_fusion = f32[10] fusion(p0), kind=kLoop, calls=scan_computation.1
  nested_scan_fusion = f32[10] fusion(p0), kind=kLoop, calls=nested_scan_computation
  loop_fusion = f32[10] fusion(p0), kind=kLoop, calls=loop_computation
  ROOT tuple = tuple(scan_direct, scan_fusion, nested_scan_fusion, loop_fusion)
}
)"));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* root = entry->root_instruction();
  EXPECT_TRUE(ContainsScan(*root->operand(0)));
  EXPECT_TRUE(ContainsScan(*root->operand(1)));
  EXPECT_TRUE(ContainsScan(*root->operand(2)));
  EXPECT_FALSE(ContainsScan(*root->operand(3)));
  EXPECT_FALSE(ContainsScan(*root));

  FusionInfoCache cache(device_description());
  EXPECT_TRUE(ContainsScan(*root->operand(0), &cache));
  EXPECT_TRUE(ContainsScan(*root->operand(1), &cache));
  EXPECT_TRUE(ContainsScan(*root->operand(2), &cache));
  EXPECT_FALSE(ContainsScan(*root->operand(3), &cache));
  EXPECT_FALSE(ContainsScan(*root, &cache));
  cache.Invalidate(root->operand(1));
  EXPECT_TRUE(ContainsScan(*root->operand(1), &cache));
}

TEST_F(GpuFusibleTest, ContainsSignificantReduce) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
significant_reduce_computation {
  p0.1 = f32[16] parameter(0)
  c0.1 = f32[] constant(0)
  ROOT reduce.1 = f32[] reduce(p0.1, c0.1), dimensions={0}, to_apply=scalar_add
}

small_reduce_computation {
  p0.2 = f32[15] parameter(0)
  c0.2 = f32[] constant(0)
  ROOT reduce.2 = f32[] reduce(p0.2, c0.2), dimensions={0}, to_apply=scalar_add
}

loop_computation {
  p0.3 = f32[16] parameter(0)
  ROOT mul = f32[16] multiply(p0.3, p0.3)
}

ENTRY main {
  p16 = f32[16] parameter(0)
  p15 = f32[15] parameter(1)
  p0_16 = f32[0,16] parameter(2)
  c = f32[] constant(0)
  significant_reduce = f32[] reduce(p16, c), dimensions={0}, to_apply=scalar_add
  small_reduce = f32[] reduce(p15, c), dimensions={0}, to_apply=scalar_add
  zero_extent_reduce = f32[0] reduce(p0_16, c), dimensions={1}, to_apply=scalar_add
  significant_reduce_fusion = f32[] fusion(p16), kind=kInput, calls=significant_reduce_computation
  small_reduce_fusion = f32[] fusion(p15), kind=kLoop, calls=small_reduce_computation
  loop_fusion = f32[16] fusion(p16), kind=kLoop, calls=loop_computation
  ROOT tuple = tuple(significant_reduce, small_reduce, significant_reduce_fusion, small_reduce_fusion, loop_fusion, zero_extent_reduce)
}
)")));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* root = entry->root_instruction();
  // Uncached checks: only reductions with reduction factor >= 16 (unfused or
  // inside a fusion) should be reported as significant reductions.
  EXPECT_TRUE(ContainsSignificantReduce(*root->operand(0)));
  EXPECT_FALSE(ContainsSignificantReduce(*root->operand(1)));
  EXPECT_TRUE(ContainsSignificantReduce(*root->operand(2)));
  EXPECT_FALSE(ContainsSignificantReduce(*root->operand(3)));
  EXPECT_FALSE(ContainsSignificantReduce(*root->operand(4)));
  EXPECT_FALSE(ContainsSignificantReduce(*root->operand(5)));
  EXPECT_FALSE(ContainsSignificantReduce(*root));

  // Verify that `FusionInfoCache` returns identical results (fast-pathing
  // non-fusions and caching fusion lookups) and recomputes after `Invalidate`.
  FusionInfoCache cache(device_description());
  EXPECT_TRUE(ContainsSignificantReduce(*root->operand(0), &cache));
  EXPECT_FALSE(ContainsSignificantReduce(*root->operand(1), &cache));
  EXPECT_TRUE(ContainsSignificantReduce(*root->operand(2), &cache));
  EXPECT_FALSE(ContainsSignificantReduce(*root->operand(3), &cache));
  EXPECT_FALSE(ContainsSignificantReduce(*root->operand(4), &cache));
  EXPECT_FALSE(ContainsSignificantReduce(*root->operand(5), &cache));
  EXPECT_FALSE(ContainsSignificantReduce(*root, &cache));
  cache.Invalidate(root->operand(2));
  EXPECT_TRUE(ContainsSignificantReduce(*root->operand(2), &cache));
}

TEST_F(GpuFusibleTest, GetMinReduceInputElements) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
multi_reduce_computation {
  p0.1 = f32[128] parameter(0)
  p1.1 = f32[32] parameter(1)
  c0.1 = f32[] constant(0)
  r_large = f32[] reduce(p0.1, c0.1), dimensions={0}, to_apply=scalar_add
  r_small = f32[] reduce(p1.1, c0.1), dimensions={0}, to_apply=scalar_add
  ROOT sum = f32[] add(r_large, r_small)
}

single_reduce_computation {
  p0.2 = f32[64] parameter(0)
  c0.2 = f32[] constant(0)
  ROOT r = f32[] reduce(p0.2, c0.2), dimensions={0}, to_apply=scalar_add
}

nested_reduce_computation {
  p0.3 = f32[64] parameter(0)
  ROOT nested = f32[] fusion(p0.3), kind=kLoop, calls=single_reduce_computation
}

loop_computation {
  p0.4 = f32[16] parameter(0)
  ROOT mul = f32[16] multiply(p0.4, p0.4)
}

ENTRY main {
  p16 = f32[16] parameter(0)
  p32 = f32[32] parameter(1)
  p64 = f32[64] parameter(2)
  p128 = f32[128] parameter(3)
  p0_16 = f32[0,16] parameter(4)
  c = f32[] constant(0)
  direct_reduce = f32[] reduce(p16, c), dimensions={0}, to_apply=scalar_add
  zero_extent_reduce = f32[0] reduce(p0_16, c), dimensions={1}, to_apply=scalar_add
  multi_reduce_fusion = f32[] fusion(p128, p32), kind=kLoop, calls=multi_reduce_computation
  nested_reduce_fusion = f32[] fusion(p64), kind=kLoop, calls=nested_reduce_computation
  loop_fusion = f32[16] fusion(p16), kind=kLoop, calls=loop_computation
  ROOT tuple = tuple(direct_reduce, zero_extent_reduce, multi_reduce_fusion, nested_reduce_fusion, loop_fusion)
}
)")));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* root = entry->root_instruction();
  EXPECT_THAT(GetMinReduceInputElements(*root->operand(0)), Optional(16));
  EXPECT_EQ(GetMinReduceInputElements(*root->operand(1)), std::nullopt);
  EXPECT_THAT(GetMinReduceInputElements(*root->operand(2)), Optional(32));
  EXPECT_THAT(GetMinReduceInputElements(*root->operand(3)), Optional(64));
  EXPECT_EQ(GetMinReduceInputElements(*root->operand(4)), std::nullopt);
  EXPECT_EQ(GetMinReduceInputElements(*root), std::nullopt);

  FusionInfoCache cache(device_description());
  EXPECT_THAT(GetMinReduceInputElements(*root->operand(0), &cache),
              Optional(16));
  EXPECT_EQ(GetMinReduceInputElements(*root->operand(1), &cache), std::nullopt);
  EXPECT_THAT(GetMinReduceInputElements(*root->operand(2), &cache),
              Optional(32));
  EXPECT_THAT(GetMinReduceInputElements(*root->operand(3), &cache),
              Optional(64));
  EXPECT_EQ(GetMinReduceInputElements(*root->operand(4), &cache), std::nullopt);
  EXPECT_EQ(GetMinReduceInputElements(*root, &cache), std::nullopt);
  cache.Invalidate(root->operand(2));
  EXPECT_THAT(GetMinReduceInputElements(*root->operand(2), &cache),
              Optional(32));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
