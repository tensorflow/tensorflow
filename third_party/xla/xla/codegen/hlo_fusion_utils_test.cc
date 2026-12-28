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

#include "xla/codegen/hlo_fusion_utils.h"

#include <memory>
#include <optional>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/inlined_vector.h"
#include "absl/status/status_matchers.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Optional;

HloFusionSpec MakeRootFusionSpec(const HloInstruction& fusion) {
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForInstruction(&fusion);
  absl::InlinedVector<HloInstructionAdaptor, 2> roots = adaptor->GetRoots();
  absl::InlinedVector<HloInstructionAdaptor, 2> heroes = roots;
  return HloFusionSpec(std::move(adaptor), std::move(roots), std::move(heroes));
}

using HloFusionUtilsTest = HloHardwareIndependentTestBase;

TEST_F(HloFusionUtilsTest, FastCpuConcatenateCopyAndOuterDim) {
  // Fast copy supported when concatenating along minor dim with matching
  // parameter layouts; outer dim is the most major physical dimension (dim 0).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> minor_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fast_concat_minor
    fused {
      p0 = f32[8,3]{1,0} parameter(0)
      p1 = f32[8,5]{1,0} parameter(1)
      ROOT c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={1}
    }
    ENTRY main {
      p0 = f32[8,3]{1,0} parameter(0)
      p1 = f32[8,5]{1,0} parameter(1)
      ROOT f = f32[8,8]{1,0} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  const HloInstruction* minor_fusion =
      minor_mod->entry_computation()->root_instruction();
  HloFusionSpec minor_spec = MakeRootFusionSpec(*minor_fusion);
  EXPECT_TRUE(CanEmitFastCpuConcatenateCopy(minor_spec));
  EXPECT_THAT(
      GetFastCpuConcatenateOuterDimSize(*minor_fusion->fused_expression_root()),
      Optional(8));
  EXPECT_THAT(GetConcatenateIndexingShape(minor_spec).dimensions(),
              ElementsAre(8, 5));

  // Concatenating along the most major physical dimension still uses fast copy,
  // but has no outer dimension to partition across workgroups.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> major_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fast_concat_major
    fused {
      p0 = f32[3,8]{1,0} parameter(0)
      p1 = f32[5,8]{1,0} parameter(1)
      ROOT c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={0}
    }
    ENTRY main {
      p0 = f32[3,8]{1,0} parameter(0)
      p1 = f32[5,8]{1,0} parameter(1)
      ROOT f = f32[8,8]{1,0} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  const HloInstruction* major_fusion =
      major_mod->entry_computation()->root_instruction();
  HloFusionSpec major_spec = MakeRootFusionSpec(*major_fusion);
  EXPECT_TRUE(CanEmitFastCpuConcatenateCopy(major_spec));
  EXPECT_THAT(
      GetFastCpuConcatenateOuterDimSize(*major_fusion->fused_expression_root()),
      Eq(std::nullopt));

  // Column major layout {0,1}: dim 1 is the most major physical dimension.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> col_major_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fast_concat_col_major
    fused {
      p0 = f32[3,12]{0,1} parameter(0)
      p1 = f32[5,12]{0,1} parameter(1)
      ROOT c = f32[8,12]{0,1} concatenate(p0, p1), dimensions={0}
    }
    ENTRY main {
      p0 = f32[3,12]{0,1} parameter(0)
      p1 = f32[5,12]{0,1} parameter(1)
      ROOT f = f32[8,12]{0,1} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  const HloInstruction* col_fusion =
      col_major_mod->entry_computation()->root_instruction();
  EXPECT_TRUE(CanEmitFastCpuConcatenateCopy(MakeRootFusionSpec(*col_fusion)));
  EXPECT_THAT(
      GetFastCpuConcatenateOuterDimSize(*col_fusion->fused_expression_root()),
      Optional(12));

  // Zero element concatenates still report their outer physical dimension when
  // one exists so fast copy eligibility is preserved.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> zero_elem_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fast_concat_zero_elem
    fused {
      p0 = f32[8,0]{1,0} parameter(0)
      p1 = f32[8,0]{1,0} parameter(1)
      ROOT c = f32[8,0]{1,0} concatenate(p0, p1), dimensions={1}
    }
    ENTRY main {
      p0 = f32[8,0]{1,0} parameter(0)
      p1 = f32[8,0]{1,0} parameter(1)
      ROOT f = f32[8,0]{1,0} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  EXPECT_THAT(
      GetFastCpuConcatenateOuterDimSize(*zero_elem_mod->entry_computation()
                                             ->root_instruction()
                                             ->fused_expression_root()),
      Optional(8));

  // Packed sub byte element types, mismatched operand layouts, and non
  // parameter operands are rejected.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sub_byte_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule sub_byte_concat
    fused {
      p0 = s4[8,4]{1,0} parameter(0)
      p1 = s4[8,4]{1,0} parameter(1)
      ROOT c = s4[8,8]{1,0} concatenate(p0, p1), dimensions={1}
    }
    ENTRY main {
      p0 = s4[8,4]{1,0} parameter(0)
      p1 = s4[8,4]{1,0} parameter(1)
      ROOT f = s4[8,8]{1,0} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  EXPECT_FALSE(CanEmitFastCpuConcatenateCopy(MakeRootFusionSpec(
      *sub_byte_mod->entry_computation()->root_instruction())));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> layout_mismatch_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule mismatched_layout_concat
    fused {
      p0 = f32[8,4]{1,0} parameter(0)
      p1 = f32[8,4]{0,1} parameter(1)
      ROOT c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={1}
    }
    ENTRY main {
      p0 = f32[8,4]{1,0} parameter(0)
      p1 = f32[8,4]{0,1} parameter(1)
      ROOT f = f32[8,8]{1,0} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  EXPECT_FALSE(CanEmitFastCpuConcatenateCopy(MakeRootFusionSpec(
      *layout_mismatch_mod->entry_computation()->root_instruction())));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> non_param_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule non_param_concat
    fused {
      p0 = f32[8,4]{1,0} parameter(0)
      neg = f32[8,4]{1,0} negate(p0)
      ROOT c = f32[8,8]{1,0} concatenate(p0, neg), dimensions={1}
    }
    ENTRY main {
      p0 = f32[8,4]{1,0} parameter(0)
      ROOT f = f32[8,8]{1,0} fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"));
  EXPECT_FALSE(CanEmitFastCpuConcatenateCopy(MakeRootFusionSpec(
      *non_param_mod->entry_computation()->root_instruction())));
}

TEST_F(HloFusionUtilsTest, GetLoopFusionIndexingShapeArrayAndTupleRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> array_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule loop_array
    fused {
      p0 = f32[4,8]{1,0} parameter(0)
      ROOT out = f32[4,8]{1,0} negate(p0)
    }
    ENTRY main {
      p0 = f32[4,8]{1,0} parameter(0)
      ROOT f = f32[4,8]{1,0} fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"));
  EXPECT_THAT(GetLoopFusionIndexingShape(
                  MakeRootFusionSpec(
                      *array_mod->entry_computation()->root_instruction()))
                  .dimensions(),
              ElementsAre(4, 8));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> tuple_root_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule loop_tuple_root
    add_pair {
      lhs0 = f32[] parameter(0)
      lhs1 = s32[] parameter(1)
      rhs0 = f32[] parameter(2)
      rhs1 = s32[] parameter(3)
      ROOT t = (f32[], s32[]) tuple(f32[] add(lhs0, rhs0), s32[] add(lhs1, rhs1))
    }
    fused {
      p0 = f32[6,5,3]{2,1,0} parameter(0)
      p1 = s32[6,5,3]{2,1,0} parameter(1)
      c0 = f32[] constant(0.0)
      c1 = s32[] constant(0)
      ROOT r = (f32[6,3]{1,0}, s32[6,3]{1,0}) reduce(p0, p1, c0, c1),
        dimensions={1}, to_apply=add_pair
    }
    ENTRY main {
      p0 = f32[6,5,3]{2,1,0} parameter(0)
      p1 = s32[6,5,3]{2,1,0} parameter(1)
      ROOT f = (f32[6,3]{1,0}, s32[6,3]{1,0}) fusion(p0, p1),
        kind=kLoop, calls=fused
    }
  )hlo"));
  EXPECT_THAT(GetLoopFusionIndexingShape(
                  MakeRootFusionSpec(
                      *tuple_root_mod->entry_computation()->root_instruction()))
                  .dimensions(),
              ElementsAre(6, 3));
}

TEST_F(HloFusionUtilsTest, FindHero) {
  // Multi operand elementwise epilogue resolves the unique concatenate hero.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hero_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule concat_binary_epilogue
    fused {
      p0 = f32[8,4]{1,0} parameter(0)
      p1 = f32[8,4]{1,0} parameter(1)
      bias = f32[8,8]{1,0} parameter(2)
      c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={1}
      ROOT sum = f32[8,8]{1,0} add(c, bias)
    }
    ENTRY main {
      p0 = f32[8,4]{1,0} parameter(0)
      p1 = f32[8,4]{1,0} parameter(1)
      bias = f32[8,8]{1,0} parameter(2)
      ROOT f = f32[8,8]{1,0} fusion(p0, p1, bias), kind=kLoop, calls=fused
    }
  )hlo"));
  std::unique_ptr<HloFusionAdaptor> hero_adaptor =
      HloFusionAdaptor::ForInstruction(
          hero_mod->entry_computation()->root_instruction());
  std::optional<HloInstructionAdaptor> found =
      FindHero(hero_adaptor->GetRoots().front(), [](const HloInstruction& n) {
        return n.opcode() == HloOpcode::kConcatenate;
      });
  ASSERT_TRUE(found.has_value());
  EXPECT_EQ(found->opcode(), HloOpcode::kConcatenate);

  // A reachable non elementwise user disqualifies the candidate hero.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> disqualified_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule concat_non_trivial_user
    fused {
      p0 = f32[8,4]{1,0} parameter(0)
      p1 = f32[8,4]{1,0} parameter(1)
      c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={1}
      neg = f32[8,8]{1,0} negate(c)
      sliced = f32[4,8]{1,0} slice(c), slice={[0:4], [0:8]}
      ROOT out = (f32[8,8]{1,0}, f32[4,8]{1,0}) tuple(neg, sliced)
    }
    ENTRY main {
      p0 = f32[8,4]{1,0} parameter(0)
      p1 = f32[8,4]{1,0} parameter(1)
      ROOT f = (f32[8,8]{1,0}, f32[4,8]{1,0}) fusion(p0, p1),
        kind=kLoop, calls=fused
    }
  )hlo"));
  std::unique_ptr<HloFusionAdaptor> disqualified_adaptor =
      HloFusionAdaptor::ForInstruction(
          disqualified_mod->entry_computation()->root_instruction());
  EXPECT_THAT(FindHero(disqualified_adaptor->GetRoots().front(),
                       [](const HloInstruction& n) {
                         return n.opcode() == HloOpcode::kConcatenate;
                       }),
              Eq(std::nullopt));
}

TEST_F(HloFusionUtilsTest, CanEmitFusedDynamicUpdateSliceValidDusFusion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fusion

    fused_computation {
      param_0.1 = s32[6]{0} parameter(0)
      bitcast = s32[2,3]{1,0} bitcast(param_0.1)
      zero = s32[] constant(0)
      param_1.1 = s32[] parameter(1)
      dynamic-slice = s32[1,1]{1,0} dynamic-slice(bitcast, param_1.1, zero),
        dynamic_slice_sizes={1,1}
      one = s32[] constant(1)
      bitcasted_one = s32[1,1]{1,0} bitcast(one)
      add = s32[1,1]{1,0} add(dynamic-slice, bitcasted_one)
      dynamic-update-slice = s32[2,3]{1,0} dynamic-update-slice(
        bitcast, add, param_1.1, zero)
      ROOT bitcast.1 = s32[6]{0} bitcast(dynamic-update-slice)
    }

    ENTRY main {
      param_0 = s32[6]{0} parameter(0)
      param_1 = s32[] parameter(1)
      ROOT fusion = s32[6]{0} fusion(param_0, param_1),
        kind=kLoop, calls=fused_computation
    }
  )hlo"));
  HloFusionSpec spec =
      MakeRootFusionSpec(*module->entry_computation()->root_instruction());
  EXPECT_TRUE(IsDynamicUpdateSliceFusion(spec));
  EXPECT_THAT(CanEmitFusedDynamicUpdateSlice(spec.fusion()),
              IsOkAndHolds(true));
  EXPECT_THAT(GetDynamicUpdateSliceIndexingShape(spec).dimensions(),
              ElementsAre(1, 1));
}

TEST_F(HloFusionUtilsTest,
       CanEmitFusedDynamicUpdateSliceElementwiseOnPathToParameter) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fusion

    fused_computation {
      param_0.1 = s32[2,3]{1,0} parameter(0)
      neg = s32[2,3]{1,0} negate(param_0.1)
      zero = s32[] constant(0)
      param_1.1 = s32[] parameter(1)
      dynamic-slice = s32[1,1]{1,0} dynamic-slice(neg, param_1.1, zero),
        dynamic_slice_sizes={1,1}
      one = s32[] constant(1)
      bitcasted_one = s32[1,1]{1,0} bitcast(one)
      add = s32[1,1]{1,0} add(dynamic-slice, bitcasted_one)
      dynamic-update-slice = s32[2,3]{1,0} dynamic-update-slice(
        neg, add, param_1.1, zero)
      ROOT bitcast.1 = s32[6]{0} bitcast(dynamic-update-slice)
    }

    ENTRY main {
      param_0 = s32[2,3]{1,0} parameter(0)
      param_1 = s32[] parameter(1)
      ROOT fusion = s32[6]{0} fusion(param_0, param_1),
        kind=kLoop, calls=fused_computation
    }
  )hlo"));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_THAT(CanEmitFusedDynamicUpdateSlice(*adaptor), IsOkAndHolds(false));
  EXPECT_FALSE(CanTileDynamicUpdateSliceInPlace(*adaptor));
}

TEST_F(HloFusionUtilsTest,
       CanTileDynamicUpdateSliceInPlaceAllowsMatchingReadModifyWrite) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    fused {
      p0 = f32[64] parameter(0)
      p1 = f32[10] parameter(1)
      off = s32[] parameter(2)
      ds = f32[10] dynamic-slice(p0, off), dynamic_slice_sizes={10}
      upd = f32[10] add(ds, p1)
      ROOT dus = f32[64] dynamic-update-slice(p0, upd, off)
    }
    ENTRY main {
      p0 = f32[64] parameter(0)
      p1 = f32[10] parameter(1)
      off = s32[] parameter(2)
      ROOT f = f32[64] fusion(p0, p1, off), kind=kCustom, calls=fused
    }
  )hlo"));
  EXPECT_TRUE(
      CanTileDynamicUpdateSliceInPlace(*HloFusionAdaptor::ForInstruction(
          module->entry_computation()->root_instruction())));
}

TEST_F(HloFusionUtilsTest,
       CanTileDynamicUpdateSliceInPlaceRejectsBitcastWrappedRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    fused {
      p0 = f32[64] parameter(0)
      p1 = f32[10] parameter(1)
      off = s32[] parameter(2)
      dus = f32[64] dynamic-update-slice(p0, p1, off)
      ROOT bc = f32[8,8] bitcast(dus)
    }
    ENTRY main {
      p0 = f32[64] parameter(0)
      p1 = f32[10] parameter(1)
      off = s32[] parameter(2)
      ROOT f = f32[8,8] fusion(p0, p1, off), kind=kCustom, calls=fused
    }
  )hlo"));
  EXPECT_FALSE(
      CanTileDynamicUpdateSliceInPlace(*HloFusionAdaptor::ForInstruction(
          module->entry_computation()->root_instruction())));
}

TEST_F(HloFusionUtilsTest,
       CanTileDynamicUpdateSliceInPlaceRejectsNonParameterBase) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    fused {
      p0 = f32[64] parameter(0)
      neg = f32[64] negate(p0)
      p1 = f32[10] parameter(1)
      off = s32[] parameter(2)
      ROOT dus = f32[64] dynamic-update-slice(neg, p1, off)
    }
    ENTRY main {
      p0 = f32[64] parameter(0)
      p1 = f32[10] parameter(1)
      off = s32[] parameter(2)
      ROOT f = f32[64] fusion(p0, p1, off), kind=kCustom, calls=fused
    }
  )hlo"));
  EXPECT_FALSE(
      CanTileDynamicUpdateSliceInPlace(*HloFusionAdaptor::ForInstruction(
          module->entry_computation()->root_instruction())));
}

TEST_F(HloFusionUtilsTest,
       CanTileDynamicUpdateSliceInPlaceRejectsMixedMultiOutputRoots) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    fused {
      p0 = f32[64] parameter(0)
      p1 = f32[10] parameter(1)
      off = s32[] parameter(2)
      dus = f32[64] dynamic-update-slice(p0, p1, off)
      neg = f32[10] negate(p1)
      ROOT t = (f32[64], f32[10]) tuple(dus, neg)
    }
    ENTRY main {
      p0 = f32[64] parameter(0)
      p1 = f32[10] parameter(1)
      off = s32[] parameter(2)
      ROOT f = (f32[64], f32[10]) fusion(p0, p1, off), kind=kCustom, calls=fused
    }
  )hlo"));
  EXPECT_FALSE(
      CanTileDynamicUpdateSliceInPlace(*HloFusionAdaptor::ForInstruction(
          module->entry_computation()->root_instruction())));
}

}  // namespace
}  // namespace xla
