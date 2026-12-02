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

#include "xla/backends/cpu/codegen/work_dimensions_util.h"

#include <cstdint>
#include <limits>
#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

using WorkDimensionsUtilTest = HloHardwareIndependentTestBase;

TEST_F(WorkDimensionsUtilTest, GetCpuWorkDimensionsEdgeCases) {
  // Leading physical dimension folding with partial tail vs exact division.
  const Shape folded_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 8, 5}, {1, 2, 0});
  CpuWorkPartitioner folded_part =
      CpuWorkPartitioner::ForLoopShape(folded_shape, folded_shape);
  CpuWorkPartition p4 = folded_part.Partition(4);
  EXPECT_EQ(p4.num_work_groups, 4);
  EXPECT_EQ(p4.partitioned_dim_size, 10);
  EXPECT_EQ(p4.split_tile_size, 3);
  EXPECT_TRUE(p4.has_in_bounds_guard);
  CpuWorkPartition p5 = folded_part.Partition(5);
  EXPECT_EQ(p5.num_work_groups, 5);
  EXPECT_EQ(p5.split_tile_size, 2);
  EXPECT_FALSE(p5.has_in_bounds_guard);

  // Non array, scalar, and zero element shapes return default 1 workgroup with
  // empty tile dimensions.
  const Shape f32_vec = ShapeUtil::MakeShape(F32, {8});
  for (const Shape& degenerate :
       {ShapeUtil::MakeTupleShape({f32_vec}), ShapeUtil::MakeTokenShape(),
        ShapeUtil::MakeShape(F32, {}), ShapeUtil::MakeShape(F32, {8, 0})}) {
    WorkDimensions dims = GetCpuWorkDimensions(degenerate, degenerate, 4);
    EXPECT_EQ(dims.num_work_groups.x, 1u);
    EXPECT_THAT(dims.work_tile_size.dimensions, IsEmpty());
  }

  // Nonpositive requested workgroup counts clamp to a single workgroup.
  for (int64_t requested : {int64_t{0}, int64_t{-3}}) {
    WorkDimensions dims = GetCpuWorkDimensions(f32_vec, f32_vec, requested);
    EXPECT_EQ(dims.num_work_groups.x, 1u);
    EXPECT_THAT(dims.work_tile_size.dimensions, ElementsAre(8));
  }

  // Sub byte policy aligns tile size vs forcing a single workgroup, and tuple
  // outputs use the narrowest packed sub byte leaf (ignoring byte stored PRED).
  const Shape mixed_output = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(PRED, {6, 3}), ShapeUtil::MakeShape(S4, {6, 3}),
       ShapeUtil::MakeShape(S2, {6, 3})});
  EXPECT_EQ(GetMaxSubByteElementsPerByte(mixed_output), 4);
  const Shape s4_shape =
      ShapeUtil::MakeShapeWithDenseLayout(S4, {6, 3}, {1, 0});
  EXPECT_EQ(GetCpuWorkDimensions(s4_shape, s4_shape, 4,
                                 SubByteWorkGroupPolicy::kForceSingleWorkGroup)
                .num_work_groups.x,
            1u);
  WorkDimensions aligned = GetCpuWorkDimensions(
      s4_shape, mixed_output, 3, SubByteWorkGroupPolicy::kAlignTileToByte);
  EXPECT_EQ(aligned.num_work_groups.x, 2u);
  EXPECT_THAT(aligned.work_tile_size.dimensions, ElementsAre(4, 3));

  CpuWorkPartition s4_p2 =
      CpuWorkPartitioner::ForLoopShape(s4_shape, s4_shape).Partition(2);
  EXPECT_EQ(s4_p2.num_work_groups, 2);
  EXPECT_EQ(s4_p2.partitioned_dim_size, 6);
  EXPECT_EQ(s4_p2.split_tile_size, 4);
  EXPECT_TRUE(s4_p2.has_in_bounds_guard);
}

TEST_F(WorkDimensionsUtilTest, GetCpuFusionWorkGroupCountGuards) {
  auto count_for = [&](absl::string_view config) -> absl::StatusOr<int64_t> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> mod,
                     ParseAndReturnVerifiedModule(absl::Substitute(
                         R"hlo(
      HloModule m
      fused {
        p0 = f32[16] parameter(0)
        ROOT r = f32[16] negate(p0)
      }
      ENTRY main {
        p0 = f32[16] parameter(0)
        ROOT f = f32[16] fusion(p0), kind=kLoop, calls=fused$0
      }
    )hlo",
                         config)));
    return GetCpuFusionWorkGroupCount(*Cast<HloFusionInstruction>(
        mod->entry_computation()->root_instruction()));
  };

  EXPECT_THAT(count_for(""), absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(
      count_for(R"(, backend_config={"outer_dimension_partitions":[]})"),
      absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(
      count_for(R"(, backend_config={"outer_dimension_partitions":["3","4"]})"),
      absl_testing::IsOkAndHolds(12));
  EXPECT_THAT(
      count_for(R"(, backend_config={"outer_dimension_partitions":["0","4"]})"),
      absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(
      count_for(
          R"(, backend_config={"outer_dimension_partitions":["-2","-3"]})"),
      absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(
      count_for(
          R"(, backend_config={"outer_dimension_partitions":["4294967296","4294967296"]})"),
      absl_testing::IsOkAndHolds(std::numeric_limits<int64_t>::max()));
}

TEST_F(WorkDimensionsUtilTest, ConcatenatePartitionerAndOutputFusionHero) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> fast_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fast_concat
    ENTRY main {
      p0 = f32[6,3]{1,0} parameter(0)
      neg = f32[6,5]{1,0} negate(f32[6,5]{1,0} parameter(1))
      ROOT c = f32[6,8]{1,0} concatenate(p0, neg), dimensions={1}
    }
  )hlo"));
  CpuWorkPartitioner fast_part = CpuWorkPartitioner::ForInstruction(
      *fast_mod->entry_computation()->root_instruction());
  EXPECT_TRUE(fast_part.is_fast_concatenate());
  EXPECT_EQ(fast_part.max_work_groups(), 6);
  CpuWorkPartition fast_p4 = fast_part.Partition(4);
  EXPECT_EQ(fast_p4.num_work_groups, 4);
  EXPECT_EQ(fast_p4.partitioned_dim_size, 6);
  EXPECT_EQ(fast_p4.split_tile_size, 2);
  EXPECT_FALSE(fast_p4.has_in_bounds_guard);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> zero_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule zero_elem_fast_concat
    fused {
      p0 = f32[8,0]{1,0} parameter(0)
      p1 = f32[8,0]{1,0} parameter(1)
      ROOT c = f32[8,0]{1,0} concatenate(p0, p1), dimensions={1}
    }
    ENTRY main {
      p0 = f32[8,0]{1,0} parameter(0)
      p1 = f32[8,0]{1,0} parameter(1)
      ROOT f = f32[8,0]{1,0} fusion(p0, p1), kind=kOutput, calls=fused,
          backend_config={"outer_dimension_partitions":["4"]}
    }
  )hlo"));
  const auto* zero_fusion = Cast<HloFusionInstruction>(
      zero_mod->entry_computation()->root_instruction());
  const HloInstruction* hero = FindCpuConcatenateFusionHero(*zero_fusion);
  ASSERT_NE(hero, nullptr);
  EXPECT_EQ(hero->opcode(), HloOpcode::kConcatenate);
  EXPECT_EQ(CpuWorkPartitioner::ForInstruction(*zero_fusion).max_work_groups(),
            1);
  WorkDimensions dims = GetCpuConcatenateWorkDimensions(
      *zero_fusion, GetCpuLoopFusionSpec(*zero_fusion));
  EXPECT_EQ(dims.num_work_groups.x, 1u);
  EXPECT_THAT(dims.work_tile_size.dimensions, IsEmpty());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hero_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule concat_epilogue
    fused {
      p0 = f32[5,8]{1,0} parameter(0)
      p1 = f32[3,8]{1,0} parameter(1)
      bias = f32[8,8]{1,0} parameter(2)
      c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={0}
      ROOT out = f32[8,8]{1,0} add(c, bias)
    }
    ENTRY main {
      p0 = f32[5,8]{1,0} parameter(0)
      p1 = f32[3,8]{1,0} parameter(1)
      bias = f32[8,8]{1,0} parameter(2)
      ROOT f = f32[8,8]{1,0} fusion(p0, p1, bias), kind=kLoop, calls=fused
    }
  )hlo"));
  CpuWorkPartitioner hero_part = CpuWorkPartitioner::ForInstruction(
      *hero_mod->entry_computation()->root_instruction());
  EXPECT_FALSE(hero_part.is_fast_concatenate());
  EXPECT_THAT(hero_part.indexing_shape().dimensions(), ElementsAre(5, 8));
}

TEST_F(WorkDimensionsUtilTest, DynamicUpdateSliceFusionDetection) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> valid_dus_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule valid_dus
    fused {
      base = f32[16,8]{1,0} parameter(0)
      delta = f32[2,8]{1,0} parameter(1)
      idx = s32[] parameter(2)
      zero = s32[] constant(0)
      cur = f32[2,8]{1,0} dynamic-slice(base, idx, zero),
          dynamic_slice_sizes={2,8}
      upd = f32[2,8]{1,0} add(cur, delta)
      ROOT out = f32[16,8]{1,0} dynamic-update-slice(base, upd, idx, zero)
    }
    ENTRY main {
      base = f32[16,8]{1,0} parameter(0)
      delta = f32[2,8]{1,0} parameter(1)
      idx = s32[] parameter(2)
      ROOT f = f32[16,8]{1,0} fusion(base, delta, idx), kind=kLoop, calls=fused
    }
  )hlo"));
  const auto* valid_dus = Cast<HloFusionInstruction>(
      valid_dus_mod->entry_computation()->root_instruction());
  EXPECT_TRUE(IsCpuDynamicUpdateSliceFusion(*valid_dus));
  EXPECT_THAT(CpuWorkPartitioner::ForInstruction(*valid_dus)
                  .indexing_shape()
                  .dimensions(),
              ElementsAre(2, 8));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> racing_dus_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule racing_dus
    fused {
      base = f32[16,8]{1,0} parameter(0)
      idx = s32[] parameter(1)
      zero = s32[] constant(0)
      sl = f32[2,8]{1,0} slice(base), slice={[0:2], [0:8]}
      ROOT out = f32[16,8]{1,0} dynamic-update-slice(base, sl, idx, zero)
    }
    ENTRY main {
      base = f32[16,8]{1,0} parameter(0)
      idx = s32[] parameter(1)
      ROOT f = f32[16,8]{1,0} fusion(base, idx), kind=kLoop, calls=fused
    }
  )hlo"));
  const auto* racing_dus = Cast<HloFusionInstruction>(
      racing_dus_mod->entry_computation()->root_instruction());
  EXPECT_FALSE(IsCpuDynamicUpdateSliceFusion(*racing_dus));
  EXPECT_THAT(CpuWorkPartitioner::ForInstruction(*racing_dus)
                  .indexing_shape()
                  .dimensions(),
              ElementsAre(16, 8));
}

}  // namespace
}  // namespace xla::cpu
