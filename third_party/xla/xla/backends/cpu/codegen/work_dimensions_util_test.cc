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
#include "xla/layout_util.h"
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
  // Layoutless shape iterates dimensions 0..rank-1 (default row major order).
  Shape no_layout = ShapeUtil::MakeShape(F32, {2, 5, 8});
  LayoutUtil::ClearLayout(&no_layout);
  ASSERT_FALSE(no_layout.has_layout());
  WorkDimensions no_layout_dims = GetCpuWorkDimensions(no_layout, no_layout, 4);
  EXPECT_EQ(no_layout_dims.num_work_groups.x, 4u);
  EXPECT_THAT(no_layout_dims.work_tile_size.dimensions, ElementsAre(3, 8));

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

TEST_F(WorkDimensionsUtilTest, ZeroElementFastConcatAndOutputFusionHero) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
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
  const auto* fusion =
      Cast<HloFusionInstruction>(mod->entry_computation()->root_instruction());
  const HloInstruction* hero = FindCpuConcatenateFusionHero(*fusion);
  ASSERT_NE(hero, nullptr);
  EXPECT_EQ(hero->opcode(), HloOpcode::kConcatenate);
  WorkDimensions dims =
      GetCpuConcatenateWorkDimensions(*fusion, GetCpuLoopFusionSpec(*fusion));
  EXPECT_EQ(dims.num_work_groups.x, 1u);
  EXPECT_THAT(dims.work_tile_size.dimensions, IsEmpty());
}

}  // namespace
}  // namespace xla::cpu
