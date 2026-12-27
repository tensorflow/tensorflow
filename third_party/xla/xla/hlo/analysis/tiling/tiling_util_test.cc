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

#include "xla/hlo/analysis/tiling/tiling_util.h"

#include <cstdint>
#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/types/source_location.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"
#include "xla/xla.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::IsEmpty;
using ::testing::Property;

using TilingUtilTest = HloHardwareIndependentTestBase;

TEST_F(TilingUtilTest, IsSameShapeMultiOutputFusion_SameShapes) {
  const char* hlo_string = R"(
    HloModule m

    f {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,20] parameter(1)
      ROOT tuple = (f32[10,20], f32[10,20]) tuple(p0, p1)
    }

    ENTRY entry {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,20] parameter(1)
      ROOT fusion = (f32[10,20], f32[10,20]) fusion(p0, p1), kind=kLoop, calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_TRUE(
      IsSameShapeMultiOutputFusion(adaptor->GetRoots(), Shape::Equal()));
}

TEST_F(TilingUtilTest, IsSameShapeMultiOutputFusion_DifferentShapes) {
  const char* hlo_string = R"(
    HloModule m

    f {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,21] parameter(1)
      ROOT tuple = (f32[10,20], f32[10,21]) tuple(p0, p1)
    }

    ENTRY entry {
      p0 = f32[10,20] parameter(0)
      p1 = f32[10,21] parameter(1)
      ROOT fusion = (f32[10,20], f32[10,21]) fusion(p0, p1), kind=kLoop, calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_FALSE(
      IsSameShapeMultiOutputFusion(adaptor->GetRoots(), Shape::Equal()));
}

TEST_F(TilingUtilTest, IsSameShapeMultiOutputFusion_CustomComparator) {
  const char* hlo_string = R"(
    HloModule m

    f {
      p0 = f32[10,20] parameter(0)
      p1 = s32[10,20] parameter(1)
      ROOT tuple = (f32[10,20], s32[10,20]) tuple(p0, p1)
    }

    ENTRY entry {
      p0 = f32[10,20] parameter(0)
      p1 = s32[10,20] parameter(1)
      ROOT fusion = (f32[10,20], s32[10,20]) fusion(p0, p1), kind=kLoop, calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_TRUE(IsSameShapeMultiOutputFusion(adaptor->GetRoots(),
                                           Shape::Equal().IgnoreElementType()));
}

TEST_F(TilingUtilTest, IsSameShapeMultiOutputFusion_SingleOutput) {
  const char* hlo_string = R"(
    HloModule m

    f {
      ROOT p0 = f32[10,20] parameter(0)
    }

    ENTRY entry {
      p0 = f32[10,20] parameter(0)
      ROOT fusion = f32[10,20] fusion(p0), kind=kLoop, calls=f
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  EXPECT_FALSE(
      IsSameShapeMultiOutputFusion(adaptor->GetRoots(), Shape::Equal()));
}

TEST_F(TilingUtilTest, GetCheckedPaddedTileSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY entry {
      ROOT p0 = f32[64,64] parameter(0)
    }
  )"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  constexpr int64_t kMaxElements = 1024;
  EXPECT_THAT(GetCheckedPaddedTileSizes(*root, {3, 16, 5}, kMaxElements),
              IsOkAndHolds(ElementsAre(4, 16, 8)));
  EXPECT_THAT(GetCheckedPaddedTileSizes(*root, {32, 32}, kMaxElements),
              IsOkAndHolds(ElementsAre(32, 32)));
  auto expect_bad_tile = [](const absl::Status& status,
                            absl::string_view expected_msg) {
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), expected_msg);
    EXPECT_THAT(status.GetSourceLocations(),
                ElementsAre(Property(&absl::SourceLocation::file_name,
                                     EndsWith("tiling_util_test.cc"))));
  };
  expect_bad_tile(
      BadTileError(*root, {0, 16}, "sizes must be > 0"),
      "Bad tile for p0: sizes must be > 0 (tile {0,16}, shape f32[64,64])");
  expect_bad_tile(
      GetCheckedPaddedTileSizes(*root, {32, 64}, kMaxElements).status(),
      "Bad tile for p0: padded tile exceeds the 1024-element limit "
      "(tile {32,64}, shape f32[64,64])");
}

TEST_F(TilingUtilTest, IsExperimentalTilingOptionEnabled) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY entry {
      ROOT p0 = f32[64] parameter(0)
    }
  )"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsExperimentalTilingOptionEnabled(
      *root, DebugOptions::EXPERIMENTAL_TILING_OPTION_LOW_PADDING));

  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_LOW_PADDING);
  EXPECT_TRUE(IsExperimentalTilingOptionEnabled(
      *root, DebugOptions::EXPERIMENTAL_TILING_OPTION_LOW_PADDING));

  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_experimental_tiling_options();
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_ALL);
  EXPECT_TRUE(IsExperimentalTilingOptionEnabled(
      *root, DebugOptions::EXPERIMENTAL_TILING_OPTION_LOW_PADDING));
}

TEST_F(TilingUtilTest, GetSequentialDimensions_DotAndScaledDot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> dot_module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY entry {
      lhs = f32[4,8,16] parameter(0)
      rhs = f32[8,16,32] parameter(1)
      ROOT d = f32[4,32] dot(lhs, rhs),
          lhs_contracting_dims={1,2}, rhs_contracting_dims={0,1}
    }
  )"));
  EXPECT_THAT(
      GetSequentialDimensions(
          *dot_module->entry_computation()->root_instruction()),
      ElementsAre(SequentialDimension{2, 8}, SequentialDimension{3, 16}));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> scaled_dot_module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY entry {
      lhs = f32[1024,512] parameter(0)
      rhs = f32[64,512] parameter(1)
      lhs_scale = f32[32,2] parameter(2)
      rhs_scale = f32[64,512] parameter(3)
      ROOT d = f32[1024,64] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
          lhs_contracting_dims={1}, rhs_contracting_dims={1}
    }
  )"));
  EXPECT_THAT(GetSequentialDimensions(
                  *scaled_dot_module->entry_computation()->root_instruction()),
              ElementsAre(SequentialDimension{2, 512}));
}

TEST_F(TilingUtilTest, GetSequentialDimensions_Reduce) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_1d,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY entry {
      p = f32[8,16] parameter(0)
      zero = f32[] constant(0)
      ROOT r = f32[8] reduce(p, zero), dimensions={1}, to_apply=sum
    }
  )"));
  EXPECT_THAT(GetSequentialDimensions(
                  *module_1d->entry_computation()->root_instruction()),
              ElementsAre(SequentialDimension{1, 16}));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_2d,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY entry {
      p = f32[4,8,16] parameter(0)
      zero = f32[] constant(0)
      ROOT r = f32[8] reduce(p, zero), dimensions={0,2}, to_apply=sum
    }
  )"));
  EXPECT_THAT(
      GetSequentialDimensions(
          *module_2d->entry_computation()->root_instruction()),
      ElementsAre(SequentialDimension{1, 4}, SequentialDimension{2, 16}));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> variadic_module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      z = f32[] parameter(2)
      w = f32[] parameter(3)
      a = f32[] add(x, z)
      b = f32[] add(y, w)
      ROOT pair = (f32[], f32[]) tuple(a, b)
    }
    ENTRY entry {
      p = f32[8,16] parameter(0)
      zero = f32[] constant(0)
      ROOT r = (f32[8], f32[8]) reduce(p, p, zero, zero),
          dimensions={1}, to_apply=sum
    }
  )"));
  EXPECT_THAT(GetSequentialDimensions(
                  *variadic_module->entry_computation()->root_instruction()),
              ElementsAre(SequentialDimension{1, 16}));
}

TEST_F(TilingUtilTest, GetSequentialDimensions_RaggedDot) {
  // kRaggedBatch
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> batch_module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY entry {
      lhs = bf16[2,64,9] parameter(0)
      rhs = bf16[2,9,8] parameter(1)
      gs = s64[2] parameter(2)
      ROOT rd = bf16[2,64,8] ragged-dot(lhs, rhs, gs),
          lhs_batch_dims={0}, rhs_batch_dims={0},
          lhs_contracting_dims={2}, rhs_contracting_dims={1},
          lhs_ragged_dims={0}
    }
  )"));
  EXPECT_THAT(GetSequentialDimensions(
                  *batch_module->entry_computation()->root_instruction()),
              ElementsAre(SequentialDimension{3, 9}));

  // kRaggedNonContracting
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> non_contracting_module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY entry {
      lhs = f32[256,128] parameter(0)
      rhs = f32[8,128,64] parameter(1)
      gs = s32[8] parameter(2)
      ROOT rd = f32[256,64] ragged-dot(lhs, rhs, gs),
          lhs_contracting_dims={1}, rhs_contracting_dims={1},
          lhs_ragged_dims={0}, rhs_group_dims={0}
    }
  )"));
  EXPECT_THAT(
      GetSequentialDimensions(
          *non_contracting_module->entry_computation()->root_instruction()),
      ElementsAre(SequentialDimension{2, 8}, SequentialDimension{3, 128}));

  // kRaggedContracting
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> contracting_module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY entry {
      lhs = f32[128,256] parameter(0)
      rhs = f32[256,64] parameter(1)
      gs = s32[8] parameter(2)
      ROOT rd = f32[8,128,64] ragged-dot(lhs, rhs, gs),
          lhs_contracting_dims={1}, rhs_contracting_dims={0},
          lhs_ragged_dims={1}
    }
  )"));
  EXPECT_THAT(GetSequentialDimensions(
                  *contracting_module->entry_computation()->root_instruction()),
              ElementsAre(SequentialDimension{3, 256}));
}

TEST_F(TilingUtilTest, GetSequentialDimensions_Scan) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    add {
      x = f32[4] parameter(0)
      y = f32[4] parameter(1)
      a = f32[4] add(x, y)
      ROOT t = (f32[4], f32[4]) tuple(a, a)
    }
    ENTRY entry {
      p = f32[4,16] parameter(0)
      init = f32[4] parameter(1)
      ROOT s = (f32[4,16], f32[4]) scan(p, init), dimensions={1},
          num_carries=1, is_associative=true, to_apply=add
    }
  )"));
  EXPECT_THAT(
      GetSequentialDimensions(*module->entry_computation()->root_instruction()),
      IsEmpty());
}

TEST_F(TilingUtilTest, GetSequentialDimensions_NonSequentialOps) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY entry {
      c = f32[8,16] constant(0)
      ROOT n = f32[8,16] negate(c)
    }
  )"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(GetSequentialDimensions(*root), IsEmpty());
  EXPECT_THAT(GetSequentialDimensions(*root->operand(0)), IsEmpty());
}

}  // namespace
}  // namespace xla
