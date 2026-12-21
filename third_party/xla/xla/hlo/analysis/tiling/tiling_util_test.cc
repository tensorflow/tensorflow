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

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::EndsWith;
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

}  // namespace
}  // namespace xla
