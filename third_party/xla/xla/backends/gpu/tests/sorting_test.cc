/* Copyright 2020 The OpenXLA Authors.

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

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "Eigen/Core"
#include "xla/backends/gpu/hlo/transforms/sort_rewriter.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::Values;
using ::testing::WithParamInterface;

class TypeSupportTest : public HloInterpreterReferenceMixin<HloTestBase>,
                        public ::testing::WithParamInterface<PrimitiveType> {};

TEST_P(TypeSupportTest, SortSupportsType) {
  constexpr char kHloTemplate[] = R"(
compare {
p.0.lhs = $0[] parameter(0)
p.0.rhs = $0[] parameter(1)
ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}

ENTRY test {
p0 = $0[32]{0} parameter(0)
ROOT sort = $0[32]{0} sort(p0), dimensions={0}, is_stable=false,
to_apply=compare
})";
  // It's OK to set kAlways, because we want to check support, not heuristics.
  // kAlways does not change what's supported, it only forces the rewrite to
  // happen if it is supported.
  SortRewriter::SetSortModeForTestingOnly(SortRewriter::Mode::kAlways);
  std::string hlo = absl::Substitute(
      kHloTemplate, primitive_util::LowercasePrimitiveTypeName(GetParam()));
  // We expect that all types except PRED and F8 types are rewritten to a custom
  // call.
  bool rewrite = GetParam() != PRED && GetParam() != S4 && GetParam() != U4 &&
                 !primitive_util::IsF8Type(GetParam());
  std::string check = rewrite ? "CHECK: custom-call" : "CHECK-NOT: custom-call";
  MatchOptimizedHlo(hlo, check);
  EXPECT_TRUE(RunAndCompare(hlo, ErrorSpec{0, 0}));
}

INSTANTIATE_TEST_SUITE_P(
    , TypeSupportTest,
    // 4bit types like U4, S4, or F4E2M1FN are currently not supported.
    // F8E8M0FNU cannot represent NaNs and fails the test below.
    ::testing::ValuesIn({
        PRED,                                              // boolean
        S4,         S8,     S16,      S32,           S64,  // signed
        U4,         U8,     U16,      U32,           U64,  // unsigned
        F8E5M2,     F8E4M3, F8E4M3FN, F8E4M3B11FNUZ, F8E3M4, F8E5M2FNUZ,
        F8E4M3FNUZ, F16,    BF16,     F32,           F64  // floating point
    }),
    [](const ::testing::TestParamInfo<TypeSupportTest::ParamType>& info) {
      return primitive_util::LowercasePrimitiveTypeName(info.param);
    });

class SortingTest : public HloInterpreterReferenceMixin<HloTestBase> {
 protected:
  SortingTest() = default;
};

TEST_F(SortingTest, Regression1) {
  const char* hlo_text = R"(
HloModule TestModule

compare {
  p.0.lhs = f32[] parameter(0)
  p.0.rhs = f32[] parameter(1)
  ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}


ENTRY TestComputation {
  x = f32[3, 2]{1, 0} parameter(0)
  tr = f32[2, 3]{1, 0} transpose(x), dimensions={1,0}
  b = f32[3, 2]{0, 1} bitcast(tr)
  ROOT sort = f32[3, 2]{0, 1} sort(b), dimensions={1}, to_apply=compare
}

)";

  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{1e-5, 1e-5}));
}

TEST_F(SortingTest, PackedElementType) {
  const char* hlo_text = R"(
    HloModule module

    sorting_computation {
      %lhs_update_0 = s4[] parameter(2)
      %rhs_update_0 = s4[] parameter(3)
      %lhs_permutation = s32[] parameter(4)
      %rhs_permutation = s32[] parameter(5)
      %lhs_key = s32[] parameter(0)
      %rhs_key = s32[] parameter(1)
      ROOT %compare.2 = pred[] compare(%lhs_key, %rhs_key), direction=LT
    }

    ENTRY main {
      p0 = s32[16384]{0} parameter(0)
      p1 = s4[16384]{0} parameter(1)
      iota = s32[16384]{0} iota(), iota_dimension=0
      ROOT sort = (s32[16384]{0}, s4[16384]{0}, s32[16384]{0}) sort(p0, p1, iota), dimensions={0}, is_stable=true, to_apply=sorting_computation
    }
  )";
  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{1e-5, 1e-5}));
}

TEST_F(SortingTest, SortFusionWithIotaOperand) {
  const char* hlo_text = R"(
    HloModule module

    sorting_computation {
      %lhs_key = s32[] parameter(0)
      %rhs_key = s32[] parameter(1)
      %lhs_index = s32[] parameter(2)
      %rhs_index = s32[] parameter(3)
      %lt_key = pred[] compare(%lhs_key, %rhs_key), direction=LT
      %gt_key = pred[] compare(%rhs_key, %lhs_key), direction=LT
      %eq_key = pred[] compare(%lt_key, %gt_key), direction=EQ
      %lt_index = pred[] compare(%lhs_index, %rhs_index), direction=LT
      ROOT res = pred[] select(%eq_key, %lt_index, %lt_key)
    }

    sort_fusion {
      p0 = s32[16384]{0} parameter(0)
      iota = s32[16384]{0} iota(), iota_dimension=0
      ROOT sort = (s32[16384]{0}, s32[16384]{0}) sort(p0, iota), dimensions={0}, is_stable=false, to_apply=sorting_computation
    }

    ENTRY main {
      p = s32[16384]{0} parameter(0)
      ROOT fusion = (s32[16384]{0}, s32[16384]{0}) fusion(p), kind=kCustom, calls=sort_fusion
    }
  )";
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{1e-5, 1e-5}));
}

TEST_F(SortingTest, SortFusionWithIotaOperandTinySortDim) {
  const char* hlo_text = R"(
    HloModule module

    sorting_computation {
      %lhs_key = s32[] parameter(0)
      %rhs_key = s32[] parameter(1)
      %lhs_index = s32[] parameter(2)
      %rhs_index = s32[] parameter(3)
      %lt_key = pred[] compare(%lhs_key, %rhs_key), direction=LT
      %gt_key = pred[] compare(%rhs_key, %lhs_key), direction=LT
      %eq_key = pred[] compare(%lt_key, %gt_key), direction=EQ
      %lt_index = pred[] compare(%lhs_index, %rhs_index), direction=LT
      ROOT res = pred[] select(%eq_key, %lt_index, %lt_key)
    }

    sort_fusion {
      p0 = s32[2]{0} parameter(0)
      iota = s32[2]{0} iota(), iota_dimension=0
      ROOT sort = (s32[2]{0}, s32[2]{0}) sort(p0, iota), dimensions={0}, is_stable=false, to_apply=sorting_computation
    }

    ENTRY main {
      p = s32[2]{0} parameter(0)
      ROOT fusion = (s32[2]{0}, s32[2]{0}) fusion(p), kind=kCustom, calls=sort_fusion
    }
  )";
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{1e-5, 1e-5}));
}

// A sort dimension of size 1 needs no comparisons, but the iota operand still
// has to be written to its output buffer.
TEST_F(SortingTest, SortFusionWithIotaOperandSortDimOfSizeOne) {
  const char* hlo_text = R"(
    HloModule module

    compare {
      p.0.lhs = f32[] parameter(0)
      p.0.rhs = f32[] parameter(1)
      p.1.lhs = s32[] parameter(2)
      p.1.rhs = s32[] parameter(3)
      ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
    }

    sort_fusion {
      p0 = f32[3,1]{1,0} parameter(0)
      iota = s32[3,1]{1,0} iota(), iota_dimension=0
      ROOT sort = (f32[3,1]{1,0}, s32[3,1]{1,0}) sort(p0, iota),
          dimensions={1}, to_apply=compare
    }

    ENTRY main {
      p = f32[3,1]{1,0} parameter(0)
      ROOT fusion = (f32[3,1]{1,0}, s32[3,1]{1,0}) fusion(p), kind=kCustom,
          calls=sort_fusion
    }
  )";
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{0, 0}));
}

TEST_F(SortingTest, MultiStageNonDefaultLayout) {
  const char* hlo_text = R"(
    HloModule module

    compare {
      p.0.lhs = s64[] parameter(0)
      p.0.rhs = s64[] parameter(1)
      p.1.lhs = s64[] parameter(2)
      p.1.rhs = s64[] parameter(3)
      p.2.lhs = s64[] parameter(4)
      p.2.rhs = s64[] parameter(5)
      p.3.lhs = s64[] parameter(6)
      p.3.rhs = s64[] parameter(7)
      lt_key = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
      eq_key = pred[] compare(p.0.lhs, p.0.rhs), direction=EQ
      lt_idx = pred[] compare(p.1.lhs, p.1.rhs), direction=LT
      ROOT res = pred[] select(eq_key, lt_idx, lt_key)
    }

    sort_fusion {
      p0 = s64[2, 2048]{0, 1} parameter(0)
      iota = s64[2, 2048]{0, 1} iota(), iota_dimension=1
      ROOT sort = (s64[2, 2048]{0, 1}, s64[2, 2048]{0, 1},
                   s64[2, 2048]{0, 1}, s64[2, 2048]{0, 1})
          sort(p0, iota, iota, iota), dimensions={1}, is_stable=false,
          to_apply=compare
    }

    ENTRY main {
      p0 = s64[2, 2048]{0, 1} parameter(0)
      ROOT fusion = (s64[2, 2048]{0, 1}, s64[2, 2048]{0, 1},
                     s64[2, 2048]{0, 1}, s64[2, 2048]{0, 1})
          fusion(p0), kind=kCustom, calls=sort_fusion
    }
  )";
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{0, 0}));
}

// The sort dimension is larger than the tile size (at most 4096 elements) and
// not a multiple of it, so the tiled kernels have blocks that sort a full tile
// as well as blocks that sort the partial last tile.
TEST_F(SortingTest, SortFusionWithPartialLastTile) {
  const char* hlo_text = R"(
    HloModule module

    compare {
      p.0.lhs = s32[] parameter(0)
      p.0.rhs = s32[] parameter(1)
      p.1.lhs = s32[] parameter(2)
      p.1.rhs = s32[] parameter(3)
      lt_key = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
      eq_key = pred[] compare(p.0.lhs, p.0.rhs), direction=EQ
      lt_idx = pred[] compare(p.1.lhs, p.1.rhs), direction=LT
      ROOT res = pred[] select(eq_key, lt_idx, lt_key)
    }

    sort_fusion {
      p0 = s32[3,5000]{1,0} parameter(0)
      iota = s32[3,5000]{1,0} iota(), iota_dimension=1
      ROOT sort = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) sort(p0, iota),
          dimensions={1}, is_stable=false, to_apply=compare
    }

    ENTRY main {
      p0 = s32[3,5000]{1,0} parameter(0)
      ROOT fusion = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) fusion(p0),
          kind=kCustom, calls=sort_fusion
    }
  )";
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{0, 0}));
}

class SortKernelReuseTest : public SortingTest,
                            public WithParamInterface<const char*> {};

// Sorts share kernels when they are identical. Each module has sorts that look
// alike but need different kernels, so a wrongly shared kernel gives a wrong
// result here.
TEST_P(SortKernelReuseTest, SimilarSortsKeepTheirOwnKernels) {
  EXPECT_TRUE(RunAndCompareNoHloPasses(GetParam(), ErrorSpec{0, 0}));
}

INSTANTIATE_TEST_SUITE_P(
    Modules, SortKernelReuseTest,
    Values(
        // fusion.0 and fusion.1 are identical. The others differ from them in
        // the shape, the iota dimension or the position of the iota operand.
        R"(
    HloModule module

    compare {
      p.0.lhs = s32[] parameter(0)
      p.0.rhs = s32[] parameter(1)
      p.1.lhs = s32[] parameter(2)
      p.1.rhs = s32[] parameter(3)
      lt_key = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
      eq_key = pred[] compare(p.0.lhs, p.0.rhs), direction=EQ
      lt_idx = pred[] compare(p.1.lhs, p.1.rhs), direction=LT
      ROOT res = pred[] select(eq_key, lt_idx, lt_key)
    }

    sort_fusion.0 {
      p0 = s32[3,5000]{1,0} parameter(0)
      iota = s32[3,5000]{1,0} iota(), iota_dimension=1
      ROOT sort = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) sort(p0, iota),
          dimensions={1}, is_stable=false, to_apply=compare
    }

    sort_fusion.1 {
      p0 = s32[3,5000]{1,0} parameter(0)
      iota = s32[3,5000]{1,0} iota(), iota_dimension=1
      ROOT sort = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) sort(p0, iota),
          dimensions={1}, is_stable=false, to_apply=compare
    }

    sort_fusion.2 {
      p0 = s32[3,700]{1,0} parameter(0)
      iota = s32[3,700]{1,0} iota(), iota_dimension=1
      ROOT sort = (s32[3,700]{1,0}, s32[3,700]{1,0}) sort(p0, iota),
          dimensions={1}, is_stable=false, to_apply=compare
    }

    sort_fusion.3 {
      p0 = s32[3,5000]{1,0} parameter(0)
      iota = s32[3,5000]{1,0} iota(), iota_dimension=0
      ROOT sort = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) sort(p0, iota),
          dimensions={1}, is_stable=false, to_apply=compare
    }

    sort_fusion.4 {
      p0 = s32[3,5000]{1,0} parameter(0)
      iota = s32[3,5000]{1,0} iota(), iota_dimension=1
      ROOT sort = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) sort(iota, p0),
          dimensions={1}, is_stable=false, to_apply=compare
    }

    ENTRY main {
      p0 = s32[3,5000]{1,0} parameter(0)
      p1 = s32[3,5000]{1,0} parameter(1)
      p2 = s32[3,700]{1,0} parameter(2)
      fusion.0 = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) fusion(p0),
          kind=kCustom, calls=sort_fusion.0
      fusion.1 = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) fusion(p1),
          kind=kCustom, calls=sort_fusion.1
      fusion.2 = (s32[3,700]{1,0}, s32[3,700]{1,0}) fusion(p2),
          kind=kCustom, calls=sort_fusion.2
      fusion.3 = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) fusion(p0),
          kind=kCustom, calls=sort_fusion.3
      fusion.4 = (s32[3,5000]{1,0}, s32[3,5000]{1,0}) fusion(p1),
          kind=kCustom, calls=sort_fusion.4
      keys.0 = s32[3,5000]{1,0} get-tuple-element(fusion.0), index=0
      indices.0 = s32[3,5000]{1,0} get-tuple-element(fusion.0), index=1
      keys.1 = s32[3,5000]{1,0} get-tuple-element(fusion.1), index=0
      indices.1 = s32[3,5000]{1,0} get-tuple-element(fusion.1), index=1
      keys.2 = s32[3,700]{1,0} get-tuple-element(fusion.2), index=0
      indices.2 = s32[3,700]{1,0} get-tuple-element(fusion.2), index=1
      keys.3 = s32[3,5000]{1,0} get-tuple-element(fusion.3), index=0
      indices.3 = s32[3,5000]{1,0} get-tuple-element(fusion.3), index=1
      indices.4 = s32[3,5000]{1,0} get-tuple-element(fusion.4), index=0
      keys.4 = s32[3,5000]{1,0} get-tuple-element(fusion.4), index=1
      ROOT result = (s32[3,5000]{1,0}, s32[3,5000]{1,0}, s32[3,5000]{1,0},
          s32[3,5000]{1,0}, s32[3,700]{1,0}, s32[3,700]{1,0}, s32[3,5000]{1,0},
          s32[3,5000]{1,0}, s32[3,5000]{1,0}, s32[3,5000]{1,0}) tuple(
          keys.0, indices.0, keys.1, indices.1, keys.2, indices.2, keys.3,
          indices.3, indices.4, keys.4)
    }
  )",
        // The two comparators differ only in the sign of a constant.
        R"(
    HloModule module

    compare_ascending {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      scale = f32[] constant(0.5)
      scaled_lhs = f32[] multiply(lhs, scale)
      scaled_rhs = f32[] multiply(rhs, scale)
      ROOT lt = pred[] compare(scaled_lhs, scaled_rhs), direction=LT
    }

    compare_descending {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      scale = f32[] constant(-0.5)
      scaled_lhs = f32[] multiply(lhs, scale)
      scaled_rhs = f32[] multiply(rhs, scale)
      ROOT lt = pred[] compare(scaled_lhs, scaled_rhs), direction=LT
    }

    ENTRY main {
      p0 = f32[3,64]{1,0} parameter(0)
      p1 = f32[3,64]{1,0} parameter(1)
      ascending = f32[3,64]{1,0} sort(p0), dimensions={1},
          to_apply=compare_ascending
      descending = f32[3,64]{1,0} sort(p1), dimensions={1},
          to_apply=compare_descending
      ROOT result = (f32[3,64]{1,0}, f32[3,64]{1,0}) tuple(
          ascending, descending)
    }
  )"));

// Tests multi-tile bitonic sort when the sort dimension has full tiles and a
// partial trailing tile across multiple outer stages with iota operands.
TEST_F(SortingTest, SortFusionWithMultipleTilesAndPartialTile) {
  const char* hlo_text = R"(
    HloModule module

    compare {
      p.0.lhs = s64[] parameter(0)
      p.0.rhs = s64[] parameter(1)
      p.1.lhs = s64[] parameter(2)
      p.1.rhs = s64[] parameter(3)
      p.2.lhs = s64[] parameter(4)
      p.2.rhs = s64[] parameter(5)
      p.3.lhs = s64[] parameter(6)
      p.3.rhs = s64[] parameter(7)
      lt_key = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
      eq_key = pred[] compare(p.0.lhs, p.0.rhs), direction=EQ
      lt_idx = pred[] compare(p.1.lhs, p.1.rhs), direction=LT
      ROOT res = pred[] select(eq_key, lt_idx, lt_key)
    }

    sort_fusion {
      p0 = s64[2, 2500]{1, 0} parameter(0)
      iota = s64[2, 2500]{1, 0} iota(), iota_dimension=1
      ROOT sort = (s64[2, 2500]{1, 0}, s64[2, 2500]{1, 0},
                   s64[2, 2500]{1, 0}, s64[2, 2500]{1, 0})
          sort(p0, iota, iota, iota), dimensions={1}, is_stable=false,
          to_apply=compare
    }

    ENTRY main {
      p0 = s64[2, 2500]{1, 0} parameter(0)
      ROOT fusion = (s64[2, 2500]{1, 0}, s64[2, 2500]{1, 0},
                     s64[2, 2500]{1, 0}, s64[2, 2500]{1, 0})
          fusion(p0), kind=kCustom, calls=sort_fusion
    }
  )";
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{0, 0}));
}

// Tests multi-tile cluster-synchronized bitonic sort when the sort dimension is
// a multiple of the per-block tile size (1024 elements for 4 x s64) but not a
// multiple of the cluster tile size (2048 elements for a cluster of 2 blocks),
// hitting the 12.5% cluster padding limit (7 tiles / 8 cluster-padded tiles)
// and leaving a trailing out-of-bounds block in the last cluster.
TEST_F(SortingTest, SortFusionWithPartialClusterFullTiles) {
  const char* hlo_text = R"(
    HloModule module

    compare {
      p.0.lhs = s64[] parameter(0)
      p.0.rhs = s64[] parameter(1)
      p.1.lhs = s64[] parameter(2)
      p.1.rhs = s64[] parameter(3)
      p.2.lhs = s64[] parameter(4)
      p.2.rhs = s64[] parameter(5)
      p.3.lhs = s64[] parameter(6)
      p.3.rhs = s64[] parameter(7)
      lt_key = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
      eq_key = pred[] compare(p.0.lhs, p.0.rhs), direction=EQ
      lt_idx = pred[] compare(p.1.lhs, p.1.rhs), direction=LT
      ROOT res = pred[] select(eq_key, lt_idx, lt_key)
    }

    sort_fusion {
      p0 = s64[25, 7168]{1, 0} parameter(0)
      iota = s64[25, 7168]{1, 0} iota(), iota_dimension=1
      ROOT sort = (s64[25, 7168]{1, 0}, s64[25, 7168]{1, 0},
                   s64[25, 7168]{1, 0}, s64[25, 7168]{1, 0})
          sort(p0, iota, iota, iota), dimensions={1}, is_stable=false,
          to_apply=compare
    }

    ENTRY main {
      p0 = s64[25, 7168]{1, 0} parameter(0)
      ROOT fusion = (s64[25, 7168]{1, 0}, s64[25, 7168]{1, 0},
                     s64[25, 7168]{1, 0}, s64[25, 7168]{1, 0})
          fusion(p0), kind=kCustom, calls=sort_fusion
    }
  )";
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{0, 0}));
}

TEST_F(SortingTest, SortFusionMultiStageWithPartialTile) {
  const char* hlo_text = R"(
    HloModule module

    compare {
      p.0.lhs = f32[] parameter(0)
      p.0.rhs = f32[] parameter(1)
      ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
    }

    sort_fusion {
      p0 = f32[2, 10000]{1, 0} parameter(0)
      ROOT sort = f32[2, 10000]{1, 0} sort(p0), dimensions={1}, to_apply=compare
    }

    ENTRY main {
      p0 = f32[2, 10000]{1, 0} parameter(0)
      ROOT fusion = f32[2, 10000]{1, 0} fusion(p0),
          kind=kCustom, calls=sort_fusion
    }
  )";
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{0, 0}));
}

struct ClusterSortCase {
  std::string name;
  std::string elem_type;
  std::string shape;
};

class ClusterSortFusionTest : public HloInterpreterReferenceMixin<HloTestBase>,
                              public WithParamInterface<ClusterSortCase> {};

TEST_P(ClusterSortFusionTest, SortsCorrectly) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule module

    compare {
      p.0.lhs = $0[] parameter(0)
      p.0.rhs = $0[] parameter(1)
      ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
    }

    sort_fusion {
      p0 = $1 parameter(0)
      ROOT sort = $1 sort(p0), dimensions={1}, to_apply=compare
    }

    ENTRY main {
      p0 = $1 parameter(0)
      ROOT fusion = $1 fusion(p0), kind=kCustom, calls=sort_fusion
    }
  )";
  const ClusterSortCase& test_case = GetParam();
  std::string hlo_text =
      absl::Substitute(kHloTemplate, test_case.elem_type, test_case.shape);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{0, 0}));
}

INSTANTIATE_TEST_SUITE_P(
    , ClusterSortFusionTest,
    Values(
        // Trailing partial tile with a single element (tail_tile_stages == 0).
        ClusterSortCase{"SingleElementTrailingTile", "f32",
                        "f32[12, 61441]{1, 0}"},
        // Trailing cluster with one full tile (4096) and one partial tile
        // (2560).
        ClusterSortCase{"PartialLastTile", "f32", "f32[40, 14848]{1, 0}"},
        // Trailing cluster with one partial tile (2560) and one out-of-bounds
        // peer block (14 * 4096 + 2560 = 59904, 8.6% cluster padding).
        ClusterSortCase{"PartialTileWithOobPeer", "f32",
                        "f32[12, 59904]{1, 0}"},
        // Single partial cluster per row (full_clusters_bound == 0, exact 12.5%
        // padding) sorting along a non-minor dimension.
        ClusterSortCase{"SinglePartialClusterNonMinor", "f32",
                        "f32[80, 7168]{0, 1}"},
        // Sub-byte (s4) clustered sort exceeding Hopper/Blackwell SM counts.
        ClusterSortCase{"SubByte", "s4", "s4[128, 8192]{1,0:E(4)}"}),
    [](const ::testing::TestParamInfo<ClusterSortCase>& info) {
      return info.param.name;
    });

// Test that verifies the IgnoreMemorySpace option works correctly
TEST_F(SortingTest, LayoutsInShapesEqualWithIgnoreMemorySpace) {
  const char* hlo_text = R"(
HloModule TestModule

compare {
  p.0.lhs = f32[] parameter(0)
  p.0.rhs = f32[] parameter(1)
  p.1.lhs = f32[] parameter(2)
  p.1.rhs = f32[] parameter(3)
  ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}

ENTRY TestComputation {
  data = f32[6] parameter(0)

  // Create two copies in different memory spaces
  keys = f32[6] copy(data)
  values = f32[6] copy(data)

  // Sort operation with operands in different memory spaces
  ROOT sort = (f32[6], f32[6]) sort(keys, values), dimensions={0}, to_apply=compare
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));

  HloInstruction* values =
      module->entry_computation()->GetInstructionWithName("values");
  Shape values_shape = values->shape();
  values_shape.mutable_layout()->set_memory_space(1);
  *values->mutable_shape() = values_shape;

  const HloInstruction* sort = module->entry_computation()->root_instruction();
  EXPECT_EQ(sort->opcode(), HloOpcode::kSort);

  const HloInstruction* keys = sort->operand(0);

  EXPECT_FALSE(
      LayoutUtil::LayoutsInShapesEqual(keys->shape(), values->shape()));
  EXPECT_TRUE(LayoutUtil::LayoutsInShapesEqual(
      keys->shape(), values->shape(), Layout::Equal().IgnoreMemorySpace()));

  auto literal = LiteralUtil::CreateR1<float>({1.0, 6.0, 7.0, 0.0, 2.0, 5.0});
  absl::StatusOr<Literal> executed = Execute(std::move(module), {&literal});
  EXPECT_TRUE(executed.ok()) << executed.status().message();
}

// Size of the radix sort tests.
static constexpr int kRadixSortTestSize = 100000;

template <typename T>
bool CheckOrder(T lhs, T rhs, bool asc, int pos) {
  if (asc) {
    EXPECT_TRUE(lhs <= rhs) << lhs << " > " << rhs << " @" << pos;
  } else {
    EXPECT_TRUE(lhs >= rhs) << lhs << " < " << rhs << " @" << pos;
  }
  return lhs != rhs;
}

bool CompareAdjacentValues(const Literal& literal, int index, bool ascending) {
  if (primitive_util::IsFloatingPointType(literal.shape().element_type())) {
    return CheckOrder(*literal.GetAsDouble({index - 1}),
                      *literal.GetAsDouble({index}), ascending, index);
  }
  return CheckOrder(*literal.GetIntegralAsS64({index - 1}),
                    *literal.GetIntegralAsS64({index}), ascending, index);
}

std::string GetTypeName(PrimitiveType type) {
  return absl::AsciiStrToLower(PrimitiveType_Name(type));
}

// Test cub::DeviceRadixSort::SortKeys in XLA
class CubSortKeysTest : public HloTestBase,
                        public ::testing::WithParamInterface<
                            std::tuple<std::shared_ptr<Literal>, bool>> {};

TEST_P(CubSortKeysTest, SortKeys) {
  constexpr char kHloTemplate[] = R"(
HloModule TestModule

ENTRY %main {
  %input = $0[$1] parameter(0)
  %sort = ($0[$1], u8[$2]) custom-call(%input),
      custom_call_target="xla.gpu.ext.cub_sort_keys",
      api_version=API_VERSION_TYPED_FFI,
      backend_config={descending = $3, batch_size = 1 : i64}
  ROOT %gte = get-tuple-element(%sort), index=0
}
)";

  bool ascending = std::get<1>(GetParam());
  std::string hlo = absl::Substitute(
      kHloTemplate,
      GetTypeName(std::get<0>(GetParam())->shape().element_type()),
      kRadixSortTestSize,
      kRadixSortTestSize * 10,  // added scratch buffer size
      ascending ? "false" : "true");

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  std::vector<Literal*> literals = {std::get<0>(GetParam()).get()};
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), literals));

  bool has_diff = false;
  for (int i = 1; i < kRadixSortTestSize; ++i) {
    has_diff |= CompareAdjacentValues(result, i, ascending);
  }
  EXPECT_TRUE(has_diff) << "uninitialized output";
}

// Test cub::DeviceRadixSort::SortPairs in XLA
class CubSortPairsTest
    : public HloTestBase,
      public ::testing::WithParamInterface<
          std::tuple<std::shared_ptr<Literal>, PrimitiveType, bool>> {};

TEST_P(CubSortPairsTest, SortPairs) {
  constexpr char kHloTemplate[] = R"(
HloModule TestModule

ENTRY %main {
  %keys = $0[$2] parameter(0)
  %values = $1[$2] convert(%keys)
  ROOT %sort = ($0[$2], $1[$2], u8[$3]) custom-call(%keys, %values),
      custom_call_target="xla.gpu.ext.cub_sort_pairs",
      api_version=API_VERSION_TYPED_FFI,
      backend_config={descending = $4, batch_size = 1 : i64}
}
)";

  bool ascending = std::get<2>(GetParam());
  std::string hlo = absl::Substitute(
      kHloTemplate,
      GetTypeName(std::get<0>(GetParam())->shape().element_type()),
      GetTypeName(std::get<1>(GetParam())), kRadixSortTestSize,
      kRadixSortTestSize * 20,  // added scratch buffer size
      ascending ? "false" : "true");

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  std::vector<Literal*> literals = {std::get<0>(GetParam()).get()};
  ASSERT_OK_AND_ASSIGN(Literal result_tuple,
                       Execute(std::move(module), literals));
  std::vector<Literal> result = std::move(result_tuple).DecomposeTuple();

  bool has_diff = false;
  for (int i = 1; i < kRadixSortTestSize; ++i) {
    has_diff |= CompareAdjacentValues(result[0], i, ascending);
    has_diff |= CompareAdjacentValues(result[1], i, ascending);
  }
  EXPECT_TRUE(has_diff) << "uninitialized output";
}

// Literal creation helper.
template <PrimitiveType P, typename T>
std::shared_ptr<Literal> CreateRandomLiteral(T mean, T stddev) {
  Shape shape = ShapeUtil::MakeShape(P, {kRadixSortTestSize});
  auto maybe_literal =
      LiteralUtil::CreateRandomLiteral<P, T>(shape, mean, stddev);
  CHECK_OK(maybe_literal);
  auto shared_literal = std::make_shared<Literal>(shape);
  CHECK_OK(shared_literal->MoveFrom(std::move(*maybe_literal)));
  return shared_literal;
}

INSTANTIATE_TEST_SUITE_P(
    TestRadixSort, CubSortKeysTest,
    ::testing::Combine(
        ::testing::Values(
            // TODO(b/300112551): upgrade CUB to version 1.13
            // CreateRandomLiteral<BF16, bfloat16>(
            //   bfloat16(),
            //   Eigen::bfloat16_impl::float_to_bfloat16_rtne<true>(1)),
            CreateRandomLiteral<F16, half>(
                half(), Eigen::half_impl::float_to_half_rtne(1)),
            CreateRandomLiteral<F32, float>(0, 1),
            CreateRandomLiteral<F64, double>(0, 1),
            CreateRandomLiteral<S8, int8_t>(0, 10),
            CreateRandomLiteral<S16, int16_t>(0, 1000),
            CreateRandomLiteral<S32, int32_t>(0, 1000000),
            CreateRandomLiteral<U8, uint8_t>(128, 10),
            CreateRandomLiteral<U16, uint16_t>(32768, 1000),
            CreateRandomLiteral<U32, uint32_t>(1 << 30, 1000000)),
        ::testing::Bool()),
    [](const ::testing::TestParamInfo<CubSortKeysTest::ParamType>& info) {
      return absl::StrCat(
          PrimitiveType_Name(std::get<0>(info.param)->shape().element_type()),
          "_", std::get<1>(info.param) ? "asc" : "desc");
    });

INSTANTIATE_TEST_SUITE_P(
    TestRadixSort, CubSortPairsTest,
    ::testing::Combine(
        ::testing::Values(CreateRandomLiteral<U16, uint16_t>(32768, 1000),
                          CreateRandomLiteral<S32, int32_t>(32768, 1000),
                          CreateRandomLiteral<U32, uint32_t>(32768, 1000),
                          CreateRandomLiteral<U64, uint64_t>(32768, 1000)),
        ::testing::Values(F16, F32, F64), ::testing::Bool()),
    [](const ::testing::TestParamInfo<CubSortPairsTest::ParamType>& info) {
      return absl::StrCat(
          PrimitiveType_Name(std::get<0>(info.param)->shape().element_type()),
          "_", PrimitiveType_Name(std::get<1>(info.param)), "_",
          std::get<2>(info.param) ? "asc" : "desc");
    });

}  // namespace
}  // namespace gpu
}  // namespace xla
