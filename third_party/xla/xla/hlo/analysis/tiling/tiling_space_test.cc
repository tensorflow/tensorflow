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

#include "xla/hlo/analysis/tiling/tiling_space.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/indexing_map.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_test_utils.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/symbolic_map_serialization.h"
#include "xla/hlo/analysis/tiling/constraint_expression.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/xla.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

// Testing convention (for both humans and coding agents): prefer lit-like
// string comparison (`MatchString` for `TilingSpace`/`DimTile`,
// `MatchIndexingMap` for `IndexingMap`, `MatchIndexingString`, or
// `RunFileCheck`) and string-parsed inputs (`ParseSymbolicExpr`) over building
// symbolic expressions or asserting on C++ struct fields manually.
MATCHER_P(MatchString, expected, "") {
  const absl::string_view expected_string = expected;
  const std::string actual_string = arg.ToString();
  const auto [expected_index, actual_index] =
      FindApproximateMismatch(expected_string, actual_string);
  const bool matches = expected_index == expected_string.size() &&
                       actual_index == actual_string.size();
  if (!matches) {
    *result_listener << GetMismatchReport(expected_index, actual_index,
                                          expected_string, actual_string);
  }
  return matches;
}

class TilingSpaceTest : public HloHardwareIndependentTestBase {
 public:
  HloInstruction* ParseAndGetRoot(absl::string_view hlo_string) {
    auto module_or = ParseAndReturnVerifiedModule(hlo_string);
    CHECK_OK(module_or);
    module_ = std::move(module_or.value());
    return module_->entry_computation()->root_instruction();
  }

  absl::StatusOr<std::unique_ptr<TilingSpace>> CreateTilingSpace(
      absl::string_view hlo_string) {
    HloInstruction* root = ParseAndGetRoot(hlo_string);
    auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
    return TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_);
  }

  SymbolicExprContext symbolic_expr_context_;
  std::unique_ptr<VerifiedHloModule> module_;
};

TEST_F(TilingSpaceTest, SingleOutputParallelDim) {
  auto root = ParseAndGetRoot(R"(
      HloModule m
      ENTRY e {
        p0 = f32[1000, 10] parameter(0)
        ROOT a0 = f32[1000, 10] exponential(p0)
      }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 1000 dim ID:0
          hlo: %a0 = f32[1000,10]{1,0} exponential(%p0)
        1 type: parallel size: 10 dim ID:1
          hlo: %a0 = f32[1000,10]{1,0} exponential(%p0)
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1]
           strides [1, 1] upper bounds [1000, 10]
  )"));
}

TEST_F(TilingSpaceTest, SingleOutputContractionDim) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = bf16[2304,16,768]{2,1,0} parameter(0)
      p1 = bf16[16,16,768] parameter(1)
      ROOT dot = bf16[16,2304,16] dot(p0, p1),
          lhs_batch_dims={1}, lhs_contracting_dims={2},
          rhs_batch_dims={1}, rhs_contracting_dims={2}
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
      0 type: parallel size: 16 dim ID:0
        hlo: %dot = bf16[16,2304,16]{2,1,0} dot(%p0, %p1), lhs_batch_dims={1},
        lhs_contracting_dims={2}, rhs_batch_dims={1}, rhs_contracting_dims={2}
      1 type: parallel size: 2304 dim ID:1
        hlo: %dot = bf16[16,2304,16]{2,1,0} dot(%p0, %p1), lhs_batch_dims={1},
        lhs_contracting_dims={2}, rhs_batch_dims={1}, rhs_contracting_dims={2}
      2 type: parallel size: 16 dim ID:2
        hlo: %dot = bf16[16,2304,16]{2,1,0} dot(%p0, %p1), lhs_batch_dims={1},
        lhs_contracting_dims={2}, rhs_batch_dims={1}, rhs_contracting_dims={2}
      3 type: sequential size: 768 dim ID:3
        hlo: %dot = bf16[16,2304,16]{2,1,0} dot(%p0, %p1), lhs_batch_dims={1},
        lhs_contracting_dims={2}, rhs_batch_dims={1}, rhs_contracting_dims={2}
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2]
           sizes [ts_0, ts_1, ts_2]
           strides [1, 1, 1]
           upper bounds [16, 2304, 16]
  )"));
}

TEST_F(TilingSpaceTest, SingleOutputReductionDim) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    max {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT max = f32[] maximum(p0, p1)
    }
    ENTRY e {
      p0 = f32[150,20,10,50] parameter(0)
      p1 = f32[] constant(-inf)
      ROOT reduce = f32[150,10] reduce(p0, p1), dimensions={3,1}, to_apply=max
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
      0 type: parallel size: 150 dim ID:0
        hlo: %reduce = f32[150,10]{1,0} reduce(%p0.1, %p1.1), dimensions={3,1},
        to_apply=%max
      1 type: parallel size: 10 dim ID:1
        hlo: %reduce = f32[150,10]{1,0} reduce(%p0.1, %p1.1), dimensions={3,1},
        to_apply=%max
      2 type: sequential size: 50 dim ID:2
        hlo: %reduce = f32[150,10]{1,0} reduce(%p0.1, %p1.1), dimensions={3,1},
        to_apply=%max
      3 type: sequential size: 20 dim ID:3
        hlo: %reduce = f32[150,10]{1,0} reduce(%p0.1, %p1.1), dimensions={3,1},
        to_apply=%max
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1]
           strides [1, 1] upper bounds [150, 10]
  )"));
}

TEST_F(TilingSpaceTest, SingleOutputScanDim) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      add = f32[] add(p0, p1)
      ROOT tuple = (f32[], f32[]) tuple(add, add)
    }
    fused_computation {
      p0 = f32[150] parameter(0)
      p1 = f32[] constant(0.0)
      scan = (f32[150], f32[]) scan(p0, p1), dimensions={0}, num_carries=1, is_associative=false, to_apply=add
      ROOT get-tuple-element = f32[150] get-tuple-element(scan), index=0
    }
    ENTRY e {
      p0 = f32[150] parameter(0)
      ROOT fusion = f32[150] fusion(p0), kind=kLoop, calls=fused_computation
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
      0 type: sequential size: 150 dim ID:0
        hlo: %scan = (f32[150]{0}, f32[]) scan(%p0.1, %p1.1), dimensions={0}, num_carries=1, is_associative=false, to_apply=%add
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0] sizes [ts_0]
           strides [1] upper bounds [150]
  )"));
}

TEST_F(TilingSpaceTest, VariadicReduce) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    min {
      tmp_0 = f32[] parameter(0)
      tmp_1 = f32[] parameter(2)
      tmp_2 = s32[] parameter(1)
      tmp_3 = s32[] parameter(3)
      cmp = pred[] compare(tmp_0, tmp_1), direction=GE
      select1 = f32[] select(cmp, tmp_0, tmp_1)
      select2 = s32[] select(cmp, tmp_2, tmp_3)
      ROOT tmp_4 = (f32[], s32[]) tuple(select1, select2)
    }
    ENTRY e {
      p0 = f32[256,10] parameter(0)
      p0_init = f32[] constant(-inf)
      p1 = s32[256,10] parameter(1)
      p1_init = s32[] constant(0)
      ROOT reduce = (f32[10], s32[10]) reduce(p0, p1, p0_init, p1_init),
        dimensions={0}, to_apply=min
    }

  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);

  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
      0 type: parallel size: 10 dim ID:0 hlo:
        %reduce = (f32[10]{0}, s32[10]{0}) reduce(%p0, %p1, %p0_init, %p1_init),
        dimensions={0}, to_apply=%min
      1 type: sequential size: 256 dim ID:1 hlo:
        %reduce = (f32[10]{0}, s32[10]{0}) reduce(%p0, %p1, %p0_init, %p1_init),
        dimensions={0}, to_apply=%min
    Root tiles:
      0 root tile:
        offsets [tid_0 * ts_0] sizes [ts_0] strides [1] upper bounds [10]
      1 root tile:
        offsets [tid_0 * ts_0] sizes [ts_0] strides [1] upper bounds [10]
  )"));
}

TEST_F(TilingSpaceTest, DynamicSlice) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      %src = s32[2,2,258] parameter(0)
      %of1 = s32[] parameter(1)
      %of2 = s32[] parameter(2)
      %of3 = s32[] parameter(3)
      ROOT %ds = s32[1,2,32] dynamic-slice(s32[2,2,258] %src,
        s32[] %of1, s32[] %of2, s32[] %of3),
        dynamic_slice_sizes={1, 2, 32}
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);

  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 1 dim ID:0
          hlo: %ds = s32[1,2,32]{2,1,0} dynamic-slice(%src, %of1, %of2, %of3),
          dynamic_slice_sizes={1,2,32}
        1 type: parallel size: 2 dim ID:1
          hlo: %ds = s32[1,2,32]{2,1,0} dynamic-slice(%src, %of1, %of2, %of3),
          dynamic_slice_sizes={1,2,32}
        2 type: parallel size: 32 dim ID:2
          hlo: %ds = s32[1,2,32]{2,1,0} dynamic-slice(%src, %of1, %of2, %of3),
          dynamic_slice_sizes={1,2,32}
    Runtime variables:
        0 bounds: [0, 1] hlo: %of1 = s32[] parameter(1)
        1 bounds: [0, 0] hlo: %of2 = s32[] parameter(2)
        2 bounds: [0, 226] hlo: %of3 = s32[] parameter(3)
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2]
           sizes [ts_0, ts_1, ts_2] strides [1, 1, 1] upper bounds [1, 2, 32]
  )"));
}

TEST_F(TilingSpaceTest, DynamicUpdateSlice) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      %src = s32[2,2,258] parameter(0)
      %upd_base = s32[1,2,32] parameter(1)
      %small_upd = s32[1,1,16] parameter(2)
      %of1 = s32[] parameter(3)
      %of2 = s32[] parameter(4)
      %of3 = s32[] parameter(5)
      %of4 = s32[] parameter(6)
      %of5 = s32[] parameter(7)
      %of6 = s32[] parameter(8)
      %inner_dus = s32[1,2,32] dynamic-update-slice(
        %upd_base, %small_upd, %of4, %of5, %of6)
      ROOT %dus = s32[2,2,258] dynamic-update-slice(
        %src, %inner_dus, %of1, %of2, %of3)
    }
    ENTRY e {
      %p0 = s32[2,2,258] parameter(0)
      %p1 = s32[1,2,32] parameter(1)
      %p2 = s32[1,1,16] parameter(2)
      %p3 = s32[] parameter(3)
      %p4 = s32[] parameter(4)
      %p5 = s32[] parameter(5)
      %p6 = s32[] parameter(6)
      %p7 = s32[] parameter(7)
      %p8 = s32[] parameter(8)
      ROOT %fusion = s32[2,2,258] fusion(
        %p0, %p1, %p2, %p3, %p4, %p5, %p6, %p7, %p8),
        kind=kCustom, calls=f
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 1 dim ID:0
          hlo: %dus = s32[2,2,258]{2,1,0} dynamic-update-slice(%src, %inner_dus, %of1, %of2, %of3)
        1 type: parallel size: 2 dim ID:1
          hlo: %dus = s32[2,2,258]{2,1,0} dynamic-update-slice(%src, %inner_dus, %of1, %of2, %of3)
        2 type: parallel size: 32 dim ID:2
          hlo: %dus = s32[2,2,258]{2,1,0} dynamic-update-slice(%src, %inner_dus, %of1, %of2, %of3)
    Runtime variables:
        0 bounds: [0, 1] hlo: %of1 = s32[] parameter(3)
        1 bounds: [0, 0] hlo: %of2 = s32[] parameter(4)
        2 bounds: [0, 226] hlo: %of3 = s32[] parameter(5)
        3 bounds: [0, 0] hlo: %of4 = s32[] parameter(6)
        4 bounds: [0, 1] hlo: %of5 = s32[] parameter(7)
        5 bounds: [0, 16] hlo: %of6 = s32[] parameter(8)
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2]
           sizes [ts_0, ts_1, ts_2] strides [1, 1, 1] upper bounds [1, 2, 32]
  )"));
}

TEST_F(TilingSpaceTest, DynamicUpdateSliceRankZero) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      %src = s32[] parameter(0)
      %upd = s32[] parameter(1)
      ROOT %dus = s32[] dynamic-update-slice(s32[] %src, s32[] %upd)
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
    Root tiles:
      0 root tile:
           offsets [] sizes [] strides [] upper bounds []
  )"));
}

TEST_F(TilingSpaceTest, TwoOutputsParallelDims) {
  GTEST_SKIP() << "Arbitrary multi-output fusions are currently not supported "
                  "in TilingSpace (b/502910372).";
  /* TODO(b/502910372): Re-enable once supported.
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      p2 = f32[11,9] parameter(2)
      p3 = f32[11,9] parameter(3)
      add = f32[10,8] add(p0, p1)
      mul = f32[11,9] multiply(p2, p3)
      ROOT t = (f32[10,8], f32[11,9]) tuple(add, mul)
    }

    ENTRY e {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      p2 = f32[11,9] parameter(2)
      p3 = f32[11,9] parameter(3)
      ROOT fusion = (f32[10,8], f32[11,9]) fusion(p0, p1, p2, p3),
        kind=kLoop, calls=f
    }
  )");
  root->GetModule()
      ->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 10 dim ID:0
          hlo: %add = f32[10,8]{1,0} add(%p0, %p1)
        1 type: parallel size: 8 dim ID:1
          hlo: %add = f32[10,8]{1,0} add(%p0, %p1)
        2 type: parallel size: 11 dim ID:0
          hlo: %mul = f32[11,9]{1,0} multiply(%p2, %p3)
        3 type: parallel size: 9 dim ID:1
          hlo: %mul = f32[11,9]{1,0} multiply(%p2, %p3)
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1]
           strides [1, 1] upper bounds [10, 8]
      1 root tile:
           offsets [tid_2 * ts_2, tid_3 * ts_3] sizes [ts_2, ts_3]
           strides [1, 1] upper bounds [11, 9]
  )"));
  */
}

TEST_F(TilingSpaceTest, TwoOutputsEqualShapesParallelDims) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      p2 = f32[10,8] parameter(2)
      p3 = f32[10,8] parameter(3)
      add = f32[10,8] add(p0, p1)
      mul = f32[10,8] multiply(p2, p3)
      ROOT t = (f32[10,8], f32[10,8]) tuple(add, mul)
    }

    ENTRY e {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      p2 = f32[10,8] parameter(2)
      p3 = f32[10,8] parameter(3)
      ROOT fusion = (f32[10,8], f32[10,8]) fusion(p0, p1, p2, p3),
        kind=kLoop, calls=f
    }
  )");
  module_->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(false);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  EXPECT_THAT(
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("multiple roots")));
}

TEST_F(TilingSpaceTest, HasIndependentOutputs) {
  ParseAndGetRoot(R"(
    HloModule m
    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    add_pair {
      a = f32[] parameter(0)
      b = s32[] parameter(1)
      c = f32[] parameter(2)
      d = s32[] parameter(3)
      add_f = f32[] add(a, c)
      add_s = s32[] add(b, d)
      ROOT t = (f32[], s32[]) tuple(add_f, add_s)
    }
    ENTRY e {
      p0 = f32[1,8] parameter(0)
      p1 = s32[1] parameter(1)
      p2 = f32[4,8] parameter(2)
      p3 = s32[4,8] parameter(3)
      p4 = f32[4,16] parameter(4)
      c0 = f32[] constant(0)
      c1 = s32[] constant(0)
      single_ag = f32[4,8] all-gather(p0), replica_groups={{0,1,2,3}},
        dimensions={0}
      variadic_ag = (f32[4,8], s32[4]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      single_rs = f32[1,8] reduce-scatter(p2), replica_groups={{0,1,2,3}},
        dimensions={0}, to_apply=add
      variadic_rs = (f32[1,8], f32[1,16]) reduce-scatter(p2, p4),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
      variadic_reduce = (f32[4], s32[4]) reduce(p2, p3, c0, c1),
        dimensions={1}, to_apply=add_pair
      gte = f32[4,8] get-tuple-element(variadic_ag), index=0
      gte_rs = f32[1,8] get-tuple-element(variadic_rs), index=0
      ROOT t = (f32[4,8], f32[4,8], f32[1,8], f32[1,8])
        tuple(single_ag, gte, single_rs, gte_rs)
    }
  )");
  HloComputation* entry = module_->entry_computation();
  EXPECT_TRUE(
      HasIndependentOutputs(*entry->GetInstructionWithName("variadic_ag")));
  EXPECT_FALSE(
      HasIndependentOutputs(*entry->GetInstructionWithName("single_ag")));
  EXPECT_TRUE(
      HasIndependentOutputs(*entry->GetInstructionWithName("variadic_rs")));
  EXPECT_FALSE(
      HasIndependentOutputs(*entry->GetInstructionWithName("single_rs")));
  EXPECT_FALSE(
      HasIndependentOutputs(*entry->GetInstructionWithName("variadic_reduce")));
  EXPECT_FALSE(HasIndependentOutputs(*entry->GetInstructionWithName("gte")));
  EXPECT_FALSE(HasIndependentOutputs(*entry->GetInstructionWithName("gte_rs")));
  EXPECT_FALSE(HasIndependentOutputs(*entry->root_instruction()));
}

// An instruction with independent outputs must be decomposed into GTEs + a
// tuple root; a bare tuple-producing variadic root is rejected.
TEST_F(TilingSpaceTest, BareVariadicAllGatherRootIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[1,2,8,16] parameter(0)
      p1 = s32[1,2] parameter(1)
      ROOT ag = (f32[4,2,8,16], s32[4,2]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
    }

    ENTRY e {
      p0 = f32[1,2,8,16] parameter(0)
      p1 = s32[1,2] parameter(1)
      ROOT fusion = (f32[4,2,8,16], s32[4,2]) fusion(p0, p1), kind=kCustom,
        calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  EXPECT_THAT(TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported root shape")));
}

// A tuple-shaped instruction with independent outputs consumed through GTE
// roots gets independent tile dimensions for every output even though their
// shapes differ. The dimensions of the outputs are laid out back to back in the
// ordered dimension list of the instruction. The peer coupling between the
// outputs is recovered later by the scheduler.
TEST_F(TilingSpaceTest, VariadicAllGatherGetsPerOutputDimensions) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[1,2,8,16] parameter(0)
      p1 = s32[1,2] parameter(1)
      ag = (f32[4,2,8,16], s32[4,2]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[4,2,8,16] get-tuple-element(ag), index=0
      gte1 = s32[4,2] get-tuple-element(ag), index=1
      ROOT t = (f32[4,2,8,16], s32[4,2]) tuple(gte0, gte1)
    }

    ENTRY e {
      p0 = f32[1,2,8,16] parameter(0)
      p1 = s32[1,2] parameter(1)
      ROOT fusion = (f32[4,2,8,16], s32[4,2]) fusion(p0, p1), kind=kCustom,
        calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  const HloInstruction* ag =
      root->fused_instructions_computation()->GetInstructionWithName("ag");
  EXPECT_TRUE(tiling_space->HasPerOutputTiles(
      HloInstructionAdaptor(*ag, fusion_adaptor.get())));
  EXPECT_TRUE(tiling_space->HasPerOutputTiles());
  EXPECT_EQ(tiling_space->num_dimensions(), 6);
  for (int64_t i = 0; i < 6; ++i) {
    EXPECT_EQ(tiling_space->GetDimensionInfo(*ag, i).id, TiledDimId(i));
  }
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 4 dim ID:0
          hlo: %gte0 = f32[4,2,8,16]{3,2,1,0} get-tuple-element(%ag), index=0
        1 type: parallel size: 2 dim ID:1
          hlo: %gte0 = f32[4,2,8,16]{3,2,1,0} get-tuple-element(%ag), index=0
        2 type: parallel size: 8 dim ID:2
          hlo: %gte0 = f32[4,2,8,16]{3,2,1,0} get-tuple-element(%ag), index=0
        3 type: parallel size: 16 dim ID:3
          hlo: %gte0 = f32[4,2,8,16]{3,2,1,0} get-tuple-element(%ag), index=0
        4 type: parallel size: 4 dim ID:0
          hlo: %gte1 = s32[4,2]{1,0} get-tuple-element(%ag), index=1
        5 type: parallel size: 2 dim ID:1
          hlo: %gte1 = s32[4,2]{1,0} get-tuple-element(%ag), index=1
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2, tid_3 * ts_3]
           sizes [ts_0, ts_1, ts_2, ts_3]
           strides [1, 1, 1, 1]
           upper bounds [4, 2, 8, 16]
      1 root tile:
           offsets [tid_4 * ts_4, tid_5 * ts_5]
           sizes [ts_4, ts_5]
           strides [1, 1]
           upper bounds [4, 2]
  )"));
}

TEST_F(TilingSpaceTest, AllGatherTwoShotBoundsRootTileToShardSize) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[2,16] parameter(0)
      ROOT ag = f32[8,16] all-gather(p0),
        replica_groups={{0,1,2,3}}, dimensions={0},
        backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
    }

    ENTRY e {
      p0 = f32[2,16] parameter(0)
      ROOT fusion = f32[8,16] fusion(p0), kind=kCustom, calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  constexpr absl::string_view kExpected = R"(
    Dimensions:
        0 type: parallel size: 8 dim ID:0
          hlo: %ag = f32[8,16]{1,0} all-gather(%p0), replica_groups={{0,1,2,3}}, dimensions={0}, backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
        1 type: parallel size: 16 dim ID:1
          hlo: %ag = f32[8,16]{1,0} all-gather(%p0), replica_groups={{0,1,2,3}}, dimensions={0}, backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
        2 type: replica size: 4 dim ID:2
          hlo: %ag = f32[8,16]{1,0} all-gather(%p0), replica_groups={{0,1,2,3}}, dimensions={0}, backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1]
           sizes [ts_0, ts_1]
           strides [1, 1]
           upper bounds [2, 16]
  )";
  EXPECT_THAT(*tiling_space, MatchString(kExpected));

  SymbolicExprContext cloned_ctx;
  std::unique_ptr<TilingSpace> cloned = tiling_space->Clone(&cloned_ctx);
  EXPECT_THAT(*cloned, MatchString(kExpected));
}

TEST_F(TilingSpaceTest, AllGatherTwoShotWithNonElementwiseEpilogueIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[2,16] parameter(0)
      ag = f32[8,16] all-gather(p0),
        replica_groups={{0,1,2,3}}, dimensions={0},
        backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
      ROOT transpose = f32[16,8] transpose(ag), dimensions={1,0}
    }

    ENTRY e {
      p0 = f32[2,16] parameter(0)
      ROOT fusion = f32[16,8] fusion(p0), kind=kCustom, calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  EXPECT_THAT(TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("could not be located in the tiling space")));
}

TEST_F(TilingSpaceTest,
       InteriorVariadicAllGatherPropagatesDimensionsFromRoots) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[2,16] parameter(0)
      p1 = s32[4] parameter(1)
      ag = (f32[8,16], s32[16]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[8,16] get-tuple-element(ag), index=0
      gte1 = s32[16] get-tuple-element(ag), index=1
      c0 = bf16[8,16] convert(gte0)
      c1 = f32[16] convert(gte1)
      ROOT t = (bf16[8,16], f32[16]) tuple(c0, c1)
    }

    ENTRY e {
      p0 = f32[2,16] parameter(0)
      p1 = s32[4] parameter(1)
      ROOT fusion = (bf16[8,16], f32[16]) fusion(p0, p1), kind=kCustom,
        calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  const HloInstruction* ag =
      root->fused_instructions_computation()->GetInstructionWithName("ag");
  EXPECT_EQ(tiling_space->GetDimensionInfo(*ag, 0).id, TiledDimId(0));
  EXPECT_EQ(tiling_space->GetDimensionInfo(*ag, 1).id, TiledDimId(1));
  EXPECT_EQ(tiling_space->GetDimensionInfo(*ag, 2).id, TiledDimId(2));
}

TEST_F(TilingSpaceTest,
       VariadicAllGatherWithDotProducersGetsSequentialDimensions) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      lhs0 = f32[2,8] parameter(0)
      rhs0 = f32[8,16] parameter(1)
      lhs1 = f32[4,8] parameter(2)
      rhs1 = f32[8,32] parameter(3)
      dot0 = f32[2,16] dot(lhs0, rhs0),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      dot1 = f32[4,32] dot(lhs1, rhs1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ag = (f32[8,16], f32[16,32]) all-gather(dot0, dot1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[8,16] get-tuple-element(ag), index=0
      gte1 = f32[16,32] get-tuple-element(ag), index=1
      ROOT t = (f32[8,16], f32[16,32]) tuple(gte0, gte1)
    }

    ENTRY e {
      lhs0 = f32[2,8] parameter(0)
      rhs0 = f32[8,16] parameter(1)
      lhs1 = f32[4,8] parameter(2)
      rhs1 = f32[8,32] parameter(3)
      ROOT fusion = (f32[8,16], f32[16,32]) fusion(lhs0, rhs0, lhs1, rhs1),
        kind=kCustom, calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_EQ(tiling_space->num_dimensions(), 6);
  EXPECT_EQ(tiling_space->num_parallel_dimensions(), 4);
}

TEST_F(TilingSpaceTest,
       VariadicReduceScatterRootGetsReplicaDimensionsAndReplicaSplitRootTiles) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[32,16] parameter(0)
      p1 = f32[16,2] parameter(1)
      rs = (f32[8,16], f32[4,2]) reduce-scatter(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
      gte0 = f32[8,16] get-tuple-element(rs), index=0
      gte1 = f32[4,2] get-tuple-element(rs), index=1
      ROOT t = (f32[8,16], f32[4,2]) tuple(gte0, gte1)
    }

    ENTRY e {
      p0 = f32[32,16] parameter(0)
      p1 = f32[16,2] parameter(1)
      ROOT fusion = (f32[8,16], f32[4,2]) fusion(p0, p1), kind=kCustom,
        calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_EQ(tiling_space->num_dimensions(), 6);
  EXPECT_EQ(tiling_space->num_parallel_dimensions(), 4);
  EXPECT_THAT(RunFileCheck(tiling_space->ToString(), R"(
    CHECK: Dimensions:
    CHECK:   0 type: parallel size: 8 dim ID:0
    CHECK:   1 type: parallel size: 16 dim ID:1
    CHECK:   2 type: parallel size: 4 dim ID:0
    CHECK:   3 type: parallel size: 2 dim ID:1
    CHECK:   4 type: replica size: 4 dim ID:4
    CHECK:   5 type: replica size: 4 dim ID:5
    CHECK: Root tiles:
    CHECK:   0 root tile:  offsets [tid_0 * ts_0 * 4 + tid_4 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1] strides [1, 1] upper bounds [8, 16]
    CHECK:   1 root tile:  offsets [tid_2 * ts_2 * 4 + tid_5 * ts_2, tid_3 * ts_3] sizes [ts_2, ts_3] strides [1, 1] upper bounds [4, 2]
  )"),
              IsOkAndHolds(true));
}

TEST_F(TilingSpaceTest,
       ReduceScatterRootGetsReplicaDimensionAndReplicaSplitRootTile) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[32,16] parameter(0)
      ROOT rs = f32[8,16] reduce-scatter(p0),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
    }

    ENTRY e {
      p0 = f32[32,16] parameter(0)
      ROOT fusion = f32[8,16] fusion(p0), kind=kCustom, calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_EQ(tiling_space->num_dimensions(), 3);
  EXPECT_EQ(tiling_space->num_parallel_dimensions(), 2);
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 8 dim ID:0
          hlo: %rs = f32[8,16]{1,0} reduce-scatter(%p0), replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=%add
        1 type: parallel size: 16 dim ID:1
          hlo: %rs = f32[8,16]{1,0} reduce-scatter(%p0), replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=%add
        2 type: replica size: 4 dim ID:2
          hlo: %rs = f32[8,16]{1,0} reduce-scatter(%p0), replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=%add
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0 * 4 + tid_2 * ts_0, tid_1 * ts_1]
           sizes [ts_0, ts_1]
           strides [1, 1]
           upper bounds [8, 16]
  )"));
}

class TilingSpaceSameShapeMultiOutputTest : public TilingSpaceTest {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = TilingSpaceTest::GetDebugOptionsForTest();
    debug_options
        .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
    return debug_options;
  }
};

TEST_F(TilingSpaceSameShapeMultiOutputTest,
       TwoOutputsEqualShapesDuplicateRoots) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[10,8] parameter(0)
      ROOT t = (f32[10,8], f32[10,8]) tuple(p0, p0)
    }

    ENTRY e {
      p0 = f32[10,8] parameter(0)
      ROOT fusion = (f32[10,8], f32[10,8]) fusion(p0), kind=kLoop, calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 10 dim ID:0
          hlo: %p0 = f32[10,8]{1,0} parameter(0)
        1 type: parallel size: 8 dim ID:1
          hlo: %p0 = f32[10,8]{1,0} parameter(0)
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1]
           strides [1, 1] upper bounds [10, 8]
      1 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1]
           strides [1, 1] upper bounds [10, 8]
  )"));
}

TEST_F(TilingSpaceSameShapeMultiOutputTest, TwoOutputsEqualShapesParallelDims) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      p2 = f32[10,8] parameter(2)
      p3 = f32[10,8] parameter(3)
      add = f32[10,8] add(p0, p1)
      mul = f32[10,8] multiply(p2, p3)
      ROOT t = (f32[10,8], f32[10,8]) tuple(add, mul)
    }

    ENTRY e {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      p2 = f32[10,8] parameter(2)
      p3 = f32[10,8] parameter(3)
      ROOT fusion = (f32[10,8], f32[10,8]) fusion(p0, p1, p2, p3),
        kind=kLoop, calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 10 dim ID:0
          hlo: %add = f32[10,8]{1,0} add(%p0, %p1)
        1 type: parallel size: 8 dim ID:1
          hlo: %add = f32[10,8]{1,0} add(%p0, %p1)
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1]
           strides [1, 1] upper bounds [10, 8]
      1 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1]
           strides [1, 1] upper bounds [10, 8]
  )"));
}

TEST_F(TilingSpaceSameShapeMultiOutputTest, TwoInPlaceDynamicUpdateSliceRoots) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    f {
      p0 = f32[64,32] parameter(0)
      p1 = f32[64,32] parameter(1)
      upd0 = f32[4,32] parameter(2)
      upd1 = f32[4,32] parameter(3)
      off0 = s32[] parameter(4)
      off1 = s32[] parameter(5)
      dus0 = f32[64,32] dynamic-update-slice(p0, upd0, off0, off1)
      dus1 = f32[64,32] dynamic-update-slice(p1, upd1, off0, off1)
      ROOT t = (f32[64,32], f32[64,32]) tuple(dus0, dus1)
    }

    ENTRY e {
      p0 = f32[64,32] parameter(0)
      p1 = f32[64,32] parameter(1)
      upd0 = f32[4,32] parameter(2)
      upd1 = f32[4,32] parameter(3)
      off0 = s32[] parameter(4)
      off1 = s32[] parameter(5)
      ROOT fusion = (f32[64,32], f32[64,32]) fusion(p0, p1, upd0, upd1, off0, off1),
        kind=kCustom, calls=f
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 4 dim ID:0
          hlo: %dus0 = f32[64,32]{1,0} dynamic-update-slice(%p0, %upd0, %off0, %off1)
        1 type: parallel size: 32 dim ID:1
          hlo: %dus0 = f32[64,32]{1,0} dynamic-update-slice(%p0, %upd0, %off0, %off1)
    Runtime variables:
        0 bounds: [0, 60] hlo: %off0 = s32[] parameter(4)
        1 bounds: [0, 0] hlo: %off1 = s32[] parameter(5)
        2 bounds: [0, 60] hlo: %off0 = s32[] parameter(4)
        3 bounds: [0, 0] hlo: %off1 = s32[] parameter(5)
    Root tiles:
      0 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1]
           strides [1, 1] upper bounds [4, 32]
      1 root tile:
           offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1]
           strides [1, 1] upper bounds [4, 32]
  )"));
}

class TilingSpaceSimplifyExpressionsTest : public TilingSpaceTest {
 public:
  void SetUp() override {
    TilingSpaceTest::SetUp();
    HloInstruction* root = ParseAndGetRoot(R"(
        HloModule m
        ENTRY e {
          p0 = f32[100, 10] parameter(0)
          ROOT a0 = f32[100, 10] exponential(p0)
        }
    )");

    auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
    ASSERT_OK_AND_ASSIGN(
        tiling_space_,
        TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));

    // Assign concrete tile sizes of [16, 2].
    // Dimension 0 (100) / 16 = 7 blocks (tid_0 in [0, 6]).
    // Dimension 1 (10) / 2 = 5 blocks (tid_1 in [0, 4]).
    CHECK_OK(tiling_space_->AssignTileSizes({16, 2}));
  }

  SymbolicExpr ParseExpr(absl::string_view expr_str) {
    return ParseSymbolicExpr(expr_str, &symbolic_expr_context_, /*num_dims=*/2);
  }

  std::unique_ptr<TilingSpace> tiling_space_;
};

TEST_F(TilingSpaceSimplifyExpressionsTest, ModRemovedIfLessThanDivisor) {
  EXPECT_THAT(tiling_space_->SimplifyExpressions({ParseExpr("(d0 * 8) mod 96")})
                  .expressions,
              ElementsAre(ParseExpr("d0 * 8")));
}

TEST_F(TilingSpaceSimplifyExpressionsTest, MultipleExpressionsSimplified) {
  EXPECT_THAT(tiling_space_
                  ->SimplifyExpressions({ParseExpr("(d0 * 8) mod 96"),
                                         ParseExpr("(d1 * 2) / 4"),
                                         ParseExpr("d0 * 16 + 500")})
                  .expressions,
              ElementsAre(ParseExpr("d0 * 8"), ParseExpr("d1 / 2"),
                          ParseExpr("d0 * 16 + 500")));
}

TEST_F(TilingSpaceSimplifyExpressionsTest, DimTileSimplify) {
  DimTile dt{ParseExpr("(d0 * 8) mod 96"), ParseExpr("(d1 * 2) / 4"),
             ParseExpr("d0 * 16 + 500"),
             ParseExpr("(d0 * 16 + d1 * 2) mod 200")};
  dt.Simplify(*tiling_space_);
  EXPECT_THAT(dt, MatchString(R"(
    offset [v0 * 8],
    size [v1 / 2],
    stride [v0 * 16 + 500],
    upper bound [v0 * 16 + v1 * 2]
  )"));
}

TEST_F(TilingSpaceSimplifyExpressionsTest, SimplifyDimTiles) {
  llvm::SmallVector<DimTile> dim_tiles = {
      {ParseExpr("(d0 * 8) mod 96"), ParseExpr("(d1 * 2) / 4"),
       ParseExpr("d0 * 16 + 500"), ParseExpr("(d0 * 16 + d1 * 2) mod 200")},
      {ParseExpr("(d1 * 2) / 4"), ParseExpr("(d0 * 8) mod 96"),
       ParseExpr("d0 * 16 + 500"), ParseExpr("(d0 * 16 + d1 * 2) mod 200")}};
  SimplifyDimTiles(dim_tiles, *tiling_space_);
  EXPECT_THAT(dim_tiles[0], MatchString(R"(
    offset [v0 * 8],
    size [v1 / 2],
    stride [v0 * 16 + 500],
    upper bound [v0 * 16 + v1 * 2]
  )"));
  EXPECT_THAT(dim_tiles[1], MatchString(R"(
    offset [v1 / 2],
    size [v0 * 8],
    stride [v0 * 16 + 500],
    upper bound [v0 * 16 + v1 * 2]
  )"));

  llvm::SmallVector<DimTile> empty_dim_tiles;
  SimplifyDimTiles(empty_dim_tiles, *tiling_space_);
  EXPECT_TRUE(empty_dim_tiles.empty());
}

TEST_F(TilingSpaceSimplifyExpressionsTest, SimplifyDimTilesGroups) {
  llvm::SmallVector<DimTile> group1 = {
      {ParseExpr("(d0 * 8) mod 96"), ParseExpr("(d1 * 2) / 4"),
       ParseExpr("d0 * 16 + 500"), ParseExpr("(d0 * 16 + d1 * 2) mod 200")}};
  llvm::SmallVector<DimTile> group2 = {
      {ParseExpr("(d1 * 2) / 4"), ParseExpr("(d0 * 8) mod 96"),
       ParseExpr("d0 * 16 + 500"), ParseExpr("(d0 * 16 + d1 * 2) mod 200")}};
  SimplifyDimTiles({group1, group2}, *tiling_space_);
  EXPECT_THAT(group1[0], MatchString(R"(
    offset [v0 * 8],
    size [v1 / 2],
    stride [v0 * 16 + 500],
    upper bound [v0 * 16 + v1 * 2]
  )"));
  EXPECT_THAT(group2[0], MatchString(R"(
    offset [v1 / 2],
    size [v0 * 8],
    stride [v0 * 16 + 500],
    upper bound [v0 * 16 + v1 * 2]
  )"));
}

TEST_F(TilingSpaceSimplifyExpressionsTest, SimplifyDimTilesWithConstraints) {
  llvm::SmallVector<DimTile> dim_tiles = {
      {ParseExpr("d0"), ParseExpr("d1"), ParseExpr("1"),
       ParseExpr("(d0 * 16 + d1 * 2) mod 100")}};
  SimplifyDimTiles(dim_tiles, *tiling_space_,
                   {{ParseExpr("d0 * 16 + d1 * 2"), Interval{0, 50}}});
  EXPECT_THAT(dim_tiles[0], MatchString(R"(
    offset [v0],
    size [v1],
    stride [1],
    upper bound [v0 * 16 + v1 * 2]
  )"));
}

TEST_F(TilingSpaceSimplifyExpressionsTest,
       PointExpressionsSimplifiedToConstant) {
  EXPECT_THAT(tiling_space_->SimplifyExpressions({ParseExpr("(d1 * 2) / 10")})
                  .expressions,
              ElementsAre(ParseExpr("0")));
}

TEST_F(TilingSpaceSimplifyExpressionsTest,
       InfeasibleConstraintsReturnOriginalExpressions) {
  // d0 in [0, 6], so d0 * 16 <= 96 and the constraint is never satisfied.
  TilingSpace::SimplificationResult result = tiling_space_->SimplifyExpressions(
      {ParseExpr("(d0 * 8) mod 96")},
      {{ParseExpr("d0 * 16"), Interval{200, 300}}});
  EXPECT_TRUE(result.is_known_empty);
  EXPECT_THAT(result.expressions, ElementsAre(ParseExpr("(d0 * 8) mod 96")));
}

TEST_F(TilingSpaceSimplifyExpressionsTest,
       SimplifyDimTilesKeepsExpressionsForInfeasibleConstraints) {
  llvm::SmallVector<DimTile> dim_tiles = {
      {ParseExpr("(d0 * 8) mod 96"), ParseExpr("(d1 * 2) / 4"), ParseExpr("1"),
       ParseExpr("(d0 * 16 + d1 * 2) mod 200")}};
  llvm::SmallVector<DimTile> original = dim_tiles;
  SimplifyDimTiles(dim_tiles, *tiling_space_,
                   {{ParseExpr("d0 * 16"), Interval{200, 300}}});
  EXPECT_EQ(dim_tiles, original);
}

TEST_F(TilingSpaceTest, ClonePerformsDeepCopies) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      src = s32[2,2,258] parameter(0)
      of1 = s32[] parameter(1)
      of2 = s32[] parameter(2)
      of3 = s32[] parameter(3)
      ROOT ds = s32[1,2,32] dynamic-slice(s32[2,2,258] src,
        s32[] of1, s32[] of2, s32[] of3),
        dynamic_slice_sizes={1, 2, 32}
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto original_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));

  std::unique_ptr<TilingSpace> cloned_space = original_space->Clone();
  ASSERT_NE(cloned_space, nullptr);

  EXPECT_EQ(cloned_space->num_dimensions(), original_space->num_dimensions());
  EXPECT_EQ(cloned_space->num_parallel_dimensions(),
            original_space->num_parallel_dimensions());
  EXPECT_EQ(cloned_space->num_rt_vars(), original_space->num_rt_vars());
  EXPECT_EQ(cloned_space->symbolic_expr_context(),
            original_space->symbolic_expr_context());
  EXPECT_EQ(cloned_space->IsSymbolic(), original_space->IsSymbolic());

  // Dimensions deep copied.
  auto orig_dims = original_space->dimensions();
  auto cloned_dims = cloned_space->dimensions();
  ASSERT_EQ(orig_dims.size(), cloned_dims.size());
  for (size_t i = 0; i < orig_dims.size(); ++i) {
    EXPECT_EQ(orig_dims[i].id, cloned_dims[i].id);
    EXPECT_EQ(orig_dims[i].dimension_size, cloned_dims[i].dimension_size);
    EXPECT_EQ(orig_dims[i].type, cloned_dims[i].type);
    EXPECT_EQ(orig_dims[i].hlo, cloned_dims[i].hlo);
    EXPECT_EQ(orig_dims[i].dim_position, cloned_dims[i].dim_position);

    const auto& cloned_dim_ref = cloned_space->GetDimensionInfo(
        *cloned_dims[i].hlo, cloned_dims[i].dim_position);
    const auto& orig_dim_ref = original_space->GetDimensionInfo(
        *orig_dims[i].hlo, orig_dims[i].dim_position);

    EXPECT_NE(&cloned_dim_ref, &orig_dim_ref);
  }

  // RTVars deep copied.
  ASSERT_EQ(cloned_space->num_rt_vars(), 3);
  for (int64_t operand_id = 1; operand_id <= 3; ++operand_id) {
    auto orig_rt = original_space->GetRTVarInfo(*root, operand_id);
    auto cloned_rt = cloned_space->GetRTVarInfo(*root, operand_id);
    ASSERT_TRUE(orig_rt.has_value());
    ASSERT_TRUE(cloned_rt.has_value());
    EXPECT_EQ((*orig_rt)->id, (*cloned_rt)->id);
    EXPECT_EQ((*orig_rt)->bounds, (*cloned_rt)->bounds);
    EXPECT_EQ((*orig_rt)->hlo, (*cloned_rt)->hlo);
    EXPECT_NE(*orig_rt, *cloned_rt);
  }

  // Root tiles reference cloned space, not original space.
  ASSERT_EQ(cloned_space->tiled_roots().size(),
            original_space->tiled_roots().size());
  for (size_t i = 0; i < cloned_space->tiled_roots().size(); ++i) {
    EXPECT_EQ(&cloned_space->tiled_roots()[i].tiling_space(),
              cloned_space.get());
    EXPECT_NE(&cloned_space->tiled_roots()[i].tiling_space(),
              original_space.get());
  }
}

TEST_F(TilingSpaceTest, CloneAssignsIndependentTileSizes) {
  auto root = ParseAndGetRoot(R"(
      HloModule m
      ENTRY e {
        p0 = f32[1000, 10] parameter(0)
        ROOT a0 = f32[1000, 10] exponential(p0)
      }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto original_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));

  std::unique_ptr<TilingSpace> cloned_space = original_space->Clone();
  ASSERT_NE(cloned_space, nullptr);

  EXPECT_TRUE(original_space->IsSymbolic());
  EXPECT_TRUE(cloned_space->IsSymbolic());

  // Assign tile sizes to cloned_space.
  EXPECT_OK(cloned_space->AssignTileSizes({16, 2}));
  EXPECT_FALSE(cloned_space->IsSymbolic());
  EXPECT_TRUE(original_space->IsSymbolic());

  auto cloned_dims = cloned_space->dimensions();
  EXPECT_EQ(cloned_dims[0].tile_size, 16);
  EXPECT_EQ(cloned_dims[1].tile_size, 2);

  auto orig_dims = original_space->dimensions();
  EXPECT_FALSE(orig_dims[0].tile_size.has_value());
  EXPECT_FALSE(orig_dims[1].tile_size.has_value());

  // Assign different tile sizes to original_space.
  EXPECT_OK(original_space->AssignTileSizes({32, 4}));
  EXPECT_FALSE(original_space->IsSymbolic());
  EXPECT_EQ(original_space->dimensions()[0].tile_size, 32);
  EXPECT_EQ(original_space->dimensions()[1].tile_size, 4);

  // Cloned space remains unaffected.
  EXPECT_EQ(cloned_space->dimensions()[0].tile_size, 16);
  EXPECT_EQ(cloned_space->dimensions()[1].tile_size, 2);
}

TEST_F(TilingSpaceTest, CloneIntoAnotherContextRebindsRootTiles) {
  auto root = ParseAndGetRoot(R"(
      HloModule m
      ENTRY e {
        p0 = f32[1000, 10] parameter(0)
        ROOT a0 = f32[1000, 10] exponential(p0)
      }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  mlir::MLIRContext source_context;
  ASSERT_OK_AND_ASSIGN(auto original_space,
                       TilingSpace::Create(*fusion_adaptor, &source_context));
  EXPECT_EQ(original_space->mlir_context(), &source_context);

  mlir::MLIRContext target_context;
  std::unique_ptr<TilingSpace> cloned_space =
      original_space->Clone(&target_context);
  ASSERT_NE(cloned_space, nullptr);
  EXPECT_EQ(cloned_space->mlir_context(), &target_context);
  EXPECT_EQ(cloned_space->num_dimensions(), original_space->num_dimensions());

  for (const auto& root_tile : cloned_space->tiled_roots()) {
    for (const auto& dim_tile : root_tile.dim_tiles()) {
      EXPECT_EQ(dim_tile.size.GetContext(), &target_context);
      EXPECT_EQ(dim_tile.offset.GetContext(), &target_context);
      EXPECT_EQ(dim_tile.stride.GetContext(), &target_context);
      EXPECT_EQ(dim_tile.upper_bound.GetContext(), &target_context);
    }
  }

  EXPECT_TRUE(cloned_space->IsSymbolic());
  EXPECT_OK(cloned_space->AssignTileSizes({64, 2}));
  EXPECT_FALSE(cloned_space->IsSymbolic());
  EXPECT_EQ(cloned_space->dimensions()[0].tile_size, 64);
  EXPECT_EQ(cloned_space->dimensions()[1].tile_size, 2);
  EXPECT_TRUE(original_space->IsSymbolic());
}

TEST_F(TilingSpaceTest,
       ElementwiseChainRehashDoesNotInvalidateDimensionPointers) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule m
    fused_computation {
      p0 = f32[2,4,8,16] parameter(0)
      p1 = f32[2,4,8,16] parameter(1)
      p2 = f32[2,4,8,16] parameter(2)
      p3 = f32[2,4,8,16] parameter(3)
      p4 = f32[2,4,8,16] parameter(4)
      p5 = f32[2,4,8,16] parameter(5)
      p6 = f32[2,4,8,16] parameter(6)
      p7 = f32[2,4,8,16] parameter(7)
      a0 = f32[2,4,8,16] add(p0, p1)
      a1 = f32[2,4,8,16] multiply(a0, p2)
      a2 = f32[2,4,8,16] subtract(a1, p3)
      a3 = f32[2,4,8,16] maximum(a2, p4)
      a4 = f32[2,4,8,16] minimum(a3, p5)
      a5 = f32[2,4,8,16] divide(a4, p6)
      a6 = f32[2,4,8,16] add(a5, p7)
      a7 = f32[2,4,8,16] multiply(a6, a0)
      a8 = f32[2,4,8,16] subtract(a7, a1)
      a9 = f32[2,4,8,16] maximum(a8, a2)
      a10 = f32[2,4,8,16] minimum(a9, a3)
      ROOT out = f32[2,4,8,16] add(a10, a4)
    }
    ENTRY main {
      p0 = f32[2,4,8,16] parameter(0)
      p1 = f32[2,4,8,16] parameter(1)
      p2 = f32[2,4,8,16] parameter(2)
      p3 = f32[2,4,8,16] parameter(3)
      p4 = f32[2,4,8,16] parameter(4)
      p5 = f32[2,4,8,16] parameter(5)
      p6 = f32[2,4,8,16] parameter(6)
      p7 = f32[2,4,8,16] parameter(7)
      ROOT fusion = f32[2,4,8,16] fusion(p0, p1, p2, p3, p4, p5, p6, p7),
        kind=kLoop, calls=fused_computation
    }
  )");
  ASSERT_OK(module.status());
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module.value()->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  std::unique_ptr<TilingSpace> cloned = space->Clone();
  const HloComputation* comp = module.value()
                                   ->entry_computation()
                                   ->root_instruction()
                                   ->fused_instructions_computation();
  for (const HloInstruction* param : comp->parameter_instructions()) {
    for (int64_t dim = 0; dim < 4; ++dim) {
      EXPECT_EQ(cloned->GetDimensionInfo(*param, dim).id, TiledDimId(dim));
    }
  }
}

TEST_F(TilingSpaceTest, GetPowerOf2TileSizesInRange) {
  EXPECT_THAT(GetPowerOf2TileSizesInRange(0), IsOkAndHolds(ElementsAre(1)));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(1), IsOkAndHolds(ElementsAre(1)));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(4),
              IsOkAndHolds(ElementsAre(1, 2, 4)));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(5),
              IsOkAndHolds(ElementsAre(1, 2, 4, 5)));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(11),
              IsOkAndHolds(ElementsAre(1, 2, 4, 8, 11)));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(192, /*min_tile_size=*/16),
              IsOkAndHolds(ElementsAre(16, 32, 64, 128, 192)));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(192, /*min_tile_size=*/192),
              IsOkAndHolds(ElementsAre(192)));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(1024, /*min_tile_size=*/2,
                                          /*max_tile_size=*/256),
              IsOkAndHolds(ElementsAre(2, 4, 8, 16, 32, 64, 128, 256, 1024)));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(256, /*min_tile_size=*/2,
                                          /*max_tile_size=*/256),
              IsOkAndHolds(ElementsAre(2, 4, 8, 16, 32, 64, 128, 256)));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(-5),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Dimension size must be non-negative."));
  EXPECT_THAT(GetPowerOf2TileSizesInRange(8, /*min_tile_size=*/0),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Minimum tile size must be positive."));
}

TEST_F(TilingSpaceTest, GetCandidateTilings) {
  HloInstruction* root = ParseAndGetRoot(R"(
      HloModule m
      add {
        p0 = f32[] parameter(0)
        p1 = f32[] parameter(1)
        ROOT res = f32[] add(p0, p1)
      }
      ENTRY e {
        p0 = f32[2,4] parameter(0)
        c0 = f32[] constant(0)
        ROOT r = f32[2] reduce(p0, c0), dimensions={1}, to_apply=add
      }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(auto valid_tilings, tiling_space->GetCandidateTilings());
  EXPECT_THAT(valid_tilings, ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2),
                                         ElementsAre(1, 4), ElementsAre(2, 1),
                                         ElementsAre(2, 2), ElementsAre(2, 4)));

  // Custom callback can restrict the candidate tile sizes for the reduction
  // dimension.
  ASSERT_OK_AND_ASSIGN(
      auto filtered_valid_tilings,
      tiling_space->GetCandidateTilings(
          [](const TilingSpace::DimensionInfo& dim) {
            int64_t min_tile_size =
                dim.type == TilingSpace::DimensionSemantics::kSequential ? 2
                                                                         : 1;
            return GetPowerOf2TileSizesInRange(dim.dimension_size,
                                               min_tile_size);
          }));
  EXPECT_THAT(filtered_valid_tilings,
              ElementsAre(ElementsAre(1, 2), ElementsAre(1, 4),
                          ElementsAre(2, 2), ElementsAre(2, 4)));
}

TEST_F(TilingSpaceTest,
       GetCandidateTilingsDoesNotTileInexactVariadicReduction) {
  auto valid_tilings = [&](absl::string_view type0, absl::string_view type1)
      -> absl::StatusOr<std::vector<llvm::SmallVector<int64_t, 4>>> {
    HloInstruction* root = ParseAndGetRoot(absl::Substitute(R"(
      HloModule m
      add {
        acc0 = $0[] parameter(0)
        acc1 = $1[] parameter(1)
        x0 = $0[] parameter(2)
        x1 = $1[] parameter(3)
        sum0 = $0[] add(acc0, x0)
        sum1 = $1[] add(acc1, x1)
        ROOT res = ($0[], $1[]) tuple(sum0, sum1)
      }
      ENTRY e {
        p0 = $0[2,4] parameter(0)
        p1 = $1[2,4] parameter(1)
        c0 = $0[] constant(0)
        c1 = $1[] constant(0)
        ROOT r = ($0[2], $1[2]) reduce(p0, p1, c0, c1), dimensions={1}, to_apply=add
      }
    )",
                                                            type0, type1));
    auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
    absl::StatusOr<std::unique_ptr<TilingSpace>> tiling_space =
        TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_);
    if (!tiling_space.ok()) {
      return tiling_space.status();
    }
    return (*tiling_space)->GetCandidateTilings();
  };

  EXPECT_THAT(valid_tilings("f32", "s32"),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2),
                                       ElementsAre(1, 4), ElementsAre(2, 1),
                                       ElementsAre(2, 2), ElementsAre(2, 4))));
  // A tiled reduction accumulates in the type of each output, which is not
  // exact for a 16-bit float. Only the reduced dimension stays untiled.
  EXPECT_THAT(valid_tilings("bf16", "s32"),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 4), ElementsAre(2, 4))));
  EXPECT_THAT(valid_tilings("s32", "bf16"),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 4), ElementsAre(2, 4))));
}

TEST_F(TilingSpaceTest, ScanWithElementwiseEpiloguePropagatesDimensions) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    add {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      a = f32[8] add(p0, p1)
      ROOT t = (f32[8], f32[8]) tuple(a, a)
    }
    fused_computation {
      p0 = f32[8,128] parameter(0)
      init = f32[8] parameter(1)
      scan = (f32[8,128], f32[8]) scan(p0, init), dimensions={1},
        num_carries=1, is_associative=true, to_apply=add
      gte = f32[8,128] get-tuple-element(scan), index=0
      ROOT exp = f32[8,128] exponential(gte)
    }
    ENTRY e {
      p0 = f32[8,128] parameter(0)
      init = f32[8] parameter(1)
      ROOT fusion = f32[8,128] fusion(p0, init), kind=kCustom, calls=fused_computation
    }
  )");
  const HloInstruction* exp = root->fused_expression_root();
  const HloInstruction* scan = exp->operand(0)->operand(0);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_EQ(tiling_space->GetDimensionInfo(*scan, 0).type,
            TilingSpace::DimensionSemantics::kParallel);
  EXPECT_EQ(tiling_space->GetDimensionInfo(*scan, 1).type,
            TilingSpace::DimensionSemantics::kSequential);
}

TEST_F(TilingSpaceTest, ScanWithProducerConsumerEpiloguePropagatesDimensions) {
  auto root = ParseAndGetRoot(R"(
    HloModule m
    add {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      a = f32[8] add(p0, p1)
      ROOT t = (f32[8], f32[8]) tuple(a, a)
    }
    scan_computation {
      p0 = f32[8,128] parameter(0)
      init = f32[8] parameter(1)
      scan = (f32[8,128], f32[8]) scan(p0, init), dimensions={1},
        num_carries=1, is_associative=true, to_apply=add
      ROOT gte = f32[8,128] get-tuple-element(scan), index=0
    }
    epilogue_computation {
      p0 = f32[8,128] parameter(0)
      ROOT exp = f32[8,128] exponential(p0)
    }
    ENTRY e {
      p0 = f32[8,128] parameter(0)
      init = f32[8] parameter(1)
      scan_fusion = f32[8,128] fusion(p0, init), kind=kCustom,
        calls=scan_computation
      ROOT epilogue_fusion = f32[8,128] fusion(scan_fusion), kind=kCustom,
        calls=epilogue_computation
    }
  )");
  const HloInstruction* epilogue_fusion = root;
  const HloInstruction* scan_fusion = epilogue_fusion->operand(0);
  const HloInstruction* scan =
      scan_fusion->fused_instructions_computation()->GetInstructionWithName(
          "scan");
  auto fusion_adaptor =
      HloFusionAdaptor::ForProducerConsumer(scan_fusion, epilogue_fusion);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_EQ(tiling_space->GetDimensionInfo(*scan, 0).type,
            TilingSpace::DimensionSemantics::kParallel);
  EXPECT_EQ(tiling_space->GetDimensionInfo(*scan, 1).type,
            TilingSpace::DimensionSemantics::kSequential);
}

TEST_F(TilingSpaceTest, ScanWithNonElementwiseEpilogueIsRejected) {
  // The transpose stops the propagation of the scan dimension.
  auto root = ParseAndGetRoot(R"(
    HloModule m
    add {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      a = f32[8] add(p0, p1)
      ROOT t = (f32[8], f32[8]) tuple(a, a)
    }
    fused_computation {
      p0 = f32[8,128] parameter(0)
      init = f32[8] parameter(1)
      scan = (f32[8,128], f32[8]) scan(p0, init), dimensions={1},
        num_carries=1, is_associative=true, to_apply=add
      gte = f32[8,128] get-tuple-element(scan), index=0
      ROOT transpose = f32[128,8] transpose(gte), dimensions={1,0}
    }
    ENTRY e {
      p0 = f32[8,128] parameter(0)
      init = f32[8] parameter(1)
      ROOT fusion = f32[128,8] fusion(p0, init), kind=kCustom, calls=fused_computation
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  EXPECT_THAT(TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("could not be located in the tiling space")));
}

TEST_F(TilingSpaceTest, GatherSingleIndexedDimCreatesRTVar) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      operand = bf16[200,64] parameter(0)
      indices = s32[32,1] parameter(1)
      ROOT gather = bf16[32,8,16] gather(operand, indices),
        offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0},
        index_vector_dim=1, slice_sizes={8,16}
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 32 dim ID:0
          hlo: %gather = bf16[32,8,16]{2,1,0} gather(%operand, %indices), offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={8,16}
        1 type: parallel size: 8 dim ID:1
          hlo: %gather = bf16[32,8,16]{2,1,0} gather(%operand, %indices), offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={8,16}
        2 type: parallel size: 16 dim ID:2
          hlo: %gather = bf16[32,8,16]{2,1,0} gather(%operand, %indices), offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={8,16}
    Runtime variables:
        0 bounds: [0, 192] hlo: %indices = s32[32,1]{1,0} parameter(1)
    Root tiles:
        0 root tile:  offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2] sizes [ts_0, ts_1, ts_2] strides [1, 1, 1] upper bounds [32, 8, 16]
  )"));
}

TEST_F(TilingSpaceTest, GatherMultiIndexedDimCreatesRTVars) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    ENTRY e {
      operand = bf16[128,64,32] parameter(0)
      indices = s32[32,2] parameter(1)
      ROOT gather = bf16[32,1,16,4] gather(operand, indices),
        offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={2,0},
        index_vector_dim=1, slice_sizes={1,16,4}
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 32 dim ID:0
          hlo: %gather = bf16[32,1,16,4]{3,2,1,0} gather(%operand, %indices), offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={2,0}, index_vector_dim=1, slice_sizes={1,16,4}
        1 type: parallel size: 1 dim ID:1
          hlo: %gather = bf16[32,1,16,4]{3,2,1,0} gather(%operand, %indices), offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={2,0}, index_vector_dim=1, slice_sizes={1,16,4}
        2 type: parallel size: 16 dim ID:2
          hlo: %gather = bf16[32,1,16,4]{3,2,1,0} gather(%operand, %indices), offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={2,0}, index_vector_dim=1, slice_sizes={1,16,4}
        3 type: parallel size: 4 dim ID:3
          hlo: %gather = bf16[32,1,16,4]{3,2,1,0} gather(%operand, %indices), offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={2,0}, index_vector_dim=1, slice_sizes={1,16,4}
    Runtime variables:
        0 bounds: [0, 28] hlo: %indices = s32[32,2]{1,0} parameter(1)
        1 bounds: [0, 127] hlo: %indices = s32[32,2]{1,0} parameter(1)
    Root tiles:
        0 root tile:  offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2, tid_3 * ts_3] sizes [ts_0, ts_1, ts_2, ts_3] strides [1, 1, 1, 1] upper bounds [32, 1, 16, 4]
  )"));
}

TEST_F(TilingSpaceTest, GatherBatchingDimsIsRejected) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      operand = bf16[8,128,64] parameter(0)
      indices = s32[8,32,1] parameter(1)
      ROOT gather = bf16[8,32,16] gather(operand, indices),
        offset_dims={2}, collapsed_slice_dims={1},
        operand_batching_dims={0}, start_indices_batching_dims={0},
        start_index_map={1}, index_vector_dim=2, slice_sizes={1,1,16}
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  EXPECT_THAT(
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("Gather with empty start_index_map or batching "
                         "dimensions")));
}

TEST_F(TilingSpaceTest, ReduceWindowRegistersParallelAndWindowDims) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[4,16,10] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[4,7,9] reduce-window(operand, init),
        window={size=1x3x2 stride=1x2x1}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 4 dim ID:0
          hlo: %rw = f32[4,7,9]{2,1,0} reduce-window(%operand, %init), window={size=1x3x2 stride=1x2x1}, to_apply=%add
        1 type: parallel size: 7 dim ID:1
          hlo: %rw = f32[4,7,9]{2,1,0} reduce-window(%operand, %init), window={size=1x3x2 stride=1x2x1}, to_apply=%add
        2 type: parallel size: 9 dim ID:2
          hlo: %rw = f32[4,7,9]{2,1,0} reduce-window(%operand, %init), window={size=1x3x2 stride=1x2x1}, to_apply=%add
        3 type: window size: 3 dim ID:4
          hlo: %rw = f32[4,7,9]{2,1,0} reduce-window(%operand, %init), window={size=1x3x2 stride=1x2x1}, to_apply=%add
        4 type: window size: 2 dim ID:5
          hlo: %rw = f32[4,7,9]{2,1,0} reduce-window(%operand, %init), window={size=1x3x2 stride=1x2x1}, to_apply=%add
    Root tiles:
        0 root tile:  offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2] sizes [ts_0, ts_1, ts_2] strides [1, 1, 1] upper bounds [4, 7, 9]
  )"));
}

TEST_F(TilingSpaceTest,
       GetCandidateTilingsAndExpandTileSizesSkipWindowIndexDimensions) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[6,4] parameter(0)
      c0 = f32[] constant(0)
      red = f32[6] reduce(p0, c0), dimensions={1}, to_apply=add
      ROOT rw = f32[4] reduce-window(red, c0), window={size=3}, to_apply=add
    }
    ENTRY e {
      p0 = f32[6,4] parameter(0)
      ROOT fusion = f32[4] fusion(p0), kind=kCustom, calls=f
    }
  )hlo"));
  // Dimensions are: 0 (parallel, 4), 1 (window, 3), 2 (sequential, 4).
  ASSERT_EQ(tiling_space->num_dimensions(), 3);
  EXPECT_THAT(tiling_space->ExpandTileSizes({2, 4}), ElementsAre(2, 1, 4));

  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr v2 = CreateDimExpr(2, &symbolic_expr_context_);
  // Reference the kWindowIndex dim v1 to verify it is expanded to 1.
  tiling_space->AddConstraint(ConstraintExpression({v1, Interval{1, 1}}));
  tiling_space->AddConstraint(ConstraintExpression({v2, Interval{1, 2}}));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 2}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 4}));

  llvm::SmallVector<TiledDimId> queried_dims;
  EXPECT_THAT(tiling_space->GetCandidateTilings(
                  [&](const TilingSpace::DimensionInfo& dim) {
                    queried_dims.push_back(dim.id);
                    return GetPowerOf2TileSizesInRange(dim.dimension_size);
                  }),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2),
                                       ElementsAre(2, 1), ElementsAre(2, 2),
                                       ElementsAre(4, 1), ElementsAre(4, 2))));
  EXPECT_THAT(queried_dims, ElementsAre(TiledDimId(0), TiledDimId(2)));
}

TEST_F(TilingSpaceTest, ReduceWindowBaseDilationIsSupported) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[8,8] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[14,7] reduce-window(operand, init),
        window={size=2x2 lhs_dilate=2x1}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 14 dim ID:0 hlo: %rw = f32[14,7]{1,0} reduce-window(%operand, %init), window={size=2x2 lhs_dilate=2x1}, to_apply=%add
        1 type: parallel size: 7 dim ID:1 hlo: %rw = f32[14,7]{1,0} reduce-window(%operand, %init), window={size=2x2 lhs_dilate=2x1}, to_apply=%add
        2 type: window size: 2 dim ID:2 hlo: %rw = f32[14,7]{1,0} reduce-window(%operand, %init), window={size=2x2 lhs_dilate=2x1}, to_apply=%add
        3 type: window size: 2 dim ID:3 hlo: %rw = f32[14,7]{1,0} reduce-window(%operand, %init), window={size=2x2 lhs_dilate=2x1}, to_apply=%add
    Root tiles:
        0 root tile:  offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1] strides [1, 1] upper bounds [14, 7]
  )"));
}

TEST_F(TilingSpaceTest, ReduceWindowReversalIsSupported) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[8,8] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[7,7] reduce-window(operand, init),
        window={size=2x2 rhs_reversal=1x0}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 7 dim ID:0 hlo: %rw = f32[7,7]{1,0} reduce-window(%operand, %init), window={size=2x2 rhs_reversal=1x0}, to_apply=%add
        1 type: parallel size: 7 dim ID:1 hlo: %rw = f32[7,7]{1,0} reduce-window(%operand, %init), window={size=2x2 rhs_reversal=1x0}, to_apply=%add
        2 type: window size: 2 dim ID:2 hlo: %rw = f32[7,7]{1,0} reduce-window(%operand, %init), window={size=2x2 rhs_reversal=1x0}, to_apply=%add
        3 type: window size: 2 dim ID:3 hlo: %rw = f32[7,7]{1,0} reduce-window(%operand, %init), window={size=2x2 rhs_reversal=1x0}, to_apply=%add
    Root tiles:
        0 root tile:  offsets [tid_0 * ts_0, tid_1 * ts_1] sizes [ts_0, ts_1] strides [1, 1] upper bounds [7, 7]
  )"));
}

TEST_F(TilingSpaceTest, VariadicReduceWindowIsSupported) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add_pair {
      a0 = f32[] parameter(0)
      a1 = f32[] parameter(1)
      b0 = f32[] parameter(2)
      b1 = f32[] parameter(3)
      sum0 = f32[] add(a0, b0)
      sum1 = f32[] add(a1, b1)
      ROOT t = (f32[], f32[]) tuple(sum0, sum1)
    }
    ENTRY e {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      c0 = f32[] constant(0)
      ROOT rw = (f32[7], f32[7]) reduce-window(p0, p1, c0, c0),
        window={size=2}, to_apply=add_pair
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 7 dim ID:0 hlo: %rw = (f32[7]{0}, f32[7]{0}) reduce-window(%p0, %p1, %c0, %c0), window={size=2}, to_apply=%add_pair
        1 type: window size: 2 dim ID:1 hlo: %rw = (f32[7]{0}, f32[7]{0}) reduce-window(%p0, %p1, %c0, %c0), window={size=2}, to_apply=%add_pair
    Root tiles:
        0 root tile:  offsets [tid_0 * ts_0] sizes [ts_0] strides [1] upper bounds [7]
        1 root tile:  offsets [tid_0 * ts_0] sizes [ts_0] strides [1] upper bounds [7]
  )"));
}

TEST_F(TilingSpaceTest, InteriorVariadicReduceWindowIsSupported) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    HloModule m
    add_pair {
      a0 = f32[] parameter(0)
      a1 = f32[] parameter(1)
      b0 = f32[] parameter(2)
      b1 = f32[] parameter(3)
      sum0 = f32[] add(a0, b0)
      sum1 = f32[] add(a1, b1)
      ROOT t = (f32[], f32[]) tuple(sum0, sum1)
    }
    f {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      c0 = f32[] constant(0)
      rw = (f32[7], f32[7]) reduce-window(p0, p1, c0, c0),
        window={size=2}, to_apply=add_pair
      ROOT gte = f32[7] get-tuple-element(rw), index=0
    }
    ENTRY e {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[7] fusion(p0, p1), kind=kCustom, calls=f
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(*tiling_space, MatchString(R"(
    Dimensions:
        0 type: parallel size: 7 dim ID:0 hlo: %gte = f32[7]{0} get-tuple-element(%rw), index=0
        1 type: window size: 2 dim ID:1 hlo: %rw = (f32[7]{0}, f32[7]{0}) reduce-window(%p0, %p1, %c0, %c0), window={size=2}, to_apply=%add_pair
    Root tiles:
        0 root tile:  offsets [tid_0 * ts_0] sizes [ts_0] strides [1] upper bounds [7]
  )"));
}

TEST_F(TilingSpaceTest, IsSatisfiedByRejectsNonPositiveTileSizes) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 8}));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 12}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 0}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, -4}));
}

TEST_F(TilingSpaceTest, IsSatisfiedByChecksAddedConstraints) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(24, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(40, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));
  ASSERT_FALSE(tiling_space->constraints().empty());

  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 8}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 12}));
  // Guards against modulo by zero for non-positive tile sizes.
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 0}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, -4}));
}

TEST_F(TilingSpaceTest, GetCandidateTilingsFiltersByConstraints) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  // v1 must divide both 24 and 40 (gcd = 8), leaving {1, 2, 4, 8}.
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(24, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(40, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));

  EXPECT_THAT(tiling_space->GetCandidateTilings(),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2),
                                       ElementsAre(1, 4), ElementsAre(1, 8),
                                       ElementsAre(2, 1), ElementsAre(2, 2),
                                       ElementsAre(2, 4), ElementsAre(2, 8))));
}

TEST_F(TilingSpaceTest, GetCandidateTilingsWithCallbackFiltersByConstraints) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(24, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(40, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));

  EXPECT_THAT(tiling_space->GetCandidateTilings(
                  [](const TilingSpace::DimensionInfo& dim) {
                    return GetPowerOf2TileSizesInRange(dim.dimension_size,
                                                       /*min_tile_size=*/2);
                  }),
              IsOkAndHolds(ElementsAre(ElementsAre(2, 2), ElementsAre(2, 4),
                                       ElementsAre(2, 8))));
}

TEST_F(TilingSpaceTest, AssignTileSizesRejectsInvalidTilingsWithoutMutating) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(24, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(40, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));

  EXPECT_THAT(tiling_space->AssignTileSizes({2, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Tile sizes must be positive, got: 2,0")));
  EXPECT_TRUE(tiling_space->IsSymbolic());
  EXPECT_THAT(tiling_space->AssignTileSizes({2, 12}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(tiling_space->IsSymbolic());
  EXPECT_OK(tiling_space->AssignTileSizes({2, 8}));
}

TEST_F(TilingSpaceTest,
       AssignTileSizesRejectsNonPositiveTileSizesWhenUnconstrained) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  EXPECT_THAT(tiling_space->AssignTileSizes({2, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Tile sizes must be positive, got: 2,0")));
  EXPECT_TRUE(tiling_space->IsSymbolic());
  EXPECT_THAT(tiling_space->AssignTileSizes({2, -4}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Tile sizes must be positive, got: 2,-4")));
  EXPECT_TRUE(tiling_space->IsSymbolic());
}

TEST_F(TilingSpaceTest, FormatsMultiFactorConstraints) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression({v0, Interval{1, 2}}));
  tiling_space->AddConstraint(ConstraintExpression({v1, Interval{2, 2}}) ||
                              ConstraintExpression({v1, Interval{4, 4}}));

  EXPECT_THAT(
      tiling_space->ToString(),
      HasSubstr(
          "Constraints:\nv0 in [1, 2] && (v1 in [2, 2] || v1 in [4, 4])\n"));
  EXPECT_THAT(tiling_space->AssignTileSizes({2, 8}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Tile sizes 2,8 do not satisfy constraints: "
                                 "v0 in [1, 2] && "
                                 "(v1 in [2, 2] || v1 in [4, 4])")));
}

TEST_F(TilingSpaceTest, ClonePreservesConstraints) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(24, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(40, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));

  auto cloned = tiling_space->Clone();
  EXPECT_TRUE(cloned->IsSatisfiedBy({2, 8}));
  EXPECT_FALSE(cloned->IsSatisfiedBy({2, 12}));
  EXPECT_THAT(cloned->AssignTileSizes({2, 12}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_OK(cloned->AssignTileSizes({2, 8}));
}

TEST_F(TilingSpaceTest, ConstraintsHandleReplicaDimensions) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT sum = f32[] add(p0, p1)
    }
    ENTRY e {
      p0 = f32[32,16] parameter(0)
      ROOT rs = f32[8,16] reduce-scatter(p0),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  // Dimensions are: 0 (parallel, 8), 1 (parallel, 16), 2 (replica, 4).
  ASSERT_EQ(tiling_space->num_dimensions(), 3);
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr v2 = CreateDimExpr(2, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(4, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));
  // Reference the kReplica dim v2 to verify it is expanded to 1.
  tiling_space->AddConstraint(ConstraintExpression({v2, Interval{1, 1}}));

  // tile_sizes excludes the kReplica dimension (length 2).
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 4}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 8}));

  auto cloned_ok = tiling_space->Clone();
  EXPECT_OK(cloned_ok->AssignTileSizes({2, 4}));

  auto cloned_bad = tiling_space->Clone();
  EXPECT_THAT(cloned_bad->AssignTileSizes({2, 8}),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(TilingSpaceTest,
       GetCandidateTilingsHandlesZeroSizedDimensionWithConstraint) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[0,12] parameter(0)
      ROOT exp = f32[0,12] exponential(p0)
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(16, &symbolic_expr_context_) % v1,
       Interval{0, 0}}));

  EXPECT_THAT(tiling_space->GetCandidateTilings(),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2),
                                       ElementsAre(1, 4), ElementsAre(1, 8))));

  // Non-positive tile sizes are rejected consistently by `IsSatisfiedBy` and
  // `AssignTileSizes`, even for zero-sized dimensions.
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({0, 4}));
  EXPECT_THAT(tiling_space->AssignTileSizes({0, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({1, 4}));
  EXPECT_OK(tiling_space->AssignTileSizes({1, 4}));
}

TEST_F(TilingSpaceTest, GetCandidateTilingsPrunesSingleDimAndDefersMultiDim) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,8] parameter(0)
      ROOT exp = f32[2,8] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression({v1, Interval{2, 8}}));
  tiling_space->AddConstraint(ConstraintExpression({v0 * v1, Interval{1, 8}}));

  EXPECT_THAT(tiling_space->GetCandidateTilings(),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 2), ElementsAre(1, 4),
                                       ElementsAre(1, 8), ElementsAre(2, 2),
                                       ElementsAre(2, 4))));
}

TEST_F(TilingSpaceTest,
       GetCandidateTilingsReturnsEarlyWhenDimCandidatesPruned) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[8,12] parameter(0)
      ROOT exp = f32[8,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v0 = CreateDimExpr(0, &symbolic_expr_context_);
  // Dimension 0 has size 8, so candidates are {1, 2, 4, 8}; none fall in [5,
  // 7].
  tiling_space->AddConstraint(ConstraintExpression({v0, Interval{5, 7}}));

  llvm::SmallVector<TiledDimId> queried_dims;
  EXPECT_THAT(tiling_space->GetCandidateTilings(
                  [&](const TilingSpace::DimensionInfo& dim) {
                    queried_dims.push_back(dim.id);
                    return GetPowerOf2TileSizesInRange(dim.dimension_size);
                  }),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(queried_dims, ElementsAre(TiledDimId(0)));
}

TEST_F(TilingSpaceTest,
       GetCandidateTilingsReturnsEarlyWhenConstraintUnsatisfiable) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  tiling_space->AddConstraint(ConstraintExpression::GetUnsatisfiable());

  llvm::SmallVector<TiledDimId> queried_dims;
  EXPECT_THAT(tiling_space->GetCandidateTilings(
                  [&](const TilingSpace::DimensionInfo& dim) {
                    queried_dims.push_back(dim.id);
                    return GetPowerOf2TileSizesInRange(dim.dimension_size);
                  }),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(queried_dims, IsEmpty());
}
TEST_F(TilingSpaceTest,
       GetCandidateTilingsPrunesNonPositiveTileSizesWhenConstrained) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v0 = CreateDimExpr(0, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression({v0, Interval{-4, 4}}));

  llvm::SmallVector<TiledDimId> queried_dims;
  EXPECT_THAT(tiling_space->GetCandidateTilings(
                  [&](const TilingSpace::DimensionInfo& dim)
                      -> absl::StatusOr<std::vector<int64_t>> {
                    queried_dims.push_back(dim.id);
                    return std::vector<int64_t>{-2, 0};
                  }),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(queried_dims, ElementsAre(TiledDimId(0)));
}

TEST_F(TilingSpaceTest,
       GetCandidateTilingsPrunesNonPositiveTileSizesWhenUnconstrained) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));

  llvm::SmallVector<TiledDimId> queried_dims;
  EXPECT_THAT(tiling_space->GetCandidateTilings(
                  [&](const TilingSpace::DimensionInfo& dim)
                      -> absl::StatusOr<std::vector<int64_t>> {
                    queried_dims.push_back(dim.id);
                    return std::vector<int64_t>{-2, 0};
                  }),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(queried_dims, ElementsAre(TiledDimId(0)));
}

TEST_F(TilingSpaceTest,
       GetCandidateTilingsDoesNotOverPruneUnconstrainedOrBranch) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[4,4] parameter(0)
      ROOT exp = f32[4,4] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint((ConstraintExpression({v0, Interval{1, 1}}) &&
                               ConstraintExpression({v1, Interval{1, 1}})) ||
                              ConstraintExpression({v1, Interval{4, 4}}));

  EXPECT_THAT(tiling_space->GetCandidateTilings(),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 1), ElementsAre(1, 4),
                                       ElementsAre(2, 4), ElementsAre(4, 4))));
}

TEST_F(TilingSpaceTest, GetCandidateTilingsSkipsReplicaDimensionDuringPruning) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT sum = f32[] add(p0, p1)
    }
    ENTRY e {
      p0 = f32[8,4] parameter(0)
      ROOT rs = f32[2,4] reduce-scatter(p0),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
    }
  )hlo"));
  // Dimensions are: 0 (parallel, 2), 1 (parallel, 4), 2 (replica, 4).
  ASSERT_EQ(tiling_space->num_dimensions(), 3);
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  SymbolicExpr v2 = CreateDimExpr(2, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression({v1, Interval{1, 2}}));
  tiling_space->AddConstraint(ConstraintExpression({v2, Interval{1, 1}}));

  llvm::SmallVector<TiledDimId> queried_dims;
  EXPECT_THAT(tiling_space->GetCandidateTilings(
                  [&](const TilingSpace::DimensionInfo& dim) {
                    queried_dims.push_back(dim.id);
                    return GetPowerOf2TileSizesInRange(dim.dimension_size);
                  }),
              IsOkAndHolds(ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2),
                                       ElementsAre(2, 1), ElementsAre(2, 2))));
  EXPECT_THAT(queried_dims, ElementsAre(TiledDimId(0), TiledDimId(1)));
}

TEST_F(TilingSpaceTest, ExpandTileSizesInsertsOnesForReplicaDimensions) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT sum = f32[] add(p0, p1)
    }
    f {
      lhs = f32[8,16] parameter(0)
      rhs = f32[16,4] parameter(1)
      dot = f32[8,4] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT rs = f32[2,4] reduce-scatter(dot),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
    }
    ENTRY e {
      lhs = f32[8,16] parameter(0)
      rhs = f32[16,4] parameter(1)
      ROOT fusion = f32[2,4] fusion(lhs, rhs), kind=kCustom, calls=f
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  // Dimensions are: 0 (parallel, 2), 1 (parallel, 4), 2 (replica, 4),
  // 3 (sequential, 16).
  ASSERT_EQ(tiling_space->num_dimensions(), 4);
  EXPECT_THAT(tiling_space->ExpandTileSizes({2, 4, 8}),
              ElementsAre(2, 4, 1, 8));
}

TEST_F(TilingSpaceTest,
       AddConstraintIgnoresAlwaysSatisfiedAndConstraintsAfterUnsatisfiable) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  tiling_space->AddConstraint(ConstraintExpression::GetAlwaysSatisfied());
  tiling_space->AddConstraint(ConstraintExpression(
      {CreateSymbolicConstant(1, &symbolic_expr_context_), Interval{1, 1}}));
  EXPECT_THAT(tiling_space->constraints(), IsEmpty());

  tiling_space->AddConstraint(ConstraintExpression::GetUnsatisfiable());
  SymbolicExpr v0 = CreateDimExpr(0, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression({v0, Interval{1, 2}}));
  ASSERT_EQ(tiling_space->constraints().size(), 1);
  EXPECT_FALSE(tiling_space->constraints()[0].is_satisfiable());
}

TEST_F(TilingSpaceTest,
       AddConstraintDeduplicatesPermutedMultiClauseDisjunction) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr c = CreateSymbolicConstant(1, &symbolic_expr_context_);
  ConstraintExpression original =
      ConstraintExpression({v + c, Interval{2, 2}}) ||
      ConstraintExpression({v + c, Interval{3, 3}}) ||
      ConstraintExpression({v + c, Interval{5, 5}});
  ConstraintExpression permuted =
      ConstraintExpression({v + c, Interval{5, 5}}) ||
      ConstraintExpression({v + c, Interval{2, 2}}) ||
      ConstraintExpression({v + c, Interval{3, 3}});

  tiling_space->AddConstraint(original);
  tiling_space->AddConstraint(permuted);
  EXPECT_EQ(tiling_space->constraints().size(), 1);
}

TEST_F(TilingSpaceTest,
       AddConstraintCollapsesToUnsatisfiableOnSingleClauseConflict) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[2,12] parameter(0)
      ROOT exp = f32[2,12] exponential(p0)
    }
  )hlo"));
  SymbolicExpr v0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression({v1, Interval{1, 1}}) ||
                              ConstraintExpression({v1, Interval{4, 4}}));
  tiling_space->AddConstraint(ConstraintExpression({v0, Interval{1, 2}}));
  tiling_space->AddConstraint(ConstraintExpression({v0, Interval{4, 4}}));

  ASSERT_EQ(tiling_space->constraints().size(), 1);
  EXPECT_FALSE(tiling_space->constraints()[0].is_satisfiable());
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({1, 2}));
  EXPECT_THAT(tiling_space->GetCandidateTilings(), IsOkAndHolds(IsEmpty()));
}

TEST_F(TilingSpaceTest,
       FactorizedConstraintsAvoidExponentialDisjunctionBlowup) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[8,8,8,8] parameter(0)
      ROOT exp = f32[8,8,8,8] exponential(p0)
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));

  // Add 12 independent 3-clause disjunctions (3^12 = 531,441 if flattened via
  // Cartesian product). Each disjunction constrains one of the 4 dimensions to
  // {1, 2, 4} using distinct expressions so they are not deduplicated.
  for (int i = 0; i < 12; ++i) {
    SymbolicExpr v = CreateDimExpr(i % 4, &symbolic_expr_context_);
    SymbolicExpr c = CreateSymbolicConstant(i + 1, &symbolic_expr_context_);
    ConstraintExpression disjunction =
        ConstraintExpression({v + c, Interval{1 + i + 1, 1 + i + 1}}) ||
        ConstraintExpression({v + c, Interval{2 + i + 1, 2 + i + 1}}) ||
        ConstraintExpression({v + c, Interval{4 + i + 1, 4 + i + 1}});
    tiling_space->AddConstraint(disjunction);
  }
  // Also add single-clause constraints restricting dim 0 to <= 2 and dim 1
  // to [2, 4], and verify that single-clause constraints are merged at index 0.
  SymbolicExpr v0 = CreateDimExpr(0, &symbolic_expr_context_);
  SymbolicExpr v1 = CreateDimExpr(1, &symbolic_expr_context_);
  tiling_space->AddConstraint(ConstraintExpression({v0, Interval{1, 2}}));
  tiling_space->AddConstraint(ConstraintExpression({v1, Interval{2, 4}}));

  // 1 merged single-clause factor + 12 multi-clause factors (no blowup).
  ASSERT_EQ(tiling_space->constraints().size(), 13);
  EXPECT_EQ(tiling_space->constraints()[0].num_clauses(), 1);

  EXPECT_TRUE(tiling_space->IsSatisfiedBy({1, 2, 1, 1}));
  EXPECT_TRUE(tiling_space->IsSatisfiedBy({2, 4, 4, 2}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({4, 2, 1, 1}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({1, 1, 1, 1}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 2, 3, 1}));
  EXPECT_FALSE(tiling_space->IsSatisfiedBy({2, 4, 8, 2}));

  // Per-dim pruning intersects all factors: dim 0 in {1, 2}, dim 1 in {2, 4},
  // dims 2 and 3 in {1, 2, 4} (pruning 8) -> 2 * 2 * 3 * 3 = 36 candidate
  // tilings.
  ASSERT_OK_AND_ASSIGN(auto candidate_tilings,
                       tiling_space->GetCandidateTilings());
  EXPECT_EQ(candidate_tilings.size(), 36);
  EXPECT_THAT(candidate_tilings, Contains(ElementsAre(2, 4, 4, 2)));
  EXPECT_THAT(candidate_tilings, Not(Contains(ElementsAre(4, 2, 1, 1))));
  EXPECT_THAT(candidate_tilings, Not(Contains(ElementsAre(2, 4, 8, 2))));
}
TEST_F(TilingSpaceTest, WindowDimsCloneAndSimplify) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[16] parameter(0)
      init = f32[] constant(0)
      ROOT rw = f32[14] reduce-window(p0, init), window={size=3}, to_apply=add_fn
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));

  EXPECT_EQ(space->num_dimensions(), 2);
  EXPECT_EQ(space->num_parallel_dimensions(), 1);
  const TilingSpace::DimensionInfo& win_info =
      space->GetDimensionInfo(*root, /*dim_position=*/1);
  EXPECT_EQ(win_info.id, TiledDimId(1));
  EXPECT_EQ(win_info.type, TilingSpace::DimensionSemantics::kWindowIndex);
  EXPECT_EQ(win_info.dimension_size, 3);

  // Clone deep-copies kWindowIndex dimensions.
  std::unique_ptr<TilingSpace> cloned = space->Clone();
  const TilingSpace::DimensionInfo& cloned_win =
      cloned->GetDimensionInfo(*root, /*dim_position=*/1);
  EXPECT_NE(&win_info, &cloned_win);
  EXPECT_EQ(cloned_win.type, TilingSpace::DimensionSemantics::kWindowIndex);
  EXPECT_EQ(cloned_win.dimension_size, 3);

  // AssignTileSizes only takes parallel/sequential dims (not kWindowIndex dims)
  // and SimplifyExpressions uses kWindowIndex bounds [0, 2] (e.g. tid_1 / 4 ==
  // 0).
  ASSERT_OK(cloned->AssignTileSizes({4}));
  SymbolicExpr tid1 = CreateDimExpr(/*id=*/1, &symbolic_expr_context_);
  SymbolicExpr c4 = CreateSymbolicConstant(4, &symbolic_expr_context_);
  auto simplified = cloned->SimplifyExpressions({tid1.floorDiv(c4)});
  EXPECT_FALSE(simplified.is_known_empty);
  ASSERT_EQ(simplified.expressions.size(), 1);
  EXPECT_TRUE(simplified.expressions[0].IsConstantValue(0));
}

TEST_F(TilingSpaceTest, MultiTileRTVarsClone) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      ROOT neg = f32[16] negate(p0)
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));

  space->AppendRTVar(root, /*operand_id=*/0, root->operand(0),
                     /*upper_bound=*/10,
                     TilingSpace::RTVarInfo::IndexVectorSlice{/*dim=*/1,
                                                              /*index=*/0});
  space->AppendRTVar(root, /*operand_id=*/0, root->operand(0),
                     /*upper_bound=*/20,
                     TilingSpace::RTVarInfo::IndexVectorSlice{/*dim=*/1,
                                                              /*index=*/1});

  EXPECT_EQ(space->num_rt_vars(), 2);
  EXPECT_EQ(space->GetRTVarInfos(*root, /*operand_id=*/0).size(), 2);
  auto rt0 =
      space->GetRTVarInfo(*root, /*operand_id=*/0, /*index_vector_coord=*/0);
  auto rt1 =
      space->GetRTVarInfo(*root, /*operand_id=*/0, /*index_vector_coord=*/1);
  ASSERT_TRUE(rt0.has_value());
  ASSERT_TRUE(rt1.has_value());
  EXPECT_TRUE((*rt0)->is_index_tensor());
  EXPECT_EQ((*rt0)->index_vector_slice->dim, 1);
  EXPECT_EQ((*rt0)->index_vector_slice->index, 0);
  EXPECT_EQ((*rt1)->index_vector_slice->dim, 1);
  EXPECT_EQ((*rt1)->index_vector_slice->index, 1);

  std::unique_ptr<TilingSpace> cloned = space->Clone();
  EXPECT_EQ(cloned->GetRTVarInfos(*root, /*operand_id=*/0).size(), 2);
  auto cloned_rt1 =
      cloned->GetRTVarInfo(*root, /*operand_id=*/0, /*index_vector_coord=*/1);
  ASSERT_TRUE(cloned_rt1.has_value());
  EXPECT_TRUE((*cloned_rt1)->is_index_tensor());
  EXPECT_EQ((*cloned_rt1)->index_vector_slice->index, 1);
}

TEST_F(TilingSpaceTest, ScatterUsesSequentialBatchDimAndParallelWindowDims) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      updates = f32[16,1,64] parameter(2)
      ROOT scatter = f32[200,64] scatter(operand, indices, updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_fn
    }
  )hlo"));
  EXPECT_THAT(RunFileCheck(tiling_space->ToString(), R"(
    CHECK:      Dimensions:
    CHECK-NEXT:   0 type: sequential size: 16 dim ID:0
    CHECK-NEXT:   1 type: parallel size: 1 dim ID:1
    CHECK-NEXT:   2 type: parallel size: 64 dim ID:2
    CHECK-NEXT: Runtime variables:
    CHECK-NEXT:   0 bounds: [0, 199] hlo: %indices = s32[16,1]{1,0} parameter(1)
    CHECK-NEXT: Root tiles:
    CHECK-NEXT:   0 root tile:  offsets [rt_0 + tid_1 * ts_1, tid_2 * ts_2] sizes [ts_1, ts_2] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NOT:    1 root tile:
  )"),
              IsOkAndHolds(true));
  EXPECT_TRUE(tiling_space->rt_vars()[0].is_index_tensor());
}

TEST_F(TilingSpaceTest, ScatterWithMultipleIndexDims) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[200,100,64] parameter(0)
      indices = s32[16,2] parameter(1)
      updates = f32[16,1,1,64] parameter(2)
      ROOT scatter = f32[200,100,64] scatter(operand, indices, updates),
        update_window_dims={1,2,3}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0,1}, index_vector_dim=1, to_apply=add_fn
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(RunFileCheck(tiling_space->ToString(), R"(
    CHECK:      Dimensions:
    CHECK-NEXT:   0 type: sequential size: 16 dim ID:0
    CHECK-NEXT:   1 type: parallel size: 1 dim ID:1
    CHECK-NEXT:   2 type: parallel size: 1 dim ID:2
    CHECK-NEXT:   3 type: parallel size: 64 dim ID:3
    CHECK-NEXT: Runtime variables:
    CHECK-NEXT:   0 bounds: [0, 199] hlo: %indices = s32[16,2]{1,0} parameter(1)
    CHECK-NEXT:   1 bounds: [0, 99] hlo: %indices = s32[16,2]{1,0} parameter(1)
    CHECK-NEXT: Root tiles:
    CHECK-NEXT:   0 root tile:  offsets [rt_0 + tid_1 * ts_1, rt_1 + tid_2 * ts_2, tid_3 * ts_3] sizes [ts_1, ts_2, ts_3] strides [1, 1, 1] upper bounds [rt_0 + 1, rt_1 + 1, 64]
    CHECK-NOT:    1 root tile:
  )"),
              IsOkAndHolds(true));
  auto rt_vars = tiling_space->GetRTVarInfos(*root, /*operand_id=*/1);
  ASSERT_EQ(rt_vars.size(), 2);
  EXPECT_TRUE(rt_vars[0]->is_index_tensor());
  EXPECT_EQ(rt_vars[0]->index_vector_slice->index, 0);
  EXPECT_TRUE(rt_vars[1]->is_index_tensor());
  EXPECT_EQ(rt_vars[1]->index_vector_slice->index, 1);
}

TEST_F(TilingSpaceTest, ScatterWithEmptyScatterDimsIsRejected) {
  EXPECT_THAT(CreateTilingSpace(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[32] parameter(0)
      indices = s32[2008,0] parameter(1)
      updates = f32[2008,32] parameter(2)
      ROOT scatter = f32[32] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={},
        scatter_dims_to_operand_dims={}, index_vector_dim=1, to_apply=add_fn
    }
  )hlo"),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("empty scatter_dims_to_operand_dims")));
}

TEST_F(TilingSpaceTest,
       VariadicScatterUsesSequentialBatchDimAndParallelWindowDims) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    HloModule m
    add_pair {
      a0 = f32[] parameter(0)
      a1 = s32[] parameter(1)
      b0 = f32[] parameter(2)
      b1 = s32[] parameter(3)
      sum0 = f32[] add(a0, b0)
      sum1 = s32[] add(a1, b1)
      ROOT pair = (f32[], s32[]) tuple(sum0, sum1)
    }
    ENTRY e {
      op0 = f32[200,64] parameter(0)
      op1 = s32[200,64] parameter(1)
      indices = s32[16,1] parameter(2)
      upd0 = f32[16,1,64] parameter(3)
      upd1 = s32[16,1,64] parameter(4)
      ROOT scatter = (f32[200,64], s32[200,64]) scatter(
          op0, op1, indices, upd0, upd1),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_pair
    }
  )hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_THAT(RunFileCheck(tiling_space->ToString(), R"(
    CHECK:      Dimensions:
    CHECK-NEXT:   0 type: sequential size: 16 dim ID:0
    CHECK-NEXT:   1 type: parallel size: 1 dim ID:1
    CHECK-NEXT:   2 type: parallel size: 64 dim ID:2
    CHECK-NEXT: Runtime variables:
    CHECK-NEXT:   0 bounds: [0, 199] hlo: %indices = s32[16,1]{1,0} parameter(2)
    CHECK-NEXT: Root tiles:
    CHECK-NEXT:   0 root tile:  offsets [rt_0 + tid_1 * ts_1, tid_2 * ts_2] sizes [ts_1, ts_2] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NEXT:   1 root tile:  offsets [rt_0 + tid_1 * ts_1, tid_2 * ts_2] sizes [ts_1, ts_2] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NOT:    2 root tile:
  )"),
              IsOkAndHolds(true));
  EXPECT_EQ(tiling_space->GetRTVarInfos(*root, /*operand_id=*/2).size(), 1);
  EXPECT_TRUE(tiling_space->rt_vars()[0].is_index_tensor());
}

TEST_F(TilingSpaceTest, ScatterClonePreservesRtOffsetAndUpperBound) {
  ASSERT_OK_AND_ASSIGN(auto tiling_space, CreateTilingSpace(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      updates = f32[16,1,64] parameter(2)
      ROOT scatter = f32[200,64] scatter(operand, indices, updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_fn
    }
  )hlo"));
  SymbolicExprContext target_context;
  std::unique_ptr<TilingSpace> cloned = tiling_space->Clone(&target_context);
  EXPECT_THAT(RunFileCheck(cloned->ToString(), R"(
    CHECK:      Root tiles:
    CHECK-NEXT:   0 root tile:  offsets [rt_0 + tid_1 * ts_1, tid_2 * ts_2] sizes [ts_1, ts_2] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NOT:    1 root tile:
  )"),
              IsOkAndHolds(true));
  EXPECT_EQ(
      cloned->tiled_roots()[0].dim_tiles()[0].offset.GetSymbolicExprContext(),
      &target_context);
  EXPECT_EQ(cloned->tiled_roots()[0]
                .dim_tiles()[0]
                .upper_bound.GetSymbolicExprContext(),
            &target_context);
}

TEST_F(TilingSpaceTest, NonRootScatterIsRejected) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    f {
      operand = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      updates = f32[16,1,64] parameter(2)
      s = f32[200,64] scatter(operand, indices, updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_fn
      ROOT neg = f32[200,64] negate(s)
    }
    ENTRY e {
      arg0 = f32[200,64] parameter(0)
      arg1 = s32[16,1] parameter(1)
      arg2 = f32[16,1,64] parameter(2)
      ROOT fusion = f32[200,64] fusion(arg0, arg1, arg2), kind=kCustom, calls=f
    }
  )hlo"));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  EXPECT_THAT(TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("sole fusion root")));
}

TEST_F(TilingSpaceTest, ExplicitAnchorSingleRootMatchesDefault) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    HloModule m
    f {
      p0 = f32[1000,10] parameter(0)
      ROOT a0 = f32[1000,10] exponential(p0)
    }
    ENTRY e {
      p0 = f32[1000,10] parameter(0)
      ROOT fusion = f32[1000,10] fusion(p0), kind=kLoop, calls=f
    }
  )hlo");
  const HloInstruction* root = fusion->fused_expression_root();
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> default_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> anchored_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_, root));
  EXPECT_EQ(anchored_space->ToString(), default_space->ToString());
}

TEST_F(TilingSpaceTest, ExplicitAnchorVariadicReduceRootMatchesDefault) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    HloModule m
    add_pair {
      acc0 = f32[] parameter(0)
      acc1 = s32[] parameter(1)
      x0 = f32[] parameter(2)
      x1 = s32[] parameter(3)
      sum0 = f32[] add(acc0, x0)
      sum1 = s32[] add(acc1, x1)
      ROOT res = (f32[], s32[]) tuple(sum0, sum1)
    }
    f {
      p0 = f32[256,10] parameter(0)
      p1 = s32[256,10] parameter(1)
      c0 = f32[] constant(0)
      c1 = s32[] constant(0)
      ROOT reduce = (f32[10], s32[10]) reduce(p0, p1, c0, c1),
        dimensions={0}, to_apply=add_pair
    }
    ENTRY e {
      p0 = f32[256,10] parameter(0)
      p1 = s32[256,10] parameter(1)
      ROOT fusion = (f32[10], s32[10]) fusion(p0, p1), kind=kLoop, calls=f
    }
  )hlo");
  const HloInstruction* root = fusion->fused_expression_root();
  ASSERT_TRUE(root->shape().IsTuple());
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> default_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> anchored_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_, root));
  EXPECT_EQ(anchored_space->ToString(), default_space->ToString());
}

TEST_F(TilingSpaceSameShapeMultiOutputTest,
       ExplicitAnchorSameShapeMultiOutputMatchesDefault) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    HloModule m
    f {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      add = f32[10,8] add(p0, p1)
      mul = f32[10,8] multiply(p0, p1)
      ROOT t = (f32[10,8], f32[10,8]) tuple(add, mul)
    }
    ENTRY e {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      ROOT fusion = (f32[10,8], f32[10,8]) fusion(p0, p1), kind=kLoop, calls=f
    }
  )hlo");
  const HloInstruction* tuple_root = fusion->fused_expression_root();
  const HloInstruction* root0 = tuple_root->operand(0);
  const HloInstruction* root1 = tuple_root->operand(1);
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> default_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  for (const HloInstruction* anchor : {root0, root1}) {
    SCOPED_TRACE(anchor->name());
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<TilingSpace> anchored_space,
        TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_, anchor));
    EXPECT_EQ(anchored_space->ToString(), default_space->ToString());
  }
}

TEST_F(TilingSpaceTest, ExplicitAnchorRejectsMultiRootIndependentOutputs) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    HloModule m
    f {
      p0 = f32[2,16] parameter(0)
      p1 = s32[2,4] parameter(1)
      ag = (f32[8,16], s32[8,4]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[8,16] get-tuple-element(ag), index=0
      gte1 = s32[8,4] get-tuple-element(ag), index=1
      ROOT t = (f32[8,16], s32[8,4]) tuple(gte0, gte1)
    }
    ENTRY e {
      p0 = f32[2,16] parameter(0)
      p1 = s32[2,4] parameter(1)
      ROOT fusion = (f32[8,16], s32[8,4]) fusion(p0, p1), kind=kCustom, calls=f
    }
  )hlo");
  HloComputation* body = fusion->fused_instructions_computation();
  const HloInstruction* tuple_root = body->root_instruction();
  const HloInstruction* gte0 = tuple_root->operand(0);
  const HloInstruction* ag = body->GetInstructionWithName("ag");
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  for (const HloInstruction* anchor : {gte0, tuple_root, ag}) {
    SCOPED_TRACE(anchor->name());
    EXPECT_THAT(
        TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_, anchor),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("independent outputs")));
  }
}

TEST_F(TilingSpaceTest, ExplicitAnchorRejectsInvalidAnchors) {
  HloInstruction* entry_root = ParseAndGetRoot(R"hlo(
    HloModule m
    f {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      add = f32[10,8] add(p0, p1)
      neg = f32[10,8] negate(add)
      sl = f32[10,4] slice(add), slice={[0:10], [0:4]}
      ROOT t = (f32[10,8], f32[10,4]) tuple(neg, sl)
    }
    ENTRY e {
      p0 = f32[10,8] parameter(0)
      p1 = f32[10,8] parameter(1)
      outside = f32[10,8] exponential(p0)
      fusion = (f32[10,8], f32[10,4]) fusion(p0, p1), kind=kLoop, calls=f
      ROOT out = ((f32[10,8], f32[10,4]), f32[10,8]) tuple(fusion, outside)
    }
  )hlo");
  HloInstruction* fusion = entry_root->mutable_operand(0);
  const HloInstruction* outside = entry_root->operand(1);
  HloComputation* body = fusion->fused_instructions_computation();
  const HloInstruction* tuple_root = body->root_instruction();
  const HloInstruction* internal_add = body->GetInstructionWithName("add");
  const HloInstruction* root0 = tuple_root->operand(0);

  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  EXPECT_THAT(
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_, tuple_root),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("cannot be a tuple instruction")));
  EXPECT_THAT(
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_,
                          internal_add),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("Non-root anchor")));
  EXPECT_THAT(
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_, outside),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("not in the fusion")));
  EXPECT_THAT(
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_, root0),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("multiple roots")));
}

TEST_F(TilingSpaceTest, ExplicitAnchorAcceptsSubgraphBoundaryRoot) {
  HloInstruction* fusion = ParseAndGetRoot(R"hlo(
    HloModule m
    f {
      p0 = f32[8,16] parameter(0)
      neg = f32[8,16] negate(p0)
      ROOT exp = f32[8,16] exponential(neg)
    }
    ENTRY e {
      p0 = f32[8,16] parameter(0)
      ROOT fusion = f32[8,16] fusion(p0), kind=kLoop, calls=f
    }
  )hlo");
  HloComputation* body = fusion->fused_instructions_computation();
  const HloInstruction* neg = body->GetInstructionWithName("neg");
  const HloInstruction* exp = body->GetInstructionWithName("exp");

  std::unique_ptr<HloFusionAdaptor> subgraph =
      HloFusionAdaptor::ForSubgraph(/*roots=*/{neg}, /*boundary=*/{neg});
  // Boundary roots are listed in GetRoots() but not in ContainsInstruction().
  ASSERT_FALSE(subgraph->ContainsInstruction(neg));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> default_space,
                       TilingSpace::Create(*subgraph, &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> anchored_space,
      TilingSpace::Create(*subgraph, &symbolic_expr_context_, neg));
  EXPECT_EQ(anchored_space->ToString(), default_space->ToString());

  EXPECT_THAT(TilingSpace::Create(*subgraph, &symbolic_expr_context_, exp),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("not in the fusion")));
}

TEST_F(TilingSpaceTest, ToStringFormatsSymbolicExprWithSpaceVarNames) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[16,8] parameter(0)
      i0 = s32[] parameter(1)
      ROOT ds = f32[4,8] dynamic-slice(p0, i0, i0), dynamic_slice_sizes={4,8}
    }
  )hlo"));
  ASSERT_EQ(space->num_dimensions(), 2);
  ASSERT_EQ(space->num_rt_vars(), 2);

  SymbolicExpr expr = ParseSymbolicExpr("d0 * s1 + s2", &symbolic_expr_context_,
                                        /*num_dims=*/2);
  EXPECT_EQ(space->ToString(expr), "tid_0 * ts_1 + rt_0");
  EXPECT_EQ(space->ToString(SymbolicExpr()), "null");
}

TEST_F(TilingSpaceTest, BuildIndexingMapUsesConcreteDimensionAndRtVarBounds) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       CreateTilingSpace(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[16] parameter(0)
      i0 = s32[] parameter(1)
      ROOT ds = f32[10] dynamic-slice(p0, i0), dynamic_slice_sizes={10}
    }
  )hlo"));
  ASSERT_OK(space->AssignTileSizes({4}));

  SymbolicExpr expr = ParseSymbolicExpr("d0 * s0 + s1", &symbolic_expr_context_,
                                        /*num_dims=*/1);
  EXPECT_THAT(space->BuildIndexingMap({expr}), MatchIndexingMap(R"(
    (d0)[s0]{rt0} -> (d0 * s0 + rt0),
    domain:
    d0 in [0, 2],
    s0 in [4, 4],
    rt0 in [0, 6]
  )"));

  SymbolicExpr d0 =
      ParseSymbolicExpr("d0", &symbolic_expr_context_, /*num_dims=*/1);
  SymbolicExpr d0_plus_rt0 =
      ParseSymbolicExpr("d0 + s1", &symbolic_expr_context_, /*num_dims=*/1);
  EXPECT_THAT(space->BuildIndexingMap({expr}, {{d0, Interval{1, 1}},
                                               {d0_plus_rt0, Interval{2, 5}}}),
              MatchIndexingMap(R"(
        (d0)[s0]{rt0} -> (d0 * s0 + rt0),
        domain:
        d0 in [1, 1],
        s0 in [4, 4],
        rt0 in [0, 6],
        d0 + rt0 in [2, 5]
      )"));
}

TEST_F(TilingSpaceSameShapeMultiOutputTest,
       UnreachableVariadicAllGatherIsIgnoredForPerOutputTiles) {
  HloInstruction* consumer = ParseAndGetRoot(R"hlo(
    HloModule m
    producer_fn {
      p0 = f32[2,16] parameter(0)
      p1 = s32[2,4] parameter(1)
      ag = (f32[8,16], s32[8,4]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[8,16] get-tuple-element(ag), index=0
      gte1 = s32[8,4] get-tuple-element(ag), index=1
      neg = f32[2,16] negate(p0)
      ROOT t = (f32[8,16], s32[8,4], f32[2,16]) tuple(gte0, gte1, neg)
    }
    consumer_fn {
      q = f32[2,16] parameter(0)
      add = f32[2,16] add(q, q)
      mul = f32[2,16] multiply(q, q)
      ROOT t = (f32[2,16], f32[2,16]) tuple(add, mul)
    }
    ENTRY e {
      p0 = f32[2,16] parameter(0)
      p1 = s32[2,4] parameter(1)
      producer = (f32[8,16], s32[8,4], f32[2,16]) fusion(p0, p1),
        kind=kCustom, calls=producer_fn
      g2 = f32[2,16] get-tuple-element(producer), index=2
      ROOT consumer = (f32[2,16], f32[2,16]) fusion(g2),
        kind=kLoop, calls=consumer_fn
    }
  )hlo");
  const HloInstruction* producer =
      module_->entry_computation()->GetInstructionWithName("producer");
  auto fusion_adaptor = HloFusionAdaptor::ForProducerConsumer(
      producer, consumer, /*with_extra_outputs=*/false);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  EXPECT_FALSE(tiling_space->HasPerOutputTiles());
  EXPECT_EQ(tiling_space->num_dimensions(), 2);
}

TEST_F(TilingSpaceTest, StandaloneSymbolicExprContextAndClone) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1000, 10] parameter(0)
      ROOT a0 = f32[1000, 10] exponential(p0)
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  SymbolicExprContext context;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       TilingSpace::Create(*fusion_adaptor, &context));
  EXPECT_EQ(space->mlir_context(), nullptr);
  EXPECT_EQ(space->symbolic_expr_context(), &context);

  std::unique_ptr<TilingSpace> same_ctx_clone = space->Clone();
  EXPECT_EQ(same_ctx_clone->symbolic_expr_context(), &context);
  EXPECT_EQ(same_ctx_clone->mlir_context(), nullptr);

  std::unique_ptr<TilingSpace> null_mlir_clone =
      space->Clone(static_cast<mlir::MLIRContext*>(nullptr));
  EXPECT_EQ(null_mlir_clone->symbolic_expr_context(), &context);
  EXPECT_EQ(null_mlir_clone->mlir_context(), nullptr);

  SymbolicExprContext other_context;
  std::unique_ptr<TilingSpace> rebound_clone = space->Clone(&other_context);
  EXPECT_EQ(rebound_clone->symbolic_expr_context(), &other_context);
  EXPECT_EQ(rebound_clone->mlir_context(), nullptr);
  for (const OpTile& root_tile : rebound_clone->tiled_roots()) {
    for (const DimTile& dim_tile : root_tile.dim_tiles()) {
      EXPECT_EQ(dim_tile.size.GetSymbolicExprContext(), &other_context);
      EXPECT_EQ(dim_tile.offset.GetSymbolicExprContext(), &other_context);
      EXPECT_EQ(dim_tile.stride.GetSymbolicExprContext(), &other_context);
      EXPECT_EQ(dim_tile.upper_bound.GetSymbolicExprContext(), &other_context);
    }
  }

  mlir::MLIRContext unregistered_mlir_context;
  std::unique_ptr<TilingSpace> mlir_clone =
      space->Clone(&unregistered_mlir_context);
  EXPECT_EQ(mlir_clone->mlir_context(), &unregistered_mlir_context);
  EXPECT_EQ(mlir_clone->symbolic_expr_context(),
            GetSymbolicExprContext(&unregistered_mlir_context));
}
}  // namespace
}  // namespace xla
