/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/hlo/analysis/tiling/tiled_hlo.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/test_utils.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tile_propagation.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::IsSupersetOf;
using ::testing::Not;
using ::testing::Pair;
using ::testing::Pointee;
using ::testing::Property;
using ::testing::StartsWith;
using ::testing::UnorderedElementsAre;

class TiledHloTest : public HloHardwareIndependentTestBase {
 public:
  HloInstruction* ParseAndGetRoot(absl::string_view hlo_string) {
    auto module_or = ParseAndReturnVerifiedModule(hlo_string);
    CHECK_OK(module_or);
    module_ = std::move(module_or.value());
    return module_->entry_computation()->root_instruction();
  }

  using TilingList = std::vector<llvm::SmallVector<int64_t, 4>>;

  struct ValidTilings {
    TilingList candidates;
    TilingList accepted;
  };

  // Runs symbolic tiling to populate TilingSpace constraints and returns both
  // the tilings allowed by the symbolic constraints (`candidates`) and the
  // tilings accepted by concrete `TiledHloComputation::Tile` (`accepted`).
  absl::StatusOr<ValidTilings> EvaluateTilings(absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    const HloInstruction* root =
        module->entry_computation()->root_instruction();
    std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
        HloFusionAdaptor::ForInstruction(root);
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<TilingSpace> unconstrained_space,
        TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
    ABSL_ASSIGN_OR_RETURN(TilingList all_tilings,
                     unconstrained_space->GetCandidateTilings());

    ABSL_ASSIGN_OR_RETURN(TiledHloComputation symbolic_tiled,
                     TiledHloComputation::Tile(*fusion_adaptor,
                                               unconstrained_space->Clone()));
    ABSL_ASSIGN_OR_RETURN(TilingList candidates,
                     symbolic_tiled.tiling_space().GetCandidateTilings());

    TilingList accepted;
    for (const llvm::SmallVector<int64_t, 4>& tile_sizes : all_tilings) {
      std::unique_ptr<TilingSpace> concrete_space =
          unconstrained_space->Clone();
      ABSL_RETURN_IF_ERROR(concrete_space->AssignTileSizes(tile_sizes));
      if (TiledHloComputation::Tile(*fusion_adaptor, std::move(concrete_space))
              .ok()) {
        accepted.push_back(tile_sizes);
      }
    }
    return ValidTilings{std::move(candidates), std::move(accepted)};
  }

  SymbolicExprContext symbolic_expr_context_;
  std::unique_ptr<VerifiedHloModule> module_;
};

TEST_F(TiledHloTest, TestPrinting) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,30] parameter(0)
      ROOT broadcast = f32[10,20,30] broadcast(p0), dimensions={0,2}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(
      Tiles tiled_operands,
      PropagateTileToInput(
          *tiling_space, *root,
          GetTestTile(*tiling_space, root->shape().dimensions()), 0));

  TiledHloInstruction tiled_hlo_instruction(root, tiled_operands[0]);
  EXPECT_THAT(tiled_hlo_instruction, MatchString(R"(
    hlo: %broadcast = f32[10,20,30]{2,1,0} broadcast(%p0), dimensions={0,2}
    tile: (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, tid_2 * ts_2]
         sizes [ts_0, ts_2]
         strides [1, 3]
         upper bounds [10, 30]
  )"));
}

TEST_F(TiledHloTest, MultiTileInstruction) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      p0 = f32[10,30] parameter(0)
      ROOT broadcast = f32[10,20,30] broadcast(p0), dimensions={0,2}
    }
  )");
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*HloFusionAdaptor::ForInstruction(root),
                          &symbolic_expr_context_));
  OpTile root_tile = GetTestTile(*tiling_space, root->shape().dimensions());
  ASSERT_OK_AND_ASSIGN(
      Tiles tiled_operands,
      PropagateTileToInput(*tiling_space, *root, root_tile, 0));

  TiledHloInstruction tiled_hlo_instruction(
      root, Tiles{root_tile, tiled_operands[0]});
  ASSERT_EQ(tiled_hlo_instruction.tiles().size(), 2);
  EXPECT_EQ(tiled_hlo_instruction.tile(0), root_tile);
  EXPECT_EQ(tiled_hlo_instruction.tile(1), tiled_operands[0]);
  EXPECT_THAT(tiled_hlo_instruction, MatchString(R"(
    hlo: %broadcast = f32[10,20,30]{2,1,0} broadcast(%p0), dimensions={0,2}
    tile #0: (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, tid_1 * ts_1, tid_2 * ts_2]
         sizes [ts_0, ts_1, ts_2]
         strides [1, 2, 3]
         upper bounds [10, 20, 30]
    tile #1: (tid_0, tid_1, tid_2)
      -> offsets [tid_0 * ts_0, tid_2 * ts_2]
         sizes [ts_0, ts_2]
         strides [1, 3]
         upper bounds [10, 30]
  )"));
}

TEST_F(TiledHloTest, TiledHloRegionDefaultConstruction) {
  TiledHloRegion region;
  EXPECT_TRUE(region.instructions().empty());
  EXPECT_TRUE(region.roots().empty());
}

TEST_F(TiledHloTest, TiledHloRegionMoveConstruction) {
  TiledHloRegion region;
  TiledHloRegion moved_region(std::move(region));
  EXPECT_TRUE(moved_region.instructions().empty());
  EXPECT_TRUE(moved_region.roots().empty());
}

TEST_F(TiledHloTest, TiledHloRegionInvalidRootFailsCheck) {
  HloInstruction* root = ParseAndGetRoot(R"(
    HloModule m
    ENTRY e {
      ROOT p0 = f32[10] parameter(0)
    }
  )");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  TiledHloInstruction member_instr(root, OpTile(*tiling_space, {}));
  TiledHloInstruction outside_instr(root, OpTile(*tiling_space, {}));

  EXPECT_DEATH(TiledHloRegion({&member_instr}, {&member_instr, &outside_instr}),
               "must be present in the region");
}

MATCHER_P2(IsHloWithOperands, opcode, operand_opcodes,
           "Check if HLO has given opcode and operands with given opcodes") {
  const TiledHloInstruction& hlo = *arg;
  if (hlo.hlo()->opcode() != opcode) {
    return false;
  }
  return absl::c_all_of(llvm::zip(hlo.operands(), operand_opcodes),
                        [](const auto& pair) {
                          const auto& [operand, operand_opcode] = pair;
                          return operand->hlo()->opcode() == operand_opcode;
                        });
}

// Returns the names of the HLO instructions in `region`.
std::vector<std::string> InstructionNames(const TiledHloRegion& region) {
  std::vector<std::string> names;
  names.reserve(region.instructions().size());
  for (const TiledHloInstruction* instruction : region.instructions()) {
    names.push_back(std::string(instruction->hlo()->name()));
  }
  return names;
}

// Returns the unique instruction in `region` whose HLO is named `name`.
const TiledHloInstruction* FindByName(const TiledHloRegion& region,
                                      absl::string_view name) {
  const TiledHloInstruction* result = nullptr;
  for (const TiledHloInstruction* instruction : region.instructions()) {
    if (instruction->hlo()->name() == name) {
      CHECK(result == nullptr) << "Multiple instructions named " << name;
      result = instruction;
    }
  }
  CHECK(result != nullptr) << "No instruction named " << name;
  return result;
}

class TileAnalysisTestBase : public HloHardwareIndependentTestBase {
 public:
  HloInstruction* ParseAndGetRoot(absl::string_view hlo_string) {
    auto module_or = ParseAndReturnVerifiedModule(hlo_string);
    CHECK_OK(module_or);
    module_ = std::move(module_or.value());
    return module_->entry_computation()->root_instruction();
  }

  absl::StatusOr<TiledHloComputation> ParseAndTile(
      absl::string_view hlo_string, absl::Span<const int64_t> tile_sizes) {
    HloInstruction* root = ParseAndGetRoot(hlo_string);
    auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
    ABSL_ASSIGN_OR_RETURN(
        auto tiling_space,
        TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
    ABSL_RETURN_IF_ERROR(tiling_space->AssignTileSizes(tile_sizes));
    ABSL_ASSIGN_OR_RETURN(
        TiledHloComputation tiled_computation,
        TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
    tiled_computation.Simplify();
    tiled_computation.SortInstructionsPostOrder();
    return tiled_computation;
  }

  SymbolicExprContext symbolic_expr_context_;
  std::unique_ptr<VerifiedHloModule> module_;
};

// For tests that don't depend on the flags in TileAnalysisTestParams.
class TileAnalysisTest : public TileAnalysisTestBase,
                         public ::testing::WithParamInterface<bool> {
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = TileAnalysisTestBase::GetDebugOptionsForTest();
    debug_options
        .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(
            EnableSameShapeMultiOutputFusion());
    return debug_options;
  }

  bool EnableSameShapeMultiOutputFusion() const { return GetParam(); }
};

INSTANTIATE_TEST_SUITE_P(TileAnalysisTestInstantiation, TileAnalysisTest,
                         testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           if (info.param) {
                             return std::string("WithSameShapeMOF");
                           }
                           return std::string("Default");
                         });

// For tests that assume no multi-output fusion support.
class SingleOutputFusionTileAnalysisTest : public TileAnalysisTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = TileAnalysisTestBase::GetDebugOptionsForTest();
    debug_options
        .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(false);
    return debug_options;
  }
};

// For tests that require enable_triton_multi_output_fusion=true.
class TritonMultiOutputFusionTileAnalysisTest : public TileAnalysisTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = TileAnalysisTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_unsupported_enable_triton_multi_output_fusion(
        true);
    return debug_options;
  }
};

// For tests that require enable_same_shape_multi_output_fusion=true.
class SameShapeMultiOutputFusionTileAnalysisTest : public TileAnalysisTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = TileAnalysisTestBase::GetDebugOptionsForTest();
    debug_options
        .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
    return debug_options;
  }
};

TEST_P(TileAnalysisTest, SingleTileReduce) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    max {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT maximum = f32[] maximum(x, y)
    }

    ENTRY e {
      p0 = f32[2,97]{1,0} parameter(0)
      constant = f32[] constant(-inf)
      ROOT reduce = f32[2]{0} reduce(p0, constant), dimensions={1}, to_apply=max
    })hlo",
                                    {4, 100}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
Dimensions:
0 type: parallel size: 2 tile size: 4 dim ID:0 hlo: %reduce = f32[2]{0} reduce(%p0, %constant), dimensions={1}, to_apply=%max
1 type: sequential size: 97 tile size: 100 dim ID:1 hlo: %reduce = f32[2]{0} reduce(%p0, %constant), dimensions={1}, to_apply=%max
Root tiles:
0 root tile:  offsets [0] sizes [4] strides [1] upper bounds [2]

Tiled HLO:
  p0.tile_0 = parameter(0)  offsets [0, 0] sizes [4, 100] strides [1, 1] upper bounds [2, 97]
  constant.tile_0 = constant()  offsets [] sizes [] strides [] upper bounds []
  reduce.tile_0 = reduce(p0.tile_0, constant.tile_0)  offsets [0] sizes [4] strides [1] upper bounds [2]
  )"));

  EXPECT_THAT(
      tiled_computation.tiled_root_region().instructions(),
      Contains(IsHloWithOperands(
          HloOpcode::kReduce, std::vector<HloOpcode>{HloOpcode::kParameter,
                                                     HloOpcode::kConstant})));
}

TEST_P(TileAnalysisTest, TiledReduceWithLoops) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    max {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT maximum = f32[] maximum(x, y)
    }
    ENTRY e {
      p0 = f32[16,97]{1,0} parameter(0)
      constant = f32[] constant(-inf)
      ROOT reduce = f32[16]{0} reduce(p0, constant),
        dimensions={1}, to_apply=max
    })hlo",
                                    {8, 32}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
    Dimensions:
    0 type: parallel size: 16 tile size: 8 dim ID:0
      hlo: %reduce = f32[16]{0} reduce(%p0, %constant),
            dimensions={1}, to_apply=%max
    1 type: sequential size: 97 tile size: 32 dim ID:1
      hlo: %reduce = f32[16]{0} reduce(%p0, %constant),
      dimensions={1}, to_apply=%max
    Root tiles:
    0 root tile:  offsets [tid_0 * 8] sizes [8] strides [1] upper bounds [16]

    Tiled HLO:
    constant.tile_0 = constant()  offsets [] sizes [] strides [] upper bounds []
    reduce.tile_0 = reduce(p0.tile_0, constant.tile_0) offsets [tid_0 * 8]
      sizes [8] strides [1] upper bounds [16]
    region #0 {
      p0.tile_0 = parameter(0) offsets [tid_0 * 8, tid_1 * 32]
        sizes [8, 32] strides [1, 1] upper bounds [16, 97]
    }
  )"));
}

TEST_P(TileAnalysisTest, SimpleNormalizationDiamond) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    max {
      p1 = f32[] parameter(1)
      p0 = f32[] parameter(0)
      ROOT m = f32[] maximum(p0, p1)
    }

    fusion {
      p0 = f32[16,97]{1,0} parameter(0)
      constant = f32[] constant(-inf)
      reduce = f32[16] reduce(p0, constant), dimensions={1}, to_apply=max
      broadcast = f32[16,97]{1,0} broadcast(reduce), dimensions={0}
      ROOT subtract = f32[16,97]{1,0} subtract(p0, broadcast)
    }

    ENTRY main {
      p0 = f32[16,97]{1,0} parameter(0)
      ROOT fusion = f32[16,97]{1,0} fusion(p0), kind=kLoop, calls=fusion
    })hlo",
                                    {8, 128, 128}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
Dimensions:
0 type: parallel size: 16 tile size: 8 dim ID:0 hlo: %subtract = f32[16,97]{1,0} subtract(%p0.1, %broadcast)
1 type: parallel size: 97 tile size: 128 dim ID:1 hlo: %subtract = f32[16,97]{1,0} subtract(%p0.1, %broadcast)
2 type: sequential size: 97 tile size: 128 dim ID:1 hlo: %reduce = f32[16]{0} reduce(%p0.1, %constant), dimensions={1}, to_apply=%max
Root tiles:
0 root tile:  offsets [tid_0 * 8, 0] sizes [8, 128] strides [1, 1] upper bounds [16, 97]

Tiled HLO:
  p0.2.tile_0 = parameter(0)  offsets [tid_0 * 8, 0] sizes [8, 128] strides [1, 1] upper bounds [16, 97]
  constant.tile_0 = constant()  offsets [] sizes [] strides [] upper bounds []
  reduce.tile_0 = reduce(p0.2.tile_0, constant.tile_0)  offsets [tid_0 * 8] sizes [8] strides [1] upper bounds [16]
  broadcast.tile_0 = broadcast(reduce.tile_0)  offsets [tid_0 * 8, 0] sizes [8, 128] strides [1, 1] upper bounds [16, 97]
  subtract.tile_0 = subtract(p0.2.tile_0, broadcast.tile_0)  offsets [tid_0 * 8, 0] sizes [8, 128] strides [1, 1] upper bounds [16, 97]
  )"));

  EXPECT_THAT(tiled_computation.tiled_root_region().instructions(),
              Contains(IsHloWithOperands(
                  HloOpcode::kSubtract,
                  std::vector<HloOpcode>{HloOpcode::kParameter,
                                         HloOpcode::kBroadcast})));
  EXPECT_THAT(
      tiled_computation.tiled_root_region().instructions(),
      Contains(IsHloWithOperands(HloOpcode::kBroadcast,
                                 std::vector<HloOpcode>{HloOpcode::kReduce})));
}

TEST_P(TileAnalysisTest, TiledSoftmaxDiamondHoistsLoopInvariantReduction) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    max_fn {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT m = f32[] maximum(a, b)
    }

    add_fn {
      c = f32[] parameter(0)
      d = f32[] parameter(1)
      ROOT s = f32[] add(c, d)
    }

    fusion {
      p0 = f32[16,32]{1,0} parameter(0)
      c_neg_inf = f32[] constant(-inf)
      c_zero = f32[] constant(0)
      max = f32[16]{0} reduce(p0, c_neg_inf), dimensions={1}, to_apply=max_fn
      bcast_max = f32[16,32]{1,0} broadcast(max), dimensions={0}
      sub = f32[16,32]{1,0} subtract(p0, bcast_max)
      exp = f32[16,32]{1,0} exponential(sub)
      sum = f32[16]{0} reduce(exp, c_zero), dimensions={1}, to_apply=add_fn
      bcast_sum = f32[16,32]{1,0} broadcast(sum), dimensions={0}
      ROOT div = f32[16,32]{1,0} divide(exp, bcast_sum)
    }

    ENTRY main {
      x = f32[16,32]{1,0} parameter(0)
      ROOT fusion = f32[16,32]{1,0} fusion(x), kind=kLoop, calls=fusion
    })hlo",
                                    {4, 8, 8, 8}));

  const TiledHloRegion& top = tiled_computation.tiled_root_region();
  const TiledHloRegion& sum_loop = FindByName(top, "sum")->hlo_regions()[0];

  // `max` does not depend on the `sum` loop: it is computed once at the top
  // level and not inside the loop.
  EXPECT_THAT(InstructionNames(top), Contains("max").Times(1));
  EXPECT_THAT(InstructionNames(sum_loop),
              UnorderedElementsAre("x", "bcast_max", "sub", "exp"));
  // The `bcast_max` inside the loop uses the hoisted `max`.
  EXPECT_EQ(FindByName(sum_loop, "bcast_max")->operand(0),
            FindByName(top, "max"));
}

TEST_P(TileAnalysisTest, DotHoistsContractingLoopInvariantOperands) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    fusion {
      p0 = f32[16,64]{1,0} parameter(0)
      p1 = f32[64,32]{1,0} parameter(1)
      p2 = f32[16]{0} parameter(2)
      bcast = f32[16,64]{1,0} broadcast(p2), dimensions={0}
      scaled_lhs = f32[16,64]{1,0} multiply(p0, bcast)
      ROOT dot = f32[16,32]{1,0} dot(scaled_lhs, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY main {
      lhs = f32[16,64]{1,0} parameter(0)
      rhs = f32[64,32]{1,0} parameter(1)
      scale = f32[16]{0} parameter(2)
      ROOT fusion = f32[16,32]{1,0} fusion(lhs, rhs, scale), kind=kLoop, calls=fusion
    })hlo",
                                    {8, 16, 16}));

  const TiledHloRegion& top = tiled_computation.tiled_root_region();
  const TiledHloRegion& dot_loop = FindByName(top, "dot")->hlo_regions()[0];

  // Only `scale` is invariant w.r.t. the contracting dimension.
  EXPECT_THAT(InstructionNames(top), UnorderedElementsAre("scale", "dot"));
  EXPECT_THAT(InstructionNames(dot_loop),
              UnorderedElementsAre("lhs", "bcast", "scaled_lhs", "rhs"));
  EXPECT_EQ(FindByName(dot_loop, "bcast")->operand(0),
            FindByName(top, "scale"));
}

TEST_P(TileAnalysisTest, ConcatenateRegionsAreHoistingBarriers) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add_fn {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT s = f32[] add(a, b)
    }

    fusion {
      p0 = f32[16,32]{1,0} parameter(0)
      p1 = f32[16]{0} parameter(1)
      c0 = f32[] constant(0)
      red = f32[16]{0} reduce(p0, c0), dimensions={1}, to_apply=add_fn
      ROOT concat = f32[32]{0} concatenate(red, p1), dimensions={0}
    }

    ENTRY main {
      x = f32[16,32]{1,0} parameter(0)
      y = f32[16]{0} parameter(1)
      ROOT fusion = f32[32]{0} fusion(x, y), kind=kLoop, calls=fusion
    })hlo",
                                    {8, 8}));

  const TiledHloRegion& top = tiled_computation.tiled_root_region();
  const TiledHloRegion& branch = FindByName(top, "concat")->hlo_regions()[0];

  // `c0` depends on nothing, but it must stay in the concatenate branch.
  EXPECT_THAT(InstructionNames(top), ElementsAre("concat"));
  EXPECT_THAT(InstructionNames(branch), UnorderedElementsAre("c0", "red"));
}

TEST_P(TileAnalysisTest, DynamicSliceOffsetsAreHoistedOutOfConcatenateRegions) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    fusion {
      p0 = f32[64]{0} parameter(0)
      p1 = s32[] parameter(1)
      ds = f32[16]{0} dynamic-slice(p0, p1), dynamic_slice_sizes={16}
      ROOT concat = f32[32]{0} concatenate(ds, ds), dimensions={0}
    }

    ENTRY main {
      x = f32[64]{0} parameter(0)
      offset = s32[] parameter(1)
      ROOT fusion = f32[32]{0} fusion(x, offset), kind=kLoop, calls=fusion
    })hlo",
                                    {16}));

  // Unlike other instructions, the runtime variable is hoisted out of the
  // concatenate branches.
  const TiledHloRegion& top = tiled_computation.tiled_root_region();
  EXPECT_THAT(InstructionNames(top), UnorderedElementsAre("offset", "concat"));
  const TiledHloInstruction* offset = FindByName(top, "offset");
  const auto& branches = FindByName(top, "concat")->hlo_regions();
  ASSERT_EQ(branches.size(), 2);
  EXPECT_EQ(FindByName(branches[0], "ds")->operand(1), offset);
  EXPECT_EQ(FindByName(branches[1], "ds")->operand(1), offset);
}

TEST_P(TileAnalysisTest, DynamicUpdateSliceIsSupported) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    fusion {
      p0 = s32[64] parameter(0)
      p1 = s32[10] parameter(1)
      c13 = s32[] constant(13)
      c7 = s32[] constant(7)
      add = s32[] add(c7, c13)
      ROOT r = s32[64] dynamic-update-slice(p0, p1, add)
    }

    ENTRY main {
      p0 = s32[64] parameter(0)
      p1 = s32[10] parameter(1)
      ROOT fusion = s32[64] fusion(p0, p1), kind=kCustom, calls=fusion
    })hlo",
                                    {16}));

  // Runtime variable `add` must be sorted before `p0`, whose tile offset
  // depends on `rt_0`.
  EXPECT_THAT(tiled_computation, MatchString(R"(
Dimensions:
0 type: parallel size: 10 tile size: 16 dim ID:0 hlo: %r = s32[64]{0} dynamic-update-slice(%p0, %p1, %add)
Runtime variables:
0 bounds: [0, 54] hlo: %add = s32[] add(%c7, %c13)
Root tiles:
0 root tile:  offsets [0] sizes [16] strides [1] upper bounds [10]

Tiled HLO:
  c7.tile_0 = constant()  offsets [] sizes [] strides [] upper bounds []
  c13.tile_0 = constant()  offsets [] sizes [] strides [] upper bounds []
  add.tile_0 = add(c7.tile_0, c13.tile_0)  offsets [] sizes [] strides [] upper bounds []
  p0.1.tile_0 = parameter(0)  offsets [rt_0] sizes [16] strides [1] upper bounds [64]
  p1.1.tile_0 = parameter(1)  offsets [0] sizes [16] strides [1] upper bounds [10]
  r.tile_0 = dynamic-update-slice(p0.1.tile_0, p1.1.tile_0, add.tile_0)  offsets [0] sizes [16] strides [1] upper bounds [10]
  )"));
  EXPECT_THAT(
      tiled_computation.rt_symbol_to_tiled_hlo(),
      UnorderedElementsAre(
          Pair(testing::_,
               Pair(Pointee(Property(&TiledHloInstruction::hlo,
                                     Pointee(Property(&HloInstruction::opcode,
                                                      Eq(HloOpcode::kAdd))))),
                    testing::_))));
}

TEST_P(TileAnalysisTest, ConcatenateIsSupported) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(
                           R"hlo(
    concatenate {
      p0 = bf16[6] parameter(0)
      p1 = bf16[6] parameter(1)
      p2 = bf16[6] parameter(2)
      ROOT concatenate = bf16[18] concatenate(p0, p1, p2), dimensions={0}
    }

    ENTRY main {
      p0 = bf16[6] parameter(0)
      p1 = bf16[6] parameter(1)
      p2 = bf16[6] parameter(2)
      ROOT fusion = bf16[18] fusion(p0, p1, p2),
        kind=kCustom, calls=concatenate
    })hlo",
                           {3}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
Dimensions:
0 type: parallel size: 18 tile size: 3 dim ID:0 hlo: %concatenate = bf16[18]{0} concatenate(%p0, %p1, %p2), dimensions={0}
Root tiles:
0 root tile:  offsets [tid_0 * 3] sizes [3] strides [1] upper bounds [18]

Tiled HLO:
  concatenate.tile_0 = concatenate(p0.1.tile_0, p1.1.tile_0, p2.1.tile_0)  offsets [tid_0 * 3] sizes [3] strides [1] upper bounds [18]
  region #0 {
    p0.1.tile_0 = parameter(0)  offsets [tid_0 * 3] sizes [3] strides [1] upper bounds [6] constraints {tid_0 * 3 in [0, 5]}
  }
  region #1 {
    p1.1.tile_0 = parameter(1)  offsets [tid_0 * 3 - 6] sizes [3] strides [1] upper bounds [6] constraints {tid_0 * 3 - 6 in [0, 5]}
  }
  region #2 {
    p2.1.tile_0 = parameter(2)  offsets [tid_0 * 3 - 12] sizes [3] strides [1] upper bounds [6] constraints {tid_0 * 3 - 12 in [0, 5]}
  }
  )"));

  EXPECT_THAT(tiled_computation.tiled_root_region().instructions(),
              Contains(IsHloWithOperands(
                  HloOpcode::kConcatenate,
                  std::vector<HloOpcode>(3, HloOpcode::kParameter))));
}

TEST_P(TileAnalysisTest, ConcatenateWithIdenticalOperandsNotDeduplicated) {
  ASSERT_OK_AND_ASSIGN(TiledHloComputation tiled_computation, ParseAndTile(
                                                                  R"hlo(
    concatenate {
      p0 = bf16[6] parameter(0)
      ROOT concatenate = bf16[12] concatenate(p0, p0), dimensions={0}
    }

    ENTRY main {
      p0 = bf16[6] parameter(0)
      ROOT fusion = bf16[12] fusion(p0),
        kind=kCustom, calls=concatenate
    })hlo",
                                                                  {6}));
  tiled_computation.Simplify();

  const TiledHloInstruction* concat_root = tiled_computation.roots()[0];
  ASSERT_EQ(concat_root->operands().size(), 2);
  const TiledHloInstruction* op0 = concat_root->operand(0);
  const TiledHloInstruction* op1 = concat_root->operand(1);

  // Both operands simplify to the same dim tiles (offset 0, size 6).
  EXPECT_EQ(op0->tile().dim_tiles(), op1->tile().dim_tiles());
  // But they have different constraints, so their tiles are not equal and they
  // must not be deduplicated into the same instruction.
  EXPECT_NE(op0->tile().constraints(), op1->tile().constraints());
  EXPECT_NE(op0->tile(), op1->tile());
  EXPECT_NE(op0, op1);
}

TEST_P(TileAnalysisTest, DuplicateRegionRoots) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    ENTRY e {
      p0 = f32[128,128] parameter(0)
      ROOT dot = f32[128,128] dot(p0, p0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })hlo",
                                    {16, 16, 16}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
     Dimensions:
       0 type: parallel size: 128 tile size: 16 dim ID:0 hlo: %dot = f32[128,128]{1,0} dot(%p0, %p0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
       1 type: parallel size: 128 tile size: 16 dim ID:1 hlo: %dot = f32[128,128]{1,0} dot(%p0, %p0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
       2 type: sequential size: 128 tile size: 16 dim ID:2 hlo: %dot = f32[128,128]{1,0} dot(%p0, %p0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
       Root tiles:
       0 root tile:  offsets [tid_0 * 16, tid_1 * 16] sizes [16, 16] strides [1, 1] upper bounds [128, 128]

     Tiled HLO:
       dot.tile_0 = dot(p0.tile_0, p0.tile_1)  offsets [tid_0 * 16, tid_1 * 16] sizes [16, 16] strides [1, 1] upper bounds [128, 128]
       region #0 {
         p0.tile_0 = parameter(0)  offsets [tid_0 * 16, tid_2 * 16] sizes [16, 16] strides [1, 1] upper bounds [128, 128]
         p0.tile_1 = parameter(0)  offsets [tid_2 * 16, tid_1 * 16] sizes [16, 16] strides [1, 1] upper bounds [128, 128]
       }
  )"));
}

TEST_P(TileAnalysisTest, Dot) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(
                           R"hlo(
    fusion {
      p0 = f32[4,8] parameter(0)
      p1 = f32[8,16] parameter(1)
      ROOT dot = f32[4,16] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY main {
      p0 = f32[4,8] parameter(0)
      p1 = f32[8,16] parameter(1)
      ROOT fusion = f32[4,16] fusion(p0, p1), kind=kLoop, calls=fusion
    })hlo",
                           {1, 2, 4}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
     Dimensions:
       0 type: parallel size: 4 tile size: 1 dim ID:0 hlo: %dot = f32[4,16]{1,0} dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
       1 type: parallel size: 16 tile size: 2 dim ID:1 hlo: %dot = f32[4,16]{1,0} dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
       2 type: sequential size: 8 tile size: 4 dim ID:2 hlo: %dot = f32[4,16]{1,0} dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
       Root tiles:
       0 root tile:  offsets [tid_0, tid_1 * 2] sizes [1, 2] strides [1, 1] upper bounds [4, 16]

     Tiled HLO:
       dot.tile_0 = dot(p0.1.tile_0, p1.1.tile_0)  offsets [tid_0, tid_1 * 2] sizes [1, 2] strides [1, 1] upper bounds [4, 16]
       region #0 {
         p0.1.tile_0 = parameter(0)  offsets [tid_0, tid_2 * 4] sizes [1, 4] strides [1, 1] upper bounds [4, 8]
         p1.1.tile_0 = parameter(1)  offsets [tid_2 * 4, tid_1 * 2] sizes [4, 2] strides [1, 1] upper bounds [8, 16]
       }
  )"));

  EXPECT_THAT(
      tiled_computation.tiled_root_region().instructions(),
      Contains(IsHloWithOperands(
          HloOpcode::kDot, std::vector<HloOpcode>(2, HloOpcode::kParameter))));
}

TEST_P(TileAnalysisTest, DotWithFullContractionDimTile) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(
                           R"hlo(
    fusion {
      p0 = f32[4,8] parameter(0)
      p1 = f32[8,16] parameter(1)
      ROOT dot = f32[4,16] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY main {
      p0 = f32[4,8] parameter(0)
      p1 = f32[8,16] parameter(1)
      ROOT fusion = f32[4,16] fusion(p0, p1), kind=kLoop, calls=fusion
    })hlo",
                           {32, 32, 32}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
Dimensions:
0 type: parallel size: 4 tile size: 32 dim ID:0 hlo: %dot = f32[4,16]{1,0} dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
1 type: parallel size: 16 tile size: 32 dim ID:1 hlo: %dot = f32[4,16]{1,0} dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
2 type: sequential size: 8 tile size: 32 dim ID:2 hlo: %dot = f32[4,16]{1,0} dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
Root tiles:
0 root tile:  offsets [0, 0] sizes [32, 32] strides [1, 1] upper bounds [4, 16]

Tiled HLO:
  dot.tile_0 = dot(p0.1.tile_0, p1.1.tile_0)  offsets [0, 0] sizes [32, 32] strides [1, 1] upper bounds [4, 16]
  region #0 {
    p0.1.tile_0 = parameter(0)  offsets [0, 0] sizes [32, 32] strides [1, 1] upper bounds [4, 8]
    p1.1.tile_0 = parameter(1)  offsets [0, 0] sizes [32, 32] strides [1, 1] upper bounds [8, 16]
  }
  )"));

  EXPECT_THAT(
      tiled_computation.tiled_root_region().instructions(),
      Contains(IsHloWithOperands(
          HloOpcode::kDot, std::vector<HloOpcode>(2, HloOpcode::kParameter))));
}

TEST_P(TileAnalysisTest, ScaledDot) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    fusion {
      lhs = f8e4m3fn[128,64] parameter(0)
      rhs = f8e4m3fn[64,128] parameter(1)
      lhs_scale = f8e8m0fnu[128,2] parameter(2)
      rhs_scale = f8e8m0fnu[2,128] parameter(3)
      ROOT dot = f32[128,128] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY main {
      lhs = f8e4m3fn[128,64] parameter(0)
      rhs = f8e4m3fn[64,128] parameter(1)
      lhs_scale = f8e8m0fnu[128,2] parameter(2)
      rhs_scale = f8e8m0fnu[2,128] parameter(3)
      ROOT fusion = f32[128,128] fusion(lhs, rhs, lhs_scale, rhs_scale),
        kind=kLoop, calls=fusion
    })hlo",
                                    {2, 4, 8}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
Dimensions:
0 type: parallel size: 128 tile size: 2 dim ID:0 hlo: %dot = f32[128,128]{1,0} scaled-dot(%lhs, %rhs, %lhs_scale, %rhs_scale), lhs_contracting_dims={1}, rhs_contracting_dims={0}
1 type: parallel size: 128 tile size: 4 dim ID:1 hlo: %dot = f32[128,128]{1,0} scaled-dot(%lhs, %rhs, %lhs_scale, %rhs_scale), lhs_contracting_dims={1}, rhs_contracting_dims={0}
2 type: sequential size: 64 tile size: 8 dim ID:2 hlo: %dot = f32[128,128]{1,0} scaled-dot(%lhs, %rhs, %lhs_scale, %rhs_scale), lhs_contracting_dims={1}, rhs_contracting_dims={0}
Root tiles:
0 root tile:  offsets [tid_0 * 2, tid_1 * 4] sizes [2, 4] strides [1, 1] upper bounds [128, 128]

Tiled HLO:
  dot.tile_0 = scaled-dot(lhs.1.tile_0, rhs.1.tile_0, lhs_scale.1.tile_0, rhs_scale.1.tile_0)  offsets [tid_0 * 2, tid_1 * 4] sizes [2, 4] strides [1, 1] upper bounds [128, 128]
  region #0 {
    lhs.1.tile_0 = parameter(0)  offsets [tid_0 * 2, tid_2 * 8] sizes [2, 8] strides [1, 1] upper bounds [128, 64]
    rhs.1.tile_0 = parameter(1)  offsets [tid_2 * 8, tid_1 * 4] sizes [8, 4] strides [1, 1] upper bounds [64, 128]
    lhs_scale.1.tile_0 = parameter(2)  offsets [tid_0 * 2, tid_2 / 4] sizes [2, 1] strides [1, 1] upper bounds [128, 2]
    rhs_scale.1.tile_0 = parameter(3)  offsets [tid_2 / 4, tid_1 * 4] sizes [1, 4] strides [1, 1] upper bounds [2, 128]
  }
  )"));

  EXPECT_THAT(tiled_computation.tiled_root_region().instructions(),
              Contains(IsHloWithOperands(
                  HloOpcode::kScaledDot,
                  std::vector<HloOpcode>(4, HloOpcode::kParameter))));
}

TEST_P(TileAnalysisTest, RuntimeVariablesAreEmittedFirst) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    fusion {
      p0 = s32[64] parameter(0)
      c13 = s32[] constant(13)
      c7 = s32[] constant(7)
      add = s32[] add(c7, c13)
      ROOT r = s32[10] dynamic-slice(p0, add), dynamic_slice_sizes={10}
    }

    ENTRY main {
      p0 = s32[64] parameter(0)
      ROOT fusion = s32[10] fusion(p0), kind=kCustom, calls=fusion
    })hlo",
                                    {10}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
Dimensions:
0 type: parallel size: 10 tile size: 10 dim ID:0 hlo: %r = s32[10]{0} dynamic-slice(%p0, %add), dynamic_slice_sizes={10}
Runtime variables:
0 bounds: [0, 54] hlo: %add = s32[] add(%c7, %c13)
Root tiles:
0 root tile:  offsets [0] sizes [10] strides [1] upper bounds [10]

Tiled HLO:
  c7.tile_0 = constant()  offsets [] sizes [] strides [] upper bounds []
  c13.tile_0 = constant()  offsets [] sizes [] strides [] upper bounds []
  add.tile_0 = add(c7.tile_0, c13.tile_0)  offsets [] sizes [] strides [] upper bounds []
  p0.1.tile_0 = parameter(0)  offsets [rt_0] sizes [10] strides [1] upper bounds [rt_0 + 10]
  r.tile_0 = dynamic-slice(p0.1.tile_0, add.tile_0)  offsets [0] sizes [10] strides [1] upper bounds [10]
  )"));
  EXPECT_THAT(
      tiled_computation.rt_symbol_to_tiled_hlo(),
      UnorderedElementsAre(
          Pair(::testing::_,
               Pair(Pointee(Property(&TiledHloInstruction::hlo,
                                     Pointee(Property(&HloInstruction::opcode,
                                                      Eq(HloOpcode::kAdd))))),
                    ::testing::_))));
}

TEST_P(TileAnalysisTest, CSEWorksCorrectly) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    fusion {
      p0 = f32[64] parameter(0)
      c0 = s32[64] convert(p0)
      slice1 = s32[1] slice(c0), slice={[0:1]}
      off = s32[] reshape(slice1)
      d1 = s32[20] dynamic-slice(c0, off), dynamic_slice_sizes={20}
      slice2 = s32[1] slice(d1), slice={[1:2]}
      off2 = s32[] reshape(slice2)
      ROOT d2 = s32[10] dynamic-slice(d1, off2), dynamic_slice_sizes={10}
    }

    ENTRY main {
      p0 = f32[64] parameter(0)
      ROOT fusion = s32[10] fusion(p0), kind=kCustom, calls=fusion
    })hlo",
                                    {16}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
Dimensions:
0 type: parallel size: 10 tile size: 16 dim ID:0 hlo: %d2 = s32[10]{0} dynamic-slice(%d1, %off2), dynamic_slice_sizes={10}
Runtime variables:
0 bounds: [0, 10] hlo: %off2 = s32[] reshape(%slice2)
1 bounds: [0, 44] hlo: %off = s32[] reshape(%slice1)
Root tiles:
0 root tile:  offsets [0] sizes [16] strides [1] upper bounds [10]

Tiled HLO:
  p0.1.tile_0 = parameter(0)  offsets [0] sizes [1] strides [1] upper bounds [1]
  c0.tile_0 = convert(p0.1.tile_0)  offsets [0] sizes [1] strides [1] upper bounds [1]
  slice1.tile_0 = slice(c0.tile_0)  offsets [0] sizes [1] strides [1] upper bounds [1]
  off.tile_0 = reshape(slice1.tile_0)  offsets [] sizes [] strides [] upper bounds []
  p0.1.tile_1 = parameter(0)  offsets [rt_1 + 1] sizes [1] strides [1] upper bounds [rt_1 + 2]
  c0.tile_1 = convert(p0.1.tile_1)  offsets [rt_1 + 1] sizes [1] strides [1] upper bounds [rt_1 + 2]
  d1.tile_0 = dynamic-slice(c0.tile_1, off.tile_0)  offsets [1] sizes [1] strides [1] upper bounds [2]
  slice2.tile_0 = slice(d1.tile_0)  offsets [0] sizes [1] strides [1] upper bounds [1]
  off2.tile_0 = reshape(slice2.tile_0)  offsets [] sizes [] strides [] upper bounds []
  p0.1.tile_2 = parameter(0)  offsets [rt_0 + rt_1] sizes [16] strides [1] upper bounds [rt_0 + rt_1 + 10]
  c0.tile_2 = convert(p0.1.tile_2)  offsets [rt_0 + rt_1] sizes [16] strides [1] upper bounds [rt_0 + rt_1 + 10]
  d1.tile_1 = dynamic-slice(c0.tile_2, off.tile_0)  offsets [rt_0] sizes [16] strides [1] upper bounds [rt_0 + 10]
  d2.tile_0 = dynamic-slice(d1.tile_1, off2.tile_0)  offsets [0] sizes [16] strides [1] upper bounds [10]
  )"));
}

TEST_P(TileAnalysisTest, CollectiveDotBasic) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    fusion {
      p0 = f32[64,256] parameter(0)
      p1 = f32[256,512] parameter(1)
      ag = f32[128,256] all-gather(p0), replica_groups={{0,1}}, dimensions={0}
      ROOT dot = f32[128,512] dot(ag, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY main {
      p0 = f32[64,256] parameter(0)
      p1 = f32[256,512] parameter(1)
      ROOT fusion = f32[128,512] fusion(p0, p1), kind=kCustom, calls=fusion
    })hlo",
                                    {16, 32, 32}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
    Dimensions:
      0 type: parallel size: 128 tile size: 16 dim ID:0 hlo: %dot = f32[128,512]{1,0} dot(%ag, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      1 type: parallel size: 512 tile size: 32 dim ID:1 hlo: %dot = f32[128,512]{1,0} dot(%ag, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      2 type: sequential size: 256 tile size: 32 dim ID:2 hlo: %dot = f32[128,512]{1,0} dot(%ag, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    Root tiles:
      0 root tile:  offsets [tid_0 * 16, tid_1 * 32] sizes [16, 32] strides [1, 1] upper bounds [128, 512]

    Tiled HLO:
      dot.tile_0 = dot(ag.tile_0, p1.1.tile_0)  offsets [tid_0 * 16, tid_1 * 32] sizes [16, 32] strides [1, 1] upper bounds [128, 512]
      region #0 {
        p0.1.tile_0 = parameter(0)  offsets [(tid_0 mod 4) * 16, tid_2 * 32] sizes [16, 32] strides [1, 1] upper bounds [64, 256]
                                    replica ids { offsets [tid_0 / 4] sizes [1] strides [1] upper bounds [2] }
        ag.tile_0 = all-gather(p0.1.tile_0)  offsets [tid_0 * 16, tid_2 * 32] sizes [16, 32] strides [1, 1] upper bounds [128, 256]
        p1.1.tile_0 = parameter(1)  offsets [tid_2 * 32, tid_1 * 32] sizes [32, 32] strides [1, 1] upper bounds [256, 512]
      }
  )"));
}

TEST_P(TileAnalysisTest, CollectiveDotReduceScatter) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    fusion {
      p0 = f32[128,256] parameter(0)
      p1 = f32[256,512] parameter(1)
      dot = f32[128,512] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT rs = f32[64,512] reduce-scatter(dot), replica_groups={{0,1}}, dimensions={0}, to_apply=add
    }

    ENTRY main {
      p0 = f32[128,256] parameter(0)
      p1 = f32[256,512] parameter(1)
      ROOT fusion = f32[64,512] fusion(p0, p1), kind=kCustom, calls=fusion
    })hlo",
                                    {8, 32, 32}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
    Dimensions:
      0 type: parallel size: 64 tile size: 8 dim ID:0 hlo: %rs = f32[64,512]{1,0} reduce-scatter(%dot), replica_groups={{0,1}}, dimensions={0}, to_apply=%add
      1 type: parallel size: 512 tile size: 32 dim ID:1 hlo: %rs = f32[64,512]{1,0} reduce-scatter(%dot), replica_groups={{0,1}}, dimensions={0}, to_apply=%add
      2 type: replica size: 2 tile size: 1 dim ID:2 hlo: %rs = f32[64,512]{1,0} reduce-scatter(%dot), replica_groups={{0,1}}, dimensions={0}, to_apply=%add
      3 type: sequential size: 256 tile size: 32 dim ID:2 hlo: %dot = f32[128,512]{1,0} dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    Root tiles:
      0 root tile:  offsets [tid_0 * 16 + tid_2 * 8, tid_1 * 32] sizes [8, 32] strides [1, 1] upper bounds [64, 512]

    Tiled HLO:
      dot.tile_0 = dot(p0.1.tile_0, p1.1.tile_0)  offsets [tid_0 * 16 + tid_2 * 64, tid_1 * 32] sizes [16, 32] strides [1, 1] upper bounds [128, 512]
      region #0 {
        p0.1.tile_0 = parameter(0)  offsets [tid_0 * 16 + tid_2 * 64, tid_3 * 32] sizes [16, 32] strides [1, 1] upper bounds [128, 256]
        p1.1.tile_0 = parameter(1)  offsets [tid_3 * 32, tid_1 * 32] sizes [32, 32] strides [1, 1] upper bounds [256, 512]
      }
      rs.tile_0 = reduce-scatter(dot.tile_0)  offsets [tid_0 * 16 + tid_2 * 8, tid_1 * 32] sizes [8, 32] strides [1, 1] upper bounds [64, 512]
  )"));
}

TEST_F(SingleOutputFusionTileAnalysisTest, SimpleFusion) {
  absl::StatusOr<TiledHloComputation> parse_result = ParseAndTile(R"hlo(
    fusion {
      p0 = f32[128] parameter(0)
      add0 = f32[128] add(p0, p0)
      ROOT tuple = (f32[128], f32[128]) tuple(add0, add0)
    }

    ENTRY e {
      p0 = f32[128] parameter(0)
      ROOT call = (f32[128], f32[128]) fusion(p0), kind=kLoop, calls=fusion
    })hlo",
                                                                  {128, 128});

  EXPECT_THAT(
      parse_result,
      StatusIs(
          absl::StatusCode::kUnimplemented,
          HasSubstr(
              "TilingSpace does not support fusions with multiple roots.")));
}

TEST_F(TritonMultiOutputFusionTileAnalysisTest, DuplicateFusionRoots) {
  GTEST_SKIP() << "Arbitrary multi-output fusions are currently not supported "
                  "in TilingSpace (b/502910372).";
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    fusion {
      p0 = f32[128] parameter(0)
      add0 = f32[128] add(p0, p0)
      ROOT tuple = (f32[128], f32[128]) tuple(add0, add0)
    }

    ENTRY e {
      p0 = f32[128] parameter(0)
      ROOT call = (f32[128], f32[128]) fusion(p0), kind=kLoop, calls=fusion
    })hlo",
                                    {128, 128}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
    Dimensions:
      0 type: parallel size: 128 tile size: 128 dim ID:0 hlo: %add0 = f32[128]{0} add(%p0, %p0)
      1 type: parallel size: 128 tile size: 128 dim ID:0 hlo: %add0 = f32[128]{0} add(%p0, %p0)
    Root tiles:
      0 root tile:  offsets [0] sizes [128] strides [1] upper bounds [128]
      1 root tile:  offsets [0] sizes [128] strides [1] upper bounds [128]

    Tiled HLO:
      p0.1.tile_0 = parameter(0)  offsets [0] sizes [128] strides [1] upper bounds [128]
      add0.tile_0 = add(p0.1.tile_0, p0.1.tile_0)  offsets [0] sizes [128] strides [1] upper bounds [128]
  )"));
}

TEST_P(TileAnalysisTest, ExplicitSort) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    fusion {
      p0 = f32[128] parameter(0)
      neg = f32[128] negate(p0)
      ROOT add = f32[128] add(neg, p0)
    }

    ENTRY e {
      p0 = f32[128] parameter(0)
      ROOT call = f32[128] fusion(p0), kind=kLoop, calls=fusion
    })hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({128}));

  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  // Before sorting, root (add) appears first in insertion order.
  const auto& instructions_before =
      tiled_computation.tiled_root_region().instructions();
  ASSERT_GE(instructions_before.size(), 2);
  EXPECT_EQ(instructions_before.front()->hlo()->opcode(), HloOpcode::kAdd);

  tiled_computation.SortInstructionsPostOrder();

  // After sorting post-order, root (add) appears last (def-before-use order).
  const auto& instructions_after =
      tiled_computation.tiled_root_region().instructions();
  EXPECT_EQ(instructions_after.back()->hlo()->opcode(), HloOpcode::kAdd);
}

TEST_P(TileAnalysisTest, ExplicitSimplify) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    fusion {
      p0 = f32[16, 16] parameter(0)
      p1 = f32[16, 16] parameter(1)
      r0 = f32[256] reshape(p0)
      r1 = f32[256] reshape(p1)
      concat = f32[512] concatenate(r0, r1), dimensions={0}
      reshape2 = f32[16, 32] reshape(concat)
      ROOT neg = f32[16, 32] negate(reshape2)
    }

    ENTRY e {
      p0 = f32[16, 16] parameter(0)
      p1 = f32[16, 16] parameter(1)
      ROOT call = f32[16, 32] fusion(p0, p1), kind=kLoop, calls=fusion
    })hlo");
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({2, 32}));

  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
  EXPECT_THAT(tiled_computation.ToString(), ::testing::HasSubstr("+ 64 - 256"));
  tiled_computation.Simplify();
  EXPECT_THAT(tiled_computation.ToString(), ::testing::HasSubstr("- 192"));
}

TEST_F(TileAnalysisTest, StrayInstructionsInFusionAreStripped) {
  // Some parts of TiledHloComputation::Tile implementation CHECK() that all
  // instructions in a fusion are reachable from its roots. This is an internal
  // invariant ensured earlier in TiledHloComputation::Tile.
  //
  // This test verifies that the invariant holds even when the input contains
  // some stray instructions, and that the stray instructions are not included
  // in the result.
  ASSERT_OK_AND_ASSIGN(auto unverified_module,
                       xla::ParseAndReturnUnverifiedModule(R"hlo(
    fusion {
      p0 = f32[10] parameter(0)
      stray_p1 = f32[10] parameter(1)
      stray_constant = f32[10] constant(7.0)
      stray_add = f32[10] add(stray_p1, stray_constant)
      ROOT add = f32[10] add(p0, p0)
    }

    ENTRY main {
      p0 = f32[10] parameter(0)
      p1 = f32[10] parameter(1)
      ROOT fusion = f32[10] fusion(p0, p1), kind=kCustom, calls=fusion
    })hlo"));

  HloInstruction* root =
      unverified_module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({10}));

  // This will crash if Tile() fails to maintain the invariant.
  ASSERT_OK_AND_ASSIGN(
      const TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  // Stray instructions should not be included in the result.
  for (const auto* instr : tiled_computation.instructions()) {
    EXPECT_THAT(instr->hlo()->name(), Not(StartsWith("stray_")));
  }
  EXPECT_THAT(tiled_computation, MatchString(R"(
    Dimensions:
      0 type: parallel size: 10 tile size: 10 dim ID:0 hlo: %add = f32[10]{0} add(%p0, %p0)
    Root tiles:
      0 root tile:  offsets [0] sizes [10] strides [1] upper bounds [10]

    Tiled HLO:
      add.tile_0 = add(p0.1.tile_0, p0.1.tile_0)  offsets [0] sizes [10] strides [1] upper bounds [10]
      p0.1.tile_0 = parameter(0)  offsets [0] sizes [10] strides [1] upper bounds [10]
  )"));
}

TEST_F(SameShapeMultiOutputFusionTileAnalysisTest, SimpleMultiOutputFusion) {
  HloInstruction* root = ParseAndGetRoot(R"hlo(
    fusion {
      p0 = f32[128] parameter(0)
      add0 = f32[128] add(p0, p0)
      ROOT tuple = (f32[128], f32[128], f32[128]) tuple(p0, add0, add0)
    }

    ENTRY e {
      p0 = f32[128] parameter(0)
      ROOT call = (f32[128], f32[128], f32[128]) fusion(p0), kind=kLoop, calls=fusion
    })hlo");

  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({128}));
  ASSERT_OK_AND_ASSIGN(
      const TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  // There should be only one dimension derived from the first root. Tiling
  // should be reused across all roots.
  EXPECT_THAT(tiled_computation, MatchString(R"(
    Dimensions:
      0 type: parallel size: 128 tile size: 128 dim ID:0 hlo: %p0 = f32[128]{0} parameter(0)
    Root tiles:
      0 root tile:  offsets [0] sizes [128] strides [1] upper bounds [128]
      1 root tile:  offsets [0] sizes [128] strides [1] upper bounds [128]
      2 root tile:  offsets [0] sizes [128] strides [1] upper bounds [128]

    Tiled HLO:
      p0.tile_0 = parameter(0)  offsets [0] sizes [128] strides [1] upper bounds [128]
      add0.tile_0 = add(p0.1.tile_0, p0.1.tile_0)  offsets [0] sizes [128] strides [1] upper bounds [128]
      p0.1.tile_0 = parameter(0)  offsets [0] sizes [128] strides [1] upper bounds [128]
  )"));

  EXPECT_EQ(tiled_computation.roots().size(), 3);
  EXPECT_EQ(tiled_computation.roots()[0]->tile(),
            tiled_computation.roots()[1]->tile());
  EXPECT_EQ(tiled_computation.roots()[0]->tile(),
            tiled_computation.roots()[2]->tile());
}

TEST_P(TileAnalysisTest, ScanWithLoop) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add {
      p0 = f32[16]{0} parameter(0)
      p1 = f32[16]{0} parameter(1)
      add = f32[16]{0} add(p0, p1)
      ROOT tuple = (f32[16]{0}, f32[16]{0}) tuple(add, add)
    }
    fused_computation {
      p0 = f32[16,97]{1,0} parameter(0)
      constant = f32[16]{0} constant({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})
      scan = (f32[16,97]{1,0}, f32[16]{0}) scan(p0, constant),
        dimensions={1}, num_carries=1, is_associative=false, to_apply=add
      ROOT get-tuple-element = f32[16,97]{1,0} get-tuple-element(scan), index=0
    }
    ENTRY e {
      p0 = f32[16,97]{1,0} parameter(0)
      ROOT fusion = f32[16,97]{1,0} fusion(p0), kind=kLoop, calls=fused_computation
    })hlo",
                                    {8, 32}));

  EXPECT_THAT(tiled_computation, MatchString(R"(
    Dimensions:
    0 type: parallel size: 16 tile size: 8 dim ID:0
      hlo: %get-tuple-element = f32[16,97]{1,0} get-tuple-element(%scan), index=0
    1 type: sequential size: 97 tile size: 32 dim ID:1
      hlo: %scan = (f32[16,97]{1,0}, f32[16]{0}) scan(%p0.1, %constant), dimensions={1}, num_carries=1, is_associative=false, to_apply=%add
    Root tiles:
    0 root tile:  offsets [tid_0 * 8, tid_1 * 32] sizes [8, 32] strides [1, 1] upper bounds [16, 97]

    Tiled HLO:
    constant.tile_0 = constant()  offsets [tid_0 * 8] sizes [8] strides [1] upper bounds [16]
    scan.tile_0 = scan(p0.2.tile_0, constant.tile_0)  offsets [tid_0 * 8, tid_1 * 32] sizes [8, 32] strides [1, 1] upper bounds [16, 97]
    region #0 {
      p0.2.tile_0 = parameter(0)  offsets [tid_0 * 8, tid_1 * 32] sizes [8, 32] strides [1, 1] upper bounds [16, 97]
    }
    get-tuple-element.tile_0 = get-tuple-element(scan.tile_0)  offsets [tid_0 * 8, tid_1 * 32] sizes [8, 32] strides [1, 1] upper bounds [16, 97]
  )"));
}

// Tests for instructions with independent outputs (currently: multi-operand
// all-gather). Such an instruction is consumed through one `get-tuple-element`
// per output, and is tiled as a single `TiledHloInstruction` holding one tile
// per output.
class IndependentOutputsTileAnalysisTest : public TileAnalysisTestBase {
 protected:
  static std::vector<const TiledHloInstruction*> FindAll(
      const TiledHloComputation& tiled_computation, HloOpcode opcode) {
    std::vector<const TiledHloInstruction*> result;
    for (const TiledHloInstruction* instruction :
         tiled_computation.instructions()) {
      if (instruction->hlo()->opcode() == opcode) {
        result.push_back(instruction);
      }
    }
    return result;
  }

  static int64_t IndexOf(const TiledHloComputation& tiled_computation,
                         const TiledHloInstruction* instruction) {
    absl::Span<const TiledHloInstruction* const> instructions =
        tiled_computation.instructions();
    return absl::c_find(instructions, instruction) - instructions.begin();
  }
};

TEST_F(IndependentOutputsTileAnalysisTest,
       VariadicAllGatherIsTiledAsOneNodeWithPerOutputTiles) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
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
      arg0 = f32[1,2,8,16] parameter(0)
      arg1 = s32[1,2] parameter(1)
      ROOT fusion = (f32[4,2,8,16], s32[4,2]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })hlo",
                                    {1, 1, 4, 16, 1, 1}));

  // The dimensions of the outputs are laid out back to back in the ordered
  // dimension list of the all-gather: output 0 at positions 0-3, output 1 at
  // 4-5.
  EXPECT_THAT(tiled_computation, MatchString(R"(
    Dimensions:
      0 type: parallel size: 4 tile size: 1 dim ID:0 hlo: %gte0 = f32[4,2,8,16]{3,2,1,0} get-tuple-element(%ag), index=0
      1 type: parallel size: 2 tile size: 1 dim ID:1 hlo: %gte0 = f32[4,2,8,16]{3,2,1,0} get-tuple-element(%ag), index=0
      2 type: parallel size: 8 tile size: 4 dim ID:2 hlo: %gte0 = f32[4,2,8,16]{3,2,1,0} get-tuple-element(%ag), index=0
      3 type: parallel size: 16 tile size: 16 dim ID:3 hlo: %gte0 = f32[4,2,8,16]{3,2,1,0} get-tuple-element(%ag), index=0
      4 type: parallel size: 4 tile size: 1 dim ID:0 hlo: %gte1 = s32[4,2]{1,0} get-tuple-element(%ag), index=1
      5 type: parallel size: 2 tile size: 1 dim ID:1 hlo: %gte1 = s32[4,2]{1,0} get-tuple-element(%ag), index=1
    Root tiles:
      0 root tile:  offsets [tid_0, tid_1, tid_2 * 4, 0] sizes [1, 1, 4, 16] strides [1, 1, 1, 1] upper bounds [4, 2, 8, 16]
      1 root tile:  offsets [tid_4, tid_5] sizes [1, 1] strides [1, 1] upper bounds [4, 2]

    Tiled HLO:
      arg0.tile_0 = parameter(0)  offsets [0, tid_1, tid_2 * 4, 0] sizes [1, 1, 4, 16] strides [1, 1, 1, 1] upper bounds [1, 2, 8, 16]
                                replica ids { offsets [tid_0] sizes [1] strides [1] upper bounds [4] }
      arg1.tile_0 = parameter(1)  offsets [0, tid_5] sizes [1, 1] strides [1, 1] upper bounds [1, 2]
                                replica ids { offsets [tid_4] sizes [1] strides [1] upper bounds [4] }
      ag.tile_0 = all-gather(arg0.tile_0, arg1.tile_0)
        #0  offsets [tid_0, tid_1, tid_2 * 4, 0] sizes [1, 1, 4, 16] strides [1, 1, 1, 1] upper bounds [4, 2, 8, 16]
        #1  offsets [tid_4, tid_5] sizes [1, 1] strides [1, 1] upper bounds [4, 2]
      gte0.tile_0 = get-tuple-element(ag.tile_0)  offsets [tid_0, tid_1, tid_2 * 4, 0] sizes [1, 1, 4, 16] strides [1, 1, 1, 1] upper bounds [4, 2, 8, 16]
      gte1.tile_0 = get-tuple-element(ag.tile_0)  offsets [tid_4, tid_5] sizes [1, 1] strides [1, 1] upper bounds [4, 2]
  )"));

  std::vector<const TiledHloInstruction*> all_gathers =
      FindAll(tiled_computation, HloOpcode::kAllGather);
  ASSERT_EQ(all_gathers.size(), 1);
  const TiledHloInstruction* ag = all_gathers[0];
  EXPECT_THAT(ag,
              IsHloWithOperands(HloOpcode::kAllGather,
                                std::vector<HloOpcode>{HloOpcode::kParameter,
                                                       HloOpcode::kParameter}));
  ASSERT_EQ(ag->operands().size(), 2);
  ASSERT_EQ(ag->tiles().size(), 2);
  EXPECT_EQ(ag->operand(0)->hlo()->name(), "arg0");
  EXPECT_EQ(ag->operand(1)->hlo()->name(), "arg1");
  // Each operand carries one replica id, derived from its own output's tile
  // id. The scheduler is responsible for mapping both to the same peer.
  EXPECT_EQ(ag->operand(0)->tile().num_replica_ids(), 1);
  EXPECT_EQ(ag->operand(1)->tile().num_replica_ids(), 1);

  // Ordering: both operands precede the all-gather, which precedes both GTEs.
  const int64_t ag_index = IndexOf(tiled_computation, ag);
  EXPECT_LT(IndexOf(tiled_computation, ag->operand(0)), ag_index);
  EXPECT_LT(IndexOf(tiled_computation, ag->operand(1)), ag_index);
  EXPECT_GT(IndexOf(tiled_computation, tiled_computation.roots()[0]), ag_index);
  EXPECT_GT(IndexOf(tiled_computation, tiled_computation.roots()[1]), ag_index);

  // One GTE root per output, both consuming the same tiled all-gather.
  ASSERT_EQ(tiled_computation.roots().size(), 2);
  EXPECT_EQ(tiled_computation.roots()[0]->operand(0), ag);
  EXPECT_EQ(tiled_computation.roots()[1]->operand(0), ag);
  EXPECT_EQ(tiled_computation.roots()[0]->tile(), ag->tile(0));
  EXPECT_EQ(tiled_computation.roots()[1]->tile(), ag->tile(1));
}

TEST_F(IndependentOutputsTileAnalysisTest,
       VariadicAllGatherConsumedByGetTupleElementAndConvert) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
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
      arg0 = f32[2,16] parameter(0)
      arg1 = s32[4] parameter(1)
      ROOT fusion = (bf16[8,16], f32[16]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })hlo",
                                    {2, 8, 2}));

  std::vector<const TiledHloInstruction*> all_gathers =
      FindAll(tiled_computation, HloOpcode::kAllGather);
  ASSERT_EQ(all_gathers.size(), 1);
  const TiledHloInstruction* ag = all_gathers[0];
  ASSERT_EQ(ag->operands().size(), 2);
  ASSERT_EQ(ag->tiles().size(), 2);
  EXPECT_EQ(ag->operand(0)->tile().num_replica_ids(), 1);
  EXPECT_EQ(ag->operand(1)->tile().num_replica_ids(), 1);

  std::vector<const TiledHloInstruction*> gtes =
      FindAll(tiled_computation, HloOpcode::kGetTupleElement);
  ASSERT_EQ(gtes.size(), 2);
  for (const TiledHloInstruction* gte : gtes) {
    ASSERT_EQ(gte->operands().size(), 1);
    EXPECT_EQ(gte->operand(0), ag);
  }
}

TEST_F(IndependentOutputsTileAnalysisTest,
       VariadicAllGatherWithIdenticalOperandShapes) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    f {
      p0 = s32[1,2] parameter(0)
      p1 = s32[1,2] parameter(1)
      p2 = s32[1,2] parameter(2)
      ag = (s32[4,2], s32[4,2], s32[4,2]) all-gather(p0, p1, p2),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = s32[4,2] get-tuple-element(ag), index=0
      gte1 = s32[4,2] get-tuple-element(ag), index=1
      gte2 = s32[4,2] get-tuple-element(ag), index=2
      ROOT t = (s32[4,2], s32[4,2], s32[4,2]) tuple(gte0, gte1, gte2)
    }

    ENTRY e {
      arg0 = s32[1,2] parameter(0)
      arg1 = s32[1,2] parameter(1)
      arg2 = s32[1,2] parameter(2)
      ROOT fusion = (s32[4,2], s32[4,2], s32[4,2]) fusion(arg0, arg1, arg2),
        kind=kCustom, calls=f
    })hlo",
                                    {1, 1, 1, 1, 1, 1}));

  std::vector<const TiledHloInstruction*> all_gathers =
      FindAll(tiled_computation, HloOpcode::kAllGather);
  ASSERT_EQ(all_gathers.size(), 1);
  const TiledHloInstruction* ag = all_gathers[0];
  ASSERT_EQ(ag->operands().size(), 3);
  ASSERT_EQ(ag->tiles().size(), 3);
  ASSERT_EQ(tiled_computation.roots().size(), 3);
  for (int64_t k = 0; k < 3; ++k) {
    EXPECT_EQ(ag->operand(k)->hlo()->parameter_number(), k);
    EXPECT_EQ(tiled_computation.roots()[k]->operand(0), ag);
    EXPECT_EQ(tiled_computation.roots()[k]->hlo()->tuple_index(), k);
    EXPECT_EQ(ag->tile(k), tiled_computation.roots()[k]->tile());
  }
  EXPECT_EQ(FindAll(tiled_computation, HloOpcode::kParameter).size(), 3);
}

TEST_F(IndependentOutputsTileAnalysisTest,
       VariadicAllGatherWithGeneralOperandExtentAndDotProducers) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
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
    })hlo",
                                    {2, 8, 2, 16, 8, 8}));

  std::vector<const TiledHloInstruction*> all_gathers =
      FindAll(tiled_computation, HloOpcode::kAllGather);
  ASSERT_EQ(all_gathers.size(), 1);
  EXPECT_EQ(FindAll(tiled_computation, HloOpcode::kDot).size(), 2);
}

TEST_F(IndependentOutputsTileAnalysisTest,
       VariadicAllGatherWithUnconsumedOutputIsRejected) {
  EXPECT_THAT(
      ParseAndTile(R"hlo(
    f {
      p0 = f32[1,8] parameter(0)
      p1 = s32[1,2] parameter(1)
      ag = (f32[4,8], s32[4,2]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      ROOT gte0 = f32[4,8] get-tuple-element(ag), index=0
    }

    ENTRY e {
      arg0 = f32[1,8] parameter(0)
      arg1 = s32[1,2] parameter(1)
      ROOT fusion = f32[4,8] fusion(arg0, arg1), kind=kCustom, calls=f
    })hlo",
                   {1, 4}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("Output 1 of ag is not consumed in the fusion.")));
}

constexpr absl::string_view kVariadicAllGatherMultiUseHlo = R"hlo(
    HloModule m
    f {
      p0 = f32[2,8] parameter(0)
      p1 = f32[1,4] parameter(1)
      ag = (f32[4,8], f32[2,4]) all-gather(p0, p1),
        replica_groups={{0,1}}, dimensions={0}
      gte0 = f32[4,8] get-tuple-element(ag), index=0
      gte1 = f32[2,4] get-tuple-element(ag), index=1
      rev0 = f32[4,8] reverse(gte0), dimensions={1}
      sum0 = f32[4,8] add(gte0, rev0)
      ROOT t = (f32[4,8], f32[2,4]) tuple(sum0, gte1)
    }

    ENTRY e {
      p0 = f32[2,8] parameter(0)
      p1 = f32[1,4] parameter(1)
      ROOT fusion = (f32[4,8], f32[2,4]) fusion(p0, p1), kind=kCustom, calls=f
    })hlo";

TEST_F(IndependentOutputsTileAnalysisTest,
       VariadicAllGatherWithIncompatibleTilesIsRejected) {
  EXPECT_THAT(ParseAndTile(kVariadicAllGatherMultiUseHlo, {1, 2, 1, 4}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("multiple incompatible tiles")));
}

TEST_F(IndependentOutputsTileAnalysisTest,
       VariadicReduceScatterIsTiledAsOneNodeWithPerOutputTiles) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[4,64] parameter(0)
      p1 = f32[4,1] parameter(1)
      rs = (f32[2,64], f32[2,1]) reduce-scatter(p0, p1),
        replica_groups={{0,1}}, dimensions={0}, to_apply=add
      gte0 = f32[2,64] get-tuple-element(rs), index=0
      gte1 = f32[2,1] get-tuple-element(rs), index=1
      ROOT t = (f32[2,64], f32[2,1]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[4,64] parameter(0)
      arg1 = f32[4,1] parameter(1)
      ROOT fusion = (f32[2,64], f32[2,1]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })hlo",
                                    {1, 64, 1, 1}));

  EXPECT_THAT(RunFileCheck(tiled_computation.ToString(), R"(
    CHECK: Dimensions:
    CHECK:   4 type: replica size: 2 tile size: 1 dim ID:4
    CHECK:   5 type: replica size: 2 tile size: 1 dim ID:5
    CHECK: Root tiles:
    CHECK:   0 root tile:  offsets [tid_4, 0] sizes [1, 64] strides [1, 1] upper bounds [2, 64]
    CHECK:   1 root tile:  offsets [tid_5, 0] sizes [1, 1] strides [1, 1] upper bounds [2, 1]
    CHECK: Tiled HLO:
    CHECK:   arg0.tile_0 = parameter(0)  offsets [tid_4 * 2, 0] sizes [2, 64] strides [1, 1] upper bounds [4, 64]
    CHECK:   arg1.tile_0 = parameter(1)  offsets [tid_5 * 2, 0] sizes [2, 1] strides [1, 1] upper bounds [4, 1]
    CHECK:   rs.tile_0 = reduce-scatter(arg0.tile_0, arg1.tile_0)
    CHECK:     #0  offsets [tid_4, 0] sizes [1, 64] strides [1, 1] upper bounds [2, 64]
    CHECK:     #1  offsets [tid_5, 0] sizes [1, 1] strides [1, 1] upper bounds [2, 1]
    CHECK:   gte0.tile_0 = get-tuple-element(rs.tile_0)  offsets [tid_4, 0] sizes [1, 64]
    CHECK:   gte1.tile_0 = get-tuple-element(rs.tile_0)  offsets [tid_5, 0] sizes [1, 1]
  )"),
              IsOkAndHolds(true));

  std::vector<const TiledHloInstruction*> reduce_scatters =
      FindAll(tiled_computation, HloOpcode::kReduceScatter);
  ASSERT_EQ(reduce_scatters.size(), 1);
  const TiledHloInstruction* rs = reduce_scatters[0];
  ASSERT_EQ(rs->operands().size(), 2);
  ASSERT_EQ(rs->tiles().size(), 2);
  EXPECT_EQ(rs->operand(0)->hlo()->name(), "arg0");
  EXPECT_EQ(rs->operand(1)->hlo()->name(), "arg1");
  EXPECT_EQ(rs->operand(0)->tile().num_replica_ids(), 0);
  EXPECT_EQ(rs->operand(1)->tile().num_replica_ids(), 0);

  // One GTE root per output, all backed by the same tiled reduce-scatter.
  ASSERT_EQ(tiled_computation.roots().size(), 2);
  EXPECT_EQ(tiled_computation.roots()[0]->operand(0), rs);
  EXPECT_EQ(tiled_computation.roots()[1]->operand(0), rs);
  EXPECT_EQ(rs->tile(0), tiled_computation.roots()[0]->tile());
  EXPECT_EQ(rs->tile(1), tiled_computation.roots()[1]->tile());
}

TEST_F(IndependentOutputsTileAnalysisTest,
       VariadicReduceScatterConsumedByGetTupleElementAndConvert) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[16,16] parameter(0)
      p1 = f32[16] parameter(1)
      rs = (f32[4,16], f32[4]) reduce-scatter(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
      gte0 = f32[4,16] get-tuple-element(rs), index=0
      gte1 = f32[4] get-tuple-element(rs), index=1
      c0 = bf16[4,16] convert(gte0)
      c1 = s32[4] convert(gte1)
      ROOT t = (bf16[4,16], s32[4]) tuple(c0, c1)
    }

    ENTRY e {
      arg0 = f32[16,16] parameter(0)
      arg1 = f32[16] parameter(1)
      ROOT fusion = (bf16[4,16], s32[4]) fusion(arg0, arg1),
        kind=kCustom, calls=f
    })hlo",
                                    {1, 8, 1}));

  std::vector<const TiledHloInstruction*> reduce_scatters =
      FindAll(tiled_computation, HloOpcode::kReduceScatter);
  ASSERT_EQ(reduce_scatters.size(), 1);
  const TiledHloInstruction* rs = reduce_scatters[0];
  ASSERT_EQ(rs->operands().size(), 2);
  ASSERT_EQ(rs->tiles().size(), 2);

  std::vector<const TiledHloInstruction*> gtes =
      FindAll(tiled_computation, HloOpcode::kGetTupleElement);
  ASSERT_EQ(gtes.size(), 2);
  for (const TiledHloInstruction* gte : gtes) {
    ASSERT_EQ(gte->operands().size(), 1);
    EXPECT_EQ(gte->operand(0), rs);
  }
}

TEST_F(IndependentOutputsTileAnalysisTest,
       VariadicReduceScatterWithDotProducers) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    f {
      lhs0 = f32[16,8] parameter(0)
      rhs0 = f32[8,16] parameter(1)
      lhs1 = f32[32,8] parameter(2)
      rhs1 = f32[8,32] parameter(3)
      dot0 = f32[16,16] dot(lhs0, rhs0),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      dot1 = f32[32,32] dot(lhs1, rhs1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      rs = (f32[4,16], f32[8,32]) reduce-scatter(dot0, dot1),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
      gte0 = f32[4,16] get-tuple-element(rs), index=0
      gte1 = f32[8,32] get-tuple-element(rs), index=1
      ROOT t = (f32[4,16], f32[8,32]) tuple(gte0, gte1)
    }

    ENTRY e {
      lhs0 = f32[16,8] parameter(0)
      rhs0 = f32[8,16] parameter(1)
      lhs1 = f32[32,8] parameter(2)
      rhs1 = f32[8,32] parameter(3)
      ROOT fusion = (f32[4,16], f32[8,32]) fusion(lhs0, rhs0, lhs1, rhs1),
        kind=kCustom, calls=f
    })hlo",
                                    {1, 8, 2, 16, 8, 8}));

  EXPECT_THAT(RunFileCheck(tiled_computation.ToString(), R"(
    CHECK: Tiled HLO:
    CHECK:   dot0.tile_0 = dot(lhs0.1.tile_0, rhs0.1.tile_0)  offsets [tid_4 * 4, tid_1 * 8] sizes [4, 8]
    CHECK:   region #0 {
    CHECK:     lhs0.1.tile_0 = parameter(0)  offsets [tid_4 * 4, 0] sizes [4, 8]
    CHECK:     rhs0.1.tile_0 = parameter(1)  offsets [0, tid_1 * 8] sizes [8, 8]
    CHECK:   }
    CHECK:   dot1.tile_0 = dot(lhs1.1.tile_0, rhs1.1.tile_0)  offsets [tid_5 * 8, tid_3 * 16] sizes [8, 16]
    CHECK:   region #0 {
    CHECK:     lhs1.1.tile_0 = parameter(2)  offsets [tid_5 * 8, 0] sizes [8, 8]
    CHECK:     rhs1.1.tile_0 = parameter(3)  offsets [0, tid_3 * 16] sizes [8, 16]
    CHECK:   }
    CHECK:   rs.tile_0 = reduce-scatter(dot0.tile_0, dot1.tile_0)
    CHECK:     #0  offsets [tid_4, tid_1 * 8] sizes [1, 8]
    CHECK:     #1  offsets [tid_5 * 2, tid_3 * 16] sizes [2, 16]
    CHECK:   gte0.tile_0 = get-tuple-element(rs.tile_0)  offsets [tid_4, tid_1 * 8] sizes [1, 8]
    CHECK:   gte1.tile_0 = get-tuple-element(rs.tile_0)  offsets [tid_5 * 2, tid_3 * 16] sizes [2, 16]
  )"),
              IsOkAndHolds(true));
}

TEST_F(SameShapeMultiOutputFusionTileAnalysisTest,
       VariadicReduceIsTiledAsOneNode) {
  // A variadic reduce does not have independent outputs: its outputs are
  // computed together. Its GTE roots must resolve to a single tiled node.
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add_pair {
      a = f32[] parameter(0)
      b = s32[] parameter(1)
      c = f32[] parameter(2)
      d = s32[] parameter(3)
      add_f = f32[] add(a, c)
      add_s = s32[] add(b, d)
      ROOT t = (f32[], s32[]) tuple(add_f, add_s)
    }

    f {
      p0 = f32[4,8] parameter(0)
      p1 = s32[4,8] parameter(1)
      c0 = f32[] constant(0)
      c1 = s32[] constant(0)
      reduce = (f32[4], s32[4]) reduce(p0, p1, c0, c1), dimensions={1},
        to_apply=add_pair
      gte0 = f32[4] get-tuple-element(reduce), index=0
      gte1 = s32[4] get-tuple-element(reduce), index=1
      ROOT t = (f32[4], s32[4]) tuple(gte0, gte1)
    }

    ENTRY e {
      arg0 = f32[4,8] parameter(0)
      arg1 = s32[4,8] parameter(1)
      ROOT fusion = (f32[4], s32[4]) fusion(arg0, arg1), kind=kLoop, calls=f
    })hlo",
                                    {2, 8}));

  std::vector<const TiledHloInstruction*> reduces;
  for (const TiledHloInstruction* instruction :
       tiled_computation.instructions()) {
    if (instruction->hlo()->opcode() == HloOpcode::kReduce) {
      reduces.push_back(instruction);
    }
  }
  ASSERT_EQ(reduces.size(), 1);
  // One tile per output. The outputs are computed together, so the tiles are
  // equal.
  ASSERT_EQ(reduces[0]->tiles().size(), 2);
  EXPECT_EQ(reduces[0]->tile(0), reduces[0]->tile(1));
  EXPECT_EQ(reduces[0]->operands().size(), 4);
}

TEST_P(TileAnalysisTest, VariadicReduceRootGetsOneTilePerOutput) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add_pair {
      a = f32[] parameter(0)
      b = s32[] parameter(1)
      c = f32[] parameter(2)
      d = s32[] parameter(3)
      add_f = f32[] add(a, c)
      add_s = s32[] add(b, d)
      ROOT t = (f32[], s32[]) tuple(add_f, add_s)
    }

    f {
      p0 = f32[4,8] parameter(0)
      p1 = s32[4,8] parameter(1)
      c0 = f32[] constant(0)
      c1 = s32[] constant(0)
      ROOT reduce = (f32[4], s32[4]) reduce(p0, p1, c0, c1), dimensions={1},
        to_apply=add_pair
    }

    ENTRY e {
      arg0 = f32[4,8] parameter(0)
      arg1 = s32[4,8] parameter(1)
      ROOT fusion = (f32[4], s32[4]) fusion(arg0, arg1), kind=kLoop, calls=f
    })hlo",
                                    {2, 8}));

  ASSERT_EQ(tiled_computation.roots().size(), 1);
  const TiledHloInstruction* reduce = tiled_computation.roots()[0];
  ASSERT_EQ(reduce->tiles().size(), 2);
  EXPECT_EQ(reduce->tile(0), reduce->tile(1));
  EXPECT_EQ(reduce->operands().size(), 4);
}

TEST_P(TileAnalysisTest, UnreadOutputOfVariadicReduceTakesTileOfReadOutput) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add_pair {
      a = f32[] parameter(0)
      b = s32[] parameter(1)
      c = f32[] parameter(2)
      d = s32[] parameter(3)
      add_f = f32[] add(a, c)
      add_s = s32[] add(b, d)
      ROOT t = (f32[], s32[]) tuple(add_f, add_s)
    }

    f {
      p0 = f32[4,8] parameter(0)
      p1 = s32[4,8] parameter(1)
      c0 = f32[] constant(0)
      c1 = s32[] constant(0)
      reduce = (f32[4], s32[4]) reduce(p0, p1, c0, c1), dimensions={1},
        to_apply=add_pair
      ROOT gte1 = s32[4] get-tuple-element(reduce), index=1
    }

    ENTRY e {
      arg0 = f32[4,8] parameter(0)
      arg1 = s32[4,8] parameter(1)
      ROOT fusion = s32[4] fusion(arg0, arg1), kind=kLoop, calls=f
    })hlo",
                                    {2, 8}));

  const TiledHloInstruction* gte = tiled_computation.roots()[0];
  const TiledHloInstruction* reduce = gte->operand(0);
  ASSERT_EQ(reduce->tiles().size(), 2);
  EXPECT_EQ(reduce->tile(1), gte->tile());
  EXPECT_EQ(reduce->tile(0), gte->tile());
}

// Output 0 of the reduce is used directly and output 1 through a reverse.
constexpr absl::string_view kVariadicReduceWithReversedOutput = R"hlo(
    add_pair {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      c = f32[] parameter(2)
      d = f32[] parameter(3)
      add_0 = f32[] add(a, c)
      add_1 = f32[] add(b, d)
      ROOT t = (f32[], f32[]) tuple(add_0, add_1)
    }

    f {
      p0 = f32[8,16] parameter(0)
      p1 = f32[8,16] parameter(1)
      c0 = f32[] constant(0)
      reduce = (f32[8], f32[8]) reduce(p0, p1, c0, c0), dimensions={1},
        to_apply=add_pair
      gte0 = f32[8] get-tuple-element(reduce), index=0
      gte1 = f32[8] get-tuple-element(reduce), index=1
      reversed = f32[8] reverse(gte1), dimensions={0}
      ROOT sum = f32[8] add(gte0, reversed)
    }

    ENTRY e {
      arg0 = f32[8,16] parameter(0)
      arg1 = f32[8,16] parameter(1)
      ROOT fusion = f32[8] fusion(arg0, arg1), kind=kLoop, calls=f
    })hlo";

TEST_P(TileAnalysisTest, VariadicReduceWithDifferentOutputTilesIsRejected) {
  // With 2 tiles of 4 rows, the reverse gives output 1 another tile than
  // output 0.
  EXPECT_THAT(ParseAndTile(kVariadicReduceWithReversedOutput, {4, 16}),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("are tiled with different tiles")));
}

TEST_P(TileAnalysisTest, VariadicReduceWithEqualOutputTilesIsAccepted) {
  // With 1 tile of 8 rows, the reverse gives output 1 the same tile as
  // output 0.
  ASSERT_OK_AND_ASSIGN(
      const TiledHloComputation tiled_computation,
      ParseAndTile(kVariadicReduceWithReversedOutput, {8, 16}));
  const TiledHloInstruction* reduce =
      FindByName(tiled_computation.tiled_root_region(), "reduce");
  ASSERT_EQ(reduce->tiles().size(), 2);
  EXPECT_EQ(reduce->tile(0), reduce->tile(1));
}

TEST_P(TileAnalysisTest,
       VariadicReduceOutputTilesAreNotComparedInSymbolicMode) {
  // The symbolic tiles of the two outputs differ, but they are equal for some
  // tile sizes.
  HloInstruction* root = ParseAndGetRoot(kVariadicReduceWithReversedOutput);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK_AND_ASSIGN(
      const TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
  // Both outputs keep the tile of the first user.
  const TiledHloInstruction* reduce =
      FindByName(tiled_computation.tiled_root_region(), "reduce");
  ASSERT_EQ(reduce->tiles().size(), 2);
  EXPECT_EQ(reduce->tile(0), reduce->tile(1));
}

TEST_P(TileAnalysisTest,
       VariadicReduceOutputTilesAreComparedAfterSimplification) {
  // The pad and the slice cancel out: output 1 gets the same tile as output 0,
  // but through a different expression.
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add_pair {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      c = f32[] parameter(2)
      d = f32[] parameter(3)
      add_0 = f32[] add(a, c)
      add_1 = f32[] add(b, d)
      ROOT t = (f32[], f32[]) tuple(add_0, add_1)
    }

    f {
      p0 = f32[8,16] parameter(0)
      p1 = f32[8,16] parameter(1)
      c0 = f32[] constant(0)
      reduce = (f32[8], f32[8]) reduce(p0, p1, c0, c0), dimensions={1},
        to_apply=add_pair
      gte0 = f32[8] get-tuple-element(reduce), index=0
      gte1 = f32[8] get-tuple-element(reduce), index=1
      padded = f32[10] pad(gte1, c0), padding=2_0
      sliced = f32[8] slice(padded), slice={[2:10]}
      ROOT sum = f32[8] add(gte0, sliced)
    }

    ENTRY e {
      arg0 = f32[8,16] parameter(0)
      arg1 = f32[8,16] parameter(1)
      ROOT fusion = f32[8] fusion(arg0, arg1), kind=kLoop, calls=f
    })hlo",
                                    {4, 16}));

  const TiledHloInstruction* reduce =
      FindByName(tiled_computation.tiled_root_region(), "reduce");
  ASSERT_EQ(reduce->tiles().size(), 2);
  EXPECT_EQ(reduce->tile(0), reduce->tile(1));
}

TEST_P(TileAnalysisTest, VariadicReduceIsTiledOncePerConcatenateRegion) {
  // Each operand of the concatenate is its own region, so each region tiles
  // the reduce for the output that it reads.
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add_pair {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      c = f32[] parameter(2)
      d = f32[] parameter(3)
      add_0 = f32[] add(a, c)
      add_1 = f32[] add(b, d)
      ROOT t = (f32[], f32[]) tuple(add_0, add_1)
    }

    f {
      p0 = f32[8,16] parameter(0)
      p1 = f32[8,16] parameter(1)
      c0 = f32[] constant(0)
      reduce = (f32[8], f32[8]) reduce(p0, p1, c0, c0), dimensions={1},
        to_apply=add_pair
      gte0 = f32[8] get-tuple-element(reduce), index=0
      gte1 = f32[8] get-tuple-element(reduce), index=1
      ROOT cat = f32[16] concatenate(gte0, gte1), dimensions={0}
    }

    ENTRY e {
      arg0 = f32[8,16] parameter(0)
      arg1 = f32[8,16] parameter(1)
      ROOT fusion = f32[16] fusion(arg0, arg1), kind=kLoop, calls=f
    })hlo",
                                    {8, 16}));

  const TiledHloInstruction* cat = tiled_computation.roots()[0];
  ASSERT_EQ(cat->hlo_regions().size(), 2);
  for (const TiledHloRegion& region : cat->hlo_regions()) {
    const TiledHloInstruction* reduce = FindByName(region, "reduce");
    ASSERT_EQ(reduce->tiles().size(), 2);
    EXPECT_EQ(reduce->tile(0), reduce->tile(1));
  }
}

TEST_P(TileAnalysisTest, ReduceWindowCreatesRegionForInputs) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[15,11] parameter(0)
      exp0 = f32[15,11] exponential(p0)
      c0 = f32[] constant(1.5)
      ROOT rw = f32[7,11] reduce-window(exp0, c0),
        window={size=3x2 stride=2x1 pad=1_1x0_1 rhs_dilate=2x1}, to_apply=add
    }

    ENTRY e {
      arg0 = f32[15,11] parameter(0)
      ROOT fusion = f32[7,11] fusion(arg0), kind=kCustom, calls=f
    })hlo",
                                    {4, 8}));

  EXPECT_EQ(tiled_computation.roots()[0]->hlo_regions().size(), 1);
  EXPECT_THAT(RunFileCheck(tiled_computation.ToString(), R"(
    CHECK: Tiled HLO:
    CHECK:   c0.tile_0 = constant()  offsets [] sizes [] strides [] upper bounds []
    CHECK:   rw.tile_0 = reduce-window(exp0.tile_0, c0.tile_0)  offsets [tid_0 * 4, tid_1 * 8] sizes [4, 8] strides [1, 1] upper bounds [7, 11]
    CHECK:     region #0 {
    CHECK:       arg0.tile_0 = parameter(0)  offsets [tid_0 * 8 + tid_2 * 2 - 1, tid_1 * 8 + tid_3] sizes [4, 8] strides [2, 1] upper bounds [15, 11]
    CHECK:       exp0.tile_0 = exponential(arg0.tile_0)  offsets [tid_0 * 8 + tid_2 * 2 - 1, tid_1 * 8 + tid_3] sizes [4, 8] strides [2, 1] upper bounds [15, 11]
    CHECK:     }
  )"),
              IsOkAndHolds(true));
}

TEST_P(TileAnalysisTest, ReduceWindowHoistsWindowInvariantProducer) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[16,10] parameter(0)
      bias = f32[10] parameter(1)
      bcast = f32[16,10] broadcast(bias), dimensions={1}
      add0 = f32[16,10] add(p0, bcast)
      c0 = f32[] constant(0)
      ROOT rw = f32[14,10] reduce-window(add0, c0),
        window={size=3x1 stride=1x1}, to_apply=add_fn
    }

    ENTRY e {
      arg0 = f32[16,10] parameter(0)
      arg1 = f32[10] parameter(1)
      ROOT fusion = f32[14,10] fusion(arg0, arg1), kind=kCustom, calls=f
    })hlo",
                                    {4, 8}));

  EXPECT_EQ(tiled_computation.roots()[0]->hlo_regions().size(), 1);
  EXPECT_THAT(RunFileCheck(tiled_computation.ToString(), R"(
    CHECK: Tiled HLO:
    CHECK:   arg1.tile_0 = parameter(1)
    CHECK:   c0.tile_0 = constant()
    CHECK:   rw.tile_0 = reduce-window(add0.tile_0, c0.tile_0)
    CHECK:     region #0 {
    CHECK:       arg0.tile_0 = parameter(0)
    CHECK:       bcast.tile_0 = broadcast(arg1.tile_0)
    CHECK:       add0.tile_0 = add(arg0.tile_0, bcast.tile_0)
    CHECK:     }
  )"),
              IsOkAndHolds(true));
}

TEST_P(TileAnalysisTest, SizeOneReduceWindowDoesNotCreateRegion) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled_computation,
                       ParseAndTile(R"hlo(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    f {
      p0 = f32[8,4] parameter(0)
      exp0 = f32[8,4] exponential(p0)
      c0 = f32[] constant(0)
      ROOT rw = f32[4,4] reduce-window(exp0, c0),
        window={size=1x1 stride=2x1}, to_apply=add
    }

    ENTRY e {
      arg0 = f32[8,4] parameter(0)
      ROOT fusion = f32[4,4] fusion(arg0), kind=kCustom, calls=f
    })hlo",
                                    {2, 4}));

  EXPECT_TRUE(tiled_computation.roots()[0]->hlo_regions().empty());
  EXPECT_THAT(InstructionNames(tiled_computation.tiled_root_region()),
              ElementsAre("arg0", "exp0", "c0", "rw"));
}

TEST_F(TiledHloTest, ConcatenateParallelDimConstraints) {
  // Parallel concat dim 1 requires tile sizes dividing gcd(8, 4) = 4 (last
  // operand of size 2 is exempt), dropping 8 and 14.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[2,8] parameter(0)
      p1 = f32[2,4] parameter(1)
      p2 = f32[2,2] parameter(2)
      ROOT concat = f32[2,14] concatenate(p0, p1, p2), dimensions={1}
    }
    ENTRY e {
      p0 = f32[2,8] parameter(0)
      p1 = f32[2,4] parameter(1)
      p2 = f32[2,2] parameter(2)
      ROOT fusion = f32[2,14] fusion(p0, p1, p2), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(
      tilings.candidates,
      ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2), ElementsAre(1, 4),
                  ElementsAre(2, 1), ElementsAre(2, 2), ElementsAre(2, 4)));
}

TEST_F(TiledHloTest, ConcatenateReductionDimConstraints) {
  // Sequential (reduction) concat dim requires tile sizes dividing 4.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT res = f32[] add(p0, p1)
    }
    f {
      p0 = f32[1,4] parameter(0)
      p1 = f32[1,8] parameter(1)
      concat = f32[1,12] concatenate(p0, p1), dimensions={1}
      c0 = f32[] constant(0)
      ROOT r = f32[1] reduce(concat, c0), dimensions={1}, to_apply=add
    }
    ENTRY e {
      p0 = f32[1,4] parameter(0)
      p1 = f32[1,8] parameter(1)
      ROOT fusion = f32[1] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(
      tilings.candidates,
      ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2), ElementsAre(1, 4)));
}

TEST_F(TiledHloTest, ConcatenateWithPositiveBaseOffsetConstraints) {
  // Slice starts at offset 2 in p0 (size 6), leaving remaining_size = 4.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[6] parameter(0)
      p1 = f32[8] parameter(1)
      concat = f32[14] concatenate(p0, p1), dimensions={0}
      ROOT sliced = f32[12] slice(concat), slice={[2:14]}
    }
    ENTRY e {
      p0 = f32[6] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[12] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates,
              ElementsAre(ElementsAre(1), ElementsAre(2), ElementsAre(4)));
}

TEST_F(TiledHloTest, ConcatenateStartingInLastOperandHasNoConstraints) {
  // Slice starts at offset 6 in the last operand p1 (size 8), so no operand
  // boundary is crossed (`size_gcd == 0`) and all candidate tile sizes remain
  // valid.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[6] parameter(0)
      p1 = f32[8] parameter(1)
      concat = f32[14] concatenate(p0, p1), dimensions={0}
      ROOT sliced = f32[8] slice(concat), slice={[6:14]}
    }
    ENTRY e {
      p0 = f32[6] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[8] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates, ElementsAre(ElementsAre(1), ElementsAre(2),
                                              ElementsAre(4), ElementsAre(8)));
}

TEST_F(TiledHloTest, ConcatenateWithNegativeBaseOffsetConstraints) {
  // Pad low = 2 gives base_offset = -2 and remaining_size = 8, so
  // gcd(2, 8) = 2.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[6] parameter(0)
      p1 = f32[8] parameter(1)
      concat = f32[14] concatenate(p0, p1), dimensions={0}
      c0 = f32[] constant(0)
      ROOT padded = f32[16] pad(concat, c0), padding=2_0
    }
    ENTRY e {
      p0 = f32[6] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[16] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates, ElementsAre(ElementsAre(1), ElementsAre(2)));
}

TEST_F(TiledHloTest, ConcatenateWithOutOfBoundsBaseOffsetFails) {
  // Pad low = -12 gives base_offset = 12, which is outside concat size 12.
  EXPECT_THAT(EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[4] parameter(0)
      p1 = f32[8] parameter(1)
      concat = f32[12] concatenate(p0, p1), dimensions={0}
      c0 = f32[] constant(0)
      ROOT padded = f32[4] pad(concat, c0), padding=-12_4
    }
    ENTRY e {
      p0 = f32[4] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[4] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("falls completely outside")));
}

TEST_F(TiledHloTest, ConcatenateWithReverseHasApproximateConstraints) {
  // Reverse produces a tile-size-dependent base_offset, so symbolic propagation
  // skips the constraint (leaving tile size 12 unfiltered until concrete
  // tiling).
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[4] parameter(0)
      p1 = f32[8] parameter(1)
      concat = f32[12] concatenate(p0, p1), dimensions={0}
      ROOT rev = f32[12] reverse(concat), dimensions={0}
    }
    ENTRY e {
      p0 = f32[4] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[12] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"));
  EXPECT_THAT(tilings.candidates, IsSupersetOf(tilings.accepted));
  EXPECT_NE(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates,
              ElementsAre(ElementsAre(1), ElementsAre(2), ElementsAre(4),
                          ElementsAre(8), ElementsAre(12)));
}

TEST_F(TiledHloTest, ConcatenateWithReshapeHasApproximateConstraints) {
  // Expanding reshape in backward propagation (`[12] -> [2, 6]`) prunes 4 and
  // 8 via its symbolic constraint, while concatenate's `tile_size_expr` depends
  // on tile ID `d_0` so symbolic propagation skips the concat constraint
  // (leaving invalid tile size 12 unfiltered until concrete tiling).
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[2,2] parameter(0)
      p1 = f32[2,4] parameter(1)
      concat = f32[2,6] concatenate(p0, p1), dimensions={1}
      ROOT reshaped = f32[12] reshape(concat)
    }
    ENTRY e {
      p0 = f32[2,2] parameter(0)
      p1 = f32[2,4] parameter(1)
      ROOT fusion = f32[12] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"));
  EXPECT_THAT(tilings.candidates, IsSupersetOf(tilings.accepted));
  EXPECT_NE(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates,
              ElementsAre(ElementsAre(1), ElementsAre(2), ElementsAre(12)));
}

TEST_F(TiledHloTest, ReshapeCollapse3DExactConstraints) {
  // Backward propagation through `reshape([24] -> [2, 3, 4])` is a 3D collapse.
  // Trailing size-1 dims (e.g. [2, 3, 1], [2, 1, 1]) are valid, while
  // sandwiched size-1 dims (e.g. [2, 1, 4]) are pruned.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[24] parameter(0)
      ROOT reshaped = f32[2,3,4] reshape(p0)
    }
    ENTRY e {
      p0 = f32[24] parameter(0)
      ROOT fusion = f32[2,3,4] fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates,
              ElementsAre(ElementsAre(1, 1, 1), ElementsAre(1, 1, 2),
                          ElementsAre(1, 1, 4), ElementsAre(1, 2, 1),
                          ElementsAre(1, 2, 4), ElementsAre(1, 3, 1),
                          ElementsAre(1, 3, 4), ElementsAre(2, 1, 1),
                          ElementsAre(2, 3, 1), ElementsAre(2, 3, 4)));
}

TEST_F(TiledHloTest, ReshapeExpand3DExactConstraints) {
  // Backward propagation through `reshape([2, 3, 4] -> [24])` is a 3D expand
  // with flat strides [12, 4, 1]: 8 and 16 are pruned.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[2,3,4] parameter(0)
      ROOT reshaped = f32[24] reshape(p0)
    }
    ENTRY e {
      p0 = f32[2,3,4] parameter(0)
      ROOT fusion = f32[24] fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates, ElementsAre(ElementsAre(1), ElementsAre(2),
                                              ElementsAre(4), ElementsAre(24)));
}

TEST_F(TiledHloTest, BitcastTrtReshapeExactConstraints) {
  // Bitcast from [3, 4]{0, 1} to [12]{0} decomposes as transpose([3, 4] ->
  // [4, 3]) followed by reshape([4, 3] -> [12]), pruning 2, 4, and 8.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[3,4]{0,1} parameter(0)
      ROOT bc = f32[12]{0} bitcast(p0)
    }
    ENTRY e {
      p0 = f32[3,4]{0,1} parameter(0)
      ROOT fusion = f32[12]{0} fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates, ElementsAre(ElementsAre(1), ElementsAre(12)));
}

TEST_F(TiledHloTest, ReshapeNestedCollapseThenExpandDoesNotFalselyReject) {
  // Backward: r2 is collapse [3, 4] -> [12], r1 is expand [12] -> [3, 4].
  // For tile [3, 1], r2 produces concrete stride 4 (strided expand in r1),
  // which is valid. Symbolic propagation must not falsely reject [3, 1].
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[3,4] parameter(0)
      r1 = f32[12] reshape(p0)
      e = f32[12] negate(r1)
      ROOT r2 = f32[3,4] reshape(e)
    }
    ENTRY e {
      p0 = f32[3,4] parameter(0)
      ROOT fusion = f32[3,4] fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.accepted, Contains(ElementsAre(3, 1)));
}

TEST_F(TiledHloTest, ReshapeNestedCollapseDoesNotFalselyReject) {
  // Backward: r2 is collapse [2, 3, 4] -> [2, 12], r1 is collapse [2, 12] ->
  // [24]. For tile [2, 3, 1], r2 produces concrete stride 4 on dim 1 of r1,
  // which is valid. Symbolic propagation must not falsely reject [2, 3, 1].
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[24] parameter(0)
      r1 = f32[2,12] reshape(p0)
      e = f32[2,12] negate(r1)
      ROOT r2 = f32[2,3,4] reshape(e)
    }
    ENTRY e {
      p0 = f32[24] parameter(0)
      ROOT fusion = f32[2,3,4] fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_THAT(tilings.candidates, IsSupersetOf(tilings.accepted));
  EXPECT_THAT(tilings.accepted, Contains(ElementsAre(2, 3, 1)));
}

TEST_F(TiledHloTest, ReshapeExpandBelowSmallSliceDoesNotFalselyReject) {
  // Slice of size 3 (< inner dim 4) allows tile size 3 (single tile [0, 2]
  // inside row 0), even though 4 % 3 != 0.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[3,4] parameter(0)
      r = f32[12] reshape(p0)
      ROOT s = f32[3] slice(r), slice={[0:3]}
    }
    ENTRY e {
      p0 = f32[3,4] parameter(0)
      ROOT fusion = f32[3] fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.accepted,
              ElementsAre(ElementsAre(1), ElementsAre(2), ElementsAre(3)));
}

TEST_F(TiledHloTest, ConcatenateOverReshapeExpandExactConstraints) {
  // Concatenate passes `tid_0 * ts_0 in [0, 11]` in `source_constraints` to
  // operand 0 (`reshape([2, 6] -> [12])`). Because that interval covers the
  // full reshape input `[0, 11]`, `AddExpandReshapeConstraint` still emits
  // its constraint and prunes tile size 4 (which concatenate alone allows).
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[2,6] parameter(0)
      r = f32[12] reshape(p0)
      p1 = f32[12] parameter(1)
      ROOT c = f32[24] concatenate(r, p1), dimensions={0}
    }
    ENTRY e {
      p0 = f32[2,6] parameter(0)
      p1 = f32[12] parameter(1)
      ROOT fusion = f32[24] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates, ElementsAre(ElementsAre(1), ElementsAre(2)));
}

TEST_F(TiledHloTest, ReshapeCollapseWithStridedInnermostDimExactConstraints) {
  // Slice with stride 2 on dim 1 of [3, 4] produces inner stride 2 on the
  // collapse [3, 4] -> [12]: tile size [3, 2] spans 2 * 2 == 4 (fully covered)
  // and must be accepted.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[12] parameter(0)
      r = f32[3,4] reshape(p0)
      ROOT s = f32[3,2] slice(r), slice={[0:3:1], [0:4:2]}
    }
    ENTRY e {
      p0 = f32[12] parameter(0)
      ROOT fusion = f32[3,2] fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.accepted, Contains(ElementsAre(3, 2)));
}

TEST_F(TiledHloTest, ConcatenateWithCollapseReshapeConstraints) {
  // Collapsing reshape in backward propagation (`[4, 4] -> [16]`) produces
  // `tile_size_expr = ts_0 * ts_1`, which `ConvertTileExprToTileSizeExpr` maps
  // to `v0 * v1`. Symbolic propagation adds `8 % (v0 * v1) == 0`, filtering out
  // `(4, 4)`, and `AddCollapseReshapeConstraint` prunes `(2, 2)` and `(4, 2)`
  // before concrete tiling, leaving `(2, 1)` and `(4, 1)` (strided collapses
  // filtered by concrete concatenate tiling).
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      concat = f32[16] concatenate(p0, p1), dimensions={0}
      ROOT reshaped = f32[4,4] reshape(concat)
    }
    ENTRY e {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      ROOT fusion = f32[4,4] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"));
  EXPECT_THAT(tilings.candidates, IsSupersetOf(tilings.accepted));
  EXPECT_THAT(
      tilings.candidates,
      ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2), ElementsAre(1, 4),
                  ElementsAre(2, 1), ElementsAre(2, 4), ElementsAre(4, 1)));
  EXPECT_THAT(tilings.accepted,
              ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2),
                          ElementsAre(1, 4), ElementsAre(2, 4)));
}

TEST_F(TiledHloTest, NestedConcatenateNonFirstOperandConstraints) {
  // Outer concat constrains tile size to divide 4 (size of p0). Inner concat
  // is operand 1 of outer concat, so it receives base_offset = -4 and
  // remaining_size = 6 - (-4) = 10, tightening the constraint to
  // gcd(4, 10) = 2.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[4] parameter(0)
      p1 = f32[6] parameter(1)
      p2 = f32[6] parameter(2)
      inner = f32[12] concatenate(p1, p2), dimensions={0}
      ROOT outer = f32[16] concatenate(p0, inner), dimensions={0}
    }
    ENTRY e {
      p0 = f32[4] parameter(0)
      p1 = f32[6] parameter(1)
      p2 = f32[6] parameter(2)
      ROOT fusion = f32[16] fusion(p0, p1, p2), kind=kCustom, calls=f
    })hlo"));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
  EXPECT_THAT(tilings.candidates, ElementsAre(ElementsAre(1), ElementsAre(2)));
}

TEST_F(TiledHloTest,
       ReduceWindowOverAllToAllSymbolicTilingDoesNotOverConstrain) {
  // reduce-window with window_size=1 and stride=2 produces stride=2 in symbolic
  // mode, which simplifies to stride=1 in concrete mode when tile_size=1.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[8,4] parameter(0)
      a2a = f32[8,4] all-to-all(p0), replica_groups={{0,1}}, dimensions={0}
      c0 = f32[] constant(0)
      ROOT rw = f32[4,4] reduce-window(a2a, c0),
        window={size=1x1 stride=2x1}, to_apply=add
    }
    ENTRY e {
      p0 = f32[8,4] parameter(0)
      ROOT fusion = f32[4,4] fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_THAT(
      tilings.accepted,
      ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2), ElementsAre(1, 4)));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
}

TEST_F(TiledHloTest,
       StridedSliceOverAllToAllSymbolicTilingDoesNotOverConstrain) {
  // A strided slice directly over all-to-all propagates stride=2 to the split
  // dimension; symbolic mode records `size == 1 || stride == 1`, and concrete
  // mode canonicalizes the stride to 1 when tile_size=1.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      p0 = f32[8,4] parameter(0)
      a2a = f32[8,4] all-to-all(p0), replica_groups={{0,1}}, dimensions={0}
      ROOT sl = f32[4,4] slice(a2a), slice={[0:8:2], [0:4]}
    }
    ENTRY e {
      p0 = f32[8,4] parameter(0)
      ROOT fusion = f32[4,4] fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_THAT(
      tilings.accepted,
      ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2), ElementsAre(1, 4)));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
}

TEST_F(TiledHloTest,
       ReduceWindowOverReduceScatterSymbolicTilingDoesNotOverConstrain) {
  // reduce-window with window_size=1 and stride=2 produces stride=2 in symbolic
  // mode, which simplifies to stride=1 in concrete mode when tile_size=1.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[8,4] parameter(0)
      rs = f32[8,4] reduce-scatter(p0),
        replica_groups={{0}}, dimensions={0}, to_apply=add
      c0 = f32[] constant(0)
      ROOT rw = f32[4,4] reduce-window(rs, c0),
        window={size=1x1 stride=2x1}, to_apply=add
    }
    ENTRY e {
      p0 = f32[8,4] parameter(0)
      ROOT fusion = f32[4,4] fusion(p0), kind=kCustom, calls=f
    })hlo"));
  EXPECT_THAT(
      tilings.accepted,
      ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2), ElementsAre(1, 4)));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
}

TEST_F(
    TiledHloTest,
    GatherWithStridedBatchDimOverAllToAllSymbolicTilingDoesNotOverConstrain) {
  // A strided slice over a gather's batch dimension produces stride=2 on the
  // gather indices in symbolic mode, while concrete mode normalizes the batch
  // stride to 1 when batch tile_size=1.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings, EvaluateTilings(R"hlo(
    HloModule m
    f {
      operand = f32[16,4] parameter(0)
      p1 = s32[8,1] parameter(1)
      indices = s32[8,1] all-to-all(p1), replica_groups={{0,1}}, dimensions={0}
      g = f32[8,4] gather(operand, indices),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,4}
      ROOT sl = f32[4,4] slice(g), slice={[0:8:2], [0:4]}
    }
    ENTRY e {
      p0 = f32[16,4] parameter(0)
      p1 = s32[8,1] parameter(1)
      ROOT fusion = f32[4,4] fusion(p0, p1), kind=kCustom, calls=f
    })hlo"));
  EXPECT_THAT(
      tilings.accepted,
      ElementsAre(ElementsAre(1, 1), ElementsAre(1, 2), ElementsAre(1, 4)));
  EXPECT_EQ(tilings.candidates, tilings.accepted);
}

TEST_F(TiledHloTest,
       VariadicAllGatherMultiUseOutputSymbolicTilingDoesNotOverConstrain) {
  // Output 0 of the variadic all-gather is reached via two paths (direct and
  // reversed along dim 1). Their symbolic tiles differ, but simplify to the
  // same concrete tile when dim 1 is tiled with full size 8.
  ASSERT_OK_AND_ASSIGN(ValidTilings tilings,
                       EvaluateTilings(kVariadicAllGatherMultiUseHlo));
  EXPECT_THAT(tilings.accepted,
              ElementsAre(ElementsAre(1, 8, 1, 1), ElementsAre(1, 8, 1, 2),
                          ElementsAre(1, 8, 1, 4), ElementsAre(2, 8, 1, 1),
                          ElementsAre(2, 8, 1, 2), ElementsAre(2, 8, 1, 4)));
  EXPECT_THAT(tilings.candidates, IsSupersetOf(tilings.accepted));
}

const TiledHloInstruction* FindTiledInstruction(
    absl::Span<const TiledHloInstruction* const> instructions,
    const HloInstruction* hlo) {
  for (const TiledHloInstruction* instr : instructions) {
    if (instr->hlo() == hlo) {
      return instr;
    }
    for (const TiledHloRegion& nested : instr->hlo_regions()) {
      if (const TiledHloInstruction* found =
              FindTiledInstruction(nested.instructions(), hlo)) {
        return found;
      }
    }
  }
  return nullptr;
}

TEST_F(TiledHloTest, GatherCreatesRegionForDataAndHoistsIndexInvariantBias) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    f {
      p0 = f32[64,200] parameter(0)
      bias = f32[64] parameter(1)
      indices = s32[16,1] parameter(2)
      tr = f32[200,64] transpose(p0), dimensions={1,0}
      bcast = f32[200,64] broadcast(bias), dimensions={1}
      add = f32[200,64] add(tr, bcast)
      ROOT g = f32[16,64] gather(add, indices),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
    }
    ENTRY e {
      p0 = f32[64,200] parameter(0)
      bias = f32[64] parameter(1)
      indices = s32[16,1] parameter(2)
      ROOT fusion = f32[16,64] fusion(p0, bias, indices), kind=kCustom, calls=f
    })hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 32}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
  tiled.SortInstructionsPostOrder();

  const TiledHloInstruction* gather_tiled = tiled.roots()[0];
  ASSERT_EQ(gather_tiled->hlo_regions().size(), 1);
  // `bias` and `indices` are in the root region; `p0` is inside gather's
  // region #0 and carries the index-tensor RTVar.
  bool found_bias_in_root = false;
  bool found_indices_in_root = false;
  for (const TiledHloInstruction* instr : tiled.instructions()) {
    if (instr->hlo() == fusion->operand(1)) {
      found_bias_in_root = true;
      EXPECT_FALSE(instr->tile().HasIndexTensorRTVars());
    } else if (instr->hlo() == fusion->operand(2)) {
      found_indices_in_root = true;
      EXPECT_FALSE(instr->tile().HasIndexTensorRTVars());
    }
    EXPECT_NE(instr->hlo(), fusion->operand(0));
  }
  EXPECT_TRUE(found_bias_in_root);
  EXPECT_TRUE(found_indices_in_root);

  const TiledHloInstruction* p0_tiled = FindTiledInstruction(
      gather_tiled->hlo_regions()[0].instructions(), fusion->operand(0));
  ASSERT_NE(p0_tiled, nullptr);
  EXPECT_TRUE(p0_tiled->tile().HasIndexTensorRTVars());
}

TEST_F(TiledHloTest, MultiIndexGatherCreatesRegionForScalarIndices) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    f {
      p0 = f32[16,8,32] parameter(0)
      bias = f32[8] parameter(1)
      indices = s32[2] parameter(2)
      bcast = f32[16,8,32] broadcast(bias), dimensions={1}
      add = f32[16,8,32] add(p0, bcast)
      ROOT g = f32[8,4] gather(add, indices),
        offset_dims={0,1}, collapsed_slice_dims={0}, start_index_map={0,2},
        index_vector_dim=0, slice_sizes={1,8,4}
    }
    ENTRY e {
      p0 = f32[16,8,32] parameter(0)
      bias = f32[8] parameter(1)
      indices = s32[2] parameter(2)
      ROOT fusion = f32[8,4] fusion(p0, bias, indices), kind=kCustom, calls=f
    })hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 2}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
  tiled.SortInstructionsPostOrder();
  EXPECT_THAT(tiled, MatchString(R"(
    Dimensions:
    0 type: parallel size: 8 tile size: 4 dim ID:0
      hlo: %g = f32[8,4]{1,0} gather(%add, %indices), offset_dims={0,1},
           collapsed_slice_dims={0}, start_index_map={0,2},
           index_vector_dim=0, slice_sizes={1,8,4}
    1 type: parallel size: 4 tile size: 2 dim ID:1
      hlo: %g = f32[8,4]{1,0} gather(%add, %indices), offset_dims={0,1},
           collapsed_slice_dims={0}, start_index_map={0,2},
           index_vector_dim=0, slice_sizes={1,8,4}
    Runtime variables:
    0 bounds: [0, 15] hlo: %indices = s32[2]{0} parameter(2)
    1 bounds: [0, 28] hlo: %indices = s32[2]{0} parameter(2)
    Root tiles:
    0 root tile: offsets [tid_0 * 4, tid_1 * 2] sizes [4, 2]
      strides [1, 1] upper bounds [8, 4]

    Tiled HLO:
      indices.1.tile_0 = parameter(2) offsets [0] sizes [2]
        strides [1] upper bounds [2]
      bias.1.tile_0 = parameter(1) offsets [tid_0 * 4] sizes [4]
        strides [1] upper bounds [8]
      g.tile_0 = gather(add.tile_0, indices.1.tile_0)
        offsets [tid_0 * 4, tid_1 * 2] sizes [4, 2]
        strides [1, 1] upper bounds [8, 4]
      region #0 {
        p0.1.tile_0 = parameter(0) offsets [rt_0, tid_0 * 4, rt_1 + tid_1 * 2]
          sizes [1, 4, 2] strides [1, 1, 1]
          upper bounds [rt_0 + 1, 8, rt_1 + 4]
        bcast.tile_0 = broadcast(bias.1.tile_0)
          offsets [rt_0, tid_0 * 4, rt_1 + tid_1 * 2] sizes [1, 4, 2]
          strides [1, 1, 1] upper bounds [rt_0 + 1, 8, rt_1 + 4]
        add.tile_0 = add(p0.1.tile_0, bcast.tile_0)
          offsets [rt_0, tid_0 * 4, rt_1 + tid_1 * 2] sizes [1, 4, 2]
          strides [1, 1, 1] upper bounds [rt_0 + 1, 8, rt_1 + 4]
      }
  )"));
  EXPECT_THAT(tiled.rt_symbol_to_tiled_hlo(), IsEmpty());
}

TEST_F(TiledHloTest, MultiIndexGatherCreatesRegionForBatchedIndices) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    f {
      p0 = f32[16,8,32] parameter(0)
      bias = f32[8] parameter(1)
      bias_rt1 = f32[32] parameter(2)
      indices = s32[8,2] parameter(3)
      bcast = f32[16,8,32] broadcast(bias), dimensions={1}
      bcast_rt1 = f32[16,8,32] broadcast(bias_rt1), dimensions={2}
      sum = f32[16,8,32] add(p0, bcast)
      add = f32[16,8,32] add(sum, bcast_rt1)
      ROOT g = f32[8,8,4] gather(add, indices),
        offset_dims={1,2}, collapsed_slice_dims={0}, start_index_map={0,2},
        index_vector_dim=1, slice_sizes={1,8,4}
    }
    ENTRY e {
      p0 = f32[16,8,32] parameter(0)
      bias = f32[8] parameter(1)
      bias_rt1 = f32[32] parameter(2)
      indices = s32[8,2] parameter(3)
      ROOT fusion = f32[8,8,4] fusion(p0, bias, bias_rt1, indices),
        kind=kCustom, calls=f
    })hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 4, 2}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
  tiled.SortInstructionsPostOrder();
  EXPECT_THAT(tiled, MatchString(R"(
    Dimensions:
    0 type: parallel size: 8 tile size: 4 dim ID:0
      hlo: %g = f32[8,8,4]{2,1,0} gather(%add, %indices), offset_dims={1,2},
           collapsed_slice_dims={0}, start_index_map={0,2},
           index_vector_dim=1, slice_sizes={1,8,4}
    1 type: parallel size: 8 tile size: 4 dim ID:1
      hlo: %g = f32[8,8,4]{2,1,0} gather(%add, %indices), offset_dims={1,2},
           collapsed_slice_dims={0}, start_index_map={0,2},
           index_vector_dim=1, slice_sizes={1,8,4}
    2 type: parallel size: 4 tile size: 2 dim ID:2
      hlo: %g = f32[8,8,4]{2,1,0} gather(%add, %indices), offset_dims={1,2},
           collapsed_slice_dims={0}, start_index_map={0,2},
           index_vector_dim=1, slice_sizes={1,8,4}
    Runtime variables:
    0 bounds: [0, 15] hlo: %indices = s32[8,2]{1,0} parameter(3)
    1 bounds: [0, 28] hlo: %indices = s32[8,2]{1,0} parameter(3)
    Root tiles:
    0 root tile: offsets [tid_0 * 4, tid_1 * 4, tid_2 * 2] sizes [4, 4, 2]
      strides [1, 1, 1] upper bounds [8, 8, 4]

    Tiled HLO:
      indices.1.tile_0 = parameter(3) offsets [tid_0 * 4, 0] sizes [4, 2]
        strides [1, 1] upper bounds [8, 2]
      bias.1.tile_0 = parameter(1) offsets [tid_1 * 4] sizes [4]
        strides [1] upper bounds [8]
      g.tile_0 = gather(add.tile_0, indices.1.tile_0)
        offsets [tid_0 * 4, tid_1 * 4, tid_2 * 2] sizes [4, 4, 2]
        strides [1, 1, 1] upper bounds [8, 8, 4]
      region #0 {
        p0.1.tile_0 = parameter(0) offsets [rt_0, tid_1 * 4, rt_1 + tid_2 * 2]
          sizes [1, 4, 2] strides [1, 1, 1]
          upper bounds [rt_0 + 1, 8, rt_1 + 4]
        bcast.tile_0 = broadcast(bias.1.tile_0)
          offsets [rt_0, tid_1 * 4, rt_1 + tid_2 * 2] sizes [1, 4, 2]
          strides [1, 1, 1] upper bounds [rt_0 + 1, 8, rt_1 + 4]
        sum.tile_0 = add(p0.1.tile_0, bcast.tile_0)
          offsets [rt_0, tid_1 * 4, rt_1 + tid_2 * 2] sizes [1, 4, 2]
          strides [1, 1, 1] upper bounds [rt_0 + 1, 8, rt_1 + 4]
        bias_rt1.1.tile_0 = parameter(2) offsets [rt_1 + tid_2 * 2] sizes [2]
          strides [1] upper bounds [rt_1 + 4]
        bcast_rt1.tile_0 = broadcast(bias_rt1.1.tile_0)
          offsets [rt_0, tid_1 * 4, rt_1 + tid_2 * 2] sizes [1, 4, 2]
          strides [1, 1, 1] upper bounds [rt_0 + 1, 8, rt_1 + 4]
        add.tile_0 = add(sum.tile_0, bcast_rt1.tile_0)
          offsets [rt_0, tid_1 * 4, rt_1 + tid_2 * 2] sizes [1, 4, 2]
          strides [1, 1, 1] upper bounds [rt_0 + 1, 8, rt_1 + 4]
      }
  )"));
  EXPECT_THAT(tiled.rt_symbol_to_tiled_hlo(), IsEmpty());
}

TEST_F(TiledHloTest, ChainedGatherNestsRegionsForInnerGatherAndSource) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    f {
      src = f32[200,64] parameter(0)
      idx_inner = s32[50,1] parameter(1)
      idx_outer = s32[16,1] parameter(2)
      g_inner = f32[50,64] gather(src, idx_inner),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
      ROOT g_outer = f32[16,64] gather(g_inner, idx_outer),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
    }
    ENTRY e {
      src = f32[200,64] parameter(0)
      idx_inner = s32[50,1] parameter(1)
      idx_outer = s32[16,1] parameter(2)
      ROOT fusion = f32[16,64] fusion(src, idx_inner, idx_outer), kind=kCustom,
        calls=f
    })hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 32}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
  tiled.SortInstructionsPostOrder();

  const TiledHloInstruction* g_outer = tiled.roots()[0];
  ASSERT_EQ(g_outer->hlo_regions().size(), 1);
  EXPECT_EQ(g_outer->operand(1)->hlo(), fusion->operand(2));
  EXPECT_FALSE(g_outer->operand(1)->tile().HasIndexTensorRTVars());

  const TiledHloInstruction* g_inner = g_outer->operand(0);
  ASSERT_EQ(g_inner->hlo_regions().size(), 1);
  EXPECT_EQ(g_inner->operand(1)->hlo(), fusion->operand(1));
  EXPECT_TRUE(g_inner->operand(1)->tile().HasIndexTensorRTVars());

  const TiledHloInstruction* src_tiled = g_inner->operand(0);
  EXPECT_EQ(src_tiled->hlo(), fusion->operand(0));
  EXPECT_TRUE(src_tiled->tile().HasIndexTensorRTVars());
}

TEST_F(TiledHloTest, ChainedGatherOnOffsetDimPropagatesBothRuntimeVars) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    f {
      src = f32[100,64] parameter(0)
      idx_inner = s32[50,1] parameter(1)
      idx_outer = s32[16,1] parameter(2)
      g_inner = f32[50,64] gather(src, idx_inner),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
      ROOT g_outer = f32[50,16] gather(g_inner, idx_outer),
        offset_dims={0}, collapsed_slice_dims={1}, start_index_map={1},
        index_vector_dim=1, slice_sizes={50,1}
    }
    ENTRY e {
      src = f32[100,64] parameter(0)
      idx_inner = s32[50,1] parameter(1)
      idx_outer = s32[16,1] parameter(2)
      ROOT fusion = f32[50,16] fusion(src, idx_inner, idx_outer), kind=kCustom,
        calls=f
    })hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({8, 4}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
  tiled.SortInstructionsPostOrder();

  const TiledHloInstruction* src_tiled =
      FindTiledInstruction(tiled.instructions(), fusion->operand(0));
  ASSERT_NE(src_tiled, nullptr);
  EXPECT_EQ(src_tiled->tile().GetIndexTensorRTVarIds().size(), 2);
}

TEST_F(TiledHloTest, GatherOperandNotHoistedAboveLoopIndexTensor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    f {
      src = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      g = f32[16,64] gather(src, indices),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
      c0 = f32[] constant(0)
      ROOT r = f32[64] reduce(g, c0), dimensions={0}, to_apply=add_fn
    }
    ENTRY e {
      src = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      ROOT fusion = f32[64] fusion(src, indices), kind=kCustom, calls=f
    })hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({32, 4}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  const TiledHloInstruction* reduce_tiled = tiled.roots()[0];
  ASSERT_EQ(reduce_tiled->hlo_regions().size(), 1);
  // `src` must stay nested inside gather's region (inside reduce's loop
  // region), not hoisted to the root region above `indices`.
  for (const TiledHloInstruction* instr : tiled.instructions()) {
    EXPECT_NE(instr->hlo(), fusion->operand(0));
  }
  const TiledHloInstruction* src_tiled = FindTiledInstruction(
      reduce_tiled->hlo_regions()[0].instructions(), fusion->operand(0));
  ASSERT_NE(src_tiled, nullptr);
  EXPECT_TRUE(src_tiled->tile().HasIndexTensorRTVars());
}

TEST_F(TiledHloTest, MultiUseGatherHasDistinctSourceRegions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    f {
      src = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      g = f32[16,64] gather(src, indices),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
      slice0 = f32[8,64] slice(g), slice={[0:8], [0:64]}
      slice1 = f32[8,64] slice(g), slice={[8:16], [0:64]}
      ROOT add = f32[8,64] add(slice0, slice1)
    }
    ENTRY e {
      src = f32[200,64] parameter(0)
      indices = s32[16,1] parameter(1)
      ROOT fusion = f32[8,64] fusion(src, indices), kind=kCustom, calls=f
    })hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      auto tiling_space,
      TilingSpace::Create(*fusion_adaptor, &symbolic_expr_context_));
  ASSERT_OK(tiling_space->AssignTileSizes({4, 32}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  const TiledHloInstruction* add_tiled = tiled.roots()[0];
  const TiledHloInstruction* g0 = add_tiled->operand(0)->operand(0);
  const TiledHloInstruction* g1 = add_tiled->operand(1)->operand(0);
  ASSERT_NE(g0->operand(1), g1->operand(1));
  EXPECT_NE(g0->operand(0), g1->operand(0));
  ASSERT_EQ(g0->hlo_regions().size(), 1);
  ASSERT_EQ(g1->hlo_regions().size(), 1);
}

TEST_F(TileAnalysisTestBase, GatherOfReduceWindowOfGatherProducesCombinedTile) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled, ParseAndTile(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    f {
      src = f32[100,64] parameter(0)
      idx_inner = s32[50,1] parameter(1)
      idx_outer = s32[16,1] parameter(2)
      init = f32[] constant(0)
      g_inner = f32[50,64] gather(src, idx_inner),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,64}
      rw = f32[48,62] reduce-window(g_inner, init), window={size=3x3},
        to_apply=add
      ROOT g_outer = f32[16,62] gather(rw, idx_outer),
        offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
        index_vector_dim=1, slice_sizes={1,62}
    }
    ENTRY e {
      src = f32[100,64] parameter(0)
      idx_inner = s32[50,1] parameter(1)
      idx_outer = s32[16,1] parameter(2)
      ROOT fusion = f32[16,62] fusion(src, idx_inner, idx_outer), kind=kCustom,
        calls=f
    })hlo",
                                                                     {4, 8}));
  const HloInstruction* fusion =
      module_->entry_computation()->root_instruction();

  const TiledHloInstruction* src_tiled =
      FindTiledInstruction(tiled.instructions(), fusion->operand(0));
  const TiledHloInstruction* idx_inner_tiled =
      FindTiledInstruction(tiled.instructions(), fusion->operand(1));
  ASSERT_NE(src_tiled, nullptr);
  EXPECT_TRUE(src_tiled->tile().HasWindowDims());
  EXPECT_TRUE(src_tiled->tile().HasIndexTensorRTVars());
  ASSERT_NE(idx_inner_tiled, nullptr);
  EXPECT_TRUE(idx_inner_tiled->tile().HasWindowDims());
  EXPECT_TRUE(idx_inner_tiled->tile().HasIndexTensorRTVars());
}

TEST_F(TileAnalysisTestBase, NestedReduceWindowProducesMultipleWindowDims) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled, ParseAndTile(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    f {
      src = f32[64,32] parameter(0)
      init = f32[] constant(0)
      rw1 = f32[62,32] reduce-window(src, init), window={size=3x1},
        to_apply=add
      ROOT rw2 = f32[60,30] reduce-window(rw1, init), window={size=3x3},
        to_apply=add
    }
    ENTRY e {
      src = f32[64,32] parameter(0)
      ROOT fusion = f32[60,30] fusion(src), kind=kCustom, calls=f
    })hlo",
                                                                     {4, 8}));
  const HloInstruction* fusion =
      module_->entry_computation()->root_instruction();

  const TiledHloInstruction* rw2 = tiled.roots()[0];
  ASSERT_EQ(rw2->hlo_regions().size(), 1);
  const TiledHloInstruction* rw1 = rw2->operand(0);
  ASSERT_EQ(rw1->hlo_regions().size(), 1);
  const TiledHloInstruction* src_tiled = rw1->operand(0);

  EXPECT_EQ(rw1->operand(1), rw2->operand(1));
  EXPECT_THAT(tiled.instructions(), ElementsAre(rw2->operand(1), rw2));
  EXPECT_THAT(rw2->hlo_regions()[0].instructions(), ElementsAre(rw1));
  EXPECT_THAT(rw1->hlo_regions()[0].instructions(), ElementsAre(src_tiled));

  EXPECT_EQ(src_tiled->hlo(), fusion->operand(0));
  EXPECT_THAT(src_tiled->tile(), MatchString(R"(
    (tid_0, tid_1, tid_2, tid_3, tid_4)
      -> offsets [tid_0 * 4 + tid_2 + tid_4, tid_1 * 8 + tid_3]
         sizes [4, 8]
         strides [1, 1]
         upper bounds [64, 32]
  )"));
}

TEST_F(TileAnalysisTestBase,
       SimplifiedScatterCreatesRegionForAllThreeOperands) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled,
                       ParseAndTile(R"hlo(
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
      ROOT s = f32[200,64] scatter(operand, indices, updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_fn
    }
    ENTRY e {
      arg0 = f32[200,64] parameter(0)
      arg1 = s32[16,1] parameter(1)
      arg2 = f32[16,1,64] parameter(2)
      ROOT fusion = f32[200,64] fusion(arg0, arg1, arg2), kind=kCustom, calls=f
    })hlo",
                                    {4, 1, 32}));
  EXPECT_THAT(RunFileCheck(tiled.ToString(), R"(
    CHECK:      Tiled HLO:
    CHECK-NEXT:   s.tile_0 = scatter(arg0.tile_0, arg1.tile_0, arg2.tile_0) offsets [rt_0, tid_2 * 32] sizes [1, 32] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NEXT:   region #0 {
    CHECK-NEXT:     arg0.tile_0 = parameter(0) offsets [rt_0, tid_2 * 32] sizes [1, 32] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NEXT:     arg1.tile_0 = parameter(1) offsets [tid_0 * 4, 0] sizes [4, 1] strides [1, 1] upper bounds [16, 1]
    CHECK-NEXT:     arg2.tile_0 = parameter(2) offsets [tid_0 * 4, 0, tid_2 * 32] sizes [4, 1, 32] strides [1, 1, 1] upper bounds [16, 1, 64]
    CHECK-NEXT:   }
    CHECK-NOT:    region #1
  )"),
              IsOkAndHolds(true));
}

TEST_F(TileAnalysisTestBase, VariadicScatterCreatesRegionForAllOperands) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled,
                       ParseAndTile(R"hlo(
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
    f {
      op0 = f32[200,64] parameter(0)
      op1 = s32[200,64] parameter(1)
      indices = s32[16,1] parameter(2)
      upd0 = f32[16,1,64] parameter(3)
      upd1 = s32[16,1,64] parameter(4)
      ROOT s = (f32[200,64], s32[200,64]) scatter(
          op0, op1, indices, upd0, upd1),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_pair
    }
    ENTRY e {
      arg0 = f32[200,64] parameter(0)
      arg1 = s32[200,64] parameter(1)
      arg2 = s32[16,1] parameter(2)
      arg3 = f32[16,1,64] parameter(3)
      arg4 = s32[16,1,64] parameter(4)
      ROOT fusion = (f32[200,64], s32[200,64]) fusion(
          arg0, arg1, arg2, arg3, arg4), kind=kCustom, calls=f
    })hlo",
                                    {4, 1, 32}));
  EXPECT_THAT(RunFileCheck(tiled.ToString(), R"(
    CHECK:      Tiled HLO:
    CHECK-NEXT:   s.tile_0 = scatter(arg0.tile_0, arg1.tile_0, arg2.tile_0, arg3.tile_0, arg4.tile_0)
    CHECK-NEXT:     #0 offsets [rt_0, tid_2 * 32] sizes [1, 32] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NEXT:     #1 offsets [rt_0, tid_2 * 32] sizes [1, 32] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NEXT:   region #0 {
    CHECK-NEXT:     arg0.tile_0 = parameter(0) offsets [rt_0, tid_2 * 32] sizes [1, 32] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NEXT:     arg1.tile_0 = parameter(1) offsets [rt_0, tid_2 * 32] sizes [1, 32] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NEXT:     arg2.tile_0 = parameter(2) offsets [tid_0 * 4, 0] sizes [4, 1] strides [1, 1] upper bounds [16, 1]
    CHECK-NEXT:     arg3.tile_0 = parameter(3) offsets [tid_0 * 4, 0, tid_2 * 32] sizes [4, 1, 32] strides [1, 1, 1] upper bounds [16, 1, 64]
    CHECK-NEXT:     arg4.tile_0 = parameter(4) offsets [tid_0 * 4, 0, tid_2 * 32] sizes [4, 1, 32] strides [1, 1, 1] upper bounds [16, 1, 64]
    CHECK-NEXT:   }
    CHECK-NOT:    region #1
  )"),
              IsOkAndHolds(true));
  EXPECT_THAT(tiled.roots()[0]->runtime_variables(),
              ElementsAre(tiled.roots()[0]->operand(2)));
}

TEST_F(TileAnalysisTestBase, ScatterKeepsOperandProducerInsideRegion) {
  ASSERT_OK_AND_ASSIGN(const TiledHloComputation tiled,
                       ParseAndTile(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[200,64] parameter(0)
      operand = f32[200,64] negate(p0)
      indices = s32[16,1] parameter(1)
      updates = f32[16,1,64] parameter(2)
      ROOT s = f32[200,64] scatter(operand, indices, updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_fn
    }
    ENTRY e {
      arg0 = f32[200,64] parameter(0)
      arg1 = s32[16,1] parameter(1)
      arg2 = f32[16,1,64] parameter(2)
      ROOT fusion = f32[200,64] fusion(arg0, arg1, arg2), kind=kCustom, calls=f
    })hlo",
                                    {4, 1, 32}));
  EXPECT_THAT(RunFileCheck(tiled.ToString(), R"(
    CHECK:      Tiled HLO:
    CHECK-NEXT:   s.tile_0 = scatter(operand.tile_0, arg1.tile_0, arg2.tile_0)
    CHECK-NEXT:   region #0 {
    CHECK-NEXT:     arg0.tile_0 = parameter(0) offsets [rt_0, tid_2 * 32] sizes [1, 32] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NEXT:     operand.tile_0 = negate(arg0.tile_0) offsets [rt_0, tid_2 * 32] sizes [1, 32] strides [1, 1] upper bounds [rt_0 + 1, 64]
    CHECK-NEXT:     arg1.tile_0 = parameter(1) offsets [tid_0 * 4, 0] sizes [4, 1] strides [1, 1] upper bounds [16, 1]
    CHECK-NEXT:     arg2.tile_0 = parameter(2) offsets [tid_0 * 4, 0, tid_2 * 32] sizes [4, 1, 32] strides [1, 1, 1] upper bounds [16, 1, 64]
    CHECK-NEXT:   }
    CHECK-NOT:    region #1
  )"),
              IsOkAndHolds(true));
}
}  // namespace
}  // namespace xla
