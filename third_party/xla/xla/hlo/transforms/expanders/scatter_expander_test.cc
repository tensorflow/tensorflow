/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/hlo/transforms/expanders/scatter_expander.h"

#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/literal.h"
#include "xla/shape_util.h"
#include "xla/types.h"

namespace xla {
namespace {

namespace op = xla::testing::opcode_matchers;

class ScatterExpanderTest : public HloHardwareIndependentTestBase {
 protected:
  // The HLO parser changes all no layout shapes from the input to have a
  // default layout. Clear the layout of the scatter operand for testing.
  void ClearInstructionLayout(HloModule* module, absl::string_view inst_name) {
    HloInstruction* inst = FindInstruction(module, inst_name);
    inst->mutable_shape()->clear_layout();
  }
};

TEST_F(ScatterExpanderTest, ScatterOperandWithoutLayout) {
  const char* kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      parameter0 = s32[] parameter(0)
      ROOT parameter1 = s32[] parameter(1)
    }

    ENTRY kernel_entry {
      operand = s32[5] iota(), iota_dimension=0
      indices = s32[1] parameter(0)
      update = s32[] constant(0)
      ROOT scatter = s32[5]{0} scatter(operand, indices, update),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=0,
        to_apply=scatter_computation
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ClearInstructionLayout(module.get(), "operand");
  ScatterExpander scatter_expander(ScatterExpander::kEliminateAllScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_TRUE(result);
}

TEST_F(ScatterExpanderTest, ScatterMultipleOperandsWithoutLayout) {
  const char* kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      p0 = s32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = s32[] parameter(2)
      p3 = f32[] parameter(3)
      ROOT tuple = tuple(p2, p3)
    }

    ENTRY kernel_entry {
      operand0 = s32[5] iota(), iota_dimension=0
      operand1 = f32[5] constant({2,4,6,8,10})
      indices = s32[1] parameter(0)
      update0 = s32[] constant(0)
      update1 = f32[] constant(1)
      ROOT scatter = (s32[5]{0}, f32[5]{0}) scatter(operand0, operand1, indices, update0, update1),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=0,
        to_apply=scatter_computation
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ClearInstructionLayout(module.get(), "operand0");
  ClearInstructionLayout(module.get(), "operand1");

  ScatterExpander scatter_expander(ScatterExpander::kEliminateAllScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_TRUE(result);
}

TEST_F(ScatterExpanderTest, EliminateSimpleScattersSkipsNontrivialScatter) {
  const char* kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      parameter0 = s32[] parameter(0)
      ROOT parameter1 = s32[] parameter(1)
    }

    ENTRY kernel_entry {
      operand = s32[3,3] parameter(0)
      indices = s32[2] parameter(1)
      updates = s32[2,3] parameter(2)
      ROOT scatter = s32[3,3] scatter(operand, indices, updates),
          to_apply=scatter_computation,
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ClearInstructionLayout(module.get(), "operand");

  ScatterExpander scatter_expander(ScatterExpander::kEliminateSimpleScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(ScatterExpanderTest, ScatterToLoopWithBatchDims) {
  const char* kModuleStr = R"(
HloModule TensorFlowScatter
  func {
    x = s32[] parameter(0)
    y = s32[] parameter(1)
    ROOT s = s32[] add(x,y)
  }

  ENTRY main {
  indices = s64[2,3,5]{2,1,0} parameter(0)
  update = s32[2,3,2,5]{3,2,1,0} parameter(1)
  z = s32[] constant(0)
  input = s32[5,3,2,2]{3,2,1,0} broadcast(z), dimensions={}
  ROOT  s = s32[5,3,2,2]{3,2,1,0} scatter(input, indices, update),
    update_window_dims={2},
    inserted_window_dims={1},
    scatter_dims_to_operand_dims={1},
    index_vector_dim=3,
    input_batching_dims={0,3},
    scatter_indices_batching_dims={2,0},
    to_apply=func
  })";

  // Verify the code that indexes into the operand.
  const std::string expected = R"(
  //CHECK: (s32[], s32[5,3,2,2], s64[30], s32[30,2])) -> (s32[], s32[5,3,2,2], s64[30], s32[30,2]) {
  //CHECK: %[[PARAM:.*]] = (s32[], s32[5,3,2,2], s64[30], s32[30,2]) parameter(0)
  //CHECK: %[[I:.*]] = s32[] get-tuple-element(%[[PARAM]]), index=0
  //CHECK: %[[CONSTANT1:.*]] = s32[] constant(1)
  //CHECK: %[[I_PLUS_1:.*]] = s32[] add(%[[I]], %[[CONSTANT1]])
  //CHECK: %[[OPERAND:.*]] = s32[5,3,2,2] get-tuple-element(%[[PARAM]]), index=1

  //CHECK: %[[CONSTANT0:.*]] = s64[] constant(0)
  //CHECK: %[[OPERAND_INDICES_LOWER_BOUND:.*]] = s64[4] broadcast(%[[CONSTANT0]])
  //CHECK: %[[CONVERT:.*]] = s64[] convert(%[[I]])
  //CHECK: %[[CONSTANT5:.*]] = s64[] constant(5)
  //CHECK: %[[REMAINDER:.*]] = s64[] remainder(%[[CONVERT]], %[[CONSTANT5]])
  //CHECK: %[[BD2:.*]] = s64[1] broadcast(%[[REMAINDER]])
  //CHECK: %[[START_INDICES:.*]] = s64[30] get-tuple-element(%[[PARAM]]), index=2
  //CHECK: %[[I_1D_1:.*]] = s32[1] broadcast(%[[I]])
  //CHECK: %[[START_INDICES_INDEX_RAW:.*]] = s32[1] slice(%[[I_1D_1]])
  //CHECK: %[[START_INDICES_INDEX:.*]] = s32[] reshape(%[[START_INDICES_INDEX_RAW]])
  //CHECK: %[[INDEX_VECTOR:.*]] = s64[1] dynamic-slice(%[[START_INDICES]], %[[START_INDICES_INDEX]])

  //CHECK: %[[SCATTER_INDEX:.*]] = s64[1] slice(%[[INDEX_VECTOR]])
  //CHECK: %[[CONSTANT0_2:.*]] = s64[1] constant({0})
  //CHECK: %[[BD_0_1:.*]] = s64[] divide(%[[CONVERT]], %[[CONSTANT5]])
  //CHECK: %[[CONSTANT3:.*]] = s64[] constant(3)
  //CHECK: %[[BD0_RAW:.*]] = s64[] divide(%[[BD_0_1]], %[[CONSTANT3]])
  //CHECK: %[[BD0:.*]] = s64[1] broadcast(%[[BD0_RAW]])
  //CHECK: %[[OPERAND_INDICES:.*]] = s64[4] concatenate(%[[BD2]], %[[SCATTER_INDEX]], %[[CONSTANT0_2]], %[[BD0]])
  //CHECK: %[[OPERAND_INDEX_D0_RAW:.*]] = s64[1] slice(%[[OPERAND_INDICES]]), slice={[0:1]}
  //CHECK: %[[OPERAND_INDEX_D0:.*]] = s64[] reshape(%[[OPERAND_INDEX_D0_RAW]])
  //CHECK: %[[OPERAND_INDEX_D1_RAW:.*]] = s64[1] slice(%[[OPERAND_INDICES]]), slice={[1:2]}
  //CHECK: %[[OPERAND_INDEX_D1:.*]] = s64[] reshape(%[[OPERAND_INDEX_D1_RAW]])
  //CHECK: %[[OPERAND_INDEX_D2_RAW:.*]] = s64[1] slice(%[[OPERAND_INDICES]]), slice={[2:3]}
  //CHECK: %[[OPERAND_INDEX_D2:.*]] = s64[] reshape(%[[OPERAND_INDEX_D2_RAW]])
  //CHECK: %[[OPERAND_INDEX_D3_RAW:.*]] = s64[1] slice(%[[OPERAND_INDICES]]), slice={[3:4]}
  //CHECK: %[[OPERAND_INDEX_D3:.*]] = s64[] reshape(%[[OPERAND_INDEX_D3_RAW]])
  //CHECK: %{{.*}} = s32[1,1,2,1] dynamic-slice(%[[OPERAND]], %[[OPERAND_INDEX_D0]], %[[OPERAND_INDEX_D1]], %[[OPERAND_INDEX_D2]], %[[OPERAND_INDEX_D3]])
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ScatterExpander scatter_expander(ScatterExpander::kEliminateAllScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_TRUE(result);

  std::vector<HloInstruction*> while_instructions =
      FindInstructions(module.get(), HloOpcode::kWhile);
  EXPECT_EQ(while_instructions.size(), 1);
  HloComputation* while_body = while_instructions[0]->while_body();
  EXPECT_TRUE(
      *RunFileCheck(while_body->ToString(
                        HloPrintOptions{}.set_include_layout_in_shapes(false)),
                    expected));
}

TEST_F(ScatterExpanderTest,
       EliminateSimpleMultioutpuScattersSkipsNontrivialScatter) {
  const char* kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      p0 = s32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = s32[] parameter(2)
      p3 = f32[] parameter(3)
      ROOT tuple = tuple(p2, p3)
    }

    ENTRY kernel_entry {
      operand0 = s32[3,3] parameter(0)
      operand1 = bf16[3,3] parameter(1)
      indices = s32[2] parameter(2)
      update0 = s32[2,3] parameter(3)
      update1 = bf16[2,3] parameter(4)
      ROOT scatter = (s32[3,3], bf16[3,3]) scatter(operand0, operand1, indices, update0, update1),
          to_apply=scatter_computation,
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ClearInstructionLayout(module.get(), "operand0");
  ClearInstructionLayout(module.get(), "operand1");

  ScatterExpander scatter_expander(ScatterExpander::kEliminateSimpleScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(ScatterExpanderTest, IndexValidityBoundIsClampedToIndexType) {
  // The bound 299 does not fit into u8 and must be clamped to 255, not
  // wrapped to 43; the check stays in u8.
  const char* kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      parameter0 = s32[] parameter(0)
      parameter1 = s32[] parameter(1)
      ROOT add = s32[] add(parameter0, parameter1)
    }

    ENTRY kernel_entry {
      operand = s32[300] parameter(0)
      indices = u8[1,1] parameter(1)
      updates = s32[1] parameter(2)
      ROOT scatter = s32[300] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  RunAndFilecheckHloRewrite(
      kModuleStr, ScatterExpander(ScatterExpander::kEliminateSimpleScatters),
      R"(
    // CHECK: %[[BOUND:.*]] = u8[1]{0} constant({255})
    // CHECK: pred[1]{0} compare(%[[BOUND]], %{{.*}}), direction=GE
  )");
}

TEST_F(ScatterExpanderTest, EliminateSimpleScattersRewritesTrivialScatter) {
  const char* kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      parameter0 = s32[] parameter(0)
      ROOT parameter1 = s32[] parameter(1)
    }

    ENTRY kernel_entry {
      operand = s32[5] iota(), iota_dimension=0
      indices = s32[1] parameter(0)
      update = s32[] constant(0)
      ROOT scatter = s32[5]{0} scatter(operand, indices, update),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=0,
        to_apply=scatter_computation
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ClearInstructionLayout(module.get(), "operand");

  ScatterExpander scatter_expander(ScatterExpander::kEliminateSimpleScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_TRUE(result);
}

TEST_F(ScatterExpanderTest,
       EliminateSimpleMultioutputScattersRewritesTrivialScatter) {
  const char* kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      p0 = s32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = s32[] parameter(2)
      p3 = f32[] parameter(3)
      ROOT tuple = tuple(p2, p3)
    }

    ENTRY kernel_entry {
      operand0 = s32[5] iota(), iota_dimension=0
      operand1 = f32[5] iota(), iota_dimension=0
      indices = s32[1] parameter(0)
      update0 = s32[] constant(0)
      update1 = f32[] constant(0)
      ROOT scatter = (s32[5]{0}, f32[5]{0}) scatter(operand0, operand1, indices, update0, update1),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=0,
        to_apply=scatter_computation
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ClearInstructionLayout(module.get(), "operand0");
  ClearInstructionLayout(module.get(), "operand1");

  ScatterExpander scatter_expander(ScatterExpander::kEliminateSimpleScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_TRUE(result);
}

TEST_F(ScatterExpanderTest, DoNotEliminateScatterWithAssociativeCombiner) {
  const char* const kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      arg1.173 = s32[] parameter(1)
      arg0.172 = s32[] parameter(0)
      ROOT add.48 = s32[] add(arg0.172, arg1.173)
    }

    ENTRY fused_computation {
      bitcast.2335 = s32[1,4096] parameter(0)
      pad.96 = s32[4096,2] parameter(1)
     bitcast.2748 = s32[4096,1,1] parameter(2)
      ROOT scatter.48 = s32[1,4096] scatter(bitcast.2335, pad.96, bitcast.2748),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0,1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ScatterExpander scatter_expander(
      ScatterExpander::kEliminateIndeterministicScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(ScatterExpanderTest, EliminateScatterWithNonAssociativeCombiner) {
  const char* const kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY fused_computation {
      bitcast.2335 = f32[1,4096] parameter(0)
      pad.96 = s32[4096,2] parameter(1)
     bitcast.2748 = f32[4096,1,1] parameter(2)
      ROOT scatter.48 = f32[1,4096] scatter(bitcast.2335, pad.96, bitcast.2748),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0,1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ScatterExpander scatter_expander(
      ScatterExpander::kEliminateIndeterministicScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_TRUE(result);
}

TEST_F(ScatterExpanderTest, DoNotEliminateScatterWithAssociativeFp32Combiner) {
  const char* const kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT max.48 = f32[] maximum(arg0.172, arg1.173)
    }

    ENTRY fused_computation {
      bitcast.2335 = f32[1,4096] parameter(0)
      pad.96 = s32[4096,2] parameter(1)
     bitcast.2748 = f32[4096,1,1] parameter(2)
      ROOT scatter.48 = f32[1,4096] scatter(bitcast.2335, pad.96, bitcast.2748),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0,1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ScatterExpander scatter_expander(
      ScatterExpander::kEliminateIndeterministicScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(ScatterExpanderTest,
       IndeterministicScatterChecksCombinerOperandsBitwisePredAndSubtract) {
  auto eliminates = [&](absl::string_view type,
                        absl::string_view root_expr) -> absl::StatusOr<bool> {
    const std::string hlo = absl::Substitute(
        R"hlo(
      HloModule scatter_expander
      combiner {
        p0 = $0[] parameter(0)
        p1 = $0[] parameter(1)
        ROOT r = $0[] $1
      }
      ENTRY main {
        op = $0[8] parameter(0)
        idx = s32[4,1] parameter(1)
        upd = $0[4] parameter(2)
        ROOT s = $0[8] scatter(op, idx, upd),
          update_window_dims={}, inserted_window_dims={0},
          scatter_dims_to_operand_dims={0}, index_vector_dim=1,
          to_apply=combiner
      })hlo",
        type, root_expr);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    ScatterExpander expander(
        ScatterExpander::kEliminateIndeterministicScatters);
    return RunHloPass(&expander, module.get());
  };

  // Overwrite `add(p1, p1)`, swapped `subtract(p1, p0)`, and complex
  // `minimum`/`maximum` are order dependent.
  EXPECT_THAT(eliminates("s32", "add(p1, p1)"),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(eliminates("s32", "subtract(p1, p0)"),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(eliminates("c64", "maximum(p0, p1)"),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(eliminates("c128", "minimum(p0, p1)"),
              absl_testing::IsOkAndHolds(true));
  // Integer `and`, integer `subtract(p0, p1)`, and `pred` bitwise ops are
  // deterministic (including commuted operands on commutative ops).
  EXPECT_THAT(eliminates("s32", "and(p1, p0)"),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(eliminates("s32", "subtract(p0, p1)"),
              absl_testing::IsOkAndHolds(false));
  for (absl::string_view op : {"and(p0, p1)", "or(p1, p0)", "xor(p0, p1)"}) {
    EXPECT_THAT(eliminates("pred", op), absl_testing::IsOkAndHolds(false))
        << op;
  }
}

TEST_F(ScatterExpanderTest, ExtraFilterRestrictsExpansion) {
  const char* const kModuleStr = R"(
    HloModule scatter_expander

    scatter_computation {
      parameter0 = s32[] parameter(0)
      ROOT parameter1 = s32[] parameter(1)
    }

    ENTRY kernel_entry {
      operand = s32[5] parameter(0)
      indices = s32[2,1] parameter(1)
      updates = s32[2] parameter(2)
      expanded = s32[5] scatter(operand, indices, updates),
        to_apply=scatter_computation, update_window_dims={},
        inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
        index_vector_dim=1
      kept = s32[5] scatter(operand, indices, updates),
        to_apply=scatter_computation, update_window_dims={},
        inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
        index_vector_dim=1
      ROOT tuple = (s32[5], s32[5]) tuple(expanded, kept)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ScatterExpander scatter_expander(ScatterExpander::kEliminateAllScatters,
                                   [](const HloInstruction* instruction) {
                                     return instruction->name() == "expanded";
                                   });
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_TRUE(result);

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root->operand(0), op::GetTupleElement(op::While()));
  EXPECT_THAT(root->operand(1), op::Scatter());
}

TEST_F(ScatterExpanderTest,
       EliminateEmbeddedScattersIncludesNestedControlFlow) {
  const char* const kModuleStr = R"(
    HloModule scatter_expander

    overwrite {
      parameter0 = s32[] parameter(0)
      ROOT parameter1 = s32[] parameter(1)
    }

    loop_cond {
      state = (s32[], s32[5]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      two = s32[] constant(2)
      ROOT cmp = pred[] compare(i, two), direction=LT
    }

    embedded_loop_body {
      state = (s32[], s32[5]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      buf = s32[5] get-tuple-element(state), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      indices = s32[1,1] constant({{0}})
      updates = s32[1] constant({9})
      next_buf = s32[5] scatter(buf, indices, updates),
        to_apply=overwrite, update_window_dims={},
        inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
        index_vector_dim=1
      ROOT next = (s32[], s32[5]) tuple(next_i, next_buf)
    }

    comparator {
      a = s32[] parameter(0)
      b = s32[] parameter(1)
      zero = s32[] constant(0)
      buf = s32[5] broadcast(a), dimensions={}
      indices = s32[1,1] constant({{1}})
      updates = s32[1] broadcast(b), dimensions={}
      direct = s32[5] scatter(buf, indices, updates),
        to_apply=overwrite, update_window_dims={},
        inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
        index_vector_dim=1
      init = (s32[], s32[5]) tuple(zero, direct)
      loop = (s32[], s32[5]) while(init),
        condition=loop_cond, body=embedded_loop_body
      out = s32[5] get-tuple-element(loop), index=1
      sl0 = s32[1] slice(out), slice={[0:1]}
      sl1 = s32[1] slice(out), slice={[1:2]}
      v0 = s32[] reshape(sl0)
      v1 = s32[] reshape(sl1)
      ROOT lt = pred[] compare(v0, v1), direction=LT
    }

    ENTRY main {
      operand = s32[5] parameter(0)
      indices = s32[2,1] parameter(1)
      updates = s32[2] parameter(2)
      entry_scatter = s32[5] scatter(operand, indices, updates),
        to_apply=overwrite, update_window_dims={},
        inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
        index_vector_dim=1
      ROOT sorted = s32[5] sort(entry_scatter), dimensions={0},
        to_apply=comparator
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ScatterExpander scatter_expander(ScatterExpander::kEliminateEmbeddedScatters);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&scatter_expander, module.get()));
  EXPECT_TRUE(result);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Sort(op::Scatter()));
  for (const char* name : {"comparator", "embedded_loop_body"}) {
    for (const HloInstruction* inst :
         module->GetComputationWithName(name)->instructions()) {
      EXPECT_NE(inst->opcode(), HloOpcode::kScatter)
          << "Unexpected scatter in " << name << ": " << inst->ToString();
    }
  }
}

}  // namespace
}  // namespace xla
