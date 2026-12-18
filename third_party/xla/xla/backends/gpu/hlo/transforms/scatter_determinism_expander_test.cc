/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/scatter_determinism_expander.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/test.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/shape_util.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

class ScatterDeterminismExpanderTest
    : public HloTestBase,
      public ::testing::WithParamInterface<PrimitiveType> {
 protected:
  absl::StatusOr<bool> RunScatterDeterminismExpander(HloModule* module) {
    ScatterDeterminismExpander scatter_determinism_expander;
    ABSL_ASSIGN_OR_RETURN(bool result,
                     RunHloPass(&scatter_determinism_expander, module));

    // Check that expander pass didn't introduce zero element arrays.
    for (HloComputation* comp : module->computations()) {
      for (HloInstruction* instruction : comp->instructions()) {
        if (ShapeUtil::IsZeroElementArray(instruction->shape())) {
          return absl::InternalError(
              "Zero element array found in HLO module: " + module->ToString());
        }
      }
    }

    return result;
  }
};

TEST_F(ScatterDeterminismExpanderTest,
       DoNotEliminateScatterWithAssociativeCombiner) {
  const char* const kModuleStr = R"(
    HloModule scatter_determinism_expander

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

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_FALSE(result);
}

TEST_P(ScatterDeterminismExpanderTest,
       EliminateScatterWithNonAssociativeCombiner) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY fused_computation {
      bitcast.2335 = f32[4096] parameter(0)
      pad.96 = $0[4096,1] parameter(1)
     bitcast.2748 = f32[4096] parameter(2)
      ROOT scatter.48 = f32[4096] scatter(bitcast.2335, pad.96, bitcast.2748),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_TRUE(result);
}

TEST_P(ScatterDeterminismExpanderTest,
       EliminateNonScalarScatterWithNonAssociativeCombiner) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinisic_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY fused_computation {
      bitcast.2335 = f32[1,4096] parameter(0)
      pad.96 = $0[4096,2] parameter(1)
     bitcast.2748 = f32[4096,1,1] parameter(2)
      ROOT scatter.48 = f32[1,4096] scatter(bitcast.2335, pad.96, bitcast.2748),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0,1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_TRUE(result);
}

TEST_F(ScatterDeterminismExpanderTest,
       DoNotEliminateScatterWithAssociativeFp32Combiner) {
  const char* const kModuleStr = R"(
    HloModule scatter_determinism_expander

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

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_FALSE(result);
}

TEST_F(ScatterDeterminismExpanderTest, DoNotEliminateScatterWithOneUpdate) {
  const char* const kModuleStr = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[1] constant({0})
      indices = s32[1,1] constant({{1}})
      updates = f32[1] constant({2})
      ROOT scatter.48 = f32[1] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_FALSE(result);
}

TEST_P(ScatterDeterminismExpanderTest, ScalarScatterAddCorrectnessTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[4] constant({0, 0, 0, 0})
      indices = $0[7,1] constant({{0}, {1}, {2}, {3}, {1}, {1}, {2}})
      updates = f32[7] constant({2, 1, 5, 3, 8, 7, 9})
      ROOT scatter.48 = f32[4] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScalarScatterAddOutOfBoundCorrectnessTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[4] constant({0, 0, 0, 0})
      indices = $0[7,1] constant({{0}, {1}, {5}, {4}, {1}, {1}, {2}})
      updates = f32[7] constant({2, 1, 5, 3, 8, 7, 9})
      ROOT scatter.48 = f32[4] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexCorrectnessTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3] constant({{0, 0, 0}, {0, 0, 0}, {0, 0, 0}})
      indices = $0[3, 2] constant({{0, 0}, {1, 1}, {2,2}})
      updates = f32[3] constant({2, 1, 3})
      ROOT scatter.48 = f32[3,3] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0, 1},
        scatter_dims_to_operand_dims={0, 1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarUpdateCorrectnessTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[4] constant({0, 0, 0, 0})
      indices = $0[3, 1] constant({{1}, {2}, {3}})
      updates = f32[3, 2] constant({{1, 2}, {4, 7}, {10, 13}})
      ROOT scatter.48 = f32[4] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  LOG(ERROR) << "module after pass: " << module->ToString();

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithImplicitInsertedDimensions) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[2, 4] constant({{0, 0, 0, 0}, {0, 0, 0, 0}})
      indices = $0[3] constant({0, 3, 9})
      updates = f32[3] constant({1, 2, 3})
      ROOT scatter.48 = f32[2, 4] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0, 1},
        scatter_dims_to_operand_dims={1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarUpdateAndImplicitInsertedDimensions) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[2, 4] constant({{0, 0, 0, 0}, {0, 0, 0, 0}})
      indices = $0[3] constant({1, 2, 3})
      updates = f32[3, 2] constant({{1, 2}, {3, 4}, {5, 6}})
      ROOT scatter.48 = f32[2, 4] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexOutOfBoundCorrectnessTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[2, 4] constant({{0, 0, 0, 0}, {0, 0, 0, 0}})
      indices = $0[5, 2] constant({{0, 0}, {0, 4}, {1, 0}, {1, 4}, {1, -4}})
      updates = f32[5] constant({1, 2, 3, 4, 5})
      ROOT scatter.48 = f32[2, 4] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0, 1},
        scatter_dims_to_operand_dims={0, 1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarUpdateAndImplicitDimensionsOutOfBoundTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[2, 4] constant({{0, 0, 0, 0}, {0, 0, 0, 0}})
      indices = $0[3] constant({0, 4, -1})
      updates = f32[3, 2] constant({{1, 2}, {10, 20}, {100, 200}})
      ROOT scatter.48 = f32[2, 4] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={1},
        scatter_dims_to_operand_dims={1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexAndUpdateCorrectness2DTest1) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3] constant({{0, 0, 0}, {0, 0, 0}, {0, 0, 0}})
      indices = $0[4, 2] constant({{0, 0}, {0, 1}, {1, 1}, {1, 2}})
      updates = f32[4, 2] constant({{1, 2}, {4, 7}, {10, 13}, {21, 27}})
      ROOT scatter.48 = f32[3, 3] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={1, 0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexAndUpdateCorrectness2DTest2) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3] constant({{0, 0, 0}, {0, 0, 0}, {0, 0, 0}})
      indices = $0[4, 2] constant({{0, 0}, {0, 1}, {1, 1}, {1, 2}})
      updates = f32[4, 2] constant({{1, 2}, {4, 7}, {10, 13}, {21, 27}})
      ROOT scatter.48 = f32[3, 3] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={1},
        scatter_dims_to_operand_dims={1, 0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexAndUpdateCorrectness2DTest3) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3] constant({{0, 0, 0}, {0, 0, 0}, {0, 0, 0}})
      indices = $0[4, 2] constant({{0, 0}, {0, 1}, {1, 1}, {1, 2}})
      updates = f32[4, 2] constant({{1, 2}, {4, 7}, {10, 13}, {21, 27}})
      ROOT scatter.48 = f32[3, 3] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0, 1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexAndUpdateCorrectness2DTest4) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3] constant({{0, 0, 0}, {0, 0, 0}, {0, 0, 0}})
      indices = $0[4, 2] constant({{0, 0}, {0, 1}, {1, 1}, {1, 2}})
      updates = f32[4, 2] constant({{1, 2}, {4, 7}, {10, 13}, {21, 27}})
      ROOT scatter.48 = f32[3, 3] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={1},
        scatter_dims_to_operand_dims={0, 1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexAndUpdateCorrectness3DTest1) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3, 3] constant({{{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}},
                                       {{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}},
                                       {{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}}})
      indices = $0[4, 2] constant({{0, 0}, {0, 1}, {1, 1}, {1, 2}})
      updates = f32[4, 2] constant({{1, 2}, {4, 7}, {10, 13}, {21, 27}})
      ROOT scatter.48 = f32[3, 3, 3] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={1, 2},
        scatter_dims_to_operand_dims={2, 0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexAndUpdateCorrectness3DTest2) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3, 3] constant({{{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}},
                                       {{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}},
                                       {{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}}})
      indices = $0[4, 2] constant({{0, 0}, {0, 1}, {1, 1}, {1, 2}})
      updates = f32[4, 2] constant({{1, 2}, {4, 7}, {10, 13}, {21, 27}})
      ROOT scatter.48 = f32[3, 3, 3] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={1, 2},
        scatter_dims_to_operand_dims={2, 1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexAndUpdateCorrectness3DTest3) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3, 3] constant({{{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}},
                                       {{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}},
                                       {{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}}})
      indices = $0[2, 2] constant({{0, 0}, {1, 1}})
      updates = f32[2, 2, 2] constant({{{1, 2}, {4, 7}}, {{10, 13}, {21, 27}}})
      ROOT scatter.48 = f32[3, 3, 3] scatter(operand, indices, updates),
        update_window_dims={1, 2}, inserted_window_dims={1},
        scatter_dims_to_operand_dims={2, 0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest,
       ScatterAddWithNonScalarIndexAndUpdateCorrectness3DTest4) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3, 3] constant({{{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}},
                                       {{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}},
                                       {{0, 0, 0},
                                        {0, 0, 0},
                                        {0, 0, 0}}})
      indices = $0[2, 2] constant({{0, 0}, {1, 1}})
      updates = f32[2, 2, 2] constant({{{1, 2}, {4, 7}}, {{10, 13}, {21, 27}}})
      ROOT scatter.48 = f32[3, 3, 3] scatter(operand, indices, updates),
        update_window_dims={1, 2}, inserted_window_dims={2},
        scatter_dims_to_operand_dims={0, 1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal expected_literal,
                       Execute(std::move(cloned_module), {}));
  auto expected_result = expected_literal.data<float>();

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  ASSERT_OK_AND_ASSIGN(Literal result_literal, Execute(std::move(module), {}));

  auto result_data = result_literal.data<float>();
  std::vector<float> actual_result(result_data.begin(), result_data.end());

  EXPECT_EQ(actual_result, expected_result);
}

TEST_P(ScatterDeterminismExpanderTest, ComplicatedMultiDimensionalScatterTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
  HloModule scatter_determinism_expander

    scatter_computation {
      arg0 = f32[] parameter(0)
      arg1 = f32[] parameter(1)
      ROOT add.48 = f32[] add(arg0, arg1)
    }

    ENTRY fused_computation {
      p0 = f32[1,1,3072,3]{3,2,1,0} parameter(0)
      p1 = $0[1,1,128,2,3]{4,3,2,1,0} parameter(1)
      p2 = f32[1,1,128,2,3]{4,3,2,1,0} parameter(2)
      ROOT scatter.50 = f32[1,1,3072,3]{3,2,1,0} scatter(p0, p1, p2), update_window_dims={4}, inserted_window_dims={0,1,2}, scatter_dims_to_operand_dims={0,1,2}, index_vector_dim=4, to_apply=scatter_computation
    }
  )";
  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_TRUE(result);
}

TEST_P(ScatterDeterminismExpanderTest, ScatterAddHloVerificationTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[2] constant({0, 0})
      indices = $0[2,1] constant({{1}, {1}})
      updates = f32[2] constant({2, 1})
      ROOT scatter.48 = f32[2] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=scatter_computation
  })";

  const char* const kExpectedPatternTemplate = R"(
    CHECK: ENTRY %scatter_add_computation () -> f32[2] {
    CHECK-DAG:   %[[INDICES:.*]] = $0[2,1]{1,0} constant({ {1}, {1} })
    CHECK-DAG:   %[[RESHAPE:.*]] = $0[2]{0} reshape(%[[INDICES]])
    CHECK-DAG:   %[[IOTA:.*]] = $0[2]{0} iota(), iota_dimension=0
    CHECK-DAG:   %[[OPERAND:.*]] = f32[2]{0} constant({0, 0})
    CHECK-DAG:   %[[RESHAPE1:.*]] = $0[2]{0} reshape(%[[INDICES]])
    CHECK-DAG:   %[[RESHAPE2:.*]] = $0[2,1]{1,0} reshape(%[[RESHAPE1]])
    CHECK-DAG:   %[[RESHAPE4:.*]] = $0[2]{0} reshape(%[[RESHAPE2]])
    CHECK-DAG:   %[[UPDATES:.*]] = f32[2]{0} constant({2, 1})
    CHECK-DAG:   %[[TRANSPOSE:.*]] = f32[2]{0} transpose(%[[UPDATES]]), dimensions={0}
    CHECK-DAG:   %[[RESHAPE3:.*]] = f32[2]{0} reshape(%[[TRANSPOSE]])
    CHECK-DAG:   %[[SORT:.*]] = ($0[2]{0}, f32[2]{0}) sort(%[[RESHAPE4]], %[[RESHAPE3]]), dimensions={0}, to_apply=%sorting_computation
    CHECK-DAG:   %[[GET_TUPLE_ELEMENT:.*]] = $0[2]{0} get-tuple-element(%[[SORT]]), index=0
    CHECK-DAG:   %[[SLICE2:.*]] = $0[1]{0} slice(%[[GET_TUPLE_ELEMENT]]), slice={[0:1]}
    CHECK-DAG:   %[[SLICE3:.*]] = $0[1]{0} slice(%[[GET_TUPLE_ELEMENT]]), slice={[1:2]}
    CHECK-DAG:   %[[COMPARE2:.*]] = pred[1]{0} compare(%[[SLICE2]], %[[SLICE3]]), direction=NE
    CHECK-DAG:   %[[CONSTANT3:.*]] = pred[] constant(true)
    CHECK-DAG:   %[[BROADCAST2:.*]] = pred[1]{0} broadcast(%[[CONSTANT3]]), dimensions={}
    CHECK-DAG:   %[[CONCATENATE2:.*]] = pred[2]{0} concatenate(%[[COMPARE2]], %[[BROADCAST2]]), dimensions={0}
    CHECK-DAG:   %[[BROADCAST3:.*]] = pred[2,1]{1,0} broadcast(%[[CONCATENATE2]]), dimensions={0}
    CHECK-DAG:   %[[RESHAPE5:.*]] = $0[2,1]{1,0} reshape(%[[GET_TUPLE_ELEMENT]])
    CHECK-DAG:   %[[CONSTANT:.*]] = $0[1]{0} constant({2})
    CHECK-DAG:   %[[BROADCAST0:.*]] = $0[2,1]{1,0} broadcast(%[[CONSTANT]]), dimensions={1}
    CHECK-DAG:   %[[SELECT1:.*]] = $0[2,1]{1,0} select(%[[BROADCAST3]], %[[RESHAPE5]], %[[BROADCAST0]])
    CHECK-DAG:   %[[CONSTANT2:.*]] = $0[] constant(2)
    CHECK-DAG:   %[[BROADCAST1:.*]] = $0[1]{0} broadcast(%[[CONSTANT2]]), dimensions={}
    CHECK-DAG:   %[[SLICE1:.*]] = $0[1]{0} slice(%[[GET_TUPLE_ELEMENT]]), slice={[0:1]}
    CHECK-DAG:   %[[CONCATENATE1:.*]] = $0[2]{0} concatenate(%[[BROADCAST1]], %[[SLICE1]]), dimensions={0}
    CHECK-DAG:   %[[COMPARE1:.*]] = pred[2]{0} compare(%[[GET_TUPLE_ELEMENT]], %[[CONCATENATE1]]), direction=EQ
    CHECK-DAG:   %[[GET_TUPLE_ELEMENT1:.*]] = f32[2]{0} get-tuple-element(%[[SORT]]), index=1
    CHECK-DAG:   %[[CONSTANT1:.*]] = f32[] constant(0)
    CHECK-DAG:   %[[BROADCAST:.*]] = f32[1]{0} broadcast(%[[CONSTANT1]]), dimensions={}
    CHECK-DAG:   %[[SLICE:.*]] = f32[1]{0} slice(%[[GET_TUPLE_ELEMENT1]]), slice={[0:1]}
    CHECK-DAG:   %[[CONCATENATE:.*]] = f32[2]{0} concatenate(%[[BROADCAST]], %[[SLICE]]), dimensions={0}
    CHECK-DAG:   %[[MAP:.*]] = f32[2]{0} map(%[[GET_TUPLE_ELEMENT1]], %[[CONCATENATE]]), dimensions={0}, to_apply=%scatter_computation
    CHECK-DAG:   %[[SELECT:.*]] = f32[2]{0} select(%[[COMPARE1]], %[[MAP]], %[[GET_TUPLE_ELEMENT1]])
    CHECK-DAG:  ROOT %[[SCATTER:.*]] = f32[2]{0} scatter(%[[OPERAND]], %[[SELECT1]], %[[SELECT]]),
    CHECK-SAME:   update_window_dims={},
    CHECK-SAME:   inserted_window_dims={0},
    CHECK-SAME:   scatter_dims_to_operand_dims={0},
    CHECK-SAME:   index_vector_dim=1,
    CHECK-SAME:   indices_are_sorted=true,
    CHECK-SAME:   unique_indices=true,
    CHECK-SAME:   to_apply=%scatter_computation
  )";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  const std::string expected =
      absl::Substitute(kExpectedPatternTemplate,
                       primitive_util::LowercasePrimitiveTypeName(index_type));
  RunAndFilecheckHloRewrite(hlo, ScatterDeterminismExpander(), expected);
}

TEST_P(ScatterDeterminismExpanderTest, ScalarScatterAddReproducibilityTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3] constant({0, 0, 0})
      indices = $0[100,1] constant({{0}, {3}, {0}, {1}, {0}, {3}, {1}, {2}, {1}, {2}, {2}, {2}, {0}, {2}, {1},
                                    {0}, {1}, {1}, {2}, {0}, {2}, {1}, {2}, {1}, {2}, {2}, {3}, {2}, {2}, {0},
                                    {3}, {0}, {3}, {2}, {0}, {3}, {3}, {3}, {3}, {3}, {2}, {3}, {3}, {0}, {0},
                                    {3}, {3}, {3}, {2}, {3}, {2}, {3}, {0}, {0}, {2}, {0}, {1}, {3}, {1}, {3},
                                    {2}, {2}, {2}, {1}, {0}, {3}, {1}, {1}, {1}, {1}, {1}, {2}, {2}, {3}, {0},
                                    {2}, {2}, {0}, {2}, {1}, {0}, {2}, {2}, {2}, {0}, {2}, {0}, {1}, {3}, {0},
                                    {2}, {3}, {3}, {2}, {0}, {3}, {3}, {2}, {3}, {2}})
      updates = f32[100] constant({0.02379167, 0.8527204, 0.8132185, 0.5140263, 0.17172801, 0.8026866, 0.5124631,
                                  0.34838438, 0.50526905, 0.3370521, 0.10868239, 0.10520637, 0.83827364, 0.78986526,
                                  0.34059846, 0.8349273, 0.24575627, 0.21387374, 0.02423227, 0.5617423, 0.28066766,
                                  0.94366455, 0.61214995, 0.7383388, 0.52419806, 0.65466726, 0.41012764, 0.24028647,
                                  0.74443066, 0.03544927, 0.851014, 0.02434528, 0.47239733, 0.72706807, 0.35055435,
                                  0.6274171, 0.61077535, 0.06525731, 0.8091929, 0.21307838, 0.6465323, 0.3245015,
                                  0.5538883, 0.8849807, 0.9591211, 0.83856845, 0.48919427, 0.11810577, 0.16933143,
                                  0.83657074, 0.587505, 0.6867087, 0.95522237, 0.5797727, 0.28024232, 0.34749162,
                                  0.5199702, 0.9811766, 0.5645981, 0.2446456, 0.68722725, 0.9616587, 0.480047,
                                  0.88953114, 0.7083205, 0.948612, 0.67764974, 0.44131804, 0.36789334, 0.95148766,
                                  0.30909216, 0.70908046, 0.8749926, 0.60973287, 0.60751855, 0.22647333, 0.5363518,
                                  0.96195626, 0.08158326, 0.5266887, 0.85922587, 0.648262, 0.4657668, 0.31623375,
                                  0.43507564, 0.48351157, 0.41285944, 0.73501325, 0.15267539, 0.67055714, 0.08459568,
                                  0.04527426, 0.21078384, 0.4654404, 0.7363906, 0.23245859, 0.22119188, 0.99092937,
                                  0.878675, 0.4102913})
      ROOT scatter.48 = f32[3] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal first_result_literal,
                       Execute(std::move(cloned_module), {}));
  auto first_result_span = first_result_literal.data<float>();
  std::vector<float> first_result(first_result_span.begin(),
                                  first_result_span.end());

  const int num_trials = 20;
  std::vector<std::vector<float>> results;

  for (int i = 0; i < num_trials; ++i) {
    auto cloned_module = module->Clone();

    ASSERT_OK_AND_ASSIGN(Literal result_literal,
                         Execute(std::move(cloned_module), {}));

    auto result_data = result_literal.data<float>();
    std::vector<float> actual_result(result_data.begin(), result_data.end());

    EXPECT_EQ(actual_result, first_result)
        << "Results are not reproducible across trials!";
  }
}

TEST_P(ScatterDeterminismExpanderTest, NonScalarScatterAddReproducibilityTest) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY scatter_add_computation {
      operand = f32[3, 3] constant({{0, 0, 0}, {0, 0, 0}, {0, 0, 0}})
      indices = $0[50, 2] constant({{0, 0}, {0, 1}, {1, 1}, {2, 2}, {0, 1}, {1, 0}, {2, 1}, {1, 2}, {0, 2}, {2, 0},
                                     {1, 1}, {2, 2}, {0, 0}, {0, 1}, {2, 1}, {1, 2}, {2, 0}, {0, 2}, {1, 0}, {1, 1},
                                     {1, 2}, {2, 1}, {0, 0}, {1, 1}, {0, 2}, {2, 0}, {1, 0}, {2, 2}, {1, 2}, {0, 1},
                                     {2, 1}, {1, 0}, {0, 2}, {2, 0}, {0, 1}, {2, 1}, {1, 1}, {1, 0}, {2, 2}, {0, 0},
                                     {0, 1}, {1, 2}, {2, 0}, {1, 1}, {0, 2}, {2, 1}, {1, 2}, {2, 1}, {1, 1}, {0, 2}})
      updates = f32[50, 2] constant({{0.02379167, 0.8527204}, {0.8132185, 0.5140263}, {0.17172801, 0.8026866},
                                      {0.5124631, 0.34838438}, {0.50526905, 0.3370521}, {0.10868239, 0.10520637},
                                      {0.83827364, 0.78986526}, {0.34059846, 0.8349273}, {0.24575627, 0.21387374},
                                      {0.02423227, 0.5617423}, {0.28066766, 0.94366455}, {0.61214995, 0.7383388},
                                      {0.52419806, 0.65466726}, {0.41012764, 0.24028647}, {0.74443066, 0.03544927},
                                      {0.851014, 0.02434528}, {0.47239733, 0.72706807}, {0.35055435, 0.6274171},
                                      {0.61077535, 0.06525731}, {0.8091929, 0.21307838}, {0.6465323, 0.3245015},
                                      {0.5538883, 0.8849807}, {0.9591211, 0.83856845}, {0.48919427, 0.11810577},
                                      {0.16933143, 0.83657074}, {0.587505, 0.6867087}, {0.95522237, 0.5797727},
                                      {0.28024232, 0.34749162}, {0.5199702, 0.9811766}, {0.5645981, 0.2446456},
                                      {0.68722725, 0.9616587}, {0.480047, 0.88953114}, {0.7083205, 0.948612},
                                      {0.67764974, 0.44131804}, {0.36789334, 0.95148766}, {0.30909216, 0.70908046},
                                      {0.8749926, 0.60973287}, {0.60751855, 0.22647333}, {0.5363518, 0.96195626},
                                      {0.08158326, 0.5266887}, {0.85922587, 0.648262}, {0.4657668, 0.31623375},
                                      {0.43507564, 0.48351157}, {0.41285944, 0.73501325}, {0.15267539, 0.67055714},
                                      {0.08459568, 0.04527426}, {0.21078384, 0.4654404}, {0.7363906, 0.23245859},
                                      {0.22119188, 0.99092937}, {0.878675, 0.4102913}})
      ROOT scatter.48 = f32[3, 3] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0, 1}, index_vector_dim=1,
        to_apply=scatter_computation
    })";

  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));

  EXPECT_TRUE(result);

  auto cloned_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(Literal first_result_literal,
                       Execute(std::move(cloned_module), {}));
  auto first_result_span = first_result_literal.data<float>();
  std::vector<float> first_result(first_result_span.begin(),
                                  first_result_span.end());

  const int num_trials = 20;
  std::vector<std::vector<float>> results;

  for (int i = 0; i < num_trials; ++i) {
    auto cloned_module = module->Clone();

    ASSERT_OK_AND_ASSIGN(Literal result_literal,
                         Execute(std::move(cloned_module), {}));

    auto result_data = result_literal.data<float>();
    std::vector<float> actual_result(result_data.begin(), result_data.end());

    EXPECT_EQ(actual_result, first_result)
        << "Results are not reproducible across trials!";
  }
}

TEST_P(ScatterDeterminismExpanderTest, ScalarUpdateChangesVectorDim) {
  auto index_type = GetParam();
  const char* const kModuleTemplate = R"(
    HloModule scatter_determinism_expander

    scatter_computation {
      arg1.173 = f32[] parameter(1)
      arg0.172 = f32[] parameter(0)
      ROOT add.48 = f32[] add(arg0.172, arg1.173)
    }

    ENTRY fused_computation {
      operand = f32[2,128,128] parameter(0)
      indices = $0[2,128,3] parameter(1)
      updates = f32[2,128] parameter(2)
      ROOT %scatter.33751 = f32[2,128,128] scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0,1,2},
        scatter_dims_to_operand_dims={0,1,2}, index_vector_dim=2,
        to_apply=scatter_computation
    }
  )";
  const std::string hlo = absl::Substitute(
      kModuleTemplate, primitive_util::LowercasePrimitiveTypeName(index_type));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_TRUE(result);
}

TEST_F(ScatterDeterminismExpanderTest, UnsupportedScatterIndicesType) {
  const char* const kModuleStr = R"(
    HloModule m

    update_s32 (lhs: s32[], rhs: s32[]) -> s32[] {
      lhs = s32[] parameter(0)
      ROOT rhs = s32[] parameter(1)
    }

    ENTRY main {
      operand = s32[129,3]{1,0} parameter(0)
      indices = u8[6,2]{1,0} parameter(1)
      updates = s32[6,1,1]{2,1,0} parameter(2)
      ROOT scatter = s32[129,3]{1,0} scatter(operand, indices, updates),
          to_apply=update_s32,
          update_window_dims={1,2},
          inserted_window_dims={},
          scatter_dims_to_operand_dims={0,1},
          index_vector_dim=1
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_FALSE(result);
}

TEST_F(ScatterDeterminismExpanderTest, UnsupportedVariadicScatter) {
  const char* const kModuleStr = R"(
    HloModule MultioutputScatter

    update {
      lhs0 = s32[] parameter(0)
      lhs1 = f32[] parameter(1)
      rhs0 = s32[] parameter(2)
      rhs1 = f32[] parameter(3)
      ROOT tuple = (s32[], f32[]) tuple(rhs0, rhs1)
    }

    ENTRY main {
      operand0 = s32[3,3,2] parameter(0)
      operand1 = f32[3,3,2] parameter(1)
      indices = s32[2,2] parameter(2)
      updates0 = s32[2,2] parameter(3)
      updates1 = f32[2,2] parameter(4)
      ROOT scatter = (s32[3,3,2], f32[3,3,2]) scatter(operand0, operand1, indices, updates0, updates1),
          to_apply=update,
          update_window_dims={1},
          inserted_window_dims={0,1},
          scatter_dims_to_operand_dims={0,1},
          index_vector_dim=1
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  ASSERT_OK_AND_ASSIGN(bool result,
                       RunScatterDeterminismExpander(module.get()));
  EXPECT_FALSE(result);
}

TEST_F(ScatterDeterminismExpanderTest,
       DoesNotMatchZeroIndexColumnScalarUpdateScatter) {
  constexpr absl::string_view kRankZeroHlo = R"hlo(
    HloModule rank0_deterministic_scatter

    add_f32 {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    ENTRY main {
      operand = f32[] parameter(0)
      indices = s32[3,0]{1,0} parameter(1)
      updates = f32[3]{0} parameter(2)
      ROOT s = f32[] scatter(operand, indices, updates),
        update_window_dims={},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={},
        index_vector_dim=1,
        to_apply=add_f32
    }
  )hlo";

  constexpr absl::string_view kRankOneNoIndexColsHlo = R"hlo(
    HloModule rank1_zero_index_cols_scatter

    add_f32 {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    ENTRY main {
      operand = f32[4]{0} parameter(0)
      indices = s32[3,0]{1,0} parameter(1)
      updates = f32[3]{0} parameter(2)
      ROOT s = f32[4]{0} scatter(operand, indices, updates),
        update_window_dims={},
        inserted_window_dims={0},
        scatter_dims_to_operand_dims={},
        index_vector_dim=1,
        to_apply=add_f32
    }
  )hlo";

  for (const auto& [name, hlo] :
       {std::pair<absl::string_view, absl::string_view>{"rank0", kRankZeroHlo},
        std::pair<absl::string_view, absl::string_view>{
            "rank1_zero_index_cols", kRankOneNoIndexColsHlo}}) {
    SCOPED_TRACE(name);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    ScatterDeterminismExpander pass;
    ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
    EXPECT_FALSE(changed);
  }
}

TEST_F(ScatterDeterminismExpanderTest,
       MatchesZeroIndexColumnWithNonEmptyUpdateWindowDims) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule zero_index_cols_window_update_scatter

    add_f32 {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    ENTRY main {
      operand = f32[4]{0} parameter(0)
      indices = s32[3,0]{1,0} parameter(1)
      updates = f32[3,2]{1,0} parameter(2)
      ROOT s = f32[4]{0} scatter(operand, indices, updates),
        update_window_dims={1},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={},
        index_vector_dim=1,
        to_apply=add_f32
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ScatterDeterminismExpander pass;
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
}

std::string TwoOperandSortPattern(absl::string_view index_type,
                                  absl::string_view permutation_type,
                                  int64_t num_elements) {
  constexpr absl::string_view kPatternTemplate = R"hlo(
    CHECK: %sorting_computation ([[LHS:[^:, ]+]]: $0[], [[RHS:[^:, ]+]]: $0[], {{[^:, ]+}}: $1[], {{[^:, ]+}}: $1[]) -> pred[] {
    CHECK:   ROOT {{.*}} = pred[] compare(%[[LHS]], %[[RHS]]), direction=LT
    CHECK: ENTRY %main
    CHECK:   %[[IOTA:.*]] = $1[$2]{0} iota(), iota_dimension=0
    CHECK:   %[[SORT:.*]] = ($0[$2]{0}, $1[$2]{0}) sort(%{{.*}}, %[[IOTA]]), dimensions={0}, to_apply=%sorting_computation
    CHECK:   %[[PERM_1D:.*]] = $1[$2]{0} get-tuple-element(%[[SORT]]), index=1
    CHECK:   %[[PERM_2D:.*]] = $1[$2,1]{1,0} reshape(%[[PERM_1D]])
    CHECK-DAG: %{{.*}} = f16[$2]{0} gather(%{{.*}}, %[[PERM_2D]]), offset_dims={}, collapsed_slice_dims={0}, start_index_map={0}, index_vector_dim=1, slice_sizes={1}{{$$}}
    CHECK-DAG: %{{.*}} = $0[$2,2]{1,0} gather(%{{.*}}, %[[PERM_2D]]), offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0}, index_vector_dim=1, slice_sizes={1,2}{{$$}}
  )hlo";
  return absl::Substitute(kPatternTemplate, index_type, permutation_type,
                          num_elements);
}

TEST_P(ScatterDeterminismExpanderTest,
       NonScalarIndexUsesTwoOperandSortAndGathersUpdates) {
  constexpr absl::string_view kModuleTemplate = R"hlo(
    HloModule non_scalar_index_scatter

    overwrite {
      lhs = f16[] parameter(0)
      ROOT rhs = f16[] parameter(1)
    }

    ENTRY main {
      operand = f16[2,4] parameter(0)
      indices = $0[5,2] parameter(1)
      updates = f16[5] parameter(2)
      ROOT scatter = f16[2,4] scatter(operand, indices, updates),
        update_window_dims={},
        inserted_window_dims={0,1},
        scatter_dims_to_operand_dims={0,1},
        index_vector_dim=1,
        to_apply=overwrite
    }
  )hlo";

  const std::string index_type =
      primitive_util::LowercasePrimitiveTypeName(GetParam());
  RunAndFilecheckHloRewrite(absl::Substitute(kModuleTemplate, index_type),
                            ScatterDeterminismExpander(),
                            TwoOperandSortPattern(index_type, index_type, 5));
}

TEST_P(ScatterDeterminismExpanderTest,
       NonScalarUpdateUsesTwoOperandSortAndGathersUpdates) {
  constexpr absl::string_view kModuleTemplate = R"hlo(
    HloModule non_scalar_update_scatter

    overwrite {
      lhs = f16[] parameter(0)
      ROOT rhs = f16[] parameter(1)
    }

    ENTRY main {
      operand = f16[2,3] parameter(0)
      indices = $0[2,1] parameter(1)
      updates = f16[2,3] parameter(2)
      ROOT scatter = f16[2,3] scatter(operand, indices, updates),
        update_window_dims={1},
        inserted_window_dims={0},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        to_apply=overwrite
    }
  )hlo";

  const std::string index_type =
      primitive_util::LowercasePrimitiveTypeName(GetParam());
  RunAndFilecheckHloRewrite(absl::Substitute(kModuleTemplate, index_type),
                            ScatterDeterminismExpander(),
                            TwoOperandSortPattern(index_type, index_type, 6));
}

TEST_F(ScatterDeterminismExpanderTest,
       ExpandedS32UpdatesExceedingInt32UseS64Permutation) {
  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule large_expanded_scatter

    overwrite {
      lhs = f16[] parameter(0)
      ROOT rhs = f16[] parameter(1)
    }

    ENTRY main {
      operand = f16[1,2] parameter(0)
      indices = s32[1073741825,1] parameter(1)
      updates = f16[1073741825,2] parameter(2)
      ROOT scatter = f16[1,2] scatter(operand, indices, updates),
        update_window_dims={1},
        inserted_window_dims={0},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        to_apply=overwrite
    }
  )hlo";

  RunAndFilecheckHloRewrite(kModuleStr, ScatterDeterminismExpander(),
                            TwoOperandSortPattern("s32", "s64", 2147483650));
}

INSTANTIATE_TEST_SUITE_P(ScatterDeterminismExpanderTestSuite,
                         ScatterDeterminismExpanderTest,
                         ::testing::Values(S32, S64));

}  // namespace
}  // namespace xla
