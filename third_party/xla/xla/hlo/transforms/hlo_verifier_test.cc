/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/transforms/hlo_verifier.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/hlo/transforms/layout_assignment.h"
#include "xla/layout.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/platform.h"

namespace xla {
class HloVerifierTestHelper {
 public:
  static bool IsShapePrefix(const ShapeVerifier& verifier, const Shape& s1,
                            const Shape& s2) {
    return verifier.IsShapePrefix(s1, s2);
  }
};

namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

std::unique_ptr<HloModule> CreateUnverifiedModule() {
  return std::make_unique<HloModule>("module", HloModuleConfig());
}

// Create a verifier that supports unbounded dynamic shapes for parameter ops.
HloVerifier CreateVerifierSupportsUnboundedDynamicParameter() {
  return HloVerifier(HloVerifierOpts{}.WithSupportedUnboundedDynamicOp(
      [](const HloInstruction* hlo) {
        return hlo->opcode() == HloOpcode::kParameter;
      }));
}

class HloVerifierTest : public HloHardwareIndependentTestBase {
 public:
  HloVerifierTest()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/false,
            /*allow_mixed_precision_in_hlo_verifier=*/false) {}
};

class HloVerifierTestAllowMixedPrecision
    : public HloHardwareIndependentTestBase {
 public:
  HloVerifierTestAllowMixedPrecision()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/false,
            /*allow_mixed_precision_in_hlo_verifier=*/true) {}
};

class HloVerifierTestLayoutSensitive : public HloHardwareIndependentTestBase {
 public:
  HloVerifierTestLayoutSensitive()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/true,
            /*allow_mixed_precision_in_hlo_verifier=*/false,
            LayoutAssignment::InstructionCanChangeLayout) {}
};

class HloVerifierTestLayoutSensitiveAndAllowMixedPrecision
    : public HloHardwareIndependentTestBase {
 public:
  HloVerifierTestLayoutSensitiveAndAllowMixedPrecision()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/true,
            /*allow_mixed_precision_in_hlo_verifier=*/true,
            LayoutAssignment::InstructionCanChangeLayout) {}
};

class HloVerifierTestLayoutFusion : public HloHardwareIndependentTestBase {
 public:
  HloVerifierTestLayoutFusion()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/true,
            /*allow_mixed_precision_in_hlo_verifier=*/false) {}
};

class HloVerifierTestForCollectiveDeadlocks
    : public HloHardwareIndependentTestBase {
 public:
  HloVerifierTestForCollectiveDeadlocks()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/false,
            /*allow_mixed_precision_in_hlo_verifier=*/false,
            /*instruction_can_change_layout_func=*/{},
            /*verify_no_collective_deadlocks=*/true) {}
};

class HloVeriferSkipCheckReplicaGroups : public HloHardwareIndependentTestBase {
 public:
  HloVeriferSkipCheckReplicaGroups()
      : HloHardwareIndependentTestBase(
            HloVerifierOpts{}.WithCheckReplicaGroups(false)) {}
};

TEST_F(HloVerifierTest, DifferentOperandParents) {
  HloComputation::Builder builder(TestName());
  const Shape scalar_shape = ShapeUtil::MakeShape(F32, {});
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "param"));
  HloInstruction* negate = builder.AddInstruction(
      HloInstruction::CreateUnary(scalar_shape, HloOpcode::kNegate, param));
  auto module = CreateUnverifiedModule();
  module->AddEntryComputation(builder.Build());

  HloComputation::Builder emb_builder(TestName());
  HloInstruction* emb_param = emb_builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "param"));
  module->AddEmbeddedComputation(emb_builder.Build());

  ASSERT_OK(verifier().Run(module.get()).status());
  ASSERT_OK(negate->ReplaceOperandWith(0, emb_param));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("is in a different computation"));
}

TEST_F(HloVerifierTest, ResetsShapeVerifierState) {
  HloComputation::Builder builder(TestName());
  Shape s1 = ShapeUtil::MakeShape(F32, {1});
  Shape s2 = ShapeUtil::MakeShape(F32, {2});

  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(0, s1, "param"));

  // Create an add instruction with the incorrect shape.
  HloInstruction* add = builder.AddInstruction(
      HloInstruction::CreateBinary(s2, HloOpcode::kAdd, param, param));

  // In order to trigger the bug we're checking for, the instruction with the
  // bad shape can't be the root of the computation.
  builder.AddInstruction(
      HloInstruction::CreateBinary(s2, HloOpcode::kMultiply, add, add));

  auto module = CreateUnverifiedModule();
  module->AddEntryComputation(builder.Build());

  // Run the verifier twice.  It should fail both times, because it shouldn't
  // carry state in its DFS visitor between runs.
  EXPECT_FALSE(verifier().Run(module.get()).status().ok());
  EXPECT_FALSE(verifier().Run(module.get()).status().ok());
}

TEST_F(HloVerifierTest, IsShapePrefix) {
  Shape shape_layout1 =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {0, 1});
  Shape shape_layout2 =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {1, 0});

  Shape tuple1 = ShapeUtil::MakeTupleShape({shape_layout1});
  Shape tuple2 = ShapeUtil::MakeTupleShape({shape_layout2, shape_layout2});

  // When layout_sensitive is false, shapes with different layouts are
  // prefix-compatible.
  HloVerifierOpts opts_insensitive;
  opts_insensitive.layout_sensitive = false;
  ShapeVerifier verifier_insensitive(opts_insensitive);
  EXPECT_TRUE(HloVerifierTestHelper::IsShapePrefix(verifier_insensitive, tuple1,
                                                   tuple2));

  // When layout_sensitive is true, layout mismatches prevent prefix matching.
  HloVerifierOpts opts_sensitive;
  opts_sensitive.layout_sensitive = true;
  ShapeVerifier verifier_sensitive(opts_sensitive);
  EXPECT_FALSE(
      HloVerifierTestHelper::IsShapePrefix(verifier_sensitive, tuple1, tuple2));
}

TEST_F(HloVerifierTest, LateBindingWithCallStart_StartFromZeroOperand) {
  constexpr absl::string_view hlo = R"(
HloModule main

ENTRY main {
  call-start.0 = ((), (), (s32[]{:S(2)}, s32[1024]{0:T(1024)})) call-start(), to_apply={
    arg.0 = s32[1024]{0:T(1024)} parameter(0)
    ROOT tuple.0 = (s32[1024]{0:T(1024)}) tuple(arg.0)
  }, async_execution_thread="sparsecore"
  buffer.0 = s32[1024]{0:T(1024)} custom-call(), custom_call_target="AllocateBuffer"
  call-update.0 = ((s32[1024]{0:T(1024)}), (s32[1024]{0:T(1024)}), ()) call-update(call-start.0, buffer.0)
  ROOT call-done.0 = (s32[1024]{0:T(1024)}) call-done(call-update.0)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, LateBindingWithCallStart_StartFromOneOperand) {
  constexpr absl::string_view hlo = R"(
HloModule main

ENTRY main {
  buffer.0 = s32[1024]{0:T(1024)} custom-call(), custom_call_target="AllocateBuffer"
  call-start.0 = ((s32[1024]{0:T(1024)}), (), s32[]) call-start(buffer.0), to_apply={
    arg.0 = s32[1024]{0:T(1024)} parameter(0)
    arg.1 = s32[] parameter(1)
    ROOT tuple.0 = (s32[1024]{0:T(1024)}, s32[]) tuple(arg.0, arg.1)
  }, async_execution_thread="sparsecore"
  constant.0 = s32[] constant(0)
  call-update.0 = ((s32[1024]{0:T(1024)}, s32[]), (s32[1024]{0:T(1024)}, s32[]), ()) call-update(call-start.0, constant.0)
  ROOT call-done.0 = (s32[1024]{0:T(1024)}, s32[]) call-done(call-update.0)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, CheckCallOperandParameterShapesMismatch) {
  const char* const hlo_string = R"(
  HloModule Module

  callme {
    ROOT param = (s32[], f32[4]) parameter(0)
  }

  ENTRY entry {
    p0 = (f32[4], s32[]) parameter(0)
    ROOT mycall = (s32[], f32[4]) call(p0), to_apply=callme
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("shape does not match parameter"));
}

TEST_F(HloVerifierTest, CheckCallThreadMismatch) {
  constexpr absl::string_view hlo = R"(
    HloModule Module

    callme {
      ROOT param = (s32[], f32[4]) parameter(0)
    }, execution_thread="parallel_thread"

    ENTRY entry {
      p0 = (s32[], f32[4]) parameter(0)
      ROOT mycall = (s32[], f32[4]) call(p0), to_apply=callme
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  auto status =
      HloVerifier{HloVerifierOpts{}.VerifyCallNestedComputationThreadName()}
          .Run(module.get())
          .status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("to_apply computation execution thread does not match "
                        "(parallel_thread vs main)"));
}

TEST_F(HloVerifierTest, CheckCallOperandOutputAliasing) {
  constexpr absl::string_view hlo = R"(
    HloModule Module

    callme {
      ROOT param = (s32[], f32[4]) parameter(0)
    }

    ENTRY entry {
      p0 = (s32[], f32[4]) parameter(0)
      ROOT mycall = (s32[], f32[4]) call(p0), to_apply=callme
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  // We have to set the `output_to_operand_aliasing` attribute manually,
  // because, even though the internal representation supports it for kCall, the
  // parser doesn't.
  Cast<HloCallInstruction>(
      module->entry_computation()->GetInstructionWithName("mycall"))
      ->set_output_to_operand_aliasing({{{}, {0, {}}}});

  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, CheckCallTupleOperandOutputAliasing) {
  constexpr absl::string_view hlo = R"(
    HloModule Module

    callme {
      p0 = (s32[], f32[4]) parameter(0)
      p1 = f32[4] parameter(1)
      p0_0 = s32[] get-tuple-element(p0), index=0
      ROOT result = (s32[], f32[4]) tuple(p0_0, p1)
    }

    ENTRY entry {
      p0 = (s32[], f32[4]) parameter(0)
      p1 = f32[4] parameter(1)
      ROOT mycall = (s32[], f32[4]) call(p0, p1), to_apply=callme
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  Cast<HloCallInstruction>(
      module->entry_computation()->GetInstructionWithName("mycall"))
      ->set_output_to_operand_aliasing({{{0}, {0, {0}}}, {{1}, {1, {}}}});

  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, CheckCallOperandOutputAliasingInvalidOperandIndex) {
  constexpr absl::string_view hlo = R"(
    HloModule Module

    callme {
      ROOT param = (s32[], f32[4]) parameter(0)
    }

    ENTRY entry {
      p0 = (s32[], f32[4]) parameter(0)
      ROOT mycall = (s32[], f32[4]) call(p0), to_apply=callme
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  Cast<HloCallInstruction>(
      module->entry_computation()->GetInstructionWithName("mycall"))
      ->set_output_to_operand_aliasing({{{}, {1, {}}}});

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Invalid aliasing operand index."));
}

TEST_F(HloVerifierTest,
       CheckCallOperandOutputAliasingInvalidOperandShapeIndex) {
  constexpr absl::string_view hlo = R"(
    HloModule Module

    callme {
      ROOT param = (s32[], f32[4]) parameter(0)
    }

    ENTRY entry {
      p0 = (s32[], f32[4]) parameter(0)
      ROOT mycall = (s32[], f32[4]) call(p0), to_apply=callme
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  Cast<HloCallInstruction>(
      module->entry_computation()->GetInstructionWithName("mycall"))
      ->set_output_to_operand_aliasing({{{0}, {0, {2}}}});

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Invalid aliasing operand shape index."));
}

TEST_F(HloVerifierTest, CheckCallOperandOutputAliasingInvalidOutputShapeIndex) {
  constexpr absl::string_view hlo = R"(
    HloModule Module

    callme {
      ROOT param = (s32[], f32[4]) parameter(0)
    }

    ENTRY entry {
      p0 = (s32[], f32[4]) parameter(0)
      ROOT mycall = (s32[], f32[4]) call(p0), to_apply=callme
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  Cast<HloCallInstruction>(
      module->entry_computation()->GetInstructionWithName("mycall"))
      ->set_output_to_operand_aliasing({{{2}, {0, {0}}}});

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Invalid aliasing output shape index."));
}

TEST_F(HloVerifierTest, CheckCallOperandOutputAliasingShapeMismatch) {
  constexpr absl::string_view hlo = R"(
    HloModule Module

    callme {
      ROOT param = (s32[], f32[4]) parameter(0)
    }

    ENTRY entry {
      p0 = (s32[], f32[4]) parameter(0)
      ROOT mycall = (s32[], f32[4]) call(p0), to_apply=callme
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  Cast<HloCallInstruction>(
      module->entry_computation()->GetInstructionWithName("mycall"))
      ->set_output_to_operand_aliasing({{{0}, {0, {1}}}});

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Different aliasing shapes: f32[4] vs s32[]"));
}

TEST_F(HloVerifierTest, CheckCustomCallOperandOutputAliasing) {
  constexpr absl::string_view hlo = R"(
    HloModule Module

    ENTRY entry {
      p0 = (s32[], f32[4]) parameter(0)
      ROOT mycall = (s32[], f32[4]) custom-call(p0), custom_call_target="CallMe", output_to_operand_aliasing={{0}: (0, {0})}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, CompositeCall) {
  constexpr absl::string_view hlo = R"(
  HloModule Module

  add_n {
    x = f32[] parameter(0)
    constant = f32[] constant(2)
    ROOT z = f32[] add(f32[] x, f32[] constant)
  }

  ENTRY entry {
    constant = f32[] constant(42)
    ROOT mycall = f32[] call(constant), is_composite=true, to_apply=add_n, frontend_attributes={composite.name="foo.bar",composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.version="1"}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, CompositeCallMissingFrontendAttributes) {
  constexpr absl::string_view hlo = R"(
  HloModule Module

  add_n {
    x = f32[] parameter(0)
    constant = f32[] constant(2)
    ROOT z = f32[] add(f32[] x, f32[] constant)
  }

  ENTRY entry {
    constant = f32[] constant(42)
    ROOT mycall = f32[] call(constant), is_composite=true, to_apply=add_n
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("A composite call op must have frontend attributes"));
}

TEST_F(HloVerifierTest, CompositeCallOptionalAttributesAndVersion) {
  constexpr absl::string_view hlo = R"(
  HloModule Module

  add_n {
    x = f32[] parameter(0)
    constant = f32[] constant(2)
    ROOT z = f32[] add(f32[] x, f32[] constant)
  }

  ENTRY entry {
    constant = f32[] constant(42)
    ROOT mycall = f32[] call(constant), is_composite=true, to_apply=add_n, frontend_attributes={composite.name="foo.bar"}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, CompositeCallOptionalAttributes) {
  constexpr absl::string_view hlo = R"(
  HloModule Module

  add_n {
    x = f32[] parameter(0)
    constant = f32[] constant(2)
    ROOT z = f32[] add(f32[] x, f32[] constant)
  }

  ENTRY entry {
    constant = f32[] constant(42)
    ROOT mycall = f32[] call(constant), is_composite=true, to_apply=add_n, frontend_attributes={composite.name="foo.bar",composite.version="1"}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, CompositeCallMissingName) {
  constexpr absl::string_view hlo = R"(
  HloModule Module

  add_n {
    x = f32[] parameter(0)
    constant = f32[] constant(2)
    ROOT z = f32[] add(f32[] x, f32[] constant)
  }

  ENTRY entry {
    constant = f32[] constant(42)
    ROOT mycall = f32[] call(constant), is_composite=true, to_apply=add_n, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.version="1"}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("A composite call op must have frontend attributes "
                        "with key composite.name whose value is non-empty"));
}

TEST_F(HloVerifierTest, CompositeCallOptionalVersion) {
  constexpr absl::string_view hlo = R"(
  HloModule Module

  add_n {
    x = f32[] parameter(0)
    constant = f32[] constant(2)
    ROOT z = f32[] add(f32[] x, f32[] constant)
  }

  ENTRY entry {
    constant = f32[] constant(42)
    ROOT mycall = f32[] call(constant), is_composite=true, to_apply=add_n, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.name="foo.bar"}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, CompositeCallNonNegativeVersion) {
  constexpr absl::string_view hlo = R"(
  HloModule Module

  add_n {
    x = f32[] parameter(0)
    constant = f32[] constant(2)
    ROOT z = f32[] add(f32[] x, f32[] constant)
  }

  ENTRY entry {
    constant = f32[] constant(42)
    ROOT mycall = f32[] call(constant), is_composite=true, to_apply=add_n, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.name="foo.bar",composite.version="-1"}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("A composite call op must have frontend attributes with a "
                "composite.version whose value is a non-negative integer"));
}

TEST_F(HloVerifierTest, CheckConditionalOperandParameterShapesMismatch) {
  const char* const hlo_string = R"(
  HloModule Module

  true_branch {
    tparam = (s32[], f32[4]) parameter(0)
    ROOT tgte1 = f32[4] get-tuple-element(tparam), index=1
  }

  false_branch {
    fparam = (s32[], f32[4]) parameter(0)
    ROOT fgte1 = f32[4] get-tuple-element(fparam), index=1
  }

  ENTRY entry {
    p0 = (f32[4], s32[]) parameter(0)
    constant = pred[] constant(true)
    ROOT conditional = f32[4] conditional(constant, p0, p0),
      true_computation=true_branch, false_computation=false_branch
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("shape does not match parameter"));
}

TEST_F(HloVerifierTest, CheckConditionalBranchIndexOperandShape) {
  const char* const hlo_string = R"(
  HloModule Module

  branch0 {
    tparam = f32[4] parameter(0)
    ROOT tgte1 = f32[4] ceil(tparam)
  }

  branch1 {
    fparam = f32[4] parameter(0)
    ROOT fgte1 = f32[4] floor(fparam)
  }

  branch2 {
    sparam = f32[4] parameter(0)
    ROOT sgte1 = f32[4] ceil(sparam)
  }

  ENTRY entry {
    p0 = f32[4] parameter(0)
    b0 = s32[] parameter(1)
    ROOT conditional = f32[4] conditional(b0, p0, p0, p0),
      branch_computations={branch0, branch1, branch2}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();

  HloInstruction* condition = FindInstruction(module.get(), "b0");
  *condition->mutable_shape() = ShapeUtil::MakeShape(F32, {});
  status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr(
          "first operand of indexed conditional must be a scalar of S32"));

  *condition->mutable_shape() = ShapeUtil::MakeShape(S32, {4});
  status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("first operand of conditional must be a scalar"));
}

TEST_F(HloVerifierTest, CheckConditionalBranchThread) {
  const char* const hlo_string = R"(
    HloModule Module

    branch0 {
      tparam = f32[4] parameter(0)
      ROOT tgte1 = f32[4] ceil(tparam)
    }

    branch1 {
      fparam = f32[4] parameter(0)
      ROOT fgte1 = f32[4] floor(fparam)
    }, execution_thread="parallel_thread"

    branch2 {
      sparam = f32[4] parameter(0)
      ROOT sgte1 = f32[4] ceil(sparam)
    }

    ENTRY entry {
      p0 = f32[4] parameter(0)
      b0 = s32[] parameter(1)
      ROOT conditional = f32[4] conditional(b0, p0, p0, p0),
        branch_computations={branch0, branch1, branch2}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_THAT(status.message(),
              HasSubstr("expects parent computation thread name same as called "
                        "computation's thread name"));
}

TEST_F(HloVerifierTest, CheckConditionalBranchContainsAsyncThread) {
  const char* const hlo_string = R"(
    HloModule Module

    branch0 {
      tparam = f32[4] parameter(0)
      ROOT tgte1 = f32[4] ceil(tparam)
    }

    branch1 {
      fparam = f32[4] parameter(0)
      %async-start = ((f32[4]), f32[4], s32[]) custom-call-start(f32[4] fparam), async_execution_thread="parallel_thread", custom_call_target="foo"
      ROOT %async-done = f32[4] custom-call-done(((f32[4]), f32[4], s32[]) %async-start)
    }

    branch2 {
      sparam = f32[4] parameter(0)
      ROOT sgte1 = f32[4] ceil(sparam)
    }

    ENTRY entry {
      p0 = f32[4] parameter(0)
      b0 = s32[] parameter(1)
      ROOT conditional = f32[4] conditional(b0, p0, p0, p0),
        branch_computations={branch0, branch1, branch2}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, RngOpnd0NotScalar) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY RngOpnd0NotScalar {
   constant.0 = f32[] constant(0)
   constant.1 = f16[2] constant({1, 3})
   ROOT rng.0 = f32[10]{0} rng(f32[] constant.0, f16[2] constant.1),
    distribution=rng_uniform
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Expected scalar type"));
}

TEST_F(HloVerifierTest, RngOperandElementTypesDoNotMatch) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY RngOperandElementTypesNotMatch {
   constant.0 = f32[] constant(0)
   constant.1 = f16[] constant(1)
   ROOT rng.0 = f32[10]{0} rng(f32[] constant.0, f16[] constant.1),
    distribution=rng_normal
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Expected compatible element types"));
}

TEST_F(HloVerifierTest, RngMixedPrecisionNotAllowed) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY RngResultElementTypeNotMatch {
   constant.0 = f32[] constant(0)
   constant.1 = f32[] constant(1)
   ROOT rng.0 = f16[10]{0} rng(f32[] constant.0, f32[] constant.1),
    distribution=rng_normal
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Expected compatible element types"));
}

TEST_F(HloVerifierTestAllowMixedPrecision, RngMixedPrecisionAllowed) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY RngResultElementTypeNotMatch {
   constant.0 = f32[] constant(0)
   constant.1 = f32[] constant(1)
   ROOT rng.0 = f16[10]{0} rng(f32[] constant.0, f32[] constant.1),
    distribution=rng_normal
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, RngElementTypeNotSupported) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY RngElementTypeNotSupported {
   constant.0 = s32[] constant(0)
   constant.1 = s32[] constant(1)
   ROOT rng.0 = s32[10]{0} rng(s32[] constant.0, s32[] constant.1),
    distribution=rng_normal
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Element type not supported"));
}

TEST_F(HloVerifierTest, NegativeInteriorPaddingNotAllowed) {
  // This testcase can't be written using textual HLO, because it doesn't parse
  // negative interior padding.  That's probably a feature.  :)
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {100}), "param"));
  PaddingConfig padding_config;
  padding_config.add_dimensions()->set_interior_padding(-1);
  builder.AddInstruction(HloInstruction::CreatePad(
      ShapeUtil::MakeShape(F32, {100}), param,
      builder.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::Zero(F32))),
      padding_config));

  auto module = CreateUnverifiedModule();
  module->AddEntryComputation(builder.Build());

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Interior padding cannot be negative"));
}

TEST_F(HloVerifierTest, PadNegativeInteriorDilationNotAllowed) {
  // This testcase can't be written using textual HLO, because it doesn't parse
  // negative interior padding.  That's probably a feature.  :)
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {100}), "param"));
  PaddingConfig padding_config;
  padding_config.add_dimensions()->set_interior_padding(-1);
  builder.AddInstruction(HloInstruction::CreatePad(
      ShapeUtil::MakeShape(F32, {100}), param,
      builder.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::Zero(F32).Clone())),
      padding_config));

  auto module = CreateUnverifiedModule();
  module->AddEntryComputation(builder.Build());

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Interior padding cannot be negative"));
}

TEST_F(HloVerifierTest, DotMixedPrecisionAllowed) {
  static const char* const kDotHloString = R"(
HloModule module
ENTRY entry_computation {
  a = f32[2,10] parameter(0)
  b = bf16[10,2] parameter(1)
  ROOT dot = f32[2,2] dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kDotHloString));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok()) << status;
}

// Simple module containing a convolution as the root.
static const char* const kConvHloString = R"(
HloModule module
ENTRY entry_computation {
  param0 = f16[128,128,56,56] parameter(0)
  param1 = f16[3,3,128,128] parameter(1)
  zero_f16 = f16[] constant(0)
  ROOT conv = f16[128,128,28,28] convolution(param0, param1),
    window={size=3x3 stride=2x2}, dim_labels=bf01_01io->bf01
})";

TEST_F(HloVerifierTest, ConvNegativeWindowDilationNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kConvHloString));
  auto* conv = module->entry_computation()->root_instruction();
  Window w = conv->window();
  w.mutable_dimensions(0)->set_window_dilation(-1);
  conv->set_window(w);

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("non-positive window dilation factor"));
}

TEST_F(HloVerifierTest, ConvNegativeBaseDilationNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kConvHloString));
  auto* conv = module->entry_computation()->root_instruction();
  Window w = conv->window();
  w.mutable_dimensions(0)->set_base_dilation(-1);
  conv->set_window(w);

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("non-positive base area dilation factor"));
}

TEST_F(HloVerifierTest, ConvBlockScalingConfigScaleIdxOutOfBoundsNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kConvHloString));
  auto* conv = module->entry_computation()->root_instruction();
  BlockScalingConfig config;
  config.mutable_rhs()->set_scale_idx(5);
  conv->set_block_scaling_config(config);

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Block scaling scale_idx for rhs 5 out of bounds"));
}

TEST_F(HloVerifierTest, ConvBlockScalingConfigScaleIdxZeroNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kConvHloString));
  auto* conv = module->entry_computation()->root_instruction();
  BlockScalingConfig config;
  config.mutable_lhs()->set_scale_idx(0);
  conv->set_block_scaling_config(config);

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Block scaling scale_idx for lhs 0 out of bounds"));
}

static const char* const kConvWith4OperandsHloString = R"(
HloModule module
ENTRY entry_computation {
  param0 = f16[128,128,56,56] parameter(0)
  param1 = f16[3,3,128,128] parameter(1)
  param2 = f8e8m0fnu[128,128,56,56] parameter(2)
  param3 = f8e8m0fnu[3,3,128,128] parameter(3)
  ROOT conv = f16[128,128,28,28] convolution(param0, param1, param2, param3),
    window={size=3x3 stride=2x2}, dim_labels=bf01_01io->bf01
})";

TEST_F(HloVerifierTest, ConvBlockScalingConfigSameScaleAndZeroIdxNotAllowed) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnUnverifiedModule(kConvWith4OperandsHloString));
  auto* conv = module->entry_computation()->root_instruction();
  BlockScalingConfig config;
  config.mutable_lhs()->set_scale_idx(2);
  config.mutable_lhs()->set_zero_idx(2);
  conv->set_block_scaling_config(config);

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Duplicate index 2"));
}

TEST_F(HloVerifierTest, ConvBlockScalingConfigLhsAndRhsSameScaleIdxNotAllowed) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnUnverifiedModule(kConvWith4OperandsHloString));
  auto* conv = module->entry_computation()->root_instruction();
  BlockScalingConfig config;
  config.mutable_lhs()->set_scale_idx(2);
  config.mutable_rhs()->set_scale_idx(2);
  conv->set_block_scaling_config(config);

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Duplicate index 2"));
}

static const char* const kDotWith4OperandsHloString = R"(
HloModule module
ENTRY entry_computation {
  param0 = bf16[64,128] parameter(0)
  param1 = bf16[128,64] parameter(1)
  param2 = f8e8m0fnu[64,4] parameter(2)
  param3 = f8e8m0fnu[4,64] parameter(3)
  ROOT dot = bf16[64,64] dot(param0, param1, param2, param3),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";

TEST_F(HloVerifierTest, DotBlockScalingConfigScaleIdxOutOfBoundsNotAllowed) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnUnverifiedModule(kDotWith4OperandsHloString));
  auto* dot = module->entry_computation()->root_instruction();
  BlockScalingConfig config;
  config.mutable_rhs()->set_scale_idx(5);
  dot->set_block_scaling_config(config);

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Block scaling scale_idx for rhs 5 out of bounds"));
}

TEST_F(HloVerifierTest, DotSparsityConfigLhsAndRhsSameIdxNotAllowed) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnUnverifiedModule(kDotWith4OperandsHloString));
  auto* dot = module->entry_computation()->root_instruction();
  SparsityConfig config;
  config.mutable_lhs()->set_idx(2);
  config.mutable_rhs()->set_idx(2);
  dot->set_sparsity_config(config);

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Duplicate index 2"));
}

TEST_F(HloVerifierTest, DotUnreferencedExtraOperandsNotAllowed) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnUnverifiedModule(kDotWith4OperandsHloString));
  auto* dot = module->entry_computation()->root_instruction();
  BlockScalingConfig config;
  config.mutable_lhs()->set_scale_idx(2);
  dot->set_block_scaling_config(config);

  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Expected all 2 extra operands to be referenced"));
}

static const char* const kDotGeneralHloString = R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[64,4] parameter(2)
  rhs_scale = f8e8m0fnu[4,64] parameter(3)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, lhs_scale, rhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2} rhs={scale_idx=3}}
})";

TEST_F(HloVerifierTest, DotGeneralBlockScaled) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kDotGeneralHloString));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, DotGeneralUnreferencedExtraOperandNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kDotGeneralHloString));
  HloInstruction* dot = module->entry_computation()->root_instruction();
  BlockScalingConfig config = dot->block_scaling_config();
  config.clear_rhs();
  dot->set_block_scaling_config(config);
  EXPECT_THAT(
      verifier().Run(module.get()).status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Expected all 2 extra operands to be referenced")));
}

TEST_F(HloVerifierTest, DotGeneralScaleRankMismatchNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[256] parameter(2)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must have the same rank")));
}

TEST_F(HloVerifierTest, DotGeneralScaleNotDividingOperandNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[64,3] parameter(2)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must evenly divide")));
}

TEST_F(HloVerifierTest, DotGeneralWithoutExtraOperandsNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f32[8,16] parameter(0)
  rhs = f32[16,4] parameter(1)
  ROOT dot = f32[8,4] dot-general(lhs, rhs), lhs_contracting_dims={1},
    rhs_contracting_dims={0}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must have sparsity or block scaling")));
}

TEST_F(HloVerifierTest, DotGeneralPrecisionForExtraOperandNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[64,4] parameter(2)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    operand_precision={high,high,high},
    block_scaling_config={lhs={scale_idx=2}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exactly 2 operand precisions, got 3")));
}

TEST_F(HloVerifierTest, BlockScaledConvolutionScaleRankMismatchNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  input = f8e4m3fn[8,128] parameter(0)
  filter = f8e4m3fn[128,16] parameter(1)
  scale = f8e8m0fnu[64] parameter(2)
  ROOT conv = f32[8,16] convolution(input, filter, scale),
    dim_labels=bf_io->bf, block_scaling_config={rhs={scale_idx=2}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must have the same rank")));
}

TEST_F(HloVerifierTest, BlockScaledDotScaleNotDividingOperandNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[64,3] parameter(2)
  ROOT dot = f32[64,64] dot(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must evenly divide")));
}

TEST_F(HloVerifierTest, DotGeneralPaddedScaleWithBlockSizes) {
  // 100 values in blocks of 32 need 4 scales; the last block is partial.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,100] parameter(0)
  rhs = f8e4m3fn[100,64] parameter(1)
  lhs_scale = f8e8m0fnu[64,4] parameter(2)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 block_sizes=1x32}}
})"));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, DotGeneralNonPositiveBlockSizeNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[64,4] parameter(2)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 block_sizes=1x0}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be positive")));
}

TEST_F(HloVerifierTest, DotGeneralEmptyScaleWithBlockSizesNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[64,0] parameter(2)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 block_sizes=1x32}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be positive")));
}

TEST_F(HloVerifierTest, DotGeneralNonArrayOperandNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = (f8e4m3fn[64,128]) parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[64,4] parameter(2)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected array operand 0")));
}

TEST_F(HloVerifierTest, DotGeneralBlockSizesRankMismatchNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[64,4] parameter(2)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 block_sizes=32}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must have 2 entries, got 1")));
}

TEST_F(HloVerifierTest, DotGeneralScaleSubdimensionsValid) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[2,128,128] parameter(0)
  rhs = f8e4m3fn[2,128,256] parameter(1)
  lhs_scale = f8e8m0fnu[1,1,32,4,4] parameter(2)
  rhs_scale = f8e8m0fnu[2,2,1,32,4,4] parameter(3)
  ROOT dot = bf16[2,128,256] dot-general(lhs, rhs, lhs_scale, rhs_scale),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1},
    block_scaling_config={
      lhs={scale_idx=2 scale_subdimensions={{},{0,3,2},{1,4}}}
      rhs={scale_idx=3 block_sizes=1x32x1 scale_subdimensions={{0},{2,5},{1,4,3}}}
    }
})"));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, DotGeneralScaleSubdimensionsEntryCountMismatch) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[128,128] parameter(0)
  rhs = f8e4m3fn[128,128] parameter(1)
  lhs_scale = f8e8m0fnu[1,1,32,4,4] parameter(2)
  ROOT dot = bf16[128,128] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 scale_subdimensions={{0,3,2,1,4}}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must have 2 entries, got 1")));
}

TEST_F(HloVerifierTest, DotGeneralScaleSubdimensionsDuplicateIndex) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[128,128] parameter(0)
  rhs = f8e4m3fn[128,128] parameter(1)
  lhs_scale = f8e8m0fnu[1,1,32,4,4] parameter(2)
  ROOT dot = bf16[128,128] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 scale_subdimensions={{0,3,2},{1,3}}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Duplicate scale_subdimensions index 3")));
}

TEST_F(HloVerifierTest, DotGeneralScaleSubdimensionsMissingIndex) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[128,128] parameter(0)
  rhs = f8e4m3fn[128,128] parameter(1)
  lhs_scale = f8e8m0fnu[1,1,32,4,4] parameter(2)
  ROOT dot = bf16[128,128] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 scale_subdimensions={{0,3,2},{1}}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be a permutation of [0, 5)")));
}

TEST_F(HloVerifierTest, DotGeneralScaleSubdimensionsOutOfBounds) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[128,128] parameter(0)
  rhs = f8e4m3fn[128,128] parameter(1)
  lhs_scale = f8e8m0fnu[1,1,32,4,4] parameter(2)
  ROOT dot = bf16[128,128] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 scale_subdimensions={{0,3,2},{1,5}}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("out of bounds [0, 5)")));
}

TEST_F(HloVerifierTest,
       DotGeneralScaleSubdimensionsNotDividingWithoutBlockSizes) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[100,100] parameter(0)
  rhs = f8e4m3fn[100,128] parameter(1)
  lhs_scale = f8e8m0fnu[1,1,32,4,4] parameter(2)
  ROOT dot = bf16[100,128] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 scale_subdimensions={{0,3,2},{1,4}}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must evenly divide")));
}

TEST_F(HloVerifierTest, DotGeneralScaleSubdimensionsOverflow) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[0,4000000000,4000000000] parameter(2)
  ROOT dot = bf16[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 block_sizes=1x32 scale_subdimensions={{1,2},{0}}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("overflows int64_t")));
}

TEST_F(HloVerifierTest, DotGeneralScaleSubdimensionsUnboundedDynamicScale) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,128] parameter(0)
  rhs = f8e4m3fn[128,64] parameter(1)
  lhs_scale = f8e8m0fnu[2,?] parameter(2)
  ROOT dot = bf16[64,64] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2 scale_subdimensions={{0,1},{}}}}
})"));
  EXPECT_THAT(
      CreateVerifierSupportsUnboundedDynamicParameter().Run(module.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("negative/unbounded")));
}

TEST_F(HloVerifierTest, DotGeneralSparseShape) {
  // A 1:4 sparse rhs stores K / 4 values along its contracting dimension.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = f8e4m3fn[64,256] parameter(0)
  rhs = f8e4m3fn[64,64] parameter(1)
  rhs_indices = u8[64,64] parameter(2)
  ROOT dot = f32[64,64] dot-general(lhs, rhs, rhs_indices),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sparsity_config={rhs={sparsity=1x4 dimension=0 stride=1 idx=2}}
})"));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigValid) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={strides=0x128 steps=0x8 block_sizes=1x16 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigValidF32ScaleFn) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> f32[] {
  %amax = bf16[] parameter(0)
  ROOT %amax_f32 = f32[] convert(%amax)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f32 values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigRejectsScaleIdx) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  scale = f8e8m0fnu[64,16] parameter(2)
  ROOT conv = f32[64,64] convolution(lhs, rhs, scale),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={scale_idx=2 strides=0x128 steps=0x8 block_sizes=1x16 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("scale_idx for lhs must not be set")));
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigMissingScaleFn) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={strides=0x128 steps=0x8 block_sizes=1x16 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires scale_fn")));
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigTwoSidedMissingOneScaleFn) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = bf16[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}} rhs={block_sizes=256x1 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires scale_fn")));
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigRejectsZeroIdx) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  zero = bf16[64,1] parameter(2)
  ROOT conv = f32[64,64] convolution(lhs, rhs, zero),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={zero_idx=2 block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("zero_idx for lhs is not supported")));
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigRejectsInvalidBlockSizes) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x100 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  EXPECT_THAT(
      verifier().Run(module.get()).status(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("evenly divide")));
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigRejectsNonArrayTypes) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=token values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("valid array scales_type and values_type")));
}

TEST_F(HloVerifierTest,
       ConvBlockQuantizationConfigRejectsUnreferencedCalledComputation) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
%extra_fn (amax: bf16[]) -> bf16[] {
  %amax = bf16[] parameter(0)
  %two = bf16[] constant(2.0)
  ROOT %out = bf16[] multiply(%amax, %two)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = bf16[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}} rhs={block_sizes=256x1 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%extra_fn}}}
})"));
  HloInstruction* conv = module->entry_computation()->root_instruction();
  BlockScalingConfig scaling_config = conv->block_scaling_config();
  scaling_config.clear_rhs();
  conv->set_block_scaling_config(scaling_config);
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("called_computations on convolution to be "
                                 "referenced by quantization_config")));
}

TEST_F(HloVerifierTest, DotBlockQuantizationConfigRejected) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT dot = f32[64,64] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  HloInstruction* dot = module->entry_computation()->root_instruction();
  BlockScalingConfig config;
  config.mutable_lhs()->add_block_sizes(1);
  config.mutable_lhs()->add_block_sizes(256);
  config.mutable_lhs()->mutable_quantization_config()->set_scales_type(
      F8E8M0FNU);
  config.mutable_lhs()->mutable_quantization_config()->set_values_type(
      F8E4M3FN);
  config.mutable_lhs()->mutable_quantization_config()->set_computation_idx(0);
  dot->set_block_scaling_config(config);
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("only supported on convolution")));
}

TEST_F(HloVerifierTest,
       ConvBlockQuantizationConfigF32ScaleFnWrongReturnMentionsF32) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> f16[] {
  %amax = bf16[] parameter(0)
  ROOT %out = f16[] convert(%amax)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f32 values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("bf16[] or f32[] scalar")));
}

TEST_F(HloVerifierTest, ConvBlockScalingMissingScaleIdxAndQuantizationConfig) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires scale_idx or quantization_config")));
}

TEST_F(HloVerifierTest,
       ConvBlockQuantizationConfigRejectsDynamicDimWithBlockSizeGt1) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY entry_computation {
  lhs = bf16[64,<=256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("static when > 1")));
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigThreadNameMismatch) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}, execution_thread="host"
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  HloVerifierOpts opts;
  opts.verify_call_nested_computation_thread_name = true;
  HloVerifier thread_verifier(std::move(opts));
  EXPECT_THAT(thread_verifier.Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("thread name")));
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigComputationIdxOutOfBounds) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={strides=0x128 steps=0x8 block_sizes=1x16 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  HloInstruction* conv = module->entry_computation()->root_instruction();
  BlockScalingConfig scaling_config = conv->block_scaling_config();
  scaling_config.mutable_lhs()
      ->mutable_quantization_config()
      ->set_computation_idx(1);
  conv->set_block_scaling_config(scaling_config);
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("computation_idx 1")));
}

TEST_F(HloVerifierTest, ConvBlockQuantizationConfigWrongScaleFnSignature) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
%scale_fn (amax: f32[]) -> f32[] {
  ROOT %amax = f32[] parameter(0)
}
ENTRY entry_computation {
  lhs = bf16[64,256] parameter(0)
  rhs = f8e4m3fn[256,64] parameter(1)
  ROOT conv = f32[64,64] convolution(lhs, rhs),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={strides=0x128 steps=0x8 block_sizes=1x16 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
})"));
  EXPECT_THAT(verifier().Run(module.get()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must take one bf16[] scalar")));
}

static const char* const kAddWithLayoutChangeHlo = R"(
   HloModule AddWithLayoutChange
    ENTRY AddWithLayoutChange {
      par0 = f32[3,4]{1,0} parameter(0)
      par1 = f32[3,4]{0,1} parameter(1)
      ROOT add0 = f32[3,4]{1,0} add(par0,par1)
    }
  )";

TEST_F(HloVerifierTest, AddWithLayoutChange) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kAddWithLayoutChangeHlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, ScalarIndexDynamicSlice) {
  const char* const kScalarIndexDynamicSlice = R"(
    HloModule DynamicSlice_module

    ENTRY %DynamicSlice.v5 (original_parameter: s32[2,2,258], start_index: s32[]) -> s32[2,2,258] {
      %original_parameter = s32[2,2,258] parameter(0)
      %constant = s32[] constant(0)
      %start_index = s32[] parameter(1)
      ROOT %dynamic-slice = s32[2,2,258] dynamic-slice(s32[2,2,258] %original_parameter, s32[] %constant, s32[] %constant, s32[] %start_index), dynamic_slice_sizes={2,2,258}
    }
  )";

  HloModuleConfig config;
  DebugOptions debug_options = config.debug_options();
  debug_options.set_xla_allow_scalar_index_dynamic_ops(true);
  config.set_debug_options(debug_options);

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kScalarIndexDynamicSlice, config));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, ScalarIndexDynamicUpdateSlice) {
  const char* const kScalarIndexDynamicSlice = R"(
    HloModule DynamicUpdateSlice_module

    ENTRY %DynamicUpdateSlice.v4 (input: s32[1,1,25,1], update: s32[1,1,2,1], start_index.0: s32[], start_index.1: s32[], start_index.2: s32[], start_index.3: s32[]) -> s32[1,1,25,1] {
      %input = s32[1,1,25,1]{3,2,1,0} parameter(0)
      %update = s32[1,1,2,1]{3,2,1,0} parameter(1)
      %start_index.0 = s32[] parameter(2)
      %start_index.1 = s32[] parameter(3)
      %start_index.2 = s32[] parameter(4)
      %start_index.3 = s32[] parameter(5)
      ROOT %dynamic-update-slice = s32[1,1,25,1]{3,2,1,0} dynamic-update-slice(s32[1,1,25,1]{3,2,1,0} %input, s32[1,1,2,1]{3,2,1,0} %update, s32[] %start_index.0, s32[] %start_index.1, s32[] %start_index.2, s32[] %start_index.3)
    }
  )";

  HloModuleConfig config;
  DebugOptions debug_options = config.debug_options();
  debug_options.set_xla_allow_scalar_index_dynamic_ops(true);
  config.set_debug_options(debug_options);

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kScalarIndexDynamicSlice, config));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestAllowMixedPrecision, DynamicUpdateSliceMixedPrecision) {
  const char* const kDynamicUpdateSliceMixedPrecision = R"(
    HloModule kDynamicUpdateSliceMixedPrecision

    ENTRY %entry (parameter.0: f32[32,511,2048], parameter.1: bf16[32,511,512], parameter.2: s32[], parameter.3: s32[], parameter.4: s32[]) -> bf16[32,511,2048] {
      %parameter.0 = f32[32,511,2048] parameter(0)
      %parameter.1 = bf16[32,511,512] parameter(1)
      %parameter.2 = s32[] parameter(2)
      %parameter.3 = s32[] parameter(3)
      %parameter.4 = s32[] parameter(4)
      ROOT %dus = bf16[32,511,2048] dynamic-update-slice(f32[32,511,2048] %parameter.0, bf16[32,511,512] %parameter.1, s32[] %parameter.2, s32[] %parameter.3, s32[] %parameter.4)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        kDynamicUpdateSliceMixedPrecision));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected instruction to have shape equal to "
                        "f32[32,511,2048], actual shape is bf16[32,511,2048]"));
}

TEST_F(HloVerifierTestLayoutSensitive, AddWithLayoutChangeNotAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kAddWithLayoutChangeHlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Instruction shouldn't change layouts"));
}

TEST_F(HloVerifierTestLayoutSensitive, SliceWithLayoutChangeNotAllowed) {
  const char* const kSliceWithLayoutChangeHlo = R"(
   HloModule SliceWithLayoutChange
    ENTRY SliceWithLayoutChange {
      par0 = f32[4,5]{0,1} parameter(0)
      par1 = s32[] parameter(1)
      par2 = s32[] parameter(2)
      ROOT dslice0 = f32[3,4]{1,0} dynamic-slice(par0, par1, par2),
        dynamic_slice_sizes={3,4}
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnUnverifiedModule(kSliceWithLayoutChangeHlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Instruction shouldn't change layouts"));
}

TEST_F(HloVerifierTestLayoutSensitive, ConcatWithLayoutChangeNotAllowed) {
  const char* const kConcatWithLayoutChangeHlo = R"(
   HloModule ConcatWithLayoutChange
   ENTRY ConcatWithLayoutChange {
      par0 = f32[3,5]{0,1} parameter(0)
      par1 = f32[3,3]{1,0} parameter(1)
      ROOT concat0 = f32[3,8]{1,0} concatenate(f32[3,5] par0, f32[3,3] par1),
        dimensions={1}
   }
  )";
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnUnverifiedModule(kConcatWithLayoutChangeHlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Instruction shouldn't change layouts"));
}

TEST_F(HloVerifierTestLayoutSensitive,
       ScatterIgnoreElementSizeForLayoutComparison) {
  const char* const kScatterHlo = R"(
    HloModule module
    overwrite {
      %p0 = s4[] parameter(0)
      ROOT %p1 = s4[] parameter(1)
    }

    scatter {
      %operand = s4[2048, 2048]{1,0:E(4)}  parameter(0)
      %update = s4[32, 16, 32]{2,1,0} parameter(1)
      %iota = s32[8, 4]{1,0} iota(), iota_dimension=0
      %indices = s32[32, 1]{1,0} reshape(%iota)

      ROOT %scatter = s4[2048, 2048]{1,0:E(4)} scatter(
          s4[2048, 2048]{1,0} %operand,
          s32[32, 1]{1,0} %indices,
          s4[32, 16, 32]{2,1,0} %update
        ),
        update_window_dims={1,2},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        unique_indices=false,
        indices_are_sorted=true,
        to_apply=overwrite
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kScatterHlo));
  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok());
}

TEST_F(HloVerifierTestLayoutSensitive, BitcastNeedsSameNumberOfElements) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY BitcastNeedsToBeNoOp {
   constant.0 = f32[2] constant({0.0, 0.0})
   ROOT bitcast = f32[3] bitcast(constant.0)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Bitcast cannot have different shape sizes of output "
                        "(12) and operand (8)"));
}

TEST_F(HloVerifierTest, SelectMixedPrecisionNotAllowed) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY SelectMixedPrecisionNotAllowed {
   p0 = pred[32] parameter(0)
   p1 = f32[32] parameter(1)
   p2 = bf16[32] parameter(2)
   ROOT select = f32[32] select(p0, p1, p2)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Seen floating point types of different precisions"));
}

TEST_F(HloVerifierTestAllowMixedPrecision, SelectMixedPrecisionAllowed) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY SelectMixedPrecisionAllowed {
   p0 = pred[32] parameter(0)
   p1 = f32[32] parameter(1)
   p2 = bf16[32] parameter(2)
   ROOT select = f32[32] select(p0, p1, p2)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, SelectTupleNotAllowed) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY SelectWithTuple {
    p0 = (f32[], f32[]) parameter(0)
    p1 = (f32[], f32[]) parameter(1)
    p2 = pred[] parameter(2)
    ROOT select = (f32[], f32[]) select(p2, p0, p1)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected array argument for select"));
}

TEST_F(HloVerifierTestLayoutSensitive, CopyStartAndCopyDone) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY CopyStartAndCopyDone {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    copy-start = (f32[2,3]{1,0:S(2)}, f32[2,3]{1,0:S(1)}, u32[]) copy-start(p0)
    ROOT copy-done = f32[2,3]{1,0:S(2)} copy-done(copy-start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestLayoutSensitive, CopyStartAndCopyDoneWrongLayout) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY CopyStartAndCopyDone {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    copy-start = (f32[2,3]{0,1:S(2)}, f32[2,3]{1,0:S(1)}, u32[]) copy-start(p0)
    ROOT copy-done = f32[2,3]{1,0:S(2)} copy-done(copy-start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected instruction to have shape equal to"));
}

TEST_F(HloVerifierTest, CopyStartAndCopyDoneWrongType) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY CopyStartAndCopyDone {
    p0 = f32[2,3] parameter(0)
    copy-start = f32[2,3] copy-start(p0)
    ROOT copy-done = f32[2,3] copy-done(copy-start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected instruction to have shape equal to "
                        "(f32[2,3], f32[2,3], u32[])"));
}

TEST_F(HloVerifierTest, CopyStartMultipleCopyDone) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY CopyStartAndCopyDone {
    p0 = f32[2,3] parameter(0)
    copy-start = (f32[2,3], f32[2,3], u32[]) copy-start(p0)
    copy-done.1 = f32[2,3] copy-done(copy-start)
    copy-done.2 = f32[2,3] copy-done(copy-start)
    ROOT tuple = (f32[2,3], f32[2,3]) tuple(copy-done.1, copy-done.2)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  absl::Status status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("copy-start instruction requires one consumer, found 2"));
}

TEST_F(HloVerifierTest, CopyDoneNoCopyStart) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY CopyStartAndCopyDone {
    p0 = f32[2,3] parameter(0)
    p1 = u32[] parameter(1)
    tuple = (f32[2,3], f32[2,3], u32[]) tuple(p0, p0, p1)
    ROOT copy-done = f32[2,3] copy-done(tuple)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("The operand of a copy-done instruction needs to be "
                        "copy-start, found tuple"));
}

TEST_F(HloVerifierTestLayoutSensitive, AsyncStartAndAsyncDone) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    async-start = ((f32[2,3]{1,0:S(1)}), f32[2,3]{1,0:S(2)}, u32[]) custom-call-start(p0), custom_call_target="foo"
    ROOT async-done = f32[2,3]{1,0:S(2)} custom-call-done(async-start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestLayoutSensitive, AsyncStartAndAsyncUpdateAndAsyncDone) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY AsyncStartAndAsyncUpdateAndAsyncDone {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    async-start = ((f32[2,3]{1,0:S(1)}), f32[2,3]{1,0:S(2)}, u32[]) custom-call-start(p0), custom_call_target="foo"
    async-update.1 = ((f32[2,3]{1,0:S(1)}), f32[2,3]{1,0:S(2)}, u32[]) custom-call-update(async-start)
    async-update.2 = ((f32[2,3]{1,0:S(1)}), f32[2,3]{1,0:S(2)}, u32[]) custom-call-update(async-update.1)
    ROOT async-done = f32[2,3]{1,0:S(2)} custom-call-done(async-update.2)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestLayoutSensitive,
       AsyncStartAndAsyncUpdateAndAsyncDoneWithThreadName) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY AsyncStartAndAsyncUpdateAndAsyncDone {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    async-start = ((f32[2,3]{1,0:S(1)}), f32[2,3]{1,0:S(2)}, u32[]) custom-call-start(p0), async_execution_thread="parallel_thread", custom_call_target="foo"
    async-update.1 = ((f32[2,3]{1,0:S(1)}), f32[2,3]{1,0:S(2)}, u32[]) custom-call-update(async-start)
    async-update.2 = ((f32[2,3]{1,0:S(1)}), f32[2,3]{1,0:S(2)}, u32[]) custom-call-update(async-update.1)
    ROOT async-done = f32[2,3]{1,0:S(2)} custom-call-done(async-update.2)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestLayoutSensitive,
       VerifyAsyncStartAliasConfigLayoutMismatch) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32,32]{0,1} parameter(0)
    ROOT custom-call = (f32[32,32]{1,0}) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32,32]{0,1} parameter(0)
    async-start = ((f32[32,32]{0,1}), (f32[32,32]{1,0}), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{1, 0}: (0, {})}
    async-update = ((f32[32,32]{0,1}), (f32[32,32]{1,0}), s32[]) async-update(async-start)
    ROOT async-done = (f32[32,32]{1,0}) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr(
          "Different aliasing shapes: f32[32,32]{0,1} vs f32[32,32]{1,0}"));
}

TEST_F(HloVerifierTestLayoutSensitive, VerifyCallAliasConfigLayoutMismatch) {
  const char* const hlo_string = R"(
  HloModule module

  callme {
    p0 = f32[32,32]{0,1} parameter(0)
    p1 = f32[32,32]{1,0} parameter(1)
    ROOT tuple = (f32[32,32]{1,0}) tuple(p1)
  }

  ENTRY main {
    p0 = f32[32,32]{0,1} parameter(0)
    p1 = f32[32,32]{1,0} parameter(1)
    ROOT call = (f32[32,32]{1,0}) call(p0, p1), to_apply=callme
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  Cast<HloCallInstruction>(
      module->entry_computation()->GetInstructionWithName("call"))
      ->set_output_to_operand_aliasing({{{0}, {0, {}}}});
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr(
          "Different aliasing shapes: f32[32,32]{0,1} vs f32[32,32]{1,0}"));
}

TEST_F(HloVerifierTestLayoutSensitive,
       VerifyAsyncStartAliasConfigOperandMatchesButComputationMismatches) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32,32]{0,1} parameter(0)
    ROOT custom-call = (f32[32,32]{0,1}) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32,32]{1,0} parameter(0)
    async-start = ((f32[32,32]{1,0}), (f32[32,32]{0,1}), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{0, 0}: (0, {})}
    async-update = ((f32[32,32]{1,0}), (f32[32,32]{0,1}), s32[]) async-update(async-start)
    ROOT async-done = (f32[32,32]{0,1}) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the async shape at index {0} to be a tuple "
                        "with shapes that match the prefix"));
}

TEST_F(HloVerifierTestLayoutSensitive,
       VerifyAsyncUpdateAliasConfigLayoutMismatch) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32,32]{0,1} parameter(0)
    ROOT custom-call = (f32[32,32]{0,1}) custom-call(p0),
        custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32,32]{0,1} parameter(0)
    async-start =
        ((f32[32,32]{0,1}), (f32[32,32]{0,1}), f32[32,32]{0,1}) async-start(p),
        calls=async_computation
    async-update =
        ((f32[32,32]{0,1}), (f32[32,32]{0,1}), f32[32,32]{1,0})
        async-update(async-start),
        output_to_operand_aliasing={{2}: (0, {2})}
    ROOT async-done = (f32[32,32]{0,1}) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr(
          "Different aliasing shapes: f32[32,32]{0,1} vs f32[32,32]{1,0}"));
}

TEST_F(HloVerifierTest, VerifyAsyncUpdateAliasConfigValid) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32,32] parameter(0)
    ROOT custom-call = (f32[32,32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32,32] parameter(0)
    async-start =
        ((f32[32,32]), (f32[32,32]), s32[]) async-start(p),
        calls=async_computation
    async-update =
        ((f32[32,32]), (f32[32,32]), s32[]) async-update(async-start),
        output_to_operand_aliasing={{2}: (0, {2})}
    ROOT async-done = (f32[32,32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, VerifyAsyncUpdateAliasConfigInvalidOperandNumber) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32,32] parameter(0)
    ROOT custom-call = (f32[32,32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32,32] parameter(0)
    async-start =
        ((f32[32,32]), (f32[32,32]), s32[]) async-start(p),
        calls=async_computation
    async-update =
        ((f32[32,32]), (f32[32,32]), s32[]) async-update(async-start),
        output_to_operand_aliasing={{2}: (1, {2})}
    ROOT async-done = (f32[32,32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Invalid operand number in async-update aliasing config"));
}

TEST_F(HloVerifierTest, VerifyAsyncUpdateAliasConfigInvalidOperandShapeIndex) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32,32] parameter(0)
    ROOT custom-call = (f32[32,32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32,32] parameter(0)
    async-start =
        ((f32[32,32]), (f32[32,32]), s32[]) async-start(p),
        calls=async_computation
    async-update =
        ((f32[32,32]), (f32[32,32]), s32[]) async-update(async-start),
        output_to_operand_aliasing={{2}: (0, {0})}
    ROOT async-done = (f32[32,32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Invalid operand shape index in async-update aliasing config"));
}

TEST_F(HloVerifierTest, VerifyAsyncUpdateAliasConfigInvalidOutputShapeIndex) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32,32] parameter(0)
    ROOT custom-call = (f32[32,32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32,32] parameter(0)
    async-start =
        ((f32[32,32]), (f32[32,32]), s32[]) async-start(p),
        calls=async_computation
    async-update =
        ((f32[32,32]), (f32[32,32]), s32[]) async-update(async-start),
        output_to_operand_aliasing={{0}: (0, {2})}
    ROOT async-done = (f32[32,32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Invalid output shape index in async-update aliasing config"));
}

TEST_F(HloVerifierTest, AsyncStartAndAsyncDoneWrongType) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[3,2], u32[]) custom-call-start(p0), custom_call_target="foo"
    ROOT async-done = f32[2,3] custom-call-done(async-start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  // The parser updates the async wrapped computation to match `async-done`
  // (via UpdateAsyncWrappedComputation). Consequently, the verifier now
  // detects the mismatch at `async-start` (which still has the old shape)
  // rather than at `async-done`.
  EXPECT_THAT(
      status.message(),
      HasSubstr("expects the async shape at index {1} to "
                "be a tuple with shapes that match the prefix of the async "
                "computation result shape"));
}

TEST_F(HloVerifierTest, AsyncStartMultipleAsyncDone) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    async-done.1 = f32[2,3] custom-call-done(async-start)
    async-done.2 = f32[2,3] custom-call-done(async-start)
    ROOT tuple = (f32[2,3], f32[2,3]) tuple(async-done.1, async-done.2)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("is matched by multiple async done instructions: async-done.1 "
                "and async-done.2"));
}

TEST_F(HloVerifierTest, AsyncStartWithZeroOperands_Fail) {
  const char* const hlo_string = R"(
HloModule main

async_computation.2 {
  arg.0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(arg.0)
}

ENTRY main {
  async-start.2 = ((), f32[2,3], s32[]) async-start(), calls=async_computation.2
  ROOT async-done.2 = f32[2,3] async-done(async-start.2)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("expects the operands of the previous async instruction to be "
                "fully bound"));
}

TEST_F(HloVerifierTest, AsyncUpdate_BindOutput_Tensor) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  async-start = ((f32[2,3], f32[2,3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update = ((f32[2,3], f32[2,3]), f32[3,2], s32[]) async-update(async-start)
  ROOT async-done = f32[3,2] async-done(async-update)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, AsyncUpdate_BindOutput_Tuple) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  ROOT tuple = (f32[3], f32[3]) tuple(p0, p1)
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  async-start = ((f32[3], f32[3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update.1 = ((f32[3], f32[3]), (f32[3]), s32[]) async-update(async-start)
  async-update.2 = ((f32[3], f32[3]), (f32[3], f32[3]), s32[]) async-update(async-update.1)
  ROOT tuple = (f32[3], f32[3]) async-done(async-update.2)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest,
       AsyncUpdate_OutputNotPrefixOfComputationRoot_TensorOutput) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  async-start = ((f32[2,3], f32[2,3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update = ((f32[2,3], f32[2,3]), (f32[3,2]), s32[]) async-update(async-start)
  ROOT async-done = f32[3,2] async-done(async-update)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  HloInstruction* async_update = FindInstruction(module.get(), "async-update");
  // Change output shape to something invalid (not prefix of C_root)
  // C_root is f32[3,2]. Let's make it f32[100] wrapped in tuple.
  Shape invalid_output_shape =
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {100})});
  *async_update->mutable_shape()->mutable_tuple_shapes(1) =
      invalid_output_shape;

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the async shape at index {1} to be a tuple "
                        "with shapes that match the prefix"));
}

TEST_F(HloVerifierTest,
       AsyncUpdate_OutputNotPrefixOfComputationRoot_TupleOutput) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  ROOT tuple = (f32[3], f32[3]) tuple(p0, p1)
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  async-start = ((f32[3], f32[3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update.1 = ((f32[3], f32[3]), (f32[3]), s32[]) async-update(async-start)
  async-update.2 = ((f32[3], f32[3]), (f32[3], f32[2]), s32[]) async-update(async-update.1)
  ROOT tuple = (f32[3], f32[3]) async-done(async-update.2)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the async shape at index {1} to be a tuple "
                        "with shapes that match the prefix"));
}

TEST_F(HloVerifierTest,
       AsyncUpdate_OutputNotPrefixOfComputationRoot_TupleOutput_TooMany) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  ROOT tuple = (f32[3], f32[3]) tuple(p0, p1)
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  async-start = ((f32[3], f32[3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update.1 = ((f32[3], f32[3]), (f32[3]), s32[]) async-update(async-start)
  async-update.2 = ((f32[3], f32[3]), (f32[3], f32[3], f32[2]), s32[]) async-update(async-update.1)
  ROOT tuple = (f32[3], f32[3]) async-done(async-update.2)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the async shape at index {1} to be a tuple "
                        "with shapes that match the prefix"));
}

TEST_F(HloVerifierTest,
       AsyncUpdate_OutputNotPrefixOfOperandOutput_TensorTreatedAsTuple) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  async-start = ((f32[2,3], f32[2,3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update = ((f32[2,3], f32[2,3]), (f32[3,2]), s32[]) async-update(async-start)
  async-update-2 = ((f32[2,3], f32[2,3]), (f32[3,2]), s32[]) async-update(async-update)
  ROOT async-done = f32[3,2] async-done(async-update-2)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  HloInstruction* async_update_2 =
      FindInstruction(module.get(), "async-update-2");
  // Change output shape of async-update-2 to something that doesn't have
  // operand's output (f32[3,2]) as prefix. Let's make it f32[100] wrapped in
  // tuple.
  Shape invalid_output_shape =
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {100})});
  *async_update_2->mutable_shape()->mutable_tuple_shapes(1) =
      invalid_output_shape;

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the async shape at index {1} to be a tuple "
                        "with shapes that match the prefix"));
}

TEST_F(HloVerifierTest, AsyncUpdate_OutputNotComplete_Tensor) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  async-start = ((f32[2,3], f32[2,3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update = ((f32[2,3], f32[2,3]), (), s32[]) async-update(async-start)
  async-update-2 = ((f32[2,3], f32[2,3]), (), s32[]) async-update(async-update)
  ROOT async-done = f32[3,2] async-done(async-update-2)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_OK(status);
}

TEST_F(HloVerifierTest, AsyncUpdate_OutputNotComplete_Tuple) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT tuple = (f32[2,3], f32[2,3]) tuple(p0, p1)
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  async-start = ((f32[2,3], f32[2,3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update = ((f32[2,3], f32[2,3]), (f32[2,3]), s32[]) async-update(async-start)
  ROOT async-done = (f32[2,3], f32[2,3]) async-done(async-update)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  // Late binding is allowed, so this passes now.
  EXPECT_OK(status);
}

TEST_F(HloVerifierTest, AsyncStartNoAsyncDone) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3] parameter(0)
    ROOT async-start = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Async start async-start has no matching async done"));
}

TEST_F(HloVerifierTest, AsyncStartAndAsyncUpdateNoAsyncDone) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    ROOT async-update = ((f32[2,3]), f32[2,3], u32[]) custom-call-update(async-start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Async start async-start has no matching async done"));
}

TEST_F(HloVerifierTest, AsyncStartCarriedAcrossWhileLoopPermitted) {
  const char* const hlo_string = R"(
  HloModule Module

  while_cond {
    p = ((f32[2,3]), f32[2,3], u32[]) parameter(0)
    ROOT cond = pred[] constant(true)
  }

  while_body {
    p = ((f32[2,3]), f32[2,3], u32[]) parameter(0)
    p0 = f32[2,3] get-tuple-element(p), index=1
    ROOT async-start = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
  }

  ENTRY Main {
    p0 = f32[2,3] parameter(0)
    init = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    ROOT loop = ((f32[2,3]), f32[2,3], u32[]) while(init), condition=while_cond, body=while_body
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_OK(status);
}

TEST_F(HloVerifierTest, AsyncUpdateCarriedAcrossWhileLoopPermitted) {
  const char* const hlo_string = R"(
  HloModule Module

  while_cond {
    p = ((f32[2,3]), f32[2,3], u32[]) parameter(0)
    ROOT cond = pred[] constant(true)
  }

  while_body {
    p = ((f32[2,3]), f32[2,3], u32[]) parameter(0)
    p0 = f32[2,3] get-tuple-element(p), index=1
    async-start = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    ROOT async-update = ((f32[2,3]), f32[2,3], u32[]) custom-call-update(async-start)
  }

  ENTRY Main {
    p0 = f32[2,3] parameter(0)
    start0 = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    init = ((f32[2,3]), f32[2,3], u32[]) custom-call-update(start0)
    ROOT loop = ((f32[2,3]), f32[2,3], u32[]) while(init), condition=while_cond, body=while_body
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_OK(status);
}

TEST_F(HloVerifierTest,
       AsyncStartAndAsyncUpdateCarriedAcrossWhileLoopPermitted) {
  const char* const hlo_string = R"(
  HloModule Module

  while_cond {
    p = (((f32[2,3]), f32[2,3], u32[]), ((f32[2,3]), f32[2,3], u32[])) parameter(0)
    ROOT cond = pred[] constant(true)
  }

  while_body {
    p = (((f32[2,3]), f32[2,3], u32[]), ((f32[2,3]), f32[2,3], u32[])) parameter(0)
    start_tuple = ((f32[2,3]), f32[2,3], u32[]) get-tuple-element(p), index=0
    p0 = f32[2,3] get-tuple-element(start_tuple), index=1
    async-start = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    async-update = ((f32[2,3]), f32[2,3], u32[]) custom-call-update(async-start)
    ROOT out = (((f32[2,3]), f32[2,3], u32[]), ((f32[2,3]), f32[2,3], u32[])) tuple(async-start, async-update)
  }

  ENTRY Main {
    p0 = f32[2,3] parameter(0)
    start0 = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    update0 = ((f32[2,3]), f32[2,3], u32[]) custom-call-update(start0)
    init = (((f32[2,3]), f32[2,3], u32[]), ((f32[2,3]), f32[2,3], u32[])) tuple(start0, update0)
    ROOT loop = (((f32[2,3]), f32[2,3], u32[]), ((f32[2,3]), f32[2,3], u32[])) while(init), condition=while_cond, body=while_body
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_OK(status);
}

TEST_F(HloVerifierTest, AsyncDoneNoAsyncStart) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY AsyncDoneNoAsyncStart {
    p0 = f32[2,3] parameter(0)
    p1 = u32[] parameter(1)
    tuple = ((f32[2,3]), f32[2,3], u32[]) tuple(p0, p0, p1)
    ROOT async-done = f32[2,3] custom-call-done(tuple)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Async done async-done does not trace back to an async start"));
}

TEST_F(HloVerifierTest, AsyncOps_StartBindNone_UpdateBindOneByOne_Ok) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    ROOT custom-call = f32[3,2] custom-call(p0, p1), custom_call_target="foo"
  }

  ENTRY Entry {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    async-start = ((), f32[3,2], s32[]) async-start(), calls=async_computation
    async-update-1 = ((f32[2,3]), f32[3,2], s32[]) async-update(async-start, p0)
    async-update-2 = ((f32[2,3], f32[3,2]), f32[3,2], s32[]) async-update(async-update-1, p1)
    ROOT async-done = f32[3,2] async-done(async-update-2)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AsyncOps_StartBindNone_UpdateBindAll_Ok) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    ROOT custom-call = f32[3,2] custom-call(p0, p1), custom_call_target="foo"
  }

  ENTRY Entry {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    async-start = ((), f32[3,2], s32[]) async-start(), calls=async_computation
    async-update = ((f32[2,3], f32[3,2]), f32[3,2], s32[]) async-update(async-start, p0, p1)
    ROOT async-done = f32[3,2] async-done(async-update)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AsyncOps_StartBindPrefix_UpdateBindPrefix_Ok) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    ROOT custom-call = f32[3,2] custom-call(p0, p1), custom_call_target="foo"
  }

  ENTRY Entry {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
    async-update = ((f32[2,3], f32[3,2]), f32[3,2], s32[]) async-update(async-start, p1)
    ROOT async-done = f32[3,2] async-done(async-update)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AsyncUpdateVariadicShapeMismatch) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    p1 = f32[2,3] parameter(1)
    ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
  }

  ENTRY AsyncUpdateVariadicShapeMismatch {
    p0 = f32[2,3] parameter(0)
    p1 = f32[100] parameter(1)
    async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
    async-update = ((f32[2,3], f32[2,3]), f32[3,2], s32[]) async-update(async-start, p1)
    ROOT async-done = f32[3,2] async-done(async-update)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("expects the shape of operand 1 to match the async shape at "
                "index {0, 1}"));
}

TEST_F(HloVerifierTest, AsyncUpdateShapeWrongCount) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    ROOT custom-call = f32[3,2] custom-call(p0, p1), custom_call_target="foo"
  }

  ENTRY Entry {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
    async-update = ((f32[2,3]), f32[3,2], s32[]) async-update(async-start, p1)
    ROOT async-done = f32[3,2] async-done(async-update)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("has 1 new operands, but the shape "
                                          "indicates 0 new bound parameters"));
}

TEST_F(HloVerifierTest, AsyncUpdateShapeWrongType) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    ROOT custom-call = f32[3,2] custom-call(p0, p1), custom_call_target="foo"
  }

  ENTRY Entry {
    p0 = f32[2,3] parameter(0)
    fake_p1 = f32[2,3] parameter(1)
    async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
    async-update = ((f32[2,3], f32[3,2]), f32[3,2], s32[]) async-update(async-start, fake_p1)
    ROOT async-done = f32[3,2] async-done(async-update)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("expects the shape of operand 1 to match the async shape at "
                "index {0, 1}"));
}

TEST_F(HloVerifierTest, AsyncTooFewOperands) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    ROOT custom-call = f32[3,2] custom-call(p0, p1), custom_call_target="foo"
  }

  ENTRY Entry {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3], f32[3,2]), f32[3,2], s32[]) async-start(p0), calls=async_computation
    ROOT async-done = f32[3,2] async-done(async-start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("expects 2 operands, found 1"));
}

TEST_F(HloVerifierTest, AsyncTooManyOperands) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
  }

  ENTRY Entry {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
    async-update = ((f32[2,3], f32[3,2]), f32[3,2], s32[]) async-update(async-start, p1)
    ROOT async-done = f32[3,2] async-done(async-update)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("expects the async shape at index {0} to be a tuple with "
                "shapes that match the prefix of the async computation "
                "parameter shape"));
}

TEST_F(HloVerifierTest, AsyncUpdateAndAsyncDoneNoAsyncStart) {
  const char* const hlo_string = R"(
  HloModule Module
  ENTRY AsyncUpdateAndAsyncDoneNoAsyncStart {
    p0 = f32[2,3] parameter(0)
    p1 = u32[] parameter(1)
    tuple = ((f32[2,3]), f32[2,3], u32[]) tuple(p0, p0, p1)
    async-update = ((f32[2,3]), f32[2,3], u32[]) custom-call-update(tuple)
    ROOT async-done = f32[2,3] custom-call-done(async-update)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  // The parser checks that the async-{update,done} operand is an async op,
  // so we need to invalidate it in the C++ representation.
  HloInstruction* tuple = FindInstruction(module.get(), "tuple");
  HloInstruction* async_update = FindInstruction(module.get(), "async-update");
  ASSERT_OK(async_update->ReplaceOperandWith(0, tuple));
  HloInstruction* async_done = FindInstruction(module.get(), "async-done");
  ASSERT_OK(async_done->ReplaceOperandWith(0, tuple));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Async done async-done does not trace back to an async start"));
}

TEST_F(HloVerifierTest, AsyncOpComputationParamWrongType) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    ROOT p1 = f32[3,2] parameter(1)
  }

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    async-start = ((f32[3,2], f32[3,2]), f32[3,2], u32[]) async-start(p0, p1), calls=async_computation
    ROOT async-done = f32[3,2] async-done(async-start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("expects the async shape at index {0} to be a tuple with "
                "shapes that match the prefix of the async computation "
                "parameter shape"));
}

TEST_F(HloVerifierTest, AsyncOpComputationRootWrongType) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p0 = f32[2,3] parameter(0)
    ROOT p1 = f32[3,2] parameter(1)
  }

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3] parameter(0)
    p1 = f32[3,2] parameter(1)
    async-start = ((f32[2,3], f32[3,2]), f32[2,3], u32[]) async-start(p0, p1), calls=async_computation
    ROOT async-done = f32[3,2] async-done(async-start), calls=async_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the async shape at index {1} to be a tuple "
                        "with shapes that match the prefix"));
}

TEST_F(HloVerifierTest, AsyncOpTupleWrongType) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p = f32[2,3] parameter(0)
    ROOT custom-call = f32[3,2] custom-call(p), custom_call_target="foo"
  }

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
    ROOT async-done = f32[3,2] async-done(async-start), calls=async_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  // The parser checks that the async op's shape type is valid, so we need to
  // invalidate it in the C++ representation.
  HloInstruction* async_start = FindInstruction(module.get(), "async-start");
  async_start->mutable_shape()->clear_tuple_shapes();

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("async-start (opcode: async-start) expects the async shape to "
                "be in the form of "
                "((op0_shape, op1_shape, ...), output_shape, ...)"));
}

TEST_F(HloVerifierTest, AsyncStartOperandWrongType) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p = f32[2,3] parameter(0)
    ROOT custom-call = f32[3,2] custom-call(p), custom_call_target="foo"
  }

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[3,2] parameter(0)
    async-start = ((f32[2,3]), f32[3,2], u32[]) async-start(p0), calls=async_computation
    ROOT async-done = f32[3,2] async-done(async-start), calls=async_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the shape of operand 0 to match "
                        "the async shape at index {0, 0}"));
}

TEST_F(HloVerifierTest, AsyncDoneOutputWrongType) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p = f32[2,3] parameter(0)
    ROOT custom-call = f32[3,2] custom-call(p), custom_call_target="foo"
  }

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[3,2], u32[]) async-start(p0), calls=async_computation
    ROOT async-done = f32[2,3] async-done(async-start), calls=async_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects its shape to match the async computation "
                        "result shape"));
}

TEST_F(HloVerifierTest, AsyncOpComputationNotTrivial) {
  const char* const hlo_string = R"(
  HloModule Module

  async_computation {
    p = f32[2,3] parameter(0)
    copy = f32[2,3] copy(p)
    ROOT custom-call = f32[3,2] custom-call(copy), custom_call_target="foo"
  }

  ENTRY AsyncStartAndAsyncDone {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[3,2], u32[]) async-start(p0), calls=async_computation
    ROOT async-done = f32[3,2] async-done(async-start), calls=async_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr(
          "expected to contain only the root and parameter instructions"));
}

TEST_F(HloVerifierTest, RejectsUnannotatedAsyncMultiOpComputationSendRecvOnly) {
  const char* const hlo_string = R"(
  wrapped_send_recv_1 {
    param0 = f32[] parameter(0)
    param1 = token[] parameter(1)
    send = (f32[], u32[], token[]) send(param0, param1), channel_id=1
    param2 = f32[] parameter(2)
    param3 = token[] parameter(3)
    send.1 = (f32[], u32[], token[]) send(param2, param3), channel_id=2
    param4 = token[] parameter(4)
    recv = (f32[], u32[], token[]) recv(param4), channel_id=1
    param5 = token[] parameter(5)
    recv.1 = (f32[], u32[], token[]) recv(param5), channel_id=2
    ROOT tuple = ((f32[], u32[], token[]), (f32[], u32[], token[]),
      (f32[], u32[], token[]), (f32[], u32[], token[]))
      tuple(send, send.1, recv, recv.1)
  }

  ENTRY main {
    data-1 = f32[] constant(1)
    after-all-1 = token[] after-all()
    data-2 = f32[] constant(2)
    after-all-2 = token[] after-all()
    tuple-start = ((f32[], token[], f32[], token[], token[], token[]),
      ((f32[], u32[], token[]), (f32[], u32[], token[]),
      (f32[], u32[], token[]), (f32[], u32[], token[])), s32[])
      async-start(data-1, after-all-1, data-2, after-all-2, after-all-1, after-all-2),
        calls=wrapped_send_recv_1
    tuple-done = ((f32[], u32[], token[]), (f32[], u32[], token[]),
      (f32[], u32[], token[]), (f32[], u32[], token[])) async-done(tuple-start)
    gte.4 = (f32[], u32[], token[]) get-tuple-element(tuple-done), index=2
    gte.5 = f32[] get-tuple-element(gte.4), index=0
    gte.6 = token[] get-tuple-element(gte.4), index=2
    tuple.1 = (f32[], token[]) tuple(gte.5, gte.6)
    data-out-1 = f32[] get-tuple-element(tuple.1), index=0
    gte.7 = (f32[], u32[], token[]) get-tuple-element(tuple-done), index=3
    gte.8 = f32[] get-tuple-element(gte.7), index=0
    gte.9 = token[] get-tuple-element(gte.7), index=2
    tuple.2 = (f32[], token[]) tuple(gte.8, gte.9)
    data-out-2 = f32[] get-tuple-element(tuple.2), index=0
    ROOT out = (f32[], f32[]) tuple(data-out-1, data-out-2)
    get-tuple-element = (f32[], u32[], token[]) get-tuple-element(tuple-done), index=0
    gte.1 = token[] get-tuple-element(get-tuple-element), index=2
    gte.2 = (f32[], u32[], token[]) get-tuple-element(tuple-done), index=1
    gte.3 = token[] get-tuple-element(gte.2), index=2
  }
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_THAT(
      verifier().Run(module.get()).status(),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("expected to contain only the root and parameter "
                         "instructions")));
}

TEST_F(HloVerifierTest, IotaNonArrayResult) {
  const char* const hlo_string = R"(
  HloModule IotaTupleResult

  ENTRY  kernelEntry {
    ROOT iota = () iota(), iota_dimension=24
  }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("does not support non-array result"));
}

TEST_F(HloVerifierTest, IotaNegativeDimension) {
  const char* const hlo_string = R"(
  HloModule IotaTupleResult

  ENTRY  kernelEntry {
    ROOT iota = s32[128,1001]{1,0} iota(), iota_dimension=-1
  }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("negative"));
}

TEST_F(HloVerifierTest, IotaPredResultNotAllowed) {
  const char* const hlo_string = R"(
  HloModule IotaPredResult

  ENTRY  kernelEntry {
    ROOT iota = pred[128] iota(), iota_dimension=0
  }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("got PRED"));
}

TEST_F(HloVerifierTest, SortNegativeDimension) {
  const char* const hlo_string = R"(
  HloModule SortNegativeDimension

  compare {
    p.0.lhs = f32[] parameter(0)
    p.0.rhs = f32[] parameter(1)
    ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
  }

  ENTRY main {
    x = f32[4,8] parameter(0)
    ROOT sorted = f32[4,8] sort(x), dimensions={-1}, to_apply=compare
  }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Expected the sort_dimension -1 of sort to be "
                                 "non-negative and smaller than the rank 2")));
}

TEST_F(HloVerifierTest, SortKeyValueDimensionOutOfRange) {
  const char* const hlo_string = R"(
  HloModule SortKeyValueDimensionOutOfRange

  compare {
    p.0.lhs = f32[] parameter(0)
    p.0.rhs = f32[] parameter(1)
    p.1.lhs = s32[] parameter(2)
    p.1.rhs = s32[] parameter(3)
    ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
  }

  ENTRY main {
    keys = f32[4,8] parameter(0)
    values = s32[4,8] parameter(1)
    ROOT sorted = (f32[4,8], s32[4,8]) sort(keys, values), dimensions={2}, to_apply=compare
  }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Expected the sort_dimension 2 of sort to be "
                                 "non-negative and smaller than the rank 2")));
}

static const char* const kMapOperandComputationMismatchHlo = R"(
  HloModule MapOperandComputationMismatch

  Computation {
    param0 = f32[] parameter(0)
    constant = f32[] constant(1)
    ROOT add = f32[] add(param0, constant)
  }

  ENTRY kernelEntry {
  param = f64[] parameter(0)
  ROOT map = f32[] map(param), dimensions={}, to_apply=Computation
})";

TEST_F(HloVerifierTest, MapOperandComputationMismatch) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        kMapOperandComputationMismatchHlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr(
          "Shape mismatch between to_apply computation parameter and operand"));
}

TEST_F(HloVerifierTestAllowMixedPrecision, MapOperandComputationMismatch) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kMapOperandComputationMismatchHlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

static const char* const kReduceOperandComputationMismatchHlo = R"(
  HloModule ReduceOperandComputationMismatch
  computation {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }

  ENTRY kernelEntry {
    arg0 = f16[64,64,224,224]{3,2,1,0} parameter(0)
    constant = f16[] constant(0)
    reduce = f16[64]{0} reduce(arg0, constant), dimensions={0,2,3}, to_apply=computation
  })";

TEST_F(HloVerifierTest, ReduceOperandComputationMismatch) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        kReduceOperandComputationMismatchHlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected instruction to have shape equal to f32[64]"));
}

TEST_F(HloVerifierTestAllowMixedPrecision, ReduceOperandComputationMismatch) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kReduceOperandComputationMismatchHlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

std::string ReplicaGroupsStr(std::vector<std::vector<int64_t>> replica_groups) {
  std::vector<std::string> replica_group_strs;
  replica_group_strs.reserve(replica_groups.size());
  for (const auto& g : replica_groups) {
    replica_group_strs.push_back(
        absl::StrFormat("{%s}", absl::StrJoin(g, ",")));
  }
  return absl::StrFormat("{%s}", absl::StrJoin(replica_group_strs, ", "));
}

int64_t ReplicaCount(const std::vector<std::vector<int64_t>>& replica_groups) {
  int64_t replica_count = 0;
  for (auto group : replica_groups) {
    replica_count += group.size();
  }
  return replica_count;
}

absl::StatusOr<std::unique_ptr<HloModule>> MakeCollectiveCommOpComputation(
    std::vector<std::vector<int64_t>> replica_groups,
    std::optional<int64_t> replica_count, std::optional<int64_t> num_partitions,
    absl::string_view other_attributes, absl::string_view template_str) {
  HloModuleConfig config;
  config.set_replica_count(
      replica_count.value_or(ReplicaCount(replica_groups)));
  config.set_num_partitions(num_partitions.value_or(1));
  return ParseAndReturnUnverifiedModule(
      absl::StrReplaceAll(
          template_str,
          {{"REPLICA_GROUPS", ReplicaGroupsStr(replica_groups)},
           {"OTHER_ATTRIBUTES", other_attributes.empty()
                                    ? ""
                                    : absl::StrCat(",", other_attributes)}}),
      config);
}

absl::StatusOr<std::unique_ptr<HloModule>> MakeAllReduceComputation(
    std::vector<std::vector<int64_t>> replica_groups,
    std::optional<int64_t> replica_count = std::nullopt,
    std::optional<int64_t> num_partitions = std::nullopt,
    absl::string_view other_attributes = "") {
  const char* kTemplate = R"(
  HloModule test
  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }
  ENTRY entry {
    p = f32[128]{0} parameter(0)
    crs = f32[128]{0} all-reduce(p), to_apply=add, replica_groups=REPLICA_GROUPS
                                     OTHER_ATTRIBUTES
  })";
  return MakeCollectiveCommOpComputation(replica_groups, replica_count,
                                         num_partitions, other_attributes,
                                         kTemplate);
}

TEST_F(HloVerifierTest, AllReduce_NoReplicaGroupsOK) {
  ASSERT_OK_AND_ASSIGN(auto module, MakeAllReduceComputation({}));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AllReduce_DifferentGroupSizesOk) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       MakeAllReduceComputation({{0}, {1, 3}, {2}}));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AllReduce_EmptyReplicaGroup) {
  ASSERT_OK_AND_ASSIGN(auto module, MakeAllReduceComputation({{0}, {}}));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("empty replica group"));
}

TEST_F(HloVerifierTest, AllReduce_RepeatedReplicaId) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       MakeAllReduceComputation({{0, 1}, {2, 3}, {4, 0}}));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Replica 0 is repeated"));
}

TEST_F(HloVerifierTest, AllReduce_MissingReplicaId) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       MakeAllReduceComputation({{0, 1}, {2, 3}, {5, 6}}));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Replica 6 is out of range"));
}

TEST_F(HloVerifierTest, AllReduce_NotEnougReplicasInGroupConfig) {
  ASSERT_OK_AND_ASSIGN(auto module, MakeAllReduceComputation({{0, 1}}, 8));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("In cross_replica mode, replica groups should contain "
                        "8 replicas, but found 2"));
}

TEST_F(HloVerifierTest, AllReduce_TooManyReplicasInGroupConfig) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       MakeAllReduceComputation({{0, 1}, {2, 3}}, 2));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("In cross_replica mode, replica groups should contain "
                        "2 replicas, but found 4"));
}

TEST_F(HloVerifierTest, AllReduce_CrossReplicaAndPartition_Invalid) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      MakeAllReduceComputation({{0, 1}, {2, 3}}, 2, 1, "channel_id=1"));
  EXPECT_THAT(
      verifier().Run(module.get()).status().message(),
      HasSubstr(
          "In cross_replica_and_partition mode, replica groups should contain "
          "2 replicas, but found 4"));
}

TEST_F(HloVerifierTest, AllReduce_CrossReplicaAndPartition_Valid) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      MakeAllReduceComputation({{0, 1}, {2, 3}}, 4, 1, "channel_id=1"));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AllReduce_FlattenedID_Invalid) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      MakeAllReduceComputation({{0, 1}, {2, 3}}, 1, 2,
                               "channel_id=1, use_global_device_ids=true"));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("In flattened_id mode, replica groups should contain "
                        "2 flattened IDs, but found 4"));
}

TEST_F(HloVerifierTest, AllReduce_FlattenedID_Valid) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      MakeAllReduceComputation({{0, 1}, {2, 3}}, 2, 2,
                               "channel_id=1, use_global_device_ids=true"));
  ASSERT_OK(verifier().Run(module.get()).status());
}

absl::StatusOr<std::unique_ptr<HloModule>> MakeCollectiveReduceComputation(
    std::vector<std::vector<int64_t>> replica_groups,
    std::optional<int64_t> replica_count = std::nullopt,
    std::optional<int64_t> num_partitions = std::nullopt,
    absl::string_view other_attributes = "") {
  const char* kTemplate = R"(
  HloModule test
  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }
  ENTRY entry {
    p = f32[128]{0} parameter(0)
    cr = f32[128]{0} collective-reduce(p), to_apply=add, replica_groups=REPLICA_GROUPS
                                           OTHER_ATTRIBUTES
  })";
  return MakeCollectiveCommOpComputation(replica_groups, replica_count,
                                         num_partitions, other_attributes,
                                         kTemplate);
}

TEST_F(HloVerifierTest, CollectiveReduce_NoReplicaGroupsOK) {
  ASSERT_OK_AND_ASSIGN(auto module, MakeCollectiveReduceComputation({}));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, CollectiveReduce_EmptyReplicaGroup) {
  ASSERT_OK_AND_ASSIGN(auto module, MakeCollectiveReduceComputation({{0}, {}}));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("empty replica group"));
}

TEST_F(HloVerifierTest, CollectiveReduce_RepeatedReplicaId) {
  ASSERT_OK_AND_ASSIGN(
      auto module, MakeCollectiveReduceComputation({{0, 1}, {2, 3}, {4, 0}}));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Replica 0 is repeated"));
}

TEST_F(HloVerifierTest, CollectiveReduce_CrossReplicaAndPartition_Valid) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      MakeCollectiveReduceComputation({{0, 1}, {2, 3}}, 4, 1, "channel_id=1"));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, CollectiveReduce_FlattenedID_Valid) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      MakeCollectiveReduceComputation(
          {{0, 1}, {2, 3}}, 2, 2, "channel_id=1, use_global_device_ids=true"));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, CollectiveReduce_DynamicRootValid) {
  const char* const kModuleStr = R"(
  HloModule test
  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }
  ENTRY entry {
    p0 = f32[128]{0} parameter(0)
    roots = s32[1]{0} parameter(1)
    ROOT cr = f32[128]{0} collective-reduce(p0, roots), replica_groups={},
                          has_dynamic_root=true, to_apply=add
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AllReduceStartAndDone) {
  const char* const kModuleStr = R"(
  HloModule test
  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }
  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    start = f32[2,3] all-reduce-start(p0), to_apply=add
    ROOT done = f32[2,3] all-reduce-done(start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, AllReduceStartAndDoneWrongType) {
  const char* const kModuleStr = R"(
  HloModule test
  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }
  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    start = (f32[2,3], f32[2,3]) all-reduce-start(p0), to_apply=add
    ROOT done = f32[2,3] all-reduce-done(start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  EXPECT_THAT(status.message(),
              HasSubstr("Expected instruction to have shape equal to "
                        "f32[2,3]"));
}

TEST_F(HloVerifierTest, AllReduceStartAndMultipleDone) {
  const char* const kModuleStr = R"(
  HloModule test
  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }
  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    start = (f32[2,3], f32[2,3]) all-reduce-start(p0), to_apply=add
    done1 = f32[2,3] all-reduce-done(start)
    ROOT done2 = f32[2,3] all-reduce-done(start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("all-reduce-start instruction requires one consumer, found 2"));
}

TEST_F(HloVerifierTest, AllReduceDoneWithoutStart) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    p1 = u32[] parameter(1)
    tuple = (f32[2,3], f32[2,3], u32[], u32[]) tuple(p0, p0, p1, p1)
    ROOT done = f32[2,3] all-reduce-done(tuple)
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("The operand of a all-reduce-done instruction "
                        "needs to be all-reduce-start, found tuple"));
}

TEST_F(HloVerifierTest, AllGatherStartAndDone) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    start = (f32[2,3], f32[4,3]) all-gather-start(p0), dimensions={0},
      replica_groups={{0,1}}
    ROOT done = f32[4,3] all-gather-done(start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
}

TEST_F(HloVerifierTest, AllGatherStartAndMultipleDone) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    start = (f32[2,3], f32[4,3]) all-gather-start(p0), dimensions={0},
      replica_groups={{0,1}}
    done1 = f32[4,3] all-gather-done(start)
    ROOT done2 = f32[4,3] all-gather-done(start)
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("all-gather-start instruction requires one consumer, found 2"));
}

absl::StatusOr<std::unique_ptr<HloModule>> MakeAllToAllComputation(
    std::vector<std::vector<int64_t>> replica_groups,
    std::optional<int64_t> replica_count = std::nullopt,
    std::optional<int64_t> num_partitions = std::nullopt,
    absl::string_view other_attributes = "") {
  const char* kTemplate = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128]{0} parameter(0)
    p1 = f32[128]{0} parameter(1)
    a2a = (f32[128], f32[128]) all-to-all(p0, p1), replica_groups=REPLICA_GROUPS
                                                   OTHER_ATTRIBUTES
  })";
  return MakeCollectiveCommOpComputation(replica_groups, replica_count,
                                         num_partitions, other_attributes,
                                         kTemplate);
}

TEST_F(HloVerifierTest, AllToAll_NoReplicaGroupsOK) {
  ASSERT_OK_AND_ASSIGN(auto module, MakeAllToAllComputation({}, 2));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AllToAll_EmptyReplicaGroup) {
  ASSERT_OK_AND_ASSIGN(auto module, MakeAllToAllComputation({{0, 1}, {}}));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("cannot have an empty replica group"));
}

TEST_F(HloVerifierTest, AllToAll_RepeatedReplicaId) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       MakeAllToAllComputation({{0, 1}, {2, 3}, {4, 0}}));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Replica 0 is repeated"));
}

TEST_F(HloVerifierTest, AllToAll_MissingReplicaId) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       MakeAllToAllComputation({{0, 1}, {2, 3}, {5, 6}}));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Replica 6 is out of range"));
}

TEST_F(HloVerifierTest, AllToAll_UniformSizeOfReplicasInGroup) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       MakeAllToAllComputation({{0, 1}, {2}, {3, 4}}));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Replica groups expected to be of uniform size"));
}

TEST_F(HloVerifierTest, AllToAll_CrossPartition_Invalid) {
  ASSERT_OK_AND_ASSIGN(auto module, MakeAllToAllComputation({{0, 1}, {2, 3}}, 1,
                                                            2, "channel_id=1"));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("In cross_partition mode, replica groups should "
                        "contain 2 partitions, but found 4"));
}

TEST_F(HloVerifierTest, AllToAll_CrossPartition_Valid) {
  ASSERT_OK_AND_ASSIGN(auto module, MakeAllToAllComputation({{0, 1}, {2, 3}}, 1,
                                                            4, "channel_id=1"));
  ASSERT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AllToAll_LayoutConstrained) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128,4]{0,1} parameter(0)
    p1 = f32[128,4]{1,0} parameter(1)
    ROOT a2a = (f32[128,4]{0,1}, f32[128,4]{1,0}) all-to-all(p0, p1),
      replica_groups={{0,1}}, constrain_layout=true
  }
  )";
  HloModuleConfig config;
  config.set_replica_count(2);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("HLO all-to-all has operands with different shapes"));
}

TEST_F(HloVerifierTestLayoutSensitive, AllToAll_DifferentOperandLayouts) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128,4]{0,1} parameter(0)
    p1 = f32[128,4]{1,0} parameter(1)
    ROOT a2a = (f32[128,4]{0,1}, f32[128,4]{1,0}) all-to-all(p0, p1),
      replica_groups={{0,1}}
  }
  )";
  HloModuleConfig config;
  config.set_replica_count(2);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("HLO all-to-all has operands with different shapes"));
}

TEST_F(HloVerifierTest,
       AllToAll_DifferentOperandLayoutsBeforeLayoutAssignment) {
  // Layout-insensitive passes may leave tuple all-to-all operands with
  // different layouts; this is fine until layouts are assigned.
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128,4]{0,1} parameter(0)
    p1 = f32[128,4]{1,0} parameter(1)
    ROOT a2a = (f32[128,4]{0,1}, f32[128,4]{1,0}) all-to-all(p0, p1),
      replica_groups={{0,1}}
  }
  )";
  HloModuleConfig config;
  config.set_replica_count(2);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AllToAll_DifferentOperandDimensions) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128,4] parameter(0)
    p1 = f32[128,8] parameter(1)
    ROOT a2a = (f32[128,4], f32[128,8]) all-to-all(p0, p1),
      replica_groups={{0,1}}
  }
  )";
  HloModuleConfig config;
  config.set_replica_count(2);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("HLO all-to-all has operands with different shapes"));
}

TEST_F(HloVerifierTest, AllToAll_OperandCountMismatchWithReplicaGroupSize) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128,4] parameter(0)
    p1 = f32[128,4] parameter(1)
    ROOT a2a = (f32[128,4], f32[128,4], f32[128,4]) all-to-all(p0, p1, p1),
      replica_groups={{0,1}}
  }
  )";
  HloModuleConfig config;
  config.set_replica_count(2);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("hlo->operand_count() == split_count"));
}

TEST_F(HloVerifierTest, CollectivePermuteSameSourceTwice) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128] parameter(0)
    ROOT permute = f32[128] collective-permute(p0),
      source_target_pairs={{0,1}, {0,2}, {1,0}}
  }
  )";
  HloModuleConfig config;
  config.set_replica_count(3);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Source 0 appears more than once"));
}

TEST_F(HloVerifierTest, CollectivePermuteSameTargetTwice) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128] parameter(0)
    ROOT permute = f32[128] collective-permute(p0),
      source_target_pairs={{0,2}, {1,2}, {2,0}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Target 2 appears more than once"));
}

TEST_F(HloVerifierTest, CollectivePermuteMultipeOperands) {
  absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128] parameter(0)
    p1 = f32[128] parameter(1)
    p2 = f32[128] parameter(2)
    p3 = f32[128] parameter(3)
    ROOT permute = (f32[128], f32[128], f32[128], f32[128]) collective-permute(
      p0, p1, p2, p3), source_target_pairs={{0,1}, {1,2}, {2,0}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, CollectivePermuteSameSourceTooManyTimes) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    replica_id = u32[] replica-id()
    broadcast.0 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] replica_id), dimensions={}
    constant.1 = u32[] constant(1000)
    broadcast.1 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] constant.1), dimensions={}
    constant.2 = s32[] constant(0)
    constant.3 = s32[] constant(1)
    tuple.2 = (s32[],s32[],s32[]) tuple(constant.2, constant.2, constant.2)
    tuple.3 = (s32[],s32[],s32[]) tuple(constant.3, constant.2, constant.2)
    tuple.4 = ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple((s32[],s32[],s32[]) tuple.2, (s32[],s32[],s32[]) tuple.3)
    ROOT collective-permute = u32[2,8,128]{2,1,0:T(2,128)} collective-permute(u32[2,8,128] broadcast.0, u32[2,8,128] broadcast.1, ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.4, ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.4), source_target_pairs={{0,1},{1,2},{2,3},{3,0},{0,3},{0,2},{2,1},{1,0}}, slice_sizes={{1,8,128},{1,8,128}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Source 0 appears more than 2 times in instruction's "
                        "source-target pairs:"));
}

TEST_F(HloVerifierTest, CollectivePermuteSameTargetTooManyTimes) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    replica_id = u32[] replica-id()
    broadcast.0 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] replica_id), dimensions={}
    constant.1 = u32[] constant(1000)
    broadcast.1 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] constant.1), dimensions={}
    constant.2 = s32[] constant(0)
    constant.3 = s32[] constant(1)
    tuple.2 = (s32[],s32[],s32[]) tuple(constant.2, constant.2, constant.2)
    tuple.3 = (s32[],s32[],s32[]) tuple(constant.3, constant.2, constant.2)
    tuple.4 = ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple((s32[],s32[],s32[]) tuple.2, (s32[],s32[],s32[]) tuple.3)
    ROOT collective-permute = u32[2,8,128]{2,1,0:T(2,128)} collective-permute(u32[2,8,128] broadcast.0, u32[2,8,128] broadcast.1, ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.4, ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.4), source_target_pairs={{0,1},{1,2},{2,3},{3,0},{0,3},{3,2},{2,3},{1,0}}, slice_sizes={{1,8,128},{1,8,128}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Target 3 appears more than 2 times in instruction's "
                        "source-target pairs:"));
}

TEST_F(HloVerifierTest, CollectivePermuteUnmatchingSourceTarget) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    replica_id = u32[] replica-id()
    broadcast.0 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] replica_id), dimensions={}
    constant.1 = u32[] constant(1000)
    broadcast.1 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] constant.1), dimensions={}
    broadcast.2 = u32[4,8,128]{2,1,0:T(2,128)} broadcast(u32[] constant.1), dimensions={}
    constant.2 = s32[] constant(0)
    constant.3 = s32[] constant(1)
    tuple.output = (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) tuple(u32[2,8,128]{2,1,0:T(2,128)} broadcast.1, u32[4,8,128]{2,1,0:T(2,128)} broadcast.2)
    tuple.2 = (s32[],s32[],s32[]) tuple(constant.2, constant.2, constant.2)
    tuple.3 = (s32[],s32[],s32[]) tuple(constant.3, constant.2, constant.2)
    tuple.4 = ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple((s32[],s32[],s32[]) tuple.2, (s32[],s32[],s32[]) tuple.3)
    constant.4 = s32[] constant(2)
    tuple.5 = (s32[],s32[],s32[]) tuple(constant.4, constant.2, constant.2)
    tuple.6 = ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple((s32[],s32[],s32[]) tuple.2, (s32[],s32[],s32[]) tuple.5)
    tuple.9 = (((s32[],s32[],s32[]), (s32[],s32[],s32[])), ((s32[],s32[],s32[]), (s32[],s32[],s32[]))) tuple(((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.4, ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.6)
    ROOT collective-permute.53 = (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) collective-permute(u32[2,8,128]{2,1,0:T(2,128)} broadcast.0, (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) tuple.output, ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.4, (((s32[],s32[],s32[]), (s32[],s32[],s32[])), ((s32[],s32[],s32[]), (s32[],s32[],s32[]))) tuple.9), source_target_pairs={{0,1},{1,2},{2,3},{3,0},{0,3},{3,2},{2,1},{1,0}}, slice_sizes={{1,8,128},{1,8,128},{2,8,128},{2,8,128}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Unmatching input buffers and output buffers"));
}

TEST_F(HloVerifierTest, CollectivePermuteUnmatchingInputAndInputOffset) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    replica_id = u32[] replica-id()
    broadcast.0 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] replica_id), dimensions={}
    constant.1 = u32[] constant(1000)
    broadcast.1 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] constant.1), dimensions={}
    broadcast.2 = u32[4,8,128]{2,1,0:T(2,128)} broadcast(u32[] constant.1), dimensions={}
    constant.2 = s32[] constant(0)
    constant.3 = s32[] constant(1)
    tuple.input = (u32[2,8,128]{2,1,0:T(2,128)}, u32[2,8,128]{2,1,0:T(2,128)}) tuple(u32[2,8,128]{2,1,0:T(2,128)} broadcast.0, u32[2,8,128]{2,1,0:T(2,128)} broadcast.0)
    tuple.output = (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) tuple(u32[2,8,128]{2,1,0:T(2,128)} broadcast.1, u32[4,8,128]{2,1,0:T(2,128)} broadcast.2)
    tuple.2 = (s32[],s32[],s32[]) tuple(constant.2, constant.2, constant.2)
    tuple.3 = (s32[],s32[],s32[]) tuple(constant.3, constant.2, constant.2)
    tuple.4 = ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple((s32[],s32[],s32[]) tuple.2, (s32[],s32[],s32[]) tuple.3)
    constant.4 = s32[] constant(2)
    tuple.5 = (s32[],s32[],s32[]) tuple(constant.4, constant.2, constant.2)
    tuple.6 = ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple((s32[],s32[],s32[]) tuple.2, (s32[],s32[],s32[]) tuple.5)
    tuple.9 = (((s32[],s32[],s32[]), (s32[],s32[],s32[])), ((s32[],s32[],s32[]), (s32[],s32[],s32[]))) tuple(((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.4, ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.6)
    ROOT collective-permute.53 = (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) collective-permute((u32[2,8,128]{2,1,0:T(2,128)}, u32[2,8,128]{2,1,0:T(2,128)}) tuple.input, (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) tuple.output, (s32[],s32[],s32[]) tuple.3, (((s32[],s32[],s32[]), (s32[],s32[],s32[])), ((s32[],s32[],s32[]), (s32[],s32[],s32[]))) tuple.9), source_target_pairs={{0,1},{1,2},{2,3},{3,0},{0,3},{3,2},{2,1},{1,0}}, slice_sizes={{1,8,128},{1,8,128},{2,8,128},{2,8,128}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Unmatching input buffers and input offset."));
}

TEST_F(HloVerifierTest, CollectivePermuteUnmatchingOutputAndOutputOffset) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    replica_id = u32[] replica-id()
      broadcast.0 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] replica_id), dimensions={}
      constant.1 = u32[] constant(1000)
      broadcast.1 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(u32[] constant.1), dimensions={}
      broadcast.2 = u32[4,8,128]{2,1,0:T(2,128)} broadcast(u32[] constant.1), dimensions={}
      constant.2 = s32[] constant(0)
      constant.3 = s32[] constant(1)
      tuple.input = (u32[2,8,128]{2,1,0:T(2,128)}, u32[2,8,128]{2,1,0:T(2,128)}) tuple(u32[2,8,128]{2,1,0:T(2,128)} broadcast.0, u32[2,8,128]{2,1,0:T(2,128)} broadcast.0)
      tuple.output = (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) tuple(u32[2,8,128]{2,1,0:T(2,128)} broadcast.1, u32[4,8,128]{2,1,0:T(2,128)} broadcast.2)
      tuple.2 = (s32[],s32[],s32[]) tuple(constant.2, constant.2, constant.2)
      tuple.3 = (s32[],s32[],s32[]) tuple(constant.3, constant.2, constant.2)
      tuple.4 = ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple((s32[],s32[],s32[]) tuple.2, (s32[],s32[],s32[]) tuple.3)
      constant.4 = s32[] constant(2)
      tuple.5 = (s32[],s32[],s32[]) tuple(constant.4, constant.2, constant.2)
      tuple.7 = ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple((s32[],s32[],s32[]) tuple.2, (s32[],s32[],s32[]) tuple.2)
      tuple.8 = (((s32[],s32[],s32[]), (s32[],s32[],s32[])), ((s32[],s32[],s32[]), (s32[],s32[],s32[]))) tuple(((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.4, ((s32[],s32[],s32[]), (s32[],s32[],s32[])) tuple.7)
      ROOT collective-permute.53 = (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) collective-permute((u32[2,8,128]{2,1,0:T(2,128)}, u32[2,8,128]{2,1,0:T(2,128)}) tuple.input, (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) tuple.output, (((s32[],s32[],s32[]), (s32[],s32[],s32[])), ((s32[],s32[],s32[]), (s32[],s32[],s32[]))) tuple.8, (s32[],s32[],s32[]) tuple.2), source_target_pairs={{0,1},{1,2},{2,3},{3,0},{0,3},{3,2},{2,1},{1,0}}, slice_sizes={{1,8,128},{1,8,128},{2,8,128},{2,8,128}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Unmatching output buffers and output offset."));
}

TEST_F(HloVerifierTest, CollectivePermuteCrossReplicaSourceOOR) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128] parameter(0)
    ROOT permute = f32[128] collective-permute(p0),
      source_target_pairs={{5,2}, {1,2}, {2,0}}
  }
  )";
  HloModuleConfig config;
  config.set_replica_count(3);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  const std::string error_message(
      verifier().Run(module.get()).status().message());
  EXPECT_THAT(error_message, HasSubstr("Source 5"));
  EXPECT_THAT(error_message, HasSubstr("must be < 3"));
}

TEST_F(HloVerifierTest, CollectivePermuteCrossReplicaTargetOOR) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128] parameter(0)
    ROOT permute = f32[128] collective-permute(p0),
      source_target_pairs={{0,1}, {1,2}, {2,7}}
  }
  )";
  HloModuleConfig config;
  config.set_replica_count(3);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  const std::string error_message(
      verifier().Run(module.get()).status().message());
  EXPECT_THAT(error_message, HasSubstr("Target 7"));
  EXPECT_THAT(error_message, HasSubstr("must be < 3"));
}

TEST_F(HloVerifierTest, CollectivePermuteCrossPartitionSourceOOR) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128] parameter(0)
    ROOT permute = f32[128] collective-permute(p0),
      source_target_pairs={{5,2}, {1,2}, {2,0}}, channel_id=1
  }
  )";
  HloModuleConfig config;
  config.set_num_partitions(3);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  const std::string error_message(
      verifier().Run(module.get()).status().message());
  EXPECT_THAT(error_message, HasSubstr("Source 5"));
  EXPECT_THAT(error_message, HasSubstr("must be < 3"));
}

TEST_F(HloVerifierTest, CollectivePermuteCrossPartitionTargetOOR) {
  const char* const kModuleStr = R"(
  HloModule test
  ENTRY entry {
    p0 = f32[128] parameter(0)
    ROOT permute = f32[128] collective-permute(p0),
      source_target_pairs={{0,2}, {1,7}, {2,0}}, channel_id=1
  }
  )";
  HloModuleConfig config;
  config.set_num_partitions(3);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  const std::string error_message(
      verifier().Run(module.get()).status().message());
  EXPECT_THAT(error_message, HasSubstr("Target 7"));
  EXPECT_THAT(error_message, HasSubstr("must be < 3"));
}

TEST_F(HloVerifierTest, CollectivePermuteAsyncMixedPrecisionOperandsAllowed) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      p0 = f32[128] parameter(0)
      p1 = bf16[128] parameter(1)
      permute-start = ((f32[128], bf16[128]), (f32[128], bf16[128])) collective-permute-start(p0, p1),
        source_target_pairs={{0,1}, {1,0}}, channel_id=1
      ROOT permute-done = (f32[128], bf16[128]) collective-permute-done(permute-start)
    }
    )";
  HloModuleConfig config;
  config.set_num_partitions(2);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, CollectivePermuteMixedPrecisionOperandsAllowed) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      p0 = f32[128] parameter(0)
      p1 = bf16[128] parameter(1)
      ROOT permute = (f32[128], bf16[128]) collective-permute(p0, p1),
        source_target_pairs={{0,1}, {1,0}}, channel_id=1
    }
    )";
  HloModuleConfig config;
  config.set_num_partitions(2);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, FusionMoreOperandsThanParameters) {
  const char* const kModuleStr = R"(
  HloModule test

  fused_computation {
    ROOT p0 = f32[10] parameter(0)
  }

  ENTRY entry {
    p0 = f32[10] parameter(0)
    p1 = f32[10] parameter(1)
    ROOT out = f32[10] fusion(p0, p1), kind=kInput, calls=fused_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, FusionLessOperandsThanParameters) {
  const char* const kModuleStr = R"(
  HloModule test

  fused_computation {
    p0 = f32[10] parameter(0)
    p1 = f32[10] parameter(1)
    ROOT out = f32[10] add(p0, p1)
  }

  ENTRY entry {
    p0 = f32[10] parameter(0)
    ROOT out = f32[10] fusion(p0), kind=kInput, calls=fused_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("greater than the number of operands"));
}

TEST_F(HloVerifierTest, FusionShapeVerifier) {
  const char* const kModuleStr = R"(
  HloModule test

  fused_computation {
    ROOT p0 = f32[10,10] parameter(0)
  }

  ENTRY entry {
    p0 = f32[10,10] parameter(0)
    ROOT out = f32[10] fusion(p0), kind=kInput, calls=fused_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("Fused computation shape"));
}

TEST_F(HloVerifierTest, FusionThreadVerifier) {
  const char* const kModuleStr = R"(
  HloModule test

  fused_computation {
    ROOT p0 = f32[8,12] parameter(0)
  }, execution_thread="parallel_thread"

  ENTRY entry {
    p0 = f32[8,12] parameter(0)
    ROOT out = f32[8,12] fusion(p0), kind=kInput, calls=fused_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("expects parent computation thread name same as called "
                        "computation's thread name"));
}

TEST_F(HloVerifierTest, FusionNestedComputationThreadVerifier) {
  const char* const kModuleStr = R"(
  HloModule test

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }, execution_thread="parallel_thread"

  fused_computation {
    p0 = f32[8,12] parameter(0)
    p1 = f32[8,12] parameter(1)
    crs0 = f32[8,12] all-reduce(p1), replica_groups={}, to_apply=add
    ROOT result = add(p0, crs0)
  }

  ENTRY entry {
    p0 = f32[8,12] parameter(0)
    p1 = f32[8,12] parameter(1)
    ROOT out = f32[8,12] fusion(p0, p1), kind=kInput, calls=fused_computation
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));

  absl::Status status =
      HloVerifier{HloVerifierOpts{}.VerifyCallNestedComputationThreadName()}
          .Run(module.get())
          .status();

  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("crs0 to_apply computation execution thread does not match "
                "(parallel_thread vs main)"));
}

TEST_F(HloVerifierTest, AllReduceVerifier) {
  const char* const kModuleStr = R"(
  HloModule test

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY entry {
    input = f32[8,12]{0,1} parameter(0)
    crs0 = f32[8,12]{0,1} all-reduce(input), replica_groups={}, to_apply=add
    crs1 = f32[8,12]{0,1} all-reduce(input), replica_groups={}, to_apply=add,
      constrain_layout=true
    ROOT result = (f32[8,12]{0,1}, f32[8,12]{0,1}) tuple(crs0, crs1)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(
      verifier().Run(module.get()).status().message(),
      HasSubstr("mix of layout constrained and unconstrained AllReduce"));
}

TEST_F(HloVerifierTest, ChannelVerifier) {
  const char* const kModuleStr = R"(
  HloModule test

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY entry {
    %input = f32[8,12] parameter(0)
    %token0 = token[] after-all()
    %send = (f32[8,12], u32[], token[]) send(%input, %token0), channel_id=1
    %send-done = token[] send-done(%send), channel_id=1
    %crs = f32[8,12] all-reduce(%input), replica_groups={}, to_apply=add,
      channel_id=1
    ROOT result = (f32[8,12]{0,1}, f32[8,12]{0,1}) tuple(%input, %crs)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  ASSERT_OK(verifier().Run(module.get()));
}

TEST_F(HloVerifierTest, ChannelVerifierPartiallyPipelinedAsyncRecv) {
  const char* const kModuleStr = R"(
    HloModule test

    while_body {
      param = ((f32[16], u32[], token[])) parameter(0)
      prev_recv = (f32[16], u32[], token[]) get-tuple-element(param), index=0
      recv_done = (f32[16], token[]) recv-done(prev_recv), channel_id=1
      after_all = token[] after-all()
      recv = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
      ROOT tuple = ((f32[16], u32[], token[])) tuple(recv)
    }

    // Infinite loop to keep IR small.
    while_condition {
      param = ((f32[16], u32[], token[])) parameter(0)
      ROOT infinite_loop = pred[] constant(true)
    }

    ENTRY main_spmd {
      after_all = token[] after-all()
      recv = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
      init = ((f32[16], u32[], token[])) tuple(recv)
      while = ((f32[16], u32[], token[])) while(init),
          condition=while_condition, body=while_body
      recv_ctx = (f32[16], u32[], token[]) get-tuple-element(while), index=0
      recv_done = (f32[16], token[]) recv-done(recv_ctx), channel_id=1
      ROOT result = f32[16] get-tuple-element(recv_done), index=0
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  ASSERT_OK(verifier().Run(module.get()));
}

TEST_F(HloVerifierTest, ChannelVerifierPartiallyPipelinedAsyncSend) {
  const char* const kModuleStr = R"(
    HloModule test

    while_body {
      param = ((f32[16], u32[], token[]), f32[16]) parameter(0)
      prev_send = (f32[16], u32[], token[]) get-tuple-element(param), index=0
      data = f32[16] get-tuple-element(param), index=1
      send_done = (f32[16], token[]) send-done(prev_send), channel_id=1
      after_all = token[] after-all()
      send = (f32[16], u32[], token[]) send(data, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
      ROOT tuple = ((f32[16], u32[], token[]), f32[16]) tuple(send, data)
    }

    // Infinite loop to keep IR small.
    while_condition {
      param = ((f32[16], u32[], token[]), f32[16]) parameter(0)
      ROOT infinite_loop = pred[] constant(true)
    }

    ENTRY main_spmd {
      data = f32[16] parameter(0)
      after_all = token[] after-all()
      send = (f32[16], u32[], token[]) send(data, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
      init = ((f32[16], u32[], token[]), f32[16]) tuple(send, data)
      while = ((f32[16], u32[], token[]), f32[16]) while(init),
          condition=while_condition, body=while_body
      send_ctx = (f32[16], u32[], token[]) get-tuple-element(while), index=0
      ROOT send_done = (f32[16], token[]) send-done(send_ctx), channel_id=1
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  ASSERT_OK(verifier().Run(module.get()));
}

TEST_F(HloVerifierTest, ChannelVerifierAsyncSend) {
  const char* const kModuleStr = R"(
    HloModule test

    ENTRY main_spmd {
      data = f32[16] parameter(0)
      after_all = token[] after-all()
      send = (f32[16], u32[], token[]) send(after_all, data), channel_id=1,
          frontend_attributes={
            _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
      ROOT send_done = (f32[16], token[]) send-done(send), channel_id=1
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  ASSERT_OK(verifier().Run(module.get()));
}

TEST_F(HloVerifierTest, SingleUserExceptionForWrappedSendRecv) {
  const char* const kModuleStr = R"(
  wrapped_send {
    data = f32[] parameter(0)
    after-all = token[] parameter(1)
    ROOT send = (f32[], u32[], token[]) send(data, after-all), channel_id=1,
      frontend_attributes={_xla_send_recv_source_target_pairs={{0,1}}}
  }
  wrapped_recv {
    after-all = token[] parameter(0)
    ROOT recv = (f32[], u32[], token[]) recv(after-all), channel_id=1,
      frontend_attributes={_xla_send_recv_source_target_pairs={{1,0}}}
  }
  ENTRY main () -> f32[] {
    data = f32[] constant(5)
    after-all = token[] after-all()
    async-recv-start = ((token[]), (f32[], u32[], token[]), s32[]) async-start(after-all), calls=wrapped_recv
    async-send-start = ((f32[], token[]), (f32[], u32[], token[]), s32[]) async-start(data, after-all), calls=wrapped_send
    async-recv-done = (f32[], u32[], token[]) async-done(async-recv-start), calls=wrapped_recv
    async-send-done = (f32[], u32[], token[]) async-done(async-send-start), calls=wrapped_send
    ROOT out = f32[] get-tuple-element((f32[], u32[], token[]) async-recv-done), index=0
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  ASSERT_OK(verifier().Run(module.get()));
}

TEST_F(HloVerifierTest, ChannelVerifierAsyncRecv) {
  const char* const kModuleStr = R"(
    HloModule test

    ENTRY main_spmd {
      after_all = token[] after-all()
      recv = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
      recv_done = (f32[16], token[]) recv-done(recv), channel_id=1
      ROOT result = f32[16] get-tuple-element(recv_done), index=0
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  ASSERT_OK(verifier().Run(module.get()));
}

TEST_F(HloVerifierTest, ChannelVerifierMultipleSendUsers) {
  const char* const kModuleStr = R"(
    HloModule test

    ENTRY main_spmd {
      data = f32[16] parameter(0)
      after_all = token[] after-all()
      send = (f32[16], u32[], token[]) send(data, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
      send_done = (f32[16], token[]) send-done(send), channel_id=1
      ROOT result = ((f32[16], u32[], token[]), f32[16]) tuple(send, send_done)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("send instruction requires one consumer, found 2"));
}

TEST_F(HloVerifierTest, ChannelVerifierMultipleRecvUsers) {
  const char* const kModuleStr = R"(
    HloModule test

    ENTRY main_spmd {
      after_all = token[] after-all()
      recv = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
      recv_done = (f32[16], token[]) recv-done(recv), channel_id=1
      ROOT result = (((f32[16], u32[], token[])), f32[16])
          tuple(recv, recv_done)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  EXPECT_THAT(verifier().Run(module.get()).status().message(),
              HasSubstr("recv instruction requires one consumer, found 2"));
}

TEST_F(HloVerifierTest, CollectiveChannelVerifier) {
  const char* const kModuleStr = R"(
  HloModule test

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY entry {
    %input = f32[8,12] parameter(0)
    %permute = f32[8,12] collective-permute(%input),
      source_target_pairs={{0,1},{1,0}}, channel_id=1
    %crs = f32[8,12] all-reduce(%input), replica_groups={}, to_apply=add,
      channel_id=1
    ROOT result = (f32[8,12]{0,1}, f32[8,12]{0,1}) tuple(%permute, %crs)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  ASSERT_OK(verifier().Run(module.get()));
}

TEST_F(HloVerifierTestLayoutSensitive, CollectivePermuteStartAndDone) {
  const char* const kModuleStr = R"(
  HloModule Module

  ENTRY CollectivePermuteStartAndDone {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    collective-permute-start.1 = (f32[2,3]{1,0:S(1)}, f32[2,3]{1,0:S(1)}, u32[], u32[]) collective-permute-start(p0), source_target_pairs={{0,1},{1,0}}, channel_id=1
    ROOT collective-permute-done.1 = f32[2,3]{1,0:S(1)} collective-permute-done(collective-permute-start.1)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestLayoutSensitive, CombinedCollectivePermuteStartAndDone) {
  const char* const kModuleStr = R"(
  HloModule Module

  ENTRY CollectivePermuteStartAndDone {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    p1 = f32[2,3]{1,0:S(1)} parameter(1)
    collective-permute-start.1 = ((f32[2,3]{1,0:S(1)}, f32[2,3]{1,0:S(1)}), (f32[2,3]{1,0:S(1)}, f32[2,3]{1,0:S(1)})) collective-permute-start(p0, p1), source_target_pairs={{0,1},{1,0}}, channel_id=1
    collective-permute-done.1 = (f32[2,3]{1,0:S(1)}, f32[2,3]{1,0:S(1)}) collective-permute-done(collective-permute-start.1)
    ROOT get-tuple-element.1 = f32[2,3]{1,0:S(1)} get-tuple-element((f32[2,3]{1,0:S(1)}, f32[2,3]{1,0:S(1)}) collective-permute-done.1), index=1
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, CollectivePermuteStartAndDoneWrongType) {
  const char* const kModuleStr = R"(
  HloModule Module

  ENTRY CollectivePermuteStartAndDoneWrongType {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    collective-permute-start.1 = f32[2,3]{1,0:S(1)} collective-permute-start(p0), source_target_pairs={{0,1},{1,0}}, channel_id=1
    ROOT collective-permute-done.1 = f32[2,3]{1,0:S(1)} collective-permute-done(collective-permute-start.1)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected instruction to have shape equal to "
                        "(f32[2,3], f32[2,3])"));
}

TEST_F(HloVerifierTest, CollectivePermuteStartAndMultipleDone) {
  const char* const kModuleStr = R"(
  HloModule Module

  ENTRY CollectivePermuteStartAndMultipleDone {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    collective-permute-start.1 = (f32[2,3]{1,0:S(1)}, f32[2,3]{1,0:S(1)}, u32[], u32[]) collective-permute-start(p0), source_target_pairs={{0,1},{1,0}}, channel_id=1
    collective-permute-done.1 = f32[2,3]{1,0:S(1)} collective-permute-done(collective-permute-start.1)
    ROOT collective-permute-done.2 = f32[2,3]{1,0:S(1)} collective-permute-done(collective-permute-start.1)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("collective-permute-start instruction requires one consumer, "
                "found 2"));
}

TEST_F(HloVerifierTest, CollectivePermuteDoneNoCollectivePermuteStart) {
  const char* const kModuleStr = R"(
  HloModule Module

  ENTRY CollectivePermuteDoneNoCollectivePermuteStart {
    p0 = f32[2,3]{1,0:S(1)} parameter(0)
    p1 = f32[2,3]{1,0:S(1)} parameter(1)
    p2 = u32[] parameter(2)
    p3 = u32[] parameter(3)
    tuple.1 = (f32[2,3], f32[2,3], u32[], u32[]) tuple(p0, p1, p2, p3)
    ROOT collective-permute-done.1 = f32[2,3]{1,0:S(1)} collective-permute-done(tuple.1)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("The operand of a collective-permute-done instruction "
                        "needs to be collective-permute-start, found tuple"));
}

TEST_F(HloVerifierTest, ComparisonOrderSigned) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY CompareSignedPartial {
   p0 = s32[] parameter(0)
   ROOT cmp = pred[] compare(s32[] p0, s32[] p0), direction=LT, order=PARTIAL
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected comparison order TOTAL for integral/pred "
                        "operand, but got PARTIAL"));
}

TEST_F(HloVerifierTest, ComparisonOrderUnsigned) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY CompareUnsignedPartial {
   p0 = u32[] parameter(0)
   ROOT cmp = pred[] compare(u32[] p0, u32[] p0), direction=LT, order=PARTIAL
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected comparison order TOTAL for integral/pred "
                        "operand, but got PARTIAL"));
}

TEST_F(HloVerifierTest, ComparisonOrderPred) {
  const char* const hlo_string = R"(
  HloModule Module

  ENTRY ComparePredPartial {
   p0 = pred[] parameter(0)
   ROOT cmp = pred[] compare(pred[] p0, pred[] p0), direction=LT, order=PARTIAL
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected comparison order TOTAL for integral/pred "
                        "operand, but got PARTIAL"));
}

TEST_F(HloVerifierTest, UseGlobalDeviceIdsEmptyReplicaGroup) {
  const char* const hlo_string = R"(
  HloModule Module
  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY CRS {
    input = f32[8]{0} parameter(0)
    ROOT crs = f32[8]{0} all-reduce(input), replica_groups={}, channel_id=1,
                         use_global_device_ids=true, to_apply=add
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Replica groups must be specified in flattened-id mode"));
}

TEST_F(HloVerifierTest, InvalidChannelIDandUseGlobalDeviceIDs) {
  const char* const hlo_string = R"(
  HloModule Module
  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY CRS {
    input = f32[8]{0} parameter(0)
    ROOT crs = f32[8]{0} all-reduce(input), replica_groups={},
                         use_global_device_ids=true, to_apply=add
  })";
  auto status = ParseAndReturnUnverifiedModule(hlo_string).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Cannot have use_global_device_ids=true without channel_id"));
}

TEST_F(HloVerifierTest, ReduceScatterInvalidOutputSize0) {
  const char* const hlo_string = R"(
  HloModule Module
  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY CRS {
    input = f32[8]{0} parameter(0)
    ROOT crs = f32[8]{0} reduce-scatter(input), replica_groups={{0,1}},
                         to_apply=add, dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("shard_count = 1, subgroup_size = 2"));
}

TEST_F(HloVerifierTest, ReduceScatterInvalidScatterDim) {
  const char* const hlo_string = R"(
  HloModule Module
  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY CRS {
    input = f32[8]{0} parameter(0)
    ROOT crs = f32[4]{0} reduce-scatter(input), replica_groups={{0,1}},
                         to_apply=add, dimensions={1}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("ars->scatter_dimension() < "
                                          "static_cast<int64_t>(ars->operand(i)"
                                          "->shape().dimensions().size())"));
}

TEST_F(HloVerifierTest, ReduceScatterNonUniformGroups) {
  const char* const hlo_string = R"(
  HloModule Module
  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY CRS {
    input = f32[8]{0} parameter(0)
    ROOT crs = f32[4]{0} reduce-scatter(input), replica_groups={{0,1}, {2,3,4}},
                         to_apply=add, dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Replica groups expected to be of uniform size"));
}

TEST_F(HloVerifierTest, ScatterInvalidScatterDim) {
  const char* const hlo_string = R"(
  HloModule Module
  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY CRS {
  Arg_0 = s8[11,6]{1,0} parameter(0)
  constant = s32[] constant(1)
  broadcast = s32[1,7,9,2,16,2]{5,4,3,2,1,0} broadcast(constant), dimensions={}
  Arg_1 = s8[1,7,9,2,9,4,16]{6,5,4,3,2,1,0} parameter(1)
  scatter = s8[11,6]{1,0} scatter(Arg_0, broadcast, Arg_1), update_window_dims={4,5}, inserted_window_dims={}, scatter_dims_to_operand_dims={1094795585,1}, index_vector_dim=5, to_apply=add
  abs = s8[11,6]{1,0} abs(scatter)
  ROOT tuple = (s8[11,6]{1,0}) tuple(abs)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Invalid scatter_dims_to_operand_dims mapping"));
}

TEST_F(HloVerifierTest, VerifyBroadcastDimensionsOrder) {
  const char* const hlo = R"(
HloModule module

ENTRY computation {
  mul = f32[32,32,32]{2,1,0} parameter(0)
  ROOT broadcast = f32[32,32,32,32]{3,2,1,0} broadcast(mul), dimensions={3,2,1}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = HloVerifier{HloVerifierOpts{}.VerifyBroadcastDimensionsOrder()}
                    .Run(module.get())
                    .status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Broadcast dimensions should be ordered"));
}

TEST_F(HloVerifierTest, VerifyBroadcastDimensionsOrderOK) {
  const char* const hlo = R"(
HloModule module

ENTRY computation {
  mul = f32[4,5] parameter(0)
  ROOT broadcast = f32[4,3,2,5] broadcast(mul), dimensions={0,3}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ASSERT_OK(HloVerifier{HloVerifierOpts{}.VerifyBroadcastDimensionsOrder()}
                .Run(module.get())
                .status());
}

TEST_F(HloVerifierTest, ComputationNamesMustBeUnique) {
  const char* const hlo = R"(
HloModule module

reducer {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add = f32[] add(a, b)
}

ENTRY entry {
  p0 = f32[8] parameter(0)
  zero = f32[] constant(0)
  ROOT r = f32[] reduce(p0, zero), dimensions={0}, to_apply=reducer
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  // The parser rejects duplicate names, so rename behind the uniquer's back,
  // which is how passes have produced duplicates in practice.
  module->GetComputationWithName("reducer")->SetAndSanitizeName("entry");

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Computation has name that is not unique"));
}

TEST_F(HloVerifierTest, VerifyInstructionNameChanged) {
  const char* const hlo = R"(
HloModule module

ENTRY computation {
  p0 = f32[32] parameter(0), metadata={scheduling_name="p0"}
  p1 = f32[32] parameter(1), metadata={scheduling_name="p1"}
  ROOT add0 = f32[32] add(p0,p1), metadata={scheduling_name="add_changed"}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = HloVerifier{HloVerifierOpts{}.VerifyInstructionNameUnchanged()}
                    .Run(module.get())
                    .status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected instruction name to remain the same."));
}

TEST_F(HloVerifierTest, VerifyInstructionNameUnchanged) {
  const char* const hlo = R"(
HloModule module

ENTRY computation {
  p0 = f32[32] parameter(0), metadata={scheduling_name="p0"}
  p1 = f32[32] parameter(1), metadata={scheduling_name="p1"}
  ROOT add0 = f32[32] add(p0,p1), metadata={scheduling_name="add0"}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ASSERT_OK(HloVerifier{HloVerifierOpts{}.VerifyInstructionNameUnchanged()}
                .Run(module.get())
                .status());
}

TEST_F(HloVerifierTest, VerifyInstructionNameSchedulingNameNotPresent) {
  const char* const hlo = R"(
HloModule module

ENTRY computation {
  p0 = f32[32] parameter(0)
  p1 = f32[32] parameter(1)
  ROOT add0 = f32[32] add(p0,p1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ASSERT_OK(HloVerifier{HloVerifierOpts{}.VerifyInstructionNameUnchanged()}
                .Run(module.get())
                .status());
}

TEST_F(HloVerifierTest, VerifyInstructionNameChangedOkWithRematAndClones) {
  const char* const hlo = R"(
HloModule module

ENTRY computation {
  p0 = f32[32] parameter(0), metadata={scheduling_name="p0"}
  p1 = f32[32] parameter(1), metadata={scheduling_name="p1"}
  add0.remat = f32[32] add(p0,p1), metadata={scheduling_name="add0"}
  ROOT add1.clone = f32[32] add(add0.remat, p0), metadata={scheduling_name="add1"}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = HloVerifier{HloVerifierOpts{}.VerifyInstructionNameUnchanged()}
                    .Run(module.get())
                    .status();
  ASSERT_OK(HloVerifier{HloVerifierOpts{}.VerifyInstructionNameUnchanged()}
                .Run(module.get())
                .status());
}

TEST_F(HloVerifierTest, ReshapeIsNotBitcast) {
  const char* const hlo = R"(
HloModule Module

ENTRY main {
  p = f32[8,3]{1,0} parameter(0)
  ROOT r = f32[4,2,3]{0,1,2} reshape(p)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status =
      HloVerifier{
          HloVerifierOpts{}.MakeLayoutSensitive().VerifyReshapeIsBitcast()}
          .Run(module.get())
          .status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Reshape should be a physical bitcast"));
}

TEST_F(HloVerifierTest, ReshapeIsBitcast) {
  const char* const hlo = R"(
HloModule Module

ENTRY main {
  p = f32[8]{0} parameter(0)
  ROOT r = f32[4,2]{1,0} reshape(p)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ASSERT_OK(HloVerifier{
      HloVerifierOpts{}.MakeLayoutSensitive().VerifyReshapeIsBitcast()}
                .Run(module.get())
                .status());
}

TEST_F(HloVerifierTest, ReshapeInferredDimensionOutOfRange) {
  auto make_hlo = [](int64_t inferred_dimension) {
    return absl::StrCat(R"(
HloModule ReshapeInferredDimensionOutOfRange

ENTRY main {
  p = f32[<=6,4] parameter(0)
  ROOT r = f32[<=3,2,4] reshape(p), inferred_dimension=)",
                        inferred_dimension, R"(
}
)");
  };

  ASSERT_OK_AND_ASSIGN(auto valid_module,
                       ParseAndReturnUnverifiedModule(make_hlo(0)));
  EXPECT_THAT(verifier().Run(valid_module.get()), IsOkAndHolds(false));

  for (int64_t bad_dim : {int64_t{3}, int64_t{-2}}) {
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnUnverifiedModule(make_hlo(bad_dim)));
    EXPECT_THAT(
        verifier().Run(module.get()),
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            HasSubstr("Expected inferred_dimension of reshape to be -1 or in "
                      "[0, 3)")));
  }
}

TEST_F(HloVerifierTest, VerifyCustomCallThread) {
  const char* const hlo = R"(
    HloModule module
    %call_body (prev.2: s32[]) -> pred[] {
      %constant.1 = s32[] constant(5)
      %prev.2 = s32[] parameter(0)
      ROOT %greater-than = pred[] compare(s32[] %constant.1, s32[] %prev.2), direction=GT
    }, execution_thread="parallel_thread"

    ENTRY %WhileWithScalarS32Result.v2 () -> s32[] {
      %constant.2 = s32[] constant(0)
      ROOT %custom = s32[] custom-call(s32[] %constant.2), custom_call_target="MyCustomCall", to_apply=%call_body
    }
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status =
      HloVerifier{HloVerifierOpts{}.VerifyCallNestedComputationThreadName()}
          .Run(module.get())
          .status();

  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("custom to_apply computation execution thread does "
                        "not match (parallel_thread vs main)"));
}

TEST_F(HloVerifierTest, CheckWhileThread) {
  const char* const hlo_string = R"(
    HloModule While, entry_computation_layout={()->s32[]}

    %body.v3 (prev.1: s32[]) -> s32[] {
      %constant = s32[] constant(1)
      %prev.1 = s32[] parameter(0)
      ROOT %add = s32[] add(s32[] %constant, s32[] %prev.1)
    }

    %condition.v3 (prev.2: s32[]) -> pred[] {
      %constant.1 = s32[] constant(5)
      %prev.2 = s32[] parameter(0)
      ROOT %greater-than = pred[] compare(s32[] %constant.1, s32[] %prev.2), direction=GT
    }, execution_thread="parallel_thread"

    ENTRY %WhileWithScalarS32Result.v2 () -> s32[] {
      %constant.2 = s32[] constant(0)
      ROOT %while = s32[] while(s32[] %constant.2), condition=%condition.v3, body=%body.v3
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects parent computation thread name same as called "
                        "computation's thread name"));
}

TEST_F(HloVerifierTest, CheckWhileContainsAsyncThread) {
  const char* const hlo_string = R"(
    HloModule While, entry_computation_layout={()->s32[]}

    %async_add (prev.1: s32[]) -> s32[] {
      %constant = s32[] constant(1)
      %prev.1 = s32[] parameter(0)
      ROOT %add = s32[] add(s32[] %constant, s32[] %prev.1)
    }, execution_thread="parallel_thread"

    %body.v3 (prev.1: s32[]) -> s32[] {
      %constant = s32[] constant(1)
      %prev.1 = s32[] parameter(0)
      ROOT %add = s32[] add(s32[] %constant, s32[] %prev.1)
    }

    %condition.v3 (prev.2: s32[]) -> pred[] {
      %constant.1 = s32[] constant(5)
      %prev.2 = s32[] parameter(0)
      %async-start = ((s32[]), s32[], s32[]) custom-call-start(s32[] %prev.2), async_execution_thread="parallel_thread", custom_call_target="async_add"
      %async-done = s32[] custom-call-done(((s32[]), s32[], s32[]) %async-start)
      ROOT %greater-than = pred[] compare(s32[] %constant.1, s32[] %async-done), direction=GT
    }

    ENTRY %WhileWithScalarS32Result.v2 () -> s32[] {
      %constant.2 = s32[] constant(0)
      ROOT %while = s32[] while(s32[] %constant.2), condition=%condition.v3, body=%body.v3
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestLayoutFusion, DynamicUpdateSliceWithMemorySpace) {
  const char* const hlo_string = R"(
HloModule fusion, is_scheduled=true

fused_computation {
  %parameter.0 = bf16[1,8,1,8,320]{4,0,3,2,1:T(2,128)(2,1)S(3)} parameter(0)
  %parameter.1 = bf16[1,8,6,8,320]{4,0,3,2,1:T(2,128)(2,1)S(3)} parameter(1)
  %c = bf16[1,8,6,8,320]{4,0,3,2,1:T(2,128)(2,1)} copy(parameter.1)
  %constant.1 = s32[] constant(0)
  ROOT %dynamic-update-slice.1 = bf16[1,8,6,8,320]{4,0,3,2,1:T(2,128)(2,1)S(3)}
    dynamic-update-slice(%c, %parameter.0, %constant.1, %constant.1,
    %constant.1, %constant.1, %constant.1)
}

ENTRY entry (parameter.0: bf16[1,8,1,8,320], parameter.1: bf16[1,8,6,8,320]) -> bf16[1,8,6,8,320]{
  %p0 = bf16[1,8,1,8,320]{4,0,3,2,1:T(2,128)(2,1)S(3)} parameter(0)
  %p1 = bf16[1,8,6,8,320]{4,0,3,2,1:T(2,128)(2,1)S(3)} parameter(1)
  ROOT out = bf16[1,8,6,8,320]{4,0,3,2,1:T(2,128)(2,1)S(3)} fusion(p0, p1), kind=kLoop, calls=fused_computation
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, InvalidShardingRank) {
  const char* const hlo = R"(
HloModule Module

ENTRY main {
  p = f32[4,2] parameter(0), sharding={devices=[1,2,2,1]0,1,2,3}
  ROOT r = f32[4,2] copy(p)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("tile assignment dimensions (excluding subgroups) is "
                        "different than the input rank."));
}

TEST_F(HloVerifierTest, InvalidShardingDevices) {
  const char* const hlo = R"(
HloModule Module

ENTRY main {
  p = f32[4,2] parameter(0), sharding={devices=[2,2]0,1,2,3}
  ROOT r = f32[4,2] copy(p)
}
)";

  HloModuleConfig config;
  config.set_num_partitions(2);
  config.set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(hlo, config));
  ASSERT_TRUE(module->config().use_spmd_partitioning());

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("device 2 >= num_devices (2) in tile assignment"));
}

TEST_F(HloVerifierTest, NegativeDeviceID) {
  const char* const hlo = R"(
HloModule Module

ENTRY main {
  p = f32[4,2] parameter(0), sharding={maximal device=-1}
  ROOT r = f32[4,2] copy(p)
}
)";

  HloModuleConfig config;
  config.set_num_partitions(2);
  config.set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(hlo, config));
  ASSERT_TRUE(module->config().use_spmd_partitioning());

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("device -1 is negative in tile assignment"));
}

TEST_F(HloVerifierTest, InconsistentWhileSharding) {
  const char* const hlo = R"(
    HloModule While

    %body.v3 (prev.1: s32[]) -> s32[] {
       %prev.1 = s32[] parameter(0), sharding={replicated}
      %constant = s32[] constant(1)
      ROOT %add = s32[] add(s32[] %constant, s32[] %prev.1)
    }

    %condition.v3 (prev.2: s32[]) -> pred[] {
      %prev.2 = s32[] parameter(0), sharding={maximal device=0}
      %constant.1 = s32[] constant(5)
      ROOT %greater-than = pred[] compare(s32[] %constant.1, s32[] %prev.2), direction=GT
    }

    ENTRY %WhileWithScalarS32Result.v2 () -> s32[] {
      %constant.2 = s32[] constant(0)
      ROOT %while = s32[] while(s32[] %constant.2), condition=%condition.v3, body=%body.v3
    }
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Inconsistent while sharding among instructions"));
}

// A while loop whose induction variable is tuple index 0 with init=2, step=3,
// and the given `dynamic_variables` entries.
std::string WhileWithDynamicVariablesHlo(absl::string_view dynamic_variables) {
  return absl::StrCat(R"(
    HloModule While

    body {
      p0 = (s32[], f32[4]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      data = f32[4] get-tuple-element(p0), index=1
      c3 = s32[] constant(3)
      next_ivar = s32[] add(ivar, c3)
      ROOT result = (s32[], f32[4]) tuple(next_ivar, data)
    }

    condition {
      p0 = (s32[], f32[4]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c8 = s32[] constant(8)
      ROOT cmp = pred[] compare(ivar, c8), direction=LT
    }

    ENTRY main {
      data = f32[4] parameter(0)
      c2 = s32[] constant(2)
      tuple = (s32[], f32[4]) tuple(c2, data)
      ROOT while = (s32[], f32[4]) while(tuple), condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"2"},
                          "known_init_step":{"init":"2","step":"3"},
                          "known_induction_variable":{"tuple_index":"0"},
                          "dynamic_variables":[)",
                      dynamic_variables, "]}\n    }");
}

TEST_F(HloVerifierTest, WhileInductionVariableEntryAgreeingWithInitStep) {
  for (absl::string_view entries :
       {"", R"({"init":"2","step":"3","tuple_index":"0"})",
        R"({"tuple_index":"0"})",
        R"({"init":"0","step":"1","tuple_index":"1"})"}) {
    SCOPED_TRACE(entries);
    ASSERT_OK_AND_ASSIGN(
        auto module,
        ParseAndReturnUnverifiedModule(WhileWithDynamicVariablesHlo(entries)));
    EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOk());
  }
}

TEST_F(HloVerifierTest, WhileInductionVariableEntryContradictingInitStep) {
  for (absl::string_view entries :
       {R"({"init":"0","step":"3","tuple_index":"0"})",
        R"({"init":"2","step":"1","tuple_index":"0"})"}) {
    SCOPED_TRACE(entries);
    ASSERT_OK_AND_ASSIGN(
        auto module,
        ParseAndReturnUnverifiedModule(WhileWithDynamicVariablesHlo(entries)));
    EXPECT_THAT(
        verifier().Run(module.get()),
        absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition,
                               HasSubstr("disagrees with known_init_step")));
  }
}

TEST_F(HloVerifierTest, WhileDynamicVariableEntryWithOnlyInitOrStep) {
  // Half-populated entries violate the "set both or neither" contract, for the
  // induction variable (index 0) and any other variable (index 1) alike.
  for (absl::string_view entries : {R"({"step":"3","tuple_index":"0"})",
                                    R"({"init":"2","tuple_index":"0"})",
                                    R"({"step":"1","tuple_index":"1"})",
                                    R"({"init":"0","tuple_index":"1"})"}) {
    SCOPED_TRACE(entries);
    ASSERT_OK_AND_ASSIGN(
        auto module,
        ParseAndReturnUnverifiedModule(WhileWithDynamicVariablesHlo(entries)));
    EXPECT_THAT(verifier().Run(module.get()),
                absl_testing::StatusIs(
                    absl::StatusCode::kFailedPrecondition,
                    HasSubstr("must set both init and step or neither")));
  }
}

TEST_F(HloVerifierTest, InconsistentConditionSharding) {
  const char* const hlo = R"(
  HloModule Module

  true_branch {
    tparam = (s32[], f32[4]) parameter(0)
    ROOT tgte1 = f32[4] get-tuple-element(tparam), index=1
  }

  false_branch {
    fparam = (s32[], f32[4]) parameter(0)
    ROOT fgte1 = f32[4] get-tuple-element(fparam), index=1, sharding={replicated}
  }

  ENTRY entry {
    p0 = (s32[], f32[4]) parameter(0)
    constant = pred[] constant(true)
    ROOT conditional = f32[4] conditional(constant, p0, p0),
      true_computation=true_branch, false_computation=false_branch,
      sharding={maximal device=0}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Inconsistent conditional sharding among instructions"));
}

TEST(MetadataTrackerTest, MetadataTrackerLogsInfo) {
  if (tsl::kIsOpenSource) {
    return;
  }
  constexpr absl::string_view hlo = R"(
    HloModule Module
    ENTRY entry {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT sum = s32[] add(p0, p1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  ::absl::ScopedMockLog log(::absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kInfo, ::testing::EndsWith("/hlo_verifier.cc"),
          ::testing::StartsWith("TEST PREFIX creation_pass_coverage=0")))
      .Times(1);
  log.StartCapturingLogs();
  {
    MetadataTracker tracker("TEST PREFIX");
    for (const auto* c : module->computations()) {
      ASSERT_OK(c->Accept(&tracker));
    }
  }
}

TEST_F(HloVerifierTest, TopKOK) {
  const char* const hlo = R"(
HloModule topk, entry_computation_layout={(f32[10,10]{0,1})->(f32[10,2]{0,1}, s32[10,2]{0,1})}

ENTRY TopK {
  x = f32[10,10]{0,1} parameter(0)
  ROOT topk = (f32[10,2]{0,1}, s32[10,2]{0,1}) topk(x), k=2, largest=true
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, ShuffleRotateOK) {
  constexpr absl::string_view kHlo = R"(
HloModule shuffle, entry_computation_layout={(f32[10,20]{1,0})->f32[10,20]{1,0}}

ENTRY Shuffle {
  x = f32[10,20]{1,0} parameter(0)
  ROOT shuffle = f32[10,20]{1,0} shuffle(x), dimensions={0,1}, mode=rotate, shifts={2,5}
}
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  const absl::StatusOr<bool> result = verifier().Run(module.get());

  EXPECT_THAT(result, absl_testing::IsOk());
}

TEST_F(HloVerifierTest, ShuffleInvalidDimensions) {
  constexpr absl::string_view kHlo = R"(
HloModule shuffle, entry_computation_layout={(f32[10,20]{1,0})->f32[10,20]{1,0}}

ENTRY Shuffle {
  x = f32[10,20]{1,0} parameter(0)
  ROOT shuffle = f32[10,20]{1,0} shuffle(x), dimensions={0,2}, mode=rotate, shifts={2,5}
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  const absl::StatusOr<bool> result = verifier().Run(module.get());

  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("out-of-bounds")));
}

TEST_F(HloVerifierTest, ShuffleRotateMismatchedShiftsSize) {
  constexpr absl::string_view kHlo = R"(
HloModule shuffle, entry_computation_layout={(f32[10,20]{1,0})->f32[10,20]{1,0}}

ENTRY Shuffle {
  x = f32[10,20]{1,0} parameter(0)
  ROOT shuffle = f32[10,20]{1,0} shuffle(x), dimensions={0,1}, mode=rotate, shifts={2}
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  const absl::StatusOr<bool> result = verifier().Run(module.get());

  EXPECT_THAT(result,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("dimensions and shifts must have the same "
                                 "size")));
}

TEST_F(HloVerifierTest, ShuffleDuplicatedDimensions) {
  constexpr absl::string_view kHlo = R"(
HloModule shuffle, entry_computation_layout={(f32[10,20]{1,0})->f32[10,20]{1,0}}

ENTRY Shuffle {
  x = f32[10,20]{1,0} parameter(0)
  ROOT shuffle = f32[10,20]{1,0} shuffle(x), dimensions={0,0}, mode=rotate, shifts={2,5}
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  const absl::StatusOr<bool> result = verifier().Run(module.get());

  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("duplicated")));
}

TEST_F(HloVerifierTest, InputLayoutMismatchIgnored) {
  // Note: The mismatch is between the entry_computation_layout and the layout
  // of parameter(1).

  constexpr absl::string_view kHlo = R"(
HloModule module, entry_computation_layout={(f32[10,10]{1,0},f32[10,10]{1,0})->f32[10,10]{1,0}}

ENTRY entry {
  x = f32[10,10]{1,0} parameter(0)
  y = f32[10,10]{0,1} parameter(1)
  ROOT z = f32[10,10]{1,0} dot(x, y),
             lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();

  ASSERT_OK(status);
}

TEST_F(HloVerifierTestLayoutSensitive, InputLayoutMismatchReported) {
  constexpr absl::string_view kHlo = R"(
HloModule module, entry_computation_layout={(f32[10,10]{1,0},f32[10,10]{1,0})->f32[10,10]{1,0}}

ENTRY entry {
  x = f32[10,10]{1,0} parameter(0)
  y = f32[10,10]{0,1} parameter(1)
  ROOT z = f32[10,10]{1,0} dot(x, y),
             lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();

  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("should be compatible"));
}

TEST_F(HloVerifierTest, OutputLayoutMismatchIgnored) {
  constexpr absl::string_view kHlo = R"(
HloModule module, entry_computation_layout={(f32[10,10]{1,0},f32[10,10]{1,0})->f32[10,10]{1,0}}

ENTRY entry {
  x = f32[10,10]{1,0} parameter(0)
  y = f32[10,10]{1,0} parameter(1)
  ROOT z = f32[10,10]{0,1} dot(x, y),
             lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();

  ASSERT_OK(status);
}

TEST_F(HloVerifierTestLayoutSensitive, OutputLayoutMismatchReported) {
  constexpr absl::string_view kHlo = R"(
HloModule module, entry_computation_layout={(f32[10,10]{1,0},f32[10,10]{1,0})->f32[10,10]{1,0}}

ENTRY entry {
  x = f32[10,10]{1,0} parameter(0)
  y = f32[10,10]{1,0} parameter(1)
  ROOT z = f32[10,10]{0,1} dot(x, y),
             lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();

  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("should be compatible"));
}

TEST_F(HloVerifierTestLayoutSensitive, AliasedMemorySpaceMismatchReported) {
  constexpr absl::string_view kHlo = R"(
HloModule module, input_output_alias={{}: (0, {}, must-alias)},
                  entry_computation_layout={(f32[10]{0:S(5)})->f32[10]{0}}

ENTRY entry {
  x = f32[10]{0} parameter(0)
  ROOT add = f32[10]{0} add(x, x)
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();

  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Shape and memory space of the result"));
}

TEST_F(HloVerifierTestLayoutSensitive,
       CustomCallOperandOutputScalarAliasingSuccessWithMemorySpaceMismatch) {
  constexpr absl::string_view hlo = R"(
    HloModule module, input_output_alias={ {}: (0, {}, may-alias) },
    entry_computation_layout={(f32[1]{0:T(128)})->f32[1]{0:T(128)}}

    ENTRY entry {
      x = f32[1]{0:T(128)} parameter(0)
      copy.1 = f32[1]{0:T(128)} copy(x)
      copy.2 = f32[1]{0:T(128)S(6)} copy(copy.1)
      copy.3 = f32[1]{0:T(128)S(6)} copy(copy.2)
      ROOT output = f32[1]{0:T(128)} custom-call(copy.3),
        custom_call_target="tpu_custom_call",
        output_to_operand_aliasing={{}: (0, {})}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTestLayoutSensitive, LayoutOK) {
  constexpr absl::string_view kHlo = R"(
HloModule module, entry_computation_layout={(f32[10,10]{1,0},f32[10,10]{1,0})->f32[10,10]{1,0}}

ENTRY entry {
  x = f32[10,10]{1,0} parameter(0)
  y = f32[10,10]{1,0} parameter(1)
  ROOT z = f32[10,10]{1,0} dot(x, y),
             lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();

  ASSERT_OK(status);
}

TEST_F(HloVerifierTest, MixedTypeForAllGatherAllowed) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY entry {
  p0 = f32[10] parameter(0)
  p1 = bf16[10] parameter(1)
  ROOT ag = (f32[20], bf16[20]) all-gather(p0, p1), dimensions={0}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();

  ASSERT_OK(status);
}

TEST_F(HloVerifierTest, UnboundedDynamismDefaultRejected) {
  const char* const hlo = R"hlo(
  HloModule Module

  ENTRY entry {
    ROOT param0 = f32[?,784] parameter(0)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unbounded dynamism is disabled")));
}

TEST_F(HloVerifierTest, EnableUnboundedDynamism) {
  const char* const hlo = R"hlo(
  HloModule Module

  ENTRY entry {
    ROOT param0 = f32[?,784] parameter(0)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ASSERT_OK(
      CreateVerifierSupportsUnboundedDynamicParameter().Run(module.get()));
}

TEST_F(HloVerifierTest, UnboundedDynamismRejectsUnsupportedOp) {
  const char* const hlo = R"hlo(
  HloModule Module

  ENTRY entry {
    param0 = f32[?,784] parameter(0)
    param1 = f32[?,784] parameter(1)
    ROOT add = f32[?,784] add(param0, param1)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(
      CreateVerifierSupportsUnboundedDynamicParameter().Run(module.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Unbounded dynamism is disabled")));
}

TEST_F(HloVerifierTest, UnboundedDynamismSupportsAliasingCustomCall) {
  const char* const hlo = R"hlo(
  HloModule Module

  ENTRY entry {
    param0 = f32[?] parameter(0)
    ROOT add = f32[?] custom-call(param0), custom_call_target="dynamic",
      output_to_operand_aliasing={{}:(0, {})}
  }
  )hlo";

  auto verifier =
      HloVerifier(HloVerifierOpts{}
                      .WithSupportedUnboundedDynamicOp(
                          [](const HloInstruction* hlo) { return true; })
                      .WithLayoutSensitive(true));
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_OK(verifier.Run(module.get()));
}

TEST_F(HloVerifierTestLayoutSensitive,
       HostOffloadingDUSAndDSAreVerifiedWhenChangingLayout) {
  const char* const hlo_string = R"(
  HloModule m

  ENTRY main {
    constant_f32_0 = f32[] constant(0)
    custom-call = f32[2,2048,2048]{2,1,0:S(5)} custom-call(), custom_call_target="AllocateBuffer"
    data_param = f32[1,2048,2048]{2,1,0} parameter(0)
    index_param = s32[] parameter(1)
    constant_s32_0 = s32[] constant(0)
    dynamic_update_slice = f32[2,2048,2048]{2,1,0:S(5)} dynamic-update-slice(custom-call, data_param, index_param, constant_s32_0, constant_s32_0)
    ROOT dynamic_slice = f32[1,2048,2048]{2,1,0} dynamic-slice(f32[2,2048,2048]{2,1,0:S(5)} dynamic_update_slice, index_param, constant_s32_0, constant_s32_0), dynamic_slice_sizes={1,2048,2048}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestLayoutSensitive,
       HostOffloadingCopyIsVerifiedWhenChangingLayout) {
  const char* const hlo_string = R"(
  HloModule m

  ENTRY main {
    data_param = f32[2048]{0} parameter(0)
    copy_0 = f32[2048]{0:S(5)} copy(f32[2048]{0} data_param)
    ROOT copy_1 = f32[2048]{0} copy(f32[2048]{0:S(5)} copy_0)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestLayoutSensitive,
       HostOffloadingDSCannotChangeLayoutFromDeviceToHost) {
  const char* const hlo_string = R"(
  HloModule m

  ENTRY main {
    constant_f32_0 = f32[] constant(0)
    custom-call = f32[2,2048,2048]{2,1,0} custom-call(), custom_call_target="AllocateBuffer"
    data_param = f32[1,2048,2048]{2,1,0} parameter(0)
    index_param = s32[] parameter(1)
    constant_s32_0 = s32[] constant(0)
    dynamic_update_slice = f32[2,2048,2048]{2,1,0} dynamic-update-slice(custom-call, data_param, index_param, constant_s32_0, constant_s32_0)
    ROOT dynamic_slice = f32[1,2048,2048]{2,1,0:S(5)} dynamic-slice(f32[2,2048,2048]{2,1,0} dynamic_update_slice, index_param, constant_s32_0, constant_s32_0), dynamic_slice_sizes={1,2048,2048}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("DynamicSlice instruction shouldn't change layout "
                        "memory space from device to host"));
}

TEST_F(HloVerifierTestLayoutSensitiveAndAllowMixedPrecision,
       HostOffloadingCopyCannotChangeType) {
  const char* const hlo_string = R"(
HloModule m

ENTRY main {
  param = f32[1024,1024]{1,0:T(8,128)S(5)} parameter(0)
  copy = bf16[1024,1024]{1,0:T(8,128)} copy(param)
  ROOT dot = f32[1024,1024]{1,0:T(8,128)} dot(copy, copy), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected instruction to have shape equal to "
                        "f32[1024,1024]{1,0:T(8,128)S(5)}, actual shape is "
                        "bf16[1024,1024]{1,0:T(8,128)}"));
}

TEST_F(HloVerifierTestLayoutSensitiveAndAllowMixedPrecision,
       HostOffloadingCopyCannotChangeLayout) {
  const char* const hlo_string = R"(
HloModule m

ENTRY main {
  param = f32[1024,1024]{1,0:T(8,128)S(5)} parameter(0)
  ROOT copy = f32[1024,1024]{0,1:T(8,128)} copy(param)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Expected instruction to have shape equal to "
                        "f32[1024,1024]{1,0:T(8,128)S(5)}, actual shape is "
                        "f32[1024,1024]{0,1:T(8,128)}"));
}

TEST_F(HloVerifierTestLayoutSensitive,
       MismatchedMinorToMajorSizeAndDimensionSize) {
  const char* const hlo_string = R"(
  HloModule m

  ENTRY main {
    data_param = f32[2048,2048]{1,0} parameter(0)
    add = f32[2048,2048]{1,0} add(data_param, data_param)
    ROOT const = f32[] constant(0)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  // Programmatically mess up the minor-to-major rather than in the raw string,
  // because the hlo parser fails if the minor-to-major is not the same size as
  // the dimensions.
  HloInstruction* instruction =
      module->entry_computation()->parameter_instruction(0)->users().at(0);
  Layout* layout = instruction->mutable_shape()->mutable_layout();
  layout->add_minor_to_major(2);

  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Instruction has mismatched minor-to-major size and "
                        "dimension size: "));
}

TEST_F(HloVerifierTest, NoErrorOnDuplicateChannelId) {
  const char* const hlo_string = R"(
  HloModule m

  ENTRY main {
    data_param = f32[2048,2048]{1,0} parameter(0)
    cp1 = f32[2048,2048]{1,0} collective-permute(data_param), source_target_pairs={{0,1},{1,2},{2,3}}, channel_id=1
    cp2 = f32[2048,2048]{1,0} collective-permute(data_param), source_target_pairs={{0,1}}, channel_id=1

    ROOT tuple = (f32[2048,2048]{1,0}, f32[2048,2048]{1,0}) tuple(cp1, cp2)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  HloVerifierOpts opts{};
  HloVerifier verifier(std::move(opts));
  ASSERT_IS_OK(verifier.Run(module.get()).status());
}

TEST_F(HloVerifierTestLayoutSensitive, Int4CompareSelect) {
  const char* const kModuleStr = R"(
    HloModule test

    ENTRY main {
      a = s4[10]{0:E(4)} parameter(0)
      b = s4[10]{0:E(4)} parameter(1)
      less = pred[10] compare(a, b), direction=LT
      ROOT result = select(less, a, b)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  ASSERT_OK(verifier().Run(module.get()));
}

TEST_F(HloVerifierTest, RaggedDotNonContracting) {
  static const char* const kRaggedDotHloString = R"(
HloModule module
ENTRY entry_computation {
  a = f32[11,5] parameter(0)
  b = f32[3,5,7] parameter(1)
  c = u32[3] parameter(2)
  ROOT dot = f32[11,7] ragged-dot(a, b, c), lhs_contracting_dims={1}, rhs_contracting_dims={1}, lhs_ragged_dims={0}, rhs_group_dims={0}
})";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kRaggedDotHloString));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok()) << status;
}

TEST_F(HloVerifierTest, RaggedDotContracting) {
  static const char* const kRaggedDotHloString = R"(
HloModule module
ENTRY entry_computation {
  a = f32[11,5] parameter(0)
  b = f32[5,7] parameter(1)
  c = u32[3] parameter(2)
  ROOT dot = f32[3,11,7] ragged-dot(a, b, c), lhs_contracting_dims={1}, rhs_contracting_dims={0}, lhs_ragged_dims={1}
})";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kRaggedDotHloString));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok()) << status;
}

TEST_F(HloVerifierTest, BatchedRaggedDotNonContracting) {
  static const char* const kRaggedDotHloString = R"(
HloModule module
ENTRY entry_computation {
  a = f32[19,11,5] parameter(0)
  b = f32[3,19,5,7] parameter(1)
  c = u32[19,3] parameter(2)
  ROOT dot = f32[19,11,7] ragged-dot(a, b, c), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={1}, rhs_contracting_dims={2}, lhs_ragged_dims={1}, rhs_group_dims={0}
})";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kRaggedDotHloString));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok()) << status;
}

TEST_F(HloVerifierTest, UnaryOpWithResultAccuracy) {
  constexpr absl::string_view hlo_string = R"(
  HloModule exponential_hw

  ENTRY exponential_hw {
    %exponent = f32[] parameter(0)
    ROOT %exponential = f32[] exponential(f32[] %exponent), result_accuracy={mode=highest}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok()) << status;
}

TEST_F(HloVerifierTest, EmptyLeafInOriginalValue) {
  const std::string hlo_string = R"(
HloModule module
ENTRY %entry_computation {
  ROOT op = ((f32[], f32[3]{0}), f32[2,3]) parameter(0),  origin={(({}, {"v2"}), {"v3"})}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, MismatchedTupleInOriginalValue) {
  const std::string hlo_string = R"(
HloModule module
ENTRY %entry_computation {
  ROOT op = f32[] parameter(0),  origin={(({}, {"v2"}), {"v3"})}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Mismatched tuple structure"));
}

TEST_F(HloVerifierTest, RaggedAllToAllWithRank1OffsetsSizes) {
  const std::string hlo_string = R"(
  HloModule RaggedAllToAllWithRank1OffsetsSizes
    ENTRY main {
      input = bf16[4,1024,4096] parameter(0)
      output = bf16[4,1024,4096] parameter(1)
      input_offsets = s32[64] parameter(2)
      send_sizes = s32[64] parameter(3)
      output_offsets = s32[64] parameter(4)
      recv_sizes = s32[64] parameter(5)
      ROOT ra2a = bf16[4,1024,4096] ragged-all-to-all(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups={{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}}
    }
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok()) << status;
}

TEST_F(HloVerifierTest, RaggedAllToAllWithRank2OffsetsSizes) {
  const std::string hlo_string = R"(
  HloModule RaggedAllToAllWithRank2OffsetsSizes
    ENTRY main {
      input = bf16[4,1024,4096] parameter(0)
      output = bf16[4,1024,4096] parameter(1)
      input_offsets = s32[64,16] parameter(2)
      send_sizes = s32[64,16] parameter(3)
      output_offsets = s32[64,16] parameter(4)
      recv_sizes = s32[64,16] parameter(5)
      ROOT ra2a = bf16[4,1024,4096] ragged-all-to-all(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups={{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}}
    }
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_TRUE(status.ok()) << status;
}

TEST_F(HloVerifierTest, RaggedAllToAllWithInvalidOffsetsRanks) {
  const std::string hlo_string = R"(
  HloModule RaggedAllToAllWithInvalidOffsetsRanks
    ENTRY main {
      input = bf16[4,1024,4096] parameter(0)
      output = bf16[4,1024,4096] parameter(1)
      input_offsets = s32[64,16,8] parameter(2)
      send_sizes = s32[64,16,8] parameter(3)
      output_offsets = s32[64,16,8] parameter(4)
      recv_sizes = s32[64,16,8] parameter(5)
      ROOT ra2a = bf16[4,1024,4096] ragged-all-to-all(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups={{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}}
    }
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok()) << status;
  EXPECT_THAT(status.message(),
              HasSubstr("RaggedAllToAll operand 2 must be rank 1 or 2"));
}

TEST_F(HloVerifierTest, RaggedAllToAllWithRank2OffsetsShapes) {
  const std::string hlo_string = R"(
  HloModule RaggedAllToAllWithRank2OffsetsShapes
    ENTRY main {
      input = bf16[4,1024,4096] parameter(0)
      output = bf16[4,1024,4096] parameter(1)
      input_offsets = s32[64,16] parameter(2)
      send_sizes = s32[64] parameter(3)
      output_offsets = s32[64,16] parameter(4)
      recv_sizes = s32[64] parameter(5)
      ROOT ra2a = bf16[4,1024,4096] ragged-all-to-all(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups={{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}}
    }
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok()) << status;
  EXPECT_THAT(status.message(),
              HasSubstr("RaggedAllToAll operands have different shapes"));
}

TEST_F(HloVerifierTest, NoHostMemorySpaceShape) {
  constexpr absl::string_view hlo_no_host_memory_space_shape = R"(
HloModule hlo_no_host_memory_space
ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT z = f32[] add(f32[] x, f32[] y)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        hlo_no_host_memory_space_shape));

  auto status = HloVerifier{HloVerifierOpts{}.VerifyNoHostMemorySpace()}
                    .Run(module.get())
                    .status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, NegativeHostMemorySpaceShape) {
  constexpr absl::string_view hlo_with_host_memory_space_shape = R"(
HloModule custom_call_bitcast_module
ENTRY main {
  param.1 = bf16[8,1,64]{2,0,1} parameter(0)
  custom-call.2 = bf16[8,1,64]{2,0,1} custom-call(param.1), custom_call_target="MoveToHost"
  ROOT bitcast.3 = bf16[8,1,64]{2,1,0:S(5)} bitcast(custom-call.2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        hlo_with_host_memory_space_shape));

  auto status = HloVerifier{HloVerifierOpts{}.VerifyNoHostMemorySpace()}
                    .Run(module.get())
                    .status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Instruction shouldn't have the layout of host memory space"));
}

TEST_F(HloVerifierTest, VerifyBuffersEntryParameterCannotHaveBuffers) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p = b(f32[32]) parameter(0)
    ROOT r = f32[32] custom-call(p), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("buffers aren't allowed in this context"));
}
TEST_F(HloVerifierTest, VerifyBuffersPinMissingAlias) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    a = b(f32[32]) custom-call(p0), custom_call_target="Pin"
    ROOT b = f32[32] custom-call(a), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("custom-call to Pin must have one output-to-operand aliasing"));
}

TEST_F(HloVerifierTest, VerifyBuffersUnpinMissingAlias) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    a = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    ROOT b = f32[32] custom-call(a), custom_call_target="Unpin"
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr(
          "custom-call to Unpin must have one output-to-operand aliasing"));
}

TEST_F(HloVerifierTest, VerifyBuffersAddOpCannotHaveBuffers) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    a = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    b = b(f32[32]) add(a, a)
    ROOT c = f32[32] custom-call(b), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Expected array argument"));
}

TEST_F(HloVerifierTest, VerifyBuffersSpecialCustomCallTargets) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    a = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    ROOT c = f32[32] custom-call(a), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, VerifyBuffersResultBufferNotInOperands) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    b = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    call0 = b(f32[32]) custom-call(b), custom_call_target="start_send",
      output_to_operand_aliasing={{}: (0, {})}
    a = f32[32] add(p0, p0)
    call1 = (b(f32[16]), b(f32[32]), token[]) custom-call(call0),
      custom_call_target="end_send",
      output_to_operand_aliasing={{1}: (0, {})},
      custom_call_has_side_effect=true
    ROOT c = copy(a)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("buffer is used in results but not in operands"));
}

TEST_F(HloVerifierTest, VerifyBuffersBufferInResultMultipleTimes) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    b = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    call0 = b(f32[32]) custom-call(b), custom_call_target="start_send",
      output_to_operand_aliasing={{}: (0, {})}
    a = f32[32] add(p0, p0)
    call1 = (b(f32[32]), b(f32[32]), token[]) custom-call(call0),
      custom_call_target="end_send",
      output_to_operand_aliasing={{0}: (0, {}), {1}: (0, {})},
      custom_call_has_side_effect=true
    ROOT c = copy(a)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("buffer is used in results multiple times"));
}

TEST_F(HloVerifierTest, VerifyBuffersBufferWithTwoWritesStraightLine) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    b0 = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    call0 = (b(f32[32]), u32[], token[]) custom-call(b0),
      custom_call_target="foo",
      output_to_operand_aliasing={{0}: (0, {})}
    b1 = b(f32[32]) get-tuple-element(call0), index=0
    b2 = b(f32[32]) get-tuple-element(call0), index=0
    // Writer.
    tuple = (b(f32[32]), f32[32]) tuple(b1, p0)
    call1 = (b(f32[32]), token[]) custom-call(tuple),
      custom_call_target="writer",
      output_to_operand_aliasing={{0}: (0, {0})},
      custom_call_has_side_effect=true
    // Another writer.
    ROOT v = f32[32] custom-call(b2), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("an HLO buffer value has more than one writers"));
}

TEST_F(HloVerifierTest, VerifyBuffersBufferWithTwoWritesWhileRelated1) {
  const char* const hlo = R"(
  // Infinite loop to keep IR small.
  cond {
    param = (s32[], b(s32[2])) parameter(0)
    ROOT infinite_loop = pred[] constant(true)
  }

  body {
    param = (s32[], b(s32[2])) parameter(0)
    count = get-tuple-element(%param), index=0
    b1 = get-tuple-element(%param), index=1
    b2 = b(s32[2]) custom-call(b1), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT result = (s32[], b(s32[2])) tuple(count, b2)
  }

  ENTRY test_computation {
    c0 = s32[] constant(0)
    c1 = s32[] constant(1)
    init = s32[2] broadcast(c1), dimensions={}
    b0 = b(s32[2]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    while_init = (s32[], b(s32[2])) tuple(c0, b0)
    while_result = (s32[], b(s32[2])) while(while_init), body=body,
      condition=cond
    // b0 is written by while-loop and Unpin.
    ROOT v = s32[2] custom-call(b0), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("an HLO buffer value has more than one writers"));
}

TEST_F(HloVerifierTest, VerifyBuffersBufferWithTwoWritesWhileRelated2) {
  const char* const hlo = R"(
  // Infinite loop to keep IR small.
  cond {
    param = (s32[], b(s32[2])) parameter(0)
    ROOT infinite_loop = pred[] constant(true)
  }

  body {
    param = (s32[], b(s32[2])) parameter(0)
    count = get-tuple-element(%param), index=0
    b1 = get-tuple-element(%param), index=1
    b2 = b(s32[2]) custom-call(b1), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT result = (s32[], b(s32[2])) tuple(count, b2)
  }

  ENTRY test_computation {
    c0 = s32[] constant(0)
    c1 = s32[] constant(1)
    init = s32[2] broadcast(c1), dimensions={}
    b0 = b(s32[2]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    while_init = (s32[], b(s32[2])) tuple(c0, b0)
    while_result = (s32[], b(s32[2])) while(while_init), body=body,
      condition=cond
    b1 = b(s32[2]) get-tuple-element(while_result), index=1
    // b1 is written by bar and Unpin.
    b2 = b(s32[2]) custom-call(b1), custom_call_target="bar",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[2] custom-call(b0), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("an HLO buffer value has more than one writers"));
}

TEST_F(HloVerifierTest, VerifyBuffersBufferWithTwoWritesWhileBodyParam) {
  const char* const hlo = R"(
  // Infinite loop to keep IR small.
  cond {
    param = (s32[], b(s32[2])) parameter(0)
    ROOT infinite_loop = pred[] constant(true)
  }

  body {
    param = (s32[], b(s32[2])) parameter(0)
    count = get-tuple-element(%param), index=0
    b1 = get-tuple-element(%param), index=1
    // b1 is written by foo and pass back to the while-loop.
    b2 = b(s32[2]) custom-call(b1), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
    tuple = (s32[], b(s32[2])) tuple(count, b1)
    b3 = b(s32[2]) get-tuple-element(tuple), index=1
    ROOT result = (s32[], b(s32[2])) tuple(count, b3)
  }

  ENTRY test_computation {
    c0 = s32[] constant(0)
    c1 = s32[] constant(1)
    init = s32[2] broadcast(c1), dimensions={}
    b0 = b(s32[2]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    while_init = (s32[], b(s32[2])) tuple(c0, b0)
    while_result = (s32[], b(s32[2])) while(while_init), body=body, condition=cond
    b1 = b(s32[2]) get-tuple-element(while_result), index=1
    ROOT v = s32[2] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("an HLO buffer value has more than one writers"));
}

TEST_F(HloVerifierTest, VerifyBuffersBufferWithTwoWritesWhileBody) {
  const char* const hlo = R"(
  // Infinite loop to keep IR small.
  cond {
    param = (s32[], b(s32[2])) parameter(0)
    ROOT infinite_loop = pred[] constant(true)
  }

  body {
    param = (s32[], b(s32[2])) parameter(0)
    count = get-tuple-element(%param), index=0
    b2 = get-tuple-element(%param), index=1
    b3 = b(s32[2]) custom-call(b2), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
    // b3 is modified by bar and also fed back to the while-loop.
    b4 = b(s32[2]) custom-call(b3), custom_call_target="bar",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT result = (s32[], b(s32[2])) tuple(count, b3)
  }

  ENTRY test_computation {
    c0 = s32[] constant(0)
    c1 = s32[] constant(1)
    init = s32[2] broadcast(c1), dimensions={}
    b0 = b(s32[2]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    while_init = (s32[], b(s32[2])) tuple(c0, b0)
    while_result = (s32[], b(s32[2])) while(while_init), body=body, condition=cond
    b1 = b(s32[2]) get-tuple-element(while_result), index=1
    ROOT v = s32[2] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("an HLO buffer value has more than one writers"));
}

TEST_F(HloVerifierTest, VerifyBuffersOperandBufferNotInResult) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    b = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    call0 = b(f32[32]) custom-call(b), custom_call_target="start_send",
      output_to_operand_aliasing={{}: (0, {})}
    a = f32[32] add(p0, p0)
    call1 = (f32[32], token[]) custom-call(call0),
      custom_call_target="read_only",
      custom_call_has_side_effect=true
    ROOT c = copy(a)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("buffer is used in operands but not in results"));
}

TEST_F(HloVerifierTest, VerifyBuffersNestedInOperands) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    b0 = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    tuple = (b(f32[32]), f32[32]) tuple(b0, p0)
    b1 = b(f32[32]) custom-call(tuple), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {0})}
    ROOT v0 = f32[32] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, VerifyBuffersNestedInResults) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    b0 = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    call = ((b(f32[32])), f32[]) custom-call(b0),
      custom_call_target="foo",
      output_to_operand_aliasing={{0, 0}: (0, {})}
    b1 = (b(f32[32])) get-tuple-element(call), index=0
    b2 = b(f32[32]) get-tuple-element(b1), index=0
    ROOT v0 = f32[32] custom-call(b2), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, VerifyBuffersStraightLineChain) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[32] parameter(0)
    b0 = b(f32[32]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    async-start = (b(f32[32]), u32[], token[])
      custom-call(b0), custom_call_target="start_send",
      output_to_operand_aliasing={{0}: (0, {})}
    a = f32[32] add(p0, p0)
    b1 = b(f32[32]) get-tuple-element(async-start), index=0
    v0 = u32[] get-tuple-element(async-start), index=1
    v1 = token[] get-tuple-element(async-start), index=2
    async-done = (b(f32[32]), token[]) custom-call(b1, v0, v1),
      custom_call_target="end_send",
      output_to_operand_aliasing={{0}: (0, {})},
      custom_call_has_side_effect=true
    ROOT c = copy(a)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, VerifyBuffersRotatedChain) {
  const char* const hlo = R"(
  HloModule module

  // Infinite loop to keep IR small.
  cond {
    param = (s32[], b(s32[2])) parameter(0)
    ROOT infinite_loop = pred[] constant(true)
  }

  body {
    param = (s32[], b(s32[2])) parameter(0)
    count = get-tuple-element(%param), index=0
    b3 = get-tuple-element(%param), index=1

    c1 = s32[] constant(1)
    new_count = s32[] add(count, c1)
    b4 = b(s32[2]) custom-call(b3), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
    b5 = b(s32[2]) custom-call(b4), custom_call_target="bar",
      output_to_operand_aliasing={{}: (0, {})}
    v0 = s32[2] custom-call(b5), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
    c1_broadcast = s32[2] broadcast(c1), dimensions={}
    v1 = s32[2] add(c1_broadcast, v0)

    b6 = b(s32[2]) custom-call(v1), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    ROOT result = (s32[], b(s32[2])) tuple(new_count, b6)
  }

  ENTRY test_computation {
    c0 = s32[] constant(0)
    c1 = s32[] constant(1)
    init = s32[2] broadcast(c1), dimensions={}
    b0 = b(s32[2]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    while_init = (s32[], b(s32[2])) tuple(c0, b0)
    while_result = (s32[], b(s32[2])) while(while_init), body=body, condition=cond
    b1 = b(s32[2]) get-tuple-element(while_result), index=1
    ROOT v = s32[2] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTestForCollectiveDeadlocks,
       VerifySendRecvDeadlockNotCheckedOnUnscheduledModule) {
  const char* const hlo = R"(
  HloModule module

  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{1,2}}"}
    send1-done = token[] send-done(send1), channel_id=1
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{2,3}}"}
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    p0 = f32[10] parameter(0)
    p1 = bf16[10] parameter(1)
    ROOT ag = (f32[20], bf16[20]) all-gather(p0, p1), dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks, VerifySendRecvDeadlockOnRecv) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  ENTRY test_computation {
    after_all = token[] after-all()
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1, frontend_attributes={
            _xla_send_recv_source_target_pairs="{{3,0}}"}
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    recv2 = (f32[], u32[], token[]) recv(after_all), channel_id=2, frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1}}"}
    ROOT recv2-done = (f32[], token[]) recv-done(recv2), channel_id=2
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Expected send to match recv")));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks, VerifySendRecvDeadlockOnSend) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1, frontend_attributes={
            _xla_send_recv_source_target_pairs="{{3,0}}"}
    send1-done = token[] send-done(send1), channel_id=1
    send2 = (f32[], u32[], token[]) send(c0, after_all), channel_id=2, frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1}}"}
    ROOT send2-done = token[] send-done(send2), channel_id=2
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Expected recv to match send")));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks,
       VerifySendRecvDeadlockOnOtherCollectives) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1, frontend_attributes={
            _xla_send_recv_source_target_pairs="{{3,0}}"}
    send1-done = token[] send-done(send1), channel_id=1
    p0 = f32[10] parameter(0)
    p1 = bf16[10] parameter(1)
    ROOT ag = (f32[20], bf16[20]) all-gather(p0, p1), dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(
      verifier().Run(module.get()),
      StatusIs(
          absl::StatusCode::kInternal,
          HasSubstr(
              "Introducing the following instruction will cause a deadlock")));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks,
       VerifySendRecvDeadlockOverMultipleComputations) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  while_body {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1, frontend_attributes={
            _xla_send_recv_source_target_pairs="{{3,0}}"}
    send1-done = token[] send-done(send1), channel_id=1
    params = (f32[10], bf16[10]) parameter(0)
    p0 = f32[10] get-tuple-element(params), index=0
    p1 = bf16[10] get-tuple-element(params), index=1
    ag = (f32[20], bf16[20]) all-gather(p0, p1), dimensions={0}
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    ag_first_result = f32[20] get-tuple-element(ag), index=0
    recv1_result = f32[] get-tuple-element(recv1-done), index=0
    recv1_token = token[] get-tuple-element(recv1-done), index=1
    ROOT result = (f32[20], f32[], token[]) tuple(ag_first_result, recv1_result, recv1_token)
  }

  while_condition {
    param = (f32[10], bf16[10]) parameter(0)
    ROOT infinite_loop = pred[] constant(true)
  }

  ENTRY test_computation {
    after_all = token[] after-all()
    recv = (f32[], u32[], token[]) recv(after_all), channel_id=1, frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{1,2},{2,3}}"}
    recv_done = (f32[], token[]) recv-done(recv), channel_id=1
    p0 = f32[10] parameter(0)
    p1 = bf16[10] parameter(1)
    init = (f32[10], bf16[10]) tuple(p0, p1)
    while = (f32[20], f32[], token[]) while(init),
        condition=while_condition, body=while_body
    another_recv_token = token[] get-tuple-element(while), index=2
    another_recv = (f32[], u32[], token[]) recv(another_recv_token), channel_id=2
    ROOT another_recv_done = (f32[], token[]) recv-done(another_recv), channel_id=2
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(
      verifier().Run(module.get()),
      StatusIs(
          absl::StatusCode::kInternal,
          HasSubstr(
              "Expected send and recv instructions to have the same "
              "source-target pairs, but could not match some instructions.")));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks,
       VerifySendRecvDeadlockOnNonMatchingSourceTargetPairs) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{1,2}}"}
    send1-done = token[] send-done(send1), channel_id=1
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{2,3}}"}
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    p0 = f32[10] parameter(0)
    p1 = bf16[10] parameter(1)
    ROOT ag = (f32[20], bf16[20]) all-gather(p0, p1), dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(
      verifier().Run(module.get()),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Expected send and recv instructions to have the same "
                         "source-target pairs")));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks,
       VerifySendRecvDeadlockOnDuplicateSource) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{0,2}}"}
    send1-done = token[] send-done(send1), channel_id=1
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{0,2}}"}
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    p0 = f32[10] parameter(0)
    p1 = bf16[10] parameter(1)
    ROOT ag = (f32[20], bf16[20]) all-gather(p0, p1), dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(
      verifier().Run(module.get()),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Expected send and recv instructions to have unique "
                         "source and target pairs")));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks,
       VerifySendRecvDeadlockOnDuplicateTarget) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{2,1}}"}
    send1-done = token[] send-done(send1), channel_id=1
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{2,1}}"}
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    p0 = f32[10] parameter(0)
    p1 = bf16[10] parameter(1)
    ROOT ag = (f32[20], bf16[20]) all-gather(p0, p1), dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(
      verifier().Run(module.get()),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Expected send and recv instructions to have unique "
                         "source and target pairs")));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks, VerifySendRecvDeadlockOnCycle) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{1,0}}"}
    send1-done = token[] send-done(send1), channel_id=1
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{1,0}}"}
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    p0 = f32[10] parameter(0)
    p1 = bf16[10] parameter(1)
    ROOT ag = (f32[20], bf16[20]) all-gather(p0, p1), dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Expected send and recv instructions to have "
                                 "non-cyclical source-target pairs")));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks, VerifySendRecvNoDeadlocks) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{1,2},{2,3}}"}
    send1-done = token[] send-done(send1), channel_id=1
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1},{1,2},{2,3}}"}
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    p0 = f32[10] parameter(0)
    p1 = bf16[10] parameter(1)
    ROOT ag = (f32[20], bf16[20]) all-gather(p0, p1), dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), IsOkAndHolds(false));
}
TEST_F(HloVerifierTestForCollectiveDeadlocks,
       VerifySendRecvNoDeadlocksWithWhileLoop) {
  const char* const hlo = R"(
  HloModule module, is_scheduled=true

  while_body {
    c0 = f32[] parameter(0)
    after_all = token[] after-all()
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1, frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1}}"}
    send1-done = token[] send-done(send1), channel_id=1
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1, frontend_attributes={
            _xla_send_recv_source_target_pairs="{{1,0}}"}
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    ROOT recv1_result = f32[] get-tuple-element(recv1-done), index=0
  }

  while_condition {
    c0 = f32[] parameter(0)
    ROOT infinite_loop = pred[] constant(true)
  }

  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    recv1 = (f32[], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{0,1}}"}
    recv1-done = (f32[], token[]) recv-done(recv1), channel_id=1
    ROOT while_res = f32[] while(c0), condition=while_condition, body=while_body
    send1 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs="{{1,0}}"}
    send1-done = token[] send-done(send1), channel_id=1
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks,
       VerifyAsyncComputationWithMultipleSendRecvs) {
  const char* const hlo = R"(
HloModule nccl_group_send_recv_no_loop_x4, is_scheduled=true

wrapped_send_recv {
  param0 = f32[] parameter(0)
  param1 = token[] parameter(1)
  send1 = (f32[], u32[], token[]) send(param0, param1), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2}}}
  param2 = f32[] parameter(2)
  param3 = token[] parameter(3)
  send2 = (f32[], u32[], token[]) send(param2, param3), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{2,3}}}
  param4 = token[] parameter(4)
  recv1 = (f32[], u32[], token[]) recv(param4), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2}}}
  param5 = token[] parameter(5)
  recv2 = (f32[], u32[], token[]) recv(param5), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{2,3}}}
  ROOT out = ((f32[], u32[], token[]), (f32[], u32[], token[]),
    (f32[], u32[], token[]), (f32[], u32[], token[]))
    tuple(send1, send2, recv1, recv2)
}

ENTRY main {
  data1 = f32[] constant(10)
  after-all1 = token[] after-all()
  data2 = f32[] constant(20)
  after-all2 = token[] after-all()
  async-comp-start = ((f32[], token[], f32[], token[], token[], token[]),
    ((f32[], u32[], token[]), (f32[], u32[], token[]), (f32[], u32[], token[]),
    (f32[], u32[], token[])), s32[]) async-start(data1, after-all1,
    data2, after-all2, after-all1, after-all2), calls=wrapped_send_recv,
    frontend_attributes={_collectives_group=""}
  async-comp-done = ((f32[], u32[], token[]), (f32[], u32[], token[]),
    (f32[], u32[], token[]), (f32[], u32[], token[])) async-done(async-comp-start)
  unpack-recv-done1 = (f32[], u32[], token[]) get-tuple-element(async-comp-done), index=2
  recv-done-data1 = f32[] get-tuple-element(unpack-recv-done1), index=0
  recv-done-token1 = token[] get-tuple-element(unpack-recv-done1), index=2
  recv-done1 = (f32[], token[]) tuple(recv-done-data1, recv-done-token1),
    control-predecessors={async-comp-start}
  data-out1 = f32[] get-tuple-element(recv-done1), index=0
  unpack-recv-done2 = (f32[], u32[], token[]) get-tuple-element(async-comp-done), index=3
  recv-done-data2 = f32[] get-tuple-element(unpack-recv-done2), index=0
  recv-done-token2 = token[] get-tuple-element(unpack-recv-done2), index=2
  recv-done2 = (f32[], token[]) tuple(recv-done-data2, recv-done-token2),
    control-predecessors={async-comp-start}
  data-out2 = f32[] get-tuple-element(recv-done2), index=0
  ROOT out = (f32[], f32[]) tuple(data-out1, data-out2)
  unpack-send-done1 = (f32[], u32[], token[]) get-tuple-element(async-comp-done), index=0
  send-done1 = token[] get-tuple-element(unpack-send-done1), index=2
  unpack-send-done2 = (f32[], u32[], token[]) get-tuple-element(async-comp-done), index=1
  send-done2 = token[] get-tuple-element(unpack-send-done2), index=2
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(HloVerifierTestForCollectiveDeadlocks,
       VerifyAsyncComputationPartiallyPipelined) {
  const char* const hlo = R"(
HloModule nccl_group_send_recv_no_loop_x4, is_scheduled=true

wrapped_send_recv {
  param0 = f32[] parameter(0)
  param1 = token[] parameter(1)
  send1 = (f32[], u32[], token[]) send(param0, param1), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2}}}
  param2 = f32[] parameter(2)
  param3 = token[] parameter(3)
  send2 = (f32[], u32[], token[]) send(param2, param3), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{2,3}}}
  param4 = token[] parameter(4)
  recv1 = (f32[], u32[], token[]) recv(param4), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2}}}
  param5 = token[] parameter(5)
  recv2 = (f32[], u32[], token[]) recv(param5), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{2,3}}}
  ROOT out = ((f32[], u32[], token[]), (f32[], u32[], token[]),
    (f32[], u32[], token[]), (f32[], u32[], token[]))
    tuple(send1, send2, recv1, recv2)
}

ENTRY main {
  data1 = f32[] constant(10)
  after-all1 = token[] after-all()
  data2 = f32[] constant(20)
  after-all2 = token[] after-all()
  data3 = f32[] constant(30)
  after-all3 = token[] after-all()
  bwd_send = (f32[], u32[], token[]) send(data3, after-all3), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{1,0}}}
  bwd_send_done = token[] send-done(bwd_send), channel_id=0
  async-comp-start = ((f32[], token[], f32[], token[], token[], token[]),
    ((f32[], u32[], token[]), (f32[], u32[], token[]), (f32[], u32[], token[]),
    (f32[], u32[], token[])), s32[]) async-start(data1, after-all1,
    data2, after-all2, after-all1, after-all2), calls=wrapped_send_recv,
    frontend_attributes={_collectives_group=""}
  async-comp-done = ((f32[], u32[], token[]), (f32[], u32[], token[]),
    (f32[], u32[], token[]), (f32[], u32[], token[])) async-done(async-comp-start)
  bwd_recv = (f32[], u32[], token[]) recv(after-all3), channel_id=0,
    frontend_attributes={_xla_send_recv_source_target_pairs={{1,0}}}
  bwd_recv_done = (f32[], token[]) recv-done(bwd_recv), channel_id=0
  unpack-recv-done1 = (f32[], u32[], token[]) get-tuple-element(async-comp-done), index=2
  recv-done-data1 = f32[] get-tuple-element(unpack-recv-done1), index=0
  recv-done-token1 = token[] get-tuple-element(unpack-recv-done1), index=2
  recv-done1 = (f32[], token[]) tuple(recv-done-data1, recv-done-token1),
    control-predecessors={async-comp-start}
  data-out1 = f32[] get-tuple-element(recv-done1), index=0
  unpack-recv-done2 = (f32[], u32[], token[]) get-tuple-element(async-comp-done), index=3
  recv-done-data2 = f32[] get-tuple-element(unpack-recv-done2), index=0
  recv-done-token2 = token[] get-tuple-element(unpack-recv-done2), index=2
  recv-done2 = (f32[], token[]) tuple(recv-done-data2, recv-done-token2),
    control-predecessors={async-comp-start}
  data-out2 = f32[] get-tuple-element(recv-done2), index=0
  ROOT out = (f32[], f32[]) tuple(data-out1, data-out2)
  unpack-send-done1 = (f32[], u32[], token[]) get-tuple-element(async-comp-done), index=0
  send-done1 = token[] get-tuple-element(unpack-send-done1), index=2
  unpack-send-done2 = (f32[], u32[], token[]) get-tuple-element(async-comp-done), index=1
  send-done2 = token[] get-tuple-element(unpack-send-done2), index=2
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(HloVerifierTest, VerifyMatchingSendSameChannel) {
  const char* const hlo = R"(
  HloModule module
  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send0 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1, is_host_transfer=true
    send0-done = token[] send-done(send0), channel_id=1, is_host_transfer=true
    c1 = f32[] constant(1)
    send1 = (f32[], u32[], token[]) send(c1, send0-done), channel_id=1, is_host_transfer=true
    ROOT send1-done = token[] send-done(send1), channel_id=1, is_host_transfer=true
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOkAndHolds(false));
}

TEST_F(HloVerifierTest, VerifyMatchingSendSameChannelDifferentShape) {
  const char* const hlo = R"(
  HloModule module
  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send0 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1, is_host_transfer=true
    send0-done = token[] send-done(send0), channel_id=1, is_host_transfer=true
    c1 = f32[10] constant(1)
    send1 = (f32[10], u32[], token[]) send(c1, send0-done), channel_id=1, is_host_transfer=true
    ROOT send1-done = token[] send-done(send1), channel_id=1, is_host_transfer=true
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()),
              absl_testing::StatusIs(
                  absl::StatusCode::kInternal,
                  HasSubstr("Host-transfer send/recv instructions that use the "
                            "same channel must be identical")));
}

TEST_F(HloVerifierTest, VerifyMatchingSendSameChannelDifferentAttributes) {
  const char* const hlo = R"(
  HloModule module
  ENTRY test_computation {
    c0 = f32[] constant(0)
    after_all = token[] after-all()
    send0 = (f32[], u32[], token[]) send(c0, after_all), channel_id=1, is_host_transfer=true, frontend_attributes={_xla_host_transfer_rendezvous="_foo"}
    send0-done = token[] send-done(send0), channel_id=1, is_host_transfer=true
    c1 = f32[] constant(1)
    send1 = (f32[], u32[], token[]) send(c1, send0-done), channel_id=1, is_host_transfer=true
    ROOT send1-done = token[] send-done(send1), channel_id=1, is_host_transfer=true, frontend_attributes={_xla_host_transfer_rendezvous="_bar"}
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()),
              absl_testing::StatusIs(
                  absl::StatusCode::kInternal,
                  HasSubstr("Host-transfer send/recv instructions that use the "
                            "same channel must be identical")));
}

TEST_F(HloVerifierTest, MismatchPartitionCount) {
  const char* const hlo = R"(
HloModule all_gather_module

ENTRY main {
  %data = f32[1024]{0} parameter(0)
  // all-gather on 4 partitions.
  ROOT %ag = f32[4096]{0} all-gather(%data),
    dimensions={0}, replica_groups={{0,1,2,3}},
    use_global_device_ids=true, channel_id=1
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  module->mutable_config().set_replica_count(1);
  module->mutable_config().set_num_partitions(8);
  EXPECT_THAT(
      verifier().Run(module.get()),
      absl_testing::StatusIs(absl::StatusCode::kInternal,
                             HasSubstr("replica groups should contain")));
}

TEST_F(HloVeriferSkipCheckReplicaGroups, MismatchPartitionCount) {
  const char* const hlo = R"(
HloModule all_gather_module

ENTRY main {
  %data = f32[1024]{0} parameter(0)
  // all-gather on 4 partitions.
  ROOT %ag = f32[4096]{0} all-gather(%data),
    dimensions={0}, replica_groups={{0,1,2,3}},
    use_global_device_ids=true, channel_id=1
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  module->mutable_config().set_replica_count(1);
  module->mutable_config().set_num_partitions(8);
  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOk());
}

TEST_F(HloVerifierTest, AllGatherWithUnexpectedTupleOperandShape) {
  const char* const kHlo = R"(
  HloModule all_gather_module

  ENTRY main {
    input = (f32[128,32], f32[128,32]) parameter(0)
    ROOT all-gather = f32[128,32] all-gather(input),
      replica_groups={{0,1}}, dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("ag->operand(i)->shape().IsArray()"));
}

TEST_F(HloVerifierTest, AllGatherWithUnexpectedArrayOutputShape) {
  const char* const kHlo = R"(
  HloModule all_gather_module

  ENTRY main {
    p0 = f32[128,32] parameter(0)
    p1 = f32[128,32] parameter(1)
    ROOT all-gather = f32[128,32] all-gather(p0, p1),
      replica_groups={{0,1}}, dimensions={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("ag->shape().IsTuple() && "
                "ag->operand_count() == ag->shape().tuple_shapes().size()"));
}

TEST_F(HloVerifierTest, ReduceScatterWithUnexpectedTupleOperandShape) {
  const char* const kHlo = R"(
  HloModule reduce_scatter_module

  reduce {
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }

  ENTRY main {
    input = (f32[128,32], f32[128,32]) parameter(0)
    ROOT reduce-scatter = f32[64,32] reduce-scatter(input),
      replica_groups={{0,1}}, dimensions={0}, to_apply=reduce
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("ars->operand(i)->shape().IsArray()"));
}

TEST_F(HloVerifierTest, ReduceScatterWithUnexpectedArrayOutputShape) {
  const char* const kHlo = R"(
  HloModule reduce_scatter_module

  reduce {
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }

  ENTRY main {
    p0 = f32[128,32] parameter(0)
    p1 = f32[128,32] parameter(1)
    ROOT reduce-scatter = f32[64,32] reduce-scatter(p0, p1),
      replica_groups={{0,1}}, dimensions={0}, to_apply=reduce
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("ars->shape().IsTuple() && "
                "ars->operand_count() == ars->shape().tuple_shapes().size()"));
}

TEST_F(HloVerifierTest, AllGatherStartWithUnexpectedArrayOutputShape) {
  const char* const kHlo = R"(
  HloModule all_gather_module

  ENTRY main {
    input = f32[128,32] parameter(0)
    all-gather-start = f32[128,32] all-gather-start(input),
      replica_groups={{0,1}}, dimensions={0}
    ROOT all-gather-done = f32[128,32] all-gather-done(all-gather-start)
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  absl::Status status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("ag->shape().IsTuple()"));
}

TEST_F(HloVerifierTest, ScaledDotWithNoScalesFails) {
  static constexpr absl::string_view kScaledDotHloString = R"(
    HloModule module
    ENTRY entry_computation {
      a = bf16[2,10] parameter(0)
      b = bf16[10,2] parameter(1)
      a_scale = bf16[] constant(1)
      b_scale = bf16[] constant(1)
      ROOT dot = f32[2,2] scaled-dot(a, b, a_scale, b_scale),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kScaledDotHloString));

  auto status = verifier().Run(module.get()).status();
  EXPECT_THAT(
      status,
      absl_testing::StatusIs(
          absl::StatusCode::kFailedPrecondition,
          HasSubstr("At least one of the scales should be not a scalar in")));
}

TEST_F(HloVerifierTest, ScaledDotWithBothScalesSucceeds) {
  static constexpr absl::string_view kScaledDotHloString = R"(
    HloModule module
    ENTRY entry_computation {
      a = f8e5m2[2,10] parameter(0)
      b = f8e8m0fnu[10,2] parameter(1)
      a_scale = f8e5m2[2,2] parameter(2)
      b_scale = f8e8m0fnu[2,2] parameter(3)
      ROOT dot = f32[2,2] scaled-dot(a, b, a_scale, b_scale),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kScaledDotHloString));
  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOkAndHolds(false));
}

TEST_F(HloVerifierTest, ScaledDotInvalidScaleShapeFails) {
  static constexpr absl::string_view kScaledDotHloString = R"(
    HloModule module
    ENTRY entry_computation {
      a = f32[2,10] parameter(0)
      b = f32[10,2] parameter(1)
      a_scale = f32[2,2,2] parameter(2)
      b_scale = f32[2,2,2] parameter(3)
      ROOT dot = f32[2,2] scaled-dot(a, b, a_scale, b_scale),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kScaledDotHloString));

  auto status = verifier().Run(module.get()).status();
  EXPECT_THAT(status,
              absl_testing::StatusIs(
                  absl::StatusCode::kFailedPrecondition,
                  HasSubstr("different number of dimensions than operand")))
      << status;
}

TEST_F(HloVerifierTest, ScaledDotWithInvalidScaleContractingDimSizeFails) {
  static constexpr absl::string_view kScaledDotHloString = R"(
    HloModule module
    ENTRY entry_computation {
      a = f32[2,10] parameter(0)
      b = f32[10,2] parameter(1)
      a_scale = f32[2,6] parameter(2)
      b_scale = f32[6,2] parameter(3)
      ROOT dot = f32[2,2] scaled-dot(a, b, a_scale, b_scale),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kScaledDotHloString));

  auto status = verifier().Run(module.get()).status();
  EXPECT_THAT(status, absl_testing::StatusIs(
                          absl::StatusCode::kFailedPrecondition,
                          HasSubstr("should be a multiple of dimension")))
      << status;
}

TEST_F(HloVerifierTest, ScaledDotWithScaleNonContractingDimSucceeds) {
  static constexpr absl::string_view kScaledDotHloString = R"(
    HloModule module
    ENTRY entry_computation {
      a = f32[2,10] parameter(0)
      b = f32[10,2] parameter(1)
      a_scale = f32[1,5] parameter(2)
      b_scale = f32[5,1] parameter(3)
      ROOT dot = f32[2,2] scaled-dot(a, b, a_scale, b_scale),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kScaledDotHloString));

  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOkAndHolds(false));
}

TEST_F(HloVerifierTest, VerifyBuffersLayoutChangeInPinAllowed) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[4,2]{1,0} parameter(0)
    a = b(f32[4,2]{0,1}) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    ROOT c = f32[4,2]{0,1} custom-call(a), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_TRUE(status.ok());
}

TEST_F(HloVerifierTest, VerifyBuffersAsyncCallWithoutAlias) {
  const char* const hlo = R"(
  HloModule AsyncOpsWithBuffers

  ENTRY Entry {
  p0 = f32[10] parameter(0)
  b0 = b(f32[10]) custom-call(p0), custom_call_target="Pin",
    output_to_operand_aliasing={{}: (0, {})}
  async-start = ((b(f32[10])), b(f32[10])) custom-call-start(b0),
    custom_call_target="foo"
  async-done = b(f32[10]) custom-call-done(async-start)
  ROOT v = f32[10]{0} custom-call(async-done), custom_call_target="Unpin",
    output_to_operand_aliasing={{}: (0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(
      verifier().Run(module.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("buffer is used in operands but not in results")));
}

TEST_F(HloVerifierTest, VerifyBuffersAsyncCallWithAlias) {
  const char* const hlo = R"(
  HloModule AsyncOpsWithBuffers

  ENTRY Entry {
  p0 = f32[10] parameter(0)
  b0 = b(f32[10]) custom-call(p0), custom_call_target="Pin",
    output_to_operand_aliasing={{}: (0, {})}
  async-start = ((b(f32[10])), b(f32[10])) custom-call-start(b0),
    custom_call_target="foo", output_to_operand_aliasing={{}: (0, {})}
  async-done = b(f32[10]) custom-call-done(async-start)
  ROOT v = f32[10]{0} custom-call(async-done), custom_call_target="Unpin",
    output_to_operand_aliasing={{}: (0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), StatusIs(absl::StatusCode::kOk));
}

TEST_F(HloVerifierTest, VerifyBuffersAsyncCallStreamAnnotated) {
  const char* const hlo = R"(
  HloModule AsyncOpsWithBuffers

  async_comp {
   pa1 = b(s32[4]) parameter(0)
   ROOT va1 = b(s32[4]) custom-call(pa1),
     custom_call_target="xla.gpu.update_buffer1",
     output_to_operand_aliasing={{}: (0, {})}, api_version=API_VERSION_TYPED_FFI
  }

  ENTRY test_computation {
    p0 = s32[4] parameter(0)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    b1 = b(s32[4]) call(b0), to_apply=async_comp,
      frontend_attributes={_xla_stream_annotation="1", inlineable="false"}
    ROOT v = s32[4] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), StatusIs(absl::StatusCode::kOk));
}

TEST_F(HloVerifierTest, VerifyBuffersAsyncCallExpandedStreamAnnotated) {
  const char* const hlo = R"(
  HloModule AsyncOpsWithBuffers

  async_comp {
   pa1 = b(s32[4]) parameter(0)
   ROOT va1 = b(s32[4]) custom-call(pa1),
     custom_call_target="xla.gpu.update_buffer1",
     output_to_operand_aliasing={{}: (0, {})}, api_version=API_VERSION_TYPED_FFI
  }

  async_computation (param_0: b(s32[4])) -> b(s32[4]) {
    param_0 = b(s32[4]) parameter(0), metadata={scheduling_name="param_0"}
    ROOT b = b(s32[4]) call(param_0), to_apply=async_comp,
      frontend_attributes={inlineable="false"}, metadata={scheduling_name="b"}
  }

  ENTRY test_computation {
    p0 = s32[4] parameter(0)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    call-start = ((b(s32[4]{0})), b(s32[4]{0})) async-start(b0),
      calls=async_computation,
      frontend_attributes={_xla_stream_annotation="1",inlineable="false"},
      metadata={scheduling_name="call-start"}
    call-done = b(s32[4]{0}) async-done(call-start),
      frontend_attributes={_xla_stream_annotation="1",inlineable="false"},
      metadata={scheduling_name="call-done"}
    ROOT v = s32[4] custom-call(call-done), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), StatusIs(absl::StatusCode::kOk));
}

TEST_F(HloVerifierTestLayoutSensitive,
       VerifyBuffersLayoutChangeInPinNotAllowed) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = f32[4,2]{1,0} parameter(0)
    a = b(f32[4,2]{0,1}) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}:(0, {})}
    ROOT c = f32[4,2]{0,1} custom-call(a), custom_call_target="Unpin",
      output_to_operand_aliasing={{}:(0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Different aliasing shapes"));
}

TEST_F(HloVerifierTest, VerifyFanOutAndFanInValid) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = s32[4] parameter(0)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    fan_out = (b(s32[4]), b(s32[4]), b(s32[4])) custom-call(b0),
      custom_call_target="FanOut", output_to_operand_aliasing={{0}: (0, {})}
    anchor = b(s32[4]) get-tuple-element(fan_out), index=0
    stream1 = b(s32[4]) get-tuple-element(fan_out), index=1
    stream2 = b(s32[4]) get-tuple-element(fan_out), index=2
    s1_out = b(s32[4]) custom-call(stream1), custom_call_target="AddOne",
      output_to_operand_aliasing={{}: (0, {})}
    fan_in = b(s32[4]) custom-call(anchor, s1_out, stream2),
      custom_call_target="FanIn", output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[4] custom-call(fan_in), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), StatusIs(absl::StatusCode::kOk));
}

TEST_F(HloVerifierTest, VerifyFanInStreamShapeMismatch) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = s32[4] parameter(0)
    p1 = s32[8] parameter(1)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    b1 = b(s32[8]) custom-call(p1), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    fan_in = b(s32[4]) custom-call(b0, b1),
      custom_call_target="FanIn", output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[4] custom-call(fan_in), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("custom-call to FanIn result must have the same shape "
                        "as all operands"));
}

TEST_F(HloVerifierTest, VerifyFanInDuplicateOperands) {
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = s32[4] parameter(0)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    fan_in = b(s32[4]) custom-call(b0, b0),
      custom_call_target="FanIn", output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[4] custom-call(fan_in), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("custom-call to FanIn must have distinct operands"));
}

TEST_F(HloVerifierTest, VerifyCrossBufferSliceCustomFusionOnStreamsValid) {
  // Verifies that HloVerifier accepts a valid two-level cross-buffer slice
  // custom fusion (wrapping an inner dynamic-update-slice custom fusion)
  // operating in-place on a FanOut stream buffer before joining at FanIn.
  const char* const hlo = R"(
  HloModule module

  inner_dus_comp {
    dst_p = b(s32[4]) parameter(0)
    src_p = s32[2] parameter(1)
    zero = s32[] constant(0)
    slice = s32[2] dynamic-slice(src_p, zero), dynamic_slice_sizes={2}
    ROOT dus = b(s32[4]) dynamic-update-slice(dst_p, slice, zero)
  }

  outer_scatter_comp {
    outer_dst = b(s32[4]) parameter(0)
    outer_src = s32[2] parameter(1)
    ROOT inner_fusion = b(s32[4]) fusion(outer_dst, outer_src), kind=kCustom,
      calls=inner_dus_comp
  }

  ENTRY computation {
    p0 = s32[4] parameter(0)
    p1 = s32[2] parameter(1)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    fan_out = (b(s32[4]), b(s32[4])) custom-call(b0),
      custom_call_target="FanOut", output_to_operand_aliasing={{0}: (0, {})}
    anchor = b(s32[4]) get-tuple-element(fan_out), index=0
    stream1 = b(s32[4]) get-tuple-element(fan_out), index=1
    scatter_fusion = b(s32[4]) fusion(stream1, p1), kind=kCustom,
      calls=outer_scatter_comp, output_to_operand_aliasing={{}: (0, {})}
    fan_in = b(s32[4]) custom-call(anchor, scatter_fusion),
      custom_call_target="FanIn", output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[4] custom-call(fan_in), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), StatusIs(absl::StatusCode::kOk));
}

TEST_F(HloVerifierTest, VerifyNonCrossBufferSliceFusionWithBuffersRejected) {
  // Verifies that HloVerifier rejects a custom fusion operating on buffer
  // shapes when it is not a recognized cross-buffer slice custom fusion.
  const char* const hlo = R"(
  HloModule module

  bad_fusion_comp {
    dst_p = b(s32[4]) parameter(0)
    ROOT copy_b = b(s32[4]) custom-call(dst_p), custom_call_target="AddOne",
      output_to_operand_aliasing={{}: (0, {})}
  }

  ENTRY computation {
    p0 = s32[4] parameter(0)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    bad_fusion = b(s32[4]) fusion(b0), kind=kCustom,
      calls=bad_fusion_comp, output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[4] custom-call(bad_fusion), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Seen buffers while buffers aren't allowed in this context"));
}

TEST_F(HloVerifierTest, VerifyDynamicSliceOnBufferValid) {
  // Tests that HloVerifier allows a read only dynamic-slice on a buffer
  // operand inside a cross buffer slice custom fusion when the start index is a
  // regular scalar and the result is a regular array.
  const char* const hlo = R"(
  HloModule module

  inner_dus_comp {
    dst_p = s32[2] parameter(0)
    src_p = b(s32[4]) parameter(1)
    idx_p = s32[] parameter(2)
    zero = s32[] constant(0)
    slice = s32[2] dynamic-slice(src_p, idx_p), dynamic_slice_sizes={2}
    ROOT dus = s32[2] dynamic-update-slice(dst_p, slice, zero)
  }

  outer_gather_comp {
    outer_src = b(s32[4]) parameter(0)
    outer_idx = s32[] parameter(1)
    alloc = s32[2] custom-call(), custom_call_target="AllocateBuffer"
    inner_fusion = s32[2] fusion(alloc, outer_src, outer_idx), kind=kCustom,
      calls=inner_dus_comp
    ROOT out_tuple = (b(s32[4]), s32[2]) tuple(outer_src, inner_fusion)
  }

  ENTRY computation {
    p0 = s32[4] parameter(0)
    idx = s32[] constant(1)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    gather_fusion = (b(s32[4]), s32[2]) fusion(b0, idx), kind=kCustom,
      calls=outer_gather_comp, output_to_operand_aliasing={{0}: (0, {})}
    b0_after = b(s32[4]) get-tuple-element(gather_fusion), index=0
    slice = s32[2] get-tuple-element(gather_fusion), index=1
    unpin = s32[4] custom-call(b0_after), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT t = (s32[4], s32[2]) tuple(unpin, slice)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), StatusIs(absl::StatusCode::kOk));
}

TEST_F(HloVerifierTest, VerifyTopLevelDynamicSliceOnBufferRejected) {
  // Tests that HloVerifier rejects a top level dynamic-slice reading from a
  // buffer operand outside a cross buffer slice custom fusion, since generic
  // HLO passes do not support buffer operands on dynamic-slice.
  const char* const hlo = R"(
  HloModule module

  ENTRY computation {
    p0 = s32[4] parameter(0)
    idx = s32[] constant(1)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    slice = s32[2] dynamic-slice(b0, idx), dynamic_slice_sizes={2}
    unpin = s32[4] custom-call(b0), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT t = (s32[4], s32[2]) tuple(unpin, slice)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Seen buffers while buffers aren't allowed in this context"));
}

TEST_F(HloVerifierTest, VerifyDynamicSliceOnBufferIndexIsBufferRejected) {
  // Tests that HloVerifier rejects a dynamic-slice on a buffer operand inside a
  // cross buffer slice custom fusion when any start index operand is itself a
  // buffer.
  const char* const hlo = R"(
  HloModule module

  inner_dus_comp {
    dst_p = s32[2] parameter(0)
    src_p = b(s32[4]) parameter(1)
    idx_p = b(s32[]) parameter(2)
    zero = s32[] constant(0)
    slice = s32[2] dynamic-slice(src_p, idx_p), dynamic_slice_sizes={2}
    ROOT dus = s32[2] dynamic-update-slice(dst_p, slice, zero)
  }

  outer_gather_comp {
    outer_src = b(s32[4]) parameter(0)
    outer_idx = b(s32[]) parameter(1)
    alloc = s32[2] custom-call(), custom_call_target="AllocateBuffer"
    inner_fusion = s32[2] fusion(alloc, outer_src, outer_idx), kind=kCustom,
      calls=inner_dus_comp
    ROOT out_tuple = (b(s32[4]), s32[2]) tuple(outer_src, inner_fusion)
  }

  ENTRY computation {
    p0 = s32[4] parameter(0)
    idx = s32[] constant(1)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    b_idx = b(s32[]) custom-call(idx), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    gather_fusion = (b(s32[4]), s32[2]) fusion(b0, b_idx), kind=kCustom,
      calls=outer_gather_comp, output_to_operand_aliasing={{0}: (0, {})}
    b0_after = b(s32[4]) get-tuple-element(gather_fusion), index=0
    slice = s32[2] get-tuple-element(gather_fusion), index=1
    unpin0 = s32[4] custom-call(b0_after), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    unpin_idx = s32[] custom-call(b_idx), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT t = (s32[4], s32[], s32[2]) tuple(unpin0, unpin_idx, slice)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Seen buffers while buffers aren't allowed in this context"));
}

TEST_F(HloVerifierTest, VerifyDynamicSliceOnBufferResultIsBufferRejected) {
  // Tests that HloVerifier rejects a dynamic-slice on a buffer operand inside a
  // cross buffer slice custom fusion when the result shape is itself a buffer.
  // Parses a valid gather fusion module, mutates the inner dynamic-slice result
  // shape to b(s32[2]), and verifies the expected error message.
  const char* const hlo = R"(
  HloModule module

  inner_dus_comp {
    dst_p = s32[2] parameter(0)
    src_p = b(s32[4]) parameter(1)
    idx_p = s32[] parameter(2)
    zero = s32[] constant(0)
    slice = s32[2] dynamic-slice(src_p, idx_p), dynamic_slice_sizes={2}
    ROOT dus = s32[2] dynamic-update-slice(dst_p, slice, zero)
  }

  outer_gather_comp {
    outer_src = b(s32[4]) parameter(0)
    outer_idx = s32[] parameter(1)
    alloc = s32[2] custom-call(), custom_call_target="AllocateBuffer"
    inner_fusion = s32[2] fusion(alloc, outer_src, outer_idx), kind=kCustom,
      calls=inner_dus_comp
    ROOT out_tuple = (b(s32[4]), s32[2]) tuple(outer_src, inner_fusion)
  }

  ENTRY computation {
    p0 = s32[4] parameter(0)
    idx = s32[] constant(1)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    gather_fusion = (b(s32[4]), s32[2]) fusion(b0, idx), kind=kCustom,
      calls=outer_gather_comp, output_to_operand_aliasing={{0}: (0, {})}
    b0_after = b(s32[4]) get-tuple-element(gather_fusion), index=0
    slice = s32[2] get-tuple-element(gather_fusion), index=1
    unpin = s32[4] custom-call(b0_after), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT t = (s32[4], s32[2]) tuple(unpin, slice)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ASSERT_OK_AND_ASSIGN(Shape buffer_slice_shape, ParseShape("b(s32[2])"));
  HloInstruction* inner_slice = module->GetComputationWithName("inner_dus_comp")
                                    ->GetInstructionWithName("slice");
  *inner_slice->mutable_shape() = buffer_slice_shape;
  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("actual shape is b(s32[2])")));
  EXPECT_THAT(verifier().Run(module.get(), {"parallel_thread"}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("DynamicSlice result cannot be a buffer")));
}

TEST_F(HloVerifierTest, VerifyAsyncGatherCustomFusionOnStreamsValid) {
  // Tests that HloVerifier accepts a two element tuple async gather custom
  // fusion operating on a FanOut stream buffer. Constructs the nested gather
  // fusion structure (outer tuple of aliased stream parameter and inner DUS
  // fusion reading from the stream buffer via dynamic-slice) between FanOut and
  // FanIn, and verifies that HloVerifier succeeds without overcounting read
  // only slice accesses as buffer writers.
  const char* const hlo = R"(
  HloModule module

  inner_dus_comp {
    dst_p = s32[2] parameter(0)
    src_p = b(s32[4]) parameter(1)
    idx_p = s32[] parameter(2)
    zero = s32[] constant(0)
    slice = s32[2] dynamic-slice(src_p, idx_p), dynamic_slice_sizes={2}
    ROOT dus = s32[2] dynamic-update-slice(dst_p, slice, zero)
  }

  outer_gather_comp {
    outer_src = b(s32[4]) parameter(0)
    outer_idx = s32[] parameter(1)
    alloc = s32[2] custom-call(), custom_call_target="AllocateBuffer"
    inner_fusion = s32[2] fusion(alloc, outer_src, outer_idx), kind=kCustom,
      calls=inner_dus_comp
    ROOT out_tuple = (b(s32[4]), s32[2]) tuple(outer_src, inner_fusion)
  }

  ENTRY computation {
    p0 = s32[4] parameter(0)
    idx = s32[] constant(1)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    fan_out = (b(s32[4]), b(s32[4])) custom-call(b0),
      custom_call_target="FanOut", output_to_operand_aliasing={{0}: (0, {})}
    anchor = b(s32[4]) get-tuple-element(fan_out), index=0
    stream1 = b(s32[4]) get-tuple-element(fan_out), index=1
    gather_fusion = (b(s32[4]), s32[2]) fusion(stream1, idx), kind=kCustom,
      calls=outer_gather_comp, output_to_operand_aliasing={{0}: (0, {})}
    stream1_after = b(s32[4]) get-tuple-element(gather_fusion), index=0
    gathered = s32[2] get-tuple-element(gather_fusion), index=1
    fan_in = b(s32[4]) custom-call(anchor, stream1_after),
      custom_call_target="FanIn", output_to_operand_aliasing={{}: (0, {})}
    unpin = s32[4] custom-call(fan_in), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT t = (s32[4], s32[2]) tuple(unpin, gathered)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()), StatusIs(absl::StatusCode::kOk));
}

TEST_F(HloVerifierTest, VerifyAsyncGatherCustomFusionDuplicateWritersRejected) {
  // Tests that HloVerifier rejects duplicate buffer writers on tuple output {0}
  // of a synchronous two element tuple cross buffer slice gather fusion.
  const char* const hlo = R"(
  HloModule module

  inner_dus_comp {
    dst_p = s32[2] parameter(0)
    src_p = b(s32[4]) parameter(1)
    idx_p = s32[] parameter(2)
    zero = s32[] constant(0)
    slice = s32[2] dynamic-slice(src_p, idx_p), dynamic_slice_sizes={2}
    ROOT dus = s32[2] dynamic-update-slice(dst_p, slice, zero)
  }

  outer_gather_comp {
    outer_src = b(s32[4]) parameter(0)
    outer_idx = s32[] parameter(1)
    alloc = s32[2] custom-call(), custom_call_target="AllocateBuffer"
    inner_fusion = s32[2] fusion(alloc, outer_src, outer_idx), kind=kCustom,
      calls=inner_dus_comp
    ROOT out_tuple = (b(s32[4]), s32[2]) tuple(outer_src, inner_fusion)
  }

  ENTRY computation {
    p0 = s32[4] parameter(0)
    idx = s32[] constant(1)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    gather_fusion = (b(s32[4]), s32[2]) fusion(b0, idx), kind=kCustom,
      calls=outer_gather_comp, output_to_operand_aliasing={{0}: (0, {})}
    b0_after = b(s32[4]) get-tuple-element(gather_fusion), index=0
    gathered = s32[2] get-tuple-element(gather_fusion), index=1
    unpin1 = s32[4] custom-call(b0_after), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    unpin2 = s32[4] custom-call(b0_after), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    sum = s32[4] add(unpin1, unpin2)
    ROOT t = (s32[4], s32[2]) tuple(sum, gathered)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("an HLO buffer value has more than one "
                                 "writers")));
}

TEST_F(HloVerifierTest, VerifyAsyncDoneDuplicateBufferWritersRejected) {
  // Tests that HloVerifier enforces the unique buffer writer invariant on
  // buffer outputs of async-done instructions, including two element tuple
  // cross buffer slice gather fusions wrapped in async-start and async-done.
  const char* const hlo = R"(
  HloModule module

  inner_dus_comp {
    dst_p = s32[2] parameter(0)
    src_p = b(s32[4]) parameter(1)
    idx_p = s32[] parameter(2)
    zero = s32[] constant(0)
    slice = s32[2] dynamic-slice(src_p, idx_p), dynamic_slice_sizes={2}
    ROOT dus = s32[2] dynamic-update-slice(dst_p, slice, zero)
  }

  outer_gather_comp {
    outer_src = b(s32[4]) parameter(0)
    outer_idx = s32[] parameter(1)
    alloc = s32[2] custom-call(), custom_call_target="AllocateBuffer"
    inner_fusion = s32[2] fusion(alloc, outer_src, outer_idx), kind=kCustom,
      calls=inner_dus_comp
    ROOT out_tuple = (b(s32[4]), s32[2]) tuple(outer_src, inner_fusion)
  }

  async_gather_comp {
    async_src = b(s32[4]) parameter(0)
    async_idx = s32[] parameter(1)
    ROOT gather_fusion = (b(s32[4]), s32[2]) fusion(async_src, async_idx),
      kind=kCustom, calls=outer_gather_comp,
      output_to_operand_aliasing={{0}: (0, {})}
  }

  ENTRY computation {
    p0 = s32[4] parameter(0)
    idx = s32[] constant(1)
    b0 = b(s32[4]) custom-call(p0), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    start = ((b(s32[4]), s32[]), (b(s32[4]), s32[2]), s32[])
      async-start(b0, idx), calls=async_gather_comp,
      output_to_operand_aliasing={{1, 0}: (0, {})}
    done = (b(s32[4]), s32[2]) async-done(start)
    b0_after = b(s32[4]) get-tuple-element(done), index=0
    gathered = s32[2] get-tuple-element(done), index=1
    v1 = s32[4] custom-call(b0_after), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    v2 = s32[4] custom-call(b0_after), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
    sum = s32[4] add(v1, v2)
    ROOT out = (s32[4], s32[2]) tuple(sum, gathered)
  })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("an HLO buffer value has more than one "
                                 "writers")));
}

TEST_F(HloVerifierTest, Scan) {
  const char* const hlo_string = R"(
  HloModule scan_module

  add {
    lhs = f32[2] parameter(0)
    rhs = f32[2] parameter(1)
    add = f32[2] add(lhs, rhs)
    ROOT t = (f32[2], f32[2]) tuple(add, add)
  }

  ENTRY entry {
    init = f32[2] constant({0, 0})
    input = f32[4,2] parameter(0)
    ROOT scan = (f32[4,2], f32[2]) scan(input, init), dimensions={0}, num_carries=1, is_associative=true, to_apply=add
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, AsyncUpdate_BindOutputBuffer_ShapeMismatch) {
  const char* const hlo_string = R"(
HloModule Module

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

async_computation {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  ROOT tuple = (f32[3], f32[3]) tuple(p0, p1)
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  async-start = ((f32[3], f32[3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update.1 = ((f32[3], f32[3]), (f32[100]), s32[]) async-update(async-start)
  async-update.2 = ((f32[3], f32[3]), (f32[100], f32[3]), s32[]) async-update(async-update.1)
  ROOT tuple = (f32[100], f32[3]) async-done(async-update.2)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the async shape at index {1} to be a tuple "
                        "with shapes that match the prefix"));
}

TEST_F(HloVerifierTest, AsyncDone_NotAllOutputsBound) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  ROOT tuple = (f32[3], f32[3]) tuple(p0, p1)
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[3] parameter(0)
  p1 = f32[3] parameter(1)
  async-start = ((f32[3], f32[3]), (), s32[]) async-start(p0, p1), calls=async_computation
  async-update.1 = ((f32[3], f32[3]), (f32[3]), s32[]) async-update(async-start)
  ROOT async-done = (f32[3]) async-done(async-update.1)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects its shape to match the async computation "
                        "result shape"));
}

TEST_F(HloVerifierTestLayoutSensitive, ScanWithoutComputationLayout) {
  const char* const hlo_string = R"(
  HloModule scan_module

  add {
    lhs = f32[2] parameter(0)
    rhs = f32[2] parameter(1)
    add = f32[2] add(lhs, rhs)
    ROOT t = (f32[2], f32[2]) tuple(add, add)
  }

  ENTRY entry {
    init = f32[2]{0} constant({0, 0})
    input = f32[4,2]{1,0} parameter(0)
    ROOT scan = (f32[4,2]{1,0}, f32[2]{0}) scan(input, init), dimensions={0}, num_carries=1, is_associative=true, to_apply=add
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTestLayoutSensitive,
       NonAssociativeScanRejectedInLayoutSensitiveMode) {
  // Non-associative scans must be expanded into while loops by ScanExpander
  // before the layout-sensitive verifier runs. If one survives that far, the
  // verifier should reject it with a clear error rather than silently
  // ignoring layouts on its to_apply parameters.
  const char* const hlo_string = R"(
  HloModule scan_module

  add {
    lhs = f32[2] parameter(0)
    rhs = f32[2] parameter(1)
    add = f32[2] add(lhs, rhs)
    ROOT t = (f32[2], f32[2]) tuple(add, add)
  }

  ENTRY entry {
    init = f32[2]{0} constant({0, 0})
    input = f32[4,2]{1,0} parameter(0)
    ROOT scan = (f32[4,2]{1,0}, f32[2]{0}) scan(input, init), dimensions={0}, num_carries=1, is_associative=false, to_apply=add
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Non-associative scan reached layout-sensitive "
                        "HloVerifier"));
  EXPECT_THAT(status.message(), HasSubstr("ScanExpander"));
}

TEST_F(HloVerifierTest, NonAssociativeScanAllowedInLayoutInsensitiveMode) {
  // The default (layout-insensitive) verifier still accepts non-associative
  // scans -- ScanExpander only needs to have run by the time we are
  // layout-sensitive, not before every verifier invocation.
  const char* const hlo_string = R"(
  HloModule scan_module

  add {
    lhs = f32[2] parameter(0)
    rhs = f32[2] parameter(1)
    add = f32[2] add(lhs, rhs)
    ROOT t = (f32[2], f32[2]) tuple(add, add)
  }

  ENTRY entry {
    init = f32[2] constant({0, 0})
    input = f32[4,2] parameter(0)
    ROOT scan = (f32[4,2], f32[2]) scan(input, init), dimensions={0}, num_carries=1, is_associative=false, to_apply=add
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

// A BF16 init feeding an F32 carry, as BF16 conversion folding leaves it.
constexpr absl::string_view kMixedPrecisionScanHlo = R"(
  HloModule scan_module

  add {
    lhs = f32[2] parameter(0)
    rhs = f32[2] parameter(1)
    add = f32[2] add(lhs, rhs)
    ROOT t = (f32[2], f32[2]) tuple(add, add)
  }

  ENTRY entry {
    input = f32[4,2] parameter(0)
    init = bf16[2] parameter(1)
    ROOT scan = (f32[4,2], f32[2]) scan(input, init), dimensions={0}, num_carries=1, is_associative=true, to_apply=add
  }
  )";

TEST_F(HloVerifierTestAllowMixedPrecision, ScanMixedPrecisionAllowed) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kMixedPrecisionScanHlo));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, ScanMixedPrecisionRejected) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kMixedPrecisionScanHlo));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Shapes of operand 1 and to_apply computation "
                        "parameter are inconsistent"));
}

TEST_F(HloVerifierTest, VerifyAsyncStartOutputToOperandAliasing) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32] parameter(0)
    ROOT custom-call = (f32[32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32] parameter(0)
    async-start = ((f32[32]), (f32[32]), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{0, 0}: (0, {})}
    async-update = ((f32[32]), (f32[32]), s32[]) async-update(async-start)
    ROOT async-done = (f32[32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, VerifyAsyncStartAliasConfigOutofBoundsOperandNumber) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32] parameter(0)
    ROOT custom-call = (f32[32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32] parameter(0)
    async-start = ((f32[32]), (f32[32]), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{0, 0}: (5, {})}
    async-update = ((f32[32]), (f32[32]), s32[]) async-update(async-start)
    ROOT async-done = (f32[32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Operand number 5 in aliasing config is out of bounds."));
}

TEST_F(HloVerifierTest, VerifyAsyncStartAliasConfigNegativeOperandNumber) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32] parameter(0)
    ROOT custom-call = (f32[32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32] parameter(0)
    async-start = ((f32[32]), (f32[32]), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{0, 0}: (-1, {})}
    async-update = ((f32[32]), (f32[32]), s32[]) async-update(async-start)
    ROOT async-done = (f32[32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Negative operand number in aliasing config."));
}

TEST_F(HloVerifierTest, VerifyAsyncStartAliasConfigOutputIndexEmpty) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32] parameter(0)
    ROOT custom-call = (f32[32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32] parameter(0)
    async-start = ((f32[32]), (f32[32]), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{}: (0, {})}
    async-update = ((f32[32]), (f32[32]), s32[]) async-update(async-start)
    ROOT async-done = (f32[32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Output index should not be empty."));
}

TEST_F(HloVerifierTest, VerifyAsyncStartAliasConfigInvalidShapeIndex) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32] parameter(0)
    ROOT custom-call = (f32[32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32] parameter(0)
    async-start = ((f32[32]), (f32[32]), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{5}: (0, {})}
    async-update = ((f32[32]), (f32[32]), s32[]) async-update(async-start)
    ROOT async-done = (f32[32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Invalid aliasing output shape index."));
}

TEST_F(HloVerifierTest, VerifyAsyncStartAliasConfigInvalidOperandShapeIndex) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32] parameter(0)
    ROOT custom-call = (f32[32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32] parameter(0)
    async-start = ((f32[32]), (f32[32]), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{0, 0}: (0, {0})}
    async-update = ((f32[32]), (f32[32]), s32[]) async-update(async-start)
    ROOT async-done = (f32[32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Invalid aliasing operand shape index."));
}

TEST_F(HloVerifierTest,
       VerifyAsyncStartAliasConfigDifferentOperandOutputShapes) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[64] parameter(0)
    ROOT custom-call = (f32[32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[64] parameter(0)
    async-start = ((f32[64]), (f32[32]), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{1, 0}: (0, {})}
    async-update = ((f32[64]), (f32[32]), s32[]) async-update(async-start)
    ROOT async-done = (f32[32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Different aliasing shapes: f32[64]{0} vs f32[32]{0}"));
}

TEST_F(HloVerifierTest,
       VerifyAsyncStartAliasConfigLayoutMismatchAllowedWhenInsensitive) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32,32]{0,1} parameter(0)
    ROOT custom-call = (f32[32,32]{1,0}) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32,32]{0,1} parameter(0)
    async-start = ((f32[32,32]{0,1}), (f32[32,32]{1,0}), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{1, 0}: (0, {})}
    async-update = ((f32[32,32]{0,1}), (f32[32,32]{1,0}), s32[]) async-update(async-start)
    ROOT async-done = (f32[32,32]{1,0}) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, RejectsGetRngSeedWithOperand) {
  const char* const hlo_string = R"(
    HloModule test
    ENTRY entry {
      constant = u32[] constant(1)
      ROOT call = u32[] custom-call(constant), custom_call_target="GetRngSeed"
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_THAT(
      verifier().Run(module.get()),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("must have 0 operands")));
}

TEST_F(HloVerifierTest, RejectsGetRngSeedWithNonU64Shape) {
  const char* const hlo_string = R"(
    HloModule test
    ENTRY entry {
      ROOT call = f32[] custom-call(), custom_call_target="GetRngSeed"
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_THAT(
      verifier().Run(module.get()),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("must return U64 type")));
}

TEST_F(HloVerifierTest, RejectsGetRngSeedWithU32Shape) {
  const char* const hlo_string = R"(
    HloModule test
    ENTRY entry {
      ROOT call = u32[] custom-call(), custom_call_target="GetRngSeed"
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_THAT(
      verifier().Run(module.get()),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("must return U64 type")));
}

TEST_F(HloVerifierTest, RejectsMismatchedOriginalValueTupleStructure) {
  HloComputation::Builder builder(TestName());
  const Shape shape = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {}), ShapeUtil::MakeShape(F32, {})});
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape, "param"));
  auto module = CreateUnverifiedModule();
  module->AddEntryComputation(builder.Build());

  // Set original_value with a different shape structure.
  const Shape different_shape = ShapeUtil::MakeShape(F32, {});
  auto original_value = std::make_shared<OriginalValue>(different_shape);
  param->set_original_value(original_value);
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("Mismatched tuple structure in shape and original value"));
  EXPECT_THAT(status.message(), HasSubstr("Module: module"));
  EXPECT_THAT(status.message(),
              HasSubstr("Instruction: %param = (f32[], f32[]) parameter(0), "
                        "origin={{}}"));
}

TEST_F(HloVerifierTest, VerifyAsyncStartAliasConfigIncompatibleShapes) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[32] parameter(0)
    ROOT custom-call = (s32[32]) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[32] parameter(0)
    async-start = ((f32[32]), (s32[32]), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{1, 0}: (0, {})}
    async-update = ((f32[32]), (s32[32]), s32[]) async-update(async-start)
    ROOT async-done = (s32[32]) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Different aliasing shapes"));
}

TEST_F(HloVerifierTestLayoutSensitive,
       VerifyAsyncStartAliasConfigInvalidLayout) {
  const char* const hlo_string = R"(
  HloModule module

  async_computation {
    p0 = f32[4,4]{1,0} parameter(0)
    ROOT custom-call = (f32[4,4]{0,1}) custom-call(p0), custom_call_target="foo"
  }

  ENTRY main {
    p = f32[4,4]{1,0} parameter(0)
    async-start = ((f32[4,4]{1,0}), (f32[4,4]{0,1}), s32[]) async-start(p),
        calls=async_computation,
        output_to_operand_aliasing={{1, 0}: (0, {})}
    async-update = ((f32[4,4]{1,0}), (f32[4,4]{0,1}), s32[]) async-update(async-start)
    ROOT async-done = (f32[4,4]{0,1}) async-done(async-update)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Different aliasing shapes"));
}

TEST_F(HloVerifierTest, VerifyAsyncStartAliasConfig_ZeroOperandStart_Ok) {
  const char* const hlo_string = R"(
    HloModule module

    async_computation {
      p0 = f32[32] parameter(0)
      ROOT custom-call = (f32[32]) custom-call(p0), custom_call_target="foo"
    }

    ENTRY main {
      p = f32[32] parameter(0)
      // async-start binds 0 arguments, but declares an alias mapped to the
      // upcoming late operand 0 bound at async-update.
      async-start = ((), (f32[32]), s32[]) async-start(),
          calls=async_computation,
          output_to_operand_aliasing={{1, 0}: (0, {})}
      async-update = ((f32[32]), (f32[32]), s32[]) async-update(async-start, p)
      ROOT async-done = (f32[32]) async-done(async-update)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest,
       VerifyAsyncStartAliasConfig_ZeroOperandStart_ShapeMismatch) {
  const char* const hlo_string = R"(
    HloModule module

    async_computation {
      p0 = f32[32] parameter(0)
      ROOT custom-call = (s32[32]) custom-call(p0), custom_call_target="foo"
    }

    ENTRY main {
      p = f32[32] parameter(0)
      async-start = ((), (s32[32]), s32[]) async-start(),
          calls=async_computation,
          output_to_operand_aliasing={{1, 0}: (0, {})}
      async-update = ((f32[32]), (s32[32]), s32[]) async-update(async-start, p)
      ROOT async-done = (s32[32]) async-done(async-update)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Different aliasing shapes"));
}

TEST_F(HloVerifierTest, LoopCrossingAsync) {
  const char* const hlo_string = R"(
HloModule LoopCrossing

async_wrapped (p: f32[10]) -> f32[10] {
  ROOT p = f32[10]{0} parameter(0)
}

while_cond (state: (f32[10], ((f32[10]), f32[10], s32[]))) -> pred[] {
  state = (f32[10], ((f32[10]), f32[10], s32[])) parameter(0)
  ROOT cond = pred[] constant(true)
}

while_body (state: (f32[10], ((f32[10]), f32[10], s32[]))) -> (f32[10], ((f32[10]), f32[10], s32[])) {
  state = (f32[10], ((f32[10]), f32[10], s32[])) parameter(0)
  val = f32[10]{0} get-tuple-element(state), index=0
  async_state = ((f32[10]), f32[10], s32[]) get-tuple-element(state), index=1

  async-update = ((f32[10]), f32[10], s32[]) async-update(async_state), calls=async_wrapped
  done = f32[10]{0} async-done(async-update), calls=async_wrapped
  
  next-start = ((f32[10]), f32[10], s32[]) async-start(done), calls=async_wrapped
  ROOT next_state = (f32[10], ((f32[10]), f32[10], s32[])) tuple(done, next-start)
}

ENTRY Entry (p0: f32[10]) -> f32[10] {
  p0 = f32[10]{0} parameter(0)
  async-start = ((f32[10]), f32[10], s32[]) async-start(p0), calls=async_wrapped
  init = (f32[10], ((f32[10]), f32[10], s32[])) tuple(p0, async-start)
  loop = (f32[10], ((f32[10]), f32[10], s32[])) while(init), condition=while_cond, body=while_body
  post_loop_async = ((f32[10]), f32[10], s32[]) get-tuple-element(loop), index=1
  ROOT post_loop_done = f32[10]{0} async-done(post_loop_async), calls=async_wrapped
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, LoopCrossingAsync2) {
  const char* const hlo_string = R"(
HloModule LoopCrossingAsync2

async_computation {
  p = f32[1024] parameter(0)
  ROOT custom-call = f32[1024] custom-call(p), custom_call_target="foo"
}

while_cond {
  param = (s32[], ((f32[1024]), f32[1024], s32[])) parameter(0)
  count = s32[] get-tuple-element(param), index=0
  limit = s32[] constant(10)
  ROOT cmp = pred[] compare(count, limit), direction=LT
}

while_body {
  param = (s32[], ((f32[1024]), f32[1024], s32[])) parameter(0)
  count = s32[] get-tuple-element(param), index=0
  one = s32[] constant(1)
  new_count = s32[] add(count, one)
  
  async_state = ((f32[1024]), f32[1024], s32[]) get-tuple-element(param), index=1
  
  async_update = ((f32[1024]), f32[1024], s32[]) async-update(async_state), calls=async_computation
  
  ROOT body_root = (s32[], ((f32[1024]), f32[1024], s32[])) tuple(new_count, async_update)
}

ENTRY main {
  p0 = f32[1024] parameter(0)
  async-start = ((f32[1024]), f32[1024], s32[]) async-start(p0), calls=async_computation
  
  start_count = s32[] constant(0)
  iter_init = (s32[], ((f32[1024]), f32[1024], s32[])) tuple(start_count, async-start)
  
  while_loop = (s32[], ((f32[1024]), f32[1024], s32[])) while(iter_init), condition=while_cond, body=while_body
  
  final_async_state = ((f32[1024]), f32[1024], s32[]) get-tuple-element(while_loop), index=1
  
  ROOT async-done = f32[1024] async-done(final_async_state), calls=async_computation
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, LoopCrossingAsyncOrphanUpdate) {
  const char* const hlo_string = R"(
HloModule LoopCrossingAsyncOrphanUpdate

async_computation {
  p = f32[1024] parameter(0)
  ROOT custom-call = f32[1024] custom-call(p), custom_call_target="foo"
}

while_cond {
  param = (s32[], ((f32[1024]), f32[1024], s32[])) parameter(0)
  count = s32[] get-tuple-element(param), index=0
  limit = s32[] constant(10)
  ROOT cmp = pred[] compare(count, limit), direction=LT
}

while_body {
  param = (s32[], ((f32[1024]), f32[1024], s32[])) parameter(0)
  count = s32[] get-tuple-element(param), index=0
  one = s32[] constant(1)
  new_count = s32[] add(count, one)
  
  async_state = ((f32[1024]), f32[1024], s32[]) get-tuple-element(param), index=1
  
  async_update = ((f32[1024]), f32[1024], s32[]) async-update(async_state), calls=async_computation
  
  ROOT body_root = (s32[], ((f32[1024]), f32[1024], s32[])) tuple(new_count, async_state)
}

ENTRY main {
  p0 = f32[1024] parameter(0)
  async-start = ((f32[1024]), f32[1024], s32[]) async-start(p0), calls=async_computation
  
  start_count = s32[] constant(0)
  iter_init = (s32[], ((f32[1024]), f32[1024], s32[])) tuple(start_count, async-start)
  
  while_loop = (s32[], ((f32[1024]), f32[1024], s32[])) while(iter_init), condition=while_cond, body=while_body
  
  final_async_state = ((f32[1024]), f32[1024], s32[]) get-tuple-element(while_loop), index=1
  
  ROOT async-done = f32[1024] async-done(final_async_state), calls=async_computation
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Orphan async update"));
}

TEST_F(HloVerifierTest, LoopCrossingAsyncEquivalentComputations) {
  const char* const hlo_string = R"(
HloModule LoopCrossingEquivalent

async_wrapped_1 (p: f32[10]) -> f32[10] {
  ROOT p = f32[10]{0} parameter(0)
}

async_wrapped_2 (p: f32[10]) -> f32[10] {
  ROOT p = f32[10]{0} parameter(0)
}

while_cond (state: (f32[10], ((f32[10]), f32[10], s32[]))) -> pred[] {
  state = (f32[10], ((f32[10]), f32[10], s32[])) parameter(0)
  ROOT cond = pred[] constant(true)
}

while_body (state: (f32[10], ((f32[10]), f32[10], s32[]))) -> (f32[10], ((f32[10]), f32[10], s32[])) {
  state = (f32[10], ((f32[10]), f32[10], s32[])) parameter(0)
  val = f32[10]{0} get-tuple-element(state), index=0
  async_state = ((f32[10]), f32[10], s32[]) get-tuple-element(state), index=1

  async-update = ((f32[10]), f32[10], s32[]) async-update(async_state), calls=async_wrapped_2
  done = f32[10]{0} async-done(async-update), calls=async_wrapped_2
  
  next-start = ((f32[10]), f32[10], s32[]) async-start(done), calls=async_wrapped_2
  ROOT next_state = (f32[10], ((f32[10]), f32[10], s32[])) tuple(done, next-start)
}

ENTRY Entry (p0: f32[10]) -> f32[10] {
  p0 = f32[10]{0} parameter(0)
  async-start = ((f32[10]), f32[10], s32[]) async-start(p0), calls=async_wrapped_1
  init = (f32[10], ((f32[10]), f32[10], s32[])) tuple(p0, async-start)
  loop = (f32[10], ((f32[10]), f32[10], s32[])) while(init), condition=while_cond, body=while_body
  post_loop_async = ((f32[10]), f32[10], s32[]) get-tuple-element(loop), index=1
  ROOT post_loop_done = f32[10]{0} async-done(post_loop_async), calls=async_wrapped_2
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, LoopCrossingAsyncDifferentComputations) {
  const char* const hlo_string = R"(
HloModule LoopCrossingDifferent

async_wrapped_1 (p: f32[10]) -> f32[10] {
  ROOT p = f32[10]{0} parameter(0)
}

async_wrapped_2 (p: f32[10]) -> f32[10] {
  p = f32[10]{0} parameter(0)
  ROOT neg = f32[10]{0} negate(p)
}

while_cond (state: (f32[10], ((f32[10]), f32[10], s32[]))) -> pred[] {
  state = (f32[10], ((f32[10]), f32[10], s32[])) parameter(0)
  ROOT cond = pred[] constant(true)
}

while_body (state: (f32[10], ((f32[10]), f32[10], s32[]))) -> (f32[10], ((f32[10]), f32[10], s32[])) {
  state = (f32[10], ((f32[10]), f32[10], s32[])) parameter(0)
  val = f32[10]{0} get-tuple-element(state), index=0
  async_state = ((f32[10]), f32[10], s32[]) get-tuple-element(state), index=1

  async-update = ((f32[10]), f32[10], s32[]) async-update(async_state), calls=async_wrapped_2
  done = f32[10]{0} async-done(async-update), calls=async_wrapped_2
  
  next-start = ((f32[10]), f32[10], s32[]) async-start(done), calls=async_wrapped_2
  ROOT next_state = (f32[10], ((f32[10]), f32[10], s32[])) tuple(done, next-start)
}

ENTRY Entry (p0: f32[10]) -> f32[10] {
  p0 = f32[10]{0} parameter(0)
  async-start = ((f32[10]), f32[10], s32[]) async-start(p0), calls=async_wrapped_1
  init = (f32[10], ((f32[10]), f32[10], s32[])) tuple(p0, async-start)
  loop = (f32[10], ((f32[10]), f32[10], s32[])) while(init), condition=while_cond, body=while_body
  post_loop_async = ((f32[10]), f32[10], s32[]) get-tuple-element(loop), index=1
  ROOT post_loop_done = f32[10]{0} async-done(post_loop_async), calls=async_wrapped_2
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto status = verifier().Run(module.get()).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(
      status.message(),
      HasSubstr("expects its wrapped async computation to be identical"));
}

TEST_F(HloVerifierTest, LoopCrossingAsyncDynamicUpdateSliceSyntaxSugar) {
  const char* const hlo_string = R"(
HloModule LoopCrossingAsyncDynamicUpdateSliceSyntaxSugar

while_cond (state: (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]))) -> pred[] {
  state = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) parameter(0)
  ROOT cond = pred[] constant(true)
}

while_body (state: (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]))) -> (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) {
  state = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) parameter(0)
  val = f32[10,10]{1,0} get-tuple-element(state), index=0
  async_state = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) get-tuple-element(state), index=1

  async_update = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) dynamic-update-slice-update(async_state)
  done = f32[10,10]{1,0} dynamic-update-slice-done(async_update)
  
  slice = f32[2,2]{1,0} constant({ {1.0, 2.0}, {3.0, 4.0} })
  zero = s32[] constant(0)
  next_start = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) dynamic-update-slice-start(done, slice, zero, zero)
  ROOT next_state = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) tuple(done, next_start)
}

ENTRY Entry (p0: f32[10,10], p1: f32[2,2], idx0: s32[], idx1: s32[]) -> f32[10,10] {
  p0 = f32[10,10]{1,0} parameter(0)
  p1 = f32[2,2]{1,0} parameter(1)
  idx0 = s32[] parameter(2)
  idx1 = s32[] parameter(3)
  async_start = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) dynamic-update-slice-start(p0, p1, idx0, idx1)
  init = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) tuple(p0, async_start)
  loop = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) while(init), condition=while_cond, body=while_body
  post_loop_async = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) get-tuple-element(loop), index=1
  ROOT post_loop_done = f32[10,10]{1,0} dynamic-update-slice-done(post_loop_async)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, LoopCrossingAsyncDynamicUpdateSliceExplicit) {
  const char* const hlo_string = R"(
HloModule LoopCrossingAsyncDynamicUpdateSliceExplicit

async_dus (base: f32[100], update: f32[10], idx: s32[]) -> f32[100] {
  base = f32[100]{0} parameter(0)
  update = f32[10]{0} parameter(1)
  idx = s32[] parameter(2)
  ROOT dynamic-update-slice = f32[100]{0} dynamic-update-slice(base, update, idx)
}

while_cond (state: (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[]))) -> pred[] {
  state = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) parameter(0)
  count = s32[] get-tuple-element(state), index=0
  limit = s32[] constant(5)
  ROOT cond = pred[] compare(count, limit), direction=LT
}

while_body (state: (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[]))) -> (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) {
  state = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) parameter(0)
  count = s32[] get-tuple-element(state), index=0
  one = s32[] constant(1)
  next_count = s32[] add(count, one)

  async_state = ((f32[100], f32[10], s32[]), f32[100], s32[]) get-tuple-element(state), index=1

  async-update = ((f32[100], f32[10], s32[]), f32[100], s32[]) async-update(async_state), calls=async_dus
  done = f32[100]{0} async-done(async-update), calls=async_dus

  update = f32[10]{0} constant({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0})
  next_start = ((f32[100], f32[10], s32[]), f32[100], s32[]) async-start(done, update, next_count), calls=async_dus
  ROOT next_state = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) tuple(next_count, next_start)
}

ENTRY Entry (p0: f32[100], update: f32[10], idx: s32[]) -> f32[100] {
  p0 = f32[100]{0} parameter(0)
  update = f32[10]{0} parameter(1)
  idx = s32[] parameter(2)
  async-start = ((f32[100], f32[10], s32[]), f32[100], s32[]) async-start(p0, update, idx), calls=async_dus
  init_count = s32[] constant(0)
  init = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) tuple(init_count, async-start)
  loop = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) while(init), condition=while_cond, body=while_body
  post_loop_async = ((f32[100], f32[10], s32[]), f32[100], s32[]) get-tuple-element(loop), index=1
  ROOT post_loop_done = f32[100]{0} async-done(post_loop_async), calls=async_dus
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, FmaValidAndInvalid) {
  const char* const kValidHlo = R"(
  HloModule FmaValid
  ENTRY Entry {
    a = f32[4] parameter(0)
    b = f32[4] parameter(1)
    c = f32[4] parameter(2)
    ROOT f = f32[4] fma(a, b, c)
  })";
  ASSERT_OK_AND_ASSIGN(auto valid_module,
                       ParseAndReturnUnverifiedModule(kValidHlo));
  EXPECT_OK(verifier().Run(valid_module.get()).status());

  auto invalid_module = CreateUnverifiedModule();
  HloComputation::Builder builder("FmaInvalidInt");
  Shape s32_shape = ShapeUtil::MakeShape(S32, {4});
  auto p0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, s32_shape, "p0"));
  auto p1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, s32_shape, "p1"));
  auto p2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, s32_shape, "p2"));
  builder.AddInstruction(
      HloInstruction::CreateTernary(s32_shape, HloOpcode::kFma, p0, p1, p2));
  invalid_module->AddEntryComputation(builder.Build());
  EXPECT_THAT(verifier().Run(invalid_module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected element type in shape to be "
                                 "floating for fma operation; got S32.")));
}

TEST_F(HloVerifierTest, VariadicScatterDifferentFloatPrecisionsAllowed) {
  constexpr absl::string_view kHlo = R"(
  HloModule variadic_scatter_mixed_floats

  comb {
    a0 = f32[] parameter(0)
    a1 = bf16[] parameter(1)
    b0 = f32[] parameter(2)
    b1 = bf16[] parameter(3)
    sum0 = f32[] add(a0, b0)
    sum1 = bf16[] add(a1, b1)
    ROOT t = (f32[], bf16[]) tuple(sum0, sum1)
  }

  ENTRY main {
    x0 = f32[8,16] parameter(0)
    x1 = bf16[8,16] parameter(1)
    idx = s32[4,1] parameter(2)
    up0 = f32[4,16] parameter(3)
    up1 = bf16[4,16] parameter(4)
    ROOT s = (f32[8,16], bf16[8,16]) scatter(x0, x1, idx, up0, up1),
        update_window_dims={1},
        inserted_window_dims={0},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        to_apply=comb
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(HloVerifierTest, ScatterSlotPrecisionMismatchRejected) {
  constexpr absl::string_view kHlo = R"(
  HloModule scatter_slot_precision_mismatch

  comb {
    a0 = f32[] parameter(0)
    b0 = f32[] parameter(1)
    ROOT s0 = f32[] add(a0, b0)
  }

  ENTRY main {
    x0 = f32[8,16] parameter(0)
    idx = s32[4,1] parameter(1)
    up0 = bf16[4,16] parameter(2)
    ROOT s = f32[8,16] scatter(x0, idx, up0),
        update_window_dims={1},
        inserted_window_dims={0},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        to_apply=comb
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(verifier().Run(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Shape mismatch between to_apply computation "
                                 "parameter and operand 2")));
}

}  // namespace
}  // namespace xla
