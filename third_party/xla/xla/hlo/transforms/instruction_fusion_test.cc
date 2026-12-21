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

#include "xla/hlo/transforms/instruction_fusion.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/copy_insertion.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/xla_data.pb.h"

namespace xla {

namespace op = xla::testing::opcode_matchers;

class InstructionFusionTest : public HloHardwareIndependentTestBase {
 protected:
  AliasInfo alias_info_;
};

// Subclass of InstructionFusion exposing the protected methods Fuse and
// FuseIntoMultiOutput for testing.
class InstructionFusionForTesting : public InstructionFusion {
 public:
  explicit InstructionFusionForTesting(const AliasInfo* alias_info)
      : InstructionFusion(InstructionFusion::IsExpensive, alias_info) {}

  HloInstruction* Fuse(HloInstruction* producer, HloInstruction* consumer,
                       HloComputation* computation) override {
    return InstructionFusion::Fuse(producer, consumer, computation);
  }

  HloInstruction* FuseIntoMultiOutput(HloInstruction* producer,
                                      HloInstruction* consumer,
                                      HloComputation* computation) override {
    return InstructionFusion::FuseIntoMultiOutput(producer, consumer,
                                                  computation);
  }
};

TEST_F(InstructionFusionTest, FuseInstructions) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY entry_computation {
    p0 = f32[4,3]{1,0} parameter(0)
    add = f32[4,3]{1,0} add(p0, p0)
    ROOT sub = f32[4,3]{1,0} subtract(add, p0)
  })")
                    .value();
  HloInstruction* sub = module->entry_computation()->root_instruction();
  HloInstruction* add = sub->mutable_operand(0);
  HloInstruction* fusion = InstructionFusionForTesting(&alias_info_)
                               .Fuse(add, sub, module->entry_computation());

  ASSERT_THAT(fusion, op::Fusion()) << module->ToString();
  EXPECT_THAT(fusion->fused_expression_root(),
              op::Subtract(op::Add(), op::Parameter()))
      << module->ToString();
}

TEST_F(InstructionFusionTest, FuseIntoFusionInstruction) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  fused_computation {
    p1 = f32[4,3] parameter(0)
    add = f32[4,3] add(p1, p1)
  }
  ENTRY entry_computation {
    p0 = f32[4,3] parameter(0)
    abs = f32[4,3] abs(p0)
    ROOT fusion = f32[4,3] fusion(abs), kind=kLoop, calls=fused_computation
  })")
                    .value();
  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction* abs = root->mutable_operand(0);
  HloInstruction* fusion = InstructionFusionForTesting(&alias_info_)
                               .Fuse(abs, root, module->entry_computation());

  ASSERT_THAT(fusion, op::Fusion()) << module->ToString();
  EXPECT_THAT(fusion->fused_expression_root(), op::Add(op::Abs(), op::Abs()))
      << module->ToString();
}

TEST_F(InstructionFusionTest, FuseInstructionsIntoMultiOutput) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY entry_computation {
    p0 = f32[4,3]{1,0} parameter(0)
    abs = f32[4,3]{1,0} abs(p0)
    tanh = f32[4,3]{1,0} tanh(abs)
    ROOT add = f32[4,3]{1,0} add(abs, tanh)
  })")
                    .value();
  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction* abs = root->mutable_operand(0);
  HloInstruction* tanh = root->mutable_operand(1);
  HloInstruction* fusion =
      InstructionFusionForTesting(&alias_info_)
          .FuseIntoMultiOutput(abs, tanh, module->entry_computation());

  ASSERT_THAT(fusion, op::Fusion()) << module->ToString();
  EXPECT_THAT(fusion->fused_expression_root(), op::Tuple(op::Tanh(), op::Abs()))
      << module->ToString();
}

TEST_F(InstructionFusionTest, FuseInstructionsWithOriginalValue) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY entry_computation {
    p0 = f32[4,3]{1,0} parameter(0), origin={{"p0"}}
    add = f32[4,3]{1,0} add(p0, p0), origin={{"add"}}
    ROOT sub = f32[4,3]{1,0} subtract(add, p0), origin={{"sub"}}
  })")
                    .value();
  HloInstruction* sub = module->entry_computation()->root_instruction();
  HloInstruction* add = sub->mutable_operand(0);
  HloInstruction* fusion = InstructionFusionForTesting(&alias_info_)
                               .Fuse(add, sub, module->entry_computation());

  ASSERT_THAT(fusion, op::Fusion()) << module->ToString();
  EXPECT_THAT(fusion->fused_expression_root(),
              op::Subtract(op::Add(), op::Parameter()))
      << module->ToString();
  absl::string_view expected_origin = "{\"sub\"}";
  ASSERT_NE(fusion->original_value(), nullptr);
  EXPECT_EQ(fusion->original_value()->ToString(), expected_origin);
  ASSERT_NE(fusion->fused_expression_root()->original_value(), nullptr);
  ASSERT_EQ(fusion->fused_expression_root()->original_value()->ToString(),
            expected_origin);
}

TEST_F(InstructionFusionTest,
       FuseInstructionsIntoMultiOutputWithOriginalValue) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY entry_computation {
    p0 = f32[4,3]{1,0} parameter(0), origin={{"p0"}}
    abs = f32[4,3]{1,0} abs(p0), origin={{"abs"}}
    tanh = f32[4,3]{1,0} tanh(abs), origin={{"tanh"}}
    ROOT add = f32[4,3]{1,0} add(abs, tanh), origin={{"add"}}
  })")
                    .value();
  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction* abs = root->mutable_operand(0);
  HloInstruction* tanh = root->mutable_operand(1);
  HloInstruction* fusion =
      InstructionFusionForTesting(&alias_info_)
          .FuseIntoMultiOutput(abs, tanh, module->entry_computation());

  absl::string_view expected_original_value = "({\"tanh\"}, {\"abs\"})";
  ASSERT_THAT(fusion, op::Fusion()) << module->ToString();
  EXPECT_THAT(fusion->fused_expression_root(), op::Tuple(op::Tanh(), op::Abs()))
      << module->ToString();
  ASSERT_NE(fusion->fused_expression_root()->original_value(), nullptr);
  ASSERT_EQ(fusion->fused_expression_root()->original_value()->ToString(),
            expected_original_value);
  ASSERT_NE(fusion->original_value(), nullptr);
  EXPECT_EQ(fusion->original_value()->ToString(), expected_original_value);
}

TEST_F(InstructionFusionTest, AvoidDuplicationIfNotAllFusible) {
  HloComputation::Builder builder(TestName());
  auto shape = ShapeUtil::MakeShape(F32, {16, 16});
  auto param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "0"));
  auto param1 =
      builder.AddInstruction(HloInstruction::CreateParameter(1, shape, "1"));
  HloInstruction* binary1 = builder.AddInstruction(
      HloInstruction::CreateBinary(shape, HloOpcode::kAdd, param0, param1));
  auto token = builder.AddInstruction(HloInstruction::CreateToken());
  auto send = builder.AddInstruction(HloInstruction::CreateSend(
      binary1, token, /*channel_id=*/0, /*is_host_transfer=*/false));
  builder.AddInstruction(HloInstruction::CreateSendDone(
      send, /*channel_id=*/0, /*is_host_transfer=*/false));
  HloInstruction* unary = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kAbs, binary1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  EXPECT_EQ(unary, computation->root_instruction());
  EXPECT_FALSE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                 /*may_duplicate=*/true)
                   .Run(module.get())
                   .value())
      << module->ToString();
}

// Counts the number of HLO ops with a given op code in the specified module.
static int Count(const HloModule& module, HloOpcode op) {
  int count = 0;
  for (const auto* computation : module.computations()) {
    for (const auto* instruction : computation->instructions()) {
      if (instruction->opcode() == op) {
        ++count;
      }
    }
  }
  return count;
}

TEST_F(InstructionFusionTest, FuseCheapNonDuplicatableOps) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY OutputFusion {
    p0 = f32[4,3]{1,0} parameter(0)
    add = f32[4,3]{1,0} add(p0, p0)
    ROOT root = f32[4,3]{1,0} subtract(add, add)
  })")
                    .value();
  // Expect the add and subtraction to be fused.
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/true)
                  .Run(module.get())
                  .value())
      << module->ToString();
  EXPECT_EQ(Count(*module, HloOpcode::kFusion), 1) << module->ToString();

  // Make sure the add hasn't been duplicated.
  EXPECT_EQ(Count(*module, HloOpcode::kAdd), 1) << module->ToString();
}

TEST_F(InstructionFusionTest, AvoidDuplicationIfNotAllFusibleRecursively) {
  // Make sure we do not duplicate the add, as we cannot fuse through the rng.
  //
  // (p0, p1) -> add -------------------------> sub
  //                 \-> abs1 -> rng -> abs2 -/
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY OutputFusion {
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    add = f32[] add(p0, p1)
    abs1 = f32[] abs(add)
    rng = f32[] rng(p1, abs1), distribution=rng_uniform
    abs2 = f32[] abs(rng)
    abs3 = f32[] abs(rng)
    ROOT root = f32[] subtract(abs2, add)
  })")
                    .value();
  // We expect abs2 to be fused into root.
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/true)
                  .Run(module.get())
                  .value())
      << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion());
  EXPECT_THAT(root->fused_expression_root(),
              op::Subtract(op::Abs(op::Parameter()), op::Parameter()))
      << module->ToString();

  // Make sure the add hasn't been duplicated.
  EXPECT_EQ(Count(*module, HloOpcode::kAdd), 1) << module->ToString();

  // Use a log node with a second consumer to break the fusion.
  //
  // (p0, p1) -> add -------------------------> sub
  //                 \-> abs1 -> log -> abs2 -/
  //                                 \-> send -> send-done
  module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY OutputFusion {
    p0 = f32[4,3]{1,0} parameter(0)
    p1 = f32[4,3]{1,0} parameter(1)
    add = f32[4,3]{1,0} add(p0, p1)
    abs1 = f32[4,3]{1,0} abs(add)
    log = f32[4,3]{1,0} log(abs1)
    token0 = token[] after-all()
    send = f32[4,3]{1,0} send(log, token0), channel_id=1
    send-done = token[] send-done(send), channel_id=1
    abs2 = f32[4,3]{1,0} abs(log)
    ROOT root = f32[4,3]{1,0} subtract(abs2, add)
  })")
               .value();

  // We expect abs2 to be fused into root and abs1 to be fused into log.
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/true)
                  .Run(module.get())
                  .value())
      << module->ToString();
  EXPECT_EQ(Count(*module, HloOpcode::kFusion), 2) << module->ToString();

  // Make sure the add hasn't been duplicated.
  EXPECT_EQ(Count(*module, HloOpcode::kAdd), 1) << module->ToString();

  // Make sure we still fuse ops where one operand in the chain to the producer
  // can't be fused.
  //
  // (p0, p1) ---> add1 -----------> sub
  //          \         \-> add2 -/
  //           \-> log -/
  //                   \-> send -> send-done
  module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY OutputFusion {
    p0 = f32[4,3]{1,0} parameter(0)
    p1 = f32[4,3]{1,0} parameter(1)
    add1 = f32[4,3]{1,0} add(p0, p1)
    log = f32[4,3]{1,0} log(p0)
    token0 = token[] after-all()
    send = f32[4,3]{1,0} send(log, token0), channel_id=1
    send-done = token[] send-done(send), channel_id=1
    add2 = f32[4,3]{1,0} add(log, add1)
    ROOT root = f32[4,3]{1,0} subtract(add1, add2)
  })")
               .value();

  // Expect the add1 and add2 to be fused into root.
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/true)
                  .Run(module.get())
                  .value())
      << module->ToString();
  EXPECT_EQ(Count(*module, HloOpcode::kFusion), 1) << module->ToString();

  // Make sure we didn't duplicate any adds.
  EXPECT_EQ(Count(*module, HloOpcode::kAdd), 2) << module->ToString();

  // A variant of the above that allows the algorithm to put add2 into the set
  // of unfusible ops to short-circuit the decision whether add1 should be fused
  // into sub2.
  //
  //             /---------------\
  // (p0, p1) ---> add1 ---> add2 ------> sub2
  //                             \------> sub1
  //                              log -/
  //                                  \-> send
  module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY OutputFusion {
    p0 = f32[4,3]{1,0} parameter(0)
    p1 = f32[4,3]{1,0} parameter(1)
    add1 = f32[4,3]{1,0} add(p0, p1)
    add2 = f32[4,3]{1,0} add(add1, p1)
    log = f32[4,3]{1,0} log(add2)
    token0 = token[] after-all()
    send = f32[4,3]{1,0} send(log, token0), channel_id=1
    send-done = token[] send-done(send), channel_id=1
    sub1 = f32[4,3]{1,0} subtract(log, add2)
    sub2 = f32[4,3]{1,0} subtract(add2, add1)
    ROOT root = (f32[4,3]{1,0}, f32[4,3]{1,0}) tuple(sub1, sub2)
  })")
               .value();

  // Expect sub1 and sub2 to be fused into root.
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/true)
                  .Run(module.get())
                  .value())
      << module->ToString();
  root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion());
  EXPECT_THAT(root->fused_expression_root(),
              op::Tuple(op::Subtract(op::Parameter(), op::Parameter()),
                        op::Subtract(op::Parameter(), op::Parameter())))
      << module->ToString();

  // Make sure we didn't duplicate any adds.
  EXPECT_EQ(Count(*module, HloOpcode::kAdd), 2) << module->ToString();
}

TEST_F(InstructionFusionTest, AllowUnaryDuplication) {
  HloComputation::Builder builder(TestName());
  auto shape = ShapeUtil::MakeShape(F32, {16, 16});
  auto param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "0"));
  HloInstruction* unary1 = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kFloor, param0));
  auto token = builder.AddInstruction(HloInstruction::CreateToken());
  auto send = builder.AddInstruction(HloInstruction::CreateSend(
      unary1, token, /*channel_id=*/0, /*is_host_transfer=*/false));
  builder.AddInstruction(HloInstruction::CreateSendDone(
      send, /*channel_id=*/0, /*is_host_transfer=*/false));
  HloInstruction* unary2 = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kAbs, unary1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  EXPECT_EQ(unary2, computation->root_instruction());
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/true)
                  .Run(module.get())
                  .value());
}

TEST_F(InstructionFusionTest, AllowEffectiveUnaryDuplication) {
  auto shape = ShapeUtil::MakeShape(F32, {16, 16});
  auto small_shape = ShapeUtil::MakeShape(F32, {16});
  HloComputation::Builder builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, small_shape, "0"));
  auto param1 =
      builder.AddInstruction(HloInstruction::CreateParameter(1, shape, "1"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(shape, param0, {0}));
  HloInstruction* binary1 = builder.AddInstruction(
      HloInstruction::CreateBinary(shape, HloOpcode::kAdd, broadcast, param1));
  auto token = builder.AddInstruction(HloInstruction::CreateToken());
  auto send = builder.AddInstruction(HloInstruction::CreateSend(
      binary1, token, /*channel_id=*/0, /*is_host_transfer=*/false));
  builder.AddInstruction(HloInstruction::CreateSendDone(
      send, /*channel_id=*/0, /*is_host_transfer=*/false));
  HloInstruction* unary = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kAbs, binary1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  EXPECT_EQ(unary, computation->root_instruction());
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/true)
                  .Run(module.get())
                  .value());
}

TEST_F(InstructionFusionTest, AllowBinarySameValueOperandsDuplication) {
  // Make sure we do duplicate the add of the same values, even though we cannot
  // fuse through the rng.
  //
  // p0 -> add -------------------------> sub
  //           \-> abs1 -> rng -> abs2 -/
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY OutputFusion {
    p0 = f32[] parameter(0)
    add = f32[] add(p0, p0)
    abs1 = f32[] abs(add)
    rng = f32[] rng(p0, abs1), distribution=rng_uniform
    abs2 = f32[] abs(rng)
    abs3 = f32[] abs(rng)
    ROOT root = f32[] subtract(abs2, add)
  })")
                    .value();
  // We expect abs2 to be fused into root.
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/true)
                  .Run(module.get())
                  .value())
      << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion());
  EXPECT_THAT(root->fused_expression_root(),
              op::Subtract(op::Abs(op::Parameter()),
                           op::Add(op::Parameter(), op::Parameter())))
      << module->ToString();

  // Make sure the add has been duplicated.
  EXPECT_EQ(Count(*module, HloOpcode::kAdd), 2) << module->ToString();
}

TEST_F(InstructionFusionTest, FuseDiamondGraphsNoDuplication) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    p0 = f32[100] parameter(0)
    p1 = f32[100] parameter(1)
    add = f32[100] add(p0, p1)
    slice1 = f32[99] slice(add), slice={[0:99:1]}
    slice2 = f32[99] slice(add), slice={[1:100:1]}
    ROOT add2 = f32[99] add(slice1, slice2)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();

  HloInstruction* root = module->entry_computation()->root_instruction();
  // 'add' would originally need to be duplicated if fused. However after its
  // two users 'slice1' and 'slice2' are fused into 'add2', 'add' has only one
  // user and can now be also fused.
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Parameter()));
}

TEST_F(InstructionFusionTest, FuseDiamondGraphsAllowDuplication) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    p0 = f32[100] parameter(0)
    p1 = f32[100] parameter(1)
    add = f32[100] add(p0, p1)
    slice1 = f32[99] slice(add), slice={[0:99:1]}
    slice2 = f32[99] slice(add), slice={[1:100:1]}
    ROOT add2 = f32[99] add(slice1, slice2)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/true)
                  .Run(module.get())
                  .value())
      << module->ToString();

  HloInstruction* root = module->entry_computation()->root_instruction();
  // 'add' would originally need to be duplicated if fused. However after its
  // two users 'slice1' and 'slice2' are fused into 'add2', 'add' has only one
  // user and can now be also fused.
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Parameter()));
}

TEST_F(InstructionFusionTest,
       WideningConvertsAreAlwaysDuplicableIntoConsumers) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    p0 = f16[100] parameter(0)
    c = f32[100] convert(p0)
    add = f32[100] add(c, c)
    ROOT mul = f32[100] multiply(c, c)
  })")
                    .value();

  // The convert should be fused into the add and mul, even though may_duplicate
  // is false, because it's always beneficial to fuse/duplicate widening
  // converts into consumers.
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter()));
}

TEST_F(InstructionFusionTest, BroadcastsAreAlwaysDuplicableIntoConsumers) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    p0 = f16[100] parameter(0)
    c = f32[100,100] broadcast(p0), dimensions={0}
    add = f32[100,100] add(c, c)
    ROOT mul = f32[100,100] multiply(c, c)
  })")
                    .value();

  // The broadcast should be fused into the add and mul, even though
  // may_duplicate is false, because it's always beneficial to fuse/duplicate
  // broadcasts into consumers.
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter()));
}

TEST_F(InstructionFusionTest,
       InPlaceOpShouldNotFuseWithNonElementwiseSharedOperand) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    parameter.1 = f32[8] parameter(0)
    slice.19 = f32[7] slice(parameter.1), slice={[0:7]}
    constant.7 = f32[] constant(1)
    broadcast.8 = f32[7] broadcast(constant.7), dimensions={}
    add.9 = f32[7] add(slice.19, broadcast.8)
    constant.10 = s32[] constant(1)
    ROOT dynamic-update-slice.1 = f32[8] dynamic-update-slice(parameter.1, add.9, constant.10)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  // Verify that we don't fuse dynamic-update-slice and slice together since
  // dynamic-update-slice modifies the input buffer in-place, which is also used
  // as slice's input.
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Slice()));
}

TEST_F(InstructionFusionTest,
       DynamicUpdateSliceShouldNotFuseWithDynamicUpdateSlice) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module

  ENTRY Test {
    parameter = f32[8] parameter(0)
    slice = f32[5] slice(parameter), slice={[0:5]}
    one = f32[] constant(1)
    broadcast = f32[5] broadcast(one), dimensions={}
    add = f32[5] add(slice, broadcast)
    three = s32[] constant(3)
    update = f32[6] parameter(1)
    two = s32[] constant(2)
    dynamic-update-slice = f32[8] dynamic-update-slice(parameter, update, two)
    ROOT dynamic-update-slice.1 = f32[8] dynamic-update-slice(dynamic-update-slice, add, three)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  // Verify that we don't fuse both dynamic-update-slice ops together, as they
  // have different index values.
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Fusion(), op::Parameter()));
  EXPECT_THAT(root->fused_expression_root(), op::DynamicUpdateSlice());
  EXPECT_THAT(root->operand(0)->fused_expression_root(),
              op::DynamicUpdateSlice());
}

TEST_F(InstructionFusionTest, DynamicUpdateSliceShouldFuseWithElementwise) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module

  ENTRY Test {
    parameter = f32[8] parameter(0)
    slice = f32[5] slice(parameter), slice={[0:5]}
    one = f32[] constant(1)
    broadcast = f32[5] broadcast(one), dimensions={}
    add = f32[5] add(slice, broadcast)
    three = s32[] constant(3)
    parameter.1 = f32[1,8] parameter(1)
    bitcast = f32[8] bitcast(parameter.1)
    neg = f32[8] negate(bitcast)
    ROOT dynamic-update-slice.1 = f32[8] dynamic-update-slice(neg, add, three)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Parameter()));
  EXPECT_THAT(root->fused_expression_root(),
              op::DynamicUpdateSlice(op::Negate(), op::Add(), op::Constant()));
}

TEST_F(InstructionFusionTest, InPlaceOpShouldFuseWithSliceSameIndex) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    parameter.1 = f32[8] parameter(0)
    slice.19 = f32[7] slice(parameter.1), slice={[1:8]}
    constant.7 = f32[] constant(1)
    broadcast.8 = f32[7] broadcast(constant.7), dimensions={}
    add.9 = f32[7] add(slice.19, broadcast.8)
    constant.10 = s32[] constant(1)
    ROOT dynamic-update-slice.1 = f32[8] dynamic-update-slice(parameter.1, add.9, constant.10)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  // Verify that we fuse dynamic-update-slice and slice together because they
  // have the same index.
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter()));
}

TEST_F(InstructionFusionTest, InPlaceOpShouldNotFuseWithUnknownDynamicSlice) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    parameter.0 = f32[8] parameter(0)
    parameter.1 = s32[] parameter(1)
    dynamic-slice = f32[7] dynamic-slice(parameter.0, parameter.1), dynamic_slice_sizes={7}
    constant.7 = f32[] constant(1)
    broadcast.8 = f32[7] broadcast(constant.7), dimensions={}
    add.9 = f32[7] add(dynamic-slice, broadcast.8)
    constant.10 = s32[] constant(1)
    ROOT dynamic-update-slice.1 = f32[8] dynamic-update-slice(parameter.0, add.9, constant.10)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::DynamicSlice()));
}

TEST_F(InstructionFusionTest, InPlaceOpShouldFuseWithSameDynamicSlice) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    parameter.0 = f32[8] parameter(0)
    parameter.1 = s32[] parameter(1)
    dynamic-slice = f32[7] dynamic-slice(parameter.0, parameter.1), dynamic_slice_sizes={7}
    constant.7 = f32[] constant(1)
    broadcast.8 = f32[7] broadcast(constant.7), dimensions={}
    add.9 = f32[7] add(dynamic-slice, broadcast.8)
    ROOT dynamic-update-slice.1 = f32[8] dynamic-update-slice(parameter.0, add.9, parameter.1)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Parameter()));
}

TEST_F(InstructionFusionTest, InPlaceOpShouldNotFuseWithSliceSameIndex) {
  // Test case for b/223895450. Even though the indices for slice and DUS match,
  // fusing the two will cause reverse to share operand with the DUS in-place
  // buffer.
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    parameter.1 = f32[8] parameter(0)
    slice.19 = f32[7] slice(parameter.1), slice={[1:8]}
    constant.7 = f32[] constant(1)
    broadcast.8 = f32[7] broadcast(constant.7), dimensions={}
    add.9 = f32[7] add(slice.19, broadcast.8)
    reverse = f32[7] reverse(add.9), dimensions={0}
    constant.10 = s32[] constant(1)
    ROOT dynamic-update-slice.1 = f32[8] dynamic-update-slice(parameter.1, reverse, constant.10)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  // Verify that the slice is not fused because that would fuse with a
  // non-elementwise op (reverse) in between the slice and DUS.
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Slice()));
}

TEST_F(InstructionFusionTest,
       InPlaceOpShouldFuseWithSliceSameIndexWithoutUnsafeNonelementwise) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY Test {
    parameter.1 = f32[8] parameter(0)
    parameter.2 = f32[7] parameter(1)
    slice.19 = f32[7] slice(parameter.1), slice={[1:8]}
    reverse = f32[7] reverse(parameter.2), dimensions={0}
    add.9 = f32[7] add(slice.19, reverse)
    constant.10 = s32[] constant(1)
    ROOT dynamic-update-slice.1 = f32[8] dynamic-update-slice(parameter.1, add.9, constant.10)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Parameter()));
}

TEST_F(InstructionFusionTest, InPlaceOpShouldNotBeFusedIfItSharesOperand) {
  // Test case for b/223896048. In-place operations that have an additional
  // operand that has the same value as the in-place buffer should not be fused.
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  update_s32 {
    lhs = s32[] parameter(0)
    ROOT rhs = s32[] parameter(1)
  }

  ENTRY main {
    arg0 = s32[9] parameter(0)
    iota = s32[9] iota(), iota_dimension=0
    indices = s32[9] reverse(iota), dimensions={0}
    ROOT scatter = s32[9] scatter(arg0, indices, arg0), update_window_dims={}, inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=update_s32
  }
  )")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Scatter());
}

TEST_F(InstructionFusionTest, DontFuseAcrossRoot) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ENTRY entry_computation {
    p0 = f32[4,3]{1,0} parameter(0)
    mul = f32[4,3]{1,0} multiply(p0, p0)
    ROOT add = f32[4,3]{1,0} add(mul, p0)
    sub = f32[4,3]{1,0} subtract(p0, add)
  })")
                    .value();
  EXPECT_TRUE(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(module.get())
                  .value())
      << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter()));
  EXPECT_THAT(
      root->fused_expression_root(),
      op::Add(op::Multiply(op::Parameter(), op::Parameter()), op::Parameter()));
}

TEST_F(InstructionFusionTest, DoesNotFuseInsideScanBody) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  add_abs {
    carry = f32[] parameter(0)
    input = f32[] parameter(1)
    abs1 = f32[] abs(input)
    next = f32[] add(carry, abs1)
    ROOT t = (f32[], f32[]) tuple(next, next)
  }
  ENTRY main {
    input = f32[128]{0} parameter(0)
    init = f32[] parameter(1)
    ROOT scan = (f32[128]{0}, f32[]) scan(input, init), dimensions={0},
        num_carries=1, is_reverse=false, to_apply=add_abs, is_associative=true
  })"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/true)
          .Run(module.get()));
  EXPECT_FALSE(changed) << module->ToString();

  HloComputation* body = nullptr;
  for (HloComputation* c : module->MakeNonfusionComputations()) {
    if (c->name() == "add_abs") {
      body = c;
      break;
    }
  }
  ASSERT_NE(body, nullptr) << "Scan body computation not found";

  // No instruction inside the scan body should have been wrapped in a
  // kFusion.
  for (const HloInstruction* instr : body->instructions()) {
    EXPECT_NE(instr->opcode(), HloOpcode::kFusion)
        << "Found a kFusion inside a scan body: " << instr->ToString();
  }

  const HloInstruction* root = body->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kTuple);
  ASSERT_EQ(root->operand_count(), 2);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kAdd);
}

TEST_F(InstructionFusionTest, DoesNotFuseInsideNonAssociativeScanBody) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  add_abs {
    carry = f32[] parameter(0)
    input = f32[] parameter(1)
    abs1 = f32[] abs(input)
    next = f32[] add(carry, abs1)
    ROOT t = (f32[], f32[]) tuple(next, next)
  }
  ENTRY main {
    input = f32[128]{0} parameter(0)
    init = f32[] parameter(1)
    ROOT scan = (f32[128]{0}, f32[]) scan(input, init), dimensions={0},
        num_carries=1, is_reverse=false, to_apply=add_abs, is_associative=false
  })"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/true)
          .Run(module.get()));
  EXPECT_FALSE(changed) << module->ToString();

  HloComputation* body = nullptr;
  for (HloComputation* c : module->MakeNonfusionComputations()) {
    if (c->name() == "add_abs") {
      body = c;
      break;
    }
  }
  ASSERT_NE(body, nullptr) << "Scan body computation not found";
  for (const HloInstruction* instr : body->instructions()) {
    EXPECT_NE(instr->opcode(), HloOpcode::kFusion)
        << "Found a kFusion inside a scan body: " << instr->ToString();
  }
}

// Returns the computation in `module` (skipping fusion computations) with the
// given `name`, or nullptr if not found.
static HloComputation* FindEmbeddedBody(HloModule* module,
                                        absl::string_view name) {
  for (HloComputation* c : module->MakeNonfusionComputations()) {
    if (c->name() == name) {
      return c;
    }
  }
  return nullptr;
}

// Asserts that no instruction in `body` has been wrapped in a kFusion.
static void ExpectNoFusionInBody(const HloComputation* body,
                                 absl::string_view caller_kind) {
  ASSERT_NE(body, nullptr) << caller_kind << " body computation not found";
  for (const HloInstruction* instr : body->instructions()) {
    EXPECT_NE(instr->opcode(), HloOpcode::kFusion)
        << "Found a kFusion inside a " << caller_kind
        << " body: " << instr->ToString();
  }
}

TEST_F(InstructionFusionTest, DoesNotFuseInsideSortComparator) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  cmp {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    abs_a = f32[] abs(a)
    abs_b = f32[] abs(b)
    sum_a = f32[] add(abs_a, abs_a)
    sum_b = f32[] add(abs_b, abs_b)
    ROOT lt = pred[] compare(sum_a, sum_b), direction=LT
  }
  ENTRY main {
    input = f32[128]{0} parameter(0)
    ROOT sorted = f32[128]{0} sort(input), dimensions={0}, to_apply=cmp
  })"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/true)
          .Run(module.get()));
  EXPECT_FALSE(changed) << module->ToString();
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "cmp"), "sort");
}

TEST_F(InstructionFusionTest, DoesNotFuseInsideMapBody) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  mapper {
    x = f32[] parameter(0)
    abs_x = f32[] abs(x)
    ROOT add_x = f32[] add(abs_x, abs_x)
  }
  ENTRY main {
    input = f32[128]{0} parameter(0)
    ROOT mapped = f32[128]{0} map(input), dimensions={0}, to_apply=mapper
  })"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/true)
          .Run(module.get()));
  EXPECT_FALSE(changed) << module->ToString();
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "mapper"), "map");
}

TEST_F(InstructionFusionTest, DoesNotFuseInsideControlFlowNestedInMapBody) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  while_cond {
    s = f32[] parameter(0)
    abs_s = f32[] abs(s)
    limit = f32[] constant(10)
    ROOT cmp = pred[] compare(abs_s, limit), direction=LT
  }
  while_body {
    s = f32[] parameter(0)
    abs_s = f32[] abs(s)
    ROOT next = f32[] add(abs_s, s)
  }
  true_branch {
    v = f32[] parameter(0)
    ROOT loop = f32[] while(v), condition=while_cond, body=while_body
  }
  false_branch {
    v = f32[] parameter(0)
    neg_v = f32[] negate(v)
    ROOT twice = f32[] add(neg_v, neg_v)
  }
  mapper {
    x = f32[] parameter(0)
    zero = f32[] constant(0)
    is_pos = pred[] compare(x, zero), direction=GT
    ROOT r = f32[] conditional(is_pos, x, x),
        true_computation=true_branch, false_computation=false_branch
  }
  ENTRY main {
    input = f32[128]{0} parameter(0)
    ROOT mapped = f32[128]{0} map(input), dimensions={0}, to_apply=mapper
  })"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/true)
          .Run(module.get()));
  EXPECT_FALSE(changed) << module->ToString();
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "mapper"), "map");
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "true_branch"),
                       "map true_branch");
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "false_branch"),
                       "map false_branch");
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "while_cond"),
                       "map while_cond");
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "while_body"),
                       "map while_body");
}

TEST_F(InstructionFusionTest, DoesNotFuseInsideReduceReducer) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  reducer {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    abs_b = f32[] abs(b)
    sum = f32[] add(abs_b, abs_b)
    ROOT add = f32[] add(a, sum)
  }
  ENTRY main {
    input = f32[128]{0} parameter(0)
    init = f32[] constant(0)
    ROOT reduced = f32[] reduce(input, init), dimensions={0}, to_apply=reducer
  })"));
  ASSERT_OK(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                              /*may_duplicate=*/true)
                .Run(module.get())
                .status());
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "reducer"), "reduce");
}

TEST_F(InstructionFusionTest, DoesNotFuseInsideReduceWindowReducer) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  reducer {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    abs_b = f32[] abs(b)
    sum = f32[] add(abs_b, abs_b)
    ROOT add = f32[] add(a, sum)
  }
  ENTRY main {
    input = f32[128]{0} parameter(0)
    init = f32[] constant(0)
    ROOT rw = f32[127]{0} reduce-window(input, init),
        window={size=2}, to_apply=reducer
  })"));
  ASSERT_OK(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                              /*may_duplicate=*/true)
                .Run(module.get())
                .status());
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "reducer"),
                       "reduce-window");
}

TEST_F(InstructionFusionTest, DoesNotFuseInsideSelectAndScatter) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  ge_select {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    abs_a = f32[] abs(a)
    abs_b = f32[] abs(b)
    ROOT ge = pred[] compare(abs_a, abs_b), direction=GE
  }
  add_scatter {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    abs_b = f32[] abs(b)
    sum = f32[] add(abs_b, abs_b)
    ROOT add = f32[] add(a, sum)
  }
  ENTRY main {
    operand = f32[6]{0} parameter(0)
    source = f32[3]{0} parameter(1)
    init = f32[] constant(0)
    ROOT sas = f32[6]{0} select-and-scatter(operand, source, init),
        window={size=2 stride=2}, select=ge_select, scatter=add_scatter
  })"));
  ASSERT_OK(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                              /*may_duplicate=*/true)
                .Run(module.get())
                .status());
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "ge_select"),
                       "select-and-scatter select");
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "add_scatter"),
                       "select-and-scatter scatter");
}

TEST_F(InstructionFusionTest, DoesNotFuseInsideScatterUpdate) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  update_computation {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    abs_b = f32[] abs(b)
    sum = f32[] add(abs_b, abs_b)
    ROOT add = f32[] add(a, sum)
  }
  ENTRY main {
    operand = f32[8]{0} parameter(0)
    indices = s32[3,1]{1,0} parameter(1)
    updates = f32[3]{0} parameter(2)
    ROOT scattered = f32[8]{0} scatter(operand, indices, updates),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=update_computation
  })"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/true)
          .Run(module.get()));
  EXPECT_FALSE(changed) << module->ToString();
  ExpectNoFusionInBody(FindEmbeddedBody(module.get(), "update_computation"),
                       "scatter");
}

TEST_F(InstructionFusionTest, DontFuseProducerIfInplaceConflict) {
  auto module = ParseAndReturnVerifiedModule(R"(
  HloModule test_module
  func {
    p0 = f32[200,200]{1,0} parameter(0)
    p1 = f32[200,200]{1,0} parameter(1)
    p2 = s32[72]{0} parameter(2)
    bitcast0 = f32[200,200]{0,1} bitcast(p1)
    bitcast1 = s32[72,1]{1,0} bitcast(p2)
    gather = f32[72,1,200]{0,2,1} gather(bitcast0, bitcast1), offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={1,200}
    bitcast2 = f32[200,72]{1,0} bitcast(gather)
    constant0 = s32[] constant(128)
    constant1 = s32[] constant(0)
    ROOT dynamic-update-slice = f32[200,200]{1,0} dynamic-update-slice(p0, bitcast2, constant1, constant0)
  }
  ENTRY entry_computation {
    p0 = f32[200,200]{1,0} parameter(0)
    p1 = f32[200,200]{1,0} parameter(1)
    p2 = s32[72]{0} parameter(2)
    add = f32[200,200]{1,0} add(p0, p1)
    ROOT fusion = f32[200,200]{1,0} fusion(p0, add, p2), kind=kLoop, calls=func
  })")
                    .value();
  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction* add = root->mutable_operand(1);
  FusionDecision fusion_decision = InstructionFusion::ShouldFuseInPlaceOp(
      add, root, &alias_info_, std::nullopt);
  EXPECT_TRUE(fusion_decision.IsForbidden());
}

namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

TEST_F(InstructionFusionTest,
       InPlaceOpShouldNotFuseWithSliceTruncated64BitIndex) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
  HloModule test_module
  ENTRY Test {
    p0 = f32[4294967304] parameter(0)
    slice = f32[7] slice(p0), slice={[1:8]}
    one = f32[] constant(1)
    bcast = f32[7] broadcast(one), dimensions={}
    add = f32[7] add(slice, bcast)
    offset = s64[] constant(4294967297)
    ROOT dus = f32[4294967304] dynamic-update-slice(p0, add, offset)
  })hlo"));

  HloInstruction* dus = module->entry_computation()->root_instruction();
  HloInstruction* slice =
      module->entry_computation()->GetInstructionWithName("slice");
  FusionDecision decision = InstructionFusion::ShouldFuseInPlaceOp(
      slice, dus, &alias_info_, std::nullopt);
  EXPECT_TRUE(decision.IsForbidden());
  EXPECT_THAT(decision.Explain(), HasSubstr("DUS and slice index mismatch"));

  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/false)
          .Run(module.get()));
  EXPECT_TRUE(changed) << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Slice()));
}

TEST_F(InstructionFusionTest,
       InPlaceOpShouldNotFuseWithDynamicSliceTruncated64BitIndex) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
  HloModule test_module
  ENTRY Test {
    p0 = f32[4294967304] parameter(0)
    ds_offset = s64[] constant(1)
    ds = f32[7] dynamic-slice(p0, ds_offset), dynamic_slice_sizes={7}
    one = f32[] constant(1)
    bcast = f32[7] broadcast(one), dimensions={}
    add = f32[7] add(ds, bcast)
    dus_offset = s64[] constant(4294967297)
    ROOT dus = f32[4294967304] dynamic-update-slice(p0, add, dus_offset)
  })hlo"));

  HloInstruction* dus = module->entry_computation()->root_instruction();
  HloInstruction* ds =
      module->entry_computation()->GetInstructionWithName("ds");
  FusionDecision decision = InstructionFusion::ShouldFuseInPlaceOp(
      ds, dus, &alias_info_, std::nullopt);
  EXPECT_TRUE(decision.IsForbidden());
  EXPECT_THAT(decision.Explain(), HasSubstr("DUS and DS index mismatch"));

  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/false)
          .Run(module.get()));
  EXPECT_TRUE(changed) << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Fusion(op::Parameter())));
}

TEST_F(InstructionFusionTest, InPlaceOpShouldFuseWithSliceSame64BitIndex) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
  HloModule test_module
  ENTRY Test {
    p0 = f32[4294967304] parameter(0)
    slice = f32[7] slice(p0), slice={[4294967297:4294967304]}
    one = f32[] constant(1)
    bcast = f32[7] broadcast(one), dimensions={}
    add = f32[7] add(slice, bcast)
    offset = s64[] constant(4294967297)
    ROOT dus = f32[4294967304] dynamic-update-slice(p0, add, offset)
  })hlo"));

  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/false)
          .Run(module.get()));
  EXPECT_TRUE(changed) << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter()));
}

// Tests that a multi-operand producer initially marked `do_not_duplicate` can
// still fuse once bottom-up fusion merges all of its consumers into one fusion:
// 1. Up front, `ComputeGloballyUnfusible` places `add(p0, p1)` (two full array
//    inputs) in `do_not_duplicate` because `CanFuseOnAllPaths(add, sub)` fails
//    along `add -> sqrt -> ... -> mul -> sub`: `sqrt` is expensive and
//    initially has three unfused users (`neg`, `mul`, and `res`).
// 2. During reverse-post-order fusion in `RunImpl`, `sub`, `mul`, and `neg`
//    fuse into `res`, leaving that single fusion as `sqrt`'s sole user so
//    `sqrt` fuses into it as well.
// 3. The fusion is now `add`'s sole user (`!FusionWouldDuplicate`), so `add`
//    must fuse into it rather than remaining unfused as `fusion(add(p0, p1))`.
TEST_F(InstructionFusionTest, FuseMultiOperandProducerOnceConsumersMerge) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
  HloModule test_module
  ENTRY Test {
    p0 = f32[16,16]{1,0} parameter(0)
    p1 = f32[16,16]{1,0} parameter(1)
    add = f32[16,16]{1,0} add(p0, p1)
    sqrt = f32[16,16]{1,0} sqrt(add)
    neg = f32[16,16]{1,0} negate(sqrt)
    mul = f32[16,16]{1,0} multiply(sqrt, neg)
    sub = f32[16,16]{1,0} subtract(add, mul)
    ROOT res = f32[16,16]{1,0} add(sub, sqrt)
  })hlo"));

  ASSERT_OK_AND_ASSIGN(
      bool changed,
      InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                        /*may_duplicate=*/true)
          .Run(module.get()));
  EXPECT_TRUE(changed) << module->ToString();
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Fusion(op::Parameter(), op::Parameter()))
      << module->ToString();
}

TEST_F(InstructionFusionTest, ShouldFuseInPlaceOpPeelsBitcasts) {
  for (absl::string_view hlo : {R"hlo(
  HloModule dus_of_bitcast, input_output_alias={{}: (0, {}, may-alias)}
  ENTRY main {
    x = f32[8,4] parameter(0)
    p = f32[2,2] slice(x), slice={[1:3], [0:2]}
    d = f32[4,8] dynamic-update-slice(f32[4,8] bitcast(x), f32[2,2] negate(p), s32[] constant(1), s32[] constant(0))
    ROOT r = f32[8,4] bitcast(d)
  })hlo",
                                R"hlo(
  HloModule producer_of_bitcast, input_output_alias={{}: (0, {}, may-alias)}
  ENTRY main {
    x = f32[4,8] parameter(0)
    i = s32[] parameter(1)
    p = f32[8] dynamic-slice(f32[32] bitcast(x), i), dynamic_slice_sizes={8}
    ROOT d = f32[4,8] dynamic-update-slice(x, f32[1,8] bitcast(f32[8] negate(p)), i, s32[] constant(0))
  })hlo"}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                         ParseAndReturnVerifiedModule(hlo));
    HloComputation* e = m->entry_computation();
    EXPECT_THAT(InstructionFusion::ShouldFuseInPlaceOp(
                    e->GetInstructionWithName("p"),
                    e->GetInstructionWithName("d"), &alias_info_, std::nullopt)
                    .Explain(),
                HasSubstr("aliases the consumer in place"));
    ASSERT_OK(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                                /*may_duplicate=*/false)
                  .Run(m.get()));
    ASSERT_OK(CopyInsertion(&alias_info_).Run(m.get()));
    EXPECT_EQ(Count(*m, HloOpcode::kCopy), 0) << m->ToString();
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sib,
                       ParseAndReturnVerifiedModule(R"hlo(
  HloModule sibling_bitcast
  ENTRY main {
    x = s32[3,3] parameter(0)
    p = s32[] add(s32[] parameter(1), s32[] constant(1))
    ROOT d = s32[3,3] dynamic-update-slice(s32[3,3] bitcast(s32[9] bitcast(x)), s32[3,3] bitcast(x), p, p)
  })hlo"));
  HloComputation* sib_e = sib->entry_computation();
  EXPECT_THAT(InstructionFusion::ShouldFuseInPlaceOp(
                  sib_e->GetInstructionWithName("p"), sib_e->root_instruction(),
                  &alias_info_, std::nullopt)
                  .Explain(),
              HasSubstr("additional operand"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sh,
                       ParseAndReturnVerifiedModule(R"hlo(
  HloModule shared_bitcast, input_output_alias={{}: (0, {}, may-alias)}
  ENTRY main {
    bc = f32[32] bitcast(f32[4,8] parameter(0))
    i = s32[] parameter(1)
    ds = f32[8] dynamic-slice(bc, i), dynamic_slice_sizes={8}
    ROOT dus = f32[32] dynamic-update-slice(bc, f32[8] negate(ds), i)
  })hlo"));
  ASSERT_OK(InstructionFusion(InstructionFusion::IsExpensive, &alias_info_,
                              /*may_duplicate=*/false)
                .Run(sh.get()));
  EXPECT_THAT(sh->entry_computation()->root_instruction(),
              op::Fusion(op::Bitcast(op::Parameter()), op::Parameter()));
  ASSERT_OK(CopyInsertion(&alias_info_).Run(sh.get()));
  EXPECT_EQ(Count(*sh, HloOpcode::kCopy), 0) << sh->ToString();
}

// Fusion passes may clone a shared bitcast into each of its consumers, so the
// slice and the DUS read the same buffer through distinct fused bitcasts.
TEST_F(InstructionFusionTest, ShouldFuseInPlaceOpMatchesClonedFusedBitcasts) {
  // $0: slice side bitcast shape, $1: slice sizes, $2: slice shape, $3: DUS
  // side bitcast shape, $4: start indices.
  constexpr absl::string_view kHloTemplate = R"hlo(
  HloModule cloned_bitcasts
  fused_slice {
    p0 = f32[4,8] parameter(0)
    p1 = s32[] parameter(1)
    bc = $0 bitcast(p0)
    ds = $2 dynamic-slice(bc, $4), dynamic_slice_sizes={$1}
    ROOT neg = $2 negate(ds)
  }
  fused_dus {
    p0 = f32[4,8] parameter(0)
    p1 = $2 parameter(1)
    p2 = s32[] parameter(2)
    bc = $3 bitcast(p0)
    ROOT dus = $3 dynamic-update-slice(bc, p1, $5)
  }
  ENTRY main {
    x = f32[4,8] parameter(0)
    i = s32[] parameter(1)
    slice = $2 fusion(x, i), kind=kLoop, calls=fused_slice
    ROOT dus = $3 fusion(x, slice, i), kind=kLoop, calls=fused_dus
  })hlo";
  auto decide = [&](const HloModule& m) {
    const HloInstruction* dus = m.entry_computation()->root_instruction();
    return InstructionFusion::ShouldFuseInPlaceOp(dus->operand(1), dus,
                                                  &alias_info_, std::nullopt);
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> same_view,
      ParseAndReturnVerifiedModule(absl::Substitute(
          kHloTemplate, "f32[32]", "8", "f32[8]", "f32[32]", "p1", "p2")));
  FusionDecision same_view_decision = decide(*same_view);
  EXPECT_TRUE(same_view_decision.IsAllowed()) << same_view_decision.Explain();

  // Same buffer, but the slice indexes an f32[8,4] view while the DUS writes
  // an f32[4,8] view, so equal indices address different elements.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> different_views,
      ParseAndReturnVerifiedModule(absl::Substitute(
          kHloTemplate, "f32[8,4]", "2,4", "f32[2,4]", "f32[4,8]",
          "p1, s32[] constant(0)", "p2, s32[] constant(0)")));
  EXPECT_THAT(decide(*different_views).Explain(),
              HasSubstr("operands or shapes do not match"));
}

// Records a fusion performed by MultiOutputCycleFusion.
struct FusionRecord {
  enum class Kind { kRegular, kMultiOutput };

  Kind kind;
  std::string producer;
  std::string consumer;

  static FusionRecord Regular(absl::string_view producer,
                              absl::string_view consumer) {
    return {Kind::kRegular, std::string(producer), std::string(consumer)};
  }

  static FusionRecord MultiOutput(absl::string_view producer,
                                  absl::string_view consumer) {
    return {Kind::kMultiOutput, std::string(producer), std::string(consumer)};
  }

  bool operator==(const FusionRecord&) const = default;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const FusionRecord& record) {
    sink.Append(record.kind == Kind::kMultiOutput ? "multi-output: "
                                                  : "regular: ");
    sink.Append(record.producer);
    sink.Append(" -> ");
    sink.Append(record.consumer);
  }
};

// Auxiliary InstructionFusion subclass for testing multi-output fusion cycle
// detection:
// - Regular (producer-consumer) fusion is allowed only for kCos consumers (an
//   arbitrary sentinel opcode) and invokes an optional post-fusion hook.
// - Multi-output fusion is allowed for any shared producer into any
//   multi-operand consumer, excluding get-tuple-element producers and tuple
//   consumers.
// Records each performed fusion in order. RunHloPass runs HloVerifier
// afterwards, which fails if any cycle is formed.
class MultiOutputCycleFusion : public InstructionFusion {
 public:
  using FusionHook = void (*)(HloComputation*, HloInstruction*);

  explicit MultiOutputCycleFusion(const AliasInfo* alias_info,
                                  FusionHook after_fuse = nullptr,
                                  bool may_duplicate = true)
      : InstructionFusion(InstructionFusion::IsExpensive, alias_info,
                          may_duplicate),
        after_fuse_(after_fuse) {}

  const std::vector<FusionRecord>& performed_fusions() const {
    return performed_fusions_;
  }

 protected:
  HloInstruction* Fuse(HloInstruction* producer, HloInstruction* consumer,
                       HloComputation* computation) override {
    performed_fusions_.push_back(
        FusionRecord::Regular(producer->name(), consumer->name()));
    HloInstruction* fusion =
        InstructionFusion::Fuse(producer, consumer, computation);
    if (after_fuse_ != nullptr) {
      after_fuse_(computation, fusion);
    }
    return fusion;
  }

  HloInstruction* FuseIntoMultiOutput(HloInstruction* producer,
                                      HloInstruction* consumer,
                                      HloComputation* computation) override {
    performed_fusions_.push_back(
        FusionRecord::MultiOutput(producer->name(), consumer->name()));
    return InstructionFusion::FuseIntoMultiOutput(producer, consumer,
                                                  computation);
  }

  FusionDecision ShouldFuse(HloInstruction* consumer,
                            int64_t operand_index) override {
    return FusionDecision(consumer->opcode() == HloOpcode::kCos,
                          "not a regular fusion candidate");
  }

  FusionDecision IsConsumerSuitableForMultiOutputFusion(
      const HloInstruction* consumer) const override {
    return FusionDecision(consumer->opcode() != HloOpcode::kTuple &&
                              consumer->operand_count() > 1,
                          "not a multi-operand non-tuple consumer");
  }

  FusionDecision ShouldFuseOperandIntoMultiOutputFusion(
      HloInstruction* consumer, int64_t operand_index) override {
    const HloInstruction* producer = consumer->operand(operand_index);
    return FusionDecision(producer->user_count() > 1 &&
                              producer->opcode() != HloOpcode::kGetTupleElement,
                          "not a multi-output fusion candidate");
  }

 private:
  FusionHook after_fuse_;
  std::vector<FusionRecord> performed_fusions_;
};

// Returns the instruction named `name` in `module`'s entry computation, or
// nullptr if none exists.
const HloInstruction* EntryInstruction(const HloModule& module,
                                       absl::string_view name) {
  return module.entry_computation()->GetInstructionWithName(name);
}

// Verifies both legal multi-output fusions (including when the consumer's other
// operand has no predecessors) and refusal of a direct cycle b -> x2 -> y when
// b -> y exists.
TEST_F(InstructionFusionTest,
       MultiOutputCycleCheckAllowsAcyclicAndRefusesDirectCycle) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule test_module
    ENTRY entry_computation {
      p = f32[4] parameter(0)
      q = f32[4] parameter(1)
      a = f32[4] negate(p)
      a2 = f32[4] abs(a)
      c1 = f32[4] add(a, q)
      b = f32[4] exponential(p)
      x2 = f32[4] tanh(b)
      y = f32[4] add(b, x2)
      k = f32[4] sine(q)
      d = f32[4] floor(p)
      d2 = f32[4] abs(d)
      w = f32[4] add(d, k)
      ROOT r = (f32[4], f32[4], f32[4], f32[4], f32[4]) tuple(a2, c1, y, d2, w)
    })hlo"));

  MultiOutputCycleFusion fusion(&alias_info_);
  EXPECT_THAT(RunHloPass(&fusion, module.get()), IsOkAndHolds(true));

  EXPECT_THAT(fusion.performed_fusions(),
              ElementsAre(FusionRecord::MultiOutput("d", "w"),
                          FusionRecord::MultiOutput("a", "c1")));
  EXPECT_EQ(EntryInstruction(*module, "c1"), nullptr);
  EXPECT_EQ(EntryInstruction(*module, "w"), nullptr);
  // y must not fuse with b (direct cycle b -> x2 -> y).
  EXPECT_THAT(EntryInstruction(*module, "y"), op::Add(op::Exp(), op::Tanh()));
}

// Verifies cycle checking for a multi-output fusion into an instruction whose
// level was raised by an earlier fusion.
TEST_F(InstructionFusionTest, MultiOutputCycleCheckAfterNestedMove) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule test_module
    ENTRY entry_computation {
      p = f32[4] parameter(0)
      p1 = f32[4] abs(p)
      u = f32[4] exponential(p)
      w = f32[4] floor(p)
      w1 = f32[4] negate(w)
      x1 = f32[4] clamp(p1, u, w1)
      n1 = f32[4] negate(u)
      n2 = f32[4] tanh(n1)
      z = f32[4] add(n2, w)
      d1 = f32[4] tanh(p)
      d2 = f32[4] tanh(d1)
      d3 = f32[4] tanh(d2)
      c = f32[4] multiply(p1, d3)
      ROOT r = (f32[4], f32[4], f32[4]) tuple(z, x1, c)
    })hlo"));
  MultiOutputCycleFusion fusion(&alias_info_);

  // 1. Fusing p1 into c gives x1 a level greater than c's.
  // 2. Fusing u into x1 must raise n1, n2, and z to levels greater than the
  //    resulting fusion's level.
  // 3. Checking w into z must then detect the cycle through w1, x1's fusion,
  //    n1, and n2 instead of pruning x1's fusion.
  EXPECT_THAT(RunHloPass(&fusion, module.get()), IsOkAndHolds(true));

  EXPECT_THAT(fusion.performed_fusions(),
              ElementsAre(FusionRecord::MultiOutput("p1", "c"),
                          FusionRecord::MultiOutput("u", "x1")));
  EXPECT_EQ(EntryInstruction(*module, "c"), nullptr);
  EXPECT_EQ(EntryInstruction(*module, "x1"), nullptr);
  EXPECT_THAT(EntryInstruction(*module, "w1"), op::Negate(op::Floor()));
  EXPECT_THAT(EntryInstruction(*module, "z"), op::Add(op::Tanh(), op::Floor()));
}

// Verifies cycle checking when a fusion hook adds instructions disconnected
// from the fusion in reverse topological order.
TEST_F(InstructionFusionTest, MultiOutputCycleCheckAfterFusionHook) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule test_module
    ENTRY entry_computation {
      p = f32[4] parameter(0)
      t = f32[4] parameter(1)
      m0 = f32[4] negate(p)
      m1 = f32[4] abs(p)
      m2 = f32[4] tanh(m0)
      m = f32[4] add(m0, m1)
      q = f32[4] exponential(t)
      k1 = f32[4] tanh(q)
      k2 = f32[4] tanh(k1)
      k3 = f32[4] tanh(k2)
      a = f32[4] negate(p)
      b = f32[4] cosine(a)
      x = f32[4] abs(p)
      z = f32[4] add(x, q)
      ROOT r = (f32[4], f32[4], f32[4], f32[4], f32[4]) tuple(k3, z, b, m2, m)
    })hlo"));
  MultiOutputCycleFusion fusion(
      &alias_info_, [](HloComputation* computation, HloInstruction*) {
        HloInstruction* k3 = computation->GetInstructionWithName("k3");
        HloInstruction* x = computation->GetInstructionWithName("x");
        HloInstruction* n2 = computation->AddInstruction(
            HloInstruction::CreateBinary(k3->shape(), HloOpcode::kAdd, k3, k3));
        HloInstruction* n1 = computation->AddInstruction(
            HloInstruction::CreateUnary(k3->shape(), HloOpcode::kNegate, k3));
        CHECK_OK(n2->ReplaceOperandWith(1, n1));
        CHECK_OK(x->ReplaceOperandWith(0, n1));
      });

  // 1. m0 multi-output fuses into m.
  // 2. Fusing a into b runs the fusion hook, which adds two instructions
  //    disconnected from the fusion in reverse topological order: n2 is created
  //    before n1, reads n1 = negate(k3), and x comes to read n1.
  // 3. Checking q into z must then detect the cycle through k3, n1, and x.
  EXPECT_THAT(RunHloPass(&fusion, module.get()), IsOkAndHolds(true));

  EXPECT_THAT(fusion.performed_fusions(),
              ElementsAre(FusionRecord::MultiOutput("m0", "m"),
                          FusionRecord::Regular("a", "b")));
  EXPECT_EQ(EntryInstruction(*module, "m"), nullptr);
  EXPECT_EQ(EntryInstruction(*module, "b"), nullptr);
  EXPECT_THAT(EntryInstruction(*module, "z"), op::Add(op::Abs(), op::Exp()));
}

// Verifies multi-output fusion cycle detection across control-dependency edges.
TEST_F(InstructionFusionTest, MultiOutputCycleCheckControlDependencies) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule test_module
    ENTRY entry_computation {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      a = f32[4] negate(p0)
      a_mid = f32[4] abs(a)
      c0 = f32[4] constant({1, 2, 3, 4}), control-predecessors={a_mid}
      z1 = f32[4] add(a, c0)
      b = f32[4] exponential(p1)
      b_mid = f32[4] negate(b)
      k = f32[4] abs(p1)
      z2 = f32[4] add(b, k), control-predecessors={b_mid}
      g = f32[4] floor(p0)
      g_use = f32[4] tanh(g)
      k_ok = f32[4] sine(p1)
      ok = f32[4] add(g, k_ok), control-predecessors={p1}
      ROOT r = (f32[4], f32[4], f32[4], f32[4]) tuple(z1, z2, g_use, ok)
    })hlo"));

  // 1. z1 reads a and a zero-operand constant c0 with control predecessor
  //    a_mid(a) (cycle a -> a_mid ->(ctrl) c0 -> z1; must refuse fusing a into
  //    z1).
  // 2. z2 has control predecessor b_mid(b) (cycle b -> b_mid ->(ctrl) z2; must
  //    refuse fusing b into z2).
  // 3. ok has an unrelated control predecessor p1 (acyclic; must multi-output
  //    fuse g into ok).
  MultiOutputCycleFusion fusion(&alias_info_);
  EXPECT_THAT(RunHloPass(&fusion, module.get()), IsOkAndHolds(true));

  EXPECT_THAT(fusion.performed_fusions(),
              ElementsAre(FusionRecord::MultiOutput("g", "ok")));
  EXPECT_THAT(EntryInstruction(*module, "z1"),
              op::Add(op::Negate(), op::Constant()));
  EXPECT_THAT(EntryInstruction(*module, "z2"), op::Add(op::Exp(), op::Abs()));
  EXPECT_EQ(EntryInstruction(*module, "ok"), nullptr);
}

// Verifies cycle checking for a multi-output fusion after diamond propagation
// from a raised fusion.
TEST_F(InstructionFusionTest, MultiOutputCycleCheckDiamondPropagation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule test_module
    ENTRY entry_computation {
      p = f32[4] parameter(0)
      p1 = f32[4] abs(p)
      u = f32[4] exponential(p)
      w = f32[4] floor(p)
      w1 = f32[4] negate(w)
      x1 = f32[4] clamp(p1, u, w1)
      n1 = f32[4] negate(u)
      n2 = f32[4] tanh(n1)
      m = f32[4] add(u, n2)
      z = f32[4] add(m, w)
      d1 = f32[4] tanh(p)
      d2 = f32[4] tanh(d1)
      d3 = f32[4] tanh(d2)
      d4 = f32[4] tanh(d3)
      d5 = f32[4] tanh(d4)
      c = f32[4] multiply(p1, d5)
      ROOT r = (f32[4], f32[4], f32[4]) tuple(z, x1, c)
    })hlo"));

  // 1. Fusing p1 into c gives x1 a level greater than c's.
  // 2. Fusing u into x1 propagates the raised level to m via both a direct
  //    edge (u -> m) and a longer chain (u -> n1 -> n2 -> m), and then to z.
  // 3. Checking w into z must detect the cycle
  //    w -> w1 -> fusion(x1, u) -> ... -> m -> z without pruning x1's fusion.
  MultiOutputCycleFusion fusion(&alias_info_);
  EXPECT_THAT(RunHloPass(&fusion, module.get()), IsOkAndHolds(true));

  EXPECT_THAT(fusion.performed_fusions(),
              ElementsAre(FusionRecord::MultiOutput("p1", "c"),
                          FusionRecord::MultiOutput("u", "x1")));
  EXPECT_EQ(EntryInstruction(*module, "c"), nullptr);
  EXPECT_EQ(EntryInstruction(*module, "x1"), nullptr);
  EXPECT_THAT(EntryInstruction(*module, "w1"), op::Negate(op::Floor()));
  EXPECT_THAT(EntryInstruction(*module, "z"), op::Add(op::Add(), op::Floor()));
}

// Benchmarks MultiOutputFusionCreatesCycle on a deep chain of N layers where
// each layer has a shared producer (prod) feeding both a side output (side) and
// a binary consumer (cons = add(prod, other)) that feeds the next layer.
// Because prod does not reach other (which has a predecessor), every layer runs
// the cycle-check DFS over prod's forward cone: O(N^2) node visits when walking
// past cons, vs. O(N) when pruned at cons's topological level.
void BM_MultiOutputFusionCycleCheckDeepChain(benchmark::State& state) {
  const int num_layers = state.range(0);
  const Shape shape = ShapeUtil::MakeShape(F32, {4});
  AliasInfo alias_info;
  std::unique_ptr<HloModule> module;
  std::unique_ptr<MultiOutputCycleFusion> fusion;

  for (auto s : state) {
    state.PauseTiming();
    {
      fusion.reset();
      HloModuleConfig config;
      module = std::make_unique<HloModule>(
          "BM_MultiOutputFusionCycleCheckDeepChain", config);
      HloComputation::Builder builder("entry");
      HloInstruction* p0 = builder.AddInstruction(
          HloInstruction::CreateParameter(0, shape, "p0"));
      HloInstruction* p1 = builder.AddInstruction(
          HloInstruction::CreateParameter(1, shape, "p1"));

      std::vector<HloInstruction*> root_elements;
      root_elements.reserve(num_layers + 1);
      HloInstruction* prev = p0;
      for (int i = 0; i < num_layers; ++i) {
        HloInstruction* prod = builder.AddInstruction(
            HloInstruction::CreateUnary(shape, HloOpcode::kAbs, prev));
        HloInstruction* side = builder.AddInstruction(
            HloInstruction::CreateUnary(shape, HloOpcode::kNegate, prod));
        HloInstruction* other = builder.AddInstruction(
            HloInstruction::CreateUnary(shape, HloOpcode::kExp, p1));
        HloInstruction* cons = builder.AddInstruction(
            HloInstruction::CreateBinary(shape, HloOpcode::kAdd, prod, other));
        root_elements.push_back(side);
        prev = cons;
      }
      root_elements.push_back(prev);
      builder.AddInstruction(HloInstruction::CreateTuple(root_elements));
      module->AddEntryComputation(builder.Build());

      fusion = std::make_unique<MultiOutputCycleFusion>(
          &alias_info, /*after_fuse=*/nullptr, /*may_duplicate=*/false);
    }
    state.ResumeTiming();
    absl::StatusOr<bool> changed = fusion->Run(module.get());
    CHECK_OK(changed.status());
    CHECK(*changed);
    benchmark::DoNotOptimize(*changed);
  }
}

BENCHMARK(BM_MultiOutputFusionCycleCheckDeepChain)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->Arg(2048)
    ->Arg(4096)
    ->Arg(8192)
    ->Arg(16384);

}  // namespace

class FusionDecisionTest : public HloHardwareIndependentTestBase {};

TEST_F(FusionDecisionTest, NotFusionPossibleDisjunction) {
  FusionDecision a = FusionDecision::Allow();
  FusionDecision b = FusionDecision::Forbid("not possible");
  EXPECT_TRUE(!a || !b);

  a = FusionDecision::Forbid("not possible");
  b = FusionDecision::Allow();
  EXPECT_TRUE(!a || !b);

  a = FusionDecision::Forbid("impossible");
  b = FusionDecision::Forbid("very impossible");
  EXPECT_TRUE(!a || !b);

  a = FusionDecision::Allow();
  b = FusionDecision::Allow();
  EXPECT_FALSE(!a || !b);
}

}  // namespace xla
