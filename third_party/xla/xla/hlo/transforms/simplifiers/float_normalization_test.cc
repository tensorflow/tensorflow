/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/float_normalization.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/primitive_util.h"
#include "xla/service/float_support.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/statusor.h"

namespace xla {
namespace {
namespace m = match;

using ::absl_testing::IsOkAndHolds;

class TestFloatSupport : public FloatSupport {
 public:
  explicit TestFloatSupport(PrimitiveType low_precision_type,
                            PrimitiveType high_precision_type)
      : FloatSupport(low_precision_type, high_precision_type) {}
  ~TestFloatSupport() override = default;

  bool SupportsLowPrecisionOperand(const HloInstruction& hlo,
                                   int64_t operand_index) const override {
    if (hlo.opcode() == HloOpcode::kAdd ||
        hlo.opcode() == HloOpcode::kSubtract ||
        hlo.opcode() == HloOpcode::kReduce ||
        hlo.opcode() == HloOpcode::kTuple ||
        hlo.opcode() == HloOpcode::kGetTupleElement ||
        hlo.opcode() == HloOpcode::kAllToAll) {
      return true;
    }
    if (hlo.opcode() == HloOpcode::kDot) {
      // Test that only the first operand of kDot supports low-precision.
      return operand_index == 0;
    }
    if (hlo.opcode() == HloOpcode::kReducePrecision) {
      return FloatSupport::SupportsLowPrecisionOperand(hlo, operand_index);
    }
    return false;
  }

  bool SupportsLowPrecisionOutput(const HloInstruction& hlo) const override {
    if (hlo.opcode() == HloOpcode::kAdd || hlo.opcode() == HloOpcode::kReduce ||
        hlo.opcode() == HloOpcode::kSubtract ||
        hlo.opcode() == HloOpcode::kDot || hlo.opcode() == HloOpcode::kTuple ||
        hlo.opcode() == HloOpcode::kGetTupleElement ||
        hlo.opcode() == HloOpcode::kAllToAll) {
      return true;
    }
    if (hlo.opcode() == HloOpcode::kReducePrecision) {
      return FloatSupport::SupportsLowPrecisionOutput(hlo);
    }
    return false;
  }

  bool SupportsMixedPrecisions(const HloInstruction& hlo) const override {
    if (hlo.opcode() == HloOpcode::kAdd || hlo.opcode() == HloOpcode::kTuple ||
        hlo.opcode() == HloOpcode::kGetTupleElement) {
      return true;
    }
    return false;
  }
};

// The test float class that doesn't support any compute ops for low-precision
// but supports some collectives.
class TestFloatNoComputeSupport : public FloatSupport {
 public:
  explicit TestFloatNoComputeSupport(PrimitiveType low_precision_type,
                                     PrimitiveType high_precision_type)
      : FloatSupport(low_precision_type, high_precision_type) {}
  ~TestFloatNoComputeSupport() override = default;

  bool SupportsLowPrecisionOperand(const HloInstruction& hlo,
                                   int64_t operand_index) const override {
    if (hlo.opcode() == HloOpcode::kTuple ||
        hlo.opcode() == HloOpcode::kGetTupleElement ||
        hlo.opcode() == HloOpcode::kAllToAll ||
        hlo.opcode() == HloOpcode::kAllReduce ||
        hlo.opcode() == HloOpcode::kReduceScatter) {
      return true;
    }
    return false;
  }

  bool SupportsLowPrecisionOutput(const HloInstruction& hlo) const override {
    if (hlo.opcode() == HloOpcode::kTuple ||
        hlo.opcode() == HloOpcode::kGetTupleElement ||
        hlo.opcode() == HloOpcode::kAllToAll ||
        hlo.opcode() == HloOpcode::kAllReduce ||
        hlo.opcode() == HloOpcode::kReduceScatter) {
      return true;
    }
    return false;
  }
};

class FloatNormalizationTest : public HloHardwareIndependentTestBase {
 protected:
  FloatNormalizationTest()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/false,
            /*allow_mixed_precision_in_hlo_verifier=*/true) {}

  bool Normalize(HloModule* module, PrimitiveType low_precision_type = BF16,
                 PrimitiveType high_precision_type = F32) {
    TestFloatSupport float_support(low_precision_type, high_precision_type);
    FloatNormalization normalization(&float_support);
    absl::StatusOr<bool> result = normalization.Run(module);
    EXPECT_IS_OK(result.status());

    HloVerifier verifier(/*layout_sensitive=*/false,
                         /*allow_mixed_precision=*/true);
    EXPECT_IS_OK(verifier.Run(module).status());

    return result.value();
  }
};

class FloatNormalizationExcessPrecisionTest
    : public FloatNormalizationTest,
      public ::testing::WithParamInterface<bool> {
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        HloHardwareIndependentTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_allow_excess_precision(GetParam());
    return debug_options;
  }
};

INSTANTIATE_TEST_SUITE_P(FloatNormalizationExcessPrecisionTestSuite,
                         FloatNormalizationExcessPrecisionTest,
                         ::testing::Bool());

class FloatNormalizationF8Test
    : public FloatNormalizationTest,
      public ::testing::WithParamInterface<PrimitiveType> {};

INSTANTIATE_TEST_SUITE_P(FloatNormalizationF8Suite, FloatNormalizationF8Test,
                         ::testing::Values(F4E2M1FN, F8E3M4, F8E4M3,
                                           F8E4M3B11FNUZ, F8E4M3FN, F8E4M3FNUZ,
                                           F8E5M2, F8E5M2FNUZ, F8E5M3FNU,
                                           F8E8M0FNU));

TEST_F(FloatNormalizationTest, NoopIfSupported) {
  auto builder = HloComputation::Builder(TestName());
  Shape f32_shape = ShapeUtil::MakeShape(F32, {2, 4});
  Shape bf16_shape = ShapeUtil::MakeShape(BF16, {2, 4});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32_shape, "a"));
  HloInstruction* b = builder.AddInstruction(
      HloInstruction::CreateParameter(1, bf16_shape, "b"));
  HloInstruction* c = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32_shape, "c"));

  HloInstruction* add0 = builder.AddInstruction(
      HloInstruction::CreateBinary(bf16_shape, HloOpcode::kAdd, a, b));

  HloInstruction* add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_shape, HloOpcode::kAdd, add0, c));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_FALSE(Normalize(module.get()));

  EXPECT_EQ(computation->root_instruction(), add1);
  EXPECT_EQ(add0->shape().element_type(), BF16);
  EXPECT_EQ(add1->shape().element_type(), F32);
}

TEST_F(FloatNormalizationTest, ResolveIfUnsupportedBF16) {
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  a = f32[2,4] parameter(0)
  b = bf16[2,4] parameter(1)
  c = f32[2,4] parameter(2)
  mul0 = bf16[2,4] multiply(a, b)
  ROOT mul1 = bf16[2,4] multiply(mul0, c)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));

  EXPECT_TRUE(Normalize(module.get()));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
  // CHECK: ENTRY %main
  // CHECK: %[[b:.+]] = bf16{{.+}} parameter(1)
  // CHECK: %[[b_f32:.+]] = f32{{.+}} convert(%[[b]])
  // CHECK: %[[mul0:.+]] = f32{{.+}} multiply({{.+}}, %[[b_f32]])
  // CHECK: %[[mul0_bf16:.+]] = bf16{{.+}} convert(%[[mul0]])
  // CHECK: %[[mul0_f32:.+]] = f32{{.+}} convert(%[[mul0_bf16]])
  // CHECK: %[[mul1:.+]] = f32{{.+}} multiply(%[[mul0_f32]], {{.+}})
  // CHECK: ROOT {{.+}} = bf16{{.+}} convert(%[[mul1]])
  )"),
              IsOkAndHolds(true));
}

TEST_F(FloatNormalizationTest, ResolveIfUnsupportedBF16CalledComputation) {
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  arg.0 = f32[2,4] parameter(0)
  arg.1 = bf16[2,4] parameter(1)
  arg.2 = f32[2,4] parameter(2)
  ROOT call.0 = call(arg.0, arg.1, arg.2), to_apply={
    arg.0 = f32[2,4] parameter(0)
    arg.1 = bf16[2,4] parameter(1)
    arg.2 = f32[2,4] parameter(2)
    multiply.0 = bf16[2,4] multiply(arg.0, arg.1)
    ROOT multiply.1 = bf16[2,4] multiply(multiply.0, arg.2)
  }
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));

  EXPECT_TRUE(Normalize(module.get()));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
  // CHECK: %[[arg1:.+]] = bf16{{.+}} parameter(1)
  // CHECK: %[[arg1_f32:.+]] = f32{{.+}} convert(%[[arg1]])
  // CHECK: %[[mul0:.+]] = f32{{.+}} multiply({{.+}}, %[[arg1_f32]])
  // CHECK: %[[mul0_bf16:.+]] = bf16{{.+}} convert(%[[mul0]])
  // CHECK: %[[mul0_f32:.+]] = f32{{.+}} convert(%[[mul0_bf16]])
  // CHECK: %[[mul1:.+]] = f32{{.+}} multiply(%[[mul0_f32]], {{.+}})
  // CHECK: ROOT {{.+}} = bf16{{.+}} convert(%[[mul1]])
  // CHECK: ENTRY %main
  )"),
              IsOkAndHolds(true));
}

TEST_F(FloatNormalizationTest, ResolveIfUnsupportedBF16AsyncComputation) {
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  arg.0 = f32[2,4] parameter(0)
  arg.1 = bf16[2,4] parameter(1)
  arg.2 = f32[2,4] parameter(2)
  call-start.0 = ((f32[2,4], bf16[2,4], f32[2,4]), bf16[2,4], s32[])
    call-start(arg.0, arg.1, arg.2),
    to_apply={
      arg.0 = f32[2,4] parameter(0)
      arg.1 = bf16[2,4] parameter(1)
      arg.2 = f32[2,4] parameter(2)
      multiply.0 = bf16[2,4] multiply(arg.0, arg.1)
      ROOT multiply.1 = bf16[2,4] multiply(multiply.0, arg.2)
    }
  ROOT call-done.0 = bf16[2,4] call-done(call-start.0)
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));

  EXPECT_TRUE(Normalize(module.get()));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
  // CHECK: %[[arg1:.+]] = bf16{{.+}} parameter(1)
  // CHECK: %[[arg1_f32:.+]] = f32{{.+}} convert(%[[arg1]])
  // CHECK: %[[mul0:.+]] = f32{{.+}} multiply({{.+}}, %[[arg1_f32]])
  // CHECK: %[[mul0_bf16:.+]] = bf16{{.+}} convert(%[[mul0]])
  // CHECK: %[[mul0_f32:.+]] = f32{{.+}} convert(%[[mul0_bf16]])
  // CHECK: %[[mul1:.+]] = f32{{.+}} multiply(%[[mul0_f32]], {{.+}})
  // CHECK: ROOT {{.+}} = bf16{{.+}} convert(%[[mul1]])
  // CHECK: ENTRY %main
  )"),
              IsOkAndHolds(true));
}

TEST_F(FloatNormalizationTest, ResolveUnsupportedMixedPrecisionSubtraction) {
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  a = f32[2,4] parameter(0)
  b = bf16[2,4] parameter(1)
  c = f32[2,4] parameter(2)
  sub0 = bf16[2,4] subtract(a, b)
  ROOT sub1 = bf16[2,4] subtract(sub0, c)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));

  EXPECT_TRUE(Normalize(module.get()));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
  // CHECK: ENTRY %main
  // CHECK: %[[b:.+]] = bf16{{.+}} parameter(1)
  // CHECK: %[[b_f32:.+]] = f32{{.+}} convert(%[[b]])
  // CHECK: %[[sub0:.+]] = f32{{.+}} subtract({{.+}}, %[[b_f32]])
  // CHECK: %[[sub0_bf16:.+]] = bf16{{.+}} convert(%[[sub0]])
  // CHECK: %[[sub0_f32:.+]] = f32{{.+}} convert(%[[sub0_bf16]])
  // CHECK: %[[sub1:.+]] = f32{{.+}} subtract(%[[sub0_f32]], {{.+}})
  // CHECK: ROOT {{.+}} = bf16{{.+}} convert(%[[sub1]])
  )"),
              IsOkAndHolds(true));
}

TEST_F(FloatNormalizationTest, ResolveUnsupportedMixedPrecisionReduce) {
  Shape f32_input_shape = ShapeUtil::MakeShape(F32, {2, 4});
  Shape f32_output_shape = ShapeUtil::MakeShape(F32, {4});

  Shape bf16_scalar_shape = ShapeUtil::MakeShape(BF16, {});

  auto reduce_comp_builder = HloComputation::Builder("reduce_comp");
  auto reduce_comp_param0 = reduce_comp_builder.AddInstruction(
      HloInstruction::CreateParameter(0, bf16_scalar_shape, "param0"));
  auto reduce_comp_param1 = reduce_comp_builder.AddInstruction(
      HloInstruction::CreateParameter(1, bf16_scalar_shape, "param1"));
  reduce_comp_builder.AddInstruction(
      HloInstruction::CreateBinary(bf16_scalar_shape, HloOpcode::kAdd,
                                   reduce_comp_param0, reduce_comp_param1));

  auto module = CreateNewVerifiedModule();
  auto reduce_computation =
      module->AddEmbeddedComputation(reduce_comp_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  HloInstruction* input = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32_input_shape, "a"));
  HloInstruction* init = builder.AddInstruction(
      HloInstruction::CreateParameter(1, bf16_scalar_shape, "init"));
  HloInstruction* reduce = builder.AddInstruction(HloInstruction::CreateReduce(
      f32_output_shape, input, init, {0}, reduce_computation));

  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_TRUE(Normalize(module.get()));

  EXPECT_EQ(computation->root_instruction(), reduce);
  EXPECT_EQ(reduce->called_computations().size(), 1);
  EXPECT_EQ(reduce->called_computations()[0]->num_parameters(), 2);
  EXPECT_EQ(reduce->called_computations()[0]
                ->parameter_instruction(0)
                ->shape()
                .element_type(),
            F32);
  EXPECT_EQ(reduce->called_computations()[0]
                ->parameter_instruction(1)
                ->shape()
                .element_type(),
            F32);
  EXPECT_EQ(reduce->called_computations()[0]
                ->root_instruction()
                ->shape()
                .element_type(),
            F32);
  EXPECT_EQ(reduce->shape().element_type(), F32);
  EXPECT_EQ(reduce->operand(0), input);
  EXPECT_EQ(input->shape().element_type(), F32);
  EXPECT_EQ(reduce->operand(1)->opcode(), HloOpcode::kConvert);
  EXPECT_EQ(reduce->operand(1)->shape().element_type(), F32);
}

TEST_F(FloatNormalizationTest, ResolveMixedPrecisionTupleAllReduce) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder sum_builder("sum");
  auto x = sum_builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0, ShapeUtil::MakeShape(F32, {}), "x"));
  auto y = sum_builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/1, ShapeUtil::MakeShape(F32, {}), "y"));
  sum_builder.AddInstruction(HloInstruction::CreateBinary(
      ShapeUtil::MakeShape(F32, {}), HloOpcode::kAdd, x, y));
  HloComputation* reduction =
      module->AddEmbeddedComputation(sum_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  Shape f32_shape = ShapeUtil::MakeShape(F32, {2, 4});
  Shape bf16_shape = ShapeUtil::MakeShape(BF16, {2, 4});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32_shape, "a"));
  HloInstruction* b = builder.AddInstruction(
      HloInstruction::CreateParameter(1, bf16_shape, "b"));

  HloInstruction* crs = builder.AddInstruction(HloInstruction::CreateAllReduce(
      ShapeUtil::MakeTupleShape({f32_shape, bf16_shape}), {a, b}, reduction,
      std::make_shared<CollectiveDeviceList>(),
      /*constrain_layout=*/false,
      /*channel_id=*/std::nullopt,
      /*use_global_device_ids=*/false));
  builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(bf16_shape, crs, 1));

  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_TRUE(Normalize(module.get()));

  EXPECT_EQ(computation->root_instruction()->shape().element_type(), BF16);
  EXPECT_EQ(crs->operand(1)->shape().element_type(), F32);
  EXPECT_EQ(ShapeUtil::GetSubshape(crs->shape(), {1}).element_type(), F32);
}

TEST_F(FloatNormalizationTest, ResolveMixedPrecisionTupleAllToAllToBF16) {
  auto module = CreateNewVerifiedModule(TestName(), /*replica_count=*/2);

  auto builder = HloComputation::Builder(TestName());
  Shape f32_shape = ShapeUtil::MakeShape(F32, {2, 4});
  Shape bf16_shape = ShapeUtil::MakeShape(BF16, {2, 4});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32_shape, "a"));

  std::vector<ReplicaGroup> replica_groups(1);
  replica_groups[0].add_replica_ids(0);
  replica_groups[0].add_replica_ids(1);
  HloInstruction* a2a = builder.AddInstruction(HloInstruction::CreateAllToAll(
      ShapeUtil::MakeTupleShape({bf16_shape, bf16_shape}), {a, a},
      std::make_shared<CollectiveDeviceList>(replica_groups),
      /*constrain_layout=*/false, std::nullopt));
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_TRUE(Normalize(module.get()));

  EXPECT_EQ(computation->root_instruction(), a2a);
  EXPECT_EQ(ShapeUtil::GetSubshape(a2a->shape(), {0}).element_type(), BF16);
  EXPECT_EQ(ShapeUtil::GetSubshape(a2a->shape(), {1}).element_type(), BF16);
  EXPECT_EQ(a2a->operand(0)->opcode(), HloOpcode::kConvert);
  EXPECT_EQ(a2a->operand(0)->shape().element_type(), BF16);
  EXPECT_EQ(a2a->operand(1)->opcode(), HloOpcode::kConvert);
  EXPECT_EQ(a2a->operand(1)->shape().element_type(), BF16);
}

TEST_F(FloatNormalizationTest, ResolveMixedPrecisionTupleAllToAllToF32) {
  auto module = CreateNewVerifiedModule(TestName(), /*replica_count=*/2);

  auto builder = HloComputation::Builder(TestName());
  Shape f32_shape = ShapeUtil::MakeShape(F32, {2, 4});
  Shape bf16_shape = ShapeUtil::MakeShape(BF16, {2, 4});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32_shape, "a"));

  std::vector<ReplicaGroup> replica_groups(1);
  replica_groups[0].add_replica_ids(0);
  replica_groups[0].add_replica_ids(1);
  HloInstruction* a2a = builder.AddInstruction(HloInstruction::CreateAllToAll(
      ShapeUtil::MakeTupleShape({bf16_shape, f32_shape}), {a, a},
      std::make_shared<CollectiveDeviceList>(replica_groups),
      /*constrain_layout=*/false, std::nullopt));
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_TRUE(Normalize(module.get()));

  EXPECT_EQ(computation->root_instruction()->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(ShapeUtil::GetSubshape(a2a->shape(), {0}).element_type(), F32);
  EXPECT_EQ(ShapeUtil::GetSubshape(a2a->shape(), {1}).element_type(), F32);
  EXPECT_EQ(a2a->operand(0)->opcode(), HloOpcode::kParameter);
  EXPECT_EQ(a2a->operand(0)->shape().element_type(), F32);
  EXPECT_EQ(a2a->operand(1)->opcode(), HloOpcode::kParameter);
  EXPECT_EQ(a2a->operand(1)->shape().element_type(), F32);
}

TEST_F(FloatNormalizationTest, ResolveMixedPrecisionTupleSort) {
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  Shape f32_shape = ShapeUtil::MakeShape(F32, {1024});
  Shape bf16_shape = ShapeUtil::MakeShape(BF16, {1024});
  Shape s32_shape = ShapeUtil::MakeShape(BF16, {1024});

  HloInstruction* key = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32_shape, "key"));
  HloInstruction* value = builder.AddInstruction(
      HloInstruction::CreateParameter(1, s32_shape, "value"));

  TF_ASSERT_OK_AND_ASSIGN(
      auto* sort,
      MakeSortHlo(ShapeUtil::MakeTupleShape({bf16_shape, s32_shape}),
                  {key, value}, 0, /*is_stable=*/false, &builder,
                  module.get()));
  builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(bf16_shape, sort, 0));

  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_TRUE(Normalize(module.get()));

  EXPECT_EQ(computation->root_instruction()->shape().element_type(), BF16);
  EXPECT_EQ(sort->operand(0)->shape().element_type(), F32);
  EXPECT_EQ(ShapeUtil::GetSubshape(sort->shape(), {0}).element_type(), F32);
}

TEST_F(FloatNormalizationTest, ResolveMixedPrecisionTupleSortRoot) {
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  Shape f32_shape = ShapeUtil::MakeShape(F32, {1024});
  Shape bf16_shape = ShapeUtil::MakeShape(BF16, {1024});

  HloInstruction* key = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32_shape, "key"));
  HloInstruction* value = builder.AddInstruction(
      HloInstruction::CreateParameter(1, bf16_shape, "value"));

  TF_ASSERT_OK_AND_ASSIGN(
      auto* sort,
      MakeSortHlo(ShapeUtil::MakeTupleShape({bf16_shape, f32_shape}),
                  {key, value}, 0, /*is_stable=*/false, &builder,
                  module.get()));

  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_TRUE(Normalize(module.get()));

  EXPECT_EQ(sort->operand(0)->shape().element_type(), F32);
  EXPECT_EQ(ShapeUtil::GetSubshape(sort->shape(), {0}).element_type(), F32);
  EXPECT_NE(computation->root_instruction(), sort);
  EXPECT_EQ(computation->root_instruction()->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(sort->to_apply()->parameter_instruction(1)->shape().element_type(),
            F32);
  // Make sure that no convert to BF16 was added to the 'to_apply' comparison
  // computation.
  auto users = sort->to_apply()->parameter_instruction(1)->users();
  for (auto user : users) {
    EXPECT_NE(user->opcode(), HloOpcode::kConvert);
  }
}

// Tests that the normalization should not cause unsupported mixed precision due
// to resolving unsupported BF16 operand.
TEST_F(FloatNormalizationTest, DoNotAddUnsupportedMixedPrecision) {
  auto builder = HloComputation::Builder(TestName());
  Shape bf16_shape = ShapeUtil::MakeShape(BF16, {4, 4});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, bf16_shape, "a"));
  HloInstruction* b = builder.AddInstruction(
      HloInstruction::CreateParameter(1, bf16_shape, "b"));

  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);
  PrecisionConfig precision_config;
  precision_config.mutable_operand_precision()->Resize(
      2, PrecisionConfig::DEFAULT);
  HloInstruction* dot = builder.AddInstruction(
      HloInstruction::CreateDot(bf16_shape, a, b, dot_dnums, precision_config));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_TRUE(Normalize(module.get()));

  EXPECT_EQ(computation->root_instruction()->opcode(), HloOpcode::kConvert);
  EXPECT_EQ(dot->shape().element_type(), F32);
  EXPECT_EQ(dot->operand(0)->shape().element_type(), F32);
  EXPECT_EQ(dot->operand(0)->opcode(), HloOpcode::kConvert);
  EXPECT_EQ(dot->operand(1)->shape().element_type(), F32);
  EXPECT_EQ(dot->operand(1)->opcode(), HloOpcode::kConvert);
}

TEST_F(FloatNormalizationTest, DoNotChangeBitcastConvert) {
  auto builder = HloComputation::Builder(TestName());
  Shape u16_shape = ShapeUtil::MakeShape(U16, {4, 4});
  Shape bf16_shape = ShapeUtil::MakeShape(BF16, {4, 4});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, u16_shape, "a"));

  builder.AddInstruction(HloInstruction::CreateBitcastConvert(bf16_shape, a));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_FALSE(Normalize(module.get()));
  auto root = computation->root_instruction();

  EXPECT_EQ(root->opcode(), HloOpcode::kBitcastConvert);
  EXPECT_EQ(root->shape().element_type(), BF16);
  EXPECT_EQ(root->operand(0)->shape().element_type(), U16);
}

TEST_F(FloatNormalizationTest, DoNotChangeBitcast) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(R"(
m {
  a = s4[4,2]{1,0:E(4)} parameter(0)
  b = s8[4] bitcast(a)
})"));
  EXPECT_FALSE(Normalize(module.get(), S4));
}

TEST_P(FloatNormalizationExcessPrecisionTest,
       SubByteIntWraparoundPreservesNarrowingConvert) {
  for (absl::string_view op_line :
       {"res = s4[16] multiply(p0, p0)", "res = s4[16] abs(p0)",
        "res = s4[16] iota(), iota_dimension=0"}) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> s4_mod,
        ParseAndReturnVerifiedModule(absl::Substitute(
            "HloModule m\nENTRY main {\np0 = s4[16] parameter(0)\n$0\n"
            "ROOT c = s8[16] convert(res)\n}\n",
            op_line)));
    EXPECT_TRUE(Normalize(s4_mod.get(), S4, S8));
    EXPECT_THAT(s4_mod->entry_computation()->root_instruction(),
                GmockMatch(m::Convert(m::Convert(m::Op().WithShape(S8, {16}))
                                          .WithShape(S4, {16}))
                               .WithShape(S8, {16})));
  }
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> u4_mod,
      ParseAndReturnVerifiedModule(
          "HloModule m\nENTRY main {\np0 = u4[4] parameter(0)\n"
          "inv = u4[4] not(p0)\nROOT out = (u8[4], u4[4]) tuple(u8[4]"
          " convert(inv), inv)\n}\n"));
  EXPECT_TRUE(Normalize(u4_mod.get(), U4, U8));
  EXPECT_THAT(
      u4_mod->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(
          m::Convert(m::Convert(m::Not().WithShape(U8, {4})).WithShape(U4, {4}))
              .WithShape(U8, {4}),
          m::Convert(m::Not().WithShape(U8, {4})).WithShape(U4, {4}))));
}

TEST_P(FloatNormalizationExcessPrecisionTest,
       SubByteIntDataMovementElidesNarrowingConvert) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(
          "HloModule m\nENTRY main {\nx = s8[4,8] parameter(0)\n"
          "w = s4[4,8] parameter(1)\nwt = s4[8,4] transpose(w),"
          " dimensions={1,0}\nwt_s8 = s8[8,4] convert(wt)\n"
          "ROOT d = s8[4,4] dot(x, wt_s8), lhs_contracting_dims={1},"
          " rhs_contracting_dims={0}\n}\n"));
  EXPECT_TRUE(Normalize(module.get(), S4, S8));
  auto expected_rhs =
      m::Transpose(m::Convert(m::Parameter(1)).WithShape(S8, {4, 8}))
          .WithShape(S8, {8, 4});
  const HloInstruction* root = module->entry_computation()->root_instruction();
  if (GetParam()) {
    EXPECT_THAT(root, GmockMatch(m::Dot(m::Parameter(0), expected_rhs)));
  } else {
    EXPECT_THAT(root,
                GmockMatch(m::Dot(
                    m::Parameter(0),
                    m::Convert(m::Convert(expected_rhs).WithShape(S4, {8, 4}))
                        .WithShape(S8, {8, 4}))));
  }
}

TEST_P(FloatNormalizationF8Test, ResolveIfUnsupportedF8) {
  PrimitiveType f8_type = GetParam();
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  a = f16[2,4] parameter(0)
  b = $0[2,4] parameter(1)
  c = f16[2,4] parameter(2)
  mul0 = $0[2,4] multiply(a, b)
  ROOT mul1 = $0[2,4] multiply(mul0, c)
}
)";
  absl::string_view f8_type_name =
      xla::primitive_util::LowercasePrimitiveTypeName(f8_type);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(absl::Substitute(kHlo, f8_type_name)));

  EXPECT_TRUE(Normalize(module.get(), f8_type, F16));
  absl::string_view kCheck = R"(
  // CHECK: ENTRY %main
  // CHECK: %[[b:.+]] = $0{{.+}} parameter(1)
  // CHECK: %[[b_f16:.+]] = f16{{.+}} convert(%[[b]])
  // CHECK: %[[mul0:.+]] = f16{{.+}} multiply({{.+}}, %[[b_f16]])
  // CHECK: %[[mul0_f8:.+]] = $0{{.+}} convert(%[[mul0]])
  // CHECK: %[[mul0_f16:.+]] = f16{{.+}} convert(%[[mul0_f8]])
  // CHECK: %[[mul1:.+]] = f16{{.+}} multiply(%[[mul0_f16]], {{.+}})
  // CHECK: ROOT {{.+}} = $0{{.+}} convert(%[[mul1]])
  )";
  EXPECT_THAT(
      RunFileCheck(module->ToString(), absl::Substitute(kCheck, f8_type_name)),
      IsOkAndHolds(true));
}

class FloatNormalizationNoComputeSupportTest : public FloatNormalizationTest {
 protected:
  bool Normalize(HloModule* module, PrimitiveType low_precision_type = BF16,
                 PrimitiveType high_precision_type = F32) {
    TestFloatNoComputeSupport float_support(low_precision_type,
                                            high_precision_type);
    FloatNormalization normalization(&float_support);

    absl::StatusOr<bool> result = normalization.Run(module);
    EXPECT_IS_OK(result.status());

    HloVerifier verifier(/*layout_sensitive=*/false,
                         /*allow_mixed_precision=*/true);
    EXPECT_IS_OK(verifier.Run(module).status());

    return result.value();
  }
};

TEST_F(FloatNormalizationNoComputeSupportTest,
       NoNormalizationForToApplyMultiOutputAllReduce) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder sum_builder("sum");
  auto x = sum_builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0, ShapeUtil::MakeShape(BF16, {}), "x"));
  auto y = sum_builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/1, ShapeUtil::MakeShape(BF16, {}), "y"));
  sum_builder.AddInstruction(HloInstruction::CreateBinary(
      ShapeUtil::MakeShape(BF16, {}), HloOpcode::kAdd, x, y));
  HloComputation* reduction =
      module->AddEmbeddedComputation(sum_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  Shape bf16_shape_a = ShapeUtil::MakeShape(BF16, {2, 4});
  Shape bf16_shape_b = ShapeUtil::MakeShape(BF16, {16, 16});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, bf16_shape_a, "a"));
  HloInstruction* b = builder.AddInstruction(
      HloInstruction::CreateParameter(1, bf16_shape_b, "b"));

  HloInstruction* crs = builder.AddInstruction(HloInstruction::CreateAllReduce(
      ShapeUtil::MakeTupleShape({bf16_shape_a, bf16_shape_b}), {a, b},
      reduction, std::make_shared<CollectiveDeviceList>(),
      /*constrain_layout=*/false,
      /*channel_id=*/std::nullopt,
      /*use_global_device_ids=*/false));
  builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(bf16_shape_b, crs, 1));

  auto computation = module->AddEntryComputation(builder.Build());
  // Since we skip processing to_apply region, nothing should change in the
  // original HLO.
  EXPECT_FALSE(Normalize(module.get()));
  EXPECT_EQ(computation->root_instruction()->shape().element_type(), BF16);
  EXPECT_EQ(crs->operand(1)->shape().element_type(), BF16);
  EXPECT_EQ(crs->to_apply()->root_instruction()->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(ShapeUtil::GetSubshape(crs->shape(), {1}).element_type(), BF16);
}

TEST_F(FloatNormalizationNoComputeSupportTest,
       NormalizationClonesSharedApplyAllReduceAndReduce) {
  absl::string_view kHlo = R"(
HloModule main

%sum {
  %x = bf16[] parameter(0)
  %y = bf16[] parameter(1)
  ROOT %add = bf16[] add(%x, %y)
}

ENTRY %main {
  %a = bf16[2,4] parameter(0)
  %all-reduce = bf16[2,4] all-reduce(%a), replica_groups={}, to_apply=%sum
  %b = bf16[2,4,2] parameter(1)
  %init = bf16[] parameter(2)
  %reduce = bf16[2,4] reduce(%b, %init), dimensions={2}, to_apply=%sum
  ROOT %add = bf16[2,4] add(%all-reduce, %reduce)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  EXPECT_TRUE(Normalize(module.get()));

  // Verify that the shared computation was cloned, the all-reduce instruction
  // got the unchanged bf16 add, while the reduction was promoted to f32
  // together with its called computation.
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
  // CHECK: %[[allreduce_comp:.+]] ({{.*}}) -> bf16{{.*}} {
  // CHECK: ROOT {{.+}} = bf16{{.+}} add({{.+}}, {{.+}})
  // CHECK: %[[reduce_comp:.+]] ({{.*}}) -> f32{{.*}} {
  // CHECK: %[[add:.+]] = f32{{.+}} add({{.+}})
  // CHECK: %[[add_bf16:.+]] = bf16{{.+}} convert(%[[add]])
  // CHECK: ROOT {{.+}} = f32{{.+}} convert(%[[add_bf16]])
  // CHECK: ENTRY %main
  // CHECK: %[[allreduce:.+]] = bf16{{.+}} all-reduce({{.+}})
  // CHECK-SAME: to_apply=%[[allreduce_comp]]
  // CHECK: %[[reduce:.+]] = f32{{.+}} reduce({{.+}}, {{.+}})
  // CHECK-SAME: to_apply=%[[reduce_comp]]
  )"),
              IsOkAndHolds(true));
}

TEST_F(FloatNormalizationNoComputeSupportTest,
       NoNormalizationForToApplyAllReduce) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder sum_builder("sum");
  auto x = sum_builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0, ShapeUtil::MakeShape(BF16, {}), "x"));
  auto y = sum_builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/1, ShapeUtil::MakeShape(BF16, {}), "y"));
  sum_builder.AddInstruction(HloInstruction::CreateBinary(
      ShapeUtil::MakeShape(BF16, {}), HloOpcode::kAdd, x, y));
  HloComputation* reduction =
      module->AddEmbeddedComputation(sum_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  Shape bf16_shape_a = ShapeUtil::MakeShape(BF16, {2, 4});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, bf16_shape_a, "a"));

  HloInstruction* crs = builder.AddInstruction(HloInstruction::CreateAllReduce(
      bf16_shape_a, {a}, reduction, std::make_shared<CollectiveDeviceList>(),
      /*constrain_layout=*/false,
      /*channel_id=*/std::nullopt,
      /*use_global_device_ids=*/false));

  auto computation = module->AddEntryComputation(builder.Build());
  // Since we skip processing to_apply region, nothing should change in the
  // original HLO.
  EXPECT_FALSE(Normalize(module.get()));
  EXPECT_EQ(computation->root_instruction()->shape().element_type(), BF16);
  EXPECT_EQ(crs->operand(0)->shape().element_type(), BF16);
  EXPECT_EQ(crs->to_apply()->root_instruction()->opcode(), HloOpcode::kAdd);
}

TEST_F(FloatNormalizationNoComputeSupportTest,
       NoNormalizationForToApplyReduceScatter) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder sum_builder("sum");
  auto x = sum_builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0, ShapeUtil::MakeShape(BF16, {}), "x"));
  auto y = sum_builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/1, ShapeUtil::MakeShape(BF16, {}), "y"));
  sum_builder.AddInstruction(HloInstruction::CreateBinary(
      ShapeUtil::MakeShape(BF16, {}), HloOpcode::kAdd, x, y));
  HloComputation* reduction =
      module->AddEmbeddedComputation(sum_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  Shape bf16_shape_a = ShapeUtil::MakeShape(BF16, {2, 4});
  Shape bf16_shape_scattered = ShapeUtil::MakeShape(BF16, {1, 4});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, bf16_shape_a, "a"));

  HloInstruction* crs =
      builder.AddInstruction(HloInstruction::CreateReduceScatter(
          bf16_shape_scattered, {a}, reduction,
          std::make_shared<CollectiveDeviceList>(),
          /*constrain_layout=*/false,
          /*channel_id=*/std::nullopt,
          /*use_global_device_ids=*/false, /*scatter_dimension*/ 0));

  auto computation = module->AddEntryComputation(builder.Build());
  // Since we skip processing to_apply region, nothing should change in the
  // original HLO.
  EXPECT_FALSE(Normalize(module.get()));
  EXPECT_EQ(computation->root_instruction()->shape().element_type(), BF16);
  EXPECT_EQ(crs->operand(0)->shape().element_type(), BF16);
  EXPECT_EQ(crs->to_apply()->root_instruction()->opcode(), HloOpcode::kAdd);
}

TEST_F(FloatNormalizationTest, ConvertBeforeTuple) {
  auto builder = HloComputation::Builder(TestName());
  Shape bf16_shape = ShapeUtil::MakeShape(BF16, {2, 4});
  Shape f32_shape = ShapeUtil::MakeShape(F32, {2, 4});

  HloInstruction* a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, bf16_shape, "a"));
  HloInstruction* b = builder.AddInstruction(
      HloInstruction::CreateParameter(1, bf16_shape, "b"));

  HloInstruction* add = builder.AddInstruction(
      HloInstruction::CreateBinary(bf16_shape, HloOpcode::kMultiply, a, b));

  HloInstruction* convert =
      builder.AddInstruction(HloInstruction::CreateConvert(f32_shape, add));

  builder.AddInstruction(HloInstruction::CreateVariadic(
      ShapeUtil::MakeTupleShape({f32_shape, bf16_shape}), HloOpcode::kTuple,
      {convert, add}));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_TRUE(Normalize(module.get(), BF16));

  EXPECT_EQ(computation->root_instruction()->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(computation->root_instruction()->operand(0)->shape().element_type(),
            F32);
  EXPECT_EQ(
      computation->root_instruction()->shape().tuple_shapes(0).element_type(),
      F32);
}

TEST_F(FloatNormalizationTest, KeepEntryInputOutputAlias) {
  const std::string hlo_text = R"(
    HloModule m,
      input_output_alias={ {}: (1, {}, must-alias) },
      entry_computation_layout={(bf16[1,64], bf16[1,64])->bf16[1,64]}

    ENTRY e {
      arg_0 = bf16[1,64] parameter(0)
      output_param = bf16[1,64] parameter(1)
      constant = bf16[] constant(2)
      broadcast = bf16[1,64] broadcast(constant), dimensions={}
      ROOT multiply = bf16[1,64] multiply(arg_0, broadcast)
    })";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_text));

  EXPECT_TRUE(Normalize(module.get(), BF16));

  HloInputOutputAliasConfig& alias_config = module->input_output_alias_config();
  ASSERT_FALSE(alias_config.ParameterHasAlias(0, {}));
  ASSERT_TRUE(alias_config.ParameterHasAlias(1, {}));
  ASSERT_TRUE(alias_config.OutputHasAlias({}));
  EXPECT_EQ(alias_config.GetAliasedParameter({})->parameter_number, 1);
  EXPECT_EQ(alias_config.GetAliasedParameter({})->kind,
            HloInputOutputAliasConfig::AliasKind::kMustAlias);
}

TEST_P(FloatNormalizationExcessPrecisionTest, BF16DotTuple) {
  const std::string hlo_text = R"(
    HloModule dot_with_convert

    ENTRY main {
      Arg_0 = bf16[2,2]{1,0} parameter(0)
      dot = bf16[2,2]{1,0} dot(Arg_0, Arg_0), lhs_contracting_dims={1},
                                              rhs_contracting_dims={0}
      convert = f32[2,2]{1,0} convert(dot)
      ROOT tuple = (f32[2,2]{1,0}, bf16[2,2]{1,0}) tuple(convert, dot)
    })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_text));

  EXPECT_TRUE(Normalize(module.get(), BF16));

  bool allow_excess_precision = GetParam();
  if (allow_excess_precision) {
    EXPECT_THAT(module->entry_computation()->root_instruction(),
                GmockMatch(m::Tuple(m::Dot(), m::Convert())));
  } else {
    EXPECT_THAT(
        module->entry_computation()->root_instruction(),
        GmockMatch(m::Tuple(m::Convert(m::Convert(m::Dot())), m::Convert())));
  }
}

TEST_P(FloatNormalizationF8Test, IdentityReducePrecisionNotNormalized) {
  PrimitiveType f8_type = GetParam();
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  a = $0[2,4] parameter(0)
  ROOT rp = $0[2,4] reduce-precision(a), exponent_bits=$1, mantissa_bits=$2
}
)";
  absl::string_view f8_type_name =
      xla::primitive_util::LowercasePrimitiveTypeName(f8_type);
  int exponent_bits = xla::primitive_util::ExponentWidth(f8_type);
  int mantissa_bits = xla::primitive_util::SignificandWidth(f8_type) - 1;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(absl::Substitute(
                           kHlo, f8_type_name, exponent_bits, mantissa_bits)));

  EXPECT_FALSE(Normalize(module.get(), f8_type, F16));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kReducePrecision);
  EXPECT_EQ(
      module->entry_computation()->root_instruction()->shape().element_type(),
      f8_type);
}

TEST_P(FloatNormalizationF8Test, NonIdentityReducePrecisionNormalized) {
  PrimitiveType f8_type = GetParam();
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  a = $0[2,4] parameter(0)
  ROOT rp = $0[2,4] reduce-precision(a), exponent_bits=1, mantissa_bits=1
}
)";
  absl::string_view f8_type_name =
      xla::primitive_util::LowercasePrimitiveTypeName(f8_type);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(absl::Substitute(kHlo, f8_type_name)));

  EXPECT_TRUE(Normalize(module.get(), f8_type, F16));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kConvert);
  EXPECT_EQ(module->entry_computation()
                ->root_instruction()
                ->operand(0)
                ->shape()
                .element_type(),
            F16);
}

TEST_P(FloatNormalizationExcessPrecisionTest,
       IdentityReducePrecisionPreventsExcessPrecision) {
  constexpr absl::string_view kHlo = R"(
    HloModule reduce_precision_excess_precision

    ENTRY main {
      p0 = f8e4m3fn[2,4] parameter(0)
      mul = f8e4m3fn[2,4] multiply(p0, p0)
      rp = f8e4m3fn[2,4] reduce-precision(mul), exponent_bits=4, mantissa_bits=3
      ROOT out = f16[2,4] convert(rp)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  EXPECT_TRUE(Normalize(module.get(), F8E4M3FN, F16));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Convert(m::ReducePrecision(m::Convert(m::Multiply()))
                                .WithShape(F8E4M3FN, {2, 4}))));
}

TEST_P(FloatNormalizationExcessPrecisionTest,
       F8MultiplyFollowedByF32ConvertSkipsNarrowingConvert) {
  constexpr absl::string_view kHlo = R"(
    HloModule f8_to_f32_excess_precision

    ENTRY main {
      p0 = f8e4m3fn[2,4] parameter(0)
      mul = f8e4m3fn[2,4] multiply(p0, p0)
      ROOT out = f32[2,4] convert(mul)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  EXPECT_TRUE(Normalize(module.get(), F8E4M3FN, F16));
  const bool allow_excess_precision = GetParam();
  if (allow_excess_precision) {
    EXPECT_THAT(module->entry_computation()->root_instruction(),
                GmockMatch(m::Convert(m::Multiply().WithShape(F16, {2, 4}))
                               .WithShape(F32, {2, 4})));
  } else {
    EXPECT_THAT(
        module->entry_computation()->root_instruction(),
        GmockMatch(m::Convert(m::Convert(m::Multiply().WithShape(F16, {2, 4}))
                                  .WithShape(F8E4M3FN, {2, 4}))
                       .WithShape(F32, {2, 4})));
  }
}

TEST_F(FloatNormalizationTest, S4PopulationCountNotNormalized) {
  constexpr absl::string_view kHlo = R"(
    HloModule s4_popcnt

    ENTRY main {
      p0 = s4[4] parameter(0)
      ROOT out = s4[4] popcnt(p0)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  FloatSupport s4_support(S4, S8);
  FloatNormalization normalization(&s4_support);
  EXPECT_THAT(normalization.Run(module.get()), IsOkAndHolds(false));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kPopulationCount);
  EXPECT_EQ(
      module->entry_computation()->root_instruction()->shape().element_type(),
      S4);
}

TEST_F(FloatNormalizationTest, ConvertCalledComputationsDeterministicOrder) {
  constexpr absl::string_view kHlo = R"(
    HloModule select_and_scatter_normalization

    ge_select {
      lhs = bf16[] parameter(0)
      rhs = bf16[] parameter(1)
      diff = bf16[] subtract(lhs, rhs)
      diff_f32 = f32[] convert(diff)
      zero = f32[] constant(0)
      ROOT cmp = pred[] compare(diff_f32, zero), direction=GE
    }

    add_scatter {
      lhs = bf16[] parameter(0)
      rhs = bf16[] parameter(1)
      ROOT add = bf16[] add(lhs, rhs)
    }

    ENTRY main {
      operand = bf16[4] parameter(0)
      source = bf16[2] parameter(1)
      init = bf16[] parameter(2)
      ROOT sas = bf16[4] select-and-scatter(operand, source, init),
          window={size=2 stride=2}, select=ge_select, scatter=add_scatter
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_TRUE(Normalize(module.get(), BF16, F32));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kConvert);
  const HloInstruction* sas = root->operand(0);
  ASSERT_EQ(sas->opcode(), HloOpcode::kSelectAndScatter);

  const HloComputation* select_comp = sas->select();
  const HloComputation* scatter_comp = sas->scatter();
  EXPECT_EQ(select_comp->name(), "ge_select.clone");
  EXPECT_EQ(scatter_comp->name(), "add_scatter.clone");

  // Converts are inserted into ge_select.clone before add_scatter.clone in
  // called_computations() order, producing deterministic uniquified names.
  ASSERT_EQ(select_comp->parameter_instruction(0)->user_count(), 1);
  ASSERT_EQ(select_comp->parameter_instruction(1)->user_count(), 1);
  EXPECT_EQ(select_comp->parameter_instruction(0)->users()[0]->name(),
            "convert.4");
  EXPECT_EQ(select_comp->parameter_instruction(1)->users()[0]->name(),
            "convert.5");
  EXPECT_EQ(scatter_comp->root_instruction()->name(), "convert.6");
  ASSERT_EQ(scatter_comp->parameter_instruction(0)->user_count(), 1);
  ASSERT_EQ(scatter_comp->parameter_instruction(1)->user_count(), 1);
  EXPECT_EQ(scatter_comp->parameter_instruction(0)->users()[0]->name(),
            "convert.7");
  EXPECT_EQ(scatter_comp->parameter_instruction(1)->users()[0]->name(),
            "convert.8");
}

TEST_F(FloatNormalizationTest, SkipsBlockQuantizedConvolution) {
  constexpr absl::string_view kHlo = R"(
    HloModule block_quant_conv
    %scale_fn (amax: bf16[]) -> bf16[] {
      %amax = bf16[] parameter(0)
      %two = bf16[] constant(2.0)
      ROOT %scaled = bf16[] multiply(%amax, %two)
    }
    ENTRY main {
      p0 = bf16[16,256] parameter(0)
      p1 = f8e4m3fn[256,16] parameter(1)
      %mapped = bf16[16,256] map(p0), dimensions={0,1}, to_apply=%scale_fn
      %conv = f32[16,16] convolution(p0, p1),
        dim_labels=bf_io->bf,
        block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
      ROOT %out = (f32[16,16], bf16[16,256]) tuple(%conv, %mapped)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  FloatSupport bf16_support(BF16, F32);
  FloatNormalization normalization(&bf16_support);
  ASSERT_OK(normalization.Run(module.get()).status());
  const HloInstruction* conv =
      module->entry_computation()->GetInstructionWithName("conv");
  ASSERT_NE(conv, nullptr);
  EXPECT_EQ(conv->operand(0)->shape().element_type(), BF16);
  const HloComputation* conv_scale_fn = conv->called_computations()[0];
  EXPECT_EQ(conv_scale_fn->parameter_instruction(0)->shape().element_type(),
            BF16);
  EXPECT_EQ(conv_scale_fn->root_instruction()->shape().element_type(), BF16);
  EXPECT_EQ(conv_scale_fn->root_instruction()->opcode(), HloOpcode::kMultiply);
  EXPECT_OK(verifier().Run(module.get()).status());
}
}  // namespace
}  // namespace xla
