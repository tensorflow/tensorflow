/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/copy_fusion.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/literal_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace m = ::xla::match;

class CopyFusionTest : public HloHardwareIndependentTestBase {
 public:
  CopyFusionTest()
      : device_description_(TestGpuDeviceInfo::RTXA6000DeviceInfo()),
        cf_(device_description_) {}
  const stream_executor::DeviceDescription device_description_;
  CopyFusion cf_;

  // Helper function to create a fusion with a specified number of operands.
  // Returns true if the fusion was successful, false otherwise.
  bool CreateFusionAndRunCopyFusion(int64_t num_operands) {
    auto module = CreateNewVerifiedModule();
    Shape unit_shape = ShapeUtil::MakeShape(F32, {});

    HloComputation::Builder fusion_builder("fusion");
    HloInstruction* sum = fusion_builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0)));
    for (int i = 0; i < num_operands; ++i) {
      HloInstruction* param =
          fusion_builder.AddInstruction(HloInstruction::CreateParameter(
              i, unit_shape, absl::StrFormat("param%d", i)));
      sum = fusion_builder.AddInstruction(HloInstruction::CreateBinary(
          unit_shape, HloOpcode::kAdd, sum, param));
    }
    HloComputation* fusion_computation =
        module->AddEmbeddedComputation(fusion_builder.Build());

    // Create an entry computation that calls the fusion and then makes a copy.
    HloComputation::Builder entry_builder(TestName());
    std::vector<HloInstruction*> entry_params;
    for (int i = 0; i < num_operands; ++i) {
      entry_params.push_back(
          entry_builder.AddInstruction(HloInstruction::CreateParameter(
              i, unit_shape, absl::StrFormat("param%d", i))));
    }
    HloInstruction* fusion =
        entry_builder.AddInstruction(HloInstruction::CreateFusion(
            unit_shape, HloInstruction::FusionKind::kLoop, entry_params,
            fusion_computation));
    entry_builder.AddInstruction(
        HloInstruction::CreateUnary(fusion->shape(), HloOpcode::kCopy, fusion));
    module->AddEntryComputation(entry_builder.Build());

    return cf_.Run(module.get()).value();
  }

  // Helper function to create a fusion with a specified number of copies.
  bool CreateFusionWithNumCopies(int64_t num_copies) {
    auto module = CreateNewVerifiedModule();
    Shape shape = ShapeUtil::MakeShape(F32, {16, 32});

    HloComputation::Builder fusion_builder("fusion");
    HloInstruction* param = fusion_builder.AddInstruction(
        HloInstruction::CreateParameter(0, shape, "param"));
    fusion_builder.AddInstruction(
        HloInstruction::CreateUnary(shape, HloOpcode::kNegate, param));
    HloComputation* fusion_computation =
        module->AddEmbeddedComputation(fusion_builder.Build());

    // Create an entry computation that calls the fusion and then makes copies.
    HloComputation::Builder entry_builder(TestName());
    HloInstruction* param0 = entry_builder.AddInstruction(
        HloInstruction::CreateParameter(0, shape, "param0"));
    HloInstruction* fusion = entry_builder.AddInstruction(
        HloInstruction::CreateFusion(shape, HloInstruction::FusionKind::kLoop,
                                     {param0}, fusion_computation));

    std::vector<HloInstruction*> copies;
    for (int i = 0; i < num_copies; ++i) {
      copies.push_back(entry_builder.AddInstruction(
          HloInstruction::CreateUnary(shape, HloOpcode::kCopy, fusion)));
    }

    entry_builder.AddInstruction(HloInstruction::CreateTuple(copies));
    module->AddEntryComputation(entry_builder.Build());

    return cf_.Run(module.get()).value();
  }
};

const char kModulePrefix[] = R"(
    HloModule test_module

    scalar_add_computation {
      scalar_lhs.0 = f32[] parameter(0)
      scalar_rhs.0 = f32[] parameter(1)
      ROOT add.0 = f32[] add(scalar_lhs.0, scalar_rhs.0)
    }
    scalar_mul_computation {
      scalar_lhs.1 = f32[] parameter(0)
      scalar_rhs.1 = f32[] parameter(1)
      ROOT mul.1 = f32[] multiply(scalar_lhs.1, scalar_rhs.1)
    })";

TEST_F(CopyFusionTest, CopyFusionTransposeOfBroadcastedConstantTwoCopies) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      two = f32[] constant(2.0)
      broadcast = f32[16,32]{1,0} broadcast(two), dimensions={}
      s.1 = f32[16,32]{1,0} sqrt(broadcast)
      ROOT c.1 = f32[32,16]{1,0} transpose(s.1), dimensions={1,0}
    }

    ENTRY main {
      fusion = f32[32,16]{1,0} fusion(), kind=kInput, calls=fused_computation
      copy.1 = f32[32,16]{1,0} copy(fusion)
      copy.2 = f32[32,16]{1,0} copy(fusion)
      ROOT t = (f32[32,16]{1,0}, f32[32,16]{1,0}) tuple(copy.2, copy.1)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                        m::GetTupleElement())));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::Transpose(), m::Copy(), m::Copy())));
}

TEST_F(CopyFusionTest, CopyFusionTransposeOfBroadcastedTwoCopiesWithSharding) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      two = f32[] constant(2.0)
      broadcast = f32[16,32]{1,0} broadcast(two), dimensions={}
      s.1 = f32[16,32]{1,0} sqrt(broadcast)
      ROOT c.1 = f32[32,16]{1,0} transpose(s.1), dimensions={1,0}
    }

    ENTRY main {
      fusion = f32[32,16]{1,0} fusion(), kind=kInput, calls=fused_computation, sharding={replicated}
      copy.1 = f32[32,16]{1,0} copy(fusion)
      copy.2 = f32[32,16]{1,0} copy(fusion)
      ROOT t = (f32[32,16]{1,0}, f32[32,16]{1,0}) tuple(copy.2, copy.1)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root,
              GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                  m::GetTupleElement(m::Fusion(&fusion)))));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::Transpose(), m::Copy(), m::Copy())));
  EXPECT_FALSE(fusion->has_sharding());
}

TEST_F(CopyFusionTest, CopyFusionTransposeTwoCopies) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      param_0.1 = f32[16,32]{1,0} parameter(0)
      s.1 = f32[16,32]{1,0} sqrt(param_0.1)
      ROOT c.1 = f32[32,16]{1,0} transpose(s.1), dimensions={1,0}
    }

    ENTRY main {
      p = f32[16,32]{1,0} parameter(0)
      fusion = f32[32,16]{1,0} fusion(p), kind=kInput, calls=fused_computation
      copy.1 = f32[32,16]{1,0} copy(fusion)
      copy.2 = f32[32,16]{1,0} copy(fusion)
      ROOT t = (f32[32,16]{1,0}, f32[32,16]{1,0}) tuple(copy.2, copy.1)
    })"))
                    .value();
  ASSERT_FALSE(cf_.Run(module.get()).value());
}

TEST_F(CopyFusionTest, CopyFusionNegateAndTwoCopies) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p1.1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1.1, p1.1)
      ROOT neg = f32[128,512,28,28]{3,2,1,0} negate(mul)
    }

    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      fusion = f32[128,512,28,28]{3,2,1,0} fusion(p0), kind=kInput, calls=fused_computation
      copy.1 = f32[128,512,28,28]{3,2,1,0} copy(fusion)
      copy.2 = f32[128,512,28,28]{3,2,1,0} copy(fusion)
      ROOT root = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) tuple(copy.1, copy.2)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                        m::GetTupleElement())));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::Negate(), m::Copy(), m::Copy())));
}

TEST_F(CopyFusionTest, CopyFusionShouldNotRunWithReduce) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p1.1 = f32[128,512,28,28]{3,2,1,0} parameter(1)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1.1, p1.1)
      const.1 = f32[] parameter(0)
      ROOT reduce.1 = f32[512]{0} reduce(mul, const.1), dimensions={0,2,3}, to_apply=scalar_add_computation
    }

    ENTRY entry {
      p0 = f32[] parameter(0)
      p1 = f32[128,512,28,28]{3,2,1,0} parameter(1)
      fusion = f32[512] fusion(p0, p1), kind=kInput, calls=fused_computation
      copy.1 = f32[512]{0} copy(fusion)
      copy.2 = f32[512]{0} copy(fusion)
      ROOT root = (f32[512]{0}, f32[512]{0}) tuple(copy.1, copy.2)
    })"))
                    .value();
  ASSERT_FALSE(cf_.Run(module.get()).value());
}

TEST_F(CopyFusionTest, CopyFusionShouldRunWithUncopiedReduce) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      two = f32[] constant(2.0)
      broadcast = f32[128,512,28,28]{3,2,1,0} broadcast(two)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(broadcast, broadcast)
      const = f32[] constant(0.0)
      reduce = f32[512]{0} reduce(mul, const), dimensions={0,2,3}, to_apply=scalar_add_computation
      ROOT tuple = (f32[128,512,28,28]{3,2,1,0}, f32[512]{0}) tuple(mul, reduce)
    }

    ENTRY entry {
      fusion = (f32[128,512,28,28]{3,2,1,0}, f32[512]) fusion(), kind=kInput, calls=fused_computation
      gte = f32[128,512,28,28]{3,2,1,0} get-tuple-element(fusion), index=0
      gte.2 = f32[512]{0} get-tuple-element(fusion), index=1
      copy.1 = f32[128,512,28,28]{3,2,1,0} copy(gte)
      ROOT root = (f32[128,512,28,28]{3,2,1,0}, f32[512]{0}) tuple(copy.1, gte.2)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                        m::GetTupleElement())));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::Multiply(), m::Reduce(), m::Copy())));
}

TEST_F(CopyFusionTest, CopyFusionShouldNotFuseForSliceMultioutputFusion) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1, p1)
      slice1 = f32[128,100,28,28]{3,2,1,0} slice(mul), slice={[0:128],[0:100],[0:28],[0:28]}
      slice2 = f32[128,200,28,28]{3,2,1,0} slice(mul), slice={[0:128],[50:250],[0:28],[0:28]}
      ROOT tuple = (f32[128,100,28,28]{3,2,1,0}, f32[128,200,28,28]{3,2,1,0}) tuple(slice1, slice2)
    }

    ENTRY entry {
      p1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      ROOT fusion = (f32[128,100,28,28]{3,2,1,0}, f32[128,200,28,28]{3,2,1,0}) fusion(p1), kind=kInput, calls=fused_computation
    })"))
                    .value();
  ASSERT_FALSE(cf_.Run(module.get()).value());
}

TEST_F(CopyFusionTest, CopyFusionShouldNotRunWithScatter) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[50,49,48,47,46]{4,3,2,1,0} parameter(0)
      scatter_indices = s64[10,9,8,7,5]{4,3,2,1,0} parameter(1)
      updates = f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} parameter(2)
      input_tensor = f32[50,49,48,47,46]{4,3,2,1,0} negate(p0)
      ROOT %scatter = f32[50,49,48,47,46]{4,3,2,1,0} scatter(input_tensor, scatter_indices, updates), update_window_dims={4,5,6,7,8}, inserted_window_dims={}, scatter_dims_to_operand_dims={0,1,2,3,4}, index_vector_dim=4, to_apply=scalar_add_computation
}

    ENTRY entry {
      param.0 = f32[50,49,48,47,46]{4,3,2,1,0} parameter(0)
      param.1 = s64[10,9,8,7,5]{4,3,2,1,0} parameter(1)
      param.2 = f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} parameter(2)
      fusion = f32[50,49,48,47,46]{4,3,2,1,0} fusion(param.0, param.1, param.2), kind=kInput, calls=fused_computation
      ROOT copy = f32[50,49,48,47,46]{4,3,2,1,0} copy(fusion)
    })"))
                    .value();
  ASSERT_FALSE(cf_.Run(module.get()).value());
}

TEST_F(CopyFusionTest, CopyFusionShouldNotRunOutsideEntryComputation) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
fused_computation.549 {
  param_0.8511 = bf16[15,1,2,2048,48,128]{3,5,4,2,1,0} parameter(0)
  bitcast.52601 = bf16[15,1,2,48,128,2048]{5,4,3,2,1,0} bitcast(param_0.8511)
  slice = bf16[15,1,2,48,128,1]{5,4,3,2,1,0} slice(bitcast.52601), slice={[0:15:1], [0:1:1], [0:2:1], [0:48:1], [0:128:1], [0:1:1]}
  bitcast = bf16[15,1,2,48,128]{4,3,2,1,0} bitcast(slice)
  ROOT broadcast = bf16[15,1,2,48,128,2048]{5,4,3,2,1,0} broadcast(bitcast), dimensions={0,1,2,3,4}
}

condition {
  constant_6915 = s32[] constant(15)
  param.218 = (bf16[15,1,2,2048,48,128]{3,5,4,2,1,0}, s32[]) parameter(0)
  get-tuple-element.3714 = s32[] get-tuple-element(param.218), index=1
  ROOT compare.1738 = pred[] compare(get-tuple-element.3714, constant_6915), direction=LT
}

body {
  tuple_param = (bf16[15,1,2,2048,48,128]{3,5,4,2,1,0}, s32[]) parameter(0)
  param_0 = bf16[15,1,2,2048,48,128]{3,5,4,2,1,0} get-tuple-element(tuple_param), index=0
  param_1 = s32[] get-tuple-element(tuple_param), index=1
  fusion.549 = bf16[15,1,2,48,128,2048]{5,4,3,2,1,0} fusion(param_0), kind=kLoop, calls=fused_computation.549
  bitcast = bf16[15,1,2,2048,48,128]{3,5,4,2,1,0} bitcast(fusion.549)
  copy = bf16[15,1,2,2048,48,128]{3,5,4,2,1,0} copy(bitcast)
  constant_one = s32[] constant(1)
  add = s32[] add(param_1, constant_one), control-predecessors={fusion.549}
  ROOT tuple = (bf16[15,1,2,2048,48,128]{3,5,4,2,1,0}, s32[]) tuple(copy, add)
}

ENTRY main {
  param_0 = bf16[15,1,2,2048,48,128]{3,5,4,2,1,0} parameter(0)
  zero = s32[] constant(0)
  copy.0 = bf16[15,1,2,2048,48,128]{3,5,4,2,1,0} copy(param_0)
  copy.1 = s32[] copy(zero)
  tuple = tuple(copy.0, copy.1)
  ROOT while = (bf16[15,1,2,2048,48,128]{3,5,4,2,1,0}, s32[]) while(tuple), condition=condition, body=body, backend_config="{\"known_trip_count\":{\"n\":\"15\"}}"
})"))
                    .value();
  ASSERT_FALSE(cf_.Run(module.get()).value());
}

TEST_F(CopyFusionTest, CopyFusionShouldNotRunWithDynamicUpdateSliceInplace) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p.0 = f16[50,96,1024]{2,1,0} parameter(0)
      p.1 = f16[1,96,1024]{2,1,0} parameter(1)
      c.0 = s32[3]{0} constant({0, 0, 0})
      ROOT %dynamic-update-slice = f16[50,96,1024]{2,1,0} dynamic-update-slice(p.0, p.1, c.0)
    }

    ENTRY entry {
      p0 = f16[50,96,1024]{2,1,0} parameter(0)
      p1 = f16[1,96,1024]{2,1,0} parameter(1)
      fusion = f16[50,96,1024]{2,1,0} fusion(p0, p1), kind=kInput, calls=fused_computation
      copy.1 = f16[50,96,1024]{2,1,0} copy(fusion)
      copy.2 = f16[50,96,1024]{2,1,0} copy(fusion)
      ROOT root = (f16[50,96,1024]{2,1,0}, f16[50,96,1024]{2,1,0}) tuple(copy.1, copy.2)
    })"))
                    .value();
  ASSERT_FALSE(cf_.Run(module.get()).value());
}

TEST_F(CopyFusionTest, CopyFusionWithDynamicUpdateSliceNotInplace) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      one = f32[] constant(1.0)
      zero = f32[] constant(0.0)
      p.0 = f16[50,96,1024]{2,1,0} broadcast(one), dimensions={}
      p.1 = f16[1,96,1024]{2,1,0} broadcast(zero), dimensions={}
      c.0 = s32[3]{0} constant({0, 0, 0})
      dynamic-update-slice = f16[50,96,1024]{2,1,0} dynamic-update-slice(p.0, p.1, c.0)
      neg = f16[50,96,1024]{2,1,0} negate(dynamic-update-slice)
      ROOT tuple = (f16[50,96,1024]{2,1,0}, f16[50,96,1024]{2,1,0}) tuple(dynamic-update-slice, neg)
    }

    ENTRY entry {
      fusion = (f16[50,96,1024]{2,1,0}, f16[50,96,1024]{2,1,0}) fusion(), kind=kInput, calls=fused_computation
      gte.0 = f16[50,96,1024]{2,1,0} get-tuple-element(fusion), index=0
      gte.1 = f16[50,96,1024]{2,1,0} get-tuple-element(fusion), index=1
      bitcast = f16[1,50,96,1024]{3,2,1,0} bitcast(gte.0)
      copy = f16[1,50,96,1024]{3,2,1,0} copy(bitcast)
      ROOT root = (f16[1,50,96,1024]{3,2,1,0}, f16[50,96,1024]{2,1,0}) tuple(copy, gte.1)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(
                        m::Bitcast(m::GetTupleElement(m::Fusion(&fusion))),
                        m::GetTupleElement())));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::DynamicUpdateSlice(), m::Negate(),
                                  m::Copy(m::DynamicUpdateSlice()))));
}

TEST_F(CopyFusionTest, CopyFusionTransposeAndThreeCopies) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      two = f32[] constant(2.0)
      param_0.1 = f32[16,32]{1,0} broadcast(two), dimensions={}
      s.1 = f32[16,32]{1,0} sqrt(param_0.1)
      ROOT c.1 = f32[32,16]{1,0} transpose(s.1), dimensions={1,0}
    }

    ENTRY entry {
      fusion = f32[32,16]{1,0} fusion(), kind=kInput, calls=fused_computation
      copy.1 = f32[32,16]{1,0} copy(fusion)
      copy.2 = f32[32,16]{1,0} copy(fusion)
      copy.3 = f32[32,16]{1,0} copy(fusion)
      ROOT root = (f32[32,16]{1,0}, f32[32,16]{1,0}, f32[32,16]{1,0}) tuple(copy.1, copy.2, copy.3)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root,
              GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                  m::GetTupleElement(), m::GetTupleElement())));
  EXPECT_THAT(
      fusion->fused_expression_root(),
      GmockMatch(m::Tuple(m::Transpose(), m::Copy(), m::Copy(), m::Copy())));
}

TEST_F(CopyFusionTest, CopyFusionRunWithOnlyOneCopy) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p1.1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1.1, p1.1)
      ROOT neg = f32[128,512,28,28]{3,2,1,0} negate(mul)
    }

    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      fusion = f32[128,512,28,28]{3,2,1,0} fusion(p0), kind=kInput, calls=fused_computation
      ROOT copy.1 = f32[128,512,28,28]{3,2,1,0} copy(fusion)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::GetTupleElement(m::Fusion(&fusion))));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::Negate(), m::Copy())));
}

TEST_F(CopyFusionTest, CopyFusionNegateAndTwoCopiesAndTransposeCopy) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p1.1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1.1, p1.1)
      ROOT neg = f32[128,512,28,28]{3,2,1,0} negate(mul)
    }

    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      fusion = f32[128,512,28,28]{3,2,1,0} fusion(p0), kind=kInput, calls=fused_computation
      copy.1 = f32[128,512,28,28]{3,2,1,0} copy(fusion)
      transpose = f32[128,512,28,28]{2,3,0,1} copy(fusion)
      bitcast = f32[512,128,28,28]{3,2,1,0} bitcast(transpose)
      copy.2 = f32[128,512,28,28]{3,2,1,0} copy(fusion)
      ROOT root = (f32[128,512,28,28]{3,2,1,0}, f32[512,128,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) tuple(copy.1, bitcast, copy.2)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                        m::Bitcast(), m::GetTupleElement())));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::Negate(), m::Copy(), m::Copy())));
}

TEST_F(CopyFusionTest, CopyFusionRunWithOnlyOneNonTransposeCopy) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p1.1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1.1, p1.1)
      ROOT neg = f32[128,512,28,28]{3,2,1,0} negate(mul)
    }

    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      fusion = f32[128,512,28,28]{3,2,1,0} fusion(p0), kind=kInput, calls=fused_computation
      copy.1 = f32[128,512,28,28]{3,2,1,0} copy(fusion)
      transpose.1 = f32[128,512,28,28]{2,3,0,1} copy(fusion)
      bitcast.1 = f32[512,128,28,28]{3,2,1,0} bitcast(transpose.1)
      transpose.2 = f32[128,512,28,28]{2,3,0,1} copy(fusion)
      bitcast.2 = f32[512,128,28,28]{3,2,1,0} bitcast(transpose.2)
      ROOT root = (f32[128,512,28,28]{3,2,1,0}, f32[512,128,28,28]{3,2,1,0}, f32[512,128,28,28]{3,2,1,0}) tuple(copy.1, bitcast.1, bitcast.2)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                        m::Bitcast(), m::Bitcast())));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::Negate(), m::Copy())));
}

TEST_F(CopyFusionTest, CopyFusionSkipTupleCopies) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p1.1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1.1, p1.1)
      neg.1 = f32[128,512,28,28]{3,2,1,0} negate(mul)
      neg.2 = f32[128,512,28,28]{3,2,1,0} negate(mul)
      ROOT tuple = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) tuple(neg.1, neg.2)
    }

    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      fusion = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) fusion(p0), kind=kInput, calls=fused_computation
      copy.1 = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) copy(fusion)
      copy.2 = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) copy(fusion)
      ROOT root = ((f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}),(f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0})) tuple(copy.1, copy.2)
    })"))
                    .value();
  ASSERT_FALSE(cf_.Run(module.get()).value());
}

TEST_F(CopyFusionTest, CopyFusionTupleAndGetTuple) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p1.1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1.1, p1.1)
      neg.1 = f32[128,512,28,28]{3,2,1,0} negate(mul)
      neg.2 = f32[128,512,28,28]{3,2,1,0} negate(mul)
      ROOT tuple = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) tuple(neg.1, neg.2)
    }

    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      fusion = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) fusion(p0), kind=kInput, calls=fused_computation
      gte.1 = f32[128,512,28,28]{3,2,1,0} get-tuple-element(fusion), index=0
      gte.2 = f32[128,512,28,28]{3,2,1,0} get-tuple-element(fusion), index=1
      copy.1 = f32[128,512,28,28]{3,2,1,0} copy(gte.1)
      copy.2 = f32[128,512,28,28]{3,2,1,0} copy(gte.2)
      ROOT root = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) tuple(copy.1, copy.2)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                        m::GetTupleElement())));
  EXPECT_THAT(
      fusion->fused_expression_root(),
      GmockMatch(m::Tuple(m::Negate(), m::Negate(), m::Copy(), m::Copy())));
}

TEST_F(CopyFusionTest, CopyFusionShouldSkipCustomFusions) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      param_0 = f32[128,512]{1,0} parameter(0)
      mul = f32[128,512]{1,0} multiply(param_0, param_0)
      ROOT neg = f32[128,512]{1,0} negate(mul)
    }

    ENTRY entry {
      p0 = f32[128,512]{1,0} parameter(0)
      fusion = f32[128,512]{1,0} fusion(p0), kind=kCustom, calls=fused_computation
      ROOT copy = f32[128,512]{1,0} copy(fusion)
    })"))
                    .value();
  EXPECT_FALSE(cf_.Run(module.get()).value());
}

TEST_F(CopyFusionTest, CopyFusionWithFusionReturningTupleAndOtherUser) {
  auto module = ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p1.1 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      mul = f32[128,512,28,28]{3,2,1,0} multiply(p1.1, p1.1)
      neg.1 = f32[128,512,28,28]{3,2,1,0} negate(mul)
      neg.2 = f32[128,512,28,28]{3,2,1,0} negate(mul)
      ROOT tuple = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) tuple(neg.1, neg.2)
    }

    ENTRY entry {
      p0 = f32[128,512,28,28]{3,2,1,0} parameter(0)
      fusion = (f32[128,512,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) fusion(p0), kind=kInput, calls=fused_computation
      gte.1 = f32[128,512,28,28]{3,2,1,0} get-tuple-element(fusion), index=0
      gte.2 = f32[128,512,28,28]{3,2,1,0} get-tuple-element(fusion), index=1
      copy.1 = f32[128,512,28,28]{3,2,1,0} copy(gte.1)
      copy.2 = f32[128,512,28,28]{3,2,1,0} copy(gte.2)
      transpose = f32[128,512,28,28]{2,3,0,1} copy(gte.1)
      bitcast = f32[512,128,28,28]{3,2,1,0} bitcast(transpose)
      ROOT root = (f32[128,512,28,28]{3,2,1,0}, f32[512,128,28,28]{3,2,1,0}, f32[128,512,28,28]{3,2,1,0}) tuple(copy.1, bitcast, copy.2)
    })"))
                    .value();
  ASSERT_TRUE(cf_.Run(module.get()).value());
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(
                        m::GetTupleElement(m::Fusion(&fusion)),
                        m::Bitcast(m::Copy(m::GetTupleElement(m::Fusion()))),
                        m::GetTupleElement(m::Fusion()))));
  EXPECT_THAT(
      fusion->fused_expression_root(),
      GmockMatch(m::Tuple(m::Negate(), m::Negate(), m::Copy(), m::Copy())));
}

TEST_F(CopyFusionTest, FusionFitsInBudget) {
  const int64_t max_operands = MaxOperandsAndOutputsPerFusion();
  EXPECT_TRUE(CreateFusionAndRunCopyFusion(max_operands - 2));
}

TEST_F(CopyFusionTest, FusionExceedsBudget) {
  const int64_t max_operands = MaxOperandsAndOutputsPerFusion();
  EXPECT_FALSE(CreateFusionAndRunCopyFusion(max_operands - 1));
}

TEST_F(CopyFusionTest, CopyFusionWithFewerThanMaxCopies) {
  const int64_t max_copies = MaxOperandsAndOutputsPerFusion() - 1;
  EXPECT_TRUE(CreateFusionWithNumCopies(max_copies));
}

TEST_F(CopyFusionTest, CopyFusionWithMoreThanMaxCopies) {
  const int64_t max_copies = MaxOperandsAndOutputsPerFusion();
  EXPECT_FALSE(CreateFusionWithNumCopies(max_copies));
}

TEST_F(CopyFusionTest, PropagateOriginalValue) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      two = f32[] constant(2.0)
      broadcast = f32[16,32]{1,0} broadcast(two), dimensions={}
      s.1 = f32[16,32]{1,0} sqrt(broadcast)
      ROOT c.1 = f32[32,16]{1,0} transpose(s.1), dimensions={1,0}, origin={{"transpose"}}
    }

    ENTRY main {
      fusion = f32[32,16]{1,0} fusion(), kind=kInput, calls=fused_computation, origin={{"transpose"}}
      copy.1 = f32[32,16]{1,0} copy(fusion)
      copy.2 = f32[32,16]{1,0} copy(fusion)
      ROOT t = (f32[32,16]{1,0}, f32[32,16]{1,0}) tuple(copy.2, copy.1)
    })")));

  ASSERT_OK_AND_ASSIGN(auto changed, cf_.Run(module.get()));
  ASSERT_TRUE(changed);
  const HloInstruction* fusion =
      *module->entry_computation()->instructions().begin();

  EXPECT_TRUE(fusion != nullptr);
  EXPECT_EQ(fusion->original_value()->ToString(), R"(({"transpose"}, {}, {}))");
}

TEST_F(CopyFusionTest, CopyFusionBitcastConvertSameBitwidthIsFused) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    ENTRY main {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=fused_computation
      bitcast = s32[16,32]{1,0} bitcast(fusion)
      copy = s32[16,32]{1,0} copy(bitcast)
      ROOT t = (f32[16,32]{1,0}, s32[16,32]{1,0}) tuple(fusion, copy)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(
      root, GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                m::Bitcast(m::GetTupleElement(m::Fusion())))));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::Negate(), m::Copy(m::Negate()))));
}

TEST_F(CopyFusionTest, CopyFusionBitcastClearsIncompatibleShardingOnFusedCopy) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    ENTRY main {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=fused_computation
      bitcast = f32[512]{0} bitcast(fusion)
      copy = f32[512]{0} copy(bitcast), sharding={devices=[2]<=[2]}
      ROOT t = (f32[16,32]{1,0}, f32[512]{0}) tuple(fusion, copy)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root,
              GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                  m::Bitcast(m::GetTupleElement(m::Fusion()))
                                      .WithSharding("{devices=[2]<=[2]}"))));
  const HloInstruction* fused_copy = nullptr;
  ASSERT_THAT(
      fusion->fused_expression_root(),
      GmockMatch(m::Tuple(m::Negate(), m::Copy(&fused_copy, m::Negate()))));
  EXPECT_FALSE(fused_copy->has_sharding());
}

TEST_F(CopyFusionTest, CopyFusionShardedBitcastPropagatesCopySharding) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    ENTRY main {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=fused_computation
      bitcast.1 = f32[512]{0} bitcast(fusion), sharding={replicated}
      copy.1 = f32[512]{0} copy(bitcast.1), sharding={devices=[2]<=[2]}
      bitcast.2 = f32[512]{0} bitcast(fusion), sharding={replicated}
      copy.2 = f32[512]{0} copy(bitcast.2)
      ROOT t = (f32[512]{0}, f32[512]{0}) tuple(copy.1, copy.2)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* sharded_bitcast = nullptr;
  const HloInstruction* unsharded_bitcast = nullptr;
  ASSERT_THAT(
      root,
      GmockMatch(m::Tuple(
          m::Bitcast(&sharded_bitcast, m::GetTupleElement(m::Fusion())),
          m::Bitcast(&unsharded_bitcast, m::GetTupleElement(m::Fusion())))));
  EXPECT_FALSE(unsharded_bitcast->has_sharding());
  ASSERT_TRUE(sharded_bitcast->has_sharding());
  EXPECT_EQ(sharded_bitcast->sharding().ToString(), "{devices=[2]<=[2]}");
}

TEST_F(CopyFusionTest, CopyFusionSkipsBitcastWithControlDependency) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    ENTRY main {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=fused_computation
      bitcast = s32[16,32]{1,0} bitcast(fusion), control-predecessors={p0}
      copy = s32[16,32]{1,0} copy(bitcast)
      ROOT t = (f32[16,32]{1,0}, s32[16,32]{1,0}) tuple(fusion, copy)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CopyFusionTest, CopyFusionSkipsRootBitcast) {
  set_verifier_layout_sensitive(true);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        absl::StrCat(kModulePrefix, R"hlo(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    ENTRY main {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=fused_computation
      ROOT bitcast = s32[16,32]{1,0} bitcast(fusion)
      copy = s32[16,32]{1,0} copy(bitcast)
    })hlo")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CopyFusionTest, CopyFusionBitcastConvertDifferentBitwidthIsNotFused) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    ENTRY main {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=fused_computation
      bitcast = s8[16,32,4]{2,1,0} bitcast(fusion)
      copy = s8[16,32,4]{2,1,0} copy(bitcast)
      ROOT t = (f32[16,32]{1,0}, s8[16,32,4]{2,1,0}) tuple(fusion, copy)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CopyFusionTest, CopyFusionSkipsMofWithWholeTupleUser) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      neg.0 = f32[16,32]{1,0} negate(p0)
      neg.1 = f32[16,32]{1,0} negate(neg.0)
      ROOT tuple = (f32[16,32]{1,0}, f32[16,32]{1,0}) tuple(neg.0, neg.1)
    }

    ENTRY entry {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = (f32[16,32]{1,0}, f32[16,32]{1,0}) fusion(p0), kind=kLoop, calls=fused_computation
      gte.0 = f32[16,32]{1,0} get-tuple-element(fusion), index=0
      copy.0 = f32[16,32]{1,0} copy(gte.0)
      ROOT root = ((f32[16,32]{1,0}, f32[16,32]{1,0}), f32[16,32]{1,0}) tuple(fusion, copy.0)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CopyFusionTest, CopyFusionSkipsRootFusion) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    ENTRY entry {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT fusion = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=fused_computation
      copy = f32[16,32]{1,0} copy(fusion)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CopyFusionTest, CopyFusionSkipsFusionWithOutputToOperandAliasing) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    ENTRY entry {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = f32[16,32]{1,0} fusion(p0), kind=kLoop, output_to_operand_aliasing={{}: (0, {})}, calls=fused_computation
      copy = f32[16,32]{1,0} copy(fusion)
      ROOT root = (f32[16,32]{1,0}, f32[16,32]{1,0}) tuple(fusion, copy)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CopyFusionTest, CopyFusionSkipsNonMofTupleFusion) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      ROOT p0 = (f32[16,32]{1,0}, f32[16,32]{1,0}) parameter(0)
    }

    ENTRY entry {
      p0 = (f32[16,32]{1,0}, f32[16,32]{1,0}) parameter(0)
      fusion = (f32[16,32]{1,0}, f32[16,32]{1,0}) fusion(p0), kind=kLoop, calls=fused_computation
      gte = f32[16,32]{1,0} get-tuple-element(fusion), index=0
      ROOT copy = f32[16,32]{1,0} copy(gte)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CopyFusionTest, CopyFusionSharedBitcastWithCopyAndOtherUser) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    ENTRY main {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=fused_computation
      bitcast = s32[512]{0} bitcast(fusion)
      copy.0 = s32[512]{0} copy(bitcast)
      copy.1 = s32[512]{0} copy(bitcast)
      ROOT t = (s32[512]{0}, s32[512]{0}, s32[512]{0}) tuple(bitcast, copy.0, copy.1)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_TRUE(changed);
  SCOPED_TRACE(module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(
                        m::Bitcast(m::GetTupleElement(m::Fusion(&fusion), 0)),
                        m::Bitcast(m::GetTupleElement(m::Fusion(), 1)),
                        m::Bitcast(m::GetTupleElement(m::Fusion(), 2)))));
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Tuple(m::Negate(), m::Copy(m::Negate()),
                                  m::Copy(m::Negate()))));
}

TEST_F(CopyFusionTest, CopyFusionSkipsGteWithControlDependency) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(absl::StrCat(kModulePrefix, R"(
    fused_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      neg.0 = f32[16,32]{1,0} negate(p0)
      neg.1 = f32[16,32]{1,0} negate(neg.0)
      ROOT tuple = (f32[16,32]{1,0}, f32[16,32]{1,0}) tuple(neg.0, neg.1)
    }

    ENTRY main {
      p0 = f32[16,32]{1,0} parameter(0)
      fusion = (f32[16,32]{1,0}, f32[16,32]{1,0}) fusion(p0), kind=kLoop, calls=fused_computation
      gte.0 = f32[16,32]{1,0} get-tuple-element(fusion), index=0, control-predecessors={p0}
      copy.0 = f32[16,32]{1,0} copy(gte.0)
      gte.1 = f32[16,32]{1,0} get-tuple-element(fusion), index=1
      ROOT t = (f32[16,32]{1,0}, f32[16,32]{1,0}) tuple(copy.0, gte.1)
    })")));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CopyFusionTest, CopyFusionInsideThreadBlockSpecialized) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        absl::StrCat(kModulePrefix, R"hlo(
    nested_single {
      p0 = f32[16,32]{1,0} parameter(0)
      ROOT neg = f32[16,32]{1,0} negate(p0)
    }

    nested_mof {
      p0 = f32[16,32]{1,0} parameter(0)
      n0 = f32[16,32]{1,0} negate(p0)
      a0 = f32[16,32]{1,0} abs(p0)
      ROOT t = (f32[16,32]{1,0}, f32[16,32]{1,0}) tuple(n0, a0)
    }

    nested_reduce {
      p0 = f32[16,64]{1,0} parameter(0)
      z = f32[] constant(0.0)
      ROOT red = f32[16]{0} reduce(p0, z), dimensions={1},
        to_apply=scalar_add_computation
    }

    horizontal_fusion_computation {
      p0 = f32[16,32]{1,0} parameter(0)
      p1 = f32[16,64]{1,0} parameter(1)
      f0 = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=nested_single
      f1 = (f32[16,32]{1,0}, f32[16,32]{1,0}) fusion(p0), kind=kLoop, calls=nested_mof
      f1_0 = f32[16,32]{1,0} get-tuple-element(f1), index=0
      f1_1 = f32[16,32]{1,0} get-tuple-element(f1), index=1
      f2 = f32[16]{0} fusion(p1), kind=kInput, calls=nested_reduce
      ROOT out = (f32[16,32]{1,0}, f32[16,32]{1,0}, f32[16,32]{1,0}, f32[16]{0})
          tuple(f0, f1_0, f1_1, f2)
    }

    ENTRY main {
      p0 = f32[16,32]{1,0} parameter(0)
      p1 = f32[16,64]{1,0} parameter(1)
      hf = (f32[16,32]{1,0}, f32[16,32]{1,0}, f32[16,32]{1,0}, f32[16]{0})
          fusion(p0, p1), kind=kCustom, calls=horizontal_fusion_computation,
          backend_config={"fusion_backend_config":{"kind":"__thread_block_specialized"}}
      g0 = f32[16,32]{1,0} get-tuple-element(hf), index=0
      g1 = f32[16,32]{1,0} get-tuple-element(hf), index=1
      g2 = f32[16,32]{1,0} get-tuple-element(hf), index=2
      g3 = f32[16]{0} get-tuple-element(hf), index=3
      bc0 = s32[512]{0} bitcast(g0)
      c0 = s32[512]{0} copy(bc0), sharding={devices=[2]<=[2]}
      c1 = f32[16,32]{1,0} copy(g1)
      c2 = f32[16,32]{1,0} copy(g2)
      c3 = f32[16]{0} copy(g3)
      ROOT out = (s32[512]{0}, f32[16,32]{1,0}, f32[16,32]{1,0}, f32[16]{0})
          tuple(c0, c1, c2, c3)
    })hlo")));

  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_TRUE(changed);
  SCOPED_TRACE(module->ToString());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* hf = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(
                        m::Bitcast(m::GetTupleElement(m::Fusion(&hf), 4))
                            .WithSharding("{devices=[2]<=[2]}"),
                        m::GetTupleElement(m::Fusion(), 5),
                        m::GetTupleElement(m::Fusion(), 6),
                        m::Copy(m::GetTupleElement(m::Fusion(), 3)))));
  EXPECT_EQ(hf->shape().tuple_shapes_size(), 7);
  const HloInstruction* nested0 = nullptr;
  const HloInstruction* nested1 = nullptr;
  ASSERT_THAT(
      hf->fused_expression_root(),
      GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&nested0), 0),
                          m::GetTupleElement(m::Fusion(&nested1), 0),
                          m::GetTupleElement(m::Fusion(), 1), m::Fusion(),
                          m::GetTupleElement(m::Fusion(), 1),
                          m::GetTupleElement(m::Fusion(), 2),
                          m::GetTupleElement(m::Fusion(), 3))));
  const HloInstruction* fused_copy = nullptr;
  ASSERT_THAT(
      nested0->fused_expression_root(),
      GmockMatch(m::Tuple(m::Negate(), m::Copy(&fused_copy, m::Negate()))));
  EXPECT_FALSE(fused_copy->has_sharding());
  EXPECT_THAT(nested1->fused_expression_root(),
              GmockMatch(m::Tuple(m::Negate(), m::Abs(), m::Copy(m::Negate()),
                                  m::Copy(m::Abs()))));
}

TEST_F(CopyFusionTest,
       CopyFusionInsideThreadBlockSpecializedPerNestedLimitIgnoresOuterLimit) {
  // Three nested fusions inside one TBS horizontal fusion:
  // - f0 has 60 copies (1 + 60 = 61 <= 96): folded.
  // - f1 has 60 copies (1 + 60 = 61 <= 96): folded (outer reaches 123 > 96!).
  // - f2 has MaxOperandsAndOutputsPerFusion() copies (1 + 96 = 97 > 96):
  //   skipped.
  const int64_t per_nested_ok = 60;
  const int64_t per_nested_over = MaxOperandsAndOutputsPerFusion();
  ASSERT_GT(2 * (per_nested_ok + 1), MaxOperandsAndOutputsPerFusion());

  auto module = CreateNewVerifiedModule();
  Shape shape = ShapeUtil::MakeShape(F32, {16, 32});

  auto make_bcast_comp = [&](const std::string& name, float val) {
    HloComputation::Builder b(name);
    HloInstruction* c = b.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(val)));
    b.AddInstruction(HloInstruction::CreateBroadcast(shape, c, {}));
    return module->AddEmbeddedComputation(b.Build());
  };

  HloComputation* c0 = make_bcast_comp("nested_0", 0.0f);
  HloComputation* c1 = make_bcast_comp("nested_1", 1.0f);
  HloComputation* c2 = make_bcast_comp("nested_2", 2.0f);

  HloComputation::Builder outer_b("horizontal_fusion_computation");
  HloInstruction* nf0 = outer_b.AddInstruction(HloInstruction::CreateFusion(
      shape, HloInstruction::FusionKind::kLoop, {}, c0));
  HloInstruction* nf1 = outer_b.AddInstruction(HloInstruction::CreateFusion(
      shape, HloInstruction::FusionKind::kLoop, {}, c1));
  HloInstruction* nf2 = outer_b.AddInstruction(HloInstruction::CreateFusion(
      shape, HloInstruction::FusionKind::kLoop, {}, c2));
  HloInstruction* outer_tuple =
      outer_b.AddInstruction(HloInstruction::CreateTuple({nf0, nf1, nf2}));
  HloComputation* outer_comp =
      module->AddEmbeddedComputation(outer_b.Build(outer_tuple));

  HloComputation::Builder entry_b("main");
  HloInstruction* hf = entry_b.AddInstruction(HloInstruction::CreateFusion(
      outer_tuple->shape(), HloInstruction::FusionKind::kCustom, {},
      outer_comp));
  GpuBackendConfig gpu_config;
  gpu_config.mutable_fusion_backend_config()->set_kind(
      kThreadBlockSpecializedFusionKind);
  ASSERT_OK(hf->set_backend_config(gpu_config));

  HloInstruction* g0 =
      entry_b.AddInstruction(HloInstruction::CreateGetTupleElement(hf, 0));
  HloInstruction* g1 =
      entry_b.AddInstruction(HloInstruction::CreateGetTupleElement(hf, 1));
  HloInstruction* g2 =
      entry_b.AddInstruction(HloInstruction::CreateGetTupleElement(hf, 2));

  std::vector<HloInstruction*> root_elems;
  for (int64_t i = 0; i < per_nested_ok; ++i) {
    root_elems.push_back(entry_b.AddInstruction(
        HloInstruction::CreateUnary(shape, HloOpcode::kCopy, g0)));
  }
  for (int64_t i = 0; i < per_nested_ok; ++i) {
    root_elems.push_back(entry_b.AddInstruction(
        HloInstruction::CreateUnary(shape, HloOpcode::kCopy, g1)));
  }
  for (int64_t i = 0; i < per_nested_over; ++i) {
    root_elems.push_back(entry_b.AddInstruction(
        HloInstruction::CreateUnary(shape, HloOpcode::kCopy, g2)));
  }
  entry_b.AddInstruction(HloInstruction::CreateTuple(root_elems));
  module->AddEntryComputation(entry_b.Build());

  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_TRUE(changed);
  // Outer fusion now has 3 original + 60 (f0) + 60 (f1) = 123 outputs (> 96).
  EXPECT_EQ(hf->shape().tuple_shapes_size(), 3 + 2 * per_nested_ok);
  int64_t remaining_copies = 0;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kCopy) {
      ++remaining_copies;
    }
  }
  EXPECT_EQ(remaining_copies, per_nested_over);
}

TEST_F(
    CopyFusionTest,
    CopyFusionInsideThreadBlockSpecializedPropagatesOriginalValueAndSharding) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m

nested_0 {
  p0 = f32[16,32]{1,0} parameter(0)
  ROOT neg = f32[16,32]{1,0} negate(p0), origin={{"neg"}}
}

nested_1 {
  p0 = f32[8,32]{1,0} parameter(0)
  ROOT exp = f32[8,32]{1,0} exponential(p0), origin={{"exp"}}
}

horizontal_fusion_computation {
  p0 = f32[16,32]{1,0} parameter(0)
  p1 = f32[8,32]{1,0} parameter(1)
  f0 = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=nested_0,
    sharding={replicated}, origin={{"neg"}}
  f1 = f32[8,32]{1,0} fusion(p1), kind=kLoop, calls=nested_1, origin={{"exp"}}
  ROOT out = (f32[16,32]{1,0}, f32[8,32]{1,0}) tuple(f0, f1),
    origin={({"neg"}, {"exp"})}
}

ENTRY main {
  p0 = f32[16,32]{1,0} parameter(0)
  p1 = f32[8,32]{1,0} parameter(1)
  hf = (f32[16,32]{1,0}, f32[8,32]{1,0}) fusion(p0, p1), kind=kCustom,
    calls=horizontal_fusion_computation, sharding={{replicated}, {replicated}},
    origin={({"neg"}, {"exp"})},
    backend_config={"fusion_backend_config":{"kind":"__thread_block_specialized"}}
  g0 = f32[16,32]{1,0} get-tuple-element(hf), index=0
  g1 = f32[8,32]{1,0} get-tuple-element(hf), index=1
  c0 = f32[16,32]{1,0} copy(g0)
  ROOT out = (f32[16,32]{1,0}, f32[8,32]{1,0}) tuple(c0, g1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_TRUE(changed);
  SCOPED_TRACE(module->ToString());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* hf = root->operand(0)->operand(0);
  EXPECT_FALSE(hf->has_sharding());
  ASSERT_NE(hf->original_value(), nullptr);
  EXPECT_EQ(hf->original_value()->ToString(), R"(({"neg"}, {"exp"}, {}))");
  const HloInstruction* nested0 =
      hf->fused_expression_root()->operand(0)->operand(0);
  EXPECT_FALSE(nested0->has_sharding());
  ASSERT_NE(nested0->original_value(), nullptr);
  EXPECT_EQ(nested0->original_value()->ToString(), R"(({"neg"}, {}))");
}

TEST_F(CopyFusionTest, CopyFusionSkipsPhasedBlockClusterCustomFusion) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m

phase_0 {
  p0 = f32[16,32]{1,0} parameter(0)
  ROOT neg = f32[16,32]{1,0} negate(p0)
}

phase_1 {
  p0 = f32[16,32]{1,0} parameter(0)
  ROOT exp = f32[16,32]{1,0} exponential(p0)
}

phased_comp {
  p0 = f32[16,32]{1,0} parameter(0)
  f0 = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=phase_0
  f1 = f32[16,32]{1,0} fusion(f0), kind=kLoop, calls=phase_1
  ROOT out = (f32[16,32]{1,0}, f32[16,32]{1,0}) tuple(f0, f1)
}

ENTRY main {
  p0 = f32[16,32]{1,0} parameter(0)
  pc = (f32[16,32]{1,0}, f32[16,32]{1,0}) fusion(p0), kind=kCustom,
    calls=phased_comp,
    backend_config={"fusion_backend_config":{"kind":"__phased_block_cluster"}}
  g1 = f32[16,32]{1,0} get-tuple-element(pc), index=1
  ROOT c = f32[16,32]{1,0} copy(g1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CopyFusionTest, CopyFusionInsideNestedThreadBlockSpecialized) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m

nested_0 {
  p0 = f32[16,32]{1,0} parameter(0)
  ROOT neg = f32[16,32]{1,0} negate(p0)
}

nested_1 {
  p0 = f32[8,32]{1,0} parameter(0)
  ROOT exp = f32[8,32]{1,0} exponential(p0)
}

nested_2 {
  p0 = f32[4,32]{1,0} parameter(0)
  ROOT abs = f32[4,32]{1,0} abs(p0)
}

inner_hf_comp {
  p0 = f32[16,32]{1,0} parameter(0)
  p1 = f32[8,32]{1,0} parameter(1)
  f0 = f32[16,32]{1,0} fusion(p0), kind=kLoop, calls=nested_0
  f1 = f32[8,32]{1,0} fusion(p1), kind=kLoop, calls=nested_1
  ROOT out = (f32[16,32]{1,0}, f32[8,32]{1,0}) tuple(f0, f1)
}

outer_hf_comp {
  p0 = f32[16,32]{1,0} parameter(0)
  p1 = f32[8,32]{1,0} parameter(1)
  p2 = f32[4,32]{1,0} parameter(2)
  inner = (f32[16,32]{1,0}, f32[8,32]{1,0}) fusion(p0, p1), kind=kCustom,
    calls=inner_hf_comp,
    backend_config={"fusion_backend_config":{"kind":"__thread_block_specialized"}}
  inner_0 = f32[16,32]{1,0} get-tuple-element(inner), index=0
  inner_1 = f32[8,32]{1,0} get-tuple-element(inner), index=1
  f2 = f32[4,32]{1,0} fusion(p2), kind=kLoop, calls=nested_2
  ROOT out = (f32[16,32]{1,0}, f32[8,32]{1,0}, f32[4,32]{1,0})
      tuple(inner_0, inner_1, f2)
}

ENTRY main {
  p0 = f32[16,32]{1,0} parameter(0)
  p1 = f32[8,32]{1,0} parameter(1)
  p2 = f32[4,32]{1,0} parameter(2)
  hf = (f32[16,32]{1,0}, f32[8,32]{1,0}, f32[4,32]{1,0}) fusion(p0, p1, p2),
    kind=kCustom, calls=outer_hf_comp,
    backend_config={"fusion_backend_config":{"kind":"__thread_block_specialized"}}
  g0 = f32[16,32]{1,0} get-tuple-element(hf), index=0
  g1 = f32[8,32]{1,0} get-tuple-element(hf), index=1
  g2 = f32[4,32]{1,0} get-tuple-element(hf), index=2
  c0 = f32[16,32]{1,0} copy(g0)
  c2 = f32[4,32]{1,0} copy(g2)
  ROOT out = (f32[16,32]{1,0}, f32[8,32]{1,0}, f32[4,32]{1,0}) tuple(c0, g1, c2)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, cf_.Run(module.get()));
  EXPECT_TRUE(changed);
  SCOPED_TRACE(module->ToString());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* hf = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&hf), 3),
                                        m::GetTupleElement(m::Fusion(), 1),
                                        m::GetTupleElement(m::Fusion(), 4))));
  EXPECT_EQ(hf->shape().tuple_shapes_size(), 5);
  const HloInstruction* inner_hf = nullptr;
  const HloInstruction* nested2 = nullptr;
  ASSERT_THAT(hf->fused_expression_root(),
              GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&inner_hf), 0),
                                  m::GetTupleElement(m::Fusion(), 1),
                                  m::GetTupleElement(m::Fusion(&nested2), 0),
                                  m::GetTupleElement(m::Fusion(), 2),
                                  m::GetTupleElement(m::Fusion(), 1))));
  const HloInstruction* nested0 = nullptr;
  ASSERT_THAT(
      inner_hf->fused_expression_root(),
      GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&nested0), 0),
                          m::Fusion(), m::GetTupleElement(m::Fusion(), 1))));
  EXPECT_THAT(nested0->fused_expression_root(),
              GmockMatch(m::Tuple(m::Negate(), m::Copy(m::Negate()))));
  EXPECT_THAT(nested2->fused_expression_root(),
              GmockMatch(m::Tuple(m::Abs(), m::Copy(m::Abs()))));
}

}  // namespace gpu
}  // namespace xla
