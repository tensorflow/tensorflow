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

#include "xla/service/gpu/ir_emission_utils.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/permutation_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

using ::testing::ElementsAre;

class IrEmissionUtilsTest : public HloHardwareIndependentTestBase {
 public:
  PackedTransposeDescription GetTransposeSpecFromTransposeDescription(
      absl::string_view hlo_text,
      std::optional<absl::InlinedVector<int64_t, 3>> permutation = std::nullopt,
      std::optional<absl::InlinedVector<int64_t, 3>> dimensions =
          std::nullopt) {
    auto module = ParseAndReturnVerifiedModule(hlo_text).value();
    auto* root = Cast<HloTransposeInstruction>(
        module->entry_computation()->root_instruction());

    if (!permutation.has_value()) {
      permutation = absl::InlinedVector<int64_t, 3>(root->dimensions().begin(),
                                                    root->dimensions().end());
    }
    if (!dimensions.has_value()) {
      dimensions = absl::InlinedVector<int64_t, 3>(
          root->shape().dimensions().begin(), root->shape().dimensions().end());
    }

    TransposeDescription description{root, *dimensions, *permutation,
                                     /*shmem_usage=*/0};
    return PackedTransposeDescription(description);
  }
};

using InlinedVector = absl::InlinedVector<int64_t, 3>;

TEST_F(IrEmissionUtilsTest, FindTiledLogicalTranspose) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[32,48,64]{2,1,0} parameter(0)
  ROOT t = f32[64,32,48]{2,1,0} transpose(p), dimensions={2,0,1}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* tr = module->entry_computation()->root_instruction();

  auto result = GetDescriptionForTiledTransposeEmitter(*tr);
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, tr);
  EXPECT_EQ(result->dimensions, InlinedVector({64, 1536}));
  EXPECT_EQ(result->permutation, InlinedVector({1, 0}));
}

TEST_F(IrEmissionUtilsTest, FindTiledLogicalTransposeNonDefaultLayout) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[32,48,64]{1,2,0} parameter(0)
  ROOT t = f32[64,32,48]{0,2,1} transpose(p), dimensions={2,0,1}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* tr = module->entry_computation()->root_instruction();

  auto result = GetDescriptionForTiledTransposeEmitter(*tr);
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, tr);
  EXPECT_EQ(result->dimensions, InlinedVector({32, 48, 64}));
  EXPECT_EQ(result->permutation, InlinedVector({0, 2, 1}));
}

TEST_F(IrEmissionUtilsTest, FindTiledLogical102Transpose) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[32,48,1,2]{3,2,1,0} parameter(0)
  ROOT t = f32[48,32,1,2]{3,2,1,0} transpose(p), dimensions={1,0,2,3}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  HloInstruction* tr = module->entry_computation()->root_instruction();

  auto result = GetDescriptionForTiledTransposeEmitter(*tr);
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, tr);
  EXPECT_EQ(result->dimensions, InlinedVector({48, 32, 2}));
  EXPECT_EQ(result->permutation, InlinedVector({1, 0, 2}));
}

TEST_F(IrEmissionUtilsTest, FindTiledLogical102TransposeTooMuchMemoryRequired) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = s8[32,48,9]{2,1,0} parameter(0)
  ROOT t = s8[48,32,9]{2,1,0} transpose(p), dimensions={1,0,2}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  HloInstruction* tr = module->entry_computation()->root_instruction();

  auto result = GetDescriptionForTiledTransposeEmitter(*tr);
  EXPECT_FALSE(result.has_value());
}

TEST_F(IrEmissionUtilsTest, FindTiledLogical2103Transpose) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[33,48,32,2]{3,2,1,0} parameter(0)
  ROOT t = f32[32,48,33,2]{3,2,1,0} transpose(p), dimensions={2,1,0,3}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  HloInstruction* tr = module->entry_computation()->root_instruction();

  auto result = GetDescriptionForTiledTransposeEmitter(*tr);
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, tr);
  EXPECT_EQ(result->dimensions, InlinedVector({32, 48, 33, 2}));
  EXPECT_EQ(result->permutation, InlinedVector({2, 1, 0, 3}));
}

TEST_F(IrEmissionUtilsTest, FindTiledLogical1320Transpose) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[33,48,32,34]{3,2,1,0} parameter(0)
  ROOT t = f32[48,34,32,33]{3,2,1,0} transpose(p), dimensions={1,3,2,0}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  HloInstruction* tr = module->entry_computation()->root_instruction();

  auto result = GetDescriptionForTiledTransposeEmitter(*tr);
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, tr);
  EXPECT_EQ(result->dimensions, InlinedVector({48, 34, 32, 33}));
  EXPECT_EQ(result->permutation, InlinedVector({1, 3, 2, 0}));
}

TEST_F(IrEmissionUtilsTest, FindAnyTiledTranspose) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[32,48,64]{2,1,0} parameter(0)
  ROOT t = f32[64,48,32]{2,1,0} transpose(p), dimensions={2,1,0}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r = module->entry_computation()->root_instruction();
  auto result = GetDescriptionForTiledTransposeEmitter(*r);
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, r);
  EXPECT_EQ(result->dimensions, InlinedVector({64, 48, 32}));
  EXPECT_EQ(result->permutation, InlinedVector({2, 1, 0}));
}

TEST_F(IrEmissionUtilsTest, FindAnyTiledTransposeWithIntermediateUnaryOp) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[32,48,64]{2,1,0} parameter(0)
  t = f32[64,48,32]{2,1,0} transpose(p), dimensions={2,1,0}
  ROOT n = f32[64,48,32]{2,1,0} negate(t)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r = module->entry_computation()->root_instruction();
  auto result = GetDescriptionForTiledTransposeEmitter(*r->operand(0));
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, r->operand(0));
  EXPECT_EQ(result->dimensions, InlinedVector({64, 48, 32}));
  EXPECT_EQ(result->permutation, InlinedVector({2, 1, 0}));
}

TEST_F(IrEmissionUtilsTest, FindAnyTiledTransposeWithIntermediateUnaryOpS8) {
  const char* hlo = R"(
HloModule module

fusion {
  p = f32[32,48,64]{2,1,0} parameter(0)
  t = f32[64,48,32]{2,1,0} transpose(p), dimensions={2,1,0}
  ROOT c = s8[64,48,32]{2,1,0} convert(t)
}

ENTRY main {
  p0 = f32[32,48,64]{2,1,0} parameter(0)
  ROOT f = s8[64,48,32]{2,1,0} fusion(p0), kind=kInput, calls=fusion
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r =
      module->entry_computation()->root_instruction()->fused_expression_root();
  auto result = GetDescriptionForTiledTransposeEmitter(*r->operand(0));
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, r->operand(0));
  EXPECT_EQ(result->dimensions, InlinedVector({64, 48, 32}));
  EXPECT_EQ(result->permutation, InlinedVector({2, 1, 0}));
}

TEST_F(IrEmissionUtilsTest, FindReduceHeroEpilogueFusion) {
  const char* hlo = R"(
    HloModule module

    %add {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(%x, %y)
    }

    %fused_computation (param_0.4: f32[128,64], param_1.4: bf16[]) -> bf16[64] {
      %param_0 = f32[128,64]{1,0} parameter(0)
      %param_1 = bf16[] parameter(1)
      %convert.0 = f32[] convert(bf16[] %param_1)
      %reduce.0 = f32[64]{0} reduce(f32[128,64]{1,0} %param_0, f32[] %convert.0), dimensions={0}, to_apply=%add
      ROOT %convert.1 = bf16[64]{0} convert(f32[64]{0} %reduce.0)
    }

    ENTRY %main {
      %param_0 = f32[128,64]{1,0} parameter(0)
      %param_1 = bf16[] parameter(1)
      ROOT fusion = bf16[64]{0} fusion(%param_0, %param_1), kind=kInput, calls=fused_computation
    }
    )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r = module->entry_computation()->root_instruction();
  auto fusion = HloFusionAdaptor::ForInstruction(r);
  const auto& result = FindNonTrivialHero(fusion->GetRoots()[0]);
  EXPECT_EQ(result.name(), "reduce.0");
}

TEST_F(IrEmissionUtilsTest, FindReduceHeroEpilogueFusionTwoRootUsers) {
  const char* hlo = R"(
    HloModule module

    Add {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(%x, %y)
    }
    fused_computation {
      param_0 = f32[4,2]{1,0} parameter(0)
      neg = f32[4,2]{1,0} negate(param_0)
      constant_0 = f32[] constant(0)
      reduce.1 = f32[4]{0} reduce(param_0, constant_0), dimensions={1}, to_apply=Add
      bitcast.1 = f32[1,1,4]{2,1,0} bitcast(reduce.1)
      sign.1 = f32[1,1,4]{2,1,0} sign(bitcast.1)
      ROOT tuple.12 = (f32[4,2]{1,0}, f32[1,1,4]{2,1,0}, f32[1,1,4]{2,1,0}) tuple(neg, bitcast.1, sign.1)
    }

    ENTRY main.7749 {
      Arg_2.1 = f32[4,2]{1,0} parameter(0)
      ROOT fusion = (f32[4,2]{1,0}, f32[1,1,4]{2,1,0}, f32[1,1,4]{2,1,0}) fusion(Arg_2.1), kind=kInput, calls=fused_computation
    }
    )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r = module->entry_computation()->root_instruction();
  auto fusion = HloFusionAdaptor::ForInstruction(r);
  const auto& result = FindNonTrivialHero(fusion->GetRoots()[1]);
  EXPECT_EQ(result.name(), "reduce.1");
  const auto& result2 = FindNonTrivialHero(fusion->GetRoots()[2]);
  EXPECT_EQ(result2.name(), "reduce.1");
}

TEST_F(IrEmissionUtilsTest, FindReduceHeroEpilogueFusionHeroAlsoUsedAsNonHero) {
  const char* hlo = R"(
    HloModule module

    Add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }

    fused_computation {
      p0 = f32[4]{0} parameter(0)
      zero = f32[] constant(0.0)
      reduce.0 = f32[] reduce(f32[4]{0} p0, f32[] zero), dimensions={0}, to_apply=Add
      broadcast = f32[4]{0} broadcast(f32[] reduce.0), dimensions={}
      reduce.1 = f32[] reduce(f32[4]{0} broadcast, f32[] zero), dimensions={0}, to_apply=Add
      bitcast = f32[1]{0} bitcast(f32[] reduce.0)
      ROOT tuple.1 = (f32[], f32[4]{0}, f32[1]{0}) tuple(f32[] reduce.1, f32[4]{0} broadcast, f32[1]{0} bitcast)
    }

    ENTRY main {
      Arg0 = f32[4]{0} parameter(0)
      ROOT fusion = (f32[], f32[4]{0}, f32[1]{0}) fusion(Arg0), kind=kInput, calls=fused_computation
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r = module->entry_computation()->root_instruction();
  auto fusion = HloFusionAdaptor::ForInstruction(r);
  const auto& result = FindNonTrivialHero(fusion->GetRoots()[1]);
  // reduce.0 is also an operand of broadcast, but it is not a hero for that
  // root.
  EXPECT_EQ(result.name(), "broadcast");
  const auto& result2 = FindNonTrivialHero(fusion->GetRoots()[2]);
  EXPECT_EQ(result2.name(), "reduce.0");
}

TEST_F(IrEmissionUtilsTest, FindAnyTiledTransposeWithIntermediateBinaryOp) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[32,48,64]{2,1,0} parameter(0)
  p2 = f32[64,48,32]{2,1,0} parameter(1)
  t = f32[64,48,32]{2,1,0} transpose(p), dimensions={2,1,0}
  ROOT add = f32[64,48,32]{2,1,0} add(t, p2)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r = module->entry_computation()->root_instruction();

  auto result = GetDescriptionForTiledTransposeEmitter(*r->operand(0));
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, r->operand(0));
  EXPECT_EQ(result->dimensions, InlinedVector({64, 48, 32}));
  EXPECT_EQ(result->permutation, InlinedVector({2, 1, 0}));
}

TEST_F(IrEmissionUtilsTest, FindAnyTiledTransposeWithTwoIntermediateBinaryOps) {
  const char* hlo = R"(
HloModule module

fusion {
  p = f32[32,48,64]{2,1,0} parameter(0)
  p2 = f32[64,48,32]{2,1,0} parameter(1)
  t = f32[64,48,32]{2,1,0} transpose(p), dimensions={2,1,0}
  mul = f32[64,48,32]{2,1,0} multiply(t, p2)
  ROOT add = f32[64,48,32]{2,1,0} add(mul, p2)
}

ENTRY main {
  param0 = f32[32,48,64]{2,1,0} parameter(0)
  param1 = f32[64,48,32]{2,1,0} parameter(1)
  ROOT fusion = f32[64,48,32]{2,1,0} fusion(param0, param1), kind=kInput, calls=fusion
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r =
      module->entry_computation()->root_instruction()->fused_expression_root();
  auto result = GetDescriptionForTiledTransposeEmitter(FindNonTrivialHero(*r));
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, r->operand(0)->operand(0));
  EXPECT_EQ(result->dimensions, InlinedVector({64, 48, 32}));
  EXPECT_EQ(result->permutation, InlinedVector({2, 1, 0}));
}

TEST_F(IrEmissionUtilsTest,
       FindAnyTiledTransposeWithIntermediateBinaryOpTwoTransposes) {
  const char* hlo = R"(
HloModule module

fusion {
  p = f32[32,48,64]{2,1,0} parameter(0)
  p2 = f32[48,32,64]{2,1,0} parameter(1)
  t = f32[64,48,32]{2,1,0} transpose(p), dimensions={2,1,0}
  t2 = f32[64,48,32]{2,1,0} transpose(p2), dimensions={2,0,1}
  ROOT add = f32[64,48,32]{2,1,0} add(t, t2)
}

ENTRY main {
  param0 = f32[32,48,64]{2,1,0} parameter(0)
  param1 = f32[48,32,64]{2,1,0} parameter(1)
  ROOT fusion = f32[64,48,32]{2,1,0} fusion(param0, param1), kind=kInput, calls=fusion
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r =
      module->entry_computation()->root_instruction()->fused_expression_root();
  EXPECT_FALSE(GetDescriptionForTiledTransposeEmitter(FindNonTrivialHero(*r))
                   .has_value());
  EXPECT_EQ(&FindNonTrivialHero(*r), r);
}

TEST_F(IrEmissionUtilsTest, FindTiledLogicalTransposeWithGrouping) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[32,32,64]{2,1,0} parameter(0)
  ROOT t = f32[64,32,32]{2,1,0} transpose(p), dimensions={2,0,1}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  HloInstruction* tr = module->entry_computation()->root_instruction();

  auto result = GetDescriptionForTiledTransposeEmitter(*tr);
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, tr);
  EXPECT_EQ(result->dimensions, InlinedVector({64, 1024}));
  EXPECT_EQ(result->permutation, InlinedVector({1, 0}));
}

TEST_F(IrEmissionUtilsTest, FindNonTrivialHeroOutsideFusion) {
  const char* hlo = R"(
HloModule module

f {
  p0 = f32[100,200,300]{2,1,0} parameter(0)
  ROOT add = f32[100,200,300]{2,1,0} add(p0, p0)
}

ENTRY entry {
  p0 = f32[300,200,100]{2,1,0} parameter(0)
  t = f32[100,200,300]{2,1,0} transpose(p0), dimensions={2,1,0}
  fusion = f32[100,200,300]{2,1,0} fusion(t), kind=kLoop, calls=f
  ROOT add = f32[100,200,300]{2,1,0} add(t, fusion)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* transpose =
      module->entry_computation()->GetInstructionWithName("t");
  HloInstruction* fusion =
      module->entry_computation()->GetInstructionWithName("fusion");
  auto fusion_adaptor =
      HloFusionAdaptor::ForProducerConsumer(transpose, fusion);
  HloInstructionAdaptor r(
      *module->GetComputationWithName("f")->root_instruction(),
      fusion_adaptor.get());
  EXPECT_EQ(&FindNonTrivialHero(r).instruction(), transpose);
}

TEST_F(IrEmissionUtilsTest, FindNonTrivialTransposeHeroInsideFusion) {
  const char* hlo = R"(
HloModule module

f {
  p0 = f32[300,200,100]{2,1,0} parameter(0)
  t = f32[100,200,300]{2,1,0} transpose(p0), dimensions={2,1,0}
  ROOT add = f32[100,200,300]{2,1,0} add(t, t)
}

ENTRY entry {
  p0 = f32[300,200,100]{2,1,0} parameter(0)
  p1 = f32[100,200,300]{2,1,0} parameter(1)
  fusion = f32[100,200,300]{2,1,0} fusion(p0), kind=kLoop, calls=f
  ROOT add = f32[100,200,300]{2,1,0} add(p1, fusion)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r = module->entry_computation()->root_instruction();
  HloInstruction* transpose = module->GetComputationWithName("f")
                                  ->parameter_instruction(0)
                                  ->users()
                                  .front();
  HloInstruction* fusion =
      module->entry_computation()->GetInstructionWithName("fusion");
  auto fusion_adaptor = HloFusionAdaptor::ForProducerConsumer(fusion, r);
  EXPECT_EQ(&FindNonTrivialHero(HloInstructionAdaptor(*r, fusion_adaptor.get()))
                 .instruction(),
            transpose);
}

TEST_F(IrEmissionUtilsTest, TransposeReachableViaTrivialAndNontrivialOps) {
  const char* hlo = R"(
HloModule module

fusion {
  p = f64[16,16]{1,0} parameter(0)
  trans = f64[16,16]{1,0} transpose(p), dimensions={1,0}
  rev = f64[16,16]{1,0} reverse(trans), dimensions={0,1}
  sub = f64[16,16]{1,0} subtract(trans, trans)
  ROOT add = f64[16,16]{1,0} add(rev, sub)
}

ENTRY main {
  param = f64[16,16]{1,0} parameter(0)
  ROOT fusion = f64[16,16]{1,0} fusion(param), kind=kLoop, calls=fusion
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* r =
      module->entry_computation()->root_instruction()->fused_expression_root();
  EXPECT_FALSE(GetDescriptionForTiledTransposeEmitter(FindNonTrivialHero(*r))
                   .has_value());
  EXPECT_EQ(&FindNonTrivialHero(*r), r);
}

TEST_F(IrEmissionUtilsTest, FindTiledLogicalTransposeOneSwapDimIsSmall) {
  const char* hlo = R"(
HloModule module

fusion {
  p = f32[100,11,12,8]{3,2,1,0} parameter(0)
  ROOT t = f32[8,12,100,11]{3,2,1,0} transpose(p), dimensions={3,2,0,1}
}

ENTRY main {
  param = f32[100,11,12,8]{3,2,1,0} parameter(0)
  ROOT fusion = f32[8,12,100,11]{3,2,1,0} fusion(param), kind=kInput, calls=fusion
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* tr =
      module->entry_computation()->root_instruction()->fused_expression_root();
  auto result = GetDescriptionForTiledTransposeEmitter(FindNonTrivialHero(*tr));
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, tr);
  EXPECT_EQ(result->dimensions, InlinedVector({8, 12, 1100}));
  EXPECT_EQ(result->permutation, InlinedVector({2, 1, 0}));
}

TEST_F(IrEmissionUtilsTest, FindTiledLogicalTransposeOtherSwapDimIsSmall) {
  const char* hlo = R"(
HloModule module

fusion {
  p = f32[8,12,100,11]{3,2,1,0} parameter(0)
  ROOT t = f32[100,11,12,8]{3,2,1,0} transpose(p), dimensions={2,3,1,0}
}

ENTRY main {
  param = f32[8,12,100,11]{3,2,1,0} parameter(0)
  ROOT fusion = f32[100,11,12,8]{3,2,1,0} fusion(param), kind=kInput, calls=fusion
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* tr =
      module->entry_computation()->root_instruction()->fused_expression_root();
  auto result = GetDescriptionForTiledTransposeEmitter(FindNonTrivialHero(*tr));
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, tr);
  EXPECT_EQ(result->dimensions, InlinedVector({1100, 12, 8}));
  EXPECT_EQ(result->permutation, InlinedVector({2, 1, 0}));
}

TEST_F(IrEmissionUtilsTest,
       FindTiledLogicalTransposeWithSize1DimensionInRawShape) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p = f32[32,1,16,2]{3,2,1,0} parameter(0)
  ROOT t = f32[16,1,32,2]{3,2,1,0} transpose(p), dimensions={2,1,0,3}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* tr = module->entry_computation()->root_instruction();

  auto result = GetDescriptionForTiledTransposeEmitter(*tr);
  EXPECT_TRUE(result.has_value());
  EXPECT_EQ(result->instr, tr);
  EXPECT_EQ(result->dimensions, InlinedVector({16, 32, 2}));
  EXPECT_EQ(result->permutation, InlinedVector({1, 0, 2}));
}

TEST_F(IrEmissionUtilsTest, IsContiguousSlice) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p0 = f32[8,12,100,11]{3,2,1,0} parameter(0)
  p1 = f32[4]{0} parameter(1)
  c = f32[8,12,100,11]{0,1,3,2} copy(p0)
  slice.1 = f32[2,12,100,11]{3,2,1,0} slice(p0), slice={[1:3], [0:12], [0:100], [0:11]}
  slice.2 = f32[1,1,1,11]{3,2,1,0} slice(p0), slice={[1:2], [0:1], [0:1], [0:11]}
  slice.3 = f32[1,1,10,11]{3,2,1,0} slice(p0), slice={[1:2], [0:1], [0:10], [0:11]}
  slice.4 = f32[1,2,10,11]{3,2,1,0} slice(p0), slice={[1:2], [0:2], [0:10], [0:11]}
  slice.5 = f32[8,2,100,11]{3,2,1,0} slice(p0), slice={[0:8], [10:12], [0:100], [0:11]}
  slice.6 = f32[8,12,40,11]{0,1,3,2} slice(c), slice={[0:8], [0:12], [10:50], [0:11]}
  slice.7 = f32[8,12,1,2]{0,1,3,2} slice(c), slice={[0:8], [0:12], [0:1], [0:2]}
  slice.8 = f32[8,2,100,11]{0,1,3,2} slice(c), slice={[0:8], [0:2], [0:100], [0:11]}
  slice.9 = f32[8,2,40,11]{0,1,3,2} slice(c), slice={[0:8], [10:12], [10:50], [0:11]}
  slice.10 = f32[8,2,50,11]{3,2,1,0} slice(p0), slice={[0:8:1], [10:12:1], [0:100:2], [0:11:1]}
  slice.11 = f32[2]{0} slice(p1), slice={[0:3:2]}
  slice.12 = f32[1]{0} slice(p1), slice={[0:1:2]}
  ROOT t = (f32[2,12,100,11]{3,2,1,0},
            f32[1,1,1,11]{3,2,1,0},
            f32[1,1,10,11]{3,2,1,0},
            f32[1,2,10,11]{3,2,1,0},
            f32[8,2,100,11]{3,2,1,0},
            f32[8,12,40,11]{0,1,3,2},
            f32[8,12,1,2]{0,1,3,2},
            f32[8,2,100,11]{0,1,3,2},
            f32[8,2,40,11]{0,1,3,2},
            f32[8,2,50,11]{3,2,1,0},
            f32[2]{0},
            f32[1]{0}) tuple(slice.1, slice.2, slice.3, slice.4, slice.5, slice.6, slice.7, slice.8, slice.9, slice.10, slice.11, slice.12)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  HloInstruction* slice1 =
      module->entry_computation()->GetInstructionWithName("slice.1");
  HloInstruction* slice2 =
      module->entry_computation()->GetInstructionWithName("slice.2");
  HloInstruction* slice3 =
      module->entry_computation()->GetInstructionWithName("slice.3");
  HloInstruction* slice4 =
      module->entry_computation()->GetInstructionWithName("slice.4");
  HloInstruction* slice5 =
      module->entry_computation()->GetInstructionWithName("slice.5");
  HloInstruction* slice6 =
      module->entry_computation()->GetInstructionWithName("slice.6");
  HloInstruction* slice7 =
      module->entry_computation()->GetInstructionWithName("slice.7");
  HloInstruction* slice8 =
      module->entry_computation()->GetInstructionWithName("slice.8");
  HloInstruction* slice9 =
      module->entry_computation()->GetInstructionWithName("slice.9");
  HloInstruction* slice10 =
      module->entry_computation()->GetInstructionWithName("slice.10");
  HloInstruction* slice11 =
      module->entry_computation()->GetInstructionWithName("slice.11");
  HloInstruction* slice12 =
      module->entry_computation()->GetInstructionWithName("slice.12");
  EXPECT_TRUE(IsContiguousSlice(*slice1));
  EXPECT_TRUE(IsContiguousSlice(*slice2));
  EXPECT_TRUE(IsContiguousSlice(*slice3));
  EXPECT_FALSE(IsContiguousSlice(*slice4));
  EXPECT_FALSE(IsContiguousSlice(*slice5));
  EXPECT_TRUE(IsContiguousSlice(*slice6));
  EXPECT_TRUE(IsContiguousSlice(*slice7));
  EXPECT_FALSE(IsContiguousSlice(*slice8));
  EXPECT_FALSE(IsContiguousSlice(*slice9));
  EXPECT_FALSE(IsContiguousSlice(*slice10));
  EXPECT_FALSE(IsContiguousSlice(*slice11));
  EXPECT_TRUE(IsContiguousSlice(*slice12));
}

TEST_F(IrEmissionUtilsTest, EmitsNoThunks) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p0 = f32[4] parameter(0)
  c0 = f32[] constant(1)
  bitcast0 = f32[2,2] bitcast(p0)
  tuple0 = (f32[4], f32[]) tuple(p0, c0)
  gte0 = f32[4] get-tuple-element(tuple0), index=0
  token0 = token[] after-all()
  dep0 = f32[4] add-dependency(gte0, token0)
  alloc0 = f32[4] custom-call(), custom_call_target="AllocateBuffer"
  pid0 = u32[] partition-id()
  rid0 = u32[] replica-id()
  copy0 = f32[4] copy(dep0)
  neg0 = f32[4] negate(copy0)
  other0 = f32[4] custom-call(neg0), custom_call_target="other"
  ROOT root0 = (f32[2,2], f32[4], u32[], u32[], f32[4]) tuple(bitcast0, alloc0,
      pid0, rid0, other0)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  auto emits_no_thunks = [&](absl::string_view name) {
    return EmitsNoThunks(
        *module->entry_computation()->GetInstructionWithName(name));
  };
  EXPECT_TRUE(emits_no_thunks("p0"));
  EXPECT_TRUE(emits_no_thunks("c0"));
  EXPECT_TRUE(emits_no_thunks("bitcast0"));
  EXPECT_TRUE(emits_no_thunks("tuple0"));
  EXPECT_TRUE(emits_no_thunks("gte0"));
  EXPECT_TRUE(emits_no_thunks("token0"));
  EXPECT_TRUE(emits_no_thunks("dep0"));
  EXPECT_TRUE(emits_no_thunks("alloc0"));
  EXPECT_TRUE(emits_no_thunks("root0"));
  // partition-id and replica-id write their result with a memset.
  EXPECT_FALSE(emits_no_thunks("pid0"));
  EXPECT_FALSE(emits_no_thunks("rid0"));
  EXPECT_FALSE(emits_no_thunks("copy0"));
  EXPECT_FALSE(emits_no_thunks("neg0"));
  EXPECT_FALSE(emits_no_thunks("other0"));
}

gpu::GpuBackendConfig CreateTestProto() {
  gpu::GpuBackendConfig proto;
  auto& knobs = *proto.mutable_cudnn_fmha_backend_config()
                     ->mutable_algorithm()
                     ->mutable_tuning_knobs();
  for (int i = 0; i < 10; ++i) {
    knobs[i] = i;
  }
  return proto;
}

constexpr absl::string_view kTestProtoFingerprint =
    "Sj5CPCIECAAQACIECAEQASIECAIQAiIECAMQAyIECAQQBCIECAUQBSIECAYQBiIECAcQByIECA"
    "gQCCIECAkQCQ";

TEST_F(IrEmissionUtilsTest, ProtoFingerprintIsDeterministic) {
  ASSERT_OK_AND_ASSIGN(std::string fingerprint,
                       GetProtoFingerprint(CreateTestProto()));
  EXPECT_EQ(fingerprint, kTestProtoFingerprint);
}

TEST_F(IrEmissionUtilsTest,
       InstructionFingerprintWithBackendConfigIsDeterministic) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  ROOT _ = u8[0] custom-call(), custom_call_target="", backend_config={"cudnn_fmha_backend_config": {"algorithm": {"tuning_knobs": {"0": "0", "1": "1", "2": "2", "3": "3", "4": "4", "5": "5", "6": "6", "7": "7", "8": "8", "9": "9"}}}}
})"));
  const HloInstruction& hlo = *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::string fingerprint,
                       FingerprintWithBackendConfig<GpuBackendConfig>(hlo));
  EXPECT_EQ(fingerprint,
            absl::StrCat("u8[0]{0} custom-call(), custom_call_target=\"\", "
                         "backend_config_fingerprint=",
                         kTestProtoFingerprint));
}

TEST_F(IrEmissionUtilsTest, Transpose_10) {
  auto spec = GetTransposeSpecFromTransposeDescription(R"(ENTRY entry {
    p0 = f32[8, 32] parameter(0)
    ROOT transpose_p0 = f32[32, 8] transpose(p0), dimensions={1, 0}
  })");
  EXPECT_THAT(spec.permutation, ElementsAre(1, 0));
  EXPECT_THAT(spec.inv_permutation, ElementsAre(1, 0));
  EXPECT_THAT(spec.canonical_input_shape, ElementsAre(8, 1, 32, 1));
  EXPECT_THAT(spec.canonical_output_shape, ElementsAre(32, 1, 8, 1));
  EXPECT_THAT(spec.canonical_permutation, ElementsAre(2, 1, 0, 3));
  EXPECT_THAT(spec.canonical_inv_permutation, ElementsAre(2, 1, 0, 3));
}

TEST_F(IrEmissionUtilsTest, Transpose_210) {
  auto spec = GetTransposeSpecFromTransposeDescription(R"(ENTRY entry {
    p0 = f32[8, 2, 32] parameter(0)
    ROOT transpose_p0 = f32[32, 2, 8] transpose(p0), dimensions={2, 1, 0}
  })");
  EXPECT_THAT(spec.canonical_input_shape, ElementsAre(8, 2, 32, 1));
  EXPECT_THAT(spec.canonical_output_shape, ElementsAre(32, 2, 8, 1));
  EXPECT_THAT(spec.canonical_permutation, ElementsAre(2, 1, 0, 3));
  EXPECT_THAT(spec.canonical_inv_permutation, ElementsAre(2, 1, 0, 3));
}

TEST_F(IrEmissionUtilsTest, Transpose_102) {
  auto spec = GetTransposeSpecFromTransposeDescription(R"(ENTRY entry {
    p0 = f32[8, 2, 32, 7, 6] parameter(0)
    ROOT transpose_p0 = f32[6, 32, 2, 7, 8] transpose(p0),
      dimensions={4, 2, 1, 3, 0}
  })");
  EXPECT_THAT(spec.canonical_input_shape, ElementsAre(8, 2, 32, 7, 6, 1));
  EXPECT_THAT(spec.canonical_output_shape, ElementsAre(6, 32, 2, 7, 8, 1));
  EXPECT_THAT(spec.canonical_permutation, ElementsAre(4, 2, 1, 3, 0, 5));
  EXPECT_THAT(spec.canonical_inv_permutation, ElementsAre(4, 2, 1, 3, 0, 5));
}

TEST_F(IrEmissionUtilsTest,
       PackedTransposeDescriptionUsesProvidedDims_Grouping) {
  auto spec = GetTransposeSpecFromTransposeDescription(
      R"(ENTRY entry {
    p = f32[32,32,64]{2,1,0} parameter(0)
    ROOT t = f32[64,32,32]{2,1,0} transpose(p), dimensions={2,0,1}
  })",
      /*permutation=*/InlinedVector({1, 0}),
      /*dimensions=*/InlinedVector({64, 1024}));

  EXPECT_THAT(spec.canonical_output_shape, ElementsAre(64, 1, 1024, 1));
}

TEST_F(IrEmissionUtilsTest, PackedTransposeDescriptionUsesProvidedDims_10) {
  auto spec = GetTransposeSpecFromTransposeDescription(
      R"(ENTRY entry {
    p0 = f32[8, 4, 8] parameter(0)
    ROOT transpose_p0 = f32[4, 8, 8] transpose(p0), dimensions={1, 2, 0}
  })",
      /*permutation=*/InlinedVector({1, 0}),
      /*dimensions=*/InlinedVector({32, 8}));
  EXPECT_THAT(spec.permutation, ElementsAre(1, 0));
  EXPECT_THAT(spec.inv_permutation, ElementsAre(1, 0));
  EXPECT_THAT(spec.canonical_input_shape, ElementsAre(8, 1, 32, 1));
  EXPECT_THAT(spec.canonical_output_shape, ElementsAre(32, 1, 8, 1));
  EXPECT_THAT(spec.canonical_permutation, ElementsAre(2, 1, 0, 3));
  EXPECT_THAT(spec.canonical_inv_permutation, ElementsAre(2, 1, 0, 3));
}

TEST_F(IrEmissionUtilsTest, PackedTransposeDescriptionUsesProvidedDims_210) {
  auto spec = GetTransposeSpecFromTransposeDescription(
      R"(ENTRY entry {
    p0 = f32[8, 2, 4, 8] parameter(0)
    ROOT transpose_p0 = f32[4, 8, 2, 8] transpose(p0),
      dimensions={2, 3, 1, 0}
  })",
      /*permutation=*/InlinedVector({2, 1, 0}),
      /*dimensions=*/InlinedVector({32, 2, 8}));
  EXPECT_THAT(spec.canonical_input_shape, ElementsAre(8, 2, 32, 1));
  EXPECT_THAT(spec.canonical_output_shape, ElementsAre(32, 2, 8, 1));
  EXPECT_THAT(spec.canonical_permutation, ElementsAre(2, 1, 0, 3));
  EXPECT_THAT(spec.canonical_inv_permutation, ElementsAre(2, 1, 0, 3));
}

TEST_F(IrEmissionUtilsTest, PackedTransposeDescriptionUsesProvidedDims_102) {
  auto spec = GetTransposeSpecFromTransposeDescription(
      R"(ENTRY entry {
    p0 = f32[8, 2, 32, 7, 2, 3] parameter(0)
    ROOT transpose_p0 = f32[2, 3, 32, 2, 7, 8] transpose(p0),
      dimensions={4, 5, 2, 1, 3, 0}
  })",
      /*permutation=*/InlinedVector({4, 2, 1, 3, 0}),
      /*dimensions=*/InlinedVector({6, 32, 2, 7, 8}));
  EXPECT_THAT(spec.canonical_input_shape, ElementsAre(8, 2, 32, 7, 6, 1));
  EXPECT_THAT(spec.canonical_output_shape, ElementsAre(6, 32, 2, 7, 8, 1));
  EXPECT_THAT(spec.canonical_permutation, ElementsAre(4, 2, 1, 3, 0, 5));
  EXPECT_THAT(spec.canonical_inv_permutation, ElementsAre(4, 2, 1, 3, 0, 5));
}

TEST_F(IrEmissionUtilsTest, OrdinaryMatmul) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,30,40] parameter(0)
    p1 = f32[10,20,50,40] parameter(1)
    ROOT t = f32[10,20,30,50] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={3},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(IrEmissionUtilsTest, SingletonNoncontractingDim) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,1,40] parameter(0)
    p1 = f32[10,20,50,40] parameter(1)
    ROOT t = f32[10,20,1,50] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={3},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(IrEmissionUtilsTest, BothOperandsHaveSingletonNoncontractingDims) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,1,40] parameter(0)
    p1 = f32[10,20,1,40] parameter(1)
    ROOT t = f32[10,20,1,1] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={3},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(IrEmissionUtilsTest, OneSideDoesntHaveNoncontractingDims) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,40] parameter(0)
    p1 = f32[10,20,2,40] parameter(1)
    ROOT t = f32[10,20,2] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={2},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(IrEmissionUtilsTest, OneSideMissesNoncontractingDimsOtherIsSingleton) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,40] parameter(0)
    p1 = f32[10,20,1,40] parameter(1)
    ROOT t = f32[10,20,1] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={2},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(IrEmissionUtilsTest, NoNonContractingDims) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,40] parameter(0)
    p1 = f32[10,20,40] parameter(1)
    ROOT t = f32[10,20] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={2},
        rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(IrEmissionUtilsTest, LogicallyMinorBatchDimIsSupported) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[30,40,10]{1,0,2} parameter(0)
    p1 = f32[10,40,50] parameter(1)
    ROOT t = f32[10,30,50] dot(p0, p1),
        lhs_batch_dims={2}, lhs_contracting_dims={1},
        rhs_batch_dims={0}, rhs_contracting_dims={1}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(IrEmissionUtilsTest, PhysicallyMinorBatchDimIsNotSupported) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,30,40]{0,2,1} parameter(0)
    p1 = f32[10,40,50] parameter(1)
    ROOT t = f32[10,30,50] dot(p0, p1),
        lhs_batch_dims={0}, lhs_contracting_dims={2},
        rhs_batch_dims={0}, rhs_contracting_dims={1}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false, /*is_normalized=*/false),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(IrEmissionUtilsTest,
       UnnormalizedMultipleContractingAndNonContractingDims) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f16[10,20,8,64] parameter(0)
    p1 = f16[50,8,64] parameter(1)
    ROOT t = f32[10,20,50] dot(p0, p1),
        lhs_contracting_dims={2,3}, rhs_contracting_dims={1,2}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false, /*is_normalized=*/true),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false, /*is_normalized=*/false),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotRequiresAmpereOnCuda) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = bf16[64,9] parameter(0)
    p1 = bf16[2,9,8] parameter(1)
    p2 = s64[2] parameter(2)
    ROOT rd = bf16[64,8] ragged-dot(p0, p1, p2),
        lhs_contracting_dims={1}, rhs_contracting_dims={1},
        lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Volta(), *root));
  EXPECT_TRUE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Ampere(), *root));
  EXPECT_TRUE(IsTritonSupportedRaggedDot(
      se::GpuComputeCapability(se::RocmComputeCapability("gfx942")), *root));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotFp8RequiresHopperOnCuda) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f8e4m3fn[64,9] parameter(0)
    p1 = f8e4m3fn[2,9,8] parameter(1)
    p2 = s64[2] parameter(2)
    ROOT rd = f8e4m3fn[64,8] ragged-dot(p0, p1, p2),
        lhs_contracting_dims={1}, rhs_contracting_dims={1},
        lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Ampere(), *root));
  EXPECT_TRUE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Hopper(), *root));
  // The OCP FP8 formats need gfx950 or later on ROCm.
  EXPECT_FALSE(IsTritonSupportedRaggedDot(
      se::GpuComputeCapability(se::RocmComputeCapability("gfx942")), *root));
  EXPECT_TRUE(IsTritonSupportedRaggedDot(
      se::GpuComputeCapability(se::RocmComputeCapability("gfx950")), *root));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotNanooFp8IsRocmOnly) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f8e4m3fnuz[64,9] parameter(0)
    p1 = f8e4m3fnuz[2,9,8] parameter(1)
    p2 = s64[2] parameter(2)
    ROOT rd = f8e4m3fnuz[64,8] ragged-dot(p0, p1, p2),
        lhs_contracting_dims={1}, rhs_contracting_dims={1},
        lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Hopper(), *root));
  EXPECT_TRUE(IsTritonSupportedRaggedDot(
      se::GpuComputeCapability(se::RocmComputeCapability("gfx942")), *root));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotRequiresSingleContractingDim) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = bf16[64,3,3] parameter(0)
    p1 = bf16[2,3,3,8] parameter(1)
    p2 = s64[2] parameter(2)
    ROOT rd = bf16[64,8] ragged-dot(p0, p1, p2),
        lhs_contracting_dims={1,2}, rhs_contracting_dims={1,2},
        lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Ampere(), *root));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotRequiresMatchingOperandTypes) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    lhs = f32[64,16] parameter(0)
    rhs = f16[2,16,8] parameter(1)
    gs = s32[2] parameter(2)
    ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1},
      lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Ampere(), *root));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotAllowsMixedFp8OperandTypes) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    lhs = f8e5m2[64,16] parameter(0)
    rhs = f8e4m3fn[2,16,8] parameter(1)
    gs = s32[2] parameter(2)
    ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1},
      lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_TRUE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Hopper(), *root));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotRequiresSignedGroupSizes) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    lhs = bf16[64,16] parameter(0)
    rhs = bf16[2,16,8] parameter(1)
    gs = u32[2] parameter(2)
    ROOT rd = bf16[64,8] ragged-dot(lhs, rhs, gs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1},
      lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Ampere(), *root));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotAllowsSignedGroupSizes) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    lhs = bf16[64,16] parameter(0)
    rhs = bf16[2,16,8] parameter(1)
    gs = s32[2] parameter(2)
    ROOT rd = bf16[64,8] ragged-dot(lhs, rhs, gs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1},
      lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_TRUE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Ampere(), *root));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotFp64IsCudaOnly) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    lhs = f64[64,16] parameter(0)
    rhs = f64[2,16,8] parameter(1)
    gs = s32[2] parameter(2)
    ROOT rd = f64[64,8] ragged-dot(lhs, rhs, gs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1},
      lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_TRUE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Ampere(), *root));
  EXPECT_FALSE(IsTritonSupportedRaggedDot(
      se::GpuComputeCapability(se::RocmComputeCapability("gfx942")), *root));
  EXPECT_FALSE(IsTritonSupportedRaggedDot(
      se::GpuComputeCapability(se::RocmComputeCapability("gfx950")), *root));
}

TEST_F(IrEmissionUtilsTest, TritonRaggedDotFp64RequiresFp64Result) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    lhs = f64[64,16] parameter(0)
    rhs = f64[2,16,8] parameter(1)
    gs = s32[2] parameter(2)
    ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1},
      lhs_ragged_dims={0}, rhs_group_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_FALSE(
      IsTritonSupportedRaggedDot(se::CudaComputeCapability::Ampere(), *root));
}

TEST(GetNormalizedLogicalTransposeShapeTest, Basic) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {32, 1, 10, 11});
  Shape input_shape = ShapeUtil::MakeShape(F32, {10, 1, 11, 32});
  absl::InlinedVector<int64_t, 3> dimensions = {3, 1, 0, 2};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(32, 110));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0));
}

TEST(GetNormalizedLogicalTransposeShapeTest, Basic2) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {20, 30, 50});
  Shape input_shape = ShapeUtil::MakeShape(F32, {50, 20, 30});
  absl::InlinedVector<int64_t, 3> dimensions = {1, 2, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(600, 50));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0));
}

TEST(GetNormalizedLogicalTransposeShapeTest, NoTranspose) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {64, 1, 128});
  Shape input_shape = ShapeUtil::MakeShape(F32, {64, 128, 1});
  absl::InlinedVector<int64_t, 3> dimensions = {0, 2, 1};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(8192));
  EXPECT_THAT(normalized.permutation, ElementsAre(0));
}

TEST(GetNormalizedLogicalTransposeShapeTest, IdentityWithMerges) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {10, 20});
  Shape input_shape = ShapeUtil::MakeShape(F32, {20, 10});
  // Identity transpose that allows merging dimensions.
  absl::InlinedVector<int64_t, 3> dimensions = {0, 1};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));
  EXPECT_THAT(normalized.dimensions, ElementsAre(200));
  EXPECT_THAT(normalized.permutation, ElementsAre(0));
}

TEST(GetNormalizedLogicalTransposeShapeTest, Simple2D) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {64, 128});
  Shape input_shape = ShapeUtil::MakeShape(F32, {128, 64});
  absl::InlinedVector<int64_t, 3> dimensions = {1, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(64, 128));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0));
}

TEST(GetNormalizedLogicalTransposeShapeTest, Simple3D_021) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {8, 16, 32768});
  Shape input_shape = ShapeUtil::MakeShape(F32, {8, 32768, 16});
  absl::InlinedVector<int64_t, 3> dimensions = {0, 2, 1};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(8, 16, 32768));
  EXPECT_THAT(normalized.permutation, ElementsAre(0, 2, 1));
}

TEST(GetNormalizedLogicalTransposeShapeTest, Simple3D_210) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {16, 32768, 8});
  Shape input_shape = ShapeUtil::MakeShape(F32, {8, 32768, 16});
  absl::InlinedVector<int64_t, 3> dimensions = {2, 1, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(16, 32768, 8));
  EXPECT_THAT(normalized.permutation, ElementsAre(2, 1, 0));
}

TEST(GetNormalizedLogicalTransposeShapeTest, Simple4D) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {16, 32768, 8, 4});
  Shape input_shape = ShapeUtil::MakeShape(F32, {32768, 4, 16, 8});
  absl::InlinedVector<int64_t, 3> dimensions = {2, 0, 3, 1};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(16, 32768, 8, 4));
  EXPECT_THAT(normalized.permutation, ElementsAre(2, 0, 3, 1));
}

TEST(GetNormalizedLogicalTransposeShapeTest, NormalizeTo3D) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {8, 16, 32, 32, 32});
  Shape input_shape = ShapeUtil::MakeShape(F32, {8, 32, 32, 32, 16});
  absl::InlinedVector<int64_t, 3> dimensions = {0, 4, 1, 2, 3};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(8, 16, 32768));
  EXPECT_THAT(normalized.permutation, ElementsAre(0, 2, 1));
}

TEST(GetNormalizedLogicalTransposeShapeTest, LargeShapeSizeOverflow) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {16, 4096, 4096, 128});
  Shape input_shape = ShapeUtil::MakeShape(F32, {4096, 4096, 128, 16});
  absl::InlinedVector<int64_t, 3> dimensions = {3, 0, 1, 2};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(16, 2147483648));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0));
}

TEST(GetNormalizedLogicalTransposeShapeTest, DegenerateDims) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {1, 32, 1, 64, 1, 3, 1});
  Shape input_shape = ShapeUtil::MakeShape(F32, {1, 32, 1, 3, 1, 64, 1});
  absl::InlinedVector<int64_t, 3> dimensions = {6, 1, 4, 5, 2, 3, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(32, 64, 3));
  EXPECT_THAT(normalized.permutation, ElementsAre(0, 2, 1));
}

TEST(GetNormalizedLogicalTransposeShapeTest, TransposeWithGrouping) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {10, 1, 32, 100, 2});
  Shape input_shape = ShapeUtil::MakeShape(F32, {100, 1, 10, 32, 2});
  absl::InlinedVector<int64_t, 3> dimensions = {2, 1, 3, 0, 4};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(320, 100, 2));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0, 2));
}

TEST(GetNormalizedLogicalTransposeShapeTest, NonDefaultLayoutBitcast) {
  Shape output_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {32, 10}, {0, 1});
  Shape input_shape = ShapeUtil::MakeShape(F32, {10, 32});
  absl::InlinedVector<int64_t, 3> dimensions = {1, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));
  EXPECT_THAT(normalized.dimensions, ElementsAre(320));
  EXPECT_THAT(normalized.permutation, ElementsAre(0));
}

TEST(GetNormalizedLogicalTransposeShapeTest, NonDefaultLayout) {
  Shape input_shape = ShapeUtil::MakeShapeWithDenseLayout(
      BF16, {1, 2, 2, 32768, 32768}, {2, 3, 4, 1, 0});
  Shape output_shape = ShapeUtil::MakeShapeWithDenseLayout(
      BF16, {1, 2, 32768, 32768, 2}, {2, 3, 4, 1, 0});
  absl::InlinedVector<int64_t, 3> dimensions = {0, 1, 4, 3, 2};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));
  EXPECT_THAT(normalized.dimensions, ElementsAre(2, 2, 32768, 32768));
  EXPECT_THAT(normalized.permutation, ElementsAre(0, 3, 2, 1));
}

TEST(GetNormalizedLogicalTransposeShapeTest, MissingLayout) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {32, 10});
  output_shape.clear_layout();
  Shape input_shape = ShapeUtil::MakeShape(F32, {10, 32});
  absl::InlinedVector<int64_t, 3> dimensions = {1, 0};
  EXPECT_FALSE(
      GetNormalizedLogicalTransposeShape(input_shape, output_shape, dimensions)
          .ok());
}

class NormalizedTransposeExhaustiveTest
    : public ::testing::TestWithParam<std::vector<int64_t>> {};

// Iterates over all permutations of input layout, output layout, and transpose
// dimensions, so only small inputs are allowed.
TEST_P(NormalizedTransposeExhaustiveTest, AllLayoutsAndPermutations) {
  const std::vector<int64_t>& in_dims = GetParam();
  std::vector<int64_t> in_layout(in_dims.size());
  absl::c_iota(in_layout, 0);
  std::vector<int64_t> transpose_dims(in_dims.size());
  absl::c_iota(transpose_dims, 0);
  std::vector<int64_t> out_layout(in_dims.size());
  absl::c_iota(out_layout, 0);

  for (bool more_in = true; more_in;
       more_in = absl::c_next_permutation(in_layout)) {
    Shape input_shape =
        ShapeUtil::MakeShapeWithDenseLayout(F32, in_dims, in_layout);
    for (bool more_t = true; more_t;
         more_t = absl::c_next_permutation(transpose_dims)) {
      std::vector<int64_t> out_dims = Permute(in_dims, transpose_dims);
      for (bool more_out = true; more_out;
           more_out = absl::c_next_permutation(out_layout)) {
        Shape output_shape =
            ShapeUtil::MakeShapeWithDenseLayout(F32, out_dims, out_layout);
        SCOPED_TRACE(absl::StrCat(
            "input=", input_shape.ToString(/*print_layout=*/true),
            " output=", output_shape.ToString(/*print_layout=*/true),
            " transpose={", absl::StrJoin(transpose_dims, ","), "}"));
        ASSERT_OK_AND_ASSIGN(NormalizedTranspose normalized,
                             GetNormalizedLogicalTransposeShape(
                                 input_shape, output_shape, transpose_dims));

        // Valid, non-empty permutation of matching rank.
        ASSERT_FALSE(normalized.dimensions.empty());
        ASSERT_EQ(normalized.dimensions.size(), normalized.permutation.size());
        ASSERT_TRUE(IsPermutation(normalized.permutation));

        // Maximally merged and no degenerate dims.
        for (size_t i = 1; i < normalized.permutation.size(); ++i) {
          EXPECT_NE(normalized.permutation[i],
                    normalized.permutation[i - 1] + 1);
        }
        for (int64_t d : normalized.dimensions) {
          EXPECT_GT(d, 1);
        }

        // Normalized input/output shapes are bitcasts of the physical
        // input/output shapes.
        Shape norm_out = ShapeUtil::MakeShapeWithDescendingLayout(
            F32, normalized.dimensions);
        std::vector<int64_t> norm_in_dims = Permute(
            normalized.dimensions, InversePermutation(normalized.permutation));
        Shape norm_in =
            ShapeUtil::MakeShapeWithDescendingLayout(F32, norm_in_dims);
        ASSERT_TRUE(ShapeUtil::ReshapeIsBitcast(
            ShapeUtil::MakeShapeWithDescendingLayoutAndSamePhysicalLayout(
                input_shape),
            norm_in));
        ASSERT_TRUE(ShapeUtil::ReshapeIsBitcast(
            ShapeUtil::MakeShapeWithDescendingLayoutAndSamePhysicalLayout(
                output_shape),
            norm_out));

        // Normalization is idempotent.
        ASSERT_OK_AND_ASSIGN(NormalizedTranspose again,
                             GetNormalizedLogicalTransposeShape(
                                 norm_in, norm_out, normalized.permutation));
        EXPECT_EQ(again.dimensions, normalized.dimensions);
        EXPECT_EQ(again.permutation, normalized.permutation);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(IrEmissionUtilsTest, NormalizedTransposeExhaustiveTest,
                         ::testing::Values(std::vector<int64_t>{1, 1, 2, 3},
                                           std::vector<int64_t>{1, 2, 3, 4}));

}  // namespace gpu
}  // namespace xla
