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
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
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
