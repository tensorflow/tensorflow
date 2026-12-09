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

#include "xla/service/collective_opt_utils.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla {
namespace {

using ::testing::ElementsAre;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

class CheckUniformReplicaGroupsTest : public HloHardwareIndependentTestBase {};
TEST_F(CheckUniformReplicaGroupsTest, CheckUniformReplicaGroupsUniform) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ROOT ag = f32[16,10] all-gather(param), dimensions={0},
          replica_groups={{0,1},{2,3}}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->root_instruction());
  EXPECT_TRUE(CheckUniformReplicaGroups(ag));
}

TEST_F(CheckUniformReplicaGroupsTest, CheckUniformReplicaGroupsNonUniform) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ROOT ag = f32[16,10] all-gather(param), dimensions={0},
          replica_groups={{0,1},{2}}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->root_instruction());
  EXPECT_FALSE(CheckUniformReplicaGroups(ag));
}

TEST_F(CheckUniformReplicaGroupsTest, CheckUniformReplicaGroupsSingleGroup) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ROOT ag = f32[16,10] all-gather(param), dimensions={0},
        replica_groups={{0,1,2,3}}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->root_instruction());
  EXPECT_TRUE(CheckUniformReplicaGroups(ag));
}

class ExtractSplitDimSpecTest : public HloHardwareIndependentTestBase {};

TEST_F(ExtractSplitDimSpecTest, SingleDim) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      zero = s32[] constant(0)
      ds_index = s32[] parameter(1)
      ROOT ds = f32[8,10] dynamic-slice(param, ds_index, zero),
        dynamic_slice_sizes={8,10}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ds = module->entry_computation()->root_instruction();
  ASSERT_THAT(ds, testing::NotNull());

  std::optional<SplitDimSpec> spec =
      ExtractSplitDimSpec(*ds, /*allow_multiple_split_dims=*/false);

  ASSERT_TRUE(spec.has_value());
  EXPECT_EQ(spec->split_dim, 0);
  EXPECT_THAT(spec->split_dims, ElementsAre(0));
}

TEST_F(ExtractSplitDimSpecTest, MultipleDimOffsets) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,20] parameter(0)
      zero = s32[] constant(0)
      ds_index1 = s32[] parameter(1)
      ROOT ds = f32[8,10] dynamic-slice(param, zero, ds_index1),
        dynamic_slice_sizes={8,10}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ds = module->entry_computation()->root_instruction();
  ASSERT_THAT(ds, testing::NotNull());

  std::optional<SplitDimSpec> spec =
      ExtractSplitDimSpec(*ds, /*allow_multiple_split_dims=*/false);

  ASSERT_TRUE(spec.has_value());
  EXPECT_EQ(spec->split_dim, 1);
  EXPECT_THAT(spec->split_dims, ElementsAre(1));
}

TEST_F(ExtractSplitDimSpecTest, MultipleSplitDimsAllowed) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,20,30] parameter(0)
      zero = s32[] constant(0)
      ds_index1 = s32[] parameter(1)
      ds_index2 = s32[] parameter(2)
      ROOT ds = f32[16,10,15] dynamic-slice(param, zero, ds_index1, ds_index2),
        dynamic_slice_sizes={16,10,15}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ds = module->entry_computation()->root_instruction();
  ASSERT_THAT(ds, testing::NotNull());

  std::optional<SplitDimSpec> spec =
      ExtractSplitDimSpec(*ds, /*allow_multiple_split_dims=*/true);

  ASSERT_TRUE(spec.has_value());
  EXPECT_EQ(spec->split_dim, 1);
  EXPECT_THAT(spec->split_dims, ElementsAre(1, 2));
}

TEST_F(ExtractSplitDimSpecTest, MultipleSplitDimsNonConsecutive) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,20,30] parameter(0)
      ds_index0 = s32[] parameter(1)
      zero = s32[] constant(0)
      ds_index2 = s32[] parameter(2)
      ROOT ds = f32[8,20,15] dynamic-slice(param, ds_index0, zero, ds_index2),
        dynamic_slice_sizes={8,20,15}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ds = module->entry_computation()->root_instruction();
  ASSERT_THAT(ds, testing::NotNull());

  std::optional<SplitDimSpec> spec =
      ExtractSplitDimSpec(*ds, /*allow_multiple_split_dims=*/true);

  EXPECT_FALSE(spec.has_value());
}

TEST_F(ExtractSplitDimSpecTest, MultipleSplitDimsNotAllowed) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,20,30] parameter(0)
      zero = s32[] constant(0)
      ds_index1 = s32[] parameter(1)
      ds_index2 = s32[] parameter(2)
      ROOT ds = f32[16,10,15] dynamic-slice(param, zero, ds_index1, ds_index2),
        dynamic_slice_sizes={16,10,15}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ds = module->entry_computation()->root_instruction();
  ASSERT_THAT(ds, testing::NotNull());

  std::optional<SplitDimSpec> spec =
      ExtractSplitDimSpec(*ds, /*allow_multiple_split_dims=*/false);

  EXPECT_FALSE(spec.has_value());
}

TEST_F(ExtractSplitDimSpecTest, NoSplitDimFound) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      zero = s32[] constant(0)
      ROOT ds = f32[16,10] dynamic-slice(param, zero, zero),
        dynamic_slice_sizes={16,10}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ds = module->entry_computation()->root_instruction();
  ASSERT_THAT(ds, testing::NotNull());

  std::optional<SplitDimSpec> spec =
      ExtractSplitDimSpec(*ds, /*allow_multiple_split_dims=*/false);

  ASSERT_TRUE(spec.has_value());
  EXPECT_EQ(spec->split_dim, -1);
  EXPECT_TRUE(spec->split_dims.empty());
}

class FindUniqueDynamicSliceUserFromCollectiveTest
    : public HloHardwareIndependentTestBase {};

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest, CaptureDsAllGatger) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0}, replica_groups={{0,1}}
      zero = s32[] constant(0)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[16,10] dynamic-slice(ag, slice_index, zero),
        dynamic_slice_sizes={16,10}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->GetInstructionWithName("ag"));
  ASSERT_THAT(ag, testing::NotNull());

  std::optional<CollectiveUsers> result =
      FindUniqueDynamicSliceUserFromCollective(
          ag, /*allow_multiple_users=*/false,
          /*allow_intervening_reshape=*/false,
          /*allow_intervening_bitcast=*/false);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->dynamic_slice->opcode(), HloOpcode::kDynamicSlice);
  EXPECT_EQ(result->dynamic_slice->name(), "ds");
  EXPECT_EQ(result->bitcast, nullptr);
  EXPECT_EQ(result->reshape, nullptr);
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest,
       CaptureDsReshapeAllGather) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0}, replica_groups={{0,1}}
      reshape = f32[320] reshape(ag)
      zero = s32[] constant(0)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[160] dynamic-slice(reshape, slice_index),
        dynamic_slice_sizes={160}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->GetInstructionWithName("ag"));
  ASSERT_THAT(ag, testing::NotNull());
  std::optional<CollectiveUsers> result =
      FindUniqueDynamicSliceUserFromCollective(
          ag, /*allow_multiple_users=*/false,
          /*allow_intervening_reshape=*/true,
          /*allow_intervening_bitcast=*/false);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->dynamic_slice->opcode(), HloOpcode::kDynamicSlice);
  EXPECT_EQ(result->dynamic_slice->name(), "ds");
  EXPECT_NE(result->reshape, nullptr);
  EXPECT_EQ(result->reshape->name(), "reshape");
  EXPECT_EQ(result->bitcast, nullptr);
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest, WithBitcast) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0}, replica_groups={{0,1}}
      bitcast = f32[32,10] bitcast(ag)
      zero = s32[] constant(0)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[16,10] dynamic-slice(bitcast, slice_index, zero),
        dynamic_slice_sizes={16,10}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->GetInstructionWithName("ag"));
  ASSERT_THAT(ag, testing::NotNull());

  std::optional<CollectiveUsers> result =
      FindUniqueDynamicSliceUserFromCollective(
          ag, /*allow_multiple_users=*/false,
          /*allow_intervening_reshape=*/false,
          /*allow_intervening_bitcast=*/true);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->dynamic_slice->opcode(), HloOpcode::kDynamicSlice);
  EXPECT_EQ(result->dynamic_slice->name(), "ds");
  EXPECT_NE(result->bitcast, nullptr);
  EXPECT_EQ(result->bitcast->name(), "bitcast");
  EXPECT_EQ(result->reshape, nullptr);
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest, WithReshapeAndBitcast) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0}, replica_groups={{0,1}}
      reshape = f32[320] reshape(ag)
      bitcast = f32[320] bitcast(reshape)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[160] dynamic-slice(bitcast, slice_index),
        dynamic_slice_sizes={160}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->GetInstructionWithName("ag"));
  ASSERT_THAT(ag, testing::NotNull());

  std::optional<CollectiveUsers> result =
      FindUniqueDynamicSliceUserFromCollective(
          ag, /*allow_multiple_users=*/false,
          /*allow_intervening_reshape=*/true,
          /*allow_intervening_bitcast=*/true);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->dynamic_slice->opcode(), HloOpcode::kDynamicSlice);
  EXPECT_EQ(result->dynamic_slice->name(), "ds");
  EXPECT_NE(result->reshape, nullptr);
  EXPECT_EQ(result->reshape->name(), "reshape");
  EXPECT_NE(result->bitcast, nullptr);
  EXPECT_EQ(result->bitcast->name(), "bitcast");
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest, MultipleUsersWithReshape) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0}, replica_groups={{0,1}}
      neg = f32[32,10] negate(ag)
      reshape = f32[320] reshape(ag)
      bitcast = f32[320] bitcast(reshape)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[160] dynamic-slice(bitcast, slice_index),
        dynamic_slice_sizes={160}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->GetInstructionWithName("ag"));
  ASSERT_THAT(ag, testing::NotNull());

  std::optional<CollectiveUsers> result =
      FindUniqueDynamicSliceUserFromCollective(
          ag, /*allow_multiple_users=*/true,
          /*allow_intervening_reshape=*/true,
          /*allow_intervening_bitcast=*/true);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->dynamic_slice->opcode(), HloOpcode::kDynamicSlice);
  EXPECT_EQ(result->dynamic_slice->name(), "ds");
  EXPECT_NE(result->reshape, nullptr);
  EXPECT_EQ(result->reshape->name(), "reshape");
  EXPECT_NE(result->bitcast, nullptr);
  EXPECT_EQ(result->bitcast->name(), "bitcast");
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest, WithElementwise) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule test
    sum {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT add = f32[] add(a, b)
    }
    ENTRY main {
      param = f32[32,10] parameter(0)
      scale = f32[] parameter(1)
      ar = f32[32,10] all-reduce(param), replica_groups={{0,1}}, to_apply=sum
      scale_bcast = f32[32,10] broadcast(scale), dimensions={}
      scaled = f32[32,10] multiply(ar, scale_bcast)
      copy = f32[32,10] copy(scaled)
      zero = s32[] constant(0)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[16,10] dynamic-slice(copy, slice_index, zero),
        dynamic_slice_sizes={16,10}
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllReduceInstruction* ar = Cast<HloAllReduceInstruction>(
      module->entry_computation()->GetInstructionWithName("ar"));
  ASSERT_THAT(ar, testing::NotNull());

  std::optional<CollectiveUsers> result =
      FindUniqueDynamicSliceUserFromCollective(
          ar, /*allow_multiple_users=*/false,
          /*allow_intervening_reshape=*/true,
          /*allow_intervening_bitcast=*/false,
          /*allow_intervening_elementwise=*/true);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->dynamic_slice->name(), "ds");
  ASSERT_EQ(result->elementwise.size(), 2);
  EXPECT_EQ(result->elementwise[0]->name(), "scaled");
  EXPECT_EQ(result->elementwise[1]->name(), "copy");
  EXPECT_EQ(result->bitcast, nullptr);
  EXPECT_EQ(result->reshape, nullptr);

  // The chain is not looked through unless requested.
  EXPECT_FALSE(FindUniqueDynamicSliceUserFromCollective(
                   ar, /*allow_multiple_users=*/false,
                   /*allow_intervening_reshape=*/true,
                   /*allow_intervening_bitcast=*/false)
                   .has_value());
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest,
       ElementwiseWithNonScalarOperand) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule test
    sum {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT add = f32[] add(a, b)
    }
    ENTRY main {
      param = f32[32,10] parameter(0)
      ar = f32[32,10] all-reduce(param), replica_groups={{0,1}}, to_apply=sum
      scaled = f32[32,10] multiply(ar, param)
      zero = s32[] constant(0)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[16,10] dynamic-slice(scaled, slice_index, zero),
        dynamic_slice_sizes={16,10}
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllReduceInstruction* ar = Cast<HloAllReduceInstruction>(
      module->entry_computation()->GetInstructionWithName("ar"));
  ASSERT_THAT(ar, testing::NotNull());

  EXPECT_FALSE(FindUniqueDynamicSliceUserFromCollective(
                   ar, /*allow_multiple_users=*/false,
                   /*allow_intervening_reshape=*/false,
                   /*allow_intervening_bitcast=*/false,
                   /*allow_intervening_elementwise=*/true)
                   .has_value());
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest,
       ElementwiseFollowedByReshape) {
  // A reshape after the elementwise operations is not supported.
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule test
    sum {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT add = f32[] add(a, b)
    }
    ENTRY main {
      param = f32[32,10] parameter(0)
      ar = f32[32,10] all-reduce(param), replica_groups={{0,1}}, to_apply=sum
      negated = f32[32,10] negate(ar)
      reshape = f32[320] reshape(negated)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[160] dynamic-slice(reshape, slice_index),
        dynamic_slice_sizes={160}
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllReduceInstruction* ar = Cast<HloAllReduceInstruction>(
      module->entry_computation()->GetInstructionWithName("ar"));
  ASSERT_THAT(ar, testing::NotNull());

  EXPECT_FALSE(FindUniqueDynamicSliceUserFromCollective(
                   ar, /*allow_multiple_users=*/false,
                   /*allow_intervening_reshape=*/true,
                   /*allow_intervening_bitcast=*/false,
                   /*allow_intervening_elementwise=*/true)
                   .has_value());
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest, ElementwiseIsRoot) {
  // An elementwise operation that is the root of the computation stays live,
  // so it is not looked through even if the dynamic-slice is its only user.
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule test
    sum {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT add = f32[] add(a, b)
    }
    ENTRY main {
      param = f32[32,10] parameter(0)
      ar = f32[32,10] all-reduce(param), replica_groups={{0,1}}, to_apply=sum
      ROOT negated = f32[32,10] negate(ar)
      zero = s32[] constant(0)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ds = f32[16,10] dynamic-slice(negated, slice_index, zero),
        dynamic_slice_sizes={16,10}
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllReduceInstruction* ar = Cast<HloAllReduceInstruction>(
      module->entry_computation()->GetInstructionWithName("ar"));
  ASSERT_THAT(ar, testing::NotNull());

  EXPECT_FALSE(FindUniqueDynamicSliceUserFromCollective(
                   ar, /*allow_multiple_users=*/false,
                   /*allow_intervening_reshape=*/false,
                   /*allow_intervening_bitcast=*/false,
                   /*allow_intervening_elementwise=*/true)
                   .has_value());
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest,
       CollectiveIsRootWithElementwiseUser) {
  // A collective that is the root of the computation stays live, so its
  // elementwise user is not looked through.
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule test
    sum {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT add = f32[] add(a, b)
    }
    ENTRY main {
      param = f32[32,10] parameter(0)
      ROOT ar = f32[32,10] all-reduce(param), replica_groups={{0,1}},
        to_apply=sum
      negated = f32[32,10] negate(ar)
      zero = s32[] constant(0)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ds = f32[16,10] dynamic-slice(negated, slice_index, zero),
        dynamic_slice_sizes={16,10}
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllReduceInstruction* ar = Cast<HloAllReduceInstruction>(
      module->entry_computation()->GetInstructionWithName("ar"));
  ASSERT_THAT(ar, testing::NotNull());

  EXPECT_FALSE(FindUniqueDynamicSliceUserFromCollective(
                   ar, /*allow_multiple_users=*/false,
                   /*allow_intervening_reshape=*/false,
                   /*allow_intervening_bitcast=*/false,
                   /*allow_intervening_elementwise=*/true)
                   .has_value());
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest, ElementwiseFusion) {
  // An elementwise fusion is not looked through: it cannot be re-created with
  // a different shape, as its fused computation keeps the original shapes.
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule test
    sum {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT add = f32[] add(a, b)
    }
    fused_negate {
      p = f32[32,10] parameter(0)
      ROOT negate = f32[32,10] negate(p)
    }
    ENTRY main {
      param = f32[32,10] parameter(0)
      ar = f32[32,10] all-reduce(param), replica_groups={{0,1}}, to_apply=sum
      negated = f32[32,10] fusion(ar), kind=kLoop, calls=fused_negate
      zero = s32[] constant(0)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[16,10] dynamic-slice(negated, slice_index, zero),
        dynamic_slice_sizes={16,10}
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllReduceInstruction* ar = Cast<HloAllReduceInstruction>(
      module->entry_computation()->GetInstructionWithName("ar"));
  ASSERT_THAT(ar, testing::NotNull());

  EXPECT_FALSE(FindUniqueDynamicSliceUserFromCollective(
                   ar, /*allow_multiple_users=*/false,
                   /*allow_intervening_reshape=*/false,
                   /*allow_intervening_bitcast=*/false,
                   /*allow_intervening_elementwise=*/true)
                   .has_value());
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest, NoDynamicSlice) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0}, replica_groups={{0,1}}
      ROOT neg = f32[32,10] negate(ag)
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->GetInstructionWithName("ag"));
  ASSERT_THAT(ag, testing::NotNull());

  std::optional<CollectiveUsers> result =
      FindUniqueDynamicSliceUserFromCollective(
          ag, /*allow_multiple_users=*/false,
          /*allow_intervening_reshape=*/true,
          /*allow_intervening_bitcast=*/true);
  EXPECT_FALSE(result.has_value());
}

TEST_F(FindUniqueDynamicSliceUserFromCollectiveTest,
       InterveningOpWithMultipleUsers) {
  constexpr absl::string_view hlo_string = R"(
    HloModule test
    ENTRY main {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0}, replica_groups={{0,1}}
      reshape = f32[320] reshape(ag)
      neg = f32[320] negate(reshape)
      replica_id = u32[] replica-id()
      slice_index = s32[] convert(replica_id)
      ROOT ds = f32[160] dynamic-slice(reshape, slice_index),
        dynamic_slice_sizes={160}
    }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->GetInstructionWithName("ag"));
  ASSERT_THAT(ag, testing::NotNull());

  std::optional<CollectiveUsers> result =
      FindUniqueDynamicSliceUserFromCollective(
          ag, /*allow_multiple_users=*/true,
          /*allow_intervening_reshape=*/true,
          /*allow_intervening_bitcast=*/true);
  EXPECT_FALSE(result.has_value());
}

using GetIndicesSpecForDynamicSliceWithMultiplyTest =
    HloHardwareIndependentTestBase;

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest, SingleRgMatch) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY main {
      param = f32[1,1,1024] parameter(0)
      ag = f32[4,1,1024] all-gather(param), replica_groups={{0,1,2,3}},
        dimensions={0}
      const = s32[4]{0} constant({0, 6, 4, 2})
      pid = u32[] partition-id()
      ds_offset = s32[] dynamic-slice(const, pid), dynamic_slice_sizes={1}
      ROOT ds = f32[1,1,1024] dynamic-slice(ag, ds_offset, s32[] constant(0),
        s32[] constant(0)), dynamic_slice_sizes={1,1,1024}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  ASSERT_NE(ag, nullptr);
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("ds_offset");
  ASSERT_NE(ds_offset, nullptr);
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/1);
  ASSERT_TRUE(indices_spec.has_value());
  EXPECT_EQ(indices_spec.value().per_replica_group_offsets.size(), 1);
  EXPECT_THAT(
      indices_spec.value().per_replica_group_offsets[0],
      UnorderedElementsAre(Pair(0, 0), Pair(6, 1), Pair(4, 2), Pair(2, 3)));
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest, SingleRgWithReshape) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY main {
      param = f32[1,1,1024] parameter(0)
      ag = f32[4,1,1024] all-gather(param), replica_groups={{0,1,2,3}},
        dimensions={0}
      const = s32[4]{0} constant({0, 6, 4, 2})
      pid = u32[] partition-id()
      ds_offset = s32[] dynamic-slice(const, pid), dynamic_slice_sizes={1}
      ds_offset_reshape = s32[] reshape(ds_offset)
      ROOT ds = f32[1,1,1024] dynamic-slice(ag, ds_offset, s32[] constant(0),
        s32[] constant(0)), dynamic_slice_sizes={1,1,1024}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  ASSERT_NE(ag, nullptr);
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("ds_offset");
  ASSERT_NE(ds_offset, nullptr);
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/1);
  ASSERT_TRUE(indices_spec.has_value());
  EXPECT_EQ(indices_spec.value().per_replica_group_offsets.size(), 1);
  EXPECT_THAT(
      indices_spec.value().per_replica_group_offsets[0],
      UnorderedElementsAre(Pair(0, 0), Pair(6, 1), Pair(4, 2), Pair(2, 3)));
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest, MultiRgsUnordered) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY main {
      param = f32[1,1,1024] parameter(0)
      ag = f32[8,1,1024] all-gather(param),
        replica_groups={{0,1,2,3},{4,5,6,7}}, dimensions={0}
      const = s32[8]{0} constant({0, 6, 4, 2, 0, 4, 6, 2})
      pid = u32[] partition-id()
      ds_offset = s32[] dynamic-slice(const, pid), dynamic_slice_sizes={1}
      ds_offset_reshape = s32[] reshape(ds_offset)
      ROOT ds = f32[1,1,1024] dynamic-slice(ag, ds_offset,
        s32[] constant(0), s32[] constant(0)), dynamic_slice_sizes={1,1,1024}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("ds_offset");
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/1);
  ASSERT_TRUE(indices_spec.has_value());
  EXPECT_EQ(indices_spec.value().per_replica_group_offsets.size(), 2);
  EXPECT_THAT(
      indices_spec.value().per_replica_group_offsets[0],
      UnorderedElementsAre(Pair(0, 0), Pair(6, 1), Pair(4, 2), Pair(2, 3)));
  EXPECT_THAT(
      indices_spec.value().per_replica_group_offsets[1],
      UnorderedElementsAre(Pair(0, 4), Pair(6, 6), Pair(4, 5), Pair(2, 7)));
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest, SingleRg8Replicas) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY entry {
      p = f32[32,8,128] parameter(0)
      ag = f32[256,8,128] all-gather(p), replica_groups={{0,1,2,3,4,5,6,7}},
        dimensions={0}, channel_id=1, use_global_device_ids=true
      pid = u32[] partition-id()
      permuted_idx_list = s32[8]{0} constant({224,192,160,128,96,64,32,0})
      offset = s32[1] dynamic-slice(permuted_idx_list, pid),
        dynamic_slice_sizes={1}
      offset_reshape = s32[] reshape(offset)
      zero = s32[] constant(0)
      ROOT ds = f32[32,8,128] dynamic-slice(ag, offset_reshape, zero, zero),
        dynamic_slice_sizes={32,8,128}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("offset_reshape");
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/32);
  ASSERT_TRUE(indices_spec.has_value());
  EXPECT_EQ(indices_spec.value().per_replica_group_offsets.size(), 1);
  EXPECT_THAT(indices_spec.value().per_replica_group_offsets[0],
              UnorderedElementsAre(Pair(0, 7), Pair(32, 6), Pair(64, 5),
                                   Pair(96, 4), Pair(128, 3), Pair(160, 2),
                                   Pair(192, 1), Pair(224, 0)));
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest, SingleRgMultiply) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY main {
      param = f32[2,1,1024] parameter(0)
      ag = f32[8,1,1024] all-gather(param), replica_groups={{0,1,2,3}},
        dimensions={0}
      const = s32[4]{0} constant({3, 2, 1, 0})
      pid = u32[] partition-id()
      ds_offset = s32[1]{0} dynamic-slice(const, pid), dynamic_slice_sizes={1}
      constant.2 = s32[1]{0} constant({2})
      ds_offset_mul = s32[1]{0} multiply(ds_offset, constant.2)
      reshape = s32[] reshape(ds_offset_mul)
      ROOT ds = f32[2,1,1024] dynamic-slice(ag, reshape, s32[] constant(0),
        s32[] constant(0)), dynamic_slice_sizes={2,1,1024}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  ASSERT_NE(ag, nullptr);
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("reshape");
  ASSERT_NE(ds_offset, nullptr);
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/2);
  ASSERT_TRUE(indices_spec.has_value());
  EXPECT_EQ(indices_spec.value().per_replica_group_offsets.size(), 1);
  EXPECT_THAT(
      indices_spec.value().per_replica_group_offsets[0],
      UnorderedElementsAre(Pair(6, 0), Pair(4, 1), Pair(2, 2), Pair(0, 3)));
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest, UnmatchedNotMultiply) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY main {
      param = f32[2,1,1024] parameter(0)
      ag = f32[8,1,1024] all-gather(param), replica_groups={{0,1,2,3}},
        dimensions={0}
      const = s32[4]{0} constant({3, 2, 1, 0})
      pid = u32[] partition-id()
      ds_offset = s32[1]{0} dynamic-slice(const, pid), dynamic_slice_sizes={1}
      constant.2 = s32[1]{0} constant({2})
      ds_offset_add = s32[1]{0} add(ds_offset, constant.2)
      reshape = s32[] reshape(ds_offset_add)
      ROOT ds = f32[2,1,1024] dynamic-slice(ag, reshape, s32[] constant(0),
        s32[] constant(0)), dynamic_slice_sizes={2,1,1024}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  ASSERT_NE(ag, nullptr);
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("reshape");
  ASSERT_NE(ds_offset, nullptr);
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/2);
  ASSERT_FALSE(indices_spec.has_value());
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest, MultiRgsWithMultiply) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY main {
      param = f32[4,1,1024] parameter(0)
      ag = f32[16,1,1024] all-gather(param),
        replica_groups={{0,1,2,3},{4,5,6,7}}, dimensions={0}
      const = s32[8]{0} constant({2, 3, 1, 0, 3, 2, 1, 0})
      pid = u32[] partition-id()
      ds_offset = s32[] dynamic-slice(const, pid), dynamic_slice_sizes={1}
      constant.4 = s32[1]{0} constant({4})
      ds_offset_mul = s32[1]{0} multiply(ds_offset, constant.4)
      reshape = s32[] reshape(ds_offset_mul)
      ROOT ds = f32[4,1,1024] dynamic-slice(ag, reshape,
        s32[] constant(0), s32[] constant(0)), dynamic_slice_sizes={4,1,1024}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("reshape");
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/4);
  ASSERT_TRUE(indices_spec.has_value());
  EXPECT_EQ(indices_spec.value().per_replica_group_offsets.size(), 2);
  EXPECT_THAT(
      indices_spec.value().per_replica_group_offsets[0],
      UnorderedElementsAre(Pair(8, 0), Pair(12, 1), Pair(4, 2), Pair(0, 3)));
  EXPECT_THAT(
      indices_spec.value().per_replica_group_offsets[1],
      UnorderedElementsAre(Pair(12, 4), Pair(8, 5), Pair(4, 6), Pair(0, 7)));
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest,
       UnmatchedNotMultiplyArray) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY main {
      param = f32[2,1,1024] parameter(0)
      ag = f32[8,1,1024] all-gather(param), replica_groups={{0,1,2,3}},
        dimensions={0}
      const = s32[4]{0} constant({3, 2, 1, 0})
      pid = u32[] partition-id()
      ds_offset = s32[1]{0} dynamic-slice(const, pid), dynamic_slice_sizes={1}
      constant.2 = s32[1]{0} constant({2})
      constant.3 = s32[1]{0} constant({10})
      ds_offset_add = s32[1]{0} multiply(constant.3, constant.2)
      reshape = s32[] reshape(ds_offset_add)
      ROOT ds = f32[2,1,1024] dynamic-slice(ag, reshape, s32[] constant(0),
        s32[] constant(0)), dynamic_slice_sizes={2,1,1024}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  ASSERT_NE(ag, nullptr);
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("reshape");
  ASSERT_NE(ds_offset, nullptr);
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/2);
  ASSERT_FALSE(indices_spec.has_value());
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest,
       UnmatchedNotMultiplyNonShardSize) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY main {
      param = f32[2,1,1024] parameter(0)
      ag = f32[8,1,1024] all-gather(param), replica_groups={{0,1,2,3}},
        dimensions={0}
      const = s32[4]{0} constant({3, 2, 1, 0})
      pid = u32[] partition-id()
      ds_offset = s32[1]{0} dynamic-slice(const, pid), dynamic_slice_sizes={1}
      constant.2 = s32[1]{0} constant({3})
      ds_offset_add = s32[1]{0} multiply(ds_offset, constant.2)
      reshape = s32[] reshape(ds_offset_add)
      ROOT ds = f32[2,1,1024] dynamic-slice(ag, reshape, s32[] constant(0),
        s32[] constant(0)), dynamic_slice_sizes={2,1,1024}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  ASSERT_NE(ag, nullptr);
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("reshape");
  ASSERT_NE(ds_offset, nullptr);
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/2);
  ASSERT_FALSE(indices_spec.has_value());
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest, TableIndexOutOfBounds) {
  // Partition ids 2 and 3 index past the end of the two-element table.
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY main {
      param = f32[1,1,1024] parameter(0)
      ag = f32[4,1,1024] all-gather(param), replica_groups={{0,1,2,3}},
        dimensions={0}
      const = s32[2]{0} constant({0, 2})
      pid = u32[] partition-id()
      ds_offset = s32[] dynamic-slice(const, pid), dynamic_slice_sizes={1}
      ROOT ds = f32[1,1,1024] dynamic-slice(ag, ds_offset, s32[] constant(0),
        s32[] constant(0)), dynamic_slice_sizes={1,1,1024}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  ASSERT_NE(ag, nullptr);
  HloInstruction* ds_offset =
      module->entry_computation()->GetInstructionWithName("ds_offset");
  ASSERT_NE(ds_offset, nullptr);
  auto map_id = [](const HloInstruction* hlo, int64_t id) {
    return (hlo->opcode() == HloOpcode::kPartitionId) ? id : -1;
  };
  std::optional<PartitionOffsetSpec> indices_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(ag), ds_offset, map_id,
          /*split_dim_size=*/1);
  EXPECT_FALSE(indices_spec.has_value());
}

TEST_F(GetIndicesSpecForDynamicSliceWithMultiplyTest,
       MultiplyAndVLogEdgeCases) {
  auto map_pid = [](const HloInstruction* hlo, int64_t id) -> int64_t {
    return hlo->opcode() == HloOpcode::kPartitionId ? id : -1;
  };

  // 1. multiplier == 0 is rejected cleanly (no SIGFPE).
  constexpr absl::string_view kZeroMultHlo = R"hlo(
    HloModule zero_mult
    ENTRY %main {
      %p = f32[32,8] parameter(0)
      %ag = f32[128,8] all-gather(%p), dimensions={0}, channel_id=1,
        replica_groups={{0,1,2,3}}, use_global_device_ids=true
      %pid = u32[] partition-id()
      %table = s32[4]{0} constant({0,1,2,3})
      %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
      %id_s = s32[] reshape(%id)
      %zero = s32[] constant(0)
      %offset = s32[] multiply(%id_s, %zero)
      ROOT %ds = f32[32,8] dynamic-slice(%ag, %offset, %zero),
        dynamic_slice_sizes={32,8}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m0,
                       ParseAndReturnVerifiedModule(kZeroMultHlo));
  EXPECT_EQ(GetIndicesSpecForDynamicSliceWithMultiply(
                Cast<HloAllGatherInstruction>(
                    m0->entry_computation()->GetInstructionWithName("ag")),
                m0->entry_computation()->GetInstructionWithName("offset"),
                map_pid, /*split_dim_size=*/32),
            std::nullopt);

  // 2. Negative multiplier is rejected cleanly.
  constexpr absl::string_view kNegMultHlo = R"hlo(
    HloModule neg_mult
    ENTRY %main {
      %p = f32[32,8] parameter(0)
      %ag = f32[128,8] all-gather(%p), dimensions={0}, channel_id=1,
        replica_groups={{0,1,2,3}}, use_global_device_ids=true
      %pid = u32[] partition-id()
      %table = s32[4]{0} constant({0,1,2,3})
      %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
      %id_s = s32[] reshape(%id)
      %neg = s32[] constant(-2)
      %offset = s32[] multiply(%id_s, %neg)
      %zero = s32[] constant(0)
      ROOT %ds = f32[32,8] dynamic-slice(%ag, %offset, %zero),
        dynamic_slice_sizes={32,8}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m_neg,
                       ParseAndReturnVerifiedModule(kNegMultHlo));
  EXPECT_EQ(GetIndicesSpecForDynamicSliceWithMultiply(
                Cast<HloAllGatherInstruction>(
                    m_neg->entry_computation()->GetInstructionWithName("ag")),
                m_neg->entry_computation()->GetInstructionWithName("offset"),
                map_pid, /*split_dim_size=*/32),
            std::nullopt);

  // 3. u64 multiplier > INT64_MAX returns nullopt without null-optional deref
  //    even under --vmodule=collective_opt_utils=2.
  constexpr absl::string_view kBigU64Hlo = R"hlo(
    HloModule big_u64
    ENTRY %main {
      %p = f32[32,8] parameter(0)
      %ag = f32[128,8] all-gather(%p), dimensions={0}, channel_id=1,
        replica_groups={{0,1,2,3}}, use_global_device_ids=true
      %pid = u32[] partition-id()
      %table = s32[4]{0} constant({0,1,2,3})
      %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
      %id_u64 = u64[] convert(s32[] reshape(%id))
      %big = u64[] constant(9223372036854775808)
      %offset = u64[] multiply(%id_u64, %big)
      %zero = u64[] constant(0)
      ROOT %ds = f32[32,8] dynamic-slice(%ag, %offset, %zero),
        dynamic_slice_sizes={32,8}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m1,
                       ParseAndReturnVerifiedModule(kBigU64Hlo));
  EXPECT_EQ(GetIndicesSpecForDynamicSliceWithMultiply(
                Cast<HloAllGatherInstruction>(
                    m1->entry_computation()->GetInstructionWithName("ag")),
                m1->entry_computation()->GetInstructionWithName("offset"),
                map_pid, /*split_dim_size=*/32),
            std::nullopt);

  // 4. kIota table lookup works cleanly under --vmodule=collective_opt_utils=2
  //    without calling literal() on kIota.
  constexpr absl::string_view kIotaTableHlo = R"hlo(
    HloModule iota_table
    ENTRY %main {
      %p = f32[32,8] parameter(0)
      %ag = f32[128,8] all-gather(%p), dimensions={0}, channel_id=1,
        replica_groups={{0,1,2,3}}, use_global_device_ids=true
      %pid = u32[] partition-id()
      %table = s32[4]{0} iota(), iota_dimension=0
      %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
      %id_s = s32[] reshape(%id)
      %mult = s32[] constant(32)
      %offset = s32[] multiply(%id_s, %mult)
      %zero = s32[] constant(0)
      ROOT %ds = f32[32,8] dynamic-slice(%ag, %offset, %zero),
        dynamic_slice_sizes={32,8}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m_iota,
                       ParseAndReturnVerifiedModule(kIotaTableHlo));
  std::optional<PartitionOffsetSpec> iota_spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(
              m_iota->entry_computation()->GetInstructionWithName("ag")),
          m_iota->entry_computation()->GetInstructionWithName("offset"),
          map_pid, /*split_dim_size=*/32);
  ASSERT_TRUE(iota_spec.has_value());
  EXPECT_THAT(
      iota_spec->per_replica_group_offsets[0],
      UnorderedElementsAre(Pair(0, 0), Pair(32, 1), Pair(64, 2), Pair(96, 3)));

  // 5. u32 * u32 wraps in 32-bit unsigned arithmetic without signed int64_t UB.
  constexpr absl::string_view kU32OverflowHlo = R"hlo(
    HloModule u32_overflow
    ENTRY %main {
      %p = f32[32,8] parameter(0)
      %ag = f32[64,8] all-gather(%p), dimensions={0}, channel_id=1,
        replica_groups={{0,1}}, use_global_device_ids=true
      %pid = u32[] partition-id()
      %table = u32[2]{0} constant({0,4294967295})
      %id = u32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
      %id_s = u32[] reshape(%id)
      %mult = u32[] constant(3000000000)
      %offset = u32[] multiply(%id_s, %mult)
      %zero = u32[] constant(0)
      ROOT %ds = f32[32,8] dynamic-slice(%ag, %offset, %zero),
        dynamic_slice_sizes={32,8}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m2,
                       ParseAndReturnVerifiedModule(kU32OverflowHlo));
  std::optional<PartitionOffsetSpec> spec =
      GetIndicesSpecForDynamicSliceWithMultiply(
          Cast<HloAllGatherInstruction>(
              m2->entry_computation()->GetInstructionWithName("ag")),
          m2->entry_computation()->GetInstructionWithName("offset"), map_pid,
          /*split_dim_size=*/3000000000);
  ASSERT_TRUE(spec.has_value());
  EXPECT_THAT(spec->per_replica_group_offsets[0],
              UnorderedElementsAre(Pair(0, 0), Pair(1294967296, 1)));
}

using EvaluateOffsetClampOrderTest = HloHardwareIndependentTestBase;

TEST_F(EvaluateOffsetClampOrderTest, InvertedClampBoundsFollowHloOrder) {
  constexpr absl::string_view kHloString = R"(
    HloModule test
    ENTRY main {
      param = f32[1] parameter(0)
      ag = f32[2] all-gather(param), dimensions={0}, replica_groups={{0,1}}
      rid = s32[] convert(u32[] replica-id())
      clamp = s32[] clamp(s32[] constant(0), rid, s32[] constant(-1))
      offset = s32[] subtract(rid, clamp)
      ROOT ds = f32[1] dynamic-slice(ag, offset), dynamic_slice_sizes={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHloString, /*replica_count=*/2));
  const auto* ag = Cast<HloAllGatherInstruction>(
      module->entry_computation()->GetInstructionWithName("ag"));
  EXPECT_FALSE(AllGatherDynamicSliceCancellation(ag, /*num_partitions=*/1,
                                                 /*num_replicas=*/2)
                   .has_value());
}

class MatchPermutedSliceAndPartitionOffsetTest
    : public HloHardwareIndependentTestBase {};

TEST_F(MatchPermutedSliceAndPartitionOffsetTest,
       MatchPermutedSliceAndPartitionOffsetSingleReplicaGroup) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY entry {
      p = f32[32,8,128] parameter(0)
      ag = f32[256,8,128] all-gather(p), replica_groups={{0,1,2,3,4,5,6,7}},
        dimensions={0}, channel_id=1, use_global_device_ids=true
      pid = u32[] partition-id()
      permuted_idx_list = s32[8]{0} constant({224,192,160,128,96, 64,32,0})
      offset = s32[1] dynamic-slice(permuted_idx_list, pid),
        dynamic_slice_sizes={1}
      offset_reshape = s32[] reshape(offset)
      zero = s32[] constant(0)
      ROOT ds = f32[32,8,128] dynamic-slice(ag, offset_reshape, zero, zero),
        dynamic_slice_sizes={32,8,128}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  const HloAllGatherInstruction* ag_instr = Cast<HloAllGatherInstruction>(ag);

  std::optional<AllGatherDynamicSliceMatchSpec> spec =
      MatchPermutedSliceAndPartitionOffset(
          ag_instr, 8, 1, HloPredicateIsOp<HloOpcode::kPartitionId>,
          /*allow_multiple_users=*/false);

  ASSERT_TRUE(spec.has_value());
  EXPECT_THAT(spec->permutation_pairs,
              ElementsAre(Pair(0, 7), Pair(1, 6), Pair(2, 5), Pair(3, 4),
                          Pair(4, 3), Pair(5, 2), Pair(6, 1), Pair(7, 0)));
}

TEST_F(MatchPermutedSliceAndPartitionOffsetTest,
       MatchPermutedSliceAndPartitionOffsetMultipleReplicaGroups) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module
    ENTRY entry {
      p = f32[1,4,32] parameter(0)
      ag = f32[1,16,32] all-gather(p), replica_groups={{0,1,2,3},{4,5,6,7}},
        dimensions={1}, channel_id=1, use_global_device_ids=true
      pid = u32[] partition-id()
      permuted_idx_list = s32[8]{0} constant({12,8,4,0,8,4,12,0})
      offset = s32[1] dynamic-slice(permuted_idx_list, pid),
        dynamic_slice_sizes={1}
      offset_reshape = s32[] reshape(offset)
      zero = s32[] constant(0)
      ROOT ds = f32[1,4,32] dynamic-slice(ag, zero, offset_reshape, zero),
        dynamic_slice_sizes={1,4,32}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  const HloAllGatherInstruction* ag_instr = Cast<HloAllGatherInstruction>(ag);

  std::optional<AllGatherDynamicSliceMatchSpec> spec =
      MatchPermutedSliceAndPartitionOffset(
          ag_instr, 8, 1, HloPredicateIsOp<HloOpcode::kPartitionId>,
          /*allow_multiple_users=*/false);

  ASSERT_TRUE(spec.has_value());
  EXPECT_THAT(spec->permutation_pairs,
              ElementsAre(Pair(0, 3), Pair(1, 2), Pair(2, 1), Pair(3, 0),
                          Pair(4, 7), Pair(5, 5), Pair(6, 4), Pair(7, 6)));
}

TEST_F(MatchPermutedSliceAndPartitionOffsetTest,
       NonAscendingReplicaGroupsEmitSortedPairs) {
  constexpr absl::string_view kHloString = R"hlo(
    HloModule module
    ENTRY entry {
      p = f32[1,4,32] parameter(0)
      ag = f32[1,16,32] all-gather(p), replica_groups={{6,4,7,5},{2,0,3,1}},
        dimensions={1}, channel_id=1, use_global_device_ids=true
      pid = u32[] partition-id()
      permuted_idx_list = s32[8]{0} constant({8,0,12,4,0,8,4,12})
      offset = s32[1] dynamic-slice(permuted_idx_list, pid),
        dynamic_slice_sizes={1}
      offset_reshape = s32[] reshape(offset)
      zero = s32[] constant(0)
      ROOT ds = f32[1,4,32] dynamic-slice(ag, zero, offset_reshape, zero),
        dynamic_slice_sizes={1,4,32}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloString));
  const HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  ASSERT_NE(ag, nullptr);
  const HloAllGatherInstruction* ag_instr = Cast<HloAllGatherInstruction>(ag);

  std::optional<AllGatherDynamicSliceMatchSpec> spec =
      MatchPermutedSliceAndPartitionOffset(
          ag_instr, /*num_partitions=*/8, /*num_replicas=*/1,
          HloPredicateIsOp<HloOpcode::kPartitionId>,
          /*allow_multiple_users=*/false);

  ASSERT_TRUE(spec.has_value());
  EXPECT_THAT(spec->permutation_pairs,
              ElementsAre(Pair(0, 3), Pair(1, 2), Pair(2, 1), Pair(3, 0),
                          Pair(4, 6), Pair(5, 7), Pair(6, 4), Pair(7, 5)));
}

TEST_F(MatchPermutedSliceAndPartitionOffsetTest,
       ReturnsNulloptWhenDsOffsetNotInAgOffsets) {
  constexpr absl::string_view kHloString = R"hlo(
    HloModule module
    ENTRY entry {
      p = f32[4,8] parameter(0)
      ag = f32[16,8] all-gather(p), replica_groups={{0,1,2,3}},
        dimensions={0}, channel_id=1, use_global_device_ids=true
      pid = u32[] partition-id()
      permuted_idx_list = s32[4]{0} constant({0,4,8,6})
      offset = s32[1] dynamic-slice(permuted_idx_list, pid),
        dynamic_slice_sizes={1}
      offset_reshape = s32[] reshape(offset)
      zero = s32[] constant(0)
      ROOT ds = f32[4,8] dynamic-slice(ag, offset_reshape, zero),
        dynamic_slice_sizes={4,8}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloString));
  const HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  ASSERT_NE(ag, nullptr);
  const HloAllGatherInstruction* ag_instr = Cast<HloAllGatherInstruction>(ag);

  EXPECT_FALSE(MatchPermutedSliceAndPartitionOffset(
                   ag_instr, /*num_partitions=*/4, /*num_replicas=*/1,
                   HloPredicateIsOp<HloOpcode::kPartitionId>,
                   /*allow_multiple_users=*/false)
                   .has_value());
}

using MatchDsPadAllGatherTest = HloHardwareIndependentTestBase;

TEST_F(MatchDsPadAllGatherTest, MatchDsPadAllGather) {
  absl::string_view hlo_string = R"(
    HloModule module

    ENTRY entry {
      param = f64[1,2,40]{2,1,0} parameter(0)
      zero = f64[] constant(0)
      zero_idx = s32[] constant(0)
      const.24 = s32[1]{0} constant({24})
      all-gather = f64[1,8,40]{2,1,0} all-gather(param), channel_id=4,
        replica_groups={{0,1,2,3,4,5,6,7}},
        dimensions={1}, use_global_device_ids=true
      pad = f64[1,96,40]{2,1,0} pad(all-gather, zero), padding=0_0x0_88x0_0
      const.list = s32[8]{0} constant({0, 1, 2, 3, 0, 1, 2, 3})
      partition-id = u32[] partition-id()
      ds1 = s32[1]{0} dynamic-slice(const.list, partition-id),
        dynamic_slice_sizes={1}
      multiply.8 = s32[1]{0} multiply(ds1, const.24)
      reshape.15 = s32[] reshape(multiply.8)
      ROOT ds = f64[1,24,40]{2,1,0} dynamic-slice(pad, zero_idx,
        reshape.15, zero_idx), dynamic_slice_sizes={1,24,40}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->name(), "ds");
  HloInstruction* pad_hlo = nullptr;
  HloInstruction* ag_hlo = nullptr;
  EXPECT_TRUE(MatchDsPadAllGather(root, &pad_hlo, &ag_hlo));
  ASSERT_NE(pad_hlo, nullptr);
  EXPECT_EQ(pad_hlo->name(), "pad");
  ASSERT_NE(ag_hlo, nullptr);
  EXPECT_EQ(ag_hlo->name(), "all-gather");
}

TEST_F(MatchDsPadAllGatherTest, MatchDsPadAllGatherNoPad) {
  absl::string_view hlo_string = R"(
    HloModule module

    ENTRY entry {
      param = f64[1,2,40]{2,1,0} parameter(0)
      zero_idx = s32[] constant(0)
      const.24 = s32[1]{0} constant({24})
      all-gather = f64[1,8,40]{2,1,0} all-gather(param), channel_id=4,
        replica_groups={{0,1,2,3,4,5,6,7}}, dimensions={1},
        use_global_device_ids=true
      const.list = s32[8]{0} constant({0, 1, 2, 3, 0, 1, 2, 3})
      partition-id = u32[] partition-id()
      ds1 = s32[1]{0} dynamic-slice(const.list, partition-id),
        dynamic_slice_sizes={1}
      multiply.8 = s32[1]{0} multiply(ds1, const.24)
      reshape.15 = s32[] reshape(multiply.8)
      ROOT ds = f64[1,2,40]{2,1,0} dynamic-slice(all-gather,
        zero_idx, reshape.15, zero_idx), dynamic_slice_sizes={1,2,40}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->name(), "ds");
  HloInstruction* pad_hlo = nullptr;
  HloInstruction* ag_hlo = nullptr;
  EXPECT_FALSE(MatchDsPadAllGather(root, &pad_hlo, &ag_hlo));
}

TEST_F(MatchDsPadAllGatherTest, MatchDsPadAllGatherNoAllGather) {
  absl::string_view hlo_string = R"(
    HloModule module

    ENTRY entry {
      param = f64[1,8,40]{2,1,0} parameter(0)
      zero = f64[] constant(0)
      zero_idx = s32[] constant(0)
      const.24 = s32[1]{0} constant({24})
      pad = f64[1,96,40]{2,1,0} pad(param, zero), padding=0_0x0_88x0_0
      const.list = s32[8]{0} constant({0, 1, 2, 3, 0, 1, 2, 3})
      partition-id = u32[] partition-id()
      ds1 = s32[1]{0} dynamic-slice(const.list, partition-id),
        dynamic_slice_sizes={1}
      multiply.8 = s32[1]{0} multiply(ds1, const.24)
      reshape.15 = s32[] reshape(multiply.8)
      ROOT ds = f64[1,24,40]{2,1,0} dynamic-slice(pad, zero_idx,
        reshape.15, zero_idx), dynamic_slice_sizes={1,24,40}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->name(), "ds");
  HloInstruction* pad_hlo = nullptr;
  HloInstruction* ag_hlo = nullptr;
  EXPECT_FALSE(MatchDsPadAllGather(root, &pad_hlo, &ag_hlo));
}

using MatchWithDynamicSliceClampReshapeTest = HloHardwareIndependentTestBase;

TEST_F(MatchWithDynamicSliceClampReshapeTest, ClampWithReshapedConstantBounds) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY entry {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0},
        replica_groups={{0,1}}
      pid = u32[] replica-id()
      const_16 = u32[] constant(16)
      mul = u32[] multiply(pid, const_16)
      lower_const = u32[1] constant({0})
      lower_bound = u32[] reshape(lower_const)
      upper_const = u32[1] constant({16})
      upper_bound = u32[] reshape(upper_const)
      clamped_offset = u32[] clamp(lower_bound, mul, upper_bound)
      zero = s32[] constant(0)
      ROOT ds = f32[16,10] dynamic-slice(ag, clamped_offset, zero),
        dynamic_slice_sizes={16,10}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  const HloChannelInstruction* ag_instr = Cast<HloChannelInstruction>(ag);

  std::optional<ReduceScatterSpec> spec = MatchWithDynamicSlice(
      ag_instr, /*num_partitions=*/1, /*num_replicas=*/2,
      /*allow_multiple_split_dims=*/false,
      /*allow_intervening_reshape=*/false, /*min_rank=*/0,
      HloPredicateIsOp<HloOpcode::kPartitionId>,
      HloPredicateIsOp<HloOpcode::kReplicaId>,
      /*is_constrain_layout=*/false, /*use_global_device_ids=*/false,
      /*is_cross_module=*/false, /*allow_intervening_bitcast=*/false,
      /*allow_multiple_users=*/false);

  EXPECT_TRUE(spec.has_value());
}

TEST_F(MatchWithDynamicSliceClampReshapeTest, ClampWithNonConstantBounds) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY entry {
      param = f32[16,10] parameter(0)
      lower_param = u32[] parameter(1)
      upper_param = u32[] parameter(2)
      ag = f32[32,10] all-gather(param), dimensions={0},
        replica_groups={{0,1}}
      pid = u32[] replica-id()
      const_16 = u32[] constant(16)
      mul = u32[] multiply(pid, const_16)
      clamped_offset = u32[] clamp(lower_param, mul, upper_param)
      zero = s32[] constant(0)
      ROOT ds = f32[16,10] dynamic-slice(ag, clamped_offset, zero),
        dynamic_slice_sizes={16,10}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  const HloChannelInstruction* ag_instr = Cast<HloChannelInstruction>(ag);

  std::optional<ReduceScatterSpec> spec = MatchWithDynamicSlice(
      ag_instr, /*num_partitions=*/1, /*num_replicas=*/2,
      /*allow_multiple_split_dims=*/false,
      /*allow_intervening_reshape=*/false, /*min_rank=*/0,
      HloPredicateIsOp<HloOpcode::kPartitionId>,
      HloPredicateIsOp<HloOpcode::kReplicaId>,
      /*is_constrain_layout=*/false, /*use_global_device_ids=*/false,
      /*is_cross_module=*/false, /*allow_intervening_bitcast=*/false,
      /*allow_multiple_users=*/false);

  EXPECT_FALSE(spec.has_value());
}

using MatchWithDynamicSliceTableLookupTest = HloHardwareIndependentTestBase;

TEST_F(MatchWithDynamicSliceTableLookupTest, OuterTableIndexOutOfBounds) {
  // For replica 1 the inner table yields 2, which is past the end of the
  // two-element outer table.
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY entry {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0},
        replica_groups={{0,1}}
      rid = u32[] replica-id()
      inner_table = s32[2] constant({0, 2})
      inner_lookup = s32[1] dynamic-slice(inner_table, rid),
        dynamic_slice_sizes={1}
      inner_index = s32[] reshape(inner_lookup)
      outer_table = s32[2] constant({0, 16})
      outer_lookup = s32[1] dynamic-slice(outer_table, inner_index),
        dynamic_slice_sizes={1}
      offset = s32[] reshape(outer_lookup)
      zero = s32[] constant(0)
      ROOT ds = f32[16,10] dynamic-slice(ag, offset, zero),
        dynamic_slice_sizes={16,10}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  const HloChannelInstruction* ag_instr = Cast<HloChannelInstruction>(ag);

  std::optional<ReduceScatterSpec> spec = MatchWithDynamicSlice(
      ag_instr, /*num_partitions=*/1, /*num_replicas=*/2,
      /*allow_multiple_split_dims=*/false,
      /*allow_intervening_reshape=*/false, /*min_rank=*/0,
      HloPredicateIsOp<HloOpcode::kPartitionId>,
      HloPredicateIsOp<HloOpcode::kReplicaId>,
      /*is_constrain_layout=*/false, /*use_global_device_ids=*/false,
      /*is_cross_module=*/false, /*allow_intervening_bitcast=*/false,
      /*allow_multiple_users=*/false);

  EXPECT_FALSE(spec.has_value());
}

TEST_F(MatchWithDynamicSliceTableLookupTest, InnerTableIndexOutOfBounds) {
  // Replica 1 indexes past the end of the one-element inner table.
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY entry {
      param = f32[16,10] parameter(0)
      ag = f32[32,10] all-gather(param), dimensions={0},
        replica_groups={{0,1}}
      rid = u32[] replica-id()
      inner_table = s32[1] constant({0})
      inner_lookup = s32[1] dynamic-slice(inner_table, rid),
        dynamic_slice_sizes={1}
      inner_index = s32[] reshape(inner_lookup)
      outer_table = s32[2] constant({0, 16})
      outer_lookup = s32[1] dynamic-slice(outer_table, inner_index),
        dynamic_slice_sizes={1}
      offset = s32[] reshape(outer_lookup)
      zero = s32[] constant(0)
      ROOT ds = f32[16,10] dynamic-slice(ag, offset, zero),
        dynamic_slice_sizes={16,10}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  const HloChannelInstruction* ag_instr = Cast<HloChannelInstruction>(ag);

  std::optional<ReduceScatterSpec> spec = MatchWithDynamicSlice(
      ag_instr, /*num_partitions=*/1, /*num_replicas=*/2,
      /*allow_multiple_split_dims=*/false,
      /*allow_intervening_reshape=*/false, /*min_rank=*/0,
      HloPredicateIsOp<HloOpcode::kPartitionId>,
      HloPredicateIsOp<HloOpcode::kReplicaId>,
      /*is_constrain_layout=*/false, /*use_global_device_ids=*/false,
      /*is_cross_module=*/false, /*allow_intervening_bitcast=*/false,
      /*allow_multiple_users=*/false);

  EXPECT_FALSE(spec.has_value());
}

TEST_F(MatchWithDynamicSliceTableLookupTest,
       MultipleSplitDimsTableIndexOutOfBounds) {
  // Partition ids 1, 2 and 3 index past the end of the one-element table.
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY entry {
      param = f32[2,8] parameter(0)
      ag = f32[8,8] all-gather(param), dimensions={0},
        replica_groups={{0,1,2,3}}, channel_id=1, use_global_device_ids=true
      pid = u32[] partition-id()
      table = s32[1] constant({0})
      lookup = s32[1] dynamic-slice(table, pid), dynamic_slice_sizes={1}
      offset = s32[] reshape(lookup)
      ROOT ds = f32[4,4] dynamic-slice(ag, offset, offset),
        dynamic_slice_sizes={4,4}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  const HloInstruction* ag =
      module->entry_computation()->GetInstructionWithName("ag");
  const HloChannelInstruction* ag_instr = Cast<HloChannelInstruction>(ag);

  std::optional<ReduceScatterSpec> spec = MatchWithDynamicSlice(
      ag_instr, /*num_partitions=*/4, /*num_replicas=*/1,
      /*allow_multiple_split_dims=*/true,
      /*allow_intervening_reshape=*/false, /*min_rank=*/0,
      HloPredicateIsOp<HloOpcode::kPartitionId>,
      HloPredicateIsOp<HloOpcode::kReplicaId>,
      /*is_constrain_layout=*/false, /*use_global_device_ids=*/true,
      /*is_cross_module=*/true, /*allow_intervening_bitcast=*/false,
      /*allow_multiple_users=*/false);

  EXPECT_FALSE(spec.has_value());
}

struct BuildDSSplitReplicaGroupsCase {
  absl::string_view name;
  absl::string_view offset_hlo;
  bool expect_match;
};

class BuildDSSplitReplicaGroupsTest : public HloHardwareIndependentTestBase {
 protected:
  static std::string BuildModuleHlo(absl::string_view offset_hlo) {
    std::string hlo = R"(
      HloModule module
      %sum {
        %a = bf16[] parameter(0)
        %b = bf16[] parameter(1)
        ROOT %add = bf16[] add(%a, %b)
      }
      ENTRY %main {
        %p = bf16[512,32,256] parameter(0)
        %ar = bf16[512,32,256] all-reduce(%p), channel_id=1,
          replica_groups={{0,1,2,3,4,5,6,7}}, use_global_device_ids=true,
          to_apply=%sum
        %pid = u32[] partition-id()
        %zero = s32[] constant(0)
)";
    hlo.append(offset_hlo);
    hlo.append(R"(
        ROOT %ds = bf16[128,32,256] dynamic-slice(%ar, %offset, %zero, %zero),
          dynamic_slice_sizes={128,32,256}
      }
    )");
    return hlo;
  }

  static std::optional<
      std::pair<std::vector<ReplicaGroup>, std::vector<ReplicaGroup>>>
  RunBuildDSSplit(HloModule* module) {
    const auto* ar = Cast<HloChannelInstruction>(
        module->entry_computation()->GetInstructionWithName("ar"));
    const HloInstruction* ds =
        module->entry_computation()->GetInstructionWithName("ds");
    return BuildDSSplitReplicaGroups(
        ar, ds, /*split_dim=*/0, /*ds_factor=*/4, ar->replica_groups(),
        /*num_partitions=*/8, /*num_replicas=*/1, /*is_cross_module=*/true,
        /*use_global_device_ids=*/true);
  }
};

class BuildDSSplitReplicaGroupsOffsetTest
    : public BuildDSSplitReplicaGroupsTest,
      public ::testing::WithParamInterface<BuildDSSplitReplicaGroupsCase> {};

TEST_P(BuildDSSplitReplicaGroupsOffsetTest, EvaluatesOffsetExpressions) {
  const BuildDSSplitReplicaGroupsCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(BuildModuleHlo(tc.offset_hlo)));
  auto result = RunBuildDSSplit(module.get());
  ASSERT_EQ(result.has_value(), tc.expect_match);
  if (tc.expect_match) {
    ASSERT_EQ(result->first.size(), 2);
    EXPECT_THAT(result->first[0].replica_ids(), ElementsAre(0, 1, 2, 3));
    EXPECT_THAT(result->first[1].replica_ids(), ElementsAre(4, 5, 6, 7));
    ASSERT_EQ(result->second.size(), 4);
    EXPECT_THAT(result->second[0].replica_ids(), ElementsAre(0, 4));
    EXPECT_THAT(result->second[1].replica_ids(), ElementsAre(1, 5));
    EXPECT_THAT(result->second[2].replica_ids(), ElementsAre(2, 6));
    EXPECT_THAT(result->second[3].replica_ids(), ElementsAre(3, 7));
  }
}

INSTANTIATE_TEST_SUITE_P(
    OffsetEdgeCases, BuildDSSplitReplicaGroupsOffsetTest,
    ::testing::Values(
        BuildDSSplitReplicaGroupsCase{"OutOfBoundsIotaRejected",
                                      R"(
        %iota = s32[2]{0} iota(), iota_dimension=0
        %idx1 = s32[1] dynamic-slice(%iota, %pid), dynamic_slice_sizes={1}
        %idx = s32[] reshape(%idx1)
        %table = s32[8]{0} constant({0,128,256,384,0,128,256,384})
        %id = s32[1] dynamic-slice(%table, %idx), dynamic_slice_sizes={1}
        %offset = s32[] reshape(%id)
)",
                                      /*expect_match=*/false},
        BuildDSSplitReplicaGroupsCase{"InBoundsIotaAccepted",
                                      R"(
        %iota = s32[8]{0} iota(), iota_dimension=0
        %idx1 = s32[1] dynamic-slice(%iota, %pid), dynamic_slice_sizes={1}
        %idx = s32[] reshape(%idx1)
        %table = s32[8]{0} constant({0,128,256,384,0,128,256,384})
        %id = s32[1] dynamic-slice(%table, %idx), dynamic_slice_sizes={1}
        %offset = s32[] reshape(%id)
)",
                                      /*expect_match=*/true},
        BuildDSSplitReplicaGroupsCase{"SignChangingU32ToS32ConvertRejected",
                                      R"(
        %table = u32[8]{0} constant({0,128,256,4294967295,0,128,256,4294967295})
        %id = u32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %id_s = u32[] reshape(%id)
        %as_s32 = s32[] convert(%id_s)
        %c384 = s32[] constant(384)
        %offset = s32[] clamp(%zero, %as_s32, %c384)
)",
                                      /*expect_match=*/false},
        BuildDSSplitReplicaGroupsCase{"ValidU32ClampToS32ConvertAccepted",
                                      R"(
        %table = u32[8]{0} constant({0,128,256,384,0,128,256,384})
        %id = u32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %id_s = u32[] reshape(%id)
        %u0 = u32[] constant(0)
        %u384 = u32[] constant(384)
        %clamped = u32[] clamp(%u0, %id_s, %u384)
        %offset = s32[] convert(%clamped)
)",
                                      /*expect_match=*/true},
        BuildDSSplitReplicaGroupsCase{
            "SignChangingS32ToU32ConvertEvaluatesUnsigned",
            R"(
        %table = s32[8]{0} constant({0,128,256,-1,0,128,256,-1})
        %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %id_s = s32[] reshape(%id)
        %as_u32 = u32[] convert(%id_s)
        %u0 = u32[] constant(0)
        %u384 = u32[] constant(384)
        %offset = u32[] clamp(%u0, %as_u32, %u384)
)",
            /*expect_match=*/true},
        BuildDSSplitReplicaGroupsCase{"SignChangingU32ToS32BitcastRejected",
                                      R"(
        %table = u32[8]{0} constant({0,128,256,4294967295,0,128,256,4294967295})
        %id = u32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %as_s32 = s32[] bitcast(%id)
        %c384 = s32[] constant(384)
        %offset = s32[] clamp(%zero, %as_s32, %c384)
)",
                                      /*expect_match=*/false},
        BuildDSSplitReplicaGroupsCase{"ValidU32ToS32BitcastAccepted",
                                      R"(
        %table = u32[8]{0} constant({0,128,256,384,0,128,256,384})
        %id = u32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %offset = s32[] bitcast(%id)
)",
                                      /*expect_match=*/true},
        BuildDSSplitReplicaGroupsCase{"S32MultiplyWraparoundRejected",
                                      R"(
        %table = s32[8]{0} constant({0,64,128,1073741824,0,64,128,1073741824})
        %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %id_s = s32[] reshape(%id)
        %two = s32[] constant(2)
        %mul = s32[] multiply(%id_s, %two)
        %c384 = s32[] constant(384)
        %offset = s32[] clamp(%zero, %mul, %c384)
)",
                                      /*expect_match=*/false},
        BuildDSSplitReplicaGroupsCase{"S64MultiplyOverflowNoUb",
                                      R"(
        %pid_s64 = s64[] convert(%pid)
        %scale_s64 = s64[] constant(4611686018427387904)
        %offset = s64[] multiply(%pid_s64, %scale_s64)
)",
                                      /*expect_match=*/false},
        BuildDSSplitReplicaGroupsCase{"S64SubtractOverflowNoUb",
                                      R"(
        %pid_s64 = s64[] convert(%pid)
        %min_s64 = s64[] constant(-9223372036854775808)
        %scaled = s64[] multiply(%pid_s64, %min_s64)
        %offset = s64[] subtract(%scaled, %pid_s64)
)",
                                      /*expect_match=*/false},
        BuildDSSplitReplicaGroupsCase{"U64UnderflowExceedingInt64MaxRejected",
                                      R"(
        %pid_u64 = u64[] convert(%pid)
        %ones = u32[8]{0} constant({1,1,1,1,1,1,1,1})
        %one1 = u32[1] dynamic-slice(%ones, %pid), dynamic_slice_sizes={1}
        %one_u64 = u64[] convert(u32[] reshape(%one1))
        %offset = u64[] subtract(%pid_u64, %one_u64)
)",
                                      /*expect_match=*/false},
        BuildDSSplitReplicaGroupsCase{
            "SubtractWithCopyWrappedPartitionIdConvertAccepted",
            R"(
        %table = s32[8]{0} constant({0,0,0,0,512,512,512,512})
        %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %base = s32[] reshape(%id)
        %pid_copy = u32[] copy(%pid)
        %pid_s32 = s32[] convert(%pid_copy)
        %scale = s32[] constant(128)
        %mul = s32[] multiply(%pid_s32, %scale)
        %offset = s32[] subtract(%mul, %base)
)",
            /*expect_match=*/true},
        BuildDSSplitReplicaGroupsCase{
            "SubtractWithClampedU32TableLookupConvertAccepted",
            R"(
        %idx_table = u32[8]{0} constant({0,1,2,3,4,5,6,7})
        %idx1 = u32[1] dynamic-slice(%idx_table, %pid), dynamic_slice_sizes={1}
        %idx = u32[] reshape(%idx1)
        %table = s32[8]{0} constant({0,0,0,0,512,512,512,512})
        %id = s32[1] dynamic-slice(%table, %idx), dynamic_slice_sizes={1}
        %base = s32[] reshape(%id)
        %u0 = u32[] constant(0)
        %u7 = u32[] constant(7)
        %clamped = u32[] clamp(%u0, %idx, %u7)
        %clamped_s32 = s32[] convert(%clamped)
        %scale = s32[] constant(128)
        %mul = s32[] multiply(%clamped_s32, %scale)
        %offset = s32[] subtract(%mul, %base)
)",
            /*expect_match=*/true},
        BuildDSSplitReplicaGroupsCase{
            "SubtractWithU32IotaTableLookupConvertAccepted",
            R"(
        %iota = u32[8]{0} iota(), iota_dimension=0
        %idx1 = u32[1] dynamic-slice(%iota, %pid), dynamic_slice_sizes={1}
        %idx = u32[] reshape(%idx1)
        %table = s32[8]{0} constant({0,0,0,0,512,512,512,512})
        %id = s32[1] dynamic-slice(%table, %idx), dynamic_slice_sizes={1}
        %base = s32[] reshape(%id)
        %idx_s32 = s32[] convert(%idx)
        %scale = s32[] constant(128)
        %mul = s32[] multiply(%idx_s32, %scale)
        %offset = s32[] subtract(%mul, %base)
)",
            /*expect_match=*/true},
        BuildDSSplitReplicaGroupsCase{
            "SubtractWithUnprovableClampOnPartitionIdRejected",
            R"(
        %table = s32[8]{0} constant({0,0,0,0,512,512,512,512})
        %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %base = s32[] reshape(%id)
        %u0 = u32[] constant(0)
        %u7 = u32[] constant(7)
        %clamped = u32[] clamp(%u0, %pid, %u7)
        %clamped_s32 = s32[] convert(%clamped)
        %scale = s32[] constant(128)
        %mul = s32[] multiply(%clamped_s32, %scale)
        %offset = s32[] subtract(%mul, %base)
)",
            /*expect_match=*/false}),
    [](const ::testing::TestParamInfo<BuildDSSplitReplicaGroupsCase>& info) {
      return std::string(info.param.name);
    });

TEST_F(BuildDSSplitReplicaGroupsTest, NonScalarTableLookupRejected) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule repro
    %sum {
      %a = bf16[] parameter(0)
      %b = bf16[] parameter(1)
      ROOT %add = bf16[] add(%a, %b)
    }
    ENTRY %main {
      %p = bf16[512,32] parameter(0)
      %ar = bf16[512,32] all-reduce(%p), channel_id=1,
        replica_groups={{0,1,2,3,4,5,6,7}}, use_global_device_ids=true,
        to_apply=%sum
      %pid = u32[] partition-id()
      %table = s32[8]{0} constant({0,128,256,384,0,128,256,384})
      %idx2 = s32[2] dynamic-slice(%table, %pid), dynamic_slice_sizes={2}
      ROOT %ds = bf16[128,32] dynamic-slice(%ar, %idx2),
        dynamic_slice_sizes={128,32}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_EQ(RunBuildDSSplit(module.get()), std::nullopt);
}

TEST_F(BuildDSSplitReplicaGroupsTest,
       SubtractWithGlobalPartitionIdAndFlattenedGlobalIdAccepted) {
  // Case A: MegaScale GlobalPartitionId custom-call.
  constexpr absl::string_view kGlobalPidOffset = R"hlo(
        %gpid = u32[] custom-call(%pid), custom_call_target="GlobalPartitionId"
        %table = s32[8]{0} constant({0,0,0,0,512,512,512,512})
        %id = s32[1] dynamic-slice(%table, %gpid), dynamic_slice_sizes={1}
        %base = s32[] reshape(%id)
        %gpid_s32 = s32[] convert(%gpid)
        %scale = s32[] constant(128)
        %mul = s32[] multiply(%gpid_s32, %scale)
        %offset = s32[] subtract(%mul, %base)
  )hlo";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> gpid_module,
      ParseAndReturnVerifiedModule(BuildModuleHlo(kGlobalPidOffset)));
  const auto* gpid_ar = Cast<HloChannelInstruction>(
      gpid_module->entry_computation()->GetInstructionWithName("ar"));
  const HloInstruction* gpid_ds =
      gpid_module->entry_computation()->GetInstructionWithName("ds");
  auto match_global_pid = [](const HloInstruction* i) {
    return i->opcode() == HloOpcode::kPartitionId ||
           i->IsCustomCall("GlobalPartitionId");
  };
  EXPECT_TRUE(BuildDSSplitReplicaGroups(
                  gpid_ar, gpid_ds, /*split_dim=*/0, /*ds_factor=*/4,
                  gpid_ar->replica_groups(), /*num_partitions=*/8,
                  /*num_replicas=*/1, /*is_cross_module=*/true,
                  /*use_global_device_ids=*/true, match_global_pid)
                  .has_value());

  // Case B: Flattened global device ID (num_replicas=2, num_partitions=4).
  constexpr absl::string_view kFlattenedGidOffset = R"hlo(
        %rid = u32[] replica-id()
        %np = u32[] constant(4)
        %rmul = u32[] multiply(%rid, %np)
        %gid = u32[] add(%rmul, %pid)
        %table = s32[8]{0} constant({0,0,0,0,512,512,512,512})
        %id = s32[1] dynamic-slice(%table, %gid), dynamic_slice_sizes={1}
        %base = s32[] reshape(%id)
        %gid_s32 = s32[] convert(%gid)
        %scale = s32[] constant(128)
        %mul = s32[] multiply(%gid_s32, %scale)
        %offset = s32[] subtract(%mul, %base)
  )hlo";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> gid_module,
      ParseAndReturnVerifiedModule(BuildModuleHlo(kFlattenedGidOffset)));
  const auto* gid_ar = Cast<HloChannelInstruction>(
      gid_module->entry_computation()->GetInstructionWithName("ar"));
  const HloInstruction* gid_ds =
      gid_module->entry_computation()->GetInstructionWithName("ds");
  EXPECT_TRUE(BuildDSSplitReplicaGroups(
                  gid_ar, gid_ds, /*split_dim=*/0, /*ds_factor=*/4,
                  gid_ar->replica_groups(), /*num_partitions=*/4,
                  /*num_replicas=*/2, /*is_cross_module=*/true,
                  /*use_global_device_ids=*/true)
                  .has_value());
}

TEST_F(BuildDSSplitReplicaGroupsTest, DeepSubtractDiamondDagCompletesLinearly) {
  std::string offset_hlo = R"(
        %table = s32[8]{0} constant({0,128,256,384,0,128,256,384})
        %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %base = s32[] reshape(%id)
        %d0 = s32[] convert(%pid)
)";
  for (int i = 0; i < 60; ++i) {
    offset_hlo += "        %d" + std::to_string(i + 1) +
                  " = s32[] subtract(%d" + std::to_string(i) + ", %d" +
                  std::to_string(i) + ")\n";
  }
  offset_hlo += "        %offset = s32[] subtract(%base, %d60)\n";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(BuildModuleHlo(offset_hlo)));
  auto result = RunBuildDSSplit(module.get());
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->first.size(), 2);
  EXPECT_THAT(result->first[0].replica_ids(), ElementsAre(0, 1, 2, 3));
  EXPECT_THAT(result->first[1].replica_ids(), ElementsAre(4, 5, 6, 7));
}

TEST_F(BuildDSSplitReplicaGroupsTest,
       CopyChainSpineAndDeepRecursionCapHandledSafely) {
  // 1. Top-down kSubtract spine referencing prefixes of a length-500 copy
  //    chain completes in linear time via intermediate-node path caching.
  std::string copy_spine_hlo = R"(
        %table = s32[8]{0} constant({0,128,256,384,0,128,256,384})
        %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %base = s32[] reshape(%id)
        %cp_0 = u32[] copy(%pid)
)";
  for (int i = 1; i <= 500; ++i) {
    copy_spine_hlo += "        %cp_" + std::to_string(i) +
                      " = u32[] copy(%cp_" + std::to_string(i - 1) + ")\n";
  }
  copy_spine_hlo +=
      "        %cv_short = s32[] convert(%cp_1)\n"
      "        %cv_long = s32[] convert(%cp_20)\n"
      "        %rehash_zero = s32[] subtract(%cv_short, %cv_long)\n"
      "        %sp_0 = s32[] subtract(%rehash_zero, %rehash_zero)\n";
  for (int i = 1; i <= 50; ++i) {
    int idx = i * 10;
    copy_spine_hlo +=
        "        %z_" + std::to_string(i) + " = u32[] subtract(%cp_" +
        std::to_string(idx) + ", %cp_" + std::to_string(idx) +
        ")\n        %zs_" + std::to_string(i) + " = s32[] convert(%z_" +
        std::to_string(i) + ")\n        %sp_" + std::to_string(i) +
        " = s32[] subtract(%sp_" + std::to_string(i - 1) + ", %zs_" +
        std::to_string(i) + ")\n";
  }
  copy_spine_hlo += "        %offset = s32[] subtract(%base, %sp_50)\n";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> copy_module,
      ParseAndReturnVerifiedModule(BuildModuleHlo(copy_spine_hlo)));
  EXPECT_TRUE(RunBuildDSSplit(copy_module.get()).has_value());

  // 2. Recursion depth > kMaxOffsetEvalDepth cleanly returns nullopt.
  std::string deep_hlo = R"(
        %table = s32[8]{0} constant({0,128,256,384,0,128,256,384})
        %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
        %sub_0 = s32[] reshape(%id)
        %zero_sub = s32[] subtract(%sub_0, %sub_0)
)";
  for (int i = 1; i <= 300; ++i) {
    deep_hlo += "        %sub_" + std::to_string(i) +
                " = s32[] subtract(%sub_" + std::to_string(i - 1) +
                ", %zero_sub)\n";
  }
  deep_hlo += "        %offset = s32[] subtract(%sub_300, %zero_sub)\n";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> deep_module,
                       ParseAndReturnVerifiedModule(BuildModuleHlo(deep_hlo)));
  EXPECT_EQ(RunBuildDSSplit(deep_module.get()), std::nullopt);
}

}  // namespace
}  // namespace xla
