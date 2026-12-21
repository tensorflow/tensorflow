/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/codegen/xtile/tiling_config_verifier.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/proto/parse_text_proto.h"

namespace xla::xtile {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using TilingConfigVerifierTest = HloHardwareIndependentTestBase;

constexpr absl::string_view kNegate = R"hlo(
  ENTRY main {
    p = f32[8,16] parameter(0)
    ROOT n = f32[8,16] negate(p)
  }
)hlo";

TEST_F(TilingConfigVerifierTest, AcceptsRootAndParameterTiles) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_OK(VerifyTilingConfig(fusion, config));
  config.mutable_anchors(0)->set_instruction("param.0");
  EXPECT_OK(VerifyTilingConfig(fusion, config));
}

TEST_F(TilingConfigVerifierTest, ChecksParallelSizesAgainstSelectedOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[8,16] parameter(0)
      q = f32[8] parameter(1)
      ROOT t = (f32[8,16], f32[8]) tuple(p, q)
    }
  )hlo"));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root@1" parallel: 4 }
  )pb");
  EXPECT_OK(VerifyTilingConfig(fusion, config));
  config.mutable_anchors(0)->add_parallel(8);
  EXPECT_THAT(VerifyTilingConfig(fusion, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("root@1: expected 1")));
}

TEST_F(TilingConfigVerifierTest, RejectsNonPositiveSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 0 ]
    }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("dimension 1")));
  config.mutable_anchors(0)->set_parallel(1, -2);
  EXPECT_THAT(
      VerifyTilingConfig(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("dimension 1")));
}

TEST_F(TilingConfigVerifierTest, RequiresExactlyOneSizingAnchor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  const HloComputation& fusion = *module->entry_computation();
  EXPECT_THAT(
      VerifyTilingConfig(fusion, TilingConfig()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 8 ]
    }
    anchors {
      instruction: "param.0"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(fusion, config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
}

constexpr absl::string_view kTwoReduces = R"hlo(
  sum {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }
  ENTRY main {
    p = f32[8,16] parameter(0)
    zero = f32[] constant(0)
    a = f32[8] reduce(p, zero), dimensions={1}, to_apply=sum
    b = f32[8] reduce(p, zero), dimensions={1}, to_apply=sum
    ROOT result = f32[8] add(a, b)
  }
)hlo";

TEST_F(TilingConfigVerifierTest, AcceptsIndexedLoopOnlyReferences) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kTwoReduces));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" parallel: 4 }
    anchors { instruction: "reduce.0" sequential: 8 }
    anchors { instruction: "reduce.1" sequential: 8 }
  )pb");
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest,
       RejectsSequentialOnlyAnchorOnNonScalarReduction) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kTwoReduces));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "reduce.0" sequential: 8 }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
}

TEST_F(TilingConfigVerifierTest, RejectsAmbiguousLoopOnlyReference) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kTwoReduces));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" parallel: 4 }
    anchors { instruction: "reduce.0" sequential: 8 }
    anchors { instruction: "reduce" sequential: 8 }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("Ambiguous")));
}

TEST_F(TilingConfigVerifierTest, RejectsUnresolvableLoopOnlyReference) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kTwoReduces));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" parallel: 4 }
    anchors { instruction: "reduce.0" sequential: 8 }
    anchors { instruction: "reduce.2" sequential: 8 }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Cannot resolve")));
}

constexpr absl::string_view kScalarReduce = R"hlo(
  sum {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }
  ENTRY main {
    p = f32[8] parameter(0)
    zero = f32[] constant(0)
    ROOT r = f32[] reduce(p, zero), dimensions={0}, to_apply=sum
  }
)hlo";

TEST_F(TilingConfigVerifierTest, ScalarReductionAcceptsEmptyConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kScalarReduce));
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), TilingConfig()));
}

TEST_F(TilingConfigVerifierTest, ScalarReductionAcceptsSequentialOnlySizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kScalarReduce));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" sequential: 4 }
  )pb");
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest,
       RejectsAdditionalSequentialAnchorOnNonSequentialOp) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kScalarReduce));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" sequential: 4 }
    anchors { instruction: "constant" sequential: 4 }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 0 sequential sizes")));
}

TEST_F(TilingConfigVerifierTest, RejectsSequentialOnlyNonReductionAnchor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kScalarReduce));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "constant" sequential: 4 }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 0 sequential sizes")));
}

TEST_F(TilingConfigVerifierTest, RejectsAnchorWithoutAnyTileSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kScalarReduce));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("parallel or sequential")));
}

TEST_F(TilingConfigVerifierTest, RejectsParallelAnchorOnScalarRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kScalarReduce));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "param.0" parallel: 4 }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("no parallel sizing anchors")));
}

TEST_F(TilingConfigVerifierTest,
       AcceptsMultipleScalarReductionsUnderScalarRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p0 = f32[8] parameter(0)
      p1 = f32[16] parameter(1)
      zero = f32[] constant(0)
      r0 = f32[] reduce(p0, zero), dimensions={0}, to_apply=sum
      r1 = f32[] reduce(p1, zero), dimensions={0}, to_apply=sum
      ROOT out = f32[] add(r0, r1)
    }
  )hlo"));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "reduce.0" sequential: 4 }
    anchors { instruction: "reduce.1" sequential: 8 }
  )pb");
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest, AcceptsAllScalarNonReductionFusion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[] parameter(0)
      ROOT n = f32[] negate(p)
    }
  )hlo"));
  const HloComputation& fusion = *module->entry_computation();
  EXPECT_OK(VerifyTilingConfig(fusion, TilingConfig()));
  TilingConfig empty_anchor = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(fusion, empty_anchor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("parallel or sequential")));
  TilingConfig bogus_parallel = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" parallel: 1 }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(fusion, bogus_parallel),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 0 parallel sizes")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> tuple_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[] parameter(0)
      q = f32[] parameter(1)
      ROOT t = (f32[], f32[]) tuple(p, q)
    }
  )hlo"));
  EXPECT_OK(
      VerifyTilingConfig(*tuple_module->entry_computation(), TilingConfig()));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> mixed_tuple_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      s = f32[] parameter(0)
      v = f32[8] parameter(1)
      ROOT t = (f32[], f32[8]) tuple(s, v)
    }
  )hlo"));
  const HloComputation& mixed_fusion = *mixed_tuple_module->entry_computation();
  EXPECT_THAT(
      VerifyTilingConfig(mixed_fusion, TilingConfig()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
  TilingConfig mixed_anchor = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root@1" parallel: 4 }
  )pb");
  EXPECT_OK(VerifyTilingConfig(mixed_fusion, mixed_anchor));
}

TEST_F(TilingConfigVerifierTest, RejectsLoneScalarReduceInNonScalarFusion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[8] parameter(0)
      zero = f32[] constant(0)
      r = f32[] reduce(p, zero), dimensions={0}, to_apply=sum
      b = f32[8] broadcast(r), dimensions={}
      ROOT out = f32[8] add(p, b)
    }
  )hlo"));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig lone_reduce = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "reduce" sequential: 4 }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(fusion, lone_reduce),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));

  TilingConfig with_root_tile = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" parallel: 4 }
    anchors { instruction: "reduce" sequential: 4 }
  )pb");
  EXPECT_OK(VerifyTilingConfig(fusion, with_root_tile));
}

TEST_F(TilingConfigVerifierTest, ChecksSequentialSizeCounts) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> negate_module,
                       ParseAndReturnVerifiedModule(kNegate));
  TilingConfig negate_seq = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 8 ]
      sequential: 4
    }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(*negate_module->entry_computation(), negate_seq),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("expected 0 sequential sizes")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> reduce_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[8,16] parameter(0)
      zero = f32[] constant(0)
      ROOT r = f32[8] reduce(p, zero), dimensions={1}, to_apply=sum
    }
  )hlo"));
  TilingConfig reduce_wrong_count = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: 4
      sequential: [ 4, 8 ]
    }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*reduce_module->entry_computation(),
                                 reduce_wrong_count),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 1 sequential sizes")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> dot_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      lhs = f32[8,16,32] parameter(0)
      rhs = f32[16,32,64] parameter(1)
      ROOT d = f32[8,64] dot(lhs, rhs),
          lhs_contracting_dims={1,2}, rhs_contracting_dims={0,1}
    }
  )hlo"));
  TilingConfig dot_config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 16 ]
      sequential: 8
    }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*dot_module->entry_computation(), dot_config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 2 sequential sizes")));
  dot_config.mutable_anchors(0)->add_sequential(16);
  EXPECT_OK(VerifyTilingConfig(*dot_module->entry_computation(), dot_config));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> ragged_dot_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      lhs = f32[256,128] parameter(0)
      rhs = f32[8,128,64] parameter(1)
      gs = s32[8] parameter(2)
      ROOT rd = f32[256,64] ragged-dot(lhs, rhs, gs),
          lhs_contracting_dims={1}, rhs_contracting_dims={1},
          lhs_ragged_dims={0}, rhs_group_dims={0}
    }
  )hlo"));
  TilingConfig ragged_config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 32, 32 ]
      sequential: 1
    }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*ragged_dot_module->entry_computation(),
                                 ragged_config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 2 sequential sizes")));
  ragged_config.mutable_anchors(0)->add_sequential(32);
  EXPECT_OK(VerifyTilingConfig(*ragged_dot_module->entry_computation(),
                               ragged_config));
}

TEST_F(TilingConfigVerifierTest, SequentialSizesBelongToTheInstruction) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      z = f32[] parameter(2)
      w = f32[] parameter(3)
      a = f32[] add(x, z)
      b = f32[] add(y, w)
      ROOT pair = (f32[], f32[]) tuple(a, b)
    }
    ENTRY main {
      p = f32[8,16] parameter(0)
      zero = f32[] constant(0)
      ROOT r = (f32[8], f32[8]) reduce(p, p, zero, zero),
          dimensions={1}, to_apply=sum
    }
  )hlo"));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root@0" parallel: 4 sequential: 8 }
    anchors { instruction: "reduce@1" sequential: 8 }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(fusion, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("multiple sequential")));
  config.mutable_anchors(0)->clear_sequential();
  EXPECT_OK(VerifyTilingConfig(fusion, config));
}

TEST_F(TilingConfigVerifierTest, RejectsNonPositiveSequentialSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> scalar_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[8] parameter(0)
      zero = f32[] constant(0)
      ROOT r = f32[] reduce(p, zero), dimensions={0}, to_apply=sum
    }
  )hlo"));
  const HloComputation& scalar_fusion = *scalar_module->entry_computation();
  TilingConfig scalar_config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" sequential: 0 }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(scalar_fusion, scalar_config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("loop 0")));
  scalar_config.mutable_anchors(0)->set_sequential(0, -4);
  EXPECT_THAT(
      VerifyTilingConfig(scalar_fusion, scalar_config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("loop 0")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> non_scalar_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[4,8,16] parameter(0)
      zero = f32[] constant(0)
      ROOT r = f32[4] reduce(p, zero), dimensions={1,2}, to_apply=sum
    }
  )hlo"));
  const HloComputation& non_scalar_fusion =
      *non_scalar_module->entry_computation();
  TilingConfig non_scalar_config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: 2
      sequential: [ 4, 0 ]
    }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(non_scalar_fusion, non_scalar_config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("loop 1")));
  non_scalar_config.mutable_anchors(0)->set_sequential(1, -2);
  EXPECT_THAT(
      VerifyTilingConfig(non_scalar_fusion, non_scalar_config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("loop 1")));
}

constexpr absl::string_view kVariadicAllGather = R"hlo(
  ENTRY main {
    p = f32[4,16] parameter(0)
    q = f32[2] parameter(1)
    ag = (f32[8,16], f32[4]) all-gather(p, q),
        dimensions={0}, replica_groups={{0,1}}
    gte0 = f32[8,16] get-tuple-element(ag), index=0
    gte1 = f32[4] get-tuple-element(ag), index=1
    ROOT t = (f32[8,16], f32[4]) tuple(gte0, gte1)
  }
)hlo";

TEST_F(TilingConfigVerifierTest, AcceptsAllGatherTilePerOutput) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kVariadicAllGather, /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors { instruction: "root@1" parallel: 2 }
  )pb");
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest,
       RejectsNonRootParallelAnchorForVariadicAllGather) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kVariadicAllGather, /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors { instruction: "param.1" parallel: 2 }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-root instruction")));
}

TEST_F(TilingConfigVerifierTest,
       RejectsDuplicateRootOutputForVariadicAllGather) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kVariadicAllGather, /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("duplicate output 0")));
}

TEST_F(TilingConfigVerifierTest, RejectsMissingRootOutputForVariadicAllGather) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kVariadicAllGather, /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("per collective root output")));
}

TEST_F(TilingConfigVerifierTest, AcceptsReduceScatterTilePerOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[8,16] parameter(0)
      q = f32[4] parameter(1)
      rs = (f32[4,16], f32[2]) reduce-scatter(p, q),
          dimensions={0}, replica_groups={{0,1}}, to_apply=sum
      gte0 = f32[4,16] get-tuple-element(rs), index=0
      gte1 = f32[2] get-tuple-element(rs), index=1
      ROOT t = (f32[4,16], f32[2]) tuple(gte0, gte1)
    }
  )hlo",
                                                    /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors { instruction: "root@1" parallel: 2 }
  )pb");
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest, AcceptsSingleOutputAllGather) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[4,16] parameter(0)
      ROOT ag = f32[8,16] all-gather(p), dimensions={0}, replica_groups={{0,1}}
    }
  )hlo",
                                                    /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest, RejectsBareVariadicAllGatherRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[4,16] parameter(0)
      q = f32[2] parameter(1)
      ROOT ag = (f32[8,16], f32[4]) all-gather(p, q),
          dimensions={0}, replica_groups={{0,1}}
    }
  )hlo",
                                                    /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors { instruction: "root@1" parallel: 2 }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("get-tuple-element")));
}

TEST_F(TilingConfigVerifierTest,
       RejectsLoneScalarReduceInVariadicCollectiveFusion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[4,16] parameter(0)
      q = f32[2] parameter(1)
      zero = f32[] constant(0)
      r = f32[] reduce(q, zero), dimensions={0}, to_apply=sum
      b = f32[2] broadcast(r), dimensions={}
      q2 = f32[2] add(q, b)
      ag = (f32[8,16], f32[4]) all-gather(p, q2),
          dimensions={0}, replica_groups={{0,1}}
      gte0 = f32[8,16] get-tuple-element(ag), index=0
      gte1 = f32[4] get-tuple-element(ag), index=1
      ROOT t = (f32[8,16], f32[4]) tuple(gte0, gte1)
    }
  )hlo",
                                                    /*replica_count=*/2));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig lone_reduce = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "reduce" sequential: 2 }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(fusion, lone_reduce),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("per collective root output")));

  TilingConfig with_root_tiles = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors { instruction: "root@1" parallel: 2 }
    anchors { instruction: "reduce" sequential: 2 }
  )pb");
  EXPECT_OK(VerifyTilingConfig(fusion, with_root_tiles));
}

TEST_F(TilingConfigVerifierTest, AcceptsLegacyOnlyBlockLevelFusionConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  BlockLevelFusionConfig config = ParseTextProtoOrDie(R"pb(
    output_tiles { sizes: [ 4, 8 ] }
  )pb");
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest, AcceptsValidTilingInBlockLevelFusionConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  BlockLevelFusionConfig config = ParseTextProtoOrDie(R"pb(
    tiling {
      anchors {
        instruction: "root"
        parallel: [ 4, 8 ]
      }
    }
  )pb");
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest, RejectsTilingCombinedWithOutputTiles) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  BlockLevelFusionConfig config = ParseTextProtoOrDie(R"pb(
    output_tiles { sizes: [ 4, 8 ] }
    tiling {
      anchors {
        instruction: "root"
        parallel: [ 4, 8 ]
      }
    }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("output_tiles")));
}

TEST_F(TilingConfigVerifierTest, RejectsTilingCombinedWithSequentialTileSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  BlockLevelFusionConfig config = ParseTextProtoOrDie(R"pb(
    sequential_tile_sizes: 8
    tiling {
      anchors {
        instruction: "root"
        parallel: [ 4, 8 ]
      }
    }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sequential_tile_sizes")));
}

TEST_F(TilingConfigVerifierTest, RejectsTilingCombinedWithNumTilesPerPid) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  BlockLevelFusionConfig config = ParseTextProtoOrDie(R"pb(
    num_tiles_per_pid: 2
    tiling {
      anchors {
        instruction: "root"
        parallel: [ 4, 8 ]
      }
    }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(*module->entry_computation(), config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("num_tiles_per_pid")));
}

TEST_F(TilingConfigVerifierTest, RejectsTilingCombinedWithGroupSize) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  BlockLevelFusionConfig config = ParseTextProtoOrDie(R"pb(
    group_size: 2
    tiling {
      anchors {
        instruction: "root"
        parallel: [ 4, 8 ]
      }
    }
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("group_size")));
}

TEST_F(TilingConfigVerifierTest,
       BlockLevelFusionConfigPropagatesInvalidTilingError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  BlockLevelFusionConfig config = ParseTextProtoOrDie(R"pb(
    tiling {}
  )pb");
  EXPECT_THAT(
      VerifyTilingConfig(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
}

TEST_F(TilingConfigVerifierTest,
       IgnoresDeadInstructionsAndControlDependencies) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[4,16] parameter(0)
      q = f32[2] parameter(1)
      dead_ag = (f32[8,16], f32[4]) all-gather(p, q),
          dimensions={0}, replica_groups={{0,1}}
      n = f32[4,16] negate(p)
      m = f32[2] negate(q), control-predecessors={n}
      ROOT t = (f32[4,16], f32[2]) tuple(n, m)
    }
  )hlo",
                                                    /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_OK(VerifyTilingConfig(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest,
       ScanUsesFullRankOutputTilesAndNoSequentialSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    add {
      x = f32[4] parameter(0)
      y = f32[4] parameter(1)
      a = f32[4] add(x, y)
      ROOT t = (f32[4], f32[4]) tuple(a, a)
    }
    ENTRY main {
      p = f32[4,16] parameter(0)
      init = f32[4] parameter(1)
      s = (f32[4,16], f32[4]) scan(p, init), dimensions={1},
          num_carries=1, is_associative=true, to_apply=add
      ROOT gte = f32[4,16] get-tuple-element(s), index=0
    }
  )hlo"));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 1, 8 ]
    }
  )pb");
  EXPECT_OK(VerifyTilingConfig(fusion, config));
  config.mutable_anchors(0)->set_instruction("scan@0");
  EXPECT_OK(VerifyTilingConfig(fusion, config));

  TilingConfig with_sequential = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 1, 8 ]
    }
    anchors {
      instruction: "scan@0"
      sequential: [ 8 ]
    }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(fusion, with_sequential),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 0 sequential sizes")));

  TilingConfig truncated_parallel = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 1 ]
    }
  )pb");
  EXPECT_THAT(VerifyTilingConfig(fusion, truncated_parallel),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 2 parallel sizes")));
  truncated_parallel.mutable_anchors(0)->set_instruction("scan@0");
  EXPECT_THAT(VerifyTilingConfig(fusion, truncated_parallel),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 2 parallel sizes")));
}

}  // namespace
}  // namespace xla::xtile
