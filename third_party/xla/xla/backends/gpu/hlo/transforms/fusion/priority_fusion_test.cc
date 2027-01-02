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

#include "xla/backends/gpu/hlo/transforms/fusion/priority_fusion.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/fusion/hoist_fusion_boundary_bitcasts.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/transforms/copy_insertion.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla.pb.h"

namespace m = ::xla::match;

using ::testing::ElementsAre;
using ::testing::UnorderedElementsAre;

namespace xla {
namespace gpu {

class PriorityFusionTest : public HloHardwareIndependentTestBase {
 public:
  std::vector<HloFusionAnalysis::EmitterFusionKind> RunAndGetFusionKinds(
      absl::string_view hlo) {
    auto module = ParseAndReturnVerifiedModule(hlo).value();
    EXPECT_THAT(priority_fusion_.Run(module.get()),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(module->RemoveUnusedComputations(), absl_testing::IsOk());
    std::vector<HloFusionAnalysis::EmitterFusionKind> kinds;
    for (auto computation : module->computations()) {
      if (!computation->FusionInstruction()) {
        continue;
      }

      auto analysis = HloFusionAnalysis::Create(
          *computation->FusionInstruction(), device_info_);
      kinds.push_back(analysis.emitter_fusion_kind());
    }
    return kinds;
  }

  se::DeviceDescription device_info_ = TestGpuDeviceInfo::RTXA6000DeviceInfo();
  AliasInfo alias_info_;
  SymbolicExprContextPool symbolic_expr_context_pool_ =
      CreateSymbolicExprContextPool();
  PriorityFusion priority_fusion_ = [this] {
    GpuHloCostAnalysis::Options options;
    options.count_multiple_input_accesses = true;
    return PriorityFusion(/*thread_pool=*/nullptr, device_info_, &alias_info_,
                          options, &symbolic_expr_context_pool_);
  }();
};

bool IsGenericTritonFusionInstr(const HloInstruction* instr) {
  return IsGenericTritonFusion(*instr);
}

TEST_F(PriorityFusionTest, ParallelTilingSearchMatchesSerialTilingSearch) {
  constexpr absl::string_view kHlo = R"(
    HloModule test_module

    ENTRY main {
      %p0 = f32[64,256] parameter(0)
      %p1 = f32[64,256] parameter(1)
      %log = f32[64,256] log(%p0)
      %exp = f32[64,256] exponential(%p1)
      %multiply = f32[64,256] multiply(%log, %exp)
      %add = f32[64,256] add(%multiply, %p0)
      ROOT %negate = f32[64,256] negate(%add)
    })";

  HloModuleConfig config;
  config.set_debug_options(GetDebugOptionsForTest());
  config.mutable_debug_options()
      .set_xla_gpu_experimental_enable_triton_heroless_priority_fusion(true);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> serial_module,
                       ParseAndReturnVerifiedModule(kHlo, config));
  ASSERT_OK_AND_ASSIGN(bool serial_changed,
                       priority_fusion_.Run(serial_module.get()));
  ASSERT_TRUE(serial_changed);
  EXPECT_TRUE(absl::c_any_of(serial_module->entry_computation()->instructions(),
                             IsGenericTritonFusionInstr));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> parallel_module,
                       ParseAndReturnVerifiedModule(kHlo, config));
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test_pool", 8);
  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion parallel_priority_fusion(&thread_pool, device_info_,
                                          &alias_info_, options,
                                          &symbolic_expr_context_pool_);
  ASSERT_OK_AND_ASSIGN(bool parallel_changed,
                       parallel_priority_fusion.Run(parallel_module.get()));

  EXPECT_EQ(parallel_changed, serial_changed);
  EXPECT_EQ(parallel_module->ToString(HloPrintOptions::ShortParsable()),
            serial_module->ToString(HloPrintOptions::ShortParsable()));
}

TEST_F(PriorityFusionTest, FuseWithSharedArgument) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    ENTRY main {
      %p0 = f32[] parameter(0)
      %p1 = f32[] parameter(1)
      %subtract = f32[] subtract(%p0, %p1)
      %compare = pred[] compare(%subtract, %subtract), direction=NE
      %add = f32[] add(%p0, %p1)
      %abs = f32[] abs(%subtract)
      ROOT %select = f32[] select(%compare, %add, %abs)
    })")
                    .value();

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion()));
  EXPECT_EQ(root->fusion_kind(), HloInstruction::FusionKind::kLoop);
}

TEST_F(PriorityFusionTest, FusionOnStreamAnnotatedComputation) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module
    stream {
      %p0 = f32[] parameter(0)
      %p1 = f32[] parameter(1)
      %subtract = f32[] subtract(%p0, %p1)
      %compare = pred[] compare(%subtract, %subtract), direction=NE
      %add = f32[] add(%p0, %p1)
      %abs = f32[] abs(%subtract)
      ROOT %select = f32[] select(%compare, %add, %abs)
    }
    ENTRY main {
      %a = f32[] parameter(0)
      %b = f32[] parameter(1)
      ROOT %called = f32[] call(a, b), to_apply=stream,
        frontend_attributes={_xla_stream_annotation="1"}
    })")
                    .value();

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  // The call should still be there.
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Call()));

  // Instructions within the call are fused.
  HloInstruction* called_root =
      root->called_computations()[0]->root_instruction();
  EXPECT_THAT(called_root, GmockMatch(m::Fusion()));
  EXPECT_EQ(called_root->fusion_kind(), HloInstruction::FusionKind::kLoop);
}

TEST_F(PriorityFusionTest, FusionFusionWithDuplication) {
  absl::string_view kHlo = R"(
    HloModule test_module

    square {
      p = f32[16384]{0} parameter(0)
      ROOT m = f32[16384]{0} multiply(p, p)
    }

    exp {
      p = f32[16384]{0} parameter(0)
      ROOT e = f32[16384]{0} exponential(p)
    }

    log {
      p = f32[16384]{0} parameter(0)
      ROOT l = f32[16384]{0} log(p)
    }

    ENTRY main {
      p = f32[16384]{0} parameter(0)
      s = f32[16384]{0} fusion(p), kind=kLoop, calls=square
      e = f32[16384]{0} fusion(s), kind=kLoop, calls=exp
      l = f32[16384]{0} fusion(s), kind=kInput, calls=log
      ROOT t = (f32[16384], f32[16384]) tuple(l, e)
    })";

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK: ENTRY
CHECK-NEXT: %[[PARAM:.*]] = f32[16384]{0} parameter(0)
CHECK-NEXT: %[[FUSION_0:.*]] = f32[16384]{0} fusion(%[[PARAM]])
CHECK-NEXT: %[[FUSION_1:.*]] = f32[16384]{0} fusion(%[[PARAM]])
CHECK-NEXT: ROOT {{.*}} tuple(%[[FUSION_0]], %[[FUSION_1]])
  )");
}

TEST_F(PriorityFusionTest, FuseBroadcastIntoBitcastConsumers) {
  absl::string_view kHlo = R"(
    HloModule test_module

    ENTRY main {
      param_0 = f32[96]{0} parameter(0)
      broadcast = f32[8,96,128,7]{3,2,1,0} broadcast(param_0), dimensions={1}
      bitcast.6079.2 = f32[8,24,4,128,7]{4,3,2,1,0} bitcast(broadcast)
      ROOT transpose.1990.2 = f32[8,24,128,7,4]{4,3,2,1,0} transpose(bitcast.6079.2), dimensions={0,1,3,4,2}
    }
  )";
  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK:      ENTRY
CHECK-NEXT: %[[PARAM:.*]] = f32[96]{0} parameter(0)
CHECK-NEXT: ROOT %{{.*}} fusion(%[[PARAM]])
  )");
}

TEST_F(PriorityFusionTest, FuseWideningConvertIntoConsumers) {
  absl::string_view kHlo = R"(
    HloModule test_module

    ENTRY main {
      p = f16[512]{0} parameter(0)
      a = f16[512]{0} add(p, p)
      c = f32[512]{0} convert(a)
      s = f32[512]{0} multiply(c, c)
      bc = s32[512]{0} bitcast(c)
      ROOT t = (f32[512], s32[512]) tuple(s, bc)
    })";

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK:      ENTRY
CHECK-NEXT: %[[PARAM:.*]] = f16[512]{0} parameter(0)
CHECK-NEXT: %[[FUSION_F32:.*]] = f32[512]{0} fusion(%[[PARAM]])
CHECK-NEXT: %[[CONVERT_FUSION:.*]] = f32[512]{0} fusion(%[[PARAM]])
CHECK-NEXT: %[[BITCAST:.*]] = s32[512]{0} bitcast(%[[CONVERT_FUSION]])
CHECK-NEXT: ROOT %{{.*}} = (f32[512]{0}, s32[512]{0}) tuple(%[[FUSION_F32]], %[[BITCAST]])
  )");
}

TEST_F(PriorityFusionTest, DoNotFuseBitWidthChangingBitcast) {
  // `neg` is the producer that could be fused with `bitcast` and `mul`, but
  // since `bitcast` changes the bit width, we don't fuse it.
  auto module = *ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = s8[3,5,2]{2,1,0} parameter(0)
      neg = s8[3,5,2]{2,1,0} negate(p0)
      bitcast = s16[3,5]{1,0} bitcast(neg)
      mul = s8[3,5,2]{2,1,0} add(neg, neg)
      ROOT result = (s16[3,5]{1,0}, s8[3,5,2]{2,1,0}) tuple(bitcast, mul)
    })");

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(PriorityFusionTest, FuseConvertIntoReduce) {
  absl::string_view kHlo = R"(
    HloModule test_module

    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add.13235 = f32[] add(p0, p1)
    }

    ENTRY main {
      param_0_0.79 = bf16[1024,8192]{1,0} parameter(0)
      param_1_0.79 = bf16[1024,8192]{1,0} parameter(1)
      param_2.483 = f32[8192]{0} parameter(2)
      param_4.2892 = bf16[1024,8192]{1,0} parameter(3)
      convert.21854 = f32[1024,8192]{1,0} convert(param_0_0.79)
      convert.21855 = f32[1024,8192]{1,0} convert(param_1_0.79)
      constant_7773 = f32[] constant(0)
      broadcast.14555 = f32[1024,8192]{1,0} broadcast(param_2.483), dimensions={1}
      multiply.6906 = f32[1024,8192]{1,0} multiply(broadcast.14555, convert.21854)
      reduce.4813 = f32[1024]{0} reduce(multiply.6906, constant_7773), dimensions={1}, to_apply=add
      convert.13970 = bf16[1024]{0} convert(reduce.4813)
      convert.21534 = f32[1024,8192]{1,0} convert(param_4.2892)
      multiply.6910.clone.1 = f32[1024,8192]{1,0} multiply(broadcast.14555, convert.21534)
      reduce.4811.clone.1 = f32[1024]{0} reduce(multiply.6910.clone.1, constant_7773), dimensions={1}, to_apply=add
      convert.13967.clone.1 = bf16[1024]{0} convert(reduce.4811.clone.1)
      multiply.6908.clone.1 = f32[1024,8192]{1,0} multiply(broadcast.14555, convert.21855)
      reduce.4812.clone.1 = f32[1024]{0} reduce(multiply.6908.clone.1, constant_7773), dimensions={1}, to_apply=add
      convert.13969.clone.1 = bf16[1024]{0} convert(reduce.4812.clone.1)
      ROOT fusion.241 = (bf16[1024]{0}, bf16[1024]{0}, bf16[1024]{0}) tuple(convert.13970, convert.13967.clone.1, convert.13969.clone.1)
    })";

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK-COUNT-3: ROOT {{.*}} convert(
CHECK: ENTRY %main
CHECK-COUNT-3: fusion
  )");
}

TEST_F(PriorityFusionTest, ReductionEpilogueFusionRegressionTest) {
  // Regression test for epilogue fusion of convert into a reduction, even if
  // the convert has a bitcast as consumer.
  absl::string_view kHlo = R"(
    HloModule test_module

    add {
      rhs.407 = f32[] parameter(1)
      lhs.407 = f32[] parameter(0)
      ROOT add.24451 = f32[] add(lhs.407, rhs.407)
    }

    ENTRY main {
      param_1.15162 = f32[2752]{0} parameter(1)
      convert.44829 = bf16[2752]{0} convert(param_1.15162)
      bitcast.24686 = bf16[1,1,2752]{2,1,0} bitcast(convert.44829)
      convert.44468 = f32[1,1,2752]{2,1,0} convert(bitcast.24686)
      constant_13722 = bf16[] constant(1)
      convert.17451 = f32[] convert(constant_13722)
      broadcast.17565 = f32[1,1,2752]{2,1,0} broadcast(convert.17451), dimensions={}
      negate.167 = f32[1,1,2752]{2,1,0} negate(convert.44468)
      exponential.569 = f32[1,1,2752]{2,1,0} exponential(negate.167)
      add.1850 = f32[1,1,2752]{2,1,0} add(broadcast.17565, exponential.569)
      divide.1376 = f32[1,1,2752]{2,1,0} divide(broadcast.17565, add.1850)
      multiply.9709 = f32[1,1,2752]{2,1,0} multiply(convert.44468, divide.1376)
      param_0.15005 = f32[2752]{0} parameter(0)
      convert.44826 = bf16[2752]{0} convert(param_0.15005)
      bitcast.24683 = bf16[1,1,2752]{2,1,0} bitcast(convert.44826)
      convert.44467 = f32[1,1,2752]{2,1,0} convert(bitcast.24683)
      multiply.9708 = f32[1,1,2752]{2,1,0} multiply(multiply.9709, convert.44467)
      convert.16959 = bf16[1,1,2752]{2,1,0} convert(multiply.9708)
      fusion.3203 = bf16[2752]{0} bitcast(convert.16959)
      convert.15093 = f32[2752]{0} convert(fusion.3203)
      broadcast.13841 = f32[8192,2752]{1,0} broadcast(convert.15093), dimensions={1}
      param_0.15525 = bf16[8192,2752]{1,0} parameter(2)
      convert.13738 = f32[8192,2752]{1,0} convert(param_0.15525)
      multiply.6422 = f32[8192,2752]{1,0} multiply(broadcast.13841, convert.13738)
      constant_14382 = f32[] constant(0)
      fusion.339 = f32[8192]{0} reduce(multiply.6422, constant_14382), dimensions={1}, to_apply=add
      convert.44633 = bf16[8192]{0} convert(fusion.339)
      ROOT bitcast.24487 = bf16[1,1,8192]{2,1,0} bitcast(convert.44633)
    }
                                                     )";

  EXPECT_THAT(
      RunAndGetFusionKinds(kHlo),
      UnorderedElementsAre(HloFusionAnalysis::EmitterFusionKind::kLoop,
                           HloFusionAnalysis::EmitterFusionKind::kReduction));

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK: ENTRY
CHECK: ROOT {{.*}} bitcast({{.*}}fusion{{.*}})
  )");
}

TEST_F(PriorityFusionTest, DoNotChangeReductionFusionToLoopFusion) {
  // Regression test for epilogue fusion of slice into a reduction. The fusion
  // kind for the reduction fusion is intentionally chosen to be set to kLoop,
  // as we cannot rely on reductions always having fusion kind kInput.
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    add {
      rhs.407 = f32[] parameter(1)
      lhs.407 = f32[] parameter(0)
      ROOT add.24451 = f32[] add(lhs.407, rhs.407)
    }

    fused_computation {
      p0 = f32[16,64]{1,0} parameter(0)
      zero = f32[] constant(0.0)
      ROOT reduce = f32[16]{0} reduce(p0, zero), dimensions={1}, to_apply=add
    }

    ENTRY main {
      param0 = f32[16,64]{1,0} parameter(0)
      fusion = f32[16]{0} fusion(param0), kind=kLoop, calls=fused_computation
      ROOT slice = f32[8]{0} slice(fusion), slice={[0:8]}
    })");
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(PriorityFusionTest, DoNotFuseTransposeIntoReduce) {
  absl::string_view kHlo = R"(
    HloModule test_module

    add {
      Arg_1.1046 = f32[] parameter(1)
      Arg_0.1045 = f32[] parameter(0)
      ROOT add.3303 = f32[] add(Arg_0.1045, Arg_1.1046)
    }

    ENTRY main {
      param_0.17323 = pred[2048,2048]{1,0} parameter(0)
      broadcast.22829 = pred[1,12,2048,2048]{3,2,1,0} broadcast(param_0.17323), dimensions={2,3}
      param_1.19761 = bf16[2048,24576]{1,0} parameter(1)
      convert.29880.clone.1 = f32[2048,24576]{1,0} convert(param_1.19761)
      constant_10033_clone_1 = bf16[] constant(0.02002)
      convert.30056.clone.1 = f32[] convert(constant_10033_clone_1)
      broadcast.18898.clone.1 = f32[2048,24576]{1,0} broadcast(convert.30056.clone.1), dimensions={}
      multiply.13451.clone.1 = f32[2048,24576]{1,0} multiply(convert.29880.clone.1, broadcast.18898.clone.1)
      tanh.798.clone.1 = f32[2048,24576]{1,0} tanh(multiply.13451.clone.1)
      constant_10244_clone_1 = bf16[] constant(50)
      convert.30039.clone.1 = f32[] convert(constant_10244_clone_1)
      broadcast.18310.clone.1 = f32[2048,24576]{1,0} broadcast(convert.30039.clone.1), dimensions={}
      multiply.12550.clone.1 = f32[2048,24576]{1,0} multiply(tanh.798.clone.1, broadcast.18310.clone.1)
      convert.29370.clone.1 = bf16[2048,24576]{1,0} convert(multiply.12550.clone.1)
      bitcast.1 = bf16[2048,2048,12]{2,1,0} bitcast(convert.29370.clone.1)
      transpose.6582 = bf16[12,2048,2048]{2,1,0} transpose(bitcast.1), dimensions={2,1,0}
      bitcast = bf16[1,12,2048,2048]{3,2,1,0} bitcast(transpose.6582)
      convert.33705 = f32[1,12,2048,2048]{3,2,1,0} convert(bitcast)
      constant_10212 = f32[] constant(-2.38197633e+38)
      broadcast.22828 = f32[1,12,2048,2048]{3,2,1,0} broadcast(constant_10212), dimensions={}
      select.589 = f32[1,12,2048,2048]{3,2,1,0} select(broadcast.22829, convert.33705, broadcast.22828)
      bitcast.22075 = f32[12,2048,2048]{2,1,0} bitcast(select.589)
      constant_10192 = f32[] constant(-inf)
      reduce.1614 = f32[12,2048]{1,0} reduce(bitcast.22075, constant_10192), dimensions={2}, to_apply=add

      predarg = pred[1,1,2048,2048]{3,2,1,0} parameter(2)
      bitcast.11069 = pred[2048,2048]{1,0} bitcast(predarg)

      broadcast.22825 = pred[1,12,2048,2048]{3,2,1,0} broadcast(bitcast.11069), dimensions={2,3}
      transpose.6580 = bf16[12,2048,2048]{2,1,0} transpose(bitcast.1), dimensions={2,1,0}
      bitcast.2 = bf16[1,12,2048,2048]{3,2,1,0} bitcast(transpose.6580)
      convert.33703 = f32[1,12,2048,2048]{3,2,1,0} convert(bitcast.2)
      constant_10213 = f32[] constant(-2.38197633e+38)
      broadcast.22824 = f32[1,12,2048,2048]{3,2,1,0} broadcast(constant_10213), dimensions={}
      select.587 = f32[1,12,2048,2048]{3,2,1,0} select(broadcast.22825, convert.33703, broadcast.22824)
      broadcast.22819 = f32[1,12,2048,2048]{3,2,1,0} broadcast(reduce.1614), dimensions={1,2}
      subtract.1129 = f32[1,12,2048,2048]{3,2,1,0} subtract(select.587, broadcast.22819)
      exponential.418 = f32[1,12,2048,2048]{3,2,1,0} exponential(subtract.1129)
      bitcast.22074 = f32[12,2048,2048]{2,1,0} bitcast(exponential.418)
      constant_10490 = f32[] constant(0)
      reduce.1613 = f32[12,2048]{1,0} reduce(bitcast.22074, constant_10490), dimensions={2}, to_apply=add

      constant_468 = f32[] constant(-2.38197633e+38)
      broadcast.22833 = pred[1,12,2048,2048]{3,2,1,0} broadcast(bitcast.11069), dimensions={2,3}
      transpose.6584 = bf16[12,2048,2048]{2,1,0} transpose(bitcast.1), dimensions={2,1,0}
      bitcast.3 = bf16[1,12,2048,2048]{3,2,1,0} bitcast(transpose.6584)
      convert.33707 = f32[1,12,2048,2048]{3,2,1,0} convert(bitcast.3)
      broadcast.22832 = f32[1,12,2048,2048]{3,2,1,0} broadcast(constant_468), dimensions={}
      select.591 = f32[1,12,2048,2048]{3,2,1,0} select(broadcast.22833, convert.33707, broadcast.22832)
      broadcast.22821 = f32[1,12,2048,2048]{3,2,1,0} broadcast(reduce.1614), dimensions={1,2}
      subtract.1131 = f32[1,12,2048,2048]{3,2,1,0} subtract(select.591, broadcast.22821)
      exponential.420 = f32[1,12,2048,2048]{3,2,1,0} exponential(subtract.1131)
      broadcast.18351 = f32[1,12,2048,2048]{3,2,1,0} broadcast(reduce.1613), dimensions={1,2}
      divide.340 = f32[1,12,2048,2048]{3,2,1,0} divide(exponential.420, broadcast.18351)
      ROOT convert.29418 = bf16[1,12,2048,2048]{3,2,1,0} convert(divide.340)
    })";

  using Kind = HloFusionAnalysis::EmitterFusionKind;
  EXPECT_THAT(
      RunAndGetFusionKinds(kHlo),
      UnorderedElementsAre(Kind::kLoop, Kind::kLoop, Kind::kLoop,
                           Kind::kReduction, Kind::kReduction, Kind::kTranspose,
                           Kind::kTranspose, Kind::kTranspose));
}

TEST_F(PriorityFusionTest, DoNotFuseReduceIntoReduce) {
  absl::string_view kHlo = R"(
    HloModule test_module

    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add.13235 = f32[] add(p0, p1)
    }

    ENTRY main {
      p0 = f32[8,4,128,226]{3,2,1,0} parameter(0)
      c0 = f32[] constant(0)
      r0 = f32[8,4,128]{2,1,0} reduce(p0, c0), dimensions={3}, to_apply=add
      ROOT r1 = f32[8,4]{1,0} reduce(r0, c0), dimensions={2}, to_apply=add
    })";

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK: ROOT {{.*}} reduce(
CHECK: ROOT {{.*}} reduce(
  )");
}

TEST_F(PriorityFusionTest, ConvertFusedIntoReduce) {
  absl::string_view kHlo = R"(
    HloModule test_module

    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add.13235 = f32[] add(p0, p1)
    }

    ENTRY main {
      param_0_0.79 = bf16[1024,8192]{1,0} parameter(0)
      param_1_0.79 = bf16[1024,8192]{1,0} parameter(1)
      param_2.483 = f32[8192]{0} parameter(2)
      param_4.2892 = bf16[1024,8192]{1,0} parameter(3)
      convert.21854 = f32[1024,8192]{1,0} convert(param_0_0.79)
      convert.21855 = f32[1024,8192]{1,0} convert(param_1_0.79)
      constant_7773 = f32[] constant(0)
      broadcast.14555 = f32[1024,8192]{1,0} broadcast(param_2.483), dimensions={1}
      multiply.6906 = f32[1024,8192]{1,0} multiply(broadcast.14555, convert.21854)
      reduce.4813 = f32[1024]{0} reduce(multiply.6906, constant_7773), dimensions={1}, to_apply=add
      convert.13970 = bf16[1024]{0} convert(reduce.4813)
      convert.21534 = f32[1024,8192]{1,0} convert(param_4.2892)
      multiply.6910.clone.1 = f32[1024,8192]{1,0} multiply(broadcast.14555, convert.21534)
      reduce.4811.clone.1 = f32[1024]{0} reduce(multiply.6910.clone.1, constant_7773), dimensions={1}, to_apply=add
      convert.13967.clone.1 = bf16[1024]{0} convert(reduce.4811.clone.1)
      multiply.6908.clone.1 = f32[1024,8192]{1,0} multiply(broadcast.14555, convert.21855)
      reduce.4812.clone.1 = f32[1024]{0} reduce(multiply.6908.clone.1, constant_7773), dimensions={1}, to_apply=add
      convert.13969.clone.1 = bf16[1024]{0} convert(reduce.4812.clone.1)
      ROOT fusion.241 = (bf16[1024]{0}, bf16[1024]{0}, bf16[1024]{0}) tuple(convert.13970, convert.13967.clone.1, convert.13969.clone.1)
    })";

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK-COUNT-3: ROOT {{.*}} convert(
CHECK: ENTRY %main
CHECK-COUNT-3: fusion(
CHECK-NOT: fusion(
  )");
}

TEST_F(PriorityFusionTest, DoNotFuseDynamicUpdateSliceIntoReduce) {
  absl::string_view kHlo = R"(
    HloModule test_module

add {
  Arg_1.1046 = f32[] parameter(1)
  Arg_0.1045 = f32[] parameter(0)
  ROOT add.3303 = f32[] add(Arg_0.1045, Arg_1.1046)
}

ENTRY main {
  param_0.10549 = f32[4,2112]{1,0} parameter(0)
  param_5.2561 = pred[] parameter(5)
  broadcast.19725 = pred[4,1]{1,0} broadcast(param_5.2561), dimensions={}
  param_1.11587 = pred[4]{0} parameter(1)
  constant_5837 = f32[] constant(1)
  broadcast.19723 = f32[4]{0} broadcast(constant_5837), dimensions={}
  param_2.5952 = f32[4,8000]{1,0} parameter(2)
  param_3.4004 = f32[4]{0} parameter(3)
  broadcast.19718 = f32[4,8000]{1,0} broadcast(param_3.4004), dimensions={0}
  subtract.1112 = f32[4,8000]{1,0} subtract(param_2.5952, broadcast.19718)
  exponential.418 = f32[4,8000]{1,0} exponential(subtract.1112)
  constant_6254 = f32[] constant(0)
  reduce.1154 = f32[4]{0} reduce(exponential.418, constant_6254), dimensions={1}, to_apply=add
  log.38 = f32[4]{0} log(reduce.1154)
  broadcast.19717 = f32[4,8000]{1,0} broadcast(log.38), dimensions={0}
  subtract.1111 = f32[4,8000]{1,0} subtract(subtract.1112, broadcast.19717)
  iota.170 = s32[4,1]{1,0} iota(), iota_dimension=0
  constant_6281 = s32[] constant(0)
  broadcast.19735 = s32[4]{0} broadcast(constant_6281), dimensions={}
  param_4.3400 = s32[4,8000]{1,0} parameter(4)
  slice.3186 = s32[4,40]{1,0} slice(param_4.3400), slice={[0:4], [0:40]}
  iota.168 = s32[4,1]{1,0} iota(), iota_dimension=0
  param_7.1596 = s32[4]{0} parameter(7)
  compare.341 = pred[4]{0} compare(param_7.1596, broadcast.19735), direction=LT
  constant_5833 = s32[] constant(40)
  broadcast.19731 = s32[4]{0} broadcast(constant_5833), dimensions={}
  add.8348 = s32[4]{0} add(param_7.1596, broadcast.19731)
  select.418 = s32[4]{0} select(compare.341, add.8348, param_7.1596)
  bitcast.20942 = s32[4,1]{1,0} bitcast(select.418)
  concatenate.1337 = s32[4,2]{1,0} concatenate(iota.168, bitcast.20942), dimensions={1}
  gather.43 = s32[4,1,1]{2,1,0} gather(slice.3186, concatenate.1337), offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0,1}, index_vector_dim=1, slice_sizes={1,1}
  bitcast.20941 = s32[4]{0} bitcast(gather.43)
  select.398 = s32[4]{0} select(param_1.11587, broadcast.19735, bitcast.20941)
  compare.334 = pred[4]{0} compare(select.398, broadcast.19735), direction=LT
  constant_6260 = s32[] constant(8000)
  broadcast.19720 = s32[4]{0} broadcast(constant_6260), dimensions={}
  add.8336 = s32[4]{0} add(select.398, broadcast.19720)
  select.396 = s32[4]{0} select(compare.334, add.8336, select.398)
  bitcast.20830 = s32[4,1]{1,0} bitcast(select.396)
  concatenate.1308 = s32[4,2]{1,0} concatenate(iota.170, bitcast.20830), dimensions={1}
  gather.41 = f32[4,1,1]{2,1,0} gather(subtract.1111, concatenate.1308), offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0,1}, index_vector_dim=1, slice_sizes={1,1}
  bitcast.20824 = f32[4]{0} bitcast(gather.41)
  select.389 = f32[4]{0} select(param_1.11587, broadcast.19723, bitcast.20824)
  bitcast.20823 = f32[4,1]{1,0} bitcast(select.389)
  param_6.1719 = s32[] parameter(6)
  constant_6323 = s32[] constant(2048)
  add.8549 = s32[] add(param_6.1719, constant_6323)
  compare.388 = pred[] compare(add.8549, constant_6281), direction=LT
  constant_5436 = s32[] constant(4160)
  add.8339 = s32[] add(param_6.1719, constant_5436)
  select.409 = s32[] select(compare.388, add.8339, add.8549)
  dynamic-slice.36 = f32[4,1]{1,0} dynamic-slice(param_0.10549, constant_6281, select.409), dynamic_slice_sizes={4,1}
  select.388 = f32[4,1]{1,0} select(broadcast.19725, bitcast.20823, dynamic-slice.36)
  ROOT dynamic-update-slice.307 = f32[4,2112]{1,0} dynamic-update-slice(param_0.10549, select.388, constant_6281, select.409)
})";

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK: %[[REDUCE:.*]] = {{.*}} reduce(
CHECK: ROOT {{.*}} log(%[[REDUCE]])
CHECK: ROOT {{.*}} dynamic-update-slice(
CHECK: ENTRY
CHECK-COUNT-3: fusion(
  )");
}

TEST_F(PriorityFusionTest, DontFuseIntoFirstOperandOfScatter) {
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    add {
      lhs = s32[] parameter(0)
      rhs = s32[] parameter(1)
      ROOT add = s32[] add(lhs, rhs)
    }

    ENTRY FuseIntoScatter {
      p0 = s32[3,3] parameter(0)
      operand = s32[3,3] add(p0, p0)
      p1 = s32[2,1] parameter(1)
      indices = s32[2,1] add(p1, p1)
      p2 = s32[2,3] parameter(2)
      updates = s32[2,3] add(p2, p2)
      scatter = s32[3,3] scatter(operand, indices, updates),
          to_apply=add,
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1
      ROOT add = s32[3,3] add(scatter, scatter)
    })");

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Add(m::Fusion(&fusion), m::Fusion())));
  EXPECT_EQ(fusion->fusion_kind(), HloInstruction::FusionKind::kInput);
  EXPECT_THAT(fusion->fused_expression_root(),
              GmockMatch(m::Scatter(m::Parameter(), m::Add(), m::Add())));
}

// This test is similar to DontFuseIntoFirstOperandOfScatter, but PriorityFusion
// has a separate run to fuse constants. Fusing anything into a scatter fusion
// will fail in the emitter.
TEST_F(PriorityFusionTest, DontFuseConstantIntoFirstOperandOfScatter) {
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    add {
      lhs = s32[] parameter(0)
      rhs = s32[] parameter(1)
      ROOT add = s32[] add(lhs, rhs)
    }

    ENTRY FuseIntoScatter {
      operand = s32[1] constant({0})
      indices = s32[24,1] parameter(0)
      constant = s32[] constant(1)
      updates = s32[24,1] broadcast(constant)
      ROOT scatter = s32[1] scatter(operand, indices, updates),
          to_apply=add,
          update_window_dims={1},
          inserted_window_dims={},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1
    })");

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root, GmockMatch(m::Fusion(m::Constant(), m::Parameter())));
  EXPECT_EQ(root->fusion_kind(), HloInstruction::FusionKind::kInput);
  EXPECT_THAT(root->fused_expression_root(),
              GmockMatch(m::Scatter(m::Parameter(), m::Parameter(),
                                    m::Broadcast(m::Constant()))));
}

TEST_F(PriorityFusionTest, DoNotFuseReduceIntoReduceEvenIfOccupancyIsHigh) {
  constexpr absl::string_view kHlo = R"(
    HloModule test_module

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[4,3584,128,168]{3,2,1,0} parameter(0)
      c = f32[] constant(0)
      r1 = f32[4,3584,128]{2,1,0} reduce(p0, c), dimensions={3}, to_apply=add
      ROOT r2 = f32[4,3584]{1,0} reduce(r1, c), dimensions={2}, to_apply=add
    })";

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK: ROOT {{.*}} reduce(
CHECK: ROOT {{.*}} reduce(
  )");
}

TEST_F(PriorityFusionTest, FuseReductionEpilogueWithMultipleUsers) {
  // Regression test that verifies we correctly fuse the `log` into the reduce.
  constexpr absl::string_view kHlo = R"(
    HloModule test_module

    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }

    fused_computation {
      p0 = f32[64,16384]{1,0} parameter(0)
      c0 = f32[] constant(0)
      ROOT reduce.858 = f32[64]{0} reduce(p0, c0), dimensions={1}, to_apply=add
    }

    ENTRY main {
      p0 = f32[64,16384]{1,0} parameter(0)
      fusion = f32[64]{0} fusion(p0), kind=kInput, calls=fused_computation
      log = f32[64]{0} log(fusion)
      negate = f32[64]{0} custom-call(log), custom_call_target="negate"
      ROOT add = f32[64]{0} add(negate, log)
    }
  )";

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
    CHECK: ENTRY
    CHECK: %[[PARAM:.*]] = {{.*}} parameter(0)
    CHECK: %[[FUSION:.*]] = {{.*}} fusion(%[[PARAM]])
    CHECK: custom-call(%[[FUSION]])
  )");
}

TEST_F(PriorityFusionTest, EpilogueFusion) {
  absl::string_view kHlo = R"(
    HloModule test_module

    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add.13235 = f32[] add(p0, p1)
    }

    fused_computation.1 {
      p0 = f32[8,4,128,226]{3,2,1,0} parameter(0)
      c0 = f32[] constant(0)
      ROOT r0 = f32[8,4,128]{2,1,0} reduce(p0, c0), dimensions={3}, to_apply=add
    }

    fused_computation.2 {
      p0 = f32[8,4,128]{2,1,0} parameter(0)
      r1 = f32[8,4,128]{2,1,0} log(p0)
      ROOT r2 = f32[8,4,128]{2,1,0} log(r1)
    }

    ENTRY main {
      p0 = f32[8,4,128,226]{3,2,1,0} parameter(0)
      f1 = f32[8,4,128]{2,1,0} fusion(p0), kind=kInput, calls=%fused_computation.1
      ROOT fusion = f32[8,4,128]{2,1,0} fusion(f1), kind=kLoop, calls=%fused_computation.2
    })";

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion_), R"(
CHECK: ROOT {{.*}} = f32[8,4,128]{2,1,0} fusion(%p{{.*}}), kind=kInput, calls=%fused_computation)");
}

TEST_F(PriorityFusionTest, EpilogueFusionFails) {
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add.13235 = f32[] add(p0, p1)
    }

    fused_computation.1 {
      p0 = f32[28672,4096]{1,0} parameter(0)
      c0 = f32[] constant(0)
      ROOT r = f32[28672]{0} reduce(p0, c0), dimensions={1}, to_apply=add
    }

    fused_computation.2 {
      p0 = f32[28672]{0} parameter(0)
      p1 = f32[28672]{0} parameter(1)
      ROOT a = f32[28672]{0} add(p0, p1)
    }

    ENTRY main {
      p0 = f32[28672,4096]{1,0} parameter(0)
      p1 = f32[28672]{0} parameter(1)
      f = f32[28672]{0} fusion(p0), kind=kInput, calls=%fused_computation.1
      ROOT fusion = f32[28672]{0} fusion(f,p1), kind=kLoop, calls=%fused_computation.2
    })");

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(PriorityFusionTest, DoNotFuseIntoRoot) {
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    ENTRY %main (p.0: u32[2], p.1: u32[]) -> u32[2] {
      %p.0 = u32[2]{0} parameter(0)
      %p.1 = u32[] parameter(1)
      ROOT %broadcast = u32[2]{0} broadcast(u32[] %p.1), dimensions={}, sharding={replicated}
      %add = u32[2]{0} add(u32[2]{0} %p.0, u32[2]{0} %broadcast)
      %tuple.1 = (u32[2]{0}) tuple(u32[2]{0} %add)
      %token.0 = token[] after-all()
      %outfeed.6 = token[] outfeed((u32[2]{0}) %tuple.1, token[] %token.0), outfeed_shape=(u32[2]{0}), sharding={maximal device=0}
    })");

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(PriorityFusionTest, DontFuseConcat) {
  // Regression test that verifies we don't fuse concat into a column reduction.
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule module

    %maximum (param_0: f32[], param_1: f32[]) -> f32[] {
      %param_0 = f32[] parameter(0)
      %param_1 = f32[] parameter(1)
      ROOT %maximum = f32[] maximum(f32[] %param_0, f32[] %param_1)
    }

    %fused_concat (param_0: f32[1,4,401,8,8], param_1: f32[1,1,4,1023,8], param_2: bf16[1,4,1023,8,8]) -> f32[1,4,1424,8,8] {
      %param_2 = bf16[1,4,1023,8,8]{4,3,2,1,0} parameter(2)
      %convert = f32[1,4,1023,8,8]{4,3,2,1,0} convert(bf16[1,4,1023,8,8]{4,3,2,1,0} %param_2)
      %param_1 = f32[1,1,4,1023,8]{4,3,2,1,0} parameter(1)
      %bitcast = f32[4,1023,8]{2,1,0} bitcast(f32[1,1,4,1023,8]{4,3,2,1,0} %param_1)
      %broadcast = f32[1,4,1023,8,8]{4,3,2,1,0} broadcast(f32[4,1023,8]{2,1,0} %bitcast), dimensions={1,2,4}
      %add = f32[1,4,1023,8,8]{4,3,2,1,0} add(f32[1,4,1023,8,8]{4,3,2,1,0} %convert, f32[1,4,1023,8,8]{4,3,2,1,0} %broadcast)
      %param_0 = f32[1,4,401,8,8]{4,3,2,1,0} parameter(0)
      ROOT %concatenate = f32[1,4,1424,8,8]{4,3,2,1,0} concatenate(f32[1,4,1023,8,8]{4,3,2,1,0} %add, f32[1,4,401,8,8]{4,3,2,1,0} %param_0), dimensions={2}
    }

    %fused_reduce (param_0: f32[], param_1: f32[1,4,1424,8,8]) -> f32[4,8,8] {
      %param_1 = f32[1,4,1424,8,8]{4,3,2,1,0} parameter(1)
      %bitcast = f32[4,1424,8,8]{3,2,1,0} bitcast(f32[1,4,1424,8,8]{4,3,2,1,0} %param_1)
      %param_0 = f32[] parameter(0)
      ROOT %reduce = f32[4,8,8]{2,1,0} reduce(f32[4,1424,8,8]{3,2,1,0} %bitcast, f32[] %param_0), dimensions={1}, to_apply=%maximum
    }

    %fused_broadcast (param_0: f32[1,4,1424,8,8], param_1: f32[4,8,8]) -> f32[1,4,1424,8,8] {
      %param_0 = f32[1,4,1424,8,8]{4,3,2,1,0} parameter(0)
      %param_1 = f32[4,8,8]{2,1,0} parameter(1)
      %broadcast = f32[1,4,1424,8,8]{4,3,2,1,0} broadcast(f32[4,8,8]{2,1,0} %param_1), dimensions={1,3,4}
      ROOT %subtract = f32[1,4,1424,8,8]{4,3,2,1,0} subtract(f32[1,4,1424,8,8]{4,3,2,1,0} %param_0, f32[1,4,1424,8,8]{4,3,2,1,0} %broadcast)
    }

    ENTRY fusion {
      %param_0 = f32[1,4,401,8,8]{4,3,2,1,0} parameter(0)
      %param_1 = f32[1,1,4,1023,8]{4,3,2,1,0} parameter(1)
      %param_2 = bf16[1,4,1023,8,8]{4,3,2,1,0} parameter(2)
      %concat = f32[1,4,1424,8,8]{4,3,2,1,0} fusion(%param_0, %param_1, %param_2), kind=kLoop, calls=fused_concat
      %param_3 = f32[] parameter(3)
      %reduce = f32[4,8,8]{2,1,0} fusion(%param_3, %concat), kind=kLoop, calls=fused_reduce
      %param_4 = f32[4,8,8]{2,1,0} parameter(4)
      %broadcast = f32[1,4,1424,8,8]{4,3,2,1,0} fusion(%concat, %param_4), kind=kLoop, calls=fused_broadcast
      ROOT tuple = (f32[4,8,8]{2,1,0}, f32[1,4,1424,8,8]{4,3,2,1,0}) tuple(%reduce, %broadcast)
    }
  )");

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(PriorityFusionTest, FuseOnlySmallConstant) {
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule module

    ENTRY main {
      param_0 = f32[32,32]{1,0} parameter(0)
      c_1 = f32[] constant(1)
      c_2 = f32[32,32] constant({...})
      broadcast = f32[32,32]{1,0} broadcast(c_1), dimensions={}
      add = f32[32,32]{1,0} add(param_0, broadcast)
      ROOT mul = f32[32,32]{1,0} multiply(c_2, add)
    }
  )");
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root, GmockMatch(m::Fusion(m::Constant(), m::Parameter())));
  EXPECT_THAT(root->fused_expression_root(),
              GmockMatch(m::Multiply(
                  m::Parameter(),
                  m::Add(m::Parameter(), m::Broadcast(m::Constant())))));
}

TEST_F(PriorityFusionTest, FuseSmallConstantIntoTritonFusion) {
  auto module = *ParseAndReturnVerifiedModule(R"(
HloModule module

add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

triton_computation {
  param_0 = f32[32,64] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT reduce = f32[32] reduce(param_0, param_1), dimensions={1}, to_apply=add
}

ENTRY main {
  param_0 = f32[32,64] parameter(0)
  c_0 = f32[] constant(0)
  ROOT triton_softmax = f32[32] fusion(param_0, c_0), kind=kCustom, calls=triton_computation, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1"]}],"num_warps":"1"}}}
})");
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root, GmockMatch(m::Fusion(m::Parameter())));
  EXPECT_THAT(root->fused_expression_root(),
              GmockMatch(m::Reduce(m::Parameter(), m::Constant())));
}

TEST_F(PriorityFusionTest, FuseProducerConsumerMergedNotTooLarge) {
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule module

    fused_computation.1 {
      iota.9.7 = s32[3,1,1]{2,1,0} iota(), iota_dimension=0
      param_3.29 = s32[] parameter(2)
      pad.2.7 = s32[3,1,2]{2,1,0} pad(iota.9.7, param_3.29), padding=0_0x0_0x0_1
      param_2.39 = s32[] parameter(1)
      broadcast.76.1 = s32[3,1,2]{2,1,0} broadcast(param_2.39), dimensions={}
      compare.9.1 = pred[3,1,2]{2,1,0} compare(pad.2.7, broadcast.76.1), direction=GE
      param_1.73 = s32[2]{0} parameter(0)
      broadcast.78.1 = s32[3,2]{1,0} broadcast(param_1.73), dimensions={1}
      bitcast.1 = s32[3,2]{1,0} bitcast(pad.2.7)
      compare.10.1 = pred[3,2]{1,0} compare(bitcast.1, broadcast.78.1), direction=LE
      bitcast.2 = pred[3,1,2]{2,1,0} bitcast(compare.10.1)
      ROOT and.3.1 = pred[3,1,2]{2,1,0} and(compare.9.1, bitcast.2)
    }

    and {
      x = pred[] parameter(0)
      y = pred[] parameter(1)
      ROOT and = pred[] and(x, y)
    }

    fused_computation.2 {
      param0 = pred[3,1,2]{2,1,0} parameter(0)
      slice = pred[1,1,2]{2,1,0} slice(param0), slice={[0:1], [0:1], [0:2]}
      bitcast = pred[2]{0} bitcast(slice)
      init = pred[] constant(true)
      reduce = pred[2]{0} reduce(param0, init), dimensions={0,1}, to_apply=and
      and = pred[2]{0} and(bitcast, reduce)
      pad = pred[3]{0} pad(and, init), padding=0_1
      broadcast = pred[3,2]{1,0} broadcast(pad), dimensions={0}
      bitcast2 = pred[6]{0} bitcast(broadcast)
      broadcast2 = pred[2,3]{1,0} broadcast(pad), dimensions={1}
      bitcast3 = pred[6]{0} bitcast(broadcast2)
      ROOT and2 = pred[6]{0} and(bitcast2, bitcast3)
    }

    ENTRY main {
      p0 = s32[2]{0} parameter(0)
      p1 = s32[] parameter(1)
      p2 = s32[] parameter(2)
      fusion1 = pred[3,1,2]{2,1,0} fusion(p0, p1, p2), kind=kLoop, calls=fused_computation.1
      ROOT fusion2 = pred[6]{0} fusion(fusion1), kind=kInput, calls=fused_computation.2
    }
  )");
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(PriorityFusionTest, CanMergeTritonFusionWithBothProducerAndConsumer) {
  const std::string kHloText = R"(
HloModule t
add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

producer_computation {
  parameter_0 = f32[125]{0} parameter(0)
  ROOT broadcast = f32[125,127]{1,0} broadcast(parameter_0), dimensions={0}
}

consumer_computation {
  parameter_0 = f32[125,127]{1,0} parameter(0)
  parameter_1 = f32[125,127]{1,0} parameter(1)
  ROOT multiply = f32[125,127]{1,0} multiply(parameter_1, parameter_0)
}

triton_softmax_computation {
  parameter_0 = f32[125,127]{1,0} parameter(0)
  multiply_0 = f32[125,127]{1,0} multiply(parameter_0, parameter_0)
  constant_0 = f32[] constant(0)
  reduce_0 = f32[125]{0} reduce(multiply_0, constant_0), dimensions={1}, to_apply=add
  broadcast_4 = f32[125,127]{1,0} broadcast(reduce_0), dimensions={0}
  ROOT multiply = f32[125,127]{1,0} multiply(multiply_0, broadcast_4)
}

ENTRY main {
  param_0 = f32[125]{0} parameter(0)
  param_1 = f32[125,127]{1,0} parameter(1)
  producer_fusion = f32[125,127]{1,0} fusion(param_0), kind=kLoop, calls=producer_computation
  triton_softmax = f32[125,127]{1,0} fusion(producer_fusion), kind=kCustom, calls=triton_softmax_computation, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","127"]}],"num_warps":"1"}}}
  ROOT consumer_fusion = f32[125,127]{1,0} fusion(param_1, triton_softmax), kind=kLoop, calls=consumer_computation
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  EXPECT_TRUE(priority_fusion_.Run(module.get()).value());
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion(m::Parameter(), m::Parameter())));
  EXPECT_EQ(root->fusion_kind(), HloInstruction::FusionKind::kCustom);
  ASSERT_TRUE(IsGenericTritonFusion(*root));

  EXPECT_TRUE(root->backend_config<GpuBackendConfig>()
                  ->fusion_backend_config()
                  .has_block_level_fusion_config());
  EXPECT_EQ(root->backend_config<GpuBackendConfig>()
                ->fusion_backend_config()
                .block_level_fusion_config()
                .output_tiles(0)
                .sizes_size(),
            2);
}

TEST_F(PriorityFusionTest, FuseTritonProducerWithTwoConsumers) {
  const std::string kHloText = R"(
HloModule t
add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

producer_computation {
  parameter_0 = f32[125]{0} parameter(0)
  ROOT broadcast = f32[125,127] broadcast(parameter_0), dimensions={0}
}

consumer_computation.1 {
  parameter_0 = f32[125,127] parameter(0)
  ROOT log = f32[125,127] log(parameter_0)
}

consumer_computation.2 {
  parameter_0 = f32[125,127] parameter(0)
  ROOT exp = f32[125,127] exponential(parameter_0)
}

ENTRY main {
  param_0 = f32[125]{0} parameter(0)
  producer_fusion = f32[125,127] fusion(param_0), kind=kCustom, calls=producer_computation, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","127"]}],"num_warps":"1"}}}
  consumer_fusion.1 = f32[125,127] fusion(producer_fusion), kind=kLoop, calls=consumer_computation.1
  consumer_fusion.2 = f32[125,127] fusion(producer_fusion), kind=kLoop, calls=consumer_computation.2
  ROOT tuple = (f32[125,127], f32[125,127]) tuple(consumer_fusion.1, consumer_fusion.2)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  EXPECT_TRUE(priority_fusion_.Run(module.get()).value());
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction *fusion1, *fusion2;
  EXPECT_THAT(root, GmockMatch(m::Tuple(m::Fusion(&fusion1, m::Parameter()),
                                        m::Fusion(&fusion2, m::Parameter()))));
  EXPECT_TRUE(IsGenericTritonFusion(*fusion1));
  ASSERT_OK_AND_ASSIGN(auto backend_config1,
                       fusion1->backend_config<GpuBackendConfig>());
  EXPECT_TRUE(
      backend_config1.fusion_backend_config().has_block_level_fusion_config());
  EXPECT_EQ(backend_config1.fusion_backend_config()
                .block_level_fusion_config()
                .output_tiles(0)
                .sizes_size(),
            2);

  EXPECT_TRUE(IsGenericTritonFusion(*fusion2));
  ASSERT_OK_AND_ASSIGN(auto backend_config2,
                       fusion2->backend_config<GpuBackendConfig>());
  EXPECT_TRUE(
      backend_config2.fusion_backend_config().has_block_level_fusion_config());
  EXPECT_EQ(backend_config2.fusion_backend_config()
                .block_level_fusion_config()
                .output_tiles(0)
                .sizes_size(),
            2);
}

TEST_F(PriorityFusionTest,
       FuseTritonProducerWithTwoConsumersUsingMultiOutputFusion) {
  // TODO(b/530092114): support multi-output fusions.
  GTEST_SKIP() << "Multi-output fusions are not supported with tile-based "
                  "block-level emitter";
  const std::string kHloText = R"(
HloModule t

producer_computation {
  parameter_0 = f32[125]{0} parameter(0)
  ROOT broadcast = f32[125,127] broadcast(parameter_0), dimensions={0}
}

consumer_computation {
  parameter_0 = f32[125,127] parameter(0)
  ROOT log = f32[125,127] log(parameter_0)
}

ENTRY main {
  param_0 = f32[125]{0} parameter(0)
  producer_fusion = f32[125,127] fusion(param_0), kind=kCustom, calls=producer_computation, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","127"]}],"num_warps":"1"}}}
  consumer_fusion = f32[125,127] fusion(producer_fusion), kind=kLoop, calls=consumer_computation
  ROOT tuple = (f32[125,127], f32[125,127]) tuple(consumer_fusion, producer_fusion)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_unsupported_enable_triton_multi_output_fusion(false);
  EXPECT_FALSE(priority_fusion_.Run(module.get()).value());

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
  EXPECT_TRUE(priority_fusion_.Run(module.get()).value());
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction *fusion1, *fusion2;
  EXPECT_THAT(root,
              GmockMatch(m::Tuple(
                  m::GetTupleElement(m::Fusion(&fusion1, m::Parameter()), 0),
                  m::GetTupleElement(m::Fusion(&fusion2, m::Parameter()), 1))));
  EXPECT_EQ(fusion1, fusion2);
  EXPECT_TRUE(IsGenericTritonFusion(*fusion1));
  ASSERT_OK_AND_ASSIGN(auto backend_config1,
                       fusion1->backend_config<GpuBackendConfig>());
  EXPECT_TRUE(
      backend_config1.fusion_backend_config().has_block_level_fusion_config());
  EXPECT_EQ(backend_config1.fusion_backend_config()
                .block_level_fusion_config()
                .output_tiles(0)
                .sizes_size(),
            2);
}

TEST_F(PriorityFusionTest,
       FuseProducerWithTritonConsumerUsingMultiOutputFusion) {
  GTEST_SKIP() << "Multi-output fusions are not supported with tile-based "
                  "block-level emitter";
  const std::string kHloText = R"(
HloModule t

consumer_computation {
  parameter_0 = f32[125,127] parameter(0)
  ROOT log = f32[125,127] log(parameter_0)
}

ENTRY main {
  param_0 = f32[125]{0} parameter(0)
  producer = f32[125,127] broadcast(param_0), dimensions={0}
  consumer_fusion = f32[125,127] fusion(producer), kind=kCustom, calls=consumer_computation, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","127"]}],"num_warps":"1"}}}
  ROOT tuple = (f32[125,127], f32[125,127]) tuple(consumer_fusion, producer)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_unsupported_enable_triton_multi_output_fusion(false);
  EXPECT_FALSE(priority_fusion_.Run(module.get()).value());

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
  EXPECT_TRUE(priority_fusion_.Run(module.get()).value());
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction *fusion1, *fusion2;
  EXPECT_THAT(root,
              GmockMatch(m::Tuple(
                  m::GetTupleElement(m::Fusion(&fusion1, m::Parameter()), 0),
                  m::GetTupleElement(m::Fusion(&fusion2, m::Parameter()), 1))));
  EXPECT_EQ(fusion1, fusion2);
  EXPECT_TRUE(IsGenericTritonFusion(*fusion1));
  ASSERT_OK_AND_ASSIGN(auto backend_config1,
                       fusion1->backend_config<GpuBackendConfig>());
  EXPECT_TRUE(
      backend_config1.fusion_backend_config().has_block_level_fusion_config());
  EXPECT_EQ(backend_config1.fusion_backend_config()
                .block_level_fusion_config()
                .output_tiles(0)
                .sizes_size(),
            2);
}

TEST_F(PriorityFusionTest, FuseTritonFusionBothEndsUsingMultiOutputFusion) {
  GTEST_SKIP() << "Multi-output fusions are not supported with tile-based "
                  "block-level emitter";
  // Here, we fuse `fusion` first into `exp` and `sqrt`. When we try to fuse
  // `log` into the two fusions resulting from the previous step using
  // multi-output fusion, we currently don't allow that, as we would need to
  // select with which fusion to fuse first.
  // TODO(b/390559452): Improve the logic to select the best consumer candidate
  // for multi-output fusion.
  const std::string kHloText = R"(
HloModule t

consumer_computation {
  parameter_0 = f32[1024,512] parameter(0)
  ROOT log = f32[1024,512] negate(parameter_0)
}

ENTRY main {
  param_0 = f32[1024,512] parameter(0)
  log = f32[1024,512] log(param_0)
  fusion = f32[1024,512] fusion(log), kind=kCustom, calls=consumer_computation, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","128"]}],"num_warps":"4"}}}
  exponential = f32[1024,512] exponential(fusion)
  sqrt = f32[1024,512] sqrt(fusion)
  ROOT tuple = (f32[1024,512],f32[1024,512],f32[1024,512]) tuple(exponential, sqrt, log)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
  EXPECT_TRUE(priority_fusion_.Run(module.get()).value());
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction *fusion1, *fusion2;
  EXPECT_THAT(root,
              GmockMatch(m::Tuple(m::Fusion(&fusion1, m::Log()),
                                  m::Fusion(&fusion2, m::Log()), m::Log())));
  EXPECT_NE(fusion1, fusion2);
  EXPECT_TRUE(IsGenericTritonFusion(*fusion1));
  EXPECT_TRUE(IsGenericTritonFusion(*fusion2));
}

TEST_F(PriorityFusionTest,
       ProducerWithOnlyBitcastUsersHasNoMultiOutputFusionCandidates) {
  // `negate` can only be fused into bitcasts, so there are no candidates for
  // Triton multi-output fusion either.
  constexpr absl::string_view kHloText = R"(
HloModule t

ENTRY main {
  p0 = f32[16,32] parameter(0)
  negate = f32[16,32] negate(p0)
  ROOT bitcast = f32[512] bitcast(negate)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
  ASSERT_OK_AND_ASSIGN(bool changed, priority_fusion_.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(PriorityFusionTest, TritonProducerNotSupported_DoNotFuse) {
  const std::string kHloText = R"(
HloModule t

producer_computation {
  parameter_0 = c64[] parameter(0)
  broadcast = c64[125,127] broadcast(parameter_0), dimensions={}
  ROOT real = f32[125,127] real(broadcast)
}

triton_computation {
  parameter_0 = f32[125,127] parameter(0)
  parameter_1 = f32[125,127] parameter(1)
  ROOT add = f32[125,127] add(parameter_0, parameter_1)
}

ENTRY main {
  param_0 = c64[] parameter(0)
  param_1 = f32[125,127] parameter(1)
  producer_fusion = f32[125,127] fusion(param_0), kind=kLoop, calls=producer_computation
  ROOT triton_fusion = f32[125,127] fusion(producer_fusion, param_1), kind=kCustom, calls=triton_computation, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","127"]}],"num_warps":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  // Triton does not support c64, so producer_fusion and triton_fusion and will
  // not be fused.
  EXPECT_FALSE(priority_fusion_.Run(module.get()).value());
}

TEST_F(PriorityFusionTest, TritonConsumerNotSupported_DoNotFuse) {
  const std::string kHloText = R"(
HloModule t

triton_computation {
  parameter_0 = f32[] parameter(0)
  ROOT boardcast = f32[125,127] broadcast(parameter_0), dimensions={}
}

consumer_computation {
  parameter_0 = c64[] parameter(0)
  parameter_1 = f32[125,127] parameter(1)
  broadcast = c64[125,127] broadcast(parameter_0), dimensions={}
  real = f32[125,127] real(broadcast)
  ROOT add = f32[125,127] add(real, parameter_1)
}

ENTRY main {
  param_0 = f32[] parameter(1)
  param_1 = c64[] parameter(0)
  triton_fusion = f32[125,127] fusion(param_0), kind=kCustom, calls=triton_computation, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","127"]}],"num_warps":"1"}}}
  ROOT consumer_fusion = f32[125,127] fusion(param_1, triton_fusion), kind=kLoop, calls=consumer_computation
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  // Triton does not support c64, so triton_fusion and consumer_fusion will not
  // be fused.
  EXPECT_FALSE(priority_fusion_.Run(module.get()).value());
}

TEST_F(PriorityFusionTest, DoNotFuseInsideReducer) {
  auto module = *ParseAndReturnVerifiedModule(R"(
    %reducer {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      add = f32[] add(p0, p1)
      ROOT max = f32[] maximum(add, p0)
    }

    %fused_reduce {
      p0 = f32[256] parameter(0)
      p1 = f32[] parameter(1)
      ROOT reduce = f32[] reduce(p0, p1), dimensions={0}, to_apply=%reducer
    }

    ENTRY fusion {
      p0 = f32[256] parameter(0)
      p1 = f32[] parameter(1)
      ROOT %reduce = f32[] fusion(p0, p1), kind=kInput, calls=fused_reduce
    }
  )");
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(PriorityFusionTest, SkipsTilingsWithInfiniteRuntime) {
  // This test verifies the fix in TryFindBestTilingForFusionAsync that skips
  // tilings with infinite runtime estimates.
  //
  // The fix: After estimating runtime for each tiling candidate, check if
  // exec_time == absl::InfiniteDuration() and skip those tilings.
  //
  // Background: DoesComputationFitInRegisters() returns false when tiles are
  // too large to fit in registers (tile_size > 0.4 * registers_per_block).
  // When this happens, EstimateRunTimeForTiledHloComputation() returns
  // EstimateRunTimeData::Infinite() with exec_time = absl::InfiniteDuration().
  //
  // Without the fix: If all tilings have infinite runtime, the first one
  // would be selected as "best" by default, leading to certain register
  // spilling and poor performance.
  //
  // With the fix: Infinite-runtime tilings are skipped during evaluation,
  // allowing:
  // 1. Selection of tilings that actually fit in registers, OR
  // 2. Return FusionDecision::Forbid("No valid tilings found") if all fail
  //
  // Test structure: LayerNorm-like computation with reductions that can
  // trigger problematic tile sizes on certain input shapes.
  const std::string kHloText = R"(
HloModule m
%region_2.260.clone.19 (Arg_0.55: f32[], Arg_1.55: f32[]) -> f32[] {
  %Arg_0.55 = f32[] parameter(0)
  %Arg_1.55 = f32[] parameter(1)
  ROOT %add.492.0 = f32[] add(%Arg_0.55, %Arg_1.55)
}

%region_2.260.clone.8 (Arg_0.44: f32[], Arg_1.44: f32[]) -> f32[] {
  %Arg_0.44 = f32[] parameter(0)
  %Arg_1.44 = f32[] parameter(1)
  ROOT %add.481.0 = f32[] add(%Arg_0.44, %Arg_1.44)
}

%region_2.260.clone.7 (Arg_0.43: f32[], Arg_1.43: f32[]) -> f32[] {
  %Arg_0.43 = f32[] parameter(0)
  %Arg_1.43 = f32[] parameter(1)
  ROOT %add.480.0 = f32[] add(%Arg_0.43, %Arg_1.43)
}

%producer_computation (param_0: bf16[16384,4096]) -> bf16[16384,4096] {
  %param_0 = bf16[16384,4096]{1,0} parameter(0)
  %constant_0 = bf16[] constant(1e-03)
  %broadcast_0 = bf16[16384,4096]{1,0} broadcast(%constant_0), dimensions={}
  ROOT %add_0 = bf16[16384,4096]{1,0} add(%param_0, %broadcast_0)
}

%fused_computation.337 (param_0.1730: bf16[1,16384,4096], param_1.1795: bf16[16384,4096]) -> f32[128,4096] {
  %param_0.1730 = bf16[1,16384,4096]{2,1,0} parameter(0)
  %convert.113.32 = f32[1,16384,4096]{2,1,0} convert(%param_0.1730)
  %bitcast.1893 = f32[16384,4096]{1,0} bitcast(%convert.113.32)
  %constant_2184 = f32[] constant(0)
  %reduce.310 = f32[16384]{0} reduce(%bitcast.1893, %constant_2184), dimensions={1}, to_apply=%region_2.260.clone.7
  %bitcast.1892 = f32[1,16384]{1,0} bitcast(%reduce.310)
  %constant_2183 = f32[] constant(0.000244140625)
  %broadcast.1035 = f32[1,16384]{1,0} broadcast(%constant_2183), dimensions={}
  %multiply.520 = f32[1,16384]{1,0} multiply(%bitcast.1892, %broadcast.1035)
  %bitcast.1891 = f32[16384]{0} bitcast(%multiply.520)
  %broadcast.1034 = f32[1,16384,4096]{2,1,0} broadcast(%bitcast.1891), dimensions={1}
  %subtract.183 = f32[1,16384,4096]{2,1,0} subtract(%convert.113.32, %broadcast.1034)
  %multiply.261.15 = f32[1,16384,4096]{2,1,0} multiply(%subtract.183, %subtract.183)
  %bitcast.1136.15 = f32[16384,4096]{1,0} bitcast(%multiply.261.15)
  %reduce.127.15 = f32[16384]{0} reduce(%bitcast.1136.15, %constant_2184), dimensions={1}, to_apply=%region_2.260.clone.8
  %bitcast.1137.13 = f32[1,16384]{1,0} bitcast(%reduce.127.15)
  %multiply.262.13 = f32[1,16384]{1,0} multiply(%bitcast.1137.13, %broadcast.1035)
  %constant_1233_1 = f32[] constant(1e-05)
  %broadcast.449.11 = f32[1,16384]{1,0} broadcast(%constant_1233_1), dimensions={}
  %add.350.11 = f32[1,16384]{1,0} add(%multiply.262.13, %broadcast.449.11)
  %bitcast.213.16 = f32[1,16384,1]{2,1,0} bitcast(%add.350.11)
  %rsqrt.14.5 = f32[1,16384,1]{2,1,0} rsqrt(%bitcast.213.16)
  %bitcast.215.7 = f32[16384]{0} bitcast(%rsqrt.14.5)
  %broadcast.472.7 = f32[1,16384,4096]{2,1,0} broadcast(%bitcast.215.7), dimensions={1}
  %param_1.1795 = bf16[16384,4096]{1,0} parameter(1)
  %bitcast.211.19 = bf16[1,16384,4096]{2,1,0} bitcast(%param_1.1795)
  %convert.201.19 = f32[1,16384,4096]{2,1,0} convert(%bitcast.211.19)
  %multiply.267.5 = f32[1,16384,4096]{2,1,0} multiply(%subtract.183, %convert.201.19)
  %multiply.282.3 = f32[1,16384,4096]{2,1,0} multiply(%broadcast.472.7, %multiply.267.5)
  %bitcast.1210.1 = f32[128,128,4096]{2,1,0} bitcast(%multiply.282.3)
  ROOT %reduce.180.1 = f32[128,4096]{1,0} reduce(%bitcast.1210.1, %constant_2184), dimensions={1}, to_apply=%region_2.260.clone.19
}
ENTRY main {
  p0 = bf16[1,16384,4096] parameter(0)
  p1 = bf16[16384,4096] parameter(1)
  producer_fusion = bf16[16384,4096]{1,0} fusion(p1), kind=kLoop, calls=%producer_computation

  ROOT fusion = f32[128,4096] fusion(p0, producer_fusion), kind=kCustom,
    calls=%fused_computation.337, backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1","1"]}],
        "num_warps":"8",
        "num_ctas":"1",
        "num_stages":"1"}}}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_enable_triton_gemm(false);

  module->mutable_config().mutable_debug_options().set_xla_gpu_autotune_level(
      0);

  // VLOG(2) << module->ToString() << std::endl;

  // Run priority fusion - it should not fuse producer into
  // %fused_computation.337.
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

class HerolessPriorityFusionTest : public PriorityFusionTest {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = PriorityFusionTest::GetDebugOptionsForTest();
    debug_options
        .set_xla_gpu_experimental_enable_triton_heroless_priority_fusion(true);
    debug_options.set_xla_gpu_experimental_enable_reduction_dimension_tiling(
        true);
    return debug_options;
  }
};

TEST_F(HerolessPriorityFusionTest, SequentialTileSizesMatchFusedReductions) {
  // Guards the order of `sequential_tile_sizes` when reductions are fused one
  // after the other: the size of `strided`, which is tiled, must not end up on
  // `row`, which is not (its 48 elements are padded to 64).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
ENTRY main {
  p0 = f32[126,65536] parameter(0)
  p1 = f32[65536,48] parameter(1)
  c0 = f32[] constant(0)
  strided = f32[65536] reduce(p0, c0), dimensions={0}, to_apply=add
  row = f32[65536] reduce(p1, c0), dimensions={1}, to_apply=add
  ROOT sum = f32[65536] add(row, strided)
})"));
  ASSERT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig config,
                       module->entry_computation()
                           ->root_instruction()
                           ->backend_config<GpuBackendConfig>());
  EXPECT_THAT(config.fusion_backend_config()
                  .block_level_fusion_config()
                  .sequential_tile_sizes(),
              ElementsAre(4, 64));
}

TEST_F(HerolessPriorityFusionTest, TwoElementwiseOpsAreFusedWithTriton) {
  auto module = *ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY main {
  p0 = f32[2048] parameter(0)
  p1 = f32[2048] parameter(1)
  add = f32[2048] add(p0, p1)
  ROOT mul = f32[2048] multiply(add, p0)
})");
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion(m::Parameter(), m::Parameter())));
  EXPECT_TRUE(IsGenericTritonFusion(*root));
}

TEST_F(HerolessPriorityFusionTest, ProducerIsFusedIntoVariadicReduce) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

argmax {
  acc_v = f32[] parameter(0)
  acc_i = s32[] parameter(1)
  v = f32[] parameter(2)
  i = s32[] parameter(3)
  ge = pred[] compare(acc_v, v), direction=GE
  best_v = f32[] select(ge, acc_v, v)
  best_i = s32[] select(ge, acc_i, i)
  ROOT result = (f32[], s32[]) tuple(best_v, best_i)
}

ENTRY main {
  p0 = f32[1024,128] parameter(0)
  exp = f32[1024,128] exponential(p0)
  idx = s32[1024,128] iota(), iota_dimension=1
  lowest = f32[] constant(-inf)
  zero = s32[] constant(0)
  ROOT reduce = (f32[1024], s32[1024]) reduce(exp, idx, lowest, zero), dimensions={1}, to_apply=argmax
})"));
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOk());

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion(m::Parameter())));
  EXPECT_TRUE(IsGenericTritonFusion(*root));
}

TEST_F(HerolessPriorityFusionTest, DoNotFuseIntoRoot) {
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    ENTRY %main (p.0: s32[2], p.1: s32[]) -> s32[2] {
      %p.0 = s32[2]{0} parameter(0)
      %p.1 = s32[] parameter(1)
      ROOT %broadcast = s32[2]{0} broadcast(s32[] %p.1), dimensions={}, sharding={replicated}
      %add = s32[2]{0} add(s32[2]{0} %p.0, s32[2]{0} %broadcast)
      %tuple.1 = (s32[2]{0}, s32[2]{0}) tuple(s32[2]{0} %add, s32[2]{0} %broadcast)
      %token.0 = token[] after-all()
      %outfeed.6 = token[] outfeed((s32[2]{0}, s32[2]{0}) %tuple.1, token[] %token.0), outfeed_shape=(s32[2]{0}, s32[2]{0}), sharding={maximal device=0}
    })");

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(HerolessPriorityFusionTest, LimitNumberOfParameters) {
  std::string module_text =
      "HloModule m\n\nENTRY main {\nadd0 = f32[] parameter(0)\n";
  for (int64_t i = 1; i <= MaxOperandsAndOutputsPerFusion(); ++i) {
    module_text += absl::StrFormat("p%d = f32[] parameter(%d)\n", i, i);
    module_text +=
        absl::StrFormat("add%d = f32[] add(add%d, p%d)\n", i, i - 1, i);
  }
  module_text += '}';
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(module_text));
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  // Assert that there is not just a single fusion with all parameters as
  // operands.
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_LE(root->operand_count(), MaxOperandsAndOutputsPerFusion());
}

TEST_F(HerolessPriorityFusionTest, MultipleMultiOutputFusionCandidates) {
  GTEST_SKIP() << "Multi-output fusions are not supported with tile-based "
                  "block-level emitter";
  auto module = *ParseAndReturnVerifiedModule(R"(
    HloModule test_module

    ENTRY main {
      p0 = f32[] parameter(0)
      negate = f32[] negate(p0)
      log = f32[] log(negate)
      p1 = f32[] parameter(1)
      exp = f32[] exponential(p1)
      add = f32[] add(exp, log)
      ROOT res = (f32[], f32[], f32[]) tuple(add, negate, exp)
    })");

  tsl::thread::ThreadPool pool(tsl::Env::Default(), "priority-fusion-test", 8);
  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion_with_thread_pool{
      /*thread_pool=*/&pool, device_info_, &alias_info_, options,
      &symbolic_expr_context_pool_};
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
  EXPECT_THAT(priority_fusion_with_thread_pool.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  HloInstruction* root = module->entry_computation()->root_instruction();
  HloInstruction* fusion;
  EXPECT_THAT(root, GmockMatch(m::Tuple(m::GetTupleElement(m::Fusion(&fusion)),
                                        m::GetTupleElement(m::Fusion()),
                                        m::GetTupleElement(m::Fusion()))));
  EXPECT_THAT(fusion, GmockMatch(m::Fusion(m::Parameter(), m::Parameter())));
  EXPECT_TRUE(IsGenericTritonFusion(*fusion));
}

TEST_F(PriorityFusionTest, FusesQwixQuantization) {
  absl::string_view kHlo = R"(
HloModule hlo_qwix_quantize_bf16_s8_2x256x512_tile128

region_0.1 {
  reduce_max.3 = bf16[] parameter(0)
  reduce_max.4 = bf16[] parameter(1)
  ROOT reduce_max.5 = bf16[] maximum(reduce_max.3, reduce_max.4)
}

ENTRY main.4 {
  val.1 = bf16[2,256,512]{2,1,0} parameter(0)
  reshape.5 = bf16[2,256,4,128]{3,2,1,0} reshape(val.1)
  reshape.4 = bf16[2,256,4,128]{3,2,1,0} reshape(val.1)
  abs.1 = bf16[2,256,4,128]{3,2,1,0} abs(reshape.4)
  constant_neg_inf = bf16[] constant(-inf)
  reduce_max.7 = bf16[2,256,4]{2,1,0} reduce(abs.1, constant_neg_inf), dimensions={3}, to_apply=region_0.1
  constant_qmax = bf16[] constant(127.5)
  div_qmax = bf16[2,256,4]{2,1,0} broadcast(constant_qmax), dimensions={}
  scale_raw = bf16[2,256,4]{2,1,0} divide(reduce_max.7, div_qmax)
  constant_zero = bf16[] constant(0)
  broadcast_zero = bf16[2,256,4]{2,1,0} broadcast(constant_zero), dimensions={}
  is_zero = pred[2,256,4]{2,1,0} compare(scale_raw, broadcast_zero), direction=EQ
  constant_one = bf16[] constant(1)
  broadcast_one = bf16[2,256,4]{2,1,0} broadcast(constant_one), dimensions={}
  scale = bf16[2,256,4]{2,1,0} select(is_zero, broadcast_one, scale_raw)
  reshape.6 = bf16[2,256,4,1]{3,2,1,0} reshape(scale)
  div.8 = bf16[2,256,4,1]{3,2,1,0} broadcast(reshape.6), dimensions={0,1,2,3}
  div.9 = bf16[2,256,4]{2,1,0} reshape(div.8)
  div.10 = bf16[2,256,4,128]{3,2,1,0} broadcast(div.9), dimensions={0,1,2}
  div.11 = bf16[2,256,4,128]{3,2,1,0} divide(reshape.5, div.10)
  reshape.7 = bf16[2,256,512]{2,1,0} reshape(div.11)
  jit_round = bf16[2,256,512]{2,1,0} round-nearest-even(reshape.7)
  convert_element_type = s8[2,256,512]{2,1,0} convert(jit_round)
  ROOT tuple.1 = (s8[2,256,512]{2,1,0}, bf16[2,256,4]{2,1,0}) tuple(convert_element_type, scale)
}
  )";

  // We expect 2 fusions (one for quantization, one for reduction + scale).
  // TODO: b/482345867 - The goal is to eventually reduce this to 1.
  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, device_info_, &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  HloModuleConfig config;
  config.set_debug_options(GetDebugOptionsForTest());
  config.mutable_debug_options()
      .set_xla_gpu_experimental_enable_triton_heroless_priority_fusion(true);

  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion), R"(
CHECK: ENTRY
CHECK: %[[VAL:.*]] = bf16[2,256,512]{2,1,0} parameter(0)
CHECK: %[[SCALE_FUSION:.*]] = bf16[2,256,4]{2,1,0} fusion(%[[VAL]]), kind=kCustom
CHECK: %[[QUANT_FUSION:.*]] = s8[2,256,512]{2,1,0} fusion(%[[VAL]], %[[SCALE_FUSION]]), kind=kCustom
CHECK: ROOT %{{.*}} = (s8[2,256,512]{2,1,0}, bf16[2,256,4]{2,1,0}) tuple(%[[QUANT_FUSION]], %[[SCALE_FUSION]])
      )",
                            /*after_pass_checks=*/nullptr, &config);
}

// Verifies that device memory bandwidth drives PriorityFusion's reduce-into-
// consumers decision (the ROCm gfx950 case behind rocm_memory_bandwidth.cc).
// A reduce feeds two elementwise consumers. Duplicating the reduce into a
// consumer re-reads the large input from HBM, so whether it pays off depends on
// bandwidth:
//   - low (legacy formula) bandwidth  -> re-read too costly, reduce stays a
//     standalone fusion, consumers unfused -> 1 fusion.
//   - high (corrected) bandwidth      -> re-read cheap, reduce duplicated into
//     both consumers -> 2 fusions.
// Counted right after PriorityFusion; for the full-compiler behavior (a later
// pass merges the two back into one) see memory_bandwidth_fusion.hlo.
class PriorityFusionRocmMemoryBandwidthTest
    : public HloHardwareIndependentTestBase {
 public:
  int RunAndCountFusions(absl::string_view hlo, int64_t memory_bandwidth) {
    se::DeviceDescription device_info = TestGpuDeviceInfo::AMDMI350DeviceInfo();
    device_info.set_memory_bandwidth(memory_bandwidth);

    GpuHloCostAnalysis::Options options;
    options.count_multiple_input_accesses = true;
    SymbolicExprContextPool symbolic_expr_context_pool =
        CreateSymbolicExprContextPool();
    PriorityFusion priority_fusion(/*thread_pool=*/nullptr, device_info,
                                   &alias_info_, options,
                                   &symbolic_expr_context_pool);

    auto module = ParseAndReturnVerifiedModule(hlo).value();
    EXPECT_THAT(priority_fusion.Run(module.get()),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(module->RemoveUnusedComputations(), absl_testing::IsOk());

    int fusion_count = 0;
    for (auto computation : module->computations()) {
      if (computation->FusionInstruction() != nullptr) {
        ++fusion_count;
      }
    }
    return fusion_count;
  }

  AliasInfo alias_info_;
};

TEST_F(PriorityFusionRocmMemoryBandwidthTest, MemoryBandwidthTipsReduceFusion) {
  absl::string_view kHlo = R"(
    HloModule rf_8_256_1152

    add {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT r = f32[] add(a, b)
    }

    ENTRY main {
      p = f32[8,256,1152]{2,1,0} parameter(0)
      w1 = f32[256,1152]{1,0} parameter(1)
      w2 = f32[256,1152]{1,0} parameter(2)
      z = f32[] constant(0)
      red = f32[256,1152]{1,0} reduce(p, z), dimensions={0}, to_apply=add
      c1 = f32[256,1152]{1,0} add(red, w1)
      c2 = f32[256,1152]{1,0} subtract(red, w2)
      ROOT out = (f32[256,1152]{1,0}, f32[256,1152]{1,0}) tuple(c1, c2)
    })";

  // gfx950 legacy formula bandwidth: 2 * (8192/8) * 1.9e9 = 3.8912 TB/s.
  constexpr int64_t kFormulaBandwidth = 3'891'200'000'000;
  // gfx950 corrected per-gfx bandwidth (rocm_memory_bandwidth.cc).
  constexpr int64_t kFixedBandwidth = 7'782'000'000'000;

  // The bandwidth value changes the PriorityFusion decision for this HLO.
  EXPECT_EQ(RunAndCountFusions(kHlo, kFormulaBandwidth), 1);
  EXPECT_EQ(RunAndCountFusions(kHlo, kFixedBandwidth), 2);
}

TEST_F(HerolessPriorityFusionTest, FuseScanEpilogue) {
  constexpr absl::string_view kHlo = R"(
HloModule module

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  add = f32[] add(p0, p1)
  ROOT t = (f32[], f32[]) tuple(add, add)
}

fused_computation {
  p0 = f32[100] parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[100], f32[]) scan(p0, p1), to_apply=add, dimensions={0}, num_carries=1
  ROOT get-tuple-element = f32[100] get-tuple-element(scan), index=0
}

ENTRY entry {
  p0 = f32[100] parameter(0)
  p1 = f32[] parameter(1)
  scan_fusion = f32[100] fusion(p0, p1), kind=kCustom, calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":
      {"output_tiles":[{"sizes":[]}],"num_warps":"1"}}}
  c = f32[] constant(1.0)
  bcast = f32[100] broadcast(c), dimensions={}
  ROOT add = f32[100] add(scan_fusion, bcast)
}
  )";

  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, device_info_, &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion), R"(
CHECK: %fused_computation{{.*}} (
CHECK: scan(
CHECK: ROOT %[[ADD:.*]] = f32[100]{0} add(
CHECK: ENTRY
CHECK: ROOT %fusion = f32[100]{0} fusion(%{{.*}}, %{{.*}}), kind=kCustom, calls=%fused_computation
      )");
}

TEST_F(PriorityFusionTest, DoesNotRevisitCostAnalysisForUnmodifiedOperands) {
  // Construct an HLO graph where `unfused_producer` is a kInput reduction
  // fusion with a distinct internal broadcast shape `f32[17,33]`. It feeds a
  // chain of downstream consumers (`consumer_red` -> `add1` -> `mul1` -> `add2`
  // -> `exp1`) that get fused together over multiple PriorityFusion steps.
  // Because both `unfused_producer` and the consumer chain contain reductions,
  // `unfused_producer` cannot fuse into the consumer fusion and remains an
  // unmodified operand across every consumer fusion step.
  constexpr absl::string_view kHlo = R"(
    HloModule test_module

    add_scalar {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT sum = f32[] add(a, b)
    }

    producer_R {
      p = f32[17] parameter(0)
      bcast = f32[17,33] broadcast(p), dimensions={0}
      z = f32[] constant(0)
      ROOT red = f32[17] reduce(bcast, z), dimensions={1}, to_apply=add_scalar
    }

    ENTRY main {
      p0 = f32[17] parameter(0)
      p1 = f32[17,32] parameter(1)
      p2 = f32[17] parameter(2)
      z = f32[] constant(0)
      unfused_producer = f32[17] fusion(p0), kind=kInput, calls=producer_R
      consumer_red = f32[17] reduce(p1, z), dimensions={1}, to_apply=add_scalar
      add1 = f32[17] add(consumer_red, unfused_producer)
      mul1 = f32[17] multiply(add1, p2)
      add2 = f32[17] add(mul1, unfused_producer)
      ROOT exp1 = f32[17] exponential(add2)
    })";

  // Count how many times `GpuHloCostAnalysis` queries the byte size of the
  // internal shape `f32[17,33]` inside `producer_R`. This shape only exists
  // inside `unfused_producer`'s fused computation, so any call to
  // `cost_analysis_->RevisitInstruction(unfused_producer)` re-traverses
  // `producer_R` and increments `internal_shape_size_calls`.
  int internal_shape_size_calls = 0;
  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  options.shape_size = [&](const Shape& shape) {
    if (shape.IsArray() && shape.dimensions().size() == 2 &&
        shape.dimensions(0) == 17 && shape.dimensions(1) == 33) {
      ++internal_shape_size_calls;
    }
    return ShapeUtil::ByteSizeOf(shape, /*pointer_size=*/8);
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  // Measure how many times a single initial GpuHloCostAnalysis pass queries the
  // internal shape `f32[17,33]` of `unfused_producer`.
  GpuHloCostAnalysis baseline_analysis(options, device_info_);
  ASSERT_THAT(module->entry_computation()->Accept(&baseline_analysis),
              absl_testing::IsOk());
  const int initial_calls = internal_shape_size_calls;
  ASSERT_GT(initial_calls, 0);

  internal_shape_size_calls = 0;
  PriorityFusion priority_fusion(/*thread_pool=*/nullptr, device_info_,
                                 &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  EXPECT_THAT(priority_fusion.Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  // `unfused_producer` is an operand of the consumer fusion that gets updated
  // across multiple fusion steps (`consumer_red`, `add1`, `mul1`, `add2`,
  // `exp1`), so its priority is recomputed at each step
  // (`to_update_priority_`). However, `unfused_producer` itself is never
  // modified (`updated_fusions_`), so its HLO cost analysis should only be
  // visited once during initial queue creation and never revisited during
  // `UpdatePriorities()`.
  EXPECT_EQ(internal_shape_size_calls, initial_calls);
}

constexpr absl::string_view kSoftmaxProducerIntoScanFusionHlo = R"(
HloModule module

max_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT max = f32[] maximum(p0, p1)
}

add_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

scan_computation {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  add = f32[8]{0} add(p0, p1)
  ROOT tuple = (f32[8]{0}, f32[8]{0}) tuple(add, add)
}

scan_fusion {
  p0 = f32[8,$0]{1,0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  scan = (f32[8,$0]{1,0}, f32[8]{0}) scan(p0, p1), to_apply=scan_computation, dimensions={1}, num_carries=1, is_associative=true
  ROOT gte = f32[8,$0]{1,0} get-tuple-element(scan), index=0
}

ENTRY entry {
  logits = f32[8,$0]{1,0} parameter(0)
  c_neg_inf = f32[] constant(-inf)
  reduce_max = f32[8]{0} reduce(logits, c_neg_inf), dimensions={1}, to_apply=max_computation
  bcast_max = f32[8,$0]{1,0} broadcast(reduce_max), dimensions={0}
  sub = f32[8,$0]{1,0} subtract(logits, bcast_max)
  exp = f32[8,$0]{1,0} exponential(sub)
  c_zero = f32[] constant(0)
  reduce_sum = f32[8]{0} reduce(exp, c_zero), dimensions={1}, to_apply=add_computation
  bcast_sum = f32[8,$0]{1,0} broadcast(reduce_sum), dimensions={0}
  probs = f32[8,$0]{1,0} divide(exp, bcast_sum)

  init = f32[8]{0} parameter(1)
  ROOT scan_fusion = f32[8,$0]{1,0} fusion(probs, init), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":
      {"output_tiles":[{"sizes":["1"]}],"num_warps":"1"}}}
}
)";

TEST_F(HerolessPriorityFusionTest, FuseSoftmaxProducerIntoScanFusionDim128) {
  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, device_info_, &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(
      absl::Substitute(kSoftmaxProducerIntoScanFusionHlo, 128),
      std::move(priority_fusion), R"(
CHECK: %scan_fusion (
CHECK: reduce(
CHECK: scan(
CHECK: ENTRY
CHECK: ROOT %scan_fusion = f32[8,{{.*}}]{1,0} fusion(
      )");
}

TEST_F(HerolessPriorityFusionTest,
       DoNotFuseSoftmaxProducerIntoScanFusionDim4096) {
  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, device_info_, &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(
      absl::Substitute(kSoftmaxProducerIntoScanFusionHlo, 4096),
      std::move(priority_fusion), R"(
CHECK: %scan_fusion (
CHECK-NOT: reduce(
CHECK: scan(
CHECK: ENTRY
CHECK: ROOT %scan_fusion = f32[8,{{.*}}]{1,0} fusion(
      )");
}

TEST_F(HerolessPriorityFusionTest, FuseInitCarryAndIotaLoopIntoScanFusion) {
  constexpr absl::string_view kHlo = R"(
HloModule module

add_computation {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  add = f32[8]{0} add(p0, p1)
  ROOT tuple = (f32[8]{0}, f32[8]{0}) tuple(add, add)
}

scan_fusion {
  p0 = f32[8,128]{1,0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  scan = (f32[8,128]{1,0}, f32[8]{0}) scan(p0, p1), to_apply=add_computation, dimensions={1}, num_carries=1, is_associative=true
  ROOT gte = f32[8,128]{1,0} get-tuple-element(scan), index=0
}

ENTRY entry {
  data = f32[8,128]{1,0} parameter(0)
  c_zero = f32[] constant(0)
  init_bcast = f32[8]{0} broadcast(c_zero), dimensions={}
  scan = f32[8,128]{1,0} fusion(data, init_bcast), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":
      {"output_tiles":[{"sizes":["1"]}],"num_warps":"1"}}}
  iota = s32[8,128]{1,0} iota(), iota_dimension=1
  c_zero_s32 = s32[] constant(0)
  bcast_zero = s32[8,128]{1,0} broadcast(c_zero_s32), dimensions={}
  mask = pred[8,128]{1,0} compare(iota, bcast_zero), direction=EQ
  c_one = f32[] constant(1)
  bcast_one = f32[8,128]{1,0} broadcast(c_one), dimensions={}
  ROOT select = f32[8,128]{1,0} select(mask, scan, bcast_one)
}
  )";

  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, device_info_, &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion), R"(
CHECK: %fused_computation (
CHECK: iota()
CHECK: broadcast(
CHECK: scan(
CHECK: ROOT %select
CHECK: ENTRY
CHECK: ROOT %fusion = f32[8,128]{1,0} fusion(%data), kind=kCustom, calls=%fused_computation
      )");
}

TEST_F(HerolessPriorityFusionTest,
       FuseScalarBroadcastProducerIntoScanFusionDim32768) {
  constexpr absl::string_view kHlo = R"(
HloModule module

add_computation {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  add = f32[8]{0} add(p0, p1)
  ROOT tuple = (f32[8]{0}, f32[8]{0}) tuple(add, add)
}

scan_fusion {
  p0 = f32[8,32768]{1,0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  scan = (f32[8,32768]{1,0}, f32[8]{0}) scan(p0, p1), to_apply=add_computation, dimensions={1}, num_carries=1, is_associative=true
  ROOT gte = f32[8,32768]{1,0} get-tuple-element(scan), index=0
}

ENTRY entry {
  scalar = f32[] parameter(0)
  bcast = f32[8,32768]{1,0} broadcast(scalar), dimensions={}
  init = f32[8]{0} parameter(1)
  ROOT scan_fusion = f32[8,32768]{1,0} fusion(bcast, init), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":
      {"output_tiles":[{"sizes":["1"]}],"num_warps":"1"}}}
}
  )";

  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, device_info_, &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion), R"(
CHECK: %scan_fusion (
CHECK: broadcast(
CHECK: scan(
CHECK: ENTRY
CHECK: ROOT %scan_fusion = f32[8,32768]{1,0} fusion(
      )");
}

TEST_F(HerolessPriorityFusionTest,
       FuseEpilogueIotaAndBroadcastIntoScanFusionDim32768) {
  constexpr absl::string_view kHlo = R"(
HloModule module

add_computation {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  add = f32[8]{0} add(p0, p1)
  ROOT tuple = (f32[8]{0}, f32[8]{0}) tuple(add, add)
}

scan_fusion {
  p0 = f32[8,32768]{1,0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  scan = (f32[8,32768]{1,0}, f32[8]{0}) scan(p0, p1), to_apply=add_computation, dimensions={1}, num_carries=1, is_associative=true
  ROOT gte = f32[8,32768]{1,0} get-tuple-element(scan), index=0
}

ENTRY entry {
  data = f32[8,32768]{1,0} parameter(0)
  c_zero = f32[] constant(0)
  init_bcast = f32[8]{0} broadcast(c_zero), dimensions={}
  scan = f32[8,32768]{1,0} fusion(data, init_bcast), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":
      {"output_tiles":[{"sizes":["1"]}],"num_warps":"1"}}}
  iota = s32[8,32768]{1,0} iota(), iota_dimension=1
  c_zero_s32 = s32[] constant(0)
  bcast_zero = s32[8,32768]{1,0} broadcast(c_zero_s32), dimensions={}
  mask = pred[8,32768]{1,0} compare(iota, bcast_zero), direction=EQ
  c_one = f32[] constant(1)
  bcast_one = f32[8,32768]{1,0} broadcast(c_one), dimensions={}
  ROOT select = f32[8,32768]{1,0} select(mask, scan, bcast_one)
}
  )";

  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, device_info_, &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion), R"(
CHECK: %fused_computation (
CHECK: iota()
CHECK: broadcast(
CHECK: scan(
CHECK: ROOT %select
CHECK: ENTRY
CHECK: ROOT %fusion = f32[8,32768]{1,0} fusion(%data), kind=kCustom, calls=%fused_computation
      )");
}

TEST_F(HerolessPriorityFusionTest,
       DoNotFuseNonCheapProducerIntoScanFusionDim32768) {
  constexpr absl::string_view kHlo = R"(
HloModule module

add_computation {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  add = f32[8]{0} add(p0, p1)
  ROOT tuple = (f32[8]{0}, f32[8]{0}) tuple(add, add)
}

scan_fusion {
  p0 = f32[8,32768]{1,0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  scan = (f32[8,32768]{1,0}, f32[8]{0}) scan(p0, p1), to_apply=add_computation, dimensions={1}, num_carries=1, is_associative=true
  ROOT gte = f32[8,32768]{1,0} get-tuple-element(scan), index=0
}

ENTRY entry {
  data = f32[8,32768]{1,0} parameter(0)
  neg = f32[8,32768]{1,0} negate(data)
  init = f32[8]{0} parameter(1)
  ROOT scan_fusion = f32[8,32768]{1,0} fusion(neg, init), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":
      {"output_tiles":[{"sizes":["1"]}],"num_warps":"1"}}}
}
  )";

  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, device_info_, &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(priority_fusion.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(HerolessPriorityFusionTest,
       FuseScalarBroadcastFromReduceAndGteIntoScanFusionDim32768) {
  constexpr absl::string_view kHlo = R"(
HloModule module

scalar_add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

add_computation {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  add = f32[8]{0} add(p0, p1)
  ROOT tuple = (f32[8]{0}, f32[8]{0}) tuple(add, add)
}

scan_fusion {
  p0 = f32[8,32768]{1,0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  scan = (f32[8,32768]{1,0}, f32[8]{0}) scan(p0, p1), to_apply=add_computation, dimensions={1}, num_carries=1, is_associative=true
  ROOT gte = f32[8,32768]{1,0} get-tuple-element(scan), index=0
}

ENTRY entry {
  tuple_param = (f32[], f32[256]{0}) parameter(0)
  scalar_gte = f32[] get-tuple-element(tuple_param), index=0
  vec = f32[256]{0} get-tuple-element(tuple_param), index=1
  c_zero = f32[] constant(0)
  scalar_reduce = f32[] reduce(vec, c_zero), dimensions={0}, to_apply=scalar_add
  bcast_gte = f32[8,32768]{1,0} broadcast(scalar_gte), dimensions={}
  bcast_reduce = f32[8,32768]{1,0} broadcast(scalar_reduce), dimensions={}
  sum = f32[8,32768]{1,0} add(bcast_gte, bcast_reduce)
  init = f32[8]{0} parameter(1)
  ROOT scan_fusion = f32[8,32768]{1,0} fusion(sum, init), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":
      {"output_tiles":[{"sizes":["1"]}],"num_warps":"1"}}}
}
  )";

  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, device_info_, &alias_info_, options,
                                 &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(kHlo, std::move(priority_fusion), R"(
CHECK: %scan_fusion (
CHECK: broadcast(
CHECK: broadcast(
CHECK: scan(
CHECK: ENTRY
CHECK: %[[REDUCE_FUSION:.*]] = f32[] fusion(%vec), kind=kInput
CHECK: %[[GTE:.*]] = f32[] get-tuple-element(%tuple_param), index=0
CHECK: ROOT %scan_fusion = f32[8,32768]{1,0} fusion(%init, %[[REDUCE_FUSION]], %[[GTE]])
      )");
}

TEST_F(PriorityFusionTest, DoesNotFuseUnalignedConcatenateIntoTriton) {
  const std::string kHloText = R"(
HloModule test_module

triton_computation {
  p0 = f32[16,64]{1,0} parameter(0)
  ROOT negate = f32[16,64]{1,0} negate(p0)
}

ENTRY main {
  p0 = f32[16,32]{1,0} parameter(0)
  p1 = f32[16,32]{1,0} parameter(1)
  concat = f32[16,64]{1,0} concatenate(p0, p1), dimensions={1}
  ROOT triton_fusion = f32[16,64]{1,0} fusion(concat), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","64"]}],"num_warps":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  // The unaligned concatenate should NOT be fused into the generic Triton
  // fusion.
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(PriorityFusionTest, FusesPadIntoTriton) {
  const std::string kHloText = R"(
HloModule test_module

triton_computation {
  p0 = f32[16,64]{1,0} parameter(0)
  ROOT negate = f32[16,64]{1,0} negate(p0)
}

ENTRY main {
  p0 = f32[16,48]{1,0} parameter(0)
  c0 = f32[] constant(0)
  pad = f32[16,64]{1,0} pad(p0, c0), padding=0_0x0_16
  ROOT triton_fusion = f32[16,64]{1,0} fusion(pad), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","64"]}],"num_warps":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion(m::Parameter())));
  EXPECT_TRUE(IsGenericTritonFusion(*root));
}

TEST_F(PriorityFusionTest,
       DoesNotFuseSmallSoftmaxIntoLargeBroadcastingSlicedLoopConsumer) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

max_bf16 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT out = bf16[] maximum(lhs, rhs)
}

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT out = f32[] add(lhs, rhs)
}

ENTRY main {
  alpha = bf16[4,10240]{1,0} parameter(0)
  streams = f32[2,64,4,10240]{3,2,1,0} parameter(1)

  neg_inf = bf16[] constant(-inf)
  max_val = bf16[10240]{0} reduce(alpha, neg_inf), dimensions={0}, to_apply=max_bf16
  bcast_max = bf16[4,10240]{1,0} broadcast(max_val), dimensions={1}
  shifted = bf16[4,10240]{1,0} subtract(alpha, bcast_max)
  exp_shifted = bf16[4,10240]{1,0} exponential(shifted)
  exp_f32 = f32[4,10240]{1,0} convert(exp_shifted)
  zero = f32[] constant(0)
  sum_exp = f32[10240]{0} reduce(exp_f32, zero), dimensions={0}, to_apply=add_f32
  sum_bf16 = bf16[10240]{0} convert(sum_exp)
  log_sum = bf16[10240]{0} log(sum_bf16)
  bcast_log = bf16[4,10240]{1,0} broadcast(log_sum), dimensions={1}
  log_probs = bf16[4,10240]{1,0} subtract(shifted, bcast_log)
  probs_bf16 = bf16[4,10240]{1,0} exponential(log_probs)

  probs_f32 = f32[4,10240]{1,0} convert(probs_bf16)
  bcast_probs = f32[2,64,4,10240]{3,2,1,0} broadcast(probs_f32), dimensions={2,3}
  weighted = f32[2,64,4,10240]{3,2,1,0} multiply(bcast_probs, streams)
  slice0 = f32[2,64,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:64], [0:1], [0:10240]}
  slice1 = f32[2,64,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:64], [1:2], [0:10240]}
  add01 = f32[2,64,1,10240]{3,2,1,0} add(slice0, slice1)
  slice2 = f32[2,64,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:64], [2:3], [0:10240]}
  add012 = f32[2,64,1,10240]{3,2,1,0} add(add01, slice2)
  slice3 = f32[2,64,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:64], [3:4], [0:10240]}
  ROOT out = f32[2,64,1,10240]{3,2,1,0} add(add012, slice3)
})hlo";

  se::DeviceDescription b200_device_info =
      TestGpuDeviceInfo::B200SXMDeviceInfo();
  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, b200_device_info, &alias_info_,
                                 options, &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[ALPHA:.*]] = bf16[4,10240]{1,0} parameter(0)
CHECK-DAG: %[[STREAMS:.*]] = f32[2,64,4,10240]{3,2,1,0} parameter(1)
CHECK: %[[SOFTMAX:.*]] = {{bf16|f32}}[4,10240]{1,0} fusion(%[[ALPHA]]), kind=kLoop
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[2,64,1,10240]{3,2,1,0} fusion(%[[STREAMS]], %[[SOFTMAX]]), kind=kLoop
  )");
}

TEST_F(PriorityFusionTest,
       FusesSmallSoftmaxIntoSmallBatchSlicedLoopConsumerOnB200) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

max_bf16 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT out = bf16[] maximum(lhs, rhs)
}

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT out = f32[] add(lhs, rhs)
}

ENTRY main {
  alpha = bf16[4,10240]{1,0} parameter(0)
  streams = f32[2,8,4,10240]{3,2,1,0} parameter(1)

  neg_inf = bf16[] constant(-inf)
  max_val = bf16[10240]{0} reduce(alpha, neg_inf), dimensions={0}, to_apply=max_bf16
  bcast_max = bf16[4,10240]{1,0} broadcast(max_val), dimensions={1}
  shifted = bf16[4,10240]{1,0} subtract(alpha, bcast_max)
  exp_shifted = bf16[4,10240]{1,0} exponential(shifted)
  exp_f32 = f32[4,10240]{1,0} convert(exp_shifted)
  zero = f32[] constant(0)
  sum_exp = f32[10240]{0} reduce(exp_f32, zero), dimensions={0}, to_apply=add_f32
  sum_bf16 = bf16[10240]{0} convert(sum_exp)
  log_sum = bf16[10240]{0} log(sum_bf16)
  bcast_log = bf16[4,10240]{1,0} broadcast(log_sum), dimensions={1}
  log_probs = bf16[4,10240]{1,0} subtract(shifted, bcast_log)
  probs_bf16 = bf16[4,10240]{1,0} exponential(log_probs)

  probs_f32 = f32[4,10240]{1,0} convert(probs_bf16)
  bcast_probs = f32[2,8,4,10240]{3,2,1,0} broadcast(probs_f32), dimensions={2,3}
  weighted = f32[2,8,4,10240]{3,2,1,0} multiply(bcast_probs, streams)
  slice0 = f32[2,8,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:8], [0:1], [0:10240]}
  slice1 = f32[2,8,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:8], [1:2], [0:10240]}
  add01 = f32[2,8,1,10240]{3,2,1,0} add(slice0, slice1)
  slice2 = f32[2,8,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:8], [2:3], [0:10240]}
  add012 = f32[2,8,1,10240]{3,2,1,0} add(add01, slice2)
  slice3 = f32[2,8,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:8], [3:4], [0:10240]}
  ROOT out = f32[2,8,1,10240]{3,2,1,0} add(add012, slice3)
})hlo";

  se::DeviceDescription b200_device_info =
      TestGpuDeviceInfo::B200SXMDeviceInfo();
  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, b200_device_info, &alias_info_,
                                 options, &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[ALPHA:.*]] = bf16[4,10240]{1,0} parameter(0)
CHECK-DAG: %[[STREAMS:.*]] = f32[2,8,4,10240]{3,2,1,0} parameter(1)
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[2,8,1,10240]{3,2,1,0} fusion(%[[STREAMS]], %[[ALPHA]]), kind=kLoop
  )");
}

TEST_F(PriorityFusionTest,
       DoesNotFuseSmallReductionAcrossLargeOrthogonalBroadcastInLoopFusion) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT out = f32[] add(lhs, rhs)
}

ENTRY main {
  x = f32[4,10240]{1,0} parameter(0)
  y = f32[2,16,4,10240]{3,2,1,0} parameter(1)
  zero = f32[] constant(0)
  sum = f32[10240]{0} reduce(x, zero), dimensions={0}, to_apply=add_f32
  bcast_sum = f32[4,10240]{1,0} broadcast(sum), dimensions={1}
  norm = f32[4,10240]{1,0} divide(x, bcast_sum)
  bcast_norm = f32[2,16,4,10240]{3,2,1,0} broadcast(norm), dimensions={2,3}
  ROOT out = f32[2,16,4,10240]{3,2,1,0} multiply(bcast_norm, y)
})hlo";

  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion_), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[X:.*]] = f32[4,10240]{1,0} parameter(0)
CHECK-DAG: %[[Y:.*]] = f32[2,16,4,10240]{3,2,1,0} parameter(1)
CHECK: %[[NORM:.*]] = f32[4,10240]{1,0} fusion(%[[X]]), kind=kLoop
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[2,16,4,10240]{3,2,1,0} fusion(%[[Y]], %[[NORM]]), kind=kLoop
  )");
}

TEST_F(PriorityFusionTest,
       FusesSmallReductionAcrossSmallBatchOrthogonalBroadcastInLoopFusion) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT out = f32[] add(lhs, rhs)
}

ENTRY main {
  x = f32[4,10240]{1,0} parameter(0)
  y = f32[2,4,4,10240]{3,2,1,0} parameter(1)
  zero = f32[] constant(0)
  sum = f32[10240]{0} reduce(x, zero), dimensions={0}, to_apply=add_f32
  bcast_sum = f32[4,10240]{1,0} broadcast(sum), dimensions={1}
  norm = f32[4,10240]{1,0} divide(x, bcast_sum)
  bcast_norm = f32[2,4,4,10240]{3,2,1,0} broadcast(norm), dimensions={2,3}
  ROOT out = f32[2,4,4,10240]{3,2,1,0} multiply(bcast_norm, y)
})hlo";

  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion_), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[X:.*]] = f32[4,10240]{1,0} parameter(0)
CHECK-DAG: %[[Y:.*]] = f32[2,4,4,10240]{3,2,1,0} parameter(1)
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[2,4,4,10240]{3,2,1,0} fusion(%[[Y]], %[[X]]), kind=kLoop
  )");
}

TEST_F(PriorityFusionTest,
       DoesNotFuseTinyScalarReductionIntoLargeLoopConsumer) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

or_pred {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT out = pred[] or(lhs, rhs)
}

ENTRY main {
  flags = pred[3]{0} parameter(0)
  logits = f32[8,65536]{1,0} parameter(1)
  fallback = f32[8,65536]{1,0} parameter(2)
  false_cst = pred[] constant(false)
  any_flag = pred[] reduce(flags, false_cst), dimensions={0}, to_apply=or_pred
  mask = pred[8,65536]{1,0} broadcast(any_flag), dimensions={}
  ROOT out = f32[8,65536]{1,0} select(mask, logits, fallback)
})hlo";

  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion_), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[FLAGS:.*]] = pred[3]{0} parameter(0)
CHECK-DAG: %[[LOGITS:.*]] = f32[8,65536]{1,0} parameter(1)
CHECK-DAG: %[[FALLBACK:.*]] = f32[8,65536]{1,0} parameter(2)
CHECK: %[[ANY:.*]] = pred[] fusion(%[[FLAGS]]), kind=kLoop
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[8,65536]{1,0} fusion(%[[LOGITS]], %[[FALLBACK]], %[[ANY]]), kind=kLoop
  )");
}

TEST_F(PriorityFusionTest,
       DoesNotFuseSmallSoftmaxIntoMediumBatchBroadcastingSlicedLoopConsumer) {
  // At `bs=16`, `out` has `2 * 16 * 1 * 10240 = 327,680` elements, and each
  // output thread evaluates the `4` sliced branches (`producer_replication =
  // 4`, `1,310,720` total evaluations = `32x` `alpha`'s `40,960` elements),
  // matching the unsliced `bs=16` over-broadcast threshold.
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

max_bf16 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT out = bf16[] maximum(lhs, rhs)
}

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT out = f32[] add(lhs, rhs)
}

ENTRY main {
  alpha = bf16[4,10240]{1,0} parameter(0)
  streams = f32[2,16,4,10240]{3,2,1,0} parameter(1)

  neg_inf = bf16[] constant(-inf)
  max_val = bf16[10240]{0} reduce(alpha, neg_inf), dimensions={0}, to_apply=max_bf16
  bcast_max = bf16[4,10240]{1,0} broadcast(max_val), dimensions={1}
  shifted = bf16[4,10240]{1,0} subtract(alpha, bcast_max)
  exp_shifted = bf16[4,10240]{1,0} exponential(shifted)
  exp_f32 = f32[4,10240]{1,0} convert(exp_shifted)
  zero = f32[] constant(0)
  sum_exp = f32[10240]{0} reduce(exp_f32, zero), dimensions={0}, to_apply=add_f32
  sum_bf16 = bf16[10240]{0} convert(sum_exp)
  log_sum = bf16[10240]{0} log(sum_bf16)
  bcast_log = bf16[4,10240]{1,0} broadcast(log_sum), dimensions={1}
  log_probs = bf16[4,10240]{1,0} subtract(shifted, bcast_log)
  probs_bf16 = bf16[4,10240]{1,0} exponential(log_probs)

  probs_f32 = f32[4,10240]{1,0} convert(probs_bf16)
  bcast_probs = f32[2,16,4,10240]{3,2,1,0} broadcast(probs_f32), dimensions={2,3}
  weighted = f32[2,16,4,10240]{3,2,1,0} multiply(bcast_probs, streams)
  slice0 = f32[2,16,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:16], [0:1], [0:10240]}
  slice1 = f32[2,16,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:16], [1:2], [0:10240]}
  add01 = f32[2,16,1,10240]{3,2,1,0} add(slice0, slice1)
  slice2 = f32[2,16,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:16], [2:3], [0:10240]}
  add012 = f32[2,16,1,10240]{3,2,1,0} add(add01, slice2)
  slice3 = f32[2,16,1,10240]{3,2,1,0} slice(weighted), slice={[0:2], [0:16], [3:4], [0:10240]}
  ROOT out = f32[2,16,1,10240]{3,2,1,0} add(add012, slice3)
})hlo";

  se::DeviceDescription b200_device_info =
      TestGpuDeviceInfo::B200SXMDeviceInfo();
  GpuHloCostAnalysis::Options options;
  options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(nullptr, b200_device_info, &alias_info_,
                                 options, &symbolic_expr_context_pool_);
  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[ALPHA:.*]] = bf16[4,10240]{1,0} parameter(0)
CHECK-DAG: %[[STREAMS:.*]] = f32[2,16,4,10240]{3,2,1,0} parameter(1)
CHECK: %[[SOFTMAX:.*]] = {{bf16|f32}}[4,10240]{1,0} fusion(%[[ALPHA]]), kind=kLoop
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[2,16,1,10240]{3,2,1,0} fusion(%[[STREAMS]], %[[SOFTMAX]]), kind=kLoop
  )");
}

TEST_F(PriorityFusionTest,
       FusesSmallReductionIntoSmallInPlaceDynamicUpdateSliceOfLargeBuffer) {
  // `InPlaceDynamicUpdateSliceFusion` launches threads over `update`'s shape
  // (`f32[16,1024]` = `16,384` elements), not `dest`'s shape (`f32[512,1024]` =
  // `524,288` elements), so fusing `sum` should not be forbidden.
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT out = f32[] add(lhs, rhs)
}

ENTRY main {
  dest = f32[512,1024]{1,0} parameter(0)
  x = f32[4,1024]{1,0} parameter(1)
  y = f32[16,1024]{1,0} parameter(2)
  row_idx = s32[] parameter(3)
  zero = f32[] constant(0)
  zero_idx = s32[] constant(0)
  sum = f32[1024]{0} reduce(x, zero), dimensions={0}, to_apply=add_f32
  bcast_sum = f32[16,1024]{1,0} broadcast(sum), dimensions={1}
  update = f32[16,1024]{1,0} multiply(bcast_sum, y)
  ROOT out = f32[512,1024]{1,0} dynamic-update-slice(dest, update, row_idx, zero_idx)
})hlo";

  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion_), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[DEST:.*]] = f32[512,1024]{1,0} parameter(0)
CHECK-DAG: %[[X:.*]] = f32[4,1024]{1,0} parameter(1)
CHECK-DAG: %[[Y:.*]] = f32[16,1024]{1,0} parameter(2)
CHECK-DAG: %[[ROW:.*]] = s32[] parameter(3)
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[512,1024]{1,0} fusion(%[[DEST]], %[[ROW]], %[[Y]], %[[X]]), kind=kLoop
  )");
}

TEST_F(PriorityFusionTest,
       FusesDynamicSliceIntoInPlaceDynamicUpdateSliceThroughSharedBitcast) {
  // `bc` is cloned into both of its consumers, so the `dynamic-slice` and the
  // `dynamic-update-slice` read `x` through distinct fused bitcasts. They must
  // still fuse, and the result must update `x` in place without a copy.
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module, input_output_alias={{}: (0, {}, may-alias)}

ENTRY main {
  x = f32[128,128]{1,0} parameter(0)
  i = s32[] parameter(1)
  y = f32[4,8,128]{2,1,0} parameter(2)
  zero = s32[] constant(0)
  bc = f32[4,32,128]{2,1,0} bitcast(x)
  ds = f32[4,8,128]{2,1,0} dynamic-slice(bc, zero, i, zero), dynamic_slice_sizes={4,8,128}
  add = f32[4,8,128]{2,1,0} add(ds, y)
  dus = f32[4,32,128]{2,1,0} dynamic-update-slice(bc, add, zero, i, zero)
  ROOT out = f32[128,128]{1,0} bitcast(dus)
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Fusion(&fusion))))
      << module->ToString();
  EXPECT_EQ(fusion->fused_expression_root()->opcode(),
            HloOpcode::kDynamicUpdateSlice);
  EXPECT_TRUE(absl::c_any_of(fusion->fused_instructions(),
                             HloPredicateIsOp<HloOpcode::kDynamicSlice>))
      << module->ToString();
  // As in the fusion pipeline, hoist the fused bitcasts so the fusion operand
  // and output shapes match and the buffer can be updated in place.
  ASSERT_THAT(HloDCE().Run(module.get()), absl_testing::IsOk());
  ASSERT_THAT(HoistFusionBoundaryBitcasts(device_info_,
                                          HloCostAnalysis::DefaultShapeSize,
                                          &symbolic_expr_context_pool_)
                  .Run(module.get()),
              absl_testing::IsOk());
  ASSERT_THAT(CopyInsertion(&alias_info_).Run(module.get()),
              absl_testing::IsOk());
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    EXPECT_NE(instr->opcode(), HloOpcode::kCopy) << module->ToString();
  }
}

TEST_F(PriorityFusionTest,
       DoesNotFuseTinyScalarReductionIntoLargeDynamicSliceStartIndex) {
  // Non-power-of-two size `3` uses `EmitterFusionKind::kLoop` rather than
  // `kReduction`, exercising the fused-consumer scalar `dynamic-slice`
  // start-index check in `WouldOverBroadcastReductionInLoopFusion`.
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT out = s32[] add(lhs, rhs)
}

ENTRY main {
  offsets = s32[3]{0} parameter(0)
  table = f32[16,65536]{1,0} parameter(1)
  scale = f32[8,65536]{1,0} parameter(2)
  zero = s32[] constant(0)
  start_row = s32[] reduce(offsets, zero), dimensions={0}, to_apply=add_s32
  sliced = f32[8,65536]{1,0} dynamic-slice(table, start_row, zero), dynamic_slice_sizes={8,65536}
  ROOT out = f32[8,65536]{1,0} multiply(sliced, scale)
})hlo";

  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion_), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[OFFSETS:.*]] = s32[3]{0} parameter(0)
CHECK-DAG: %[[TABLE:.*]] = f32[16,65536]{1,0} parameter(1)
CHECK-DAG: %[[SCALE:.*]] = f32[8,65536]{1,0} parameter(2)
CHECK: %[[START:.*]] = s32[] fusion(%[[OFFSETS]]), kind=kLoop
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[8,65536]{1,0} fusion(%[[SCALE]], %[[TABLE]], %[[START]]), kind=kLoop
  )");
}

TEST_F(PriorityFusionTest,
       DoesNotFuseTinyScalarReductionIntoLargePadPaddingValue) {
  // Non-power-of-two size `3` uses `EmitterFusionKind::kLoop`, and `pad` as
  // `ROOT` exercises the unfused-consumer scalar `pad` padding-value check.
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT out = f32[] add(lhs, rhs)
}

ENTRY main {
  vals = f32[3]{0} parameter(0)
  input = f32[4,65536]{1,0} parameter(1)
  zero = f32[] constant(0)
  pad_val = f32[] reduce(vals, zero), dimensions={0}, to_apply=add_f32
  ROOT out = f32[8,65536]{1,0} pad(input, pad_val), padding=0_4x0_0
})hlo";

  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion_), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[VALS:.*]] = f32[3]{0} parameter(0)
CHECK-DAG: %[[INPUT:.*]] = f32[4,65536]{1,0} parameter(1)
CHECK: %[[PAD_VAL:.*]] = f32[] fusion(%[[VALS]]), kind=kLoop
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[8,65536]{1,0} pad(%[[INPUT]], %[[PAD_VAL]]), padding=0_4x0_0
  )");
}

TEST_F(PriorityFusionTest,
       DoesNotFuseTinyScalarReductionIntoLargeDynamicUpdateSliceStartIndex) {
  // Non-power-of-two size `3` uses `EmitterFusionKind::kLoop`, and `update` has
  // `8 * 65536 = 524,288` elements, exercising the `dynamic-update-slice`
  // scalar start-index check in `WouldOverBroadcastReductionInLoopFusion`.
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT out = s32[] add(lhs, rhs)
}

ENTRY main {
  dest = f32[16,65536]{1,0} parameter(0)
  update = f32[8,65536]{1,0} parameter(1)
  offsets = s32[3]{0} parameter(2)
  zero = s32[] constant(0)
  start_row = s32[] reduce(offsets, zero), dimensions={0}, to_apply=add_s32
  ROOT out = f32[16,65536]{1,0} dynamic-update-slice(dest, update, start_row, zero)
})hlo";

  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion_), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[DEST:.*]] = f32[16,65536]{1,0} parameter(0)
CHECK-DAG: %[[UPDATE:.*]] = f32[8,65536]{1,0} parameter(1)
CHECK-DAG: %[[OFFSETS:.*]] = s32[3]{0} parameter(2)
CHECK: %[[START:.*]] = s32[] fusion(%[[OFFSETS]]), kind=kLoop
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f32[16,65536]{1,0} fusion(%[[DEST]], %[[UPDATE]], %[[START]]), kind=kLoop
  )");
}

TEST_F(PriorityFusionTest,
       DoesNotFuseTinyScalarReductionThroughScalarForwardingInFusedConsumer) {
  // Exercises `ParameterFeedsPerThreadScalarOperand` when the fused effective
  // scalar parameter (`s32[1]`) flows through intermediate scalar operations
  // (`reshape` -> `add`) before feeding a `dynamic-slice` start index.
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT out = s32[] add(lhs, rhs)
}

producer_computation {
  p0 = s32[3]{0} parameter(0)
  zero = s32[] constant(0)
  sum = s32[] reduce(p0, zero), dimensions={0}, to_apply=add_s32
  ROOT vec = s32[1]{0} reshape(sum)
}

consumer_computation {
  table = f32[16,65536]{1,0} parameter(0)
  scale = f32[8,65536]{1,0} parameter(1)
  idx_vec = s32[1]{0} parameter(2)
  base_row = s32[] parameter(3)
  idx_scalar = s32[] reshape(idx_vec)
  start_row = s32[] add(idx_scalar, base_row)
  zero = s32[] constant(0)
  sliced = f32[8,65536]{1,0} dynamic-slice(table, start_row, zero), dynamic_slice_sizes={8,65536}
  ROOT out = f32[8,65536]{1,0} multiply(sliced, scale)
}

ENTRY main {
  offsets = s32[3]{0} parameter(0)
  table = f32[16,65536]{1,0} parameter(1)
  scale = f32[8,65536]{1,0} parameter(2)
  base_row = s32[] parameter(3)
  idx_vec = s32[1]{0} fusion(offsets), kind=kLoop, calls=producer_computation
  ROOT out = f32[8,65536]{1,0} fusion(table, scale, idx_vec, base_row), kind=kLoop, calls=consumer_computation
})hlo";

  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion_),
                            /*expected=*/std::nullopt);
}

// TODO(b/593322743): Remove this test once PriorityFusion can fuse shift ops
// into Triton fusions without severely regressing compile time (verify
// b/592705587).
TEST_F(PriorityFusionTest, DoesNotFuseShiftOpsIntoTritonFusion) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

triton_computation {
  p0 = u32[128,128]{1,0} parameter(0)
  ROOT out = u32[128,128]{1,0} add(p0, p0)
}

ENTRY main {
  p0 = u32[128,128]{1,0} parameter(0)
  p1 = u32[128,128]{1,0} parameter(1)
  shifted = u32[128,128]{1,0} shift-right-logical(p0, p1)
  ROOT triton_fusion = u32[128,128]{1,0} fusion(shifted), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["1","128"]}],
      "num_warps":"1"}}}
})hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_TRUE(IsGenericTritonFusion(*root));
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kShiftRightLogical);
}

TEST_F(PriorityFusionTest, DoNotFuseReductionIntoConcatenate) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_f64 {
  lhs = f64[] parameter(0)
  rhs = f64[] parameter(1)
  ROOT out = f64[] add(lhs, rhs)
}

ENTRY main {
  p0 = f64[10000]{0} parameter(0)
  zero = f64[] constant(0)
  sum = f64[] reduce(p0, zero), dimensions={0}, to_apply=add_f64
  sum_1d = f64[1]{0} bitcast(sum)
  ROOT out = f64[10001]{0} concatenate(p0, sum_1d), dimensions={0}
})hlo";

  using Kind = HloFusionAnalysis::EmitterFusionKind;
  EXPECT_THAT(RunAndGetFusionKinds(kHloText),
              UnorderedElementsAre(Kind::kReduction, Kind::kConcatenate));
}

TEST_F(PriorityFusionTest, DoNotFuseReductionWithEpilogueIntoConcatenate) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_f64 {
  lhs = f64[] parameter(0)
  rhs = f64[] parameter(1)
  ROOT out = f64[] add(lhs, rhs)
}

ENTRY main {
  p0 = f64[10000]{0} parameter(0)
  zero = f64[] constant(0)
  sum = f64[] reduce(p0, zero), dimensions={0}, to_apply=add_f64
  neg_sum = f64[] negate(sum)
  sum_1d = f64[1]{0} reshape(neg_sum)
  ROOT out = f64[10001]{0} concatenate(p0, sum_1d), dimensions={0}
})hlo";

  RunAndFilecheckHloRewrite(kHloText, std::move(priority_fusion_), R"(
CHECK: ENTRY %main
CHECK-DAG: %[[P0:.*]] = f64[10000]{0} parameter(0)
CHECK: %[[RED:.*]] = f64[1]{0} fusion(%[[P0]]), kind=kInput
CHECK-NOT: fusion(
CHECK: ROOT %{{.*}} = f64[10001]{0} concatenate(%[[P0]], %[[RED]]), dimensions={0}
  )");
}

TEST_F(PriorityFusionTest, FusesTinyElementalReductionIntoConcatenate) {
  // Non-power-of-two size `3` uses `EmitterFusionKind::kLoop` rather than
  // `kReduction`, so fusing it into `concatenate` does not drop the parallel
  // reduction emitter.
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_f64 {
  lhs = f64[] parameter(0)
  rhs = f64[] parameter(1)
  ROOT out = f64[] add(lhs, rhs)
}

ENTRY main {
  p0 = f64[10000]{0} parameter(0)
  vals = f64[3]{0} parameter(1)
  zero = f64[] constant(0)
  sum = f64[] reduce(vals, zero), dimensions={0}, to_apply=add_f64
  sum_1d = f64[1]{0} bitcast(sum)
  ROOT out = f64[10001]{0} concatenate(p0, sum_1d), dimensions={0}
})hlo";

  using Kind = HloFusionAnalysis::EmitterFusionKind;
  EXPECT_THAT(RunAndGetFusionKinds(kHloText),
              UnorderedElementsAre(Kind::kConcatenate));
}

TEST_F(PriorityFusionTest, FusesTritonProducerIntoLoopMultiOutputFusion) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

producer_computation {
  p0 = f32[128,128]{1,0} parameter(0)
  ROOT abs = f32[128,128]{1,0} abs(p0)
}

consumer_computation {
  p0 = f32[128,128]{1,0} parameter(0)
  log = f32[128,128]{1,0} log(p0)
  neg = f32[128,128]{1,0} negate(p0)
  ROOT out = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(log, neg)
}

ENTRY main {
  p0 = f32[128,128]{1,0} parameter(0)
  producer_fusion = f32[128,128]{1,0} fusion(p0), kind=kCustom,
    calls=producer_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["1","128"]}],
      "num_warps":"1","num_ctas":"1","num_stages":"1"}}}
  ROOT consumer_fusion = (f32[128,128]{1,0}, f32[128,128]{1,0})
    fusion(producer_fusion), kind=kLoop, calls=consumer_computation
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOk());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root, GmockMatch(m::Fusion(m::Parameter())));
  EXPECT_TRUE(IsGenericTritonFusion(*root));
  EXPECT_THAT(root->fused_expression_root(),
              GmockMatch(m::Tuple(m::Log(m::Abs(m::Parameter())),
                                  m::Negate(m::Abs(m::Parameter())))));
}

TEST_F(PriorityFusionTest, DoesNotFuseIntoLoopFusionWithInteriorTuple) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

producer_computation {
  p0 = f32[128,128]{1,0} parameter(0)
  ROOT abs = f32[128,128]{1,0} abs(p0)
}

consumer_computation {
  p0 = f32[128,128]{1,0} parameter(0)
  a = f32[128,128]{1,0} log(p0)
  b = f32[128,128]{1,0} negate(p0)
  inner = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(a, b)
  ROOT outer = ((f32[128,128]{1,0}, f32[128,128]{1,0}), f32[128,128]{1,0})
    tuple(inner, a)
}

ENTRY main {
  p0 = f32[128,128]{1,0} parameter(0)
  producer_fusion = f32[128,128]{1,0} fusion(p0), kind=kCustom,
    calls=producer_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["1","128"]}],
      "num_warps":"1","num_ctas":"1","num_stages":"1"}}}
  ROOT consumer_fusion =
    ((f32[128,128]{1,0}, f32[128,128]{1,0}), f32[128,128]{1,0})
    fusion(producer_fusion), kind=kLoop, calls=consumer_computation
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root, GmockMatch(m::Fusion(m::Fusion(m::Parameter()))));
  EXPECT_EQ(root->fusion_kind(), HloInstruction::FusionKind::kLoop);
}

TEST_F(PriorityFusionTest,
       FusesLoopFusionWithVariadicReduceGetTupleElementIntoTriton) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

argmax {
  acc_v = f32[] parameter(0)
  acc_i = s32[] parameter(1)
  v = f32[] parameter(2)
  i = s32[] parameter(3)
  ge = pred[] compare(acc_v, v), direction=GE
  best_v = f32[] select(ge, acc_v, v)
  best_i = s32[] select(ge, acc_i, i)
  ROOT res = (f32[], s32[]) tuple(best_v, best_i)
}

producer_computation {
  p0 = f32[64,128]{1,0} parameter(0)
  idx = s32[64,128]{1,0} iota(), iota_dimension=1
  lowest = f32[] constant(-inf)
  zero = s32[] constant(0)
  reduce = (f32[64]{0}, s32[64]{0}) reduce(p0, idx, lowest, zero),
    dimensions={1}, to_apply=argmax
  ROOT index = s32[64]{0} get-tuple-element(reduce), index=1
}

triton_computation {
  p0 = s32[64]{0} parameter(0)
  one = s32[] constant(1)
  bcast = s32[64]{0} broadcast(one), dimensions={}
  ROOT add = s32[64]{0} add(p0, bcast)
}

ENTRY main {
  p0 = f32[64,128]{1,0} parameter(0)
  producer_fusion = s32[64]{0} fusion(p0), kind=kLoop,
    calls=producer_computation
  ROOT triton_fusion = s32[64]{0} fusion(producer_fusion), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["64"]}],
      "num_warps":"1","num_ctas":"1","num_stages":"1"}}}
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOk());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root, GmockMatch(m::Fusion(m::Parameter())));
  EXPECT_TRUE(IsGenericTritonFusion(*root));
  EXPECT_THAT(root->fused_expression_root(),
              GmockMatch(m::Add(m::GetTupleElement(m::Reduce(), 1),
                                m::Broadcast(m::Constant()))));
}

TEST_F(PriorityFusionTest,
       DoesNotFuseLoopFusionWithUnalignedConcatenateIntoTriton) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

producer_computation {
  p0 = f32[16,32]{1,0} parameter(0)
  p1 = f32[16,32]{1,0} parameter(1)
  concat = f32[16,64]{1,0} concatenate(p0, p1), dimensions={1}
  ROOT abs = f32[16,64]{1,0} abs(concat)
}

triton_computation {
  p0 = f32[16,64]{1,0} parameter(0)
  ROOT negate = f32[16,64]{1,0} negate(p0)
}

ENTRY main {
  p0 = f32[16,32]{1,0} parameter(0)
  p1 = f32[16,32]{1,0} parameter(1)
  producer_fusion = f32[16,64]{1,0} fusion(p0, p1), kind=kLoop,
    calls=producer_computation
  ROOT triton_fusion = f32[16,64]{1,0} fusion(producer_fusion), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["1","64"]}],
      "num_warps":"1","num_ctas":"1","num_stages":"1"}}}
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root,
              GmockMatch(m::Fusion(m::Fusion(m::Parameter(), m::Parameter()))));
  EXPECT_TRUE(IsGenericTritonFusion(*root));
}

// TODO(b/593322743): Remove this test once PriorityFusion can fuse shift ops
// into Triton fusions without severely regressing compile time (verify
// b/592705587).
TEST_F(PriorityFusionTest, DoesNotFuseLoopFusionWithShiftOpIntoTriton) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

producer_computation {
  p0 = u32[128,128]{1,0} parameter(0)
  p1 = u32[128,128]{1,0} parameter(1)
  shifted = u32[128,128]{1,0} shift-right-logical(p0, p1)
  ROOT out = u32[128,128]{1,0} add(shifted, shifted)
}

triton_computation {
  p0 = u32[128,128]{1,0} parameter(0)
  ROOT out = u32[128,128]{1,0} add(p0, p0)
}

ENTRY main {
  p0 = u32[128,128]{1,0} parameter(0)
  p1 = u32[128,128]{1,0} parameter(1)
  producer_fusion = u32[128,128]{1,0} fusion(p0, p1), kind=kLoop,
    calls=producer_computation
  ROOT triton_fusion = u32[128,128]{1,0} fusion(producer_fusion), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["1","128"]}],
      "num_warps":"1","num_ctas":"1","num_stages":"1"}}}
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(false));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root,
              GmockMatch(m::Fusion(m::Fusion(m::Parameter(), m::Parameter()))));
  EXPECT_TRUE(IsGenericTritonFusion(*root));
}

TEST_F(PriorityFusionTest,
       MultiOutputTritonFusionPricesProducerSideOutputWrite) {
  constexpr absl::string_view kHloTemplate = R"hlo(
HloModule test_module

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT out = f32[] add(lhs, rhs)
}

producer_computation {
  p0 = f32[2048,2048,4]{2,1,0} parameter(0)
  zero = f32[] constant(0)
  ROOT reduce = f32[2048,2048]{1,0} reduce(p0, zero), dimensions={2}, to_apply=add_f32
}

consumer_computation {
  p0 = f32[2048,2048]{1,0} parameter(0)
  ROOT transpose = f32[2048,2048]{1,0} transpose(p0), dimensions={1,0}
}

ENTRY main {
  p0 = f32[2048,2048,4]{2,1,0} parameter(0)
  producer_fusion = f32[2048,2048]{1,0} fusion(p0), kind=kCustom, calls=producer_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","128"]}],"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  $0consumer_fusion = f32[2048,2048]{1,0} fusion(producer_fusion), kind=kCustom, calls=consumer_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["32","32"]}],"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  $1
})hlo";
  auto enable_mof = [](HloModule* module) {
    DebugOptions& opts = module->mutable_config().mutable_debug_options();
    opts.set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
    opts.set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
  };

  // With an outside tuple user, multi-output fusion recomputes the reduction
  // twice and writes a side output, making it slower than staying unfused.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> multi_output_module,
      ParseAndReturnVerifiedModule(absl::Substitute(
          kHloTemplate, "",
          "ROOT out = (f32[2048,2048]{1,0}, f32[2048,2048]{1,0}) "
          "tuple(consumer_fusion, producer_fusion)")));
  enable_mof(multi_output_module.get());
  EXPECT_THAT(priority_fusion_.Run(multi_output_module.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(multi_output_module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Fusion(m::Fusion(m::Parameter())),
                                  m::Fusion(m::Parameter()))));

  // Without an outside user, single-output fusion eliminates intermediate
  // traffic and fuses the pair.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> single_output_module,
                       ParseAndReturnVerifiedModule(
                           absl::Substitute(kHloTemplate, "ROOT ", "")));
  enable_mof(single_output_module.get());
  EXPECT_THAT(priority_fusion_.Run(single_output_module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(single_output_module.get()), absl_testing::IsOk());
  const HloInstruction* single_root =
      single_output_module->entry_computation()->root_instruction();
  ASSERT_THAT(single_root, GmockMatch(m::Fusion(m::Parameter())));
  EXPECT_TRUE(IsGenericTritonFusion(*single_root));
}

TEST_F(PriorityFusionTest,
       MultiOutputProbeDoesNotOverwriteSingleOutputCacheEntry) {
  // With heroless Triton disabled, `producer_reduce` caches a single-output
  // estimate for `c1`, fails on native `c2`, and probes multi-output on `c1`.
  // Once `trigger_triton` fuses into `c2` and promotes it to Triton,
  // `producer_reduce` reuses `can_fuse_cache_` for `c1` and reads the intact
  // single-output `(producer_reduce, c1)` entry when fusing into `{c1, c2}`.
  constexpr absl::string_view kHloText = R"hlo(
HloModule test_module

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT out = f32[] add(lhs, rhs)
}

producer_reduce_computation {
  p0 = f32[2048,2048,2]{2,1,0} parameter(0)
  zero = f32[] constant(0)
  ROOT reduce = f32[2048,2048]{1,0} reduce(p0, zero), dimensions={2}, to_apply=add_f32
}

trigger_triton_computation {
  p0 = f32[2048]{0} parameter(0)
  ROOT bcast = f32[2048,2048]{1,0} broadcast(p0), dimensions={0}
}

triton_transpose_computation {
  p0 = f32[2048,2048]{1,0} parameter(0)
  ROOT transpose = f32[2048,2048]{1,0} transpose(p0), dimensions={1,0}
}

native_transpose_computation {
  p0 = f32[2048,2048]{1,0} parameter(0)
  p1 = f32[2048,2048]{1,0} parameter(1)
  sum = f32[2048,2048]{1,0} add(p0, p1)
  ROOT transpose = f32[2048,2048]{1,0} transpose(sum), dimensions={1,0}
}

ENTRY main {
  p0 = f32[2048,2048,2]{2,1,0} parameter(0)
  p1 = f32[2048]{0} parameter(1)
  producer_reduce = f32[2048,2048]{1,0} fusion(p0), kind=kInput, calls=producer_reduce_computation
  trigger_triton = f32[2048,2048]{1,0} fusion(p1), kind=kCustom, calls=trigger_triton_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","128"]}],"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  c1 = f32[2048,2048]{1,0} fusion(producer_reduce), kind=kCustom, calls=triton_transpose_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["32","32"]}],"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  c2 = f32[2048,2048]{1,0} fusion(producer_reduce, trigger_triton), kind=kInput, calls=native_transpose_computation
  ROOT out = (f32[2048,2048]{1,0}, f32[2048,2048]{1,0}) tuple(c1, c2)
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  DebugOptions& opts = module->mutable_config().mutable_debug_options();
  opts.set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
  opts.set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
  opts.set_xla_gpu_experimental_enable_triton_heroless_priority_fusion(false);

  EXPECT_THAT(priority_fusion_.Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOk());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion1 = nullptr;
  const HloInstruction* fusion2 = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Tuple(m::Fusion(&fusion1, m::Parameter(0)),
                                        m::Fusion(&fusion2))))
      << module->ToString();
  EXPECT_TRUE(IsGenericTritonFusion(*fusion1));
  EXPECT_TRUE(IsGenericTritonFusion(*fusion2));
  EXPECT_THAT(fusion2->operands(),
              UnorderedElementsAre(
                  module->entry_computation()->parameter_instruction(0),
                  module->entry_computation()->parameter_instruction(1)))
      << module->ToString();
}
}  // namespace gpu
}  // namespace xla
