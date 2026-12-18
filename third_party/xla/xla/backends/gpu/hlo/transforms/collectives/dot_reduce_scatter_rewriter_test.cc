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

#include "xla/backends/gpu/hlo/transforms/collectives/dot_reduce_scatter_rewriter.h"

#include <initializer_list>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/backends/gpu/hlo/transforms/collectives/legalize_collective_domain.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_module_config.h"
#include "xla/side_effect_util.h"

namespace xla::gpu {
namespace {
using DotReduceScatterRewriterTest = HloHardwareIndependentTestBase;

// Two different gradients use the same activations. Each rank owns half the
// input-feature rows in both output tensors.
constexpr char kGradients[] = R"(
HloModule gradients, num_partitions=2

sum {
  a = bf16[] parameter(0)
  b = bf16[] parameter(1)
  ROOT c = bf16[] add(a,b)
}
ENTRY main {
  x = bf16[32,1,5,4096] parameter(0)
  g0 = bf16[32,1,5,2048] parameter(1)
  g1 = bf16[32,1,5,2048] parameter(2)
  d0 = bf16[32,4096,2048] dot(x,g0), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1,2}, rhs_contracting_dims={1,2}
  d1 = bf16[32,4096,2048] dot(x,g1), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1,2}, rhs_contracting_dims={1,2}
  r0 = bf16[32,2048,2048] reduce-scatter(d0), dimensions={1}, replica_groups={{0,1}}, channel_id=1, use_global_device_ids=true, to_apply=sum
  r1 = bf16[32,2048,2048] reduce-scatter(d1), dimensions={1}, replica_groups={{0,1}}, channel_id=2, use_global_device_ids=true, to_apply=sum
  ROOT output = (bf16[32,2048,2048],bf16[32,2048,2048]) tuple(r0,r1)
})";

TEST_F(DotReduceScatterRewriterTest, SharesActivationExchangeAcrossGradients) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kGradients));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(DotReduceScatterRewriter(), module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand(0)->opcode(), HloOpcode::kDot);
  ASSERT_EQ(root->operand(1)->opcode(), HloOpcode::kDot);
  EXPECT_EQ(root->operand(0)->operand(0), root->operand(1)->operand(0));
  EXPECT_EQ(root->operand(0)->operand(0)->shape().dimensions(1), 10);
  EXPECT_EQ(root->operand(0)->operand(0)->shape().dimensions(2), 2048);
  EXPECT_EQ(root->operand(0)->operand(1)->opcode(), HloOpcode::kAllGather);
  int exchanges = 0;
  for (const HloInstruction* op : module->entry_computation()->instructions()) {
    exchanges += op->opcode() == HloOpcode::kAllToAll;
    EXPECT_NE(op->opcode(), HloOpcode::kReduceScatter);
  }
  EXPECT_EQ(exchanges, 1);
}

class DotReduceScatterRewriterTypeTest
    : public DotReduceScatterRewriterTest,
      public ::testing::WithParamInterface<absl::string_view> {};

TEST_P(DotReduceScatterRewriterTypeTest, PreservesFloatingPointTypes) {
  const auto hlo = absl::StrReplaceAll(kGradients, {{"bf16", GetParam()}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto* entry = module->entry_computation();
  const auto element_type =
      entry->root_instruction()->operand(0)->shape().element_type();
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(DotReduceScatterRewriter(), module.get()));
  ASSERT_TRUE(changed);
  for (const HloInstruction* op : entry->instructions()) {
    if (op->shape().IsArray()) {
      EXPECT_EQ(op->shape().element_type(), element_type) << op->name();
    }
    EXPECT_NE(op->opcode(), HloOpcode::kReduceScatter);
  }
}

INSTANTIATE_TEST_SUITE_P(
    FloatingPoint, DotReduceScatterRewriterTypeTest,
    ::testing::Values("f16", "f32", "f64"),
    [](const ::testing::TestParamInfo<absl::string_view>& info) {
      return std::string(info.param);
    });

TEST_F(DotReduceScatterRewriterTest, SkipsIntegerDots) {
  const auto hlo = absl::StrReplaceAll(kGradients, {{"bf16", "s32"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(DotReduceScatterRewriter(), module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotReduceScatterRewriterTest, SkipsMixedPrecisionDot) {
  constexpr char kHlo[] = R"hlo(
HloModule mixed_precision, num_partitions=2

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT c = f32[] add(a, b)
}
ENTRY main {
  x = bf16[9,4,4096] parameter(0)
  g = bf16[9,4,4096] parameter(1)
  d = f32[9,4096,4096] dot(x, g), lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
  ROOT r = f32[9,2048,4096] reduce-scatter(d), dimensions={1},
    replica_groups={{0,1}}, channel_id=1, use_global_device_ids=true, to_apply=sum
})hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(DotReduceScatterRewriter(), module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotReduceScatterRewriterTest, SkipsVariadicReduceScatter) {
  constexpr char kHlo[] = R"hlo(
HloModule variadic, num_partitions=2

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT c = f32[] add(a, b)
}
ENTRY main {
  x = f32[9,4,4096] parameter(0)
  g = f32[9,4,4096] parameter(1)
  d = f32[9,4096,4096] dot(x, g), lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
  ROOT r = (f32[9,2048,4096], f32[9,2048,4096]) reduce-scatter(d, d),
    dimensions={1}, replica_groups={{0,1}}, channel_id=1,
    use_global_device_ids=true, to_apply=sum
})hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(DotReduceScatterRewriter(), module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotReduceScatterRewriterTest, UsesSeparateExchangesForSelfDot) {
  constexpr char kSelfDot[] = R"(
HloModule self_dot, num_partitions=2

sum {
  a = bf16[] parameter(0)
  b = bf16[] parameter(1)
  ROOT c = bf16[] add(a,b)
}
ENTRY main {
  x = bf16[9,2,4096] parameter(0)
  product = bf16[9,4096,4096] dot(x,x), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_contracting_dims={1}
  ROOT shard = bf16[9,2048,4096] reduce-scatter(product), dimensions={1}, replica_groups={{0,1}}, channel_id=1, use_global_device_ids=true, to_apply=sum
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kSelfDot));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(DotReduceScatterRewriter(), module.get()));
  ASSERT_TRUE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kDot);
  ASSERT_EQ(root->operand(0)->opcode(), HloOpcode::kReshape);
  ASSERT_EQ(root->operand(0)->operand(0)->opcode(), HloOpcode::kTranspose);
  EXPECT_EQ(root->operand(0)->operand(0)->operand(0)->opcode(),
            HloOpcode::kAllToAll);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kAllGather);
}

TEST_F(DotReduceScatterRewriterTest,
       SkipsUnsupportedCollectivesAndCostlyExchanges) {
  for (const auto& hlo :
       {absl::StrReplaceAll(kGradients, {{"add(a,b)", "maximum(a,b)"}}),
        absl::StrReplaceAll(kGradients, {{"{{0,1}}", "{{1,0}}"}}),
        absl::StrReplaceAll(kGradients, {{"32,1,5,", "32,1,2048,"}})}) {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(DotReduceScatterRewriter(), module.get()));
    EXPECT_FALSE(changed);
  }
}

TEST_F(DotReduceScatterRewriterTest, SkipsAnnotatedCollectives) {
  for (absl::string_view attribute : std::initializer_list<absl::string_view>{
           kCombinerKeyAttr, kCollectiveGroupKeyAttr, kXlaSchedulingGroupIdAttr,
           kXlaStreamAnnotationAttr, kCollectiveCommunicationDomainAttr,
           kCollectiveStreamAttrName, kXlaSchedulingGroupDeepPipelineAttr,
           kXlaComputeTypeAttr}) {
    SCOPED_TRACE(attribute);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kGradients));
    for (HloInstruction* instruction :
         module->entry_computation()->instructions()) {
      if (instruction->opcode() == HloOpcode::kReduceScatter) {
        instruction->set_frontend_attribute(attribute, "1");
      }
    }
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(DotReduceScatterRewriter(), module.get()));
    EXPECT_FALSE(changed);
    const HloInstruction* root =
        module->entry_computation()->root_instruction();
    for (const HloInstruction* rs : root->operands()) {
      EXPECT_EQ(rs->opcode(), HloOpcode::kReduceScatter);
      EXPECT_EQ(rs->get_frontend_attribute(attribute), "1");
    }
  }
}

TEST_F(DotReduceScatterRewriterTest, RespectsLegalizedCollectiveDomains) {
  for (bool explicit_domain : {false, true}) {
    SCOPED_TRACE(explicit_domain);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kGradients));
    HloInstruction* root = module->entry_computation()->root_instruction();
    for (HloInstruction* rs : root->mutable_operands()) {
      rs->set_frontend_attribute(
          kCollectiveCommunicationDomainAttr,
          explicit_domain ? "scale_up_fabric" : "unspecified");
    }
    ASSERT_OK_AND_ASSIGN(bool legalized,
                         RunHloPass(LegalizeCollectiveDomain(), module.get()));
    ASSERT_TRUE(legalized);
    for (const HloInstruction* rs : root->operands()) {
      EXPECT_FALSE(
          rs->has_frontend_attribute(kCollectiveCommunicationDomainAttr));
      ASSERT_OK_AND_ASSIGN(auto config, rs->backend_config<GpuBackendConfig>());
      EXPECT_EQ(config.collective_backend_config().communication_domain(),
                explicit_domain
                    ? CollectiveBackendConfig::
                          COLLECTIVE_COMMUNICATION_DOMAIN_SCALE_UP_FABRIC
                    : CollectiveBackendConfig::
                          COLLECTIVE_COMMUNICATION_DOMAIN_UNSPECIFIED);
    }
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(DotReduceScatterRewriter(), module.get()));
    EXPECT_EQ(changed, !explicit_domain);
    for (const HloInstruction* result : root->operands()) {
      EXPECT_EQ(result->opcode(),
                explicit_domain ? HloOpcode::kReduceScatter : HloOpcode::kDot);
    }
  }
}

TEST_F(DotReduceScatterRewriterTest,
       RespectsCollectiveBackendExecutionSettings) {
  struct Case {
    const char* config;
    bool should_rewrite;
  };
  for (
      const Case test : {
          Case{R"({})", true},
          Case{
              R"({"collective_backend_config":{"is_sync":false},"operation_queue_id":"0"})",
              true},
          Case{R"({"collective_backend_config":{"is_spmd_generated":true}})",
               true},
          Case{
              R"({"collective_backend_config":{"communication_domain":"COLLECTIVE_COMMUNICATION_DOMAIN_SCALE_UP_FABRIC"}})",
              false},
          Case{R"({"collective_backend_config":{"is_sync":true}})", false},
          Case{
              R"({"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_ONE_SHOT"}})",
              false},
          Case{R"({"gemm_backend_config":{}})", false},
          Case{R"({"device_type":"DEVICE_TYPE_HOST"})", false},
          Case{R"({"operation_queue_id":"7"})", false},
          Case{R"({"force_earliest_schedule":true})", false},
      }) {
    SCOPED_TRACE(test.config);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kGradients));
    HloInstruction* root = module->entry_computation()->root_instruction();
    for (HloInstruction* rs : root->mutable_operands()) {
      rs->set_raw_backend_config_string(test.config);
    }
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(DotReduceScatterRewriter(), module.get()));
    EXPECT_EQ(changed, test.should_rewrite);
    for (const HloInstruction* result : root->operands()) {
      EXPECT_EQ(result->opcode(), test.should_rewrite
                                      ? HloOpcode::kDot
                                      : HloOpcode::kReduceScatter);
      if (!test.should_rewrite) {
        EXPECT_EQ(result->raw_backend_config_string(), test.config);
      }
    }
  }
}

TEST_F(DotReduceScatterRewriterTest, SkipsDotsWithBackendExecutionSettings) {
  struct Case {
    const char* config;
    bool should_rewrite;
  };
  for (const Case test : {
           Case{R"({})", true},
           Case{R"({"gemm_backend_config":{}})", false},
           Case{R"({"device_type":"DEVICE_TYPE_HOST"})", false},
           Case{R"({"operation_queue_id":"7"})", false},
           Case{R"({"force_earliest_schedule":true})", false},
       }) {
    SCOPED_TRACE(test.config);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kGradients));
    HloInstruction* root = module->entry_computation()->root_instruction();
    for (HloInstruction* rs : root->mutable_operands()) {
      rs->mutable_operand(0)->set_raw_backend_config_string(test.config);
    }
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(DotReduceScatterRewriter(), module.get()));
    EXPECT_EQ(changed, test.should_rewrite);
    for (const HloInstruction* result : root->operands()) {
      EXPECT_EQ(result->opcode(), test.should_rewrite
                                      ? HloOpcode::kDot
                                      : HloOpcode::kReduceScatter);
      if (!test.should_rewrite) {
        EXPECT_EQ(result->operand(0)->raw_backend_config_string(), test.config);
      }
    }
  }
}

TEST_F(DotReduceScatterRewriterTest, SkipsPipelineableCollectives) {
  for (bool backend_setting : {false, true}) {
    SCOPED_TRACE(backend_setting);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kGradients));
    for (HloInstruction* rs :
         module->entry_computation()->root_instruction()->mutable_operands()) {
      if (backend_setting) {
        GpuBackendConfig config;
        config.mutable_collective_backend_config()->set_is_pipelined(true);
        ASSERT_OK(rs->set_backend_config(config));
      } else {
        rs->set_frontend_attribute(kIsPipelineableAttr, "true");
      }
    }
    const auto original = module->ToString();
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(DotReduceScatterRewriter(), module.get()));
    EXPECT_FALSE(changed);
    EXPECT_EQ(module->ToString(), original);
  }
}

TEST_F(DotReduceScatterRewriterTest,
       PreservesCollectiveProvenanceOnSharedExchanges) {
  for (bool backend_provenance : {false, true}) {
    for (int tagged_gradient : {0, 1}) {
      SCOPED_TRACE(backend_provenance);
      SCOPED_TRACE(tagged_gradient);
      ASSERT_OK_AND_ASSIGN(auto module,
                           ParseAndReturnVerifiedModule(kGradients));
      HloInstruction* root = module->entry_computation()->root_instruction();
      for (HloInstruction* rs : root->mutable_operands()) {
        rs->set_frontend_attribute("collective_tag", "retained");
        rs->set_frontend_attribute(kSpmdGeneratedAttr, "false");
      }
      HloInstruction* tagged = root->mutable_operand(tagged_gradient);
      if (backend_provenance) {
        GpuBackendConfig config;
        config.mutable_collective_backend_config()->set_is_spmd_generated(true);
        ASSERT_OK(tagged->set_backend_config(config));
      } else {
        tagged->set_frontend_attribute(kSpmdGeneratedAttr, "true");
      }
      ASSERT_OK_AND_ASSIGN(
          bool changed, RunHloPass(DotReduceScatterRewriter(), module.get()));
      ASSERT_TRUE(changed);
      for (int i = 0; i < 2; ++i) {
        const HloInstruction* dot = root->operand(i);
        ASSERT_EQ(dot->opcode(), HloOpcode::kDot);
        EXPECT_FALSE(dot->has_frontend_attributes());
        const HloInstruction* gather = dot->operand(1);
        ASSERT_EQ(gather->opcode(), HloOpcode::kAllGather);
        EXPECT_EQ(IsSpmdGenerated(*gather), i == tagged_gradient);
        EXPECT_EQ(gather->get_frontend_attribute("collective_tag"), "retained");
      }
      int shared_exchanges = 0;
      for (const HloInstruction* instruction :
           module->entry_computation()->instructions()) {
        if (instruction->opcode() == HloOpcode::kAllToAll) {
          ++shared_exchanges;
          EXPECT_TRUE(IsSpmdGenerated(*instruction));
          EXPECT_EQ(instruction->get_frontend_attribute("collective_tag"),
                    "retained");
        }
      }
      EXPECT_EQ(shared_exchanges, 1);
    }
  }
}

TEST_F(DotReduceScatterRewriterTest, PreservesDotFrontendAttributes) {
  for (const char* attribute :
       {kXlaSchedulingGroupIdAttr, kXlaStreamAnnotationAttr, "dot_tag"}) {
    SCOPED_TRACE(attribute);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kGradients));
    HloInstruction* root = module->entry_computation()->root_instruction();
    for (int i = 0; i < 2; ++i) {
      HloInstruction* rs = root->mutable_operand(i);
      rs->mutable_operand(0)->set_frontend_attribute(attribute,
                                                     i == 0 ? "1" : "2");
      rs->set_frontend_attribute("collective_tag", "retained");
    }
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(DotReduceScatterRewriter(), module.get()));
    ASSERT_TRUE(changed);
    for (int i = 0; i < 2; ++i) {
      const HloInstruction* dot = root->operand(i);
      ASSERT_EQ(dot->opcode(), HloOpcode::kDot);
      EXPECT_EQ(dot->get_frontend_attribute(attribute), i == 0 ? "1" : "2");
      EXPECT_FALSE(dot->has_frontend_attribute("collective_tag"));
    }
  }
}

TEST_F(DotReduceScatterRewriterTest, SkipsDotsWithMultipleUsers) {
  const auto hlo = absl::StrReplaceAll(
      kGradients,
      {{"ROOT output = (bf16[32,2048,2048],bf16[32,2048,2048]) tuple(r0,r1)",
        "ROOT output = (bf16[32,2048,2048],bf16[32,2048,2048],"
        "bf16[32,4096,2048],bf16[32,4096,2048]) tuple(r0,r1,d0,d1)"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand(2)->user_count(), 2);
  ASSERT_EQ(root->operand(3)->user_count(), 2);
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(DotReduceScatterRewriter(), module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kReduceScatter);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kReduceScatter);
}

TEST_F(DotReduceScatterRewriterTest, AllowsNoncontiguousDeviceAssignments) {
  for (int device1 : {1, 3, 8, 16}) {
    SCOPED_TRACE(device1);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kGradients));
    DeviceAssignment assignment(/*replica_count=*/1, /*computation_count=*/2);
    assignment(0, 0) = 0;
    assignment(0, 1) = device1;
    module->mutable_config().set_static_device_assignment(assignment);
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(DotReduceScatterRewriter(), module.get()));
    EXPECT_TRUE(changed);
    EXPECT_EQ(
        module->entry_computation()->root_instruction()->operand(0)->opcode(),
        HloOpcode::kDot);
  }
}

TEST_F(DotReduceScatterRewriterTest, RequiresBandwidthSizedBatchedGradient) {
  constexpr char kProduct[] = R"(
HloModule product, num_partitions=2

sum {
  a = $7[] parameter(0)
  b = $7[] parameter(1)
  ROOT c = $7[] add(a,b)
}
ENTRY main {
  x = $7[$0,$1,$2] parameter(0)
  g = $7[$0,$1,$3] parameter(1)
  d = $7[$0,$2,$3] dot(x,g), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_contracting_dims={1}
  ROOT r = $7[$0,$4,$5] reduce-scatter(d), dimensions={$6}, replica_groups={{0,1}}, channel_id=1, use_global_device_ids=true, to_apply=sum
})";
  struct Case {
    int batch;
    int tokens;
    int lhs_features;
    int rhs_features;
    int scatter_axis;
    bool should_rewrite;
    absl::string_view type = "bf16";
  };
  for (const Case test : {
           Case{1, 4, 32768, 32768, 1, false},  // Singleton batch.
           Case{8, 4, 4096, 4096, 1, false},    // Just below 128 MiB saved.
           Case{8, 4, 4096, 4096, 1, false, "f16"},
           Case{8, 4, 4096, 4096, 1, true, "f32"},
           Case{8, 4, 4096, 4096, 1, true, "f64"},
           Case{4, 4, 4096, 4096, 1, false, "f32"},  // 127.625 MiB saved.
           Case{4, 4, 4096, 4096, 1, true, "f64"},   // 255.25 MiB saved.
           Case{9, 4, 4096, 4096, 1, true},
           Case{128, 256, 3072, 3072, 1, true},  // Exactly 75% less traffic.
           Case{128, 257, 3072, 3072, 1, false},
           // Gathering the wider operand changes the decision.
           Case{512, 160, 4096, 1024, 1, true},
           Case{512, 160, 4096, 1024, 2, false},
       }) {
    const auto hlo = absl::Substitute(
        kProduct, test.batch, test.tokens, test.lhs_features, test.rhs_features,
        test.scatter_axis == 1 ? test.lhs_features / 2 : test.lhs_features,
        test.scatter_axis == 2 ? test.rhs_features / 2 : test.rhs_features,
        test.scatter_axis, test.type);
    SCOPED_TRACE(hlo);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(DotReduceScatterRewriter(), module.get()));
    EXPECT_EQ(changed, test.should_rewrite);
  }
}

TEST_F(DotReduceScatterRewriterTest, RequiresLargeCommunicationSavings) {
  constexpr char kProduct[] = R"hlo(
HloModule product, num_partitions=8

sum {
  a = bf16[] parameter(0)
  b = bf16[] parameter(1)
  ROOT c = bf16[] add(a,b)
}
ENTRY main {
  x = bf16[64,$0,4096] parameter(0)
  g = bf16[64,$0,4096] parameter(1)
  d = bf16[64,4096,4096] dot(x,g), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_contracting_dims={1}
  ROOT r = bf16[64,$1,$2] reduce-scatter(d), dimensions={$3}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true, to_apply=sum
})hlo";
  for (int scatter_axis : {1, 2}) {
    for (int tokens : {32, 113, 114, 128, 398}) {
      // The boundary is between 113 and 114 tokens. The measured 398-token
      // case saved over 128 MiB but ran slower after the rewrite.
      const auto hlo =
          absl::Substitute(kProduct, tokens, scatter_axis == 1 ? 512 : 4096,
                           scatter_axis == 2 ? 512 : 4096, scatter_axis);
      SCOPED_TRACE(hlo);
      ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
      ASSERT_OK_AND_ASSIGN(
          bool changed, RunHloPass(DotReduceScatterRewriter(), module.get()));
      EXPECT_EQ(changed, tokens <= 113);
      EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
                tokens <= 113 ? HloOpcode::kDot : HloOpcode::kReduceScatter);
    }
  }
}

TEST_F(DotReduceScatterRewriterTest, FiltersMeasuredCrossDomainGradients) {
  constexpr char kProduct[] = R"hlo(
HloModule product, num_partitions=$0

sum {
  a = bf16[] parameter(0)
  b = bf16[] parameter(1)
  ROOT c = bf16[] add(a,b)
}
ENTRY main {
  x = bf16[$1,$2,$3] parameter(0)
  g = bf16[$1,$2,$4] parameter(1)
  d = bf16[$1,$3,$4] dot(x,g), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_contracting_dims={1}
  ROOT r = bf16[$1,$5,$6] reduce-scatter(d), dimensions={$7}, replica_groups={{$8}}, channel_id=1, use_global_device_ids=true, to_apply=sum
})hlo";
  struct Case {
    int partitions;
    int batch;
    int tokens;
    int lhs_features;
    int rhs_features;
    bool should_rewrite;
  };
  for (const Case test : {
           Case{16, 256, 5, 7168, 2048, true},
           Case{32, 256, 5, 7168, 2048, true},
           Case{16, 64, 32, 4096, 4096, true},
           // 74.2% less traffic is below the conservative 75% threshold.
           Case{32, 64, 32, 4096, 4096, false},
           Case{16, 5, 4, 4096, 4096, true},
           Case{32, 5, 4, 4096, 4096, true},
           // The measured slow cases saved only about 13% of logical traffic.
           Case{16, 64, 210, 4096, 4096, false},
           Case{32, 64, 108, 4096, 4096, false},
       }) {
    const char* group = test.partitions == 16
                            ? "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
                            : "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,"
                              "16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31";
    for (int scatter_axis : {1, 2}) {
      const auto hlo = absl::Substitute(
          kProduct, test.partitions, test.batch, test.tokens, test.lhs_features,
          test.rhs_features,
          scatter_axis == 1 ? test.lhs_features / test.partitions
                            : test.lhs_features,
          scatter_axis == 2 ? test.rhs_features / test.partitions
                            : test.rhs_features,
          scatter_axis, group);
      SCOPED_TRACE(hlo);
      ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
      ASSERT_OK_AND_ASSIGN(
          bool changed, RunHloPass(DotReduceScatterRewriter(), module.get()));
      EXPECT_EQ(changed, test.should_rewrite);
      EXPECT_EQ(
          module->entry_computation()->root_instruction()->opcode(),
          test.should_rewrite ? HloOpcode::kDot : HloOpcode::kReduceScatter);
    }
  }
}

// A dense feed-forward weight gradient has no expert batch dimension.
TEST_F(DotReduceScatterRewriterTest, SkipsDenseWeightGradient) {
  constexpr char kDense[] = R"(
HloModule dense, num_partitions=4

sum {
  a = bf16[] parameter(0)
  b = bf16[] parameter(1)
  ROOT c = bf16[] add(a,b)
}
ENTRY main {
  x = bf16[128,5120] parameter(0)
  g = bf16[128,13824] parameter(1)
  d = bf16[5120,13824] dot(x,g), lhs_contracting_dims={0}, rhs_contracting_dims={0}
  ROOT r = bf16[1280,13824] reduce-scatter(d), dimensions={0}, replica_groups={{0,1,2,3}}, channel_id=1, use_global_device_ids=true, to_apply=sum
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kDense));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(DotReduceScatterRewriter(), module.get()));
  EXPECT_FALSE(changed);
}

}  // namespace
}  // namespace xla::gpu
