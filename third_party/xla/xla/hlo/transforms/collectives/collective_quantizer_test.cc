/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/collective_quantizer.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/service/hlo_verifier.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/statusor.h"

namespace xla {
namespace {

namespace op = xla::testing::opcode_matchers;

class CollectiveQuantizerTest : public HloHardwareIndependentTestBase {
 public:
  absl::StatusOr<bool> RunCollectiveQuantizer(HloModule* module) {
    CollectiveQuantizer collective_quantizer;
    return collective_quantizer.Run(module, {});
  }
};

TEST_F(CollectiveQuantizerTest, AllGatherConvert) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = bf16[8,4,8,128] parameter(0)
    all-gather = bf16[8,32,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    ROOT convert = f8e4m3fn[8,32,8,128] convert(all-gather)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllGather(op::Convert(op::Parameter())));
  HloInstruction* all_gather = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, AllGatherConvertUnary) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = bf16[8,4,8,128] parameter(0)
    all-gather = bf16[8,32,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    reshape = bf16[8,32,1024] reshape(all-gather)
    slice = bf16[8,32,512] slice(reshape), slice={[0:8], [0:32], [256:768]}
    ROOT convert = f8e4m3fn[8,32,512] convert(slice)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Slice(op::Reshape(op::AllGather(op::Convert(op::Parameter())))));
  HloInstruction* all_gather = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, AllGatherQuantize) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = bf16[8,4,8,128] parameter(0)
    all-gather = bf16[8,32,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,32,8,128] broadcast(scale), dimensions={}
    divide = bf16[8,32,8,128] divide(all-gather, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(clamp)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllGather(op::Convert(op::Clamp(
                  op::Broadcast(), op::Divide(op::Parameter(), op::Broadcast()),
                  op::Broadcast()))));
  HloInstruction* all_gather = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, AllToAllQuantize) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = bf16[8,32,8,128] parameter(0)
    all-to-all = bf16[8,32,8,128] all-to-all(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,32,8,128] broadcast(scale), dimensions={}
    divide = bf16[8,32,8,128] divide(all-to-all, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(clamp)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllToAll(op::Convert(op::Clamp(
                  op::Broadcast(), op::Divide(op::Parameter(), op::Broadcast()),
                  op::Broadcast()))));
  HloInstruction* all_to_all = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_to_all->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, CollectiveBroadcastQuantize) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = bf16[8,32,8,128] parameter(0)
    collective-broadcast = bf16[8,32,8,128] collective-broadcast(param), replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,32,8,128] broadcast(scale), dimensions={}
    divide = bf16[8,32,8,128] divide(collective-broadcast, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(clamp)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::CollectiveBroadcast(op::Convert(op::Clamp(
                  op::Broadcast(), op::Divide(op::Parameter(), op::Broadcast()),
                  op::Broadcast()))));
  HloInstruction* collective_broadcast =
      module->entry_computation()->root_instruction();
  EXPECT_THAT(collective_broadcast->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, CollectivePermuteQuantize) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = bf16[8,32,8,128] parameter(0)
    collective-permute = bf16[8,32,8,128] collective-permute(param), source_target_pairs={{0,1},{2,3},{4,5},{6,7}}, channel_id=1
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,32,8,128] broadcast(scale), dimensions={}
    divide = bf16[8,32,8,128] divide(collective-permute, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(clamp)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::CollectivePermute(op::Convert(op::Clamp(
                  op::Broadcast(), op::Divide(op::Parameter(), op::Broadcast()),
                  op::Broadcast()))));
  HloInstruction* collective_permute =
      module->entry_computation()->root_instruction();
  EXPECT_THAT(collective_permute->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, AllGatherQuantizeUnary) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = bf16[8,4,8,128] parameter(0)
    all-gather = bf16[8,32,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    reshape = bf16[8,32,1024] reshape(all-gather)
    slice = bf16[8,32,512] slice(reshape), slice={[0:8], [0:32], [256:768]}
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,32,512] broadcast(scale), dimensions={}
    divide = bf16[8,32,512] divide(slice, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,512] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,512] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,512] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,512] convert(clamp)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Slice(op::Reshape(op::AllGather(op::Convert(op::Clamp(
                  op::Broadcast(), op::Divide(op::Parameter(), op::Broadcast()),
                  op::Broadcast()))))));
  HloInstruction* slice = module->entry_computation()->root_instruction();
  EXPECT_THAT(slice->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, AllGatherQuantizeUnaryWithAbsMaxReduction) {
  // The copy is used by the quantization and by the reduction to the maximum
  // absolute value. The reduction is replaced with a reduction of the operand
  // of the all-gather followed by an all-reduce, so the quantization can be
  // moved ahead of the all-gather.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] maximum(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    all-gather = bf16[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    reshape = bf16[64,512,1024] reshape(all-gather)
    copy = bf16[64,512,1024] copy(reshape)
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[64,512,1024] broadcast(scale), dimensions={}
    divide = bf16[64,512,1024] divide(copy, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[64,512,1024] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[64,512,1024] broadcast(clamp_upper), dimensions={}
    clamp = bf16[64,512,1024] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    convert = f8e4m3fn[64,512,1024] convert(clamp)
    abs = bf16[64,512,1024] abs(copy)
    init = bf16[] constant(-inf)
    amax = bf16[] reduce(abs, init), dimensions={0,1,2}, to_apply=max, metadata={op_name="amax"}
    ROOT tuple = (f8e4m3fn[64,512,1024], bf16[]) tuple(convert, amax)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Tuple(
          op::Copy(op::Reshape(op::AllGather(op::Convert(op::Clamp(
              op::Broadcast(), op::Divide(op::Parameter(0), op::Broadcast()),
              op::Broadcast()))))),
          op::AllReduce(
              op::Reduce(op::Abs(op::Parameter(0)), op::Constant()))));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0)->shape().element_type(), F8E4M3FN);
  const HloInstruction* all_reduce = root->operand(1);
  const HloInstruction* all_gather = root->operand(0)->operand(0)->operand(0);
  ASSERT_EQ(all_reduce->replica_groups().size(), 1);
  EXPECT_THAT(all_reduce->replica_groups()[0].replica_ids(),
              ::testing::ElementsAreArray(
                  all_gather->replica_groups()[0].replica_ids()));
  ASSERT_TRUE(all_reduce->channel_id().has_value());
  EXPECT_NE(all_reduce->channel_id(), all_gather->channel_id());
  // The metadata of the reduction is retained.
  EXPECT_EQ(all_reduce->metadata().op_name(), "amax");
  EXPECT_EQ(all_reduce->operand(0)->metadata().op_name(), "amax");
  EXPECT_OK(HloVerifier(/*layout_sensitive=*/false,
                        /*allow_mixed_precision=*/true)
                .Run(module.get())
                .status());
}

TEST_F(CollectiveQuantizerTest, AllGatherConvertWithMinReduction) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  min {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] minimum(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    all-gather = bf16[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    convert = f8e4m3fn[64,512,8,128] convert(all-gather)
    init = bf16[] constant(inf)
    amin = bf16[] reduce(all-gather, init), dimensions={0,1,2,3}, to_apply=min
    ROOT tuple = (f8e4m3fn[64,512,8,128], bf16[]) tuple(convert, amin)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Tuple(op::AllGather(op::Convert(op::Parameter(0))),
                op::AllReduce(op::Reduce(op::Parameter(0), op::Constant()))));
}

TEST_F(CollectiveQuantizerTest, AllGatherQuantizeScaleFromAbsMaxReduction) {
  // The scale of the quantization is derived from the maximum absolute value of
  // the output of the all-gather. After the reduction is replaced, the scale is
  // derived from the all-reduce and the quantization precedes the all-gather.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] maximum(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    all-gather = bf16[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    abs = bf16[64,512,8,128] abs(all-gather)
    init = bf16[] constant(-inf)
    amax = bf16[] reduce(abs, init), dimensions={0,1,2,3}, to_apply=max
    bound = bf16[] constant(448.0)
    scale = bf16[] divide(amax, bound)
    scale_bcast = bf16[64,512,8,128] broadcast(scale), dimensions={}
    divide = bf16[64,512,8,128] divide(all-gather, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[64,512,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[64,512,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[64,512,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[64,512,8,128] convert(clamp)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root, op::AllGather(op::Convert(op::Clamp(
                op::Broadcast(),
                op::Divide(op::Parameter(0),
                           op::Broadcast(op::Divide(
                               op::AllReduce(op::Reduce(
                                   op::Abs(op::Parameter(0)), op::Constant())),
                               op::Constant()))),
                op::Broadcast()))));
  EXPECT_EQ(root->shape().element_type(), F8E4M3FN);
  EXPECT_OK(HloVerifier(/*layout_sensitive=*/false,
                        /*allow_mixed_precision=*/true)
                .Run(module.get())
                .status());
}

TEST_F(CollectiveQuantizerTest, AllGatherConvertWithMaxReductionNoChannelId) {
  // The all-reduce replacing the reduction has no channel id when the
  // all-gather has none.
  absl::string_view hlo_string = R"(
  HloModule module, replica_count=8
  max {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] maximum(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    all-gather = bf16[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}
    convert = f8e4m3fn[64,512,8,128] convert(all-gather)
    init = bf16[] constant(-inf)
    amax = bf16[] reduce(all-gather, init), dimensions={0,1,2,3}, to_apply=max
    ROOT tuple = (f8e4m3fn[64,512,8,128], bf16[]) tuple(convert, amax)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      op::Tuple(op::AllGather(op::Convert(op::Parameter(0))),
                op::AllReduce(op::Reduce(op::Parameter(0), op::Constant()))));
  EXPECT_FALSE(root->operand(1)->channel_id().has_value());
}

TEST_F(CollectiveQuantizerTest, AllGatherConvertWithMaxReductionControlDeps) {
  // A reduction with control dependencies is not replaced.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] maximum(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    all-gather = bf16[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    convert = f8e4m3fn[64,512,8,128] convert(all-gather)
    init = bf16[] constant(-inf)
    amax = bf16[] reduce(all-gather, init), dimensions={0,1,2,3}, to_apply=max, control-predecessors={convert}
    ROOT tuple = (f8e4m3fn[64,512,8,128], bf16[]) tuple(convert, amax)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, AllGatherConvertComplexWithAbsMaxReduction) {
  // The absolute value of a complex type is of the component type.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f64[] parameter(0)
    b = f64[] parameter(1)
    ROOT r = f64[] maximum(a, b)
  }
  ENTRY entry {
    param = c128[64,64,8,128] parameter(0)
    all-gather = c128[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    convert = c64[64,512,8,128] convert(all-gather)
    abs = f64[64,512,8,128] abs(all-gather)
    init = f64[] constant(-inf)
    amax = f64[] reduce(abs, init), dimensions={0,1,2,3}, to_apply=max
    ROOT tuple = (c64[64,512,8,128], f64[]) tuple(convert, amax)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Tuple(op::AllGather(op::Convert(op::Parameter(0))),
                              op::AllReduce(op::Reduce(
                                  op::Abs(op::Parameter(0)), op::Constant()))));
  const HloInstruction* abs = root->operand(1)->operand(0)->operand(0);
  EXPECT_EQ(abs->shape().element_type(), F64);
  EXPECT_EQ(abs->operand(0)->shape().element_type(), C128);
  EXPECT_OK(HloVerifier(/*layout_sensitive=*/false,
                        /*allow_mixed_precision=*/true)
                .Run(module.get())
                .status());
}

TEST_F(CollectiveQuantizerTest, AllGatherConvertWithMaxReductionSmall) {
  // The all-gather is too small for its narrowing to make up for the all-reduce
  // replacing the reduction.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] maximum(a, b)
  }
  ENTRY entry {
    param = bf16[8,4,8,128] parameter(0)
    all-gather = bf16[8,32,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    convert = f8e4m3fn[8,32,8,128] convert(all-gather)
    init = bf16[] constant(-inf)
    amax = bf16[] reduce(all-gather, init), dimensions={0,1,2,3}, to_apply=max
    ROOT tuple = (f8e4m3fn[8,32,8,128], bf16[]) tuple(convert, amax)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, AllGatherCopyControlDepsWithMaxReduction) {
  // The reduction is not replaced, as its replacement would bypass the copy and
  // the control dependency of the copy.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] maximum(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    other = bf16[] parameter(1)
    negate = bf16[] negate(other)
    all-gather = bf16[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    copy = bf16[64,512,8,128] copy(all-gather), control-predecessors={negate}
    convert = f8e4m3fn[64,512,8,128] convert(copy)
    init = bf16[] constant(-inf)
    amax = bf16[] reduce(copy, init), dimensions={0,1,2,3}, to_apply=max
    ROOT tuple = (f8e4m3fn[64,512,8,128], bf16[], bf16[]) tuple(convert, amax, negate)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, AllGatherConvertWithSumReduction) {
  // A sum of the elements is not replaced, since reassociating it changes the
  // result.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  sum {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] add(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    all-gather = bf16[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    convert = f8e4m3fn[64,512,8,128] convert(all-gather)
    init = bf16[] constant(0)
    total = bf16[] reduce(all-gather, init), dimensions={0,1,2,3}, to_apply=sum
    ROOT tuple = (f8e4m3fn[64,512,8,128], bf16[]) tuple(convert, total)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, AllGatherConvertWithPartialMaxReduction) {
  // The reduction does not cover the all-gather dimension.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] maximum(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    all-gather = bf16[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    convert = f8e4m3fn[64,512,8,128] convert(all-gather)
    init = bf16[] constant(-inf)
    amax = bf16[64,512] reduce(all-gather, init), dimensions={2,3}, to_apply=max
    ROOT tuple = (f8e4m3fn[64,512,8,128], bf16[64,512]) tuple(convert, amax)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, AllGatherSliceConvertWithMaxReduction) {
  // The reduction uses a slice of the all-gather output, whose maximum is not
  // the maximum across the operands of the all-gather.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] maximum(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    all-gather = bf16[64,512,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    slice = bf16[64,256,8,128] slice(all-gather), slice={[0:64], [0:256], [0:8], [0:128]}
    convert = f8e4m3fn[64,256,8,128] convert(slice)
    init = bf16[] constant(-inf)
    amax = bf16[] reduce(slice, init), dimensions={0,1,2,3}, to_apply=max
    ROOT tuple = (f8e4m3fn[64,256,8,128], bf16[]) tuple(convert, amax)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, AllToAllConvertWithMaxReduction) {
  // Only the output of an all-gather holds the elements of all operands.
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT r = bf16[] maximum(a, b)
  }
  ENTRY entry {
    param = bf16[64,64,8,128] parameter(0)
    all-to-all = bf16[64,64,8,128] all-to-all(param), dimensions={1}, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=1
    convert = f8e4m3fn[64,64,8,128] convert(all-to-all)
    init = bf16[] constant(-inf)
    amax = bf16[] reduce(all-to-all, init), dimensions={0,1,2,3}, to_apply=max
    ROOT tuple = (f8e4m3fn[64,64,8,128], bf16[]) tuple(convert, amax)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, AllGatherQuantizeMultiUser) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = bf16[8,4,8,128] parameter(0)
    all-gather = bf16[8,32,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,32,8,128] broadcast(scale), dimensions={}
    divide = bf16[8,32,8,128] divide(all-gather, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    add = bf16[8,32,8,128] add(divide, clamp)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(add)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, AllGatherQuantizeNonReplicatedScale) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = bf16[8,4,8,128] parameter(0)
    all-gather = bf16[8,32,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    scale = bf16[] parameter(1)
    scale_bcast = bf16[8,32,8,128] broadcast(scale), dimensions={}
    divide = bf16[8,32,8,128] divide(all-gather, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(clamp)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, AllGatherQuantizePartialReplication) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  ENTRY entry {
    param = bf16[8,4,8,128] parameter(0)
    all-gather = bf16[8,16,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=1, use_global_device_ids=true
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] all-reduce(scalar_scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=2, use_global_device_ids=true
    scale_bcast = bf16[8,16,8,128] broadcast(all_reduced_scale), dimensions={}
    divide = bf16[8,16,8,128] divide(all-gather, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,16,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,16,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,16,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,16,8,128] convert(clamp)
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllGather(op::Convert(op::Clamp(
                  op::Broadcast(), op::Divide(op::Parameter(), op::Broadcast()),
                  op::Broadcast()))));
  HloInstruction* all_gather = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, AllToAllQuantizePartialReplication) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  ENTRY entry {
    param = bf16[8,32,8,128] parameter(0)
    all-to-all = bf16[8,32,8,128] all-to-all(param), dimensions={1}, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=1
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] all-reduce(scalar_scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=2, use_global_device_ids=true
    scale_bcast = bf16[8,32,8,128] broadcast(all_reduced_scale), dimensions={}
    divide = bf16[8,32,8,128] divide(all-to-all, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(clamp)
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllToAll(op::Convert(op::Clamp(
                  op::Broadcast(), op::Divide(op::Parameter(), op::Broadcast()),
                  op::Broadcast()))));
  HloInstruction* all_to_all = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_to_all->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest,
       AllToAllQuantizePartialReplicationSeparateComputation) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  all_reduce {
    scale = bf16[] parameter(0)
    ROOT all_reduced_scale = bf16[] all-reduce(scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=2, use_global_device_ids=true
  }

  ENTRY entry {
    param = bf16[8,32,8,128] parameter(0)
    all-to-all = bf16[8,32,8,128] all-to-all(param), dimensions={1}, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=1
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] call(scalar_scale), to_apply=all_reduce
    scale_bcast = bf16[8,32,8,128] broadcast(all_reduced_scale), dimensions={}
    divide = bf16[8,32,8,128] divide(all-to-all, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(clamp)
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllToAll(op::Convert(op::Clamp(
                  op::Broadcast(), op::Divide(op::Parameter(), op::Broadcast()),
                  op::Broadcast()))));
  HloInstruction* all_to_all = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_to_all->shape().element_type(), F8E4M3FN);
}

// Expecting no change as the all-reduced scale is not replicated identically to
// the all-gather.
TEST_F(CollectiveQuantizerTest,
       AllGatherQuantizePartialReplicationGroupMismatch) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  ENTRY entry {
    param = bf16[8,4,8,128] parameter(0)
    all-gather = bf16[8,32,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] all-reduce(scalar_scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=2, use_global_device_ids=true
    scale_bcast = bf16[8,32,8,128] broadcast(all_reduced_scale), dimensions={}
    divide = bf16[8,32,8,128] divide(all-gather, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(clamp)
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

// Expecting no change as the all-reduced scale is not replicated identically to
// the all-gather.
TEST_F(CollectiveQuantizerTest,
       AllToAllQuantizePartialReplicationGroupMismatchSeparateComputation) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  all_reduce {
    scale = bf16[] parameter(0)
    ROOT all_reduced_scale = bf16[] all-reduce(scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=2, use_global_device_ids=true
  }

  ENTRY entry {
    param = bf16[8,32,8,128] parameter(0)
    all-to-all = bf16[8,32,8,128] all-to-all(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] call(scalar_scale), to_apply=all_reduce
    scale_bcast = bf16[8,32,8,128] broadcast(all_reduced_scale), dimensions={}
    divide = bf16[8,32,8,128] divide(all-to-all, scale_bcast)
    clamp_lower = bf16[] constant(-448.0)
    clamp_lower_bcast = bf16[8,32,8,128] broadcast(clamp_lower), dimensions={}
    clamp_upper = bf16[] constant(448.0)
    clamp_upper_bcast = bf16[8,32,8,128] broadcast(clamp_upper), dimensions={}
    clamp = bf16[8,32,8,128] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
    ROOT convert = f8e4m3fn[8,32,8,128] convert(clamp)
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveQuantizerTest, ConvertAllGather) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = f8e4m3fn[8,4,8,128] parameter(0)
    convert = bf16[8,4,8,128] convert(param)
    ROOT all-gather = bf16[8,32,8,128] all-gather(convert), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Convert(op::AllGather(op::Parameter())));
  const HloInstruction* all_gather =
      module->entry_computation()->root_instruction()->operand(0);
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, ConvertAllGatherUnary) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = f8e4m3fn[8,4,8,128] parameter(0)
    convert = bf16[8,4,8,128] convert(param)
    reshape = bf16[8,4,1024] reshape(convert)
    slice = bf16[8,4,512] slice(reshape), slice={[0:8], [0:4], [256:768]}
    ROOT all-gather = bf16[8,32,512] all-gather(slice), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Convert(op::AllGather(op::Slice(op::Reshape(op::Parameter())))));
  const HloInstruction* all_gather =
      module->entry_computation()->root_instruction()->operand(0);
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, DequantizeAllGather) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = f8e4m3fn[8,4,8,128] parameter(0)
    convert = bf16[8,4,8,128] convert(param)
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,4,8,128] broadcast(scale), dimensions={}
    multiply = bf16[8,4,8,128] multiply(convert, scale_bcast)
    ROOT all-gather = bf16[8,32,8,128] all-gather(multiply), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Multiply(op::Convert(op::AllGather(op::Parameter())),
                           op::Broadcast()));
  const HloInstruction* all_gather =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, DequantizeAllToAll) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = f8e4m3fn[8,32,8,128] parameter(0)
    convert = bf16[8,32,8,128] convert(param)
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,32,8,128] broadcast(scale), dimensions={}
    multiply = bf16[8,32,8,128] multiply(convert, scale_bcast)
    ROOT all-to-all = bf16[8,32,8,128] all-to-all(multiply), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Multiply(op::Convert(op::AllToAll(op::Parameter())),
                           op::Broadcast()));
  const HloInstruction* all_to_all =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(all_to_all->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, DequantizeCollectiveBroadcast) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = f8e4m3fn[8,32,8,128] parameter(0)
    convert = bf16[8,32,8,128] convert(param)
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,32,8,128] broadcast(scale), dimensions={}
    multiply = bf16[8,32,8,128] multiply(convert, scale_bcast)
    ROOT collective-broadcast = bf16[8,32,8,128] collective-broadcast(multiply), replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Multiply(op::Convert(op::CollectiveBroadcast(op::Parameter())),
                   op::Broadcast()));
  const HloInstruction* collective_broadcast =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(collective_broadcast->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, DequantizeCollectivePermute) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = f8e4m3fn[8,32,8,128] parameter(0)
    convert = bf16[8,32,8,128] convert(param)
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,32,8,128] broadcast(scale), dimensions={}
    multiply = bf16[8,32,8,128] multiply(convert, scale_bcast)
    ROOT collective-permute = bf16[8,32,8,128] collective-permute(multiply), source_target_pairs={{0,1},{2,3},{4,5},{6,7}}, channel_id=1
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Multiply(op::Convert(op::CollectivePermute(op::Parameter())),
                           op::Broadcast()));
  const HloInstruction* collective_permute =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(collective_permute->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, DequantizeAllGatherUnary) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  ENTRY entry {
    param = f8e4m3fn[8,4,8,128] parameter(0)
    convert = bf16[8,4,8,128] convert(param)
    scale = bf16[] parameter(1), sharding={replicated}
    scale_bcast = bf16[8,4,8,128] broadcast(scale), dimensions={}
    multiply = bf16[8,4,8,128] multiply(convert, scale_bcast)
    reshape = bf16[8,4,1024] reshape(multiply)
    slice = bf16[8,4,512] slice(reshape), slice={[0:8], [0:4], [256:768]}
    ROOT all-gather = bf16[8,32,512] all-gather(slice), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, use_global_device_ids=true
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Multiply(
          op::Convert(op::AllGather(op::Slice(op::Reshape(op::Parameter())))),
          op::Broadcast()));
  HloInstruction* all_gather = module->entry_computation()
                                   ->root_instruction()
                                   ->mutable_operand(0)
                                   ->mutable_operand(0);
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, DequantizeAllGatherPartialReplication) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  ENTRY entry {
    param = f8e4m3fn[8,4,8,128] parameter(0)
    convert = bf16[8,4,8,128] convert(param)
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] all-reduce(scalar_scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=1, use_global_device_ids=true
    scale_bcast = bf16[8,4,8,128] broadcast(all_reduced_scale), dimensions={}
    multiply = bf16[8,4,8,128] multiply(convert, scale_bcast)
    ROOT all-gather = bf16[8,16,8,128] all-gather(multiply), dimensions={1}, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=2, use_global_device_ids=true
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Multiply(op::Convert(op::AllGather(op::Parameter())),
                           op::Broadcast()));
  const HloInstruction* all_gather =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest, DequantizeAllToAllPartialReplication) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  ENTRY entry {
    param = f8e4m3fn[8,32,8,128] parameter(0)
    convert = bf16[8,32,8,128] convert(param)
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] all-reduce(scalar_scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=1, use_global_device_ids=true
    scale_bcast = bf16[8,32,8,128] broadcast(all_reduced_scale), dimensions={}
    multiply = bf16[8,32,8,128] multiply(convert, scale_bcast)
    ROOT all-to-all = bf16[8,32,8,128] all-to-all(multiply), dimensions={1}, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=2
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Multiply(op::Convert(op::AllToAll(op::Parameter())),
                           op::Broadcast()));
  const HloInstruction* all_gather =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

TEST_F(CollectiveQuantizerTest,
       DequantizeAllToAllPartialReplicationSeparateComputation) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  all_reduce {
    scale = bf16[] parameter(0)
    ROOT all_reduced_scale = bf16[] all-reduce(scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=1, use_global_device_ids=true
  }

  ENTRY entry {
    param = f8e4m3fn[8,32,8,128] parameter(0)
    convert = bf16[8,32,8,128] convert(param)
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] call(scalar_scale), to_apply=all_reduce
    scale_bcast = bf16[8,32,8,128] broadcast(all_reduced_scale), dimensions={}
    multiply = bf16[8,32,8,128] multiply(convert, scale_bcast)
    ROOT all-to-all = bf16[8,32,8,128] all-to-all(multiply), dimensions={1}, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=2
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Multiply(op::Convert(op::AllToAll(op::Parameter())),
                           op::Broadcast()));
  const HloInstruction* all_gather =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(all_gather->shape().element_type(), F8E4M3FN);
}

// Expecting no change as the all-reduced scale is not replicated identically to
// the all-gather.
TEST_F(CollectiveQuantizerTest,
       DequantizeAllGatherPartialReplicationGroupMismatch) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  ENTRY entry {
    param = f8e4m3fn[8,4,8,128] parameter(0)
    convert = bf16[8,4,8,128] convert(param)
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] all-reduce(scalar_scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=1, use_global_device_ids=true
    scale_bcast = bf16[8,4,8,128] broadcast(all_reduced_scale), dimensions={}
    multiply = bf16[8,4,8,128] multiply(convert, scale_bcast)
    ROOT all-gather = bf16[8,32,8,128] all-gather(multiply), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=2, use_global_device_ids=true
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

// Expecting no change as the all-reduced scale is not replicated identically to
// the all-gather.
TEST_F(CollectiveQuantizerTest,
       DequantizeAllToAllPartialReplicationGroupMismatchSeparateComputation) {
  absl::string_view hlo_string = R"(
  HloModule module, num_partitions=8
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

  all_reduce {
    scale = bf16[] parameter(0)
    ROOT all_reduced_scale = bf16[] all-reduce(scale), to_apply=max, replica_groups={{0,1,2,3},{4,5,6,7}}, channel_id=1, use_global_device_ids=true
  }

  ENTRY entry {
    param = f8e4m3fn[8,32,8,128] parameter(0)
    convert = bf16[8,32,8,128] convert(param)
    scale = bf16[1] parameter(1), sharding={devices=[8]<=[8]}
    scalar_scale = bf16[] reshape(scale)
    all_reduced_scale = bf16[] call(scalar_scale), to_apply=all_reduce
    scale_bcast = bf16[8,32,8,128] broadcast(all_reduced_scale), dimensions={}
    multiply = bf16[8,32,8,128] multiply(convert, scale_bcast)
    ROOT all-to-all = bf16[8,32,8,128] all-to-all(multiply), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=2
    }
  )";

  HloModuleConfig config;
  config.set_num_partitions(8);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string, config));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunCollectiveQuantizer(module.get()));
  EXPECT_FALSE(changed);
}

}  // namespace
}  // namespace xla
