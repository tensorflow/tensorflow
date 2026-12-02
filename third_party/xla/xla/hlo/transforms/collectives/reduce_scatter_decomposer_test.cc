/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/reduce_scatter_decomposer.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace op = xla::testing::opcode_matchers;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

class ReduceScatterDecomposerTest : public HloHardwareIndependentTestBase {
 public:
  enum class PassAction {
    kNoChange,
    kTrivialGroups,
    kTableLookup,
  };
  void RunPass(
      absl::string_view hlo_module, PassAction action,
      CollectiveOpGroupMode mode =
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA,
      int64_t shard_size = 0, int64_t shard_dimension = 0,
      int64_t replica_count = 2,
      std::function<bool(const HloInstruction*)> should_decompose =
          [](const HloInstruction*) { return true; },
      std::optional<std::pair<std::string, std::string>> attribute =
          std::nullopt) {
    const int64_t partition_count = 2;
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(hlo_module, replica_count,
                                                      partition_count));
    ASSERT_OK_AND_ASSIGN(
        bool changed,
        ReduceScatterDecomposer(/*update_layout=*/nullptr,
                                /*should_decompose=*/should_decompose)
            .Run(module.get()));
    if (action == PassAction::kNoChange) {
      ASSERT_FALSE(changed);
      return;
    }
    ASSERT_TRUE(changed);

    Literal multiplier = LiteralUtil::CreateR0<uint32_t>(shard_size);
    ::testing::Matcher<const ::xla::HloInstruction*> id_matcher = [&]() {
      switch (mode) {
        case CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_PARTITION:
          return op::PartitionId();
        case CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA:
          return op::ReplicaId();
        case CollectiveOpGroupMode::
            COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA_AND_PARTITION:
          return op::ReplicaId();
        case CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID: {
          if (replica_count == 1) {
            return op::PartitionId();
          }
          return op::Add(
              op::Multiply(op::ReplicaId(),
                           op::Constant(LiteralUtil::CreateR0<uint32_t>(
                               partition_count))),
              op::PartitionId());
        }
        default:
          LOG(FATAL) << "Unsupported mode: " << static_cast<int>(mode);
      }
    }();
    auto root = module->entry_computation()->root_instruction();
    const Shape& shape = root->shape();

    ::testing::Matcher<const ::xla::HloInstruction*> slice_index = id_matcher;
    if (action == PassAction::kTableLookup) {
      slice_index = op::Reshape(op::DynamicSlice(op::Constant(), id_matcher));
    }
    if (mode == CollectiveOpGroupMode::
                    COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA_AND_PARTITION) {
      slice_index = op::Add(
          op::Multiply(
              slice_index,
              op::Constant(LiteralUtil::CreateR0<uint32_t>(partition_count))),
          op::PartitionId());
    }
    auto zero_matcher = op::Constant(LiteralUtil::Zero(U32));

    std::vector<::testing::Matcher<const ::xla::HloInstruction*>> ds_operands(
        shape.dimensions().size() + 1, zero_matcher);
    if (attribute.has_value()) {
      ds_operands[0] =
          AllOf(op::AllReduce(op::Parameter(0)),
                op::FrontendAttribute(attribute->first, attribute->second));
    } else {
      ds_operands[0] = op::AllReduce(op::Parameter(0));
    }
    ds_operands[shard_dimension + 1] =
        op::Multiply(slice_index, op::Constant(std::move(multiplier)));
    EXPECT_THAT(root, op::DynamicSlice(ds_operands));
  }
};

TEST_F(ReduceScatterDecomposerTest, TrivialReplicaID) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  ROOT rs = f32[4] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={0}, to_apply=sum
}
)";
  RunPass(hlo_string, PassAction::kTrivialGroups,
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA,
          /*shard_size=*/4);
}

TEST_F(ReduceScatterDecomposerTest, TableLookupReplicaId) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  ROOT rs = f32[4] reduce-scatter(p0), replica_groups={{1, 0}}, dimensions={0}, to_apply=sum
}
)";
  RunPass(hlo_string, PassAction::kTableLookup,
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA,
          /*shard_size=*/4);
}

TEST_F(ReduceScatterDecomposerTest, TrivialCrossReplicaAndPartition) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[4, 8] parameter(0)
  // In this mode, the participants are the given replicas across all partitions.
  // Here, we have 2 replicas and 2 partitions, so 4 total shards.
  ROOT rs = f32[4, 2] reduce-scatter(p0), replica_groups={{0, 1}}, channel_id=1, dimensions={1}, to_apply=sum
}
)";
  RunPass(hlo_string, PassAction::kTrivialGroups,
          CollectiveOpGroupMode::
              COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA_AND_PARTITION,
          /*shard_size=*/2, /*shard_dimension=*/1);
}

TEST_F(ReduceScatterDecomposerTest,
       TrivialCrossReplicaAndPartition_SingleReplica) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[4, 8] parameter(0)
  // In this mode, the participants are the given replicas across all partitions.
  // Here, we have 1 replicas and 2 partitions, so 2 total shards.
  ROOT rs = f32[4, 4] reduce-scatter(p0), frontend_attributes={_scheduling_group_id="1"}, replica_groups={{0}}, channel_id=1, dimensions={1}, to_apply=sum
}
)";
  // kCrossPartition here indicates that replica_index * num_partitions +
  // partition_id will be simplified by the pass to just partition_id
  RunPass(
      hlo_string, PassAction::kTrivialGroups,
      CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_PARTITION,
      /*shard_size=*/4, /*shard_dimension=*/1, /*replica_count=*/1,
      /*should_decompose =*/[](const HloInstruction*) { return true; },
      std::make_pair("_scheduling_group_id", "1"));
}

TEST_F(ReduceScatterDecomposerTest, TableLookupFlattenedId) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[4, 8] parameter(0)
  ROOT rs = f32[4, 2] reduce-scatter(p0), replica_groups={{1,0, 3, 2}}, channel_id=1, dimensions={1}, to_apply=sum, use_global_device_ids=true
}
)";
  RunPass(hlo_string, PassAction::kTableLookup,
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID,
          /*shard_size=*/2, /*shard_dimension=*/1);
}

TEST_F(ReduceScatterDecomposerTest, TableLookupFlattenedId_SingleReplica) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[4, 8] parameter(0)
  ROOT rs = f32[4, 4] reduce-scatter(p0), replica_groups={{1, 0}}, channel_id=1, dimensions={1}, to_apply=sum, use_global_device_ids=true
}
)";
  RunPass(hlo_string, PassAction::kTableLookup,
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID,
          /*shard_size=*/4, /*shard_dimension=*/1, /*replica_count=*/1);
}

TEST_F(ReduceScatterDecomposerTest, TrivialFlattenedId_UpdatesLayout) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  ROOT rs = f32[4] reduce-scatter(p0), replica_groups={{0, 1}}, channel_id=1, dimensions={0}, to_apply=sum, use_global_device_ids=true
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(hlo_string, /*replica_count=*/1,
                                                /*num_partitions=*/2));
  int layout_updates = 0;
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      ReduceScatterDecomposer(/*update_layout=*/[&](Shape& shape) {
        shape.mutable_layout()->set_memory_space(1);
        ++layout_updates;
      }).Run(module.get()));
  ASSERT_TRUE(changed);
  EXPECT_EQ(layout_updates, 3);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::DynamicSlice(
                        op::AllReduce(op::Parameter(0)),
                        op::Multiply(
                            op::PartitionId(),
                            op::Constant(LiteralUtil::CreateR0<uint32_t>(4)))));
  EXPECT_EQ(root->operand(1)->shape().layout().memory_space(), 1);
  EXPECT_EQ(root->operand(1)->operand(0)->shape().layout().memory_space(), 1);
  EXPECT_EQ(root->operand(1)->operand(1)->shape().layout().memory_space(), 1);
}

TEST_F(ReduceScatterDecomposerTest, NoChange) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[4, 8] parameter(0)
  ROOT rs = (f32[4, 2], f32[4,2]) reduce-scatter(p0, p0), replica_groups={{1,0, 3, 2}}, channel_id=1, dimensions={1}, to_apply=sum, use_global_device_ids=true
}
)";
  RunPass(hlo_string, PassAction::kNoChange);
}

TEST_F(ReduceScatterDecomposerTest, NoChangeWithShouldDecompose) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[4, 8] parameter(0)
  ROOT rs = f32[4, 4] reduce-scatter(p0), replica_groups={{0,1}, {2,3}}, channel_id=1, dimensions={1}, to_apply=sum, use_global_device_ids=true
}
)";
  RunPass(hlo_string, PassAction::kNoChange,
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA,
          /*shard_size=*/0, /*shard_dimension=*/0,
          /*replica_count=*/2, [](const HloInstruction*) { return false; });
}

TEST_F(ReduceScatterDecomposerTest, AsyncReduceScatterNoChange) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

async_rs {
  p0 = f32[8] parameter(0)
  ROOT rs = f32[4] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={0}, to_apply=sum
}

ENTRY main {
  p = f32[8] parameter(0)
  async-start = ((f32[8]), f32[4], u32[]) async-start(p), calls=async_rs
  ROOT async-done = f32[4] async-done(async-start), calls=async_rs
}
)";
  RunPass(hlo_string, PassAction::kNoChange);
}

TEST_F(ReduceScatterDecomposerTest,
       PreservesMetadataFrontendAttributesAndOriginalValue) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  before = f32[8] negate(p0)
  rs = f32[4] reduce-scatter(p0), replica_groups={{0,1}}, dimensions={0},
    to_apply=sum, control-predecessors={before},
    frontend_attributes={_xla_compute_type="sparse", _scheduling_group_id="1"},
    metadata={op_name="jit(f)/shard_map/MARKER!!!/reduce_scatter" source_file="test.py" source_line=42},
    origin={{"rs"}}
  after = f32[8] negate(p0), control-predecessors={rs}
  ROOT result = (f32[4], f32[8]) tuple(rs, after)
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(hlo_string, /*replica_count=*/2,
                                                /*num_partitions=*/1));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       ReduceScatterDecomposer().Run(module.get()));
  ASSERT_TRUE(changed);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* ds = root->operand(0);
  ASSERT_THAT(ds, op::DynamicSlice(op::AllReduce(op::Parameter(0)), _));
  EXPECT_EQ(ds->metadata().op_name(),
            "jit(f)/shard_map/MARKER!!!/reduce_scatter");
  EXPECT_EQ(ds->metadata().source_file(), "test.py");
  EXPECT_EQ(ds->metadata().source_line(), 42);
  EXPECT_THAT(ds->frontend_attributes().map(), IsEmpty());
  ASSERT_NE(ds->original_value(), nullptr);
  EXPECT_EQ(ds->original_value()->ToString(), R"({"rs"})");

  const HloInstruction* ar = ds->operand(0);
  EXPECT_EQ(ar->metadata().op_name(),
            "jit(f)/shard_map/MARKER!!!/reduce_scatter");
  EXPECT_EQ(ar->metadata().source_file(), "test.py");
  EXPECT_EQ(ar->metadata().source_line(), 42);
  EXPECT_THAT(ar->frontend_attributes().map(),
              UnorderedElementsAre(Pair("_xla_compute_type", "sparse"),
                                   Pair("_scheduling_group_id", "1")));
  EXPECT_EQ(ar->original_value(), nullptr);
  EXPECT_THAT(ar->control_predecessors(),
              ElementsAre(FindInstruction(module.get(), "before")));
  EXPECT_THAT(FindInstruction(module.get(), "after")->control_predecessors(),
              ElementsAre(ds));
}

}  // namespace
}  // namespace xla
