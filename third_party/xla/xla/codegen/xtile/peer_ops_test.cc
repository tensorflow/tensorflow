/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/codegen/xtile/peer_ops.h"

#include <cstdint>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

using ::testing::ElementsAre;

TEST(PeerOpsTest, IdentifiesAllToAllCustomCalls) {
  std::unique_ptr<HloInstruction> param = HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 8}), "p");
  std::unique_ptr<HloInstruction> a2a = HloInstruction::CreateCustomCall(
      param->shape(), {param.get()}, kXTileAllToAllCustomCallTarget, "");
  std::unique_ptr<HloInstruction> other = HloInstruction::CreateCustomCall(
      param->shape(), {param.get()}, "other", "");
  EXPECT_TRUE(IsXTileAllToAll(a2a.get()));
  EXPECT_FALSE(IsXTileAllToAll(other.get()));
  EXPECT_FALSE(IsXTileAllToAll(param.get()));
  EXPECT_FALSE(IsXTileAllToAll(nullptr));
}

TEST(PeerOpsTest, RoundTripsAllToAllConfig) {
  std::unique_ptr<HloInstruction> param = HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 8}), "p");
  std::unique_ptr<HloInstruction> a2a = HloInstruction::CreateCustomCall(
      param->shape(), {param.get()}, kXTileAllToAllCustomCallTarget, "");
  // An empty config has no group mode, so readers can reject it.
  ASSERT_OK_AND_ASSIGN(AllToAllConfig empty,
                       a2a->backend_config<AllToAllConfig>());
  EXPECT_FALSE(empty.has_group_mode());

  AllToAllConfig config;
  for (const auto& ids : {std::vector<int64_t>{0, 2}, {1, 3}}) {
    config.mutable_device_list()
        ->add_replica_groups()
        ->mutable_replica_ids()
        ->Add(ids.begin(), ids.end());
  }
  config.set_group_mode(COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID);
  ASSERT_OK(a2a->set_backend_config(config));
  ASSERT_OK_AND_ASSIGN(AllToAllConfig parsed,
                       a2a->backend_config<AllToAllConfig>());
  ASSERT_EQ(parsed.device_list().replica_groups_size(), 2);
  EXPECT_THAT(parsed.device_list().replica_groups(0).replica_ids(),
              ElementsAre(0, 2));
  EXPECT_THAT(parsed.device_list().replica_groups(1).replica_ids(),
              ElementsAre(1, 3));
  ASSERT_TRUE(parsed.has_group_mode());
  EXPECT_EQ(parsed.group_mode(), COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID);
}

}  // namespace
}  // namespace xla::xtile
