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

#include "xla/python/pjrt_ifrt/xla_sharding_spec.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/hash/hash_testing.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "xla/array.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/device_test_util.h"
#include "xla/python/ifrt/index.h"
#include "xla/python/ifrt/index_domain.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding_spec.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace ifrt {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::SizeIs;

class HloShardingSpecTest : public testing::Test {
 public:
  HloShardingSpecTest()
      : fixture_(test_util::DeviceTestParam{/*num_devices=*/6,
                                            /*num_addressable_devices=*/4}) {}

  DeviceListRef GetDevices(absl::Span<const int> device_indices) {
    return fixture_.GetDevices(device_indices);
  }

 private:
  test_util::DeviceTestFixture fixture_;
};

TEST_F(HloShardingSpecTest, CreateWithInvalidNumShards) {
  const xla::HloSharding replicated = xla::HloSharding::Replicate();
  EXPECT_THAT(HloShardingSpec::CreateIfValid(/*num_shards=*/0, replicated),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_THAT(HloShardingSpec::CreateIfValid(/*num_shards=*/-1, replicated),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_DEATH((void)HloShardingSpec::Create(/*num_shards=*/0, replicated),
               "requires at least 1 shard");

  const xla::HloSharding xla_hlo_sharding = xla::HloSharding::IotaTile({2, 3});
  EXPECT_THAT(
      HloShardingSpec::CreateIfValid(/*num_shards=*/5, xla_hlo_sharding),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("`num_shards` and `xla_hlo_sharding`'s `num_devices` "
                         "does not match")));
  EXPECT_DEATH(
      HloShardingSpec::Create(/*num_shards=*/5, xla_hlo_sharding),
      "`num_shards` and `xla_hlo_sharding`'s `num_devices` does not match");
}

TEST_F(HloShardingSpecTest, CreateIfValidRejectsInvalidHloSharding) {
  EXPECT_THAT(HloShardingSpec::CreateIfValid(
                  /*num_shards=*/2,
                  xla::HloSharding::Tile(xla::Array<int64_t>({2}, {1, 0}))),
              IsOk());

  EXPECT_THAT(HloShardingSpec::CreateIfValid(
                  /*num_shards=*/2,
                  xla::HloSharding::Tile(xla::Array<int64_t>({2}, {0, 2}))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("device 2 must be in [0, 2)")));

  EXPECT_THAT(HloShardingSpec::CreateIfValid(
                  /*num_shards=*/2,
                  xla::HloSharding::FlatTuple({xla::HloSharding::Manual(),
                                               xla::HloSharding::Manual()})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support tuple sharding")));
  EXPECT_THAT(HloShardingSpec::CreateIfValid(
                  /*num_shards=*/2, xla::HloSharding::FlatTuple(
                                        {xla::HloSharding::Replicate(),
                                         xla::HloSharding::IotaTile({2})})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support tuple sharding")));
  EXPECT_THAT(HloShardingSpec::CreateIfValid(/*num_shards=*/2,
                                             xla::HloSharding::Unknown()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support unknown sharding")));
  xla::HloSharding shard_group = xla::HloSharding::Replicate();
  shard_group.SetShardGroup(xla::HloSharding::ShardAs(/*shard_group_id=*/0));
  EXPECT_THAT(HloShardingSpec::CreateIfValid(/*num_shards=*/2, shard_group),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support shard-group sharding")));
  xla::HloSharding negative_shard_as = xla::HloSharding::Replicate();
  negative_shard_as.SetShardGroup(
      xla::HloSharding::ShardAs(/*shard_group_id=*/-1));
  EXPECT_THAT(
      HloShardingSpec::CreateIfValid(/*num_shards=*/2, negative_shard_as),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not support shard-group sharding")));
  xla::HloSharding negative_shard_like = xla::HloSharding::Replicate();
  negative_shard_like.SetShardGroup(
      xla::HloSharding::ShardLike(/*shard_group_id=*/-1));
  EXPECT_THAT(
      HloShardingSpec::CreateIfValid(/*num_shards=*/2, negative_shard_like),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not support shard-group sharding")));
  EXPECT_THAT(HloShardingSpec::CreateIfValid(
                  /*num_shards=*/2, xla::HloSharding::ToV3Sharding(
                                        xla::HloSharding::Replicate())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_THAT(HloShardingSpec::CreateIfValid(
                  /*num_shards=*/4,
                  xla::HloSharding::ToV3Sharding(xla::HloSharding::PartialTile(
                      xla::TileAssignment({2, 1, 2})))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  const xla::Mesh mesh_2(/*axes_sizes=*/{2}, /*axes_names=*/{"x"});
  EXPECT_THAT(
      HloShardingSpec::CreateIfValid(
          /*num_shards=*/2, xla::HloSharding(xla::NamedSharding(mesh_2))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_THAT(HloShardingSpec::CreateIfValid(
                  /*num_shards=*/1,
                  xla::HloSharding(xla::NamedSharding(xla::Mesh(-1)))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  xla::HloSharding v3_with_shard_group =
      xla::HloSharding::ToV3Sharding(xla::HloSharding::Replicate());
  v3_with_shard_group.SetShardGroup(
      xla::HloSharding::ShardAs(/*shard_group_id=*/0));
  EXPECT_THAT(
      HloShardingSpec::CreateIfValid(/*num_shards=*/2, v3_with_shard_group),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_DEATH((void)HloShardingSpec::Create(
                   /*num_shards=*/2, xla::HloSharding::ToV3Sharding(
                                         xla::HloSharding::Replicate())),
               "does not support XLA HloShardingV3");
  EXPECT_DEATH((void)HloShardingSpec::Create(/*num_shards=*/2,
                                             xla::HloSharding::Unknown()),
               "does not support unknown sharding");
}

TEST_F(HloShardingSpecTest, CreateValidatesSingleDeviceIds) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloShardingSpec> portable_single_device,
      HloShardingSpec::CreateIfValid(
          /*num_shards=*/1, xla::HloSharding::SingleDevice(/*device_id=*/5)));
  EXPECT_TRUE(portable_single_device->IsFullyReplicated());

  EXPECT_THAT(
      HloShardingSpec::CreateIfValid(
          /*num_shards=*/2, xla::HloSharding::SingleDevice(/*device_id=*/-1)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("SingleDevice index -1 must be non-negative")));
}

TEST_F(HloShardingSpecTest, IsFullyReplicated) {
  int num_shards = 6;
  {
    // Fully replicated HloSharding is fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::Replicate();
    std::shared_ptr<const HloShardingSpec> spec =
        HloShardingSpec::Create(num_shards, xla_hlo_sharding);
    EXPECT_TRUE(spec->IsFullyReplicated());
  }
  {
    // Single-tile HloSharding is fully replicated.
    int num_shards = 1;
    auto xla_hlo_sharding = xla::HloSharding::IotaTile({1, 1});
    std::shared_ptr<const HloShardingSpec> spec =
        HloShardingSpec::Create(num_shards, xla_hlo_sharding);
    EXPECT_TRUE(spec->IsFullyReplicated());
  }
  {
    // Multi-tile HloSharding with last_dim_replicate where all replices are on
    // the last tile dimension is fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::PartialTile(
        xla::TileAssignment(xla::IotaTileAssignment::Create({1, 6})));
    std::shared_ptr<const HloShardingSpec> spec =
        HloShardingSpec::Create(num_shards, xla_hlo_sharding);
    EXPECT_TRUE(spec->IsFullyReplicated());
  }
  {
    // Multi-tile HloSharding with last_dim_replicate where not all replices are
    // on the last tile dimension is not fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::PartialTile(
        xla::TileAssignment(xla::IotaTileAssignment::Create({2, 3})));
    std::shared_ptr<const HloShardingSpec> spec =
        HloShardingSpec::Create(num_shards, xla_hlo_sharding);
    EXPECT_FALSE(spec->IsFullyReplicated());
  }
  {
    // Multi-tile HloSharding with no last_dim_replicate is not fully
    // replicated.
    auto xla_hlo_sharding = xla::HloSharding::IotaTile({1, 6});
    std::shared_ptr<const HloShardingSpec> spec =
        HloShardingSpec::Create(num_shards, xla_hlo_sharding);
    EXPECT_FALSE(spec->IsFullyReplicated());
  }
  {
    // Maximal HloSharding with a single device is fully replicated.
    int num_shards = 1;
    auto xla_hlo_sharding = xla::HloSharding::SingleDevice(/*device_id=*/0);
    std::shared_ptr<const HloShardingSpec> spec =
        HloShardingSpec::Create(num_shards, xla_hlo_sharding);
    EXPECT_TRUE(spec->IsFullyReplicated());
  }
  {
    // Maximal HloSharding with more than one device is not fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::SingleDevice(/*device_id=*/0);
    std::shared_ptr<const HloShardingSpec> spec =
        HloShardingSpec::Create(num_shards, xla_hlo_sharding);
    EXPECT_FALSE(spec->IsFullyReplicated());
  }
  {
    // Manual HloSharding is not fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::Manual();
    std::shared_ptr<const HloShardingSpec> spec =
        HloShardingSpec::Create(num_shards, xla_hlo_sharding);
    EXPECT_FALSE(spec->IsFullyReplicated());
  }
}

TEST_F(HloShardingSpecTest, GetShardShape) {
  int num_shards = 6;
  auto xla_hlo_sharding = xla::HloSharding::IotaTile({2, 3});
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);
  EXPECT_THAT(spec->GetShardShape(Shape({6, 6})),
              absl_testing::IsOkAndHolds(Shape({3, 2})));
  EXPECT_THAT(spec->GetShardShape(Shape({6, 6, 6})),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("Numbers of dimensions don't match. From "
                            "Shape [6,6,6] vs from HloSharding "
                            "{devices=[2,3]<=[6]}")));
}

TEST_F(HloShardingSpecTest, HasSamePartitioning) {
  int num_shards0 = 6;
  auto xla_hlo_sharding0 = xla::HloSharding::IotaTile({2, 3});
  std::shared_ptr<const HloShardingSpec> spec0 =
      HloShardingSpec::Create(num_shards0, xla_hlo_sharding0);

  EXPECT_TRUE(spec0->HasSamePartitioning(*spec0));
  {
    // Different number of shards.
    int num_shards1 = 3;
    auto xla_hlo_sharding1 = xla::HloSharding::IotaTile({3, 1});
    std::shared_ptr<const HloShardingSpec> spec1 =
        HloShardingSpec::Create(num_shards1, xla_hlo_sharding1);
    EXPECT_FALSE(spec0->HasSamePartitioning(*spec1));
  }
  // Different HloSharding.
  {
    auto xla_hlo_sharding1 = xla::HloSharding::IotaTile({3, 2});
    std::shared_ptr<const HloShardingSpec> spec1 =
        HloShardingSpec::Create(num_shards0, xla_hlo_sharding1);
    EXPECT_FALSE(spec0->HasSamePartitioning(*spec1));
  }

  // Replicated sharding with different numbers of devices.
  {
    int num_shards1 = 3;
    std::shared_ptr<const HloShardingSpec> spec0 =
        HloShardingSpec::Create(num_shards0, xla::HloSharding::Replicate());
    std::shared_ptr<const HloShardingSpec> spec1 =
        HloShardingSpec::Create(num_shards1, xla::HloSharding::Replicate());
    EXPECT_FALSE(spec0->HasSamePartitioning(*spec1));
  }
}

TEST_F(HloShardingSpecTest, IndexDomainsWithReplication) {
  int num_shards = 6;
  // Fully replicated.
  auto xla_hlo_sharding = xla::HloSharding::Replicate();
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  ASSERT_OK_AND_ASSIGN(auto index_domains, spec->IndexDomains(shape));
  EXPECT_THAT(
      index_domains,
      ElementsAre(IndexDomain(shape), IndexDomain(shape), IndexDomain(shape),
                  IndexDomain(shape), IndexDomain(shape), IndexDomain(shape)));
  EXPECT_THAT(
      index_domains,
      ElementsAreArray(TEST_HloShardingSpecIndexDomainsSlowPath(*spec, shape)));
}

TEST_F(HloShardingSpecTest, UniqueIndexDomainsWithReplication) {
  int num_shards = 6;
  // Fully replicated.
  auto xla_hlo_sharding = xla::HloSharding::Replicate();
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  EXPECT_THAT(spec->UniqueIndexDomains(shape),
              absl_testing::IsOkAndHolds(ElementsAre(FieldsAre(
                  IndexDomain(shape), ElementsAre(0, 1, 2, 3, 4, 5)))));
  EXPECT_THAT(spec->ShardToUniqueIndexDomainIndex(),
              absl_testing::IsOkAndHolds(ElementsAre(0, 0, 0, 0, 0, 0)));
}

TEST_F(HloShardingSpecTest, DisassembleWithReplication) {
  int num_shards = 6;
  // Fully replicated.
  auto xla_hlo_sharding = xla::HloSharding::Replicate();
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  ASSERT_OK_AND_ASSIGN(auto disassembled, spec->Disassemble(shape));
  ASSERT_THAT(disassembled, SizeIs(6));
  for (int i = 0; i < 6; ++i) {
    const auto& [shape, sharding] = disassembled[i];
    EXPECT_EQ(shape, Shape({10, 20}));
    EXPECT_EQ(*sharding, *SingleDeviceShardingSpec::Create());
  }
}

TEST_F(HloShardingSpecTest, IndexDomainsWithTile) {
  int num_shards = 6;
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({12, 20});
  ASSERT_OK_AND_ASSIGN(auto index_domains, spec->IndexDomains(shape));
  EXPECT_THAT(index_domains,
              ElementsAre(IndexDomain(Index({0, 0}), Shape({2, 20})),
                          IndexDomain(Index({2, 0}), Shape({2, 20})),
                          IndexDomain(Index({4, 0}), Shape({2, 20})),
                          IndexDomain(Index({6, 0}), Shape({2, 20})),
                          IndexDomain(Index({8, 0}), Shape({2, 20})),
                          IndexDomain(Index({10, 0}), Shape({2, 20}))));
  EXPECT_THAT(
      index_domains,
      ElementsAreArray(TEST_HloShardingSpecIndexDomainsSlowPath(*spec, shape)));
}

TEST_F(HloShardingSpecTest, UniqueIndexDomainsWithTile) {
  int num_shards = 6;
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({12, 20});
  EXPECT_THAT(
      spec->UniqueIndexDomains(shape),
      absl_testing::IsOkAndHolds(ElementsAre(
          FieldsAre(IndexDomain(Index({0, 0}), Shape({2, 20})), ElementsAre(0)),
          FieldsAre(IndexDomain(Index({2, 0}), Shape({2, 20})), ElementsAre(1)),
          FieldsAre(IndexDomain(Index({4, 0}), Shape({2, 20})), ElementsAre(2)),
          FieldsAre(IndexDomain(Index({6, 0}), Shape({2, 20})), ElementsAre(3)),
          FieldsAre(IndexDomain(Index({8, 0}), Shape({2, 20})), ElementsAre(4)),
          FieldsAre(IndexDomain(Index({10, 0}), Shape({2, 20})),
                    ElementsAre(5)))));
  EXPECT_THAT(spec->ShardToUniqueIndexDomainIndex(),
              absl_testing::IsOkAndHolds(ElementsAre(0, 1, 2, 3, 4, 5)));
}

TEST_F(HloShardingSpecTest, DisassembleWithTile) {
  int num_shards = 6;
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({12, 20});
  ASSERT_OK_AND_ASSIGN(auto disassembled, spec->Disassemble(shape));
  ASSERT_THAT(disassembled, SizeIs(6));
  for (int i = 0; i < 6; ++i) {
    const auto& [shape, sharding] = disassembled[i];
    EXPECT_EQ(shape, Shape({2, 20}));
    EXPECT_EQ(*sharding, *SingleDeviceShardingSpec::Create());
  }
}

TEST_F(HloShardingSpecTest, IndexDomainsWithUnevenTile) {
  int num_shards = 6;
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({11, 20});
  ASSERT_OK_AND_ASSIGN(auto index_domains, spec->IndexDomains(shape));
  EXPECT_THAT(index_domains,
              ElementsAre(IndexDomain(Index({0, 0}), Shape({2, 20})),
                          IndexDomain(Index({2, 0}), Shape({2, 20})),
                          IndexDomain(Index({4, 0}), Shape({2, 20})),
                          IndexDomain(Index({6, 0}), Shape({2, 20})),
                          IndexDomain(Index({8, 0}), Shape({2, 20})),
                          IndexDomain(Index({10, 0}), Shape({1, 20}))));
  EXPECT_THAT(
      index_domains,
      ElementsAreArray(TEST_HloShardingSpecIndexDomainsSlowPath(*spec, shape)));
}

TEST_F(HloShardingSpecTest, UniqueIndexDomainsWithUnevenTile) {
  int num_shards = 6;
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({11, 20});
  EXPECT_THAT(
      spec->UniqueIndexDomains(shape),
      absl_testing::IsOkAndHolds(ElementsAre(
          FieldsAre(IndexDomain(Index({0, 0}), Shape({2, 20})), ElementsAre(0)),
          FieldsAre(IndexDomain(Index({2, 0}), Shape({2, 20})), ElementsAre(1)),
          FieldsAre(IndexDomain(Index({4, 0}), Shape({2, 20})), ElementsAre(2)),
          FieldsAre(IndexDomain(Index({6, 0}), Shape({2, 20})), ElementsAre(3)),
          FieldsAre(IndexDomain(Index({8, 0}), Shape({2, 20})), ElementsAre(4)),
          FieldsAre(IndexDomain(Index({10, 0}), Shape({1, 20})),
                    ElementsAre(5)))));
  EXPECT_THAT(spec->ShardToUniqueIndexDomainIndex(),
              absl_testing::IsOkAndHolds(ElementsAre(0, 1, 2, 3, 4, 5)));
}

TEST_F(HloShardingSpecTest, DisassembleWithUnevenTile) {
  int num_shards = 6;
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({11, 20});
  ASSERT_OK_AND_ASSIGN(auto disassembled, spec->Disassemble(shape));
  ASSERT_THAT(disassembled, SizeIs(6));
  for (int i = 0; i < 6; ++i) {
    const auto& [shape, sharding] = disassembled[i];
    if (i < 5) {
      EXPECT_EQ(shape, Shape({2, 20}));
    } else {
      EXPECT_EQ(shape, Shape({1, 20}));
    }
    EXPECT_EQ(*sharding, *SingleDeviceShardingSpec::Create());
  }
}

TEST_F(HloShardingSpecTest, IndexDomainsWithPartialTile) {
  int num_shards = 6;
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated by 3 times.
  auto xla_hlo_sharding =
      xla::HloSharding::PartialTile(xla::TileAssignment({2, 1, 3}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  ASSERT_OK_AND_ASSIGN(auto index_domains, spec->IndexDomains(shape));
  EXPECT_THAT(index_domains,
              ElementsAre(IndexDomain(Index({0, 0}), Shape({5, 20})),
                          IndexDomain(Index({0, 0}), Shape({5, 20})),
                          IndexDomain(Index({0, 0}), Shape({5, 20})),
                          IndexDomain(Index({5, 0}), Shape({5, 20})),
                          IndexDomain(Index({5, 0}), Shape({5, 20})),
                          IndexDomain(Index({5, 0}), Shape({5, 20}))));
  EXPECT_THAT(
      index_domains,
      ElementsAreArray(TEST_HloShardingSpecIndexDomainsSlowPath(*spec, shape)));
}

TEST_F(HloShardingSpecTest, UniqueIndexDomainsWithPartialTile) {
  int num_shards = 6;
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated by 3 times.
  auto xla_hlo_sharding =
      xla::HloSharding::PartialTile(xla::TileAssignment({2, 1, 3}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  EXPECT_THAT(spec->UniqueIndexDomains(shape),
              absl_testing::IsOkAndHolds(ElementsAre(
                  FieldsAre(IndexDomain(Index({0, 0}), Shape({5, 20})),
                            ElementsAre(0, 1, 2)),
                  FieldsAre(IndexDomain(Index({5, 0}), Shape({5, 20})),
                            ElementsAre(3, 4, 5)))));
  EXPECT_THAT(spec->ShardToUniqueIndexDomainIndex(),
              absl_testing::IsOkAndHolds(ElementsAre(0, 0, 0, 1, 1, 1)));
}

TEST_F(HloShardingSpecTest, UniqueIndexDomainsManualFails) {
  int num_shards = 6;
  auto xla_hlo_sharding = xla::HloSharding::Manual();
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  EXPECT_THAT(
      spec->UniqueIndexDomains(shape),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("Manual sharding does not support UniqueIndexDomains")));
  EXPECT_THAT(
      spec->ShardToUniqueIndexDomainIndex(),
      absl_testing::StatusIs(tsl::error::INVALID_ARGUMENT,
                             HasSubstr("Manual sharding does not support "
                                       "ShardToUniqueIndexDomainIndex")));
}

TEST_F(HloShardingSpecTest, DisassembleWithPartialTile) {
  int num_shards = 6;
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated by 3 times.
  auto xla_hlo_sharding =
      xla::HloSharding::PartialTile(xla::TileAssignment({2, 1, 3}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  ASSERT_OK_AND_ASSIGN(auto disassembled, spec->Disassemble(shape));
  ASSERT_THAT(disassembled, SizeIs(6));
  for (int i = 0; i < 6; ++i) {
    const auto& [shape, sharding] = disassembled[i];
    EXPECT_EQ(shape, Shape({5, 20}));
    EXPECT_EQ(*sharding, *SingleDeviceShardingSpec::Create());
  }
}

TEST_F(HloShardingSpecTest, IndexDomainsWithSubgroupReplicated) {
  int num_shards = 6;
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated by 3 times.
  auto xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::REPLICATED});
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  ASSERT_OK_AND_ASSIGN(auto index_domains, spec->IndexDomains(shape));
  EXPECT_THAT(index_domains,
              ElementsAre(IndexDomain(Index({0, 0}), Shape({5, 20})),
                          IndexDomain(Index({0, 0}), Shape({5, 20})),
                          IndexDomain(Index({0, 0}), Shape({5, 20})),
                          IndexDomain(Index({5, 0}), Shape({5, 20})),
                          IndexDomain(Index({5, 0}), Shape({5, 20})),
                          IndexDomain(Index({5, 0}), Shape({5, 20}))));
  EXPECT_THAT(
      index_domains,
      ElementsAreArray(TEST_HloShardingSpecIndexDomainsSlowPath(*spec, shape)));
}

TEST_F(HloShardingSpecTest, DisassembleWithSubgroupReplicated) {
  int num_shards = 6;
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated by 3 times.
  auto xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::REPLICATED});
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  ASSERT_OK_AND_ASSIGN(auto disassembled, spec->Disassemble(shape));
  ASSERT_THAT(disassembled, SizeIs(6));
  for (int i = 0; i < 6; ++i) {
    const auto& [shape, sharding] = disassembled[i];
    EXPECT_EQ(shape, Shape({5, 20}));
    EXPECT_EQ(*sharding, *SingleDeviceShardingSpec::Create());
  }
}

TEST_F(HloShardingSpecTest, IndexDomainsWithSubgroupMaximalFails) {
  const xla::HloSharding xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::MAXIMAL});
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(/*num_shards=*/6, xla_hlo_sharding);

  EXPECT_THAT(
      spec->IndexDomains(Shape({10, 20})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support IndexDomains")));
  EXPECT_THAT(
      spec->UniqueIndexDomains(Shape({10, 20})),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                    "subgroup) sharding does not support UniqueIndexDomains")));
  EXPECT_THAT(spec->ShardToUniqueIndexDomainIndex(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Non-replicated subgroup (e.g., manual or "
                                 "unreduced subgroup) sharding does not "
                                 "support ShardToUniqueIndexDomainIndex")));
}

TEST_F(HloShardingSpecTest, IndexDomainsWithSubgroupUnreducedFails) {
  const xla::HloSharding xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::UNREDUCED});
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(/*num_shards=*/6, xla_hlo_sharding);

  EXPECT_THAT(
      spec->IndexDomains(Shape({10, 20})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support IndexDomains")));
  EXPECT_THAT(
      spec->UniqueIndexDomains(Shape({10, 20})),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                    "subgroup) sharding does not support UniqueIndexDomains")));
  EXPECT_THAT(spec->ShardToUniqueIndexDomainIndex(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Non-replicated subgroup (e.g., manual or "
                                 "unreduced subgroup) sharding does not "
                                 "support ShardToUniqueIndexDomainIndex")));
}

TEST_F(HloShardingSpecTest, IndexDomainsWithSubgroupManualFails) {
  const xla::HloSharding xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::MANUAL});
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(/*num_shards=*/6, xla_hlo_sharding);

  EXPECT_THAT(
      spec->IndexDomains(Shape({10, 20})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support IndexDomains")));
  EXPECT_THAT(
      spec->UniqueIndexDomains(Shape({10, 20})),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                    "subgroup) sharding does not support UniqueIndexDomains")));
  EXPECT_THAT(spec->ShardToUniqueIndexDomainIndex(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Non-replicated subgroup (e.g., manual or "
                                 "unreduced subgroup) sharding does not "
                                 "support ShardToUniqueIndexDomainIndex")));
}

TEST_F(HloShardingSpecTest,
       IndexDomainsWithSubgroupRejectsMismatchingShapeRank) {
  std::shared_ptr<const HloShardingSpec> spec = HloShardingSpec::Create(
      /*num_shards=*/6,
      xla::HloSharding::Subgroup(xla::TileAssignment({2, 1, 3}),
                                 {xla::OpSharding::REPLICATED}));
  EXPECT_THAT(
      spec->IndexDomains(Shape({10})),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("shape must have 2 dimensions, but has 1 dimensions")));
}

TEST_F(HloShardingSpecTest, DisassembleWithSubgroupMaximalSlowPath) {
  int num_shards = 6;
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // maximal-replicated by 3 times, device#0 in each replication is maximal.
  auto xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::MAXIMAL});
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  ASSERT_OK_AND_ASSIGN(auto disassembled, spec->Disassemble(shape));
  ASSERT_THAT(disassembled, SizeIs(6));
  for (int i = 0; i < 6; ++i) {
    const auto& [shape, sharding] = disassembled[i];
    EXPECT_EQ(shape, Shape({5, 20}));
    EXPECT_EQ(*sharding, *SingleDeviceShardingSpec::Create());
  }
}

TEST_F(HloShardingSpecTest, DisassembleWithUnevenSubgroupUnreduced) {
  const xla::HloSharding xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::UNREDUCED});
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(/*num_shards=*/6, xla_hlo_sharding);

  ASSERT_OK_AND_ASSIGN(
      (std::vector<std::pair<Shape, ShardingSpecRef>> disassembled),
      spec->Disassemble(Shape({9, 20})));
  ASSERT_THAT(disassembled, SizeIs(6));
  EXPECT_EQ(disassembled[0].first, Shape({5, 20}));
  EXPECT_EQ(disassembled[1].first, Shape({5, 20}));
  EXPECT_EQ(disassembled[2].first, Shape({5, 20}));
  EXPECT_EQ(disassembled[3].first, Shape({4, 20}));
  EXPECT_EQ(disassembled[4].first, Shape({4, 20}));
  EXPECT_EQ(disassembled[5].first, Shape({4, 20}));
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(*disassembled[i].second, *SingleDeviceShardingSpec::Create());
  }
}

TEST_F(HloShardingSpecTest, IndexDomainsWithTileTranspose) {
  int num_shards = 4;
  auto xla_hlo_sharding =
      xla::HloSharding::IotaTile(/*tile_assignment_dims=*/{2, 2},
                                 /*reshape_dims=*/{2, 2},
                                 /*transpose_perm=*/{1, 0});
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);
  Shape shape({4, 4});
  ASSERT_OK_AND_ASSIGN(auto index_domains, spec->IndexDomains(shape));
  EXPECT_THAT(
      index_domains,
      ElementsAreArray(TEST_HloShardingSpecIndexDomainsSlowPath(*spec, shape)));
}

TEST_F(HloShardingSpecTest, IndexDomainsWithUnreduced) {
  int num_shards = 6;
  auto xla_hlo_sharding = xla::HloSharding::Unreduced();
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  EXPECT_THAT(
      spec->IndexDomains(shape).status(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("Unreduced sharding does not support IndexDomains")));
}

TEST_F(HloShardingSpecTest, IndexDomainsWithManual) {
  int num_shards = 6;
  auto xla_hlo_sharding = xla::HloSharding::Manual();
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  EXPECT_THAT(spec->IndexDomains(shape).status(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("Manual sharding does not support IndexDomains")));
}

TEST_F(HloShardingSpecTest, DisassembleWithManual) {
  int num_shards = 6;
  auto xla_hlo_sharding = xla::HloSharding::Manual();
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10, 20});
  ASSERT_OK_AND_ASSIGN(auto disassembled, spec->Disassemble(shape));
  ASSERT_THAT(disassembled, SizeIs(6));
  for (int i = 0; i < 6; ++i) {
    const auto& [shape, sharding] = disassembled[i];
    EXPECT_EQ(shape, Shape({10, 20}));
    EXPECT_EQ(*sharding, *SingleDeviceShardingSpec::Create());
  }
}

TEST_F(HloShardingSpecTest, DisassembleFailsWithMismatchingShapeDimsSize) {
  int num_shards = 2;
  // 2-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({2, 1}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  Shape shape({10});
  EXPECT_THAT(
      spec->Disassemble(shape),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("shape must have 2 dimensions, but has 1 dimensions")));
}

TEST_F(HloShardingSpecTest, DisassembleFailsWithDynamicShape) {
  int num_shards = 2;
  auto xla_hlo_sharding =
      xla::HloSharding::Tile(xla::TileAssignment(absl::Span<const int64_t>{2}));
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(num_shards, xla_hlo_sharding);

  ASSERT_OK_AND_ASSIGN(
      DynamicShape dynamic_shape,
      DynamicShape::Create(Shape({10}), BoundedDynamicShapeTag({true})));
  EXPECT_THAT(
      spec->Disassemble(dynamic_shape),
      absl_testing::StatusIs(tsl::error::INVALID_ARGUMENT,
                             HasSubstr("can only disassemble static shape")));
}

TEST_F(HloShardingSpecTest, Hash) {
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      HloShardingSpec::Create(6, xla::HloSharding::Replicate()),
      HloShardingSpec::Create(1, xla::HloSharding::Replicate()),
      HloShardingSpec::Create(6,
                              xla::HloSharding::SingleDevice(/*device_id=*/0)),
      HloShardingSpec::Create(
          6, xla::HloSharding::PartialTile(
                 xla::TileAssignment(xla::IotaTileAssignment::Create({2, 3})))),
  }));
}

TEST_F(HloShardingSpecTest, ToSharding) {
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({2, 1}));
  ShardingSpecRef spec = HloShardingSpec::Create(2, xla_hlo_sharding);

  ASSERT_OK_AND_ASSIGN(ShardingRef sharding,
                       spec->ToSharding(GetDevices({0, 1}), MemoryKind()));
  EXPECT_EQ(sharding->sharding_spec(), spec);

  EXPECT_THAT(spec->ToSharding(GetDevices({0}), MemoryKind()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Non-shared_ptr instance fallback.
  std::unique_ptr<HloShardingSpec> non_shared_spec =
      HloShardingSpec::Create(2, xla_hlo_sharding);
  ASSERT_OK_AND_ASSIGN(
      ShardingRef non_shared_sharding,
      non_shared_spec->ToSharding(GetDevices({0, 1}), MemoryKind()));
  EXPECT_EQ(*non_shared_sharding->sharding_spec(), *non_shared_spec);
}

}  // namespace
}  // namespace ifrt
}  // namespace xla
