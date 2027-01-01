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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/hash/hash_testing.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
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
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding_spec.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace ifrt {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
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
  EXPECT_THAT(spec->UniqueIndexDomains(shape),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("Manual sharding does not support index domains")));
  EXPECT_THAT(spec->ShardToUniqueIndexDomainIndex(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("Manual sharding does not support index domains")));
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
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      spec->UniqueIndexDomains(Shape({10, 20})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      spec->ShardToUniqueIndexDomainIndex(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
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
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      spec->UniqueIndexDomains(Shape({10, 20})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      spec->ShardToUniqueIndexDomainIndex(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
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
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      spec->UniqueIndexDomains(Shape({10, 20})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      spec->ShardToUniqueIndexDomainIndex(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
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
          HasSubstr("Unreduced sharding does not support index domains")));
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
                  HasSubstr("Manual sharding does not support index domains")));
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

struct ExpectedSlice {
  std::optional<std::vector<int>> shard_indices;
  std::vector<IndexDomain> index_domains;
};

absl::StatusOr<ExpectedSlice> ComputeExpectedSlice(
    const ShardingSpec& spec, const Shape& shape,
    const IndexDomain& index_domain) {
  ABSL_ASSIGN_OR_RETURN(const std::vector<IndexDomain> parent_domains,
                   spec.IndexDomains(shape));
  std::vector<int> shard_indices;
  std::vector<IndexDomain> index_domains;
  for (int i = 0; i < parent_domains.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(const IndexDomain intersection,
                     parent_domains[i].Intersect(index_domain));
    if (intersection.shape().num_elements() == 0) {
      continue;
    }
    shard_indices.push_back(i);
    index_domains.push_back(intersection - index_domain.origin());
  }
  std::optional<std::vector<int>> result_shard_indices;
  if (shard_indices.size() != parent_domains.size()) {
    result_shard_indices = std::move(shard_indices);
  }
  return ExpectedSlice{
      /*shard_indices=*/std::move(result_shard_indices),
      /*index_domains=*/std::move(index_domains),
  };
}

struct SliceTestParam {
  std::string name;
  int num_shards;
  xla::HloSharding hlo_sharding;
  Shape shape;
  IndexDomain index_domain;

  // `std::nullopt` expects a `ConcreteShardingSpec` fallback.
  std::optional<xla::HloSharding> expected_hlo_sharding;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const SliceTestParam& param) {
    sink.Append(param.name);
  }
};

class HloShardingSpecSliceTest : public testing::TestWithParam<SliceTestParam> {
};

TEST_P(HloShardingSpecSliceTest, MatchesIndexDomainIntersection) {
  const SliceTestParam& param = GetParam();
  std::shared_ptr<const HloShardingSpec> spec =
      HloShardingSpec::Create(param.num_shards, param.hlo_sharding);

  ASSERT_OK_AND_ASSIGN(const ShardingSpec::SliceResult result,
                       spec->Slice(param.shape, param.index_domain));
  // Even slices must not materialize the parent iota; check before calling
  // `IndexDomains()`, which lazily materializes it via `EachTile()`.
  if (param.expected_hlo_sharding.has_value() &&
      spec->xla_hlo_sharding().IsTiled() &&
      spec->xla_hlo_sharding().tile_assignment().iota().has_value()) {
    EXPECT_EQ(spec->xla_hlo_sharding().tile_assignment().array_ptr(), nullptr);
  }

  ASSERT_OK_AND_ASSIGN(
      const ExpectedSlice expected,
      ComputeExpectedSlice(*spec, param.shape, param.index_domain));
  EXPECT_EQ(result.shard_indices, expected.shard_indices);
  EXPECT_THAT(result.sharding_spec->IndexDomains(param.index_domain.shape()),
              IsOkAndHolds(ElementsAreArray(expected.index_domains)));

  if (param.expected_hlo_sharding.has_value()) {
    EXPECT_EQ(*result.sharding_spec,
              *HloShardingSpec::Create(
                  static_cast<int>(expected.index_domains.size()),
                  *param.expected_hlo_sharding));
  } else {
    EXPECT_TRUE(isa<ConcreteShardingSpec>(result.sharding_spec.get()));
  }
}

INSTANTIATE_TEST_SUITE_P(
    SliceCases, HloShardingSpecSliceTest,
    testing::Values(
        SliceTestParam{
            /*name=*/"Replicated",
            /*num_shards=*/4,
            /*hlo_sharding=*/xla::HloSharding::Replicate(),
            /*shape=*/Shape({10, 20}),
            /*index_domain=*/IndexDomain(Index({2, 4}), Shape({3, 8})),
            /*expected_hlo_sharding=*/xla::HloSharding::Replicate(),
        },
        SliceTestParam{
            /*name=*/"SingleDeviceScalar",
            /*num_shards=*/1,
            /*hlo_sharding=*/xla::HloSharding::SingleDevice(0),
            /*shape=*/Shape({}),
            /*index_domain=*/IndexDomain(Shape({})),
            /*expected_hlo_sharding=*/xla::HloSharding::SingleDevice(0),
        },
        SliceTestParam{
            /*name=*/"AllShardsUnshardedDim",
            /*num_shards=*/8,
            /*hlo_sharding=*/
            xla::HloSharding::IotaTile({1, 2, 4}, {4, 2}, {1, 0}),
            /*shape=*/Shape({100, 4, 8}),
            /*index_domain=*/IndexDomain(Index({42, 0, 0}), Shape({1, 4, 8})),
            /*expected_hlo_sharding=*/
            xla::HloSharding::IotaTile({1, 2, 4}, {4, 2}, {1, 0}),
        },
        SliceTestParam{
            /*name=*/"AllShardsSymmetricStraddle",
            /*num_shards=*/2,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({2, 1}),
            /*shape=*/Shape({64, 16}),
            /*index_domain=*/IndexDomain(Index({16, 4}), Shape({32, 8})),
            /*expected_hlo_sharding=*/xla::HloSharding::IotaTile({2, 1}),
        },
        SliceTestParam{
            /*name=*/"TwoTileSubsetSymmetricStraddle",
            /*num_shards=*/4,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({4}),
            /*shape=*/Shape({40}),
            /*index_domain=*/IndexDomain(Index({15}), Shape({10})),
            /*expected_hlo_sharding=*/xla::HloSharding::IotaTile({2}),
        },
        SliceTestParam{
            /*name=*/"SingleShardSubset",
            /*num_shards=*/4,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({4, 1}),
            /*shape=*/Shape({64, 8}),
            /*index_domain=*/IndexDomain(Index({36, 0}), Shape({8, 8})),
            /*expected_hlo_sharding=*/xla::HloSharding::Replicate(),
        },
        SliceTestParam{
            /*name=*/"PartiallyReplicatedSingleDataTile",
            /*num_shards=*/4,
            /*hlo_sharding=*/
            xla::HloSharding::PartialTile(xla::TileAssignment({2, 1, 2})),
            /*shape=*/Shape({64, 8}),
            /*index_domain=*/IndexDomain(Index({40, 0}), Shape({16, 8})),
            /*expected_hlo_sharding=*/xla::HloSharding::Replicate(),
        },
        SliceTestParam{
            /*name=*/"SubgroupReplicatedSubset",
            /*num_shards=*/6,
            /*hlo_sharding=*/
            xla::HloSharding::Subgroup(xla::TileAssignment({3, 2}),
                                       {xla::OpSharding::REPLICATED}),
            /*shape=*/Shape({30}),
            /*index_domain=*/IndexDomain(Index({10}), Shape({20})),
            /*expected_hlo_sharding=*/
            xla::HloSharding::PartialTile(xla::TileAssignment({2, 2})),
        },
        SliceTestParam{
            /*name=*/"SortedSubset",
            /*num_shards=*/8,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({4, 2}),
            /*shape=*/Shape({40, 10}),
            /*index_domain=*/IndexDomain(Index({10, 0}), Shape({30, 10})),
            /*expected_hlo_sharding=*/xla::HloSharding::IotaTile({3, 2}),
        },
        SliceTestParam{
            /*name=*/"PartiallyReplicatedSortedSubset",
            /*num_shards=*/6,
            /*hlo_sharding=*/
            xla::HloSharding::PartialTile(xla::TileAssignment({3, 2})),
            /*shape=*/Shape({30}),
            /*index_domain=*/IndexDomain(Index({10}), Shape({20})),
            /*expected_hlo_sharding=*/
            xla::HloSharding::PartialTile(xla::TileAssignment({2, 2})),
        },
        SliceTestParam{
            /*name=*/"TransposedSubset",
            /*num_shards=*/8,
            /*hlo_sharding=*/
            xla::HloSharding::IotaTile({2, 2, 2}, {2, 2, 2}, {2, 1, 0}),
            /*shape=*/Shape({4, 4, 4}),
            /*index_domain=*/IndexDomain(Index({0, 0, 0}), Shape({2, 4, 4})),
            /*expected_hlo_sharding=*/
            xla::HloSharding::Tile(xla::Array<int64_t>({1, 2, 2},
                                                       {0, 2, 1, 3})),
        },
        SliceTestParam{
            /*name=*/"PartiallyReplicatedUnsortedSubset",
            /*num_shards=*/8,
            /*hlo_sharding=*/
            xla::HloSharding::PartialTile(
                xla::Array<int64_t>({2, 2, 2}, {4, 6, 0, 2, 1, 3, 5, 7})),
            /*shape=*/Shape({4, 4}),
            /*index_domain=*/IndexDomain(Index({0, 0}), Shape({2, 4})),
            /*expected_hlo_sharding=*/
            xla::HloSharding::PartialTile(xla::Array<int64_t>({1, 2, 2},
                                                              {2, 3, 0, 1})),
        },
        SliceTestParam{
            /*name=*/"ThreeTilesSymmetricPartial",
            /*num_shards=*/4,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({4}),
            /*shape=*/Shape({40}),
            /*index_domain=*/IndexDomain(Index({5}), Shape({20})),
            /*expected_hlo_sharding=*/std::nullopt,
        },
        SliceTestParam{
            /*name=*/"ThreeTilesLeadingShort",
            /*num_shards=*/4,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({4}),
            /*shape=*/Shape({40}),
            /*index_domain=*/IndexDomain(Index({5}), Shape({25})),
            /*expected_hlo_sharding=*/std::nullopt,
        },
        SliceTestParam{
            /*name=*/"TrailingShort",
            /*num_shards=*/2,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({2}),
            /*shape=*/Shape({10}),
            /*index_domain=*/IndexDomain(Index({0}), Shape({9})),
            /*expected_hlo_sharding=*/std::nullopt,
        },
        SliceTestParam{
            /*name=*/"LeadingShort",
            /*num_shards=*/2,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({2}),
            /*shape=*/Shape({10}),
            /*index_domain=*/IndexDomain(Index({3}), Shape({7})),
            /*expected_hlo_sharding=*/std::nullopt,
        },
        SliceTestParam{
            /*name=*/"UnevenUnsortedAllShards",
            /*num_shards=*/3,
            /*hlo_sharding=*/
            xla::HloSharding::Tile(xla::Array<int64_t>({3}, {2, 0, 1})),
            /*shape=*/Shape({30}),
            /*index_domain=*/IndexDomain(Index({4}), Shape({20})),
            /*expected_hlo_sharding=*/std::nullopt,
        },
        SliceTestParam{
            /*name=*/"UnevenPartiallyReplicatedUnsortedSubset",
            /*num_shards=*/8,
            /*hlo_sharding=*/
            xla::HloSharding::PartialTile(
                xla::Array<int64_t>({2, 2, 2}, {4, 6, 0, 2, 1, 3, 5, 7})),
            /*shape=*/Shape({4, 4}),
            /*index_domain=*/IndexDomain(Index({0, 0}), Shape({2, 3})),
            /*expected_hlo_sharding=*/std::nullopt,
        },
        SliceTestParam{
            /*name=*/"UnevenParentSkipsEmptyTrailingTile",
            /*num_shards=*/4,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({4}),
            /*shape=*/Shape({5}),
            /*index_domain=*/IndexDomain(Shape({5})),
            /*expected_hlo_sharding=*/std::nullopt,
        },
        SliceTestParam{
            /*name=*/"UnevenParentEvenSubslice",
            /*num_shards=*/2,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({2}),
            /*shape=*/Shape({5}),
            /*index_domain=*/IndexDomain(Index({1}), Shape({4})),
            /*expected_hlo_sharding=*/xla::HloSharding::IotaTile({2}),
        }),
    [](const testing::TestParamInfo<SliceTestParam>& info) {
      return info.param.name;
    });

TEST_F(HloShardingSpecTest, SliceReplicatedReusesSpec) {
  ShardingSpecRef spec =
      HloShardingSpec::Create(4, xla::HloSharding::Replicate());

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({10, 20}), IndexDomain(Index({2, 4}), Shape({3, 8}))));
  EXPECT_EQ(result.sharding_spec, spec);
}

TEST_F(HloShardingSpecTest, SliceTiledEvenAllShardsReusesSpec) {
  ShardingSpecRef spec = HloShardingSpec::Create(
      8, xla::HloSharding::IotaTile({1, 2, 4}, {4, 2}, {1, 0}));

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({100, 4, 8}),
                  IndexDomain(Index({42, 0, 0}), Shape({1, 4, 8}))));
  EXPECT_EQ(result.sharding_spec, spec);
}

TEST_F(HloShardingSpecTest, SliceUnownedSpecReturnsEqualSpec) {
  std::unique_ptr<HloShardingSpec> spec =
      HloShardingSpec::Create(2, xla::HloSharding::IotaTile({1, 2}));

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({10, 4}), IndexDomain(Index({3, 0}), Shape({2, 4}))));
  EXPECT_EQ(*result.sharding_spec, *spec);
  EXPECT_EQ(result.shard_indices, std::nullopt);
}

TEST_F(HloShardingSpecTest, SliceTiledSortedSubsetPreservesIota) {
  ShardingSpecRef spec =
      HloShardingSpec::Create(8, xla::HloSharding::IotaTile({4, 2}));

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({40, 10}),
                  IndexDomain(Index({10, 0}), Shape({30, 10}))));
  const auto* sliced_hlo =
      dyn_cast<HloShardingSpec>(result.sharding_spec.get());
  ASSERT_NE(sliced_hlo, nullptr);
  EXPECT_TRUE(
      sliced_hlo->xla_hlo_sharding().tile_assignment().iota().has_value());
}

TEST_F(HloShardingSpecTest, SlicePartiallyReplicatedSortedSubsetPreservesIota) {
  ShardingSpecRef spec = HloShardingSpec::Create(
      6, xla::HloSharding::PartialTile(xla::TileAssignment({3, 2})));

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({30}), IndexDomain(Index({10}), Shape({20}))));
  const auto* sliced_hlo =
      dyn_cast<HloShardingSpec>(result.sharding_spec.get());
  ASSERT_NE(sliced_hlo, nullptr);
  EXPECT_TRUE(
      sliced_hlo->xla_hlo_sharding().tile_assignment().iota().has_value());
}

struct InvalidSliceTestParam {
  std::string name;
  int num_shards;
  xla::HloSharding hlo_sharding;
  Shape shape;
  IndexDomain index_domain;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const InvalidSliceTestParam& param) {
    sink.Append(param.name);
  }
};

class HloShardingSpecSliceInvalidTest
    : public testing::TestWithParam<InvalidSliceTestParam> {};

TEST_P(HloShardingSpecSliceInvalidTest, ReturnsInvalidArgument) {
  const InvalidSliceTestParam& param = GetParam();
  ShardingSpecRef spec =
      HloShardingSpec::Create(param.num_shards, param.hlo_sharding);

  EXPECT_THAT(spec->Slice(param.shape, param.index_domain),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

INSTANTIATE_TEST_SUITE_P(
    InvalidSliceCases, HloShardingSpecSliceInvalidTest,
    testing::Values(
        InvalidSliceTestParam{
            /*name=*/"Manual",
            /*num_shards=*/2,
            /*hlo_sharding=*/xla::HloSharding::Manual(),
            /*shape=*/Shape({10}),
            /*index_domain=*/IndexDomain(Shape({4})),
        },
        InvalidSliceTestParam{
            /*name=*/"Unreduced",
            /*num_shards=*/2,
            /*hlo_sharding=*/xla::HloSharding::Unreduced(),
            /*shape=*/Shape({10}),
            /*index_domain=*/IndexDomain(Shape({4})),
        },
        InvalidSliceTestParam{
            /*name=*/"ManualSubgroup",
            /*num_shards=*/4,
            /*hlo_sharding=*/
            xla::HloSharding::Subgroup(xla::TileAssignment({2, 2}),
                                       {xla::OpSharding::MANUAL}),
            /*shape=*/Shape({10}),
            /*index_domain=*/IndexDomain(Shape({4})),
        },
        InvalidSliceTestParam{
            /*name=*/"UnreducedSubgroup",
            /*num_shards=*/4,
            /*hlo_sharding=*/
            xla::HloSharding::Subgroup(xla::TileAssignment({2, 2}),
                                       {xla::OpSharding::UNREDUCED}),
            /*shape=*/Shape({10}),
            /*index_domain=*/IndexDomain(Shape({4})),
        },
        InvalidSliceTestParam{
            /*name=*/"MaximalSubgroup",
            /*num_shards=*/4,
            /*hlo_sharding=*/
            xla::HloSharding::Subgroup(xla::TileAssignment({2, 2}),
                                       {xla::OpSharding::MAXIMAL}),
            /*shape=*/Shape({10}),
            /*index_domain=*/IndexDomain(Shape({4})),
        },
        InvalidSliceTestParam{
            /*name=*/"RankMismatch",
            /*num_shards=*/2,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({2, 1}),
            /*shape=*/Shape({10}),
            /*index_domain=*/IndexDomain(Shape({4})),
        },
        InvalidSliceTestParam{
            /*name=*/"OutOfBounds",
            /*num_shards=*/2,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({2, 1}),
            /*shape=*/Shape({10, 4}),
            /*index_domain=*/IndexDomain(Index({8, 0}), Shape({4, 4})),
        },
        InvalidSliceTestParam{
            /*name=*/"EmptyDomain",
            /*num_shards=*/2,
            /*hlo_sharding=*/xla::HloSharding::IotaTile({2, 1}),
            /*shape=*/Shape({10, 4}),
            /*index_domain=*/IndexDomain(Shape({0, 4})),
        }),
    [](const testing::TestParamInfo<InvalidSliceTestParam>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace ifrt
}  // namespace xla
