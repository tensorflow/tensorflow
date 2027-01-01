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

#include "xla/python/pjrt_ifrt/xla_sharding.h"

#include <cstdint>
#include <memory>
#include <optional>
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
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/python/ifrt/basic_device_list.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/device_test_util.h"
#include "xla/python/ifrt/index.h"
#include "xla/python/ifrt/index_domain.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt/sharding_spec.h"
#include "xla/python/pjrt_ifrt/xla_sharding_spec.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace ifrt {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::SizeIs;

class HloShardingTest
    : public testing::TestWithParam<test_util::DeviceTestParam> {
 public:
  HloShardingTest() : fixture_(GetParam()) {}

  DeviceListRef GetDevices(absl::Span<const int> device_indices) {
    return fixture_.GetDevices(device_indices);
  }

 private:
  test_util::DeviceTestFixture fixture_;
};

TEST_P(HloShardingTest, CreateWithBadDeviceList) {
  // Empty device lists are not allowed regardless of HloSharding.
  auto replicated_xla_hlo_sharding = xla::HloSharding::Replicate();
  EXPECT_DEATH(HloSharding::Create(BasicDeviceList::Create({}), MemoryKind(),
                                   replicated_xla_hlo_sharding),
               "");

  // Tiled HloSharding requires the number of devices to match the number of
  // tiles.
  auto tiled_xla_hlo_sharding =
      xla::HloSharding::Tile(xla::TileAssignment({2, 1}));
  EXPECT_DEATH(
      HloSharding::Create(GetDevices({0}), MemoryKind(),
                          tiled_xla_hlo_sharding),
      HasSubstr("`num_shards` and `xla_hlo_sharding`'s `num_devices` does not "
                "match"));
}

TEST_P(HloShardingTest, IsFullyReplicated) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  {
    // Fully replicated HloSharding is fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::Replicate();
    std::shared_ptr<const HloSharding> sharding =
        HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
    EXPECT_TRUE(sharding->IsFullyReplicated());
  }
  {
    // Single-tile HloSharding is fully replicated.
    auto device_list = GetDevices({0});  // This sharding uses 1 device.
    auto xla_hlo_sharding = xla::HloSharding::IotaTile({1, 1});
    std::shared_ptr<const HloSharding> sharding =
        HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
    EXPECT_TRUE(sharding->IsFullyReplicated());
  }
  {
    // Multi-tile HloSharding with last_dim_replicate where all replices are on
    // the last tile dimension is fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::PartialTile(
        xla::TileAssignment(xla::IotaTileAssignment::Create({1, 6})));
    std::shared_ptr<const HloSharding> sharding =
        HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
    EXPECT_TRUE(sharding->IsFullyReplicated());
  }
  {
    // Multi-tile HloSharding with last_dim_replicate where not all replices are
    // on the last tile dimension is not fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::PartialTile(
        xla::TileAssignment(xla::IotaTileAssignment::Create({2, 3})));
    std::shared_ptr<const HloSharding> sharding =
        HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
    EXPECT_FALSE(sharding->IsFullyReplicated());
  }
  {
    // Multi-tile HloSharding with no last_dim_replicate is not fully
    // replicated.
    auto xla_hlo_sharding = xla::HloSharding::IotaTile({1, 6});
    std::shared_ptr<const HloSharding> sharding =
        HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
    EXPECT_FALSE(sharding->IsFullyReplicated());
  }
  {
    // Maximal HloSharding with a single device is fully replicated.
    auto device_list = GetDevices({0});  // This sharding uses 1 device.
    auto xla_hlo_sharding = xla::HloSharding::SingleDevice(/*device_id=*/0);
    std::shared_ptr<const HloSharding> sharding =
        HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
    EXPECT_TRUE(sharding->IsFullyReplicated());
  }
  {
    // Maximal HloSharding with more than one device is not fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::SingleDevice(/*device_id=*/0);
    std::shared_ptr<const HloSharding> sharding =
        HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
    EXPECT_FALSE(sharding->IsFullyReplicated());
  }
  {
    // Manual HloSharding is not fully replicated.
    auto xla_hlo_sharding = xla::HloSharding::Manual();
    std::shared_ptr<const HloSharding> sharding =
        HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
    EXPECT_FALSE(sharding->IsFullyReplicated());
  }
}

TEST_P(HloShardingTest, CreateValidatesDeviceIndices) {
  DeviceListRef single_device_list = GetDevices({1});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloSharding> portable_single_device,
                       HloSharding::CreateIfValid(
                           single_device_list, MemoryKind(),
                           xla::HloSharding::SingleDevice(/*device_id=*/5)));
  EXPECT_TRUE(portable_single_device->IsFullyReplicated());

  DeviceListRef device_list = GetDevices({0, 1});
  EXPECT_THAT(
      HloSharding::CreateIfValid(
          device_list, MemoryKind(),
          xla::HloSharding::SingleDevice(/*device_id=*/-1)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("SingleDevice index -1 must be non-negative")));

  EXPECT_THAT(HloSharding::CreateIfValid(
                  device_list, MemoryKind(),
                  xla::HloSharding::Tile(xla::Array<int64_t>({2}, {0, 5}))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("device 5 must be in [0, 2)")));
}

TEST_P(HloShardingTest, CreateRejectsUnsupportedHloShardingKinds) {
  DeviceListRef device_list = GetDevices({0, 1});
  EXPECT_THAT(
      HloSharding::CreateIfValid(
          device_list, MemoryKind(),
          xla::HloSharding::FlatTuple({xla::HloSharding::Replicate()})),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("does not support tuple sharding")));
  EXPECT_THAT(
      HloSharding::CreateIfValid(device_list, MemoryKind(),
                                 xla::HloSharding::Unknown()),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("does not support unknown sharding")));
  xla::HloSharding shard_group = xla::HloSharding::Replicate();
  shard_group.SetShardGroup(xla::HloSharding::ShardAs(/*shard_group_id=*/0));
  EXPECT_THAT(
      HloSharding::CreateIfValid(device_list, MemoryKind(), shard_group),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("does not support shard-group sharding")));
  xla::HloSharding negative_shard_as = xla::HloSharding::Replicate();
  negative_shard_as.SetShardGroup(
      xla::HloSharding::ShardAs(/*shard_group_id=*/-1));
  EXPECT_THAT(
      HloSharding::CreateIfValid(device_list, MemoryKind(), negative_shard_as),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("does not support shard-group sharding")));
  EXPECT_THAT(HloSharding::CreateIfValid(device_list, MemoryKind(),
                                         xla::HloSharding::ToV3Sharding(
                                             xla::HloSharding::Replicate())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_THAT(
      HloSharding::CreateIfValid(
          device_list, MemoryKind(),
          xla::HloSharding::ToV3Sharding(xla::HloSharding::IotaTile({2, 1}))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not support XLA HloShardingV3")));
  xla::HloSharding v3_with_shard_group =
      xla::HloSharding::ToV3Sharding(xla::HloSharding::Replicate());
  v3_with_shard_group.SetShardGroup(
      xla::HloSharding::ShardAs(/*shard_group_id=*/0));
  EXPECT_THAT(HloSharding::CreateIfValid(device_list, MemoryKind(),
                                         v3_with_shard_group),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_DEATH((void)HloSharding::Create(device_list, MemoryKind(),
                                         xla::HloSharding::ToV3Sharding(
                                             xla::HloSharding::Replicate())),
               "does not support XLA HloShardingV3");
  EXPECT_DEATH((void)HloSharding::Create(device_list, MemoryKind(),
                                         xla::HloSharding::Unknown()),
               "does not support unknown sharding");
}

TEST_P(HloShardingTest, GetShardShape) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  auto xla_hlo_sharding = xla::HloSharding::IotaTile({2, 3});
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
  EXPECT_THAT(sharding->GetShardShape(Shape({6, 6})),
              absl_testing::IsOkAndHolds(Shape({3, 2})));
  EXPECT_THAT(sharding->GetShardShape(Shape({6, 6, 6})),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("Numbers of dimensions don't match. From "
                            "Shape [6,6,6] vs from HloSharding "
                            "{devices=[2,3]<=[6]}")));
}

TEST_P(HloShardingTest, HasSamePartitioning) {
  auto device_list0 = GetDevices({0, 1, 2, 3, 4, 5});
  auto xla_hlo_sharding0 = xla::HloSharding::IotaTile({2, 3});
  std::shared_ptr<const HloSharding> sharding0 =
      HloSharding::Create(device_list0, MemoryKind(), xla_hlo_sharding0);

  EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding0));
  {
    auto device_list1 = GetDevices({3, 4, 5, 0, 1, 2});
    auto xla_hlo_sharding1 = xla::HloSharding::IotaTile({2, 3});
    std::shared_ptr<const HloSharding> sharding1 =
        HloSharding::Create(device_list1, MemoryKind(), xla_hlo_sharding1);
    EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different number of shards.
  {
    auto device_list1 = GetDevices({3, 4, 5});
    auto xla_hlo_sharding1 = xla::HloSharding::IotaTile({3, 1});
    std::shared_ptr<const HloSharding> sharding1 =
        HloSharding::Create(device_list1, MemoryKind(), xla_hlo_sharding1);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different HloSharding.
  {
    auto device_list1 = GetDevices({3, 4, 5, 0, 1, 2});
    auto xla_hlo_sharding1 = xla::HloSharding::IotaTile({3, 2});
    std::shared_ptr<const HloSharding> sharding1 =
        HloSharding::Create(device_list1, MemoryKind(), xla_hlo_sharding1);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }

  // Replicated sharding with different numbers of devices.
  {
    auto device_list1 = GetDevices({0, 1, 2});
    std::shared_ptr<const HloSharding> hlo_sharding0 = HloSharding::Create(
        device_list0, MemoryKind(), xla::HloSharding::Replicate());
    std::shared_ptr<const HloSharding> hlo_sharding1 = HloSharding::Create(
        device_list1, MemoryKind(), xla::HloSharding::Replicate());
    EXPECT_FALSE(hlo_sharding0->HasSamePartitioning(*hlo_sharding1));
  }
}

TEST_P(HloShardingTest, WithDeviceAssignment) {
  auto device_list0 = GetDevices({0, 1, 2, 3, 4, 5});
  auto xla_hlo_sharding0 = xla::HloSharding::IotaTile({2, 3});
  std::shared_ptr<const HloSharding> sharding0 =
      HloSharding::Create(device_list0, MemoryKind(), xla_hlo_sharding0);
  {
    auto device_list1 = GetDevices({3, 4, 5, 0, 1, 2});
    auto xla_hlo_sharding1 = xla::HloSharding::IotaTile({2, 3});
    std::shared_ptr<const HloSharding> sharding1 =
        HloSharding::Create(device_list1, MemoryKind(), xla_hlo_sharding1);
    ASSERT_OK_AND_ASSIGN(auto new_sharding, sharding0->WithDeviceAssignment(
                                                device_list1,
                                                /*memory_kind=*/std::nullopt));
    EXPECT_EQ(*new_sharding, *sharding1);
  }
  {
    auto device_list1 = GetDevices({0, 1, 2});
    EXPECT_THAT(
        sharding0->WithDeviceAssignment(device_list1,
                                        /*memory_kind=*/std::nullopt),
        absl_testing::StatusIs(
            tsl::error::INVALID_ARGUMENT,
            HasSubstr("HloSharding should have the same number of "
                      "devices as the current sharding, but was asked to "
                      "have 3 devices")));
  }
}

TEST_P(HloShardingTest, IndexDomainsWithReplication) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // Fully replicated.
  auto xla_hlo_sharding = xla::HloSharding::Replicate();
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards));
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(shape), IndexDomain(shape),
                            IndexDomain(shape), IndexDomain(shape),
                            IndexDomain(shape), IndexDomain(shape)));
    EXPECT_THAT(index_domains,
                ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
                    *sharding, shape, SingleDeviceShardSemantics::kAllShards)));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape,
                               SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(shape), IndexDomain(shape),
                            IndexDomain(shape), IndexDomain(shape)));
    EXPECT_THAT(
        index_domains,
        ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
            *sharding, shape, SingleDeviceShardSemantics::kAddressableShards)));
  }
}

TEST_P(HloShardingTest, UniqueIndexDomainsWithReplication) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // Fully replicated.
  auto xla_hlo_sharding = xla::HloSharding::Replicate();
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  EXPECT_THAT(sharding->UniqueIndexDomains(shape),
              absl_testing::IsOkAndHolds(ElementsAre(FieldsAre(
                  IndexDomain(shape), ElementsAre(0, 1, 2, 3, 4, 5)))));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              absl_testing::IsOkAndHolds(ElementsAre(0, 0, 0, 0, 0, 0)));
}

TEST_P(HloShardingTest, DisassembleWithReplication) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // Fully replicated.
  auto xla_hlo_sharding = xla::HloSharding::Replicate();
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards));
    ASSERT_THAT(disassembled, SizeIs(6));
    for (int i = 0; i < 6; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({10, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape,
                              SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({10, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(HloShardingTest, IndexDomainsWithTile) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({12, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards));
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(Index({0, 0}), Shape({2, 20})),
                            IndexDomain(Index({2, 0}), Shape({2, 20})),
                            IndexDomain(Index({4, 0}), Shape({2, 20})),
                            IndexDomain(Index({6, 0}), Shape({2, 20})),
                            IndexDomain(Index({8, 0}), Shape({2, 20})),
                            IndexDomain(Index({10, 0}), Shape({2, 20}))));
    EXPECT_THAT(index_domains,
                ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
                    *sharding, shape, SingleDeviceShardSemantics::kAllShards)));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape,
                               SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(Index({0, 0}), Shape({2, 20})),
                            IndexDomain(Index({2, 0}), Shape({2, 20})),
                            IndexDomain(Index({4, 0}), Shape({2, 20})),
                            IndexDomain(Index({6, 0}), Shape({2, 20}))));
    EXPECT_THAT(
        index_domains,
        ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
            *sharding, shape, SingleDeviceShardSemantics::kAddressableShards)));
  }
}

TEST_P(HloShardingTest, UniqueIndexDomainsWithTile) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({12, 20});
  EXPECT_THAT(
      sharding->UniqueIndexDomains(shape),
      absl_testing::IsOkAndHolds(ElementsAre(
          FieldsAre(IndexDomain(Index({0, 0}), Shape({2, 20})), ElementsAre(0)),
          FieldsAre(IndexDomain(Index({2, 0}), Shape({2, 20})), ElementsAre(1)),
          FieldsAre(IndexDomain(Index({4, 0}), Shape({2, 20})), ElementsAre(2)),
          FieldsAre(IndexDomain(Index({6, 0}), Shape({2, 20})), ElementsAre(3)),
          FieldsAre(IndexDomain(Index({8, 0}), Shape({2, 20})), ElementsAre(4)),
          FieldsAre(IndexDomain(Index({10, 0}), Shape({2, 20})),
                    ElementsAre(5)))));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              absl_testing::IsOkAndHolds(ElementsAre(0, 1, 2, 3, 4, 5)));
}

TEST_P(HloShardingTest, DisassembleWithTile) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({12, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards));
    ASSERT_THAT(disassembled, SizeIs(6));
    for (int i = 0; i < 6; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({2, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape,
                              SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({2, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(HloShardingTest, IndexDomainsWithUnevenTile) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({11, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards));
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(Index({0, 0}), Shape({2, 20})),
                            IndexDomain(Index({2, 0}), Shape({2, 20})),
                            IndexDomain(Index({4, 0}), Shape({2, 20})),
                            IndexDomain(Index({6, 0}), Shape({2, 20})),
                            IndexDomain(Index({8, 0}), Shape({2, 20})),
                            IndexDomain(Index({10, 0}), Shape({1, 20}))));
    EXPECT_THAT(index_domains,
                ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
                    *sharding, shape, SingleDeviceShardSemantics::kAllShards)));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape,
                               SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(Index({0, 0}), Shape({2, 20})),
                            IndexDomain(Index({2, 0}), Shape({2, 20})),
                            IndexDomain(Index({4, 0}), Shape({2, 20})),
                            IndexDomain(Index({6, 0}), Shape({2, 20}))));
    EXPECT_THAT(
        index_domains,
        ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
            *sharding, shape, SingleDeviceShardSemantics::kAddressableShards)));
  }
}

TEST_P(HloShardingTest, DisassembleWithUnevenTile) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 6-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({6, 1}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({11, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards));
    ASSERT_THAT(disassembled, SizeIs(6));
    for (int i = 0; i < 6; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      if (i < 5) {
        EXPECT_EQ(shape, Shape({2, 20}));
      } else {
        EXPECT_EQ(shape, Shape({1, 20}));
      }
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape,
                              SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({2, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(HloShardingTest, IndexDomainsWithPartialTile) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated 3 times.
  auto xla_hlo_sharding =
      xla::HloSharding::PartialTile(xla::TileAssignment({2, 1, 3}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards));
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({5, 0}), Shape({5, 20})),
                            IndexDomain(Index({5, 0}), Shape({5, 20})),
                            IndexDomain(Index({5, 0}), Shape({5, 20}))));
    EXPECT_THAT(index_domains,
                ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
                    *sharding, shape, SingleDeviceShardSemantics::kAllShards)));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape,
                               SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({5, 0}), Shape({5, 20}))));
    EXPECT_THAT(
        index_domains,
        ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
            *sharding, shape, SingleDeviceShardSemantics::kAddressableShards)));
  }
}

TEST_P(HloShardingTest, UniqueIndexDomainsWithPartialTile) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated 3 times.
  auto xla_hlo_sharding =
      xla::HloSharding::PartialTile(xla::TileAssignment({2, 1, 3}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  EXPECT_THAT(sharding->UniqueIndexDomains(shape),
              absl_testing::IsOkAndHolds(ElementsAre(
                  FieldsAre(IndexDomain(Index({0, 0}), Shape({5, 20})),
                            ElementsAre(0, 1, 2)),
                  FieldsAre(IndexDomain(Index({5, 0}), Shape({5, 20})),
                            ElementsAre(3, 4, 5)))));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              absl_testing::IsOkAndHolds(ElementsAre(0, 0, 0, 1, 1, 1)));
}

TEST_P(HloShardingTest, DisassembleWithPartialTile) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated 3 times.
  auto xla_hlo_sharding =
      xla::HloSharding::PartialTile(xla::TileAssignment({2, 1, 3}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards));
    ASSERT_THAT(disassembled, SizeIs(6));
    for (int i = 0; i < 6; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({5, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape,
                              SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({5, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(HloShardingTest, IndexDomainsWithSubgroupReplicated) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated 3 times.
  auto xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::REPLICATED});
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards));
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({5, 0}), Shape({5, 20})),
                            IndexDomain(Index({5, 0}), Shape({5, 20})),
                            IndexDomain(Index({5, 0}), Shape({5, 20}))));
    EXPECT_THAT(index_domains,
                ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
                    *sharding, shape, SingleDeviceShardSemantics::kAllShards)));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape,
                               SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    EXPECT_THAT(index_domains,
                ElementsAre(IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({0, 0}), Shape({5, 20})),
                            IndexDomain(Index({5, 0}), Shape({5, 20}))));
    EXPECT_THAT(
        index_domains,
        ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
            *sharding, shape, SingleDeviceShardSemantics::kAddressableShards)));
  }
}

TEST_P(HloShardingTest, DisassembleWithSubgroupReplicated) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // replicated 3 times.
  auto xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::REPLICATED});
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards));
    ASSERT_THAT(disassembled, SizeIs(6));
    for (int i = 0; i < 6; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({5, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape,
                              SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({5, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(HloShardingTest, IndexDomainsWithSubgroupMaximalFails) {
  DeviceListRef device_list = GetDevices({0, 1, 2, 3, 4, 5});
  const xla::HloSharding xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::MAXIMAL});
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  EXPECT_THAT(
      sharding->IndexDomains(Shape({10, 20}),
                             SingleDeviceShardSemantics::kAllShards),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      sharding->IndexDomains(Shape({10, 20}),
                             SingleDeviceShardSemantics::kAddressableShards),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      sharding->UniqueIndexDomains(Shape({10, 20})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      sharding->ShardToUniqueIndexDomainIndex(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
}

TEST_P(HloShardingTest, IndexDomainsWithSubgroupUnreducedFails) {
  DeviceListRef device_list = GetDevices({0, 1, 2, 3, 4, 5});
  const xla::HloSharding xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::UNREDUCED});
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  EXPECT_THAT(
      sharding->IndexDomains(Shape({10, 20}),
                             SingleDeviceShardSemantics::kAllShards),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      sharding->UniqueIndexDomains(Shape({10, 20})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      sharding->ShardToUniqueIndexDomainIndex(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
}

TEST_P(HloShardingTest, IndexDomainsWithSubgroupManualFails) {
  DeviceListRef device_list = GetDevices({0, 1, 2, 3, 4, 5});
  const xla::HloSharding xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::MANUAL});
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  EXPECT_THAT(
      sharding->IndexDomains(Shape({10, 20}),
                             SingleDeviceShardSemantics::kAllShards),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      sharding->UniqueIndexDomains(Shape({10, 20})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
  EXPECT_THAT(
      sharding->ShardToUniqueIndexDomainIndex(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-replicated subgroup (e.g., manual or unreduced "
                         "subgroup) sharding does not support index domains")));
}

TEST_P(HloShardingTest, DisassembleWithSubgroupMaximalSlowPath) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // 2-way sharded along axis 0, 1-way sharded along axis 1, each shard
  // maximal-replicated 3 times, device#0 in each replication is maximal.
  auto xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::MAXIMAL});
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards));
    ASSERT_THAT(disassembled, SizeIs(6));
    for (int i = 0; i < 6; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({5, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape,
                              SingleDeviceShardSemantics::kAddressableShards));
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({5, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(HloShardingTest, DisassembleWithUnevenSubgroupUnreduced) {
  DeviceListRef device_list = GetDevices({0, 1, 2, 3, 4, 5});
  const xla::HloSharding xla_hlo_sharding = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 1, 3}), {xla::OpSharding::UNREDUCED});
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  const Shape shape({9, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        (std::vector<std::pair<Shape, ShardingRef>> disassembled),
        sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards));
    ASSERT_THAT(disassembled, SizeIs(6));
    EXPECT_EQ(disassembled[0].first, Shape({5, 20}));
    EXPECT_EQ(disassembled[1].first, Shape({5, 20}));
    EXPECT_EQ(disassembled[2].first, Shape({5, 20}));
    EXPECT_EQ(disassembled[3].first, Shape({4, 20}));
    EXPECT_EQ(disassembled[4].first, Shape({4, 20}));
    EXPECT_EQ(disassembled[5].first, Shape({4, 20}));
    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(*disassembled[i].second,
                *SingleDeviceSharding::Create(device_list->devices()[i],
                                              MemoryKind()));
    }
  }
  {
    ASSERT_OK_AND_ASSIGN(
        (std::vector<std::pair<Shape, ShardingRef>> disassembled),
        sharding->Disassemble(shape,
                              SingleDeviceShardSemantics::kAddressableShards));
    ASSERT_THAT(disassembled, SizeIs(4));
    EXPECT_EQ(disassembled[0].first, Shape({5, 20}));
    EXPECT_EQ(disassembled[1].first, Shape({5, 20}));
    EXPECT_EQ(disassembled[2].first, Shape({5, 20}));
    EXPECT_EQ(disassembled[3].first, Shape({4, 20}));
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(*disassembled[i].second,
                *SingleDeviceSharding::Create(device_list->devices()[i],
                                              MemoryKind()));
    }
  }
}

TEST_P(HloShardingTest, IndexDomainsWithTileTranspose) {
  auto device_list = GetDevices({0, 1, 2, 3});
  auto xla_hlo_sharding =
      xla::HloSharding::IotaTile(/*tile_assignment_dims=*/{2, 2},
                                 /*reshape_dims=*/{2, 2},
                                 /*transpose_perm=*/{1, 0});
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
  Shape shape({4, 4});
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards));
    EXPECT_THAT(index_domains,
                ElementsAreArray(TEST_HloShardingIndexDomainsSlowPath(
                    *sharding, shape, SingleDeviceShardSemantics::kAllShards)));
  }
}

TEST_P(HloShardingTest, IndexDomainsWithUnreduced) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  auto xla_hlo_sharding = xla::HloSharding::Unreduced();
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  EXPECT_THAT(
      sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards)
          .status(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("Unreduced sharding does not support index domains")));
}

TEST_P(HloShardingTest, IndexDomainsWithManual) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  auto xla_hlo_sharding = xla::HloSharding::Manual();
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  EXPECT_THAT(
      sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards)
          .status(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("Manual sharding does not support index domains")));
}

TEST_P(HloShardingTest, DisassembleWithManual) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  auto xla_hlo_sharding = xla::HloSharding::Manual();
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards));
    ASSERT_THAT(disassembled, SizeIs(6));
    for (int i = 0; i < 6; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({10, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(shape,
                              SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({10, 20}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(HloShardingTest, DisassembleFailsWithMismatchingShapeDimsSize) {
  auto device_list = GetDevices({0, 1});
  // 2-way sharded along axis 0, 1-way sharded along axis 1.
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({2, 1}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  Shape shape({10});
  EXPECT_THAT(
      sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("shape must have 2 dimensions, but has 1 dimensions")));
}

TEST_P(HloShardingTest, DisassembleFailsWithDynamicShape) {
  auto device_list = GetDevices({0, 1});
  auto xla_hlo_sharding =
      xla::HloSharding::Tile(xla::TileAssignment(absl::Span<const int64_t>{2}));
  std::shared_ptr<const HloSharding> sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);

  ASSERT_OK_AND_ASSIGN(
      DynamicShape dynamic_shape,
      DynamicShape::Create(Shape({10}), BoundedDynamicShapeTag({true})));
  EXPECT_THAT(
      sharding->Disassemble(dynamic_shape,
                            SingleDeviceShardSemantics::kAllShards),
      absl_testing::StatusIs(tsl::error::INVALID_ARGUMENT,
                             HasSubstr("can only disassemble static shape")));
}

TEST_P(HloShardingTest, Hash) {
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      HloSharding::Create(GetDevices({0, 1, 2, 3, 4, 5}), MemoryKind(),
                          xla::HloSharding::Replicate()),
      HloSharding::Create(GetDevices({0}), MemoryKind(),
                          xla::HloSharding::Replicate()),
      HloSharding::Create(GetDevices({0}), MemoryKind("pinned_host"),
                          xla::HloSharding::Replicate()),
      HloSharding::Create(GetDevices({0, 1, 2, 3, 4, 5}), MemoryKind(),
                          xla::HloSharding::SingleDevice(/*device_id=*/0)),
      HloSharding::Create(GetDevices({0, 1, 2, 3, 4, 5}), MemoryKind(),
                          xla::HloSharding::PartialTile(xla::TileAssignment(
                              xla::IotaTileAssignment::Create({2, 3})))),
  }));
}

TEST_P(HloShardingTest, ShardingSpec) {
  auto device_list = GetDevices({0, 1});
  auto xla_hlo_sharding = xla::HloSharding::Tile(xla::TileAssignment({2, 1}));
  ShardingRef sharding =
      HloSharding::Create(device_list, MemoryKind(), xla_hlo_sharding);
  ShardingSpecRef sharding_spec = sharding->sharding_spec();
  EXPECT_EQ(*sharding_spec,
            *HloShardingSpec::Create(device_list->size(), xla_hlo_sharding));
}

TEST_P(HloShardingTest, SliceAllShardsReusesDeviceListAndSpec) {
  DeviceListRef device_list = GetDevices({0, 1, 2, 3});
  ShardingRef sharding = HloSharding::Create(
      device_list, MemoryKind("pinned_host"),
      xla::HloSharding::IotaTile({1, 2, 2}, {2, 2}, {1, 0}));

  ASSERT_OK_AND_ASSIGN(
      const ShardingRef sliced,
      sharding->Slice(Shape({10, 4, 4}),
                      IndexDomain(Index({3, 0, 0}), Shape({2, 4, 4}))));
  EXPECT_EQ(sliced->devices().get(), device_list.get());
  EXPECT_EQ(sliced->sharding_spec(), sharding->sharding_spec());
  EXPECT_EQ(sliced->memory_kind(), MemoryKind("pinned_host"));
}

TEST_P(HloShardingTest, SliceSubsetPreservesParentDeviceOrderAndMemoryKind) {
  DeviceListRef device_list = GetDevices({5, 4, 3, 2, 1, 0});
  ShardingRef sharding = HloSharding::Create(
      device_list, MemoryKind("pinned_host"),
      xla::HloSharding::Tile(xla::Array<int64_t>({3, 2}, {0, 1, 4, 2, 3, 5})));

  ASSERT_OK_AND_ASSIGN(
      const ShardingRef sliced,
      sharding->Slice(Shape({6, 4}),
                      IndexDomain(Index({2, 0}), Shape({2, 4}))));
  EXPECT_EQ(*sliced->devices(), *GetDevices({3, 1}));
  EXPECT_EQ(sliced->memory_kind(), MemoryKind("pinned_host"));
  EXPECT_THAT(
      sliced->IndexDomains(Shape({2, 4}),
                           SingleDeviceShardSemantics::kAllShards),
      IsOkAndHolds(ElementsAre(IndexDomain(Index({0, 2}), Shape({2, 2})),
                               IndexDomain(Index({0, 0}), Shape({2, 2})))));
}

INSTANTIATE_TEST_SUITE_P(NumDevices, HloShardingTest,
                         testing::Values(test_util::DeviceTestParam{
                             /*num_devices=*/6,
                             /*num_addressable_devices=*/4}));

}  // namespace
}  // namespace ifrt
}  // namespace xla
