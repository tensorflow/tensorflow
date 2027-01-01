/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/python/ifrt/sharding.h"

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
#include "xla/python/ifrt/basic_device_list.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/device_test_util.h"
#include "xla/python/ifrt/index.h"
#include "xla/python/ifrt/index_domain.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/mock.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding_spec.h"
#include "xla/tsl/platform/errors.h"

namespace xla {
namespace ifrt {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::NiceMock;
using ::testing::SizeIs;

class ShardingTest : public testing::TestWithParam<test_util::DeviceTestParam> {
 public:
  ShardingTest() : fixture_(GetParam()) {}

  DeviceListRef GetDevices(absl::Span<const int> device_indices) {
    return fixture_.GetDevices(device_indices);
  }

 private:
  test_util::DeviceTestFixture fixture_;
};

class SingleDeviceShardingTest : public ShardingTest {};
class OpaqueShardingTest : public ShardingTest {};
class ConcreteShardingTest : public ShardingTest {};
class ConcreteEvenShardingTest : public ShardingTest {};

TEST_P(SingleDeviceShardingTest, CreateWithBadDevice) {
  Device* device = nullptr;
  EXPECT_DEATH(SingleDeviceSharding::Create(device, MemoryKind()), "");
}

TEST_P(SingleDeviceShardingTest, IsFullyReplicated) {
  auto device_list = GetDevices({0});
  ShardingRef sharding = SingleDeviceSharding::Create(
      device_list->devices().front(), MemoryKind());
  EXPECT_TRUE(sharding->IsFullyReplicated());
}

TEST_P(SingleDeviceShardingTest, GetShardShape) {
  auto device_list = GetDevices({0});
  ShardingRef sharding = SingleDeviceSharding::Create(
      device_list->devices().front(), MemoryKind());
  EXPECT_THAT(sharding->GetShardShape(Shape({10, 20})),
              IsOkAndHolds(Shape({10, 20})));
}

TEST_P(SingleDeviceShardingTest, HasSamePartitioning) {
  auto device_list0 = GetDevices({0});
  ShardingRef sharding0 = SingleDeviceSharding::Create(
      device_list0->devices().front(), MemoryKind());

  EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding0));
  {
    auto device_list1 = GetDevices({1});
    ShardingRef sharding1 = SingleDeviceSharding::Create(
        device_list1->devices().front(), MemoryKind());
    EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding1));
  }
}

TEST_P(SingleDeviceShardingTest, WithDeviceAssignment) {
  auto device_list0 = GetDevices({0});
  ShardingRef sharding0 = SingleDeviceSharding::Create(
      device_list0->devices().front(), MemoryKind());
  {
    auto device_list1 = GetDevices({1});
    ShardingRef sharding1 = SingleDeviceSharding::Create(
        device_list1->devices().front(), MemoryKind());
    ASSERT_OK_AND_ASSIGN(auto new_sharding, sharding0->WithDeviceAssignment(
                                                device_list1,
                                                /*memory_kind=*/std::nullopt));
    EXPECT_EQ(*new_sharding, *sharding1);
  }
  {
    auto device_list1 = GetDevices({0, 1});
    EXPECT_THAT(sharding0->WithDeviceAssignment(device_list1,
                                                /*memory_kind=*/std::nullopt),
                StatusIs(tsl::error::INVALID_ARGUMENT,
                         HasSubstr("SingleDeviceSharding can only have one "
                                   "device, but was asked to have 2 devices")));
  }
}

TEST_P(SingleDeviceShardingTest, IndexDomains) {
  auto device_list = GetDevices({0});
  ShardingRef sharding = SingleDeviceSharding::Create(
      device_list->devices().front(), MemoryKind());

  Shape shape({10, 20});
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards));
    EXPECT_THAT(index_domains, ElementsAre(IndexDomain(shape)));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto index_domains,
        sharding->IndexDomains(shape,
                               SingleDeviceShardSemantics::kAddressableShards));
    EXPECT_THAT(index_domains, ElementsAre(IndexDomain(shape)));
  }
}

TEST_P(SingleDeviceShardingTest, UniqueIndexDomains) {
  DeviceListRef device_list = GetDevices({0});
  ShardingRef sharding = SingleDeviceSharding::Create(
      device_list->devices().front(), MemoryKind());

  Shape shape({10, 20});
  EXPECT_THAT(
      sharding->UniqueIndexDomains(shape),
      IsOkAndHolds(ElementsAre(FieldsAre(IndexDomain(shape), ElementsAre(0)))));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              IsOkAndHolds(ElementsAre(0)));
}

TEST_P(SingleDeviceShardingTest, Disassemble) {
  auto device_list = GetDevices({0});
  ShardingRef sharding = SingleDeviceSharding::Create(
      device_list->devices().front(), MemoryKind());

  {  // Disassemble static shape.
    Shape shape({10, 20});
    {
      ASSERT_OK_AND_ASSIGN(
          auto disassembled,
          sharding->Disassemble(shape, SingleDeviceShardSemantics::kAllShards));
      ASSERT_THAT(disassembled, SizeIs(1));
      const auto& [result_shape, result_sharding] = disassembled[0];
      EXPECT_EQ(shape, result_shape);
      EXPECT_EQ(*result_sharding, *sharding);
    }
    {
      ASSERT_OK_AND_ASSIGN(
          auto disassembled,
          sharding->Disassemble(
              shape, SingleDeviceShardSemantics::kAddressableShards));
      ASSERT_THAT(disassembled, SizeIs(1));
      const auto& [result_shape, result_sharding] = disassembled[0];
      EXPECT_EQ(shape, result_shape);
      EXPECT_EQ(*result_sharding, *sharding);
    }
  }
  {  // Disassemble dynamic shape.
    ASSERT_OK_AND_ASSIGN(
        DynamicShape dynamic_shape,
        DynamicShape::Create(Shape({10, 20}),
                             BoundedDynamicShapeTag({true, true})));
    {
      ASSERT_OK_AND_ASSIGN(
          auto disassembled,
          sharding->Disassemble(dynamic_shape,
                                SingleDeviceShardSemantics::kAllShards));
      ASSERT_THAT(disassembled, SizeIs(1));
      const auto& [result_shape, result_sharding] = disassembled[0];
      EXPECT_EQ(dynamic_shape, result_shape);
      EXPECT_EQ(*result_sharding, *sharding);
    }
    {
      ASSERT_OK_AND_ASSIGN(
          auto disassembled,
          sharding->Disassemble(
              dynamic_shape, SingleDeviceShardSemantics::kAddressableShards));
      ASSERT_THAT(disassembled, SizeIs(1));
      const auto& [result_shape, result_sharding] = disassembled[0];
      EXPECT_EQ(dynamic_shape, result_shape);
      EXPECT_EQ(*result_sharding, *sharding);
    }
  }
}

TEST_P(SingleDeviceShardingTest, Hash) {
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      *SingleDeviceSharding::Create(GetDevices({0})->devices().front(),
                                    MemoryKind()),
      *SingleDeviceSharding::Create(GetDevices({1})->devices().front(),
                                    MemoryKind()),
  }));
}

TEST_P(OpaqueShardingTest, CreateWithBadDeviceList) {
  EXPECT_DEATH(OpaqueSharding::Create(GetDevices({}), MemoryKind()), "");
}

TEST_P(OpaqueShardingTest, IsFullyReplicated) {
  auto device_list = GetDevices({0, 1});
  ShardingRef sharding = OpaqueSharding::Create(device_list, MemoryKind());
  EXPECT_FALSE(sharding->IsFullyReplicated());
}

TEST_P(OpaqueShardingTest, GetShardShape) {
  auto device_list = GetDevices({0, 1});
  ShardingRef sharding = OpaqueSharding::Create(device_list, MemoryKind());
  EXPECT_THAT(sharding->GetShardShape(Shape({10, 20})),
              StatusIs(tsl::error::INVALID_ARGUMENT,
                       HasSubstr("does not have shard shape")));
}

TEST_P(OpaqueShardingTest, HasSamePartitioning) {
  auto device_list0 = GetDevices({0, 1});
  ShardingRef sharding0 = OpaqueSharding::Create(device_list0, MemoryKind());

  EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding0));
  {
    auto device_list1 = GetDevices({2, 3});
    ShardingRef sharding1 = OpaqueSharding::Create(device_list0, MemoryKind());
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
}

TEST_P(OpaqueShardingTest, WithDeviceAssignment) {
  auto device_list0 = GetDevices({0, 1});
  ShardingRef sharding0 = OpaqueSharding::Create(device_list0, MemoryKind());
  {
    auto device_list1 = GetDevices({2, 3});
    ShardingRef sharding1 = OpaqueSharding::Create(device_list0, MemoryKind());
    ASSERT_OK_AND_ASSIGN(auto new_sharding, sharding0->WithDeviceAssignment(
                                                device_list1,
                                                /*memory_kind=*/std::nullopt));
    // For OpaqueSharding, we cannot use an equality test.
    ASSERT_TRUE(isa<OpaqueSharding>(*new_sharding));
    EXPECT_THAT(new_sharding->devices()->devices(),
                ElementsAreArray(device_list1->devices()));
  }
  {
    auto device_list1 = GetDevices({0, 1, 2, 3});
    EXPECT_THAT(
        sharding0->WithDeviceAssignment(device_list1,
                                        /*memory_kind=*/std::nullopt),
        StatusIs(tsl::error::INVALID_ARGUMENT,
                 HasSubstr("OpaqueSharding should have the same number of "
                           "devices as the current sharding, but was asked to "
                           "have 4 devices")));
  }
}

TEST_P(OpaqueShardingTest, FailedToDisassemble) {
  auto device_list = GetDevices({0, 1});
  ShardingRef sharding = OpaqueSharding::Create(device_list, MemoryKind());

  EXPECT_THAT(
      sharding->Disassemble(Shape({30}),
                            SingleDeviceShardSemantics::kAllShards),
      StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("OpaqueSharding does not have shard shape information")));

  ASSERT_OK_AND_ASSIGN(
      DynamicShape dynamic_shape,
      DynamicShape::Create(Shape({30}), BoundedDynamicShapeTag({true})));
  EXPECT_THAT(
      sharding->Disassemble(dynamic_shape,
                            SingleDeviceShardSemantics::kAllShards),
      StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("OpaqueSharding does not have shard shape information")));
}

TEST_P(OpaqueShardingTest, IndexDomainsFails) {
  auto device_list = GetDevices({0, 1});
  ShardingRef sharding = OpaqueSharding::Create(device_list, MemoryKind());

  EXPECT_THAT(
      sharding->IndexDomains(Shape({30}),
                             SingleDeviceShardSemantics::kAllShards),
      StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("OpaqueSharding does not have index domain information")));
}

TEST_P(OpaqueShardingTest, UniqueIndexDomainsFails) {
  DeviceListRef device_list = GetDevices({0, 1});
  ShardingRef sharding = OpaqueSharding::Create(device_list, MemoryKind());

  EXPECT_THAT(sharding->UniqueIndexDomains(Shape({30})),
              StatusIs(tsl::error::INVALID_ARGUMENT,
                       HasSubstr("does not support UniqueIndexDomains")));
  EXPECT_THAT(
      sharding->ShardToUniqueIndexDomainIndex(),
      StatusIs(tsl::error::INVALID_ARGUMENT,
               HasSubstr("does not support ShardToUniqueIndexDomainIndex")));
}

TEST_P(OpaqueShardingTest, Hash) {
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      *OpaqueSharding::Create(GetDevices({0, 1}), MemoryKind()),
      *OpaqueSharding::Create(GetDevices({2, 3}), MemoryKind()),
  }));
}

TEST_P(ConcreteShardingTest, CreateWithBadDeviceList) {
  EXPECT_DEATH(ConcreteSharding::Create(GetDevices({}), MemoryKind(), Shape({}),
                                        {Shape({})}),
               "");
}

TEST_P(ConcreteShardingTest, IsFullyReplicated) {
  auto device_list = GetDevices({0, 1});
  std::vector<Shape> shard_shapes;
  shard_shapes.reserve(2);
  shard_shapes.push_back(Shape({10}));
  shard_shapes.push_back(Shape({20}));
  ShardingRef sharding = ConcreteSharding::Create(device_list, MemoryKind(),
                                                  Shape({30}), shard_shapes);
  EXPECT_FALSE(sharding->IsFullyReplicated());
}

TEST_P(ConcreteShardingTest, GetShardShapeSuccess) {
  auto device_list = GetDevices({0, 1});
  Shape shard_shape({30});
  std::vector<Shape> shard_shapes(2, shard_shape);
  ShardingRef sharding = ConcreteSharding::Create(device_list, MemoryKind(),
                                                  Shape({30}), shard_shapes);
  EXPECT_THAT(sharding->GetShardShape(Shape({30})), IsOkAndHolds(shard_shape));
}

TEST_P(ConcreteShardingTest, GetShardShapeFailure) {
  auto device_list = GetDevices({0, 1});
  std::vector<Shape> shard_shapes;
  shard_shapes.reserve(2);
  shard_shapes.push_back(Shape({10}));
  shard_shapes.push_back(Shape({20}));
  ShardingRef sharding = ConcreteSharding::Create(device_list, MemoryKind(),
                                                  Shape({30}), shard_shapes);
  EXPECT_THAT(sharding->GetShardShape(Shape({30})),
              StatusIs(tsl::error::INVALID_ARGUMENT,
                       HasSubstr("does not have a fixed shard shape")));
  EXPECT_THAT(sharding->GetShardShape(Shape({40})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not have a fixed shard shape")));

  ShardingRef fixed_sharding = ConcreteSharding::Create(
      device_list, MemoryKind(), Shape({30}), {Shape({15}), Shape({15})});
  EXPECT_THAT(fixed_sharding->GetShardShape(Shape({40})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has a shard shape for shape")));
}

TEST_P(ConcreteShardingTest, HasSamePartitioning) {
  auto device_list0 = GetDevices({0, 1});
  std::vector<Shape> shard_shapes0;
  shard_shapes0.reserve(2);
  shard_shapes0.push_back(Shape({10}));
  shard_shapes0.push_back(Shape({20}));
  ShardingRef sharding0 = ConcreteSharding::Create(device_list0, MemoryKind(),
                                                   Shape({30}), shard_shapes0);

  EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding0));
  {
    auto device_list1 = GetDevices({2, 3});
    std::vector<Shape> shard_shapes1;
    shard_shapes1.reserve(2);
    shard_shapes1.push_back(Shape({10}));
    shard_shapes1.push_back(Shape({20}));
    ShardingRef sharding1 = ConcreteSharding::Create(
        device_list1, MemoryKind(), Shape({30}), shard_shapes1);
    EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different number of shards.
  {
    auto device_list1 = GetDevices({2, 3, 4});
    std::vector<Shape> shard_shapes1;
    shard_shapes1.reserve(3);
    shard_shapes1.push_back(Shape({10}));
    shard_shapes1.push_back(Shape({20}));
    shard_shapes1.push_back(Shape({30}));
    ShardingRef sharding1 = ConcreteSharding::Create(
        device_list1, MemoryKind(), Shape({60}), shard_shapes1);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Difference shape.
  {
    auto device_list1 = GetDevices({2, 3});
    std::vector<Shape> shard_shapes1;
    shard_shapes1.reserve(2);
    shard_shapes1.push_back(Shape({10}));
    shard_shapes1.push_back(Shape({20}));
    ShardingRef sharding1 = ConcreteSharding::Create(
        device_list1, MemoryKind(), Shape({40}), shard_shapes1);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different shard shapes.
  {
    auto device_list1 = GetDevices({2, 3});
    std::vector<Shape> shard_shapes1;
    shard_shapes1.reserve(2);
    shard_shapes1.push_back(Shape({10000}));
    shard_shapes1.push_back(Shape({20}));
    ShardingRef sharding1 = ConcreteSharding::Create(
        device_list1, MemoryKind(), Shape({30}), shard_shapes1);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // With index domains.
  {
    std::vector<IndexDomain> index_domains0 = {
        IndexDomain(Index({0}), Shape({10})),
        IndexDomain(Index({10}), Shape({20})),
    };
    ShardingRef sharding_with_index_domains0 = ConcreteSharding::Create(
        device_list0, MemoryKind(), Shape({30}), shard_shapes0, index_domains0);

    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding_with_index_domains0));
    EXPECT_FALSE(sharding_with_index_domains0->HasSamePartitioning(*sharding0));

    auto device_list1 = GetDevices({2, 3});
    ShardingRef sharding_with_index_domains1 = ConcreteSharding::Create(
        device_list1, MemoryKind(), Shape({30}), shard_shapes0, index_domains0);
    EXPECT_TRUE(sharding_with_index_domains0->HasSamePartitioning(
        *sharding_with_index_domains1));

    std::vector<IndexDomain> index_domains1 = {
        IndexDomain(Index({20}), Shape({10})),
        IndexDomain(Index({0}), Shape({20})),
    };
    ShardingRef sharding_with_different_index_domains =
        ConcreteSharding::Create(device_list1, MemoryKind(), Shape({30}),
                                 shard_shapes0, index_domains1);
    EXPECT_FALSE(sharding_with_index_domains0->HasSamePartitioning(
        *sharding_with_different_index_domains));
  }
}

TEST_P(ConcreteShardingTest, WithDeviceAssignment) {
  auto device_list0 = GetDevices({0, 1});
  std::vector<Shape> shard_shapes0;
  shard_shapes0.reserve(2);
  shard_shapes0.push_back(Shape({10}));
  shard_shapes0.push_back(Shape({20}));
  ShardingRef sharding0 = ConcreteSharding::Create(device_list0, MemoryKind(),
                                                   Shape({30}), shard_shapes0);
  {
    auto device_list1 = GetDevices({0, 1});
    std::vector<Shape> shard_shapes1;
    shard_shapes1.reserve(2);
    shard_shapes1.push_back(Shape({10}));
    shard_shapes1.push_back(Shape({20}));
    ShardingRef sharding1 = ConcreteSharding::Create(
        device_list1, MemoryKind(), Shape({30}), shard_shapes1);
    ASSERT_OK_AND_ASSIGN(auto new_sharding, sharding0->WithDeviceAssignment(
                                                device_list1,
                                                /*memory_kind=*/std::nullopt));
    EXPECT_EQ(*new_sharding, *sharding1);
  }
  {
    std::vector<IndexDomain> index_domains = {
        IndexDomain(Index({0}), Shape({10})),
        IndexDomain(Index({10}), Shape({20})),
    };
    ShardingRef sharding_with_index_domains = ConcreteSharding::Create(
        device_list0, MemoryKind(), Shape({30}), shard_shapes0, index_domains);
    auto device_list1 = GetDevices({2, 3});
    ASSERT_OK_AND_ASSIGN(auto new_sharding,
                         sharding_with_index_domains->WithDeviceAssignment(
                             device_list1, /*memory_kind=*/std::nullopt));
    EXPECT_TRUE(
        sharding_with_index_domains->HasSamePartitioning(*new_sharding));
    EXPECT_THAT(
        new_sharding->IndexDomains(
            Shape({30}), SingleDeviceShardSemantics::kAddressableShards),
        IsOkAndHolds(testing::ElementsAreArray(index_domains)));
  }
  {
    auto device_list1 = GetDevices({0, 1, 2, 3});
    EXPECT_THAT(
        sharding0->WithDeviceAssignment(device_list1,
                                        /*memory_kind=*/std::nullopt),
        StatusIs(tsl::error::INVALID_ARGUMENT,
                 HasSubstr("ConcreteSharding should have the same number of "
                           "devices as the current sharding, but was asked to "
                           "have 4 devices")));
  }
}

TEST_P(ConcreteShardingTest, Disassemble) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  std::vector<Shape> shard_shapes;
  shard_shapes.reserve(4);
  shard_shapes.push_back(Shape({3}));
  shard_shapes.push_back(Shape({7}));
  shard_shapes.push_back(Shape({3}));
  shard_shapes.push_back(Shape({7}));
  ShardingRef sharding = ConcreteSharding::Create(device_list, MemoryKind(),
                                                  Shape({20}), shard_shapes);
  EXPECT_EQ(sharding->sharding_spec()->num_shards(), device_list->size());
  EXPECT_THAT(sharding->sharding_spec()->Disassemble(Shape({20})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("only has 4 addressable shard shapes out of "
                                 "6 shards")));
  EXPECT_THAT(sharding->sharding_spec()->ToSharding(
                  GetDevices({0, 1, 4, 5, 4, 5}), MemoryKind()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires 4 addressable devices, but received "
                                 "2 addressable devices")));

  {
    EXPECT_THAT(
        sharding->Disassemble(Shape({20}),
                              SingleDeviceShardSemantics::kAllShards),
        StatusIs(
            tsl::error::INVALID_ARGUMENT,
            HasSubstr("SingleDeviceShardSemantics::kAllShards was requested, "
                      "but the ConcreteSharding contains non-addressable "
                      "devices. Saw 6 devices, with 4 addressable devices")));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(Shape({20}),
                              SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, shard_shapes[i]);
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(ConcreteShardingTest, DisassembleDynamicShape) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  ASSERT_OK_AND_ASSIGN(
      DynamicShape dynamic_shape,
      DynamicShape::Create(Shape({20}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(
      DynamicShape shard_dynamic_shape0,
      DynamicShape::Create(Shape({3}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(
      DynamicShape shard_dynamic_shape1,
      DynamicShape::Create(Shape({7}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(
      DynamicShape shard_dynamic_shape2,
      DynamicShape::Create(Shape({3}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(
      DynamicShape shard_dynamic_shape3,
      DynamicShape::Create(Shape({7}), BoundedDynamicShapeTag({true})));
  std::vector<DynamicShape> shard_dynamic_shapes{
      std::move(shard_dynamic_shape0),
      std::move(shard_dynamic_shape1),
      std::move(shard_dynamic_shape2),
      std::move(shard_dynamic_shape3),
  };
  auto sharding = ConcreteSharding::Create(device_list, MemoryKind(),
                                           dynamic_shape, shard_dynamic_shapes);
  EXPECT_THAT(sharding->sharding_spec()->Disassemble(dynamic_shape),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("only has 4 addressable shard dynamic shapes "
                                 "out of 6 shards")));
  EXPECT_THAT(sharding->Disassemble(
                  Shape({20}), SingleDeviceShardSemantics::kAddressableShards),
              StatusIs(tsl::error::INVALID_ARGUMENT,
                       HasSubstr("ConcreteSharding holds dynamic shape")));
  {
    EXPECT_THAT(
        sharding->Disassemble(DynamicShape(dynamic_shape),
                              SingleDeviceShardSemantics::kAllShards),
        StatusIs(
            tsl::error::INVALID_ARGUMENT,
            HasSubstr("SingleDeviceShardSemantics::kAllShards was requested, "
                      "but the ConcreteSharding contains non-addressable "
                      "devices. Saw 6 devices, with 4 addressable devices")));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(DynamicShape(dynamic_shape),
                              SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [dynamic_shape, sharding] = disassembled[i];
      EXPECT_EQ(dynamic_shape, shard_dynamic_shapes[i]);
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(ConcreteShardingTest, DisassembleFailsForUnexpectedShape) {
  auto device_list = GetDevices({0, 1});
  std::vector<Shape> shard_shapes;
  shard_shapes.reserve(2);
  shard_shapes.push_back(Shape({10}));
  shard_shapes.push_back(Shape({20}));
  ShardingRef sharding = ConcreteSharding::Create(device_list, MemoryKind(),
                                                  Shape({30}), shard_shapes);

  EXPECT_THAT(sharding->Disassemble(Shape({40}),
                                    SingleDeviceShardSemantics::kAllShards),
              StatusIs(tsl::error::INVALID_ARGUMENT,
                       HasSubstr("ConcreteSharding can only disassemble")));
}

TEST_P(ConcreteShardingTest, IndexDomainsFullyAddressable) {
  auto device_list = GetDevices({0, 1});
  std::vector<Shape> shard_shapes = {Shape({1}), Shape({2})};
  std::vector<IndexDomain> index_domains{
      IndexDomain(Index({0}), Shape({1})),
      IndexDomain(Index({1}), Shape({2})),
  };
  ShardingRef sharding = ConcreteSharding::Create(
      device_list, MemoryKind(), Shape({15}), shard_shapes, index_domains);

  EXPECT_THAT(sharding->IndexDomains(Shape({15}),
                                     SingleDeviceShardSemantics::kAllShards),
              IsOkAndHolds(ElementsAreArray(index_domains)));
  EXPECT_THAT(sharding->IndexDomains(
                  Shape({15}), SingleDeviceShardSemantics::kAddressableShards),
              IsOkAndHolds(ElementsAreArray(index_domains)));
}

TEST_P(ConcreteShardingTest, IndexDomainsNonAddressable) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  std::vector<Shape> shard_shapes = {
      Shape({1}),
      Shape({2}),
      Shape({3}),
      Shape({4}),
  };
  std::vector<IndexDomain> index_domains{
      IndexDomain(Index({0}), Shape({1})),
      IndexDomain(Index({1}), Shape({2})),
      IndexDomain(Index({3}), Shape({3})),
      IndexDomain(Index({6}), Shape({4})),
  };
  ShardingRef sharding = ConcreteSharding::Create(
      device_list, MemoryKind(), Shape({15}), shard_shapes, index_domains);

  EXPECT_THAT(
      sharding->IndexDomains(Shape({15}),
                             SingleDeviceShardSemantics::kAllShards),
      StatusIs(tsl::error::INVALID_ARGUMENT,
               HasSubstr("SingleDeviceShardSemantics::kAllShards was "
                         "requested, but the ConcreteSharding contains index "
                         "domains from non-addressable devices")));
  EXPECT_THAT(sharding->IndexDomains(
                  Shape({15}), SingleDeviceShardSemantics::kAddressableShards),
              IsOkAndHolds(ElementsAreArray(index_domains)));
  EXPECT_THAT(sharding->sharding_spec()->IndexDomains(Shape({15})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("only has 4 addressable index domains out of "
                                 "6 shards")));
  EXPECT_THAT(sharding->sharding_spec()->UniqueIndexDomains(Shape({15})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("only has 4 addressable index domains out of "
                                 "6 shards")));
  EXPECT_THAT(sharding->sharding_spec()->ShardToUniqueIndexDomainIndex(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("only has 4 addressable index domains out of "
                                 "6 shards")));
}

TEST_P(ConcreteShardingTest, IndexDomainsMissing) {
  auto device_list = GetDevices({0, 1});
  std::vector<Shape> shard_shapes;
  shard_shapes.reserve(2);
  shard_shapes.push_back(Shape({10}));
  shard_shapes.push_back(Shape({20}));
  ShardingRef sharding = ConcreteSharding::Create(device_list, MemoryKind(),
                                                  Shape({30}), shard_shapes);

  EXPECT_THAT(sharding->IndexDomains(Shape({30}),
                                     SingleDeviceShardSemantics::kAllShards),
              StatusIs(tsl::error::INVALID_ARGUMENT,
                       HasSubstr("ConcreteSharding does not have index "
                                 "domain information")));
}

TEST_P(ConcreteShardingTest, InvalidShardShapeCounts) {
  DeviceListRef device_list = GetDevices({0, 1, 2, 3, 4});
  // 5 total devices, 4 addressable; 3 shard shapes matches neither.
  EXPECT_THAT(ConcreteSharding::CreateIfValid(
                  device_list, MemoryKind(), Shape({30}),
                  /*shard_shapes=*/std::vector<Shape>(3, Shape({1})),
                  /*index_domains=*/std::nullopt),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("same number of shard shapes")));
  EXPECT_DEATH((void)ConcreteSharding::Create(
                   device_list, MemoryKind(), Shape({30}),
                   /*shard_shapes=*/std::vector<Shape>(3, Shape({1}))),
               "same number of shard shapes");
  // 5 total devices, 4 addressable; dynamic shard shapes count mismatch.
  ASSERT_OK_AND_ASSIGN(
      DynamicShape dynamic_shape,
      DynamicShape::Create(Shape({30}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(
      DynamicShape shard_dynamic_shape,
      DynamicShape::Create(Shape({1}), BoundedDynamicShapeTag({true})));
  EXPECT_THAT(ConcreteSharding::CreateIfValid(
                  device_list, MemoryKind(), dynamic_shape,
                  /*shard_dynamic_shapes=*/
                  std::vector<DynamicShape>(3, shard_dynamic_shape)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("same number of shard dynamic shapes")));
  // Mixed counts (addressable shard_shapes with all index_domains, and vice
  // versa) are rejected at construction.
  EXPECT_THAT(
      ConcreteSharding::CreateIfValid(
          device_list, MemoryKind(), Shape({30}),
          /*shard_shapes=*/std::vector<Shape>(4, Shape({1})),
          /*index_domains=*/
          std::vector<IndexDomain>(5, IndexDomain(Index({0}), Shape({1})))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("index_domains size (5) to match "
                         "shard_shapes size (4)")));
  EXPECT_THAT(
      ConcreteSharding::CreateIfValid(
          device_list, MemoryKind(), Shape({30}),
          /*shard_shapes=*/std::vector<Shape>(5, Shape({1})),
          /*index_domains=*/
          std::vector<IndexDomain>(4, IndexDomain(Index({0}), Shape({1})))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("index_domains size (4) to match "
                         "shard_shapes size (5)")));
}

TEST_P(ConcreteShardingTest, InvalidIndexDomains) {
  // Mismatched index_domains[0].shape() vs. shard_shapes[0].
  EXPECT_THAT(
      ConcreteSharding::CreateIfValid(
          GetDevices({0, 1}), MemoryKind(), Shape({30}),
          /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0}), Shape({15})),
                                   IndexDomain(Index({10}), Shape({20}))}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not match shard_shapes")));
  // Out-of-bounds index_domain ([15, 35) exceeds Shape({30})).
  EXPECT_THAT(
      ConcreteSharding::CreateIfValid(
          GetDevices({0, 1}), MemoryKind(), Shape({30}),
          /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({5}), Shape({10})),
                                   IndexDomain(Index({15}), Shape({20}))}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("is not contained within shape")));
  // Mismatched number of dimensions between index_domains and logical shape.
  EXPECT_THAT(
      ConcreteSharding::CreateIfValid(
          GetDevices({0, 1}), MemoryKind(), Shape({30}),
          /*shard_shapes=*/{Shape({5, 6}), Shape({5, 6})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0, 0}), Shape({5, 6})),
                                   IndexDomain(Index({0, 0}), Shape({5, 6}))}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("mismatched numbers of dimensions")));
  // Addressable-only sharding and all-shards sharding with an invalid
  // non-addressable index_domain are also rejected at construction.
  EXPECT_THAT(
      ConcreteSharding::CreateIfValid(
          GetDevices({0, 1, 4, 5}), MemoryKind(), Shape({30}),
          /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0}), Shape({10})),
                                   IndexDomain(Index({15}), Shape({20}))}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("is not contained within shape")));
  EXPECT_THAT(
      ConcreteSharding::CreateIfValid(
          GetDevices({0, 4}), MemoryKind(), Shape({30}),
          /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0}), Shape({10})),
                                   IndexDomain(Index({15}), Shape({20}))}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("is not contained within shape")));
  // Querying IndexDomains with a different shape than the sharding's shape.
  ASSERT_OK_AND_ASSIGN(
      ShardingRef valid_sharding,
      ConcreteSharding::CreateIfValid(
          GetDevices({0, 1}), MemoryKind(), Shape({30}),
          /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0}), Shape({10})),
                                   IndexDomain(Index({10}), Shape({20}))}));
  EXPECT_THAT(valid_sharding->IndexDomains(
                  Shape({40}), SingleDeviceShardSemantics::kAllShards),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has index domains for shape")));
}

TEST_P(ConcreteShardingTest, WithDeviceAssignmentAddressability) {
  ASSERT_OK_AND_ASSIGN(
      DynamicShape dynamic_shape,
      DynamicShape::Create(Shape({30}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(
      DynamicShape shard_dyn_10,
      DynamicShape::Create(Shape({10}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(
      DynamicShape shard_dyn_20,
      DynamicShape::Create(Shape({20}), BoundedDynamicShapeTag({true})));

  // Addressable-only static sharding accepts a remap with the same
  // addressability mask and rejects shifted masks (even with the same
  // addressable count) as well as different addressable counts.
  std::vector<IndexDomain> addressable_domains = {
      IndexDomain(Index({0}), Shape({10})),
      IndexDomain(Index({10}), Shape({20})),
  };
  ASSERT_OK_AND_ASSIGN(
      ShardingRef addressable_only_sharding,
      ConcreteSharding::CreateIfValid(
          GetDevices({0, 1, 4, 5}), MemoryKind(), Shape({30}),
          /*shard_shapes=*/{Shape({10}), Shape({20})}, addressable_domains));
  DeviceListRef same_mask_devices = GetDevices({2, 3, 4, 5});
  ASSERT_OK_AND_ASSIGN(ShardingRef remapped_addressable_only,
                       addressable_only_sharding->WithDeviceAssignment(
                           same_mask_devices, /*memory_kind=*/std::nullopt));
  using DisassembledShards = std::vector<std::pair<Shape, ShardingRef>>;
  ASSERT_OK_AND_ASSIGN(
      DisassembledShards remapped_shards,
      remapped_addressable_only->Disassemble(
          Shape({30}), SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_THAT(remapped_shards, SizeIs(2));
  EXPECT_EQ(remapped_shards[0].first, Shape({10}));
  EXPECT_EQ(*remapped_shards[0].second,
            *SingleDeviceSharding::Create(same_mask_devices->devices()[0],
                                          MemoryKind()));
  EXPECT_EQ(remapped_shards[1].first, Shape({20}));
  EXPECT_EQ(*remapped_shards[1].second,
            *SingleDeviceSharding::Create(same_mask_devices->devices()[1],
                                          MemoryKind()));
  EXPECT_THAT(remapped_addressable_only->IndexDomains(
                  Shape({30}), SingleDeviceShardSemantics::kAddressableShards),
              IsOkAndHolds(ElementsAreArray(addressable_domains)));

  EXPECT_THAT(addressable_only_sharding->WithDeviceAssignment(
                  GetDevices({4, 5, 0, 1}), /*memory_kind=*/std::nullopt),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("matching device addressability")));
  EXPECT_THAT(addressable_only_sharding->WithDeviceAssignment(
                  GetDevices({0, 1, 2, 5}), /*memory_kind=*/std::nullopt),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("matching device addressability")));

  // Addressable-only dynamic sharding enforces the same addressability mask.
  ASSERT_OK_AND_ASSIGN(
      ShardingRef dynamic_addressable_only_sharding,
      ConcreteSharding::CreateIfValid(
          GetDevices({0, 1, 4, 5}), MemoryKind(), dynamic_shape,
          /*shard_dynamic_shapes=*/{shard_dyn_10, shard_dyn_20}));
  EXPECT_OK(dynamic_addressable_only_sharding->WithDeviceAssignment(
      same_mask_devices, /*memory_kind=*/std::nullopt));
  EXPECT_THAT(dynamic_addressable_only_sharding->WithDeviceAssignment(
                  GetDevices({4, 5, 0, 1}), /*memory_kind=*/std::nullopt),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("matching device addressability")));
  EXPECT_THAT(dynamic_addressable_only_sharding->WithDeviceAssignment(
                  GetDevices({0, 1, 2, 5}), /*memory_kind=*/std::nullopt),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("matching device addressability")));

  // All-shards static and dynamic shardings allow changing addressability mask
  // because every device slot has its own shard shape.
  ASSERT_OK_AND_ASSIGN(ShardingRef all_shards_sharding,
                       ConcreteSharding::CreateIfValid(
                           GetDevices({0, 1, 4, 5}), MemoryKind(), Shape({30}),
                           /*shard_shapes=*/
                           {Shape({4}), Shape({6}), Shape({8}), Shape({12})},
                           /*index_domains=*/std::nullopt));
  DeviceListRef shifted_mask_devices = GetDevices({4, 5, 0, 1});
  ASSERT_OK_AND_ASSIGN(
      ShardingRef remapped_all_shards,
      all_shards_sharding->WithDeviceAssignment(shifted_mask_devices,
                                                /*memory_kind=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(
      DisassembledShards remapped_all_addressable,
      remapped_all_shards->Disassemble(
          Shape({30}), SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_THAT(remapped_all_addressable, SizeIs(2));
  EXPECT_EQ(remapped_all_addressable[0].first, Shape({8}));
  EXPECT_EQ(*remapped_all_addressable[0].second,
            *SingleDeviceSharding::Create(shifted_mask_devices->devices()[2],
                                          MemoryKind()));
  EXPECT_EQ(remapped_all_addressable[1].first, Shape({12}));
  EXPECT_EQ(*remapped_all_addressable[1].second,
            *SingleDeviceSharding::Create(shifted_mask_devices->devices()[3],
                                          MemoryKind()));

  ASSERT_OK_AND_ASSIGN(
      ShardingRef all_shards_dynamic_sharding,
      ConcreteSharding::CreateIfValid(
          GetDevices({0, 1, 4, 5}), MemoryKind(), dynamic_shape,
          /*shard_dynamic_shapes=*/
          {shard_dyn_10, shard_dyn_20, shard_dyn_10, shard_dyn_20}));
  EXPECT_OK(all_shards_dynamic_sharding->WithDeviceAssignment(
      shifted_mask_devices, /*memory_kind=*/std::nullopt));
}

TEST_P(ConcreteShardingTest,
       MultiHostInterleavedDevicesDisassembleAndIndexDomains) {
  // Devices 0..3 are addressable; 4..5 are non-addressable.
  DeviceListRef interleaved_devices = GetDevices({4, 0, 5, 1});
  std::vector<Shape> all_shard_shapes = {Shape({5}), Shape({10}), Shape({5}),
                                         Shape({10})};
  std::vector<IndexDomain> all_index_domains = {
      IndexDomain(Index({0}), Shape({5})),
      IndexDomain(Index({5}), Shape({10})),
      IndexDomain(Index({15}), Shape({5})),
      IndexDomain(Index({20}), Shape({10})),
  };
  ShardingRef sharding =
      ConcreteSharding::Create(interleaved_devices, MemoryKind(), Shape({30}),
                               all_shard_shapes, all_index_domains);

  EXPECT_THAT(sharding->GetShardShape(Shape({30})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not have a fixed shard shape")));
  using DisassembledShards = std::vector<std::pair<Shape, ShardingRef>>;
  ASSERT_OK_AND_ASSIGN(
      DisassembledShards all_disassembled,
      sharding->Disassemble(Shape({30}),
                            SingleDeviceShardSemantics::kAllShards));
  ASSERT_THAT(all_disassembled, SizeIs(4));
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(all_disassembled[i].first, all_shard_shapes[i]);
    EXPECT_EQ(*all_disassembled[i].second,
              *SingleDeviceSharding::Create(interleaved_devices->devices()[i],
                                            MemoryKind()));
  }
  ASSERT_OK_AND_ASSIGN(
      DisassembledShards addressable_disassembled,
      sharding->Disassemble(Shape({30}),
                            SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_THAT(addressable_disassembled, SizeIs(2));
  EXPECT_EQ(addressable_disassembled[0].first, Shape({10}));
  EXPECT_EQ(*addressable_disassembled[0].second,
            *SingleDeviceSharding::Create(interleaved_devices->devices()[1],
                                          MemoryKind()));
  EXPECT_EQ(addressable_disassembled[1].first, Shape({10}));
  EXPECT_EQ(*addressable_disassembled[1].second,
            *SingleDeviceSharding::Create(interleaved_devices->devices()[3],
                                          MemoryKind()));

  EXPECT_THAT(sharding->IndexDomains(Shape({30}),
                                     SingleDeviceShardSemantics::kAllShards),
              IsOkAndHolds(ElementsAreArray(all_index_domains)));
  EXPECT_THAT(
      sharding->IndexDomains(Shape({30}),
                             SingleDeviceShardSemantics::kAddressableShards),
      IsOkAndHolds(ElementsAre(all_index_domains[1], all_index_domains[3])));
  EXPECT_THAT(sharding->UniqueIndexDomains(Shape({30})),
              IsOkAndHolds(ElementsAre(
                  FieldsAre(all_index_domains[0], ElementsAre(0)),
                  FieldsAre(all_index_domains[1], ElementsAre(1)),
                  FieldsAre(all_index_domains[2], ElementsAre(2)),
                  FieldsAre(all_index_domains[3], ElementsAre(3)))));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              IsOkAndHolds(ElementsAre(0, 1, 2, 3)));
}

TEST_P(ConcreteShardingTest, MultiHostInterleavedDevicesDynamicDisassemble) {
  // Devices 0..3 are addressable; 4..5 are non-addressable.
  DeviceListRef interleaved_devices = GetDevices({4, 0, 5, 1});
  ASSERT_OK_AND_ASSIGN(
      DynamicShape dynamic_shape,
      DynamicShape::Create(Shape({30}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(
      DynamicShape shard_dyn_5,
      DynamicShape::Create(Shape({5}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(
      DynamicShape shard_dyn_10,
      DynamicShape::Create(Shape({10}), BoundedDynamicShapeTag({true})));
  std::vector<DynamicShape> all_dynamic_shard_shapes = {
      shard_dyn_5, shard_dyn_10, shard_dyn_5, shard_dyn_10};
  ShardingRef dynamic_sharding =
      ConcreteSharding::Create(interleaved_devices, MemoryKind(), dynamic_shape,
                               all_dynamic_shard_shapes);
  using DisassembledDynamicShards =
      std::vector<std::pair<DynamicShape, ShardingRef>>;
  ASSERT_OK_AND_ASSIGN(
      DisassembledDynamicShards all_dyn_disassembled,
      dynamic_sharding->Disassemble(dynamic_shape,
                                    SingleDeviceShardSemantics::kAllShards));
  ASSERT_THAT(all_dyn_disassembled, SizeIs(4));
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(all_dyn_disassembled[i].first, all_dynamic_shard_shapes[i]);
    EXPECT_EQ(*all_dyn_disassembled[i].second,
              *SingleDeviceSharding::Create(interleaved_devices->devices()[i],
                                            MemoryKind()));
  }
  ASSERT_OK_AND_ASSIGN(
      DisassembledDynamicShards addressable_dyn_disassembled,
      dynamic_sharding->Disassemble(
          dynamic_shape, SingleDeviceShardSemantics::kAddressableShards));
  ASSERT_THAT(addressable_dyn_disassembled, SizeIs(2));
  EXPECT_EQ(addressable_dyn_disassembled[0].first, shard_dyn_10);
  EXPECT_EQ(*addressable_dyn_disassembled[0].second,
            *SingleDeviceSharding::Create(interleaved_devices->devices()[1],
                                          MemoryKind()));
  EXPECT_EQ(addressable_dyn_disassembled[1].first, shard_dyn_10);
  EXPECT_EQ(*addressable_dyn_disassembled[1].second,
            *SingleDeviceSharding::Create(interleaved_devices->devices()[3],
                                          MemoryKind()));
}

TEST_P(ConcreteShardingTest, ZeroAddressableDevices) {
  DeviceListRef non_addressable_devices = GetDevices({4, 5});
  ASSERT_OK_AND_ASSIGN(ShardingRef zero_addressable_sharding,
                       ConcreteSharding::CreateIfValid(
                           non_addressable_devices, MemoryKind(), Shape({20}),
                           /*shard_shapes=*/{},
                           /*index_domains=*/std::vector<IndexDomain>{}));
  EXPECT_THAT(zero_addressable_sharding->Disassemble(
                  Shape({20}), SingleDeviceShardSemantics::kAddressableShards),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(zero_addressable_sharding->Disassemble(
                  Shape({20}), SingleDeviceShardSemantics::kAllShards),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(zero_addressable_sharding->IndexDomains(
                  Shape({20}), SingleDeviceShardSemantics::kAddressableShards),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(zero_addressable_sharding->IndexDomains(
                  Shape({20}), SingleDeviceShardSemantics::kAllShards),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_OK(zero_addressable_sharding->WithDeviceAssignment(
      GetDevices({4, 5}), /*memory_kind=*/std::nullopt));
  EXPECT_THAT(zero_addressable_sharding->WithDeviceAssignment(
                  GetDevices({0, 5}), /*memory_kind=*/std::nullopt),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("matching device addressability")));

  ASSERT_OK_AND_ASSIGN(
      DynamicShape dynamic_shape,
      DynamicShape::Create(Shape({20}), BoundedDynamicShapeTag({true})));
  ASSERT_OK_AND_ASSIGN(ShardingRef zero_addressable_dyn_sharding,
                       ConcreteSharding::CreateIfValid(
                           non_addressable_devices, MemoryKind(), dynamic_shape,
                           /*shard_dynamic_shapes=*/{}));
  EXPECT_THAT(
      zero_addressable_dyn_sharding->Disassemble(
          dynamic_shape, SingleDeviceShardSemantics::kAddressableShards),
      IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(zero_addressable_dyn_sharding->Disassemble(
                  dynamic_shape, SingleDeviceShardSemantics::kAllShards),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(ConcreteShardingTest, ProjectedSpecDifferentNumShards) {
  // Projected ConcreteShardingSpecs with different total device counts must
  // not report the same partitioning even when addressable shard shapes match.
  ShardingRef four_device_sharding = ConcreteSharding::Create(
      GetDevices({0, 1, 4, 5}), MemoryKind(), Shape({20}),
      /*shard_shapes=*/{Shape({10}), Shape({10})});
  ShardingRef three_device_sharding =
      ConcreteSharding::Create(GetDevices({0, 1, 4}), MemoryKind(), Shape({20}),
                               /*shard_shapes=*/{Shape({10}), Shape({10})});
  EXPECT_FALSE(four_device_sharding->sharding_spec()->HasSamePartitioning(
      *three_device_sharding->sharding_spec()));
}

TEST_P(ConcreteShardingTest, UniqueIndexDomains) {
  DeviceListRef device_list = GetDevices({0, 1, 2, 3, 4, 5});
  // devices 0..3 are addressable, 4..5 are non-addressable.
  std::vector<Shape> shard_shapes = {
      Shape({10}), Shape({10}), Shape({10}),
      Shape({10}), Shape({10}), Shape({10}),
  };
  std::vector<IndexDomain> index_domains{
      IndexDomain(Index({0}), Shape({10})),
      IndexDomain(Index({0}), Shape({10})),
      IndexDomain(Index({10}), Shape({10})),
      IndexDomain(Index({10}), Shape({10})),
      IndexDomain(Index({20}), Shape({10})),
      IndexDomain(Index({20}), Shape({10})),
  };
  ShardingRef sharding = ConcreteSharding::Create(
      device_list, MemoryKind(), Shape({30}), shard_shapes, index_domains);

  EXPECT_THAT(
      sharding->UniqueIndexDomains(Shape({30})),
      IsOkAndHolds(ElementsAre(
          FieldsAre(IndexDomain(Index({0}), Shape({10})), ElementsAre(0, 1)),
          FieldsAre(IndexDomain(Index({10}), Shape({10})), ElementsAre(2, 3)),
          FieldsAre(IndexDomain(Index({20}), Shape({10})),
                    ElementsAre(4, 5)))));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              IsOkAndHolds(ElementsAre(0, 0, 1, 1, 2, 2)));
}

TEST_P(ConcreteShardingTest, Hash) {
  ASSERT_OK_AND_ASSIGN(
      auto dynamic_shape,
      DynamicShape::Create(Shape({30}), BoundedDynamicShapeTag({true})));
  std::vector<IndexDomain> index_domains0 = {
      IndexDomain(Index({0}), Shape({10})),
      IndexDomain(Index({10}), Shape({20})),
  };
  std::vector<IndexDomain> index_domains1 = {
      IndexDomain(Index({20}), Shape({10})),
      IndexDomain(Index({0}), Shape({20})),
  };
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      *ConcreteSharding::Create(GetDevices({0, 1}), MemoryKind(), Shape({30}),
                                {Shape({10}), Shape({20})}),
      *ConcreteSharding::Create(GetDevices({0, 1}), MemoryKind(), Shape({30}),
                                {Shape({10}), Shape({20})}, index_domains0),
      *ConcreteSharding::Create(GetDevices({0, 1}), MemoryKind(), Shape({30}),
                                {Shape({10}), Shape({20})}, index_domains1),
      *ConcreteSharding::Create(GetDevices({0, 1}), MemoryKind(), dynamic_shape,
                                {dynamic_shape, dynamic_shape}),
  }));
}

TEST_P(ConcreteEvenShardingTest, CreateWithBadDeviceList) {
  EXPECT_DEATH(ConcreteEvenSharding::Create(GetDevices({}), MemoryKind(),
                                            Shape({}), Shape({}),
                                            /*is_fully_replicated=*/true),
               "");
}

TEST_P(ConcreteEvenShardingTest,
       CreateFailsWhenFullyReplicatedWithMismatchedShardShape) {
  DeviceListRef device_list = GetDevices({0, 1});
  EXPECT_THAT(ConcreteEvenSharding::CreateIfValid(device_list, MemoryKind(),
                                                  Shape({30}), Shape({15}),
                                                  /*is_fully_replicated=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires shape == shard_shape")));
  EXPECT_DEATH((void)ConcreteEvenSharding::Create(device_list, MemoryKind(),
                                                  Shape({30}), Shape({15}),
                                                  /*is_fully_replicated=*/true),
               "requires shape == shard_shape");
}

TEST_P(ConcreteEvenShardingTest, IsFullyReplicated) {
  auto device_list = GetDevices({0, 1});
  {
    // Fully replicated.
    ShardingRef sharding =
        ConcreteEvenSharding::Create(device_list, MemoryKind(), Shape({30}),
                                     Shape({30}), /*is_fully_replicated=*/true);
    EXPECT_TRUE(sharding->IsFullyReplicated());
  }
  {
    // Not fully replicated.
    ShardingRef sharding = ConcreteEvenSharding::Create(
        device_list, MemoryKind(), Shape({30}), Shape({15}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(sharding->IsFullyReplicated());
  }
}

TEST_P(ConcreteEvenShardingTest, GetShardShape) {
  auto device_list = GetDevices({0, 1});
  ShardingRef sharding = ConcreteEvenSharding::Create(
      device_list, MemoryKind(), Shape({30}), Shape({15}),
      /*is_fully_replicated=*/false);
  EXPECT_THAT(sharding->GetShardShape(Shape({30})), IsOkAndHolds(Shape({15})));
  EXPECT_THAT(
      sharding->GetShardShape(Shape({45})),
      StatusIs(tsl::error::INVALID_ARGUMENT,
               HasSubstr("has a shard shape for shape [30], "
                         "but was asked to get a shard shape for shape [45]")));
}

TEST_P(ConcreteEvenShardingTest, HasSamePartitioning) {
  auto device_list0 = GetDevices({0, 1});
  ShardingRef sharding0 = ConcreteEvenSharding::Create(
      device_list0, MemoryKind(), Shape({30}), Shape({15}),
      /*is_fully_replicated=*/false);

  EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding0));
  {
    auto device_list1 = GetDevices({2, 3});
    ShardingRef sharding1 = ConcreteEvenSharding::Create(
        device_list1, MemoryKind(), Shape({30}), Shape({15}),
        /*is_fully_replicated=*/false);
    EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different number of shards.
  {
    auto device_list1 = GetDevices({2, 3, 4});
    ShardingRef sharding1 = ConcreteEvenSharding::Create(
        device_list1, MemoryKind(), Shape({30}), Shape({15}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Difference shape.
  {
    auto device_list1 = GetDevices({2, 3});
    ShardingRef sharding1 = ConcreteEvenSharding::Create(
        device_list1, MemoryKind(), Shape({45}), Shape({15}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different shard shape.
  {
    auto device_list1 = GetDevices({2, 3});
    ShardingRef sharding1 = ConcreteEvenSharding::Create(
        device_list1, MemoryKind(), Shape({30}), Shape({10}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different is_fully_replicated.
  {
    ShardingRef replicated = ConcreteEvenSharding::Create(
        device_list0, MemoryKind(), Shape({30}), Shape({30}),
        /*is_fully_replicated=*/true);
    ShardingRef non_replicated = ConcreteEvenSharding::Create(
        GetDevices({2, 3}), MemoryKind(), Shape({30}), Shape({30}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(replicated->HasSamePartitioning(*non_replicated));
  }
}

TEST_P(ConcreteEvenShardingTest, WithDeviceAssignment) {
  auto device_list0 = GetDevices({0, 1});
  ShardingRef sharding0 = ConcreteEvenSharding::Create(
      device_list0, MemoryKind(), Shape({30}), Shape({15}),
      /*is_fully_replicated=*/false);
  {
    auto device_list1 = GetDevices({2, 3});
    ShardingRef sharding1 = ConcreteEvenSharding::Create(
        device_list1, MemoryKind(), Shape({30}), Shape({15}),
        /*is_fully_replicated=*/false);
    ASSERT_OK_AND_ASSIGN(auto new_sharding, sharding0->WithDeviceAssignment(
                                                device_list1,
                                                /*memory_kind=*/std::nullopt));
    EXPECT_EQ(*new_sharding, *sharding1);
  }
  {
    auto device_list1 = GetDevices({0, 1, 2, 3});
    EXPECT_THAT(
        sharding0->WithDeviceAssignment(device_list1,
                                        /*memory_kind=*/std::nullopt),
        StatusIs(
            tsl::error::INVALID_ARGUMENT,
            HasSubstr("ConcreteEvenSharding should have the same number of "
                      "devices as the current sharding, but was asked to "
                      "have 4 devices")));
  }
}

TEST_P(ConcreteEvenShardingTest, Disassemble) {
  auto device_list = GetDevices({0, 1, 2, 3, 4, 5});
  ShardingRef sharding =
      ConcreteEvenSharding::Create(device_list, MemoryKind(), Shape({30}),
                                   Shape({5}), /*is_fully_replicated=*/false);

  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(Shape({30}),
                              SingleDeviceShardSemantics::kAllShards));
    ASSERT_THAT(disassembled, SizeIs(6));
    for (int i = 0; i < 6; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({5}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto disassembled,
        sharding->Disassemble(Shape({30}),
                              SingleDeviceShardSemantics::kAddressableShards));
    // The first 4 devices are addressable.
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [shape, sharding] = disassembled[i];
      EXPECT_EQ(shape, Shape({5}));
      EXPECT_EQ(*sharding, *SingleDeviceSharding::Create(
                               device_list->devices()[i], MemoryKind()));
    }
  }
}

TEST_P(ConcreteEvenShardingTest, DisassembleFailsForUnexpectedShape) {
  auto device_list = GetDevices({0, 1});
  ShardingRef sharding =
      ConcreteEvenSharding::Create(device_list, MemoryKind(), Shape({30}),
                                   Shape({15}), /*is_fully_replicated=*/false);

  EXPECT_THAT(sharding->Disassemble(Shape({40}),
                                    SingleDeviceShardSemantics::kAllShards),
              StatusIs(tsl::error::INVALID_ARGUMENT,
                       HasSubstr("ConcreteEvenSharding can only disassemble")));
}

TEST_P(ConcreteEvenShardingTest, IndexDomainsForFullyReplicated) {
  Shape shape({10, 20});

  auto device_list = GetDevices({0, 4});
  ASSERT_TRUE(device_list->devices()[0]->IsAddressable());
  ASSERT_FALSE(device_list->devices()[1]->IsAddressable());

  ShardingRef sharding = ConcreteEvenSharding::Create(
      device_list, MemoryKind(), /*shape=*/shape, /*shard_shape=*/shape,
      /*is_fully_replicated=*/true);

  EXPECT_THAT(
      sharding->IndexDomains(shape, SingleDeviceShardSemantics::kAllShards),
      IsOkAndHolds(ElementsAre(IndexDomain(shape), IndexDomain(shape))));

  EXPECT_THAT(sharding->IndexDomains(
                  shape, SingleDeviceShardSemantics::kAddressableShards),
              IsOkAndHolds(ElementsAre(IndexDomain(shape))));
}

TEST_P(ConcreteEvenShardingTest, IndexDomainsFailsForNonFullyReplicated) {
  auto device_list = GetDevices({0, 1});
  std::vector<Shape> shard_shapes;
  ShardingRef sharding =
      ConcreteEvenSharding::Create(device_list, MemoryKind(), Shape({30}),
                                   Shape({5}), /*is_fully_replicated=*/false);

  EXPECT_THAT(
      sharding->IndexDomains(Shape({30}),
                             SingleDeviceShardSemantics::kAllShards),
      StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "ConcreteEvenSharding does not have index domain information")));
}

TEST_P(ConcreteEvenShardingTest, UniqueIndexDomains) {
  Shape shape({10, 20});

  auto device_list = GetDevices({0, 4});
  ASSERT_TRUE(device_list->devices()[0]->IsAddressable());
  ASSERT_FALSE(device_list->devices()[1]->IsAddressable());

  ShardingRef sharding = ConcreteEvenSharding::Create(
      device_list, MemoryKind(), /*shape=*/shape, /*shard_shape=*/shape,
      /*is_fully_replicated=*/true);

  EXPECT_THAT(sharding->UniqueIndexDomains(shape),
              IsOkAndHolds(ElementsAre(
                  FieldsAre(IndexDomain(shape), ElementsAre(0, 1)))));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              IsOkAndHolds(ElementsAre(0, 0)));
}

TEST_P(ConcreteEvenShardingTest, UniqueIndexDomainsFailsForNonFullyReplicated) {
  auto device_list = GetDevices({0, 1});
  ShardingRef sharding =
      ConcreteEvenSharding::Create(device_list, MemoryKind(), Shape({30}),
                                   Shape({5}), /*is_fully_replicated=*/false);

  EXPECT_THAT(sharding->UniqueIndexDomains(Shape({30})),
              StatusIs(tsl::error::INVALID_ARGUMENT,
                       HasSubstr("does not have index domain information")));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              StatusIs(tsl::error::INVALID_ARGUMENT,
                       HasSubstr("does not have index domain information")));
}

TEST_P(ConcreteEvenShardingTest, Hash) {
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      *ConcreteEvenSharding::Create(GetDevices({0, 1}), MemoryKind(),
                                    Shape({30}), Shape({30}),
                                    /*is_fully_replicated=*/true),
      *ConcreteEvenSharding::Create(GetDevices({2, 3}), MemoryKind(),
                                    Shape({30}), Shape({15}),
                                    /*is_fully_replicated=*/false),
  }));
}

TEST_P(SingleDeviceShardingTest, ShardingSpec) {
  auto device_list = GetDevices({0});
  ShardingRef sharding = SingleDeviceSharding::Create(
      device_list->devices().front(), MemoryKind());
  ShardingSpecRef sharding_spec = sharding->sharding_spec();
  EXPECT_EQ(*sharding_spec, *SingleDeviceShardingSpec::Create());
}

TEST_P(OpaqueShardingTest, ShardingSpec) {
  auto device_list = GetDevices({0, 1});
  ShardingRef sharding = OpaqueSharding::Create(device_list, MemoryKind());
  ShardingSpecRef sharding_spec = sharding->sharding_spec();
  // `OpaqueShardingSpec` cannot use `HasSamePartitioning` for equality
  // comparison.
  EXPECT_TRUE(isa<OpaqueShardingSpec>(sharding_spec.get()));
}

TEST_P(ConcreteShardingTest, ShardingSpec) {
  auto device_list = GetDevices({0, 1, 2, 3});
  ShardingRef sharding = ConcreteSharding::Create(
      device_list, MemoryKind(), Shape({10, 20}),
      {Shape({5, 20}), Shape({5, 20}), Shape({5, 20}), Shape({5, 20})});
  ShardingSpecRef sharding_spec = sharding->sharding_spec();
  EXPECT_EQ(*sharding_spec,
            *ConcreteShardingSpec::Create(Shape({10, 20}),
                                          {Shape({5, 20}), Shape({5, 20}),
                                           Shape({5, 20}), Shape({5, 20})}));
}

TEST_P(ConcreteEvenShardingTest, ShardingSpec) {
  auto device_list = GetDevices({0, 1, 2, 3});
  ShardingRef sharding = ConcreteEvenSharding::Create(
      device_list, MemoryKind(), Shape({10, 20}), Shape({5, 20}));
  ShardingSpecRef sharding_spec = sharding->sharding_spec();
  EXPECT_EQ(*sharding_spec,
            *ConcreteEvenShardingSpec::Create(device_list->size(),
                                              Shape({10, 20}), Shape({5, 20})));
}

TEST_P(SingleDeviceShardingTest, SlicePreservesDeviceListAndMemoryKind) {
  DeviceListRef device_list = GetDevices({0});
  ShardingRef sharding = SingleDeviceSharding::Create(
      device_list->devices().front(), MemoryKind("pinned_host"));

  ASSERT_OK_AND_ASSIGN(
      const ShardingRef sliced,
      sharding->Slice(Shape({10}), IndexDomain(Index({2}), Shape({4}))));
  EXPECT_EQ(sliced->devices().get(), sharding->devices().get());
  EXPECT_EQ(sliced->memory_kind(), MemoryKind("pinned_host"));
  EXPECT_EQ(sliced->sharding_spec(), sharding->sharding_spec());
}

TEST_P(OpaqueShardingTest, SliceFails) {
  ShardingRef sharding =
      OpaqueSharding::Create(GetDevices({0, 1}), MemoryKind());

  EXPECT_THAT(sharding->Slice(Shape({10}), IndexDomain(Shape({5}))),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(ConcreteShardingTest,
       SliceAllShardsReusesDeviceListAndPreservesMemoryKind) {
  DeviceListRef device_list = GetDevices({0, 1});
  ShardingRef sharding =
      ConcreteSharding::Create(device_list, MemoryKind("pinned_host"),
                               Shape({20}), {Shape({10}), Shape({10})},
                               std::vector<IndexDomain>{
                                   IndexDomain(Index({0}), Shape({10})),
                                   IndexDomain(Index({10}), Shape({10})),
                               });

  ASSERT_OK_AND_ASSIGN(
      const ShardingRef sliced,
      sharding->Slice(Shape({20}), IndexDomain(Index({5}), Shape({10}))));
  EXPECT_EQ(sliced->devices().get(), device_list.get());
  EXPECT_EQ(sliced->memory_kind(), MemoryKind("pinned_host"));
}

TEST_P(ConcreteShardingTest,
       SliceSubsetPreservesParentOrderAndDuplicateDevices) {
  DeviceListRef device_list = GetDevices({2, 0, 2, 1});
  ShardingRef sharding = ConcreteSharding::Create(
      device_list, MemoryKind("pinned_host"), Shape({40}),
      {Shape({10}), Shape({10}), Shape({10}), Shape({10})},
      std::vector<IndexDomain>{
          IndexDomain(Index({20}), Shape({10})),
          IndexDomain(Index({0}), Shape({10})),
          IndexDomain(Index({10}), Shape({10})),
          IndexDomain(Index({30}), Shape({10})),
      });

  ASSERT_OK_AND_ASSIGN(
      const ShardingRef sliced,
      sharding->Slice(Shape({40}), IndexDomain(Index({5}), Shape({20}))));
  EXPECT_EQ(*sliced->devices(), *GetDevices({2, 0, 2}));
  EXPECT_EQ(sliced->memory_kind(), MemoryKind("pinned_host"));
  EXPECT_THAT(
      sliced->IndexDomains(Shape({20}), SingleDeviceShardSemantics::kAllShards),
      IsOkAndHolds(ElementsAre(IndexDomain(Index({15}), Shape({5})),
                               IndexDomain(Index({0}), Shape({5})),
                               IndexDomain(Index({5}), Shape({10})))));
}

TEST_P(ConcreteShardingTest, SliceSubsetWithNullClientFails) {
  NiceMock<MockDevice> d0;
  NiceMock<MockDevice> d1;
  DeviceListRef device_list = BasicDeviceList::Create({&d0, &d1});
  ShardingRef sharding = ConcreteSharding::Create(
      device_list, MemoryKind(), Shape({20}), {Shape({10}), Shape({10})},
      std::vector<IndexDomain>{
          IndexDomain(Index({0}), Shape({10})),
          IndexDomain(Index({10}), Shape({10})),
      });

  EXPECT_THAT(sharding->Slice(Shape({20}), IndexDomain(Shape({10}))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("associated client")));
}

TEST_P(ConcreteShardingTest, SliceAllShardsWithNullClientReusesDeviceList) {
  NiceMock<MockDevice> d0;
  NiceMock<MockDevice> d1;
  DeviceListRef device_list = BasicDeviceList::Create({&d0, &d1});
  ShardingRef sharding = ConcreteSharding::Create(
      device_list, MemoryKind(), Shape({20}), {Shape({10}), Shape({10})},
      std::vector<IndexDomain>{
          IndexDomain(Index({0}), Shape({10})),
          IndexDomain(Index({10}), Shape({10})),
      });

  ASSERT_OK_AND_ASSIGN(
      const ShardingRef all_shards,
      sharding->Slice(Shape({20}), IndexDomain(Index({5}), Shape({10}))));
  EXPECT_EQ(all_shards->devices().get(), device_list.get());
}

TEST_P(ConcreteEvenShardingTest,
       SliceFullyReplicatedPreservesDeviceListAndMemoryKind) {
  DeviceListRef device_list = GetDevices({0, 1, 2});
  ShardingRef sharding = ConcreteEvenSharding::Create(
      device_list, MemoryKind("pinned_host"), Shape({10}), Shape({10}),
      /*is_fully_replicated=*/true);

  ASSERT_OK_AND_ASSIGN(
      const ShardingRef sliced,
      sharding->Slice(Shape({10}), IndexDomain(Index({2}), Shape({4}))));
  EXPECT_EQ(sliced->devices().get(), device_list.get());
  EXPECT_EQ(sliced->memory_kind(), MemoryKind("pinned_host"));
  EXPECT_EQ(*sliced->sharding_spec(),
            *ConcreteEvenShardingSpec::Create(3, Shape({4}), Shape({4}),
                                              /*is_fully_replicated=*/true));
}

INSTANTIATE_TEST_SUITE_P(NumDevices, SingleDeviceShardingTest,
                         testing::Values(test_util::DeviceTestParam{
                             /*num_devices=*/6,
                             /*num_addressable_devices=*/4}));
INSTANTIATE_TEST_SUITE_P(NumDevices, OpaqueShardingTest,
                         testing::Values(test_util::DeviceTestParam{
                             /*num_devices=*/6,
                             /*num_addressable_devices=*/4}));
INSTANTIATE_TEST_SUITE_P(NumDevices, ConcreteShardingTest,
                         testing::Values(test_util::DeviceTestParam{
                             /*num_devices=*/6,
                             /*num_addressable_devices=*/4}));
INSTANTIATE_TEST_SUITE_P(NumDevices, ConcreteEvenShardingTest,
                         testing::Values(test_util::DeviceTestParam{
                             /*num_devices=*/6,
                             /*num_addressable_devices=*/4}));

}  // namespace
}  // namespace ifrt
}  // namespace xla
