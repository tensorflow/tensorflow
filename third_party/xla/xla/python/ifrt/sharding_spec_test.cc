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

#include "xla/python/ifrt/sharding_spec.h"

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
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/device_test_util.h"
#include "xla/python/ifrt/index.h"
#include "xla/python/ifrt/index_domain.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/tsl/platform/errors.h"

namespace xla {
namespace ifrt {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::Optional;
using ::testing::SizeIs;

struct ShardingSpecTestParam {
  int num_shards;
};

class ShardingSpecTest : public testing::TestWithParam<ShardingSpecTestParam> {
 public:
  ShardingSpecTest()
      : fixture_(test_util::DeviceTestParam{/*num_devices=*/6,
                                            /*num_addressable_devices=*/4}) {}

  int num_shards() const { return GetParam().num_shards; }

  DeviceListRef GetDevices(absl::Span<const int> device_indices) {
    return fixture_.GetDevices(device_indices);
  }

 private:
  test_util::DeviceTestFixture fixture_;
};

class SingleDeviceShardingSpecTest : public ShardingSpecTest {};
class OpaqueShardingSpecTest : public ShardingSpecTest {};
class ConcreteShardingSpecTest : public ShardingSpecTest {};
class ConcreteEvenShardingSpecTest : public ShardingSpecTest {};

TEST_P(SingleDeviceShardingSpecTest, IsFullyReplicated) {
  ShardingSpecRef sharding = SingleDeviceShardingSpec::Create();
  EXPECT_TRUE(sharding->IsFullyReplicated());
}

TEST_P(SingleDeviceShardingSpecTest, GetShardShape) {
  ShardingSpecRef sharding = SingleDeviceShardingSpec::Create();
  EXPECT_THAT(sharding->GetShardShape(Shape({10, 20})),
              absl_testing::IsOkAndHolds(Shape({10, 20})));
}

TEST_P(SingleDeviceShardingSpecTest, HasSamePartitioning) {
  ShardingSpecRef sharding0 = SingleDeviceShardingSpec::Create();

  EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding0));
  {
    ShardingSpecRef sharding1 = SingleDeviceShardingSpec::Create();
    EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding1));
  }
}

TEST_P(SingleDeviceShardingSpecTest, IndexDomains) {
  ShardingSpecRef sharding = SingleDeviceShardingSpec::Create();

  Shape shape({10, 20});
  ASSERT_OK_AND_ASSIGN(auto index_domains, sharding->IndexDomains(shape));
  EXPECT_THAT(index_domains, ElementsAre(IndexDomain(shape)));
}

TEST_P(SingleDeviceShardingSpecTest, UniqueIndexDomains) {
  ShardingSpecRef sharding = SingleDeviceShardingSpec::Create();

  Shape shape({10, 20});
  EXPECT_THAT(sharding->UniqueIndexDomains(shape),
              absl_testing::IsOkAndHolds(
                  ElementsAre(FieldsAre(IndexDomain(shape), ElementsAre(0)))));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              absl_testing::IsOkAndHolds(ElementsAre(0)));
}

TEST_P(SingleDeviceShardingSpecTest, Disassemble) {
  ShardingSpecRef sharding = SingleDeviceShardingSpec::Create();

  {  // Disassemble static shape.
    Shape shape({10, 20});
    ASSERT_OK_AND_ASSIGN(auto disassembled, sharding->Disassemble(shape));
    ASSERT_THAT(disassembled, SizeIs(1));
    const auto& [result_shape, result_sharding] = disassembled[0];
    EXPECT_EQ(shape, result_shape);
    EXPECT_EQ(*result_sharding, *sharding);
  }
  {  // Disassemble dynamic shape.
    ASSERT_OK_AND_ASSIGN(
        DynamicShape dynamic_shape,
        DynamicShape::Create(Shape({10, 20}),
                             BoundedDynamicShapeTag({true, true})));
    ASSERT_OK_AND_ASSIGN(auto disassembled,
                         sharding->Disassemble(dynamic_shape));
    ASSERT_THAT(disassembled, SizeIs(1));
    const auto& [result_shape, result_sharding] = disassembled[0];
    EXPECT_EQ(dynamic_shape, result_shape);
    EXPECT_EQ(*result_sharding, *sharding);
  }
}

TEST_P(OpaqueShardingSpecTest, CreateWithInvalidNumShards) {
  EXPECT_THAT(OpaqueShardingSpec::CreateIfValid(0),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_THAT(OpaqueShardingSpec::CreateIfValid(-1),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_DEATH((void)OpaqueShardingSpec::Create(0),
               "requires at least 1 shard");
}

TEST_P(OpaqueShardingSpecTest, IsFullyReplicated) {
  ShardingSpecRef sharding = OpaqueShardingSpec::Create(2);
  EXPECT_FALSE(sharding->IsFullyReplicated());
}

TEST_P(OpaqueShardingSpecTest, GetShardShape) {
  ShardingSpecRef sharding = OpaqueShardingSpec::Create(num_shards());
  EXPECT_THAT(
      sharding->GetShardShape(Shape({10, 20})),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "OpaqueShardingSpec does not have shard shape information")));
}

TEST_P(OpaqueShardingSpecTest, HasSamePartitioning) {
  ShardingSpecRef sharding0 = OpaqueShardingSpec::Create(2);

  EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding0));
  // OpaqueShardingSpec::HasSamePartitioning currently only returns true for the
  // same object.
  ShardingSpecRef sharding1 = OpaqueShardingSpec::Create(2);
  EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
}

TEST_P(OpaqueShardingSpecTest, FailedToDisassemble) {
  ShardingSpecRef sharding = OpaqueShardingSpec::Create(num_shards());

  EXPECT_THAT(
      sharding->Disassemble(Shape({30})),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "OpaqueShardingSpec does not have shard shape information")));

  ASSERT_OK_AND_ASSIGN(
      DynamicShape dynamic_shape,
      DynamicShape::Create(Shape({30}), BoundedDynamicShapeTag({true})));
  EXPECT_THAT(
      sharding->Disassemble(dynamic_shape),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "OpaqueShardingSpec does not have shard shape information")));
}

TEST_P(OpaqueShardingSpecTest, IndexDomainsFails) {
  ShardingSpecRef sharding = OpaqueShardingSpec::Create(num_shards());

  EXPECT_THAT(
      sharding->IndexDomains(Shape({30})),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "OpaqueShardingSpec does not have index domain information")));
}

TEST_P(OpaqueShardingSpecTest, UniqueIndexDomains) {
  ShardingSpecRef sharding = OpaqueShardingSpec::Create(num_shards());

  EXPECT_THAT(
      sharding->UniqueIndexDomains(Shape({30})),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("OpaqueShardingSpec does not support UniqueIndexDomains")));
  EXPECT_THAT(
      sharding->ShardToUniqueIndexDomainIndex(),
      absl_testing::StatusIs(tsl::error::INVALID_ARGUMENT,
                             HasSubstr("OpaqueShardingSpec does not support "
                                       "ShardToUniqueIndexDomainIndex")));
}

TEST_P(OpaqueShardingSpecTest, Hash) {
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      *OpaqueShardingSpec::Create(2),
      *OpaqueShardingSpec::Create(3),
  }));
}

TEST_P(ConcreteShardingSpecTest, CreateWithEmptyShardShapes) {
  EXPECT_THAT(
      ConcreteShardingSpec::CreateIfValid(Shape({0}), /*shard_shapes=*/{},
                                          /*index_domains=*/std::nullopt),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("requires at least 1 shard shape")));
  EXPECT_DEATH((void)ConcreteShardingSpec::Create(Shape({0}),
                                                  /*shard_shapes=*/{}),
               "requires at least 1 shard shape");
}

TEST_P(ConcreteShardingSpecTest, IsFullyReplicated) {
  std::vector<Shape> shard_shapes{Shape({10}), Shape({20})};
  ShardingSpecRef sharding =
      ConcreteShardingSpec::Create(Shape({30}), shard_shapes);
  EXPECT_FALSE(sharding->IsFullyReplicated());
}

TEST_P(ConcreteShardingSpecTest, GetShardShapeSuccess) {
  Shape shard_shape({30});
  std::vector<Shape> shard_shapes(2, shard_shape);
  ShardingSpecRef sharding =
      ConcreteShardingSpec::Create(Shape({30}), shard_shapes);
  EXPECT_THAT(sharding->GetShardShape(Shape({30})),
              absl_testing::IsOkAndHolds(shard_shape));
}

TEST_P(ConcreteShardingSpecTest, GetShardShapeFailure) {
  std::vector<Shape> shard_shapes{Shape({10}), Shape({20})};
  ShardingSpecRef sharding =
      ConcreteShardingSpec::Create(Shape({30}), shard_shapes);
  EXPECT_THAT(
      sharding->GetShardShape(Shape({30})),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("ConcreteShardingSpec does not have a fixed shard shape")));
  EXPECT_THAT(
      sharding->GetShardShape(Shape({40})),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("ConcreteShardingSpec does not have a fixed shard shape")));

  ShardingSpecRef fixed_sharding =
      ConcreteShardingSpec::Create(Shape({30}), {Shape({15}), Shape({15})});
  EXPECT_THAT(fixed_sharding->GetShardShape(Shape({40})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has a shard shape for shape")));
}

TEST_P(ConcreteShardingSpecTest, HasSamePartitioning) {
  std::vector<Shape> shard_shapes0{Shape({10}), Shape({20})};
  ShardingSpecRef sharding0 =
      ConcreteShardingSpec::Create(Shape({30}), shard_shapes0);

  EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding0));
  {
    std::vector<Shape> shard_shapes1{Shape({10}), Shape({20})};
    ShardingSpecRef sharding1 =
        ConcreteShardingSpec::Create(Shape({30}), shard_shapes1);
    EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different number of shards.
  {
    std::vector<Shape> shard_shapes1{Shape({10}), Shape({20}), Shape({30})};
    ShardingSpecRef sharding1 =
        ConcreteShardingSpec::Create(Shape({60}), shard_shapes1);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Difference shape.
  {
    std::vector<Shape> shard_shapes1{Shape({10}), Shape({20})};
    ShardingSpecRef sharding1 =
        ConcreteShardingSpec::Create(Shape({40}), shard_shapes1);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different shard shapes.
  {
    std::vector<Shape> shard_shapes1{Shape({10000}), Shape({20})};
    ShardingSpecRef sharding1 =
        ConcreteShardingSpec::Create(Shape({30}), shard_shapes1);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // With index domains.
  {
    std::vector<IndexDomain> index_domains0 = {
        IndexDomain(Index({0}), Shape({10})),
        IndexDomain(Index({10}), Shape({20})),
    };
    ShardingSpecRef sharding_with_index_domains0 = ConcreteShardingSpec::Create(
        Shape({30}), shard_shapes0, index_domains0);

    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding_with_index_domains0));
    EXPECT_FALSE(sharding_with_index_domains0->HasSamePartitioning(*sharding0));

    ShardingSpecRef sharding_with_index_domains1 = ConcreteShardingSpec::Create(
        Shape({30}), shard_shapes0, index_domains0);
    EXPECT_TRUE(sharding_with_index_domains0->HasSamePartitioning(
        *sharding_with_index_domains1));

    std::vector<IndexDomain> index_domains1 = {
        IndexDomain(Index({20}), Shape({10})),
        IndexDomain(Index({0}), Shape({20})),
    };
    ShardingSpecRef sharding_with_different_index_domains =
        ConcreteShardingSpec::Create(Shape({30}), shard_shapes0,
                                     index_domains1);
    EXPECT_FALSE(sharding_with_index_domains0->HasSamePartitioning(
        *sharding_with_different_index_domains));
  }
}

TEST_P(ConcreteShardingSpecTest, Disassemble) {
  std::vector<Shape> shard_shapes{Shape({3}), Shape({7}), Shape({3}),
                                  Shape({7})};
  ShardingSpecRef sharding =
      ConcreteShardingSpec::Create(Shape({20}), shard_shapes);

  ASSERT_OK_AND_ASSIGN(auto disassembled, sharding->Disassemble(Shape({20})));
  ASSERT_THAT(disassembled, SizeIs(4));
  for (int i = 0; i < 4; ++i) {
    const auto& [shape, result_sharding] = disassembled[i];
    EXPECT_EQ(shape, shard_shapes[i]);
    EXPECT_EQ(*result_sharding, *SingleDeviceShardingSpec::Create());
  }
}

TEST_P(ConcreteShardingSpecTest, DisassembleDynamicShape) {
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
  auto sharding =
      ConcreteShardingSpec::Create(dynamic_shape, shard_dynamic_shapes);
  EXPECT_THAT(sharding->Disassemble(Shape({20})),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("ConcreteShardingSpec holds dynamic shape")));
  {
    ASSERT_OK_AND_ASSIGN(auto disassembled,
                         sharding->Disassemble(DynamicShape(dynamic_shape)));
    ASSERT_THAT(disassembled, SizeIs(4));
    for (int i = 0; i < 4; ++i) {
      const auto& [result_dynamic_shape, result_sharding] = disassembled[i];
      EXPECT_EQ(result_dynamic_shape, shard_dynamic_shapes[i]);
      EXPECT_EQ(*result_sharding, *SingleDeviceShardingSpec::Create());
    }
  }
}

TEST_P(ConcreteShardingSpecTest, DisassembleFailsForUnexpectedShape) {
  std::vector<Shape> shard_shapes{Shape({10}), Shape({20})};
  ShardingSpecRef sharding =
      ConcreteShardingSpec::Create(Shape({30}), shard_shapes);

  EXPECT_THAT(sharding->Disassemble(Shape({40})),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("ConcreteShardingSpec can only disassemble")));
}

TEST_P(ConcreteShardingSpecTest, InvalidIndexDomains) {
  // Size mismatch is rejected at construction.
  EXPECT_THAT(
      ConcreteShardingSpec::CreateIfValid(
          Shape({30}), /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0}), Shape({10}))}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("index_domains size (1) to match "
                         "shard_shapes size (2)")));
  EXPECT_DEATH(
      (void)ConcreteShardingSpec::Create(
          Shape({30}), /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0}), Shape({10}))}),
      "index_domains size \\(1\\) to match shard_shapes size \\(2\\)");

  // Mismatched index_domains[0].shape() vs. shard_shapes[0].
  EXPECT_THAT(
      ConcreteShardingSpec::CreateIfValid(
          Shape({30}), /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0}), Shape({15})),
                                   IndexDomain(Index({10}), Shape({20}))}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not match shard_shapes")));

  // Out-of-bounds index_domain ([15, 35) exceeds Shape({30})).
  EXPECT_THAT(
      ConcreteShardingSpec::CreateIfValid(
          Shape({30}), /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({5}), Shape({10})),
                                   IndexDomain(Index({15}), Shape({20}))}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("is not contained within shape")));

  // Mismatched number of dimensions between index_domains and logical shape.
  EXPECT_THAT(
      ConcreteShardingSpec::CreateIfValid(
          Shape({30}), /*shard_shapes=*/{Shape({5, 6}), Shape({5, 6})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0, 0}), Shape({5, 6})),
                                   IndexDomain(Index({0, 0}), Shape({5, 6}))}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("mismatched numbers of dimensions")));

  // Querying IndexDomains/UniqueIndexDomains with a different shape.
  ASSERT_OK_AND_ASSIGN(
      ShardingSpecRef valid_spec,
      ConcreteShardingSpec::CreateIfValid(
          Shape({30}), /*shard_shapes=*/{Shape({10}), Shape({20})},
          /*index_domains=*/
          std::vector<IndexDomain>{IndexDomain(Index({0}), Shape({10})),
                                   IndexDomain(Index({10}), Shape({20}))}));
  EXPECT_THAT(valid_spec->IndexDomains(Shape({40})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has index domains for shape")));
  EXPECT_THAT(valid_spec->UniqueIndexDomains(Shape({40})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has index domains for shape")));
}

TEST_P(ConcreteShardingSpecTest, IndexDomains) {
  std::vector<Shape> shard_shapes = {Shape({1}), Shape({2})};
  std::vector<IndexDomain> index_domains{
      IndexDomain(Index({0}), Shape({1})),
      IndexDomain(Index({1}), Shape({2})),
  };
  ShardingSpecRef sharding =
      ConcreteShardingSpec::Create(Shape({15}), shard_shapes, index_domains);

  EXPECT_THAT(sharding->IndexDomains(Shape({15})),
              absl_testing::IsOkAndHolds(ElementsAreArray(index_domains)));
}

TEST_P(ConcreteShardingSpecTest, IndexDomainsMissing) {
  std::vector<Shape> shard_shapes{Shape({10}), Shape({20})};
  ShardingSpecRef sharding =
      ConcreteShardingSpec::Create(Shape({30}), shard_shapes);

  EXPECT_THAT(
      sharding->IndexDomains(Shape({30})),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "ConcreteShardingSpec does not have index domain information")));
}

TEST_P(ConcreteShardingSpecTest, UniqueIndexDomains) {
  std::vector<Shape> shard_shapes{Shape({10}), Shape({10}), Shape({20})};
  std::vector<IndexDomain> index_domains{
      IndexDomain(Index({0}), Shape({10})),
      IndexDomain(Index({0}), Shape({10})),
      IndexDomain(Index({10}), Shape({20})),
  };
  ShardingSpecRef sharding =
      ConcreteShardingSpec::Create(Shape({30}), shard_shapes, index_domains);

  EXPECT_THAT(
      sharding->UniqueIndexDomains(Shape({30})),
      absl_testing::IsOkAndHolds(ElementsAre(
          FieldsAre(IndexDomain(Index({0}), Shape({10})), ElementsAre(0, 1)),
          FieldsAre(IndexDomain(Index({10}), Shape({20})), ElementsAre(2)))));
  EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
              absl_testing::IsOkAndHolds(ElementsAre(0, 0, 1)));
}

TEST_P(ConcreteShardingSpecTest, UniqueIndexDomainsMissing) {
  std::vector<Shape> shard_shapes{Shape({10}), Shape({20})};
  ShardingSpecRef sharding =
      ConcreteShardingSpec::Create(Shape({30}), shard_shapes);

  EXPECT_THAT(
      sharding->UniqueIndexDomains(Shape({30})),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "ConcreteShardingSpec does not have index domain information")));
  EXPECT_THAT(
      sharding->ShardToUniqueIndexDomainIndex(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "ConcreteShardingSpec does not have index domain information")));
}

TEST_P(ConcreteShardingSpecTest, Hash) {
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
      *ConcreteShardingSpec::Create(Shape({30}), {Shape({10}), Shape({20})}),
      *ConcreteShardingSpec::Create(Shape({30}), {Shape({10}), Shape({20})},
                                    index_domains0),
      *ConcreteShardingSpec::Create(Shape({30}), {Shape({10}), Shape({20})},
                                    index_domains1),
      *ConcreteShardingSpec::Create(dynamic_shape,
                                    {dynamic_shape, dynamic_shape}),
  }));
}

TEST_P(ConcreteEvenShardingSpecTest, CreateWithInvalidNumShards) {
  EXPECT_THAT(ConcreteEvenShardingSpec::CreateIfValid(
                  /*num_shards=*/0, Shape({0}), Shape({0}),
                  /*is_fully_replicated=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_DEATH((void)ConcreteEvenShardingSpec::Create(
                   /*num_shards=*/-2, Shape({0}), Shape({0}),
                   /*is_fully_replicated=*/false),
               "requires at least 1 shard");
}

TEST_P(ConcreteEvenShardingSpecTest,
       CreateFailsWhenFullyReplicatedWithMismatchedShardShape) {
  EXPECT_THAT(ConcreteEvenShardingSpec::CreateIfValid(
                  /*num_shards=*/2, Shape({30}), Shape({15}),
                  /*is_fully_replicated=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires shape == shard_shape")));
  EXPECT_DEATH((void)ConcreteEvenShardingSpec::Create(
                   /*num_shards=*/2, Shape({30}), Shape({15}),
                   /*is_fully_replicated=*/true),
               "requires shape == shard_shape");
}

TEST_P(ConcreteEvenShardingSpecTest, IsFullyReplicated) {
  {
    // Fully replicated.
    ShardingSpecRef sharding = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/2, Shape({30}), Shape({30}),
        /*is_fully_replicated=*/true);
    EXPECT_TRUE(sharding->IsFullyReplicated());
  }
  {
    // Not fully replicated.
    ShardingSpecRef sharding = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/2, Shape({30}), Shape({15}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(sharding->IsFullyReplicated());
  }
}

TEST_P(ConcreteEvenShardingSpecTest, GetShardShape) {
  ShardingSpecRef sharding = ConcreteEvenShardingSpec::Create(
      /*num_shards=*/2, Shape({30}), Shape({15}),
      /*is_fully_replicated=*/false);
  EXPECT_THAT(sharding->GetShardShape(Shape({30})),
              absl_testing::IsOkAndHolds(Shape({15})));
  EXPECT_THAT(
      sharding->GetShardShape(Shape({45})),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "ConcreteEvenShardingSpec has a shard shape for shape [30], "
              "but was asked to get a shard shape for shape [45]")));
}

TEST_P(ConcreteEvenShardingSpecTest, HasSamePartitioning) {
  ShardingSpecRef sharding0 = ConcreteEvenShardingSpec::Create(
      /*num_shards=*/2, Shape({30}), Shape({15}),
      /*is_fully_replicated=*/false);

  EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding0));
  {
    ShardingSpecRef sharding1 = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/2, Shape({30}), Shape({15}),
        /*is_fully_replicated=*/false);
    EXPECT_TRUE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different number of shards.
  {
    ShardingSpecRef sharding1 = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/3, Shape({30}), Shape({15}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Difference shape.
  {
    ShardingSpecRef sharding1 = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/2, Shape({45}), Shape({15}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different shard shape.
  {
    ShardingSpecRef sharding1 = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/2, Shape({30}), Shape({10}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(sharding0->HasSamePartitioning(*sharding1));
  }
  // Different is_fully_replicated.
  {
    ShardingSpecRef replicated = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/2, Shape({30}), Shape({30}),
        /*is_fully_replicated=*/true);
    ShardingSpecRef non_replicated = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/2, Shape({30}), Shape({30}),
        /*is_fully_replicated=*/false);
    EXPECT_FALSE(replicated->HasSamePartitioning(*non_replicated));
  }
}

TEST_P(ConcreteEvenShardingSpecTest, Disassemble) {
  ShardingSpecRef sharding =
      ConcreteEvenShardingSpec::Create(num_shards(), Shape({30}), Shape({5}),
                                       /*is_fully_replicated=*/false);

  ASSERT_OK_AND_ASSIGN(auto disassembled, sharding->Disassemble(Shape({30})));
  ASSERT_THAT(disassembled, SizeIs(num_shards()));
  for (int i = 0; i < num_shards(); ++i) {
    const auto& [shape, result_sharding] = disassembled[i];
    EXPECT_EQ(shape, Shape({5}));
    EXPECT_EQ(*result_sharding, *SingleDeviceShardingSpec::Create());
  }
}

TEST_P(ConcreteEvenShardingSpecTest, DisassembleFailsForUnexpectedShape) {
  ShardingSpecRef sharding = ConcreteEvenShardingSpec::Create(
      /*num_shards=*/2, Shape({30}), Shape({15}),
      /*is_fully_replicated=*/false);

  EXPECT_THAT(sharding->Disassemble(Shape({40})),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("ConcreteEvenShardingSpec can only disassemble")));
}

TEST_P(ConcreteEvenShardingSpecTest, IndexDomainsForFullyReplicated) {
  ShardingSpecRef sharding = ConcreteEvenShardingSpec::Create(
      /*num_shards=*/2, Shape({30}), Shape({30}),
      /*is_fully_replicated=*/true);

  EXPECT_THAT(sharding->IndexDomains(Shape({30})),
              IsOkAndHolds(ElementsAre(IndexDomain(Shape({30})),
                                       IndexDomain(Shape({30})))));
}

TEST_P(ConcreteEvenShardingSpecTest,
       IndexDomainsFailsForFullyReplicatedMismatchedShape) {
  ShardingSpecRef sharding = ConcreteEvenShardingSpec::Create(
      /*num_shards=*/2, Shape({30}), Shape({30}),
      /*is_fully_replicated=*/true);

  EXPECT_THAT(
      sharding->IndexDomains(Shape({40})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("ConcreteEvenShardingSpec does not have index domain "
                         "information")));
}

TEST_P(ConcreteEvenShardingSpecTest, IndexDomainsFails) {
  ShardingSpecRef sharding = ConcreteEvenShardingSpec::Create(
      /*num_shards=*/2, Shape({30}), Shape({5}),
      /*is_fully_replicated=*/false);

  EXPECT_THAT(
      sharding->IndexDomains(Shape({30})),
      absl_testing::StatusIs(tsl::error::INVALID_ARGUMENT,
                             HasSubstr("ConcreteEvenShardingSpec does not have "
                                       "index domain information")));
}

TEST_P(ConcreteEvenShardingSpecTest, UniqueIndexDomains) {
  {
    // Fully replicated.
    ShardingSpecRef sharding = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/2, Shape({30}), Shape({30}),
        /*is_fully_replicated=*/true);

    EXPECT_THAT(sharding->UniqueIndexDomains(Shape({30})),
                absl_testing::IsOkAndHolds(ElementsAre(
                    FieldsAre(IndexDomain(Shape({30})), ElementsAre(0, 1)))));
    EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
                absl_testing::IsOkAndHolds(ElementsAre(0, 0)));
  }
  {
    // Not fully replicated.
    ShardingSpecRef sharding = ConcreteEvenShardingSpec::Create(
        /*num_shards=*/2, Shape({30}), Shape({15}),
        /*is_fully_replicated=*/false);

    EXPECT_THAT(sharding->UniqueIndexDomains(Shape({30})),
                absl_testing::StatusIs(
                    tsl::error::INVALID_ARGUMENT,
                    HasSubstr("ConcreteEvenShardingSpec does not have index "
                              "domain information")));
    EXPECT_THAT(sharding->ShardToUniqueIndexDomainIndex(),
                absl_testing::StatusIs(
                    tsl::error::INVALID_ARGUMENT,
                    HasSubstr("ConcreteEvenShardingSpec does not have index "
                              "domain information")));
  }
}

TEST_P(ConcreteEvenShardingSpecTest, Hash) {
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      *ConcreteEvenShardingSpec::Create(
          /*num_shards=*/2, Shape({30}), Shape({30}),
          /*is_fully_replicated=*/true),
      *ConcreteEvenShardingSpec::Create(/*num_shards=*/2, Shape({30}),
                                        Shape({15}),
                                        /*is_fully_replicated=*/false),
      *ConcreteEvenShardingSpec::Create(
          /*num_shards=*/3, Shape({30}), Shape({10}),
          /*is_fully_replicated=*/false),
  }));
}

TEST_P(SingleDeviceShardingSpecTest, ToSharding) {
  ShardingSpecRef spec = SingleDeviceShardingSpec::Create();

  ASSERT_OK_AND_ASSIGN(ShardingRef sharding,
                       spec->ToSharding(GetDevices({0}), MemoryKind("device")));
  EXPECT_EQ(sharding->sharding_spec(), spec);

  EXPECT_THAT(spec->ToSharding(GetDevices({0, 1}), MemoryKind("device")),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Non-shared_ptr instance fallback.
  std::unique_ptr<SingleDeviceShardingSpec> non_shared_spec =
      SingleDeviceShardingSpec::Create();
  ASSERT_OK_AND_ASSIGN(
      ShardingRef non_shared_sharding,
      non_shared_spec->ToSharding(GetDevices({0}), MemoryKind("device")));
  EXPECT_EQ(*non_shared_sharding->sharding_spec(), *non_shared_spec);
}

TEST_P(OpaqueShardingSpecTest, ToSharding) {
  ShardingSpecRef spec = OpaqueShardingSpec::Create(2);

  ASSERT_OK_AND_ASSIGN(
      ShardingRef sharding,
      spec->ToSharding(GetDevices({0, 1}), MemoryKind("device")));
  EXPECT_EQ(sharding->sharding_spec(), spec);

  EXPECT_THAT(spec->ToSharding(GetDevices({0}), MemoryKind("device")),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Non-shared_ptr instance fallback.
  std::unique_ptr<OpaqueShardingSpec> non_shared_spec =
      OpaqueShardingSpec::Create(2);
  ASSERT_OK_AND_ASSIGN(
      ShardingRef non_shared_sharding,
      non_shared_spec->ToSharding(GetDevices({0, 1}), MemoryKind("device")));
  EXPECT_EQ(non_shared_sharding->sharding_spec()->num_shards(),
            non_shared_spec->num_shards());
}

TEST_P(ConcreteShardingSpecTest, ToSharding) {
  ShardingSpecRef spec = ConcreteShardingSpec::Create(
      Shape({10, 20}),
      {Shape({5, 20}), Shape({5, 20}), Shape({5, 20}), Shape({5, 20})});

  ASSERT_OK_AND_ASSIGN(
      ShardingRef sharding,
      spec->ToSharding(GetDevices({0, 1, 2, 3}), MemoryKind("device")));
  EXPECT_EQ(sharding->sharding_spec(), spec);

  EXPECT_THAT(spec->ToSharding(GetDevices({0, 1}), MemoryKind("device")),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Non-shared_ptr instance fallback.
  std::unique_ptr<ConcreteShardingSpec> non_shared_spec =
      ConcreteShardingSpec::Create(
          Shape({10, 20}),
          {Shape({5, 20}), Shape({5, 20}), Shape({5, 20}), Shape({5, 20})});
  ASSERT_OK_AND_ASSIGN(ShardingRef non_shared_sharding,
                       non_shared_spec->ToSharding(GetDevices({0, 1, 2, 3}),
                                                   MemoryKind("device")));
  EXPECT_EQ(*non_shared_sharding->sharding_spec(), *non_shared_spec);
}

TEST_P(ConcreteEvenShardingSpecTest, ToSharding) {
  ShardingSpecRef spec =
      ConcreteEvenShardingSpec::Create(4, Shape({10, 20}), Shape({5, 20}));

  ASSERT_OK_AND_ASSIGN(
      ShardingRef sharding,
      spec->ToSharding(GetDevices({0, 1, 2, 3}), MemoryKind("device")));
  EXPECT_EQ(sharding->sharding_spec(), spec);

  EXPECT_THAT(spec->ToSharding(GetDevices({0, 1}), MemoryKind("device")),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Non-shared_ptr instance fallback.
  std::unique_ptr<ConcreteEvenShardingSpec> non_shared_spec =
      ConcreteEvenShardingSpec::Create(4, Shape({10, 20}), Shape({5, 20}));
  ASSERT_OK_AND_ASSIGN(ShardingRef non_shared_sharding,
                       non_shared_spec->ToSharding(GetDevices({0, 1, 2, 3}),
                                                   MemoryKind("device")));
  EXPECT_EQ(*non_shared_sharding->sharding_spec(), *non_shared_spec);
}

TEST_P(SingleDeviceShardingSpecTest, SliceValidDomainReusesSpec) {
  ShardingSpecRef spec = SingleDeviceShardingSpec::Create();

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({10, 20}), IndexDomain(Index({2, 5}), Shape({4, 6}))));
  EXPECT_EQ(result.sharding_spec, spec);
  EXPECT_THAT(result.shard_indices, Eq(std::nullopt));
}

TEST_P(SingleDeviceShardingSpecTest, SliceScalarReusesSpec) {
  ShardingSpecRef spec = SingleDeviceShardingSpec::Create();

  ASSERT_OK_AND_ASSIGN(const ShardingSpec::SliceResult result,
                       spec->Slice(Shape({}), IndexDomain(Shape({}))));
  EXPECT_EQ(result.sharding_spec, spec);
  EXPECT_THAT(result.shard_indices, Eq(std::nullopt));
}

TEST_P(SingleDeviceShardingSpecTest, SliceUnownedSpecReturnsEqualSpec) {
  std::unique_ptr<SingleDeviceShardingSpec> spec =
      SingleDeviceShardingSpec::Create();

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({10}), IndexDomain(Index({1}), Shape({3}))));
  EXPECT_EQ(*result.sharding_spec, *spec);
  EXPECT_THAT(result.shard_indices, Eq(std::nullopt));
}

TEST_P(SingleDeviceShardingSpecTest, SliceOutOfBoundsFails) {
  ShardingSpecRef spec = SingleDeviceShardingSpec::Create();

  EXPECT_THAT(
      spec->Slice(Shape({10}), IndexDomain(Index({8}), Shape({4}))),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("out of bounds")));
}

TEST_P(SingleDeviceShardingSpecTest, SliceRankMismatchFails) {
  ShardingSpecRef spec = SingleDeviceShardingSpec::Create();

  EXPECT_THAT(spec->Slice(Shape({10}), IndexDomain(Shape({2, 2}))),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(SingleDeviceShardingSpecTest, SliceEmptyDomainFails) {
  ShardingSpecRef spec = SingleDeviceShardingSpec::Create();

  EXPECT_THAT(
      spec->Slice(Shape({10}), IndexDomain(Index({2}), Shape({0}))),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-empty")));
}

TEST_P(OpaqueShardingSpecTest, SliceFails) {
  ShardingSpecRef spec = OpaqueShardingSpec::Create(2);

  EXPECT_THAT(spec->Slice(Shape({10}), IndexDomain(Shape({5}))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not have index domain information")));
}

TEST_P(ConcreteShardingSpecTest, SliceAllShardsReturnsNulloptShardIndices) {
  ShardingSpecRef spec =
      ConcreteShardingSpec::Create(Shape({20}), {Shape({10}), Shape({10})},
                                   std::vector<IndexDomain>{
                                       IndexDomain(Index({0}), Shape({10})),
                                       IndexDomain(Index({10}), Shape({10})),
                                   });

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({20}), IndexDomain(Index({3}), Shape({14}))));
  EXPECT_THAT(result.shard_indices, Eq(std::nullopt));
  EXPECT_EQ(*result.sharding_spec, *ConcreteShardingSpec::Create(
                                       Shape({14}), {Shape({7}), Shape({7})},
                                       std::vector<IndexDomain>{
                                           IndexDomain(Index({0}), Shape({7})),
                                           IndexDomain(Index({7}), Shape({7})),
                                       }));
}

TEST_P(ConcreteShardingSpecTest, SliceSubsetPreservesParentOrder) {
  ShardingSpecRef spec = ConcreteShardingSpec::Create(
      Shape({40}), {Shape({10}), Shape({10}), Shape({10}), Shape({10})},
      std::vector<IndexDomain>{
          IndexDomain(Index({20}), Shape({10})),
          IndexDomain(Index({0}), Shape({10})),
          IndexDomain(Index({30}), Shape({10})),
          IndexDomain(Index({10}), Shape({10})),
      });

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({40}), IndexDomain(Index({5}), Shape({20}))));
  EXPECT_THAT(result.shard_indices, Optional(ElementsAre(0, 1, 3)));
  EXPECT_EQ(*result.sharding_spec,
            *ConcreteShardingSpec::Create(
                Shape({20}), {Shape({5}), Shape({5}), Shape({10})},
                std::vector<IndexDomain>{
                    IndexDomain(Index({15}), Shape({5})),
                    IndexDomain(Index({0}), Shape({5})),
                    IndexDomain(Index({5}), Shape({10})),
                }));
}

TEST_P(ConcreteShardingSpecTest,
       SliceSingleShardCoveringFullSliceReturnsSingleDeviceSpec) {
  ShardingSpecRef spec =
      ConcreteShardingSpec::Create(Shape({20}), {Shape({10}), Shape({10})},
                                   std::vector<IndexDomain>{
                                       IndexDomain(Index({0}), Shape({10})),
                                       IndexDomain(Index({10}), Shape({10})),
                                   });

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({20}), IndexDomain(Index({12}), Shape({5}))));
  EXPECT_THAT(result.shard_indices, Optional(ElementsAre(1)));
  EXPECT_EQ(*result.sharding_spec, *SingleDeviceShardingSpec::Create());
}

TEST_P(ConcreteShardingSpecTest,
       SliceSingleShardPartiallyCoveringGappedSliceReturnsConcreteSpec) {
  ShardingSpecRef spec =
      ConcreteShardingSpec::Create(Shape({64}), {Shape({16}), Shape({16})},
                                   std::vector<IndexDomain>{
                                       IndexDomain(Index({0}), Shape({16})),
                                       IndexDomain(Index({48}), Shape({16})),
                                   });

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({64}), IndexDomain(Index({8}), Shape({16}))));
  EXPECT_THAT(result.shard_indices, Optional(ElementsAre(0)));
  EXPECT_EQ(*result.sharding_spec, *ConcreteShardingSpec::Create(
                                       Shape({16}), {Shape({8})},
                                       std::vector<IndexDomain>{
                                           IndexDomain(Index({0}), Shape({8})),
                                       }));
}

TEST_P(ConcreteShardingSpecTest, SliceDisjointFromAllShardsFails) {
  ShardingSpecRef spec =
      ConcreteShardingSpec::Create(Shape({64}), {Shape({16}), Shape({16})},
                                   std::vector<IndexDomain>{
                                       IndexDomain(Index({0}), Shape({16})),
                                       IndexDomain(Index({48}), Shape({16})),
                                   });

  EXPECT_THAT(spec->Slice(Shape({64}), IndexDomain(Index({16}), Shape({16}))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not intersect any shard")));
}

TEST_P(ConcreteShardingSpecTest, SliceWithoutIndexDomainsFails) {
  ShardingSpecRef spec =
      ConcreteShardingSpec::Create(Shape({20}), {Shape({10}), Shape({10})});
  EXPECT_THAT(spec->Slice(Shape({20}), IndexDomain(Shape({5}))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not have index domain information")));
}

TEST_P(ConcreteShardingSpecTest, SliceAddressableOnlyFails) {
  ShardingRef sharding = ConcreteSharding::Create(
      GetDevices({0, 1, 2, 3, 4, 5}), MemoryKind(), Shape({60}),
      {Shape({10}), Shape({10}), Shape({10}), Shape({10})},
      std::vector<IndexDomain>{
          IndexDomain(Index({0}), Shape({10})),
          IndexDomain(Index({10}), Shape({10})),
          IndexDomain(Index({20}), Shape({10})),
          IndexDomain(Index({30}), Shape({10})),
      });

  EXPECT_THAT(
      sharding->sharding_spec()->Slice(Shape({60}), IndexDomain(Shape({10}))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("addressable index domains")));
}

TEST_P(ConcreteShardingSpecTest, SliceMismatchedShapeFails) {
  ShardingSpecRef spec = ConcreteShardingSpec::Create(
      Shape({20}), {Shape({20})},
      std::vector<IndexDomain>{IndexDomain(Shape({20}))});

  EXPECT_THAT(spec->Slice(Shape({10}), IndexDomain(Shape({5}))),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(ConcreteShardingSpecTest, SliceEmptyDomainFails) {
  ShardingSpecRef spec = ConcreteShardingSpec::Create(
      Shape({20}), {Shape({20})},
      std::vector<IndexDomain>{IndexDomain(Shape({20}))});

  EXPECT_THAT(
      spec->Slice(Shape({20}), IndexDomain(Shape({0}))),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-empty")));
}

TEST_P(ConcreteEvenShardingSpecTest,
       SliceFullyReplicatedReturnsConcreteEvenSpec) {
  ShardingSpecRef spec = ConcreteEvenShardingSpec::Create(
      4, Shape({10, 20}), Shape({10, 20}), /*is_fully_replicated=*/true);

  ASSERT_OK_AND_ASSIGN(
      const ShardingSpec::SliceResult result,
      spec->Slice(Shape({10, 20}), IndexDomain(Index({2, 4}), Shape({3, 8}))));
  EXPECT_THAT(result.shard_indices, Eq(std::nullopt));
  EXPECT_EQ(*result.sharding_spec,
            *ConcreteEvenShardingSpec::Create(4, Shape({3, 8}), Shape({3, 8}),
                                              /*is_fully_replicated=*/true));
  EXPECT_THAT(result.sharding_spec->IndexDomains(Shape({3, 8})),
              IsOkAndHolds(ElementsAre(
                  IndexDomain(Shape({3, 8})), IndexDomain(Shape({3, 8})),
                  IndexDomain(Shape({3, 8})), IndexDomain(Shape({3, 8})))));
}

TEST_P(ConcreteEvenShardingSpecTest, SliceNonReplicatedFails) {
  ShardingSpecRef spec = ConcreteEvenShardingSpec::Create(
      4, Shape({10, 20}), Shape({5, 20}), /*is_fully_replicated=*/false);

  EXPECT_THAT(spec->Slice(Shape({10, 20}), IndexDomain(Shape({5, 20}))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not have index domain information")));
}

TEST_P(ConcreteEvenShardingSpecTest, SliceMismatchedShapeFails) {
  ShardingSpecRef spec = ConcreteEvenShardingSpec::Create(
      2, Shape({10}), Shape({10}), /*is_fully_replicated=*/true);

  EXPECT_THAT(spec->Slice(Shape({20}), IndexDomain(Shape({5}))),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(ConcreteEvenShardingSpecTest, SliceEmptyDomainFails) {
  ShardingSpecRef spec = ConcreteEvenShardingSpec::Create(
      2, Shape({10}), Shape({10}), /*is_fully_replicated=*/true);

  EXPECT_THAT(
      spec->Slice(Shape({10}), IndexDomain(Shape({0}))),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-empty")));
}

INSTANTIATE_TEST_SUITE_P(NumShards, SingleDeviceShardingSpecTest,
                         testing::Values(ShardingSpecTestParam{
                             /*num_shards=*/6}));
INSTANTIATE_TEST_SUITE_P(NumShards, OpaqueShardingSpecTest,
                         testing::Values(ShardingSpecTestParam{
                             /*num_shards=*/6}));
INSTANTIATE_TEST_SUITE_P(NumShards, ConcreteShardingSpecTest,
                         testing::Values(ShardingSpecTestParam{
                             /*num_shards=*/6}));
INSTANTIATE_TEST_SUITE_P(NumShards, ConcreteEvenShardingSpecTest,
                         testing::Values(ShardingSpecTestParam{
                             /*num_shards=*/6}));

}  // namespace
}  // namespace ifrt
}  // namespace xla
