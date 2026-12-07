/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/shape_util.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "google/protobuf/text_format.h"
#include "xla/hlo/testlib/test.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/permutation_util.h"
#include "xla/shape.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

TEST(ShapeUtilTest, GetDimensionHelperCanNegativeIndex) {
  Shape matrix = ShapeUtil::MakeShape(F32, {2, 3});
  EXPECT_EQ(3, ShapeUtil::GetDimension(matrix, -1));
  EXPECT_EQ(2, ShapeUtil::GetDimension(matrix, -2));
}

TEST(ShapeUtilTest, GetDimensionHelperExampleInDocumentationTest) {
  auto shape = ShapeUtil::MakeShape(F32, {1, 2, 3, 4});
  ASSERT_EQ(4, ShapeUtil::GetDimension(shape, -1));
}

TEST(ShapeUtilTest, NegativeIndexOobFails) {
  Shape matrix = ShapeUtil::MakeShape(F32, {2, 3});
  ASSERT_DEATH(ShapeUtil::GetDimension(matrix, -3), "dimension_number >= 0");
}

TEST(ShapeUtilTest, CreateRank3DimensionVectorFromShape) {
  Shape shape = ShapeUtil::MakeShape(F32, {3, 2, 7});
  DimensionVector dimensions = ShapeUtil::CreateDimensionVectorFromShape(shape);
  EXPECT_THAT(dimensions, ElementsAre(3, 2, 7));
}

TEST(ShapeUtilTest, Rank1DimensionIndexing) {
  Shape shape = ShapeUtil::MakeShape(F32, {3});
  ASSERT_EQ(3, shape.dimensions(0));
}

TEST(ShapeUtilTest, Rank2DimensionIndexing) {
  Shape shape = ShapeUtil::MakeShape(F32, {3, 2});
  ASSERT_EQ(2, shape.dimensions(1));
  ASSERT_EQ(3, shape.dimensions(0));
}

TEST(ShapeUtilTest, Rank3DimensionIndexing) {
  Shape shape = ShapeUtil::MakeShape(F32, {3, 2, 7});
  ASSERT_EQ(7, shape.dimensions(2));
  ASSERT_EQ(2, shape.dimensions(1));
  ASSERT_EQ(3, shape.dimensions(0));
}

TEST(ShapeUtilTest, Rank4DimensionIndexing) {
  Shape shape = ShapeUtil::MakeShape(F32, {3, 2, 7, 8});
  ASSERT_EQ(8, shape.dimensions(3));
  ASSERT_EQ(7, shape.dimensions(2));
  ASSERT_EQ(2, shape.dimensions(1));
  ASSERT_EQ(3, shape.dimensions(0));
}

TEST(ShapeUtilTest, CompatibleIdenticalShapes) {
  Shape shape1 = ShapeUtil::MakeShape(F32, {3, 2});
  Shape shape2 = ShapeUtil::MakeShape(F32, {3, 2});
  ASSERT_TRUE(ShapeUtil::Compatible(shape1, shape2));
}

TEST(ShapeUtilTest, TokenCompatibility) {
  EXPECT_TRUE(ShapeUtil::Compatible(ShapeUtil::MakeTokenShape(),
                                    ShapeUtil::MakeTokenShape()));
  EXPECT_FALSE(ShapeUtil::Compatible(ShapeUtil::MakeTokenShape(),
                                     ShapeUtil::MakeShape(F32, {})));
  EXPECT_FALSE(ShapeUtil::Compatible(ShapeUtil::MakeShape(F32, {}),
                                     ShapeUtil::MakeTokenShape()));
  EXPECT_TRUE(ShapeUtil::Compatible(
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeTokenShape()}),
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeTokenShape()})));
}

TEST(ShapeUtilTest, TokensEqualShapes) {
  EXPECT_TRUE(ShapeUtil::Equal(ShapeUtil::MakeTokenShape(),
                               ShapeUtil::MakeTokenShape()));
  EXPECT_FALSE(ShapeUtil::Equal(ShapeUtil::MakeTokenShape(),
                                ShapeUtil::MakeShape(F32, {})));
  EXPECT_FALSE(ShapeUtil::Equal(ShapeUtil::MakeShape(F32, {}),
                                ShapeUtil::MakeTokenShape()));
  EXPECT_TRUE(ShapeUtil::Equal(
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeTokenShape(),
           ShapeUtil::MakeShapeWithDenseLayout(S32, {3, 4}, {0, 1})}),
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeTokenShape(),
           ShapeUtil::MakeShapeWithDenseLayout(S32, {3, 4}, {0, 1})})));
  EXPECT_FALSE(ShapeUtil::Equal(
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeTokenShape(),
           ShapeUtil::MakeShapeWithDenseLayout(S32, {3, 4}, {0, 1})}),
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeTokenShape(),
           ShapeUtil::MakeShapeWithDenseLayout(S32, {3, 4}, {1, 0})})));
}

TEST(ShapeUtilTest, CompatibleNotIdenticalShapes) {
  Shape shape_1 = ShapeUtil::MakeShape(F32, {3, 2});
  auto layout_1 = shape_1.mutable_layout();
  layout_1->clear_minor_to_major();
  layout_1->add_minor_to_major(0);
  layout_1->add_minor_to_major(1);

  Shape shape_2 = ShapeUtil::MakeShape(F32, {3, 2});
  auto layout_2 = shape_2.mutable_layout();
  layout_2->clear_minor_to_major();
  layout_2->add_minor_to_major(1);
  layout_2->add_minor_to_major(0);

  EXPECT_FALSE(ShapeUtil::Equal(shape_1, shape_2));
  EXPECT_TRUE(ShapeUtil::Compatible(shape_1, shape_2));
}

TEST(ShapeUtilTest, CompatibleIgnoringFpPrecision) {
  Shape shape1 = ShapeUtil::MakeShape(BF16, {3, 2});
  Shape shape2 = ShapeUtil::MakeShape(F32, {3, 2});
  ASSERT_TRUE(ShapeUtil::CompatibleIgnoringFpPrecision(shape1, shape2));
}

TEST(ShapeUtilTest, IncompatibleIgnoringFpPrecision) {
  Shape shape1 = ShapeUtil::MakeShape(BF16, {3, 2});
  Shape shape2 = ShapeUtil::MakeShape(F32, {2, 2});
  ASSERT_FALSE(ShapeUtil::CompatibleIgnoringFpPrecision(shape1, shape2));
}

TEST(ShapeUtilTest, IncompatibleDifferentElementShapes) {
  Shape shape_1 = ShapeUtil::MakeShape(F32, {3, 2});
  Shape shape_2 = ShapeUtil::MakeShape(PRED, {3, 2});
  EXPECT_FALSE(ShapeUtil::Compatible(shape_1, shape_2));
}

TEST(ShapeUtilTest, EqualIgnoringFpPrecision) {
  EXPECT_TRUE(ShapeUtil::EqualIgnoringFpPrecision(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 3}, {0, 1}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {4, 3}, {0, 1})));
}

TEST(ShapeUtilTest, UnequalIgnoringFpPrecision) {
  EXPECT_FALSE(ShapeUtil::EqualIgnoringFpPrecision(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 3}, {0, 1}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {3, 4}, {0, 1})));
  EXPECT_FALSE(ShapeUtil::EqualIgnoringFpPrecision(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 4}, {0, 1}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {3, 4}, {1, 0})));
  EXPECT_FALSE(ShapeUtil::EqualIgnoringFpPrecision(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 3}, {0, 1}),
      ShapeUtil::MakeShapeWithDenseLayout(PRED, {4, 3}, {0, 1})));
}

TEST(ShapeUtilTest, EqualIgnoringElementType) {
  EXPECT_TRUE(ShapeUtil::EqualIgnoringElementType(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 3}, {0, 1}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {4, 3}, {0, 1})));
  EXPECT_TRUE(ShapeUtil::EqualIgnoringElementType(
      ShapeUtil::MakeShapeWithDenseLayout(S32, {4, 3}, {0, 1}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {4, 3}, {0, 1})));
  EXPECT_TRUE(ShapeUtil::EqualIgnoringElementType(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 3}, {0, 1}),
      ShapeUtil::MakeShapeWithDenseLayout(PRED, {4, 3}, {0, 1})));
}

TEST(ShapeUtilTest, UnequalIgnoringElementType) {
  EXPECT_FALSE(ShapeUtil::EqualIgnoringElementType(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 3}, {0, 1}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {3, 4}, {0, 1})));
  EXPECT_FALSE(ShapeUtil::EqualIgnoringElementType(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 4}, {0, 1}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {3, 4}, {1, 0})));
}

TEST(ShapeUtilTest, EqualDynamicShapes) {
  EXPECT_TRUE(
      ShapeUtil::Equal(ShapeUtil::MakeShape(F32, {4, 3}, {true, false}),
                       ShapeUtil::MakeShape(F32, {4, 3}, {true, false})));
  EXPECT_FALSE(
      ShapeUtil::Equal(ShapeUtil::MakeShape(F32, {4, 3}, {true, false}),
                       ShapeUtil::MakeShape(F32, {4, 3}, {false, false})));
  EXPECT_FALSE(ShapeUtil::Equal(
      ShapeUtil::MakeShape(F32, {Shape::kUnboundedSize}, {true}),
      ShapeUtil::MakeShape(F32, {2}, {true})));
}

TEST(ShapeUtilTest, CompatibleDynamicShapes) {
  Shape shape_a = ShapeUtil::MakeShape(F32, {4, 3}, {true, false});
  *shape_a.mutable_layout() = Layout({1, 0});
  Shape shape_b = ShapeUtil::MakeShape(F32, {4, 3}, {true, false});
  *shape_b.mutable_layout() = Layout({0, 1});
  Shape shape_c = ShapeUtil::MakeShape(F32, {4, 3}, {false, true});
  *shape_c.mutable_layout() = Layout({0, 1});

  EXPECT_TRUE(ShapeUtil::Compatible(shape_a, shape_a));
  EXPECT_TRUE(ShapeUtil::Compatible(shape_a, shape_b));
  EXPECT_TRUE(ShapeUtil::Compatible(shape_a, shape_c));
}

TEST(ShapeUtilTest, CompatibleTuples) {
  Shape tuple1 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {3, 2}), ShapeUtil::MakeShape(PRED, {4, 5})});
  Shape tuple2 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {3, 2}), ShapeUtil::MakeShape(PRED, {4, 5})});
  EXPECT_TRUE(ShapeUtil::Compatible(tuple1, tuple2));
}

TEST(ShapeUtilTest, IsPrefix) {
  Shape f32_scalar = ShapeUtil::MakeShape(F32, {});
  Shape s32_scalar = ShapeUtil::MakeShape(S32, {});
  Shape f32_vector = ShapeUtil::MakeShape(F32, {4});

  // Same shapes
  EXPECT_TRUE(ShapeUtil::IsPrefix(f32_scalar, f32_scalar));

  // Different non-tuple shapes
  EXPECT_FALSE(ShapeUtil::IsPrefix(f32_scalar, s32_scalar));
  EXPECT_FALSE(ShapeUtil::IsPrefix(f32_scalar, f32_vector));

  // Tuples
  Shape empty_tuple = ShapeUtil::MakeTupleShape({});
  Shape tuple_f32_scalar = ShapeUtil::MakeTupleShape({f32_scalar});
  Shape tuple_f32_scalar_f32_vector =
      ShapeUtil::MakeTupleShape({f32_scalar, f32_vector});

  // Empty tuple is prefix of any tuple
  EXPECT_TRUE(ShapeUtil::IsPrefix(empty_tuple, tuple_f32_scalar));
  EXPECT_TRUE(ShapeUtil::IsPrefix(empty_tuple, tuple_f32_scalar_f32_vector));

  // Prefix match
  EXPECT_TRUE(
      ShapeUtil::IsPrefix(tuple_f32_scalar, tuple_f32_scalar_f32_vector));

  // Not prefix (larger)
  EXPECT_FALSE(
      ShapeUtil::IsPrefix(tuple_f32_scalar_f32_vector, tuple_f32_scalar));

  // Mismatched element in tuple
  Shape tuple_s32_scalar = ShapeUtil::MakeTupleShape({s32_scalar});
  EXPECT_FALSE(
      ShapeUtil::IsPrefix(tuple_s32_scalar, tuple_f32_scalar_f32_vector));

  // Nested tuples
  Shape nested_tuple1 = ShapeUtil::MakeTupleShape({tuple_f32_scalar});
  Shape nested_tuple2 =
      ShapeUtil::MakeTupleShape({tuple_f32_scalar_f32_vector});
  EXPECT_TRUE(ShapeUtil::IsPrefix(nested_tuple1, nested_tuple2));
}

TEST(ShapeUtilTest, MakeMaybeTupleShape) {
  Shape s1 = ShapeUtil::MakeValidatedMaybeTupleShape(
                 {ShapeUtil::MakeValidatedShape(F32, {3, 2}).value()})
                 .value();
  EXPECT_TRUE(ShapeUtil::Compatible(s1, ShapeUtil::MakeShape(F32, {3, 2})));
}

TEST(ShapeUtilTest, CompatibleTuplesIgnoringFpPrecision) {
  Shape tuple1 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(BF16, {3, 2}), ShapeUtil::MakeShape(F32, {4, 5})});
  Shape tuple2 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F64, {3, 2}), ShapeUtil::MakeShape(BF16, {4, 5})});
  EXPECT_TRUE(ShapeUtil::CompatibleIgnoringFpPrecision(tuple1, tuple2));
}

TEST(ShapeUtilTest, IncompatibleTuplesWithSwappedElements) {
  Shape tuple1 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(PRED, {4, 5}), ShapeUtil::MakeShape(F32, {3, 2})});
  Shape tuple2 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {3, 2}), ShapeUtil::MakeShape(PRED, {4, 5})});
  EXPECT_FALSE(ShapeUtil::Compatible(tuple1, tuple2));
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringElementType(tuple1, tuple2));
}

TEST(ShapeUtilTest, IncompatibleTuplesIgnoringFpPrecision) {
  Shape tuple1 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(BF16, {4, 5}), ShapeUtil::MakeShape(F32, {3, 2})});
  Shape tuple2 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {3, 2}), ShapeUtil::MakeShape(BF16, {4, 5})});
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringFpPrecision(tuple1, tuple2));
}

TEST(ShapeUtilTest, IncompatibleTuplesWithDifferentPrimitiveType) {
  Shape tuple1 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(PRED, {4, 5}), ShapeUtil::MakeShape(F32, {3, 2})});
  Shape tuple2 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(PRED, {4, 5}), ShapeUtil::MakeShape(S32, {3, 2})});
  EXPECT_FALSE(ShapeUtil::Compatible(tuple1, tuple2));
  EXPECT_TRUE(ShapeUtil::CompatibleIgnoringElementType(tuple1, tuple2));
}

TEST(ShapeUtilTest, IncompatibleTuplesWithDifferentDimensions) {
  Shape tuple1 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(PRED, {4, 5}), ShapeUtil::MakeShape(F32, {3, 2})});
  Shape tuple2 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(PRED, {4, 5}), ShapeUtil::MakeShape(F32, {4, 2})});
  EXPECT_FALSE(ShapeUtil::Compatible(tuple1, tuple2));
}

TEST(ShapeUtilTest, IncompatibleScalarVsTuple) {
  Shape shape1 = ShapeUtil::MakeShape(F32, {});
  Shape shape2 = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {3, 2}), ShapeUtil::MakeShape(U32, {})});
  EXPECT_FALSE(ShapeUtil::Compatible(shape1, shape2));
  EXPECT_FALSE(ShapeUtil::Compatible(shape2, shape1));
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringElementType(shape1, shape2));
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringElementType(shape2, shape1));
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringFpPrecision(shape1, shape2));
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringFpPrecision(shape2, shape1));
}

TEST(ShapeUtilTest, OpaqueVsArray) {
  Shape shape1 = ShapeUtil::MakeShape(F32, {5, 7});
  Shape shape2 = ShapeUtil::MakeOpaqueShape();
  EXPECT_FALSE(ShapeUtil::Compatible(shape1, shape2));
  EXPECT_FALSE(ShapeUtil::Compatible(shape2, shape1));
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringFpPrecision(shape1, shape2));
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringFpPrecision(shape2, shape1));
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringElementType(shape1, shape2));
  EXPECT_FALSE(ShapeUtil::CompatibleIgnoringElementType(shape2, shape1));
}

TEST(ShapeUtilTest, ScalarDefaultLayoutEqualsScalarEmptyMin2Maj) {
  Shape scalar_default_layout = ShapeUtil::MakeShape(F32, {});
  ASSERT_TRUE(scalar_default_layout.has_layout())
      << ShapeUtil::HumanStringWithLayout(scalar_default_layout);

  const Shape scalar_empty_min2maj =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {}, {});
  ASSERT_TRUE(scalar_empty_min2maj.has_layout())
      << ShapeUtil::HumanStringWithLayout(scalar_empty_min2maj);

  EXPECT_TRUE(ShapeUtil::Equal(scalar_default_layout, scalar_empty_min2maj));
}

TEST(ShapeUtilTest, ByteSizeOfWithoutPadding) {
  EXPECT_EQ(4, ShapeUtil::ByteSizeOfPrimitiveType(F32));
  EXPECT_EQ(4, ShapeUtil::ByteSizeOf(ShapeUtil::MakeShape(F32, {})));
  EXPECT_EQ(800, ShapeUtil::ByteSizeOf(ShapeUtil::MakeShape(F32, {10, 20})));

  EXPECT_EQ(8, ShapeUtil::ByteSizeOfPrimitiveType(F64));
  EXPECT_EQ(8, ShapeUtil::ByteSizeOf(ShapeUtil::MakeShape(F64, {})));
  EXPECT_EQ(1600, ShapeUtil::ByteSizeOf(ShapeUtil::MakeShape(F64, {10, 20})));

  EXPECT_EQ(8, ShapeUtil::ByteSizeOfPrimitiveType(C64));
  EXPECT_EQ(8, ShapeUtil::ByteSizeOf(ShapeUtil::MakeShape(C64, {})));
  EXPECT_EQ(1600, ShapeUtil::ByteSizeOf(ShapeUtil::MakeShape(C64, {10, 20})));
}

TEST(ShapeUtilTest, ByteSizeOfElementsRecursive) {
  EXPECT_EQ(
      4 * 2,
      ShapeUtil::ByteSizeOfElementsRecursive(ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShape(S32, {}), ShapeUtil::MakeShape(S32, {})})));
  EXPECT_EQ(4 * 16 * 32 * 64 + 16 * 32 * 64,
            ShapeUtil::ByteSizeOfElementsRecursive(ShapeUtil::MakeTupleShape(
                {ShapeUtil::MakeShape(S32, {16, 32, 64}),
                 ShapeUtil::MakeShape(S8, {16, 32, 64})})));
}

// Tests that ByteSizeOfElements aborts on integer overflow (b/333842830).
TEST(ShapeUtilTest, ByteSizeOfElementsOverflowWithElementSizeInBits) {
  // Case A: Element count fits in int64_t but total bits overflows.
  Shape shape_custom = ShapeUtil::MakeShape(S8, {1000000000, 1000000000});
  shape_custom.mutable_layout()->set_element_size_in_bits(64);
  EXPECT_DEATH(ShapeUtil::ByteSizeOfElements(shape_custom), "");

  // Case B: Sub-byte 4-bit element size where element count fits in int64_t but
  // total bits overflows.
  Shape shape_subbyte = ShapeUtil::MakeShape(S4, {1000000000, 3000000000LL});
  shape_subbyte.mutable_layout()->set_element_size_in_bits(4);
  EXPECT_DEATH(ShapeUtil::ByteSizeOfElements(shape_subbyte), "");
}

// Tests calculation of byte size for shapes with custom element_size_in_bits.
TEST(ShapeUtilTest, ByteSizeOfElementsWithElementSizeInBits) {
  // 4-bit sub-byte elements with total bits divisible by 8.
  Shape shape = ShapeUtil::MakeShape(S4, {10, 20});
  shape.mutable_layout()->set_element_size_in_bits(4);
  EXPECT_EQ(ShapeUtil::ByteSizeOfElements(shape), 100);

  // 3-bit sub-byte elements with total bits NOT divisible by 8 (verifies
  // ceiling division).
  Shape shape_odd = ShapeUtil::MakeShape(S4, {5});
  shape_odd.mutable_layout()->set_element_size_in_bits(3);
  EXPECT_EQ(ShapeUtil::ByteSizeOfElements(shape_odd), 2);

  // 1-bit elements: 17 elements -> 17 bits -> requires 3 bytes.
  Shape shape_1bit = ShapeUtil::MakeShape(PRED, {17});
  shape_1bit.mutable_layout()->set_element_size_in_bits(1);
  EXPECT_EQ(ShapeUtil::ByteSizeOfElements(shape_1bit), 3);

  // 2-bit elements: 7 elements -> 14 bits -> requires 2 bytes.
  Shape shape_2bit = ShapeUtil::MakeShape(S2, {7});
  shape_2bit.mutable_layout()->set_element_size_in_bits(2);
  EXPECT_EQ(ShapeUtil::ByteSizeOfElements(shape_2bit), 2);

  // 4-bit single element: 1 element -> 4 bits -> requires 1 byte.
  Shape shape_single = ShapeUtil::MakeShape(S4, {1});
  shape_single.mutable_layout()->set_element_size_in_bits(4);
  EXPECT_EQ(ShapeUtil::ByteSizeOfElements(shape_single), 1);
}

TEST(ShapeUtilTest, UnpackedByteStrides) {
  Shape shape1 = ShapeUtil::MakeShape(F32, {3, 5, 7});
  Shape shape2 = ShapeUtil::MakeShape(F16, {5, 7, 9});
  Shape shape3 = ShapeUtil::MakeShape(S4, {2, 4});
  shape3.mutable_layout()->set_element_size_in_bits(4);

  EXPECT_THAT(*ShapeUtil::UnpackedByteStrides(shape1), ElementsAre(140, 28, 4));
  EXPECT_THAT(*ShapeUtil::UnpackedByteStrides(shape2), ElementsAre(126, 18, 2));
  EXPECT_THAT(*ShapeUtil::UnpackedByteStrides(shape3), ElementsAre(4, 1));
}

TEST(ShapeUtilTest, ByteStridesFailsOnFractionalElementSize) {
  Shape shape = ShapeUtil::MakeShape(S4, {10, 20});
  shape.mutable_layout()->set_element_size_in_bits(4);
  EXPECT_THAT(ShapeUtil::ByteStrides(shape), std::nullopt);
}

TEST(ShapeUtilTest, NilShape) {
  EXPECT_TRUE(ShapeUtil::IsEmptyTuple(ShapeUtil::MakeNil()));
  EXPECT_FALSE(ShapeUtil::IsEmptyTuple(ShapeUtil::MakeShape(F32, {1, 2, 3})));
  EXPECT_FALSE(ShapeUtil::IsEmptyTuple(ShapeUtil::MakeShape(F32, {0, 1})));
  EXPECT_FALSE(ShapeUtil::IsEmptyTuple(
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(S32, {})})));
  EXPECT_FALSE(ShapeUtil::IsEmptyTuple(
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {0})})));
}

TEST(ShapeUtilTest, NestedTuple) {
  EXPECT_FALSE(ShapeUtil::IsNestedTuple(ShapeUtil::MakeTupleShape({})));
  EXPECT_FALSE(ShapeUtil::IsNestedTuple(
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(S32, {})})));
  EXPECT_TRUE(ShapeUtil::IsNestedTuple(
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeTupleShape({})})));
  EXPECT_FALSE(ShapeUtil::IsNestedTuple(ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(S32, {}), ShapeUtil::MakeShape(S32, {})})));
  EXPECT_TRUE(ShapeUtil::IsNestedTuple(ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(S32, {}), ShapeUtil::MakeTupleShape({})})));
  EXPECT_TRUE(ShapeUtil::IsNestedTuple(ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeTupleShape({}), ShapeUtil::MakeShape(S32, {})})));
  EXPECT_TRUE(ShapeUtil::IsNestedTuple(ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeTupleShape({}), ShapeUtil::MakeTupleShape({})})));
}

TEST(ShapeUtilTest, NestedTupleWithPtrs) {
  const Shape nil = ShapeUtil::MakeNil();
  const Shape s32 = ShapeUtil::MakeShape(S32, {});
  EXPECT_FALSE(ShapeUtil::IsNestedTuple(nil));
  EXPECT_FALSE(
      ShapeUtil::IsNestedTuple(ShapeUtil::MakeTupleShapeWithPtrs({&s32})));
  EXPECT_TRUE(
      ShapeUtil::IsNestedTuple(ShapeUtil::MakeTupleShapeWithPtrs({&nil})));
  EXPECT_FALSE(ShapeUtil::IsNestedTuple(
      ShapeUtil::MakeTupleShapeWithPtrs({&s32, &s32})));
  EXPECT_TRUE(ShapeUtil::IsNestedTuple(
      ShapeUtil::MakeTupleShapeWithPtrs({&s32, &nil})));
  EXPECT_TRUE(ShapeUtil::IsNestedTuple(
      ShapeUtil::MakeTupleShapeWithPtrs({&nil, &s32})));
  EXPECT_TRUE(ShapeUtil::IsNestedTuple(
      ShapeUtil::MakeTupleShapeWithPtrs({&nil, &nil})));
}

TEST(ShapeUtilTest, ElementsIn) {
  EXPECT_EQ(1, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {})));
  EXPECT_EQ(0, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {0})));
  EXPECT_EQ(1, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {1})));
  EXPECT_EQ(1, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {1, 1})));
  EXPECT_EQ(2, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {2})));
  EXPECT_EQ(2, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {2, 1})));
  EXPECT_EQ(15, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {3, 5})));
  EXPECT_EQ(0, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {3, 0, 5})));
  EXPECT_EQ(0, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {0, 3, 0})));
  EXPECT_EQ(15, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {1, 3, 5})));
  EXPECT_EQ(221, ShapeUtil::ElementsIn(ShapeUtil::MakeShape(S32, {13, 17})));
}

TEST(ShapeUtilTest, HasPrimitiveType) {
  EXPECT_TRUE(ShapeUtil::HasPrimitiveType(ShapeUtil::MakeShape(S32, {}), S32));
  EXPECT_FALSE(ShapeUtil::HasPrimitiveType(ShapeUtil::MakeShape(S32, {}), S16));
  EXPECT_TRUE(ShapeUtil::HasPrimitiveType(ShapeUtil::MakeShape(S32, {0}), S32));
  EXPECT_FALSE(ShapeUtil::HasPrimitiveType(ShapeUtil::MakeTupleShape({}), S32));
  EXPECT_TRUE(ShapeUtil::HasPrimitiveType(
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShape(S32, {}), ShapeUtil::MakeShape(S32, {})}),
      S32));
  EXPECT_TRUE(ShapeUtil::HasPrimitiveType(
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShape(S32, {}),
           ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(S16, {})})}),
      S16));
}

TEST(ShapeUtilTest, IsZeroElementArray) {
  EXPECT_FALSE(ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {})));
  EXPECT_TRUE(ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {0})));
  EXPECT_FALSE(ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {1})));
  EXPECT_FALSE(
      ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {1, 1})));
  EXPECT_FALSE(ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {2})));
  EXPECT_FALSE(
      ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {2, 1})));
  EXPECT_FALSE(
      ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {3, 5})));
  EXPECT_TRUE(
      ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {3, 0, 5})));
  EXPECT_TRUE(
      ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {0, 3, 0})));
  EXPECT_FALSE(
      ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {1, 3, 5})));
  EXPECT_FALSE(
      ShapeUtil::IsZeroElementArray(ShapeUtil::MakeShape(S32, {13, 17})));

  EXPECT_FALSE(ShapeUtil::IsZeroElementArray(ShapeUtil::MakeNil()));
  EXPECT_FALSE(ShapeUtil::IsZeroElementArray(ShapeUtil::MakeTupleShape({})));
  EXPECT_FALSE(ShapeUtil::IsZeroElementArray(
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(S32, {0, 3, 0})})));
}

TEST(ShapeUtilTest, SameDimensions) {
  EXPECT_TRUE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {}),
                                        ShapeUtil::MakeShape(S32, {})));
  EXPECT_TRUE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {}),
                                        ShapeUtil::MakeShape(F32, {})));
  EXPECT_TRUE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {1}),
                                        ShapeUtil::MakeShape(S32, {1})));
  EXPECT_TRUE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {0}),
                                        ShapeUtil::MakeShape(S32, {0})));
  EXPECT_TRUE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {2}),
                                        ShapeUtil::MakeShape(S32, {2})));
  EXPECT_FALSE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {1}),
                                         ShapeUtil::MakeShape(F32, {2})));
  EXPECT_FALSE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {0, 0}),
                                         ShapeUtil::MakeShape(F32, {0})));
  EXPECT_FALSE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {1}),
                                         ShapeUtil::MakeShape(F32, {1, 1})));
  EXPECT_FALSE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {}),
                                         ShapeUtil::MakeShape(F32, {1})));
  EXPECT_FALSE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {1}),
                                         ShapeUtil::MakeShape(F32, {1, 1})));
  EXPECT_FALSE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {1}),
                                         ShapeUtil::MakeShape(F32, {1, 0})));
  EXPECT_FALSE(ShapeUtil::SameDimensions(ShapeUtil::MakeShape(S32, {1, 1}),
                                         ShapeUtil::MakeShape(F32, {1, 2})));
}

TEST(ShapeUtilTest, GetSubshape) {
  // Test array shape.
  Shape array_shape = ShapeUtil::MakeShape(F32, {42, 42, 123});
  EXPECT_TRUE(
      ShapeUtil::Equal(array_shape, ShapeUtil::GetSubshape(array_shape, {})));
  EXPECT_TRUE(ShapeUtil::Equal(
      array_shape, *ShapeUtil::GetMutableSubshape(&array_shape, {})));

  // Test tuple shape.
  Shape tuple_shape =
      ShapeUtil::MakeTupleShape({array_shape, array_shape, array_shape});
  EXPECT_TRUE(
      ShapeUtil::Equal(tuple_shape, ShapeUtil::GetSubshape(tuple_shape, {})));
  EXPECT_TRUE(
      ShapeUtil::Equal(array_shape, ShapeUtil::GetSubshape(tuple_shape, {0})));
  EXPECT_TRUE(
      ShapeUtil::Equal(array_shape, ShapeUtil::GetSubshape(tuple_shape, {1})));
  EXPECT_TRUE(
      ShapeUtil::Equal(array_shape, ShapeUtil::GetSubshape(tuple_shape, {2})));

  // Test nested tuple shape.
  Shape nested_tuple_shape = ShapeUtil::MakeTupleShape(
      {array_shape, ShapeUtil::MakeTupleShape({array_shape, array_shape}),
       ShapeUtil::MakeTupleShape(
           {ShapeUtil::MakeTupleShape({array_shape, array_shape}),
            array_shape})});
  EXPECT_TRUE(ShapeUtil::Equal(nested_tuple_shape,
                               ShapeUtil::GetSubshape(nested_tuple_shape, {})));
  EXPECT_TRUE(ShapeUtil::Equal(
      array_shape, ShapeUtil::GetSubshape(nested_tuple_shape, {0})));
  EXPECT_TRUE(
      ShapeUtil::Equal(ShapeUtil::MakeTupleShape({array_shape, array_shape}),
                       ShapeUtil::GetSubshape(nested_tuple_shape, {1})));
  EXPECT_TRUE(
      ShapeUtil::Equal(ShapeUtil::MakeTupleShape({array_shape, array_shape}),
                       ShapeUtil::GetSubshape(nested_tuple_shape, {2, 0})));
}

TEST(ShapeUtilTest, IsLeafIndex) {
  // Test array shape.
  Shape array_shape = ShapeUtil::MakeShape(F32, {42, 42, 123});
  EXPECT_TRUE(ShapeUtil::IsLeafIndex(array_shape, {}));

  // Test tuple shape.
  Shape tuple_shape = ShapeUtil::MakeTupleShape({array_shape, array_shape});
  EXPECT_FALSE(ShapeUtil::IsLeafIndex(tuple_shape, {}));
  EXPECT_TRUE(ShapeUtil::IsLeafIndex(tuple_shape, {0}));
  EXPECT_TRUE(ShapeUtil::IsLeafIndex(tuple_shape, {1}));

  // Test nested tuple shape.
  Shape nested_tuple_shape = ShapeUtil::MakeTupleShape(
      {array_shape, ShapeUtil::MakeTupleShape({array_shape, array_shape}),
       ShapeUtil::MakeTupleShape(
           {ShapeUtil::MakeTupleShape({array_shape, array_shape}),
            array_shape})});
  EXPECT_FALSE(ShapeUtil::IsLeafIndex(nested_tuple_shape, {}));
  EXPECT_TRUE(ShapeUtil::IsLeafIndex(nested_tuple_shape, {0}));
  EXPECT_FALSE(ShapeUtil::IsLeafIndex(nested_tuple_shape, {1}));
  EXPECT_TRUE(ShapeUtil::IsLeafIndex(nested_tuple_shape, {1, 0}));
  EXPECT_TRUE(ShapeUtil::IsLeafIndex(nested_tuple_shape, {1, 1}));
}

TEST(ShapeUtilTest, ForEachSubshapeArray) {
  const Shape shape = ShapeUtil::MakeShape(F32, {2, 3});
  int calls = 0;
  ShapeUtil::ForEachSubshape(
      shape, [&calls, &shape](const Shape& subshape, const ShapeIndex& index) {
        EXPECT_EQ(&shape, &subshape);
        EXPECT_TRUE(index.empty());
        ++calls;
      });
  EXPECT_EQ(1, calls);
}

TEST(ShapeUtilTest, ForEachSubshapeNestedTuple) {
  const Shape shape = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {42}),
       ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {101}),
                                  ShapeUtil::MakeShape(PRED, {33})})});
  int calls = 0;
  ShapeUtil::ForEachSubshape(
      shape, [&calls, &shape](const Shape& subshape, const ShapeIndex& index) {
        EXPECT_TRUE(
            ShapeUtil::Equal(subshape, ShapeUtil::GetSubshape(shape, index)));
        if (calls == 0) {
          // Visitation should go from outside in.
          EXPECT_TRUE(index.empty());
        } else if (calls == 4) {
          // Last visitation should be to the array with 33 elements.
          EXPECT_EQ(33, ShapeUtil::ElementsIn(subshape));
        }
        ++calls;
      });
  EXPECT_EQ(5, calls);
}

TEST(ShapeUtilTest, ForEachMutableSubshapeNestedTuple) {
  Shape shape = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {42}),
       ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {101}),
                                  ShapeUtil::MakeShape(PRED, {33})})});
  int calls = 0;
  ShapeUtil::ForEachMutableSubshape(
      &shape, [&calls, &shape](const Shape* subshape, const ShapeIndex& index) {
        // Pointer values should be equal
        EXPECT_EQ(subshape, ShapeUtil::GetMutableSubshape(&shape, index));
        if (calls == 0) {
          // Visitation should go from outside in.
          EXPECT_TRUE(index.empty());
        } else if (calls == 4) {
          // Last visitation should be to the array with 33 elements.
          EXPECT_EQ(33, ShapeUtil::ElementsIn(*subshape));
        }
        ++calls;
      });
  EXPECT_EQ(5, calls);
}

TEST(ShapeUtilTest, ForEachMutableLeafShapeTest) {
  Shape shape = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {42}),
       ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {101}),
                                  ShapeUtil::MakeShape(PRED, {33})})});
  int calls = 0;
  ShapeUtil::ForEachMutableLeafShape(
      &shape, [&calls, &shape](const Shape* subshape, const ShapeIndex& index) {
        // Pointer values should be equal.
        EXPECT_EQ(subshape, ShapeUtil::GetMutableSubshape(&shape, index));
        // Visitation should go from outside in.
        if (calls == 0) {
          EXPECT_EQ(42, ShapeUtil::ElementsIn(*subshape));
        } else if (calls == 1) {
          EXPECT_EQ(101, ShapeUtil::ElementsIn(*subshape));
        } else if (calls == 2) {
          EXPECT_EQ(33, ShapeUtil::ElementsIn(*subshape));
        }
        ++calls;
      });
  EXPECT_EQ(3, calls);
}

TEST(ShapeUtilTest, InsertedOrDeleted1SizedDimensions) {
  Shape shape0 = ShapeUtil::MakeShape(S32, {9, 1, 4});
  Shape shape1 = ShapeUtil::MakeShape(S32, {1, 9, 4, 1});
  Shape shape2 = ShapeUtil::MakeShape(S32, {3, 1, 12});
  EXPECT_TRUE(
      ShapeUtil::InsertedOrDeleted1SizedDimensions(shape0, shape1).has_value());
  EXPECT_FALSE(
      ShapeUtil::InsertedOrDeleted1SizedDimensions(shape0, shape2).has_value());
}

TEST(ShapeUtilTest, ForEachIndex) {
  struct ShapeDimensionAndNumberInvocations {
    std::vector<int64_t> dimensions;
    int invocations;
  } test_data[] = {
      {{}, 1},     {{0}, 0},      {{16}, 16},          {{3, 0}, 0},
      {{0, 2}, 0}, {{4, 16}, 64}, {{6, 11, 17}, 1122}, {{6, 11, 5, 17}, 5610},
  };

  for (const auto& data : test_data) {
    Shape shape = ShapeUtil::MakeShape(F32, data.dimensions);
    // Increments at every invocation.
    int invocations = 0;
    auto increment_func = [&invocations](absl::Span<const int64_t> indexes) {
      invocations++;
      return true;
    };

    std::vector<int64_t> zero_base(data.dimensions.size(), 0);
    std::vector<int64_t> step(data.dimensions.size(), 1);

    ShapeUtil::ForEachIndex(shape, zero_base, data.dimensions, step,
                            increment_func);

    EXPECT_EQ(invocations, data.invocations);
  }
}

TEST(ShapeUtilTest, ForEachIndexWithStatus) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 10});
  // Increments at every invocation.
  int invocations = 0;
  auto increment_func =
      [&invocations](
          absl::Span<const int64_t> indexes) -> absl::StatusOr<bool> {
    if (++invocations == 5) {
      return Unimplemented("Cannot increment beyond 5.");
    }
    return true;
  };

  absl::Status error_status = ShapeUtil::ForEachIndexWithStatus(
      shape, /*base=*/{0, 0}, /*count=*/{10, 10}, /*incr=*/{0, 1},
      increment_func);

  EXPECT_FALSE(error_status.ok());
  EXPECT_THAT(error_status.message(),
              ::testing::HasSubstr("Cannot increment beyond 5."));
  EXPECT_EQ(invocations, 5);
}

TEST(ShapeUtilTest, GetForEachIndexParallelThreadCount) {
  const int kThreadCount = ShapeUtil::GetForEachIndexParallelThreadCount();

  Shape shape = ShapeUtil::MakeShape(F32, {10, 100});
  auto check_func = [kThreadCount](absl::Span<const int64_t> /*indexes*/,
                                   int thread_id) -> absl::StatusOr<bool> {
    EXPECT_GE(thread_id, -1);
    EXPECT_LT(thread_id, kThreadCount);
    return true;
  };

  for (int i = 0; i < 10; ++i) {
    ShapeUtil::ForEachIndexParallel(shape, /*base=*/{0, 0}, /*count=*/{10, 100},
                                    /*incr=*/{1, 1}, check_func);
  }
}

TEST(ShapeUtilTest, ForEachIndexParallel) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 10});
  int64_t output[10][10];
  int init = 5;
  auto set_func = [&](absl::Span<const int64_t> indexes,
                      int /*thread_id*/) -> absl::StatusOr<bool> {
    output[indexes[0]][indexes[1]] = init + indexes[0] + indexes[1];
    return true;
  };

  ShapeUtil::ForEachIndexParallel(shape, /*base=*/{0, 0}, /*count=*/{10, 10},
                                  /*incr=*/{1, 1}, set_func);
  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      EXPECT_EQ(output[i][j], init + i + j);
    }
  }
}

TEST(ShapeUtilTest, ForEachIndexParallel_Rank0) {
  Shape shape = ShapeUtil::MakeShape(F32, {});
  int64_t output = -1;
  auto set_func = [&](absl::Span<const int64_t> indexes,
                      int /*thread_id*/) -> absl::StatusOr<bool> {
    output = indexes.size();
    return true;
  };

  ShapeUtil::ForEachIndexParallel(shape, /*base=*/{}, /*count=*/{},
                                  /*incr=*/{}, set_func);

  EXPECT_EQ(output, 0);
}

TEST(ShapeUtilTest, ForEachIndexParallel_Empty) {
  Shape shape = ShapeUtil::MakeShape(F32, {2, 0});
  bool called = false;
  auto set_func = [&](absl::Span<const int64_t> indexes,
                      int /*thread_id*/) -> absl::StatusOr<bool> {
    called = true;
    return true;
  };

  ShapeUtil::ForEachIndexParallel(shape, /*base=*/{0, 0}, /*count=*/{2, 0},
                                  /*incr=*/{1, 1}, set_func);

  EXPECT_FALSE(called);
}

TEST(ShapeUtilTest, ForEachIndexParallel_DimensionPinnedWithZeros) {
  // Some users of ForEachIndex use base = a, count = 0, incr = 0 to indicate
  // that the given dimension should be pinned to the value "a" during the
  // iteration. We want to be compatible with this behavior so we test it here.
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  int64_t output[2][2] = {};
  int init = 5;
  auto set_func = [&](absl::Span<const int64_t> indexes,
                      int /*thread_id*/) -> absl::StatusOr<bool> {
    output[indexes[0]][indexes[1]] = init + indexes[0] + indexes[1];
    return true;
  };

  ShapeUtil::ForEachIndexParallel(shape, /*base=*/{1, 0}, /*count=*/{0, 2},
                                  /*incr=*/{0, 1}, set_func);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      if (i == 1) {
        EXPECT_EQ(output[i][j], init + i + j);
      } else {
        EXPECT_EQ(output[i][j], 0);
      }
    }
  }
}

TEST(ShapeUtilTest, ForEachIndexParallel_WithSkips) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 10});
  int64_t output[10][10] = {};
  int init = 5;
  auto set_func = [&](absl::Span<const int64_t> indexes,
                      int /*thread_id*/) -> absl::StatusOr<bool> {
    output[indexes[0]][indexes[1]] = init + indexes[0] + indexes[1];
    return true;
  };

  ShapeUtil::ForEachIndexParallel(shape, /*base=*/{2, 3}, /*count=*/{3, 1},
                                  /*incr=*/{2, 1}, set_func);

  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      if ((i == 2 || i == 4) && j == 3) {
        EXPECT_EQ(output[i][j], init + i + j);
      } else {
        EXPECT_EQ(output[i][j], 0);
      }
    }
  }
}

TEST(ShapeUtilTest, ForEachIndexParallel_WithOddIncr) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 10});
  int64_t output[10][10] = {};
  int init = 5;
  auto set_func = [&](absl::Span<const int64_t> indexes,
                      int /*thread_id*/) -> absl::StatusOr<bool> {
    output[indexes[0]][indexes[1]] = init + indexes[0] + indexes[1];
    return true;
  };

  ShapeUtil::ForEachIndexParallel(shape, /*base=*/{0, 0}, /*count=*/{10, 10},
                                  /*incr=*/{3, 3}, set_func);

  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      if (i % 3 == 0 && j % 3 == 0) {
        EXPECT_EQ(output[i][j], init + i + j);
      } else {
        EXPECT_EQ(output[i][j], 0);
      }
    }
  }
}

TEST(ShapeUtilTest, ForEachIndexParallel_Scalar) {
  Shape shape = ShapeUtil::MakeShape(F32, {});
  int64_t output = 0;
  auto set_func = [&](absl::Span<const int64_t> indexes,
                      int /*thread_id*/) -> absl::StatusOr<bool> {
    output = 5;
    return true;
  };

  ShapeUtil::ForEachIndexParallel(shape, /*base=*/{}, /*count=*/{},
                                  /*incr=*/{}, set_func);
  EXPECT_EQ(output, 5);
}

TEST(ShapeUtilTest, ForEachIndexParallel_CalledTwice) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 10});
  int64_t output[10][10];
  int init = 5;
  auto set_func = [&](absl::Span<const int64_t> indexes,
                      int /*thread_id*/) -> absl::StatusOr<bool> {
    output[indexes[0]][indexes[1]] = init + indexes[0] + indexes[1];
    return true;
  };
  int init2 = 15;
  auto set_func2 = [&](absl::Span<const int64_t> indexes,
                       int /*thread_id*/) -> absl::StatusOr<bool> {
    output[indexes[0]][indexes[1]] = init2 + indexes[0] + indexes[1];
    return true;
  };

  ShapeUtil::ForEachIndexParallel(shape, /*base=*/{0, 0}, /*count=*/{10, 10},
                                  /*incr=*/{1, 1}, set_func);
  ShapeUtil::ForEachIndexParallel(shape, /*base=*/{0, 0}, /*count=*/{10, 10},
                                  /*incr=*/{1, 1}, set_func2);

  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      EXPECT_EQ(output[i][j], init2 + i + j);
    }
  }
}

TEST(ShapeUtilTest, ForEachIndexParallel_CalledFromMultipleThreads) {
  constexpr int kCallingThreads = 10;
  constexpr int kDim0 = 10;
  constexpr int kDim1 = 10;
  constexpr int kInit = 5;
  const Shape kShape = ShapeUtil::MakeShape(F32, {kDim0, kDim1});
  int64_t output[kCallingThreads][kDim0][kDim1];

  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "foreach",
                                 kCallingThreads);
    for (int t = 0; t < kCallingThreads; ++t) {
      pool.Schedule([&output, &kShape, t] {
        auto set_func = [&output, t](
                            absl::Span<const int64_t> indexes,
                            int /*thread_id*/) -> absl::StatusOr<bool> {
          output[t][indexes[0]][indexes[1]] = kInit + indexes[0] + indexes[1];
          return true;
        };

        ShapeUtil::ForEachIndexParallel(kShape, /*base=*/{0, 0},
                                        /*count=*/{kDim0, kDim1},
                                        /*incr=*/{1, 1}, set_func);
      });
    }
  }

  for (int t = 0; t < kCallingThreads; ++t) {
    for (int i = 0; i < kDim0; ++i) {
      for (int j = 0; j < kDim1; ++j) {
        EXPECT_EQ(output[t][i][j], kInit + i + j);
      }
    }
  }
}

TEST(ShapeUtilTest, DimensionsUnmodifiedByReshape_1x1x1x1_to_1x1x1) {
  // All output dimensions should be unmodified. One of the input dimensions is
  // modified because the input rank is larger by one.
  EXPECT_THAT(ShapeUtil::DimensionsUnmodifiedByReshape(
                  ShapeUtil::MakeShape(S32, {1, 1, 1, 1}),
                  ShapeUtil::MakeShape(S32, {1, 1, 1})),
              ElementsAre(std::make_pair(0, 0), std::make_pair(1, 1),
                          std::make_pair(2, 2)));
}

TEST(ShapeUtilTest, DimensionsUnmodifiedByReshape_1x1x1_to_1x1x1x1) {
  // All input dimensions should be unmodified. One of the output dimensions is
  // modified because the output rank is larger by one.
  EXPECT_THAT(ShapeUtil::DimensionsUnmodifiedByReshape(
                  ShapeUtil::MakeShape(S32, {1, 1, 1}),
                  ShapeUtil::MakeShape(S32, {1, 1, 1, 1})),
              ElementsAre(std::make_pair(0, 0), std::make_pair(1, 1),
                          std::make_pair(2, 2)));
}

TEST(ShapeUtilTest, DimensionsUnmodifiedByReshape_4x1x3x5x6x7_to_2x6x1x5x1x42) {
  // The only matching dimension is the one with size 5.
  // 4, 1, 3, 5, 6, 7
  //          |
  // 2, 6, 1, 5, 1, 42
  EXPECT_THAT(ShapeUtil::DimensionsUnmodifiedByReshape(
                  ShapeUtil::MakeShape(S32, {4, 1, 3, 5, 6, 7}),
                  ShapeUtil::MakeShape(S32, {2, 6, 1, 5, 1, 42})),
              ElementsAre(std::make_pair(3, 3)));
}

TEST(ShapeUtilTest, ReshapeIsBitcast_3x4_6x2) {
  for (bool input_is_row_major : {true, false}) {
    for (bool output_is_row_major : {true, false}) {
      Layout input_layout = input_is_row_major ? LayoutUtil::MakeLayout({1, 0})
                                               : LayoutUtil::MakeLayout({0, 1});
      Layout output_layout = output_is_row_major
                                 ? LayoutUtil::MakeLayout({1, 0})
                                 : LayoutUtil::MakeLayout({0, 1});
      // Suppose the input is logically (i.e. ignoring its layout)
      //   0  1  2  3
      //   4  5  6  7
      //   8  9  10 11
      //
      // The reshape transforms the input to logically
      //   0  1
      //   2  3
      //   4  5
      //   6  7
      //   8  9
      //   10 11
      //
      // The input and the output have the same underlying data only if they
      // are both row-major.
      EXPECT_EQ(ShapeUtil::ReshapeIsBitcast(
                    ShapeUtil::MakeShapeWithDenseLayout(
                        F32, {3, 4}, input_layout.minor_to_major()),
                    ShapeUtil::MakeShapeWithDenseLayout(
                        F32, {6, 2}, output_layout.minor_to_major())),
                input_is_row_major && output_is_row_major);
    }
  }
}

TEST(ShapeUtilTest, ReshapeIsBitcast_3x2x2_6x2_Dim1IsMostMinor) {
  EXPECT_TRUE(ShapeUtil::ReshapeIsBitcast(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 2, 2}, {1, 0, 2}),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {6, 2}, {0, 1})));
}

TEST(ShapeUtilTest, ReshapeIsBitcastIgnoreElementType) {
  EXPECT_TRUE(ShapeUtil::ReshapeIsBitcast(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 2, 2}, {1, 0, 2}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {6, 2}, {0, 1}),
      /*ignore_element_type=*/true));
  EXPECT_FALSE(ShapeUtil::ReshapeIsBitcast(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 2, 2}, {1, 0, 2}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {6, 2}, {0, 1}),
      /*ignore_element_type=*/false));
}

TEST(ShapeUtilTest, TransposeIsBitcastIgnoreElementType) {
  EXPECT_TRUE(ShapeUtil::TransposeIsBitcast(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 5}, {1, 0}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {5, 10}, {0, 1}), {1, 0},
      /*ignore_element_type=*/true));
  EXPECT_FALSE(ShapeUtil::TransposeIsBitcast(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 5}, {1, 0}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {5, 10}, {0, 1}), {1, 0},
      /*ignore_element_type=*/false));
}

TEST(ShapeUtilTest, IsReshapeOrTransposeBitcast) {
  EXPECT_TRUE(ShapeUtil::IsReshapeOrTransposeBitcast(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 5}, {1, 0}),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {5, 10}, {0, 1})));
  EXPECT_TRUE(ShapeUtil::ReshapeIsBitcast(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 2, 2}, {1, 0, 2}),
      ShapeUtil::MakeShapeWithDenseLayout(F16, {6, 2}, {0, 1}),
      /*ignore_element_type=*/true));
}

TEST(ShapeUtilTest, HasDegenerateDimensions) {
  EXPECT_TRUE(
      ShapeUtil::HasDegenerateDimensions(ShapeUtil::MakeShape(F32, {3, 1, 2})));
  EXPECT_TRUE(
      ShapeUtil::HasDegenerateDimensions(ShapeUtil::MakeShape(F32, {3, 1, 1})));
  EXPECT_FALSE(
      ShapeUtil::HasDegenerateDimensions(ShapeUtil::MakeShape(F32, {3, 3, 5})));
  EXPECT_FALSE(
      ShapeUtil::HasDegenerateDimensions(ShapeUtil::MakeShape(F32, {3, 0, 5})));
}

TEST(ShapeUtilTest, PermuteDimensionsIgnoringLayout) {
  {
    Shape s =
        ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 100, 1000}, {2, 1, 0});
    Shape permuted = ShapeUtil::PermuteDimensionsIgnoringLayout({1, 2, 0}, s);
    EXPECT_EQ(permuted, ShapeUtil::MakeShapeWithDenseLayout(
                            F32, {100, 1000, 10}, {2, 1, 0}));
  }
  {
    Shape s = ShapeUtil::MakeShape(F32, {10, 100, 1000});
    LayoutUtil::ClearLayout(&s);
    Shape permuted = ShapeUtil::PermuteDimensionsIgnoringLayout({1, 2, 0}, s);
    Shape expected = ShapeUtil::MakeShape(F32, {100, 1000, 10});
    LayoutUtil::ClearLayout(&expected);
    EXPECT_EQ(permuted, expected);
  }
}

TEST(ShapeUtilTest, PermuteDimensionsLayout) {
  std::vector<int64_t> layout(3);
  absl::c_iota(layout, 0);
  do {
    Shape s = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 100, 1000}, layout);
    SCOPED_TRACE(absl::StrCat("s=", ShapeUtil::HumanString(s)));

    std::vector<int64_t> permutation(3);
    absl::c_iota(permutation, 0);
    do {
      SCOPED_TRACE(
          absl::StrCat("permutation=", absl::StrJoin(permutation, ",")));

      EXPECT_TRUE(ShapeUtil::TransposeIsBitcast(
          s, ShapeUtil::PermuteDimensions(permutation, s), permutation));
    } while (absl::c_next_permutation(permutation));
  } while (absl::c_next_permutation(layout));
}

TEST(ShapeUtilTest, UpdateDynamicDimensions) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 100, 1000});

  Shape tuple_shape = ShapeUtil::MakeTupleShape({shape});

  ShapeUtil::UpdateDynamicDimension(&tuple_shape, {0}, 1, true);
  EXPECT_TRUE(ShapeUtil::GetSubshape(tuple_shape, {0}).is_dynamic_dimension(1));
}

TEST(ShapeUtilTest, InvalidDynamicDimension) {
  absl::StatusOr<Shape> error_status = ShapeUtil::MakeValidatedShape(
      F32, {Shape::kUnboundedSize, Shape::kUnboundedSize}, {true, false});

  EXPECT_FALSE(error_status.ok());
  EXPECT_THAT(error_status.status().message(),
              ::testing::HasSubstr("Invalid dimension size"));
}

TEST(ShapeUtilTest, PermuteDynamicDimensions) {
  Shape shape =
      ShapeUtil::MakeShape(F32, {10, 100, 1000},
                           /*dynamic_dimensions*/ {false, true, true});
  SCOPED_TRACE(absl::StrCat("shape=", shape.ToString()));

  std::vector<int64_t> permutation(3);
  absl::c_iota(permutation, 0);
  do {
    SCOPED_TRACE(absl::StrCat("permutation=", absl::StrJoin(permutation, ",")));

    auto permuted = ShapeUtil::PermuteDimensions(permutation, shape);
    for (int i = 0; i < shape.dimensions().size(); i++) {
      EXPECT_EQ(permuted.dimensions(i), shape.dimensions(permutation[i]));
      EXPECT_EQ(permuted.is_dynamic_dimension(i),
                shape.is_dynamic_dimension(permutation[i]));
    }
  } while (absl::c_next_permutation(permutation));
}

TEST(ShapeUtilTest, PrependMajorDimension) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 20, 30});
  EXPECT_EQ(ShapeUtil::PrependMajorDimension(40, shape),
            ShapeUtil::MakeShape(F32, {40, 10, 20, 30}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {0, 2, 1});
  EXPECT_EQ(
      ShapeUtil::PrependMajorDimension(40, shape),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {40, 10, 20, 30}, {1, 3, 2, 0}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {2, 1, 0});
  EXPECT_EQ(
      ShapeUtil::PrependMajorDimension(40, shape),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {40, 10, 20, 30}, {3, 2, 1, 0}));
}

TEST(ShapeUtilTest, AppendMinorDimension) {
  Shape shape = ShapeUtil::MakeShape(F32, {10, 20, 30});
  ShapeUtil::AppendMinorDimension(40, &shape);
  EXPECT_EQ(shape, ShapeUtil::MakeShape(F32, {10, 20, 30, 40}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {2, 1, 0});
  ShapeUtil::AppendMinorDimension(40, &shape);
  EXPECT_EQ(shape, ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30, 40},
                                                       {3, 2, 1, 0}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {0, 2, 1});
  ShapeUtil::AppendMinorDimension(40, &shape);
  EXPECT_EQ(shape, ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30, 40},
                                                       {3, 0, 2, 1}));
}

TEST(ShapeUtilTest, InsertDimensionAtIndex) {
  Shape shape = ShapeUtil::MakeShape(F32, {});
  EXPECT_EQ(ShapeUtil::InsertDimensionAtIndex(shape, 0, 10),
            ShapeUtil::MakeShape(F32, {10}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {2, 1, 0});
  EXPECT_EQ(
      ShapeUtil::InsertDimensionAtIndex(shape, 3, 40),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30, 40}, {3, 2, 1, 0}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {2, 1, 0});
  EXPECT_EQ(
      ShapeUtil::InsertDimensionAtIndex(shape, 1, 40),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 40, 20, 30}, {3, 2, 1, 0}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {0, 2, 1});
  EXPECT_EQ(
      ShapeUtil::InsertDimensionAtIndex(shape, 1, 40),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 40, 20, 30}, {0, 3, 2, 1}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {2, 1, 0});
  EXPECT_EQ(
      ShapeUtil::InsertDimensionAtIndex(shape, 0, 40),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {40, 10, 20, 30}, {3, 2, 1, 0}));
}

TEST(ShapeUtilTest, InsertDimensionsAtIndex) {
  Shape shape = ShapeUtil::MakeShape(F32, {});
  EXPECT_EQ(ShapeUtil::InsertDimensionsAtIndex(shape, 0, {10, 20}),
            ShapeUtil::MakeShape(F32, {10, 20}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {2, 1, 0});
  EXPECT_EQ(ShapeUtil::InsertDimensionsAtIndex(shape, 3, {40, 50}),
            ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30, 40, 50},
                                                {4, 3, 2, 1, 0}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {2, 1, 0});
  EXPECT_EQ(ShapeUtil::InsertDimensionsAtIndex(shape, 1, {40, 50}),
            ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 40, 50, 20, 30},
                                                {4, 3, 2, 1, 0}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {0, 2, 1});
  EXPECT_EQ(ShapeUtil::InsertDimensionsAtIndex(shape, 1, {40, 50}),
            ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 40, 50, 20, 30},
                                                {0, 4, 3, 2, 1}));

  shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {2, 1, 0});
  EXPECT_EQ(ShapeUtil::InsertDimensionsAtIndex(shape, 0, {40, 50}),
            ShapeUtil::MakeShapeWithDenseLayout(F32, {40, 50, 10, 20, 30},
                                                {4, 3, 2, 1, 0}));
}

TEST(ShapeUtilTest, DeleteDimensions) {
  Shape shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {5, 3, 2}, {2, 0, 1});
  Shape new_shape = ShapeUtil::DeleteDimensions({1}, shape);
  EXPECT_EQ(new_shape,
            ShapeUtil::MakeShapeWithDenseLayout(F32, {5, 2}, {1, 0}));
}

TEST(ShapeUtilTest, MakeShapeWithDescendingLayoutAndSamePhysicalLayout) {
  Shape shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {128, 24, 4, 48, 48},
                                                    {2, 4, 3, 1, 0});
  Shape new_shape =
      ShapeUtil::MakeShapeWithDescendingLayoutAndSamePhysicalLayout(shape);
  EXPECT_EQ(new_shape, ShapeUtil::MakeShapeWithDenseLayout(
                           F32, {128, 24, 48, 48, 4}, {4, 3, 2, 1, 0}));
}

TEST(ShapeUtilTest,
     MakeShapeWithDescendingLayoutAndSamePhysicalLayoutWithDynamicDims) {
  Shape shape =
      ShapeUtil::MakeShape(F32, {128, 24, Shape::kUnboundedSize, 48, 48},
                           {false, false, true, false, false});
  *shape.mutable_layout() = LayoutUtil::MakeLayout({2, 4, 3, 1, 0});
  Shape new_shape =
      ShapeUtil::MakeShapeWithDescendingLayoutAndSamePhysicalLayout(shape);
  Shape expected_shape =
      ShapeUtil::MakeShape(F32, {128, 24, 48, 48, Shape::kUnboundedSize},
                           {false, false, false, false, true});
  *expected_shape.mutable_layout() = LayoutUtil::MakeLayout({4, 3, 2, 1, 0});
  EXPECT_EQ(new_shape, expected_shape);
}

TEST(ShapeUtilTest, DeduceTransposeDimensionsForBitcast) {
  Shape input_shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {5, 3}, {1, 0});
  Shape output_shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 5}, {0, 1});
  std::vector<int64_t> expected_permutation = {1, 0};
  EXPECT_EQ(std::make_optional(expected_permutation),
            ShapeUtil::DeduceTransposeDimensionsForBitcast(input_shape,
                                                           output_shape));
}

TEST(ShapeUtilTest, DeduceTransposeDimensionsForBitcastNegative) {
  Shape input_shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {5, 3}, {1, 0});
  Shape output_shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 5}, {1, 0});
  EXPECT_EQ(std::nullopt, ShapeUtil::DeduceTransposeDimensionsForBitcast(
                              input_shape, output_shape));
}

TEST(ShapeUtilTest, DeleteDimensionsUnsorted) {
  Shape shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {5, 3, 2, 7, 9},
                                                    {2, 0, 1, 4, 3});
  Shape a = ShapeUtil::DeleteDimensions({1, 2, 3}, shape);
  Shape b = ShapeUtil::DeleteDimensions({3, 2, 1}, shape);
  EXPECT_EQ(a, b);
  EXPECT_EQ(a, ShapeUtil::MakeShapeWithDenseLayout(F32, {5, 9}, {0, 1}));
}

TEST(ShapeUtilTest, IsEffectivelyMostMajorDimension) {
  // f32[1,1,16,1,279]{4,0,1,2,3}
  // Dim 3 in front of 2 has size 1, so 2 is effectively most major dim.
  Shape shape0 = ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 1, 16, 1, 279},
                                                     {4, 0, 1, 2, 3});
  EXPECT_TRUE(ShapeUtil::IsEffectivelyMostMajorDimension(shape0, 2));

  // f32[1,1,16,1,279]{4,1,2,3,0}
  // Dims 3 and 0 in from of 2 havs size 1.
  Shape shape1 = ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 1, 16, 1, 279},
                                                     {4, 1, 2, 3, 0});
  EXPECT_TRUE(ShapeUtil::IsEffectivelyMostMajorDimension(shape1, 2));

  // f32[1,1,16,1,279]{0,1,2,3,4}
  // Dim 4 in front of 2 has size > 1, so 2 is not most effectively most major.
  Shape shape2 = ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 1, 16, 1, 279},
                                                     {0, 1, 2, 3, 4});
  EXPECT_FALSE(ShapeUtil::IsEffectivelyMostMajorDimension(shape2, 2));

  // f32[1,1,16,1,1]{0,1,2,3,4}
  // Dim 4 is of size 1, and can be returned as most major even if size is 1.
  Shape shape3 = ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 1, 16, 1, 1},
                                                     {0, 1, 2, 3, 4});
  EXPECT_TRUE(ShapeUtil::IsEffectivelyMostMajorDimension(shape2, 4));
}

TEST(ShapeUtilTest, B_250640044) {
  // This case failed the fuzzer; see b/250640044.
  ShapeProto proto;
  EXPECT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(element_type: TUPLE
           tuple_shapes {
             element_type: S8
             dimensions: 137438953472
             layout {
               minor_to_major: 0
               physical_shape {
                 element_type: TUPLE
                 tuple_shapes {}
               }
             }
             is_dynamic_dimension: false
           })pb",
      &proto));
  ASSERT_OK_AND_ASSIGN(Shape shape, Shape::FromProto(proto));
  EXPECT_FALSE(ShapeUtil::ValidateShape(shape).ok());
}

TEST(ShapeUtilTest, B_251055887) {
  // This case failed the fuzzer; see b/251055887.
  ShapeProto proto;
  EXPECT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        element_type: S8
        dimensions: 0
        dimensions: 8
        dimensions: 0
        dimensions: 0
        dimensions: 4
        dimensions: 1
        dimensions: 1
        dimensions: 6
        dimensions: 281474976710657
        dimensions: 1
        layout {
          minor_to_major: 1
          minor_to_major: 3
          minor_to_major: 0
          minor_to_major: 5
          minor_to_major: 4
          minor_to_major: 6
          minor_to_major: 8
          minor_to_major: 7
          minor_to_major: 6
          minor_to_major: 9
          physical_shape { element_type: -562 }
        })pb",
      &proto));
  ASSERT_OK_AND_ASSIGN(Shape shape, Shape::FromProto(proto));
  EXPECT_FALSE(ShapeUtil::ValidateShape(shape).ok());
}

TEST(ShapeUtilTest, B_385192799) {
  // This case failed the fuzzer; see b/385192799.
  ShapeProto proto;

  {
    EXPECT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
        R"pb(element_type: 2000)pb", &proto));
    ASSERT_OK_AND_ASSIGN(Shape shape, Shape::FromProto(proto));
    EXPECT_FALSE(ShapeUtil::ValidateShape(shape).ok());
  }

  {
    EXPECT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
        R"pb(element_type: -1)pb", &proto));
    ASSERT_OK_AND_ASSIGN(Shape shape, Shape::FromProto(proto));
    EXPECT_FALSE(ShapeUtil::ValidateShape(shape).ok());
  }
}

TEST(ShapeUtilTest, Int4ShapeSize) {
  Shape int4_shape = ShapeUtil::MakeShape(S4, {64, 128});
  int4_shape.mutable_layout()->set_element_size_in_bits(4);
  EXPECT_EQ(ShapeUtil::ArrayDataSize(int4_shape), 64 * 128 / 2);
  EXPECT_EQ(ShapeUtil::ArraySize(int4_shape), 64 * 128 / 2);

  // Ensure the size is correct with int4 tiling.
  Shape int4_shape2 = ShapeUtil::MakeShape(S4, {9216, 6144});
  auto* layout = int4_shape2.mutable_layout();
  layout->clear_tiles();
  layout->add_tiles();
  layout->add_tiles();
  *layout->mutable_tiles(0) = Tile({8 * (32 / 4), 128});
  *layout->mutable_tiles(1) = Tile({32 / 4, 1});
  layout->set_element_size_in_bits(4);
  EXPECT_EQ(ShapeUtil::ArrayDataSize(int4_shape2), 9216 * 6144 / 2);
  EXPECT_EQ(ShapeUtil::ArraySize(int4_shape2), 9216 * 6144 / 2);

  // Changing the type should clear element_size_in_bits.
  Shape pred_shape = ShapeUtil::ChangeElementType(int4_shape, PRED);
  EXPECT_EQ(pred_shape.layout().element_size_in_bits(), 0);
  Shape u8_shape = ShapeUtil::ChangeElementType(int4_shape, U8);
  EXPECT_EQ(u8_shape.layout().element_size_in_bits(), 0);
  Shape u4_shape = ShapeUtil::ChangeElementType(int4_shape, U4);
  EXPECT_EQ(u4_shape.layout().element_size_in_bits(), 4);
}

TEST(ShapeUtilTest, Int4ShapeToHostShape) {
  Shape int4_shape = ShapeUtil::MakeShape(S4, {64, 128});
  int4_shape.mutable_layout()->set_element_size_in_bits(4);

  EXPECT_FALSE(ShapeUtil::DeviceShapeIsHostShape(int4_shape));
  Shape host_shape = ShapeUtil::DeviceShapeToHostShape(int4_shape);

  EXPECT_TRUE(ShapeUtil::DeviceShapeIsHostShape(host_shape));
  EXPECT_EQ(host_shape.layout().element_size_in_bits(), 0);
}

TEST(XlaShapeUtilTest, ZeroSize) {
  // Verify that if any one dimension is 0 we have a zero byte buffer.
  std::vector<std::vector<int64_t>> test_cases = {
      {0, 64, 128}, {128, 0, 64}, {64, 128, 0},
      {0, 63, 127}, {127, 0, 63}, {63, 127, 0},
  };
  for (const auto& dimensions : test_cases) {
    xla::Shape int4_shape = xla::ShapeUtil::MakeShape(xla::S4, dimensions);
    int4_shape.mutable_layout()->set_element_size_in_bits(4);
    EXPECT_EQ(xla::ShapeUtil::ArrayDataSize(int4_shape), 0);
    EXPECT_EQ(xla::ShapeUtil::ArraySize(int4_shape), 0);
  }
}

TEST(ShapeUtilTest, DecomposeBitcastToReshape) {
  const Shape kInputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 16, 17, 3}, {3, 2, 1, 0});
  const Shape kOutputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 51}, {1, 0});

  ShapeUtil::BitcastDecomposition decomposition =
      ShapeUtil::DecomposeBitcast(kInputShape, kOutputShape);

  EXPECT_TRUE(std::holds_alternative<ShapeUtil::BitcastDecompositionReshape>(
      *decomposition));
}

TEST(ShapeUtilTest, DecomposeBitcastToReshape2) {
  const Shape kInputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {17, 3, 1, 16}, {1, 0, 3, 2});
  const Shape kOutputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {51, 16}, {0, 1});

  ShapeUtil::BitcastDecomposition decomposition =
      ShapeUtil::DecomposeBitcast(kInputShape, kOutputShape);

  EXPECT_TRUE(std::holds_alternative<ShapeUtil::BitcastDecompositionReshape>(
      *decomposition));
}

TEST(ShapeUtilTest, DecomposeBitcastToTranspose) {
  const Shape kInputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 7, 6, 4}, {3, 2, 1, 0});
  const Shape kOutputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 6, 4, 7}, {2, 1, 3, 0});
  const std::vector<int64_t> kExpectedTransposeDims = {0, 2, 3, 1};

  ShapeUtil::BitcastDecomposition decomposition =
      ShapeUtil::DecomposeBitcast(kInputShape, kOutputShape);

  ASSERT_TRUE(std::holds_alternative<ShapeUtil::BitcastDecompositionTranspose>(
      *decomposition));
  ShapeUtil::BitcastDecompositionTranspose decomposition_transpose =
      std::get<ShapeUtil::BitcastDecompositionTranspose>(*decomposition);
  EXPECT_EQ(decomposition_transpose.transpose_dims, kExpectedTransposeDims);
}

TEST(ShapeUtilTest, DecomposeBitcastToReshapeAndTranspose) {
  const Shape kInputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 17, 3}, {2, 1, 0});
  const Shape kOutputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {51, 16}, {0, 1});

  const std::vector<int64_t> kExpectedTranspose1Dims = {0, 1, 2};
  const Shape kExpectedTranspose1Shape = kInputShape;
  const Shape kExpectedReshapeShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 51}, {1, 0});
  const std::vector<int64_t> kExpectedTranspose2Dims = {1, 0};

  ShapeUtil::BitcastDecomposition decomposition =
      ShapeUtil::DecomposeBitcast(kInputShape, kOutputShape);

  ASSERT_TRUE(std::holds_alternative<ShapeUtil::BitcastDecompositionTrt>(
      *decomposition));
  ShapeUtil::BitcastDecompositionTrt decomposition_trt =
      std::get<ShapeUtil::BitcastDecompositionTrt>(*decomposition);
  EXPECT_EQ(decomposition_trt.transpose1_dims, kExpectedTranspose1Dims);
  EXPECT_TRUE(decomposition_trt.IsTranspose1Identity());
  EXPECT_EQ(decomposition_trt.transpose1_shape, kExpectedTranspose1Shape);
  EXPECT_EQ(decomposition_trt.reshape_shape, kExpectedReshapeShape);
  EXPECT_EQ(decomposition_trt.transpose2_dims, kExpectedTranspose2Dims);
  EXPECT_FALSE(decomposition_trt.IsTranspose2Identity());
}

TEST(ShapeUtilTest, DecomposeBitcastToReshapeAndTranspose2) {
  const Shape kInputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 17, 3, 7}, {3, 2, 1, 0});
  const Shape kOutputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {7, 16, 51}, {0, 2, 1});

  const std::vector<int64_t> kExpectedTranspose1Dims = {0, 1, 2, 3};
  const Shape kExpectedTranspose1Shape = kInputShape;
  const Shape kExpectedReshapeShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 51, 7}, {2, 1, 0});
  const std::vector<int64_t> kExpectedTranspose2Dims = {2, 0, 1};

  ShapeUtil::BitcastDecomposition decomposition =
      ShapeUtil::DecomposeBitcast(kInputShape, kOutputShape);

  ASSERT_TRUE(std::holds_alternative<ShapeUtil::BitcastDecompositionTrt>(
      *decomposition));
  ShapeUtil::BitcastDecompositionTrt decomposition_trt =
      std::get<ShapeUtil::BitcastDecompositionTrt>(*decomposition);
  EXPECT_EQ(decomposition_trt.transpose1_dims, kExpectedTranspose1Dims);
  EXPECT_TRUE(decomposition_trt.IsTranspose1Identity());
  EXPECT_EQ(decomposition_trt.transpose1_shape, kExpectedTranspose1Shape);
  EXPECT_EQ(decomposition_trt.reshape_shape, kExpectedReshapeShape);
  EXPECT_EQ(decomposition_trt.transpose2_dims, kExpectedTranspose2Dims);
  EXPECT_FALSE(decomposition_trt.IsTranspose2Identity());
}

TEST(ShapeUtilTest, DecomposeBitcastToTransposeAndReshape) {
  const Shape kInputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 3, 17}, {1, 2, 0});
  const Shape kOutputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {51, 16}, {1, 0});

  const std::vector<int64_t> kExpectedTranspose1Dims = {0, 2, 1};
  const Shape kExpectedTranspose1Shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 17, 3}, {2, 1, 0});
  const Shape kExpectedReshapeShape = kOutputShape;
  const std::vector<int64_t> kExpectedTranspose2Dims = {0, 1};

  ShapeUtil::BitcastDecomposition decomposition =
      ShapeUtil::DecomposeBitcast(kInputShape, kOutputShape);

  ASSERT_TRUE(std::holds_alternative<ShapeUtil::BitcastDecompositionTrt>(
      *decomposition));
  ShapeUtil::BitcastDecompositionTrt decomposition_trt =
      std::get<ShapeUtil::BitcastDecompositionTrt>(*decomposition);
  EXPECT_EQ(decomposition_trt.transpose1_dims, kExpectedTranspose1Dims);
  EXPECT_FALSE(decomposition_trt.IsTranspose1Identity());
  EXPECT_EQ(decomposition_trt.transpose1_shape, kExpectedTranspose1Shape);
  EXPECT_EQ(decomposition_trt.reshape_shape, kExpectedReshapeShape);
  EXPECT_EQ(decomposition_trt.transpose2_dims, kExpectedTranspose2Dims);
  EXPECT_TRUE(decomposition_trt.IsTranspose2Identity());
}

TEST(ShapeUtilTest, DecomposeBitcastToTrt) {
  const Shape kInputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 3, 17}, {1, 2, 0});
  const Shape kOutputShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 51}, {0, 1});

  const std::vector<int64_t> kExpectedTranspose1Dims = {0, 2, 1};
  const Shape kExpectedTranspose1Shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 17, 3}, {2, 1, 0});
  const Shape kExpectedReshapeShape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {51, 16}, {1, 0});
  const std::vector<int64_t> kExpectedTranspose2Dims = {1, 0};

  ShapeUtil::BitcastDecomposition decomposition =
      ShapeUtil::DecomposeBitcast(kInputShape, kOutputShape);

  ASSERT_TRUE(std::holds_alternative<ShapeUtil::BitcastDecompositionTrt>(
      *decomposition));
  ShapeUtil::BitcastDecompositionTrt decomposition_trt =
      std::get<ShapeUtil::BitcastDecompositionTrt>(*decomposition);
  EXPECT_EQ(decomposition_trt.transpose1_dims, kExpectedTranspose1Dims);
  EXPECT_FALSE(decomposition_trt.IsTranspose1Identity());
  EXPECT_EQ(decomposition_trt.transpose1_shape, kExpectedTranspose1Shape);
  EXPECT_EQ(decomposition_trt.reshape_shape, kExpectedReshapeShape);
  EXPECT_EQ(decomposition_trt.transpose2_dims, kExpectedTranspose2Dims);
  EXPECT_FALSE(decomposition_trt.IsTranspose2Identity());
}

TEST(ShapeUtilTest, FailOnNonDecomposableBitcast) {
  const Shape kInputShape =
      ShapeUtil::MakeShapeWithDenseLayout(S4, {3, 2}, {1, 0});
  const Shape kOutputShape = ShapeUtil::MakeShapeWithDenseLayout(S8, {3}, {0});
  EXPECT_FALSE(ShapeUtil::IsDecomposableBitcast(kInputShape, kOutputShape));
  EXPECT_FALSE(
      ShapeUtil::DecomposeBitcast(kInputShape, kOutputShape).has_value());

  EXPECT_TRUE(ShapeUtil::IsDecomposableBitcast(
      kInputShape, ShapeUtil::ChangeElementType(kInputShape, S8)));
}

TEST(ShapeUtilTest, ReorderDimensionsTest) {
  EXPECT_EQ(ShapeUtil::ReorderLogicalDimensions(
                ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 3, 12, 17},
                                                    {1, 2, 0, 3}),
                {0, 2, 1, 3})
                .ToString(true),
            "f32[16,12,3,17]{2,1,0,3}");

  // Test with a permutation that is not its own inverse.
  // Input: f32[10, 20, 30]{2, 1, 0}
  // Permutation: {1, 2, 0}
  // Expected output: f32[20, 30, 10]{1, 0, 2}
  EXPECT_EQ(
      ShapeUtil::ReorderLogicalDimensions(
          ShapeUtil::MakeShapeWithDenseLayout(F32, {10, 20, 30}, {2, 1, 0}),
          {1, 2, 0})
          .ToString(true),
      "f32[20,30,10]{1,0,2}");
}

TEST(AlgebraicSimplifierTest, ReshapeIsBitcast_3x2x2_6x2_Dim0IsMostMinor) {
  EXPECT_FALSE(ShapeUtil::ReshapeIsBitcast(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 2, 2}, {0, 1, 2}),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {6, 2}, {0, 1})));
}

TEST(AlignmentTest, AlignLayoutsWithoutTrivialDimensions) {
  Shape input = ShapeUtil::MakeShapeWithDenseLayout(xla::F32, {3, 8, 5, 7, 11},
                                                    {3, 2, 1, 0, 4});
  auto aligned_shape = ShapeUtil::AlignLayouts(
      input, ShapeUtil::MakeShape(xla::F32, {4, 3, 2, 7, 5, 11}));
  EXPECT_TRUE(aligned_shape);
  EXPECT_THAT(aligned_shape.value().layout().minor_to_major(),
              ElementsAre(4, 3, 2, 1, 0, 5));
  EXPECT_TRUE(ShapeUtil::ReshapeIsBitcast(input, aligned_shape.value()));

  aligned_shape = ShapeUtil::AlignLayouts(
      input, ShapeUtil::MakeShape(xla::F32, {3, 2, 4, 35, 11}));
  EXPECT_TRUE(aligned_shape);
  EXPECT_THAT(aligned_shape.value().layout().minor_to_major(),
              ElementsAre(3, 2, 1, 0, 4));
  EXPECT_TRUE(ShapeUtil::ReshapeIsBitcast(input, aligned_shape.value()));
}

TEST(AlignmentTest, AlignLayoutsWithTrivialDimensions) {
  Shape input = ShapeUtil::MakeShapeWithDenseLayout(
      xla::F32, {1, 3, 8, 1, 5, 7, 1, 11, 1, 1},
      {5, 0, 4, 2, 1, 3, 6, 7, 9, 8});
  auto aligned_shape = ShapeUtil::AlignLayouts(
      input, ShapeUtil::MakeShape(xla::F32, {1, 4, 1, 3, 2, 7, 5, 11, 1}));
  EXPECT_TRUE(aligned_shape);
  EXPECT_TRUE(ShapeUtil::ReshapeIsBitcast(input, aligned_shape.value()));
}

TEST(AlignmentTest, AlignLayoutsWithAllTrivialDimensions) {
  Shape input =
      ShapeUtil::MakeShapeWithDenseLayout(xla::F32, {1, 1, 1, 1}, {0, 1, 3, 2});
  auto aligned_shape = ShapeUtil::AlignLayouts(
      input, ShapeUtil::MakeShape(xla::F32, {1, 1, 1, 1, 1}));
  EXPECT_TRUE(aligned_shape);
  EXPECT_TRUE(ShapeUtil::ReshapeIsBitcast(input, aligned_shape.value()));
}

// A test case where the consecutive elements of the input shape belonging to
// the same layout part are not in descending order.
TEST(AlignmentTest, AlignLayoutsWithoutTrivialDimensionsWrongInputLayout) {
  // Same physical layout as in AlignLayoutsWithoutTrivialDimensions, except
  // that the first two dimension numbers are exchanged.
  Shape input = ShapeUtil::MakeShapeWithDenseLayout(xla::F32, {3, 8, 5, 7, 11},
                                                    {2, 3, 1, 0, 4});
  auto aligned_shape = ShapeUtil::AlignLayouts(
      input, ShapeUtil::MakeShape(xla::F32, {4, 3, 2, 7, 5, 11}));
  EXPECT_FALSE(aligned_shape);
}

// A test case where the physical layout of the input shape does not place all
// dimensions that belong to the same alignment part consecutively.
TEST(AlignmentTest,
     AlignLayoutsWithoutTrivialDimensionsNonConsecutiveAlignmentPart) {
  Shape input = ShapeUtil::MakeShapeWithDenseLayout(xla::F32, {3, 8, 5, 7, 11},
                                                    {3, 2, 1, 0, 4});
  auto aligned_shape = ShapeUtil::AlignLayouts(
      input, ShapeUtil::MakeShape(xla::F32, {4, 3, 2, 5, 77}));
  EXPECT_FALSE(aligned_shape);
}

TEST(ShapeUtilTest, FlattenTupleShape) {
  Shape shape = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {2, 3}),
       ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {4, 5}),
                                  ShapeUtil::MakeTupleShape({}),
                                  ShapeUtil::MakeShape(F32, {6, 7})}),
       ShapeUtil::MakeShape(F32, {8, 9})});
  std::vector<const Shape*> flattened_shapes =
      ShapeUtil::FlattenTupleShape(shape);
  EXPECT_EQ(flattened_shapes.size(), 4);
  EXPECT_EQ(flattened_shapes[0]->ToString(), "f32[2,3]");
  EXPECT_EQ(flattened_shapes[1]->ToString(), "f32[4,5]");
  EXPECT_EQ(flattened_shapes[2]->ToString(), "f32[6,7]");
  EXPECT_EQ(flattened_shapes[3]->ToString(), "f32[8,9]");
}

TEST(ShapeUtilTest, LastDimIsMinorMost) {
  EXPECT_TRUE(ShapeUtil::LastDimIsMinorMost(ShapeUtil::MakeShape(S8, {1, 2})));
  EXPECT_TRUE(ShapeUtil::LastDimIsMinorMost(
      ShapeUtil::MakeShapeWithDescendingLayout(S8, {3, 4})));
  EXPECT_FALSE(ShapeUtil::LastDimIsMinorMost(
      ShapeUtil::MakeShapeWithDenseLayout(S8, {5, 6}, {0, 1})));
}

TEST(ShapeUtilTest, ShapeIndexProtoSerialization) {
  ShapeIndex empty{};
  EXPECT_EQ(empty, ShapeIndex::FromProto(empty.ToProto()));

  ShapeIndex single_index{1};
  EXPECT_EQ(single_index, ShapeIndex::FromProto(single_index.ToProto()));

  ShapeIndex multi_index{1, 2, 42};
  EXPECT_EQ(multi_index, ShapeIndex::FromProto(multi_index.ToProto()));
}

//===----------------------------------------------------------------------===//
// Performance benchmarks below.
//===----------------------------------------------------------------------===//

void BM_ShapeCount(::testing::benchmark::State& state) {
  const int depth = state.range(0);
  const int fan_out = state.range(1);

  Shape shape = ShapeUtil::MakeShape(F32, {32, 64, 128});
  for (int i = 0; i < depth; ++i) {
    std::vector<xla::Shape> shapes(fan_out, shape);
    shape = ShapeUtil::MakeTupleShape(shapes);
  }

  for (auto s : state) {
    size_t count = ShapeUtil::SubshapeCount(shape);
    benchmark::DoNotOptimize(count);
  }
}

BENCHMARK(BM_ShapeCount)
    ->ArgPair(0, 0)
    ->ArgPair(2, 8)
    ->ArgPair(4, 8)
    ->ArgPair(1, 1000);

void BM_MakeShape(::testing::benchmark::State& state) {
  for (auto s : state) {
    ShapeUtil::MakeShape(F32, {2});
  }
}

BENCHMARK(BM_MakeShape);

void BM_MakeValidatedShape(::testing::benchmark::State& state) {
  for (auto s : state) {
    ShapeUtil::MakeValidatedShape(F32, {2}).value();
  }
}

BENCHMARK(BM_MakeValidatedShape);

void BM_MakeValidatedShapeR4(::testing::benchmark::State& state) {
  for (auto s : state) {
    tsl::testing::DoNotOptimize(
        ShapeUtil::MakeValidatedShape(F32, {8, 16, 32, 64}));
  }
}

// NOLINTNEXTLINE(misc-include-cleaner)
BENCHMARK(BM_MakeValidatedShapeR4);

void BM_MakeValidatedShapeWithDescendingLayout(
    ::testing::benchmark::State& state) {
  for (auto s : state) {
    tsl::testing::DoNotOptimize(
        ShapeUtil::MakeValidatedShapeWithDescendingLayout(F32,
                                                          {8, 16, 32, 64}));
  }
}

// NOLINTNEXTLINE(misc-include-cleaner)
BENCHMARK(BM_MakeValidatedShapeWithDescendingLayout);

Shape ShapeForBenchmark(::testing::benchmark::State& state) {
  Shape shape;
  switch (state.range(0)) {
    case 0: {
      shape = ShapeUtil::MakeShape(xla::F32, {1});
      break;
    }
    case 1: {
      shape = ShapeUtil::MakeShape(xla::F32, {4, 1});
      break;
    }
    case 2: {
      shape = ShapeUtil::MakeShape(xla::F32, {256, 1, 1024});
      break;
    }
  }
  state.SetLabel(shape.ToString());
  return shape;
}

void BM_ForEachIndex(::testing::benchmark::State& state) {
  Shape shape = ShapeForBenchmark(state);
  for (auto s : state) {
    int count = 0;
    auto increment_func =
        [&count](absl::Span<const int64_t> indexes) -> absl::StatusOr<bool> {
      count++;
      return true;
    };
    ShapeUtil::ForEachIndex(shape, increment_func);
  }
}

BENCHMARK(BM_ForEachIndex)->Arg(0)->Arg(1)->Arg(2);

void BM_ForEachIndexNoStatus(::testing::benchmark::State& state) {
  Shape shape = ShapeForBenchmark(state);
  for (auto s : state) {
    int count = 0;
    auto increment_func = [&count](absl::Span<const int64_t> indexes) -> bool {
      count++;
      return true;
    };
    ShapeUtil::ForEachIndexNoStatus(shape, increment_func);
  }
}

BENCHMARK(BM_ForEachIndexNoStatus)->Arg(0)->Arg(1)->Arg(2);

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {32, 1, 10, 11});
  Shape input_shape = ShapeUtil::MakeShape(F32, {10, 1, 11, 32});
  absl::InlinedVector<int64_t, 3> dimensions = {3, 1, 0, 2};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(32, 110));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape2) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {20, 30, 50});
  Shape input_shape = ShapeUtil::MakeShape(F32, {50, 20, 30});
  absl::InlinedVector<int64_t, 3> dimensions = {1, 2, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(600, 50));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_NoTranspose) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {64, 1, 128});
  Shape input_shape = ShapeUtil::MakeShape(F32, {64, 128, 1});
  absl::InlinedVector<int64_t, 3> dimensions = {0, 2, 1};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(8192));
  EXPECT_THAT(normalized.permutation, ElementsAre(0));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_IdentityWithMerges) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {10, 20});
  Shape input_shape = ShapeUtil::MakeShape(F32, {20, 10});
  // Identity transpose that allows merging dimensions.
  absl::InlinedVector<int64_t, 3> dimensions = {0, 1};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));
  EXPECT_THAT(normalized.dimensions, ElementsAre(200));
  EXPECT_THAT(normalized.permutation, ElementsAre(0));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_Simple2D) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {64, 128});
  Shape input_shape = ShapeUtil::MakeShape(F32, {128, 64});
  absl::InlinedVector<int64_t, 3> dimensions = {1, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(64, 128));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_Simple3D_021) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {8, 16, 32768});
  Shape input_shape = ShapeUtil::MakeShape(F32, {8, 32768, 16});
  absl::InlinedVector<int64_t, 3> dimensions = {0, 2, 1};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(8, 16, 32768));
  EXPECT_THAT(normalized.permutation, ElementsAre(0, 2, 1));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_Simple3D_210) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {16, 32768, 8});
  Shape input_shape = ShapeUtil::MakeShape(F32, {8, 32768, 16});
  absl::InlinedVector<int64_t, 3> dimensions = {2, 1, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(16, 32768, 8));
  EXPECT_THAT(normalized.permutation, ElementsAre(2, 1, 0));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_Simple4D) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {16, 32768, 8, 4});
  Shape input_shape = ShapeUtil::MakeShape(F32, {32768, 4, 16, 8});
  absl::InlinedVector<int64_t, 3> dimensions = {2, 0, 3, 1};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(16, 32768, 8, 4));
  EXPECT_THAT(normalized.permutation, ElementsAre(2, 0, 3, 1));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_NormalizeTo3D) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {8, 16, 32, 32, 32});
  Shape input_shape = ShapeUtil::MakeShape(F32, {8, 32, 32, 32, 16});
  absl::InlinedVector<int64_t, 3> dimensions = {0, 4, 1, 2, 3};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(8, 16, 32768));
  EXPECT_THAT(normalized.permutation, ElementsAre(0, 2, 1));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_LargeShapeSizeOverflow) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {16, 4096, 4096, 128});
  Shape input_shape = ShapeUtil::MakeShape(F32, {4096, 4096, 128, 16});
  absl::InlinedVector<int64_t, 3> dimensions = {3, 0, 1, 2};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(16, 2147483648));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_DegenerateDims) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {1, 32, 1, 64, 1, 3, 1});
  Shape input_shape = ShapeUtil::MakeShape(F32, {1, 32, 1, 3, 1, 64, 1});
  absl::InlinedVector<int64_t, 3> dimensions = {6, 1, 4, 5, 2, 3, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(32, 64, 3));
  EXPECT_THAT(normalized.permutation, ElementsAre(0, 2, 1));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_TransposeWithGrouping) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {10, 1, 32, 100, 2});
  Shape input_shape = ShapeUtil::MakeShape(F32, {100, 1, 10, 32, 2});
  absl::InlinedVector<int64_t, 3> dimensions = {2, 1, 3, 0, 4};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));

  EXPECT_THAT(normalized.dimensions, ElementsAre(320, 100, 2));
  EXPECT_THAT(normalized.permutation, ElementsAre(1, 0, 2));
}

TEST(ShapeUtilTest,
     GetNormalizedLogicalTransposeShape_NonDefaultLayoutBitcast) {
  Shape output_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {32, 10}, {0, 1});
  Shape input_shape = ShapeUtil::MakeShape(F32, {10, 32});
  absl::InlinedVector<int64_t, 3> dimensions = {1, 0};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));
  EXPECT_THAT(normalized.dimensions, ElementsAre(320));
  EXPECT_THAT(normalized.permutation, ElementsAre(0));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_NonDefaultLayout) {
  Shape input_shape = ShapeUtil::MakeShapeWithDenseLayout(
      BF16, {1, 2, 2, 32768, 32768}, {2, 3, 4, 1, 0});
  Shape output_shape = ShapeUtil::MakeShapeWithDenseLayout(
      BF16, {1, 2, 32768, 32768, 2}, {2, 3, 4, 1, 0});
  absl::InlinedVector<int64_t, 3> dimensions = {0, 1, 4, 3, 2};
  ASSERT_OK_AND_ASSIGN(auto normalized,
                       ShapeUtil::GetNormalizedLogicalTransposeShape(
                           input_shape, output_shape, dimensions));
  EXPECT_THAT(normalized.dimensions, ElementsAre(2, 2, 32768, 32768));
  EXPECT_THAT(normalized.permutation, ElementsAre(0, 3, 2, 1));
}

TEST(ShapeUtilTest, GetNormalizedLogicalTransposeShape_MissingLayout) {
  Shape output_shape = ShapeUtil::MakeShape(F32, {32, 10});
  output_shape.clear_layout();
  Shape input_shape = ShapeUtil::MakeShape(F32, {10, 32});
  absl::InlinedVector<int64_t, 3> dimensions = {1, 0};
  EXPECT_FALSE(ShapeUtil::GetNormalizedLogicalTransposeShape(
                   input_shape, output_shape, dimensions)
                   .ok());
}

class NormalizedTransposeExhaustiveTest
    : public ::testing::TestWithParam<std::vector<int64_t>> {};

// Iterates over all permutations of input layout, output layout, and transpose
// dimensions, so only small inputs are allowed.
TEST_P(NormalizedTransposeExhaustiveTest, AllLayoutsAndPermutations) {
  const std::vector<int64_t>& in_dims = GetParam();
  std::vector<int64_t> in_layout(in_dims.size());
  absl::c_iota(in_layout, 0);
  std::vector<int64_t> transpose_dims(in_dims.size());
  absl::c_iota(transpose_dims, 0);
  std::vector<int64_t> out_layout(in_dims.size());
  absl::c_iota(out_layout, 0);

  for (bool more_in = true; more_in;
       more_in = absl::c_next_permutation(in_layout)) {
    Shape input_shape =
        ShapeUtil::MakeShapeWithDenseLayout(F32, in_dims, in_layout);
    for (bool more_t = true; more_t;
         more_t = absl::c_next_permutation(transpose_dims)) {
      std::vector<int64_t> out_dims = Permute(in_dims, transpose_dims);
      for (bool more_out = true; more_out;
           more_out = absl::c_next_permutation(out_layout)) {
        Shape output_shape =
            ShapeUtil::MakeShapeWithDenseLayout(F32, out_dims, out_layout);
        SCOPED_TRACE(absl::StrCat(
            "input=", input_shape.ToString(/*print_layout=*/true),
            " output=", output_shape.ToString(/*print_layout=*/true),
            " transpose={", absl::StrJoin(transpose_dims, ","), "}"));
        ASSERT_OK_AND_ASSIGN(ShapeUtil::NormalizedTranspose normalized,
                             ShapeUtil::GetNormalizedLogicalTransposeShape(
                                 input_shape, output_shape, transpose_dims));

        // Valid, non-empty permutation of matching rank.
        ASSERT_FALSE(normalized.dimensions.empty());
        ASSERT_EQ(normalized.dimensions.size(), normalized.permutation.size());
        ASSERT_TRUE(IsPermutation(normalized.permutation));

        // Maximally merged and no degenerate dims.
        for (size_t i = 1; i < normalized.permutation.size(); ++i) {
          EXPECT_NE(normalized.permutation[i],
                    normalized.permutation[i - 1] + 1);
        }
        for (int64_t d : normalized.dimensions) {
          EXPECT_GT(d, 1);
        }

        // Normalized input/output shapes are bitcasts of the physical
        // input/output shapes.
        Shape norm_out = ShapeUtil::MakeShapeWithDescendingLayout(
            F32, normalized.dimensions);
        std::vector<int64_t> norm_in_dims = Permute(
            normalized.dimensions, InversePermutation(normalized.permutation));
        Shape norm_in =
            ShapeUtil::MakeShapeWithDescendingLayout(F32, norm_in_dims);
        ASSERT_TRUE(ShapeUtil::ReshapeIsBitcast(
            ShapeUtil::MakeShapeWithDescendingLayoutAndSamePhysicalLayout(
                input_shape),
            norm_in));
        ASSERT_TRUE(ShapeUtil::ReshapeIsBitcast(
            ShapeUtil::MakeShapeWithDescendingLayoutAndSamePhysicalLayout(
                output_shape),
            norm_out));

        // Normalization is idempotent.
        ASSERT_OK_AND_ASSIGN(ShapeUtil::NormalizedTranspose again,
                             ShapeUtil::GetNormalizedLogicalTransposeShape(
                                 norm_in, norm_out, normalized.permutation));
        EXPECT_EQ(again.dimensions, normalized.dimensions);
        EXPECT_EQ(again.permutation, normalized.permutation);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(ShapeUtilTest, NormalizedTransposeExhaustiveTest,
                         ::testing::Values(std::vector<int64_t>{1, 1, 2, 3},
                                           std::vector<int64_t>{1, 2, 3, 4}));

struct MakeValidatedShapeArrayTestCase {
  std::string test_name;
  std::vector<int64_t> dimensions;
  std::vector<bool> expected_dynamic_dimensions;
  std::vector<int64_t> expected_minor_to_major;
};

using MakeValidatedShapeArrayTest =
    ::testing::TestWithParam<MakeValidatedShapeArrayTestCase>;

TEST_P(MakeValidatedShapeArrayTest, CreatesValidatedShapeWithDescendingLayout) {
  const MakeValidatedShapeArrayTestCase& tc = GetParam();

  ASSERT_OK_AND_ASSIGN(Shape shape,
                       ShapeUtil::MakeValidatedShape(F32, tc.dimensions));
  EXPECT_EQ(shape.element_type(), F32);
  EXPECT_THAT(shape.dimensions(), ElementsAreArray(tc.dimensions));
  EXPECT_THAT(shape.dynamic_dimensions(),
              ElementsAreArray(tc.expected_dynamic_dimensions));
  ASSERT_TRUE(shape.has_layout());
  EXPECT_THAT(shape.layout().minor_to_major(),
              ElementsAreArray(tc.expected_minor_to_major));

  ASSERT_OK_AND_ASSIGN(
      Shape descending_shape,
      ShapeUtil::MakeValidatedShapeWithDescendingLayout(F32, tc.dimensions));
  EXPECT_EQ(descending_shape, shape);
  EXPECT_EQ(descending_shape,
            ShapeUtil::MakeShapeWithDescendingLayout(F32, tc.dimensions));
}

INSTANTIATE_TEST_SUITE_P(
    MakeValidatedShapeArrayTests, MakeValidatedShapeArrayTest,
    ::testing::ValuesIn<MakeValidatedShapeArrayTestCase>({
        {"StaticRank3", {2, 3, 4}, {false, false, false}, {2, 1, 0}},
        {"UnboundedDynamic",
         {2, Shape::kUnboundedSize, 4},
         {false, true, false},
         {2, 1, 0}},
        {"Rank8",
         {1, 2, 3, 4, 5, 6, 7, 8},
         {false, false, false, false, false, false, false, false},
         {7, 6, 5, 4, 3, 2, 1, 0}},
        {"Scalar", {}, {}, {}},
    }),
    [](const ::testing::TestParamInfo<MakeValidatedShapeArrayTest::ParamType>&
           info) { return info.param.test_name; });

TEST(ShapeUtilTest, MakeValidatedShapeNonArrayAndInvalidInputs) {
  ASSERT_OK_AND_ASSIGN(Shape token_shape,
                       ShapeUtil::MakeValidatedShape(TOKEN, {}));
  EXPECT_TRUE(token_shape.IsToken());

  ASSERT_OK_AND_ASSIGN(Shape opaque_shape,
                       ShapeUtil::MakeValidatedShape(OPAQUE_TYPE, {}));
  EXPECT_TRUE(opaque_shape.IsOpaque());

  EXPECT_THAT(ShapeUtil::MakeValidatedShape(TOKEN, {1}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid dimensions size")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShape(TUPLE, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: TUPLE")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShape(BUFFER, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: BUFFER")));
  EXPECT_THAT(
      ShapeUtil::MakeValidatedShape(PRIMITIVE_TYPE_INVALID, {}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Unsupported element type: PRIMITIVE_TYPE_INVALID")));
  EXPECT_THAT(
      ShapeUtil::MakeValidatedShape(static_cast<PrimitiveType>(9999), {}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Unsupported element type: 9999")));

  ASSERT_OK_AND_ASSIGN(Shape token_dynamic_shape,
                       ShapeUtil::MakeValidatedShape(TOKEN, {}, {}));
  EXPECT_TRUE(token_dynamic_shape.IsToken());
  EXPECT_THAT(ShapeUtil::MakeValidatedShape(F32, {2, 3}, {false}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("dynamic dimensions size")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShape(F32, {-2}, {true}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid dimension size")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShape(TOKEN, {1}, {false}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid dimensions size")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShape(TUPLE, {}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: TUPLE")));

  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDescendingLayout(TOKEN, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: TOKEN")));
  EXPECT_THAT(
      ShapeUtil::MakeValidatedShapeWithDescendingLayout(OPAQUE_TYPE, {}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Unsupported element type: OPAQUE_TYPE")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDescendingLayout(TUPLE, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: TUPLE")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDescendingLayout(BUFFER, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: BUFFER")));
  EXPECT_THAT(
      ShapeUtil::MakeValidatedShapeWithDescendingLayout(PRIMITIVE_TYPE_INVALID,
                                                        {}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Unsupported element type: PRIMITIVE_TYPE_INVALID")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDescendingLayout(
                  static_cast<PrimitiveType>(9999), {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: 9999")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDenseLayout(TOKEN, {}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: TOKEN")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDenseLayout(OPAQUE_TYPE, {}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: OPAQUE_TYPE")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDenseLayout(BUFFER, {}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: BUFFER")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDenseLayout(
                  static_cast<PrimitiveType>(9999), {}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported element type: 9999")));
  EXPECT_THAT(
      ShapeUtil::MakeValidatedShapeWithDescendingLayout(F32, {2, -2, 4}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Invalid dimension size")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDescendingLayout(
                  F32, {1LL << 31, 1LL << 31}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("overflow in static extent product")));
  EXPECT_THAT(
      ShapeUtil::MakeValidatedShapeWithDenseLayout(F32, {2, -2, 4}, {2, 1, 0}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Invalid dimension size")));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDenseLayout(
                  F32, {1LL << 31, 1LL << 31}, {1, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("overflow in static extent product")));
  ASSERT_OK_AND_ASSIGN(Shape dense_unbounded,
                       ShapeUtil::MakeValidatedShapeWithDenseLayout(
                           F32, {2, Shape::kUnboundedSize, 4}, {0, 2, 1}));
  EXPECT_THAT(dense_unbounded.dynamic_dimensions(),
              ElementsAre(false, true, false));
  ASSERT_TRUE(dense_unbounded.has_layout());
  EXPECT_THAT(dense_unbounded.layout().minor_to_major(), ElementsAre(0, 2, 1));
  EXPECT_THAT(ShapeUtil::MakeValidatedShapeWithDenseLayout(F32, {2, 3}, {0, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("duplicate values")));
}

}  // namespace
}  // namespace xla
