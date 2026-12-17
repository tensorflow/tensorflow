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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "xla/hlo/testlib/test.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/pjrt/tiled_linearizer.h"
#include "xla/pjrt/transpose.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

constexpr int64_t kSmallTargetChunkBytes = 128;

Literal MakeDeterministicLiteral(const Shape& shape) {
  Literal literal(shape);
  auto* bytes = static_cast<uint8_t*>(literal.untyped_data());
  if (primitive_util::IsSubByteNonPredType(shape.element_type())) {
    const uint8_t mask = static_cast<uint8_t>(
        (1u << primitive_util::BitWidth(shape.element_type())) - 1u);
    for (int64_t i = 0; i < literal.size_bytes(); ++i) {
      bytes[i] = static_cast<uint8_t>((i * 131 + 17) & mask);
    }
    return literal;
  }
  for (int64_t i = 0; i < literal.size_bytes(); ++i) {
    // Values in [1, 120] avoid IEEE-754 NaN/Inf bit patterns for BF16/F32/F64.
    bytes[i] = static_cast<uint8_t>((i * 131 + 17) % 120 + 1);
  }
  return literal;
}

Shape MakePackedShape(PrimitiveType type, absl::Span<const int64_t> dims,
                      absl::Span<const int64_t> minor_to_major) {
  Shape shape = ShapeUtil::MakeShapeWithDenseLayout(type, dims, minor_to_major);
  shape.mutable_layout()->set_element_size_in_bits(
      primitive_util::BitWidth(type));
  return shape;
}

std::vector<uint8_t> RunH2DChunks(const TransposePlan& plan,
                                  const void* host_src,
                                  size_t total_device_bytes) {
  std::vector<uint8_t> out(total_device_bytes, 0xAB);
  for (int i = 0; i < plan.Parallelism(); ++i) {
    plan.ExecuteChunk(i, host_src, out.data() + plan.OutputChunkOffsetBytes(i),
                      /*input_is_global=*/true, /*output_is_global=*/false);
  }
  return out;
}

Literal RunD2HChunks(const TransposePlan& plan,
                     absl::Span<const uint8_t> device_src,
                     const Shape& host_shape) {
  Literal out(host_shape);
  for (int i = 0; i < plan.Parallelism(); ++i) {
    plan.ExecuteChunk(i, device_src.data() + plan.InputChunkOffsetBytes(i),
                      out.untyped_data(), /*input_is_global=*/false,
                      /*output_is_global=*/true);
  }
  return out;
}

TEST(ChunkedTiledLinearizerTest, UntiledAtOrBelowTargetChunkBytesReturnsNull) {
  Shape host_shape = ShapeUtil::MakeShape(F32, {4, 8});  // 128 B
  Shape col_major_device =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {0, 1});

  EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
                col_major_device, kSmallTargetChunkBytes),
            nullptr);
}

TEST(ChunkedTiledLinearizerTest,
     UntiledPackedSubByteUnalignedMinorDimReturnsNull) {
  Shape host_shape = ShapeUtil::MakeShape(S4, {33, 130});
  Shape device_shape = MakePackedShape(S4, {33, 130}, {0, 1});

  EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
                device_shape, kSmallTargetChunkBytes),
            nullptr);
  EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                /*is_h2d=*/false, host_shape,
                /*host_byte_strides=*/std::nullopt, device_shape,
                kSmallTargetChunkBytes),
            nullptr);
}

TEST(ChunkedTiledLinearizerTest, UntiledDynamicShapeReturnsNull) {
  Shape host_shape = ShapeUtil::MakeShape(F32, {16, 16});
  Shape dynamic_device =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 16}, {0, 1});
  dynamic_device.set_dynamic_dimension(0, true);

  EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
                dynamic_device, kSmallTargetChunkBytes),
            nullptr);
}

TEST(ChunkedTiledLinearizerTest, UntiledNonNativeElementSizeReturnsNull) {
  Shape host_shape = ShapeUtil::MakeShape(BF16, {32, 16});
  Shape padded_device =
      ShapeUtil::MakeShapeWithDenseLayout(BF16, {32, 16}, {0, 1});
  padded_device.mutable_layout()->set_element_size_in_bits(32);

  EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
                padded_device, kSmallTargetChunkBytes),
            nullptr);
}

struct UntiledLayoutCase {
  std::string name;
  Shape device_shape;
};

class ChunkedUntiledLayoutTest
    : public ::testing::TestWithParam<UntiledLayoutCase> {};

TEST_P(ChunkedUntiledLayoutTest, H2DAndD2HExecuteChunkMatchesRelayout) {
  const Shape& device_shape = GetParam().device_shape;
  Shape host_shape = ShapeUtil::MakeShape(device_shape.element_type(),
                                          device_shape.dimensions());
  Literal src_literal = MakeDeterministicLiteral(host_shape);
  Literal expected_device_literal = src_literal.Relayout(device_shape.layout());

  std::shared_ptr<TransposePlan> h2d_plan =
      TiledLinearizer::CreateChunkedTransposePlan(
          /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
          device_shape, kSmallTargetChunkBytes);
  ASSERT_NE(h2d_plan, nullptr);
  EXPECT_GT(h2d_plan->Parallelism(), 1);
  std::vector<uint8_t> device_bytes =
      RunH2DChunks(*h2d_plan, src_literal.untyped_data(),
                   ShapeUtil::ArraySize(device_shape));
  const auto* expected_ptr =
      static_cast<const uint8_t*>(expected_device_literal.untyped_data());
  EXPECT_EQ(
      absl::MakeConstSpan(device_bytes),
      absl::MakeConstSpan(expected_ptr, expected_device_literal.size_bytes()));

  std::shared_ptr<TransposePlan> d2h_plan =
      TiledLinearizer::CreateChunkedTransposePlan(
          /*is_h2d=*/false, host_shape, /*host_byte_strides=*/std::nullopt,
          device_shape, kSmallTargetChunkBytes);
  ASSERT_NE(d2h_plan, nullptr);
  EXPECT_GT(d2h_plan->Parallelism(), 1);
  Literal delin_literal = RunD2HChunks(*d2h_plan, device_bytes, host_shape);
  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, delin_literal));
}

INSTANTIATE_TEST_SUITE_P(
    UntiledLayouts, ChunkedUntiledLayoutTest,
    ::testing::Values(
        UntiledLayoutCase{
            "S4_2D_Unpacked",
            ShapeUtil::MakeShapeWithDenseLayout(S4, {32, 130}, {0, 1})},
        UntiledLayoutCase{
            "S8_2D",
            ShapeUtil::MakeShapeWithDenseLayout(S8, {32, 130}, {0, 1})},
        UntiledLayoutCase{
            "BF16_2D",
            ShapeUtil::MakeShapeWithDenseLayout(BF16, {32, 65}, {0, 1})},
        UntiledLayoutCase{
            "F32_2D",
            ShapeUtil::MakeShapeWithDenseLayout(F32, {32, 17}, {0, 1})},
        UntiledLayoutCase{
            "F32_2D_SameLayout",
            ShapeUtil::MakeShapeWithDenseLayout(F32, {32, 17}, {1, 0})},
        UntiledLayoutCase{
            "F64_2D",
            ShapeUtil::MakeShapeWithDenseLayout(F64, {16, 17}, {0, 1})},
        UntiledLayoutCase{
            "C128_2D",
            ShapeUtil::MakeShapeWithDenseLayout(C128, {16, 9}, {0, 1})},
        UntiledLayoutCase{
            "F32_3D",
            ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 16, 17}, {1, 2, 0})},
        UntiledLayoutCase{
            "BF16_4D", ShapeUtil::MakeShapeWithDenseLayout(BF16, {2, 4, 17, 16},
                                                           {2, 3, 0, 1})}),
    [](const ::testing::TestParamInfo<UntiledLayoutCase>& info) {
      return info.param.name;
    });

class ChunkedUntiledPackedSubByteTest
    : public ::testing::TestWithParam<UntiledLayoutCase> {};

TEST_P(ChunkedUntiledPackedSubByteTest, H2DAndD2HExecuteChunkMatchesPackIntN) {
  const Shape& device_shape = GetParam().device_shape;
  Shape host_shape = ShapeUtil::MakeShape(device_shape.element_type(),
                                          device_shape.dimensions());
  Literal src_literal = MakeDeterministicLiteral(host_shape);
  Layout unpacked_device_layout = device_shape.layout();
  unpacked_device_layout.set_element_size_in_bits(0);
  Literal relaid_literal = src_literal.Relayout(unpacked_device_layout);
  const int64_t packed_bytes = ShapeUtil::ArraySize(device_shape);
  std::vector<char> expected_packed(packed_bytes, 0);
  PackIntN(primitive_util::BitWidth(device_shape.element_type()),
           absl::MakeConstSpan(
               static_cast<const char*>(relaid_literal.untyped_data()),
               relaid_literal.size_bytes()),
           absl::MakeSpan(expected_packed));

  std::shared_ptr<TransposePlan> h2d_plan =
      TiledLinearizer::CreateChunkedTransposePlan(
          /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
          device_shape, kSmallTargetChunkBytes);
  ASSERT_NE(h2d_plan, nullptr);
  EXPECT_GT(h2d_plan->Parallelism(), 1);
  std::vector<uint8_t> device_bytes =
      RunH2DChunks(*h2d_plan, src_literal.untyped_data(), packed_bytes);
  EXPECT_EQ(absl::MakeConstSpan(device_bytes),
            absl::MakeConstSpan(
                reinterpret_cast<const uint8_t*>(expected_packed.data()),
                expected_packed.size()));

  std::shared_ptr<TransposePlan> d2h_plan =
      TiledLinearizer::CreateChunkedTransposePlan(
          /*is_h2d=*/false, host_shape, /*host_byte_strides=*/std::nullopt,
          device_shape, kSmallTargetChunkBytes);
  ASSERT_NE(d2h_plan, nullptr);
  EXPECT_GT(d2h_plan->Parallelism(), 1);
  Literal delin_literal = RunD2HChunks(*d2h_plan, device_bytes, host_shape);
  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, delin_literal));
}

INSTANTIATE_TEST_SUITE_P(
    UntiledPackedSubByte, ChunkedUntiledPackedSubByteTest,
    ::testing::Values(
        UntiledLayoutCase{"S4_2D_Transposed",
                          MakePackedShape(S4, {32, 130}, {0, 1})},
        UntiledLayoutCase{"S4_2D_SameLayout",
                          MakePackedShape(S4, {32, 130}, {1, 0})},
        UntiledLayoutCase{"S4_1D_OddLength", MakePackedShape(S4, {1025}, {0})},
        UntiledLayoutCase{"U2_2D_Transposed",
                          MakePackedShape(U2, {32, 130}, {0, 1})},
        UntiledLayoutCase{"U1_2D_Transposed",
                          MakePackedShape(U1, {32, 130}, {0, 1})}),
    [](const ::testing::TestParamInfo<UntiledLayoutCase>& info) {
      return info.param.name;
    });

struct StridedInt32Inputs {
  std::vector<int32_t> strided;
  std::vector<int32_t> expected;
};

StridedInt32Inputs MakeStridedInt32Inputs(int64_t num_elems) {
  StridedInt32Inputs inputs;
  inputs.strided.resize(2 * num_elems);
  inputs.expected.resize(num_elems);
  for (int64_t i = 0; i < num_elems; ++i) {
    inputs.strided[2 * i] = static_cast<int32_t>(i + 10);
    inputs.strided[2 * i + 1] = -999;
    inputs.expected[i] = static_cast<int32_t>(i + 10);
  }
  return inputs;
}

std::vector<uint8_t> MakeRowPaddedBytes(const Literal& row_major_literal,
                                        int64_t rows, int64_t cols,
                                        int64_t padded_cols,
                                        size_t elem_bytes) {
  std::vector<uint8_t> padded(rows * padded_cols * elem_bytes, 0x7F);
  const auto* src_bytes =
      static_cast<const uint8_t*>(row_major_literal.untyped_data());
  for (int64_t r = 0; r < rows; ++r) {
    std::copy_n(src_bytes + r * cols * elem_bytes, cols * elem_bytes,
                padded.data() + r * padded_cols * elem_bytes);
  }
  return padded;
}

TEST(ChunkedTiledLinearizerTest, Untiled1DStridedH2DGathersExpectedElements) {
  constexpr int64_t kElems = 128;
  Shape rank1_shape = ShapeUtil::MakeShape(S32, {kElems});
  StridedInt32Inputs inputs = MakeStridedInt32Inputs(kElems);
  const std::vector<int64_t> stride2_bytes = {2 * sizeof(int32_t)};

  std::shared_ptr<TransposePlan> plan =
      TiledLinearizer::CreateChunkedTransposePlan(
          /*is_h2d=*/true, rank1_shape, stride2_bytes, rank1_shape,
          kSmallTargetChunkBytes);
  ASSERT_NE(plan, nullptr);
  EXPECT_GT(plan->Parallelism(), 1);
  std::vector<uint8_t> out = RunH2DChunks(*plan, inputs.strided.data(),
                                          ShapeUtil::ArraySize(rank1_shape));

  const auto* expected_bytes =
      reinterpret_cast<const uint8_t*>(inputs.expected.data());
  EXPECT_EQ(absl::MakeConstSpan(out),
            absl::MakeConstSpan(expected_bytes,
                                inputs.expected.size() * sizeof(int32_t)));
}

TEST(ChunkedTiledLinearizerTest, Untiled2DRowPaddedH2DMatchesUnpaddedRowMajor) {
  constexpr int64_t kRows = 16;
  constexpr int64_t kCols = 17;
  constexpr int64_t kPaddedCols = 24;
  Shape shape = ShapeUtil::MakeShape(F32, {kRows, kCols});
  Literal src_literal = MakeDeterministicLiteral(shape);
  std::vector<uint8_t> padded_src =
      MakeRowPaddedBytes(src_literal, kRows, kCols, kPaddedCols, sizeof(float));
  const auto* src_bytes =
      static_cast<const uint8_t*>(src_literal.untyped_data());
  const std::vector<int64_t> padded_strides = {
      static_cast<int64_t>(kPaddedCols * sizeof(float)), sizeof(float)};

  std::shared_ptr<TransposePlan> plan =
      TiledLinearizer::CreateChunkedTransposePlan(/*is_h2d=*/true, shape,
                                                  padded_strides, shape,
                                                  kSmallTargetChunkBytes);
  ASSERT_NE(plan, nullptr);
  EXPECT_GT(plan->Parallelism(), 1);
  std::vector<uint8_t> out =
      RunH2DChunks(*plan, padded_src.data(), ShapeUtil::ArraySize(shape));

  EXPECT_EQ(absl::MakeConstSpan(out),
            absl::MakeConstSpan(src_bytes, src_literal.size_bytes()));
}

}  // namespace
}  // namespace xla
