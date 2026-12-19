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

#include "xla/pjrt/tiled_linearizer.h"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/ef57.h"
#include "xla/error_spec.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_comparison.h"
#include "xla/literal_util.h"
#include "xla/pjrt/transpose.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

TEST(TiledLinearizerTest, C128PlaneBytePositions) {
  constexpr int64_t kRows = 5;
  constexpr int64_t kCols = 7;
  const Shape host_shape = ShapeUtil::MakeShape(C128, {kRows, kCols});
  Layout device_layout = LayoutUtil::MakeDescendingLayout(2);
  device_layout.mutable_tiles()->push_back(Tile({2, 4}));
  constexpr int64_t kTileRows = 2;
  constexpr int64_t kTileCols = 4;
  constexpr int64_t kPlaneFloats = 6 * 8;  // ceil(5/2)*2 * ceil(7/4)*4

  std::vector<std::complex<double>> src(kRows * kCols);
  for (int64_t r = 0; r < kRows; ++r) {
    for (int64_t c = 0; c < kCols; ++c) {
      src[r * kCols + c] =
          std::complex<double>(1.25 * (r * kCols + c) + 0.1234567890123,
                               -2.5 * (r * kCols + c) - 0.9876543210987);
    }
  }
  std::vector<int64_t> strides(2);
  ASSERT_OK(
      ShapeUtil::UnpackedByteStrides(host_shape, absl::MakeSpan(strides)));

  // H2D: verify all 4 planes [real_hi, real_lo, imag_hi, imag_lo] at exact
  // tiled byte offsets.
  std::vector<uint32_t> dev_words(4 * kPlaneFloats, 0xaaaaaaaaU);
  auto dev_bytes = absl::MakeSpan(reinterpret_cast<uint8_t*>(dev_words.data()),
                                  dev_words.size() * sizeof(uint32_t));
  ASSERT_OK(TiledLinearizer::LinearizeUsingTransposeInto(
      dev_bytes, src.data(), host_shape, strides, device_layout,
      /*set_padding_to_nan=*/false, /*dynamic_sizes=*/{},
      TiledLinearizer::ParallelismOptions{}));
  const auto* dev_f32 = reinterpret_cast<const float*>(dev_bytes.data());
  auto tiled_idx = [&](int64_t r, int64_t c) {
    return ((r / kTileRows) * 2 + (c / kTileCols)) * (kTileRows * kTileCols) +
           (r % kTileRows) * kTileCols + (c % kTileCols);
  };
  for (int64_t r = 0; r < kRows; ++r) {
    for (int64_t c = 0; c < kCols; ++c) {
      auto [re_hi, re_lo] = SplitF64ToF32(src[r * kCols + c].real());
      auto [im_hi, im_lo] = SplitF64ToF32(src[r * kCols + c].imag());
      const int64_t idx = tiled_idx(r, c);
      EXPECT_EQ(absl::bit_cast<uint32_t>(dev_f32[0 * kPlaneFloats + idx]),
                absl::bit_cast<uint32_t>(re_hi));
      EXPECT_EQ(absl::bit_cast<uint32_t>(dev_f32[1 * kPlaneFloats + idx]),
                absl::bit_cast<uint32_t>(re_lo));
      EXPECT_EQ(absl::bit_cast<uint32_t>(dev_f32[2 * kPlaneFloats + idx]),
                absl::bit_cast<uint32_t>(im_hi));
      EXPECT_EQ(absl::bit_cast<uint32_t>(dev_f32[3 * kPlaneFloats + idx]),
                absl::bit_cast<uint32_t>(im_lo));
    }
  }

  // D2H: verify Delinearize reconstructs exact complex128 values from the raw
  // 4-plane buffer.
  ASSERT_OK_AND_ASSIGN(Literal roundtrip, Literal::Make(host_shape));
  ASSERT_OK(TiledLinearizer::Delinearize(
      host_shape, dev_bytes, device_layout, &roundtrip,
      TiledLinearizer::ParallelismOptions{}));
  const auto* got =
      reinterpret_cast<const std::complex<double>*>(roundtrip.untyped_data());
  for (int64_t i = 0; i < kRows * kCols; ++i) {
    auto [re_hi, re_lo] = SplitF64ToF32(src[i].real());
    auto [im_hi, im_lo] = SplitF64ToF32(src[i].imag());
    const double want_re =
        static_cast<double>(re_hi) + static_cast<double>(re_lo);
    const double want_im =
        static_cast<double>(im_hi) + static_cast<double>(im_lo);
    EXPECT_EQ(absl::bit_cast<uint64_t>(got[i].real()),
              absl::bit_cast<uint64_t>(want_re));
    EXPECT_EQ(absl::bit_cast<uint64_t>(got[i].imag()),
              absl::bit_cast<uint64_t>(want_im));
  }
}

TEST(TiledLinearizerTest, RejectsUnalignedMultiPlaneTailPadding) {
  const Shape host_shape = ShapeUtil::MakeShape(F64, {3, 5});
  Layout device_layout = LayoutUtil::MakeDescendingLayout(2);
  device_layout.mutable_tiles()->push_back(Tile({2, 128}));
  device_layout.set_tail_padding_alignment_in_elements(1024);
  std::vector<int64_t> strides(2);
  ASSERT_OK(
      ShapeUtil::UnpackedByteStrides(host_shape, absl::MakeSpan(strides)));
  ASSERT_OK_AND_ASSIGN(Literal literal, Literal::Make(host_shape));
  std::vector<uint32_t> dev_words(2 * 1024, 0);
  auto dev_bytes = absl::MakeSpan(reinterpret_cast<uint8_t*>(dev_words.data()),
                                  dev_words.size() * sizeof(uint32_t));
  EXPECT_FALSE(TiledLinearizer::LinearizeUsingTransposeInto(
                   dev_bytes, literal.untyped_data(), host_shape, strides,
                   device_layout, /*set_padding_to_nan=*/false,
                   /*dynamic_sizes=*/{}, TiledLinearizer::ParallelismOptions{})
                   .ok());
  EXPECT_FALSE(TiledLinearizer::Delinearize(
                   host_shape, dev_bytes, device_layout, &literal,
                   TiledLinearizer::ParallelismOptions{})
                   .ok());
}

TEST(TiledLinearizerTest, MismatchedByteAlignedSubtileMatchesPackingFactor) {
  struct Case {
    absl::string_view mismatched;
    absl::string_view expected;
  };
  for (const Case& c : {Case{"bf16[17,130]{1,0:T(8,128)(4,1)}",
                             "bf16[17,130]{1,0:T(8,128)(2,1)}"},
                        Case{"s8[17,130]{1,0:T(8,128)(2,1)}",
                             "s8[17,130]{1,0:T(8,128)(4,1)}"}}) {
    SCOPED_TRACE(c.mismatched);
    ASSERT_OK_AND_ASSIGN(Shape bad_shape, ParseShape(c.mismatched));
    ASSERT_OK_AND_ASSIGN(Shape ref_shape, ParseShape(c.expected));
    Shape host_shape = ShapeUtil::MakeShapeWithDescendingLayout(
        bad_shape.element_type(), bad_shape.dimensions());
    ASSERT_OK_AND_ASSIGN(Literal src, MakeFakeLiteral(host_shape));
    std::vector<int64_t> strides(host_shape.dimensions().size());
    ASSERT_OK(
        ShapeUtil::UnpackedByteStrides(host_shape, absl::MakeSpan(strides)));
    const int64_t dev_size = ShapeUtil::ArraySize(ref_shape);
    ASSERT_EQ(ShapeUtil::ArraySize(bad_shape), dev_size);
    std::vector<uint32_t> bad_words(dev_size / sizeof(uint32_t), 0xaaaaaaaau);
    std::vector<uint32_t> ref_words(dev_size / sizeof(uint32_t), 0xbbbbbbbbu);
    ASSERT_OK(TiledLinearizer::LinearizeUsingTransposeInto(
        absl::MakeSpan(reinterpret_cast<uint8_t*>(bad_words.data()), dev_size),
        src.untyped_data(), host_shape, strides, bad_shape.layout(),
        /*set_padding_to_nan=*/false, /*dynamic_sizes=*/{},
        TiledLinearizer::ParallelismOptions{}));
    ASSERT_OK(TiledLinearizer::LinearizeUsingTransposeInto(
        absl::MakeSpan(reinterpret_cast<uint8_t*>(ref_words.data()), dev_size),
        src.untyped_data(), host_shape, strides, ref_shape.layout(),
        /*set_padding_to_nan=*/false, /*dynamic_sizes=*/{},
        TiledLinearizer::ParallelismOptions{}));
    EXPECT_EQ(bad_words, ref_words);
  }
}

TEST(TiledLinearizerTest, Unpacked1DOverrankedTileIsFlatInBothPaths) {
  constexpr int64_t kFlatBytes = 8320 * sizeof(float);
  constexpr int64_t kTargetChunkBytes = 4096;
  constexpr int64_t kAlign = 64;
  for (absl::string_view shape_str :
       {"f32[8320]{0:T(8,128)}", "f32[8320]{0:T(8,128)(2,1)}"}) {
    SCOPED_TRACE(shape_str);
    ASSERT_OK_AND_ASSIGN(Shape dev_shape, ParseShape(shape_str));
    const Layout& dev_layout = dev_shape.layout();
    Shape host_shape = ShapeUtil::MakeShapeWithDescendingLayout(
        dev_shape.element_type(), dev_shape.dimensions());
    ASSERT_OK_AND_ASSIGN(Literal src, MakeFakeLiteral(host_shape));
    std::vector<int64_t> strides(1);
    ASSERT_OK(
        ShapeUtil::UnpackedByteStrides(host_shape, absl::MakeSpan(strides)));

    const int64_t dev_size = ShapeUtil::ArraySize(dev_shape);
    ASSERT_GE(dev_size, kFlatBytes);
    std::vector<uint32_t> dev_words(
        CeilOfRatio<int64_t>(dev_size, sizeof(uint32_t)), 0xaaaaaaaaU);
    auto dev_bytes =
        absl::MakeSpan(reinterpret_cast<uint8_t*>(dev_words.data()), dev_size);
    ASSERT_OK(TiledLinearizer::LinearizeUsingTransposeInto(
        dev_bytes, src.untyped_data(), host_shape, strides, dev_layout,
        /*set_padding_to_nan=*/false, /*dynamic_sizes=*/{},
        TiledLinearizer::ParallelismOptions{}));
    ASSERT_OK_AND_ASSIGN(Literal roundtrip, Literal::Make(host_shape));
    ASSERT_OK(TiledLinearizer::Delinearize(
        host_shape, dev_bytes, dev_layout, &roundtrip,
        TiledLinearizer::ParallelismOptions{}));
    EXPECT_EQ(src, roundtrip);

    std::shared_ptr<TransposePlan> h2d_plan =
        TiledLinearizer::CreateChunkedTransposePlan(
            /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
            dev_shape, kTargetChunkBytes, kAlign, kAlign);
    std::shared_ptr<TransposePlan> d2h_plan =
        TiledLinearizer::CreateChunkedTransposePlan(
            /*is_h2d=*/false, host_shape, /*host_byte_strides=*/std::nullopt,
            dev_shape, kTargetChunkBytes, kAlign, kAlign);
    ASSERT_NE(h2d_plan, nullptr);
    ASSERT_NE(d2h_plan, nullptr);

    const int last_h2d = h2d_plan->Parallelism() - 1;
    EXPECT_EQ(h2d_plan->OutputChunkOffsetBytes(last_h2d) +
                  h2d_plan->OutputChunkSizeBytes(last_h2d),
              kFlatBytes);
    const int last_d2h = d2h_plan->Parallelism() - 1;
    EXPECT_EQ(d2h_plan->InputChunkOffsetBytes(last_d2h) +
                  d2h_plan->InputChunkSizeBytes(last_d2h),
              kFlatBytes);

    std::vector<uint32_t> chunked_words(dev_words.size(), 0xccccccccU);
    auto* chunked_bytes = reinterpret_cast<uint8_t*>(chunked_words.data());
    for (int i = 0; i < h2d_plan->Parallelism(); ++i) {
      h2d_plan->ExecuteChunk(
          i, src.untyped_data(),
          chunked_bytes + h2d_plan->OutputChunkOffsetBytes(i),
          /*input_is_global=*/true, /*output_is_global=*/false);
    }
    EXPECT_EQ(absl::MakeConstSpan(chunked_bytes, kFlatBytes),
              absl::MakeConstSpan(dev_bytes.data(), kFlatBytes));
    ASSERT_OK_AND_ASSIGN(Literal chunked_rt, Literal::Make(host_shape));
    for (int i = 0; i < d2h_plan->Parallelism(); ++i) {
      d2h_plan->ExecuteChunk(
          i, chunked_bytes + d2h_plan->InputChunkOffsetBytes(i),
          chunked_rt.untyped_data(), /*input_is_global=*/false,
          /*output_is_global=*/true);
    }
    EXPECT_EQ(src, chunked_rt);
  }
}

class TiledLinearizerRoundTripTest
    : public ::testing::TestWithParam<absl::string_view> {};

TEST_P(TiledLinearizerRoundTripTest, LinearizeDelinearizeAndChunked) {
  ASSERT_OK_AND_ASSIGN(Shape dev_shape, ParseShape(GetParam()));
  const Layout& dev_layout = dev_shape.layout();
  Shape host_shape = ShapeUtil::MakeShapeWithDescendingLayout(
      dev_shape.element_type(), dev_shape.dimensions());
  ASSERT_OK_AND_ASSIGN(Literal src, MakeFakeLiteral(host_shape));
  std::vector<int64_t> strides(host_shape.dimensions().size());
  ASSERT_OK(
      ShapeUtil::UnpackedByteStrides(host_shape, absl::MakeSpan(strides)));

  const int64_t prefix_bytes = dev_layout.dynamic_shape_metadata_prefix_bytes();
  std::vector<uint32_t> dyn_sizes;
  if (dev_shape.is_dynamic() || prefix_bytes > 0) {
    dyn_sizes.assign(dev_shape.dimensions().begin(),
                     dev_shape.dimensions().end());
  }
  const int64_t dev_size = ShapeUtil::ArraySize(dev_shape);
  const int64_t total_size = prefix_bytes + dev_size;
  std::vector<uint32_t> dev_words(
      CeilOfRatio<int64_t>(total_size, sizeof(uint32_t)), 0xaaaaaaaaU);
  auto dev_bytes =
      absl::MakeSpan(reinterpret_cast<uint8_t*>(dev_words.data()), total_size);
  ASSERT_OK(TiledLinearizer::LinearizeUsingTransposeInto(
      dev_bytes, src.untyped_data(), host_shape, strides, dev_layout,
      /*set_padding_to_nan=*/false, dyn_sizes,
      TiledLinearizer::ParallelismOptions{}));
  ASSERT_OK_AND_ASSIGN(Literal roundtrip, Literal::Make(host_shape));
  ASSERT_OK(TiledLinearizer::Delinearize(
      host_shape, dev_bytes.subspan(prefix_bytes), dev_layout, &roundtrip,
      TiledLinearizer::ParallelismOptions{}));
  const PrimitiveType type = dev_shape.element_type();
  if (type == F64 || type == C128) {
    EXPECT_OK(literal_comparison::Near(src, roundtrip, ErrorSpec(1e-12),
                                       /*detailed_message=*/false,
                                       /*miscompare_callback=*/nullptr));
  } else {
    EXPECT_EQ(src, roundtrip);
  }

  constexpr int64_t kTargetChunkBytes = 4096;
  constexpr int64_t kAlign = 64;
  std::shared_ptr<TransposePlan> h2d_plan =
      TiledLinearizer::CreateChunkedTransposePlan(
          /*is_h2d=*/true, host_shape, /*host_byte_strides=*/std::nullopt,
          dev_shape, kTargetChunkBytes, kAlign, kAlign,
          /*split_wide_elements_into_32bit_planes=*/true);
  std::shared_ptr<TransposePlan> d2h_plan =
      TiledLinearizer::CreateChunkedTransposePlan(
          /*is_h2d=*/false, host_shape, /*host_byte_strides=*/std::nullopt,
          dev_shape, kTargetChunkBytes, kAlign, kAlign,
          /*split_wide_elements_into_32bit_planes=*/true);
  const int64_t bit_width = primitive_util::BitWidth(type);
  Shape untail_padded_shape = dev_shape;
  untail_padded_shape.mutable_layout()->set_tail_padding_alignment_in_elements(
      1);
  const int64_t untail_padded_size = ShapeUtil::ArraySize(untail_padded_shape);
  if (untail_padded_size > kTargetChunkBytes && prefix_bytes % kAlign == 0 &&
      (dev_shape.dimensions().size() == 1 || bit_width > 32 ||
       prefix_bytes > 0 ||
       dev_layout.tail_padding_alignment_in_elements() > 1)) {
    ASSERT_NE(h2d_plan, nullptr);
    ASSERT_NE(d2h_plan, nullptr);
  } else if (prefix_bytes % kAlign != 0) {
    EXPECT_EQ(h2d_plan, nullptr);
    EXPECT_NE(d2h_plan, nullptr);
  }
  if (h2d_plan != nullptr && d2h_plan != nullptr) {
    const int num_planes = h2d_plan->NumChunkPlanes();
    EXPECT_EQ(num_planes, bit_width <= 32 ? 1 : (bit_width == 64 ? 2 : 4));
    EXPECT_EQ(d2h_plan->NumChunkPlanes(), num_planes);
    const int64_t plane_stride = h2d_plan->ChunkPlaneStrideBytes();
    if (num_planes > 1) {
      EXPECT_EQ(d2h_plan->ChunkPlaneStrideBytes(), plane_stride);
      EXPECT_EQ(dev_size, num_planes * plane_stride);
    }
    std::vector<uint32_t> chunked_words(dev_words.size(), 0xccccccccU);
    auto* chunked_bytes = reinterpret_cast<uint8_t*>(chunked_words.data());
    if (prefix_bytes > 0) {
      std::memset(chunked_bytes, 0, prefix_bytes);
      absl::c_copy(dyn_sizes, chunked_words.data());
    }
    const int last_chunk = h2d_plan->Parallelism() - 1;
    const int64_t tiled_bytes =
        num_planes * (h2d_plan->OutputChunkOffsetBytes(last_chunk) +
                      h2d_plan->OutputChunkSizeBytes(last_chunk));
    EXPECT_EQ(tiled_bytes, untail_padded_size);
    if (dev_size > tiled_bytes) {
      std::memset(chunked_bytes + prefix_bytes + tiled_bytes, 0,
                  dev_size - tiled_bytes);
    }
    for (int i = 0; i < h2d_plan->Parallelism(); ++i) {
      const int64_t csize = h2d_plan->OutputChunkSizeBytes(i);
      const int64_t coff = h2d_plan->OutputChunkOffsetBytes(i);
      std::vector<uint8_t> slot(num_planes * csize, 0xef);
      h2d_plan->ExecuteChunk(i, src.untyped_data(), slot.data(),
                             /*input_is_global=*/true,
                             /*output_is_global=*/false);
      for (int p = 0; p < num_planes; ++p) {
        std::copy_n(slot.data() + p * csize, csize,
                    chunked_bytes + prefix_bytes + p * plane_stride + coff);
      }
    }
    EXPECT_EQ(absl::MakeConstSpan(chunked_bytes, total_size),
              absl::MakeConstSpan(dev_bytes));
    ASSERT_OK_AND_ASSIGN(Literal chunked_rt, Literal::Make(host_shape));
    for (int i = 0; i < d2h_plan->Parallelism(); ++i) {
      const int64_t csize = d2h_plan->InputChunkSizeBytes(i);
      const int64_t coff = d2h_plan->InputChunkOffsetBytes(i);
      std::vector<uint8_t> slot(num_planes * csize);
      for (int p = 0; p < num_planes; ++p) {
        std::copy_n(chunked_bytes + prefix_bytes + p * plane_stride + coff,
                    csize, slot.data() + p * csize);
      }
      d2h_plan->ExecuteChunk(i, slot.data(), chunked_rt.untyped_data(),
                             /*input_is_global=*/false,
                             /*output_is_global=*/true);
    }
    EXPECT_EQ(roundtrip, chunked_rt);
  }
}

INSTANTIATE_TEST_SUITE_P(
    PackedAndR1, TiledLinearizerRoundTripTest,
    ::testing::Values(
        "f32[8320]{0:T(1024)}", "s4[8492]{0:T(256)E(4)}",
        "bf16[4396]{0:T(1024)(128)(2,1)E(16)}",
        "bf16[65836]{0:T(1024)(128)(2,1)E(16)}",
        "bf16[200]{0:T(256)(64)(2,1)E(16)}",
        "s8[8392]{0:T(1024)(128)(4,1)E(8)}",
        "s4[16684]{0:T(1024)(128)(8,1)E(4)}",
        "s4[131372]{0:T(1024)(128)(8,1)E(4)}",
        "u2[16684]{0:T(2048)(128)(16,1)E(2)}",
        "u1[32980]{0:T(4096)(128)(32,1)E(1)}", "s8[17,130]{1,0:T(8,128)(2,1)}",
        "pred[19,131]{1,0:T(16,128)(2,1)}", "bf16[500]{0:T(512)(128)E(16)}",
        "bf16[4396]{0:T(1024)(128)E(16)}", "bf16[65,130]{1,0:T(8,128)E(16)}",
        "bf16[300]{0:T(d,128)(2,1)E(16)}", "bf16[2100]{0:T(d,128)(2,1)E(16)}"));

INSTANTIATE_TEST_SUITE_P(
    MultiPlane, TiledLinearizerRoundTripTest,
    ::testing::Values("s64[2061]{0:T(1024)}", "u64[2061]{0:T(1024)}",
                      "c64[2061]{0:T(1024)}", "f64[2061]{0:T(1024)}",
                      "c128[2061]{0:T(1024)}", "s64[2,17,130]{2,1,0:T(8,128)}",
                      "u64[2,17,130]{2,1,0:T(8,128)}",
                      "c64[2,17,130]{2,1,0:T(8,128)}",
                      "f64[2,17,130]{2,1,0:T(8,128)}",
                      "c128[2,17,130]{2,1,0:T(8,128)}"));

INSTANTIATE_TEST_SUITE_P(
    DynamicAndTailPadding, TiledLinearizerRoundTripTest,
    ::testing::Values("bf16[<=4,17,130]{2,1,0:T(8,128)(2,1)L(16384)M(64)}",
                      "bf16[<=4,17,130]{2,1,0:T(8,128)(2,1)L(16384)M(32)}",
                      "f64[<=4,17,130]{2,1,0:T(8,128)M(64)}"));

TEST(TiledLinearizerTest, ChunkedDynamicAndTailPaddingEdgeCases) {
  constexpr int64_t kTargetChunkBytes = 4096;
  // Unaligned tail padding (tail_pad_bytes = 256 B % 512 != 0): rejected on
  // H2D, accepted on D2H (which does not read tail padding).
  {
    ASSERT_OK_AND_ASSIGN(
        Shape dev_shape,
        ParseShape("bf16[4,17,130]{2,1,0:T(8,128)(2,1)L(24704)}"));
    Shape host_shape = ShapeUtil::MakeShapeWithDescendingLayout(
        dev_shape.element_type(), dev_shape.dimensions());
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host_shape, std::nullopt, dev_shape,
                  kTargetChunkBytes, /*offset_alignment=*/64,
                  /*size_alignment=*/512,
                  /*split_wide_elements_into_32bit_planes=*/true),
              nullptr);
    EXPECT_NE(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/false, host_shape, std::nullopt, dev_shape,
                  kTargetChunkBytes, /*offset_alignment=*/64,
                  /*size_alignment=*/512,
                  /*split_wide_elements_into_32bit_planes=*/true),
              nullptr);
  }
  // Multi-plane shape with non-dividing tail padding is rejected.
  {
    ASSERT_OK_AND_ASSIGN(Shape dev_shape,
                         ParseShape("f64[4,17,130]{2,1,0:T(8,128)L(16384)}"));
    Shape host_shape = ShapeUtil::MakeShapeWithDescendingLayout(
        dev_shape.element_type(), dev_shape.dimensions());
    EXPECT_EQ(TiledLinearizer::CreateChunkedTransposePlan(
                  /*is_h2d=*/true, host_shape, std::nullopt, dev_shape,
                  kTargetChunkBytes, /*offset_alignment=*/64,
                  /*size_alignment=*/64,
                  /*split_wide_elements_into_32bit_planes=*/true),
              nullptr);
  }
  // Shrunk F64 shape with bounded host byte strides round-trips cleanly.
  {
    ASSERT_OK_AND_ASSIGN(
        Shape dev_shape,
        ParseShape("f64[1,4,65,257]{3,1,2,0:T(4,128)M(1024)}"));
    Shape bounded_host =
        ShapeUtil::MakeShapeWithDescendingLayout(F64, {4, 4, 65, 257});
    Shape runtime_host =
        ShapeUtil::MakeShapeWithDescendingLayout(F64, {1, 4, 65, 257});
    ASSERT_OK_AND_ASSIGN(Literal bounded_src, MakeFakeLiteral(bounded_host));
    std::vector<int64_t> strides(4);
    ASSERT_OK(ShapeUtil::ByteStrides(bounded_host, absl::MakeSpan(strides)));
    const int64_t prefix_bytes = 1024;
    const int64_t dev_size = ShapeUtil::ArraySize(dev_shape);
    std::vector<uint8_t> dev_bytes(prefix_bytes + dev_size, 0xaa);
    ASSERT_OK(TiledLinearizer::LinearizeUsingTransposeInto(
        absl::MakeSpan(dev_bytes), bounded_src.untyped_data(), runtime_host,
        strides, dev_shape.layout(), /*set_padding_to_nan=*/false,
        {1, 4, 65, 257}, TiledLinearizer::ParallelismOptions{}));
    ASSERT_OK_AND_ASSIGN(Literal roundtrip, Literal::Make(runtime_host));
    ASSERT_OK(TiledLinearizer::Delinearize(
        runtime_host, absl::MakeConstSpan(dev_bytes).subspan(prefix_bytes),
        dev_shape.layout(), &roundtrip, TiledLinearizer::ParallelismOptions{}));
    Literal expected = bounded_src.Slice({0, 0, 0, 0}, {1, 4, 65, 257});
    EXPECT_OK(literal_comparison::Near(expected, roundtrip, ErrorSpec(1e-12),
                                       /*detailed_message=*/false,
                                       /*miscompare_callback=*/nullptr));
  }
}

template <typename T, bool kDelinearize, int kMode>
void BM_TiledLinearizer_Wide(::testing::benchmark::State& state) {
  const PrimitiveType type = primitive_util::NativeToPrimitiveType<T>();
  Shape host_shape = kMode == 2 ? ShapeUtil::MakeShape(type, {262144})
                                : ShapeUtil::MakeShape(type, {512, 512});
  Layout device_layout =
      kMode == 2
          ? LayoutUtil::MakeLayout({0}, {Tile({1024})})
          : LayoutUtil::MakeLayout(kMode == 1 ? absl::Span<const int64_t>{0, 1}
                                              : absl::Span<const int64_t>{1, 0},
                                   {Tile({8, 128})});
  const size_t total_bytes =
      static_cast<size_t>(ShapeUtil::ByteSizeOfElements(host_shape));
  std::vector<uint32_t> dev_buf(total_bytes / sizeof(uint32_t), 0);
  auto dev_span =
      absl::MakeSpan(reinterpret_cast<uint8_t*>(dev_buf.data()), total_bytes);
  absl::StatusOr<Literal> src_literal = Literal::Make(host_shape);
  QCHECK_OK(src_literal.status());
  std::memset(src_literal->untyped_data(), 0x3f, total_bytes);
  std::vector<int64_t> strides(host_shape.dimensions().size());
  QCHECK_OK(
      ShapeUtil::UnpackedByteStrides(host_shape, absl::MakeSpan(strides)));
  if constexpr (kDelinearize) {
    QCHECK_OK(TiledLinearizer::LinearizeUsingTransposeInto(
        dev_span, src_literal->untyped_data(), host_shape, strides,
        device_layout, /*set_padding_to_nan=*/false, /*dynamic_sizes=*/{},
        TiledLinearizer::ParallelismOptions{}));
    absl::StatusOr<Literal> dst_literal = Literal::Make(host_shape);
    QCHECK_OK(dst_literal.status());
    for (auto _ : state) {
      QCHECK_OK(TiledLinearizer::Delinearize(
          host_shape, dev_span, device_layout, &*dst_literal,
          TiledLinearizer::ParallelismOptions{}));
      tsl::testing::DoNotOptimize(dst_literal->untyped_data());
    }
  } else {
    for (auto _ : state) {
      QCHECK_OK(TiledLinearizer::LinearizeUsingTransposeInto(
          dev_span, src_literal->untyped_data(), host_shape, strides,
          device_layout, /*set_padding_to_nan=*/false, /*dynamic_sizes=*/{},
          TiledLinearizer::ParallelismOptions{}));
      tsl::testing::DoNotOptimize(dev_buf.data());
    }
  }
  state.SetBytesProcessed(state.iterations() *
                          static_cast<int64_t>(total_bytes));
}

#define REGISTER_WIDE_LINEARIZER_BM(T)                      \
  BENCHMARK_TEMPLATE(BM_TiledLinearizer_Wide, T, false, 0); \
  BENCHMARK_TEMPLATE(BM_TiledLinearizer_Wide, T, false, 1); \
  BENCHMARK_TEMPLATE(BM_TiledLinearizer_Wide, T, false, 2); \
  BENCHMARK_TEMPLATE(BM_TiledLinearizer_Wide, T, true, 0);  \
  BENCHMARK_TEMPLATE(BM_TiledLinearizer_Wide, T, true, 1);  \
  BENCHMARK_TEMPLATE(BM_TiledLinearizer_Wide, T, true, 2)
REGISTER_WIDE_LINEARIZER_BM(int64_t);
REGISTER_WIDE_LINEARIZER_BM(complex64);
REGISTER_WIDE_LINEARIZER_BM(double);
REGISTER_WIDE_LINEARIZER_BM(complex128);
#undef REGISTER_WIDE_LINEARIZER_BM

}  // namespace
}  // namespace xla
