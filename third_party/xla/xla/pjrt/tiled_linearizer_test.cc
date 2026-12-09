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

#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/ef57.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/types.h"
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
