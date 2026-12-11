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

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "xla/array2d.h"
#include "xla/error_spec.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/shape.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using TopkTest = HloInterpreterReferenceMixin<HloTestBase>;

struct SpecialFloatData {
  float fill_value;
  std::vector<float> input_row_start;
  std::vector<float> expected_values_start;
  std::vector<int32_t> expected_indices_start;
};

SpecialFloatData GetSpecialFloatData() {
  const float neg_qnan0 = absl::bit_cast<float>(0xFFC00000u);
  const float neg_qnan1 = absl::bit_cast<float>(0xFFE00000u);
  const float neg_qnan2 = absl::bit_cast<float>(0xFFE00001u);
  const float neg_smallest_qnan = absl::bit_cast<float>(0xFFFFFFFFu);
  const float pos_qnan0 = absl::bit_cast<float>(0x7FC00000u);
  const float pos_qnan1 = absl::bit_cast<float>(0x7FE00000u);
  const float pos_qnan2 = absl::bit_cast<float>(0x7FE00001u);

  const float pos_inf = absl::bit_cast<float>(0x7F800000u);
  const float neg_inf = absl::bit_cast<float>(0xFF800000u);
  const float pos_zero = absl::bit_cast<float>(0x00000000u);
  const float neg_zero = absl::bit_cast<float>(0x80000000u);

  const float pos_dnrm_1e38 = absl::bit_cast<float>(0x00700000u);  // 1.028e-38
  const float pos_dnrm_1e40 = absl::bit_cast<float>(0x00020000u);  // 1.836e-40
  const float neg_dnrm_1e39 = absl::bit_cast<float>(0x80100000u);  // -1.469e-39
  const float neg_dnrm_9e41 = absl::bit_cast<float>(0x80010000u);  // -9.183e-41

  const float pos_64_5 = absl::bit_cast<float>(0x42810000u);
  const float pos_0_0125 = absl::bit_cast<float>(0x3C4d0000u);
  const float neg_64_5 = absl::bit_cast<float>(0xC2810000u);

  return SpecialFloatData{
      /*fill_value=*/neg_smallest_qnan,
      /*input_row_start=*/
      {neg_inf,    pos_inf,       neg_dnrm_1e39, pos_zero,      pos_qnan0,
       pos_qnan2,  neg_zero,      neg_64_5,      pos_inf,       neg_qnan0,
       neg_qnan2,  neg_64_5,      neg_zero,      pos_dnrm_1e40, neg_dnrm_9e41,
       neg_qnan1,  pos_zero,      neg_inf,       pos_64_5,      pos_qnan1,
       pos_0_0125, pos_dnrm_1e38, neg_dnrm_1e39, pos_dnrm_1e40, neg_dnrm_9e41},
      /*expected_values_start=*/
      {pos_qnan2,     pos_qnan1,     pos_qnan0,     pos_inf,
       pos_inf,       pos_64_5,      pos_0_0125,    pos_dnrm_1e38,
       pos_dnrm_1e40, pos_dnrm_1e40, pos_zero,      pos_zero,
       neg_zero,      neg_zero,      neg_dnrm_9e41, neg_dnrm_9e41,
       neg_dnrm_1e39, neg_dnrm_1e39, neg_64_5,      neg_64_5,
       neg_inf,       neg_inf,       neg_qnan0,     neg_qnan1,
       neg_qnan2},
      /*expected_indices_start=*/
      {5,  19, 4,  1, 8,  18, 20, 21, 13, 23, 3,  16, 6,
       12, 14, 24, 2, 22, 7,  11, 0,  17, 9,  15, 10},
  };
}

Literal BuildSpecialFloatInput(const SpecialFloatData& data, int batch, int n) {
  Array2D<float> input(batch, n, data.fill_value);
  const int num_special = static_cast<int>(data.input_row_start.size());
  for (int b = 0; b < batch; ++b) {
    for (int i = 0; i < num_special; ++i) {
      input(b, i) = data.input_row_start[i];
    }
  }
  return LiteralUtil::CreateR2FromArray2D<float>(input);
}

Literal BuildSpecialFloatExpected(const SpecialFloatData& data, int batch,
                                  int k) {
  const int num_special = static_cast<int>(data.expected_values_start.size());
  Array2D<float> expected_vals_arr(batch, k, data.fill_value);
  Array2D<int32_t> expected_idxs_arr(batch, k);
  for (int b = 0; b < batch; ++b) {
    for (int j = 0; j < k; ++j) {
      if (j < num_special) {
        expected_vals_arr(b, j) = data.expected_values_start[j];
        expected_idxs_arr(b, j) = data.expected_indices_start[j];
      } else {
        expected_idxs_arr(b, j) = j;
      }
    }
  }
  Literal expected_vals_literal =
      LiteralUtil::CreateR2FromArray2D<float>(expected_vals_arr);
  Literal expected_idxs_literal =
      LiteralUtil::CreateR2FromArray2D<int32_t>(expected_idxs_arr);
  return LiteralUtil::MakeTuple(
      {&expected_vals_literal, &expected_idxs_literal});
}

std::string BuildFloatTopkHlo(int batch, int n, int k) {
  return absl::StrFormat(
      R"(
      HloModule topk

      ENTRY TopK {
        x = f32[%d,%d]{1,0} parameter(0)
        ROOT topk = (f32[%d,%d]{1,0}, s32[%d,%d]{1,0}) topk(x), k=%d, largest=true
      }
    )",
      batch, n, batch, k, batch, k, k);
}

// Verifies exact bit representation for non-NaN TopK output values (such as
// +0.0 vs -0.0) and sign bits for NaN outputs, which LiteralTestUtil::Near
// treats as equivalent under ErrorSpec{0, 0}.
absl::Status VerifySpecialFloatBits(const Literal& expected_tuple,
                                    const Literal& actual_tuple) {
  if (!expected_tuple.shape().IsTuple() ||
      expected_tuple.shape().tuple_shapes().size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Expected 2-element expected tuple, got %s",
                        expected_tuple.shape().ToString()));
  }
  if (!actual_tuple.shape().IsTuple() ||
      actual_tuple.shape().tuple_shapes().size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Expected 2-element actual tuple, got %s",
                        actual_tuple.shape().ToString()));
  }
  const Shape& expected_vals_shape = expected_tuple.shape().tuple_shapes(0);
  const Shape& actual_vals_shape = actual_tuple.shape().tuple_shapes(0);
  if (expected_vals_shape.dimensions().size() != 2 ||
      actual_vals_shape.element_type() != expected_vals_shape.element_type() ||
      actual_vals_shape.dimensions() != expected_vals_shape.dimensions()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Unexpected values shape %s, expected 2D shape %s",
        actual_vals_shape.ToString(), expected_vals_shape.ToString()));
  }
  for (int64_t b = 0; b < expected_vals_shape.dimensions(0); ++b) {
    for (int64_t j = 0; j < expected_vals_shape.dimensions(1); ++j) {
      const float actual = actual_tuple.Get<float>({b, j}, {0});
      const float expected = expected_tuple.Get<float>({b, j}, {0});
      if (std::isnan(expected)) {
        if (!std::isnan(actual) ||
            std::signbit(actual) != std::signbit(expected)) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "NaN/sign mismatch at (%d, %d): got 0x%08x, expected 0x%08x", b,
              j, absl::bit_cast<uint32_t>(actual),
              absl::bit_cast<uint32_t>(expected)));
        }
      } else if (absl::bit_cast<uint32_t>(actual) !=
                 absl::bit_cast<uint32_t>(expected)) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Bit mismatch at (%d, %d): got 0x%08x, expected 0x%08x", b, j,
            absl::bit_cast<uint32_t>(actual),
            absl::bit_cast<uint32_t>(expected)));
      }
    }
  }
  return absl::OkStatus();
}

TEST_F(TopkTest, TopKWithSpecialFloats) {
  // Regression test for TopK TotalOrder with special float values
  // (NaN, +-Inf, +-0).
  const SpecialFloatData data = GetSpecialFloatData();

  for (int batch : {1, 8}) {
    for (int n : {512, 1024, 4096, 32768, 65536 + 4096}) {
      Literal literal = BuildSpecialFloatInput(data, batch, n);

      for (int k : {2, 4, 8, 16, 32, 64}) {
        SCOPED_TRACE(absl::StrFormat("batch=%d n=%d k=%d", batch, n, k));
        ASSERT_OK_AND_ASSIGN(
            std::unique_ptr<VerifiedHloModule> module,
            ParseAndReturnVerifiedModule(BuildFloatTopkHlo(batch, n, k)));
        Literal expected_tuple = BuildSpecialFloatExpected(data, batch, k);

        ASSERT_OK_AND_ASSIGN(Literal actual_tuple,
                             Execute(std::move(module), {&literal}));
        EXPECT_TRUE(LiteralTestUtil::Near(expected_tuple, actual_tuple,
                                          xla::ErrorSpec{0, 0}));
        EXPECT_THAT(VerifySpecialFloatBits(expected_tuple, actual_tuple),
                    IsOk());
      }
    }
  }
}

struct TopkShape {
  int batch;
  int n;
  int k;
};

std::string TopkShapeTestName(const ::testing::TestParamInfo<TopkShape>& info) {
  return absl::StrFormat("b%d_n%d_k%d", info.param.batch, info.param.n,
                         info.param.k);
}

class TopkSpecialFloatsCubSortTest
    : public TopkTest,
      public ::testing::WithParamInterface<TopkShape> {};

// Regression test for https://github.com/openxla/xla/issues/50426: f32 TopK
// shapes that bypass RAFT select_k and lower through TopkDecomposer +
// SortRewriter to cub_sort_pairs on NVIDIA GPUs (n >= 4096 on B200, n > 22000
// on H100, n > 32768 on A100, and batched segmented sort for batch=97,
// n=12288).
TEST_P(TopkSpecialFloatsCubSortTest, TopKWithSpecialFloatsCubSort) {
  const TopkShape& shape = GetParam();
  const SpecialFloatData data = GetSpecialFloatData();
  const int num_special = static_cast<int>(data.input_row_start.size());
  ASSERT_GE(shape.k, num_special);
  ASSERT_GE(shape.n, shape.k);

  Literal literal = BuildSpecialFloatInput(data, shape.batch, shape.n);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(
                           BuildFloatTopkHlo(shape.batch, shape.n, shape.k)));
  Literal expected_tuple =
      BuildSpecialFloatExpected(data, shape.batch, shape.k);

  ASSERT_OK_AND_ASSIGN(Literal actual_tuple,
                       Execute(std::move(module), {&literal}));
  EXPECT_TRUE(LiteralTestUtil::Near(expected_tuple, actual_tuple,
                                    xla::ErrorSpec{0, 0}));
  EXPECT_THAT(VerifySpecialFloatBits(expected_tuple, actual_tuple), IsOk());
}

INSTANTIATE_TEST_SUITE_P(
    TopkSpecialFloatsCubSort, TopkSpecialFloatsCubSortTest,
    ::testing::Values(TopkShape{/*batch=*/1, /*n=*/4096, /*k=*/128},
                      TopkShape{/*batch=*/1, /*n=*/32768, /*k=*/128},
                      TopkShape{/*batch=*/1, /*n=*/65536, /*k=*/128},
                      TopkShape{/*batch=*/97, /*n=*/12288, /*k=*/128}),
    TopkShapeTestName);

bfloat16 ToBfloat16(uint16_t x) { return absl::bit_cast<bfloat16>(x); }

Literal BuildSpecialBFloat16Input(int batch, int n,
                                  bool test_tail_indices_on_odd_rows) {
  const bfloat16 neg_qnan0 = ToBfloat16(0xFFC0u);
  const bfloat16 neg_qnan1 = ToBfloat16(0xFFE0u);
  const bfloat16 neg_qnan2 = ToBfloat16(0xFFE1u);
  const bfloat16 neg_smallest_qnan = ToBfloat16(0xFFFFu);
  const bfloat16 pos_qnan0 = ToBfloat16(0x7FC0u);
  const bfloat16 pos_qnan1 = ToBfloat16(0x7FE0u);
  const bfloat16 pos_qnan2 = ToBfloat16(0x7FE1u);

  const bfloat16 pos_inf = ToBfloat16(0x7F80u);
  const bfloat16 neg_inf = ToBfloat16(0xFF80u);
  const bfloat16 pos_zero = ToBfloat16(0x0000u);
  const bfloat16 neg_zero = ToBfloat16(0x8000u);

  const bfloat16 pos_dnrm_1e38 = ToBfloat16(0x0070u);  // 1.028e-38
  const bfloat16 pos_dnrm_1e40 = ToBfloat16(0x0002u);  // 1.836e-40
  const bfloat16 neg_dnrm_1e39 = ToBfloat16(0x8010u);  // -1.469e-39
  const bfloat16 neg_dnrm_9e41 = ToBfloat16(0x8001u);  // -9.183e-41

  const bfloat16 pos_64_5 = ToBfloat16(0x4281u);
  const bfloat16 pos_0_0125 = ToBfloat16(0x3C4du);
  const bfloat16 neg_64_5 = ToBfloat16(0xC281u);

  const std::vector<bfloat16> input_row_start = {
      neg_inf,    pos_inf,       neg_dnrm_1e39, pos_zero,      pos_qnan0,
      pos_qnan2,  neg_zero,      neg_64_5,      pos_inf,       neg_qnan0,
      neg_qnan2,  neg_64_5,      neg_zero,      pos_dnrm_1e40, neg_dnrm_9e41,
      neg_qnan1,  pos_zero,      neg_inf,       pos_64_5,      pos_qnan1,
      pos_0_0125, pos_dnrm_1e38, neg_dnrm_1e39, pos_dnrm_1e40, neg_dnrm_9e41};

  // Fill every row with neg_smallest_qnan (0xFFFF). At n = 65535, index 65534
  // packs to U32 key 0x00000001, exercising the exact boundary above RAFT
  // WarpSort's kDummy = 0 sentinel.
  Array2D<bfloat16> input(batch, n, neg_smallest_qnan);
  for (int row = 0; row < batch; ++row) {
    if (test_tail_indices_on_odd_rows && row % 2 == 1) {
      // Place -0.0 and duplicate +0.0 at the highest indices (n-3, n-2, n-1)
      // so the maximum indices win into top-k under TOTAL order (+0.0 > -0.0)
      // and tie-break in ascending index order.
      input(row, n - 3) = neg_zero;
      input(row, n - 2) = pos_zero;
      input(row, n - 1) = pos_zero;
    } else {
      for (int col = 0; col < static_cast<int>(input_row_start.size()); ++col) {
        input(row, col) = input_row_start[col];
      }
    }
  }
  return LiteralUtil::CreateR2FromArray2D<bfloat16>(input);
}

Literal BuildSpecialBFloat16Expected(int batch, int n, int k,
                                     bool test_tail_indices_on_odd_rows) {
  const bfloat16 neg_qnan0 = ToBfloat16(0xFFC0u);
  const bfloat16 pos_qnan0 = ToBfloat16(0x7FC0u);
  const bfloat16 pos_inf = ToBfloat16(0x7F80u);
  const bfloat16 neg_inf = ToBfloat16(0xFF80u);
  const bfloat16 pos_zero = ToBfloat16(0x0000u);
  const bfloat16 neg_zero = ToBfloat16(0x8000u);
  const bfloat16 pos_dnrm_1e38 = ToBfloat16(0x0070u);  // 1.028e-38
  const bfloat16 pos_dnrm_1e40 = ToBfloat16(0x0002u);  // 1.836e-40
  const bfloat16 neg_dnrm_1e39 = ToBfloat16(0x8010u);  // -1.469e-39
  const bfloat16 neg_dnrm_9e41 = ToBfloat16(0x8001u);  // -9.183e-41
  const bfloat16 pos_64_5 = ToBfloat16(0x4281u);
  const bfloat16 pos_0_0125 = ToBfloat16(0x3C4du);
  const bfloat16 neg_64_5 = ToBfloat16(0xC281u);

  const std::vector<bfloat16> expected_values_prefix = {
      pos_qnan0,     pos_qnan0,     pos_qnan0,     pos_inf,       pos_inf,
      pos_64_5,      pos_0_0125,    pos_dnrm_1e38, pos_dnrm_1e40, pos_dnrm_1e40,
      pos_zero,      pos_zero,      neg_zero,      neg_zero,      neg_dnrm_9e41,
      neg_dnrm_9e41, neg_dnrm_1e39, neg_dnrm_1e39, neg_64_5,      neg_64_5,
      neg_inf,       neg_inf,       neg_qnan0,     neg_qnan0,     neg_qnan0};

  const std::vector<int32_t> expected_indices_prefix = {
      5,  19, 4,  1, 8,  18, 20, 21, 13, 23, 3,  16, 6,
      12, 14, 24, 2, 22, 7,  11, 0,  17, 9,  15, 10};

  Array2D<bfloat16> expected_vals_arr(batch, k);
  Array2D<int32_t> expected_idxs_arr(batch, k);
  for (int row = 0; row < batch; ++row) {
    if (test_tail_indices_on_odd_rows && row % 2 == 1) {
      expected_vals_arr(row, 0) = pos_zero;
      expected_idxs_arr(row, 0) = n - 2;
      expected_vals_arr(row, 1) = pos_zero;
      expected_idxs_arr(row, 1) = n - 1;
      expected_vals_arr(row, 2) = neg_zero;
      expected_idxs_arr(row, 2) = n - 3;
      for (int col = 3; col < k; ++col) {
        expected_vals_arr(row, col) = neg_qnan0;
        expected_idxs_arr(row, col) = col - 3;
      }
    } else {
      for (int col = 0; col < k; ++col) {
        if (col < static_cast<int>(expected_values_prefix.size())) {
          expected_vals_arr(row, col) = expected_values_prefix[col];
          expected_idxs_arr(row, col) = expected_indices_prefix[col];
        } else {
          expected_vals_arr(row, col) = neg_qnan0;
          expected_idxs_arr(row, col) = col;
        }
      }
    }
  }

  Literal expected_vals_literal =
      LiteralUtil::CreateR2FromArray2D<bfloat16>(expected_vals_arr);
  Literal expected_idxs_literal =
      LiteralUtil::CreateR2FromArray2D<int32_t>(expected_idxs_arr);
  return LiteralUtil::MakeTuple(
      {&expected_vals_literal, &expected_idxs_literal});
}

TEST_F(TopkTest, TopKWithSpecialBFloat16) {
  // Regression test for TopK TotalOrder with special float values
  // (NaN, +-Inf, +-0).
  for (int batch : {1, 8}) {
    for (int n : {512, 1024, 4096, 32768, 65535, 65536 + 4096}) {
      Literal literal = BuildSpecialBFloat16Input(
          batch, n, /*test_tail_indices_on_odd_rows=*/false);

      for (int k : {2, 4, 8, 16, 32, 64}) {
        const auto hlo_text_module = absl::StrFormat(
            R"(
      HloModule topk

      ENTRY TopK {
        x = bf16[%d,%d]{1,0} parameter(0)
        ROOT topk = (bf16[%d,%d]{1,0}, s32[%d,%d]{1,0}) topk(x), k=%d, largest=true
      }
    )",
            batch, n, batch, k, batch, k, k);

        ASSERT_OK_AND_ASSIGN(auto module,
                             ParseAndReturnVerifiedModule(hlo_text_module));

        Literal expected_tuple = BuildSpecialBFloat16Expected(
            batch, n, k, /*test_tail_indices_on_odd_rows=*/false);

        ASSERT_OK_AND_ASSIGN(Literal actual_tuple,
                             Execute(std::move(module), {&literal}));

        EXPECT_TRUE(LiteralTestUtil::Near(expected_tuple, actual_tuple,
                                          xla::ErrorSpec{0, 0}));
      }
    }
  }
}

class TopkSpecialBFloat16Test
    : public TopkTest,
      public ::testing::WithParamInterface<TopkShape> {};

TEST_P(TopkSpecialBFloat16Test, SpecialBFloat16Values) {
  const TopkShape& shape = GetParam();
  ASSERT_GE(shape.n, 28);
  ASSERT_GE(shape.k, 3);
  ASSERT_LE(shape.k, shape.n);

  const std::string hlo_text_module = absl::StrFormat(
      R"(
    HloModule topk

    ENTRY TopK {
      x = bf16[%d,%d]{1,0} parameter(0)
      ROOT topk = (bf16[%d,%d]{1,0}, s32[%d,%d]{1,0}) topk(x), k=%d, largest=true
    }
  )",
      shape.batch, shape.n, shape.batch, shape.k, shape.batch, shape.k,
      shape.k);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_text_module));

  Literal input = BuildSpecialBFloat16Input(
      shape.batch, shape.n, /*test_tail_indices_on_odd_rows=*/true);
  Literal expected_tuple = BuildSpecialBFloat16Expected(
      shape.batch, shape.n, shape.k, /*test_tail_indices_on_odd_rows=*/true);

  ASSERT_OK_AND_ASSIGN(Literal actual_tuple,
                       Execute(std::move(module), {&input}));
  EXPECT_TRUE(LiteralTestUtil::Near(expected_tuple, actual_tuple,
                                    xla::ErrorSpec{0, 0}));

  // Verify +/-0.0 sign bits are preserved on odd rows (LiteralTestUtil::Near
  // compares +0.0 == -0.0 as equal floats).
  for (int row = 1; row < shape.batch; row += 2) {
    SCOPED_TRACE(absl::StrFormat("row=%d", row));
    EXPECT_EQ(
        absl::bit_cast<uint16_t>(actual_tuple.Get<bfloat16>({row, 0}, {0})),
        uint16_t{0x0000u});
    EXPECT_EQ(
        absl::bit_cast<uint16_t>(actual_tuple.Get<bfloat16>({row, 1}, {0})),
        uint16_t{0x0000u});
    EXPECT_EQ(
        absl::bit_cast<uint16_t>(actual_tuple.Get<bfloat16>({row, 2}, {0})),
        uint16_t{0x8000u});
  }
}

INSTANTIATE_TEST_SUITE_P(
    TopkSpecialBFloat16Tests, TopkSpecialBFloat16Test,
    ::testing::Values(
        // Max 16-bit index boundary (n = 65535, kDummy = 0 safety) via RAFT
        // U32 WarpDistributedShm and WarpFiltered on GPU.
        TopkShape{/*batch=*/2, /*n=*/65535, /*k=*/64},
        TopkShape{/*batch=*/2, /*n=*/65535, /*k=*/96},
        // RAFT U32 Radix11bits on GPU.
        TopkShape{/*batch=*/32, /*n=*/8192, /*k=*/512},
        // Heuristic-rejected shapes exercising the late packed sort(s32)
        // fallback (LLVM bitonic sort and CUB segmented radix sort on GPU).
        TopkShape{/*batch=*/8, /*n=*/4096, /*k=*/128},
        TopkShape{/*batch=*/64, /*n=*/32768, /*k=*/256}),
    TopkShapeTestName);

}  // namespace
}  // namespace xla
