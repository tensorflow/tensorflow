/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/core/kernels/eigen_attention.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "tensorflow/core/platform/test.h"

namespace Eigen {

namespace {
void EigenApprox(float a, float b) {
  ASSERT_TRUE(std::abs(a - b) <= std::min(std::abs(a), std::abs(b)) * 1e-3);
}
}  // namespace

TEST(EigenAttentionTest, Simple) {
  const ptrdiff_t depth = 3;
  const ptrdiff_t batch = 10;
  const ptrdiff_t rows = 32;
  const ptrdiff_t cols = 48;
  const ptrdiff_t glimpse_rows = 8;
  const ptrdiff_t glimpse_cols = 6;

  Tensor<float, 4> input(depth, rows, cols, batch);
  input.setRandom();

  std::vector<IndexPair<float>> offsets;
  offsets.resize(batch);
  for (int i = 0; i < batch; ++i) {
    offsets[i].first = (-5 + i) / 10.0f;
    offsets[i].second = (5 - i) / 10.0f;
  }

  Tensor<float, 4> result(depth, glimpse_rows, glimpse_cols, batch);
  result = ExtractGlimpses(input, glimpse_rows, glimpse_cols, offsets);

  for (int b = 0; b < batch; ++b) {
    for (int c = 0; c < glimpse_cols; ++c) {
      ptrdiff_t source_c =
          c + ((1.0f + offsets[b].second) * cols - glimpse_cols) / 2;
      for (int r = 0; r < glimpse_rows; ++r) {
        ptrdiff_t source_r =
            r + ((1.0f + offsets[b].first) * rows - glimpse_rows) / 2;
        for (int d = 0; d < depth; ++d) {
          EigenApprox(result(d, r, c, b), input(d, source_r, source_c, b));
        }
      }
    }
  }
}

TEST(EigenAttentionTest, OutOfBoundsGlimpse) {
  const ptrdiff_t depth = 3;
  const ptrdiff_t batch = 10;
  const ptrdiff_t rows = 32;
  const ptrdiff_t cols = 48;
  const ptrdiff_t glimpse_rows = 8;
  const ptrdiff_t glimpse_cols = 6;

  Tensor<float, 4> input(depth, rows, cols, batch);
  input.setRandom();

  std::vector<IndexPair<float>> offsets;
  offsets.resize(batch);
  for (int i = 0; i < batch; ++i) {
    offsets[i].first = (-5 + i) / 2.0f;
    offsets[i].second = (5 - i) / 2.0f;
  }

  Tensor<float, 4> result(depth, glimpse_rows, glimpse_cols, batch);
  result = ExtractGlimpses(input, glimpse_rows, glimpse_cols, offsets);

  for (int b = 0; b < batch; ++b) {
    for (int c = 0; c < glimpse_cols; ++c) {
      ptrdiff_t source_c =
          c + ((1.0f + offsets[b].second) * cols - glimpse_cols) / 2;
      if (source_c < glimpse_cols / 2 || source_c >= cols - glimpse_cols / 2) {
        continue;
      }
      for (int r = 0; r < glimpse_rows; ++r) {
        ptrdiff_t source_r =
            r + ((1.0f + offsets[b].first) * rows - glimpse_rows) / 2;
        if (source_r < glimpse_rows / 2 ||
            source_r >= rows - glimpse_rows / 2) {
          continue;
        }
        for (int d = 0; d < depth; ++d) {
          EigenApprox(result(d, r, c, b), input(d, source_r, source_c, b));
        }
      }
    }
  }
}

TEST(EigenAttentionTest, ZeroNoiseValidControlsAndBoundaries) {
  const ptrdiff_t depth = 1;
  const ptrdiff_t width = 4;
  const ptrdiff_t height = 4;
  const ptrdiff_t batch = 1;
  const ptrdiff_t glimpse_width = 2;
  const ptrdiff_t glimpse_height = 2;

  Tensor<float, 4> input(depth, width, height, batch);
  for (ptrdiff_t y = 0; y < height; ++y) {
    for (ptrdiff_t x = 0; x < width; ++x) {
      input(0, x, y, 0) = static_cast<float>(y * width + x + 1);
    }
  }

  // Full overlap in version 2 (unnormalized, uncentered).
  {
    std::vector<IndexPair<float>> offsets = {{1.0f, 1.0f}};
    Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
    result = ExtractGlimpses(input, glimpse_width, glimpse_height, offsets,
                             /*normalized=*/false, /*centered=*/false,
                             ExtractGlimpsesNoiseMode::ZERO, /*version=*/2);
    EXPECT_FLOAT_EQ(result(0, 0, 0, 0), input(0, 1, 1, 0));
    EXPECT_FLOAT_EQ(result(0, 1, 0, 0), input(0, 2, 1, 0));
    EXPECT_FLOAT_EQ(result(0, 0, 1, 0), input(0, 1, 2, 0));
    EXPECT_FLOAT_EQ(result(0, 1, 1, 0), input(0, 2, 2, 0));
  }

  // Fractional negative offset (-0.5f) truncates toward zero to 0.
  {
    std::vector<IndexPair<float>> offsets = {{-0.5f, -0.5f}};
    Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
    result = ExtractGlimpses(input, glimpse_width, glimpse_height, offsets,
                             /*normalized=*/false, /*centered=*/false,
                             ExtractGlimpsesNoiseMode::ZERO, /*version=*/2);
    EXPECT_FLOAT_EQ(result(0, 0, 0, 0), input(0, 0, 0, 0));
    EXPECT_FLOAT_EQ(result(0, 1, 1, 0), input(0, 1, 1, 0));
  }

  // Left partial overlap (-1.5f truncates to -1): x=0 padded, x=1 copies in(0).
  {
    std::vector<IndexPair<float>> offsets = {{-1.5f, 0.0f}};
    Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
    result = ExtractGlimpses(input, glimpse_width, glimpse_height, offsets,
                             /*normalized=*/false, /*centered=*/false,
                             ExtractGlimpsesNoiseMode::ZERO, /*version=*/2);
    EXPECT_FLOAT_EQ(result(0, 0, 0, 0), 0.0f);
    EXPECT_FLOAT_EQ(result(0, 1, 0, 0), input(0, 0, 0, 0));
    EXPECT_FLOAT_EQ(result(0, 0, 1, 0), 0.0f);
    EXPECT_FLOAT_EQ(result(0, 1, 1, 0), input(0, 0, 1, 0));
  }

  // Right partial overlap (3.5f truncates to 3): x=0 copies in(3), x=1 padded.
  {
    std::vector<IndexPair<float>> offsets = {{3.5f, 0.0f}};
    Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
    result = ExtractGlimpses(input, glimpse_width, glimpse_height, offsets,
                             /*normalized=*/false, /*centered=*/false,
                             ExtractGlimpsesNoiseMode::ZERO, /*version=*/2);
    EXPECT_FLOAT_EQ(result(0, 0, 0, 0), input(0, 3, 0, 0));
    EXPECT_FLOAT_EQ(result(0, 1, 0, 0), 0.0f);
    EXPECT_FLOAT_EQ(result(0, 0, 1, 0), input(0, 3, 1, 0));
    EXPECT_FLOAT_EQ(result(0, 1, 1, 0), 0.0f);
  }

  // Exact non-overlapping boundaries (-glimpse_width and input_width).
  for (float bad_x : {-2.0f, 4.0f}) {
    std::vector<IndexPair<float>> offsets = {{bad_x, 0.0f}};
    Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
    result.setConstant(99.0f);
    result = ExtractGlimpses(input, glimpse_width, glimpse_height, offsets,
                             /*normalized=*/false, /*centered=*/false,
                             ExtractGlimpsesNoiseMode::ZERO, /*version=*/2);
    for (ptrdiff_t y = 0; y < glimpse_height; ++y) {
      for (ptrdiff_t x = 0; x < glimpse_width; ++x) {
        EXPECT_FLOAT_EQ(result(0, x, y, 0), 0.0f);
      }
    }
  }

  // Version 1 valid control (centered=false, normalized=false subtracts half).
  {
    std::vector<IndexPair<float>> offsets = {{2.0f, 2.0f}};
    Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
    result = ExtractGlimpses(input, glimpse_width, glimpse_height, offsets,
                             /*normalized=*/false, /*centered=*/false,
                             ExtractGlimpsesNoiseMode::ZERO, /*version=*/1);
    EXPECT_FLOAT_EQ(result(0, 0, 0, 0), input(0, 1, 1, 0));
    EXPECT_FLOAT_EQ(result(0, 1, 1, 0), input(0, 2, 2, 0));
  }
}

TEST(EigenAttentionTest, PositiveOverflowOffsetsProduceZeroNoiseGlimpse) {
  const ptrdiff_t depth = 2;
  const ptrdiff_t width = 3;
  const ptrdiff_t height = 3;
  const ptrdiff_t batch = 1;
  const ptrdiff_t glimpse_width = 2;
  const ptrdiff_t glimpse_height = 2;

  Tensor<float, 4> input(depth, width, height, batch);
  input.setConstant(5.0f);

  const float kPosInf = std::numeric_limits<float>::infinity();
  const float kFltMax = std::numeric_limits<float>::max();
  const float kTwoTo63 = 9223372036854775808.0f;
  const float kLargePos = 1.08802708e+24f;
  const std::vector<IndexPair<float>> cases = {
      {kFltMax, kFltMax},   {kFltMax, 0.0f},   {0.0f, kFltMax},
      {kPosInf, kPosInf},   {kPosInf, 0.0f},   {0.0f, kPosInf},
      {kTwoTo63, kTwoTo63}, {kTwoTo63, 0.0f},  {0.0f, kTwoTo63},
      {kLargePos, 0.0f},    {0.0f, kLargePos},
  };

  for (int version : {1, 2}) {
    for (bool normalized : {false, true}) {
      for (bool centered : {false, true}) {
        for (const auto& pair : cases) {
          std::vector<IndexPair<float>> offsets = {pair};
          Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
          result.setConstant(42.0f);
          result = ExtractGlimpses(input, glimpse_width, glimpse_height,
                                   offsets, normalized, centered,
                                   ExtractGlimpsesNoiseMode::ZERO, version);
          for (ptrdiff_t y = 0; y < glimpse_height; ++y) {
            for (ptrdiff_t x = 0; x < glimpse_width; ++x) {
              for (ptrdiff_t d = 0; d < depth; ++d) {
                EXPECT_FLOAT_EQ(result(d, x, y, 0), 0.0f);
              }
            }
          }
        }
      }
    }
  }
}

TEST(EigenAttentionTest, NegativeOverflowAndNaNOffsetsProduceZeroNoiseGlimpse) {
  const ptrdiff_t depth = 2;
  const ptrdiff_t width = 3;
  const ptrdiff_t height = 3;
  const ptrdiff_t batch = 1;
  const ptrdiff_t glimpse_width = 2;
  const ptrdiff_t glimpse_height = 2;

  Tensor<float, 4> input(depth, width, height, batch);
  input.setConstant(5.0f);

  const float kNegInf = -std::numeric_limits<float>::infinity();
  const float kNegFltMax = -std::numeric_limits<float>::max();
  const float kNegTwoTo63 = -9223372036854775808.0f;
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const std::vector<IndexPair<float>> cases = {
      {kNegFltMax, kNegFltMax},
      {kNegFltMax, 0.0f},
      {0.0f, kNegFltMax},
      {kNegInf, kNegInf},
      {kNegInf, 0.0f},
      {0.0f, kNegInf},
      {kNegTwoTo63, 0.0f},
      {0.0f, kNegTwoTo63},
      {kNaN, kNaN},
      {kNaN, 0.0f},
      {0.0f, kNaN},
      {-kNaN, -kNaN},
  };

  for (int version : {1, 2}) {
    for (bool normalized : {false, true}) {
      for (bool centered : {false, true}) {
        for (const auto& pair : cases) {
          std::vector<IndexPair<float>> offsets = {pair};
          Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
          result.setConstant(42.0f);
          result = ExtractGlimpses(input, glimpse_width, glimpse_height,
                                   offsets, normalized, centered,
                                   ExtractGlimpsesNoiseMode::ZERO, version);
          for (ptrdiff_t y = 0; y < glimpse_height; ++y) {
            for (ptrdiff_t x = 0; x < glimpse_width; ++x) {
              for (ptrdiff_t d = 0; d < depth; ++d) {
                EXPECT_FLOAT_EQ(result(d, x, y, 0), 0.0f);
              }
            }
          }
        }
      }
    }
  }
}

TEST(EigenAttentionTest, NormalizedScalingOverflowProducesZeroNoiseGlimpse) {
  const ptrdiff_t depth = 1;
  const ptrdiff_t width = 10;
  const ptrdiff_t height = 10;
  const ptrdiff_t batch = 1;
  const ptrdiff_t glimpse_width = 2;
  const ptrdiff_t glimpse_height = 2;

  Tensor<float, 4> input(depth, width, height, batch);
  input.setConstant(3.0f);

  // Finite offsets that overflow float32 to +/-inf when multiplied by 10.
  const std::vector<IndexPair<float>> cases = {
      {1e38f, 0.0f},
      {0.0f, 1e38f},
      {-1e38f, 0.0f},
      {0.0f, -1e38f},
  };

  for (int version : {1, 2}) {
    for (bool centered : {false, true}) {
      for (const auto& pair : cases) {
        std::vector<IndexPair<float>> offsets = {pair};
        Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
        result.setConstant(11.0f);
        result = ExtractGlimpses(input, glimpse_width, glimpse_height, offsets,
                                 /*normalized=*/true, centered,
                                 ExtractGlimpsesNoiseMode::ZERO, version);
        for (ptrdiff_t y = 0; y < glimpse_height; ++y) {
          for (ptrdiff_t x = 0; x < glimpse_width; ++x) {
            EXPECT_FLOAT_EQ(result(0, x, y, 0), 0.0f);
          }
        }
      }
    }
  }
}

TEST(EigenAttentionTest, UniformAndGaussianNoiseHandleOverflowOffsets) {
  const ptrdiff_t depth = 2;
  const ptrdiff_t width = 4;
  const ptrdiff_t height = 4;
  const ptrdiff_t batch = 1;
  const ptrdiff_t glimpse_width = 2;
  const ptrdiff_t glimpse_height = 2;

  Tensor<float, 4> input(depth, width, height, batch);
  for (ptrdiff_t y = 0; y < height; ++y) {
    for (ptrdiff_t x = 0; x < width; ++x) {
      input(0, x, y, 0) = 2.0f + static_cast<float>((x + y) % 4);
      input(1, x, y, 0) = 2.0f + static_cast<float>((x + y) % 4);
    }
  }

  const float kFltMax = std::numeric_limits<float>::max();
  const float kPosInf = std::numeric_limits<float>::infinity();
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const std::vector<IndexPair<float>> cases = {
      {kFltMax, kFltMax},
      {-kFltMax, -kFltMax},
      {kPosInf, 0.0f},
      {kNaN, kNaN},
  };

  for (ExtractGlimpsesNoiseMode mode : {ExtractGlimpsesNoiseMode::UNIFORM,
                                        ExtractGlimpsesNoiseMode::GAUSSIAN}) {
    for (const auto& pair : cases) {
      std::vector<IndexPair<float>> offsets = {pair};
      Tensor<float, 4> result(depth, glimpse_width, glimpse_height, batch);
      result = ExtractGlimpses(input, glimpse_width, glimpse_height, offsets,
                               /*normalized=*/false, /*centered=*/false, mode,
                               /*version=*/2);
      for (ptrdiff_t y = 0; y < glimpse_height; ++y) {
        for (ptrdiff_t x = 0; x < glimpse_width; ++x) {
          for (ptrdiff_t d = 0; d < depth; ++d) {
            const float val = result(d, x, y, 0);
            EXPECT_TRUE(std::isfinite(val));
            EXPECT_GE(val, 2.0f);
            EXPECT_LE(val, 5.0f);
          }
        }
      }
    }
  }
}

TEST(EigenAttentionTest, Int32IndexAdditionOverflowDoesNotReadOutOfBounds) {
  Tensor<float, 4, ColMajor, int32_t> input(1, 4, 4, 1);
  input.setConstant(7.0f);

  // Benign int32_t control.
  {
    std::vector<IndexPair<float>> offsets = {{0.0f, 0.0f}};
    Tensor<float, 4, ColMajor, int32_t> result(1, 2, 2, 1);
    result.setConstant(0.0f);
    result = ExtractGlimpses(input, int32_t{2}, int32_t{2}, offsets,
                             /*normalized=*/false, /*centered=*/false,
                             ExtractGlimpsesNoiseMode::ZERO, /*version=*/2);
    for (int32_t y = 0; y < 2; ++y) {
      for (int32_t x = 0; x < 2; ++x) {
        EXPECT_FLOAT_EQ(result(0, x, y, 0), 7.0f);
      }
    }
  }

  // 2147483520.0f (2^31 - 128) converts cleanly to int32_t, but offset + 200
  // overflows signed int32_t if unchecked.
  const float kNearInt32Max = 2147483520.0f;
  {
    std::vector<IndexPair<float>> offsets = {{kNearInt32Max, 0.0f}};
    Tensor<float, 4, ColMajor, int32_t> result(1, 200, 2, 1);
    result.setConstant(99.0f);
    result = ExtractGlimpses(input, int32_t{200}, int32_t{2}, offsets,
                             /*normalized=*/false, /*centered=*/false,
                             ExtractGlimpsesNoiseMode::ZERO, /*version=*/2);
    for (int32_t y = 0; y < 2; ++y) {
      for (int32_t x = 0; x < 200; ++x) {
        EXPECT_FLOAT_EQ(result(0, x, y, 0), 0.0f);
      }
    }
  }

  {
    std::vector<IndexPair<float>> offsets = {{0.0f, kNearInt32Max}};
    Tensor<float, 4, ColMajor, int32_t> result(1, 2, 200, 1);
    result.setConstant(99.0f);
    result = ExtractGlimpses(input, int32_t{2}, int32_t{200}, offsets,
                             /*normalized=*/false, /*centered=*/false,
                             ExtractGlimpsesNoiseMode::ZERO, /*version=*/2);
    for (int32_t y = 0; y < 200; ++y) {
      for (int32_t x = 0; x < 2; ++x) {
        EXPECT_FLOAT_EQ(result(0, x, y, 0), 0.0f);
      }
    }
  }
}

}  // namespace Eigen
