/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/core/lib/png/png_io.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"

namespace tensorflow {
namespace png {
namespace {

TEST(PngIoTest, FreeDefaultDecodeContext) {
  DecodeContext context;
  CommonFreeDecode(&context);
  EXPECT_EQ(context.png_ptr, nullptr);
  EXPECT_EQ(context.info_ptr, nullptr);
  EXPECT_EQ(context.width, 0u);
  EXPECT_EQ(context.height, 0u);
  EXPECT_EQ(context.num_passes, 0);
  EXPECT_EQ(context.color_type, 0);
  EXPECT_EQ(context.bit_depth, 0);
  EXPECT_EQ(context.channels, 0);
  EXPECT_FALSE(context.need_to_synthesize_16);
  EXPECT_FALSE(context.error_condition);
}

TEST(PngIoTest, TruncatedInputCleansUpDuringInitAndFinish) {
  const uint8_t pixels[] = {0, 17, 255, 128, 99, 42};
  std::string encoded;
  ASSERT_TRUE(WriteImageToBuffer(pixels, 2, 1, 6, 3, 8, 6, &encoded, nullptr));
  const absl::string_view input(encoded);
  DecodeContext context;
  EXPECT_FALSE(CommonInitDecode(input.substr(0, 7), 3, 8, &context));
  EXPECT_EQ(context.png_ptr, nullptr);
  EXPECT_EQ(context.info_ptr, nullptr);

  const auto idat = input.find("IDAT");
  ASSERT_NE(idat, absl::string_view::npos);
  for (auto length : {idat + 4, input.size() - 1}) {
    ASSERT_TRUE(CommonInitDecode(input.substr(0, length), 3, 8, &context));
    uint8_t output[6];
    EXPECT_FALSE(CommonFinishDecode(output, 6, &context));
    EXPECT_EQ(context.png_ptr, nullptr);
    EXPECT_EQ(context.info_ptr, nullptr);
  }
}

TEST(PngIoTest, Decode16BitAndStripLowBytes) {
  const std::vector<uint16_t> pixels = {0,      0x1234, 0xff00,
                                        0xabcd, 0x00ff, 0xffff};
  std::string encoded;
  ASSERT_TRUE(
      WriteImageToBuffer(pixels.data(), 2, 1, 12, 3, 16, 6, &encoded, nullptr));
  DecodeContext context;
  ASSERT_TRUE(CommonInitDecode(encoded, 3, 16, &context));
  std::vector<uint16_t> output(pixels.size());
  ASSERT_TRUE(CommonFinishDecode(reinterpret_cast<uint8_t*>(output.data()), 12,
                                 &context));
  EXPECT_EQ(output, pixels);

  ASSERT_TRUE(CommonInitDecode(encoded, 3, 8, &context));
  std::vector<uint8_t> stripped(pixels.size());
  ASSERT_TRUE(CommonFinishDecode(stripped.data(), 6, &context));
  EXPECT_EQ(stripped, (std::vector<uint8_t>{0, 0x12, 0xff, 0xab, 0, 0xff}));
}

TEST(PngIoTest, Decode8BitAndExpandInPlaceWithOddPaddedStride) {
  constexpr int kWidth = 5;
  constexpr int kHeight = 3;
  for (int channels = 1; channels <= 4; ++channels) {
    SCOPED_TRACE(channels);
    const int samples = kWidth * channels;
    std::vector<uint8_t> pixels(kHeight * samples);
    for (int i = 0; i < kHeight * samples; ++i) {
      pixels[i] = static_cast<uint8_t>(i * 37);
    }
    std::string encoded;
    ASSERT_TRUE(WriteImageToBuffer(pixels.data(), kWidth, kHeight, samples,
                                   channels, 8, 6, &encoded, nullptr));
    for (int bytes : {1, 2}) {
      SCOPED_TRACE(bytes);
      const int stride = samples * bytes + 5;
      std::vector<uint8_t> actual(kHeight * stride, 0xa5);
      auto expected = actual;
      for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < samples * bytes; ++x) {
          expected[y * stride + x] = pixels[y * samples + x / bytes];
        }
      }
      DecodeContext context;
      ASSERT_TRUE(CommonInitDecode(encoded, 0, 8 * bytes, &context));
      ASSERT_TRUE(CommonFinishDecode(actual.data(), stride, &context));
      EXPECT_EQ(actual, expected);
    }
  }
}

}  // namespace
}  // namespace png
}  // namespace tensorflow
