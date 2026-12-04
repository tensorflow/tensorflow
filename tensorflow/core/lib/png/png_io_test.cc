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

#include <algorithm>
#include <csetjmp>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tensorflow/core/platform/png.h"

namespace tensorflow {
namespace png {
namespace {

// Bytes that are not part of an image are filled with this value.
constexpr uint8_t kFiller = 0xEE;

// A test image of `width` x `height` pixels with `channels` samples per pixel.
// 7 is coprime with 256, so every byte value shows up.
std::vector<uint8_t> MakePixels(int width, int height, int channels) {
  std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * channels);
  for (size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<uint8_t>(i * 7);
  }
  return pixels;
}

bool Encode(absl::Span<const uint8_t> image, int width, int height,
            int row_bytes, int num_channels, int channel_bits,
            std::string* png_string) {
  return WriteImageToBuffer(image, width, height, row_bytes, num_channels,
                            channel_bits, /*compression=*/-1, png_string,
                            /*metadata=*/nullptr);
}

TEST(PngIoTest, DecodeRejectsBufferTooSmallForTheRows) {
  constexpr int kWidth = 9;
  constexpr int kHeight = 5;
  constexpr int kChannels = 3;
  const int row_bytes = kWidth * kChannels;
  const std::vector<uint8_t> pixels = MakePixels(kWidth, kHeight, kChannels);
  std::string encoded;
  ASSERT_TRUE(
      Encode(pixels, kWidth, kHeight, row_bytes, kChannels, 8, &encoded));

  DecodeContext decode;
  ASSERT_TRUE(CommonInitDecode(encoded, kChannels, 8, &decode));
  // One byte short of the five rows. Nothing is decoded and the decoder is
  // released, as after any failure.
  std::vector<uint8_t> too_small(kHeight * row_bytes - 1, kFiller);
  EXPECT_FALSE(
      CommonFinishDecode(absl::MakeSpan(too_small), row_bytes, &decode));
  EXPECT_EQ(decode.png_ptr, nullptr);
  for (const uint8_t byte : too_small) {
    EXPECT_EQ(byte, kFiller);
  }

  // The same image with a buffer of the right size decodes.
  ASSERT_TRUE(CommonInitDecode(encoded, kChannels, 8, &decode));
  std::vector<uint8_t> decoded(kHeight * row_bytes);
  EXPECT_TRUE(CommonFinishDecode(absl::MakeSpan(decoded), row_bytes, &decode));
  EXPECT_EQ(decoded, pixels);
}

TEST(PngIoTest, DecodeRejectsRowBytesSmallerThanARow) {
  constexpr int kWidth = 9;
  constexpr int kHeight = 5;
  constexpr int kChannels = 3;
  const int row_bytes = kWidth * kChannels;
  const std::vector<uint8_t> pixels = MakePixels(kWidth, kHeight, kChannels);
  std::string encoded;
  ASSERT_TRUE(
      Encode(pixels, kWidth, kHeight, row_bytes, kChannels, 8, &encoded));

  // libpng writes a whole row wherever a row starts, so rows that lie closer
  // together overlap, and a buffer sized to that stride ends inside the last
  // row.
  for (const int bad_row_bytes : {row_bytes - 1, -1}) {
    SCOPED_TRACE(testing::Message() << "row_bytes=" << bad_row_bytes);
    DecodeContext decode;
    ASSERT_TRUE(CommonInitDecode(encoded, kChannels, 8, &decode));
    std::vector<uint8_t> output(kHeight * row_bytes, kFiller);
    EXPECT_FALSE(
        CommonFinishDecode(absl::MakeSpan(output), bad_row_bytes, &decode));
    EXPECT_EQ(decode.png_ptr, nullptr);
    for (const uint8_t byte : output) {
      EXPECT_EQ(byte, kFiller);
    }
  }

  // An 8 bit image decoded to 16 bit takes twice the bytes per row.
  DecodeContext decode;
  ASSERT_TRUE(CommonInitDecode(encoded, kChannels, 16, &decode));
  std::vector<uint8_t> output(kHeight * 2 * row_bytes, kFiller);
  EXPECT_FALSE(
      CommonFinishDecode(absl::MakeSpan(output), 2 * row_bytes - 1, &decode));
  EXPECT_EQ(decode.png_ptr, nullptr);
  for (const uint8_t byte : output) {
    EXPECT_EQ(byte, kFiller);
  }
}

TEST(PngIoTest, EncodeRejectsBufferTooSmallForTheRows) {
  constexpr int kWidth = 9;
  constexpr int kHeight = 5;
  constexpr int kChannels = 3;
  // Rows carry padding after their samples.
  constexpr int kRowBytes = kWidth * kChannels + 4;
  const size_t last_row = (kHeight - 1) * kRowBytes;
  std::vector<uint8_t> pixels(last_row + kRowBytes,  // Height * row_bytes.
                              kFiller);
  const std::vector<uint8_t> samples = MakePixels(kWidth, kHeight, kChannels);
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth * kChannels; ++x) {
      pixels[y * kRowBytes + x] = samples[y * kWidth * kChannels + x];
    }
  }

  std::string encoded = "untouched";
  // The last row is one sample short.
  const absl::Span<const uint8_t> short_by_one =
      absl::Span<const uint8_t>(pixels).subspan(
          0, last_row + kWidth * kChannels - 1);
  EXPECT_FALSE(
      Encode(short_by_one, kWidth, kHeight, kRowBytes, kChannels, 8, &encoded));
  EXPECT_EQ(encoded, "untouched");

  // The padding of the last row is not read, so the image is still complete
  // without it. The buffer ends with the last sample, which makes a read past
  // it out of bounds.
  const size_t packed_bytes = last_row + kWidth * kChannels;
  const std::unique_ptr<uint8_t[]> packed(new uint8_t[packed_bytes]);
  std::copy_n(pixels.begin(), packed_bytes, packed.get());
  ASSERT_TRUE(Encode(absl::Span<const uint8_t>(packed.get(), packed_bytes),
                     kWidth, kHeight, kRowBytes, kChannels, 8, &encoded));

  DecodeContext decode;
  ASSERT_TRUE(CommonInitDecode(encoded, kChannels, 8, &decode));
  std::vector<uint8_t> decoded(kHeight * kRowBytes, kFiller);
  ASSERT_TRUE(CommonFinishDecode(absl::MakeSpan(decoded), kRowBytes, &decode));
  EXPECT_EQ(decoded, pixels);
}

TEST(PngIoTest, EncodeRejectsEmptyBuffer) {
  std::string encoded = "untouched";
  EXPECT_FALSE(Encode(absl::Span<const uint8_t>(), 1, 1, 3, 3, 8, &encoded));
  EXPECT_EQ(encoded, "untouched");
}

TEST(PngIoTest, EightBitImageDecodedToSixteenBitsExpandsEachSample) {
  // 8 bit samples requested as 16 bit ones become sample * 0x101, in place.
  // Rows are converted from the last one up, so an image of several rows is
  // needed, and the row stride may be larger than the samples of a row, by
  // an odd number of bytes too.
  for (const int channels : {1, 2, 3, 4}) {
    for (const int row_padding : {0, 1, 6}) {
      SCOPED_TRACE(testing::Message() << "channels=" << channels
                                      << " row_padding=" << row_padding);
      constexpr int kWidth = 17;
      constexpr int kHeight = 7;
      const int samples_per_row = kWidth * channels;
      const std::vector<uint8_t> pixels = MakePixels(kWidth, kHeight, channels);
      std::string encoded;
      ASSERT_TRUE(Encode(pixels, kWidth, kHeight, samples_per_row, channels, 8,
                         &encoded));

      DecodeContext decode;
      ASSERT_TRUE(CommonInitDecode(encoded, channels, 16, &decode));
      EXPECT_TRUE(decode.need_to_synthesize_16);

      const int row_bytes = 2 * samples_per_row + row_padding;
      std::vector<uint8_t> decoded(kHeight * row_bytes, kFiller);
      ASSERT_TRUE(
          CommonFinishDecode(absl::MakeSpan(decoded), row_bytes, &decode));
      for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < samples_per_row; ++x) {
          const uint8_t sample = pixels[y * samples_per_row + x];
          EXPECT_EQ(decoded[y * row_bytes + 2 * x], sample);
          EXPECT_EQ(decoded[y * row_bytes + 2 * x + 1], sample);
        }
        for (int p = 2 * samples_per_row; p < row_bytes; ++p) {
          EXPECT_EQ(decoded[y * row_bytes + p], kFiller);
        }
      }
    }
  }
}

TEST(PngIoTest, SixteenBitImageRoundTrips) {
  constexpr int kWidth = 13;
  constexpr int kHeight = 3;
  constexpr int kChannels = 2;
  std::vector<uint16_t> samples(kWidth * kHeight * kChannels);
  for (size_t i = 0; i < samples.size(); ++i) {
    samples[i] = static_cast<uint16_t>(i * 40503);  // 40503 is odd.
  }
  const absl::Span<const uint8_t> bytes(
      reinterpret_cast<const uint8_t*>(samples.data()),
      samples.size() * sizeof(uint16_t));
  const int row_bytes = kWidth * kChannels * 2;
  std::string encoded;
  ASSERT_TRUE(
      Encode(bytes, kWidth, kHeight, row_bytes, kChannels, 16, &encoded));

  DecodeContext decode;
  ASSERT_TRUE(CommonInitDecode(encoded, kChannels, 16, &decode));
  EXPECT_FALSE(decode.need_to_synthesize_16);
  std::vector<uint8_t> decoded(kHeight * row_bytes);
  ASSERT_TRUE(CommonFinishDecode(absl::MakeSpan(decoded), row_bytes, &decode));
  EXPECT_EQ(decoded, std::vector<uint8_t>(bytes.begin(), bytes.end()));
}

// Encodes `pixels` as an Adam7 interlaced image. WriteImageToBuffer() only
// writes non interlaced images.
std::string EncodeInterlaced(absl::Span<const uint8_t> pixels, int width,
                             int height, int channels) {
  std::string encoded;
  png_structp png_ptr =
      png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info_ptr = nullptr;
  // Filled before the setjmp: a libpng error jumps past the destructor of a
  // variable created after it.
  std::vector<png_bytep> rows(height);
  for (int y = 0; y < height; ++y) {
    rows[y] = const_cast<png_bytep>(
        pixels.subspan(y * width * channels, width * channels).data());
  }
  if (setjmp(png_jmpbuf(png_ptr))) {
    ADD_FAILURE() << "libpng failed to write an interlaced image";
    png_destroy_write_struct(&png_ptr, info_ptr ? &info_ptr : nullptr);
    return encoded;
  }
  info_ptr = png_create_info_struct(png_ptr);
  png_set_write_fn(
      png_ptr, &encoded,
      [](png_structp png_ptr, png_bytep data, png_size_t length) {
        static_cast<std::string*>(png_get_io_ptr(png_ptr))
            ->append(reinterpret_cast<const char*>(data), length);
      },
      nullptr);
  png_set_IHDR(png_ptr, info_ptr, width, height, 8, PNG_COLOR_TYPE_RGB,
               PNG_INTERLACE_ADAM7, PNG_COMPRESSION_TYPE_DEFAULT,
               PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png_ptr, info_ptr);
  // png_write_image() writes every pass of the interlaced image.
  png_write_image(png_ptr, rows.data());
  png_write_end(png_ptr, nullptr);
  png_destroy_write_struct(&png_ptr, &info_ptr);
  return encoded;
}

TEST(PngIoTest, InterlacedImageDecodesToTheSameRows) {
  // Interlacing needs a few rows for every pass to contribute.
  constexpr int kWidth = 33;
  constexpr int kHeight = 17;
  constexpr int kChannels = 3;
  const int row_bytes = kWidth * kChannels;
  const std::vector<uint8_t> pixels = MakePixels(kWidth, kHeight, kChannels);
  const std::string encoded =
      EncodeInterlaced(pixels, kWidth, kHeight, kChannels);

  DecodeContext decode;
  ASSERT_TRUE(CommonInitDecode(encoded, kChannels, 8, &decode));
  EXPECT_GT(decode.num_passes, 1);
  std::vector<uint8_t> decoded(kHeight * row_bytes);
  ASSERT_TRUE(CommonFinishDecode(absl::MakeSpan(decoded), row_bytes, &decode));
  EXPECT_EQ(decoded, pixels);
}

}  // namespace
}  // namespace png
}  // namespace tensorflow
