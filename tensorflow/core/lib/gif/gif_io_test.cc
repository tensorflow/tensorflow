/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/core/lib/gif/gif_io.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

#include "absl/types/span.h"
#include "tensorflow/core/lib/png/png_io.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace gif {
namespace {

const char kTestData[] = "tensorflow/core/lib/gif/testdata/";

struct DecodeGifTestCase {
  const std::string filepath;
  const int num_frames;
  const int width;
  const int height;
  const int channels;
};

// Builds a minimal single-frame GIF89a with the given logical screen size and
// a 1x1 frame using a 2-entry global color table.
std::string MakeGifWithLogicalScreen(int screen_w, int screen_h) {
  std::string gif = "GIF89a";
  auto put16 = [&gif](int v) {
    gif.push_back(static_cast<char>(v & 0xff));
    gif.push_back(static_cast<char>((v >> 8) & 0xff));
  };
  put16(screen_w);
  put16(screen_h);
  gif += std::string("\x80\x00\x00", 3);  // GCT flag, 2 colors; bg; aspect.
  gif += std::string("\x00\x00\x00\xff\xff\xff", 6);  // Color table.
  gif.push_back('\x2c');                              // Image descriptor.
  put16(0);                                           // Left.
  put16(0);                                           // Top.
  put16(1);                                           // Width.
  put16(1);                                           // Height.
  gif.push_back('\x00');                              // No local table.
  gif += std::string("\x02\x02\x44\x01\x00", 5);      // LZW data for 1 pixel.
  gif.push_back('\x3b');                              // Trailer.
  return gif;
}

// ---------------------------------------------------------------------------
// Helpers that build small GIF files in memory.
//
// The frames are 8x4 pixels and index a 4 entry color table. The pixel data is
// written with one LZW code per pixel and no dictionary entries, so the only
// thing the encoder has to get right is the code width, which grows with the
// number of codes issued since the last clear code.
// ---------------------------------------------------------------------------

constexpr int kFrameWidth = 8;
constexpr int kFrameHeight = 4;
constexpr int kMinCodeSize = 2;  // Enough for the 4 color table entries.

// Black, red, green and blue.
constexpr uint8_t kPalette[] = {0x00, 0x00, 0x00, 0xc0, 0x00, 0x00,
                                0x00, 0xc0, 0x00, 0x00, 0x00, 0xc0};

// Yellow, cyan, magenta and white.
constexpr uint8_t kLocalPalette[] = {0xff, 0xff, 0x00, 0x00, 0xff, 0xff,
                                     0xff, 0x00, 0xff, 0xff, 0xff, 0xff};

uint8_t FramePixel(int frame, int x, int y) {
  return static_cast<uint8_t>((x + 2 * y + frame) % 4);
}

void Put16(std::string* out, int value) {
  out->push_back(static_cast<char>(value & 0xff));
  out->push_back(static_cast<char>((value >> 8) & 0xff));
}

class LzwEncoder {
 public:
  LzwEncoder()
      : clear_code_(1 << kMinCodeSize),
        end_code_(clear_code_ + 1),
        next_code_(end_code_ + 1),
        code_size_(kMinCodeSize + 1) {
    Emit(clear_code_);
  }

  void Encode(uint8_t index) {
    Emit(index);
    ++next_code_;
    if (code_size_ < 12 && next_code_ > (1 << code_size_)) {
      ++code_size_;
    }
  }

  std::string Finish() {
    Emit(end_code_);
    if (bit_count_ > 0) {
      data_.push_back(static_cast<char>(bit_buffer_ & 0xff));
    }
    return data_;
  }

 private:
  void Emit(int code) {
    bit_buffer_ |= static_cast<uint32_t>(code) << bit_count_;
    bit_count_ += code_size_;
    while (bit_count_ >= 8) {
      data_.push_back(static_cast<char>(bit_buffer_ & 0xff));
      bit_buffer_ >>= 8;
      bit_count_ -= 8;
    }
  }

  const int clear_code_;
  const int end_code_;
  int next_code_;
  int code_size_;
  uint32_t bit_buffer_ = 0;
  int bit_count_ = 0;
  std::string data_;
};

// Rows of a frame in the order the file holds them.
const std::vector<int> kRowOrder = {0, 1, 2, 3};
// Rows of an interlaced frame in the order the file holds them: pass 1 (every
// 8th row starting at 0) holds row 0, pass 2 (every 8th row starting at 4) is
// empty, pass 3 (every 4th row starting at 2) holds row 2 and pass 4 (every
// 2nd row starting at 1) holds rows 1 and 3.
const std::vector<int> kInterlacedRowOrder = {0, 2, 1, 3};

// Returns the LZW data of the first `num_pixels` pixels of frame `frame`.
std::string EncodePixels(int frame, const std::vector<int>& row_order,
                         int num_pixels) {
  LzwEncoder encoder;
  for (int i = 0; i < num_pixels; ++i) {
    encoder.Encode(
        FramePixel(frame, i % kFrameWidth, row_order[i / kFrameWidth]));
  }
  return encoder.Finish();
}

std::string DataSubBlocks(const std::string& data) {
  std::string out;
  for (size_t i = 0; i < data.size(); i += 255) {
    const size_t n = std::min<size_t>(255, data.size() - i);
    out.push_back(static_cast<char>(n));
    out.append(data, i, n);
  }
  out.push_back('\0');
  return out;
}

// Header and logical screen with kPalette as the global color table.
std::string GifHeader() {
  std::string gif = "GIF89a";
  Put16(&gif, kFrameWidth);
  Put16(&gif, kFrameHeight);
  gif += std::string("\x81\x00\x00", 3);  // Global color table, 4 entries.
  gif.append(reinterpret_cast<const char*>(kPalette), sizeof(kPalette));
  return gif;
}

// One image record of frame `frame`. It holds the first `num_pixels` pixels of
// the frame, with the end code and the block terminator in place. A non null
// `local_palette` is written as the local color table of the frame.
std::string ImageRecord(int frame, const std::vector<int>& row_order,
                        int num_pixels,
                        const uint8_t* local_palette = nullptr) {
  std::string record(1, '\x2c');
  Put16(&record, 0);  // Left.
  Put16(&record, 0);  // Top.
  Put16(&record, kFrameWidth);
  Put16(&record, kFrameHeight);
  record.push_back(
      static_cast<char>((row_order == kInterlacedRowOrder ? 0x40 : 0x00) |
                        (local_palette != nullptr ? 0x81 : 0x00)));
  if (local_palette != nullptr) {
    record.append(reinterpret_cast<const char*>(local_palette),
                  sizeof(kPalette));
  }
  record.push_back(static_cast<char>(kMinCodeSize));
  record.append(DataSubBlocks(EncodePixels(frame, row_order, num_pixels)));
  return record;
}

std::string Frame(int frame) {
  return ImageRecord(frame, kRowOrder, kFrameWidth * kFrameHeight);
}

const char kTrailer = '\x3b';

// The output size that tf.io.decode_image accepts.
constexpr int64_t kMaxOutputBytes = 1LL << 30;
// For the tests that are not about the size of the output.
constexpr int64_t kNoOutputLimit = std::numeric_limits<int64_t>::max();

// The result of decoding a GIF, with the shape that was requested from the
// allocator. `buffer` owns the storage of `frames`.
struct DecodedGif {
  std::unique_ptr<uint8_t[]> buffer;
  absl::Span<uint8_t> frames;
  int num_frames = 0;
  int width = 0;
  int height = 0;
  int channels = 0;
  std::string error_string;
  bool output_too_large = false;
};

DecodedGif DecodeGif(const absl::string_view gif) {
  DecodedGif decoded;
  decoded.frames = gif::Decode(
      gif, kNoOutputLimit,
      [&](int num_frames, int width, int height, int channels) {
        decoded.num_frames = num_frames;
        decoded.width = width;
        decoded.height = height;
        decoded.channels = channels;
        const int64_t size =
            static_cast<int64_t>(num_frames) * height * width * channels;
        decoded.buffer = std::make_unique<uint8_t[]>(size);
        return absl::Span<uint8_t>(decoded.buffer.get(), size);
      },
      &decoded.error_string, /*expand_animations=*/true,
      &decoded.output_too_large);
  return decoded;
}

// Checks that the output holds `num_frames` frames and that frame `frame` is
// the test image drawn with `palette`.
void ExpectFrame(const DecodedGif& decoded, int num_frames, int frame,
                 const absl::Span<const uint8_t> palette) {
  ASSERT_FALSE(decoded.frames.empty()) << decoded.error_string;
  // The shape is checked with ASSERT: the loops below index the output with
  // it, and a wrong shape would read past the buffer.
  ASSERT_EQ(decoded.num_frames, num_frames);
  ASSERT_EQ(decoded.width, kFrameWidth);
  ASSERT_EQ(decoded.height, kFrameHeight);
  ASSERT_EQ(decoded.channels, 3);
  for (int y = 0; y < kFrameHeight; ++y) {
    for (int x = 0; x < kFrameWidth; ++x) {
      const absl::Span<const uint8_t> rgb = decoded.frames.subspan(
          (frame * kFrameHeight + y) * kFrameWidth * 3 + x * 3, 3);
      const absl::Span<const uint8_t> expected =
          palette.subspan(3 * FramePixel(frame, x, y), 3);
      EXPECT_EQ(rgb[0], expected[0]) << "x=" << x << " y=" << y;
      EXPECT_EQ(rgb[1], expected[1]) << "x=" << x << " y=" << y;
      EXPECT_EQ(rgb[2], expected[2]) << "x=" << x << " y=" << y;
    }
  }
}

// Decodes `gif` into a buffer that holds exactly the requested shape and
// returns the frames, which are empty when decoding failed. `holder` keeps
// the buffer alive.
absl::Span<uint8_t> DecodeInMemory(const std::string& gif,
                                   std::string* error_string,
                                   std::unique_ptr<uint8_t[]>* holder) {
  return gif::Decode(
      gif, kNoOutputLimit,
      [&](int frame_cnt, int width, int height, int channels) {
        const int64_t size =
            static_cast<int64_t>(frame_cnt) * height * width * channels;
        holder->reset(new uint8_t[size]);
        return absl::Span<uint8_t>(holder->get(), size);
      },
      error_string);
}

void ReadFileToStringOrDie(Env* env, const std::string& filename,
                           std::string* output) {
  TF_CHECK_OK(ReadFileToString(env, filename, output));
}

void TestDecodeGif(Env* env, DecodeGifTestCase testcase) {
  std::string gif;
  ReadFileToStringOrDie(env, testcase.filepath, &gif);

  // Decode gif image data.
  DecodedGif decoded = DecodeGif(gif);
  ASSERT_FALSE(decoded.frames.empty());
  // Make sure the decoded information matches the ground-truth image info.
  ASSERT_EQ(decoded.num_frames, testcase.num_frames);
  ASSERT_EQ(decoded.width, testcase.width);
  ASSERT_EQ(decoded.height, testcase.height);
  ASSERT_EQ(decoded.channels, testcase.channels);
}

TEST(GifTest, Gif) {
  Env* env = Env::Default();
  const std::string testdata_path = kTestData;
  std::vector<DecodeGifTestCase> testcases(
      {// file_path, num_of_channels, width, height, channels
       {testdata_path + "lena.gif", 1, 51, 26, 3},
       {testdata_path + "optimized.gif", 12, 20, 40, 3},
       {testdata_path + "red_black.gif", 1, 16, 16, 3},
       {testdata_path + "scan.gif", 12, 20, 40, 3},
       {testdata_path + "squares.gif", 2, 16, 16, 3},
       {testdata_path + "3g_multiframe.gif", 519, 1920, 1080, 3}});

  for (const auto& tc : testcases) {
    TestDecodeGif(env, tc);
  }
}

TEST(GifTest, HugeLogicalScreenRejectedBeforeSlurp) {
  std::string error_string;
  std::unique_ptr<uint8_t[]> holder;
  EXPECT_TRUE(DecodeInMemory(MakeGifWithLogicalScreen(32767, 32767),
                             &error_string, &holder)
                  .empty());
  EXPECT_NE(error_string.find("too large"), std::string::npos) << error_string;
}

TEST(GifTest, ZeroLogicalScreenStillDecodes) {
  // A 0x0 logical screen is valid; the output is sized from the frames.
  std::string error_string;
  std::unique_ptr<uint8_t[]> holder;
  EXPECT_FALSE(
      DecodeInMemory(MakeGifWithLogicalScreen(0, 0), &error_string, &holder)
          .empty())
      << error_string;
}

TEST(GifTest, OutputBufferMustHoldTheFrames) {
  const std::string gif = GifHeader() + Frame(0) + Frame(1) + kTrailer;
  constexpr int kFrameBytes = kFrameWidth * kFrameHeight * 3;
  constexpr uint8_t kUntouched = 0xee;

  // A buffer that is one byte short of the two frames is refused before
  // anything is written to it.
  std::vector<uint8_t> buffer(2 * kFrameBytes - 1, kUntouched);
  std::string error_string;
  absl::Span<uint8_t> decoded = gif::Decode(
      gif, kNoOutputLimit,
      [&](int, int, int, int) { return absl::MakeSpan(buffer); },
      &error_string);
  EXPECT_TRUE(decoded.empty());
  EXPECT_NE(error_string.find("191 bytes"), std::string::npos) << error_string;
  EXPECT_NE(error_string.find("192 bytes"), std::string::npos) << error_string;
  for (uint8_t byte : buffer) {
    EXPECT_EQ(byte, kUntouched);
  }

  // A buffer with room to spare takes the frames at its start, and they are
  // returned with their own size.
  buffer.assign(2 * kFrameBytes + 17, kUntouched);
  error_string.clear();
  decoded = gif::Decode(
      gif, kNoOutputLimit,
      [&](int, int, int, int) { return absl::MakeSpan(buffer); },
      &error_string);
  ASSERT_EQ(decoded.size(), 2 * kFrameBytes);
  EXPECT_EQ(error_string, "");
  const DecodedGif reference = DecodeGif(gif);
  EXPECT_TRUE(
      std::equal(decoded.begin(), decoded.end(), reference.frames.begin()));
  for (size_t i = 2 * kFrameBytes; i < buffer.size(); ++i) {
    EXPECT_EQ(buffer[i], kUntouched);
  }
}

// An image record that declares `width`x`height` pixels but holds only `data`
// as pixel data.
std::string ImageRecordOfDeclaredSize(int width, int height,
                                      const std::string& data) {
  std::string record(1, '\x2c');
  Put16(&record, 0);  // Left.
  Put16(&record, 0);  // Top.
  Put16(&record, width);
  Put16(&record, height);
  record.push_back('\x00');  // Not interlaced, no local color table.
  record.push_back(static_cast<char>(kMinCodeSize));
  record.append(DataSubBlocks(data));
  return record;
}

// The result of gif::Decode() with a limit on the size of the output, decoded
// into a buffer that holds exactly the requested shape. `buffer` owns the
// storage of `frames`.
struct LimitedDecode {
  std::unique_ptr<uint8_t[]> buffer;
  absl::Span<uint8_t> frames;
  int num_frames = 0;
  int width = 0;
  int height = 0;
  // The number of times the allocator was called.
  int allocations = 0;
  std::string error_string;
  bool output_too_large = false;
};

LimitedDecode DecodeWithin(const std::string& gif, int64_t max_output_bytes,
                           bool expand_animations = true) {
  LimitedDecode decoded;
  decoded.frames = gif::Decode(
      gif, max_output_bytes,
      [&](int num_frames, int width, int height, int channels) {
        ++decoded.allocations;
        decoded.num_frames = num_frames;
        decoded.width = width;
        decoded.height = height;
        const int64_t size =
            static_cast<int64_t>(num_frames) * height * width * channels;
        decoded.buffer = std::make_unique<uint8_t[]>(size);
        return absl::Span<uint8_t>(decoded.buffer.get(), size);
      },
      &decoded.error_string, expand_animations, &decoded.output_too_large);
  return decoded;
}

// giflib allocates and decodes the pixel data of every frame of the file while
// the file is read, before Decode() gets to the output, so the size of the
// output that the caller accepts is enforced while the frames are read.

TEST(GifTest, FrameBeyondTheOutputSizeIsRefusedBeforeItIsRead) {
  // A 16384x21846 frame is 1073774592 bytes as RGB, just over 2^30, on the
  // regular 8x4 logical screen. Its pixel data holds 32 pixels and the end
  // code, so the frame would be dropped as defective if it was read. The
  // refusal below names its size instead, so it was not read.
  const std::string gif =
      GifHeader() +
      ImageRecordOfDeclaredSize(
          16384, 21846,
          EncodePixels(0, kRowOrder, kFrameWidth * kFrameHeight)) +
      kTrailer;
  const LimitedDecode decoded = DecodeWithin(gif, kMaxOutputBytes);
  EXPECT_TRUE(decoded.frames.empty());
  EXPECT_EQ(decoded.allocations, 0);
  EXPECT_TRUE(decoded.output_too_large);
  EXPECT_EQ(decoded.error_string,
            "frame 0 is 16384x21846 pixels, which brings the output to "
            "1073774592 bytes as RGB, more than the 1073741824 bytes "
            "accepted");
}

TEST(GifTest, FramesBeyondTheOutputSizeRefuseTheFile) {
  const std::string gif = GifHeader() + Frame(0) + Frame(1) + kTrailer;
  constexpr int kFrameBytes = kFrameWidth * kFrameHeight * 3;  // 96.

  // Two frames need 192 bytes. With 191 bytes accepted the second frame is
  // refused, and the first one is not returned on its own: the file goes on
  // beyond what the caller accepts.
  LimitedDecode decoded = DecodeWithin(gif, 2 * kFrameBytes - 1);
  EXPECT_TRUE(decoded.frames.empty());
  EXPECT_EQ(decoded.allocations, 0);
  EXPECT_TRUE(decoded.output_too_large);
  EXPECT_EQ(decoded.error_string,
            "frame 1 is 8x4 pixels, which brings the output to 192 bytes as "
            "RGB, more than the 191 bytes accepted");

  // With room for both frames nothing is refused.
  decoded = DecodeWithin(gif, 2 * kFrameBytes);
  ASSERT_EQ(decoded.frames.size(), 2 * kFrameBytes);
  EXPECT_EQ(decoded.allocations, 1);
  EXPECT_FALSE(decoded.output_too_large);
  EXPECT_EQ(decoded.error_string, "");
  const DecodedGif reference = DecodeGif(gif);
  EXPECT_FALSE(reference.output_too_large);
  EXPECT_TRUE(std::equal(decoded.frames.begin(), decoded.frames.end(),
                         reference.frames.begin()));
}

TEST(GifTest, DefectOfTheDataIsNotReportedAsOutputTooLarge) {
  // A last frame that ends after two of its rows leaves the first frame, with
  // the defect in the error string and the flag unset, so that the caller can
  // tell the two apart.
  const std::string gif = GifHeader() + Frame(0) +
                          ImageRecord(1, kRowOrder, 2 * kFrameWidth) + kTrailer;
  const LimitedDecode decoded = DecodeWithin(gif, kMaxOutputBytes);
  ASSERT_EQ(decoded.frames.size(), kFrameWidth * kFrameHeight * 3);
  EXPECT_EQ(decoded.allocations, 1);
  EXPECT_FALSE(decoded.output_too_large);
  EXPECT_NE(decoded.error_string.find("failed to slurp"), std::string::npos);
}

// With expand_animations false only the first frame is returned, on a canvas
// as large as the largest frame of the file.

TEST(GifTest, FirstFrameWithoutAnimationsSitsOnTheCanvasOfTheFile) {
  // The second frame is 12x6 pixels, larger than the first one. It is not
  // returned, and the canvas is still 12x6, with zeros where the first frame
  // has no pixels.
  const std::vector<int> rows = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  const std::string second_frame =
      ImageRecordOfDeclaredSize(12, 6, EncodePixels(1, rows, 12 * 6));
  const LimitedDecode decoded =
      DecodeWithin(GifHeader() + Frame(0) + second_frame + kTrailer,
                   kMaxOutputBytes, /*expand_animations=*/false);
  ASSERT_EQ(decoded.frames.size(), 12 * 6 * 3) << decoded.error_string;
  EXPECT_EQ(decoded.num_frames, 1);
  EXPECT_EQ(decoded.width, 12);
  EXPECT_EQ(decoded.height, 6);
  EXPECT_EQ(decoded.error_string, "");
  EXPECT_FALSE(decoded.output_too_large);
  const absl::Span<const uint8_t> palette = kPalette;
  for (int y = 0; y < 6; ++y) {
    for (int x = 0; x < 12; ++x) {
      const absl::Span<const uint8_t> rgb =
          decoded.frames.subspan((y * 12 + x) * 3, 3);
      const bool inside = x < kFrameWidth && y < kFrameHeight;
      const int color = 3 * FramePixel(0, x, y);
      for (int c = 0; c < 3; ++c) {
        EXPECT_EQ(rgb[c], inside ? palette[color + c] : 0)
            << "x=" << x << " y=" << y;
      }
    }
  }
}

TEST(GifTest, DefectiveFrameWithoutAnimationsIsDropped) {
  // The second frame declares 12x6 pixels but holds the data of two rows of
  // 8 pixels. Its data is read without being kept, the defect is found, and
  // the frame is dropped as it is for an animation: the first frame is
  // returned on a canvas of its own size.
  const std::string second_frame =
      ImageRecordOfDeclaredSize(12, 6, EncodePixels(1, kRowOrder, 16));
  const LimitedDecode decoded =
      DecodeWithin(GifHeader() + Frame(0) + second_frame + kTrailer,
                   kMaxOutputBytes, /*expand_animations=*/false);
  ASSERT_EQ(decoded.frames.size(), kFrameWidth * kFrameHeight * 3)
      << decoded.error_string;
  EXPECT_EQ(decoded.num_frames, 1);
  EXPECT_EQ(decoded.width, kFrameWidth);
  EXPECT_EQ(decoded.height, kFrameHeight);
  EXPECT_FALSE(decoded.output_too_large);
  EXPECT_NE(decoded.error_string.find("failed to slurp"), std::string::npos);
}

TEST(GifTest, InterlacedFrameWithoutAnimationsIsDropped) {
  // The interlace flag changes the order of the rows of a frame in the file
  // and nothing else for a frame that is not kept.
  const std::string second_frame =
      ImageRecord(1, kInterlacedRowOrder, kFrameWidth * kFrameHeight);
  const LimitedDecode decoded =
      DecodeWithin(GifHeader() + Frame(0) + second_frame + kTrailer,
                   kMaxOutputBytes, /*expand_animations=*/false);
  ASSERT_EQ(decoded.frames.size(), kFrameWidth * kFrameHeight * 3)
      << decoded.error_string;
  EXPECT_EQ(decoded.num_frames, 1);
  EXPECT_EQ(decoded.error_string, "");
  const DecodedGif reference = DecodeGif(GifHeader() + Frame(0) + kTrailer);
  EXPECT_TRUE(std::equal(decoded.frames.begin(), decoded.frames.end(),
                         reference.frames.begin()));
}

TEST(GifTest, FrameBeyondTheOutputSizeIsRefusedWithoutAnimations) {
  // The output is one frame of the size of the largest frame, so a later
  // frame beyond the output size is refused as well.
  const std::string second_frame = ImageRecordOfDeclaredSize(
      16384, 21846, EncodePixels(1, kRowOrder, kFrameWidth * kFrameHeight));
  const LimitedDecode decoded =
      DecodeWithin(GifHeader() + Frame(0) + second_frame + kTrailer,
                   kMaxOutputBytes, /*expand_animations=*/false);
  EXPECT_TRUE(decoded.frames.empty());
  EXPECT_EQ(decoded.allocations, 0);
  EXPECT_TRUE(decoded.output_too_large);
  EXPECT_EQ(decoded.error_string,
            "frame 1 is 16384x21846 pixels, which brings the output to "
            "1073774592 bytes as RGB, more than the 1073741824 bytes "
            "accepted");
}

// A frame is returned only if all of its pixel data could be read. giflib
// counts a frame as soon as its descriptor is parsed, and the undecoded part
// of a frame whose data is cut short is never written to.

TEST(GifTest, TruncatedFileIsRejected) {
  // The file ends in the middle of the pixel data of its first frame.
  const std::string complete = GifHeader() + Frame(0) + Frame(1) + kTrailer;
  std::string error_string;
  std::unique_ptr<uint8_t[]> holder;
  EXPECT_TRUE(DecodeInMemory(
                  complete.substr(0, GifHeader().size() + Frame(0).size() / 2),
                  &error_string, &holder)
                  .empty());
  EXPECT_NE(error_string.find("failed to slurp"), std::string::npos)
      << error_string;
}

TEST(GifTest, IncompleteFirstFrameIsRejected) {
  // The first frame ends before its last row, by the book: the end code and
  // the block terminator are in place and a complete second frame follows.
  for (const int num_pixels : {0, 2 * kFrameWidth}) {
    SCOPED_TRACE(num_pixels);
    const std::string gif = GifHeader() +
                            ImageRecord(0, kRowOrder, num_pixels) + Frame(1) +
                            kTrailer;
    std::string error_string;
    std::unique_ptr<uint8_t[]> holder;
    EXPECT_TRUE(DecodeInMemory(gif, &error_string, &holder).empty());
    EXPECT_NE(error_string.find("failed to slurp"), std::string::npos)
        << error_string;
  }
}

TEST(GifTest, IncompleteLastFrameIsDropped) {
  // The first frame is complete. The second one holds two of its four rows
  // and a local color table; it is dropped and the first frame is returned
  // alone, in one piece.
  const std::string gif =
      GifHeader() + Frame(0) +
      ImageRecord(1, kRowOrder, 2 * kFrameWidth, kLocalPalette) + kTrailer;
  DecodedGif decoded = DecodeGif(gif);
  EXPECT_NE(decoded.error_string.find("failed to slurp"), std::string::npos);
  ExpectFrame(decoded, 1, 0, kPalette);
}

TEST(GifTest, IncompleteInterlacedFrameIsRejected) {
  // The file holds rows 0 and 2 of the interlaced frame. Rows 1 and 3 are
  // missing.
  const std::string gif = GifHeader() +
                          ImageRecord(0, kInterlacedRowOrder, 2 * kFrameWidth) +
                          kTrailer;
  std::string error_string;
  std::unique_ptr<uint8_t[]> holder;
  EXPECT_TRUE(DecodeInMemory(gif, &error_string, &holder).empty());
  EXPECT_NE(error_string.find("failed to slurp"), std::string::npos)
      << error_string;
}

TEST(GifTest, InterlacedFrameIsRestoredToRowOrder) {
  const std::string gif =
      GifHeader() +
      ImageRecord(0, kInterlacedRowOrder, kFrameWidth * kFrameHeight) +
      kTrailer;
  DecodedGif decoded = DecodeGif(gif);
  ASSERT_FALSE(decoded.frames.empty()) << decoded.error_string;
  EXPECT_EQ(decoded.error_string, "");
  ExpectFrame(decoded, 1, 0, kPalette);
}

TEST(GifTest, LocalColorTableIsUsed) {
  // The second frame overrides the global color table.
  const std::string gif =
      GifHeader() + Frame(0) +
      ImageRecord(1, kRowOrder, kFrameWidth * kFrameHeight, kLocalPalette) +
      kTrailer;
  DecodedGif decoded = DecodeGif(gif);
  ASSERT_FALSE(decoded.frames.empty()) << decoded.error_string;
  EXPECT_EQ(decoded.error_string, "");
  ExpectFrame(decoded, 2, 0, kPalette);
  ExpectFrame(decoded, 2, 1, kLocalPalette);
}

TEST(GifTest, MissingTrailerStillDecodes) {
  // The file ends right after the last frame. That is an error, but both
  // frames are complete and are still returned.
  DecodedGif decoded = DecodeGif(GifHeader() + Frame(0) + Frame(1));
  EXPECT_NE(decoded.error_string.find("failed to slurp"), std::string::npos);
  ExpectFrame(decoded, 2, 0, kPalette);
  ExpectFrame(decoded, 2, 1, kPalette);
}

// A comment extension without any sub-block (21 FE 00) stands before the
// frame. DGifSlurp() asks for one more block after it, reads the image
// descriptor as that block and fails on the file. The frame is decoded here.
TEST(GifTest, EmptyCommentExtensionIsSkipped) {
  DecodedGif decoded =
      DecodeGif(GifHeader() + std::string("\x21\xFE\x00", 3) + Frame(0) +
                kTrailer);
  EXPECT_TRUE(decoded.error_string.empty()) << decoded.error_string;
  ExpectFrame(decoded, 1, 0, kPalette);
}

void TestDecodeAnimatedGif(Env* env, const absl::Span<const uint8_t> gif_data,
                           const std::string& png_filepath, int frame_idx) {
  std::string png;  // ground-truth
  ReadFileToStringOrDie(env, png_filepath, &png);

  // Compare decoded gif to ground-truth image frames in png format.
  png::DecodeContext decode;
  png::CommonInitDecode(png, 3, 8, &decode);
  const int width = static_cast<int>(decode.width);
  const int height = static_cast<int>(decode.height);
  std::unique_ptr<uint8_t[]> png_imgdata(
      new uint8_t[height * width * decode.channels]);
  png::CommonFinishDecode(reinterpret_cast<png_bytep>(png_imgdata.get()),
                          decode.channels * width * sizeof(uint8_t), &decode);
  const absl::Span<const uint8_t> png_frame(png_imgdata.get(),
                                            height * width * decode.channels);

  const int frame_len = width * height * decode.channels;
  const absl::Span<const uint8_t> gif_frame =
      gif_data.subspan(frame_len * frame_idx, frame_len);
  for (int i = 0; i < frame_len; i++) {
    ASSERT_EQ(gif_frame[i], png_frame[i]);
  }
}

TEST(GifTest, AnimatedGif) {
  Env* env = Env::Default();
  const std::string testdata_path = kTestData;

  // Read animated gif file once.
  std::string gif;
  ReadFileToStringOrDie(env, testdata_path + "pendulum_sm.gif", &gif);

  DecodedGif decoded = DecodeGif(gif);

  TestDecodeAnimatedGif(env, decoded.frames,
                        testdata_path + "pendulum_sm_frame0.png", 0);
  TestDecodeAnimatedGif(env, decoded.frames,
                        testdata_path + "pendulum_sm_frame1.png", 1);
  TestDecodeAnimatedGif(env, decoded.frames,
                        testdata_path + "pendulum_sm_frame2.png", 2);
}

// Decodes the animation with `expand_animations` false and checks that the
// first frame alone is returned, on a canvas of `canvas_width`x`canvas_height`
// pixels, the size of the largest frame of the file.
void TestExpandAnimations(Env* env, const std::string& filepath,
                          int canvas_width, int canvas_height) {
  std::string gif;
  ReadFileToStringOrDie(env, filepath, &gif);

  std::unique_ptr<uint8_t[]> holder;
  std::string error_string;
  int nframes = 0;
  int width = 0;
  int height = 0;
  // `expand_animations` is set to true by default. Set to false.
  bool expand_animations = false;
  gif::Decode(
      gif, kNoOutputLimit,
      [&](int frame_cnt, int w, int h, int channels) {
        nframes = frame_cnt;
        width = w;
        height = h;
        const int64_t size =
            static_cast<int64_t>(frame_cnt) * height * width * channels;
        holder.reset(new uint8_t[size]);
        return absl::Span<uint8_t>(holder.get(), size);
      },
      &error_string, expand_animations);

  // Check that only 1 frame is being decoded.
  ASSERT_EQ(nframes, 1);
  EXPECT_EQ(width, canvas_width);
  EXPECT_EQ(height, canvas_height);
  EXPECT_EQ(error_string, "") << filepath;
}

TEST(GifTest, ExpandAnimations) {
  Env* env = Env::Default();
  const std::string testdata_path = kTestData;

  // Test all animated gif test images. The first frame of squares.gif is
  // 10x10 pixels, so its canvas comes from the second frame.
  TestExpandAnimations(env, testdata_path + "scan.gif", 20, 40);
  TestExpandAnimations(env, testdata_path + "pendulum_sm.gif", 96, 72);
  TestExpandAnimations(env, testdata_path + "squares.gif", 16, 16);
}

void TestInvalidGifFormat(const std::string& header_bytes) {
  std::unique_ptr<uint8_t[]> holder;
  std::string error_string;
  int nframes = 0;
  gif::Decode(
      header_bytes, kNoOutputLimit,
      [&](int frame_cnt, int width, int height, int channels) {
        nframes = frame_cnt;
        const int64_t size =
            static_cast<int64_t>(frame_cnt) * height * width * channels;
        holder.reset(new uint8_t[size]);
        return absl::Span<uint8_t>(holder.get(), size);
      },
      &error_string);

  // Check that decoding image formats other than gif throws an error.
  std::string err_msg = "failed to open gif file";
  ASSERT_EQ(error_string.substr(0, 23), err_msg);
}

TEST(GifTest, BadGif) {
  // Input header bytes of other image formats to gif decoder.
  TestInvalidGifFormat("\x89\x50\x4E\x47\x0D\x0A\x1A\x0A");  // png
  TestInvalidGifFormat("\x42\x4d");                          // bmp
  TestInvalidGifFormat("\xff\xd8\xff");                      // jpeg
  TestInvalidGifFormat("\x49\x49\x2A\x00");                  // tiff
}

TEST(GifTest, TransparentIndexOutsideColorTable) {
  // Given a GIF with a transparent index outside of its color table...
  unsigned char encoded[43] = {
      'G', 'I', 'F', '8', '9', 'a',  // Header.
      3, 0, 1, 0,                    // Logical width = 3 and height = 1.
      0b1'111'0'000,                 // Global color table present, (7 + 1) bit
                                     // color, unsorted, 2^(0 + 1) palette size.
      0,                             // Background index = 0
      0,                             // Default aspect ratio.
      0x80, 0x00, 0x00,              // Palette entry 0: red.
      0xFF, 0xFF, 0xFF,              // Palette entry 1: white.
      '!', 0xF9, 0x04,               // Graphic Control Extension.
      1,                             // Transparent index is specified.
      0, 0,                          // Delay of 0 seconds.
      2,                             // Transparent index is 2.
      0,                             // End GCE block.
      ',', 0, 0, 0, 0,               // Image at logical (0, 0).
      3, 0, 1, 0,                    // Width = 3, height = 1
      0,                             // No local color table.
      2,                             // Symbols need 2 bits to cover [0, 2].
      2,                             // Two bytes of image data.
      0b01'000'100,                  // Clear (100), 0, 1 (truncated).
      0b0'101'010'0,                 // 1 (continued), 2, End (101), padding.
      0, ';'                         // End of data, end of file.
  };

  // ...decoding that image...
  std::unique_ptr<uint8_t[]> imgdata;
  std::string error_string;
  int nframes;
  auto allocate_image_data = [&](int frame_cnt, int width, int height,
                                 int channels) {
    nframes = frame_cnt;
    // Create the unique_ptr here, as gif::Decode does not return the buffer
    // in the case of an error.
    const int64_t size =
        static_cast<int64_t>(frame_cnt) * height * width * channels;
    imgdata = std::make_unique<uint8_t[]>(size);
    return absl::Span<uint8_t>(imgdata.get(), size);
  };
  const absl::string_view encoded_view(reinterpret_cast<const char*>(encoded),
                                       sizeof(encoded));
  const absl::Span<uint8_t> decoded = gif::Decode(
      encoded_view, kNoOutputLimit, allocate_image_data, &error_string);

  // ...should be successful and treat the pixels with the transparent index as
  // transparent.
  ASSERT_EQ(nframes, 1);
  ASSERT_EQ(error_string, "");
  const std::vector<uint8_t> expected = {
      0x80, 0x00, 0x00,  // Red (palette entry 0).
      0xFF, 0xFF, 0xFF,  // White (palette entry 1).
      0x00, 0x00, 0x00,  // Transparent (not in palette, specified by Graphic
                         // Control Extension), defaults to black.
  };
  ASSERT_EQ(decoded.size(), expected.size());
  for (size_t i = 0; i < expected.size(); i++) {
    ASSERT_EQ(decoded[i], expected[i]) << "i=" << i;
  }

  // However, if there is an out-of-palette pixel that is not the transparent
  // index...
  encoded[40] = 0b0'101'011'0;  // The '011' is an out-of-palette color 3.

  // ...decoding the image...
  error_string.clear();
  gif::Decode(encoded_view, kNoOutputLimit, allocate_image_data, &error_string);

  // ...should fail with an error about a color out of range.
  ASSERT_EQ(error_string, "found color index 3 outside of color map range 2");
}

}  // namespace
}  // namespace gif
}  // namespace tensorflow
