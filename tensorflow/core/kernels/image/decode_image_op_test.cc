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

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/tstring.h"

namespace tensorflow {
namespace {

// For dtypes other than uint8, the kernel decodes into a uint8 buffer of its
// own and converts that to the output. The buffer must be released when the
// decode fails after the buffer was allocated. LeakSanitizer fails the tests
// with a failing decode in an address sanitizer build if it is not. The
// other tests show that the conversion of the buffer still works.

// A GIF with one frame of one pixel. Its color map has two colors, black and
// red, and the LZW data of the frame holds three codes of three bits each:
// clear, the color index of the pixel, and end of information.
//
// Byte by byte:
//   GIF89a                    signature and version
//   \001 \000 \001 \000       logical screen of 1x1 pixels
//   \200                     a global color map of 2 colors
//   \000 \000                background color index and aspect ratio
//   \000 \000 \000           color 0: black
//   \377 \000 \000           color 1: red
//   \054                     image descriptor
//   \000 \000 \000 \000       of a frame at 0, 0
//   \001 \000 \001 \000       of 1x1 pixels
//   \000                     without a local color map, not interlaced
//   \002                     LZW minimum code size 2, so codes are 3 bits
//   \002 \114 \001 \000       one data sub-block of 2 bytes, then a terminator
//   \073                     trailer
//
// The data bytes hold the codes with the least significant bit first:
// 0x4c 0x01 for the pixel color 1, 0x5c 0x01 for the pixel color 3. giflib
// decodes both files. gif::Decode refuses the second one, since the color map
// has no color 3.
const char kGifWithColor1[] =
    "GIF89a"
    "\001\000\001\000\200\000\000"
    "\000\000\000\377\000\000"
    "\054\000\000\000\000\001\000\001\000\000"
    "\002\002\114\001\000"
    "\073";
const char kGifWithColor3[] =
    "GIF89a"
    "\001\000\001\000\200\000\000"
    "\000\000\000\377\000\000"
    "\054\000\000\000\000\001\000\001\000\000"
    "\002\002\134\001\000"
    "\073";
static_assert(sizeof(kGifWithColor1) == 36, "35 bytes and the terminator");
static_assert(sizeof(kGifWithColor3) == 36, "35 bytes and the terminator");

// A JPEG with one gray pixel of the value 128. Baseline, one component, one
// scan, and one Huffman code each for the DC and the AC coefficients, so the
// compressed data is two bits: a DC difference of 0, then the end of block
// code. Byte by byte:
//   \377 \330                start of image
//   \377 \333 \000 \103 \000  a quantization table in 8 bits, with
//   64 \001                  all 64 values equal to 1
//   \377 \300 \000 \013 \010  a baseline frame with 8 bit samples
//   \000 \001 \000 \001       of 1 row and 1 column
//   \001 \001 \021 \000       one component with the sampling factors 1 and 1
//   \377 \304 \000 \024 \000  a Huffman table for the DC coefficients
//   \001 and 15 \000         with one code of 1 bit
//   \000                     for the difference category 0
//   \377 \304 \000 \024 \020  a Huffman table for the AC coefficients
//   \001 and 15 \000         with one code of 1 bit
//   \000                     for the end of block
//   \377 \332 \000 \010      a scan
//   \001 \001 \000           of component 1 with the tables 0 and 0
//   \000 \077 \000           of the coefficients 0 to 63
//   \077                     two 0 bits for the two codes, then padding 1s
//   \377 \331                end of image
const char kJpeg[] =
    "\377\330"
    "\377\333\000C\000"
    "\001\001\001\001\001\001\001\001"
    "\001\001\001\001\001\001\001\001"
    "\001\001\001\001\001\001\001\001"
    "\001\001\001\001\001\001\001\001"
    "\001\001\001\001\001\001\001\001"
    "\001\001\001\001\001\001\001\001"
    "\001\001\001\001\001\001\001\001"
    "\001\001\001\001\001\001\001\001"
    "\377\300\000\013\010\000\001\000\001\001\001\021\000"
    "\377\304\000\024\000\001\000\000\000\000\000\000\000"
    "\000\000\000\000\000\000\000\000\000"
    "\377\304\000\024\020\001\000\000\000\000\000\000\000"
    "\000\000\000\000\000\000\000\000\000"
    "\377\332\000\010\001\001\000\000\077\000"
    "\077"
    "\377\331";
static_assert(sizeof(kJpeg) == 142, "141 bytes and the terminator");

// Returns a copy of the JPEG without its last `drop` bytes.
std::string JpegWithoutItsLast(size_t drop) {
  std::string jpeg(kJpeg, sizeof(kJpeg) - 1);
  jpeg.erase(jpeg.size() - drop);
  return jpeg;
}

// A GIF with two frames on a logical screen of 1x1 pixels. The first frame is
// the one of kGifWithColor1. The second frame declares 16384x21846 pixels,
// which is 1073774592 bytes as RGB and so just over the 2^30 bytes that the
// op accepts for its output. The pixel data of that frame holds one pixel.
//
// The second image descriptor, byte by byte:
//   \054                     image descriptor
//   \000 \000 \000 \000       of a frame at 0, 0
//   \000 \100 \126 \125       of 16384x21846 pixels
//   \000                     without a local color map, not interlaced
//   \002 \002 \114 \001 \000   LZW minimum code size, one data sub-block
//   \073                     trailer
const char kGifWithHugeSecondFrame[] =
    "GIF89a"
    "\001\000\001\000\200\000\000"
    "\000\000\000\377\000\000"
    "\054\000\000\000\000\001\000\001\000\000"
    "\002\002\114\001\000"
    "\054\000\000\000\000\000\100\126\125\000"
    "\002\002\114\001\000"
    "\073";
static_assert(sizeof(kGifWithHugeSecondFrame) == 51,
              "50 bytes and the terminator");

// A DecodeImage op of one dtype on the CPU. Every decode needs its own
// object, since the inputs of OpsTestBase add up from one run to the next.
class DecodeOp : public OpsTestBase {
 public:
  void MakeOp(DataType dtype) {
    TF_ASSERT_OK(NodeDefBuilder("decode_op", "DecodeImage")
                     .Input(FakeInput(DT_STRING))
                     .Attr("dtype", dtype)
                     .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
  }

  absl::Status Decode(absl::string_view input) {
    AddInputFromArray<tstring>(TensorShape({}), {tstring(input)});
    return RunOpKernel();
  }

  // Takes the literals above by reference so that their lengths are known:
  // they hold zero bytes, so a pointer to them would be read up to the first.
  template <int N>
  absl::Status Decode(const char (&input)[N]) {
    return Decode(absl::string_view(input, N - 1));
  }
};

using DecodeImageGifOpTest = DecodeOp;
using DecodeImageJpegOpTest = DecodeOp;

TEST_F(DecodeImageGifOpTest, ColorIndexOutsideTheColorMapFloat) {
  MakeOp(DT_FLOAT);

  absl::Status status = Decode(kGifWithColor3);

  EXPECT_TRUE(absl::IsInvalidArgument(status));
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "found color index 3 outside of color map "
                                "range 2"));
}

// The output holds the red pixel in its first channel and zero in the other
// two, as one frame in a tensor of rank 4.
TEST_F(DecodeImageGifOpTest, DecodesToFloat) {
  MakeOp(DT_FLOAT);

  TF_ASSERT_OK(Decode(kGifWithColor1));

  const auto pixels = GetOutput(0)->flat<float>();
  ASSERT_EQ(GetOutput(0)->shape(), TensorShape({1, 1, 1, 3}));
  ASSERT_EQ(pixels.size(), 3);
  EXPECT_NEAR(pixels(0), 1.0, 1e-6);
  EXPECT_EQ(pixels(1), 0.0f);
  EXPECT_EQ(pixels(2), 0.0f);
}

TEST_F(DecodeImageGifOpTest, DecodesToUint16) {
  MakeOp(DT_UINT16);

  TF_ASSERT_OK(Decode(kGifWithColor1));

  const auto pixels = GetOutput(0)->flat<uint16_t>();
  ASSERT_EQ(GetOutput(0)->shape(), TensorShape({1, 1, 1, 3}));
  ASSERT_EQ(pixels.size(), 3);
  // The kernel scales the 8 bit samples up by 256.
  EXPECT_EQ(pixels(0), 255 * 256);
  EXPECT_EQ(pixels(1), 0);
  EXPECT_EQ(pixels(2), 0);
}

// DecodeImage has no attribute for the recovery of a truncated JPEG, so a
// file that ends inside the scan fails in the middle of the decode: libjpeg
// asks for more data, gets a read error, and jpeg::Uncompress returns null
// after the buffer of the other dtypes was allocated.
TEST_F(DecodeImageJpegOpTest, FileThatEndsInsideTheScanFloat) {
  MakeOp(DT_FLOAT);

  // Drop the compressed data and the end of image marker.
  absl::Status status = Decode(JpegWithoutItsLast(3));

  EXPECT_TRUE(absl::IsInvalidArgument(status));
  EXPECT_TRUE(absl::StrContains(status.message(), "jpeg::Uncompress failed"));
}

// The compressed data is complete here, so the failure comes after the last
// row was read: libjpeg rejects the second start of image marker where it
// expects the end of the file.
TEST_F(DecodeImageJpegOpTest, SecondStartOfImageBeforeTheEndUint16) {
  MakeOp(DT_UINT16);

  absl::Status status =
      Decode(JpegWithoutItsLast(2) + std::string("\377\330\377\330", 4));

  EXPECT_TRUE(absl::IsInvalidArgument(status));
  EXPECT_TRUE(absl::StrContains(status.message(), "jpeg::Uncompress failed"));
}

TEST_F(DecodeImageJpegOpTest, DecodesToFloat) {
  MakeOp(DT_FLOAT);

  TF_ASSERT_OK(Decode(kJpeg));

  const auto pixels = GetOutput(0)->flat<float>();
  ASSERT_EQ(GetOutput(0)->shape(), TensorShape({1, 1, 1}));
  ASSERT_EQ(pixels.size(), 1);
  EXPECT_NEAR(pixels(0), 128.0 / 255.0, 1e-6);
}

TEST_F(DecodeImageJpegOpTest, DecodesToUint16) {
  MakeOp(DT_UINT16);

  TF_ASSERT_OK(Decode(kJpeg));

  const auto pixels = GetOutput(0)->flat<uint16_t>();
  ASSERT_EQ(GetOutput(0)->shape(), TensorShape({1, 1, 1}));
  ASSERT_EQ(pixels.size(), 1);
  EXPECT_EQ(pixels(0), 128 * 256);
}

// A frame that would bring the output past the limit of the op is refused
// before its pixel data is read. The op fails, as for any file whose output
// is too large, instead of returning the frames before that one.
TEST_F(DecodeImageGifOpTest, FrameBeyondTheOutputSizeIsRefused) {
  MakeOp(DT_UINT8);

  absl::Status status = Decode(kGifWithHugeSecondFrame);

  EXPECT_TRUE(absl::IsInvalidArgument(status));
  EXPECT_TRUE(absl::StrContains(status.message(), "GIF image too large"));
  EXPECT_TRUE(absl::StrContains(
      status.message(),
      "frame 1 is 16384x21846 pixels, which brings the output to "));
}

}  // namespace
}  // namespace tensorflow
