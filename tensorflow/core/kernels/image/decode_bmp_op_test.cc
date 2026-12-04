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

#include <cstdint>

#include "absl/status/status.h"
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

// A BMP with one red pixel. The file header and the info header take 54
// bytes, and the row of the pixel is padded to 4 bytes.
//
// Byte by byte:
//   BM                        file type
//   \072 \000 \000 \000       file size, 58 bytes
//   \000 \000 \000 \000       reserved
//   \066 \000 \000 \000       offset of the pixel array, 54 bytes
//   \050 \000 \000 \000       size of the info header, 40 bytes
//   \001 \000 \000 \000       width of 1 pixel
//   \001 \000 \000 \000       height of 1 pixel, stored bottom up
//   \001 \000                 one color plane
//   \030 \000                 24 bits per pixel
//   \000 \000 \000 \000       no compression
//   \004 \000 \000 \000       size of the pixel array, 4 bytes
//   \000 \000 \000 \000       printing resolution, unused
//   \000 \000 \000 \000
//   \000 \000 \000 \000       numbers of colors, unused
//   \000 \000 \000 \000
//   \000 \000 \377 \000       blue, green and red of the pixel, then padding
//
// The header fields are little endian: three int32 fields at the offsets 10,
// 18 and 22, and the bits per pixel as an int16 at 28.
const char kOneRedPixelBmp[] =
    "BM"
    "\072\000\000\000"
    "\000\000\000\000"
    "\066\000\000\000"
    "\050\000\000\000"
    "\001\000\000\000"
    "\001\000\000\000"
    "\001\000"
    "\030\000"
    "\000\000\000\000"
    "\004\000\000\000"
    "\000\000\000\000"
    "\000\000\000\000"
    "\000\000\000\000"
    "\000\000\000\000"
    "\000\000\377\000";
static_assert(sizeof(kOneRedPixelBmp) == 59, "58 bytes and the terminator");

class DecodeBmpOpTest : public OpsTestBase {
 protected:
  void MakeDecodeBmpOp() {
    TF_ASSERT_OK(NodeDefBuilder("decode_op", "DecodeBmp")
                  .Input(FakeInput(DT_STRING))
                  .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
  }

  void MakeDecodeImageOp(DataType dtype) {
    TF_ASSERT_OK(NodeDefBuilder("decode_op", "DecodeImage")
                  .Input(FakeInput(DT_STRING))
                  .Attr("dtype", dtype)
                  .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
  }

  // Takes the literal by reference so that its length is known: the BMP has
  // zero bytes, so a pointer to it would be read up to the first of them.
  template <int N>
  absl::Status Decode(const char (&bmp)[N]) {
    AddInputFromArray<tstring>(TensorShape({}),
                               {tstring(absl::string_view(bmp, N - 1))});
    return RunOpKernel();
  }
};

TEST_F(DecodeBmpOpTest, DecodesOneRedPixel) {
  MakeDecodeBmpOp();
  TF_ASSERT_OK(Decode(kOneRedPixelBmp));

  const Tensor* output = GetOutput(0);
  ASSERT_EQ(output->shape(), TensorShape({1, 1, 3}));
  const auto pixels = output->flat<uint8_t>();
  ASSERT_EQ(pixels.size(), 3);
  EXPECT_EQ(pixels(0), 255);
  EXPECT_EQ(pixels(1), 0);
  EXPECT_EQ(pixels(2), 0);
}

TEST_F(DecodeBmpOpTest, DecodesToUint16) {
  MakeDecodeImageOp(DT_UINT16);
  TF_ASSERT_OK(Decode(kOneRedPixelBmp));

  const Tensor* output = GetOutput(0);
  ASSERT_EQ(output->shape(), TensorShape({1, 1, 3}));
  const auto pixels = output->flat<uint16_t>();
  ASSERT_EQ(pixels.size(), 3);
  EXPECT_EQ(pixels(0), 65280);
  EXPECT_EQ(pixels(1), 0);
  EXPECT_EQ(pixels(2), 0);
}

TEST_F(DecodeBmpOpTest, DecodesToFloat) {
  MakeDecodeImageOp(DT_FLOAT);
  TF_ASSERT_OK(Decode(kOneRedPixelBmp));

  const Tensor* output = GetOutput(0);
  ASSERT_EQ(output->shape(), TensorShape({1, 1, 3}));
  const auto pixels = output->flat<float>();
  ASSERT_EQ(pixels.size(), 3);
  EXPECT_FLOAT_EQ(pixels(0), 1.0f);
  EXPECT_EQ(pixels(1), 0.0f);
  EXPECT_EQ(pixels(2), 0.0f);
}

}  // namespace
}  // namespace tensorflow
