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
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/lib/png/png_io.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/tstring.h"

namespace tensorflow {
namespace {

constexpr int kBatch = 3;
constexpr int kHeight = 4;
constexpr int kWidth = 5;
constexpr int kChannels = 2;
constexpr int kSamplesPerImage = kHeight * kWidth * kChannels;

class EncodePngOpTest : public OpsTestBase {
 protected:
  // Encodes a batch of images with the op and decodes every string it
  // returned with the PNG library. A batch of one image would not show
  // whether the op finds the later images in the buffer, where the offset of
  // an image is a number of bytes.
  template <typename T>
  void ExpectBatchRoundTrips(int channel_bits) {
    TF_ASSERT_OK(NodeDefBuilder("encode_op", "EncodePng")
                     .Input(FakeInput(DataTypeToEnum<T>::v()))
                     .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
    std::vector<T> samples;
    for (int i = 0; i < kBatch * kSamplesPerImage; ++i) {
      samples.push_back(static_cast<T>(i * 40503));  // 40503 is odd.
    }
    AddInputFromArray<T>(TensorShape({kBatch, kHeight, kWidth, kChannels}),
                         samples);

    TF_ASSERT_OK(RunOpKernel());

    const auto encoded = GetOutput(0)->flat<tstring>();
    ASSERT_EQ(encoded.size(), kBatch);
    for (int i = 0; i < kBatch; ++i) {
      SCOPED_TRACE(absl::StrCat("image ", i));
      png::DecodeContext decode;
      ASSERT_TRUE(png::CommonInitDecode(absl::string_view(encoded(i)),
                                        kChannels, channel_bits, &decode));
      ASSERT_EQ(static_cast<int>(decode.width), kWidth);
      ASSERT_EQ(static_cast<int>(decode.height), kHeight);
      std::vector<T> decoded(kSamplesPerImage);
      ASSERT_TRUE(png::CommonFinishDecode(
          absl::Span<uint8_t>(reinterpret_cast<uint8_t*>(decoded.data()),
                              decoded.size() * sizeof(T)),
          static_cast<int>(kWidth * kChannels * sizeof(T)), &decode));
      EXPECT_EQ(decoded,
                std::vector<T>(samples.begin() + i * kSamplesPerImage,
                               samples.begin() + (i + 1) * kSamplesPerImage));
    }
  }
};

TEST_F(EncodePngOpTest, EncodesEveryImageOfAUint16Batch) {
  ExpectBatchRoundTrips<uint16_t>(16);
}

TEST_F(EncodePngOpTest, EncodesEveryImageOfAUint8Batch) {
  ExpectBatchRoundTrips<uint8_t>(8);
}

}  // namespace
}  // namespace tensorflow
