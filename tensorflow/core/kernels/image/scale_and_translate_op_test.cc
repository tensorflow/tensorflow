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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "Eigen/Core"  // from @eigen_archive
#include "xla/tsl/lib/core/status_test_util.h"
#include "tensorflow/core/framework/allocator.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/kernels/image/sampling_kernels.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/kernels/ops_util.h"
#include "tensorflow/core/lib/random/philox_random.h"
#include "tensorflow/core/lib/random/random.h"
#include "tensorflow/core/lib/random/simple_philox.h"
#include "tensorflow/core/lib/strings/str_util.h"
#include "tensorflow/core/platform/bfloat16.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/public/session.h"

namespace tensorflow {
using Eigen::Vector2f;

class DynamicKernel {
 public:
  virtual ~DynamicKernel() = default;
  virtual float Value(const float x) const = 0;
  virtual float Radius() const = 0;
};

// Wraps a sampling kernel in a common interface.
template <typename KernelType>
class TypedDynamicKernel : public DynamicKernel {
 public:
  explicit TypedDynamicKernel(const KernelType& kernel) : kernel_(kernel) {}
  float Value(const float x) const override { return kernel_(x); }
  float Radius() const override { return kernel_.Radius(); }
  const KernelType kernel_;
};

template <typename KernelType>
std::unique_ptr<const DynamicKernel> CreateKernel(const KernelType& kernel) {
  return std::make_unique<TypedDynamicKernel<KernelType>>(kernel);
}

std::unique_ptr<const DynamicKernel> Create(
    functor::SamplingKernelType kernel_type) {
  switch (kernel_type) {
    case functor::Lanczos1Kernel:
      return CreateKernel(functor::CreateLanczos1Kernel());
    case functor::Lanczos3Kernel:
      return CreateKernel(functor::CreateLanczos3Kernel());
    case functor::Lanczos5Kernel:
      return CreateKernel(functor::CreateLanczos5Kernel());
    case functor::GaussianKernel:
      return CreateKernel(functor::CreateGaussianKernel());
    case functor::BoxKernel:
      return CreateKernel(functor::CreateBoxKernel());
    case functor::TriangleKernel:
      return CreateKernel(functor::CreateTriangleKernel());
    case functor::KeysCubicKernel:
      return CreateKernel(functor::CreateKeysCubicKernel());
    case functor::MitchellCubicKernel:
      return CreateKernel(functor::CreateMitchellCubicKernel());
    default:
      LOG(FATAL) << "Unknown kernel type.";
      return nullptr;
  }
}

template <typename T>
inline const T& Clamp(const T& low, const T& high, const T& value) {
  return std::min(high, std::max(low, value));
}

// Samples from the image at the passed batch at pixel location sample_f with a
// kernel scaled by scale.
void Sample(const DynamicKernel& kernel, const bool antialias,
            TTypes<float, 4>::Tensor images, const int batch,
            const Vector2f& scale, const Vector2f& sample_f, float* dest) {
  const Vector2f kernel_scale(antialias ? std::max(scale.x(), 1.0f) : 1.0,
                              antialias ? std::max(scale.y(), 1.0f) : 1.0);

  const int64_t in_height = images.dimension(1);
  const int64_t in_width = images.dimension(2);
  const int channels = images.dimension(3);
  const int64_t y_span_start = Clamp(
      static_cast<int64_t>(0), in_height - 1,
      static_cast<int64_t>(
          std::ceil(sample_f.y() - kernel.Radius() * kernel_scale.y() - 0.5f)));
  const int64_t y_span_end =
      Clamp(static_cast<int64_t>(0), in_height - 1,
            static_cast<int64_t>(std::floor(
                sample_f.y() + kernel.Radius() * kernel_scale.y() - 0.5f))) +
      1;
  const int64_t x_span_start = Clamp(
      static_cast<int64_t>(0), in_width - 1,
      static_cast<int64_t>(
          std::ceil(sample_f.x() - kernel.Radius() * kernel_scale.x() - 0.5f)));

  const int64_t x_span_end =
      Clamp(static_cast<int64_t>(0), in_width - 1,
            static_cast<int64_t>(std::floor(
                sample_f.x() + kernel.Radius() * kernel_scale.x() - 0.5f))) +
      1;

  std::fill(dest, dest + channels, 0.0f);
  if (sample_f.x() < 0.0f || sample_f.y() < 0.0f || sample_f.x() > in_width ||
      sample_f.y() > in_height) {
    return;
  }
  const Vector2f one_over_kernel_scale(1.0f / kernel_scale.x(),
                                       1.0f / kernel_scale.y());
  float total_weight = 0.0f;
  for (int64_t y = y_span_start; y < y_span_end; ++y) {
    float y_kernel_pos = static_cast<float>(y) + 0.5f - sample_f.y();
    float y_weight = kernel.Value(y_kernel_pos * one_over_kernel_scale.y());
    for (int64_t x = x_span_start; x < x_span_end; ++x) {
      float x_kernel_pos = static_cast<float>(x) + 0.5f - sample_f.x();
      float x_weight = kernel.Value(x_kernel_pos * one_over_kernel_scale.x());
      float kernel_weight = y_weight * x_weight;
      total_weight += kernel_weight;
      for (int c = 0; c < channels; ++c) {
        dest[c] += static_cast<float>(images(batch, y, x, c)) * kernel_weight;
      }
    }
  }
  if (std::abs(total_weight) >= 1000.0f * std::numeric_limits<float>::min()) {
    CHECK_NE(total_weight, 0.0f) << y_span_start << "," << y_span_end << " "
                                 << x_span_start << "," << x_span_end;
    for (int c = 0; c < channels; ++c) {
      dest[c] /= total_weight;
    }
  }
}

// This is the straight forward unoptimized implementation of ScaleAndTranslate
// We use this to confirm that the optimized version is almost identical. The
// only difference will be small floating point differences, since this version
// does not to separable passes in x and y dimensions.
void ScaleAndTranslateBaseline(const DynamicKernel& kernel,
                               const bool antialias,
                               TTypes<float, 4>::Tensor images,
                               const Vector2f& orig_scale,
                               const Vector2f& orig_translate,
                               TTypes<float, 4>::Tensor output) {
  const Vector2f scale(1.0f / orig_scale[0], 1.0f / orig_scale[1]);
  const Vector2f translate(-orig_translate[0] / orig_scale[0],
                           -orig_translate[1] / orig_scale[1]);

  const int batch = images.dimension(0);
  const int channels = images.dimension(3);

  ASSERT_EQ(batch, output.dimension(0));
  ASSERT_EQ(channels, output.dimension(3));

  const int64_t out_height = output.dimension(1);
  const int64_t out_width = output.dimension(2);
  const int64_t in_height = images.dimension(1);
  const int64_t in_width = images.dimension(2);

  for (int b = 0; b < batch; ++b) {
    for (int64_t y = 0; y < out_height; ++y) {
      const float out_y_f = static_cast<float>(y) + 0.5;
      const float in_y_f = out_y_f * scale.y() + translate.y();
      for (int64_t x = 0; x < out_width; ++x) {
        const float out_x_f = static_cast<float>(x) + 0.5;
        const float in_x_f = out_x_f * scale.x() + translate.x();
        if (in_x_f < 0.0f || in_y_f < 0.0f || in_x_f > in_width ||
            in_y_f > in_height) {
          std::fill(&output(b, y, x, 0), &output(b, y, x + 1, 0), 0.0f);
        } else {
          Sample(kernel, antialias, images, b, scale, Vector2f(in_x_f, in_y_f),
                 &output(b, y, x, 0));
        }
      }
    }
  }
}

class ScaleAndTranslateOpTest : public OpsTestBase {
 protected:
  void CreateOp(const std::string& kernel_type_str, const bool antialias,
                DataType input_type = DT_FLOAT) {
    TF_EXPECT_OK(NodeDefBuilder("scale_and_translate_op", "ScaleAndTranslate")
                     .Input(FakeInput(input_type))
                     .Input(FakeInput(DT_INT32))
                     .Input(FakeInput(DT_FLOAT))
                     .Input(FakeInput(DT_FLOAT))
                     .Attr("kernel_type", kernel_type_str)
                     .Attr("antialias", antialias)
                     .Finalize(node_def()));
    TF_EXPECT_OK(InitOp());
    kernel_type_ = functor::SamplingKernelTypeFromString(kernel_type_str);
    antialias_ = antialias;
  }

  template <typename T>
  void RunTypedMatchesBaseline(const std::string& kernel_type_str,
                               bool antialias, int batch_size, int in_height,
                               int in_width, int channels, int out_height,
                               int out_width, const Vector2f& scale,
                               const Vector2f& translate, double abs_tol) {
    SCOPED_TRACE(::testing::Message()
                 << "kernel=" << kernel_type_str << " antialias=" << antialias
                 << " in=" << in_height << "x" << in_width << "x" << channels
                 << " out=" << out_height << "x" << out_width);
    CreateOp(kernel_type_str, antialias, DataTypeToEnum<T>::v());
    inputs_.clear();

    const TensorShape in_shape({batch_size, in_height, in_width, channels});
    const int64_t num_elems = in_shape.num_elements();
    std::vector<T> typed_data(num_elems);
    Tensor float_input(allocator(), DT_FLOAT, in_shape);
    float* float_ptr = float_input.flat<float>().data();
    random::PhiloxRandom philox(12345);
    random::SimplePhilox rnd(&philox);
    for (int64_t i = 0; i < num_elems; ++i) {
      const int val = static_cast<int>(rnd.Uniform(256));
      typed_data[i] = static_cast<T>(val);
      float_ptr[i] = static_cast<float>(typed_data[i]);
    }
    AddInputFromArray<T>(in_shape, typed_data);
    AddInputFromArray<int32_t>(TensorShape({2}), {out_height, out_width});
    AddInputFromArray<float>(TensorShape({2}), {scale[1], scale[0]});
    AddInputFromArray<float>(TensorShape({2}), {translate[1], translate[0]});
    TF_ASSERT_OK(RunOpKernel());

    Tensor expected(allocator(), DT_FLOAT,
                    TensorShape({batch_size, out_height, out_width, channels}));
    std::unique_ptr<const DynamicKernel> kernel = Create(kernel_type_);
    ScaleAndTranslateBaseline(*kernel, antialias_,
                              float_input.tensor<float, 4>(), scale, translate,
                              expected.tensor<float, 4>());
    test::ExpectTensorNear<float>(expected, *GetOutput(0), abs_tol);
  }

  void SetCheckerboardImageInput(int batch_size, int num_row_squares,
                                 int num_col_squares, int square_size,
                                 int num_channels) {
    inputs_.clear();
    std::vector<float> data;
    const int64_t row_size = num_col_squares * square_size * num_channels;
    const int64_t image_size = num_row_squares * square_size * row_size;
    data.resize(batch_size * image_size);
    random::PhiloxRandom philox(42);
    random::SimplePhilox rnd(&philox);
    std::vector<float> col(num_channels);
    for (int b = 0; b < batch_size; ++b) {
      for (int y = 0; y < num_row_squares; ++y) {
        for (int x = 0; x < num_col_squares; ++x) {
          for (int n = 0; n < num_channels; ++n) {
            col[n] = rnd.RandFloat();
          }
          for (int r = y * square_size; r < (y + 1) * square_size; ++r) {
            auto it = data.begin() + b * image_size + r * row_size +
                      x * square_size * num_channels;
            for (int n = 0; n < square_size; ++n) {
              for (int chan = 0; chan < num_channels; ++chan, ++it) {
                *it = col[chan] * 255.0;
              }
            }
          }
        }
      }
    }
    AddInputFromArray<float>(
        TensorShape({batch_size, num_row_squares * square_size,
                     num_col_squares * square_size, num_channels}),
        data);
  }

  void RunTest(int output_image_height, int output_image_width,
               const Vector2f& scale, const Vector2f& translate) {
    AddInputFromArray<int32_t>(TensorShape({2}),
                               {output_image_height, output_image_width});
    AddInputFromArray<float>(TensorShape({2}), {scale[1], scale[0]});
    AddInputFromArray<float>(TensorShape({2}), {translate[1], translate[0]});
    absl::Status s = RunOpKernel();
    const int batch_size = GetOutput(0)->dim_size(0);
    const int channels = GetOutput(0)->dim_size(3);
    Tensor expected(allocator(), DT_FLOAT,
                    TensorShape({batch_size, output_image_height,
                                 output_image_width, channels}));

    std::unique_ptr<const DynamicKernel> kernel = Create(kernel_type_);
    ScaleAndTranslateBaseline(*kernel, antialias_,
                              mutable_input(0)->tensor<float, 4>(), scale,
                              translate, expected.tensor<float, 4>());
    constexpr double kAbs = 1e-2f;
    test::ExpectTensorNear<float>(expected, *GetOutput(0), kAbs);
  }

  functor::SamplingKernelType kernel_type_;
  bool antialias_;
};

TEST_F(ScaleAndTranslateOpTest, IdentityTest) {
  CreateOp("lanczos3", true);
  constexpr int64_t kBatchSize = 2;
  constexpr int64_t kNumRowSquares = 16;
  constexpr int64_t kNumColSquares = 13;
  constexpr int64_t kSquareSize = 12;
  constexpr int64_t kNumChannels = 3;
  SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                            kSquareSize, kNumChannels);
  constexpr int kOutputImageHeight = kNumRowSquares * kSquareSize;
  constexpr int kOutputImageWidth = kNumColSquares * kSquareSize;
  const Vector2f kScale(1.0f, 1.0f);
  const Vector2f kTranslate(0.0f, 0.0f);
  RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
}

TEST_F(ScaleAndTranslateOpTest, UpsampleTest) {
  CreateOp("lanczos3", true);
  constexpr int64_t kBatchSize = 2;
  constexpr int64_t kNumRowSquares = 16;
  constexpr int64_t kNumColSquares = 13;
  constexpr int64_t kSquareSize = 12;
  constexpr int64_t kNumChannels = 3;
  SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                            kSquareSize, kNumChannels);
  constexpr int kOutputImageHeight = kNumRowSquares * kSquareSize * 2;
  constexpr int kOutputImageWidth = kNumColSquares * kSquareSize * 2;
  const Vector2f kScale(2.0f, 2.0f);
  const Vector2f kTranslate(0.0f, 0.0f);
  RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
}

TEST_F(ScaleAndTranslateOpTest, DownsampleTest) {
  CreateOp("lanczos3", true);
  constexpr int64_t kBatchSize = 2;
  constexpr int64_t kNumRowSquares = 16;
  constexpr int64_t kNumColSquares = 13;
  constexpr int64_t kSquareSize = 12;
  constexpr int64_t kNumChannels = 3;
  SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                            kSquareSize, kNumChannels);
  constexpr int kOutputImageHeight = kNumRowSquares * kSquareSize / 2;
  constexpr int kOutputImageWidth = kNumColSquares * kSquareSize / 2;
  const Vector2f kScale(0.5f, 0.5f);
  const Vector2f kTranslate(0.0f, 0.0f);
  RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
}

TEST_F(ScaleAndTranslateOpTest, AntiAliasedDownsampleToASinglePixelTest) {
  CreateOp("lanczos3", true);
  constexpr int64_t kBatchSize = 2;
  constexpr int64_t kNumRowSquares = 16;
  constexpr int64_t kNumColSquares = 13;
  constexpr int64_t kSquareSize = 12;
  constexpr int64_t kNumChannels = 3;
  SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                            kSquareSize, kNumChannels);
  constexpr int kOutputImageHeight = 1;
  constexpr int kOutputImageWidth = 1;
  const Vector2f kScale(1.0f / (kNumRowSquares * kSquareSize),
                        1.0f / (kNumColSquares * kSquareSize));
  const Vector2f kTranslate(0.0f, 0.0f);
  RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
}

TEST_F(ScaleAndTranslateOpTest, NonAntiAliasedDownsampleToASinglePixelTest) {
  CreateOp("lanczos3", false);
  constexpr int64_t kBatchSize = 2;
  constexpr int64_t kNumRowSquares = 16;
  constexpr int64_t kNumColSquares = 13;
  constexpr int64_t kSquareSize = 12;
  constexpr int64_t kNumChannels = 3;
  SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                            kSquareSize, kNumChannels);
  constexpr int kOutputImageHeight = 1;
  constexpr int kOutputImageWidth = 1;
  const Vector2f kScale(1.0f / (kNumRowSquares * kSquareSize),
                        1.0f / (kNumColSquares * kSquareSize));
  const Vector2f kTranslate(0.0f, 0.0f);
  RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
}

TEST_F(ScaleAndTranslateOpTest, UsampleFromASinglePixelTest) {
  CreateOp("lanczos3", true);
  constexpr int64_t kBatchSize = 2;
  constexpr int64_t kNumRowSquares = 1;
  constexpr int64_t kNumColSquares = 1;
  constexpr int64_t kSquareSize = 1;
  constexpr int64_t kNumChannels = 3;
  SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                            kSquareSize, kNumChannels);
  constexpr int kOutputImageHeight = 10;
  constexpr int kOutputImageWidth = 17;
  const Vector2f kScale(17.0f, 10.0f);
  const Vector2f kTranslate(0.0f, 0.0f);
  RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
}

TEST_F(ScaleAndTranslateOpTest, NonAntialiasedUsampleFromASinglePixelTest) {
  CreateOp("lanczos3", false);
  constexpr int64_t kBatchSize = 2;
  constexpr int64_t kNumRowSquares = 1;
  constexpr int64_t kNumColSquares = 1;
  constexpr int64_t kSquareSize = 1;
  constexpr int64_t kNumChannels = 3;
  SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                            kSquareSize, kNumChannels);
  constexpr int kOutputImageHeight = 10;
  constexpr int kOutputImageWidth = 17;
  const Vector2f kScale(17.0f, 10.0f);
  const Vector2f kTranslate(0.0f, 0.0f);
  // Anti-aliasing shouldn't have any effect here, verify by comparing with the
  // ground truth with anti-aliasing turned on.
  antialias_ = true;
  RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
}

TEST_F(ScaleAndTranslateOpTest, AntialiasedScaleAndTranslationTest) {
  CreateOp("lanczos3", true);
  constexpr int64_t kBatchSize = 2;
  constexpr int64_t kNumRowSquares = 11;
  constexpr int64_t kNumColSquares = 7;
  constexpr int64_t kSquareSize = 5;
  constexpr int64_t kNumChannels = 3;
  SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                            kSquareSize, kNumChannels);
  constexpr int kOutputImageHeight = 49;
  constexpr int kOutputImageWidth = 51;
  const Vector2f kScale(1.25f, 0.6f);
  const Vector2f kTranslate(4.1f, -3.1f);
  RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
}

TEST_F(ScaleAndTranslateOpTest, NonAntialiasedScaleAndTranslationTest) {
  CreateOp("lanczos3", false);
  constexpr int64_t kBatchSize = 2;
  constexpr int64_t kNumRowSquares = 11;
  constexpr int64_t kNumColSquares = 7;
  constexpr int64_t kSquareSize = 5;
  constexpr int64_t kNumChannels = 3;
  SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                            kSquareSize, kNumChannels);
  constexpr int kOutputImageHeight = 49;
  constexpr int kOutputImageWidth = 51;
  const Vector2f kScale(1.25f, 0.6f);
  const Vector2f kTranslate(4.1f, -3.1f);
  RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
}

TEST_F(ScaleAndTranslateOpTest, TestKernelTypes) {
  const std::vector<std::string> kKernelTypes = {
      "lanczos1", "lanczos3",  "lanczos5",     "box",
      "triangle", "keyscubic", "mitchellcubic"};
  for (const std::string& kernel_type : kKernelTypes) {
    CreateOp(kernel_type, true);
    constexpr int64_t kBatchSize = 2;
    constexpr int64_t kNumRowSquares = 10;
    constexpr int64_t kNumColSquares = 11;
    constexpr int64_t kSquareSize = 1;
    constexpr int64_t kNumChannels = 3;
    SetCheckerboardImageInput(kBatchSize, kNumRowSquares, kNumColSquares,
                              kSquareSize, kNumChannels);
    constexpr int kOutputImageHeight = 9;
    constexpr int kOutputImageWidth = 11;
    const Vector2f kScale(1.9f, 1.9f);
    const Vector2f kTranslate(0.3f, 2.1f);
    RunTest(kOutputImageHeight, kOutputImageWidth, kScale, kTranslate);
  }
}

struct ReferenceSpans {
  int span_size = 0;
  std::vector<int32_t> starts;
  std::vector<float> weights;
};

template <typename Kernel>
ReferenceSpans ComputeReferenceSpans(const Kernel& kernel, int64_t output_size,
                                     int64_t input_size, float scale,
                                     float translate, bool antialias) {
  const float inv_scale = 1.0 / scale;
  const float inv_translate = -inv_scale * translate;
  const float kernel_scale = antialias ? std::max(inv_scale, 1.0f) : 1.0f;
  ReferenceSpans spans;
  spans.span_size = std::min(
      2 * static_cast<int>(std::ceil(kernel.Radius() * kernel_scale)) + 1,
      static_cast<int>(input_size));
  spans.starts.assign(output_size, 0);
  spans.weights.assign(static_cast<size_t>(spans.span_size) * output_size,
                       0.0f);
  const float one_over_kernel_scale = 1.0f / kernel_scale;
  std::vector<float> temp_weights;
  for (int x = 0; x < output_size; ++x) {
    const float sample_f = (x + 0.5f) * inv_scale + inv_translate;
    if (sample_f < 0 || sample_f > input_size) {
      continue;
    }
    const int64_t span_start = std::clamp<int64_t>(
        std::ceil(sample_f - kernel.Radius() * kernel_scale - 0.5f), 0,
        input_size - 1);
    const int64_t span_end =
        std::clamp<int64_t>(
            std::floor(sample_f + kernel.Radius() * kernel_scale - 0.5f), 0,
            input_size - 1) +
        1;
    float total_weight_sum = 0.0f;
    temp_weights.clear();
    for (int src = span_start; src < span_end; ++src) {
      const float kernel_pos = static_cast<float>(src) + 0.5f - sample_f;
      const float w = kernel(std::abs(kernel_pos * one_over_kernel_scale));
      total_weight_sum += w;
      temp_weights.push_back(w);
    }
    if (std::abs(total_weight_sum) >=
        1000.0f * std::numeric_limits<float>::min()) {
      const float inv_sum = 1.0f / total_weight_sum;
      int out_idx = spans.span_size * x;
      for (float w : temp_weights) {
        spans.weights[out_idx++] = w * inv_sum;
      }
    }
    spans.starts[x] = static_cast<int32_t>(span_start);
  }
  return spans;
}

template <typename T, typename Kernel>
std::vector<float> RunScalarSeparableReference(
    const Kernel& kernel, bool antialias, int batch_size, int64_t in_h,
    int64_t in_w, int channels, int64_t out_h, int64_t out_w,
    const Vector2f& scale, const Vector2f& translate,
    const std::vector<T>& input) {
  const ReferenceSpans row_spans = ComputeReferenceSpans(
      kernel, out_h, in_h, scale[1], translate[1], antialias);
  const ReferenceSpans col_spans = ComputeReferenceSpans(
      kernel, out_w, in_w, scale[0], translate[0], antialias);
  const int64_t in_row_size = in_w * channels;
  const int64_t out_row_size = out_w * channels;
  std::vector<float> intermediate(out_h * in_row_size);
  std::vector<float> output(batch_size * out_h * out_row_size);
  for (int b = 0; b < batch_size; ++b) {
    const T* in_batch = input.data() + b * in_h * in_row_size;
    float* out_batch = output.data() + b * out_h * out_row_size;
    for (int64_t y = 0; y < out_h; ++y) {
      float* inter_row = intermediate.data() + y * in_row_size;
      std::fill(inter_row, inter_row + in_row_size, 0.0f);
      const int start = row_spans.starts[y];
      const int real_span =
          std::min(start + row_spans.span_size, static_cast<int>(in_h)) - start;
      for (int k = 0; k < real_span; ++k) {
        const float w = row_spans.weights[y * row_spans.span_size + k];
        const T* src_row = in_batch + (start + k) * in_row_size;
        for (int64_t i = 0; i < in_row_size; ++i) {
          inter_row[i] += w * static_cast<float>(src_row[i]);
        }
      }
    }
    for (int64_t y = 0; y < out_h; ++y) {
      const float* inter_row = intermediate.data() + y * in_row_size;
      float* out_pix = out_batch + y * out_row_size;
      for (int64_t x = 0; x < out_w; ++x, out_pix += channels) {
        const int start = col_spans.starts[x];
        const int real_span =
            std::min(start + col_spans.span_size, static_cast<int>(in_w)) -
            start;
        for (int c = 0; c < channels; ++c) {
          out_pix[c] = 0.0f;
        }
        for (int k = 0; k < real_span; ++k) {
          const float w = col_spans.weights[x * col_spans.span_size + k];
          const float* src_pix = inter_row + (start + k) * channels;
          for (int c = 0; c < channels; ++c) {
            out_pix[c] += w * src_pix[c];
          }
        }
      }
    }
  }
  return output;
}

TEST_F(ScaleAndTranslateOpTest, BitExactMatchesSeparableScalarReference) {
  struct BitExactCase {
    std::string kernel;
    bool antialias;
    int batch_size;
    int in_h;
    int in_w;
    int out_h;
    int out_w;
    int channels;
    Vector2f scale;
    Vector2f translate;
  };
  const std::vector<BitExactCase> cases = {
      {"triangle", true, 2, 13, 15, 4, 7, 3, Vector2f(0.5f, 0.35f),
       Vector2f(0.25f, -0.35f)},
      {"triangle", true, 2, 17, 19, 5, 9, 3, Vector2f(0.6f, 0.4f),
       Vector2f(-0.2f, 0.3f)},
      {"triangle", false, 2, 16, 14, 9, 11, 3, Vector2f(1.2f, 0.8f),
       Vector2f(0.0f, 0.0f)},
      {"lanczos3", true, 2, 23, 21, 8, 9, 3, Vector2f(0.5f, 0.45f),
       Vector2f(0.4f, -0.5f)},
      {"lanczos3", true, 2, 19, 17, 9, 7, 4, Vector2f(0.55f, 0.5f),
       Vector2f(0.1f, 0.2f)},
      {"triangle", true, 2, 15, 13, 9, 7, 4, Vector2f(0.75f, 0.65f),
       Vector2f(-0.3f, 0.4f)},
      {"lanczos3", false, 2, 13, 15, 9, 11, 1, Vector2f(0.8f, 0.7f),
       Vector2f(0.0f, 0.0f)},
  };
  for (const BitExactCase& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "kernel=" << c.kernel << " aa=" << c.antialias
                 << " batch=" << c.batch_size << " ch=" << c.channels
                 << " out=" << c.out_h << "x" << c.out_w);
    const TensorShape in_shape({c.batch_size, c.in_h, c.in_w, c.channels});
    random::PhiloxRandom philox(9876);
    random::SimplePhilox rnd(&philox);

    // Float input (including negative values and -0.0f).
    std::vector<float> f_in(in_shape.num_elements());
    for (size_t i = 0; i < f_in.size(); ++i) {
      f_in[i] = (i % 17 == 0) ? -0.0f : (rnd.RandFloat() * 20.0f - 10.0f);
    }
    CreateOp(c.kernel, c.antialias, DT_FLOAT);
    inputs_.clear();
    AddInputFromArray<float>(in_shape, f_in);
    AddInputFromArray<int32_t>(TensorShape({2}), {c.out_h, c.out_w});
    AddInputFromArray<float>(TensorShape({2}), {c.scale[1], c.scale[0]});
    AddInputFromArray<float>(TensorShape({2}),
                             {c.translate[1], c.translate[0]});
    TF_ASSERT_OK(RunOpKernel());
    const std::vector<float> f_expected =
        c.kernel == "triangle"
            ? RunScalarSeparableReference(functor::CreateTriangleKernel(),
                                          c.antialias, c.batch_size, c.in_h,
                                          c.in_w, c.channels, c.out_h, c.out_w,
                                          c.scale, c.translate, f_in)
            : RunScalarSeparableReference(functor::CreateLanczos3Kernel(),
                                          c.antialias, c.batch_size, c.in_h,
                                          c.in_w, c.channels, c.out_h, c.out_w,
                                          c.scale, c.translate, f_in);
    ASSERT_EQ(GetOutput(0)->NumElements(),
              static_cast<int64_t>(f_expected.size()));
    ASSERT_EQ(std::memcmp(GetOutput(0)->flat<float>().data(), f_expected.data(),
                          f_expected.size() * sizeof(float)),
              0);

    // Uint8 input.
    std::vector<uint8_t> u8_in(in_shape.num_elements());
    for (uint8_t& v : u8_in) {
      v = static_cast<uint8_t>(rnd.Uniform(256));
    }
    CreateOp(c.kernel, c.antialias, DT_UINT8);
    inputs_.clear();
    AddInputFromArray<uint8_t>(in_shape, u8_in);
    AddInputFromArray<int32_t>(TensorShape({2}), {c.out_h, c.out_w});
    AddInputFromArray<float>(TensorShape({2}), {c.scale[1], c.scale[0]});
    AddInputFromArray<float>(TensorShape({2}),
                             {c.translate[1], c.translate[0]});
    TF_ASSERT_OK(RunOpKernel());
    const std::vector<float> u8_expected =
        c.kernel == "triangle"
            ? RunScalarSeparableReference(functor::CreateTriangleKernel(),
                                          c.antialias, c.batch_size, c.in_h,
                                          c.in_w, c.channels, c.out_h, c.out_w,
                                          c.scale, c.translate, u8_in)
            : RunScalarSeparableReference(functor::CreateLanczos3Kernel(),
                                          c.antialias, c.batch_size, c.in_h,
                                          c.in_w, c.channels, c.out_h, c.out_w,
                                          c.scale, c.translate, u8_in);
    ASSERT_EQ(
        std::memcmp(GetOutput(0)->flat<float>().data(), u8_expected.data(),
                    u8_expected.size() * sizeof(float)),
        0);
  }
}

TEST_F(ScaleAndTranslateOpTest, ChannelsAndSmallBoundaryShapes) {
  for (const int channels : {1, 2, 3, 4, 5, 7}) {
    const int batch_size = channels == 3 ? 2 : 1;
    for (const int out_h : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17}) {
      for (const int out_w : {1, 2, 5}) {
        const int in_h = 11;
        const int in_w = 13;
        const Vector2f scale(static_cast<float>(out_w) / in_w,
                             static_cast<float>(out_h) / in_h);
        RunTypedMatchesBaseline<float>("triangle", /*antialias=*/true,
                                       batch_size, in_h, in_w, channels, out_h,
                                       out_w, scale, Vector2f(0.25f, -0.35f),
                                       /*abs_tol=*/1e-2);
      }
    }
  }
}

TEST_F(ScaleAndTranslateOpTest, VaryingSpanSizesExerciseAllTapPaths) {
  // Exercises span_size values 1, 2, 3, 4, 5, 6, 7, 8, and 13 across float and
  // uint8 inputs so every 1/2/3/4-tap AddScaledVectors path and tail rows in
  // gather_4_rows are verified.
  struct SpanCase {
    std::string kernel;
    int in_h;
    int in_w;
    int out_h;
    int out_w;
    float scale;
  };
  const std::vector<SpanCase> cases = {
      {"lanczos5", 1, 1, 5, 5, 1.0f},    // span_size = 1
      {"lanczos5", 2, 2, 6, 6, 1.0f},    // span_size = 2
      {"triangle", 20, 20, 9, 7, 1.0f},  // span_size = 3
      {"lanczos5", 4, 4, 7, 5, 1.0f},    // span_size = 4
      {"triangle", 20, 20, 9, 7, 0.5f},  // span_size = 5
      {"lanczos5", 6, 6, 9, 7, 1.0f},    // span_size = 6
      {"lanczos3", 20, 20, 9, 7, 1.0f},  // span_size = 7
      {"lanczos5", 8, 8, 9, 7, 1.0f},    // span_size = 8
      {"lanczos3", 20, 20, 9, 7, 0.5f},  // span_size = 13
  };
  for (const SpanCase& c : cases) {
    for (const int channels : {3, 4}) {
      RunTypedMatchesBaseline<float>(
          c.kernel, /*antialias=*/true,
          /*batch_size=*/1, c.in_h, c.in_w, channels, c.out_h, c.out_w,
          Vector2f(c.scale, c.scale), Vector2f(0.0f, 0.0f), /*abs_tol=*/1e-2);
      RunTypedMatchesBaseline<uint8_t>(
          c.kernel, /*antialias=*/true, /*batch_size=*/1, c.in_h, c.in_w,
          channels, c.out_h, c.out_w, Vector2f(c.scale, c.scale),
          Vector2f(0.0f, 0.0f), /*abs_tol=*/1e-2);
    }
  }
}

TEST_F(ScaleAndTranslateOpTest, OutOfBoundsTranslationProducesZeros) {
  for (const int channels : {3, 4}) {
    for (const Vector2f& translate :
         {Vector2f(100.0f, 100.0f), Vector2f(-100.0f, -100.0f),
          Vector2f(3.5f, -2.5f)}) {
      RunTypedMatchesBaseline<float>("lanczos3", /*antialias=*/true,
                                     /*batch_size=*/1, /*in_height=*/10,
                                     /*in_width=*/10, channels,
                                     /*out_height=*/9, /*out_width=*/7,
                                     Vector2f(1.0f, 1.0f), translate,
                                     /*abs_tol=*/1e-2);
      RunTypedMatchesBaseline<uint8_t>("triangle", /*antialias=*/true,
                                       /*batch_size=*/1, /*in_height=*/10,
                                       /*in_width=*/10, channels,
                                       /*out_height=*/9, /*out_width=*/7,
                                       Vector2f(1.0f, 1.0f), translate,
                                       /*abs_tol=*/1e-2);
    }
  }
}

TEST_F(ScaleAndTranslateOpTest, NonFloatInputTypesMatchBaseline) {
  const Vector2f scale(0.7f, 0.8f);
  const Vector2f translate(0.5f, -0.5f);
  for (const int channels : {3, 4}) {
    RunTypedMatchesBaseline<int32_t>("triangle", true, 1, 13, 15, channels, 9,
                                     11, scale, translate, 1e-2);
    RunTypedMatchesBaseline<double>("lanczos3", true, 1, 13, 15, channels, 9,
                                    11, scale, translate, 1e-2);
    RunTypedMatchesBaseline<Eigen::half>("triangle", true, 1, 13, 15, channels,
                                         9, 11, scale, translate, 5e-2);
    RunTypedMatchesBaseline<bfloat16>("triangle", true, 1, 13, 15, channels, 9,
                                      11, scale, translate, 1e-1);
  }
}

TEST_F(ScaleAndTranslateOpTest, GradAdjointMatchesBaseline) {
  for (const int channels : {3, 4}) {
    // Adjoint check: <ScaleAndTranslate(x), dy> == <x, Grad(dy, x)>.
    const int in_h = 9;
    const int in_w = 7;
    const int out_h = 6;
    const int out_w = 5;
    const Vector2f scale(0.75f, 0.65f);
    const Vector2f translate(0.4f, -0.3f);

    random::PhiloxRandom philox(777);
    random::SimplePhilox rnd(&philox);
    std::vector<float> x_data(in_h * in_w * channels);
    std::vector<float> dy_data(out_h * out_w * channels);
    for (float& v : x_data) v = rnd.RandFloat() * 10.0f - 5.0f;
    for (float& v : dy_data) v = rnd.RandFloat() * 10.0f - 5.0f;

    CreateOp("lanczos3", /*antialias=*/true, DT_FLOAT);
    inputs_.clear();
    AddInputFromArray<float>(TensorShape({1, in_h, in_w, channels}), x_data);
    AddInputFromArray<int32_t>(TensorShape({2}), {out_h, out_w});
    AddInputFromArray<float>(TensorShape({2}), {scale[1], scale[0]});
    AddInputFromArray<float>(TensorShape({2}), {translate[1], translate[0]});
    TF_ASSERT_OK(RunOpKernel());

    const auto y_flat = GetOutput(0)->flat<float>();
    double forward_dot = 0.0;
    for (int i = 0; i < y_flat.size(); ++i) {
      forward_dot += static_cast<double>(y_flat(i)) * dy_data[i];
    }

    TF_ASSERT_OK(
        NodeDefBuilder("scale_and_translate_grad_op", "ScaleAndTranslateGrad")
            .Input(FakeInput(DT_FLOAT))
            .Input(FakeInput(DT_FLOAT))
            .Input(FakeInput(DT_FLOAT))
            .Input(FakeInput(DT_FLOAT))
            .Attr("kernel_type", "lanczos3")
            .Attr("antialias", true)
            .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
    inputs_.clear();
    AddInputFromArray<float>(TensorShape({1, out_h, out_w, channels}), dy_data);
    AddInputFromArray<float>(TensorShape({1, in_h, in_w, channels}), x_data);
    AddInputFromArray<float>(TensorShape({2}), {scale[1], scale[0]});
    AddInputFromArray<float>(TensorShape({2}), {translate[1], translate[0]});
    TF_ASSERT_OK(RunOpKernel());

    const auto dx_flat = GetOutput(0)->flat<float>();
    double backward_dot = 0.0;
    for (int i = 0; i < dx_flat.size(); ++i) {
      backward_dot += static_cast<double>(dx_flat(i)) * x_data[i];
    }
    EXPECT_NEAR(forward_dot, backward_dot, 1e-2) << "channels=" << channels;
  }
}

TEST_F(ScaleAndTranslateOpTest, GradZeroSpanProducesZeros) {
  TF_ASSERT_OK(
      NodeDefBuilder("scale_and_translate_grad_op", "ScaleAndTranslateGrad")
          .Input(FakeInput(DT_FLOAT))
          .Input(FakeInput(DT_FLOAT))
          .Input(FakeInput(DT_FLOAT))
          .Input(FakeInput(DT_FLOAT))
          .Attr("kernel_type", "lanczos3")
          .Attr("antialias", true)
          .Finalize(node_def()));
  TF_ASSERT_OK(InitOp());
  const int out_h = 6;
  const int out_w = 5;
  for (const int channels : {3, 4}) {
    random::PhiloxRandom philox(777);
    random::SimplePhilox rnd(&philox);
    std::vector<float> dy_data(out_h * out_w * channels);
    for (float& v : dy_data) v = rnd.RandFloat() * 10.0f - 5.0f;
    for (const int zero_h : {3, 9}) {
      for (const int zero_w : {1, 7}) {
        SCOPED_TRACE(::testing::Message()
                     << "zero_span ch=" << channels << " h=" << zero_h
                     << " w=" << zero_w);
        inputs_.clear();
        std::vector<float> orig_data(zero_h * zero_w * channels, 1.0f);
        AddInputFromArray<float>(TensorShape({1, out_h, out_w, channels}),
                                 dy_data);
        AddInputFromArray<float>(TensorShape({1, zero_h, zero_w, channels}),
                                 orig_data);
        AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
        AddInputFromArray<float>(TensorShape({2}), {1000.0f, 1000.0f});
        TF_ASSERT_OK(RunOpKernel());
        Tensor expected_zeros(allocator(), DT_FLOAT,
                              TensorShape({1, zero_h, zero_w, channels}));
        expected_zeros.flat<float>().setZero();
        test::ExpectTensorEqual<float>(expected_zeros, *GetOutput(0));
      }
    }
  }
}

TEST_F(ScaleAndTranslateOpTest, NegativeZeroSignBitParity) {
  for (const std::string& kernel : {"triangle", "lanczos3"}) {
    for (const int channels : {1, 3, 4}) {
      for (const bool out_of_bounds : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << "kernel=" << kernel << " ch=" << channels
                     << " oob=" << out_of_bounds);
        CreateOp(kernel, /*antialias=*/true, DT_FLOAT);
        inputs_.clear();
        const int in_h = 8;
        const int in_w = 8;
        const int out_h = 9;
        const int out_w = 7;
        const float fill_val = out_of_bounds ? -3.5f : -0.0f;
        const std::vector<float> input_data(in_h * in_w * channels, fill_val);
        AddInputFromArray<float>(TensorShape({1, in_h, in_w, channels}),
                                 input_data);
        AddInputFromArray<int32_t>(TensorShape({2}), {out_h, out_w});
        AddInputFromArray<float>(TensorShape({2}), {0.75f, 0.75f});
        const float trans = out_of_bounds ? 100.0f : 0.0f;
        AddInputFromArray<float>(TensorShape({2}), {trans, trans});
        TF_ASSERT_OK(RunOpKernel());

        const auto out_flat = GetOutput(0)->flat<float>();
        for (int64_t i = 0; i < out_flat.size(); ++i) {
          ASSERT_EQ(out_flat(i), 0.0f) << "index=" << i;
          ASSERT_FALSE(std::signbit(out_flat(i))) << "index=" << i;
        }
      }
    }
  }
}

}  // namespace tensorflow
