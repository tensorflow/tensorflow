/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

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
// Unit test for TFLite FULLY_CONNECTED op.

#include "tensorflow/lite/kernels/fully_connected.h"

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/core/interpreter.h"
#include "tensorflow/lite/kernels/test_util.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/string_type.h"
#include "tensorflow/lite/types/half.h"

namespace tflite {
namespace ops {
namespace builtin {
namespace fully_connected {
TfLiteStatus ValidateInt16FilterInt16Indexing(TfLiteContext* context,
                                              const RuntimeShape& filter_shape,
                                              const RuntimeShape& output_shape);
}  // namespace fully_connected
}  // namespace builtin
}  // namespace ops

namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

static float fully_connected_input[] = {
    0.503691, 0.196961, 0.521017, 0.554248, 0.288678, 0.792476, 0.561653,
    0.462230, 0.650736, 0.163132, 0.029658, 0.411544, 0.470539, 0.572390,
    0.538755, 0.212030, 0.264309, 0.193908, 0.777480, 0.745661, 0.423314,
    0.470804, 0.175501, 0.492225, 0.192743, 0.540183, 0.372514, 0.446550,
    0.498173, 0.126472, 0.132706, 0.001864, 0.323433, 0.653723, 0.556112,
    0.612111, 0.446199, 0.117765, 0.074341, 0.096935, 0.280897, 0.103999,
    0.508479, 0.751437, 0.676389, 0.047234, 0.963467, 0.940698, 0.241142,
    0.740947, 0.686359, 0.664456, 0.211751, 0.861860, 0.156681, 0.404494,
    0.402043, 0.529195, 0.851044, 0.900216, 0.655667, 0.983750, 0.902081,
    0.979100, 0.637473, 0.458193, 0.591211, 0.083671, 0.575958, 0.665552,
    0.180606, 0.856856, 0.769551, 0.689086, 0.608293, 0.445940, 0.736320,
    0.571760, 0.386637, 0.977461, 0.312707, 0.072996, 0.641918, 0.524458,
    0.934856, 0.798598, 0.928951, 0.336899, 0.327793, 0.779995, 0.237115,
    0.983460, 0.763746, 0.139196, 0.962560, 0.401218, 0.597389, 0.553771,
    0.484890, 0.173347, 0.219322, 0.665496, 0.030203, 0.988873, 0.354582,
    0.638496, 0.434813, 0.090902, 0.210256, 0.821450, 0.068363, 0.522962,
    0.894446, 0.710280, 0.047420, 0.829302, 0.508879, 0.976371, 0.166202,
    0.836672, 0.756367, 0.403317, 0.820132, 0.520112, 0.542513, 0.782691,
    0.921330, 0.139902};

static float fully_connected_golden_output[] = {
    0,        0.0732134,   0,        0,          0,         0.280859,
    0,        0.128927,    0,        0.0777251,  0,         0.270268,
    0.271435, 0.0173503,   0.335465, 0.235562,

    0,        0.0745866,   0,        0.051611,   0,         0.253876,
    0,        0.0814873,   0,        0.104104,   0,         0.248529,
    0.264194, 0,           0.302973, 0.166252,

    0,        0.0170409,   0,        0.0509851,  0,         0.212834,
    0,        0.0208326,   0,        0.129932,   0.203978,  0.103428,
    0.298051, 0,           0.332233, 0.00445903,

    0,        0.125246,    0,        0.0735336,  0,         0.0910256,
    0,        0,           0,        0.18933,    0.378111,  0.0712443,
    0.277298, 0.0123414,   0.267454, 0,

    0,        0.14687,     0,        0.155495,   0.0300215, 0.147256,
    0,        0,           0,        0.156412,   0.434914,  0.0461529,
    0.246508, 0,           0.363138, 0,

    0,        0,           0,        0.0212949,  0,         0.301708,
    0,        0.35497,     0,        0.406223,   0.0260211, 0.049195,
    0.197161, 0,           0.37316,  0,

    0,        0.221783,    0,        0,          0.0116515, 0.281945,
    0,        0,           0,        0,          0.285626,  0.181773,
    0.296401, 0.170452,    0.367135, 0.142597,

    0,        0,           0,        0,          0,         0.418886,
    0,        0.291063,    0,        0.227541,   0.0424759, 0.27589,
    0.398286, 0.177146,    0.40359,  0.121452,

    0,        0.0834884,   0,        0,          0,         0.287441,
    0,        0.0046838,   0,        0.0122087,  0,         0.217376,
    0.140183, 0.0948412,   0.436677, 0.0589876,

    0,        0.0289969,   0,        0.0921397,  0,         0.396802,
    0,        0.0126157,   0,        0.0968433,  0,         0.172271,
    0.173295, 0.0664741,   0.53645,  0.00915603,

    0,        0,           0,        0,          0,         0.147942,
    0,        0.263795,    0,        0.39782,    0,         0.382435,
    0.561072, 0.0579847,   0.145712, 0.13508,

    0,        0,           0,        0.16382,    0,         0.322294,
    0,        0.163798,    0,        0.405211,   0.367953,  0.076852,
    0.342473, 0.0834118,   0.377537, 0,

    0,        0.206,       0,        0,          0,         0.375769,
    0,        0,           0,        0,          0,         0.125165,
    0,        0.105591,    0.52055,  0.0536445,

    0,        0.259261,    0,        0,          0,         0.247707,
    0,        0,           0,        0,          0,         0.215862,
    0.149153, 0.224678,    0.359519, 0.129419,

    0,        0.17611,     0,        0.280895,   0,         0.576484,
    0,        0.000418848, 0,        0,          0,         0.151112,
    0.211902, 0,           0.566341, 0.106305,

    0,        0.0246284,   0,        0,          0,         0.196267,
    0,        0.0248624,   0,        0.265635,   0,         0.436199,
    0.408079, 0.134514,    0.328489, 0.411368};

class BaseFullyConnectedOpModel : public SingleOpModel {
 public:
  // TODO(ahentz): test different activation types too.
  BaseFullyConnectedOpModel(
      TfLiteRegistration* registration, int units, int batches,
      const TensorData& input, const TensorData& output = {TensorType_FLOAT32},
      const TensorType& bias_type = TensorType_FLOAT32,
      bool keep_num_dims = false, bool bias_tensor_optional = false,
      ActivationFunctionType activation_func = ActivationFunctionType_RELU,
      FullyConnectedOptionsWeightsFormat weights_format =
          FullyConnectedOptionsWeightsFormat_DEFAULT,
      int input_size = -1, bool weights_per_channel_quantized = false,
      std::vector<float> per_channel_quantization_scales = {},
      const TensorType& filter_type = TensorType_FLOAT32, int channel_index = 0,
      std::optional<TensorType> quantized_bias_type = std::nullopt)
      : batches_(batches),
        units_(units),
        input_size_(input_size),
        bias_type_(bias_type) {
    if (input_size_ == -1) {
      // Calculate input_size_ from batch and input shape.
      int total_input_size = 1;
      for (size_t i = 0; i < input.shape.size(); ++i) {
        total_input_size *= input.shape[i];
      }
      input_size_ = total_input_size / batches_;
    }

    input_ = AddInput(input);
    if (weights_per_channel_quantized) {
      std::vector<int64_t> per_channel_quantization_offsets(
          per_channel_quantization_scales.size(), 0);
      weights_ = AddInput({filter_type,
                           /*shape=*/{units_, input_size_},
                           /*min=*/0,
                           /*max=*/0,
                           /*scale=*/0,
                           /*zero_point=*/0,
                           /*per_channel_quantization=*/true,
                           per_channel_quantization_scales,
                           per_channel_quantization_offsets, channel_index});
    } else {
      // per-tensor
      float min = input.min;
      float max = input.max;
      switch (filter_type) {
        case TensorType_INT4:
          min = -7.f;
          max = 7.f;
          break;
        case TensorType_INT2:
          min = -1.f;
          max = 1.f;
          break;
        case TensorType_INT8:
          min = -63.5f;
          max = 64.f;
          break;
        case TensorType_INT16:
          min = -32768.f;
          max = 32767.f;
          break;
        default:
          break;
      }
      weights_ = AddInput({filter_type, {units_, input_size_}, min, max});
    }

    if (bias_tensor_optional) {
      bias_ = AddNullInput();
    } else if (bias_type == TensorType_FLOAT32) {
      bias_ = AddInput({TensorType_FLOAT32, {units_}});
    } else {
      // This is a quantized version. The scale of 'bias' depends on the scales
      // of input and filter. Supposedly this is correctly set during quantized
      // training.
      if (weights_per_channel_quantized) {
        std::vector<float> bias_scales = per_channel_quantization_scales;
        const float input_scale = GetScale(input_);
        for (float& bias_scale : bias_scales) {
          bias_scale *= input_scale;
        }
        std::vector<int64_t> bias_zero_points(
            per_channel_quantization_scales.size(), 0);
        TensorData bias{bias_type,   {units_},         0, 0, 0, 0, true,
                        bias_scales, bias_zero_points, 0};
        bias_ = AddInput(bias);
      } else {
        auto bias_scale = GetScale(input_) * GetScale(weights_);
        TensorData bias{bias_type, {units_}, 0, 0, bias_scale};
        bias_ = AddInput(bias);
      }
    }

    output_ = AddOutput(output);
    if (weights_format != FullyConnectedOptionsWeightsFormat_DEFAULT) {
      AddOutput({TensorType_UINT8, input.shape});
    }

    SetBuiltinOp(BuiltinOperator_FULLY_CONNECTED,
                 BuiltinOptions_FullyConnectedOptions,
                 CreateFullyConnectedOptions(
                     builder_, activation_func, weights_format, keep_num_dims,
                     /*asymmetric_quantize_inputs=*/true,
                     quantized_bias_type.value_or(bias_type))
                     .Union());
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED, registration);
    BuildInterpreter({GetShape(input_), GetShape(weights_),
                      (bias_ == kTfLiteOptionalTensor) ? std::vector<int>()
                                                       : GetShape(bias_)});
  }

  int input_size() { return input_size_; }
  int num_units() { return units_; }
  int num_batches() { return batches_; }
  TfLiteTensor* weight_tensor() { return interpreter_->tensor(weights_); }

 protected:
  int input_;
  int weights_;
  int bias_;
  int output_;

  int batches_;
  int units_;
  int input_size_;
  TensorType bias_type_;
};

class FloatFullyConnectedOpModel : public BaseFullyConnectedOpModel {
 public:
  using BaseFullyConnectedOpModel::BaseFullyConnectedOpModel;

  void SetBias(const std::vector<float>& f) { PopulateTensor(bias_, f); }

  void SetWeights(const std::vector<float>& f) { PopulateTensor(weights_, f); }

  void SetInput(const std::vector<float>& data) {
    PopulateTensor(input_, data);
  }
  void SetInput(int offset, float* begin, float* end) {
    PopulateTensor(input_, offset, begin, end);
  }

  std::vector<float> GetOutput() { return ExtractVector<float>(output_); }
  std::vector<int> GetOutputShape() { return GetTensorShape(output_); }
};

class QuantizedFullyConnectedOpModel : public BaseFullyConnectedOpModel {
 public:
  using BaseFullyConnectedOpModel::BaseFullyConnectedOpModel;
  QuantizedFullyConnectedOpModel(
      TfLiteRegistration* registration, int units, int batches,
      const TensorData& input, const TensorData& output = {TensorType_INT8},
      const TensorType& bias_type = TensorType_INT32,
      bool keep_num_dims = false, bool bias_tensor_optional = false,
      ActivationFunctionType activation_func = ActivationFunctionType_RELU,
      FullyConnectedOptionsWeightsFormat weights_format =
          FullyConnectedOptionsWeightsFormat_DEFAULT,
      int input_size = -1, const TensorType& filter_type = TensorType_INT8,
      std::optional<TensorType> quantized_bias_type = std::nullopt)
      : BaseFullyConnectedOpModel(
            registration, units, batches, input, output, bias_type,
            keep_num_dims, bias_tensor_optional, activation_func,
            weights_format, input_size, false, {}, filter_type,
            /*channel_index=*/0, quantized_bias_type) {}

  void SetBias(const std::vector<float>& data) {
    if (bias_type_ == TensorType_INT32) {
      QuantizeAndPopulate<int32_t>(bias_, data);
    } else {
      QuantizeAndPopulate<int64_t>(bias_, data);
    }
  }

  template <typename T>
  void SetWeights(const std::vector<float>& data) {
    QuantizeAndPopulate<T>(weights_, data);
  }

  void SetWeights4bit(const std::vector<float>& data) {
    QuantizeAndPopulate4bit(weights_, data);
  }

  void SetWeights2bit(const std::vector<float>& data) {
    TfLiteTensor* t = interpreter_->tensor(weights_);
    std::vector<int8_t> u =
        Quantize<int8_t>(data, t->params.scale, t->params.zero_point, t->type);
    PopulateTensor2bit(weights_, 0, u.data(), u.data() + u.size());
  }

  template <typename T>
  void ShuffleAndSetWeights(const std::vector<float>& data, int input_depth,
                            int output_depth) {
    std::vector<float> shuffled_data(data.size());
    CHECK_EQ(input_depth % 16, 0);
    CHECK_EQ(output_depth % 4, 0);
    float* shuffled_data_ptr = shuffled_data.data();
    for (int block_o = 0; block_o < output_depth; block_o += 4) {
      for (int block_i = 0; block_i < input_depth; block_i += 16) {
        for (int o = 0; o < 4; o++) {
          for (int i = 0; i < 16; i++) {
            *shuffled_data_ptr++ =
                data[(block_o + o) * input_depth + block_i + i];
          }
        }
      }
    }
    TfLiteTensor* t = interpreter_->tensor(weights_);
    auto quantized_data =
        Quantize<T>(shuffled_data, t->params.scale, t->params.zero_point);
    for (T& q : quantized_data) {
      q ^= 0x80;
    }
    PopulateTensor(weights_, 0, quantized_data.data(),
                   quantized_data.data() + quantized_data.size());
  }

  template <typename T>
  void SetInput(const std::vector<float>& data) {
    QuantizeAndPopulate<T>(input_, data);
  }

  template <typename T>
  std::vector<T> GetOutput() {
    return ExtractVector<T>(output_);
  }

  template <typename T>
  std::vector<float> GetDequantizedOutput() {
    return Dequantize<T>(ExtractVector<T>(output_), GetScale(output_),
                         GetZeroPoint(output_));
  }
};

class PerChannelQuantizedFullyConnectedOpModel
    : public BaseFullyConnectedOpModel {
 public:
  using BaseFullyConnectedOpModel::BaseFullyConnectedOpModel;
  PerChannelQuantizedFullyConnectedOpModel(
      TfLiteRegistration* registration, int units, int batches,
      const TensorData& input,
      const std::vector<float>& per_channel_quantization_scales,
      const TensorData& output = {TensorType_INT8},
      const TensorType& bias_type = TensorType_INT32,
      bool keep_num_dims = false, bool bias_tensor_optional = false,
      ActivationFunctionType activation_func = ActivationFunctionType_RELU,
      FullyConnectedOptionsWeightsFormat weights_format =
          FullyConnectedOptionsWeightsFormat_DEFAULT,
      int input_size = -1, const TensorType& filter_type = TensorType_INT8,
      int channel_index = 0,
      std::optional<TensorType> quantized_bias_type = std::nullopt)
      : BaseFullyConnectedOpModel(
            registration, units, batches, input, output, bias_type,
            keep_num_dims, bias_tensor_optional, activation_func,
            weights_format, input_size, true, per_channel_quantization_scales,
            filter_type, channel_index, quantized_bias_type) {}

  void SetBias(const std::vector<float>& data) {
    PerChannelQuantizeBias(bias_, data);
  }

  template <typename T>
  void SetWeights(const std::vector<float>& data) {
    PerChannelSymmetricQuantizeAndPopulate(weights_, data);
  }

  void SetWeights4bit(const std::vector<float>& data) {
    // 4 bit logic handled in PerChannelSymmetricQuantizeAndPopulate.
    CHECK_EQ(interpreter_->tensor(weights_)->type, kTfLiteInt4);
    PerChannelSymmetricQuantizeAndPopulate(weights_, data);
  }

  void SetWeights2bit(const std::vector<float>& data) {
    // 2 bit logic handled in PerChannelSymmetricQuantizeAndPopulate.
    ABSL_CHECK_EQ(interpreter_->tensor(weights_)->type, kTfLiteInt2);
    PerChannelSymmetricQuantizeAndPopulate(weights_, data);
  }

  template <typename T>
  void SetInput(const std::vector<float>& data) {
    QuantizeAndPopulate<T>(input_, data);
  }

  template <typename T>
  std::vector<T> GetOutput() {
    return ExtractVector<T>(output_);
  }

  template <typename T>
  std::vector<float> GetDequantizedOutput() {
    return Dequantize<T>(ExtractVector<T>(output_), GetScale(output_),
                         GetZeroPoint(output_));
  }
};

// In the hybrid model the weights are quantized (to uint8). But the bias,
// input (and output) are expected to be in float precision.
class HybridFullyConnectedOpModel : public SingleOpModel {
 public:
  HybridFullyConnectedOpModel(int units, int batches, const TensorData& input,
                              const TensorData& weights,
                              const TensorData& output = {TensorType_FLOAT32},
                              bool asymmetric_inputs = false,
                              int num_threads = 1)
      : batches_(batches), units_(units) {
    int total_input_size = 1;
    for (size_t i = 0; i < input.shape.size(); ++i) {
      total_input_size *= input.shape[i];
    }
    input_size_ = total_input_size / batches_;

    input_ = AddInput(input);
    weights_ = AddInput(weights);

    TensorData bias{TensorType_FLOAT32, {units_}};
    bias_ = AddInput(bias);

    output_ = AddOutput(output);

    auto options = CreateFullyConnectedOptions(
                       builder_, ActivationFunctionType_RELU,
                       tflite::FullyConnectedOptionsWeightsFormat_DEFAULT,
                       false, asymmetric_inputs)
                       .Union();
    SetBuiltinOp(BuiltinOperator_FULLY_CONNECTED,
                 BuiltinOptions_FullyConnectedOptions, options);
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED,
        ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT());
    BuildInterpreter({GetShape(input_), GetShape(weights_), GetShape(bias_)},
                     num_threads, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/true);
  }
  void SetBias(const std::vector<float>& f) { PopulateTensor(bias_, f); }
  void SetWeights(const std::vector<float>& data) {
    SymmetricQuantizeAndPopulate(weights_, data);
  }

  void SetSignedWeights(std::initializer_list<float> f) {
    SignedSymmetricQuantizeAndPopulate(weights_, f);
  }

  void SetSignedPerChannelWeights(std::initializer_list<float> f) {
    PerChannelSymmetricQuantizeAndPopulate(weights_, f);
  }

  void SetInput(const std::vector<float>& f) { PopulateTensor(input_, f); }
  std::vector<float> GetOutput() { return ExtractVector<float>(output_); }
  std::vector<int> GetOutputShape() { return GetTensorShape(output_); }

  int input_size() { return input_size_; }
  int num_units() { return units_; }
  int num_batches() { return batches_; }
  TfLiteTensor* weight_tensor() { return interpreter_->tensor(weights_); }

 protected:
  int input_;
  int weights_;
  int bias_;
  int output_;

  int batches_;
  int units_;
  int input_size_;
};

const auto kKernelMap = new std::map<string, TfLiteRegistration*>({
    {"Reference", ops::builtin::Register_FULLY_CONNECTED_REF()},
    {"GenericOptimized", ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT()},
});

class FloatFullyConnectedOpTest : public SingleOpTest {
 protected:
  const std::map<string, TfLiteRegistration*>& GetKernelMap() override {
    return *kKernelMap;
  }
};

class QuantizedFullyConnectedOpTest : public SingleOpTest {
 protected:
  const std::map<string, TfLiteRegistration*>& GetKernelMap() override {
    return *kKernelMap;
  }
};

const auto kKernelMapHybrid = new std::map<string, TfLiteRegistration*>({
    {"GenericOptimized", ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT()},
});

class HybridFullyConnectedOpTest : public SingleOpTest {
 protected:
  const std::map<string, TfLiteRegistration*>& GetKernelMap() override {
    return *kKernelMapHybrid;
  }
};

// TODO(ahentz): add more small tests like this one, focused on making sure the
// calculations are correct.
TEST_P(FloatFullyConnectedOpTest, SimpleTest) {
  FloatFullyConnectedOpModel m(GetRegistration(), /*units=*/3, /*batches=*/2,
                               /*input=*/{TensorType_FLOAT32, {2, 10}});
  m.SetWeights({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAre(24, 25, 26, 58, 59, 60));
}

TEST_P(FloatFullyConnectedOpTest, SimpleTest2) {
  FloatFullyConnectedOpModel m(GetRegistration(), /*units=*/1, /*batches=*/2,
                               /*input=*/{TensorType_FLOAT32, {2, 2}});
  m.SetWeights({
      2,
      4,  // u = 0
  });
  m.SetBias({1});

  m.SetInput({
      1,
      2,  // b = 0
      2,
      1,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 1));
  EXPECT_THAT(m.GetOutput(), ElementsAre(11, 9));
}

TEST_P(FloatFullyConnectedOpTest, ScalarInputWithKeepNumDimsFalse) {
  FloatFullyConnectedOpModel m(GetRegistration(), /*units=*/2, /*batches=*/1,
                               /*input=*/{TensorType_FLOAT32, {}},
                               /*output=*/{TensorType_FLOAT32},
                               /*bias_type=*/TensorType_FLOAT32,
                               /*keep_num_dims=*/false,
                               /*bias_tensor_optional=*/true,
                               /*activation_func=*/ActivationFunctionType_NONE);
  m.SetWeights({2, 5});
  m.SetInput({3});

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(1, 2));
  EXPECT_THAT(m.GetOutput(), ElementsAre(6, 15));
}

TEST_P(FloatFullyConnectedOpTest, FilterWithZeroSecondDimension1) {
  if (SingleOpModel::GetForceUseNnapi()) {
    return;
  }

  FloatFullyConnectedOpModel m(GetRegistration(), /*units=*/2, /*batches=*/2,
                               /*input=*/{TensorType_FLOAT32, {2, 0}});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 2));
  EXPECT_THAT(m.GetOutput(), ElementsAre(0, 0, 0, 0));
}

TEST_P(FloatFullyConnectedOpTest, FilterWithZeroSecondDimension2) {
  if (SingleOpModel::GetForceUseNnapi()) {
    return;
  }

  FloatFullyConnectedOpModel m(GetRegistration(), /*units=*/2, /*batches=*/2,
                               /*input=*/{TensorType_FLOAT32, {2, 2, 0}},
                               /*output=*/{TensorType_FLOAT32},
                               /*bias_type=*/TensorType_FLOAT32,
                               /*keep_num_dims=*/true);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 2, 2));
  EXPECT_THAT(m.GetOutput(), ElementsAre(0, 0, 0, 0, 0, 0, 0, 0));
}

TEST_P(FloatFullyConnectedOpTest, FilterWithZeroSecondDimension3) {
  if (SingleOpModel::GetForceUseNnapi()) {
    return;
  }

  FloatFullyConnectedOpModel m(GetRegistration(), /*units=*/2, /*batches=*/2,
                               /*input=*/{TensorType_FLOAT32, {2, 2, 0}});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(4, 2));
  EXPECT_THAT(m.GetOutput(), ElementsAre(0, 0, 0, 0, 0, 0, 0, 0));
}

TEST(FloatFullyConnectedOpTest, SimpleTestNoBias) {
  // The optimized kernel assumes that the bias is specified.
  FloatFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(),
      /*units=*/1, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 2}},
      /*output=*/{TensorType_FLOAT32},
      /*bias_type=*/TensorType_FLOAT32,
      /*keep_num_dims=*/false,
      /*bias_tensor_optional=*/true);
  m.SetWeights({
      2,
      4,  // u = 0
  });

  m.SetInput({
      1,
      2,  // b = 0
      2,
      1,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 1));
  EXPECT_THAT(m.GetOutput(), ElementsAre(10, 8));
}

TEST(FloatFullyConnectedOpTest, SimpleTestEmptyOutput) {
  if (SingleOpModel::GetForceUseNnapi()) {
    return;
  }

  FloatFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(),
      /*units=*/1, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {0, 2}},
      /*output=*/{TensorType_FLOAT32},
      /*bias_type=*/TensorType_FLOAT32,
      /*keep_num_dims=*/false,
      /*bias_tensor_optional=*/true,
      /*activation_func=*/ActivationFunctionType_RELU,
      /*weights_format=*/
      FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/2);
  m.SetWeights({
      2,
      4,  // u = 0
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(0, 1));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedUint8) {
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_UINT8, {2, 10}, -63.5, 64},
      /*output=*/{TensorType_UINT8, {}, -127, 128},
      /*bias_type=*/TensorType_INT32,
      /*keep_num_dims =*/false, /*bool bias_tensor_optional =*/false,
      /*ActivationFunctionType activation_func =*/ActivationFunctionType_RELU,
      /*FullyConnectedOptionsWeightsFormat weights_format =*/
      FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/-1, /*filter_type=*/TensorType_UINT8);

  // input_product_scale < output_scale was not true.
  m.SetWeights<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<uint8_t>(),
              ElementsAreArray(ArrayFloatNear({
                  24,
                  25,
                  26,  //
                  58,
                  59,
                  60,  //
              })));
  EXPECT_THAT(m.GetOutput<uint8_t>(),
              ElementsAre(151, 152, 153, 185, 186, 187));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedUint8NoBias) {
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_UINT8, {2, 10}, -63.5, 64},
      /*output=*/{TensorType_UINT8, {}, -127, 128},
      /*bias_type=*/TensorType_INT32,
      /*keep_num_dims =*/false, /*bool bias_tensor_optional =*/true,
      /*ActivationFunctionType activation_func =*/ActivationFunctionType_RELU,
      /*FullyConnectedOptionsWeightsFormat weights_format =*/
      FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/-1, /*filter_type=*/TensorType_UINT8);

  // input_product_scale < output_scale was not true.
  m.SetWeights<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });

  m.SetInput<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<uint8_t>(),
              ElementsAreArray(ArrayFloatNear({
                  23,
                  23,
                  23,  //
                  57,
                  57,
                  57,  //
              })));
  EXPECT_THAT(m.GetOutput<uint8_t>(),
              ElementsAre(150, 150, 150, 184, 184, 184));
}

// The expected values for this test were obtained by running the test with the
// same parameters but by setting filter_type == TensorType_INT8 and
// m.SetWeights<int8_t>.
TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt4) {
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 10}, -63.5, 64},
      /*output=*/{TensorType_INT8, {}, -127, 128}, TensorType_INT32, false,
      false, ActivationFunctionType_RELU,
      FullyConnectedOptionsWeightsFormat_DEFAULT, -1, TensorType_INT4);

  // Scale is set to 1.f by QuantizationParams() so don't exceed [-7,7]
  m.SetWeights4bit({
      1, 2, 3, 4, 5, 6, 7, 6, 5, 4,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 6, 5, 4,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 6, 5, 4,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.GetDequantizedOutput<int8_t>(),
      testing::Pointwise(testing::FloatEq(), {104, 105, 106, 98, 99, 100}));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(103, 104, 105, 97, 98, 99));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt2) {
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 10}, -63.5, 64},
      /*output=*/{TensorType_INT8, {}, -127, 128}, TensorType_INT32, false,
      false, ActivationFunctionType_RELU,
      FullyConnectedOptionsWeightsFormat_DEFAULT, -1, TensorType_INT2);

  m.SetWeights2bit({
      1, 0, 1, 0, 1, 0, 1, 0, -1, 0,  // u = 0
      1, 0, 1, 0, 1, 0, 1, 0, -1, 0,  // u = 1
      1, 0, 1, 0, 1, 0, 1, 0, -1, 0,  // u = 2
  });
  m.SetBias({1., 2., 3.});

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  // The quantization parameters for the model.
  // input s, zp: 0.5, -1
  // filter s, zp: 0.5, 0
  // output s, zp: 1, -1

  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              testing::Pointwise(testing::FloatEq(),
                                 {26.0, 27.0, 28.0, 8.0, 9.0, 10.0}));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(25, 26, 27, 7, 8, 9));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt8) {
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 10}, -63.5, 64},
      /*output=*/{TensorType_INT8, {}, -127, 128});

  // input_product_scale < output_scale was not true.
  m.SetWeights<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({24, 25, 26, 58, 59, 60})));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(23, 24, 25, 57, 58, 59));
}

#if GTEST_HAS_DEATH_TEST
TEST_P(QuantizedFullyConnectedOpTest, QuantizedDimensionMustBeZero) {
  EXPECT_DEATH(
      {
        PerChannelQuantizedFullyConnectedOpModel m(
            GetRegistration(), /*units=*/3, /*batches=*/2,
            /*input=*/{TensorType_INT8, {2, 10}, -63.5, 64},
            /*per_channel_quantization_scales=*/
            {0.2, 0.25, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5},
            /*output=*/{TensorType_INT8, {}, -127, 128},
            /*bias_type=*/TensorType_INT32,
            /*keep_num_dims=*/false, /*bias_tensor_optional=*/true,
            /*activation_func=*/ActivationFunctionType_RELU,
            /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
            /*input_size=*/-1, /*filter_type=*/TensorType_INT8,
            /*channel_index=*/1);
      },
      "Cannot allocate tensors");
}
#endif

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestPerChannelQuantizedInt8) {
  PerChannelQuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 10}, -63.5, 64},
      /*per_channel_quantization_scales=*/{0.2, 0.25, 0.5},
      /*output=*/{TensorType_INT8, {}, -127, 128});

  // input_product_scale < output_scale was not true.
  m.SetWeights<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({24, 25, 26, 58, 59, 60})));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(23, 24, 25, 57, 58, 59));
}

TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTestPerChannelQuantizedOutputShape3DInt8) {
  if (SingleOpModel::GetForceUseNnapi()) {
    return;
  }

  PerChannelQuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 2, 5}, -63.5, 64},
      /*per_channel_quantization_scales=*/{0.2, 0.25, 0.5},
      /*output=*/{TensorType_INT8, {}, -127, 128},
      /*bias_type=*/TensorType_INT32,
      /*keep_num_dims=*/true, /*bias_tensor_optional=*/false,
      /*activation_func=*/ActivationFunctionType_RELU,
      /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/5);

  // input_product_scale < output_scale was not true.
  m.SetWeights<int8_t>({
      1,
      2,
      3,
      4,
      5,  // u = 0
      1,
      2,
      3,
      4,
      5,  // u = 1
      1,
      2,
      3,
      4,
      5,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int8_t>({
      1, 2,  3,  4,  -5,  // b = 0, i = 0
      1, 2,  3,  -4, 5,   // b = 0, i = 1
      1, 2,  -3, 4,  5,   // b = 1, i = 0
      1, -2, 3,  4,  5,   // b = 1, i = 1
  });

  m.Invoke();

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({
                  6, 7, 8,     // b = 0, i = 0
                  24, 25, 26,  // b = 0, i = 1
                  38, 39, 40,  // b = 1, i = 0
                  48, 49, 50   // b = 1, i = 1
              })));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(5, 6, 7,     // b = 0, i = 0
                                                 23, 24, 25,  // b = 0, i = 1
                                                 37, 38, 39,  // b = 1, i = 0
                                                 47, 48, 49   // b = 1, i = 1
                                                 ));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestPerChannelQuantizedInt4) {
  PerChannelQuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 10}, -63.5, 64},
      /*per_channel_quantization_scales=*/{1.0, 1.0, 1.0},
      /*output=*/{TensorType_INT8, {}, -127, 128},
      /*bias_type=*/TensorType_INT32, false, false, ActivationFunctionType_RELU,
      FullyConnectedOptionsWeightsFormat_DEFAULT, -1, TensorType_INT4);

  m.SetWeights4bit({
      1, 2, 3, 4, 5, 6, 7, 6, 5, 4,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 6, 5, 4,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 6, 5, 4,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({104, 105, 106, 98, 99, 100})));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(103, 104, 105, 97, 98, 99));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestPerChannelQuantizedInt2) {
  PerChannelQuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 10}, -63.5, 64},
      /*per_channel_quantization_scales=*/{1.0, 1.0, 1.0},
      /*output=*/{TensorType_INT8, {}, -127, 128},
      /*bias_type=*/TensorType_INT32, false, false, ActivationFunctionType_RELU,
      FullyConnectedOptionsWeightsFormat_DEFAULT, -1, TensorType_INT2);

  m.SetWeights2bit({
      1, 0, 1, 0, 1, 0, 1, 0, -1, 0,  // u = 0
      1, 0, 1, 0, 1, 0, 1, 0, -1, 0,  // u = 1
      1, 0, 1, 0, 1, 0, 1, 0, -1, 0,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({26, 27, 28, 8, 9, 10})));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(25, 26, 27, 7, 8, 9));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt16NoBias) {
  const float scale = 128.0 / 65536;
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
      /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
      /*bias_type=*/TensorType_INT64,
      /*keep_num_dims=*/false, /*bool bias_tensor_optional=*/true,
      /*ActivationFunctionType activation_func=*/ActivationFunctionType_RELU,
      /*FullyConnectedOptionsWeightsFormat weights_format=*/
      FullyConnectedOptionsWeightsFormat_DEFAULT);

  // input_product_scale < output_scale was not true.
  m.SetWeights<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });

  m.SetInput<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({23, 23, 23, 57, 57, 57})));
  EXPECT_THAT(m.GetOutput<int16_t>(),
              ElementsAre(11776, 11776, 11776, 29184, 29184, 29184));
}

// The int32 bias selects the int32 path whether `quantized_bias_type` says so
// or keeps its FLOAT32 default, as in models written before the option existed.
TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt16Bias32) {
  for (TensorType quantized_bias_type :
       {TensorType_INT32, TensorType_FLOAT32}) {
    SCOPED_TRACE(EnumNameTensorType(quantized_bias_type));
    const float scale = 128.0 / 65536;
    QuantizedFullyConnectedOpModel m(
        GetRegistration(), /*units=*/3, /*batches*/ 2,
        /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
        /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
        /*bias_type=*/TensorType_INT32, /*keep_num_dims=*/false,
        /*bias_tensor_optional=*/false,
        /*activation_func=*/ActivationFunctionType_RELU,
        /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
        /*input_size=*/-1, /*filter_type=*/TensorType_INT8,
        quantized_bias_type);

    // input_product_scale < output_scale was not true.
    m.SetWeights<int8_t>({
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
    });
    m.SetBias({1, 2, 3});

    m.SetInput<int16_t>({
        1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
        1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
    });

    ASSERT_EQ(m.Invoke(), kTfLiteOk);

    EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
                ElementsAreArray(ArrayFloatNear({24, 25, 26, 58, 59, 60})));
    EXPECT_THAT(m.GetOutput<int16_t>(),
                ElementsAre(12288, 12800, 13312, 29696, 30208, 30720));
  }
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt16Bias32Weight16) {
  const float scale = 128.0 / 65536;
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
      /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
      /*bias_type=*/TensorType_INT32, /*keep_num_dims=*/false,
      /*bias_tensor_optional=*/false,
      /*activation_func=*/ActivationFunctionType_RELU,
      /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/-1, /*filter_type=*/TensorType_INT16);

  m.SetWeights<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({24, 25, 26, 58, 59, 60})));
  EXPECT_THAT(m.GetOutput<int16_t>(),
              ElementsAre(12288, 12800, 13312, 29696, 30208, 30720));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt16Bias32Weight4) {
  const float scale = 128.0 / 65536;
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
      /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
      /*bias_type=*/TensorType_INT32, /*keep_num_dims=*/false,
      /*bias_tensor_optional=*/false,
      /*activation_func*/ ActivationFunctionType_RELU,
      /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/-1, /*filter_type=*/TensorType_INT4);

  m.SetWeights4bit({
      1, 2, 3, 4, 5, 6, -7, 1, 2, 3,  // u = 0
      1, 2, 3, 4, 5, 6, -7, 1, 2, 3,  // u = 1
      1, 2, 3, 4, 5, 6, -7, 1, 2, 3,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({3, 4, 5, 23, 24, 25})));
  EXPECT_THAT(m.GetOutput<int16_t>(),
              ElementsAre(1536, 2048, 2560, 11776, 12288, 12800));
}

// The int32 bias selects the int32 path whether `quantized_bias_type` says so
// or keeps its FLOAT32 default.
TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTestPerChannelQuantizedInt16Bias32) {
  for (TensorType quantized_bias_type :
       {TensorType_INT32, TensorType_FLOAT32}) {
    SCOPED_TRACE(EnumNameTensorType(quantized_bias_type));
    const float scale = 128.0 / 65536;
    PerChannelQuantizedFullyConnectedOpModel m(
        GetRegistration(), /*units=*/3, /*batches*/ 2,
        /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
        /*per_channel_quantization_scales=*/{0.2, 0.25, 0.5},
        /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
        /*bias_type=*/TensorType_INT32, /*keep_num_dims=*/false,
        /*bias_tensor_optional=*/false,
        /*activation_func=*/ActivationFunctionType_RELU,
        /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
        /*input_size=*/-1, /*filter_type=*/TensorType_INT8,
        /*channel_index=*/0, quantized_bias_type);

    // input_product_scale < output_scale was not true.
    m.SetWeights<int8_t>({
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
    });
    m.SetBias({1, 2, 3});

    m.SetInput<int16_t>({
        1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
        1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
    });

    ASSERT_EQ(m.Invoke(), kTfLiteOk);

    EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
                ElementsAreArray(ArrayFloatNear({24, 25, 26, 58, 59, 60})));
    EXPECT_THAT(m.GetOutput<int16_t>(),
                ElementsAre(12288, 12800, 13312, 29696, 30208, 30720));
  }
}

TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTestPerChannelQuantizedInt16Bias32Weight16) {
  const float scale = 128.0 / 65536;
  PerChannelQuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
      /*per_channel_quantization_scales=*/{1.0, 1.0, 1.0},
      /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
      /*bias_type=*/TensorType_INT32, /*keep_num_dims=*/false,
      /*bias_tensor_optional=*/false,
      /*activation_func=*/ActivationFunctionType_RELU,
      /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/-1, /*filter_type=*/TensorType_INT16);

  m.SetWeights<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({24, 25, 26, 58, 59, 60})));
  EXPECT_THAT(m.GetOutput<int16_t>(),
              ElementsAre(12288, 12800, 13312, 29696, 30208, 30720));
}

TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTestPerChannelQuantizedInt16Bias32Weight4) {
  const float scale = 128.0 / 65536;
  PerChannelQuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
      /*per_channel_quantization_scales=*/{1.0, 1.0, 1.0},
      /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
      /*bias_type=*/TensorType_INT32, false, false, ActivationFunctionType_RELU,
      FullyConnectedOptionsWeightsFormat_DEFAULT, -1, TensorType_INT4);

  m.SetWeights4bit({
      1, 2, 3, 4, 5, 6, -7, 1, 2, 3,  // u = 0
      1, 2, 3, 4, 5, 6, -7, 1, 2, 3,  // u = 1
      1, 2, 3, 4, 5, 6, -7, 1, 2, 3,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({3, 4, 5, 23, 24, 25})));
  EXPECT_THAT(m.GetOutput<int16_t>(),
              ElementsAre(1536, 2048, 2560, 11776, 12288, 12800));
}

TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTestPerChannelQuantizedInt16Bias32Weight2) {
  const float scale = 128.0 / 65536;
  PerChannelQuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
      /*per_channel_quantization_scales=*/{1.0, 1.0, 1.0},
      /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
      /*bias_type=*/TensorType_INT32, false, false, ActivationFunctionType_RELU,
      FullyConnectedOptionsWeightsFormat_DEFAULT, -1, TensorType_INT2);

  m.SetWeights2bit({
      1, 0, 1, 0, 1, 0, 1, 0, -1, 0,  // u = 0
      1, 0, 1, 0, 1, 0, 1, 0, -1, 0,  // u = 1
      1, 0, 1, 0, 1, 0, 1, 0, -1, 0,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({26, 27, 28, 8, 9, 10})));
  EXPECT_THAT(m.GetOutput<int16_t>(),
              ElementsAre(13312, 13824, 14336, 4096, 4608, 5120));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt16Bias64) {
  const float scale = 128.0 / 65536;
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
      /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
      /*bias_type=*/TensorType_INT64);

  // input_product_scale < output_scale was not true.
  m.SetWeights<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({24, 25, 26, 58, 59, 60})));
  EXPECT_THAT(m.GetOutput<int16_t>(),
              ElementsAre(12288, 12800, 13312, 29696, 30208, 30720));
}

// The int64 bias selects the int64 path whether `quantized_bias_type` says so
// or keeps its FLOAT32 default.
TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt16Bias64Weight16) {
  for (TensorType quantized_bias_type :
       {TensorType_INT64, TensorType_FLOAT32}) {
    SCOPED_TRACE(EnumNameTensorType(quantized_bias_type));
    const float scale = 128.0 / 65536;
    QuantizedFullyConnectedOpModel m(
        GetRegistration(), /*units=*/3, /*batches*/ 2,
        /*input=*/{TensorType_INT16, {2, 10}, 0, 0, scale, 0},
        /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
        /*bias_type=*/TensorType_INT64, /*keep_num_dims=*/false,
        /*bias_tensor_optional=*/false,
        /*activation_func=*/ActivationFunctionType_RELU,
        /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
        /*input_size=*/-1, /*filter_type=*/TensorType_INT16,
        quantized_bias_type);

    m.SetWeights<int16_t>({
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
    });
    m.SetBias({1, 2, 3});

    m.SetInput<int16_t>({
        1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
        1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
    });

    ASSERT_EQ(m.Invoke(), kTfLiteOk);

    EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
                ElementsAreArray(ArrayFloatNear({24, 25, 26, 58, 59, 60})));
    EXPECT_THAT(m.GetOutput<int16_t>(),
                ElementsAre(12288, 12800, 13312, 29696, 30208, 30720));
  }
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedInt8NoBias) {
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 10}, -63.5, 64},
      /*output=*/{TensorType_INT8, {}, -127, 128},
      /*bias_type=*/TensorType_INT32,
      /*keep_num_dims =*/false, /*bool bias_tensor_optional =*/true,
      /*ActivationFunctionType activation_func =*/ActivationFunctionType_RELU,
      /*FullyConnectedOptionsWeightsFormat weights_format =*/
      FullyConnectedOptionsWeightsFormat_DEFAULT);

  // input_product_scale < output_scale was not true.
  m.SetWeights<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({23, 23, 23, 57, 57, 57})));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(22, 22, 22, 56, 56, 56));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedOutputShape3DInt8) {
  if (SingleOpModel::GetForceUseNnapi()) {
    return;
  }

  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 2, 5}, -63.5, 64},
      /*output=*/{TensorType_INT8, {}, -127, 128},
      /*bias_type=*/TensorType_INT32,
      /*keep_num_dims=*/true, /*bias_tensor_optional=*/false,
      /*activation_func=*/ActivationFunctionType_RELU,
      /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/5);

  // input_product_scale < output_scale was not true.
  m.SetWeights<int8_t>({
      1,
      2,
      3,
      4,
      5,  // u = 0
      1,
      2,
      3,
      4,
      5,  // u = 1
      1,
      2,
      3,
      4,
      5,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int8_t>({
      1, 2,  3,  4,  -5,  // b = 0, i = 0
      1, 2,  3,  -4, 5,   // b = 0, i = 1
      1, 2,  -3, 4,  5,   // b = 1, i = 0
      1, -2, 3,  4,  5,   // b = 1, i = 1
  });

  m.Invoke();

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({
                  6, 7, 8,     // b = 0, i = 0
                  24, 25, 26,  // b = 0, i = 1
                  38, 39, 40,  // b = 1, i = 0
                  48, 49, 50   // b = 1, i = 1
              })));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(5, 6, 7,     // b = 0, i = 0
                                                 23, 24, 25,  // b = 0, i = 1
                                                 37, 38, 39,  // b = 1, i = 0
                                                 47, 48, 49   // b = 1, i = 1
                                                 ));
}

TEST_P(QuantizedFullyConnectedOpTest, SimpleTestQuantizedOutputShape3DInt16) {
  const float scale = 128.0 / 65536;
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT16, {2, 2, 5}, 0, 0, scale, 0},
      /*output=*/{TensorType_INT16, {}, 0, 0, scale, 0},
      /*bias_type=*/TensorType_INT64,
      /*keep_num_dims=*/true, /*bias_tensor_optional=*/false,
      /*activation_func=*/ActivationFunctionType_RELU,
      /*weights_format=*/FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/5);

  // input_product_scale < output_scale was not true.
  m.SetWeights<int8_t>({
      1,
      2,
      3,
      4,
      5,  // u = 0
      1,
      2,
      3,
      4,
      5,  // u = 1
      1,
      2,
      3,
      4,
      5,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int16_t>({
      1, 2,  3,  4,  -5,  // b = 0, i = 0
      1, 2,  3,  -4, 5,   // b = 0, i = 1
      1, 2,  -3, 4,  5,   // b = 1, i = 0
      1, -2, 3,  4,  5,   // b = 1, i = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({
                  6, 7, 8,     // b = 0, i = 0
                  24, 25, 26,  // b = 0, i = 1
                  38, 39, 40,  // b = 1, i = 0
                  48, 49, 50   // b = 1, i = 1
              })));
  EXPECT_THAT(m.GetOutput<int16_t>(),
              ElementsAre(3072, 3584, 4096,     // b = 0, i = 0
                          12288, 12800, 13312,  // b = 0, i = 1
                          19456, 19968, 20480,  // b = 1, i = 0
                          24576, 25088, 25600   // b = 1, i = 1
                          ));
}
// Test the GEMV path.
TEST_P(QuantizedFullyConnectedOpTest, SimpleTestSingleBatchQuantizedInt8) {
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/4, /*batches*/ 1,
      /*input=*/{TensorType_INT8, {1, 10}, -63.5, 64},
      /*output=*/{TensorType_INT8, {}, -127, 128});

  // input_product_scale < output_scale was not true.
  m.SetWeights<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 3
  });
  m.SetBias({1, 2, 3, 4});

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, -8, 9, -10  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({58, 59, 60, 61})));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(57, 58, 59, 60));
}

TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTestQuantizedOutputMultiplierGreaterThan1Uint8) {
  // real_multiplier = 2.
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_UINT8, {2, 10}, -127, 128},
      /*output=*/{TensorType_UINT8, {}, -63.5, 64},
      /*bias_type=*/TensorType_INT32,
      /*keep_num_dims =*/false, /*bool bias_tensor_optional =*/false,
      /*ActivationFunctionType activation_func =*/ActivationFunctionType_RELU,
      /*FullyConnectedOptionsWeightsFormat weights_format =*/
      FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/-1, /*filter_type=*/TensorType_UINT8);

  m.SetWeights<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<uint8_t>(),
              ElementsAreArray(ArrayFloatNear({
                  24,
                  25,
                  26,  // first batch
                  58,
                  59,
                  60,  // second batch
              })));
  EXPECT_THAT(m.GetOutput<uint8_t>(),
              ElementsAre(175, 177, 179, 243, 245, 247));
}

TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTestQuantizedOutputMultiplierGreaterThan1Int8) {
  // real_multiplier = 2.
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches*/ 2,
      /*input=*/{TensorType_INT8, {2, 10}, -127, 128},
      /*output=*/{TensorType_INT8, {}, -63.5, 64});

  m.SetWeights<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({
                  24,
                  25,
                  26,  // first batch
                  58,
                  59,
                  60,  // second batch
              })));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(47, 49, 51, 115, 117, 119));
}

void SimpleTestQuantizedInt16OutputCase(
    TfLiteRegistration* registration, int input_depth, int output_depth,
    int batches, FullyConnectedOptionsWeightsFormat weights_format) {
  const uint8_t kWeightsZeroPoint = 128;
  const float kWeightsScale = 1.f / 128.f;
  const uint8_t kInputZeroPoint = 128;
  const float kInputScale = 1.f / 128.f;
  const float kInputMin = (0 - kInputZeroPoint) * kInputScale;
  const float kInputMax = (255 - kInputZeroPoint) * kInputScale;
  // Output ranges in [-8..8] encoded as int16
  const float kOutputScale = 8.f / 32768.f;
  const float kOutputMin = -32768 * kOutputScale;
  const float kOutputMax = 32767 * kOutputScale;

  QuantizedFullyConnectedOpModel m(
      registration, output_depth, batches,
      /*input=*/
      {TensorType_UINT8, {batches, input_depth}, kInputMin, kInputMax},
      /*output=*/{TensorType_INT16, {}, kOutputMin, kOutputMax},
      /*bias_type=*/TensorType_INT32,
      /*keep_num_dims=*/false,
      /*bias_tensor_optional=*/false,
      /*activation_func=*/ActivationFunctionType_NONE, weights_format,
      /*input_size=*/-1, /*filter_type=*/TensorType_UINT8);

  std::mt19937 random_engine;
  // Some compilers don't support uint8_t for uniform_distribution.
  std::uniform_int_distribution<uint32_t> weights_dist(
      0, std::numeric_limits<uint8_t>::max());

  std::vector<float> weights_data(input_depth * output_depth);
  for (auto& w : weights_data) {
    uint8_t q = static_cast<uint8_t>(weights_dist(random_engine));
    w = (q - kWeightsZeroPoint) * kWeightsScale;
  }

  // Based on weights_format, enforce any shape requirement for that format/path
  // and set the (possibly shuffled) weights.
  switch (weights_format) {
    case FullyConnectedOptionsWeightsFormat_DEFAULT:
      m.SetWeights<uint8_t>(weights_data);
      break;
    case FullyConnectedOptionsWeightsFormat_SHUFFLED4x16INT8:
      // The shuffled path currently supports only a restrictive subset of
      // shapes, described by the following assertions:
      CHECK_EQ(input_depth % 16, 0);
      CHECK_EQ(output_depth % 4, 0);
      CHECK(batches == 1 || batches == 4);
      m.ShuffleAndSetWeights<uint8_t>(weights_data, input_depth, output_depth);
      break;
    default:
      LOG(FATAL) << "Unhandled weights format";
  }

  // Some compilers don't support uint8_t for uniform_distribution.
  std::uniform_int_distribution<uint32_t> input_dist(
      0, std::numeric_limits<uint8_t>::max());
  std::vector<float> input_data(input_depth * batches);
  for (auto& i : input_data) {
    uint8_t q = static_cast<uint8_t>(input_dist(random_engine));
    i = (q - kInputZeroPoint) * kInputScale;
  }

  std::vector<float> bias_data(output_depth);
  // As the output ranges in [-8, 8], it's reasonable to have bias values
  // in [-1, 1], this won't result in too much saturation.
  std::uniform_real_distribution<float> bias_dist(-1.f, 1.f);
  for (auto& b : bias_data) {
    b = bias_dist(random_engine);
  }

  m.SetBias(bias_data);
  m.SetInput<uint8_t>(input_data);

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  std::vector<float> expected_output_data(output_depth * batches);
  for (int b = 0; b < batches; b++) {
    for (int o = 0; o < output_depth; o++) {
      float accum = bias_data[o];
      for (int i = 0; i < input_depth; i++) {
        accum +=
            input_data[b * input_depth + i] * weights_data[o * input_depth + i];
      }
      accum = std::min(accum, kOutputMax);
      accum = std::max(accum, kOutputMin);
      expected_output_data[b * output_depth + o] = accum;
    }
  }

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear(expected_output_data, 3e-4f)));
}

TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTestQuantizedInt16OutputDefaultWeights) {
  for (int input_depth : {1, 3, 10, 100}) {
    for (int output_depth : {1, 3, 10, 100}) {
      for (int batch : {1, 3, 10, 100}) {
        SimpleTestQuantizedInt16OutputCase(
            GetRegistration(), input_depth, output_depth, batch,
            FullyConnectedOptionsWeightsFormat_DEFAULT);
      }
    }
  }
}

TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTestQuantizedInt16OutputShuffled4x16Int8Weights) {
  // The shuffled weights block shape is 4x16. The shape of the weights matrix
  // is: rows = output_depth, cols = input_depth. It must be a multiple of 4x16.
  // This means that output_depth must be a multiple of 4, and input_depth must
  // be a multiple of 16.
  for (int input_depth_numblocks : {1, 3}) {
    for (int output_depth_numblocks : {1, 3}) {
      int input_depth = 16 * input_depth_numblocks;
      int output_depth = 4 * output_depth_numblocks;
      // The fast shuffled path is currently supporting only batch sizes of 1
      // and 4. The idea is that the whole point of that path is to go as fast
      // as possible for small batch size, which requires fully specializing
      // it for each batch size, and for larger batch sizes the generic
      // gemmlowp-based implementation is fast enough.
      for (int batch : {1, 4}) {
        SimpleTestQuantizedInt16OutputCase(
            GetRegistration(), input_depth, output_depth, batch,
            FullyConnectedOptionsWeightsFormat_SHUFFLED4x16INT8);
      }
    }
  }
}

TEST(HybridFullyConnectedOpTest, SimpleTestQuantizedUint8) {
  HybridFullyConnectedOpModel m(
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 10}},
      /*weights=*/
      {TensorType_UINT8, {3, 10}, 0, 0, 10.0 / 127.0, 0});  // Hybrid

  m.SetWeights({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     24,
                                     25,
                                     26,  //
                                     58,
                                     59,
                                     60,  //
                                 },
                                 /*max_abs_err=*/1.3f)));
}

TEST(HybridFullyConnectedOpTest, SimpleTestQuantizedInt8) {
  HybridFullyConnectedOpModel m(
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 10}},
      /*weights=*/{TensorType_INT8, {3, 10}, 0, 0, 10.0 / 127.0, 0});  // Hybrid

  m.SetSignedWeights({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     24,
                                     25,
                                     26,  //
                                     58,
                                     59,
                                     60,  //
                                 },
                                 /*max_abs_err=*/1.3f)));
}

TEST(HybridFullyConnectedOpTest, SimpleTestQuantizedInt4) {
  HybridFullyConnectedOpModel m(
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 10}},
      /*weights=*/{TensorType_INT4, {3, 10}, 0, 0, 1.0, 0});

  m.SetSignedWeights({
      1, 2, 3, 4, 5, 6, 7, 6, 5, 4,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 6, 5, 4,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 6, 5, 4,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     104,
                                     105,
                                     106,  //
                                     98,
                                     99,
                                     100,  //
                                 },
                                 /*max_abs_err=*/0.5f)));
}

TEST(HybridFullyConnectedOpTest, SimpleTestQuantizedInt8MultiThreaded) {
  for (int num_threads = 1; num_threads <= 4; ++num_threads) {
    HybridFullyConnectedOpModel m(
        /*units=*/3, /*batches=*/4,
        /*input=*/{TensorType_FLOAT32, {4, 10}},
        /*weights=*/
        {TensorType_INT8, {3, 10}, 0, 0, 10.0 / 127.0, 0},
        /*output=*/{TensorType_FLOAT32}, /*asymmetric_inputs=*/false,
        /*num_threads=*/num_threads);  // Hybrid

    m.SetSignedWeights({
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
    });
    m.SetBias({1, 2, 3});

    m.SetInput({
        1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
        1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
        1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 2
        1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 3
    });

    ASSERT_EQ(m.Invoke(), kTfLiteOk);

    EXPECT_THAT(m.GetOutputShape(), ElementsAre(4, 3));
    EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                   {
                                       24,
                                       25,
                                       26,  //
                                       58,
                                       59,
                                       60,  //
                                       24,
                                       25,
                                       26,  //
                                       58,
                                       59,
                                       60,  //
                                   },
                                   /*max_abs_err=*/1.3f)));
  }
}

TEST(HybridAsymmetricInputFullyConnectedOpTest, SimpleTestQuantizedUint8) {
  HybridFullyConnectedOpModel m(
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 10}},
      /*weights=*/
      {TensorType_UINT8, {3, 10}, 0, 0, 10.0 / 127.0, 0}, {TensorType_FLOAT32},
      /*asymmetric_quantize_input*/ true);  // Hybrid asymmetric

  m.SetWeights({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     24,
                                     25,
                                     26,  //
                                     58,
                                     59,
                                     60,  //
                                 },
                                 /*max_abs_err=*/0.64f)));
}

TEST(HybridAsymmetricInputFullyConnectedOpTest, SimpleTestQuantizedInt8) {
  HybridFullyConnectedOpModel m(
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 10}},
      /*weights=*/{TensorType_INT8, {3, 10}, 0, 0, 10.0 / 127.0, 0},
      {TensorType_FLOAT32},
      /*asymmetric_quantize_input*/ true);

  m.SetSignedWeights({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     24,
                                     25,
                                     26,  //
                                     58,
                                     59,
                                     60,  //
                                 },
                                 /*max_abs_err=*/1.3f)));
}

TEST(HybridAsymmetricInputPerChannelWeightsFullyConnectedOpTest,
     SimpleTestQuantizedPerChannelInt8) {
  HybridFullyConnectedOpModel m(
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 10}},
      /*weights=*/
      {TensorType_INT8,
       {3, 10},
       0,
       0,
       0.0f,
       0,
       true,
       {10.0 / 127.0, 20.0 / 127.0, 30.0 / 127.0},
       {0, 0, 0}},
      {TensorType_FLOAT32},
      /*asymmetric_quantize_input*/ true);

  m.SetSignedPerChannelWeights({
      1,  2,  3,  4,  5,  6,  7,  8,  9,  10,  // u = 0
      11, 12, 13, 14, 15, 16, 17, 18, 19, 20,  // u = 1
      21, 22, 23, 24, 25, 26, 27, 28, 29, 30,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     24,
                                     195,
                                     366,  //
                                     58,
                                     251,
                                     441,  //
                                 },
                                 /*max_abs_err=*/1.3f)));
}

TEST(HybridAsymmetricInputPerChannelWeightsFullyConnectedOpTest,
     SimpleTestQuantizedPerChannelInt4) {
  HybridFullyConnectedOpModel m(
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 10}},
      /*weights=*/
      {TensorType_INT4,
       {3, 10},
       0,
       0,
       0.0f,
       0,
       true,
       {10.0 / 7.0, 20.0 / 7.0, 30.0 / 7.0},
       {0, 0, 0}},
      {TensorType_FLOAT32},
      /*asymmetric_quantize_input*/ true);

  m.SetSignedPerChannelWeights({
      1,  2,  3,  4,  5,  6,  7,  8,  9,  10,  // u = 0
      11, 12, 13, 14, 15, 16, 17, 18, 19, 20,  // u = 1
      21, 22, 23, 24, 25, 26, 27, 28, 29, 30,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     35,
                                     188,
                                     368,  //
                                     53,
                                     275,
                                     430,  //
                                 },
                                 /*max_abs_err=*/0.5f)));
}

TEST_P(FloatFullyConnectedOpTest, SimpleTest4DInput) {
  // Note that it is not required that the first dimension be the number of
  // batches. All we care is that the input can be evenly distributed in
  // batches. In this case, we need the input to have multiples of '2'.
  FloatFullyConnectedOpModel m(GetRegistration(),
                               /*units=*/3, /*batches=*/2,
                               /*input=*/{TensorType_FLOAT32, {4, 1, 5, 1}});
  m.SetWeights({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // first batch
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // second batch
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAreArray({
                                 24,
                                 25,
                                 26,  // first batch
                                 58,
                                 59,
                                 60,  // second batch
                             }));
}

TEST_P(FloatFullyConnectedOpTest, SimpleTest4DInput4DOutput) {
  // Note that it is not required that the first dimension be the number of
  // batches. All we care is that the input can be evenly distributed in
  // batches. In this case, we need the input to have multiples of '2'.
  FloatFullyConnectedOpModel m(GetRegistration(),
                               /*units=*/3, /*batches=*/2,
                               /*input=*/{TensorType_FLOAT32, {1, 2, 1, 10}},
                               /*output=*/{TensorType_FLOAT32},
                               /*bias_type=*/TensorType_FLOAT32,
                               /*keep_num_dims=*/true);
  m.SetWeights({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // first batch
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // second batch
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(1, 2, 1, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAreArray({
                                 24,
                                 25,
                                 26,  // first batch
                                 58,
                                 59,
                                 60,  // second batch
                             }));
}

#if GTEST_HAS_DEATH_TEST
TEST_P(FloatFullyConnectedOpTest, SimpleTest4DInputInvalidShape) {
  // Note that it is not required that the first dimension be the number of
  // batches. But it is required that the last dimension is the 'input_dim'.
  //
  // For this particular test, it is required for the output to be reformattable
  // into a shape of form {4, 1, 5, ?} but since the output size (the product of
  // output dimensions: units times batches) is 6, this is not possible.
  EXPECT_DEATH(FloatFullyConnectedOpModel m(
                   GetRegistration(), /*units=*/3, /*batches=*/2,
                   /*input=*/{TensorType_FLOAT32, {4, 1, 5, 1}},
                   /*output=*/{TensorType_FLOAT32},
                   /*bias_type=*/TensorType_FLOAT32,
                   /*keep_num_dims=*/true),
               "Cannot allocate tensors");
}
#endif

TEST_P(QuantizedFullyConnectedOpTest, SimpleTest4dInputQuantizedUint8) {
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_UINT8, {4, 1, 5, 1}, -63.5, 64},
      /*output=*/{TensorType_UINT8, {}, -127, 128},
      /*bias_type=*/TensorType_INT32, /*keep_num_dims =*/false,
      /*bool bias_tensor_optional =*/false,
      /*ActivationFunctionType activation_func =*/ActivationFunctionType_RELU,
      /*FullyConnectedOptionsWeightsFormat weights_format =*/
      FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/-1, /*filter_type=*/TensorType_UINT8);

  // input_product_scale < output_scale was not true.
  m.SetWeights<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<uint8_t>(),
              ElementsAreArray(ArrayFloatNear({
                  24,
                  25,
                  26,  //
                  58,
                  59,
                  60,  //
              })));
  EXPECT_THAT(m.GetOutput<uint8_t>(),
              ElementsAre(151, 152, 153, 185, 186, 187));
}

TEST_P(QuantizedFullyConnectedOpTest,
       SimpleTest4dInputQuantizedOutputMultiplierGreaterThan1Uint8) {
  // real_multiplier = 2.
  QuantizedFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_UINT8, {4, 1, 5, 1}, -127, 128},
      /*output=*/{TensorType_UINT8, {}, -63.5, 64},
      /*bias_type=*/TensorType_INT32, /*keep_num_dims =*/false,
      /*bool bias_tensor_optional =*/false,
      /*ActivationFunctionType activation_func =*/ActivationFunctionType_RELU,
      /*FullyConnectedOptionsWeightsFormat weights_format =*/
      FullyConnectedOptionsWeightsFormat_DEFAULT,
      /*input_size=*/-1, /*filter_type=*/TensorType_UINT8);

  m.SetWeights<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  });
  m.SetBias({1, 2, 3});

  m.SetInput<uint8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<uint8_t>(),
              ElementsAreArray(ArrayFloatNear({
                  24,
                  25,
                  26,  // first batch
                  58,
                  59,
                  60,  // second batch
              })));
  EXPECT_THAT(m.GetOutput<uint8_t>(),
              ElementsAre(175, 177, 179, 243, 245, 247));
}

// A hybrid fully connected op (float input and output) whose quantized weights
// are defined directly, so that tests control their scales and zero points.
class HybridRawWeightsFullyConnectedOpModel : public SingleOpModel {
 public:
  HybridRawWeightsFullyConnectedOpModel(TfLiteRegistration* registration,
                                        int units, int batches, int input_size,
                                        const TensorData& weights) {
    AddInput({TensorType_FLOAT32, {batches, input_size}});
    AddInput(weights);
    AddInput({TensorType_FLOAT32, {units}});
    AddOutput({TensorType_FLOAT32});
    SetBuiltinOp(
        BuiltinOperator_FULLY_CONNECTED, BuiltinOptions_FullyConnectedOptions,
        CreateFullyConnectedOptions(builder_, ActivationFunctionType_NONE)
            .Union());
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED, registration);
    BuildInterpreter({{batches, input_size}, weights.shape, {units}},
                     /*num_threads=*/-1, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
  }

  using SingleOpModel::AllocateTensors;
};

TEST_P(QuantizedFullyConnectedOpTest, RejectsHybridInt8WeightsWithZeroPoint) {
  // The hybrid kernels don't apply filter zero points.
  HybridRawWeightsFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches=*/1, /*input_size=*/4,
      /*weights=*/
      {TensorType_INT8, {3, 4}, 0, 0, /*scale=*/0.1f, /*zero_point=*/-7});
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST_P(QuantizedFullyConnectedOpTest,
       RejectsHybridInt8WeightsWithPerChannelZeroPoints) {
  // The hybrid kernels don't apply filter zero points.
  TensorData weights(TensorType_INT8, {3, 4});
  weights.per_channel_quantization = true;
  weights.per_channel_quantization_scales = {0.1f, 0.2f, 0.05f};
  weights.per_channel_quantization_offsets = {5, 0, -12};
  weights.channel_index = 0;
  HybridRawWeightsFullyConnectedOpModel m(GetRegistration(), /*units=*/3,
                                          /*batches=*/1, /*input_size=*/4,
                                          weights);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST_P(QuantizedFullyConnectedOpTest, RejectsHybridUint8WeightsWithZeroPoint) {
  // The hybrid kernels don't apply filter zero points, and read uint8 weights
  // as int8 values.
  HybridRawWeightsFullyConnectedOpModel m(
      GetRegistration(), /*units=*/3, /*batches=*/1, /*input_size=*/4,
      /*weights=*/
      {TensorType_UINT8, {3, 4}, 0, 0, /*scale=*/0.1f, /*zero_point=*/3});
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

// A hybrid fully connected op (float input and output) with blockwise quantized
// weights. The weights are constant if `packed_weights` isn't empty.
class BlockwiseFullyConnectedOpModel : public SingleOpModel {
 public:
  BlockwiseFullyConnectedOpModel(
      TfLiteRegistration* registration, int units, int batches, int input_size,
      int block_size, TensorType weights_type, const std::vector<float>& scales,
      const std::vector<int64_t>& zero_points,
      const std::vector<uint8_t>& packed_weights,
      ActivationFunctionType activation = ActivationFunctionType_NONE) {
    input_ = AddInput({TensorType_FLOAT32, {batches, input_size}});
    TensorData weights(weights_type, {units, input_size});
    weights.per_channel_quantization_scales = scales;
    weights.per_channel_quantization_offsets = zero_points;
    weights.per_block_quantization = block_size;
    if (packed_weights.empty()) {
      weights_ = AddInput(weights);
    } else {
      weights_ =
          AddConstInput(weights, packed_weights.data(), packed_weights.size());
    }
    bias_ = AddInput({TensorType_FLOAT32, {units}});
    output_ = AddOutput({TensorType_FLOAT32});
    SetBuiltinOp(BuiltinOperator_FULLY_CONNECTED,
                 BuiltinOptions_FullyConnectedOptions,
                 CreateFullyConnectedOptions(builder_, activation).Union());
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED, registration);
    BuildInterpreter({GetShape(input_), GetShape(weights_), GetShape(bias_)},
                     /*num_threads=*/-1, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
  }

  using SingleOpModel::AllocateTensors;

  void SetInput(const std::vector<float>& data) {
    PopulateTensor(input_, data);
  }
  void SetBias(const std::vector<float>& data) { PopulateTensor(bias_, data); }
  std::vector<float> GetOutput() { return ExtractVector<float>(output_); }

 private:
  int input_;
  int weights_;
  int bias_;
  int output_;
};

// Packs int4 values two per byte, the first in the low nibble.
std::vector<uint8_t> PackInt4(const std::vector<int8_t>& values) {
  std::vector<uint8_t> packed((values.size() + 1) / 2, 0);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint8_t nibble = static_cast<uint8_t>(values[i]) & 0x0F;
    packed[i / 2] |= (i % 2 == 0) ? nibble : static_cast<uint8_t>(nibble << 4);
  }
  return packed;
}

constexpr int kBlockwiseTestUnits = 4;
constexpr int kBlockwiseTestInputSize = 64;
constexpr int kBlockwiseTestBlockSize = 32;

// Int4 weights in [-8, 7], one row per output channel.
std::vector<int8_t> BlockwiseTestWeights() {
  std::vector<int8_t> weights(kBlockwiseTestUnits * kBlockwiseTestInputSize);
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<int8_t>((i * 7 + i / 5) % 16) - 8;
  }
  return weights;
}

// One scale per block of 32 weights, exactly representable in fp16.
const std::vector<float>& BlockwiseTestScales() {
  static const auto* const scales = new std::vector<float>(
      {0.5f, 0.25f, 0.125f, 1.0f, 0.75f, 0.5f, 0.25f, 0.375f});
  return *scales;
}

// The float reference of the fused activations.
float ApplyReferenceActivation(ActivationFunctionType activation, float x) {
  switch (activation) {
    case ActivationFunctionType_NONE:
      return x;
    case ActivationFunctionType_RELU:
      return std::max(x, 0.0f);
    case ActivationFunctionType_RELU_N1_TO_1:
      return std::clamp(x, -1.0f, 1.0f);
    case ActivationFunctionType_RELU6:
      return std::clamp(x, 0.0f, 6.0f);
    case ActivationFunctionType_TANH:
      return std::tanh(x);
    case ActivationFunctionType_SIGN_BIT:
      return std::signbit(x);
  }
  ADD_FAILURE() << "Unknown activation " << activation;
  return x;
}

class BlockwiseFullyConnectedActivationTest
    : public ::testing::TestWithParam<ActivationFunctionType> {};

// Checks the blockwise kernel against a float reference that dequantizes the
// weights block by block.
TEST_P(BlockwiseFullyConnectedActivationTest, MatchesFloatWithZeroZeroPoints) {
  const ActivationFunctionType activation = GetParam();
  const std::vector<int8_t> weights = BlockwiseTestWeights();
  const std::vector<float>& scales = BlockwiseTestScales();
  BlockwiseFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(), kBlockwiseTestUnits,
      /*batches=*/1, kBlockwiseTestInputSize, kBlockwiseTestBlockSize,
      TensorType_INT4, scales,
      /*zero_points=*/std::vector<int64_t>(scales.size(), 0), PackInt4(weights),
      activation);
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);

  std::vector<float> input(kBlockwiseTestInputSize);
  for (int k = 0; k < kBlockwiseTestInputSize; ++k) {
    input[k] = 0.1f * (k % 9) - 0.3f;
  }
  const std::vector<float> bias = {1.0f, -2.0f, 0.5f, 0.0f};
  m.SetInput(input);
  m.SetBias(bias);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  // The kernel quantizes the input to int8 with a step of at most
  // max(|x|) / 127.
  float max_abs_input = 0.0f;
  for (float x : input) {
    max_abs_input = std::max(max_abs_input, std::abs(x));
  }
  const int blocks_per_row = kBlockwiseTestInputSize / kBlockwiseTestBlockSize;
  const std::vector<float> output = m.GetOutput();
  ASSERT_EQ(output.size(), static_cast<size_t>(kBlockwiseTestUnits));
  for (int n = 0; n < kBlockwiseTestUnits; ++n) {
    float expected = bias[n];
    float sum_abs_weights = 0.0f;
    for (int k = 0; k < kBlockwiseTestInputSize; ++k) {
      const float scale =
          scales[n * blocks_per_row + k / kBlockwiseTestBlockSize];
      const float w = scale * weights[n * kBlockwiseTestInputSize + k];
      expected += w * input[k];
      sum_abs_weights += std::abs(w);
    }
    EXPECT_NEAR(output[n], ApplyReferenceActivation(activation, expected),
                sum_abs_weights * max_abs_input / 127.0f + 1e-4f)
        << "output " << n;
  }
}

// The outputs before the activation are about 8.25, 1.1, -6.05 and -4.575, so
// every activation changes some of them.
INSTANTIATE_TEST_SUITE_P(
    BlockwiseFullyConnectedActivationTest,
    BlockwiseFullyConnectedActivationTest,
    ::testing::Values(ActivationFunctionType_NONE, ActivationFunctionType_RELU,
                      ActivationFunctionType_RELU_N1_TO_1,
                      ActivationFunctionType_RELU6, ActivationFunctionType_TANH,
                      ActivationFunctionType_SIGN_BIT),
    [](const ::testing::TestParamInfo<ActivationFunctionType>& info) {
      return std::string(EnumNameActivationFunctionType(info.param));
    });

TEST(BlockwiseFullyConnectedOpTest, RejectsNonZeroZeroPoints) {
  // The blockwise kernel doesn't apply zero points, so it would silently
  // ignore them.
  const std::vector<float>& scales = BlockwiseTestScales();
  std::vector<int64_t> zero_points(scales.size(), 0);
  zero_points[1] = 3;
  BlockwiseFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(), kBlockwiseTestUnits,
      /*batches=*/1, kBlockwiseTestInputSize, kBlockwiseTestBlockSize,
      TensorType_INT4, scales, zero_points, PackInt4(BlockwiseTestWeights()));
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(BlockwiseFullyConnectedOpTest, RejectsInt8Weights) {
  // Only int4 blockwise weights are implemented. The other paths would use the
  // per-tensor scale, which is 0 for blockwise quantization.
  BlockwiseFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(), kBlockwiseTestUnits,
      /*batches=*/1, kBlockwiseTestInputSize, kBlockwiseTestBlockSize,
      TensorType_INT8, BlockwiseTestScales(), /*zero_points=*/{},
      /*packed_weights=*/{});
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(BlockwiseFullyConnectedOpTest, RejectsNonConstantWeights) {
  // The blockwise kernel only runs constant weights.
  BlockwiseFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(), kBlockwiseTestUnits,
      /*batches=*/1, kBlockwiseTestInputSize, kBlockwiseTestBlockSize,
      TensorType_INT4, BlockwiseTestScales(), /*zero_points=*/{},
      /*packed_weights=*/{});
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(BlockwiseFullyConnectedOpTest, RejectsReferenceKernel) {
  // The blockwise kernel only runs in the optimized kernel.
  BlockwiseFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_REF(), kBlockwiseTestUnits,
      /*batches=*/1, kBlockwiseTestInputSize, kBlockwiseTestBlockSize,
      TensorType_INT4, BlockwiseTestScales(), /*zero_points=*/{},
      PackInt4(BlockwiseTestWeights()));
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(BlockwiseFullyConnectedOpTest,
     RejectsBlockSizeThatDoesNotDivideInputSize) {
  // The blockwise kernel would ignore the input channels after the last whole
  // block.
  BlockwiseFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(), kBlockwiseTestUnits,
      /*batches=*/1, kBlockwiseTestInputSize, /*block_size=*/24,
      TensorType_INT4, BlockwiseTestScales(), /*zero_points=*/{},
      PackInt4(BlockwiseTestWeights()));
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

INSTANTIATE_TEST_SUITE_P(
    FloatFullyConnectedOpTest, FloatFullyConnectedOpTest,
    ::testing::ValuesIn(SingleOpTest::GetKernelTags(*kKernelMap)));

INSTANTIATE_TEST_SUITE_P(
    QuantizedFullyConnectedOpTest, QuantizedFullyConnectedOpTest,
    ::testing::ValuesIn(SingleOpTest::GetKernelTags(*kKernelMap)));

// TODO(ahentz): Reconsider this test. Having arbitrary weights makes it hard
// to debug errors and doesn't necessarily test all the important details.
TEST_P(FloatFullyConnectedOpTest, BlackBoxTest) {
  FloatFullyConnectedOpModel m(GetRegistration(), /*units=*/16, /*batches=*/2,
                               /*input=*/{TensorType_FLOAT32, {2, 8}});
  m.SetWeights(
      {0.091327,  0.103366,  -0.316505, -0.083120, 0.149366,  -0.196636,
       -0.123672, 0.062800,  0.063031,  0.191670,  -0.062001, -0.061504,
       -0.275581, 0.059388,  -0.118497, -0.079224, 0.109758,  0.008307,
       -0.062657, -0.060962, -0.049782, -0.106719, -0.319482, -0.103650,
       0.266455,  0.051517,  -0.123448, 0.322464,  0.043282,  -0.173782,
       -0.190381, 0.002013,  0.096086,  0.131157,  0.031164,  0.100638,
       -0.312191, -0.080923, -0.101318, -0.116614, 0.142238,  0.086540,
       -0.139154, 0.174268,  -0.073161, 0.080072,  0.006874,  0.229382,
       -0.104321, -0.176035, -0.208587, -0.001019, -0.162032, 0.080824,
       -0.025021, 0.074460,  -0.252595, -0.161750, -0.136403, 0.008308,
       0.005710,  0.096600,  0.289839,  0.218816,  -0.304651, -0.070958,
       0.054598,  0.147113,  -0.139112, -0.072798, -0.163335, -0.167863,
       -0.128762, -0.035780, 0.117262,  0.017177,  0.263335,  -0.176612,
       0.262961,  -0.093654, -0.339283, 0.333071,  0.180827,  0.287583,
       0.066350,  -0.197947, -0.114449, -0.236035, 0.103532,  -0.034284,
       0.093299,  -0.145361, 0.054001,  0.250570,  0.157010,  -0.143480,
       -0.139061, -0.048873, 0.067557,  0.139038,  0.324106,  0.227041,
       0.037793,  -0.225747, -0.241619, 0.357835,  0.135762,  -0.306764,
       -0.125982, 0.091916,  0.266587,  0.030135,  0.265148,  0.141627,
       0.020120,  0.083815,  -0.124556, -0.100124, -0.048159, 0.181172,
       0.302309,  -0.041084, 0.146334,  -0.061511, -0.232605, 0.281324,
       0.145408,  -0.221897});
  m.SetBias({-0.160594, 0.205770, -0.078307, -0.077984, 0.001937, 0.015860,
             0.036810, 0.012346, 0.001028, 0.038551, 0.075415, 0.020804,
             0.048478, -0.032270, 0.175688, -0.085662});

  const int input_sequence_size = sizeof(fully_connected_input) /
                                  sizeof(float) /
                                  (m.input_size() * m.num_batches());
  for (int i = 0; i < input_sequence_size; i++) {
    // TODO(ahentz): This is what the original test was doing: two equal
    // batches per invocation. We could instead use two different batches.
    float* batch_start = fully_connected_input + i * m.input_size();
    float* batch_end = batch_start + m.input_size();
    m.SetInput(0, batch_start, batch_end);
    m.SetInput(m.input_size(), batch_start, batch_end);

    ASSERT_EQ(m.Invoke(), kTfLiteOk);

    float* golden_start = fully_connected_golden_output + i * m.num_units();
    float* golden_end = golden_start + m.num_units();
    std::vector<float> expected;
    expected.insert(expected.end(), golden_start, golden_end);
    expected.insert(expected.end(), golden_start, golden_end);

    EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(expected)));
  }
}

template <typename T>
class SparseFullyConnectedOpModel : public SingleOpModel {
 public:
  SparseFullyConnectedOpModel(TfLiteRegistration* registration, int units,
                              int batches, const TensorData& input,
                              const TensorData& weights,
                              const std::vector<T>& weights_data,
                              const TensorData& output = {TensorType_FLOAT32},
                              bool bias_tensor_optional = false,
                              int num_threads = 1,
                              bool symmetric_quantize_weights = false,
                              bool asymmetric_quantize_inputs = false,
                              bool allocate_and_delegate = true)
      : batches_(batches), units_(units) {
    int total_input_size = 1;
    for (size_t i = 0; i < input.shape.size(); ++i) {
      total_input_size *= input.shape[i];
    }
    input_size_ = total_input_size / batches_;

    input_ = AddInput(input);
    weights_ =
        AddConstSparseInput(weights, weights_data, symmetric_quantize_weights);

    if (bias_tensor_optional) {
      bias_ = AddNullInput();
    } else if (input.type == TensorType_INT8) {
      // This is a quantized version. The scale of 'bias' depends on the scales
      // of input and filter.
      float bias_scale = GetScale(input_);
      if (weights.per_channel_quantization &&
          !weights.per_channel_quantization_scales.empty()) {
        bias_scale *= weights.per_channel_quantization_scales[0];
      } else {
        bias_scale *= GetScale(weights_);
      }
      TensorData bias = {TensorType_INT32, {units_}, 0, 0, bias_scale};
      bias_ = AddInput(bias);
    } else {
      bias_ = AddInput({input.type, {units_}});
    }

    output_ = AddOutput(output);

    SetBuiltinOp(
        BuiltinOperator_FULLY_CONNECTED, BuiltinOptions_FullyConnectedOptions,
        CreateFullyConnectedOptions(builder_, ActivationFunctionType_RELU,
                                    FullyConnectedOptionsWeightsFormat_DEFAULT,
                                    /*keep_num_dims=*/false,
                                    asymmetric_quantize_inputs)
            .Union());
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED, registration);
    std::vector<std::vector<int>> inputs = {GetShape(input_),
                                            GetShape(weights_)};
    inputs.push_back((bias_ == kTfLiteOptionalTensor) ? std::vector<int>()
                                                      : GetShape(bias_));
    BuildInterpreter(inputs, num_threads, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false, allocate_and_delegate);
  }

  using SingleOpModel::AllocateTensors;

  void SetBias(const std::vector<T>& data) { PopulateTensor(bias_, data); }
  void SetInput(const std::vector<T>& data) { PopulateTensor(input_, data); }
  std::vector<T> GetOutput() { return ExtractVector<T>(output_); }
  std::vector<int> GetOutputShape() { return GetTensorShape(output_); }

  int input_size() { return input_size_; }
  int num_units() { return units_; }
  int num_batches() { return batches_; }
  TfLiteTensor* weight_tensor() { return interpreter_->tensor(weights_); }

 protected:
  int input_;
  int weights_;
  int bias_;
  int output_;

  int batches_;
  int units_;
  int input_size_;
};

class SparseFullyConnectedOpTest : public SingleOpTest {
 protected:
  const std::map<string, TfLiteRegistration*>& GetKernelMap() override {
    return *kKernelMap;
  }
};

struct SparseTestParam {
  std::string kernel_tag;
  bool asymmetric_quantize_input;
};

class SparseHybridFullyConnectedOpTest
    : public ::testing::TestWithParam<SparseTestParam> {
 public:
  static std::vector<string> GetKernelTags(
      const std::map<string, TfLiteRegistration*>& kernel_map) {
    std::vector<string> tags;
    tags.reserve(kernel_map.size());
    for (const auto& it : kernel_map) {
      tags.push_back(it.first);
    }
    return tags;
  }

 protected:
  const std::map<string, TfLiteRegistration*>& GetKernelMap() {
    return *kKernelMap;
  }
  TfLiteRegistration* GetRegistration() {
    return GetKernelMap().at(GetParam().kernel_tag);
  }
};

TEST_P(SparseFullyConnectedOpTest, SimpleTest) {
  std::initializer_list<float> weight_data = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  };
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {3, 10};
  weight.traversal_order = {0, 1};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  SparseFullyConnectedOpModel<float> m(
      GetRegistration(), /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 10}}, weight, weight_data);
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAre(24, 25, 26, 58, 59, 60));
}

TEST_P(SparseFullyConnectedOpTest, SimpleTestNoBias) {
  std::initializer_list<float> weight_data = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
  };
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {3, 10};
  weight.traversal_order = {0, 1};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  SparseFullyConnectedOpModel<float> m(
      GetRegistration(), /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 10}}, weight, weight_data,
      /*output=*/{TensorType_FLOAT32},
      /*bias_tensor_optional=*/true);

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAre(23, 23, 23, 57, 57, 57));
}

TEST_P(SparseFullyConnectedOpTest, SimpleTest2) {
  std::initializer_list<float> weight_data = {
      2, 4  // u = 0
  };
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {1, 2};
  weight.traversal_order = {0, 1};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  SparseFullyConnectedOpModel<float> m(
      GetRegistration(), /*units=*/1, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 2}}, weight, weight_data);
  m.SetBias({1});

  m.SetInput({
      1, 2,  // b = 0
      2, 1   // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 1));
  EXPECT_THAT(m.GetOutput(), ElementsAre(11, 9));
}

TEST_P(SparseFullyConnectedOpTest, Simple1x4Test) {
  std::initializer_list<float> weight_data = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 2
  };
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {3, 12};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {4};
  SparseFullyConnectedOpModel<float> m(GetRegistration(),
                                       /*units=*/3, /*batches=*/2,
                                       /*input=*/{TensorType_FLOAT32, {2, 12}},
                                       weight, weight_data);
  m.SetBias({1, 2, 3});

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10, 11,  12,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10, -11, 12,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAre(289, 290, 291, 81, 82, 83));
}

TEST_P(SparseFullyConnectedOpTest, Simple1x4TestNoBias) {
  std::initializer_list<float> weight_data = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 2
  };
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {3, 12};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {4};
  SparseFullyConnectedOpModel<float> m(GetRegistration(),
                                       /*units=*/3, /*batches=*/2,
                                       /*input=*/{TensorType_FLOAT32, {2, 12}},
                                       weight, weight_data,
                                       /*output=*/{TensorType_FLOAT32},
                                       /*bias_tensor_optional=*/true);
  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10, 11,  12,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10, -11, 12,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAre(288, 288, 288, 80, 80, 80));
}

TEST_P(SparseFullyConnectedOpTest, Simple1x4TestMultiThreaded) {
  std::initializer_list<float> weight_data = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 2
  };
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {3, 12};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {4};
  for (int num_threads = 1; num_threads <= 4; num_threads++) {
    SparseFullyConnectedOpModel<float> m(
        GetRegistration(),
        /*units=*/3, /*batches=*/2,
        /*input=*/{TensorType_FLOAT32, {2, 12}}, weight, weight_data,
        /*output=*/{TensorType_FLOAT32},
        /*bias_tensor_optional=*/false, /*num_threads=*/num_threads);
    m.SetBias({1, 2, 3});

    m.SetInput({
        1, 2, 3, 4, 5, 6, 7, 8,  -9, -10, 11,  12,  // b = 0
        1, 2, 3, 4, 5, 6, 7, -8, 9,  -10, -11, 12,  // b = 1
    });

    ASSERT_EQ(m.Invoke(), kTfLiteOk);

    EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
    EXPECT_THAT(m.GetOutput(), ElementsAre(289, 290, 291, 81, 82, 83));
  }
}

TEST_P(SparseFullyConnectedOpTest, Simple1x4TestMultiThreadedMoreBatches) {
  std::initializer_list<float> weight_data = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 0
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 1
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,  // u = 2
  };
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {3, 12};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {4};
  for (int num_threads = 1; num_threads <= 4; num_threads++) {
    SparseFullyConnectedOpModel<float> m(
        GetRegistration(),
        /*units=*/3, /*batches=*/6,
        /*input=*/{TensorType_FLOAT32, {6, 12}}, weight, weight_data,
        /*output=*/{TensorType_FLOAT32},
        /*bias_tensor_optional=*/false, /*num_threads=*/num_threads);
    m.SetBias({1, 2, 3});

    m.SetInput({
        1, 2, 3, 4, 5, 6, 7, 8,  -9, -10, 11,  12,  // b = 0
        1, 2, 3, 4, 5, 6, 7, -8, 9,  -10, -11, 12,  // b = 1
        1, 2, 3, 4, 5, 6, 7, 8,  -9, -10, 11,  12,  // b = 2
        1, 2, 3, 4, 5, 6, 7, -8, 9,  -10, -11, 12,  // b = 3
        1, 2, 3, 4, 5, 6, 7, 8,  -9, -10, 11,  12,  // b = 4
        1, 2, 3, 4, 5, 6, 7, -8, 9,  -10, -11, 12,  // b = 5
    });

    ASSERT_EQ(m.Invoke(), kTfLiteOk);

    EXPECT_THAT(m.GetOutputShape(), ElementsAre(6, 3));
    EXPECT_THAT(m.GetOutput(), ElementsAre(289, 290, 291,  // b = 0
                                           81, 82, 83,     // b = 1
                                           289, 290, 291,  // b = 2
                                           81, 82, 83,     // b = 3
                                           289, 290, 291,  // b = 4
                                           81, 82, 83      // b = 5
                                           ));
  }
}

TEST(SparseFullyConnectedReferenceTest, Supports2x2BlockSparseWeights) {
  std::initializer_list<float> weight_data = {
      1, 0, 2, 3,  // u = 0
      0, 4, 0, 0,  // u = 1
      0, 0, 5, 0,  // u = 2
      0, 0, 0, 6,  // u = 3
  };
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {4, 4};
  weight.traversal_order = {0, 1, 2, 3};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {0, 1};
  weight.block_size = {2, 2};
  SparseFullyConnectedOpModel<float> m(
      ops::builtin::Register_FULLY_CONNECTED_REF(),
      /*units=*/4, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 4}}, weight, weight_data);
  m.SetBias({1, 2, 3, 4});
  m.SetInput({
      1,
      2,
      3,
      4,  // b = 0
      4,
      3,
      2,
      1,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 4));
  EXPECT_THAT(m.GetOutput(), ElementsAre(20, 10, 18, 28, 12, 14, 13, 10));
}

TEST_P(SparseFullyConnectedOpTest,
       RejectsMismatchedDimMetadataAndTraversalOrderSize) {
  std::initializer_list<float> weight_data = {
      1, 2, 3, 4,  // u = 0
      5, 6, 7, 8,  // u = 1
  };
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {2, 4};
  weight.traversal_order = {0, 1};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  SparseFullyConnectedOpModel<float> m(
      GetRegistration(), /*units=*/2, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, 4}}, weight, weight_data);
  m.SetBias({1, 2});
  m.SetInput({1, 2, 3, 4});

  // Truncate dim_metadata_size so it does not match traversal_order->size.
  TfLiteTensor* filter_tensor = m.weight_tensor();
  ASSERT_NE(filter_tensor, nullptr);
  ASSERT_NE(filter_tensor->sparsity, nullptr);
  const int original_dim_metadata_size =
      filter_tensor->sparsity->dim_metadata_size;
  filter_tensor->sparsity->dim_metadata_size = 1;

  EXPECT_EQ(m.Invoke(), kTfLiteError);
  filter_tensor->sparsity->dim_metadata_size = original_dim_metadata_size;
}

TEST_P(SparseHybridFullyConnectedOpTest, SparseHybrid1x16Test) {
  std::initializer_list<float> weight_data = {
      /* 1st row */
      1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 10.1, 11.11, 12.12, 13.13,
      14.14, 15.15, 16.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9,
      10.1, 11.11, 12.12, 13.13, 14.14, 15.15, 16.16,
      /* 2nd row */
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, -1.1, -2.2, -3.3, -4.4, -5.5, -6.6, -7.7, -8.8, -9.9, -10.1, -11.11,
      -12.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      /* 3rd row */
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 1.1, -2.2, 3.3, -4.4, 5.5, -6.6, 7.7, -8.8, 9.9, -10.1, 11.11,
      -12.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      /* 4th row */
      -1.1, 2.2, -3.3, 4.4, -5.5, 6.6, -7.7, 8.8, -9.9, 10.1, -11.11, 12.12,
      -13.13, 14.14, -15.15, 16.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.1, 2.2, -3.3, 4.4, -5.5, 6.6, -7.7,
      8.8, -9.9, 10.1, -11.11, 12.12, 0.0, 0.0, 0.0, 0.0};
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {4, 48};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {16};
  SparseFullyConnectedOpModel<float> m(
      GetRegistration(),
      /*units=*/4, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 48}}, weight, weight_data,
      /*output=*/{TensorType_FLOAT32},
      /*bias_tensor_optional=*/false, /*num_threads)=*/1,
      /*symmetric_quantize_weights=*/true,
      /*asymmetric_quantize_inputs=*/GetParam().asymmetric_quantize_input);
  m.SetBias({1, 2, 3, 4});
  m.SetInput({
      1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
      1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
      1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
      1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
      1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,  // b = 0
      2.5,  0.0,  -2.1, 0.0,  3.0,  0.0,  -1.3, 0.0,  1.3,  0.0,
      -1.1, 0.0,  2.0,  0.0,  -1.7, 0.0,  1.9,  0.0,  -1.5, 0.0,
      0.5,  0.0,  -0.7, 0.0,  0.8,  0.0,  -0.3, 0.0,  2.8,  0.0,
      -2.8, 0.0,  1.1,  -2.3, 1.9,  -1.9, 2.1,  -0.5, 2.4,  -0.1,
      1.0,  -2.5, 0.7,  -1.9, 0.2,  0.1,  0.2,  0.3,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 4));
  std::vector<float> expected = {0,      7.4715, 85.8359, 0,
                                 5.9655, 3.0520, 1.9480,  0};
  if (GetParam().asymmetric_quantize_input) {
    expected = {0, 7.4500, 85.5111, 0, 5.9750, 2.8856, 2.1144, 0};
  }
  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(expected, 1e-3)));
}

TEST_P(SparseHybridFullyConnectedOpTest, SparseHybrid1x16TestMultiThreaded) {
  std::initializer_list<float> weight_data = {
      /* 1st row */
      1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 10.1, 11.11, 12.12, 13.13,
      14.14, 15.15, 16.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9,
      10.1, 11.11, 12.12, 13.13, 14.14, 15.15, 16.16,
      /* 2nd row */
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, -1.1, -2.2, -3.3, -4.4, -5.5, -6.6, -7.7, -8.8, -9.9, -10.1, -11.11,
      -12.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      /* 3rd row */
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 1.1, -2.2, 3.3, -4.4, 5.5, -6.6, 7.7, -8.8, 9.9, -10.1, 11.11,
      -12.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      /* 4th row */
      -1.1, 2.2, -3.3, 4.4, -5.5, 6.6, -7.7, 8.8, -9.9, 10.1, -11.11, 12.12,
      -13.13, 14.14, -15.15, 16.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.1, 2.2, -3.3, 4.4, -5.5, 6.6, -7.7,
      8.8, -9.9, 10.1, -11.11, 12.12, 0.0, 0.0, 0.0, 0.0};
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {4, 48};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {16};
  for (int num_threads = 1; num_threads <= 4; ++num_threads) {
    SparseFullyConnectedOpModel<float> m(
        GetRegistration(),
        /*units=*/4, /*batches=*/4,
        /*input=*/{TensorType_FLOAT32, {4, 48}}, weight, weight_data,
        /*output=*/{TensorType_FLOAT32},
        /*bias_tensor_optional=*/false, /*num_threads=*/num_threads,
        /*symmetric_quantize_weights=*/true,
        /*asymmetric_quantize_inputs=*/GetParam().asymmetric_quantize_input);
    m.SetBias({1, 2, 3, 4});
    m.SetInput({
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,  // b = 0
        2.5,  0.0,  -2.1, 0.0,  3.0,  0.0,  -1.3, 0.0,  1.3,  0.0,
        -1.1, 0.0,  2.0,  0.0,  -1.7, 0.0,  1.9,  0.0,  -1.5, 0.0,
        0.5,  0.0,  -0.7, 0.0,  0.8,  0.0,  -0.3, 0.0,  2.8,  0.0,
        -2.8, 0.0,  1.1,  -2.3, 1.9,  -1.9, 2.1,  -0.5, 2.4,  -0.1,
        1.0,  -2.5, 0.7,  -1.9, 0.2,  0.1,  0.2,  0.3,  // b = 1
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,
        1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0, 1.0,  -1.0,  // b = 2
        2.5,  0.0,  -2.1, 0.0,  3.0,  0.0,  -1.3, 0.0,  1.3,  0.0,
        -1.1, 0.0,  2.0,  0.0,  -1.7, 0.0,  1.9,  0.0,  -1.5, 0.0,
        0.5,  0.0,  -0.7, 0.0,  0.8,  0.0,  -0.3, 0.0,  2.8,  0.0,
        -2.8, 0.0,  1.1,  -2.3, 1.9,  -1.9, 2.1,  -0.5, 2.4,  -0.1,
        1.0,  -2.5, 0.7,  -1.9, 0.2,  0.1,  0.2,  0.3,  // b = 3
    });

    ASSERT_EQ(m.Invoke(), kTfLiteOk);

    EXPECT_THAT(m.GetOutputShape(), ElementsAre(4, 4));
    std::vector<float> expected = {
        0, 7.4715, 85.8359, 0, 5.9655, 3.0520, 1.9480, 0,
        0, 7.4715, 85.8359, 0, 5.9655, 3.0520, 1.9480, 0};
    if (GetParam().asymmetric_quantize_input) {
      expected = {
          0, 7.4500, 85.5111, 0, 5.9750, 2.8856, 2.1144, 0,
          0, 7.4500, 85.5111, 0, 5.9750, 2.8856, 2.1144, 0,
      };
    }
    EXPECT_THAT(m.GetOutput(),
                ElementsAreArray(ArrayFloatNear(expected, 1e-3)));
  }
}

TEST_P(SparseHybridFullyConnectedOpTest, SparseHybrid1x16PerChannelTest) {
  std::vector<float> weight_data = {
      1,  2,  3,  4,  -1, -2, -3, -4, 1,  2,  3,  4, -4, -3, -2, -1,  // u = 0
      0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 0,  0,  0,  0,   // u = 1
      -1, -2, -3, -4, 4,  3,  2,  1,  -1, -2, -3, 4, 1,  2,  3,  4,   // u = 2
  };
  TensorData weight = {TensorType_INT8,
                       {3, 16},
                       0.0,
                       0.0,
                       0.0,
                       0,
                       true,
                       {4.0 / 127.0, 1.0 / 127.0, 4.0 / 127.0},
                       {0, 0, 0}};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {16};
  SparseFullyConnectedOpModel<float> m(
      GetRegistration(),
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 16}, 0, 0, 1}, weight, weight_data,
      /*output=*/{TensorType_FLOAT32, {}, 0, 0, 1});

  m.SetBias({1, 2, 3});
  m.SetInput({
      1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,  // b = 0
      4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {10.9061, 2, 25.0938, 0, 2, 20.9691}, 1e-3)));
}

TEST_P(SparseHybridFullyConnectedOpTest, RejectsWeightsWithZeroPoints) {
  // The hybrid kernels don't apply filter zero points.
  TensorData weight = {TensorType_INT8,
                       {3, 16},
                       0.0,
                       0.0,
                       0.0,
                       0,
                       true,
                       {4.0 / 127.0, 1.0 / 127.0, 4.0 / 127.0},
                       {0, 1, 0}};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {16};
  SparseFullyConnectedOpModel<float> m(
      GetRegistration(),
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_FLOAT32, {2, 16}, 0, 0, 1}, weight,
      /*weights_data=*/std::vector<float>(3 * 16, 1.0f),
      /*output=*/{TensorType_FLOAT32, {}, 0, 0, 1},
      /*bias_tensor_optional=*/false, /*num_threads=*/1,
      /*symmetric_quantize_weights=*/false,
      /*asymmetric_quantize_inputs=*/GetParam().asymmetric_quantize_input,
      /*allocate_and_delegate=*/false);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(SparseFullyConnectedOptimizedTest, RejectsBlockIndexOutsideInput) {
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {2, 16};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {4};
  SparseFullyConnectedOpModel<float> m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(), /*units=*/2,
      /*batches=*/1, /*input=*/{TensorType_FLOAT32, {1, 16}}, weight,
      /*weights_data=*/std::vector<float>(2 * 16, 1.0f));
  m.SetBias({0, 0});
  m.SetInput(std::vector<float>(16, 1.0f));
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  TfLiteTensor* filter = m.weight_tensor();
  ASSERT_NE(filter, nullptr);
  ASSERT_NE(filter->sparsity, nullptr);
  TfLiteIntArray* indices = filter->sparsity->dim_metadata[1].array_indices;
  ASSERT_EQ(indices->size, 8);
  const int original_index = indices->data[1];
  // An index names a block of 4 input elements, so 16 input elements only
  // allow the indices 0 to 3.
  for (int invalid_index : {4, 12, -1}) {
    SCOPED_TRACE(invalid_index);
    indices->data[1] = invalid_index;
    EXPECT_EQ(m.Invoke(), kTfLiteError);
  }
  indices->data[1] = original_index;
  EXPECT_EQ(m.Invoke(), kTfLiteOk);
}

TEST(SparseFullyConnectedOptimizedTest, RejectsMalformedSegments) {
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {2, 4};
  weight.traversal_order = {0, 1};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  SparseFullyConnectedOpModel<float> m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(), /*units=*/2,
      /*batches=*/1, /*input=*/{TensorType_FLOAT32, {1, 4}}, weight,
      /*weights_data=*/{1, 2, 3, 4, 5, 6, 7, 8});
  m.SetBias({1, 2});
  m.SetInput({1, 2, 3, 4});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  TfLiteTensor* filter = m.weight_tensor();
  ASSERT_NE(filter, nullptr);
  ASSERT_NE(filter->sparsity, nullptr);
  TfLiteIntArray* segments = filter->sparsity->dim_metadata[1].array_segments;
  ASSERT_EQ(segments->size, 3);
  ASSERT_THAT(std::vector<int>(segments->data, segments->data + 3),
              ElementsAre(0, 4, 8));

  // The segments must start at 0, never decrease and end at the number of
  // indices.
  const std::vector<std::vector<int>> malformed_segments = {
      {0, 4, 3}, {1, 4, 8}, {0, 4, 7}};
  for (const std::vector<int>& malformed : malformed_segments) {
    SCOPED_TRACE(::testing::PrintToString(malformed));
    std::copy(malformed.begin(), malformed.end(), segments->data);
    EXPECT_EQ(m.Invoke(), kTfLiteError);
  }
  const std::vector<int> original_segments = {0, 4, 8};
  std::copy(original_segments.begin(), original_segments.end(), segments->data);
  EXPECT_EQ(m.Invoke(), kTfLiteOk);
}

TEST_P(SparseHybridFullyConnectedOpTest, RejectsMalformedSegments) {
  TensorData weight = {};
  weight.type = TensorType_FLOAT32;
  weight.shape = {4, 16};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {16};
  SparseFullyConnectedOpModel<float> m(
      GetRegistration(),
      /*units=*/4, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, 16}}, weight,
      /*weights_data=*/std::vector<float>(4 * 16, 1.0f),
      /*output=*/{TensorType_FLOAT32},
      /*bias_tensor_optional=*/false, /*num_threads=*/1,
      /*symmetric_quantize_weights=*/true,
      /*asymmetric_quantize_inputs=*/GetParam().asymmetric_quantize_input,
      /*allocate_and_delegate=*/false);

  TfLiteTensor* filter = m.weight_tensor();
  ASSERT_NE(filter, nullptr);
  ASSERT_NE(filter->sparsity, nullptr);
  TfLiteIntArray* segments = filter->sparsity->dim_metadata[1].array_segments;
  ASSERT_EQ(segments->size, 5);
  ASSERT_EQ(filter->sparsity->dim_metadata[1].array_indices->size, 4);

  // The ledger holds one count for each row and one entry for each index.
  // These segments would describe 8 indices where the model has 4.
  const std::vector<int> malformed = {0, 4, 0, 4, 4};
  std::copy(malformed.begin(), malformed.end(), segments->data);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

// TODO(b/148391360): Add tests for unsupported sparsity format.
// TEST_P(SparseFullyConnectedOpTest, TestUnsupportedSparsityFormat)

INSTANTIATE_TEST_SUITE_P(
    SparseFullyConnectedOpTest, SparseFullyConnectedOpTest,
    ::testing::ValuesIn(SingleOpTest::GetKernelTags(*kKernelMap)));

std::vector<SparseTestParam> GenerateSparseTestParam(
    std::vector<std::string> kernel_tags) {
  std::vector<SparseTestParam> test_params;
  for (const std::string& kernel_tag : kernel_tags) {
    test_params.push_back({kernel_tag, false});
    test_params.push_back({kernel_tag, true});
  }
  return test_params;
}

INSTANTIATE_TEST_SUITE_P(SparseHybridFullyConnectedOpTest,
                         SparseHybridFullyConnectedOpTest,
                         ::testing::ValuesIn(GenerateSparseTestParam(
                             SingleOpTest::GetKernelTags(*kKernelMap))));

class SparseQuantizedFullyConnectedOpModel
    : public SparseFullyConnectedOpModel<float> {
 public:
  using SparseFullyConnectedOpModel::SparseFullyConnectedOpModel;
  void SetBias(const std::vector<float>& data) {
    QuantizeAndPopulate<int32_t>(bias_, data);
  }
  void SetInput(const std::vector<float>& data) {
    QuantizeAndPopulate<int8_t>(input_, data);
  }
  std::vector<int8_t> GetOutput() { return ExtractVector<int8_t>(output_); }
};

class SparseQuantizedFullyConnectedOpTest : public SingleOpTest {
 protected:
  const std::map<string, TfLiteRegistration*>& GetKernelMap() override {
    return *kKernelMap;
  }
};

TEST_P(SparseQuantizedFullyConnectedOpTest, Simple1x16Test) {
  std::vector<float> weight_data = {
      1,  2,  3,  4,  -1, -2, -3, -4, 1,  2,  3,  4, -4, -3, -2, -1,  // u = 0
      0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 0,  0,  0,  0,   // u = 1
      -1, -2, -3, -4, 4,  3,  2,  1,  -1, -2, -3, 4, 1,  2,  3,  4,   // u = 2
  };
  TensorData weight = {TensorType_INT8, {3, 16}, 0, 0, 1};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {16};
  SparseQuantizedFullyConnectedOpModel m(
      GetRegistration(),
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_INT8, {2, 16}, 0, 0, 1}, weight, weight_data,
      /*output=*/{TensorType_INT8, {}, 0, 0, 1});

  m.SetBias({1, 2, 3});
  m.SetInput({
      1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,  // b = 0
      4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAre(11, 2, 25, 0, 2, 21));
}

TEST_P(SparseQuantizedFullyConnectedOpTest, Simple1x16TestNoBias) {
  std::vector<float> weight_data = {
      1,  2,  3,  4,  -1, -2, -3, -4, 1,  2,  3,  4, -4, -3, -2, -1,  // u = 0
      0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 0,  0,  0,  0,   // u = 1
      -1, -2, -3, -4, 4,  3,  2,  1,  -1, -2, -3, 4, 1,  2,  3,  4,   // u = 2
  };
  TensorData weight = {TensorType_INT8, {3, 16}, 0, 0, 1};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {16};
  SparseQuantizedFullyConnectedOpModel m(
      GetRegistration(),
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_INT8, {2, 16}, 0, 0, 1}, weight, weight_data,
      /*output=*/{TensorType_INT8, {}, 0, 0, 1}, /*bias_tensor_optional=*/true);

  m.SetInput({
      1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,  // b = 0
      4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAre(10, 0, 22, 0, 0, 18));
}

TEST_P(SparseQuantizedFullyConnectedOpTest, Simple1x16TestScaledInputOutput) {
  std::initializer_list<float> weight_data = {
      0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
      0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
      0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
      0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
      0,     0,     0,     0,     0,     0,     0,     0,  // u = 0
      0.28,  0.27,  0.40,  0.38,  -0.16, -0.14, -0.12, 0.03,  0.11,  0.22,
      0.02,  0.27,  0.22,  -0.39, 0.09,  -0.27, 0,     0,     0,     0,
      0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
      0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
      0,     0,     0,     0,     0,     0,     0,     0,  // u = 1
      0.06,  0.43,  -0.03, -0.30, -0.09, 0.49,  0.11,  0.24,  -0.21, 0.14,
      -0.18, 0.84,  0.10,  -0.20, -0.51, -0.12, 0.11,  0.02,  -0.09, -0.01,
      -0.31, 0.28,  -0.08, 0.32,  0.77,  0.69,  0.45,  -0.20, 0.21,  -0.07,
      -0.46, -0.20, 0,     0,     0,     0,     0,     0,     0,     0,
      0,     0,     0,     0,     0,     0,     0,     0,  // u = 2
  };
  TensorData weight = {TensorType_INT8, {3, 48}, 0, 0, 0.014362592250108719};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {16};
  SparseQuantizedFullyConnectedOpModel m(
      GetRegistration(),
      /*units=*/3, /*batches=*/1,
      /*input=*/{TensorType_INT8, {1, 48}, 0, 0, 0.01739450730383396, -128},
      weight, weight_data,
      /*output=*/{TensorType_INT8, {}, 0, 0, 0.08671142160892487, -52});
  m.SetBias({-0.21742193, -0.38303897, -0.2735016});
  m.SetInput(
      {0.15919347, 0.7385435,  0.01092399, 2.1284404,  0.39123753, 0.01069902,
       0.6752592,  0.15486322, 0.,         0.,         0.16048427, 0.33702788,
       0.,         1.1263783,  0.,         0.,         0.,         0.,
       0.5067856,  0.,         0.,         0.,         0.01031927, 0.,
       0.,         0.07268289, 0.02804407, 0.710703,   0.35505712, 0.15339729,
       0.,         0.,         0.5485122,  0.10860074, 0.01710763, 0.08116849,
       0.05225316, 0.03152719, 0.8149394,  0.6554623,  0.0311714,  0.02122466,
       0.995122,   0.06201557, 0.16699032, 0.,         0.,         0.06638951});

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(1, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAre(-52, -50, -52));
}

TEST_P(SparseQuantizedFullyConnectedOpTest,
       Simple1x16PerChannelQuantizationTest) {
  std::vector<float> weight_data = {
      1,  2,  3,  4,  -1, -2, -3, -4, 1,  2,  3,  4, -4, -3, -2, -1,  // u = 0
      0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 0,  0,  0,  0,   // u = 1
      -1, -2, -3, -4, 4,  3,  2,  1,  -1, -2, -3, 4, 1,  2,  3,  4,   // u = 2
  };
  TensorData weight = {TensorType_INT8,
                       {3, 16},
                       0.0,
                       0.0,
                       0.0,
                       0,
                       true,
                       {4.0 / 127.0, 1.0 / 127.0, 4.0 / 127.0},
                       {0, 0, 0}};
  weight.traversal_order = {0, 1, 2};
  weight.format = {kTfLiteDimDense, kTfLiteDimSparseCSR};
  weight.block_map = {1};
  weight.block_size = {16};
  SparseQuantizedFullyConnectedOpModel m(
      GetRegistration(),
      /*units=*/3, /*batches=*/2,
      /*input=*/{TensorType_INT8, {2, 16}, 0, 0, 1}, weight, weight_data,
      /*output=*/{TensorType_INT8, {}, 0, 0, 1});

  m.SetBias({1, 2, 3});
  m.SetInput({
      1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,  // b = 0
      4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 1,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3));
  EXPECT_THAT(m.GetOutput(), ElementsAre(11, 1, 25, 0, 1, 21));
}

TEST(FullyConnectedInt16FilterInt16IndexingTest, AcceptsLargeSafeShapes) {
  Interpreter interpreter;
  TfLiteContext* context = interpreter.primary_subgraph().context();
  const RuntimeShape filter_shape({std::numeric_limits<int>::max(), 1});
  const RuntimeShape output_shape({1, std::numeric_limits<int>::max()});

  EXPECT_EQ(ops::builtin::fully_connected::ValidateInt16FilterInt16Indexing(
                context, filter_shape, output_shape),
            kTfLiteOk);
}

TEST(FullyConnectedInt16FilterInt16IndexingTest, RejectsBatchCountOverflow) {
  Interpreter interpreter;
  TfLiteContext* context = interpreter.primary_subgraph().context();
  const RuntimeShape filter_shape({1, 1});
  const RuntimeShape output_shape({65536, 65536, 1});

  EXPECT_EQ(ops::builtin::fully_connected::ValidateInt16FilterInt16Indexing(
                context, filter_shape, output_shape),
            kTfLiteError);
}

TEST(FullyConnectedInt16FilterInt16IndexingTest, RejectsShapeProductOverflow) {
  Interpreter interpreter;
  TfLiteContext* context = interpreter.primary_subgraph().context();
  const int kMaxInt = std::numeric_limits<int>::max();
  const RuntimeShape filter_shape({1, 1});
  const RuntimeShape output_shape({kMaxInt, kMaxInt, kMaxInt, 1});

  EXPECT_EQ(ops::builtin::fully_connected::ValidateInt16FilterInt16Indexing(
                context, filter_shape, output_shape),
            kTfLiteError);
}

// Builds a FullyConnected carrying an opaque `quant_spec`.
//
// The a4w2 DRQ contracts (`cint2_fp32_int4_e8m0_drq` and
// `int2_fp32_int4_e8m0_drq`) are selected by that string alone: nothing in the
// tensor types distinguishes them from a standard hybrid FullyConnected, or
// from each other, so these tests drive the op through the flatbuffer rather
// than through the higher level helpers above.
class QuantSpecFullyConnectedOpModel : public SingleOpModel {
 public:
  QuantSpecFullyConnectedOpModel(int units, int batches,
                                 const TensorData& input,
                                 const TensorData& weights,
                                 const std::string& spec_name,
                                 float act_dilation,
                                 bool corrupt_quant_spec = false)
      : batches_(batches), units_(units) {
    input_ = AddInput(input);
    weights_ = AddInput(weights);
    bias_ = AddInput({TensorType_FLOAT32, {units_}});
    output_ = AddOutput({TensorType_FLOAT32});

    flexbuffers::Builder fbb;
    const size_t map_start = fbb.StartMap();
    fbb.String("spec", spec_name);
    fbb.Double("act_dilation", act_dilation);
    fbb.EndMap(map_start);
    fbb.Finish();
    std::vector<uint8_t> payload = fbb.GetBuffer();
    if (corrupt_quant_spec) {
      // Truncating the payload leaves the trailing byte-width/type bytes that
      // the flexbuffer root is located from pointing outside the buffer.
      payload.resize(payload.size() / 2);
    }

    const auto quant_spec = builder_.CreateVector(payload);
    const auto options =
        CreateFullyConnectedOptions(builder_, ActivationFunctionType_NONE,
                                    FullyConnectedOptionsWeightsFormat_DEFAULT,
                                    /*keep_num_dims=*/false,
                                    /*asymmetric_quantize_inputs=*/false,
                                    TensorType_FLOAT32, quant_spec)
            .Union();
    SetBuiltinOp(BuiltinOperator_FULLY_CONNECTED,
                 BuiltinOptions_FullyConnectedOptions, options);
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED,
        ops::builtin::Register_FULLY_CONNECTED_REF());
    // The reference kernel is the point of these tests, so no delegate.
    BuildInterpreter({GetShape(input_), GetShape(weights_), GetShape(bias_)},
                     /*num_threads=*/1, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false, /*allocate_and_delegate=*/false);
  }

  using SingleOpModel::AllocateTensors;

  void SetBias(const std::vector<float>& f) { PopulateTensor(bias_, f); }
  void SetInput(const std::vector<float>& f) { PopulateTensor(input_, f); }

  // Writes raw 2 bit codes. The grid they map to is defined by the spec, which
  // the symmetric quantize-and-populate helpers know nothing about.
  void SetRawWeights(const std::vector<int8_t>& codes) {
    PopulateTensor2bit(weights_, /*offset=*/0, codes.data(),
                       codes.data() + codes.size());
  }
  void SetRawInt8Weights(const std::vector<int8_t>& codes) {
    PopulateTensor(weights_, codes);
  }

  std::vector<float> GetOutput() { return ExtractVector<float>(output_); }

 protected:
  int input_;
  int weights_;
  int bias_;
  int output_;
  int batches_;
  int units_;
};

constexpr int kA4W2TestBlockSize = 32;

TEST(A4W2DrqFullyConnectedTest, MatchesHandComputedResult) {
  // One block of 32, two output channels.
  const std::vector<float> per_channel_scales = {0.5f, 0.25f};
  QuantSpecFullyConnectedOpModel m(
      /*units=*/2, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, kA4W2TestBlockSize}},
      /*weights=*/
      {TensorType_INT2,
       {2, kA4W2TestBlockSize},
       /*min=*/0.0f,
       /*max=*/0.0f,
       /*scale=*/0.0f,
       /*zero_point=*/0,
       /*per_channel_quantization=*/true,
       per_channel_scales,
       /*per_channel_quantization_offsets=*/{0, 0},
       /*channel_index=*/0},
      /*spec_name=*/"cint2_fp32_int4_e8m0_drq", /*act_dilation=*/1.5f);
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);

  // max_abs is 8, so raw_scale = 8 / (7 + 1.5) = 0.941..., which rounds up to
  // the power of two 2^0 = 1. Every input is then an exact 4 bit code.
  std::vector<float> input(kA4W2TestBlockSize, 1.0f);
  input[0] = -8.0f;
  m.SetInput(input);

  // Channel 0 is all code 1, channel 1 is all code -2. The kernel reconstructs
  // them as (code + 0.5) * per_channel_scale.
  std::vector<int8_t> weights(kA4W2TestBlockSize, 1);
  weights.insert(weights.end(), kA4W2TestBlockSize, -2);
  m.SetRawWeights(weights);

  m.SetBias({1.0f, 2.0f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  // Channel 0: sum(q_a * 1.5) = (-8 * 1.5) + (31 * 1.5) = 34.5
  //            out = 1.0 * 0.5 * 34.5 + 1.0 = 18.25
  // Channel 1: sum(q_a * -1.5) = (-8 * -1.5) + (31 * -1.5) = -34.5
  //            out = 1.0 * 0.25 * -34.5 + 2.0 = -6.625
  EXPECT_THAT(m.GetOutput(), ElementsAre(18.25f, -6.625f));
}

TEST(A4W2DrqFullyConnectedTest, NonCenteredMatchesHandComputedResult) {
  // Same activations as above, but under the plain int2 contract the weight
  // codes dequantize to code * per_channel_scale, with no half step offset.
  const std::vector<float> per_channel_scales = {0.5f, 0.25f};
  QuantSpecFullyConnectedOpModel m(
      /*units=*/2, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, kA4W2TestBlockSize}},
      /*weights=*/
      {TensorType_INT2,
       {2, kA4W2TestBlockSize},
       /*min=*/0.0f,
       /*max=*/0.0f,
       /*scale=*/0.0f,
       /*zero_point=*/0,
       /*per_channel_quantization=*/true,
       per_channel_scales,
       /*per_channel_quantization_offsets=*/{0, 0},
       /*channel_index=*/0},
      /*spec_name=*/"int2_fp32_int4_e8m0_drq", /*act_dilation=*/1.5f);
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);

  // max_abs is 8, so the activation scale is 1 and the codes are exact.
  std::vector<float> input(kA4W2TestBlockSize, 1.0f);
  input[0] = -8.0f;
  m.SetInput(input);

  // Channel 0 is all code 1. Channel 1 uses the most negative code, -2, which
  // the full int2 range admits, against the -8 activation and -1 elsewhere.
  std::vector<int8_t> weights(kA4W2TestBlockSize, 1);
  weights.push_back(-2);
  weights.insert(weights.end(), kA4W2TestBlockSize - 1, -1);
  m.SetRawWeights(weights);

  m.SetBias({1.0f, 2.0f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  // Channel 0: sum(q_a * 1) = -8 + 31 = 23
  //            out = 1.0 * 0.5 * 23 + 1.0 = 12.5
  // Channel 1: sum(q_a * w) = (-8 * -2) + (31 * -1) = -15
  //            out = 1.0 * 0.25 * -15 + 2.0 = -1.75
  EXPECT_THAT(m.GetOutput(), ElementsAre(12.5f, -1.75f));
}

TEST(A4W2DrqFullyConnectedTest, RejectsNonZeroStoredZeroPoint) {
  // The weight offset is defined by the contract. A per-channel zero point
  // cannot hold the -0.5 of the centered grid, so the stored one must be 0 for
  // every contract; anything else means the producer and the contract
  // disagree about the grid.
  for (const char* spec_name :
       {"cint2_fp32_int4_e8m0_drq", "int2_fp32_int4_e8m0_drq"}) {
    SCOPED_TRACE(spec_name);
    QuantSpecFullyConnectedOpModel m(
        /*units=*/2, /*batches=*/1,
        /*input=*/{TensorType_FLOAT32, {1, kA4W2TestBlockSize}},
        /*weights=*/
        {TensorType_INT2,
         {2, kA4W2TestBlockSize},
         0.0f,
         0.0f,
         0.0f,
         0,
         /*per_channel_quantization=*/true,
         {0.5f, 0.25f},
         /*per_channel_quantization_offsets=*/{0, -1},
         0},
        spec_name, /*act_dilation=*/1.5f);
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
}

TEST(A4W2DrqFullyConnectedTest, RejectsUnimplementedSpec) {
  // schema.fbs requires a runtime that does not implement the named contract
  // to reject the op rather than silently fall back to standard hybrid
  // quantization, which would produce plausible but wrong numbers.
  QuantSpecFullyConnectedOpModel m(
      /*units=*/2, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, kA4W2TestBlockSize}},
      /*weights=*/
      {TensorType_INT2,
       {2, kA4W2TestBlockSize},
       0.0f,
       0.0f,
       0.0f,
       0,
       /*per_channel_quantization=*/true,
       {0.5f, 0.25f},
       {0, 0},
       0},
      /*spec_name=*/"a4w2_drq_v99", /*act_dilation=*/1.5f);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(A4W2DrqFullyConnectedTest, RejectsMalformedQuantSpec) {
  QuantSpecFullyConnectedOpModel m(
      /*units=*/2, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, kA4W2TestBlockSize}},
      /*weights=*/
      {TensorType_INT2,
       {2, kA4W2TestBlockSize},
       0.0f,
       0.0f,
       0.0f,
       0,
       /*per_channel_quantization=*/true,
       {0.5f, 0.25f},
       {0, 0},
       0},
      /*spec_name=*/"cint2_fp32_int4_e8m0_drq", /*act_dilation=*/1.5f,
      /*corrupt_quant_spec=*/true);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(A4W2DrqFullyConnectedTest, RejectsInt8Filter) {
  // The kernel unpacks the filter as 2 bit values, so an int8 filter would
  // make it read four times past the end of the buffer. `is_hybrid` alone does
  // not exclude it, so `Prepare` has to.
  QuantSpecFullyConnectedOpModel m(
      /*units=*/2, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, kA4W2TestBlockSize}},
      /*weights=*/
      {TensorType_INT8,
       {2, kA4W2TestBlockSize},
       0.0f,
       0.0f,
       0.0f,
       0,
       /*per_channel_quantization=*/true,
       {0.5f, 0.25f},
       {0, 0},
       0},
      /*spec_name=*/"cint2_fp32_int4_e8m0_drq", /*act_dilation=*/1.5f);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(A4W2DrqFullyConnectedTest, RejectsInputSizeThatIsNotAWholeNumberOfBlocks) {
  // 48 is not a multiple of the 32 element block size; without this check the
  // kernel would silently drop the trailing 16 elements of every row.
  constexpr int kInputSize = 48;
  QuantSpecFullyConnectedOpModel m(
      /*units=*/2, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, kInputSize}},
      /*weights=*/
      {TensorType_INT2,
       {2, kInputSize},
       0.0f,
       0.0f,
       0.0f,
       0,
       /*per_channel_quantization=*/true,
       {0.5f, 0.25f},
       {0, 0},
       0},
      /*spec_name=*/"cint2_fp32_int4_e8m0_drq", /*act_dilation=*/1.5f);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

// `act_dilation` comes out of the model buffer and lands in the denominator of
// the activation scale, so values that make that denominator non-positive, or
// that are not finite, have to be rejected rather than producing inf/NaN
// scales and silently poisoning every output.
TEST(A4W2DrqFullyConnectedTest, RejectsActDilationThatCollapsesTheScale) {
  QuantSpecFullyConnectedOpModel m(
      /*units=*/2, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, kA4W2TestBlockSize}},
      /*weights=*/
      {TensorType_INT2,
       {2, kA4W2TestBlockSize},
       0.0f,
       0.0f,
       0.0f,
       0,
       /*per_channel_quantization=*/true,
       {0.5f, 0.25f},
       {0, 0},
       0},
      /*spec_name=*/"cint2_fp32_int4_e8m0_drq", /*act_dilation=*/-7.0f);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(A4W2DrqFullyConnectedTest, RejectsNonFiniteActDilation) {
  QuantSpecFullyConnectedOpModel m(
      /*units=*/2, /*batches=*/1,
      /*input=*/{TensorType_FLOAT32, {1, kA4W2TestBlockSize}},
      /*weights=*/
      {TensorType_INT2,
       {2, kA4W2TestBlockSize},
       0.0f,
       0.0f,
       0.0f,
       0,
       /*per_channel_quantization=*/true,
       {0.5f, 0.25f},
       {0, 0},
       0},
      /*spec_name=*/"cint2_fp32_int4_e8m0_drq",
      /*act_dilation=*/std::numeric_limits<float>::quiet_NaN());
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

class MultiAxisFullyConnectedOpModel : public SingleOpModel {
 public:
  MultiAxisFullyConnectedOpModel(int batches, int in_channels, int out_channels,
                                 int block_size,
                                 const std::vector<float>& scales,
                                 const std::vector<int8_t>& weights_data)
      : batches_(batches),
        in_channels_(in_channels),
        out_channels_(out_channels),
        block_size_(block_size) {
    input_ = AddInput({TensorType_FLOAT32, {batches, in_channels}});

    TensorData weights_tensor;
    weights_tensor.type = TensorType_INT8;
    weights_tensor.shape = {out_channels, in_channels};
    weights_tensor.per_channel_quantization_scales = scales;
    weights_tensor.per_block_quantization = block_size;
    weights_tensor.multi_axis_quantization = true;
    weights_tensor.quantized_dimensions = {0};
    if (block_size > 0) {
      weights_tensor.scale_shape = {out_channels, in_channels / block_size};
    } else {
      weights_tensor.scale_shape = {out_channels};
    }

    weights_ = AddConstInput(weights_tensor, weights_data);
    bias_ = AddNullInput();
    output_ = AddOutput({TensorType_FLOAT32, {batches, out_channels}});

    SetBuiltinOp(
        BuiltinOperator_FULLY_CONNECTED, BuiltinOptions_FullyConnectedOptions,
        CreateFullyConnectedOptions(builder_, ActivationFunctionType_NONE)
            .Union());

    // The CPU kernel rejects multi-axis quantization, so the tests apply the
    // delegates and allocate the tensors themselves.
    BuildInterpreter({{batches, in_channels}, {out_channels, in_channels}},
                     /*num_threads=*/-1, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false, /*allocate_and_delegate=*/false);
  }

  void SetInput(const std::vector<float>& data) {
    PopulateTensor(input_, data);
  }

  std::vector<float> GetOutput() { return ExtractVector<float>(output_); }

 protected:
  int batches_;
  int in_channels_;
  int out_channels_;
  int block_size_;
  int input_;
  int weights_;
  int bias_;
  int output_;
};

TEST(MultiAxisFullyConnectedTest, MatchesHandComputedResultBlockwise) {
  // 2 batches, in_channels=32, out_channels=2, block_size=16.
  // 2 blocks per channel, 4 scales total.
  const std::vector<float> scales = {0.1f, 0.2f, 0.3f, 0.4f};
  std::vector<int8_t> weights;
  // Channel 0: 16 of value 1, 16 of value 2.
  weights.insert(weights.end(), 16, 1);
  weights.insert(weights.end(), 16, 2);
  // Channel 1: 16 of value -1, 16 of value 3.
  weights.insert(weights.end(), 16, -1);
  weights.insert(weights.end(), 16, 3);

  MultiAxisFullyConnectedOpModel m(
      /*batches=*/2, /*in_channels=*/32, /*out_channels=*/2,
      /*block_size=*/16, scales, weights);

  // Applying a delegate that doesn't support dynamic tensors prepares the graph
  // with the CPU kernel first, which rejects multi-axis quantization. Report
  // that as an incompatibility between the model and the delegate.
  if (m.ApplyDelegate() != kTfLiteOk) {
    m.SetDelegateApplicationStatus(kTfLiteApplicationError);
    GTEST_SKIP() << "The delegate can't be applied to the multi-axis quantized "
                    "graph.";
  }
  if (m.CountOpsExecutedByCpuKernel() > 0) {
    GTEST_SKIP() << "No delegate runs the multi-axis quantized op, which the "
                    "CPU kernel rejects.";
  }
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);

  // Batch 0: all 1.0f.
  // Batch 1: all 0.5f.
  std::vector<float> input(32, 1.0f);
  input.insert(input.end(), 32, 0.5f);
  m.SetInput(input);

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  // Channel 0:
  //   Batch 0: 16 * 1.0 * 1 * 0.1 + 16 * 1.0 * 2 * 0.2 = 1.6 + 6.4 = 8.0
  //   Batch 1: 16 * 0.5 * 1 * 0.1 + 16 * 0.5 * 2 * 0.2 = 0.8 + 3.2 = 4.0
  // Channel 1:
  //   Batch 0: 16 * 1.0 * -1 * 0.3 + 16 * 1.0 * 3 * 0.4 = -4.8 + 19.2 = 14.4
  //   Batch 1: 16 * 0.5 * -1 * 0.3 + 16 * 0.5 * 3 * 0.4 = -2.4 + 9.6 = 7.2
  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {8.0f, 14.4f, 4.0f, 7.2f}, 1e-4f)));
}

TEST(MultiAxisFullyConnectedTest, MatchesHandComputedResultPerChannel) {
  // 2 batches, in_channels=16, out_channels=2, block_size=0 (per-channel).
  const std::vector<float> scales = {0.25f, 0.5f};
  std::vector<int8_t> weights;
  // Channel 0: 16 of value 1.
  weights.insert(weights.end(), 16, 1);
  // Channel 1: 16 of value -2.
  weights.insert(weights.end(), 16, -2);

  MultiAxisFullyConnectedOpModel m(
      /*batches=*/2, /*in_channels=*/16, /*out_channels=*/2,
      /*block_size=*/0, scales, weights);

  // Applying a delegate that doesn't support dynamic tensors prepares the graph
  // with the CPU kernel first, which rejects multi-axis quantization. Report
  // that as an incompatibility between the model and the delegate.
  if (m.ApplyDelegate() != kTfLiteOk) {
    m.SetDelegateApplicationStatus(kTfLiteApplicationError);
    GTEST_SKIP() << "The delegate can't be applied to the multi-axis quantized "
                    "graph.";
  }
  if (m.CountOpsExecutedByCpuKernel() > 0) {
    GTEST_SKIP() << "No delegate runs the multi-axis quantized op, which the "
                    "CPU kernel rejects.";
  }
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);

  // Batch 0: all 1.0f.
  // Batch 1: all 2.0f.
  std::vector<float> input(16, 1.0f);
  input.insert(input.end(), 16, 2.0f);
  m.SetInput(input);

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  // Channel 0:
  //   Batch 0: 16 * 1.0 * 1 * 0.25 = 4.0
  //   Batch 1: 16 * 2.0 * 1 * 0.25 = 8.0
  // Channel 1:
  //   Batch 0: 16 * 1.0 * -2 * 0.5 = -16.0
  //   Batch 1: 16 * 2.0 * -2 * 0.5 = -32.0
  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {4.0f, -16.0f, 8.0f, -32.0f}, 1e-4f)));
}

INSTANTIATE_TEST_SUITE_P(
    SparseQuantizedFullyConnectedOpTest, SparseQuantizedFullyConnectedOpTest,
    ::testing::ValuesIn(SingleOpTest::GetKernelTags(*kKernelMap)));

class UnallocatedFullyConnectedOpModel : public SingleOpModel {
 public:
  UnallocatedFullyConnectedOpModel(
      TfLiteRegistration* registration, const TensorData& input,
      const TensorData& weights, const TensorData& output,
      bool keep_num_dims = false, const std::vector<int8_t>& raw_weights = {}) {
    input_ = AddInput(input);
    const int weights_id = raw_weights.empty()
                               ? AddInput(weights)
                               : AddConstInput(weights, raw_weights);
    AddNullInput();
    output_ = AddOutput(output);
    SetBuiltinOp(
        BuiltinOperator_FULLY_CONNECTED, BuiltinOptions_FullyConnectedOptions,
        CreateFullyConnectedOptions(builder_, ActivationFunctionType_NONE,
                                    FullyConnectedOptionsWeightsFormat_DEFAULT,
                                    keep_num_dims)
            .Union());
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED, registration);
    BuildInterpreter({GetShape(input_), GetShape(weights_id)},
                     /*num_threads=*/1, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false, /*allocate_and_delegate=*/false);
  }

  using SingleOpModel::AllocateTensors;
  void ResizeInput(const std::vector<int>& dims) {
    interpreter_->ResizeInputTensor(input_, dims);
  }
  std::vector<int> GetOutputShape() { return GetTensorShape(output_); }

 private:
  int input_;
  int output_;
};

TEST(FullyConnectedSecurityTest, RejectsRank0InputWithKeepNumDimsInPrepare) {
  UnallocatedFullyConnectedOpModel keep_dims_model(
      ops::builtin::Register_FULLY_CONNECTED_REF(),
      /*input=*/{TensorType_FLOAT32, {}},
      /*weights=*/{TensorType_FLOAT32, {2, 1}},
      /*output=*/{TensorType_FLOAT32},
      /*keep_num_dims=*/true);
  EXPECT_EQ(keep_dims_model.AllocateTensors(), kTfLiteError);
}

TEST(FullyConnectedSecurityTest,
     RejectsRank0InputWithZeroColumnFilterInPrepare) {
  UnallocatedFullyConnectedOpModel zero_col_filter_model(
      ops::builtin::Register_FULLY_CONNECTED_REF(),
      /*input=*/{TensorType_FLOAT32, {}},
      /*weights=*/{TensorType_FLOAT32, {2, 0}},
      /*output=*/{TensorType_FLOAT32},
      /*keep_num_dims=*/true);
  EXPECT_EQ(zero_col_filter_model.AllocateTensors(), kTfLiteError);
}

TEST(FullyConnectedSecurityTest,
     RejectsHybridPerChannelInvalidQuantizedDimensionInPrepare) {
  // 4 output units and 32 input columns, with per-channel quantization along
  // dimension 1 (32 scales) instead of dimension 0 (4 scales).
  std::vector<float> scales(32, 0.5f);
  std::vector<int64_t> offsets(32, 0);
  TensorData weights = {TensorType_INT4,
                        /*shape=*/{4, 32},
                        /*min=*/0.0f,
                        /*max=*/0.0f,
                        /*scale=*/0.0f,
                        /*zero_point=*/0,
                        /*per_channel_quantization=*/true,
                        /*per_channel_quantization_scales=*/scales,
                        /*per_channel_quantization_offsets=*/offsets,
                        /*channel_index=*/1};
  std::vector<int8_t> packed_weights(4 * 32 / 2, 0);
  UnallocatedFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(),
      /*input=*/{TensorType_FLOAT32, {1, 32}}, weights,
      /*output=*/{TensorType_FLOAT32},
      /*keep_num_dims=*/false, packed_weights);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(FullyConnectedSecurityTest,
     Int4HybridResizesOutputWhenBatchShapeChangesWithSameTotalBatchSize) {
  TensorData weights = {TensorType_INT4,
                        /*shape=*/{4, 32},
                        /*min=*/-7.0f,
                        /*max=*/7.0f,
                        /*scale=*/1.0f,
                        /*zero_point=*/0};
  std::vector<int8_t> packed_weights(4 * 32 / 2, 0);
  UnallocatedFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(),
      /*input=*/{TensorType_FLOAT32, {2, 3, 32}}, weights,
      /*output=*/{TensorType_FLOAT32},
      /*keep_num_dims=*/true, packed_weights);
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);
  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 3, 4));

  // Resize input to [3, 2, 32] (same total batch_size = 6, different shape).
  m.ResizeInput({3, 2, 32});
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);
  EXPECT_THAT(m.GetOutputShape(), ElementsAre(3, 2, 4));
}

TEST(FullyConnectedSecurityTest,
     Int4HybridResizesOutputWhenBatchSizeBecomesZero) {
  TensorData weights = {TensorType_INT4,
                        /*shape=*/{4, 32},
                        /*min=*/-7.0f,
                        /*max=*/7.0f,
                        /*scale=*/1.0f,
                        /*zero_point=*/0};
  std::vector<int8_t> packed_weights(4 * 32 / 2, 0);
  UnallocatedFullyConnectedOpModel m(
      ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT(),
      /*input=*/{TensorType_FLOAT32, {2, 32}}, weights,
      /*output=*/{TensorType_FLOAT32},
      /*keep_num_dims=*/true, packed_weights);
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);
  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 4));

  // Resize input to [0, 32] (batch_size = 0) and invoke.
  m.ResizeInput({0, 32});
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);
  EXPECT_THAT(m.GetOutputShape(), ElementsAre(0, 4));
  EXPECT_EQ(m.Invoke(), kTfLiteOk);
}

// Reference implementation for int8 SRQ input -> float32/float16 output:
// y[b, c] = act(sx * sw[c] * sum_k (xq[b, k] - zx) * (wq[c, k] - zw) + bias[c])
std::vector<float> ReferenceInt8ToFloatFullyConnected(
    const std::vector<int8_t>& input_q, float input_scale,
    int32_t input_zero_point, const std::vector<int8_t>& weights_q,
    const std::vector<float>& filter_scales, int32_t filter_zero_point,
    const std::vector<float>& bias, int batches, int units, int depth,
    ActivationFunctionType activation, bool round_to_half) {
  std::vector<float> out(batches * units);
  const bool per_channel = filter_scales.size() > 1;
  for (int b = 0; b < batches; ++b) {
    for (int c = 0; c < units; ++c) {
      int64_t acc = 0;
      for (int k = 0; k < depth; ++k) {
        const int32_t x =
            static_cast<int32_t>(input_q[b * depth + k]) - input_zero_point;
        const int32_t w =
            static_cast<int32_t>(weights_q[c * depth + k]) - filter_zero_point;
        acc += static_cast<int64_t>(x) * w;
      }
      const double sw = static_cast<double>(per_channel ? filter_scales[c]
                                                        : filter_scales[0]);
      double val =
          static_cast<double>(acc) * static_cast<double>(input_scale) * sw;
      if (!bias.empty()) {
        val += static_cast<double>(bias[c]);
      }
      float res = static_cast<float>(val);
      switch (activation) {
        case ActivationFunctionType_RELU:
          res = std::max(0.0f, res);
          break;
        case ActivationFunctionType_RELU6:
          res = std::clamp(res, 0.0f, 6.0f);
          break;
        case ActivationFunctionType_RELU_N1_TO_1:
          res = std::clamp(res, -1.0f, 1.0f);
          break;
        default:
          break;
      }
      if (round_to_half) {
        res = static_cast<float>(half(res));
      }
      out[b * units + c] = res;
    }
  }
  return out;
}

class Int8ToFloatFullyConnectedOpModel : public SingleOpModel {
 public:
  Int8ToFloatFullyConnectedOpModel(
      TfLiteRegistration* registration, const TensorData& input,
      const TensorData& weights, const TensorData& output,
      std::optional<TensorType> bias_type,
      ActivationFunctionType activation = ActivationFunctionType_NONE,
      bool keep_num_dims = false, bool allocate = true) {
    input_ = AddInput(input);
    weights_ = AddInput(weights);
    if (bias_type.has_value()) {
      const int units = weights.shape[0];
      if (*bias_type == TensorType_INT32) {
        bias_ = AddInput({TensorType_INT32, {units}, 0, 0, 0.01f, 0});
      } else {
        bias_ = AddInput({*bias_type, {units}});
      }
    } else {
      bias_ = AddNullInput();
    }
    output_ = AddOutput(output);
    SetBuiltinOp(
        BuiltinOperator_FULLY_CONNECTED, BuiltinOptions_FullyConnectedOptions,
        CreateFullyConnectedOptions(builder_, activation,
                                    FullyConnectedOptionsWeightsFormat_DEFAULT,
                                    keep_num_dims)
            .Union());
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED, registration);
    BuildInterpreter({GetShape(input_), GetShape(weights_)}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/allocate);
  }

  void SetInt8Input(const std::vector<int8_t>& data) {
    PopulateTensor(input_, data);
  }

  void SetInt8Weights(const std::vector<int8_t>& data) {
    PopulateTensor(weights_, data);
  }

  void SetInt4Weights(const std::vector<int8_t>& data) {
    PopulateTensor4bit(weights_, /*offset=*/0, data.data(),
                       data.data() + data.size());
  }

  void SetInt2Weights(const std::vector<int8_t>& data) {
    PopulateTensor2bit(weights_, /*offset=*/0, data.data(),
                       data.data() + data.size());
  }

  void SetFloat32Bias(const std::vector<float>& data) {
    PopulateTensor(bias_, data);
  }

  void SetFloat16Bias(const std::vector<float>& data) {
    std::vector<half> halves;
    halves.reserve(data.size());
    for (float v : data) halves.push_back(half(v));
    PopulateTensor(bias_, halves);
  }

  std::vector<float> GetFloat32Output() {
    return ExtractVector<float>(output_);
  }

  std::vector<float> GetFloat16OutputAsFloat() {
    std::vector<half> halves = ExtractVector<half>(output_);
    std::vector<float> out;
    out.reserve(halves.size());
    for (half h : halves) out.push_back(static_cast<float>(h));
    return out;
  }

  std::vector<int> GetOutputShape() { return GetTensorShape(output_); }

 private:
  int input_;
  int weights_;
  int bias_;
  int output_;
};

TEST_P(QuantizedFullyConnectedOpTest, Int8ToFloat32PerTensorWithFilterZp) {
  constexpr int kBatches = 2;
  constexpr int kDepth = 4;
  constexpr int kUnits = 3;
  constexpr float kInputScale = 0.25f;
  constexpr int32_t kInputZp = -13;
  constexpr float kFilterScale = 0.5f;
  constexpr int32_t kFilterZp = 5;

  const std::vector<int8_t> input_q = {-20, -13, 0, 15, 10, -5, 25, -30};
  const std::vector<int8_t> weights_q = {
      1,   5, 10, -3,  // unit 0
      8,   2, -4, 7,   // unit 1
      -10, 5, 12, 0,   // unit 2
  };
  const std::vector<float> bias = {0.75f, -1.5f, 2.25f};

  for (bool with_bias : {false, true}) {
    for (ActivationFunctionType act :
         {ActivationFunctionType_NONE, ActivationFunctionType_RELU,
          ActivationFunctionType_RELU6, ActivationFunctionType_RELU_N1_TO_1}) {
      Int8ToFloatFullyConnectedOpModel m(
          GetRegistration(),
          /*input=*/
          {TensorType_INT8, {kBatches, kDepth}, 0, 0, kInputScale, kInputZp},
          /*weights=*/
          {TensorType_INT8, {kUnits, kDepth}, 0, 0, kFilterScale, kFilterZp},
          /*output=*/{TensorType_FLOAT32},
          with_bias ? std::optional<TensorType>(TensorType_FLOAT32)
                    : std::nullopt,
          act);
      m.SetInt8Input(input_q);
      m.SetInt8Weights(weights_q);
      if (with_bias) m.SetFloat32Bias(bias);
      ASSERT_EQ(m.Invoke(), kTfLiteOk);

      const std::vector<float> expected = ReferenceInt8ToFloatFullyConnected(
          input_q, kInputScale, kInputZp, weights_q, {kFilterScale}, kFilterZp,
          with_bias ? bias : std::vector<float>{}, kBatches, kUnits, kDepth,
          act, /*round_to_half=*/false);
      EXPECT_THAT(m.GetOutputShape(), ElementsAre(kBatches, kUnits));
      EXPECT_THAT(m.GetFloat32Output(),
                  ::testing::Pointwise(::testing::FloatNear(1e-5f), expected));
    }
  }
}

TEST_P(QuantizedFullyConnectedOpTest, Int8ToFloatPerChannelInt8Int4Int2) {
  constexpr int kBatches = 2;
  constexpr int kDepth = 8;
  constexpr int kUnits = 3;
  constexpr float kInputScale = 0.125f;
  constexpr int32_t kInputZp = 17;
  const std::vector<float> filter_scales = {0.25f, 0.5f, 0.125f};
  const std::vector<int64_t> filter_zps(kUnits, 0);
  const std::vector<int8_t> input_q = {
      10,  20, -5, 30, 17, 0, -12, 40,   // batch 0
      -30, 17, 5,  -1, 22, 8, 15,  -20,  // batch 1
  };
  const std::vector<float> bias = {0.5f, -1.25f, 2.0f};

  struct Case {
    TensorType filter_type;
    std::vector<int8_t> weights_q;
  };
  const std::vector<Case> cases = {
      {TensorType_INT8, {12, -7,  3, 0, -15, 8,  4,  -2, -9, 11, 5,  -6,
                         2,  -14, 7, 1, 6,   -3, 10, -8, 4,  9,  -5, 13}},
      {TensorType_INT4, {7, -8, 3, 0, -5, 4,  2, -1, -7, 6, 5,  -4,
                         1, -6, 3, 2, 4,  -3, 7, -8, 2,  5, -2, 6}},
      {TensorType_INT2, {1,  -2, 0, -1, 1, 1, -2, 0, -1, 0, 1, -2,
                         -1, 1,  0, -2, 0, 1, -1, 1, -2, 0, 1, -1}},
  };

  for (const auto& tc : cases) {
    for (TensorType out_type : {TensorType_FLOAT32, TensorType_FLOAT16}) {
      const bool is_half = out_type == TensorType_FLOAT16;
      std::vector<float> used_bias = bias;
      if (is_half) {
        for (float& v : used_bias) v = static_cast<float>(half(v));
      }
      TensorData weights_td = {tc.filter_type,
                               {kUnits, kDepth},
                               /*min=*/0,
                               /*max=*/0,
                               /*scale=*/0,
                               /*zero_point=*/0,
                               /*per_channel_quantization=*/true,
                               filter_scales,
                               filter_zps,
                               /*channel_index=*/0};
      Int8ToFloatFullyConnectedOpModel m(
          GetRegistration(),
          /*input=*/
          {TensorType_INT8, {kBatches, kDepth}, 0, 0, kInputScale, kInputZp},
          weights_td,
          /*output=*/{out_type},
          /*bias_type=*/out_type, ActivationFunctionType_RELU6);
      m.SetInt8Input(input_q);
      if (tc.filter_type == TensorType_INT8) {
        m.SetInt8Weights(tc.weights_q);
      } else if (tc.filter_type == TensorType_INT4) {
        m.SetInt4Weights(tc.weights_q);
      } else {
        m.SetInt2Weights(tc.weights_q);
      }
      if (is_half) {
        m.SetFloat16Bias(used_bias);
      } else {
        m.SetFloat32Bias(used_bias);
      }
      ASSERT_EQ(m.Invoke(), kTfLiteOk);

      const std::vector<float> expected = ReferenceInt8ToFloatFullyConnected(
          input_q, kInputScale, kInputZp, tc.weights_q, filter_scales,
          /*filter_zero_point=*/0, used_bias, kBatches, kUnits, kDepth,
          ActivationFunctionType_RELU6, is_half);
      EXPECT_THAT(m.GetOutputShape(), ElementsAre(kBatches, kUnits));
      if (is_half) {
        EXPECT_THAT(m.GetFloat16OutputAsFloat(),
                    ::testing::Pointwise(::testing::FloatEq(), expected));
      } else {
        EXPECT_THAT(
            m.GetFloat32Output(),
            ::testing::Pointwise(::testing::FloatNear(1e-5f), expected));
      }
    }
  }
}

TEST_P(QuantizedFullyConnectedOpTest, Int8ToFloat16KeepNumDimsAndFloat32Bias) {
  constexpr float kInputScale = 0.25f;
  constexpr int32_t kInputZp = -7;
  constexpr float kFilterScale = 0.5f;
  constexpr int32_t kFilterZp = 3;
  const std::vector<int8_t> input_q = {-10, 0, 5,  12, -3, 7,  1, -8,
                                       4,   9, -2, 6,  11, -5, 2, 0};
  const std::vector<int8_t> weights_q = {2, -4, 6, 1, -3, 5, 0, 4};
  const std::vector<float> bias = {0.5f, -0.75f};

  Int8ToFloatFullyConnectedOpModel m(
      GetRegistration(),
      /*input=*/{TensorType_INT8, {2, 2, 4}, 0, 0, kInputScale, kInputZp},
      /*weights=*/{TensorType_INT8, {2, 4}, 0, 0, kFilterScale, kFilterZp},
      /*output=*/{TensorType_FLOAT16},
      /*bias_type=*/TensorType_FLOAT32, ActivationFunctionType_NONE,
      /*keep_num_dims=*/true);
  m.SetInt8Input(input_q);
  m.SetInt8Weights(weights_q);
  m.SetFloat32Bias(bias);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  const std::vector<float> expected = ReferenceInt8ToFloatFullyConnected(
      input_q, kInputScale, kInputZp, weights_q, {kFilterScale}, kFilterZp,
      bias, /*batches=*/4, /*units=*/2, /*depth=*/4,
      ActivationFunctionType_NONE, /*round_to_half=*/true);
  EXPECT_THAT(m.GetOutputShape(), ElementsAre(2, 2, 2));
  EXPECT_THAT(m.GetFloat16OutputAsFloat(),
              ::testing::Pointwise(::testing::FloatEq(), expected));
}

TEST_P(QuantizedFullyConnectedOpTest, Int8ToFloatRejectsInt32Bias) {
  Int8ToFloatFullyConnectedOpModel m(
      GetRegistration(),
      /*input=*/{TensorType_INT8, {1, 4}, 0, 0, 0.5f, 0},
      /*weights=*/{TensorType_INT8, {2, 4}, 0, 0, 0.5f, 0},
      /*output=*/{TensorType_FLOAT32},
      /*bias_type=*/TensorType_INT32, ActivationFunctionType_NONE,
      /*keep_num_dims=*/false, /*allocate=*/false);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST_P(QuantizedFullyConnectedOpTest, Int8ToFloat32RejectsFloat16Bias) {
  Int8ToFloatFullyConnectedOpModel m(
      GetRegistration(),
      /*input=*/{TensorType_INT8, {1, 4}, 0, 0, 0.5f, 0},
      /*weights=*/{TensorType_INT8, {2, 4}, 0, 0, 0.5f, 0},
      /*output=*/{TensorType_FLOAT32},
      /*bias_type=*/TensorType_FLOAT16, ActivationFunctionType_NONE,
      /*keep_num_dims=*/false, /*allocate=*/false);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST_P(QuantizedFullyConnectedOpTest,
       Int8ToFloatRejectsMalformedQuantizationParams) {
  const TensorData valid_input = {TensorType_INT8, {1, 4}, 0, 0, 0.5f, 0};
  const TensorData valid_weights = {TensorType_INT8, {2, 4}, 0, 0, 0.5f, 0};

  // Empty filter scale array (must fail Prepare cleanly with no OOB read).
  {
    SCOPED_TRACE("empty_filter_scale");
    Int8ToFloatFullyConnectedOpModel m(
        GetRegistration(), valid_input, valid_weights,
        /*output=*/{TensorType_FLOAT32}, /*bias_type=*/std::nullopt,
        ActivationFunctionType_NONE, /*keep_num_dims=*/false,
        /*allocate=*/false);
    TfLiteTensor* filter = m.GetInputTensor(1);
    ASSERT_NE(filter, nullptr);
    ASSERT_EQ(filter->quantization.type, kTfLiteAffineQuantization);
    auto* affine = reinterpret_cast<TfLiteAffineQuantization*>(
        filter->quantization.params);
    ASSERT_NE(affine, nullptr);
    TfLiteFloatArrayFree(affine->scale);
    affine->scale = TfLiteFloatArrayCreate(0);
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }

  // Zero, negative, and non-finite filter scales (per-tensor and per-channel).
  const std::vector<float> bad_scales = {
      0.0f,
      -0.5f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };
  for (float bad_scale : bad_scales) {
    {
      SCOPED_TRACE(::testing::Message()
                   << "per_tensor_bad_filter_scale=" << bad_scale);
      TensorData weights_td = {TensorType_INT8,
                               {2, 4},
                               /*min=*/0,
                               /*max=*/0,
                               /*scale=*/0,
                               /*zero_point=*/0,
                               /*per_channel_quantization=*/true,
                               /*per_channel_quantization_scales=*/{bad_scale},
                               /*per_channel_quantization_offsets=*/{0},
                               /*channel_index=*/0};
      Int8ToFloatFullyConnectedOpModel m(
          GetRegistration(), valid_input, weights_td,
          /*output=*/{TensorType_FLOAT32}, /*bias_type=*/std::nullopt,
          ActivationFunctionType_NONE, /*keep_num_dims=*/false,
          /*allocate=*/false);
      EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
    }
    {
      SCOPED_TRACE(::testing::Message()
                   << "per_channel_bad_filter_scale=" << bad_scale);
      TensorData weights_td = {
          TensorType_INT8,
          {2, 4},
          /*min=*/0,
          /*max=*/0,
          /*scale=*/0,
          /*zero_point=*/0,
          /*per_channel_quantization=*/true,
          /*per_channel_quantization_scales=*/{0.5f, bad_scale},
          /*per_channel_quantization_offsets=*/{0, 0},
          /*channel_index=*/0};
      Int8ToFloatFullyConnectedOpModel m(
          GetRegistration(), valid_input, weights_td,
          /*output=*/{TensorType_FLOAT32}, /*bias_type=*/std::nullopt,
          ActivationFunctionType_NONE, /*keep_num_dims=*/false,
          /*allocate=*/false);
      EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
    }
  }

  // Per-tensor filter zero_point array with >1 entries.
  {
    SCOPED_TRACE("per_tensor_filter_extra_zero_points");
    Int8ToFloatFullyConnectedOpModel m(
        GetRegistration(), valid_input, valid_weights,
        /*output=*/{TensorType_FLOAT32}, /*bias_type=*/std::nullopt,
        ActivationFunctionType_NONE, /*keep_num_dims=*/false,
        /*allocate=*/false);
    TfLiteTensor* filter = m.GetInputTensor(1);
    ASSERT_NE(filter, nullptr);
    ASSERT_EQ(filter->quantization.type, kTfLiteAffineQuantization);
    auto* affine = reinterpret_cast<TfLiteAffineQuantization*>(
        filter->quantization.params);
    ASSERT_NE(affine, nullptr);
    TfLiteIntArrayFree(affine->zero_point);
    affine->zero_point = TfLiteIntArrayCreate(2);
    affine->zero_point->data[0] = 0;
    affine->zero_point->data[1] = 0;
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }

  // Input zero_point array with >1 entries.
  {
    SCOPED_TRACE("input_extra_zero_points");
    Int8ToFloatFullyConnectedOpModel m(
        GetRegistration(), valid_input, valid_weights,
        /*output=*/{TensorType_FLOAT32}, /*bias_type=*/std::nullopt,
        ActivationFunctionType_NONE, /*keep_num_dims=*/false,
        /*allocate=*/false);
    TfLiteTensor* input = m.GetInputTensor(0);
    ASSERT_NE(input, nullptr);
    ASSERT_EQ(input->quantization.type, kTfLiteAffineQuantization);
    auto* affine =
        reinterpret_cast<TfLiteAffineQuantization*>(input->quantization.params);
    ASSERT_NE(affine, nullptr);
    TfLiteIntArrayFree(affine->zero_point);
    affine->zero_point = TfLiteIntArrayCreate(2);
    affine->zero_point->data[0] = 0;
    affine->zero_point->data[1] = 0;
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
}

TEST_P(QuantizedFullyConnectedOpTest, Int8ToFloatActivationValidation) {
  for (TensorType out_type : {TensorType_FLOAT32, TensorType_FLOAT16}) {
    for (ActivationFunctionType act :
         {ActivationFunctionType_NONE, ActivationFunctionType_RELU,
          ActivationFunctionType_RELU_N1_TO_1, ActivationFunctionType_RELU6}) {
      SCOPED_TRACE(::testing::Message()
                   << "supported_act=" << act << " out_type=" << out_type);
      Int8ToFloatFullyConnectedOpModel m(
          GetRegistration(),
          /*input=*/{TensorType_INT8, {1, 4}, 0, 0, 0.5f, 0},
          /*weights=*/{TensorType_INT8, {2, 4}, 0, 0, 0.5f, 0},
          /*output=*/{out_type}, /*bias_type=*/std::nullopt, act,
          /*keep_num_dims=*/false, /*allocate=*/false);
      EXPECT_EQ(m.AllocateTensors(), kTfLiteOk);
    }

    for (ActivationFunctionType act :
         {ActivationFunctionType_TANH, ActivationFunctionType_SIGN_BIT}) {
      SCOPED_TRACE(::testing::Message()
                   << "unsupported_act=" << act << " out_type=" << out_type);
      Int8ToFloatFullyConnectedOpModel m(
          GetRegistration(),
          /*input=*/{TensorType_INT8, {1, 4}, 0, 0, 0.5f, 0},
          /*weights=*/{TensorType_INT8, {2, 4}, 0, 0, 0.5f, 0},
          /*output=*/{out_type}, /*bias_type=*/std::nullopt, act,
          /*keep_num_dims=*/false, /*allocate=*/false);
      EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
    }
  }
}

// A FULLY_CONNECTED model with quantized tensors of the given types: 4 units
// of 16 inputs, a shape the shuffled weights format takes as well. The scales
// are consistent with each other. The model is built without allocating its
// tensors, so that a test can read what Prepare returns for the types.
class QuantizedTypesFullyConnectedOpModel : public SingleOpModel {
 public:
  QuantizedTypesFullyConnectedOpModel(
      TfLiteRegistration* registration, TensorType input_type,
      TensorType filter_type, std::optional<TensorType> bias_type,
      TensorType output_type,
      FullyConnectedOptionsWeightsFormat weights_format) {
    constexpr float kInputScale = 0.5f;
    constexpr float kFilterScale = 0.25f;
    const int input = AddInput({input_type, {4, 16}, 0, 0, kInputScale, 0});
    const int filter = AddInput({filter_type, {4, 16}, 0, 0, kFilterScale, 0});
    if (bias_type.has_value()) {
      AddInput({*bias_type, {4}, 0, 0, kInputScale * kFilterScale, 0});
    } else {
      AddNullInput();
    }
    AddOutput({output_type, {}, 0, 0, /*scale=*/1.0f, 0});
    if (weights_format != FullyConnectedOptionsWeightsFormat_DEFAULT) {
      // The workspace of the shuffled kernel.
      AddOutput({TensorType_UINT8, {4, 16}});
    }
    SetBuiltinOp(BuiltinOperator_FULLY_CONNECTED,
                 BuiltinOptions_FullyConnectedOptions,
                 CreateFullyConnectedOptions(
                     builder_, ActivationFunctionType_NONE, weights_format)
                     .Union());
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED, registration);
    BuildInterpreter({GetShape(input), GetShape(filter)}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
  }
};

// What Prepare returns for a FULLY_CONNECTED with tensors of these types.
TfLiteStatus PrepareWithTypes(
    TfLiteRegistration* registration, TensorType input_type,
    TensorType filter_type, std::optional<TensorType> bias_type,
    TensorType output_type,
    FullyConnectedOptionsWeightsFormat weights_format =
        FullyConnectedOptionsWeightsFormat_DEFAULT) {
  QuantizedTypesFullyConnectedOpModel m(registration, input_type, filter_type,
                                        bias_type, output_type, weights_format);
  return m.AllocateTensors();
}

TEST_P(QuantizedFullyConnectedOpTest, PreparesTheTypesOfItsQuantizedKernels) {
  TfLiteRegistration* registration = GetRegistration();

  // uint8 input and filter, into a uint8 or an int16 output.
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_UINT8,
                             TensorType_INT32, TensorType_UINT8),
            kTfLiteOk);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_UINT8,
                             TensorType_INT32, TensorType_INT16),
            kTfLiteOk);
  EXPECT_EQ(
      PrepareWithTypes(registration, TensorType_UINT8, TensorType_UINT8,
                       TensorType_INT32, TensorType_INT16,
                       FullyConnectedOptionsWeightsFormat_SHUFFLED4x16INT8),
      kTfLiteOk);
  // int8 input and output, with an int8, int4 or int2 filter.
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT8, TensorType_INT8,
                             TensorType_INT32, TensorType_INT8),
            kTfLiteOk);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT8, TensorType_INT4,
                             TensorType_INT32, TensorType_INT8),
            kTfLiteOk);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT8, TensorType_INT2,
                             std::nullopt, TensorType_INT8),
            kTfLiteOk);
  // int16 input and output, with an int32 or an int64 bias.
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT16, TensorType_INT8,
                             TensorType_INT32, TensorType_INT16),
            kTfLiteOk);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT16, TensorType_INT8,
                             TensorType_INT64, TensorType_INT16),
            kTfLiteOk);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT16, TensorType_INT4,
                             TensorType_INT64, TensorType_INT16),
            kTfLiteOk);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT16, TensorType_INT16,
                             TensorType_INT64, TensorType_INT16),
            kTfLiteOk);
}

// The output type selects the quantized kernel, and each kernel reads the
// input as one type.
TEST_P(QuantizedFullyConnectedOpTest, RejectsInputTypeOfAnotherKernel) {
  TfLiteRegistration* registration = GetRegistration();

  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT8, TensorType_INT8,
                             TensorType_INT32, TensorType_UINT8),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT16, TensorType_INT8,
                             TensorType_INT32, TensorType_UINT8),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_UINT8,
                             TensorType_INT32, TensorType_INT8),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT16, TensorType_INT8,
                             TensorType_INT32, TensorType_INT8),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT8, TensorType_INT8,
                             TensorType_INT32, TensorType_INT16),
            kTfLiteError);
}

// The uint8 kernels read a uint8 filter; the int8 and int16 kernels read an
// int8, int4 or int2 filter.
TEST_P(QuantizedFullyConnectedOpTest, RejectsFilterTypeOfAnotherKernel) {
  TfLiteRegistration* registration = GetRegistration();

  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_INT8,
                             TensorType_INT32, TensorType_UINT8),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_INT4,
                             TensorType_INT32, TensorType_UINT8),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT8, TensorType_UINT8,
                             TensorType_INT32, TensorType_INT8),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT16, TensorType_UINT8,
                             TensorType_INT32, TensorType_INT16),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_INT8,
                             TensorType_INT32, TensorType_INT16),
            kTfLiteError);
}

// The quantized kernels write a uint8, int8 or int16 output.
TEST_P(QuantizedFullyConnectedOpTest, RejectsOutputTypeOfNoQuantizedKernel) {
  TfLiteRegistration* registration = GetRegistration();

  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_UINT8,
                             TensorType_INT32, TensorType_INT32),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_UINT8,
                             TensorType_INT32, TensorType_FLOAT32),
            kTfLiteError);
}

// Only the kernels for int16 input and output read an int64 bias.
TEST_P(QuantizedFullyConnectedOpTest, RejectsInt64BiasWithoutInt16Input) {
  TfLiteRegistration* registration = GetRegistration();

  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_UINT8,
                             TensorType_INT64, TensorType_UINT8),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_INT8, TensorType_INT8,
                             TensorType_INT64, TensorType_INT8),
            kTfLiteError);
  EXPECT_EQ(PrepareWithTypes(registration, TensorType_UINT8, TensorType_UINT8,
                             TensorType_INT64, TensorType_INT16),
            kTfLiteError);
  EXPECT_EQ(
      PrepareWithTypes(registration, TensorType_UINT8, TensorType_UINT8,
                       TensorType_INT64, TensorType_INT16,
                       FullyConnectedOptionsWeightsFormat_SHUFFLED4x16INT8),
      kTfLiteError);
}

class ConstHybridFullyConnectedOpModel : public SingleOpModel {
 public:
  ConstHybridFullyConnectedOpModel(const TensorData& input,
                                   const TensorData& weights,
                                   const std::vector<int8_t>& raw_weights,
                                   const std::vector<float>& bias,
                                   bool asymmetric_inputs,
                                   bool const_weights = true) {
    input_ = AddInput(input);
    weights_ =
        const_weights ? AddConstInput(weights, raw_weights) : AddInput(weights);
    bias_ = AddConstInput({TensorType_FLOAT32, {static_cast<int>(bias.size())}},
                          bias);
    output_ = AddOutput({TensorType_FLOAT32});
    SetBuiltinOp(BuiltinOperator_FULLY_CONNECTED,
                 BuiltinOptions_FullyConnectedOptions,
                 CreateFullyConnectedOptions(
                     builder_, ActivationFunctionType_NONE,
                     tflite::FullyConnectedOptionsWeightsFormat_DEFAULT,
                     /*keep_num_dims=*/false, asymmetric_inputs)
                     .Union());
    resolver_ = std::make_unique<SingleOpResolver>(
        BuiltinOperator_FULLY_CONNECTED,
        ops::builtin::Register_FULLY_CONNECTED_GENERIC_OPT());
    BuildInterpreter({GetShape(input_), GetShape(weights_), GetShape(bias_)},
                     /*num_threads=*/1, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false);
    if (!const_weights) {
      PopulateTensor(weights_, raw_weights);
    }
  }

  TfLiteStatus ResizeInputAndAllocate(const std::vector<int>& dims) {
    TfLiteStatus status = interpreter_->ResizeInputTensor(input_, dims);
    if (status != kTfLiteOk) {
      return status;
    }
    return interpreter_->AllocateTensors();
  }
  TfLiteStatus ReleaseNonPersistentAndReallocate() {
    TfLiteStatus status = interpreter_->ReleaseNonPersistentMemory();
    if (status != kTfLiteOk) {
      return status;
    }
    return interpreter_->AllocateTensors();
  }
  TfLiteStatus SwapConstWeightsBuffer(const std::vector<int>& dims, float scale,
                                      const std::vector<int8_t>& raw_weights) {
    TfLiteStatus status = interpreter_->SetTensorParametersReadOnly(
        weights_, kTfLiteInt8, "weights", dims,
        TfLiteQuantizationParams{scale, /*zero_point=*/0},
        reinterpret_cast<const char*>(raw_weights.data()), raw_weights.size());
    if (status != kTfLiteOk) {
      return status;
    }
    return interpreter_->AllocateTensors();
  }
  const TfLiteIntArray* TemporariesArray() const {
    return interpreter_->node_and_registration(0)->first.temporaries;
  }
  size_t RowSumsTempBytes() const {
    const TfLiteIntArray* temps = TemporariesArray();
    return interpreter_->tensor(temps->data[4])->bytes;
  }
  void SetInput(const std::vector<float>& f) { PopulateTensor(input_, f); }
  void SetWeights(const std::vector<int8_t>& w) { PopulateTensor(weights_, w); }
  std::vector<float> GetOutput() { return ExtractVector<float>(output_); }

 private:
  int input_;
  int weights_;
  int bias_;
  int output_;
};

TEST(HybridFullyConnectedRowSumsCacheTest,
     ConstantFilterPreservesOutputAcrossRePrepare) {
  // Asymmetric float inputs (all positive -> nonzero input zero-point) depend
  // directly on filter row sums.
  const TensorData weights{TensorType_INT8, {3, 4},
                           /*min=*/0,       /*max=*/0,
                           /*scale=*/0.5f,  /*zero_point=*/0};
  const std::vector<int8_t> raw_weights = {
      2,   -4, 6,  8,  // row sum = 12
      -10, 4,  -2, 6,  // row sum = -2
      3,   5,  7,  9,  // row sum = 24
  };
  const std::vector<int8_t> swapped_weights = {
      -6, -2, -4, -8,  // row sum = -20
      10, 8,  6,  4,   // row sum = 28
      -1, -3, -5, -7,  // row sum = -16
  };
  const std::vector<float> bias = {0.25f, -0.5f, 1.0f};
  const std::vector<float> input_b1 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> input_b2 = {
      1.0f, 2.0f, 3.0f, 4.0f,  // batch 0
      2.0f, 3.0f, 4.0f, 5.0f,  // batch 1
  };

  // Fresh reference outputs for batch=1, batch=2, and swapped constant weights.
  ConstHybridFullyConnectedOpModel ref_b1({TensorType_FLOAT32, {1, 4}}, weights,
                                          raw_weights, bias,
                                          /*asymmetric_inputs=*/true);
  ref_b1.SetInput(input_b1);
  ASSERT_EQ(ref_b1.Invoke(), kTfLiteOk);
  const std::vector<float> expected_b1 = ref_b1.GetOutput();

  ConstHybridFullyConnectedOpModel ref_b2({TensorType_FLOAT32, {2, 4}}, weights,
                                          raw_weights, bias,
                                          /*asymmetric_inputs=*/true);
  ref_b2.SetInput(input_b2);
  ASSERT_EQ(ref_b2.Invoke(), kTfLiteOk);
  const std::vector<float> expected_b2 = ref_b2.GetOutput();

  ConstHybridFullyConnectedOpModel ref_swapped({TensorType_FLOAT32, {2, 4}},
                                               weights, swapped_weights, bias,
                                               /*asymmetric_inputs=*/true);
  ref_swapped.SetInput(input_b2);
  ASSERT_EQ(ref_swapped.Invoke(), kTfLiteOk);
  const std::vector<float> expected_swapped = ref_swapped.GetOutput();

  // Start with an all-zero invoke (early return before computing row sums),
  // then re-prepare across batch shapes, same-shape reallocation, and a swapped
  // constant filter buffer.
  ConstHybridFullyConnectedOpModel m({TensorType_FLOAT32, {1, 4}}, weights,
                                     raw_weights, bias,
                                     /*asymmetric_inputs=*/true);
  EXPECT_EQ(m.RowSumsTempBytes(), 0);
  const TfLiteIntArray* const initial_temporaries = m.TemporariesArray();

  m.SetInput({0.0f, 0.0f, 0.0f, 0.0f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(bias, 1e-6f)));

  ASSERT_EQ(m.ResizeInputAndAllocate({2, 4}), kTfLiteOk);
  EXPECT_EQ(m.TemporariesArray(), initial_temporaries);
  EXPECT_EQ(m.RowSumsTempBytes(), 0);
  m.SetInput(input_b2);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(expected_b2, 1e-6f)));

  ASSERT_EQ(m.ResizeInputAndAllocate({1, 4}), kTfLiteOk);
  EXPECT_EQ(m.TemporariesArray(), initial_temporaries);
  m.SetInput(input_b1);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(expected_b1, 1e-6f)));

  // Re-prepare with unchanged input dimensions to cover skip-resize path.
  ASSERT_EQ(m.ReleaseNonPersistentAndReallocate(), kTfLiteOk);
  EXPECT_EQ(m.TemporariesArray(), initial_temporaries);
  m.SetInput(input_b1);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(expected_b1, 1e-6f)));

  ASSERT_EQ(m.ResizeInputAndAllocate({2, 4}), kTfLiteOk);
  m.SetInput(input_b2);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(expected_b2, 1e-6f)));

  // Swapping the constant filter buffer pointer invalidates cached row sums.
  ASSERT_EQ(m.SwapConstWeightsBuffer({3, 4}, /*scale=*/0.5f, swapped_weights),
            kTfLiteOk);
  m.SetInput(input_b2);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(expected_swapped, 1e-6f)));
}

TEST(HybridFullyConnectedRowSumsCacheTest,
     NonConstantFilterRecomputesRowSumsAfterRePrepare) {
  const TensorData weights{TensorType_INT8, {2, 4},
                           /*min=*/0,       /*max=*/0,
                           /*scale=*/0.5f,  /*zero_point=*/0};
  const std::vector<int8_t> weights_v1 = {
      4,  4,  4,  4,   // row sum = 16
      -4, -4, -4, -4,  // row sum = -16
  };
  const std::vector<int8_t> weights_v2 = {
      -4, -4, -4, -4,  // row sum = -16
      8,  8,  8,  8,   // row sum = 32
  };
  const std::vector<float> bias = {0.0f, 0.0f};
  const std::vector<float> input_b1 = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> input_b2 = {
      1.0f, 2.0f, 3.0f, 4.0f,  // batch 0
      2.0f, 3.0f, 4.0f, 5.0f,  // batch 1
  };

  ConstHybridFullyConnectedOpModel ref_v2({TensorType_FLOAT32, {2, 4}}, weights,
                                          weights_v2, bias,
                                          /*asymmetric_inputs=*/true);
  ref_v2.SetInput(input_b2);
  ASSERT_EQ(ref_v2.Invoke(), kTfLiteOk);
  const std::vector<float> expected_v2 = ref_v2.GetOutput();

  ConstHybridFullyConnectedOpModel m({TensorType_FLOAT32, {1, 4}}, weights,
                                     weights_v1, bias,
                                     /*asymmetric_inputs=*/true,
                                     /*const_weights=*/false);
  EXPECT_EQ(m.RowSumsTempBytes(), 2 * sizeof(int32_t));
  m.SetInput(input_b1);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  // Change input dims so AllocateTensors re-runs Prepare, and update
  // non-constant weights.
  ASSERT_EQ(m.ResizeInputAndAllocate({2, 4}), kTfLiteOk);
  m.SetWeights(weights_v2);
  m.SetInput(input_b2);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(expected_v2, 1e-6f)));
}

}  // namespace
}  // namespace tflite
