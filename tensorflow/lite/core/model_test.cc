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

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "tensorflow/compiler/mlir/lite/allocation.h"
#include "tensorflow/lite/core/api/error_reporter.h"
#include "tensorflow/lite/core/api/op_resolver.h"
#include "tensorflow/lite/core/api/verifier.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/core/interpreter.h"
#include "tensorflow/lite/core/interpreter_builder.h"
#include "tensorflow/lite/core/kernels/register.h"
#include "tensorflow/lite/core/model_builder.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/string_util.h"
#include "tensorflow/lite/testing/util.h"
#include "tensorflow/lite/version.h"

// Comparison for TfLiteRegistration. Since TfLiteRegistration is a C object,
// we must declare this in global namespace, so argument-dependent operator
// lookup works.
inline bool operator==(const TfLiteRegistration& a,
                       const TfLiteRegistration& b) {
  return a.invoke == b.invoke && a.init == b.init && a.prepare == b.prepare &&
         a.free == b.free;
}

namespace tflite {

// Provide a dummy operation that does nothing.
namespace {
void* dummy_init(TfLiteContext*, const char*, size_t) { return nullptr; }
void dummy_free(TfLiteContext*, void*) {}
TfLiteStatus dummy_resize(TfLiteContext*, TfLiteNode*) { return kTfLiteOk; }
TfLiteStatus dummy_invoke(TfLiteContext*, TfLiteNode*) { return kTfLiteOk; }
TfLiteRegistration dummy_reg = {dummy_init, dummy_free, dummy_resize,
                                dummy_invoke};
}  // namespace

// Provide a trivial resolver that returns a constant value no matter what
// op is asked for.
class TrivialResolver : public OpResolver {
 public:
  explicit TrivialResolver(TfLiteRegistration* constant_return = nullptr)
      : constant_return_(constant_return) {}
  // Find the op registration of a custom operator by op name.
  const TfLiteRegistration* FindOp(tflite::BuiltinOperator op,
                                   int version) const override {
    return constant_return_;
  }
  // Find the op registration of a custom operator by op name.
  const TfLiteRegistration* FindOp(const char* op, int version) const override {
    return constant_return_;
  }

 private:
  TfLiteRegistration* constant_return_;
};

namespace {

std::string BuildMultiAxisQuantizationModelBuffer(
    int32_t scales, int32_t zero_points,
    const std::vector<int32_t>& quantized_dimensions, int32_t block_size = 32) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<int32_t> scale_shape = {2, 3};
  auto scale_tensor = CreateTensorDirect(builder, &scale_shape,
                                         TensorType_FLOAT32, 0, "scales");
  std::vector<int32_t> zero_point_shape = {2, 3};
  auto zero_point_tensor = CreateTensorDirect(
      builder, &zero_point_shape, TensorType_INT32, 0, "zero_points");
  auto multi_axis_quantization = CreateMultiAxisQuantizationDirect(
      builder, scales, zero_points, block_size, &quantized_dimensions);
  auto quantization = CreateQuantizationParameters(
      builder, /*min=*/0, /*max=*/0, /*scale=*/0, /*zero_point=*/0,
      QuantizationDetails_MultiAxisQuantization,
      multi_axis_quantization.Union(), /*quantized_dimension=*/0);
  std::vector<int32_t> weight_shape = {2, 4, 3};
  auto weight_tensor = CreateTensorDirect(
      builder, &weight_shape, TensorType_INT8, 0, "moe_weight", quantization);

  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      scale_tensor, zero_point_tensor, weight_tensor};
  std::vector<int32_t> inputs = {2};
  std::vector<int32_t> outputs = {2};
  std::vector<flatbuffers::Offset<Operator>> operators;
  auto subgraph =
      CreateSubGraphDirect(builder, &tensors, &inputs, &outputs, &operators);
  std::vector<flatbuffers::Offset<SubGraph>> subgraphs = {subgraph};
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBufferDirect(builder)};
  std::vector<flatbuffers::Offset<OperatorCode>> operator_codes;
  auto model =
      CreateModelDirect(builder, TFLITE_SCHEMA_VERSION, &operator_codes,
                        &subgraphs, "multi-axis quantization test", &buffers);
  FinishModelBuffer(builder, model);
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

std::string BuildBlockwiseQuantizationModelBuffer(
    const std::vector<int32_t>& block_shape, int32_t block_size = 32) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<int32_t> scale_shape = {2, 4, 1};
  auto scale_tensor = CreateTensorDirect(builder, &scale_shape,
                                         TensorType_FLOAT32, 0, "scales");
  std::vector<int32_t> zero_point_shape = {2, 4, 1};
  auto zero_point_tensor = CreateTensorDirect(
      builder, &zero_point_shape, TensorType_INT32, 0, "zero_points");
  auto blockwise_quantization = CreateBlockwiseQuantizationDirect(
      builder, /*scales=*/0, /*zero_points=*/1, block_size, &block_shape);
  auto quantization = CreateQuantizationParameters(
      builder, /*min=*/0, /*max=*/0, /*scale=*/0, /*zero_point=*/0,
      QuantizationDetails_BlockwiseQuantization, blockwise_quantization.Union(),
      /*quantized_dimension=*/0);
  std::vector<int32_t> weight_shape = {2, 4, 3};
  auto weight_tensor = CreateTensorDirect(
      builder, &weight_shape, TensorType_INT8, 0, "moe_weight", quantization);

  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      scale_tensor, zero_point_tensor, weight_tensor};
  std::vector<int32_t> inputs = {2};
  std::vector<int32_t> outputs = {2};
  std::vector<flatbuffers::Offset<Operator>> operators;
  auto subgraph =
      CreateSubGraphDirect(builder, &tensors, &inputs, &outputs, &operators);
  std::vector<flatbuffers::Offset<SubGraph>> subgraphs = {subgraph};
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBufferDirect(builder)};
  std::vector<flatbuffers::Offset<OperatorCode>> operator_codes;
  auto model =
      CreateModelDirect(builder, TFLITE_SCHEMA_VERSION, &operator_codes,
                        &subgraphs, "blockwise quantization test", &buffers);
  FinishModelBuffer(builder, model);
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

}  // namespace

TEST(BasicFlatBufferModel, TestNonExistentFiles) {
  ASSERT_TRUE(!FlatBufferModel::BuildFromFile("/tmp/tflite_model_1234"));
}

// Test the buffer alignment only for ARM since the test may crash on x86_64
// with certain compiler option `-fsanitize=alignment`.
#ifdef __arm__
TEST(BasicFlatBufferModel, TestBufferAlignment) {
  // On 32-bit ARM buffers are required to be 4-bytes aligned, on other
  // platforms there is no alignment requirement.
  const uintptr_t kAlignment = 4;
  const uintptr_t kAlignmentBits = kAlignment - 1;

  // Use real model data so that we can be sure error is only from the
  // alignment requirement and not from bad data.
  std::ifstream fp("tensorflow/lite/testdata/empty_model.bin");
  ASSERT_TRUE(fp.good());
  std::string empty_model_data((std::istreambuf_iterator<char>(fp)),
                               std::istreambuf_iterator<char>());
  auto free_chars = [](char* p) { free(p); };
  std::unique_ptr<char, decltype(free_chars)> buffer(
      reinterpret_cast<char*>(malloc(empty_model_data.size() + kAlignment)),
      free_chars);

  // Check that aligned buffer works (no other errors in the test).
  char* aligned = reinterpret_cast<char*>(
      (reinterpret_cast<uintptr_t>(buffer.get()) + kAlignment) &
      ~kAlignmentBits);
  memcpy(aligned, empty_model_data.c_str(), empty_model_data.size());
  EXPECT_TRUE(
      FlatBufferModel::BuildFromBuffer(aligned, empty_model_data.size()));

  // Check unaligned buffer handling.
  char* unaligned =
      reinterpret_cast<char*>(reinterpret_cast<uintptr_t>(buffer.get()) | 0x1);
  memcpy(unaligned, empty_model_data.c_str(), empty_model_data.size());
  EXPECT_FALSE(
      FlatBufferModel::BuildFromBuffer(unaligned, empty_model_data.size()));
}
#endif  // __arm__

// Make sure a model with nothing in it loads properly.
TEST(BasicFlatBufferModel, TestEmptyModels) {
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/empty_model.bin");
  ASSERT_TRUE(model);
  // Now try to build it into a model.
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(*model, TrivialResolver())(&interpreter),
            kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
}

TEST(BasicFlatBufferModel, TestMultiAxisQuantizationInInterpreter) {
  std::string model_buffer = BuildMultiAxisQuantizationModelBuffer(
      /*scales=*/0, /*zero_points=*/1, /*quantized_dimensions=*/{0, 2});
  auto model = FlatBufferModel::BuildFromBuffer(model_buffer.data(),
                                                model_buffer.size());
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(*model, TrivialResolver())(&interpreter),
            kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  ASSERT_EQ(interpreter->tensors_size(), 3);
  TfLiteTensor* tensor = interpreter->tensor(2);
  ASSERT_NE(tensor, nullptr);
  EXPECT_EQ(tensor->quantization.type, kTfLiteMultiAxisQuantization);
  ASSERT_NE(tensor->quantization.params, nullptr);
  auto* quantization = reinterpret_cast<TfLiteMultiAxisQuantization*>(
      tensor->quantization.params);
  EXPECT_EQ(quantization->scales, 0);
  EXPECT_EQ(quantization->zero_points, 1);
  EXPECT_EQ(quantization->blocksize, 32);
  TfLiteIntArray* expected_quantized_dimensions = TfLiteIntArrayCreate(2);
  expected_quantized_dimensions->data[0] = 0;
  expected_quantized_dimensions->data[1] = 2;
  EXPECT_TRUE(TfLiteIntArrayEqual(quantization->quantized_dimensions,
                                  expected_quantized_dimensions));
  TfLiteIntArrayFree(expected_quantized_dimensions);
}

TEST(BasicFlatBufferModel,
     TestRejectsMultiAxisQuantizationOutOfRangeZeroPointTensor) {
  std::string model_buffer = BuildMultiAxisQuantizationModelBuffer(
      /*scales=*/0, /*zero_points=*/3, /*quantized_dimensions=*/{0, 2});
  auto model = FlatBufferModel::BuildFromBuffer(model_buffer.data(),
                                                model_buffer.size());
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  EXPECT_NE(InterpreterBuilder(*model, TrivialResolver())(&interpreter),
            kTfLiteOk);
  EXPECT_EQ(interpreter, nullptr);
}

TEST(BasicFlatBufferModel, TestBlockwiseQuantizationBlockShapeInInterpreter) {
  // Weight is {2, 4, 3}, so a block_shape of {1, 1, 3} means one scale per
  // (dim0, dim1) pair, i.e. the scale tensor shape {2, 4, 1}.
  std::string model_buffer =
      BuildBlockwiseQuantizationModelBuffer(/*block_shape=*/{1, 1, 3});
  auto model = FlatBufferModel::BuildFromBuffer(model_buffer.data(),
                                                model_buffer.size());
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(*model, TrivialResolver())(&interpreter),
            kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  TfLiteTensor* tensor = interpreter->tensor(2);
  ASSERT_NE(tensor, nullptr);
  EXPECT_EQ(tensor->quantization.type, kTfLiteBlockwiseQuantizationV2);
  ASSERT_NE(tensor->quantization.params, nullptr);
  auto* quantization = reinterpret_cast<TfLiteBlockwiseQuantizationV2*>(
      tensor->quantization.params);
  EXPECT_EQ(quantization->scale, 0);
  EXPECT_EQ(quantization->zero_point, 1);
  ASSERT_NE(quantization->block_shape, nullptr);
  TfLiteIntArray* expected_block_shape = TfLiteIntArrayCreate(3);
  expected_block_shape->data[0] = 1;
  expected_block_shape->data[1] = 1;
  expected_block_shape->data[2] = 3;
  EXPECT_TRUE(
      TfLiteIntArrayEqual(quantization->block_shape, expected_block_shape));
  TfLiteIntArrayFree(expected_block_shape);
}

// Models written before block_shape existed must keep working, and must be
// distinguishable from models that set it.
TEST(BasicFlatBufferModel, TestBlockwiseQuantizationWithoutBlockShape) {
  std::string model_buffer =
      BuildBlockwiseQuantizationModelBuffer(/*block_shape=*/{});
  auto model = FlatBufferModel::BuildFromBuffer(model_buffer.data(),
                                                model_buffer.size());
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(*model, TrivialResolver())(&interpreter),
            kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  TfLiteTensor* tensor = interpreter->tensor(2);
  ASSERT_NE(tensor, nullptr);
  EXPECT_EQ(tensor->quantization.type, kTfLiteBlockwiseQuantization);
  auto* quantization = reinterpret_cast<TfLiteBlockwiseQuantization*>(
      tensor->quantization.params);
  ASSERT_NE(quantization, nullptr);
  EXPECT_EQ(quantization->blocksize, 32);
}

TEST(BasicFlatBufferModel, TestRejectsBlockwiseQuantizationBadRankBlockShape) {
  // The weight is rank 3, so a rank 2 block_shape is ambiguous and must be
  // rejected rather than silently falling back to block_size.
  std::string model_buffer =
      BuildBlockwiseQuantizationModelBuffer(/*block_shape=*/{1, 3});
  auto model = FlatBufferModel::BuildFromBuffer(model_buffer.data(),
                                                model_buffer.size());
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  EXPECT_NE(InterpreterBuilder(*model, TrivialResolver())(&interpreter),
            kTfLiteOk);
  EXPECT_EQ(interpreter, nullptr);
}

TEST(BasicFlatBufferModel,
     TestRejectsBlockwiseQuantizationNonPositiveBlockShape) {
  std::string model_buffer =
      BuildBlockwiseQuantizationModelBuffer(/*block_shape=*/{1, 0, 3});
  auto model = FlatBufferModel::BuildFromBuffer(model_buffer.data(),
                                                model_buffer.size());
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  EXPECT_NE(InterpreterBuilder(*model, TrivialResolver())(&interpreter),
            kTfLiteOk);
  EXPECT_EQ(interpreter, nullptr);
}

TEST(BasicFlatBufferModel, TestNullDestination) {
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/empty_model.bin");
  ASSERT_TRUE(model);
  // Test that building with null destination fails.
  ASSERT_NE(InterpreterBuilder(*model, TrivialResolver())(nullptr), kTfLiteOk);
}

TEST(BasicFlatBufferModel, TestMissingSubgraphs) {
  flatbuffers::FlatBufferBuilder builder;
  FinishModelBuffer(builder, CreateModel(builder, TFLITE_SCHEMA_VERSION));
  auto model = FlatBufferModel::VerifyAndBuildFromBuffer(
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize());
  ASSERT_NE(model, nullptr);
  ASSERT_EQ(model->GetModel()->subgraphs(), nullptr);

  std::unique_ptr<Interpreter> interpreter;
  EXPECT_EQ(InterpreterBuilder(*model, TrivialResolver())(&interpreter),
            kTfLiteError);
  EXPECT_EQ(interpreter, nullptr);
}

// Make sure currently unsupported # of subgraphs are checked
// TODO(aselle): Replace this test when multiple subgraphs are supported.
TEST(BasicFlatBufferModel, TestZeroSubgraphs) {
  auto m = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/0_subgraphs.bin");
  ASSERT_TRUE(m);
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_NE(InterpreterBuilder(*m, TrivialResolver())(&interpreter), kTfLiteOk);
}

TEST(BasicFlatBufferModel, TestMultipleSubgraphs) {
  auto m = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/2_subgraphs.bin");
  ASSERT_TRUE(m);
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(*m, TrivialResolver())(&interpreter), kTfLiteOk);
  EXPECT_EQ(interpreter->subgraphs_size(), 2);
}

TEST(BasicFlatBufferModel, TestSubgraphName) {
  auto m = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/"
      "2_subgraphs_dont_delegate_name.bin");
  ASSERT_TRUE(m);
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(*m, TrivialResolver())(&interpreter), kTfLiteOk);
  EXPECT_EQ(interpreter->subgraphs_size(), 2);
  EXPECT_EQ(interpreter->subgraph(0)->GetName(), "");
  EXPECT_EQ(interpreter->subgraph(1)->GetName(), "VALIDATION:main");
}

// Test what happens if we cannot bind any of the ops.
TEST(BasicFlatBufferModel, TestModelWithoutNullRegistrations) {
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model.bin");
  ASSERT_TRUE(model);
  // Check that we get an error code and interpreter pointer is reset.
  auto interpreter = std::make_unique<Interpreter>();
  ASSERT_NE(InterpreterBuilder(*model, TrivialResolver(nullptr))(&interpreter),
            kTfLiteOk);
  ASSERT_EQ(interpreter, nullptr);
}

// Make sure model is read to interpreter properly
TEST(BasicFlatBufferModel, TestModelInInterpreter) {
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model.bin");
  ASSERT_TRUE(model);
  // Check that we get an error code and interpreter pointer is reset.
  auto interpreter = std::make_unique<Interpreter>();
  ASSERT_EQ(
      InterpreterBuilder(*model, TrivialResolver(&dummy_reg))(&interpreter),
      kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->tensors_size(), 4);
  ASSERT_EQ(interpreter->nodes_size(), 2);
  std::vector<int> inputs = {0, 1};
  std::vector<int> outputs = {2, 3};
  ASSERT_EQ(interpreter->inputs(), inputs);
  ASSERT_EQ(interpreter->outputs(), outputs);

  EXPECT_EQ(std::string(interpreter->GetInputName(0)), "input0");
  EXPECT_EQ(std::string(interpreter->GetInputName(1)), "input1");
  EXPECT_EQ(std::string(interpreter->GetOutputName(0)), "out1");
  EXPECT_EQ(std::string(interpreter->GetOutputName(1)), "out2");

  // Make sure all input tensors are correct
  TfLiteTensor* i0 = interpreter->tensor(0);
  ASSERT_EQ(i0->type, kTfLiteFloat32);
  ASSERT_NE(i0->data.raw, nullptr);  // mmapped
  ASSERT_EQ(i0->allocation_type, kTfLiteMmapRo);
  TfLiteTensor* i1 = interpreter->tensor(1);
  ASSERT_EQ(i1->type, kTfLiteFloat32);
  ASSERT_EQ(i1->data.raw, nullptr);
  ASSERT_EQ(i1->allocation_type, kTfLiteArenaRw);
  TfLiteTensor* o0 = interpreter->tensor(2);
  ASSERT_EQ(o0->type, kTfLiteFloat32);
  ASSERT_EQ(o0->data.raw, nullptr);
  ASSERT_EQ(o0->allocation_type, kTfLiteArenaRw);
  TfLiteTensor* o1 = interpreter->tensor(3);
  ASSERT_EQ(o1->type, kTfLiteFloat32);
  ASSERT_EQ(o1->data.raw, nullptr);
  ASSERT_EQ(o1->allocation_type, kTfLiteArenaRw);

  // Check op 0 which has inputs {0, 1} outputs {2}.
  {
    const std::pair<TfLiteNode, TfLiteRegistration>* node_and_reg0 =
        interpreter->node_and_registration(0);
    ASSERT_NE(node_and_reg0, nullptr);
    const TfLiteNode& node0 = node_and_reg0->first;
    const TfLiteRegistration& reg0 = node_and_reg0->second;
    TfLiteIntArray* desired_inputs = TfLiteIntArrayCreate(2);
    desired_inputs->data[0] = 0;
    desired_inputs->data[1] = 1;
    TfLiteIntArray* desired_outputs = TfLiteIntArrayCreate(1);
    desired_outputs->data[0] = 2;
    ASSERT_TRUE(TfLiteIntArrayEqual(node0.inputs, desired_inputs));
    ASSERT_TRUE(TfLiteIntArrayEqual(node0.outputs, desired_outputs));
    TfLiteIntArrayFree(desired_inputs);
    TfLiteIntArrayFree(desired_outputs);
    ASSERT_EQ(reg0, dummy_reg);
  }

  // Check op 1 which has inputs {2} outputs {3}.
  {
    const std::pair<TfLiteNode, TfLiteRegistration>* node_and_reg1 =
        interpreter->node_and_registration(1);
    ASSERT_NE(node_and_reg1, nullptr);
    const TfLiteNode& node1 = node_and_reg1->first;
    const TfLiteRegistration& reg1 = node_and_reg1->second;
    TfLiteIntArray* desired_inputs = TfLiteIntArrayCreate(1);
    TfLiteIntArray* desired_outputs = TfLiteIntArrayCreate(1);
    desired_inputs->data[0] = 2;
    desired_outputs->data[0] = 3;
    ASSERT_TRUE(TfLiteIntArrayEqual(node1.inputs, desired_inputs));
    ASSERT_TRUE(TfLiteIntArrayEqual(node1.outputs, desired_outputs));
    TfLiteIntArrayFree(desired_inputs);
    TfLiteIntArrayFree(desired_outputs);
    ASSERT_EQ(reg1, dummy_reg);
  }
}

TEST(BasicFlatBufferModel, TestInvalidBlockwiseQuantizationDetails) {
  flatbuffers::FlatBufferBuilder builder;
  auto q = ::tflite::CreateQuantizationParameters(
      builder,
      /*min=*/0,
      /*max=*/0,
      /*scale=*/0,
      /*zero_point=*/0,
      /*details_type=*/tflite::QuantizationDetails_BlockwiseQuantization,
      /*details=*/0);
  auto tensor = ::tflite::CreateTensorDirect(builder, /*shape=*/nullptr,
                                             tflite::TensorType_FLOAT32,
                                             /*buffer=*/0, "tensor_one", q);
  std::vector<flatbuffers::Offset<::tflite::Tensor>> tensors = {tensor};
  auto subgraph = ::tflite::CreateSubGraphDirect(
      builder, &tensors, /*inputs=*/nullptr, /*outputs=*/nullptr,
      /*operators=*/nullptr, "subgraph");
  std::vector<flatbuffers::Offset<::tflite::SubGraph>> subgraphs = {subgraph};
  std::vector<uint8_t> buffer_data = {};
  auto buf = ::tflite::CreateBuffer(builder, builder.CreateVector(buffer_data));
  std::vector<flatbuffers::Offset<::tflite::Buffer>> buffers = {buf};
  auto model = ::tflite::CreateModelDirect(builder, TFLITE_SCHEMA_VERSION,
                                           /*operator_codes=*/nullptr,
                                           &subgraphs, "model", &buffers);
  ::tflite::FinishModelBuffer(builder, model);
  auto fb_model = FlatBufferModel::BuildFromBuffer(
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize());
  ASSERT_TRUE(fb_model);
  std::unique_ptr<Interpreter> interpreter;
  TrivialResolver resolver;
  ASSERT_EQ(InterpreterBuilder(*fb_model, resolver)(&interpreter),
            kTfLiteError);
}

// A constant tensor whose Buffer lives outside the flatbuffer, addressed by an
// (offset, size) pair chosen so that offset + size wraps around uint64 to a
// small value. The model is loaded without the verifier on purpose, so the
// bounds check in InterpreterBuilder::ParseTensors is what has to reject it.
TEST(BasicFlatBufferModel, TestRejectsWrappingExternalBufferOffset) {
  flatbuffers::FlatBufferBuilder builder;
  const uint64_t offset = std::numeric_limits<uint64_t>::max() - 10;
  const uint64_t size = 20;          // offset + size wraps to 9.
  std::vector<int32_t> shape = {5};  // 5 x float32 == 20 bytes == size.
  auto tensor =
      ::tflite::CreateTensorDirect(builder, &shape, tflite::TensorType_FLOAT32,
                                   /*buffer=*/1, "weights");
  std::vector<flatbuffers::Offset<::tflite::Tensor>> tensors = {tensor};
  auto subgraph = ::tflite::CreateSubGraphDirect(
      builder, &tensors, /*inputs=*/nullptr, /*outputs=*/nullptr,
      /*operators=*/nullptr, "subgraph");
  std::vector<flatbuffers::Offset<::tflite::SubGraph>> subgraphs = {subgraph};
  std::vector<flatbuffers::Offset<::tflite::Buffer>> buffers = {
      ::tflite::CreateBuffer(builder),
      ::tflite::CreateBuffer(builder, /*data=*/0, offset, size)};
  auto model = ::tflite::CreateModelDirect(builder, TFLITE_SCHEMA_VERSION,
                                           /*operator_codes=*/nullptr,
                                           &subgraphs, "model", &buffers);
  ::tflite::FinishModelBuffer(builder, model);
  auto fb_model = FlatBufferModel::BuildFromBuffer(
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize());
  ASSERT_TRUE(fb_model);
  std::unique_ptr<Interpreter> interpreter;
  TrivialResolver resolver;
  EXPECT_NE(InterpreterBuilder(*fb_model, resolver)(&interpreter), kTfLiteOk);
}

// The same wrapping pair on a custom op's large_custom_options, which is the
// InterpreterBuilder::ParseNodes side of the check.
TEST(BasicFlatBufferModel, TestRejectsWrappingLargeCustomOptionsOffset) {
  flatbuffers::FlatBufferBuilder builder;
  const uint64_t offset = std::numeric_limits<uint64_t>::max() - 10;
  const uint64_t size = 20;  // offset + size wraps to 9.
  std::vector<int32_t> shape = {1};
  auto tensor =
      ::tflite::CreateTensorDirect(builder, &shape, tflite::TensorType_FLOAT32,
                                   /*buffer=*/0, "t");
  std::vector<flatbuffers::Offset<::tflite::Tensor>> tensors = {tensor};
  std::vector<int32_t> inputs = {0};
  std::vector<int32_t> outputs = {0};
  auto inputs_vector = builder.CreateVector(inputs);
  auto outputs_vector = builder.CreateVector(outputs);
  ::tflite::OperatorBuilder op(builder);
  op.add_opcode_index(0);
  op.add_inputs(inputs_vector);
  op.add_outputs(outputs_vector);
  op.add_large_custom_options_offset(offset);
  op.add_large_custom_options_size(size);
  std::vector<flatbuffers::Offset<::tflite::Operator>> operators = {
      op.Finish()};
  auto subgraph = ::tflite::CreateSubGraphDirect(
      builder, &tensors, &inputs, &outputs, &operators, "subgraph");
  std::vector<flatbuffers::Offset<::tflite::SubGraph>> subgraphs = {subgraph};
  std::vector<flatbuffers::Offset<::tflite::OperatorCode>> operator_codes = {
      ::tflite::CreateOperatorCodeDirect(
          builder, /*deprecated_builtin_code=*/tflite::BuiltinOperator_CUSTOM,
          "WRAP", /*version=*/1, tflite::BuiltinOperator_CUSTOM)};
  std::vector<flatbuffers::Offset<::tflite::Buffer>> buffers = {
      ::tflite::CreateBuffer(builder)};
  auto model = ::tflite::CreateModelDirect(builder, TFLITE_SCHEMA_VERSION,
                                           &operator_codes, &subgraphs, "model",
                                           &buffers);
  ::tflite::FinishModelBuffer(builder, model);
  auto fb_model = FlatBufferModel::BuildFromBuffer(
      reinterpret_cast<const char*>(builder.GetBufferPointer()),
      builder.GetSize());
  ASSERT_TRUE(fb_model);
  std::unique_ptr<Interpreter> interpreter;
  // ParseNodes keys off registration->builtin_code, so the resolved
  // registration itself must be marked CUSTOM.
  TfLiteRegistration custom_reg = dummy_reg;
  custom_reg.builtin_code = tflite::BuiltinOperator_CUSTOM;
  custom_reg.custom_name = "WRAP";
  TrivialResolver resolver(&custom_reg);
  EXPECT_NE(InterpreterBuilder(*fb_model, resolver)(&interpreter), kTfLiteOk);
}

TEST(BasicFlatBufferModel, TestWithNumThreads) {
  TestErrorReporter reporter;
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model.bin", &reporter);
  ASSERT_TRUE(model);
  TrivialResolver resolver(&dummy_reg);
  InterpreterBuilder builder(*model, resolver);

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(builder(&interpreter, /*num_threads=*/42), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->subgraph(0)->context()->recommended_num_threads, 42);

  interpreter.reset();
  ASSERT_EQ(builder(&interpreter, 0), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->subgraph(0)->context()->recommended_num_threads, 1);

  interpreter.reset();
  ASSERT_EQ(builder(&interpreter, -1), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->subgraph(0)->context()->recommended_num_threads, -1);

  ASSERT_EQ(reporter.num_calls(), 0);
  interpreter = std::make_unique<Interpreter>();
  ASSERT_EQ(builder(&interpreter, -2), kTfLiteError);
  ASSERT_EQ(interpreter, nullptr);
  ASSERT_EQ(reporter.num_calls(), 1);
  ASSERT_PRED_FORMAT2(testing::IsSubstring,
                      "num_threads should be >= 0 or just -1",
                      reporter.error_messages());
}

TEST(BasicFlatBufferModel, TestSetNumThreads) {
  TestErrorReporter reporter;
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model.bin", &reporter);
  ASSERT_TRUE(model);
  std::unique_ptr<Interpreter> interpreter;
  TrivialResolver resolver(&dummy_reg);
  InterpreterBuilder builder(*model, resolver);

  ASSERT_EQ(builder.SetNumThreads(42), kTfLiteOk);
  interpreter.reset();
  ASSERT_EQ(builder(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  ASSERT_EQ(builder.SetNumThreads(0), kTfLiteOk);
  interpreter.reset();
  ASSERT_EQ(builder(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  ASSERT_EQ(builder.SetNumThreads(-1), kTfLiteOk);
  interpreter.reset();
  ASSERT_EQ(builder(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  ASSERT_EQ(reporter.num_calls(), 0);
  ASSERT_EQ(builder.SetNumThreads(-2), kTfLiteError);
  interpreter.reset();
  ASSERT_EQ(builder(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(reporter.num_calls(), 1);
  ASSERT_PRED_FORMAT2(testing::IsSubstring,
                      "num_threads should be >= 0 or just -1",
                      reporter.error_messages());
}

TEST(BasicFlatBufferModel, TestSetNumThreadsWithMultipleSubgraphs) {
  TestErrorReporter reporter;
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/2_subgraphs.bin", &reporter);
  ASSERT_TRUE(model);
  std::unique_ptr<Interpreter> interpreter;
  TrivialResolver resolver(&dummy_reg);
  InterpreterBuilder builder(*model, resolver);

  ASSERT_EQ(builder.SetNumThreads(4), kTfLiteOk);
  interpreter.reset();
  ASSERT_EQ(builder(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  // Check that each subgraph has the expected number of threads set.
  for (int i = 0; i < interpreter->subgraphs_size(); ++i) {
    EXPECT_EQ(interpreter->subgraph(i)->context()->recommended_num_threads, 4);
  }
}

// Test that loading a model with TensorFlow ops fails when the flex delegate is
// not linked into the target.
TEST(FlexModel, FailureWithoutFlexDelegate) {
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/multi_add_flex.bin");
  ASSERT_TRUE(model);

  // Note that creation will succeed when using the BuiltinOpResolver, but
  // unless the appropriate delegate is linked into the target or the client
  // explicitly installs the delegate, execution will fail.
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(*model,
                               ops::builtin::BuiltinOpResolver{})(&interpreter),
            kTfLiteOk);
  ASSERT_TRUE(interpreter);

  // As the flex ops weren't resolved implicitly by the flex delegate, runtime
  // allocation and execution will fail.
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteUnresolvedOps);
}

// This tests on a flatbuffer that defines a shape of 2 to be a memory mapped
// buffer. But the buffer is provided to be only 1 element.
TEST(BasicFlatBufferModel, TestBrokenMmap) {
  ASSERT_FALSE(FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model_broken.bin"));
}

TEST(BasicFlatBufferModel, TestNullModel) {
  // Check that we get an error code and interpreter pointer is reset.
  auto interpreter = std::make_unique<Interpreter>();
  ASSERT_NE(
      InterpreterBuilder(nullptr, TrivialResolver(&dummy_reg))(&interpreter),
      kTfLiteOk);
  ASSERT_EQ(interpreter.get(), nullptr);
}

// Mocks the verifier by setting the result in ctor.
class FakeVerifier : public tflite::TfLiteVerifier {
 public:
  explicit FakeVerifier(bool result) : result_(result) {}
  bool Verify(const char* data, int length,
              tflite::ErrorReporter* reporter) override {
    return result_;
  }

 private:
  bool result_;
};

TEST(BasicFlatBufferModel, TestWithTrueVerifier) {
  FakeVerifier verifier(true);
  ASSERT_TRUE(FlatBufferModel::VerifyAndBuildFromFile(
      "tensorflow/lite/testdata/test_model.bin", &verifier));
}

TEST(BasicFlatBufferModel, TestWithFalseVerifier) {
  FakeVerifier verifier(false);
  ASSERT_FALSE(FlatBufferModel::VerifyAndBuildFromFile(
      "tensorflow/lite/testdata/test_model.bin", &verifier));
}

TEST(BasicFlatBufferModel, TestWithNullVerifier) {
  ASSERT_TRUE(FlatBufferModel::VerifyAndBuildFromFile(
      "tensorflow/lite/testdata/test_model.bin", nullptr));
}

// This makes sure the ErrorReporter is marshalled from FlatBufferModel to
// the Interpreter.
TEST(BasicFlatBufferModel, TestCustomErrorReporter) {
  TestErrorReporter reporter;
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/empty_model.bin", &reporter);
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  TrivialResolver resolver;
  InterpreterBuilder(*model, resolver)(&interpreter);
  ASSERT_NE(interpreter->Invoke(), kTfLiteOk);
  ASSERT_EQ(reporter.num_calls(), 1);
}

// This makes sure the ErrorReporter is marshalled from FlatBufferModel to
// the Interpreter.
TEST(BasicFlatBufferModel, TestNullErrorReporter) {
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/empty_model.bin", nullptr);
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  TrivialResolver resolver;
  InterpreterBuilder(*model, resolver)(&interpreter);
  ASSERT_NE(interpreter->Invoke(), kTfLiteOk);
}

// Test that loading model directly from a Model flatbuffer works.
TEST(BasicFlatBufferModel, TestBuildFromModel) {
  TestErrorReporter reporter;
  FileCopyAllocation model_allocation(
      "tensorflow/lite/testdata/test_model.bin", &reporter);
  ASSERT_TRUE(model_allocation.valid());
  ::flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(model_allocation.base()),
      model_allocation.bytes());
  ASSERT_TRUE(VerifyModelBuffer(verifier));
  const Model* model_fb = ::tflite::GetModel(model_allocation.base());

  auto model = FlatBufferModel::BuildFromModel(model_fb);
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(
      InterpreterBuilder(*model, TrivialResolver(&dummy_reg))(&interpreter),
      kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
}

TEST(BasicFlatBufferModel, TestBuildFromModelWithUnnamedMetadata) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBufferDirect(builder)};
  std::vector<flatbuffers::Offset<SubGraph>> subgraphs = {
      CreateSubGraphDirect(builder)};
  std::vector<flatbuffers::Offset<Metadata>> metadata = {
      CreateMetadata(builder)};
  auto model_offset = CreateModelDirect(
      builder, TFLITE_SCHEMA_VERSION, /*operator_codes=*/nullptr, &subgraphs,
      /*description=*/nullptr, &buffers, /*metadata_buffer=*/nullptr,
      &metadata);
  FinishModelBuffer(builder, model_offset);

  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  ASSERT_TRUE(VerifyModelBuffer(verifier));
  const Model* model_fb = ::tflite::GetModel(builder.GetBufferPointer());

  EXPECT_FALSE(FlatBufferModel::CheckBufferOutsideModel(model_fb));
  auto model = FlatBufferModel::BuildFromModel(model_fb);
  ASSERT_TRUE(model);
  EXPECT_EQ(model->GetMinimumRuntime(), "");
  EXPECT_TRUE(model->ReadAllMetadata().empty());
}

TEST(BasicFlatBufferModel, TestCheckBufferOutsideModelSkipsUnnamedMetadata) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBufferDirect(builder)};
  std::vector<flatbuffers::Offset<SubGraph>> subgraphs = {
      CreateSubGraphDirect(builder)};
  std::vector<flatbuffers::Offset<Metadata>> metadata = {
      CreateMetadata(builder),
      CreateMetadataDirect(builder, "buffer_location")};
  auto model_offset = CreateModelDirect(
      builder, TFLITE_SCHEMA_VERSION, /*operator_codes=*/nullptr, &subgraphs,
      /*description=*/nullptr, &buffers, /*metadata_buffer=*/nullptr,
      &metadata);
  FinishModelBuffer(builder, model_offset);

  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  ASSERT_TRUE(VerifyModelBuffer(verifier));
  const Model* model_fb = ::tflite::GetModel(builder.GetBufferPointer());

  EXPECT_TRUE(FlatBufferModel::CheckBufferOutsideModel(model_fb));
  TestErrorReporter reporter;
  EXPECT_FALSE(FlatBufferModel::BuildFromModel(model_fb, &reporter));
  EXPECT_EQ(reporter.num_calls(), 1);
}

// Test that loading model directly from an Allocation works.
TEST(BasicFlatBufferModel, TestBuildFromAllocation) {
  TestErrorReporter reporter;
  std::unique_ptr<Allocation> model_allocation(new FileCopyAllocation(
      "tensorflow/lite/testdata/test_model.bin", &reporter));
  ASSERT_TRUE(model_allocation->valid());

  auto model =
      FlatBufferModel::BuildFromAllocation(std::move(model_allocation));
  ASSERT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(
      InterpreterBuilder(*model, TrivialResolver(&dummy_reg))(&interpreter),
      kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
}

TEST(BasicFlatBufferModel, TestBuildFromNullAllocation) {
  TestErrorReporter reporter;
  std::unique_ptr<Allocation> model_allocation;

  std::unique_ptr<FlatBufferModel> model = FlatBufferModel::BuildFromAllocation(
      std::move(model_allocation), &reporter);
  EXPECT_FALSE(model);
  EXPECT_EQ(reporter.num_calls(), 1);
  EXPECT_PRED_FORMAT2(testing::IsSubstring,
                      "The model allocation is null/empty",
                      reporter.error_messages());
}

TEST(BasicFlatBufferModel, TestBuildFromInvalidAllocation) {
  TestErrorReporter reporter;
  auto model_allocation =
      std::make_unique<MemoryAllocation>(nullptr, 0, &reporter);

  std::unique_ptr<FlatBufferModel> model = FlatBufferModel::BuildFromAllocation(
      std::move(model_allocation), &reporter);
  EXPECT_FALSE(model);
  EXPECT_EQ(reporter.num_calls(), 1);
  EXPECT_PRED_FORMAT2(testing::IsSubstring,
                      "The model allocation is null/empty",
                      reporter.error_messages());
}

TEST(BasicFlatBufferModel, TestBuildFromCorruptedAllocation) {
  TestErrorReporter reporter;
  alignas(16)
      const char corrupted_data[] = {0, 0, 0, 0, 'T', 'F', 'L', '3', 0, 0};
  auto model_allocation = std::make_unique<MemoryAllocation>(
      corrupted_data, sizeof(corrupted_data), &reporter);

  std::unique_ptr<FlatBufferModel> model = FlatBufferModel::BuildFromAllocation(
      std::move(model_allocation), &reporter);
  EXPECT_FALSE(model);
  EXPECT_EQ(reporter.num_calls(), 1);
  EXPECT_PRED_FORMAT2(testing::IsSubstring,
                      "The model is not a valid Flatbuffer buffer",
                      reporter.error_messages());
}

// Test reading the minimum runtime string from metadata in a Model flatbuffer.
TEST(BasicFlatBufferModel, TestReadRuntimeVersionFromModel) {
  // First read a model that doesn't have the runtime string.
  auto model1 = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model.bin");
  ASSERT_TRUE(model1);
  ASSERT_EQ(model1->GetMinimumRuntime(), "");

  // Read a model that has minimum runtime string populated.
  auto model2 = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_min_runtime.bin");
  ASSERT_TRUE(model2);
  // Check that we have read the runtime string correctly.
  ASSERT_EQ(model2->GetMinimumRuntime(), "1.5.0");
}

// Test reading all metadata from the model
TEST(BasicFlatBufferModel, TestReadMetadataFromModel) {
  // First read a model that doesn't have the runtime string.
  auto model1 = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model.bin");
  ASSERT_TRUE(model1);
  std::map<std::string, std::string> metadata = model1->ReadAllMetadata();
  ASSERT_EQ(metadata.size(), 0);

  // Read a model that has reduced precision support mask populated
  auto model2 = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model_redux_precision.bin");
  ASSERT_TRUE(model2);
  // Check that we have read the runtime string correctly.
  metadata = model2->ReadAllMetadata();
  ASSERT_EQ(metadata["reduced_precision_support"], "fp16bf16accfp32");
}

TEST(BasicFlatBufferModel, TestReadMetadataFromContext) {
  const std::string reduced_precision_meta_key = "reduced_precision_support";
  // First read a model that doesn't have any metadata.
  auto model1 = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model.bin");
  ASSERT_TRUE(model1);
  std::unique_ptr<Interpreter> interpreter;
  TrivialResolver resolver(&dummy_reg);
  InterpreterBuilder builder1(*model1, resolver);
  interpreter.reset();
  ASSERT_EQ(builder1(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  const char* ptr = nullptr;
  size_t bytes;
  auto* context = interpreter->subgraph(0)->context();
  ASSERT_EQ(context->GetModelMetadata(
                context, reduced_precision_meta_key.c_str(), &ptr, &bytes),
            kTfLiteError);

  // This model has metadata mapped to kTfLiteReducedPrecisionKey.
  auto model2 = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/test_model_redux_precision.bin");
  ASSERT_TRUE(model2);
  InterpreterBuilder builder2(*model2, resolver);
  interpreter.reset();
  ASSERT_EQ(builder2(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  context = interpreter->subgraph(0)->context();
  ASSERT_EQ(context->GetModelMetadata(
                context, reduced_precision_meta_key.c_str(), &ptr, &bytes),
            kTfLiteOk);
  ASSERT_EQ(std::string(ptr, bytes), "fp16bf16accfp32");
  ASSERT_EQ(context->GetModelMetadata(context, "unknown_key", &ptr, &bytes),
            kTfLiteError);
}

// The test model has the following tensor encoded in the TACO format:
// [[1, 0, 2, 3],
//  [0, 4, 0, 0],
//  [0, 0, 5, 0],
//  [0, 0, 0, 6]].
// TACO supports multiple encodings like CSR, CSC, etc. We chose to use the one
// similar to the blocked-CSR format with 2x2 row-major dense blocks.
TEST(BasicFlatBufferModel, TestParseModelWithSparseTensor) {
  // The model only has 1 sparse constant tensor.
  auto model = FlatBufferModel::BuildFromFile(
      "tensorflow/lite/testdata/sparse_tensor.bin");
  ASSERT_TRUE(model);

  auto interpreter = std::make_unique<Interpreter>();
  ASSERT_EQ(InterpreterBuilder(*model, TrivialResolver())(&interpreter),
            kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->tensors_size(), 2);
  TfLiteTensor* t1 = interpreter->tensor(0);
  ASSERT_EQ(t1->allocation_type, kTfLiteMmapRo);

  TfLiteIntArray* traversal_order = TfLiteIntArrayCreate(4);
  traversal_order->data[0] = 0;
  traversal_order->data[1] = 1;
  traversal_order->data[2] = 2;
  traversal_order->data[3] = 3;
  ASSERT_TRUE(
      TfLiteIntArrayEqual(t1->sparsity->traversal_order, traversal_order));
  TfLiteIntArrayFree(traversal_order);

  TfLiteIntArray* block_map = TfLiteIntArrayCreate(2);
  block_map->data[0] = 0;
  block_map->data[1] = 1;
  ASSERT_TRUE(TfLiteIntArrayEqual(t1->sparsity->block_map, block_map));
  TfLiteIntArrayFree(block_map);

  ASSERT_EQ(t1->sparsity->dim_metadata_size, 4);

  ASSERT_EQ(t1->sparsity->dim_metadata[0].format, kTfLiteDimDense);
  ASSERT_EQ(t1->sparsity->dim_metadata[0].dense_size, 2);
  ASSERT_EQ(t1->sparsity->dim_metadata[0].array_segments, nullptr);
  ASSERT_EQ(t1->sparsity->dim_metadata[0].array_indices, nullptr);

  ASSERT_EQ(t1->sparsity->dim_metadata[1].format, kTfLiteDimSparseCSR);
  ASSERT_EQ(t1->sparsity->dim_metadata[1].dense_size, 0);
  TfLiteIntArray* array_segments = TfLiteIntArrayCreate(3);
  array_segments->data[0] = 0;
  array_segments->data[1] = 2;
  array_segments->data[2] = 3;
  ASSERT_TRUE(TfLiteIntArrayEqual(t1->sparsity->dim_metadata[1].array_segments,
                                  array_segments));
  TfLiteIntArrayFree(array_segments);

  TfLiteIntArray* array_indices = TfLiteIntArrayCreate(3);
  array_indices->data[0] = 0;
  array_indices->data[1] = 1;
  array_indices->data[2] = 1;
  ASSERT_TRUE(TfLiteIntArrayEqual(t1->sparsity->dim_metadata[1].array_indices,
                                  array_indices));
  TfLiteIntArrayFree(array_indices);

  ASSERT_EQ(t1->sparsity->dim_metadata[2].format, kTfLiteDimDense);
  ASSERT_EQ(t1->sparsity->dim_metadata[2].dense_size, 2);
  ASSERT_EQ(t1->sparsity->dim_metadata[2].array_segments, nullptr);
  ASSERT_EQ(t1->sparsity->dim_metadata[2].array_indices, nullptr);

  ASSERT_EQ(t1->sparsity->dim_metadata[3].format, kTfLiteDimDense);
  ASSERT_EQ(t1->sparsity->dim_metadata[3].dense_size, 2);
  ASSERT_EQ(t1->sparsity->dim_metadata[3].array_segments, nullptr);
  ASSERT_EQ(t1->sparsity->dim_metadata[3].array_indices, nullptr);
}

// TODO(b/150072943): Add malformed model with sparse tensor tests.

// The models here have at least a node that uses the same tensor as input and
// output. This causes segfaults when trying to eval the operator, hence we try
// to prevent this scenario. The earliest place we can check this is in
// `AllocateTensors`, hence the test checks that `interpreter->AllocateTensors`
// detects these bad models.
TEST(BasicFlatBufferModel, TestHandleMalformedModelReuseTensor) {
  const auto model_path =
      "tensorflow/lite/testdata/add_shared_tensors.bin";

  std::unique_ptr<tflite::FlatBufferModel> model =
      FlatBufferModel::BuildFromFile(model_path);
  ASSERT_NE(model, nullptr);

  tflite::ops::builtin::BuiltinOpResolver resolver;
  InterpreterBuilder builder(*model, resolver);
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(builder(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_NE(interpreter->AllocateTensors(), kTfLiteOk);
}

// The models here have a buffer index for a tensor pointing to a null buffer.
// This results in the tensor being interpreted as read-write, but the model
// assumes the tensor is read-only. As such, `interpreter->Invoke()` would
// segfault if no precondition check is added. The test checks that the
// precondition check exists.
TEST(BasicFlatBufferModel, TestHandleMalformedModelInvalidBuffer) {
  const auto model_path =
      "tensorflow/lite/testdata/segment_sum_invalid_buffer.bin";

  std::unique_ptr<tflite::FlatBufferModel> model =
      FlatBufferModel::BuildFromFile(model_path);
  ASSERT_NE(model, nullptr);

  tflite::ops::builtin::BuiltinOpResolver resolver;
  InterpreterBuilder builder(*model, resolver);
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(builder(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  ASSERT_NE(interpreter->Invoke(), kTfLiteOk);
}

TEST(TestAddDelegateOwnership, AddDelegateDoesNotTakeOwnership) {
  class TestDelegate : public TfLiteDelegate {
   public:
    TestDelegate(bool* destroyed, bool* prepared)
        : TfLiteDelegate(TfLiteDelegateCreate()),
          destroyed_(destroyed),
          prepared_(prepared) {
      flags = kTfLiteDelegateFlagsNone;
      Prepare = [](TfLiteContext*, TfLiteDelegate* delegate) -> TfLiteStatus {
        *(static_cast<TestDelegate*>(delegate)->prepared_) = true;
        return kTfLiteOk;
      };
    }
    ~TestDelegate() { *destroyed_ = true; }

   private:
    bool* destroyed_;
    bool* prepared_;
  };

  // Construct a delegate with flags for indicating preparation/destruction.
  bool destroyed = false;
  bool prepared = false;
  {
    auto delegate = std::make_unique<TestDelegate>(&destroyed, &prepared);
    {
      // Load a model.
      auto model = FlatBufferModel::BuildFromFile(
          "tensorflow/lite/testdata/empty_model.bin");
      ASSERT_TRUE(model);
      // Now try to build it into an interpreter.
      std::unique_ptr<Interpreter> interpreter;

      TrivialResolver resolver;
      InterpreterBuilder builder(*model, resolver);
      builder.AddDelegate(delegate.get());  // Does not transfer ownership.
      // Loop to check we can construct multiple interpreters from one builder.
      for (int i = 0; i < 3; i++) {
        prepared = false;
        ASSERT_EQ(builder(&interpreter), kTfLiteOk);
        ASSERT_NE(interpreter, nullptr);

        // The delegate should be prepared as normal, and should be preserved.
        EXPECT_TRUE(prepared);
        EXPECT_FALSE(destroyed);

        // Interpreter interaction should not impact the delegate's validity.
        interpreter->AllocateTensors();
        interpreter->Invoke();
        EXPECT_FALSE(destroyed);
      }
    }
    EXPECT_NE(delegate, nullptr);
    EXPECT_FALSE(destroyed);
  }
  // Only after the delegate itself goes out of scope should the delegate be
  // destroyed.
  EXPECT_TRUE(destroyed);
}

// The model contains a while loop with a forwarding string input. This test
// makes sure that the dynamic tensor existence in the while subgraph's outputs
// is detected. If not, the while loop will be failed at handling the dynamic
// tensor handling as a static tensor.
TEST(BasicFlatBufferModel, TestHandleModelWithWhileOpContainsForwardingInput) {
  const auto model_path =
      "tensorflow/lite/testdata/while_op_with_forwarding_input.bin";

  std::unique_ptr<tflite::FlatBufferModel> model =
      FlatBufferModel::BuildFromFile(model_path);
  ASSERT_NE(model, nullptr);

  tflite::ops::builtin::BuiltinOpResolver resolver;
  InterpreterBuilder builder(*model, resolver);
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(builder(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  int32_t* tensor_data = interpreter->typed_tensor<int32_t>(0);
  tensor_data[0] = 20;

  auto tensor = interpreter->tensor(1);
  DynamicBuffer buf;
  buf.AddString("a", 1);
  buf.WriteToTensor(tensor, /*new_shape=*/nullptr);

  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);
}

TEST(BasicFlatBufferModel, TestHandleZeroSizeConstant) {
  TestErrorReporter reporter;
  FileCopyAllocation model_allocation(
      "tensorflow/lite/testdata/zero_size_constant.bin", &reporter);
  EXPECT_TRUE(model_allocation.valid());
  ::flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(model_allocation.base()),
      model_allocation.bytes());
  EXPECT_TRUE(VerifyModelBuffer(verifier));
  const Model* model_fb = ::tflite::GetModel(model_allocation.base());

  auto model = FlatBufferModel::BuildFromModel(model_fb);
  EXPECT_TRUE(model);

  std::unique_ptr<Interpreter> interpreter;
  EXPECT_EQ(
      InterpreterBuilder(*model, TrivialResolver(&dummy_reg))(&interpreter),
      kTfLiteOk);
  EXPECT_NE(interpreter, nullptr);

  EXPECT_EQ(interpreter->tensors_size(), 3);
  // Second tensor should be treated as constant.
  ASSERT_EQ(interpreter->tensor(1)->allocation_type, kTfLiteMmapRo);
}

// TODO(aselle): Add tests for serialization of builtin op data types.
// These tests will occur with the evaluation tests of individual operators,
// not here.

#if FLATBUFFERS_LITTLEENDIAN == 0
// A string tensor buffer records the string count in its leading int32 word.
// When that (untrusted) count implies more offset words than the buffer holds,
// ByteSwapBuffer must not swap past the end of the buffer.
TEST(BasicFlatBufferModel, ByteSwapStringBufferRespectsBufferSize) {
  // Only the first two words belong to the tensor buffer; the last two are
  // guards that must remain untouched.
  std::vector<int32_t> storage = {2, 0x11111111, 0x12345678, 0x23456789};
  const size_t buffer_size = 2 * sizeof(int32_t);
  FlatBufferModel::ByteSwapBuffer(
      static_cast<int8_t>(TensorType_STRING), buffer_size,
      reinterpret_cast<uint8_t*>(storage.data()), /*from_big_endian=*/true);
  EXPECT_EQ(storage[2], 0x12345678);
  EXPECT_EQ(storage[3], 0x23456789);
}

// A negative leading count is invalid. ByteSwapBuffer must swap only the count
// word rather than treating it as a large unsigned length and running over the
// whole buffer, which would corrupt the string character data.
TEST(BasicFlatBufferModel, ByteSwapStringBufferHandlesNegativeCount) {
  // storage[0] is the count (-1); the remaining words stand in for offset and
  // character data that must remain untouched.
  std::vector<int32_t> storage = {-1, 0x12345678, 0x23456789, 0x3456789a};
  const size_t buffer_size = storage.size() * sizeof(int32_t);
  FlatBufferModel::ByteSwapBuffer(
      static_cast<int8_t>(TensorType_STRING), buffer_size,
      reinterpret_cast<uint8_t*>(storage.data()), /*from_big_endian=*/true);
  EXPECT_EQ(storage[0], flatbuffers::EndianSwap<int32_t>(-1));
  EXPECT_EQ(storage[1], 0x12345678);
  EXPECT_EQ(storage[2], 0x23456789);
  EXPECT_EQ(storage[3], 0x3456789a);
}

// A buffer smaller than a single int32 word cannot even hold the string count.
// ByteSwapBuffer must break out before dereferencing bp[0] and leave it as is.
TEST(BasicFlatBufferModel, ByteSwapStringBufferTooSmall) {
  std::vector<uint8_t> storage = {0x01, 0x02};
  const size_t buffer_size = storage.size();
  FlatBufferModel::ByteSwapBuffer(static_cast<int8_t>(TensorType_STRING),
                                  buffer_size, storage.data(),
                                  /*from_big_endian=*/true);
  EXPECT_EQ(storage[0], 0x01);
  EXPECT_EQ(storage[1], 0x02);
}
#endif

}  // namespace tflite
