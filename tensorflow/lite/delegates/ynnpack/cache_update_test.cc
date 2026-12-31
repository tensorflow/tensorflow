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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "absl/log/absl_check.h"
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/delegates/ynnpack/ynnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model_builder.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
namespace ynnpack {
namespace {

struct CacheUpdateModelOptions {
  TensorType k_type = TensorType_FLOAT32;
  TensorType v_type = TensorType_FLOAT32;
  TensorType cache_k_type = TensorType_FLOAT32;
  int num_extra_inputs = 0;
  bool defer_allocate = false;
  bool expect_modify_ok = true;
};

class CacheUpdateModel {
 public:
  CacheUpdateModel(const std::vector<int32_t>& src_k_shape,
                   const std::vector<int32_t>& src_v_shape,
                   const std::vector<int32_t>& cache_k_shape,
                   const std::vector<int32_t>& cache_v_shape,
                   const std::vector<uint8_t>& attrs,
                   CacheUpdateModelOptions opts = {}) {
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<Buffer>> buffers;
    buffers.push_back(CreateBufferDirect(builder));

    std::vector<int32_t> params_shape = {1, 1, 1, 7};
    std::vector<flatbuffers::Offset<Tensor>> tensors;
    tensors.push_back(
        CreateTensorDirect(builder, &src_k_shape, opts.k_type, 0, "src_k"));
    tensors.push_back(
        CreateTensorDirect(builder, &src_v_shape, opts.v_type, 0, "src_v"));
    tensors.push_back(CreateTensorDirect(builder, &params_shape,
                                         TensorType_INT32, 0, "params"));
    tensors.push_back(CreateTensorDirect(builder, &cache_k_shape,
                                         opts.cache_k_type, 0, "cache_k"));
    tensors.push_back(
        CreateTensorDirect(builder, &cache_v_shape, opts.v_type, 0, "cache_v"));
    tensors.push_back(
        CreateTensorDirect(builder, &cache_k_shape, opts.k_type, 0, "out_k"));
    tensors.push_back(
        CreateTensorDirect(builder, &cache_v_shape, opts.v_type, 0, "out_v"));

    std::vector<int32_t> op_inputs = {0, 1, 2, 3, 4};
    std::vector<int32_t> sg0_inputs = {0, 1, 2, 3, 4};
    std::vector<int32_t> extra_shape = {1};
    for (int i = 0; i < opts.num_extra_inputs; ++i) {
      int tid = static_cast<int>(tensors.size());
      tensors.push_back(CreateTensorDirect(builder, &extra_shape,
                                           TensorType_INT32, 0, "extra"));
      op_inputs.push_back(tid);
      sg0_inputs.push_back(tid);
    }

    std::vector<flatbuffers::Offset<OperatorCode>> op_codes;
    op_codes.push_back(CreateOperatorCode(builder, 0, 0, 1,
                                          BuiltinOperator_STABLEHLO_COMPOSITE));

    std::vector<int32_t> op_outputs = {5, 6};
    auto comp_opts = CreateStableHLOCompositeOptionsDirect(
        builder, "odml.cache_update", /*decomposition_subgraph_index=*/1,
        attrs.empty() ? nullptr : &attrs, CustomOptionsFormat_FLEXBUFFERS,
        /*version=*/1);
    std::vector<flatbuffers::Offset<Operator>> ops;
    ops.push_back(CreateOperatorDirect(
        builder, /*opcode_index=*/0, &op_inputs, &op_outputs,
        BuiltinOptions_NONE, 0, nullptr, CustomOptionsFormat_FLEXBUFFERS,
        nullptr, /*intermediates=*/nullptr, /*large_custom_options_offset=*/0,
        /*large_custom_options_size=*/0,
        BuiltinOptions2_StableHLOCompositeOptions, comp_opts.Union()));

    std::vector<int32_t> sg0_outputs = {5, 6};
    auto sg0 = CreateSubGraphDirect(builder, &tensors, &sg0_inputs,
                                    &sg0_outputs, &ops, "main");
    std::vector<flatbuffers::Offset<Tensor>> empty_tensors;
    std::vector<int32_t> empty_ids;
    std::vector<flatbuffers::Offset<Operator>> empty_ops;
    auto sg1 =
        CreateSubGraphDirect(builder, &empty_tensors, &empty_ids, &empty_ids,
                             &empty_ops, "odml.cache_update.impl");
    std::vector<flatbuffers::Offset<SubGraph>> subgraphs = {sg0, sg1};

    auto model = CreateModelDirect(builder, 3, &op_codes, &subgraphs,
                                   "cache_update_test", &buffers);
    FinishModelBuffer(builder, model);
    flatbuffer_.assign(builder.GetBufferPointer(),
                       builder.GetBufferPointer() + builder.GetSize());

    model_ = FlatBufferModel::BuildFromBuffer(
        reinterpret_cast<const char*>(flatbuffer_.data()), flatbuffer_.size());
    ABSL_CHECK_NE(model_, nullptr);
    ops::builtin::BuiltinOpResolver resolver;
    ABSL_CHECK_EQ(InterpreterBuilder(*model_, resolver)(&interpreter_),
                  kTfLiteOk);
    ABSL_CHECK_NE(interpreter_, nullptr);

    TfLiteYNNPackDelegateOptions options =
        TfLiteYNNPackDelegateOptionsDefault();
    delegate_ = Interpreter::TfLiteDelegatePtr(
        TfLiteYNNPackDelegateCreate(&options), TfLiteYNNPackDelegateDelete);
    TfLiteStatus modify_status =
        interpreter_->ModifyGraphWithDelegate(delegate_.get());
    if (opts.expect_modify_ok) {
      ABSL_CHECK_EQ(modify_status, kTfLiteOk);
    }
    if (!opts.defer_allocate && modify_status == kTfLiteOk) {
      ABSL_CHECK_EQ(interpreter_->AllocateTensors(), kTfLiteOk);
    }

    for (int node_idx : interpreter_->execution_plan()) {
      const auto* node_and_reg = interpreter_->node_and_registration(node_idx);
      if (node_and_reg->second.custom_name != nullptr &&
          std::strcmp(node_and_reg->second.custom_name, "YNNPackCacheUpdate") ==
              0) {
        ++num_cache_update_nodes_;
      }
    }
  }

  int NumCacheUpdateNodes() const { return num_cache_update_nodes_; }
  Interpreter* interpreter() { return interpreter_.get(); }

 private:
  std::vector<uint8_t> flatbuffer_;
  std::unique_ptr<FlatBufferModel> model_;
  std::unique_ptr<Interpreter> interpreter_;
  Interpreter::TfLiteDelegatePtr delegate_{nullptr, nullptr};
  int num_cache_update_nodes_ = 0;
};

TEST(CacheUpdateTest, RingBufferWrapAroundAndUpdateLength) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Bool("is_ring_buffer", true);
    fbb.Int("k_cache_ts_idx", 2);
    fbb.Int("v_cache_ts_idx", 3);
    fbb.Int("k_update_ts_idx", 2);
    fbb.Int("v_update_ts_idx", 2);
  });
  fbb.Finish();

  // [1, H=2, T=3, D=4] updates into K=[1, 2, C=4, 4] and V=[1, 2, 4, C=4].
  CacheUpdateModel model({1, 2, 3, 4}, {1, 2, 3, 4}, {1, 2, 4, 4}, {1, 2, 4, 4},
                         fbb.GetBuffer());
  ASSERT_EQ(model.NumCacheUpdateNodes(), 1);

  Interpreter* interp = model.interpreter();
  float* src_k = interp->typed_input_tensor<float>(0);
  float* src_v = interp->typed_input_tensor<float>(1);
  int32_t* params = interp->typed_input_tensor<int32_t>(2);
  float* cache_k = interp->typed_input_tensor<float>(3);
  float* cache_v = interp->typed_input_tensor<float>(4);

  for (int i = 0; i < 2 * 4 * 4; ++i) {
    cache_k[i] = -1.0f;
    cache_v[i] = -2.0f;
  }
  for (int i = 0; i < 2 * 3 * 4; ++i) {
    src_k[i] = static_cast<float>(100 + i);
    src_v[i] = static_cast<float>(200 + i);
  }
  // token_offset = 3, update_length = 2 (writes slots 3 and 0, ignores t=2).
  std::memset(params, 0, 7 * sizeof(int32_t));
  params[0] = 3;
  params[3] = 2;

  ASSERT_EQ(interp->Invoke(), kTfLiteOk);

  const float* out_k = interp->typed_output_tensor<float>(0);
  const float* out_v = interp->typed_output_tensor<float>(1);
  for (int h = 0; h < 2; ++h) {
    for (int pos = 0; pos < 4; ++pos) {
      for (int d = 0; d < 4; ++d) {
        const float expected_k =
            (pos == 3) ? src_k[(h * 3 + 0) * 4 + d]
                       : (pos == 0 ? src_k[(h * 3 + 1) * 4 + d] : -1.0f);
        const float expected_v =
            (pos == 3) ? src_v[(h * 3 + 0) * 4 + d]
                       : (pos == 0 ? src_v[(h * 3 + 1) * 4 + d] : -2.0f);
        EXPECT_FLOAT_EQ(out_k[(h * 4 + pos) * 4 + d], expected_k);
        EXPECT_FLOAT_EQ(out_v[(h * 4 + d) * 4 + pos], expected_v);
      }
    }
  }
}

TEST(CacheUpdateTest, LinearModeWritesContiguousSlice) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Bool("is_ring_buffer", false); });
  fbb.Finish();

  CacheUpdateModel model({1, 2, 2, 4}, {1, 2, 2, 4}, {1, 2, 6, 4}, {1, 2, 4, 6},
                         fbb.GetBuffer());
  ASSERT_EQ(model.NumCacheUpdateNodes(), 1);

  Interpreter* interp = model.interpreter();
  float* src_k = interp->typed_input_tensor<float>(0);
  float* src_v = interp->typed_input_tensor<float>(1);
  int32_t* params = interp->typed_input_tensor<int32_t>(2);
  float* cache_k = interp->typed_input_tensor<float>(3);
  float* cache_v = interp->typed_input_tensor<float>(4);

  for (int i = 0; i < 2 * 6 * 4; ++i) {
    cache_k[i] = 0.0f;
    cache_v[i] = 0.0f;
  }
  for (int i = 0; i < 2 * 2 * 4; ++i) {
    src_k[i] = static_cast<float>(10 + i);
    src_v[i] = static_cast<float>(50 + i);
  }
  std::memset(params, 0, 7 * sizeof(int32_t));
  params[0] = 2;

  ASSERT_EQ(interp->Invoke(), kTfLiteOk);

  const float* out_k = interp->typed_output_tensor<float>(0);
  const float* out_v = interp->typed_output_tensor<float>(1);
  for (int h = 0; h < 2; ++h) {
    for (int pos = 0; pos < 6; ++pos) {
      for (int d = 0; d < 4; ++d) {
        const bool written = (pos == 2 || pos == 3);
        const int t = pos - 2;
        EXPECT_FLOAT_EQ(out_k[(h * 6 + pos) * 4 + d],
                        written ? src_k[(h * 2 + t) * 4 + d] : 0.0f);
        EXPECT_FLOAT_EQ(out_v[(h * 4 + d) * 6 + pos],
                        written ? src_v[(h * 2 + t) * 4 + d] : 0.0f);
      }
    }
  }
}

TEST(CacheUpdateTest, Float16AndBFloat16Dispatch) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Bool("is_ring_buffer", false); });
  fbb.Finish();

  for (TensorType dt : {TensorType_FLOAT16, TensorType_BFLOAT16}) {
    CacheUpdateModelOptions opts;
    opts.k_type = dt;
    opts.v_type = dt;
    opts.cache_k_type = dt;
    CacheUpdateModel model({1, 2, 2, 4}, {1, 2, 2, 4}, {1, 2, 5, 4},
                           {1, 2, 4, 5}, fbb.GetBuffer(), opts);
    ASSERT_EQ(model.NumCacheUpdateNodes(), 1);

    Interpreter* interp = model.interpreter();
    auto* src_k =
        reinterpret_cast<uint16_t*>(interp->input_tensor(0)->data.raw);
    auto* src_v =
        reinterpret_cast<uint16_t*>(interp->input_tensor(1)->data.raw);
    int32_t* params = interp->typed_input_tensor<int32_t>(2);
    auto* cache_k =
        reinterpret_cast<uint16_t*>(interp->input_tensor(3)->data.raw);
    auto* cache_v =
        reinterpret_cast<uint16_t*>(interp->input_tensor(4)->data.raw);

    for (int i = 0; i < 2 * 5 * 4; ++i) {
      cache_k[i] = 0x1111;
      cache_v[i] = 0x2222;
    }
    for (int i = 0; i < 2 * 2 * 4; ++i) {
      src_k[i] = static_cast<uint16_t>(0x3000 + i);
      src_v[i] = static_cast<uint16_t>(0x4000 + i);
    }
    std::memset(params, 0, 7 * sizeof(int32_t));
    params[0] = 1;

    ASSERT_EQ(interp->Invoke(), kTfLiteOk);

    const auto* out_k =
        reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
    const auto* out_v =
        reinterpret_cast<const uint16_t*>(interp->output_tensor(1)->data.raw);
    for (int h = 0; h < 2; ++h) {
      for (int pos = 0; pos < 5; ++pos) {
        for (int d = 0; d < 4; ++d) {
          const bool written = (pos == 1 || pos == 2);
          const int t = pos - 1;
          EXPECT_EQ(out_k[(h * 5 + pos) * 4 + d],
                    written ? src_k[(h * 2 + t) * 4 + d] : 0x1111);
          EXPECT_EQ(out_v[(h * 4 + d) * 5 + pos],
                    written ? src_v[(h * 2 + t) * 4 + d] : 0x2222);
        }
      }
    }
  }
}

TEST(CacheUpdateTest, TransposedUpdateLayouts) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Bool("is_ring_buffer", false);
    fbb.Int("k_cache_ts_idx", 2);
    fbb.Int("v_cache_ts_idx", 3);
    fbb.Int("k_update_ts_idx", 3);
    fbb.Int("v_update_ts_idx", 3);
  });
  fbb.Finish();

  // src_k, src_v: [1, H=2, D=4, T=2]; cache_k: [1, 2, C=5, 4];
  // cache_v: [1, 2, 4, C=5].
  CacheUpdateModel model({1, 2, 4, 2}, {1, 2, 4, 2}, {1, 2, 5, 4}, {1, 2, 4, 5},
                         fbb.GetBuffer());
  ASSERT_EQ(model.NumCacheUpdateNodes(), 1);

  Interpreter* interp = model.interpreter();
  float* src_k = interp->typed_input_tensor<float>(0);
  float* src_v = interp->typed_input_tensor<float>(1);
  int32_t* params = interp->typed_input_tensor<int32_t>(2);
  float* cache_k = interp->typed_input_tensor<float>(3);
  float* cache_v = interp->typed_input_tensor<float>(4);

  std::fill(cache_k, cache_k + 2 * 5 * 4, -1.0f);
  std::fill(cache_v, cache_v + 2 * 4 * 5, -2.0f);
  for (int i = 0; i < 2 * 4 * 2; ++i) {
    src_k[i] = static_cast<float>(100 + i);
    src_v[i] = static_cast<float>(200 + i);
  }
  std::memset(params, 0, 7 * sizeof(int32_t));
  params[0] = 2;

  ASSERT_EQ(interp->Invoke(), kTfLiteOk);

  const float* out_k = interp->typed_output_tensor<float>(0);
  const float* out_v = interp->typed_output_tensor<float>(1);
  for (int h = 0; h < 2; ++h) {
    for (int pos = 0; pos < 5; ++pos) {
      for (int d = 0; d < 4; ++d) {
        const bool written = (pos == 2 || pos == 3);
        const int t = pos - 2;
        EXPECT_FLOAT_EQ(out_k[(h * 5 + pos) * 4 + d],
                        written ? src_k[(h * 4 + d) * 2 + t] : -1.0f);
        EXPECT_FLOAT_EQ(out_v[(h * 4 + d) * 5 + pos],
                        written ? src_v[(h * 4 + d) * 2 + t] : -2.0f);
      }
    }
  }
}

TEST(CacheUpdateTest, InPlaceAliasedBuffers) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Bool("is_ring_buffer", false); });
  fbb.Finish();

  CacheUpdateModelOptions opts;
  opts.defer_allocate = true;
  CacheUpdateModel model({1, 2, 1, 4}, {1, 2, 1, 4}, {1, 2, 4, 4}, {1, 2, 4, 4},
                         fbb.GetBuffer(), opts);
  ASSERT_EQ(model.NumCacheUpdateNodes(), 1);

  Interpreter* interp = model.interpreter();
  alignas(64) float buf_k[2 * 4 * 4];
  alignas(64) float buf_v[2 * 4 * 4];
  std::fill(std::begin(buf_k), std::end(buf_k), -5.0f);
  std::fill(std::begin(buf_v), std::end(buf_v), -6.0f);

  TfLiteCustomAllocation alloc_k{buf_k, sizeof(buf_k)};
  TfLiteCustomAllocation alloc_v{buf_v, sizeof(buf_v)};
  ASSERT_EQ(interp->SetCustomAllocationForTensor(3, alloc_k), kTfLiteOk);
  ASSERT_EQ(interp->SetCustomAllocationForTensor(5, alloc_k), kTfLiteOk);
  ASSERT_EQ(interp->SetCustomAllocationForTensor(4, alloc_v), kTfLiteOk);
  ASSERT_EQ(interp->SetCustomAllocationForTensor(6, alloc_v), kTfLiteOk);
  ASSERT_EQ(interp->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(interp->input_tensor(3)->data.raw,
            interp->output_tensor(0)->data.raw);
  ASSERT_EQ(interp->input_tensor(4)->data.raw,
            interp->output_tensor(1)->data.raw);

  float* src_k = interp->typed_input_tensor<float>(0);
  float* src_v = interp->typed_input_tensor<float>(1);
  int32_t* params = interp->typed_input_tensor<int32_t>(2);
  for (int i = 0; i < 2 * 1 * 4; ++i) {
    src_k[i] = static_cast<float>(30 + i);
    src_v[i] = static_cast<float>(60 + i);
  }
  std::memset(params, 0, 7 * sizeof(int32_t));
  params[0] = 2;

  ASSERT_EQ(interp->Invoke(), kTfLiteOk);

  for (int h = 0; h < 2; ++h) {
    for (int pos = 0; pos < 4; ++pos) {
      for (int d = 0; d < 4; ++d) {
        EXPECT_FLOAT_EQ(buf_k[(h * 4 + pos) * 4 + d],
                        pos == 2 ? src_k[h * 4 + d] : -5.0f);
        EXPECT_FLOAT_EQ(buf_v[(h * 4 + d) * 4 + pos],
                        pos == 2 ? src_v[h * 4 + d] : -6.0f);
      }
    }
  }
}

TEST(CacheUpdateTest, Int8CacheDispatch) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Bool("is_ring_buffer", false); });
  fbb.Finish();

  CacheUpdateModelOptions opts;
  opts.k_type = TensorType_INT8;
  opts.v_type = TensorType_INT8;
  opts.cache_k_type = TensorType_INT8;
  CacheUpdateModel model({1, 2, 1, 4}, {1, 2, 1, 4}, {1, 2, 4, 4}, {1, 2, 4, 4},
                         fbb.GetBuffer(), opts);
  ASSERT_EQ(model.NumCacheUpdateNodes(), 1);

  Interpreter* interp = model.interpreter();
  int8_t* src_k = interp->typed_input_tensor<int8_t>(0);
  int8_t* src_v = interp->typed_input_tensor<int8_t>(1);
  int32_t* params = interp->typed_input_tensor<int32_t>(2);
  int8_t* cache_k = interp->typed_input_tensor<int8_t>(3);
  int8_t* cache_v = interp->typed_input_tensor<int8_t>(4);
  std::fill(cache_k, cache_k + 2 * 4 * 4, static_cast<int8_t>(-7));
  std::fill(cache_v, cache_v + 2 * 4 * 4, static_cast<int8_t>(-8));
  for (int i = 0; i < 2 * 4; ++i) {
    src_k[i] = static_cast<int8_t>(10 + i);
    src_v[i] = static_cast<int8_t>(30 + i);
  }
  std::memset(params, 0, 7 * sizeof(int32_t));
  params[0] = 2;

  ASSERT_EQ(interp->Invoke(), kTfLiteOk);

  const int8_t* out_k = interp->typed_output_tensor<int8_t>(0);
  const int8_t* out_v = interp->typed_output_tensor<int8_t>(1);
  for (int h = 0; h < 2; ++h) {
    for (int pos = 0; pos < 4; ++pos) {
      for (int d = 0; d < 4; ++d) {
        EXPECT_EQ(out_k[(h * 4 + pos) * 4 + d],
                  pos == 2 ? src_k[h * 4 + d] : static_cast<int8_t>(-7));
        EXPECT_EQ(out_v[(h * 4 + d) * 4 + pos],
                  pos == 2 ? src_v[h * 4 + d] : static_cast<int8_t>(-8));
      }
    }
  }
}

TEST(CacheUpdateTest, UnsupportedOpsNotDelegated) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Bool("is_ring_buffer", false); });
  fbb.Finish();

  // Sub-byte INT4 cache is rejected.
  {
    CacheUpdateModelOptions opts;
    opts.k_type = TensorType_INT4;
    opts.v_type = TensorType_INT4;
    opts.cache_k_type = TensorType_INT4;
    opts.expect_modify_ok = false;
    opts.defer_allocate = true;
    CacheUpdateModel model({1, 2, 1, 4}, {1, 2, 1, 4}, {1, 2, 4, 4},
                           {1, 2, 4, 4}, fbb.GetBuffer(), opts);
    EXPECT_EQ(model.NumCacheUpdateNodes(), 0);
  }
  // Mismatched src_k vs cache_k dtype.
  {
    CacheUpdateModelOptions opts;
    opts.k_type = TensorType_FLOAT32;
    opts.cache_k_type = TensorType_FLOAT16;
    opts.expect_modify_ok = false;
    opts.defer_allocate = true;
    CacheUpdateModel model({1, 2, 1, 4}, {1, 2, 1, 4}, {1, 2, 4, 4},
                           {1, 2, 4, 4}, fbb.GetBuffer(), opts);
    EXPECT_EQ(model.NumCacheUpdateNodes(), 0);
  }
  // Malformed FlexBuffers attributes.
  {
    CacheUpdateModelOptions opts;
    opts.expect_modify_ok = false;
    opts.defer_allocate = true;
    std::vector<uint8_t> bad_attrs = {0xff, 0xff, 0xff};
    CacheUpdateModel model({1, 2, 1, 4}, {1, 2, 1, 4}, {1, 2, 4, 4},
                           {1, 2, 4, 4}, bad_attrs, opts);
    EXPECT_EQ(model.NumCacheUpdateNodes(), 0);
  }
  // Zero-sized update_tokens is rejected rather than failing at Invoke.
  {
    CacheUpdateModelOptions opts;
    opts.expect_modify_ok = false;
    opts.defer_allocate = true;
    CacheUpdateModel model({1, 2, 0, 4}, {1, 2, 0, 4}, {1, 2, 4, 4},
                           {1, 2, 4, 4}, fbb.GetBuffer(), opts);
    EXPECT_EQ(model.NumCacheUpdateNodes(), 0);
  }
}

TEST(CacheUpdateTest, BoundaryOffsetsHeadBroadcastSevenInputsAndResize) {
  // Linear OOB truncation, single-head broadcast (src_heads=1 ->
  // cache_heads=2), non-zero token_index_offset_param_idx, 7 inputs, and
  // dynamic resize.
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Bool("is_ring_buffer", false);
    fbb.Int("token_index_offset_param_idx", 1);
  });
  fbb.Finish();

  CacheUpdateModelOptions opts;
  opts.num_extra_inputs = 2;  // 7-input composite with indices_k/indices_v.
  CacheUpdateModel model({1, 1, 3, 4}, {1, 1, 3, 4}, {1, 2, 4, 4}, {1, 2, 4, 4},
                         fbb.GetBuffer(), opts);
  ASSERT_EQ(model.NumCacheUpdateNodes(), 1);

  Interpreter* interp = model.interpreter();
  float* src_k = interp->typed_input_tensor<float>(0);
  float* src_v = interp->typed_input_tensor<float>(1);
  int32_t* params = interp->typed_input_tensor<int32_t>(2);
  float* cache_k = interp->typed_input_tensor<float>(3);
  float* cache_v = interp->typed_input_tensor<float>(4);

  std::fill(cache_k, cache_k + 2 * 4 * 4, 0.0f);
  std::fill(cache_v, cache_v + 2 * 4 * 4, 0.0f);
  for (int i = 0; i < 3 * 4; ++i) {
    src_k[i] = static_cast<float>(10 + i);
    src_v[i] = static_cast<float>(50 + i);
  }
  // token_offset = -1 with T = 3: t=0 -> -1 (dropped), t=1 -> 0, t=2 -> 1.
  std::memset(params, 0, 7 * sizeof(int32_t));
  params[1] = -1;
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);

  const float* out_k = interp->typed_output_tensor<float>(0);
  for (int h = 0; h < 2; ++h) {
    for (int pos = 0; pos < 4; ++pos) {
      for (int d = 0; d < 4; ++d) {
        const float expected = (pos < 2) ? src_k[(pos + 1) * 4 + d] : 0.0f;
        EXPECT_FLOAT_EQ(out_k[(h * 4 + pos) * 4 + d], expected);
      }
    }
  }

  // Dynamic ResizeInputTensor: change T from 3 to 2 and write past cache_size.
  ASSERT_EQ(interp->ResizeInputTensor(0, {1, 1, 2, 4}), kTfLiteOk);
  ASSERT_EQ(interp->ResizeInputTensor(1, {1, 1, 2, 4}), kTfLiteOk);
  ASSERT_EQ(interp->AllocateTensors(), kTfLiteOk);
  src_k = interp->typed_input_tensor<float>(0);
  src_v = interp->typed_input_tensor<float>(1);
  params = interp->typed_input_tensor<int32_t>(2);
  cache_k = interp->typed_input_tensor<float>(3);
  cache_v = interp->typed_input_tensor<float>(4);
  std::fill(cache_k, cache_k + 2 * 4 * 4, 0.0f);
  std::fill(cache_v, cache_v + 2 * 4 * 4, 0.0f);
  for (int i = 0; i < 2 * 4; ++i) {
    src_k[i] = static_cast<float>(90 + i);
    src_v[i] = static_cast<float>(120 + i);
  }
  // token_offset = 3 with T = 2: t=0 -> 3, t=1 -> 4 (dropped).
  std::memset(params, 0, 7 * sizeof(int32_t));
  params[1] = 3;
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  out_k = interp->typed_output_tensor<float>(0);
  for (int h = 0; h < 2; ++h) {
    for (int d = 0; d < 4; ++d) {
      EXPECT_FLOAT_EQ(out_k[(h * 4 + 3) * 4 + d], src_k[d]);
      EXPECT_FLOAT_EQ(out_k[(h * 4 + 0) * 4 + d], 0.0f);
    }
  }
}

TEST(CacheUpdateTest, RingBufferNegativeOffsetAndZeroUpdateLength) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Bool("is_ring_buffer", true); });
  fbb.Finish();

  CacheUpdateModel model({1, 1, 2, 4}, {1, 1, 2, 4}, {1, 1, 4, 4}, {1, 1, 4, 4},
                         fbb.GetBuffer());
  ASSERT_EQ(model.NumCacheUpdateNodes(), 1);

  Interpreter* interp = model.interpreter();
  float* src_k = interp->typed_input_tensor<float>(0);
  float* src_v = interp->typed_input_tensor<float>(1);
  int32_t* params = interp->typed_input_tensor<int32_t>(2);
  float* cache_k = interp->typed_input_tensor<float>(3);
  float* cache_v = interp->typed_input_tensor<float>(4);
  std::fill(cache_k, cache_k + 4 * 4, -3.0f);
  std::fill(cache_v, cache_v + 4 * 4, -4.0f);
  for (int i = 0; i < 2 * 4; ++i) {
    src_k[i] = static_cast<float>(20 + i);
    src_v[i] = static_cast<float>(40 + i);
  }

  // Negative offset -1 wraps to slot 3; update_length = 1 writes only slot 3.
  std::memset(params, 0, 7 * sizeof(int32_t));
  params[0] = -1;
  params[3] = 1;
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  const float* out_k = interp->typed_output_tensor<float>(0);
  for (int pos = 0; pos < 4; ++pos) {
    for (int d = 0; d < 4; ++d) {
      EXPECT_FLOAT_EQ(out_k[pos * 4 + d], pos == 3 ? src_k[d] : -3.0f);
    }
  }

  // Non-positive update_length = 0 leaves cache unchanged.
  params[0] = 0;
  params[3] = 0;
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  out_k = interp->typed_output_tensor<float>(0);
  for (int i = 0; i < 4 * 4; ++i) {
    EXPECT_FLOAT_EQ(out_k[i], -3.0f);
  }
}

}  // namespace
}  // namespace ynnpack
}  // namespace tflite
