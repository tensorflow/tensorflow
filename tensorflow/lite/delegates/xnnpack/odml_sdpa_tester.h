/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#ifndef TENSORFLOW_LITE_DELEGATES_XNNPACK_ODML_SDPA_TESTER_H_
#define TENSORFLOW_LITE_DELEGATES_XNNPACK_ODML_SDPA_TESTER_H_

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "tensorflow/lite/c/common.h"

namespace tflite {
namespace xnnpack {

constexpr const char kOdmlSdpaCompositeMqa[] = "odml_sdpa_composite_mqa";
constexpr const char kOdmlSdpaCompositeMha[] = "odml_sdpa_composite_mha";
constexpr const char kOdmlSdpaCompositeGqa[] = "odml_sdpa_composite_gqa";
constexpr const char kOdmlSdpaCustom[] = "odml_sdpa_custom";

class ODMLSDPATester {
 public:
  ODMLSDPATester() = default;
  ODMLSDPATester(const ODMLSDPATester&) = delete;
  ODMLSDPATester& operator=(const ODMLSDPATester&) = delete;

  explicit ODMLSDPATester(const std::string& model_name)
      : model_name_(model_name) {};

  inline ODMLSDPATester& QueryShape(std::initializer_list<int32_t> shape) {
    EXPECT_THAT(shape, testing::Each(testing::Gt(0)));
    query_shape_ = std::vector<int32_t>(shape.begin(), shape.end());
    query_size_ = ComputeSize(query_shape_);
    return *this;
  }

  inline const std::vector<int32_t>& QueryShape() const { return query_shape_; }

  inline ODMLSDPATester& KeyShape(std::initializer_list<int32_t> shape) {
    EXPECT_THAT(shape, testing::Each(testing::Gt(0)));
    key_shape_ = std::vector<int32_t>(shape.begin(), shape.end());
    key_size_ = ComputeSize(key_shape_);
    return *this;
  }

  inline const std::vector<int32_t>& KeyShape() const { return key_shape_; }

  inline ODMLSDPATester& ValueShape(std::initializer_list<int32_t> shape) {
    EXPECT_THAT(shape, testing::Each(testing::Gt(0)));
    value_shape_ = std::vector<int32_t>(shape.begin(), shape.end());
    value_size_ = ComputeSize(value_shape_);
    return *this;
  }

  inline const std::vector<int32_t>& ValueShape() const { return value_shape_; }

  inline ODMLSDPATester& MaskShape(std::initializer_list<int32_t> shape) {
    EXPECT_THAT(shape, testing::Each(testing::Gt(0)));
    mask_shape_ = std::vector<int32_t>(shape.begin(), shape.end());
    mask_size_ = ComputeSize(mask_shape_);
    return *this;
  }

  int32_t Batch() const { return query_shape_[0]; };
  int32_t InputSeqLen() const { return query_shape_[1]; };
  int32_t QHeads() const { return query_shape_[2]; };
  int32_t HeadDim() const { return query_shape_[3]; };
  int32_t MaxSeqLen() const { return key_shape_[1]; };
  int32_t KVHeads() const { return key_shape_[2]; };

  inline const std::vector<int32_t>& MaskShape() const { return mask_shape_; }

  inline int32_t QuerySize() const { return query_size_; }

  inline int32_t KeySize() const { return key_size_; }

  inline int32_t ValueSize() const { return value_size_; }

  inline int32_t MaskSize() const { return mask_size_; }

  std::vector<int32_t> OutputShape() const;

  static int32_t ComputeSize(const std::vector<int32_t>& shape);

  void Test(TfLiteDelegate* delegate) const;

 private:
  std::vector<char> CreateTfLiteModel() const;

  std::vector<int32_t> query_shape_;
  std::vector<int32_t> key_shape_;
  std::vector<int32_t> value_shape_;
  std::vector<int32_t> mask_shape_;
  int32_t query_size_ = 1;
  int32_t key_size_ = 1;
  int32_t value_size_ = 1;
  int32_t mask_size_ = 1;
  std::string model_name_;
};

class DynamicSDPATester {
 public:
  enum class OpKind {
    kStablehloComposite,
    kCustom,
  };

  enum class Layout {
    kSeqMajor,
    kTransposed,
  };

  DynamicSDPATester& Kind(OpKind kind) {
    op_kind_ = kind;
    return *this;
  }

  DynamicSDPATester& LayoutMode(Layout layout) {
    layout_ = layout;
    return *this;
  }

  DynamicSDPATester& QueryShape(std::vector<int32_t> shape) {
    query_shape_ = std::move(shape);
    return *this;
  }

  DynamicSDPATester& KeyShape(std::vector<int32_t> shape) {
    key_shape_ = std::move(shape);
    return *this;
  }

  DynamicSDPATester& ValueShape(std::vector<int32_t> shape) {
    value_shape_ = std::move(shape);
    return *this;
  }

  DynamicSDPATester& MaskShape(std::vector<int32_t> shape) {
    mask_shape_ = std::move(shape);
    return *this;
  }

  DynamicSDPATester& OptionalNullMask(bool optional_null_mask) {
    optional_null_mask_ = optional_null_mask;
    return *this;
  }

  DynamicSDPATester& MaskType(TfLiteType mask_type) {
    mask_type_ = mask_type;
    return *this;
  }

  DynamicSDPATester& ParamShape(std::vector<int32_t> shape) {
    param_shape_ = std::move(shape);
    return *this;
  }

  DynamicSDPATester& ParamType(TfLiteType param_type) {
    param_type_ = param_type;
    return *this;
  }

  DynamicSDPATester& WithParam(bool with_param) {
    with_param_ = with_param;
    return *this;
  }

  DynamicSDPATester& QuantizeParam(bool quantize_param) {
    quantize_param_ = quantize_param;
    return *this;
  }

  DynamicSDPATester& QKVType(TfLiteType qkv_type) {
    qkv_type_ = qkv_type;
    return *this;
  }

  DynamicSDPATester& Scale(float scale) {
    scale_ = scale;
    return *this;
  }

  DynamicSDPATester& ScaleAsDouble(bool as_double) {
    scale_as_double_ = as_double;
    return *this;
  }

  DynamicSDPATester& LogitCap(float logit_cap) {
    logit_cap_ = logit_cap;
    return *this;
  }

  DynamicSDPATester& Softcap(float softcap) {
    softcap_ = softcap;
    return *this;
  }

  DynamicSDPATester& KTsIdx(int k_ts_idx) {
    k_ts_idx_ = k_ts_idx;
    return *this;
  }

  DynamicSDPATester& VTsIdx(int v_ts_idx) {
    v_ts_idx_ = v_ts_idx;
    return *this;
  }

  DynamicSDPATester& EmptyAttributes(bool empty) {
    empty_attributes_ = empty;
    return *this;
  }

  DynamicSDPATester& SurroundWithAddOps(bool surround) {
    surround_with_add_ops_ = surround;
    return *this;
  }

  DynamicSDPATester& ActiveTokenSteps(std::vector<int64_t> steps) {
    active_token_steps_ = std::move(steps);
    return *this;
  }

  // Runs the model across `active_token_steps_` with NaN-poisoned inactive KV
  // and mask tails, verifying delegation and numerical accuracy against a CPU
  // reference implementation.
  void Test(TfLiteDelegate* delegate) const;

  // Verifies that ModifyGraphWithDelegate rejects an unsupported configuration
  // (e.g., non-float32 mask/QKV or invalid shapes in test mode).
  void ExpectDelegationRejected(TfLiteDelegate* delegate) const;

  // Verifies runtime ResizeInputTensor + AllocateTensors transitions (including
  // changing T, B, and S_max across MQA/GQA paths).
  void TestResizeTransitions(TfLiteDelegate* delegate) const;

 private:
  std::vector<char> CreateTfLiteModel() const;

  OpKind op_kind_ = OpKind::kStablehloComposite;
  Layout layout_ = Layout::kSeqMajor;
  std::vector<int32_t> query_shape_ = {1, 1, 4, 8};
  std::vector<int32_t> key_shape_ = {1, 16, 4, 8};
  std::vector<int32_t> value_shape_ = {1, 16, 4, 8};
  std::optional<std::vector<int32_t>> mask_shape_;
  bool optional_null_mask_ = false;
  TfLiteType mask_type_ = kTfLiteFloat32;
  std::vector<int32_t> param_shape_ = {1};
  TfLiteType param_type_ = kTfLiteInt32;
  bool with_param_ = true;
  bool quantize_param_ = false;
  TfLiteType qkv_type_ = kTfLiteFloat32;
  std::optional<float> scale_;
  bool scale_as_double_ = false;
  std::optional<float> logit_cap_;
  std::optional<float> softcap_;
  std::optional<int> k_ts_idx_;
  std::optional<int> v_ts_idx_;
  bool empty_attributes_ = false;
  bool surround_with_add_ops_ = false;
  std::vector<int64_t> active_token_steps_ = {1, 5, 16, 3};
};

}  // namespace xnnpack
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_XNNPACK_ODML_SDPA_TESTER_H_
