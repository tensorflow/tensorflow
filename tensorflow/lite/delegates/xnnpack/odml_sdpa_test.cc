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

#include <memory>
#include <ostream>
#include <string>

#include <gtest/gtest.h>
#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/delegates/xnnpack/odml_sdpa_tester.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"

namespace tflite {
namespace xnnpack {

struct SDPATestParams {
  std::string model_name;
  std::string custom_test_name;
  int batch;
  int input_seq_len;
  int max_seq_len;
  int q_heads;
  int kv_heads;
  int head_dim;  // embedding_dim//q_heads
};

void PrintTo(const SDPATestParams& p, std::ostream* os) {
  if (p.model_name != kOdmlSdpaCustom) {
    *os << "{ TFLite file: " << p.model_name << ".tflite.bin }";
  } else {
    *os << "{ Custom test: " << p.custom_test_name << ", b:" << p.batch
        << ", isl:" << p.input_seq_len << ", msl:" << p.max_seq_len
        << ", q:" << p.q_heads << ", k:" << p.kv_heads << "h:" << p.head_dim
        << " }";
  }
}

std::string TestName(const testing::TestParamInfo<SDPATestParams>& info) {
  if (info.param.model_name != kOdmlSdpaCustom) {
    return info.param.model_name;
  }
  return "CustomOp" + info.param.custom_test_name;
}

class SDPATest : public testing::TestWithParam<SDPATestParams> {};

TEST_P(SDPATest, CompareWithTFLiteReference) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  const SDPATestParams& p = GetParam();

  ODMLSDPATester tester(p.model_name);
  if (p.model_name == kOdmlSdpaCustom) {
    tester
        .QueryShape({p.batch, p.input_seq_len, p.q_heads, p.head_dim})  // q
        .KeyShape({p.batch, p.max_seq_len, p.kv_heads, p.head_dim})     // k
        .ValueShape({p.batch, p.max_seq_len, p.kv_heads, p.head_dim})   // v
        .MaskShape({p.batch, 1, p.input_seq_len, p.max_seq_len});       // mask
  }
  tester.Test(xnnpack_delegate.get());
}

INSTANTIATE_TEST_SUITE_P(SDPA, SDPATest,
                         testing::Values(SDPATestParams{kOdmlSdpaCompositeMqa},
                                         SDPATestParams{kOdmlSdpaCompositeMha},
                                         SDPATestParams{kOdmlSdpaCompositeGqa},
                                         SDPATestParams{
                                             kOdmlSdpaCustom,
                                             /*.custom_test_name=*/"MQA",
                                             /*.batch=*/1,
                                             /*.input_seq_len=*/1,
                                             /*.max_seq_len=*/64,
                                             /*.q_heads=*/32,
                                             /*.kv_heads=*/1,
                                             /*.head_dim=*/4,
                                         },
                                         SDPATestParams{
                                             kOdmlSdpaCustom,
                                             /*.custom_test_name=*/"MHA",
                                             /*.batch=*/1,
                                             /*.input_seq_len=*/1,
                                             /*.max_seq_len=*/64,
                                             /*.q_heads=*/32,
                                             /*.kv_heads=*/32,
                                             /*.head_dim=*/4,
                                         },
                                         SDPATestParams{
                                             kOdmlSdpaCustom,
                                             /*.custom_test_name=*/"GQA",
                                             /*.batch=*/1,
                                             /*.input_seq_len=*/1,
                                             /*.max_seq_len=*/64,
                                             /*.q_heads=*/32,
                                             /*.kv_heads=*/4,
                                             /*.head_dim=*/4,
                                         }),
                         TestName);

TEST(DynamicSDPATest, CompositeMhaMaskedInt32) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .QueryShape({1, 1, 8, 16})
      .KeyShape({1, 32, 8, 16})
      .ValueShape({1, 32, 8, 16})
      .MaskShape({1, 1, 1, 32})
      .ParamShape({1})
      .ParamType(kTfLiteInt32)
      .ActiveTokenSteps({1, 7, 13, 32, 3, 0, -5, 100, 1})
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, CompositeGqaUnmaskedInt64) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .QueryShape({1, 2, 16, 8})
      .KeyShape({1, 24, 4, 8})
      .ValueShape({1, 24, 4, 8})
      .ParamShape({1})
      .ParamType(kTfLiteInt64)
      .Scale(0.3f)
      .ScaleAsDouble(true)
      .LogitCap(5.0f)
      .ActiveTokenSteps({1, 6, 15, 24, 4})
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, CompositeMqaOptionalNullMaskMultiElemParam) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  for (auto kind : {DynamicSDPATester::OpKind::kStablehloComposite,
                    DynamicSDPATester::OpKind::kCustom}) {
    DynamicSDPATester()
        .Kind(kind)
        .QueryShape({1, 1, 8, 12})
        .KeyShape({1, 32, 1, 12})
        .ValueShape({1, 32, 1, 12})
        .OptionalNullMask(true)
        .ParamShape({1, 1, 1, 7})
        .ParamType(kTfLiteInt32)
        .EmptyAttributes(true)
        .ActiveTokenSteps({1, 9, 17, 32, 2})
        .Test(xnnpack_delegate.get());
  }
}

TEST(DynamicSDPATest, CustomOpMqaMaskedLogitCapMultiThread) {
  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  options.num_threads = 4;
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(&options),
                       TfLiteXNNPackDelegateDelete);
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kCustom)
      .QueryShape({1, 3, 8, 8})
      .KeyShape({1, 20, 1, 8})
      .ValueShape({1, 20, 1, 8})
      .MaskShape({1, 1, 3, 20})
      .ParamShape({1, 1, 1, 7})
      .ParamType(kTfLiteInt64)
      .LogitCap(4.0f)
      .ActiveTokenSteps({1, 5, 12, 20, 3})
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, BatchedGqaAndBatchedKvHeadsOne) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  // B > 1 with kv_heads > 1 (batched GQA scratch copy path).
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .QueryShape({2, 3, 8, 8})
      .KeyShape({2, 24, 2, 8})
      .ValueShape({2, 24, 2, 8})
      .MaskShape({2, 1, 3, 24})
      .ParamShape({1})
      .ParamType(kTfLiteInt32)
      .LogitCap(0.0f)  // 0 disables logit cap without dividing by zero.
      .ActiveTokenSteps({1, 7, 24, 5})
      .Test(xnnpack_delegate.get());

  // B > 1 with kv_heads == 1 (must fall through to GQA BMM, not MQA FC).
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kCustom)
      .QueryShape({2, 2, 4, 8})
      .KeyShape({2, 16, 1, 8})
      .ValueShape({2, 16, 1, 8})
      .MaskShape({2, 16})  // Rank-2 broadcastable mask [T, S_max].
      .ParamShape({1})
      .ParamType(kTfLiteInt32)
      .ActiveTokenSteps({1, 6, 16, 3})
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, Rank1MaskZeroCopyAndSurroundingOps) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .QueryShape({1, 2, 4, 8})
      .KeyShape({1, 20, 4, 8})
      .ValueShape({1, 20, 4, 8})
      .MaskShape({20})
      .ParamShape({1})
      .ParamType(kTfLiteInt32)
      .SurroundWithAddOps(true)
      .ActiveTokenSteps({1, 8, 20, 4})
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, ResizeTransitions) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .QueryShape({1, 1, 4, 8})
      .KeyShape({1, 16, 1, 8})
      .ValueShape({1, 16, 1, 8})
      .MaskShape({1, 1, 1, 16})
      .ParamShape({1})
      .ParamType(kTfLiteInt32)
      .TestResizeTransitions(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, SeqMajorBoolMask) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  // Single-row BOOL mask.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .QueryShape({1, 1, 8, 8})
      .KeyShape({1, 24, 4, 8})
      .ValueShape({1, 24, 4, 8})
      .MaskShape({1, 1, 1, 24})
      .MaskType(kTfLiteBool)
      .ParamShape({1, 1, 1, 7})
      .ParamType(kTfLiteInt32)
      .ActiveTokenSteps({1, 7, 15, 24, 3})
      .Test(xnnpack_delegate.get());

  // Multi-row BOOL mask with batched inputs.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kCustom)
      .QueryShape({2, 3, 4, 8})
      .KeyShape({2, 20, 2, 8})
      .ValueShape({2, 20, 2, 8})
      .MaskShape({2, 1, 3, 20})
      .MaskType(kTfLiteBool)
      .ParamShape({1})
      .ParamType(kTfLiteInt64)
      .ActiveTokenSteps({1, 6, 20, 4})
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, TransposedGqaDecodeAndPrefillBoolMask) {
  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  options.num_threads = 4;
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(&options),
                       TfLiteXNNPackDelegateDelete);
  // Decode GQA (Qwen3-like: N_q=16, N_kv=8, T=1, BOOL mask, [1,1,1,7] param,
  // k_ts_idx=2, v_ts_idx=3, default scale=1.0). Exercises 4D GQA-fold path.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({1, 16, 1, 32})
      .KeyShape({1, 8, 64, 32})
      .ValueShape({1, 8, 32, 64})
      .MaskShape({1, 1, 1, 64})
      .MaskType(kTfLiteBool)
      .ParamShape({1, 1, 1, 7})
      .ParamType(kTfLiteInt32)
      .KTsIdx(2)
      .VTsIdx(3)
      .ActiveTokenSteps({1, 7, 19, 64, 3, 0, -5, 100, 1})
      .Test(xnnpack_delegate.get());

  // Prefill GQA (T > 1, BOOL mask). Exercises 5D zero-reshape GQA path.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({1, 16, 5, 16})
      .KeyShape({1, 8, 48, 16})
      .ValueShape({1, 8, 16, 48})
      .MaskShape({1, 1, 5, 48})
      .MaskType(kTfLiteBool)
      .ParamShape({1, 1, 1, 7})
      .ParamType(kTfLiteInt32)
      .KTsIdx(2)
      .VTsIdx(3)
      .ActiveTokenSteps({1, 5, 17, 48, 9})
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, TransposedPerHeadMaskSoftcapAndScale) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  // Batched decode GQA (T=1) with per-head BOOL mask and softcap.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({2, 8, 1, 8})
      .KeyShape({2, 2, 24, 8})
      .ValueShape({2, 2, 8, 24})
      .MaskShape({2, 8, 1, 24})
      .MaskType(kTfLiteBool)
      .ParamShape({1})
      .ParamType(kTfLiteInt32)
      .Softcap(5.0f)
      .Scale(0.35f)
      .ActiveTokenSteps({1, 6, 24, 4})
      .Test(xnnpack_delegate.get());

  // Batched prefill GQA (T=3) with per-head FP32 mask and matching
  // logit_cap/softcap.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kCustom)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({2, 8, 3, 8})
      .KeyShape({2, 2, 20, 8})
      .ValueShape({2, 2, 8, 20})
      .MaskShape({2, 8, 3, 20})
      .MaskType(kTfLiteFloat32)
      .ParamShape({1, 1, 1, 7})
      .ParamType(kTfLiteInt64)
      .LogitCap(4.0f)
      .Softcap(4.0f)
      .ActiveTokenSteps({1, 7, 20, 3})
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, TransposedMqaMhaUnmaskedAndSurroundingOps) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  // MQA (B=1, kv_heads=1 -> FC fast path, zero-copy K, sliced V), unmasked.
  for (auto kind : {DynamicSDPATester::OpKind::kStablehloComposite,
                    DynamicSDPATester::OpKind::kCustom}) {
    DynamicSDPATester()
        .Kind(kind)
        .LayoutMode(DynamicSDPATester::Layout::kTransposed)
        .QueryShape({1, 8, 2, 12})
        .KeyShape({1, 1, 32, 12})
        .ValueShape({1, 1, 12, 32})
        .OptionalNullMask(true)
        .ParamShape({1, 1, 1, 7})
        .ParamType(kTfLiteInt32)
        .EmptyAttributes(true)
        .ActiveTokenSteps({1, 9, 32, 4})
        .Test(xnnpack_delegate.get());
  }

  // MHA with rank-1 BOOL mask and surrounding ADD partitions.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({1, 4, 3, 8})
      .KeyShape({1, 4, 24, 8})
      .ValueShape({1, 4, 8, 24})
      .MaskShape({24})
      .MaskType(kTfLiteBool)
      .ParamShape({1})
      .ParamType(kTfLiteInt32)
      .SurroundWithAddOps(true)
      .ActiveTokenSteps({1, 8, 24, 5})
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, TransposedResizeTransitions) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({1, 4, 1, 8})
      .KeyShape({1, 1, 16, 8})
      .ValueShape({1, 1, 8, 16})
      .MaskShape({1, 1, 1, 16})
      .MaskType(kTfLiteBool)
      .ParamShape({1, 1, 1, 7})
      .ParamType(kTfLiteInt32)
      .TestResizeTransitions(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, RejectsUnsupportedTypesAndShapes) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  // Quantized int8 mask is not supported.
  DynamicSDPATester()
      .QueryShape({1, 1, 4, 8})
      .KeyShape({1, 16, 4, 8})
      .ValueShape({1, 16, 4, 8})
      .MaskShape({1, 1, 1, 16})
      .MaskType(kTfLiteInt8)
      .ExpectDelegationRejected(xnnpack_delegate.get());

  // Quantized int8 Q/K/V is not supported.
  DynamicSDPATester()
      .QueryShape({1, 1, 4, 8})
      .KeyShape({1, 16, 4, 8})
      .ValueShape({1, 16, 4, 8})
      .QKVType(kTfLiteInt8)
      .ExpectDelegationRejected(xnnpack_delegate.get());

  // Quantized param tensor is not supported.
  DynamicSDPATester()
      .QueryShape({1, 1, 4, 8})
      .KeyShape({1, 16, 4, 8})
      .ValueShape({1, 16, 4, 8})
      .QuantizeParam(true)
      .ExpectDelegationRejected(xnnpack_delegate.get());

  // Mask last dim != S_max is not supported.
  DynamicSDPATester()
      .QueryShape({1, 1, 4, 8})
      .KeyShape({1, 16, 4, 8})
      .ValueShape({1, 16, 4, 8})
      .MaskShape({1, 1, 1, 12})
      .ExpectDelegationRejected(xnnpack_delegate.get());

  // Transposed SDPA with unsupported k_ts_idx=3 is rejected.
  DynamicSDPATester()
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({1, 4, 1, 8})
      .KeyShape({1, 2, 16, 8})
      .ValueShape({1, 2, 8, 16})
      .KTsIdx(3)
      .ExpectDelegationRejected(xnnpack_delegate.get());

  // Transposed SDPA with unsupported v_ts_idx=2 is rejected.
  DynamicSDPATester()
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({1, 4, 1, 8})
      .KeyShape({1, 2, 16, 8})
      .ValueShape({1, 2, 8, 16})
      .VTsIdx(2)
      .ExpectDelegationRejected(xnnpack_delegate.get());

  // Transposed SDPA with non-transposed V shape [B, N_kv, S_max, H] is
  // rejected when H != S_max.
  DynamicSDPATester()
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({1, 4, 1, 8})
      .KeyShape({1, 2, 16, 8})
      .ValueShape({1, 2, 16, 8})
      .ExpectDelegationRejected(xnnpack_delegate.get());

  // Conflicting logit_cap and softcap attributes are rejected.
  DynamicSDPATester()
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({1, 4, 1, 8})
      .KeyShape({1, 2, 16, 8})
      .ValueShape({1, 2, 8, 16})
      .LogitCap(5.0f)
      .Softcap(6.0f)
      .ExpectDelegationRejected(xnnpack_delegate.get());

  // Static (no-param) SDPA with BOOL mask is rejected.
  DynamicSDPATester()
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .WithParam(false)
      .QueryShape({1, 4, 1, 8})
      .KeyShape({1, 2, 16, 8})
      .ValueShape({1, 2, 8, 16})
      .MaskShape({1, 1, 1, 16})
      .MaskType(kTfLiteBool)
      .ExpectDelegationRejected(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, StaticTransposedAndSeqMajorInlined) {
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(nullptr),
                       TfLiteXNNPackDelegateDelete);
  // Static 3-input MQA odml.sdpa_transposed fused with surrounding ADD ops.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .WithParam(false)
      .QueryShape({1, 8, 2, 12})
      .KeyShape({1, 1, 16, 12})
      .ValueShape({1, 1, 12, 16})
      .SurroundWithAddOps(true)
      .Test(xnnpack_delegate.get());

  // Static 4-input decode GQA (T=1) odml.sdpa_transposed with per-head FP32
  // mask and softcap.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kCustom)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .WithParam(false)
      .QueryShape({2, 8, 1, 8})
      .KeyShape({2, 2, 16, 8})
      .ValueShape({2, 2, 8, 16})
      .MaskShape({2, 8, 1, 16})
      .MaskType(kTfLiteFloat32)
      .Softcap(5.0f)
      .Scale(0.35f)
      .SurroundWithAddOps(true)
      .Test(xnnpack_delegate.get());

  // Static 4-input prefill GQA (T=3) odml.sdpa_transposed with per-head mask.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .WithParam(false)
      .QueryShape({2, 8, 3, 8})
      .KeyShape({2, 2, 16, 8})
      .ValueShape({2, 2, 8, 16})
      .MaskShape({2, 8, 3, 16})
      .MaskType(kTfLiteFloat32)
      .Test(xnnpack_delegate.get());

  // Static 4-input batched prefill GQA seq-major
  // odml.scaled_dot_product_attention with per-head mask and softcap.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .LayoutMode(DynamicSDPATester::Layout::kSeqMajor)
      .WithParam(false)
      .QueryShape({2, 3, 8, 8})
      .KeyShape({2, 16, 2, 8})
      .ValueShape({2, 16, 2, 8})
      .MaskShape({2, 8, 3, 16})
      .MaskType(kTfLiteFloat32)
      .Softcap(5.0f)
      .SurroundWithAddOps(true)
      .Test(xnnpack_delegate.get());
}

TEST(DynamicSDPATest, TransposedLargeParallelScratchMultiThread) {
  TfLiteXNNPackDelegateOptions delegate_options =
      TfLiteXNNPackDelegateOptionsDefault();
  delegate_options.num_threads = 4;
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(&delegate_options),
                       TfLiteXNNPackDelegateDelete);
  // At s_active=160, K/V (160 KB) and BOOL mask output (80 KB) exceed the
  // parallel slicing threshold; at s_active=16 they stay on the serial path.
  DynamicSDPATester()
      .Kind(DynamicSDPATester::OpKind::kStablehloComposite)
      .LayoutMode(DynamicSDPATester::Layout::kTransposed)
      .QueryShape({1, 8, 128, 64})
      .KeyShape({1, 4, 192, 64})
      .ValueShape({1, 4, 64, 192})
      .MaskShape({1, 1, 128, 192})
      .MaskType(kTfLiteBool)
      .ActiveTokenSteps({16, 160})
      .Test(xnnpack_delegate.get());
}

}  // namespace xnnpack
}  // namespace tflite
