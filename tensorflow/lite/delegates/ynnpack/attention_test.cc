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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/delegates/ynnpack/attention_model.h"
#include "tensorflow/lite/delegates/ynnpack/ynnpack_delegate.h"
#include "tensorflow/lite/kernels/test_util.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
namespace ynnpack {
namespace {

class AttentionTest : public ::testing::TestWithParam<AttentionImpl> {};

TEST_P(AttentionTest, Correctness) {
  AttentionImpl impl = GetParam();
  const int b = 1;
  const int t = 4;
  const int s = 8;
  const int h = 16;
  const int n = 2;
  const int s_active = 5;
  const float scale = 1.0f / std::sqrt(static_cast<float>(h));

  TfLiteYNNPackDelegateOptions options = TfLiteYNNPackDelegateOptionsDefault();
  options.num_threads = 1;
  options.static_shape = true;

  std::vector<float> q_data(b * n * t * h);
  std::vector<float> k_data(b * n * s * h);
  std::vector<float> v_data(b * n * h * s);
  std::vector<float> mask_data(b * 1 * t * s);

  for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = 0.1f * (i % 10);
  for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = 0.2f * (i % 10);
  for (size_t i = 0; i < v_data.size(); ++i) v_data[i] = 0.3f * (i % 10);
  for (int i = 0; i < b * t; ++i) {
    for (int j = 0; j < s; ++j) {
      mask_data[i * s + j] = (j < s_active) ? 0.0f : -1e9f;
    }
  }

  AttentionImpl ref_impl = (impl == AttentionImpl::kOdmlSdpa)
                               ? AttentionImpl::kOdmlRuntimeBmm
                               : impl;

  AttentionModel model_ref(b, t, s, h, n, scale, /*transpose_io=*/false,
                           /*use_delegate=*/false, options, ref_impl);
  model_ref.PopulateTensor(model_ref.query(), q_data);
  model_ref.PopulateTensor(model_ref.key(), k_data);
  model_ref.PopulateTensor(model_ref.value(), v_data);
  if (model_ref.runtime_bmm_params() != -1) {
    model_ref.PopulateTensor(model_ref.runtime_bmm_params(), {s_active});
  }
  model_ref.PopulateTensor(model_ref.mask(), mask_data);
  ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

  AttentionModel model(b, t, s, h, n, scale, /*transpose_io=*/false,
                       /*use_delegate=*/true, options, impl);
  model.PopulateTensor(model.query(), q_data);
  model.PopulateTensor(model.key(), k_data);
  model.PopulateTensor(model.value(), v_data);
  if (model.runtime_bmm_params() != -1) {
    model.PopulateTensor(model.runtime_bmm_params(), {s_active});
  }
  model.PopulateTensor(model.mask(), mask_data);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);

  auto out_delegate = model.ExtractVector<float>(model.output());
  auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
  ASSERT_EQ(out_delegate.size(), out_ref.size());

  for (size_t i = 0; i < out_delegate.size(); ++i) {
    EXPECT_FALSE(std::isnan(out_delegate[i]));
    EXPECT_FALSE(std::isnan(out_ref[i]));
    EXPECT_NEAR(out_delegate[i], out_ref[i], 1e-3f);
  }
}

TEST_P(AttentionTest, CorrectnessTransposed) {
  AttentionImpl impl = GetParam();
  const int b = 1;
  const int t = 4;
  const int s = 8;
  const int h = 16;
  const int n = 2;
  const int s_active = 5;
  const float scale = 1.0f / std::sqrt(static_cast<float>(h));

  TfLiteYNNPackDelegateOptions options = TfLiteYNNPackDelegateOptionsDefault();
  options.num_threads = 1;
  options.static_shape = true;

  std::vector<float> q_data(b * t * n * h);
  std::vector<float> k_data(b * s * n * h);
  std::vector<float> mask_data(b * 1 * t * s);

  for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = 0.1f * (i % 10);
  for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = 0.2f * (i % 10);
  for (int i = 0; i < b * t; ++i) {
    for (int j = 0; j < s; ++j) {
      mask_data[i * s + j] = (j < s_active) ? 0.0f : -1e9f;
    }
  }

  AttentionImpl ref_impl = (impl == AttentionImpl::kOdmlSdpa)
                               ? AttentionImpl::kOdmlRuntimeBmm
                               : impl;

  std::vector<float> v_data_model;
  std::vector<float> v_data_ref;

  if (impl == AttentionImpl::kOdmlSdpa) {
    v_data_ref.resize(b * n * h * s);
    for (size_t i = 0; i < v_data_ref.size(); ++i)
      v_data_ref[i] = 0.3f * (i % 10);

    v_data_model.resize(b * s * n * h);
    for (int ib = 0; ib < b; ++ib) {
      for (int is = 0; is < s; ++is) {
        for (int in = 0; in < n; ++in) {
          for (int ih = 0; ih < h; ++ih) {
            int attn_idx = ((ib * h + ih) * n + in) * s + is;
            int sdpa_idx = ((ib * s + is) * n + in) * h + ih;
            v_data_model[sdpa_idx] = v_data_ref[attn_idx];
          }
        }
      }
    }
  } else {
    int size = b * n * h * s;
    v_data_model.resize(size);
    for (size_t i = 0; i < v_data_model.size(); ++i)
      v_data_model[i] = 0.3f * (i % 10);
    v_data_ref = v_data_model;
  }

  AttentionModel model_ref(b, t, s, h, n, scale, /*transpose_io=*/true,
                           /*use_delegate=*/false, options, ref_impl);
  model_ref.PopulateTensor(model_ref.query(), q_data);
  model_ref.PopulateTensor(model_ref.key(), k_data);
  model_ref.PopulateTensor(model_ref.value(), v_data_ref);
  if (model_ref.runtime_bmm_params() != -1) {
    model_ref.PopulateTensor(model_ref.runtime_bmm_params(), {s_active});
  }
  model_ref.PopulateTensor(model_ref.mask(), mask_data);
  ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

  AttentionModel model(b, t, s, h, n, scale, /*transpose_io=*/true,
                       /*use_delegate=*/true, options, impl);
  model.PopulateTensor(model.query(), q_data);
  model.PopulateTensor(model.key(), k_data);
  model.PopulateTensor(model.value(), v_data_model);
  if (model.runtime_bmm_params() != -1) {
    model.PopulateTensor(model.runtime_bmm_params(), {s_active});
  }
  model.PopulateTensor(model.mask(), mask_data);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);

  fprintf(stderr, "model.output()=%d model_ref.output()=%d\n", model.output(),
          model_ref.output());
  auto out_delegate = model.ExtractVector<float>(model.output());
  auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
  ASSERT_EQ(out_delegate.size(), out_ref.size());

  for (size_t i = 0; i < out_delegate.size(); ++i) {
    EXPECT_FALSE(std::isnan(out_delegate[i]));
    EXPECT_FALSE(std::isnan(out_ref[i]));
    EXPECT_NEAR(out_delegate[i], out_ref[i], 1e-3f);
  }
}

TEST_P(AttentionTest, LargeShapeBounds) {
  AttentionImpl impl = GetParam();
  const int b = 1;
  const int t = 1;
  const int s = 4096;
  const int h = 64;
  const int n = 32;
  const int s_active = 41;
  const float scale = 1.0f / std::sqrt(static_cast<float>(h));

  TfLiteYNNPackDelegateOptions options = TfLiteYNNPackDelegateOptionsDefault();
  options.num_threads = 1;
  options.static_shape = true;

  std::vector<float> q_data(b * n * t * h);
  for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = std::sin(i);
  std::vector<float> k_data(b * n * s * h);
  for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = std::sin(i * 2);
  std::vector<float> v_data(b * n * h * s);
  for (size_t i = 0; i < v_data.size(); ++i) v_data[i] = std::sin(i * 3);

  std::vector<float> mask_data(b * 1 * t * s);
  for (int i = 0; i < b * 1 * t * s; ++i) {
    int s_idx = i % s;
    if (s_idx >= s_active) {
      mask_data[i] = -std::numeric_limits<float>::infinity();
    } else {
      mask_data[i] = 0.0f;
    }
  }

  AttentionImpl ref_impl = (impl == AttentionImpl::kOdmlSdpa)
                               ? AttentionImpl::kOdmlRuntimeBmm
                               : impl;

  AttentionModel model(b, t, s, h, n, scale, /*transpose_io=*/false,
                       /*use_delegate=*/true, options, impl);
  model.PopulateTensor(model.query(), q_data);
  model.PopulateTensor(model.key(), k_data);
  model.PopulateTensor(model.value(), v_data);
  if (model.runtime_bmm_params() != -1) {
    model.PopulateTensor(model.runtime_bmm_params(), {s_active});
  }
  model.PopulateTensor(model.mask(), mask_data);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);

  AttentionModel model_ref(b, t, s, h, n, scale, /*transpose_io=*/false,
                           /*use_delegate=*/false, options, ref_impl);
  model_ref.PopulateTensor(model_ref.query(), q_data);
  model_ref.PopulateTensor(model_ref.key(), k_data);
  model_ref.PopulateTensor(model_ref.value(), v_data);
  if (model_ref.runtime_bmm_params() != -1) {
    model_ref.PopulateTensor(model_ref.runtime_bmm_params(), {s_active});
  }
  model_ref.PopulateTensor(model_ref.mask(), mask_data);
  ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

  fprintf(stderr, "model.output()=%d model_ref.output()=%d\n", model.output(),
          model_ref.output());
  auto out_delegate = model.ExtractVector<float>(model.output());
  auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
  ASSERT_EQ(out_delegate.size(), out_ref.size());

  for (size_t i = 0; i < out_delegate.size(); ++i) {
    EXPECT_FALSE(std::isnan(out_delegate[i]));
    EXPECT_FALSE(std::isnan(out_ref[i]));
    EXPECT_NEAR(out_delegate[i], out_ref[i], 1e-3f);
  }
}

std::string PrintAttentionImplName(
    const ::testing::TestParamInfo<AttentionImpl>& info) {
  switch (info.param) {
    case AttentionImpl::kFullSequence:
      return "kFullSequence";
    case AttentionImpl::kOdmlRuntimeBmm:
      return "kOdmlRuntimeBmm";
    case AttentionImpl::kOdmlSdpa:
      return "kOdmlSdpa";
  }
}

// Resizing an input after the delegate has been applied re-prepares the
// delegate kernel outside of the delegate context, which forces it to rebuild
// its YNNPACK subgraph without access to delegate-only TfLiteContext functions
// such as GetNodeAndRegistration (b/568341993).
TEST_P(AttentionTest, ResizeAfterDelegation) {
  AttentionImpl impl = GetParam();
  const int b = 1;
  const int t = 4;
  const int t_new = 2;
  const int s = 8;
  const int h = 16;
  const int n = 2;
  const int s_active = 5;
  const float scale = 1.0f / std::sqrt(static_cast<float>(h));

  TfLiteYNNPackDelegateOptions options = TfLiteYNNPackDelegateOptionsDefault();
  options.num_threads = 1;
  options.static_shape = true;

  std::vector<float> q_data(b * n * t * h);
  std::vector<float> k_data(b * n * s * h);
  std::vector<float> v_data(b * n * h * s);
  std::vector<float> mask_data(b * 1 * t * s);
  for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = 0.1f * (i % 10);
  for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = 0.2f * (i % 10);
  for (size_t i = 0; i < v_data.size(); ++i) v_data[i] = 0.3f * (i % 10);
  for (int i = 0; i < b * t; ++i) {
    for (int j = 0; j < s; ++j) {
      mask_data[i * s + j] = (j < s_active) ? 0.0f : -1e9f;
    }
  }

  AttentionModel model(b, t, s, h, n, scale, /*transpose_io=*/false,
                       /*use_delegate=*/true, options, impl);
  model.PopulateTensor(model.query(), q_data);
  model.PopulateTensor(model.key(), k_data);
  model.PopulateTensor(model.value(), v_data);
  if (model.runtime_bmm_params() != -1) {
    model.PopulateTensor(model.runtime_bmm_params(), {s_active});
  }
  model.PopulateTensor(model.mask(), mask_data);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);

  // Shrink the query sequence length and re-allocate. This re-prepares the
  // delegate kernel with new input shapes.
  ASSERT_EQ(model.ResizeInputTensor(model.query(), {b, n, t_new, h}),
            kTfLiteOk);
  ASSERT_EQ(model.ResizeInputTensor(model.mask(), {b, 1, t_new, s}), kTfLiteOk);
  ASSERT_EQ(model.AllocateTensors(), kTfLiteOk);

  std::vector<float> q_data_new(b * n * t_new * h);
  std::vector<float> mask_data_new(b * 1 * t_new * s);
  for (size_t i = 0; i < q_data_new.size(); ++i) {
    q_data_new[i] = 0.15f * (i % 7);
  }
  for (int i = 0; i < b * t_new; ++i) {
    for (int j = 0; j < s; ++j) {
      mask_data_new[i * s + j] = (j < s_active) ? 0.0f : -1e9f;
    }
  }
  model.PopulateTensor(model.query(), q_data_new);
  model.PopulateTensor(model.key(), k_data);
  model.PopulateTensor(model.value(), v_data);
  if (model.runtime_bmm_params() != -1) {
    model.PopulateTensor(model.runtime_bmm_params(), {s_active});
  }
  model.PopulateTensor(model.mask(), mask_data_new);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);

  AttentionImpl ref_impl = (impl == AttentionImpl::kOdmlSdpa)
                               ? AttentionImpl::kOdmlRuntimeBmm
                               : impl;
  AttentionModel model_ref(b, t_new, s, h, n, scale, /*transpose_io=*/false,
                           /*use_delegate=*/false, options, ref_impl);
  model_ref.PopulateTensor(model_ref.query(), q_data_new);
  model_ref.PopulateTensor(model_ref.key(), k_data);
  model_ref.PopulateTensor(model_ref.value(), v_data);
  if (model_ref.runtime_bmm_params() != -1) {
    model_ref.PopulateTensor(model_ref.runtime_bmm_params(), {s_active});
  }
  model_ref.PopulateTensor(model_ref.mask(), mask_data_new);
  ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

  auto out_delegate = model.ExtractVector<float>(model.output());
  auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
  ASSERT_EQ(out_delegate.size(), out_ref.size());
  for (size_t i = 0; i < out_delegate.size(); ++i) {
    EXPECT_FALSE(std::isnan(out_delegate[i]));
    EXPECT_FALSE(std::isnan(out_ref[i]));
    EXPECT_NEAR(out_delegate[i], out_ref[i], 1e-3f);
  }
}

TEST(AttentionGqaTest, OdmlSdpaTransposedGqaDecodeAndPrefill) {
  for (int t : {1, 4, 12, 20}) {
    for (int n_kv : {1, 2}) {
      const int b = 1;
      const int s = 24;
      const int h = 16;
      const int n_q = 4;
      const int s_active = 11;
      const float scale = 1.0f / std::sqrt(static_cast<float>(h));

      TfLiteYNNPackDelegateOptions options =
          TfLiteYNNPackDelegateOptionsDefault();
      options.num_threads = 1;
      options.static_shape = true;

      std::vector<float> q_data(b * n_q * t * h);
      std::vector<float> k_data(b * n_kv * s * h);
      std::vector<float> v_data(b * n_kv * h * s);
      std::vector<float> mask_data(b * 1 * t * s);

      for (size_t i = 0; i < q_data.size(); ++i) {
        q_data[i] = 0.1f * std::sin(static_cast<float>(i + 1));
      }
      for (size_t i = 0; i < k_data.size(); ++i) {
        k_data[i] = 0.2f * std::cos(static_cast<float>(i + 2));
      }
      for (size_t i = 0; i < v_data.size(); ++i) {
        v_data[i] = 0.3f * std::sin(static_cast<float>(i + 3));
      }
      for (int i = 0; i < b * t; ++i) {
        for (int j = 0; j < s; ++j) {
          mask_data[i * s + j] = (j < s_active) ? 0.0f : -1e9f;
        }
      }

      AttentionModel model_ref(b, t, s, h, n_q, scale, /*transpose_io=*/false,
                               /*use_delegate=*/false, options,
                               AttentionImpl::kOdmlRuntimeBmm, n_kv);
      model_ref.PopulateTensor(model_ref.query(), q_data);
      model_ref.PopulateTensor(model_ref.key(), k_data);
      model_ref.PopulateTensor(model_ref.value(), v_data);
      model_ref.PopulateTensor(model_ref.runtime_bmm_params(), {s_active});
      model_ref.PopulateTensor(model_ref.mask(), mask_data);
      ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

      AttentionModel model(b, t, s, h, n_q, scale, /*transpose_io=*/false,
                           /*use_delegate=*/true, options,
                           AttentionImpl::kOdmlSdpa, n_kv);
      model.PopulateTensor(model.query(), q_data);
      model.PopulateTensor(model.key(), k_data);
      model.PopulateTensor(model.value(), v_data);
      model.PopulateTensor(model.runtime_bmm_params(), {s_active});
      model.PopulateTensor(model.mask(), mask_data);
      ASSERT_EQ(model.Invoke(), kTfLiteOk);

      auto out_delegate = model.ExtractVector<float>(model.output());
      auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
      ASSERT_EQ(out_delegate.size(), out_ref.size());

      for (size_t i = 0; i < out_delegate.size(); ++i) {
        EXPECT_FALSE(std::isnan(out_delegate[i]));
        EXPECT_FALSE(std::isnan(out_ref[i]));
        EXPECT_NEAR(out_delegate[i], out_ref[i], 1e-3f);
      }
    }
  }
}

TEST(AttentionGqaTest, OdmlSdpaTransposedQuantizedKvAndBoolMask) {
  for (int t : {1, 4}) {
    for (int n_kv : {1, 2}) {
      for (int32_t kv_zp : {0, -5}) {
        const int b = 1;
        const int s = 24;
        const int h = 16;
        const int n_q = 4;
        const int s_active = 11;
        const float scale = 1.0f / std::sqrt(static_cast<float>(h));
        const float kv_scale = 0.05f;

        TfLiteYNNPackDelegateOptions options =
            TfLiteYNNPackDelegateOptionsDefault();
        options.num_threads = 1;
        options.static_shape = true;

        std::vector<float> q_data(b * n_q * t * h);
        std::vector<int8_t> k_qdata(b * n_kv * s * h);
        std::vector<float> k_fdata(b * n_kv * s * h);
        std::vector<int8_t> v_qdata(b * n_kv * h * s);
        std::vector<float> v_fdata(b * n_kv * h * s);
        std::vector<bool> mask_bdata(b * 1 * t * s);
        std::vector<float> mask_fdata(b * 1 * t * s);

        for (size_t i = 0; i < q_data.size(); ++i) {
          q_data[i] = 0.5f * std::sin(static_cast<float>(i + 1));
        }
        for (size_t i = 0; i < k_qdata.size(); ++i) {
          int val = static_cast<int>(
              std::round(20.0f * std::cos(static_cast<float>(i + 2))));
          k_qdata[i] = static_cast<int8_t>(val);
          k_fdata[i] = static_cast<float>(k_qdata[i] - kv_zp) * kv_scale;
        }
        for (size_t i = 0; i < v_qdata.size(); ++i) {
          int val = static_cast<int>(
              std::round(20.0f * std::sin(static_cast<float>(i + 3))));
          v_qdata[i] = static_cast<int8_t>(val);
          v_fdata[i] = static_cast<float>(v_qdata[i] - kv_zp) * kv_scale;
        }
        for (int i = 0; i < b * t; ++i) {
          for (int j = 0; j < s; ++j) {
            bool allow = (j < s_active) && (j <= i + 4);
            mask_bdata[i * s + j] = allow;
            mask_fdata[i * s + j] = allow ? 0.0f : -10000.0f;
          }
        }

        AttentionModel model_ref(b, t, s, h, n_q, scale, /*transpose_io=*/false,
                                 /*use_delegate=*/false, options,
                                 AttentionImpl::kOdmlRuntimeBmm, n_kv);
        model_ref.PopulateTensor(model_ref.query(), q_data);
        model_ref.PopulateTensor(model_ref.key(), k_fdata);
        model_ref.PopulateTensor(model_ref.value(), v_fdata);
        model_ref.PopulateTensor(model_ref.runtime_bmm_params(), {s_active});
        model_ref.PopulateTensor(model_ref.mask(), mask_fdata);
        ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

        AttentionModel model(b, t, s, h, n_q, scale, /*transpose_io=*/false,
                             /*use_delegate=*/true, options,
                             AttentionImpl::kOdmlSdpa, n_kv,
                             /*quantize_kv=*/true, /*bool_mask=*/true, kv_zp);
        model.PopulateTensor(model.query(), q_data);
        model.PopulateTensor(model.key(), k_qdata);
        model.PopulateTensor(model.value(), v_qdata);
        model.PopulateTensor(model.runtime_bmm_params(), {s_active});
        model.PopulateTensor(model.mask(), mask_bdata);
        ASSERT_EQ(model.Invoke(), kTfLiteOk);

        auto out_delegate = model.ExtractVector<float>(model.output());
        auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
        ASSERT_EQ(out_delegate.size(), out_ref.size());

        for (size_t i = 0; i < out_delegate.size(); ++i) {
          EXPECT_FALSE(std::isnan(out_delegate[i]));
          EXPECT_FALSE(std::isnan(out_ref[i]));
          EXPECT_NEAR(out_delegate[i], out_ref[i], 2e-2f);
        }
      }
    }
  }
}

TEST(AttentionGqaTest, OdmlSdpaQuantizedQKvAndFloatOutput) {
  for (bool transpose_io : {false, true}) {
    for (int t : {1, 4, 12}) {
      for (int n_kv : {1, 2, 4}) {
        if (transpose_io && n_kv != 4) continue;
        for (int32_t zp : {0, -5}) {
          SCOPED_TRACE(::testing::Message()
                       << "transpose_io=" << transpose_io << " t=" << t
                       << " n_kv=" << n_kv << " zp=" << zp);
          const int b = 1;
          const int s = 24;
          const int h = 16;
          const int n_q = 4;
          const int s_active = 15;
          const float scale = 1.0f / std::sqrt(static_cast<float>(h));
          const float q_scale = 0.02f;
          const float kv_scale = 0.05f;

          TfLiteYNNPackDelegateOptions options =
              TfLiteYNNPackDelegateOptionsDefault();
          options.num_threads = 1;
          options.static_shape = true;

          std::vector<int8_t> q_qdata(b * n_q * t * h);
          std::vector<float> q_fdata(b * n_q * t * h);
          std::vector<int8_t> k_qdata(b * n_kv * s * h);
          std::vector<float> k_fdata(b * n_kv * s * h);
          std::vector<int8_t> v_qdata_model(b * n_kv * h * s);
          std::vector<float> v_fdata_ref(b * n_kv * h * s);
          std::vector<bool> mask_bdata(b * 1 * t * s);
          std::vector<float> mask_fdata_ref(b * 1 * t * s);

          for (size_t i = 0; i < q_qdata.size(); ++i) {
            int val = static_cast<int>(
                std::round(25.0f * std::sin(static_cast<float>(i + 1))));
            q_qdata[i] = static_cast<int8_t>(val);
            q_fdata[i] = static_cast<float>(q_qdata[i] - zp) * q_scale;
          }
          for (size_t i = 0; i < k_qdata.size(); ++i) {
            int val = static_cast<int>(
                std::round(20.0f * std::cos(static_cast<float>(i + 2))));
            k_qdata[i] = static_cast<int8_t>(val);
            k_fdata[i] = static_cast<float>(k_qdata[i] - zp) * kv_scale;
          }
          for (size_t i = 0; i < v_fdata_ref.size(); ++i) {
            int val = static_cast<int>(
                std::round(20.0f * std::sin(static_cast<float>(i + 3))));
            int8_t qval = static_cast<int8_t>(val);
            v_fdata_ref[i] = static_cast<float>(qval - zp) * kv_scale;
            if (!transpose_io) {
              v_qdata_model[i] = qval;
            }
          }
          if (transpose_io) {
            // Ref kOdmlRuntimeBmm with transpose_io=true expects V in
            // [B, H, N_kv, S], while kOdmlSdpa expects [B, S, N_kv, H].
            for (int ib = 0; ib < b; ++ib) {
              for (int is = 0; is < s; ++is) {
                for (int in = 0; in < n_kv; ++in) {
                  for (int ih = 0; ih < h; ++ih) {
                    int attn_idx = ((ib * h + ih) * n_kv + in) * s + is;
                    int sdpa_idx = ((ib * s + is) * n_kv + in) * h + ih;
                    int val = static_cast<int>(std::round(
                        20.0f * std::sin(static_cast<float>(attn_idx + 3))));
                    v_qdata_model[sdpa_idx] = static_cast<int8_t>(val);
                  }
                }
              }
            }
          }
          for (int i = 0; i < b * t; ++i) {
            for (int j = 0; j < s; ++j) {
              bool allow = (j < s_active) && (j <= i + 3);
              mask_bdata[i * s + j] = allow;
              mask_fdata_ref[i * s + j] = allow ? 0.0f : -10000.0f;
            }
          }

          AttentionModel model_ref(b, t, s, h, n_q, scale, transpose_io,
                                   /*use_delegate=*/false, options,
                                   AttentionImpl::kOdmlRuntimeBmm, n_kv);
          model_ref.PopulateTensor(model_ref.query(), q_fdata);
          model_ref.PopulateTensor(model_ref.key(), k_fdata);
          model_ref.PopulateTensor(model_ref.value(), v_fdata_ref);
          model_ref.PopulateTensor(model_ref.runtime_bmm_params(), {s_active});
          model_ref.PopulateTensor(model_ref.mask(), mask_fdata_ref);
          ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

          AttentionModel model(
              b, t, s, h, n_q, scale, transpose_io,
              /*use_delegate=*/true, options, AttentionImpl::kOdmlSdpa, n_kv,
              /*quantize_kv=*/true, /*bool_mask=*/true, /*kv_zero_point=*/zp,
              /*quantize_q=*/true, /*q_zero_point=*/zp);
          model.PopulateTensor(model.query(), q_qdata);
          model.PopulateTensor(model.key(), k_qdata);
          model.PopulateTensor(model.value(), v_qdata_model);
          model.PopulateTensor(model.runtime_bmm_params(), {s_active});
          model.PopulateTensor(model.mask(), mask_bdata);
          ASSERT_EQ(model.Invoke(), kTfLiteOk);

          auto out_delegate = model.ExtractVector<float>(model.output());
          auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
          ASSERT_EQ(out_delegate.size(), out_ref.size());

          for (size_t i = 0; i < out_delegate.size(); ++i) {
            EXPECT_FALSE(std::isnan(out_delegate[i]));
            EXPECT_FALSE(std::isnan(out_ref[i]));
            EXPECT_NEAR(out_delegate[i], out_ref[i], 2e-2f);
          }
        }
      }
    }
  }
}

void TestOdmlSdpaFullyQuantizedInt8AndMixedFloatKv(TfLiteType sdpa_dot_type) {
  for (bool quantize_kv : {true, false}) {
    for (int t : {1, 6}) {
      for (int32_t zp : {0, 3}) {
        const int b = 1;
        const int s = 16;
        const int h = 16;
        const int n_q = 4;
        const int n_kv = 2;
        const int s_active = 10;
        const float scale = 1.0f / std::sqrt(static_cast<float>(h));
        const float q_scale = 0.02f;
        const float kv_scale = 0.05f;
        const float out_scale = 0.02f;
        const float mask_scale = 100.0f;

        TfLiteYNNPackDelegateOptions options =
            TfLiteYNNPackDelegateOptionsDefault();
        options.num_threads = 1;
        options.static_shape = true;
        options.sdpa_dot_type = sdpa_dot_type;

        std::vector<int8_t> q_qdata(b * n_q * t * h);
        std::vector<float> q_fdata(b * n_q * t * h);
        std::vector<int8_t> k_qdata(b * n_kv * s * h);
        std::vector<float> k_fdata(b * n_kv * s * h);
        std::vector<int8_t> v_qdata(b * n_kv * h * s);
        std::vector<float> v_fdata(b * n_kv * h * s);
        std::vector<int8_t> mask_qdata(b * 1 * t * s);
        std::vector<float> mask_fdata(b * 1 * t * s);

        for (size_t i = 0; i < q_qdata.size(); ++i) {
          int val = static_cast<int>(
              std::round(25.0f * std::sin(static_cast<float>(i + 1))));
          q_qdata[i] = static_cast<int8_t>(val);
          q_fdata[i] = static_cast<float>(q_qdata[i] - zp) * q_scale;
        }
        for (size_t i = 0; i < k_qdata.size(); ++i) {
          int val = static_cast<int>(
              std::round(18.0f * std::cos(static_cast<float>(i + 2))));
          k_qdata[i] = static_cast<int8_t>(val);
          k_fdata[i] = static_cast<float>(k_qdata[i] - zp) * kv_scale;
        }
        for (size_t i = 0; i < v_qdata.size(); ++i) {
          int val = static_cast<int>(
              std::round(18.0f * std::sin(static_cast<float>(i + 3))));
          v_qdata[i] = static_cast<int8_t>(val);
          v_fdata[i] = static_cast<float>(v_qdata[i] - zp) * kv_scale;
        }
        for (int i = 0; i < b * t; ++i) {
          for (int j = 0; j < s; ++j) {
            bool allow = (j < s_active) && (j <= i + 3);
            mask_qdata[i * s + j] =
                allow ? static_cast<int8_t>(zp) : static_cast<int8_t>(zp - 100);
            mask_fdata[i * s + j] =
                static_cast<float>(mask_qdata[i * s + j] - zp) * mask_scale;
          }
        }

        AttentionModel model_ref(b, t, s, h, n_q, scale, /*transpose_io=*/false,
                                 /*use_delegate=*/false, options,
                                 AttentionImpl::kOdmlRuntimeBmm, n_kv);
        model_ref.PopulateTensor(model_ref.query(), q_fdata);
        model_ref.PopulateTensor(model_ref.key(), k_fdata);
        model_ref.PopulateTensor(model_ref.value(), v_fdata);
        model_ref.PopulateTensor(model_ref.runtime_bmm_params(), {s_active});
        model_ref.PopulateTensor(model_ref.mask(), mask_fdata);
        ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

        AttentionModel model(
            b, t, s, h, n_q, scale, /*transpose_io=*/false,
            /*use_delegate=*/true, options, AttentionImpl::kOdmlSdpa, n_kv,
            /*quantize_kv=*/quantize_kv, /*bool_mask=*/false,
            /*kv_zero_point=*/zp, /*quantize_q=*/true, /*q_zero_point=*/zp,
            /*quantize_output=*/true, /*output_zero_point=*/zp,
            /*quantize_mask=*/true, /*mask_zero_point=*/zp);
        model.PopulateTensor(model.query(), q_qdata);
        if (quantize_kv) {
          model.PopulateTensor(model.key(), k_qdata);
          model.PopulateTensor(model.value(), v_qdata);
        } else {
          model.PopulateTensor(model.key(), k_fdata);
          model.PopulateTensor(model.value(), v_fdata);
        }
        model.PopulateTensor(model.runtime_bmm_params(), {s_active});
        model.PopulateTensor(model.mask(), mask_qdata);
        ASSERT_EQ(model.Invoke(), kTfLiteOk);

        auto out_qdelegate = model.ExtractVector<int8_t>(model.output());
        auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
        ASSERT_EQ(out_qdelegate.size(), out_ref.size());

        for (size_t i = 0; i < out_qdelegate.size(); ++i) {
          float out_delegate =
              static_cast<float>(out_qdelegate[i] - zp) * out_scale;
          EXPECT_FALSE(std::isnan(out_ref[i]));
          EXPECT_NEAR(out_delegate, out_ref[i], 3e-2f);
        }
      }
    }
  }
}

TEST(AttentionGqaTest, OdmlSdpaFullyQuantizedInt8AndMixedFloatKv) {
  for (TfLiteType sdpa_dot_type : {kTfLiteNoType, kTfLiteInt8}) {
    SCOPED_TRACE(TfLiteTypeGetName(sdpa_dot_type));
    TestOdmlSdpaFullyQuantizedInt8AndMixedFloatKv(sdpa_dot_type);
  }
}

TEST(AttentionGqaTest, OdmlSdpaDotType) {
  struct DotType {
    TfLiteType type;
    float tolerance;
  };
  for (const DotType& dot_type :
       {DotType{kTfLiteNoType, 5e-4f}, DotType{kTfLiteInt8, 1e-2f},
        DotType{kTfLiteFloat32, 5e-4f}, DotType{kTfLiteFloat16, 2e-3f},
        DotType{kTfLiteBFloat16, 1e-2f}}) {
    for (bool transpose_io : {false, true}) {
      for (bool quantize_q : {false, true}) {
        for (bool quantize_kv : {false, true}) {
          for (int t : {1, 12}) {
            SCOPED_TRACE(::testing::Message()
                         << "dot_type=" << TfLiteTypeGetName(dot_type.type)
                         << " transpose_io=" << transpose_io
                         << " quantize_q=" << quantize_q
                         << " quantize_kv=" << quantize_kv << " t=" << t);
            const int b = 1;
            const int s = 24;
            const int h = 16;
            const int n_q = 4;
            const int n_kv = transpose_io ? 4 : 2;
            const int s_active = 15;
            const int32_t zp = -5;
            const float scale = 1.0f / std::sqrt(static_cast<float>(h));
            const float q_scale = 0.02f;
            const float kv_scale = 0.05f;

            TfLiteYNNPackDelegateOptions options =
                TfLiteYNNPackDelegateOptionsDefault();
            options.num_threads = 1;
            options.static_shape = true;
            options.sdpa_dot_type = dot_type.type;

            std::vector<int8_t> q_qdata(b * n_q * t * h);
            std::vector<float> q_fdata(b * n_q * t * h);
            std::vector<int8_t> k_qdata(b * n_kv * s * h);
            std::vector<float> k_fdata(b * n_kv * s * h);
            std::vector<int8_t> v_qdata_model(b * n_kv * h * s);
            std::vector<float> v_fdata_model(b * n_kv * h * s);
            std::vector<float> v_fdata_ref(b * n_kv * h * s);
            std::vector<bool> mask_bdata(b * 1 * t * s);
            std::vector<float> mask_fdata_ref(b * 1 * t * s);

            for (size_t i = 0; i < q_qdata.size(); ++i) {
              int val = static_cast<int>(
                  std::round(25.0f * std::sin(static_cast<float>(i + 1))));
              q_qdata[i] = static_cast<int8_t>(val);
              q_fdata[i] = static_cast<float>(q_qdata[i] - zp) * q_scale;
            }
            for (size_t i = 0; i < k_qdata.size(); ++i) {
              int val = static_cast<int>(
                  std::round(20.0f * std::cos(static_cast<float>(i + 2))));
              k_qdata[i] = static_cast<int8_t>(val);
              k_fdata[i] = static_cast<float>(k_qdata[i] - zp) * kv_scale;
            }
            // The reference kOdmlRuntimeBmm expects V in [B, N_kv, H, S], or
            // [B, H, N_kv, S] with transpose_io, while kOdmlSdpa with
            // transpose_io expects [B, S, N_kv, H].
            for (int ib = 0; ib < b; ++ib) {
              for (int is = 0; is < s; ++is) {
                for (int in = 0; in < n_kv; ++in) {
                  for (int ih = 0; ih < h; ++ih) {
                    const int ref_idx =
                        transpose_io ? ((ib * h + ih) * n_kv + in) * s + is
                                     : ((ib * n_kv + in) * h + ih) * s + is;
                    const int model_idx =
                        transpose_io ? ((ib * s + is) * n_kv + in) * h + ih
                                     : ref_idx;
                    const int8_t qval = static_cast<int8_t>(std::round(
                        20.0f * std::sin(static_cast<float>(ref_idx + 3))));
                    v_fdata_ref[ref_idx] =
                        static_cast<float>(qval - zp) * kv_scale;
                    v_qdata_model[model_idx] = qval;
                    v_fdata_model[model_idx] = v_fdata_ref[ref_idx];
                  }
                }
              }
            }
            for (int i = 0; i < b * t; ++i) {
              for (int j = 0; j < s; ++j) {
                bool allow = (j < s_active) && (j <= i + 3);
                mask_bdata[i * s + j] = allow;
                mask_fdata_ref[i * s + j] = allow ? 0.0f : -10000.0f;
              }
            }

            AttentionModel model_ref(b, t, s, h, n_q, scale, transpose_io,
                                     /*use_delegate=*/false, options,
                                     AttentionImpl::kOdmlRuntimeBmm, n_kv);
            model_ref.PopulateTensor(model_ref.query(), q_fdata);
            model_ref.PopulateTensor(model_ref.key(), k_fdata);
            model_ref.PopulateTensor(model_ref.value(), v_fdata_ref);
            model_ref.PopulateTensor(model_ref.runtime_bmm_params(),
                                     {s_active});
            model_ref.PopulateTensor(model_ref.mask(), mask_fdata_ref);
            ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

            AttentionModel model(b, t, s, h, n_q, scale, transpose_io,
                                 /*use_delegate=*/true, options,
                                 AttentionImpl::kOdmlSdpa, n_kv, quantize_kv,
                                 /*bool_mask=*/true, /*kv_zero_point=*/zp,
                                 quantize_q, /*q_zero_point=*/zp);
            if (quantize_q) {
              model.PopulateTensor(model.query(), q_qdata);
            } else {
              model.PopulateTensor(model.query(), q_fdata);
            }
            if (quantize_kv) {
              model.PopulateTensor(model.key(), k_qdata);
              model.PopulateTensor(model.value(), v_qdata_model);
            } else {
              model.PopulateTensor(model.key(), k_fdata);
              model.PopulateTensor(model.value(), v_fdata_model);
            }
            model.PopulateTensor(model.runtime_bmm_params(), {s_active});
            model.PopulateTensor(model.mask(), mask_bdata);
            ASSERT_EQ(model.Invoke(), kTfLiteOk);

            auto out_delegate = model.ExtractVector<float>(model.output());
            auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
            ASSERT_EQ(out_delegate.size(), out_ref.size());

            for (size_t i = 0; i < out_delegate.size(); ++i) {
              EXPECT_FALSE(std::isnan(out_delegate[i]));
              EXPECT_FALSE(std::isnan(out_ref[i]));
              EXPECT_NEAR(out_delegate[i], out_ref[i], dot_type.tolerance);
            }
          }
        }
      }
    }
  }
}

void TestOdmlSdpaInt4KvAndInt4Inputs(TfLiteType sdpa_dot_type) {
  for (bool transpose_io : {false, true}) {
    for (int t : {1, 4, 12}) {
      for (int s_active : {11, 14}) {
        for (int n_kv : {1, 2, 4}) {
          if (transpose_io && n_kv != 4) continue;
          for (int32_t zp : {0, -2}) {
            for (int q_mode : {0, 1, 2}) {  // 0=float, 1=int8, 2=int4
              SCOPED_TRACE(::testing::Message()
                           << "transpose_io=" << transpose_io << " t=" << t
                           << " s_active=" << s_active << " n_kv=" << n_kv
                           << " zp=" << zp << " q_mode=" << q_mode);
              const int b = 1;
              const int s = 24;
              const int h = 16;
              const int n_q = 4;
              const float scale = 1.0f / std::sqrt(static_cast<float>(h));
              const float q_scale = (q_mode == 2) ? 0.1f : 0.02f;
              const float kv_scale = 0.15f;
              const bool use_int4_mask = (q_mode == 2);
              const float mask_scale = 2000.0f;

              TfLiteYNNPackDelegateOptions options =
                  TfLiteYNNPackDelegateOptionsDefault();
              options.num_threads = 1;
              options.static_shape = true;
              options.sdpa_dot_type = sdpa_dot_type;

              std::vector<int8_t> q_qdata(b * n_q * t * h);
              std::vector<float> q_fdata(b * n_q * t * h);
              std::vector<int8_t> k_qdata(b * n_kv * s * h);
              std::vector<float> k_fdata(b * n_kv * s * h);
              std::vector<int8_t> v_qdata_model(b * n_kv * h * s);
              std::vector<float> v_fdata_ref(b * n_kv * h * s);
              std::vector<bool> mask_bdata(b * 1 * t * s);
              std::vector<int8_t> mask_qdata(b * 1 * t * s);
              std::vector<float> mask_fdata_ref(b * 1 * t * s);

              for (size_t i = 0; i < q_qdata.size(); ++i) {
                if (q_mode == 0) {
                  q_fdata[i] = 0.5f * std::sin(static_cast<float>(i + 1));
                } else {
                  float amp = (q_mode == 2) ? 5.0f : 25.0f;
                  int val = static_cast<int>(
                      std::round(amp * std::sin(static_cast<float>(i + 1))));
                  q_qdata[i] = static_cast<int8_t>(val);
                  q_fdata[i] = static_cast<float>(q_qdata[i] - zp) * q_scale;
                }
              }
              for (size_t i = 0; i < k_qdata.size(); ++i) {
                int val = static_cast<int>(
                    std::round(5.0f * std::cos(static_cast<float>(i + 2))));
                k_qdata[i] = static_cast<int8_t>(val);
                k_fdata[i] = static_cast<float>(k_qdata[i] - zp) * kv_scale;
              }
              for (size_t i = 0; i < v_fdata_ref.size(); ++i) {
                int val = static_cast<int>(
                    std::round(5.0f * std::sin(static_cast<float>(i + 3))));
                int8_t qval = static_cast<int8_t>(val);
                v_fdata_ref[i] = static_cast<float>(qval - zp) * kv_scale;
                if (!transpose_io) {
                  v_qdata_model[i] = qval;
                }
              }
              if (transpose_io) {
                for (int ib = 0; ib < b; ++ib) {
                  for (int is = 0; is < s; ++is) {
                    for (int in = 0; in < n_kv; ++in) {
                      for (int ih = 0; ih < h; ++ih) {
                        int attn_idx = ((ib * h + ih) * n_kv + in) * s + is;
                        int sdpa_idx = ((ib * s + is) * n_kv + in) * h + ih;
                        int val = static_cast<int>(std::round(
                            5.0f * std::sin(static_cast<float>(attn_idx + 3))));
                        v_qdata_model[sdpa_idx] = static_cast<int8_t>(val);
                      }
                    }
                  }
                }
              }
              for (int i = 0; i < b * t; ++i) {
                for (int j = 0; j < s; ++j) {
                  bool allow = (j < s_active) && (j <= i + 3);
                  mask_bdata[i * s + j] = allow;
                  mask_qdata[i * s + j] = allow ? static_cast<int8_t>(zp)
                                                : static_cast<int8_t>(zp - 5);
                  mask_fdata_ref[i * s + j] =
                      use_int4_mask
                          ? static_cast<float>(mask_qdata[i * s + j] - zp) *
                                mask_scale
                          : (allow ? 0.0f : -10000.0f);
                }
              }

              AttentionModel model_ref(b, t, s, h, n_q, scale, transpose_io,
                                       /*use_delegate=*/false, options,
                                       AttentionImpl::kOdmlRuntimeBmm, n_kv);
              model_ref.PopulateTensor(model_ref.query(), q_fdata);
              model_ref.PopulateTensor(model_ref.key(), k_fdata);
              model_ref.PopulateTensor(model_ref.value(), v_fdata_ref);
              model_ref.PopulateTensor(model_ref.runtime_bmm_params(),
                                       {s_active});
              model_ref.PopulateTensor(model_ref.mask(), mask_fdata_ref);
              ASSERT_EQ(model_ref.Invoke(), kTfLiteOk);

              AttentionModel model(
                  b, t, s, h, n_q, scale, transpose_io,
                  /*use_delegate=*/true, options, AttentionImpl::kOdmlSdpa,
                  n_kv, /*quantize_kv=*/false, /*bool_mask=*/!use_int4_mask,
                  /*kv_zero_point=*/zp, /*quantize_q=*/(q_mode == 1),
                  /*q_zero_point=*/zp, /*quantize_output=*/false,
                  /*output_zero_point=*/0, /*quantize_mask=*/false,
                  /*mask_zero_point=*/zp, /*int4_kv=*/true,
                  /*int4_q=*/(q_mode == 2), /*int4_mask=*/use_int4_mask);
              if (q_mode == 0) {
                model.PopulateTensor(model.query(), q_fdata);
              } else if (q_mode == 1) {
                model.PopulateTensor(model.query(), q_qdata);
              } else {
                model.PopulateInt4Tensor(model.query(), q_qdata);
              }
              model.PopulateInt4Tensor(model.key(), k_qdata);
              model.PopulateInt4Tensor(model.value(), v_qdata_model);
              model.PopulateTensor(model.runtime_bmm_params(), {s_active});
              if (use_int4_mask) {
                model.PopulateInt4Tensor(model.mask(), mask_qdata);
              } else {
                model.PopulateTensor(model.mask(), mask_bdata);
              }
              ASSERT_EQ(model.Invoke(), kTfLiteOk);

              auto out_delegate = model.ExtractVector<float>(model.output());
              auto out_ref = model_ref.ExtractVector<float>(model_ref.output());
              ASSERT_EQ(out_delegate.size(), out_ref.size());

              for (size_t i = 0; i < out_delegate.size(); ++i) {
                EXPECT_FALSE(std::isnan(out_delegate[i]));
                EXPECT_FALSE(std::isnan(out_ref[i]));
                EXPECT_NEAR(out_delegate[i], out_ref[i], 3e-2f);
              }
            }
          }
        }
      }
    }
  }
}

TEST(AttentionGqaTest, OdmlSdpaInt4KvAndInt4Inputs) {
  for (TfLiteType sdpa_dot_type : {kTfLiteNoType, kTfLiteInt8}) {
    SCOPED_TRACE(TfLiteTypeGetName(sdpa_dot_type));
    TestOdmlSdpaInt4KvAndInt4Inputs(sdpa_dot_type);
  }
}

INSTANTIATE_TEST_SUITE_P(AttentionTest, AttentionTest,
                         ::testing::Values(AttentionImpl::kFullSequence,
                                           AttentionImpl::kOdmlRuntimeBmm,
                                           AttentionImpl::kOdmlSdpa),
                         PrintAttentionImplName);

TfLiteStatus DummyAttrOpPrepare(TfLiteContext*, TfLiteNode*) {
  return kTfLiteOk;
}

TfLiteStatus DummyAttrOpInvoke(TfLiteContext*, TfLiteNode*) {
  return kTfLiteOk;
}

TfLiteRegistration* Register_DummyAttrOp() {
  static TfLiteRegistration reg = {
      /*.init=*/nullptr,
      /*.free=*/nullptr,
      /*.prepare=*/DummyAttrOpPrepare,
      /*.invoke=*/DummyAttrOpInvoke,
      /*.profiling_string=*/nullptr,
      /*.builtin_code=*/BuiltinOperator_CUSTOM,
      /*.custom_name=*/"dummy_attr_op",
      /*.version=*/1,
  };
  return &reg;
}

class FlexBufferAttrTestModel : public SingleOpModel {
 public:
  bool IsDelegated() const {
    if (interpreter_ == nullptr) {
      return false;
    }
    for (int node_idx : interpreter_->execution_plan()) {
      const auto* node_and_reg = interpreter_->node_and_registration(node_idx);
      if (node_and_reg != nullptr && node_and_reg->first.delegate != nullptr) {
        return true;
      }
    }
    return false;
  }

  TfLiteStatus AllocateTensors() { return interpreter_->AllocateTensors(); }

 protected:
  void ApplyYnnpackDelegate() {
    TfLiteYNNPackDelegateOptions options =
        TfLiteYNNPackDelegateOptionsDefault();
    options.num_threads = 1;
    SetDelegate(TfLiteYNNPackDelegateCreateUnique(&options));
    ApplyDelegate();
  }
};

class SdpaCustomAttrModel : public FlexBufferAttrTestModel {
 public:
  explicit SdpaCustomAttrModel(const std::vector<uint8_t>& custom_options) {
    const std::vector<int> q_shape = {1, 2, 4, 8};
    const std::vector<int> kv_shape = {1, 2, 8, 8};
    AddInput({TensorType_FLOAT32, q_shape});
    AddInput({TensorType_FLOAT32, kv_shape});
    AddInput({TensorType_FLOAT32, kv_shape});
    AddOutput({TensorType_FLOAT32, q_shape});
    SetCustomOp("odml.sdpa_transposed", custom_options, Register_DummyAttrOp);
    BuildInterpreter({q_shape, kv_shape, kv_shape}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
    ApplyYnnpackDelegate();
  }
};

class SdpaCompositeAttrModel : public FlexBufferAttrTestModel {
 public:
  explicit SdpaCompositeAttrModel(const std::vector<uint8_t>& attributes) {
    const std::vector<int> q_shape = {1, 2, 4, 8};
    const std::vector<int> kv_shape = {1, 2, 8, 8};
    AddInput({TensorType_FLOAT32, q_shape});
    AddInput({TensorType_FLOAT32, kv_shape});
    AddInput({TensorType_FLOAT32, kv_shape});
    AddOutput({TensorType_FLOAT32, q_shape});
    auto opts = CreateStableHLOCompositeOptionsDirect(
        builder_, "odml.sdpa_transposed", /*decomposition_subgraph_index=*/1,
        &attributes);
    SetBuiltinOp(BuiltinOperator_STABLEHLO_COMPOSITE,
                 BuiltinOptions2_StableHLOCompositeOptions, opts.Union());
    BuildInterpreter({q_shape, kv_shape, kv_shape}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
    ApplyYnnpackDelegate();
  }
};

class RuntimeBmmCustomAttrModel : public FlexBufferAttrTestModel {
 public:
  explicit RuntimeBmmCustomAttrModel(
      const std::vector<uint8_t>& custom_options) {
    const std::vector<int> a_shape = {1, 2, 4, 8};
    const std::vector<int> b_shape = {1, 2, 8, 8};
    AddInput({TensorType_FLOAT32, a_shape});
    AddInput({TensorType_FLOAT32, b_shape});
    AddOutput({TensorType_FLOAT32, a_shape});
    SetCustomOp("odml.runtime_bmm", custom_options, Register_DummyAttrOp);
    BuildInterpreter({a_shape, b_shape}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
    ApplyYnnpackDelegate();
  }
};

TEST(FlexBufferAttributesTest, RejectsMalformedAndNonMapBuffers) {
  flexbuffers::Builder scalar_fbb;
  scalar_fbb.Int(42);
  scalar_fbb.Finish();

  flexbuffers::Builder oversized_fbb;
  oversized_fbb.Map([&]() {
    oversized_fbb.String("pad", std::string(1024 * 1024 + 16, 'a'));
  });
  oversized_fbb.Finish();

  struct Case {
    const char* name;
    std::vector<uint8_t> bytes;
  };
  const std::vector<Case> malformed_cases = {
      {"truncated_1", {0x01}},
      {"truncated_2", {0x01, 0x02}},
      {"invalid_byte_width", {0xFF, 0xFF, 0xFF, 0x08}},
      {"corrupted_map_offset", {0x7F, 0x00, 0x24, 0x01}},
      {"non_map_scalar", scalar_fbb.GetBuffer()},
      {"oversized_map", oversized_fbb.GetBuffer()},
  };

  for (const Case& c : malformed_cases) {
    SCOPED_TRACE(c.name);
    EXPECT_FALSE(SdpaCustomAttrModel(c.bytes).IsDelegated());
    EXPECT_FALSE(SdpaCompositeAttrModel(c.bytes).IsDelegated());
    EXPECT_FALSE(RuntimeBmmCustomAttrModel(c.bytes).IsDelegated());
  }
}

TEST(FlexBufferAttributesTest, RejectsInvalidTypedAttributeValues) {
  auto build_map = [](auto fn) {
    flexbuffers::Builder fbb;
    fbb.Map([&]() { fn(fbb); });
    fbb.Finish();
    return fbb.GetBuffer();
  };

  struct Case {
    const char* name;
    std::vector<uint8_t> bytes;
  };

  const std::vector<Case> invalid_sdpa_cases = {
      {"scale_double_overflow",
       build_map([](auto& fbb) { fbb.Double("scale", 1e300); })},
      {"scale_neg_double_overflow",
       build_map([](auto& fbb) { fbb.Double("scale", -1e300); })},
      {"scale_nan", build_map([](auto& fbb) {
         fbb.Double("scale", std::numeric_limits<double>::quiet_NaN());
       })},
      {"scale_inf", build_map([](auto& fbb) {
         fbb.Double("scale", std::numeric_limits<double>::infinity());
       })},
      {"scale_string",
       build_map([](auto& fbb) { fbb.String("scale", "1.0"); })},
      {"scale_bool", build_map([](auto& fbb) { fbb.Bool("scale", true); })},
      {"logit_cap_double_overflow",
       build_map([](auto& fbb) { fbb.Double("logit_cap", 1e300); })},
      {"logit_cap_inf", build_map([](auto& fbb) {
         fbb.Double("logit_cap", std::numeric_limits<double>::infinity());
       })},
      {"logit_cap_nan", build_map([](auto& fbb) {
         fbb.Double("logit_cap", std::numeric_limits<double>::quiet_NaN());
       })},
      {"logit_cap_string",
       build_map([](auto& fbb) { fbb.String("logit_cap", "50.0"); })},
  };
  for (const Case& c : invalid_sdpa_cases) {
    SCOPED_TRACE(c.name);
    EXPECT_FALSE(SdpaCustomAttrModel(c.bytes).IsDelegated());
    EXPECT_FALSE(SdpaCompositeAttrModel(c.bytes).IsDelegated());
  }

  const std::vector<Case> invalid_bmm_cases = {
      {"is_src_neg_double",
       build_map([](auto& fbb) { fbb.Double("is_src", -1.0); })},
      {"is_src_large_double",
       build_map([](auto& fbb) { fbb.Double("is_src", 1e30); })},
      {"is_src_nan", build_map([](auto& fbb) {
         fbb.Double("is_src", std::numeric_limits<double>::quiet_NaN());
       })},
      {"is_src_inf", build_map([](auto& fbb) {
         fbb.Double("is_src", std::numeric_limits<double>::infinity());
       })},
      {"is_src_int", build_map([](auto& fbb) { fbb.Int("is_src", 1); })},
      {"is_src_string",
       build_map([](auto& fbb) { fbb.String("is_src", "true"); })},
  };
  for (const Case& c : invalid_bmm_cases) {
    SCOPED_TRACE(c.name);
    EXPECT_FALSE(RuntimeBmmCustomAttrModel(c.bytes).IsDelegated());
  }
}

TEST(FlexBufferAttributesTest, AcceptsEmptyAndValidMapBuffers) {
  flexbuffers::Builder empty_map_fbb;
  empty_map_fbb.Map([]() {});
  empty_map_fbb.Finish();

  flexbuffers::Builder sdpa_map_fbb;
  sdpa_map_fbb.Map([&]() {
    sdpa_map_fbb.Double("scale", 0.25);
    sdpa_map_fbb.Double("logit_cap", 50.0);
  });
  sdpa_map_fbb.Finish();

  flexbuffers::Builder bmm_map_fbb;
  bmm_map_fbb.Map([&]() { bmm_map_fbb.Bool("is_src", true); });
  bmm_map_fbb.Finish();

  const std::vector<std::vector<uint8_t>> sdpa_valid_cases = {
      {},
      empty_map_fbb.GetBuffer(),
      sdpa_map_fbb.GetBuffer(),
  };

  for (size_t i = 0; i < sdpa_valid_cases.size(); ++i) {
    SCOPED_TRACE(i);
    {
      SdpaCustomAttrModel model(sdpa_valid_cases[i]);
      ASSERT_TRUE(model.IsDelegated());
      ASSERT_EQ(model.AllocateTensors(), kTfLiteOk);
      EXPECT_EQ(model.Invoke(), kTfLiteOk);
    }
    {
      SdpaCompositeAttrModel model(sdpa_valid_cases[i]);
      ASSERT_TRUE(model.IsDelegated());
      ASSERT_EQ(model.AllocateTensors(), kTfLiteOk);
      EXPECT_EQ(model.Invoke(), kTfLiteOk);
    }
  }

  const std::vector<std::vector<uint8_t>> bmm_valid_cases = {
      {},
      empty_map_fbb.GetBuffer(),
      bmm_map_fbb.GetBuffer(),
  };

  for (size_t i = 0; i < bmm_valid_cases.size(); ++i) {
    SCOPED_TRACE(i);
    RuntimeBmmCustomAttrModel model(bmm_valid_cases[i]);
    ASSERT_TRUE(model.IsDelegated());
    ASSERT_EQ(model.AllocateTensors(), kTfLiteOk);
    EXPECT_EQ(model.Invoke(), kTfLiteOk);
  }
}

}  // namespace
}  // namespace ynnpack
}  // namespace tflite
