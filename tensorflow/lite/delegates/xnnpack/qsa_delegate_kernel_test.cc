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

// Tests for the QSA StableHLO composite kernels of the XNNPACK delegate
// (`odml.sparse_sdpa_transposed` and `odml.qsa_indexer_update`). Each test
// builds a single-composite interpreter, applies the XNNPACK delegate and
// compares the result with a brute-force transcription of the composites'
// PyTorch decompositions.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/util.h"

namespace tflite {
namespace xnnpack {
namespace {

constexpr float kMaskFill = -10000.0f;

// ---------------------------------------------------------------------------
// fp16 helpers.
// ---------------------------------------------------------------------------

uint16_t ToHalf(float f) {
  // Round-to-nearest-even conversion, adequate for finite test values.
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    uint32_t half_mant = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1);
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half_mant & 1))) ++half_mant;
    return static_cast<uint16_t>(sign | half_mant);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
  return static_cast<uint16_t>(h);
}

float FromHalf(uint16_t h) {
  const uint32_t sign = (h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1F;
  const uint32_t mant = h & 0x3FFu;
  float f;
  if (exp == 0) {
    f = std::ldexp(static_cast<float>(mant), -24);
  } else if (exp == 31) {
    f = mant ? NAN : INFINITY;
  } else {
    f = std::ldexp(static_cast<float>(mant | 0x400u),
                   static_cast<int>(exp) - 25);
  }
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  bits |= sign;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

float Round(TfLiteType type, float v) {
  return type == kTfLiteFloat16 ? FromHalf(ToHalf(v)) : v;
}

std::vector<float> RandomValues(std::mt19937& rng, size_t n, TfLiteType type,
                                float lo = -1.0f, float hi = 1.0f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = Round(type, dist(rng));
  return v;
}

size_t Product(const std::vector<int>& shape) {
  return std::accumulate(shape.begin(), shape.end(), size_t{1},
                         [](size_t a, int b) { return a * b; });
}

// ---------------------------------------------------------------------------
// Single-composite interpreter.
// ---------------------------------------------------------------------------

TfLiteStatus UnexpectedInvoke(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_KERNEL_LOG(context, "QSA composite was not delegated");
  return kTfLiteError;
}

class CompositeModel {
 public:
  CompositeModel() : interpreter_(std::make_unique<Interpreter>()) {
    registration_ = {};
    registration_.builtin_code = kTfLiteBuiltinStablehloComposite;
    registration_.invoke = UnexpectedInvoke;
    registration_.version = 1;
  }

  ~CompositeModel() { interpreter_.reset(); }

  int AddInput(TfLiteType type, const std::vector<int>& shape) {
    const int id = AddTensor(type, shape);
    inputs_.push_back(id);
    return id;
  }

  int AddQuantizedInput(TfLiteType type, const std::vector<int>& shape,
                        const std::vector<float>& scales,
                        const std::vector<int>& zero_points,
                        int quantized_dimension = 0) {
    const int id = AddQuantizedTensor(type, shape, scales, zero_points,
                                      quantized_dimension);
    inputs_.push_back(id);
    return id;
  }
  int AddOutput(TfLiteType type, const std::vector<int>& shape) {
    const int id = AddTensor(type, shape);
    outputs_.push_back(id);
    return id;
  }

  int AddQuantizedOutput(TfLiteType type, const std::vector<int>& shape,
                         const std::vector<float>& scales,
                         const std::vector<int>& zero_points,
                         int quantized_dimension = 0) {
    const int id = AddQuantizedTensor(type, shape, scales, zero_points,
                                      quantized_dimension);
    outputs_.push_back(id);
    return id;
  }

  void Build(const char* name, const std::vector<uint8_t>& attributes) {
    attributes_ = attributes;
    auto* params = static_cast<TfLiteStablehloCompositeParams*>(
        std::malloc(sizeof(TfLiteStablehloCompositeParams)));
    params->name = name;
    params->subgraph_index = 0;
    params->version = 1;
    params->attributes = attributes_.data();
    params->attributes_size = attributes_.size();
    ASSERT_EQ(interpreter_->SetInputs(inputs_), kTfLiteOk);
    ASSERT_EQ(interpreter_->SetOutputs(outputs_), kTfLiteOk);
    ASSERT_EQ(interpreter_->AddNodeWithParameters(inputs_, outputs_, nullptr, 0,
                                                  params, &registration_),
              kTfLiteOk);
  }

  // Applies the XNNPACK delegate and checks that the composite was claimed.
  void Delegate(int num_threads) {
    TfLiteXNNPackDelegateOptions options =
        TfLiteXNNPackDelegateOptionsDefault();
    options.num_threads = num_threads;
    delegate_ = std::unique_ptr<TfLiteDelegate, void (*)(TfLiteDelegate*)>(
        TfLiteXNNPackDelegateCreate(&options), TfLiteXNNPackDelegateDelete);
    ASSERT_EQ(interpreter_->ModifyGraphWithDelegate(delegate_.get()),
              kTfLiteOk);
    ASSERT_EQ(interpreter_->execution_plan().size(), 1);
    const auto* node_and_reg =
        interpreter_->node_and_registration(interpreter_->execution_plan()[0]);
    ASSERT_NE(node_and_reg->second.custom_name, nullptr);
    ASSERT_STREQ(node_and_reg->second.custom_name, "TfLiteXNNPackDelegate");
  }

  // Applies the XNNPACK delegate and returns whether the composite was
  // claimed by it.
  bool TryDelegate(int num_threads) {
    TfLiteXNNPackDelegateOptions options =
        TfLiteXNNPackDelegateOptionsDefault();
    options.num_threads = num_threads;
    delegate_ = std::unique_ptr<TfLiteDelegate, void (*)(TfLiteDelegate*)>(
        TfLiteXNNPackDelegateCreate(&options), TfLiteXNNPackDelegateDelete);
    if (interpreter_->ModifyGraphWithDelegate(delegate_.get()) != kTfLiteOk) {
      return false;
    }
    const auto* node_and_reg =
        interpreter_->node_and_registration(interpreter_->execution_plan()[0]);
    return node_and_reg->second.custom_name != nullptr &&
           std::strcmp(node_and_reg->second.custom_name,
                       "TfLiteXNNPackDelegate") == 0;
  }

  // Makes `a` and `b` share one buffer (in-place state update).
  void Alias(int a, int b) {
    const size_t bytes = interpreter_->tensor(a)->bytes;
    ASSERT_EQ(bytes, interpreter_->tensor(b)->bytes);
    alias_buffers_.emplace_back(bytes + kDefaultTensorAlignment);
    auto& buffer = alias_buffers_.back();
    const uintptr_t base = reinterpret_cast<uintptr_t>(buffer.data());
    void* aligned = reinterpret_cast<void*>(
        (base + kDefaultTensorAlignment - 1) & ~(kDefaultTensorAlignment - 1));
    const TfLiteCustomAllocation alloc{aligned, bytes};
    ASSERT_EQ(interpreter_->SetCustomAllocationForTensor(a, alloc), kTfLiteOk);
    ASSERT_EQ(interpreter_->SetCustomAllocationForTensor(b, alloc), kTfLiteOk);
  }

  void Allocate() { ASSERT_EQ(interpreter_->AllocateTensors(), kTfLiteOk); }

  void Invoke() { ASSERT_EQ(interpreter_->Invoke(), kTfLiteOk); }

  void SetFloat(int id, const std::vector<float>& values) {
    TfLiteTensor* t = interpreter_->tensor(id);
    ASSERT_EQ(values.size(), Product(Shape(id)));
    if (t->type == kTfLiteFloat16) {
      uint16_t* dst = reinterpret_cast<uint16_t*>(t->data.raw);
      for (size_t i = 0; i < values.size(); ++i) dst[i] = ToHalf(values[i]);
    } else {
      ASSERT_EQ(t->type, kTfLiteFloat32);
      std::memcpy(t->data.raw, values.data(), values.size() * sizeof(float));
    }
  }

  void SetBool(int id, const std::vector<bool>& values) {
    TfLiteTensor* t = interpreter_->tensor(id);
    ASSERT_EQ(values.size(), Product(Shape(id)));
    for (size_t i = 0; i < values.size(); ++i) t->data.b[i] = values[i];
  }

  void SetRawBoolBytes(int id, const std::vector<uint8_t>& values) {
    TfLiteTensor* t = interpreter_->tensor(id);
    ASSERT_EQ(t->type, kTfLiteBool);
    ASSERT_EQ(values.size(), Product(Shape(id)));
    std::memcpy(t->data.raw, values.data(), values.size());
  }

  void SetInt32(int id, const std::vector<int32_t>& values) {
    TfLiteTensor* t = interpreter_->tensor(id);
    ASSERT_EQ(values.size(), Product(Shape(id)));
    std::memcpy(t->data.raw, values.data(), values.size() * sizeof(int32_t));
  }

  void SetInt8(int id, const std::vector<int8_t>& values) {
    TfLiteTensor* t = interpreter_->tensor(id);
    ASSERT_EQ(t->type, kTfLiteInt8);
    ASSERT_EQ(values.size(), Product(Shape(id)));
    std::memcpy(t->data.raw, values.data(), values.size() * sizeof(int8_t));
  }

  std::vector<int8_t> GetInt8(int id) const {
    const TfLiteTensor* t = interpreter_->tensor(id);
    const auto* p = t->data.int8;
    return std::vector<int8_t>(p, p + t->bytes);
  }
  std::vector<float> GetFloat(int id) {
    const TfLiteTensor* t = interpreter_->tensor(id);
    const size_t n = Product(Shape(id));
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
      out[i] = t->type == kTfLiteFloat16
                   ? FromHalf(reinterpret_cast<const uint16_t*>(t->data.raw)[i])
                   : t->data.f[i];
    }
    return out;
  }

  std::vector<int32_t> GetInt32(int id) {
    const TfLiteTensor* t = interpreter_->tensor(id);
    return std::vector<int32_t>(t->data.i32, t->data.i32 + Product(Shape(id)));
  }

  std::vector<int> Shape(int id) {
    const TfLiteTensor* t = interpreter_->tensor(id);
    return std::vector<int>(t->dims->data, t->dims->data + t->dims->size);
  }

 private:
  int AddTensor(TfLiteType type, const std::vector<int>& shape,
                TfLiteQuantization quant = TfLiteQuantization{}) {
    int id = -1;
    EXPECT_EQ(interpreter_->AddTensors(1, &id), kTfLiteOk);
    EXPECT_EQ(
        interpreter_->SetTensorParametersReadWrite(id, type, "", shape, quant),
        kTfLiteOk);
    return id;
  }

  int AddQuantizedTensor(TfLiteType type, const std::vector<int>& shape,
                         const std::vector<float>& scales,
                         const std::vector<int>& zero_points,
                         int quantized_dimension) {
    TfLiteQuantization quant{};
    quant.type = kTfLiteAffineQuantization;
    auto* affine = static_cast<TfLiteAffineQuantization*>(
        std::malloc(sizeof(TfLiteAffineQuantization)));
    affine->scale = TfLiteFloatArrayCreate(static_cast<int>(scales.size()));
    for (size_t i = 0; i < scales.size(); ++i) {
      affine->scale->data[i] = scales[i];
    }
    affine->zero_point =
        TfLiteIntArrayCreate(static_cast<int>(zero_points.size()));
    for (size_t i = 0; i < zero_points.size(); ++i) {
      affine->zero_point->data[i] = zero_points[i];
    }
    affine->quantized_dimension = quantized_dimension;
    quant.params = affine;
    return AddTensor(type, shape, quant);
  }

  std::unique_ptr<Interpreter> interpreter_;
  TfLiteRegistration registration_;
  std::vector<int> inputs_;
  std::vector<int> outputs_;
  std::vector<uint8_t> attributes_;
  std::vector<std::vector<char>> alias_buffers_;
  std::unique_ptr<TfLiteDelegate, void (*)(TfLiteDelegate*)> delegate_{
      nullptr, TfLiteXNNPackDelegateDelete};
};

// Builds a causal [B=1, 1, S, T] mask: row s sees tokens [0, pos0 + s], except
// rows >= valid_rows, which see only [0, pos0 + valid_rows) (right padding).
std::vector<bool> CausalMask(int seq_len, int kv_len, int pos0,
                             int valid_rows) {
  std::vector<bool> mask(static_cast<size_t>(seq_len) * kv_len, false);
  for (int s = 0; s < seq_len; ++s) {
    const int last = s < valid_rows ? pos0 + s : pos0 + valid_rows - 1;
    for (int t = 0; t <= last && t < kv_len; ++t) {
      mask[static_cast<size_t>(s) * kv_len + t] = true;
    }
  }
  return mask;
}

// ---------------------------------------------------------------------------
// odml.sparse_sdpa_transposed
// ---------------------------------------------------------------------------

struct SdpaConfig {
  int batch = 1;
  TfLiteType type = kTfLiteFloat16;
  TfLiteType mask_type = kTfLiteBool;
  int num_q_heads = 8;
  int num_kv_heads = 2;
  int seq_len = 1;
  int head_dim = 32;
  int kv_len = 130;
  int ratio = 4;
  int block_topk = 8;
  int k_ts_idx = 2;
  int v_ts_idx = 3;
  int pos0 = 97;
  int num_threads = 4;
};

std::vector<uint8_t> SdpaAttributes(const SdpaConfig& c, float scale) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("compress_ratio", c.ratio);
    fbb.Int("block_topk", c.block_topk);
    fbb.Float("scale", scale);
    fbb.Int("k_ts_idx", c.k_ts_idx);
    fbb.Int("v_ts_idx", c.v_ts_idx);
  });
  fbb.Finish();
  return fbb.GetBuffer();
}

// Brute-force transcription of `apply_sparse_sdpa_transposed`.
std::vector<float> ReferenceSparseSdpa(const SdpaConfig& c, float scale,
                                       const std::vector<float>& q,
                                       const std::vector<float>& k,
                                       const std::vector<float>& v,
                                       const std::vector<int32_t>& topk,
                                       const std::vector<bool>& vis) {
  const int H = c.num_q_heads, S = c.seq_len, D = c.head_dim, T = c.kv_len;
  const int G = c.num_q_heads / c.num_kv_heads;
  const int max_blocks = T / c.ratio;
  const int block_tokens = max_blocks * c.ratio;
  auto key = [&](int h, int t, int d) {
    return c.k_ts_idx == 2 ? k[(static_cast<size_t>(h) * T + t) * D + d]
                           : k[(static_cast<size_t>(h) * D + d) * T + t];
  };
  auto value = [&](int h, int t, int d) {
    return c.v_ts_idx == 3 ? v[(static_cast<size_t>(h) * D + d) * T + t]
                           : v[(static_cast<size_t>(h) * T + t) * D + d];
  };
  std::vector<float> out(static_cast<size_t>(S) * H * D, 0.0f);
  for (int s = 0; s < S; ++s) {
    std::vector<bool> keep(max_blocks, false);
    for (int i = 0; i < c.block_topk; ++i) {
      const int idx = topk[static_cast<size_t>(s) * c.block_topk + i];
      if (idx >= 0 && idx < max_blocks) keep[idx] = true;
    }
    for (int j = 0; j < max_blocks; ++j) {
      bool complete = true;
      for (int r = 0; r < c.ratio; ++r) {
        complete =
            complete && vis[static_cast<size_t>(s) * T + j * c.ratio + r];
      }
      keep[j] = keep[j] || !complete;
    }
    std::vector<bool> eff(T);
    bool any = false;
    for (int t = 0; t < T; ++t) {
      eff[t] = vis[static_cast<size_t>(s) * T + t] &&
               (t >= block_tokens || keep[t / c.ratio]);
      any = any || eff[t];
    }
    for (int h = 0; h < H; ++h) {
      const int kvh = h / G;
      std::vector<double> logits(T);
      double mx = -1e30;
      for (int t = 0; t < T; ++t) {
        double dot = 0.0;
        for (int d = 0; d < D; ++d) {
          dot +=
              static_cast<double>(q[(static_cast<size_t>(h) * S + s) * D + d]) *
              key(kvh, t, d);
        }
        logits[t] = eff[t] ? dot * scale : kMaskFill;
        mx = std::max(mx, logits[t]);
      }
      double sum = 0.0;
      for (int t = 0; t < T; ++t) sum += std::exp(logits[t] - mx);
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        if (any) {
          for (int t = 0; t < T; ++t) {
            acc += std::exp(logits[t] - mx) / sum * value(kvh, t, d);
          }
        }
        out[(static_cast<size_t>(s) * H + h) * D + d] =
            Round(c.type, static_cast<float>(acc));
      }
    }
  }
  return out;
}

void RunSparseSdpaTest(const SdpaConfig& c, int valid_rows = -1) {
  if (valid_rows < 0) valid_rows = c.seq_len;
  std::mt19937 rng(1234 + c.seq_len * 7 + c.kv_len);
  const int T = c.kv_len, D = c.head_dim, S = c.seq_len;
  const int max_blocks = T / c.ratio;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const int B = c.batch;
  const std::vector<int> k_shape =
      c.k_ts_idx == 2 ? std::vector<int>{B, c.num_kv_heads, T, D}
                      : std::vector<int>{B, c.num_kv_heads, D, T};
  const std::vector<int> v_shape =
      c.v_ts_idx == 3 ? std::vector<int>{B, c.num_kv_heads, D, T}
                      : std::vector<int>{B, c.num_kv_heads, T, D};

  CompositeModel model;
  const int q_id = model.AddInput(c.type, {B, c.num_q_heads, S, D});
  const int k_id = model.AddInput(c.type, k_shape);
  const int v_id = model.AddInput(c.type, v_shape);
  const int topk_id = model.AddInput(kTfLiteInt32, {B, S, c.block_topk});
  // The mask has batch 1 and is broadcast over the batch.
  const int mask_id = model.AddInput(c.mask_type, {1, 1, S, T});
  const int out_id = model.AddOutput(c.type, {B, S, c.num_q_heads, D});
  model.Build("odml.sparse_sdpa_transposed", SdpaAttributes(c, scale));
  model.Delegate(c.num_threads);
  model.Allocate();

  const std::vector<float> q =
      RandomValues(rng, Product({B, c.num_q_heads, S, D}), c.type, -2.0f, 2.0f);
  const std::vector<float> k = RandomValues(rng, Product(k_shape), c.type);
  const std::vector<float> v = RandomValues(rng, Product(v_shape), c.type);
  const std::vector<bool> vis = CausalMask(S, T, c.pos0, valid_rows);
  // Select a random subset of the complete blocks per row, padded with -1.
  // Some rows also select an incomplete block, which must be a no-op.
  std::vector<int32_t> topk(static_cast<size_t>(B) * S * c.block_topk, -1);
  for (int row = 0; row < B * S; ++row) {
    const int s = row % S;
    std::vector<int> complete;
    for (int j = 0; j < max_blocks; ++j) {
      bool all = true;
      for (int r = 0; r < c.ratio; ++r) {
        all = all && vis[static_cast<size_t>(s) * T + j * c.ratio + r];
      }
      if (all) complete.push_back(j);
    }
    std::shuffle(complete.begin(), complete.end(), rng);
    const int n = std::min<int>(complete.size(), c.block_topk - 2);
    for (int i = 0; i < n; ++i) {
      topk[static_cast<size_t>(row) * c.block_topk + i] = complete[i];
    }
    if (s % 2 == 1) {
      topk[static_cast<size_t>(row) * c.block_topk + n] = max_blocks - 1;
    }
  }
  std::vector<float> mask_f(vis.size());
  for (size_t i = 0; i < vis.size(); ++i) mask_f[i] = vis[i] ? 0.0f : kMaskFill;

  model.SetFloat(q_id, q);
  model.SetFloat(k_id, k);
  model.SetFloat(v_id, v);
  model.SetInt32(topk_id, topk);
  if (c.mask_type == kTfLiteBool) {
    model.SetBool(mask_id, vis);
  } else {
    model.SetFloat(mask_id, mask_f);
  }
  model.Invoke();

  // Batch entries are independent; run the reference on each slice.
  auto slice = [](const auto& v, int b, int num_batches) {
    const size_t n = v.size() / num_batches;
    return std::vector<typename std::decay_t<decltype(v)>::value_type>(
        v.begin() + b * n, v.begin() + (b + 1) * n);
  };
  std::vector<float> expected;
  for (int b = 0; b < B; ++b) {
    const std::vector<float> out_b =
        ReferenceSparseSdpa(c, scale, slice(q, b, B), slice(k, b, B),
                            slice(v, b, B), slice(topk, b, B), vis);
    expected.insert(expected.end(), out_b.begin(), out_b.end());
  }
  const std::vector<float> actual = model.GetFloat(out_id);
  ASSERT_EQ(actual.size(), expected.size());
  const float tol = c.type == kTfLiteFloat16 ? 2e-3f : 1e-5f;
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i],
                tol * std::max(1.0f, std::fabs(expected[i])))
        << "at " << i;
  }
}

TEST(QsaSparseSdpaTest, DecodeFp16) {
  SdpaConfig c;
  RunSparseSdpaTest(c);
}

TEST(QsaSparseSdpaTest, DecodeBatched) {
  SdpaConfig c;
  c.batch = 3;
  RunSparseSdpaTest(c);
}

TEST(QsaSparseSdpaTest, PrefillBatched) {
  SdpaConfig c;
  c.batch = 2;
  c.seq_len = 5;
  c.pos0 = 70;
  RunSparseSdpaTest(c);
}

TEST(QsaSparseSdpaTest, DecodeFp16SingleThread) {
  SdpaConfig c;
  c.num_threads = 1;
  RunSparseSdpaTest(c);
}

TEST(QsaSparseSdpaTest, DecodeLongContextSplitsRows) {
  SdpaConfig c;
  c.kv_len = 4096 + 2;
  c.head_dim = 64;
  c.block_topk = 128;
  c.pos0 = 3000;
  RunSparseSdpaTest(c);
}

TEST(QsaSparseSdpaTest, DecodeTailTokensVisible) {
  SdpaConfig c;
  c.pos0 = 129;  // Last two tokens are beyond the last complete block.
  RunSparseSdpaTest(c);
}

TEST(QsaSparseSdpaTest, PrefillFp16WithPadding) {
  SdpaConfig c;
  c.seq_len = 9;
  c.pos0 = 80;
  RunSparseSdpaTest(c, /*valid_rows=*/6);
}

TEST(QsaSparseSdpaTest, PrefillFp32FloatMaskSeqMajorLayouts) {
  SdpaConfig c;
  c.type = kTfLiteFloat32;
  c.mask_type = kTfLiteFloat32;
  c.seq_len = 5;
  c.pos0 = 60;
  c.k_ts_idx = 3;
  c.v_ts_idx = 2;
  RunSparseSdpaTest(c);
}

TEST(QsaSparseSdpaTest, EmptyRowProducesZeros) {
  SdpaConfig c;
  c.seq_len = 2;
  c.pos0 = -1;  // Row 0 sees nothing.
  RunSparseSdpaTest(c);
}

TEST(QsaSparseSdpaTest, Fp16MaskAndMaxBlocksSmallerThanTopk) {
  SdpaConfig c;
  c.mask_type = kTfLiteFloat16;
  c.kv_len = 16;
  c.block_topk = 8;
  c.pos0 = 13;
  RunSparseSdpaTest(c);
}

void RunSparseSdpaInt8KvTest(const SdpaConfig& c, float k_scale, float v_scale,
                             int valid_rows = -1) {
  if (valid_rows < 0) valid_rows = c.seq_len;
  std::mt19937 rng(5678 + c.seq_len * 11 + c.kv_len);
  const int T = c.kv_len, D = c.head_dim, S = c.seq_len;
  const int max_blocks = T / c.ratio;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const int B = c.batch;
  const std::vector<int> k_shape =
      c.k_ts_idx == 2 ? std::vector<int>{B, c.num_kv_heads, T, D}
                      : std::vector<int>{B, c.num_kv_heads, D, T};
  const std::vector<int> v_shape =
      c.v_ts_idx == 3 ? std::vector<int>{B, c.num_kv_heads, D, T}
                      : std::vector<int>{B, c.num_kv_heads, T, D};

  CompositeModel model;
  const int q_id = model.AddInput(c.type, {B, c.num_q_heads, S, D});
  const int k_id =
      model.AddQuantizedInput(kTfLiteInt8, k_shape, {k_scale}, {0});
  const int v_id =
      model.AddQuantizedInput(kTfLiteInt8, v_shape, {v_scale}, {0});
  const int topk_id = model.AddInput(kTfLiteInt32, {B, S, c.block_topk});
  const int mask_id = model.AddInput(c.mask_type, {1, 1, S, T});
  const int out_id = model.AddOutput(c.type, {B, S, c.num_q_heads, D});
  model.Build("odml.sparse_sdpa_transposed", SdpaAttributes(c, scale));
  model.Delegate(c.num_threads);
  model.Allocate();

  const std::vector<float> q =
      RandomValues(rng, Product({B, c.num_q_heads, S, D}), c.type, -2.0f, 2.0f);
  std::uniform_int_distribution<int> i8_dist(-128, 127);
  std::vector<int8_t> k_i8(Product(k_shape));
  std::vector<float> k_dequant(k_i8.size());
  for (size_t i = 0; i < k_i8.size(); ++i) {
    k_i8[i] = static_cast<int8_t>(i8_dist(rng));
    k_dequant[i] = static_cast<float>(k_i8[i]) * k_scale;
  }
  std::vector<int8_t> v_i8(Product(v_shape));
  std::vector<float> v_dequant(v_i8.size());
  for (size_t i = 0; i < v_i8.size(); ++i) {
    v_i8[i] = static_cast<int8_t>(i8_dist(rng));
    v_dequant[i] = static_cast<float>(v_i8[i]) * v_scale;
  }
  const std::vector<bool> vis = CausalMask(S, T, c.pos0, valid_rows);
  std::vector<int32_t> topk(static_cast<size_t>(B) * S * c.block_topk, -1);
  for (int row = 0; row < B * S; ++row) {
    const int s = row % S;
    std::vector<int> complete;
    for (int j = 0; j < max_blocks; ++j) {
      bool all = true;
      for (int r = 0; r < c.ratio; ++r) {
        all = all && vis[static_cast<size_t>(s) * T + j * c.ratio + r];
      }
      if (all) complete.push_back(j);
    }
    std::shuffle(complete.begin(), complete.end(), rng);
    const int n = std::min<int>(complete.size(), c.block_topk - 2);
    for (int i = 0; i < n; ++i) {
      topk[static_cast<size_t>(row) * c.block_topk + i] = complete[i];
    }
    if (s % 2 == 1) {
      topk[static_cast<size_t>(row) * c.block_topk + n] = max_blocks - 1;
    }
  }
  std::vector<float> mask_f(vis.size());
  for (size_t i = 0; i < vis.size(); ++i) mask_f[i] = vis[i] ? 0.0f : kMaskFill;

  model.SetFloat(q_id, q);
  model.SetInt8(k_id, k_i8);
  model.SetInt8(v_id, v_i8);
  model.SetInt32(topk_id, topk);
  if (c.mask_type == kTfLiteBool) {
    model.SetBool(mask_id, vis);
  } else {
    model.SetFloat(mask_id, mask_f);
  }
  model.Invoke();

  auto slice = [](const auto& v, int b, int num_batches) {
    const size_t n = v.size() / num_batches;
    return std::vector<typename std::decay_t<decltype(v)>::value_type>(
        v.begin() + b * n, v.begin() + (b + 1) * n);
  };
  std::vector<float> expected;
  for (int b = 0; b < B; ++b) {
    const std::vector<float> out_b =
        ReferenceSparseSdpa(c, scale, slice(q, b, B), slice(k_dequant, b, B),
                            slice(v_dequant, b, B), slice(topk, b, B), vis);
    expected.insert(expected.end(), out_b.begin(), out_b.end());
  }
  const std::vector<float> actual = model.GetFloat(out_id);
  ASSERT_EQ(actual.size(), expected.size());
  const float tol = c.type == kTfLiteFloat16 ? 2e-3f : 1e-5f;
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i],
                tol * std::max(1.0f, std::fabs(expected[i])))
        << "at " << i;
  }
}

TEST(QsaSparseSdpaTest, DecodeInt8KvFp16) {
  SdpaConfig c;
  RunSparseSdpaInt8KvTest(c, /*k_scale=*/0.0311f, /*v_scale=*/0.0217f);
}

TEST(QsaSparseSdpaTest, DecodeInt8KvLongContextSplitsRows) {
  SdpaConfig c;
  c.type = kTfLiteFloat32;
  c.kv_len = 4096 + 2;
  c.head_dim = 64;
  c.block_topk = 128;
  c.pos0 = 3000;
  RunSparseSdpaInt8KvTest(c, /*k_scale=*/0.0195f, /*v_scale=*/0.0413f);
}

TEST(QsaSparseSdpaTest, PrefillInt8KvFp32FloatMask) {
  SdpaConfig c;
  c.batch = 2;
  c.type = kTfLiteFloat32;
  c.mask_type = kTfLiteFloat32;
  c.seq_len = 5;
  c.pos0 = 70;
  RunSparseSdpaInt8KvTest(c, /*k_scale=*/0.025f, /*v_scale=*/0.015f);
}

TEST(QsaSparseSdpaTest, PrefillInt8KvTransposedLayouts) {
  SdpaConfig c;
  c.type = kTfLiteFloat16;
  c.mask_type = kTfLiteFloat16;
  c.seq_len = 5;
  c.pos0 = 60;
  c.k_ts_idx = 3;
  c.v_ts_idx = 2;
  RunSparseSdpaInt8KvTest(c, /*k_scale=*/0.03f, /*v_scale=*/0.02f,
                          /*valid_rows=*/4);
}

TEST(QsaSparseSdpaTest, Int8KvEmptyRowProducesZeros) {
  SdpaConfig c;
  c.seq_len = 2;
  c.pos0 = -1;
  RunSparseSdpaInt8KvTest(c, /*k_scale=*/0.02f, /*v_scale=*/0.05f);
}

// ---------------------------------------------------------------------------
// odml.qsa_indexer_update
// ---------------------------------------------------------------------------

struct IndexerConfig {
  int batch = 1;
  TfLiteType type = kTfLiteFloat16;
  TfLiteType mask_type = kTfLiteBool;
  int seq_len = 1;
  int num_heads = 4;
  int dim = 32;
  int ratio = 4;
  int max_blocks = 16;
  int kv_len = 64;
  int rotary_dim = 16;
  int block_topk = 4;
  int pos0 = 23;
  int valid_rows = -1;
  float eps = 1e-6f;
  bool alias_state = false;
  int num_threads = 4;
};

std::vector<uint8_t> IndexerAttributes(const IndexerConfig& c, float scale) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("compress_ratio", c.ratio);
    fbb.Int("block_topk", c.block_topk);
    fbb.Float("rms_norm_eps", c.eps);
    fbb.Float("scale", scale);
  });
  fbb.Finish();
  return fbb.GetBuffer();
}

// `_rms_norm` followed by `_apply_rope_single` on one pooled block.
std::vector<float> ReferencePool(const IndexerConfig& c,
                                 const std::vector<float>& pooled_f32,
                                 const std::vector<float>& weight,
                                 const float* cos, const float* sin) {
  const TfLiteType t = c.type;
  const int D = c.dim;
  std::vector<float> x(D);
  float ms = 0.0f;
  for (int d = 0; d < D; ++d) {
    x[d] = Round(t, pooled_f32[d]);
    ms += x[d] * x[d];
  }
  const float inv = 1.0f / std::sqrt(ms / D + c.eps);
  for (int d = 0; d < D; ++d) {
    x[d] = Round(t, Round(t, x[d] * inv) * Round(t, weight[d]));
  }
  std::vector<float> out = x;
  const int half = c.rotary_dim / 2;
  for (int i = 0; i < c.rotary_dim; ++i) {
    const float rot = i < half ? -x[i + half] : x[i - half];
    out[i] = Round(t, x[i] * cos[i] + rot * sin[i]);
  }
  return out;
}

struct IndexerResult {
  std::vector<int32_t> topk;
  std::vector<float> ring;
  std::vector<float> pool;
};

// Brute-force transcription of `apply_qsa_indexer_update` (batch 1).
IndexerResult ReferenceIndexer(
    const IndexerConfig& c, float scale, const std::vector<float>& q,
    const std::vector<float>& k_new, const std::vector<float>& ring,
    const std::vector<float>& pool, const std::vector<float>& weight,
    const std::vector<float>& cos, const std::vector<float>& sin,
    const std::vector<bool>& vis) {
  const int S = c.seq_len, D = c.dim, R = c.ratio, MB = c.max_blocks;
  const int T = c.kv_len, pos0 = c.pos0;
  auto visible = [&](int s, int t) {
    return t >= 0 && t < T && vis[static_cast<size_t>(s) * T + t];
  };
  IndexerResult res;
  res.pool = pool;
  res.ring = ring;
  auto pool_block = [&](const std::vector<float>& raw, int blk) {
    std::vector<float> mean(D, 0.0f);
    for (int d = 0; d < D; ++d) {
      float sum = 0.0f;
      for (int r = 0; r < R; ++r) sum += raw[r * D + d];
      mean[d] = sum / R;
    }
    return ReferencePool(c, mean, weight, &cos[blk * c.rotary_dim],
                         &sin[blk * c.rotary_dim]);
  };
  if (S == 1) {
    const bool tok_vis = visible(0, pos0);
    const int slot = ((pos0 % R) + R) % R;
    if (tok_vis) {
      for (int d = 0; d < D; ++d) res.ring[slot * D + d] = k_new[d];
    }
    const int blk = pos0 >= 0 ? pos0 / R : -1;
    if (tok_vis && (pos0 + 1) % R == 0 && blk >= 0 && blk < MB) {
      const std::vector<float> rot = pool_block(res.ring, blk);
      for (int d = 0; d < D; ++d) res.pool[blk * D + d] = rot[d];
    }
  } else {
    std::vector<bool> tok_valid(S);
    int valid_len = 0;
    for (int i = 0; i < S; ++i) {
      tok_valid[i] = visible(i, pos0 + i);
      if (tok_valid[i]) valid_len = i + 1;
    }
    const int total = MB * R;
    std::vector<float> combined(static_cast<size_t>(total) * D, 0.0f);
    const int start_block = pos0 / R;
    for (int t = 0; t < total; ++t) {
      const int i = t - pos0;
      const bool has_new = i >= 0 && i < S && tok_valid[i];
      const bool ring_grid = t / R == start_block && t % R < pos0 % R;
      for (int d = 0; d < D; ++d) {
        if (has_new) {
          combined[static_cast<size_t>(t) * D + d] = k_new[i * D + d];
        } else if (ring_grid) {
          combined[static_cast<size_t>(t) * D + d] = ring[(t % R) * D + d];
        }
      }
    }
    const int end_pos = pos0 + valid_len;
    for (int blk = 0; blk < MB; ++blk) {
      if (blk >= start_block && blk < end_pos / R) {
        std::vector<float> raw(combined.begin() + blk * R * D,
                               combined.begin() + (blk + 1) * R * D);
        const std::vector<float> rot = pool_block(raw, blk);
        absl::c_copy(rot, res.pool.begin() + blk * D);
      }
    }
    const int tail = end_pos / R;
    for (int i = 0; i < R * D; ++i) {
      res.ring[i] =
          tail < MB ? combined[static_cast<size_t>(tail) * R * D + i] : 0.0f;
    }
  }
  res.topk.assign(static_cast<size_t>(S) * c.block_topk, -1);
  for (int s = 0; s < S; ++s) {
    std::vector<std::pair<float, int>> scored;
    std::vector<bool> complete(MB);
    for (int j = 0; j < MB; ++j) {
      bool all = true;
      for (int r = 0; r < R; ++r) all = all && visible(s, j * R + r);
      complete[j] = all;
      float score = 0.0f;
      for (int h = 0; h < c.num_heads; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
          dot += q[(static_cast<size_t>(s) * c.num_heads + h) * D + d] *
                 res.pool[j * D + d];
        }
        score += std::max(dot, 0.0f);
      }
      scored.push_back({all ? score * scale : kMaskFill, j});
    }
    absl::c_stable_sort(
        scored, [](const auto& a, const auto& b) { return a.first > b.first; });
    const int k_blocks = std::min(c.block_topk, MB);
    for (int i = 0; i < k_blocks; ++i) {
      const int idx = scored[i].second;
      res.topk[static_cast<size_t>(s) * c.block_topk + i] =
          complete[idx] ? idx : -1;
    }
  }
  return res;
}

void RunIndexerTest(const IndexerConfig& c) {
  const int valid_rows = c.valid_rows < 0 ? c.seq_len : c.valid_rows;
  std::mt19937 rng(4321 + c.seq_len * 13 + c.pos0);
  const int S = c.seq_len, D = c.dim, R = c.ratio, MB = c.max_blocks;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  const int B = c.batch;
  CompositeModel model;
  const int q_id = model.AddInput(c.type, {B, S, c.num_heads, D});
  const int k_id = model.AddInput(c.type, {B, S, D});
  const int ring_id = model.AddInput(c.type, {B, R, D});
  const int pool_id = model.AddInput(c.type, {B, MB, D});
  const int weight_id = model.AddInput(kTfLiteFloat32, {D});
  const int cos_id = model.AddInput(kTfLiteFloat32, {1, MB, c.rotary_dim});
  const int sin_id = model.AddInput(kTfLiteFloat32, {1, MB, c.rotary_dim});
  const int pos_id = model.AddInput(kTfLiteInt32, {1});
  const int mask_id = model.AddInput(c.mask_type, {1, 1, S, c.kv_len});
  const int topk_id = model.AddOutput(kTfLiteInt32, {B, S, c.block_topk});
  const int new_ring_id = model.AddOutput(c.type, {B, R, D});
  const int new_pool_id = model.AddOutput(c.type, {B, MB, D});
  model.Build("odml.qsa_indexer_update", IndexerAttributes(c, scale));
  model.Delegate(c.num_threads);
  if (c.alias_state) {
    model.Alias(ring_id, new_ring_id);
    model.Alias(pool_id, new_pool_id);
  }
  model.Allocate();

  const std::vector<float> q =
      RandomValues(rng, Product({B, S, c.num_heads, D}), c.type);
  const std::vector<float> k_new =
      RandomValues(rng, Product({B, S, D}), c.type);
  const std::vector<float> ring = RandomValues(rng, Product({B, R, D}), c.type);
  const std::vector<float> pool =
      RandomValues(rng, Product({B, MB, D}), c.type);
  const std::vector<float> weight =
      RandomValues(rng, D, kTfLiteFloat32, 0.5f, 1.5f);
  std::vector<float> cos(static_cast<size_t>(MB) * c.rotary_dim);
  std::vector<float> sin(cos.size());
  for (int b = 0; b < MB; ++b) {
    for (int i = 0; i < c.rotary_dim; ++i) {
      const float angle =
          b * R *
          std::pow(100.0f, -(i % (c.rotary_dim / 2)) / (c.rotary_dim / 2.0f));
      cos[b * c.rotary_dim + i] = std::cos(angle);
      sin[b * c.rotary_dim + i] = std::sin(angle);
    }
  }
  const std::vector<bool> vis = CausalMask(S, c.kv_len, c.pos0, valid_rows);
  std::vector<float> mask_f(vis.size());
  for (size_t i = 0; i < vis.size(); ++i) mask_f[i] = vis[i] ? 0.0f : kMaskFill;

  model.SetFloat(q_id, q);
  model.SetFloat(k_id, k_new);
  model.SetFloat(ring_id, ring);
  model.SetFloat(pool_id, pool);
  model.SetFloat(weight_id, weight);
  model.SetFloat(cos_id, cos);
  model.SetFloat(sin_id, sin);
  model.SetInt32(pos_id, {c.pos0});
  if (c.mask_type == kTfLiteBool) {
    model.SetBool(mask_id, vis);
  } else {
    model.SetFloat(mask_id, mask_f);
  }
  model.Invoke();

  // Batch entries are independent (the mask has batch 1); run the reference
  // on each slice.
  auto slice = [B](const std::vector<float>& v, int b) {
    const size_t n = v.size() / B;
    return std::vector<float>(v.begin() + b * n, v.begin() + (b + 1) * n);
  };
  IndexerResult expected;
  for (int b = 0; b < B; ++b) {
    const IndexerResult r =
        ReferenceIndexer(c, scale, slice(q, b), slice(k_new, b), slice(ring, b),
                         slice(pool, b), weight, cos, sin, vis);
    expected.topk.insert(expected.topk.end(), r.topk.begin(), r.topk.end());
    expected.ring.insert(expected.ring.end(), r.ring.begin(), r.ring.end());
    expected.pool.insert(expected.pool.end(), r.pool.begin(), r.pool.end());
  }
  EXPECT_EQ(model.GetInt32(topk_id), expected.topk);
  const std::vector<float> actual_ring = model.GetFloat(new_ring_id);
  const std::vector<float> actual_pool = model.GetFloat(new_pool_id);
  ASSERT_EQ(actual_ring.size(), expected.ring.size());
  for (size_t i = 0; i < expected.ring.size(); ++i) {
    EXPECT_EQ(actual_ring[i], expected.ring[i]) << "ring at " << i;
  }
  ASSERT_EQ(actual_pool.size(), expected.pool.size());
  for (size_t i = 0; i < expected.pool.size(); ++i) {
    EXPECT_NEAR(actual_pool[i], expected.pool[i],
                4e-3f * std::max(1.0f, std::fabs(expected.pool[i])))
        << "pool at " << i;
  }
}

TEST(QsaIndexerUpdateTest, DecodeCompletesBlock) {
  IndexerConfig c;
  c.pos0 = 23;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, DecodeBatched) {
  IndexerConfig c;
  c.batch = 2;
  c.pos0 = 27;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, PrefillBatched) {
  IndexerConfig c;
  c.batch = 2;
  c.seq_len = 6;
  c.pos0 = 9;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, DecodeMidBlock) {
  IndexerConfig c;
  c.pos0 = 21;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, DecodeFewerCompleteBlocksThanTopk) {
  IndexerConfig c;
  c.pos0 = 11;
  c.block_topk = 8;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, DecodeInPlaceState) {
  IndexerConfig c;
  c.pos0 = 31;
  c.alias_state = true;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, DecodeLongContextSplitsScoring) {
  IndexerConfig c;
  c.max_blocks = 1024;
  c.kv_len = 4096;
  c.block_topk = 64;
  c.pos0 = 3999;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, PrefillWithRingAndPadding) {
  IndexerConfig c;
  c.seq_len = 7;
  c.pos0 = 10;
  c.valid_rows = 5;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, PrefillInPlaceState) {
  IndexerConfig c;
  c.seq_len = 13;
  c.pos0 = 6;
  c.block_topk = 2;
  c.alias_state = true;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, PrefillFp32FloatMask) {
  IndexerConfig c;
  c.type = kTfLiteFloat32;
  c.mask_type = kTfLiteFloat32;
  c.seq_len = 8;
  c.pos0 = 0;
  RunIndexerTest(c);
}

TEST(QsaIndexerUpdateTest, PrefillFp16MaskAndMaxBlocksSmallerThanTopk) {
  IndexerConfig c;
  c.mask_type = kTfLiteFloat16;
  c.max_blocks = 4;
  c.kv_len = 16;
  c.block_topk = 8;
  c.seq_len = 5;
  c.pos0 = 8;
  RunIndexerTest(c);
}

// Nodes with invalid attributes must be left to the default implementation.
TEST(QsaDelegateKernelTest, InvalidAttributesAreNotDelegated) {
  for (const int k_ts_idx : {1, 4}) {
    SdpaConfig c;
    c.k_ts_idx = k_ts_idx;
    CompositeModel model;
    model.AddInput(c.type, {1, c.num_q_heads, 1, c.head_dim});
    model.AddInput(c.type, {1, c.num_kv_heads, c.kv_len, c.head_dim});
    model.AddInput(c.type, {1, c.num_kv_heads, c.head_dim, c.kv_len});
    model.AddInput(kTfLiteInt32, {1, 1, c.block_topk});
    model.AddInput(kTfLiteBool, {1, 1, 1, c.kv_len});
    model.AddOutput(c.type, {1, 1, c.num_q_heads, c.head_dim});
    model.Build("odml.sparse_sdpa_transposed", SdpaAttributes(c, 0.25f));
    EXPECT_FALSE(model.TryDelegate(/*num_threads=*/1));
  }
}

TEST(QsaDelegateKernelTest, InvalidInt8KvQuantizationIsNotDelegated) {
  const SdpaConfig c;
  const std::vector<int> q_shape = {1, c.num_q_heads, 1, c.head_dim};
  const std::vector<int> k_shape = {1, c.num_kv_heads, c.kv_len, c.head_dim};
  const std::vector<int> v_shape = {1, c.num_kv_heads, c.head_dim, c.kv_len};
  const std::vector<uint8_t> attrs = SdpaAttributes(c, 0.25f);

  auto finish_and_expect_rejected = [&](CompositeModel& model) {
    model.AddInput(kTfLiteInt32, {1, 1, c.block_topk});
    model.AddInput(kTfLiteBool, {1, 1, 1, c.kv_len});
    model.AddOutput(c.type, {1, 1, c.num_q_heads, c.head_dim});
    model.Build("odml.sparse_sdpa_transposed", attrs);
    EXPECT_FALSE(model.TryDelegate(/*num_threads=*/1));
  };

  // Mismatched K/V dtypes (int8 K + fp16 V, and fp16 K + int8 V).
  {
    CompositeModel model;
    model.AddInput(c.type, q_shape);
    model.AddQuantizedInput(kTfLiteInt8, k_shape, {0.02f}, {0});
    model.AddInput(c.type, v_shape);
    finish_and_expect_rejected(model);
  }
  {
    CompositeModel model;
    model.AddInput(c.type, q_shape);
    model.AddInput(c.type, k_shape);
    model.AddQuantizedInput(kTfLiteInt8, v_shape, {0.02f}, {0});
    finish_and_expect_rejected(model);
  }

  // Non-zero zero_point.
  for (const int zp : {1, -5}) {
    CompositeModel model;
    model.AddInput(c.type, q_shape);
    model.AddQuantizedInput(kTfLiteInt8, k_shape, {0.02f}, {zp});
    model.AddQuantizedInput(kTfLiteInt8, v_shape, {0.02f}, {0});
    finish_and_expect_rejected(model);
  }

  // Non-positive or non-finite scale.
  for (const float bad_scale :
       {0.0f, -0.05f, std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity()}) {
    CompositeModel model;
    model.AddInput(c.type, q_shape);
    model.AddQuantizedInput(kTfLiteInt8, k_shape, {0.02f}, {0});
    model.AddQuantizedInput(kTfLiteInt8, v_shape, {bad_scale}, {0});
    finish_and_expect_rejected(model);
  }

  // Per-channel quantization (multiple scales).
  {
    CompositeModel model;
    model.AddInput(c.type, q_shape);
    model.AddQuantizedInput(kTfLiteInt8, k_shape, {0.02f, 0.03f}, {0, 0},
                            /*quantized_dimension=*/1);
    model.AddQuantizedInput(kTfLiteInt8, v_shape, {0.02f, 0.03f}, {0, 0},
                            /*quantized_dimension=*/1);
    finish_and_expect_rejected(model);
  }

  // Missing quantization parameters on INT8 tensors.
  {
    CompositeModel model;
    model.AddInput(c.type, q_shape);
    model.AddInput(kTfLiteInt8, k_shape);
    model.AddInput(kTfLiteInt8, v_shape);
    finish_and_expect_rejected(model);
  }
}

TEST(QsaDelegateKernelTest, MissingAttributesAreNotDelegated) {
  IndexerConfig c;
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Int("compress_ratio", c.ratio); });
  fbb.Finish();
  CompositeModel model;
  model.AddInput(c.type, {1, 1, c.num_heads, c.dim});
  model.AddInput(c.type, {1, 1, c.dim});
  model.AddInput(c.type, {1, c.ratio, c.dim});
  model.AddInput(c.type, {1, c.max_blocks, c.dim});
  model.AddInput(kTfLiteFloat32, {c.dim});
  model.AddInput(kTfLiteFloat32, {1, c.max_blocks, c.rotary_dim});
  model.AddInput(kTfLiteFloat32, {1, c.max_blocks, c.rotary_dim});
  model.AddInput(kTfLiteInt32, {1});
  model.AddInput(kTfLiteBool, {1, 1, 1, c.kv_len});
  model.AddOutput(kTfLiteInt32, {1, 1, c.block_topk});
  model.AddOutput(c.type, {1, c.ratio, c.dim});
  model.AddOutput(c.type, {1, c.max_blocks, c.dim});
  model.Build("odml.qsa_indexer_update", fbb.GetBuffer());
  EXPECT_FALSE(model.TryDelegate(/*num_threads=*/1));
}

TEST(QsaDelegateKernelTest, CacheUpdateInt8LinearFp32AndFp16) {
  constexpr int kHeads = 2;
  constexpr int kCacheSize = 8;
  constexpr int kHeadDim = 4;
  constexpr int kUpdateTokens = 3;
  constexpr float kScaleK = 0.05f;
  constexpr float kScaleV = 0.1f;

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("kv_cache_batch_size", kHeads);
    fbb.Int("cache_size", kCacheSize);
    fbb.Int("head_size", kHeadDim);
    fbb.Bool("is_ring_buffer", false);
  });
  fbb.Finish();

  // Linear updates write every update token (regardless of params[1], the end
  // position of the valid tokens) into slot params[0] + t, dropping slots past
  // the end of the cache without shifting the start.
  for (const int token_offset : {2, 6}) {
    for (const TfLiteType src_type : {kTfLiteFloat32, kTfLiteFloat16}) {
      CompositeModel model;
      const int src_k =
          model.AddInput(src_type, {1, kHeads, kUpdateTokens, kHeadDim});
      const int src_v =
          model.AddInput(src_type, {1, kHeads, kUpdateTokens, kHeadDim});
      const int params = model.AddInput(kTfLiteInt32, {4});
      const int cache_k = model.AddQuantizedInput(
          kTfLiteInt8, {1, kHeads, kCacheSize, kHeadDim}, {kScaleK}, {0});
      const int cache_v = model.AddQuantizedInput(
          kTfLiteInt8, {1, kHeads, kHeadDim, kCacheSize}, {kScaleV}, {0});
      model.AddInput(kTfLiteInt32, {4});
      model.AddInput(kTfLiteInt32, {4});
      const int out_k = model.AddQuantizedOutput(
          kTfLiteInt8, {1, kHeads, kCacheSize, kHeadDim}, {kScaleK}, {0});
      const int out_v = model.AddQuantizedOutput(
          kTfLiteInt8, {1, kHeads, kHeadDim, kCacheSize}, {kScaleV}, {0});
      model.Build("odml.cache_update", fbb.GetBuffer());
      model.Delegate(/*num_threads=*/1);
      model.Allocate();

      std::vector<int8_t> init_k(kHeads * kCacheSize * kHeadDim, int8_t{11});
      std::vector<int8_t> init_v(kHeads * kHeadDim * kCacheSize, int8_t{-7});
      std::vector<float> k_vals(kHeads * kUpdateTokens * kHeadDim);
      std::vector<float> v_vals(kHeads * kUpdateTokens * kHeadDim);
      for (size_t i = 0; i < k_vals.size(); ++i) {
        k_vals[i] = Round(src_type, (static_cast<float>(i) - 10.0f) * 0.25f);
        v_vals[i] = Round(src_type, (static_cast<float>(i) - 12.0f) * 0.5f);
      }
      // Extreme values to verify clamping to [-128, 127].
      k_vals[0] = Round(src_type, 100.0f);
      k_vals[1] = Round(src_type, -100.0f);

      model.SetFloat(src_k, k_vals);
      model.SetFloat(src_v, v_vals);
      // params[1] (the end position) does not limit a linear write.
      model.SetInt32(params, {token_offset, token_offset + 1, 0, 0});
      model.SetInt8(cache_k, init_k);
      model.SetInt8(cache_v, init_v);
      model.Invoke();

      auto quant = [](float x, float scale) -> int8_t {
        return static_cast<int8_t>(
            std::roundf(std::clamp(x / scale, -128.0f, 127.0f)));
      };
      std::vector<int8_t> expected_k = init_k;
      std::vector<int8_t> expected_v = init_v;
      for (int h = 0; h < kHeads; ++h) {
        for (int t = 0; t < kUpdateTokens; ++t) {
          const int dst_t = token_offset + t;
          if (dst_t >= kCacheSize) {
            continue;
          }
          for (int d = 0; d < kHeadDim; ++d) {
            const int src_idx = (h * kUpdateTokens + t) * kHeadDim + d;
            expected_k[(h * kCacheSize + dst_t) * kHeadDim + d] =
                quant(k_vals[src_idx], kScaleK);
            expected_v[(h * kHeadDim + d) * kCacheSize + dst_t] =
                quant(v_vals[src_idx], kScaleV);
          }
        }
      }
      EXPECT_EQ(model.GetInt8(out_k), expected_k)
          << "token_offset=" << token_offset;
      EXPECT_EQ(model.GetInt8(out_v), expected_v)
          << "token_offset=" << token_offset;
    }
  }
}

// Regression test for a padded prefill chunk: `params[1]` (the end position of
// the valid tokens) is smaller than `params[0] + T`. The composite's
// decomposition is a `DYNAMIC_UPDATE_SLICE` that writes all `T` tokens, so the
// padded tokens must be written too; skipping them broke bit-exact parity with
// the decomposition (ai_edge_jax quantized_q_test, prefill case).
TEST(QsaDelegateKernelTest, CacheUpdateInt8LinearWritesPaddedPrefillTokens) {
  constexpr int kHeads = 2;
  constexpr int kCacheSize = 32;
  constexpr int kHeadDim = 4;
  constexpr int kUpdateTokens = 4;
  constexpr int kStart = 6;
  constexpr int kNumValid = 3;  // Token 3 (slot 9) is padding.
  constexpr float kScaleK = 0.0411f;
  constexpr float kScaleV = 0.0317f;

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("kv_cache_batch_size", kHeads);
    fbb.Int("cache_size", kCacheSize);
    fbb.Int("head_size", kHeadDim);
    fbb.Float("scale_k", kScaleK);
    fbb.Float("scale_v", kScaleV);
  });
  fbb.Finish();

  CompositeModel model;
  const int src_k =
      model.AddInput(kTfLiteFloat32, {1, kHeads, kUpdateTokens, kHeadDim});
  const int src_v =
      model.AddInput(kTfLiteFloat32, {1, kHeads, kUpdateTokens, kHeadDim});
  const int params = model.AddInput(kTfLiteInt32, {1, 1, 1, 7});
  const int cache_k = model.AddQuantizedInput(
      kTfLiteInt8, {1, kHeads, kCacheSize, kHeadDim}, {kScaleK}, {0});
  const int cache_v = model.AddQuantizedInput(
      kTfLiteInt8, {1, kHeads, kHeadDim, kCacheSize}, {kScaleV}, {0});
  model.AddInput(kTfLiteInt32, {4});
  model.AddInput(kTfLiteInt32, {4});
  const int out_k = model.AddQuantizedOutput(
      kTfLiteInt8, {1, kHeads, kCacheSize, kHeadDim}, {kScaleK}, {0});
  const int out_v = model.AddQuantizedOutput(
      kTfLiteInt8, {1, kHeads, kHeadDim, kCacheSize}, {kScaleV}, {0});
  model.Build("odml.cache_update", fbb.GetBuffer());
  model.Delegate(/*num_threads=*/1);
  model.Allocate();

  std::vector<int8_t> init_k(kHeads * kCacheSize * kHeadDim, int8_t{-20});
  std::vector<int8_t> init_v(kHeads * kHeadDim * kCacheSize, int8_t{20});
  std::vector<float> k_vals(kHeads * kUpdateTokens * kHeadDim);
  std::vector<float> v_vals(kHeads * kUpdateTokens * kHeadDim);
  for (size_t i = 0; i < k_vals.size(); ++i) {
    k_vals[i] = (static_cast<float>(i) - 15.0f) * 0.07f;
    v_vals[i] = (static_cast<float>(i) - 17.0f) * 0.05f;
  }
  model.SetFloat(src_k, k_vals);
  model.SetFloat(src_v, v_vals);
  // As built by `make_runtime_param_tensor(start, num_valid)`.
  constexpr int kEnd = kStart + kNumValid;
  model.SetInt32(params, {kStart, kEnd, kEnd, 0, 0, 0, 0});
  model.SetInt8(cache_k, init_k);
  model.SetInt8(cache_v, init_v);
  model.Invoke();

  auto quant = [](float x, float scale) -> int8_t {
    return static_cast<int8_t>(
        std::roundf(std::clamp(x / scale, -128.0f, 127.0f)));
  };
  std::vector<int8_t> expected_k = init_k;
  std::vector<int8_t> expected_v = init_v;
  for (int h = 0; h < kHeads; ++h) {
    for (int t = 0; t < kUpdateTokens; ++t) {
      const int dst_t = kStart + t;
      for (int d = 0; d < kHeadDim; ++d) {
        const int src_idx = (h * kUpdateTokens + t) * kHeadDim + d;
        expected_k[(h * kCacheSize + dst_t) * kHeadDim + d] =
            quant(k_vals[src_idx], kScaleK);
        expected_v[(h * kHeadDim + d) * kCacheSize + dst_t] =
            quant(v_vals[src_idx], kScaleV);
      }
    }
  }
  // The padded token's slot (kStart + kNumValid) must hold the new value.
  const std::vector<int8_t> got_k = model.GetInt8(out_k);
  const std::vector<int8_t> got_v = model.GetInt8(out_v);
  const int pad_slot = kStart + kNumValid;
  EXPECT_NE(got_k[pad_slot * kHeadDim], init_k[pad_slot * kHeadDim]);
  EXPECT_EQ(got_k, expected_k);
  EXPECT_EQ(got_v, expected_v);
}

// Quantization must divide by the scale like the TFLite `QUANTIZE` kernel:
// with scale 0.15f, 1.125f / 0.15f == 7.4999995f (rounds to 7) while
// 1.125f * (1.0f / 0.15f) == 7.5f (rounds to 8), and likewise for 1.875f
// (12 vs 13) and 4.125f (27 vs 28).
TEST(QsaDelegateKernelTest, CacheUpdateInt8QuantizeDividesByScale) {
  constexpr int kCacheSize = 4;
  constexpr int kHeadDim = 2;
  constexpr float kScale = 0.15f;

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("kv_cache_batch_size", 1);
    fbb.Int("cache_size", kCacheSize);
    fbb.Int("head_size", kHeadDim);
  });
  fbb.Finish();

  for (const TfLiteType src_type : {kTfLiteFloat32, kTfLiteFloat16}) {
    CompositeModel model;
    const int src_k = model.AddInput(src_type, {1, 1, 1, kHeadDim});
    const int src_v = model.AddInput(src_type, {1, 1, 1, kHeadDim});
    const int params = model.AddInput(kTfLiteInt32, {4});
    const int cache_k = model.AddQuantizedInput(
        kTfLiteInt8, {1, 1, kCacheSize, kHeadDim}, {kScale}, {0});
    const int cache_v = model.AddQuantizedInput(
        kTfLiteInt8, {1, 1, kHeadDim, kCacheSize}, {kScale}, {0});
    const int out_k = model.AddQuantizedOutput(
        kTfLiteInt8, {1, 1, kCacheSize, kHeadDim}, {kScale}, {0});
    const int out_v = model.AddQuantizedOutput(
        kTfLiteInt8, {1, 1, kHeadDim, kCacheSize}, {kScale}, {0});
    model.Build("odml.cache_update", fbb.GetBuffer());
    model.Delegate(/*num_threads=*/1);
    model.Allocate();

    // All values are exactly representable in float16.
    model.SetFloat(src_k, {1.125f, 1.875f});
    model.SetFloat(src_v, {4.125f, -1.125f});
    model.SetInt32(params, {1, 2, 0, 0});
    model.SetInt8(cache_k, std::vector<int8_t>(kCacheSize * kHeadDim, 0));
    model.SetInt8(cache_v, std::vector<int8_t>(kHeadDim * kCacheSize, 0));
    model.Invoke();

    // Token 0 goes to slot 1.
    EXPECT_EQ(model.GetInt8(out_k),
              (std::vector<int8_t>{0, 0, 7, 12, 0, 0, 0, 0}));
    EXPECT_EQ(model.GetInt8(out_v),
              (std::vector<int8_t>{0, 27, 0, 0, 0, -7, 0, 0}));
  }
}

TEST(QsaDelegateKernelTest, CacheUpdateInt8RingBufferWrapAround) {
  constexpr int kHeads = 1;
  constexpr int kCacheSize = 4;
  constexpr int kHeadDim = 2;
  constexpr int kUpdateTokens = 3;
  constexpr float kScale = 0.25f;

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("kv_cache_batch_size", kHeads);
    fbb.Int("cache_size", kCacheSize);
    fbb.Int("head_size", kHeadDim);
    fbb.Bool("is_ring_buffer", true);
  });
  fbb.Finish();

  CompositeModel model;
  const int src_k =
      model.AddInput(kTfLiteFloat32, {1, kHeads, kUpdateTokens, kHeadDim});
  const int src_v =
      model.AddInput(kTfLiteFloat32, {1, kHeads, kUpdateTokens, kHeadDim});
  const int params = model.AddInput(kTfLiteInt32, {4});
  const int cache_k = model.AddQuantizedInput(
      kTfLiteInt8, {1, kHeads, kCacheSize, kHeadDim}, {kScale}, {0});
  const int cache_v = model.AddQuantizedInput(
      kTfLiteInt8, {1, kHeads, kHeadDim, kCacheSize}, {kScale}, {0});
  const int out_k = model.AddQuantizedOutput(
      kTfLiteInt8, {1, kHeads, kCacheSize, kHeadDim}, {kScale}, {0});
  const int out_v = model.AddQuantizedOutput(
      kTfLiteInt8, {1, kHeads, kHeadDim, kCacheSize}, {kScale}, {0});
  model.Build("odml.cache_update", fbb.GetBuffer());
  model.Delegate(/*num_threads=*/1);
  model.Alias(cache_k, out_k);
  model.Alias(cache_v, out_v);
  model.Allocate();

  std::vector<int8_t> init_k(kCacheSize * kHeadDim, int8_t{99});
  std::vector<int8_t> init_v(kHeadDim * kCacheSize, int8_t{-99});
  // token_offset=3, update_length=2 => writes slots 3 and 0 (skips t=2).
  model.SetFloat(src_k, {1.0f, -1.0f, 2.0f, -2.0f, 3.0f, -3.0f});
  model.SetFloat(src_v, {0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f});
  model.SetInt32(params, {3, 5, 0, 2});
  model.SetInt8(cache_k, init_k);
  model.SetInt8(cache_v, init_v);
  model.Invoke();

  // out_k [4, 2]: slot 0=(8,-8), slot 1=(99,99), slot 2=(99,99), slot 3=(4,-4).
  EXPECT_EQ(model.GetInt8(out_k),
            (std::vector<int8_t>{8, -8, 99, 99, 99, 99, 4, -4}));
  // out_v [2, 4]: d=0 -> (6,-99,-99,2), d=1 -> (-6,-99,-99,-2).
  EXPECT_EQ(model.GetInt8(out_v),
            (std::vector<int8_t>{6, -99, -99, 2, -6, -99, -99, -2}));
}

TEST(QsaDelegateKernelTest, CacheUpdateFloatAndInvalidInt8NotDelegated) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("kv_cache_batch_size", 1);
    fbb.Int("cache_size", 4);
    fbb.Int("head_size", 2);
    fbb.Bool("is_ring_buffer", false);
  });
  fbb.Finish();

  // Float caches must NOT be delegated (left to decomposition).
  {
    CompositeModel model;
    model.AddInput(kTfLiteFloat16, {1, 1, 1, 2});
    model.AddInput(kTfLiteFloat16, {1, 1, 1, 2});
    model.AddInput(kTfLiteInt32, {4});
    model.AddInput(kTfLiteFloat16, {1, 1, 4, 2});
    model.AddInput(kTfLiteFloat16, {1, 1, 2, 4});
    model.AddOutput(kTfLiteFloat16, {1, 1, 4, 2});
    model.AddOutput(kTfLiteFloat16, {1, 1, 2, 4});
    model.Build("odml.cache_update", fbb.GetBuffer());
    EXPECT_FALSE(model.TryDelegate(/*num_threads=*/1));
  }

  // Mismatched cache/output INT8 scales must be rejected.
  {
    CompositeModel model;
    model.AddInput(kTfLiteFloat16, {1, 1, 1, 2});
    model.AddInput(kTfLiteFloat16, {1, 1, 1, 2});
    model.AddInput(kTfLiteInt32, {4});
    model.AddQuantizedInput(kTfLiteInt8, {1, 1, 4, 2}, {0.1f}, {0});
    model.AddQuantizedInput(kTfLiteInt8, {1, 1, 2, 4}, {0.1f}, {0});
    model.AddQuantizedOutput(kTfLiteInt8, {1, 1, 4, 2}, {0.2f}, {0});
    model.AddQuantizedOutput(kTfLiteInt8, {1, 1, 2, 4}, {0.1f}, {0});
    model.Build("odml.cache_update", fbb.GetBuffer());
    EXPECT_FALSE(model.TryDelegate(/*num_threads=*/1));
  }

  // Non-zero zero_point must be rejected.
  {
    CompositeModel model;
    model.AddInput(kTfLiteFloat16, {1, 1, 1, 2});
    model.AddInput(kTfLiteFloat16, {1, 1, 1, 2});
    model.AddInput(kTfLiteInt32, {4});
    model.AddQuantizedInput(kTfLiteInt8, {1, 1, 4, 2}, {0.1f}, {1});
    model.AddQuantizedInput(kTfLiteInt8, {1, 1, 2, 4}, {0.1f}, {0});
    model.AddQuantizedOutput(kTfLiteInt8, {1, 1, 4, 2}, {0.1f}, {1});
    model.AddQuantizedOutput(kTfLiteInt8, {1, 1, 2, 4}, {0.1f}, {0});
    model.Build("odml.cache_update", fbb.GetBuffer());
    EXPECT_FALSE(model.TryDelegate(/*num_threads=*/1));
  }

  // Subnormal scale whose reciprocal overflows to +inf must be rejected.
  {
    const float subnormal = std::numeric_limits<float>::denorm_min();
    CompositeModel model;
    model.AddInput(kTfLiteFloat32, {1, 1, 1, 2});
    model.AddInput(kTfLiteFloat32, {1, 1, 1, 2});
    model.AddInput(kTfLiteInt32, {4});
    model.AddQuantizedInput(kTfLiteInt8, {1, 1, 4, 2}, {subnormal}, {0});
    model.AddQuantizedInput(kTfLiteInt8, {1, 1, 2, 4}, {0.1f}, {0});
    model.AddQuantizedOutput(kTfLiteInt8, {1, 1, 4, 2}, {subnormal}, {0});
    model.AddQuantizedOutput(kTfLiteInt8, {1, 1, 2, 4}, {0.1f}, {0});
    model.Build("odml.cache_update", fbb.GetBuffer());
    EXPECT_FALSE(model.TryDelegate(/*num_threads=*/1));
  }

  // Optional flexbuffer scale_k mismatching tensor scale must be rejected.
  {
    flexbuffers::Builder bad_scale_fbb;
    bad_scale_fbb.Map([&]() {
      bad_scale_fbb.Int("kv_cache_batch_size", 1);
      bad_scale_fbb.Int("cache_size", 4);
      bad_scale_fbb.Int("head_size", 2);
      bad_scale_fbb.Bool("is_ring_buffer", false);
      bad_scale_fbb.Float("scale_k", 0.25f);
    });
    bad_scale_fbb.Finish();
    CompositeModel model;
    model.AddInput(kTfLiteFloat32, {1, 1, 1, 2});
    model.AddInput(kTfLiteFloat32, {1, 1, 1, 2});
    model.AddInput(kTfLiteInt32, {4});
    model.AddQuantizedInput(kTfLiteInt8, {1, 1, 4, 2}, {0.1f}, {0});
    model.AddQuantizedInput(kTfLiteInt8, {1, 1, 2, 4}, {0.1f}, {0});
    model.AddQuantizedOutput(kTfLiteInt8, {1, 1, 4, 2}, {0.1f}, {0});
    model.AddQuantizedOutput(kTfLiteInt8, {1, 1, 2, 4}, {0.1f}, {0});
    model.Build("odml.cache_update", bad_scale_fbb.GetBuffer());
    EXPECT_FALSE(model.TryDelegate(/*num_threads=*/1));
  }
}

TEST(QsaDelegateKernelTest, CacheUpdateInt8UpdateTsIdx3BroadcastAndNonFinite) {
  constexpr int kCacheHeads = 2;
  constexpr int kSrcHeads = 1;  // Broadcast to all cache heads.
  constexpr int kCacheSize = 4;
  constexpr int kHeadDim = 3;
  constexpr int kUpdateTokens = 2;
  constexpr float kScale = 0.5f;

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("kv_cache_batch_size", kCacheHeads);
    fbb.Int("cache_size", kCacheSize);
    fbb.Int("head_size", kHeadDim);
    fbb.Bool("is_ring_buffer", false);
    fbb.Int("k_cache_ts_idx", 2);
    fbb.Int("v_cache_ts_idx", 3);
    fbb.Int("k_update_ts_idx", 3);
    fbb.Int("v_update_ts_idx", 3);
    fbb.Float("scale_k", kScale);
    fbb.Float("scale_v", kScale);
  });
  fbb.Finish();

  CompositeModel model;
  // Both updates have ts_idx=3: [1, 1, D=3, T=2].
  const int src_k =
      model.AddInput(kTfLiteFloat32, {1, kSrcHeads, kHeadDim, kUpdateTokens});
  const int src_v =
      model.AddInput(kTfLiteFloat32, {1, kSrcHeads, kHeadDim, kUpdateTokens});
  const int params = model.AddInput(kTfLiteInt32, {4});
  const int cache_k = model.AddQuantizedInput(
      kTfLiteInt8, {1, kCacheHeads, kCacheSize, kHeadDim}, {kScale}, {0});
  const int cache_v = model.AddQuantizedInput(
      kTfLiteInt8, {1, kCacheHeads, kHeadDim, kCacheSize}, {kScale}, {0});
  const int out_k = model.AddQuantizedOutput(
      kTfLiteInt8, {1, kCacheHeads, kCacheSize, kHeadDim}, {kScale}, {0});
  const int out_v = model.AddQuantizedOutput(
      kTfLiteInt8, {1, kCacheHeads, kHeadDim, kCacheSize}, {kScale}, {0});
  model.Build("odml.cache_update", fbb.GetBuffer());
  model.Delegate(/*num_threads=*/1);
  model.Allocate();

  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const float inf_val = std::numeric_limits<float>::infinity();
  // [D=3, T=2]: d=0 -> (nan, 1.0), d=1 -> (+inf, -1.0), d=2 -> (-inf, 2.0).
  model.SetFloat(src_k, {nan_val, 1.0f, inf_val, -1.0f, -inf_val, 2.0f});
  model.SetFloat(src_v, {1.0f, nan_val, -1.0f, inf_val, 2.0f, -inf_val});
  model.SetInt32(params, {1, 3, 0, 0});
  model.SetInt8(cache_k, std::vector<int8_t>(
                             kCacheHeads * kCacheSize * kHeadDim, int8_t{5}));
  model.SetInt8(cache_v, std::vector<int8_t>(
                             kCacheHeads * kHeadDim * kCacheSize, int8_t{-5}));
  model.Invoke();

  // For each head h in {0, 1}, out_k[h] [S=4, D=3]:
  //   t=0: (5, 5, 5), t=1: (0, 127, -128), t=2: (2, -2, 4), t=3: (5, 5, 5).
  const std::vector<int8_t> head_k = {
      5, 5, 5, 0, 127, -128, 2, -2, 4, 5, 5, 5,
  };
  std::vector<int8_t> expected_k;
  expected_k.insert(expected_k.end(), head_k.begin(), head_k.end());
  expected_k.insert(expected_k.end(), head_k.begin(), head_k.end());
  EXPECT_EQ(model.GetInt8(out_k), expected_k);

  // For each head h in {0, 1}, out_v[h] [D=3, S=4]:
  //   d=0: (-5, 2, 0, -5), d=1: (-5, -2, 127, -5), d=2: (-5, 4, -128, -5).
  const std::vector<int8_t> head_v = {
      -5, 2, 0, -5, -5, -2, 127, -5, -5, 4, -128, -5,
  };
  std::vector<int8_t> expected_v;
  expected_v.insert(expected_v.end(), head_v.begin(), head_v.end());
  expected_v.insert(expected_v.end(), head_v.begin(), head_v.end());
  EXPECT_EQ(model.GetInt8(out_v), expected_v);
}

std::vector<bool> RawMaskToBool(const std::vector<uint8_t>& raw) {
  std::vector<bool> vis(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    vis[i] = raw[i] != 0;
  }
  return vis;
}

struct SparseSdpaBoolMaskRunner {
  SdpaConfig cfg;
  float scale;
  CompositeModel model;
  int topk_id = -1;
  int mask_id = -1;
  int out_id = -1;
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;

  SparseSdpaBoolMaskRunner(const SdpaConfig& c, std::mt19937& rng)
      : cfg(c),
        scale(1.0f / std::sqrt(static_cast<float>(c.head_dim))),
        q(RandomValues(rng, Product({1, c.num_q_heads, c.seq_len, c.head_dim}),
                       c.type)),
        k(RandomValues(rng, Product({1, c.num_kv_heads, c.kv_len, c.head_dim}),
                       c.type)),
        v(RandomValues(rng, Product({1, c.num_kv_heads, c.head_dim, c.kv_len}),
                       c.type)) {
    const int q_id =
        model.AddInput(c.type, {1, c.num_q_heads, c.seq_len, c.head_dim});
    const int k_id =
        model.AddInput(c.type, {1, c.num_kv_heads, c.kv_len, c.head_dim});
    const int v_id =
        model.AddInput(c.type, {1, c.num_kv_heads, c.head_dim, c.kv_len});
    topk_id = model.AddInput(kTfLiteInt32, {1, c.seq_len, c.block_topk});
    mask_id = model.AddInput(kTfLiteBool, {1, 1, c.seq_len, c.kv_len});
    out_id = model.AddOutput(c.type, {1, c.seq_len, c.num_q_heads, c.head_dim});
    model.Build("odml.sparse_sdpa_transposed", SdpaAttributes(c, scale));
    model.Delegate(c.num_threads);
    model.Allocate();
    model.SetFloat(q_id, q);
    model.SetFloat(k_id, k);
    model.SetFloat(v_id, v);
  }

  void Verify(const std::vector<int32_t>& topk, const std::vector<bool>& vis,
              const std::vector<uint8_t>* raw = nullptr,
              const std::string& label = "") {
    model.SetInt32(topk_id, topk);
    if (raw != nullptr) {
      model.SetRawBoolBytes(mask_id, *raw);
    } else {
      model.SetBool(mask_id, vis);
    }
    model.Invoke();
    const std::vector<float> expected =
        ReferenceSparseSdpa(cfg, scale, q, k, v, topk, vis);
    const std::vector<float> actual = model.GetFloat(out_id);
    ASSERT_EQ(actual.size(), expected.size()) << label;
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(actual[i], expected[i],
                  1e-5f * std::max(1.0f, std::fabs(expected[i])))
          << label << " at " << i;
    }
  }
};

struct IndexerBoolMaskRunner {
  IndexerConfig cfg;
  float scale;
  CompositeModel model;
  int pos_id = -1;
  int mask_id = -1;
  int topk_id = -1;
  std::vector<float> q;
  std::vector<float> k_new;
  std::vector<float> ring;
  std::vector<float> pool;
  std::vector<float> weight;
  std::vector<float> cos;
  std::vector<float> sin;

  IndexerBoolMaskRunner(const IndexerConfig& c, std::mt19937& rng)
      : cfg(c),
        scale(1.0f / std::sqrt(static_cast<float>(c.dim))),
        q(RandomValues(rng, Product({c.batch, c.seq_len, c.num_heads, c.dim}),
                       c.type)),
        k_new(RandomValues(rng, Product({c.batch, c.seq_len, c.dim}), c.type)),
        ring(RandomValues(rng, Product({c.batch, c.ratio, c.dim}), c.type)),
        pool(
            RandomValues(rng, Product({c.batch, c.max_blocks, c.dim}), c.type)),
        weight(RandomValues(rng, c.dim, kTfLiteFloat32, 0.5f, 1.5f)),
        cos(static_cast<size_t>(c.max_blocks) * c.rotary_dim, 1.0f),
        sin(cos.size(), 0.0f) {
    const int q_id =
        model.AddInput(c.type, {c.batch, c.seq_len, c.num_heads, c.dim});
    const int k_id = model.AddInput(c.type, {c.batch, c.seq_len, c.dim});
    const int ring_id = model.AddInput(c.type, {c.batch, c.ratio, c.dim});
    const int pool_id = model.AddInput(c.type, {c.batch, c.max_blocks, c.dim});
    const int w_id = model.AddInput(kTfLiteFloat32, {c.dim});
    const int cos_id =
        model.AddInput(kTfLiteFloat32, {1, c.max_blocks, c.rotary_dim});
    const int sin_id =
        model.AddInput(kTfLiteFloat32, {1, c.max_blocks, c.rotary_dim});
    pos_id = model.AddInput(kTfLiteInt32, {1});
    mask_id = model.AddInput(kTfLiteBool, {c.batch, 1, c.seq_len, c.kv_len});
    topk_id = model.AddOutput(kTfLiteInt32, {c.batch, c.seq_len, c.block_topk});
    model.AddOutput(c.type, {c.batch, c.ratio, c.dim});
    model.AddOutput(c.type, {c.batch, c.max_blocks, c.dim});
    model.Build("odml.qsa_indexer_update", IndexerAttributes(c, scale));
    model.Delegate(c.num_threads);
    model.Allocate();
    model.SetFloat(q_id, q);
    model.SetFloat(k_id, k_new);
    model.SetFloat(ring_id, ring);
    model.SetFloat(pool_id, pool);
    model.SetFloat(w_id, weight);
    model.SetFloat(cos_id, cos);
    model.SetFloat(sin_id, sin);
  }

  void Verify(int pos0, const std::vector<bool>& vis,
              const std::vector<uint8_t>* raw = nullptr,
              const std::string& label = "") {
    cfg.pos0 = pos0;
    model.SetInt32(pos_id, {pos0});
    if (raw != nullptr) {
      model.SetRawBoolBytes(mask_id, *raw);
    } else {
      model.SetBool(mask_id, vis);
    }
    model.Invoke();
    auto slice = [this](const auto& v, int b) {
      const size_t n = v.size() / cfg.batch;
      return std::decay_t<decltype(v)>(v.begin() + b * n,
                                       v.begin() + (b + 1) * n);
    };
    std::vector<int32_t> expected;
    for (int b = 0; b < cfg.batch; ++b) {
      const IndexerResult r = ReferenceIndexer(
          cfg, scale, slice(q, b), slice(k_new, b), slice(ring, b),
          slice(pool, b), weight, cos, sin, slice(vis, b));
      expected.insert(expected.end(), r.topk.begin(), r.topk.end());
    }
    EXPECT_EQ(model.GetInt32(topk_id), expected) << label;
  }
};

TEST(QsaDelegateKernelTest, NonCanonicalBoolMaskBytesAndSparseTrailingBlocks) {
  constexpr int kRatio = 4;
  constexpr int kMaxBlocks = 80;  // > 64 blocks (320 bytes).
  auto build_raw_mask = [](int seq_len, int kv_len) {
    std::vector<uint8_t> raw(static_cast<size_t>(seq_len) * kv_len, 0);
    const uint8_t truthy[] = {0x01, 0x02, 0x80, 0xFF};
    for (int s = 0; s < seq_len; ++s) {
      uint8_t* row = raw.data() + static_cast<size_t>(s) * kv_len;
      // [0, 64): all 0xFF; [64, 128): all 0x02; [128, 192): mixed partial/full;
      // [192, 256): all 0x00; [256, 320): sparse trailing blocks past zero run.
      std::fill(row, row + 64, 0xFF);
      std::fill(row + 64, row + 128, 0x02);
      for (int t = 128; t < 192; ++t) {
        row[t] = ((t + s) % 3 != 0) ? truthy[(t + s) % 4] : 0x00;
      }
      // Block 70 ([280, 284)) complete with mixed non-canonical truthy bytes.
      for (int r = 0; r < 4; ++r) {
        row[70 * 4 + r] = truthy[(r + 1) % 4];
      }
      // Block 78 ([312, 316)) partial with even truthy bytes.
      row[78 * 4 + 1] = 0x02;
      row[78 * 4 + 3] = 0x80;
      if (kv_len > 321) {
        row[321] = 0x02;
      }
    }
    return raw;
  };

  std::mt19937 rng(2026);
  // SparseSdpa (prefill row mode).
  {
    SdpaConfig c;
    c.type = kTfLiteFloat32;
    c.num_q_heads = 4;
    c.num_kv_heads = 2;
    c.seq_len = 4;
    c.head_dim = 16;
    c.kv_len = kMaxBlocks * kRatio + 2;
    c.ratio = kRatio;
    c.block_topk = 6;
    c.num_threads = 2;
    const std::vector<uint8_t> raw = build_raw_mask(c.seq_len, c.kv_len);
    const std::vector<int32_t> topk = {
        0, 16, 31, 70, 50, -1, 1, 17, 30, 70, 55, -1,
        2, 18, 29, 70, 60, -1, 3, 19, 28, 70, 78, -1,
    };
    SparseSdpaBoolMaskRunner(c, rng).Verify(topk, RawMaskToBool(raw), &raw);
  }

  // IndexerUpdate (decode and prefill).
  for (const int seq_len : {1, 4}) {
    IndexerConfig c;
    c.type = kTfLiteFloat16;
    c.seq_len = seq_len;
    c.num_heads = 4;
    c.dim = 16;
    c.ratio = kRatio;
    c.max_blocks = kMaxBlocks;
    c.kv_len = kMaxBlocks * kRatio;
    c.rotary_dim = 8;
    c.block_topk = 8;
    c.pos0 = 10;
    c.num_threads = 4;
    const std::vector<uint8_t> raw = build_raw_mask(c.seq_len, c.kv_len);
    IndexerBoolMaskRunner(c, rng).Verify(c.pos0, RawMaskToBool(raw), &raw,
                                         "seq_len=" + std::to_string(seq_len));
  }
}

TEST(QsaDelegateKernelTest, SparseSdpaSelectedClearingAcrossRowsAndInvokes) {
  for (const int seq_len : {1, 8}) {
    SdpaConfig c;
    c.type = kTfLiteFloat32;
    c.num_q_heads = 4;
    c.num_kv_heads = 2;
    c.seq_len = seq_len;
    c.head_dim = 16;
    c.kv_len = 280;  // 70 blocks.
    c.ratio = 4;
    c.block_topk = 6;
    c.num_threads = seq_len == 1 ? 4 : 2;  // Covers split mode and row mode.
    const int max_blocks = c.kv_len / c.ratio;
    std::mt19937 rng(3030 + seq_len);
    SparseSdpaBoolMaskRunner runner(c, rng);
    auto label = [seq_len](int step) {
      return "seq_len=" + std::to_string(seq_len) +
             " step=" + std::to_string(step);
    };

    // Step 0: full visibility with duplicates, out-of-range indices, and an
    // empty row (when seq_len > 1).
    std::vector<bool> vis_full(static_cast<size_t>(seq_len) * c.kv_len, true);
    if (seq_len > 1) {
      std::fill(vis_full.begin() + 2 * c.kv_len,
                vis_full.begin() + 3 * c.kv_len, false);
    }
    std::vector<int32_t> topk0(static_cast<size_t>(seq_len) * c.block_topk);
    for (int s = 0; s < seq_len; ++s) {
      const int base = s * c.block_topk;
      topk0[base + 0] = (s * 3) % max_blocks;
      topk0[base + 1] = topk0[base + 0];  // Duplicate.
      topk0[base + 2] = (s * 3 + 17) % max_blocks;
      topk0[base + 3] = -5;          // Negative out-of-range.
      topk0[base + 4] = max_blocks;  // Upper boundary out-of-range.
      topk0[base + 5] = 999999;      // Large out-of-range.
    }
    runner.Verify(topk0, vis_full, /*raw=*/nullptr, label(0));

    // Step 1: disjoint top-k indices on an all-visible mask to catch any
    // uncleared `selected[]` entries from step 0 or prior rows.
    std::fill(vis_full.begin(), vis_full.end(), true);
    std::vector<int32_t> topk1(static_cast<size_t>(seq_len) * c.block_topk, -1);
    for (int s = 0; s < seq_len; ++s) {
      topk1[s * c.block_topk + 0] = 60 + (s % 10);
    }
    runner.Verify(topk1, vis_full, /*raw=*/nullptr, label(1));

    // Step 2: all-empty mask with valid top-k indices (must still clear).
    const std::vector<bool> vis_empty(static_cast<size_t>(seq_len) * c.kv_len,
                                      false);
    runner.Verify(topk0, vis_empty, /*raw=*/nullptr, label(2));

    // Step 3: all-visible mask with all -1 top-k (must produce exact zeros).
    const std::vector<int32_t> topk_none(
        static_cast<size_t>(seq_len) * c.block_topk, -1);
    runner.Verify(topk_none, vis_full, /*raw=*/nullptr, label(3));
  }
}

TEST(QsaDelegateKernelTest, IndexerActiveOnlyFloatPoolAcrossInvokes) {
  for (const TfLiteType type : {kTfLiteFloat16, kTfLiteFloat32}) {
    IndexerConfig c;
    c.batch = 2;
    c.type = type;
    c.seq_len = 4;
    c.num_heads = 4;
    c.dim = 16;
    c.ratio = 4;
    c.max_blocks = 256;
    c.kv_len = 1024;
    c.rotary_dim = 8;
    c.block_topk = 8;
    c.num_threads = 4;
    std::mt19937 rng(4040 + (type == kTfLiteFloat16 ? 1 : 2));
    IndexerBoolMaskRunner runner(c, rng);

    auto verify = [&](int pos0, const std::vector<bool>& vis0,
                      const std::vector<bool>& vis1, const char* label) {
      std::vector<bool> vis_all = vis0;
      vis_all.insert(vis_all.end(), vis1.begin(), vis1.end());
      runner.Verify(pos0, vis_all, /*raw=*/nullptr, label);
    };

    const size_t row_elems = static_cast<size_t>(c.seq_len) * c.kv_len;
    const std::vector<bool> empty(row_elems, false);
    // 1) Zero active blocks.
    verify(0, empty, empty, "zero_initial");
    // 2) Growing prefix (active_blocks = 5 -> 101).
    const std::vector<bool> small =
        CausalMask(c.seq_len, c.kv_len, 15, c.seq_len);
    verify(15, small, small, "grow_small");
    const std::vector<bool> medium =
        CausalMask(c.seq_len, c.kv_len, 399, c.seq_len);
    verify(399, medium, medium, "grow_medium");
    // 3) Shrinking prefix (active_blocks = 3, reusing `row_runs_`).
    const std::vector<bool> tiny =
        CausalMask(c.seq_len, c.kv_len, 7, c.seq_len);
    verify(7, tiny, tiny, "shrink_tiny");
    // 4) High non-contiguous visible blocks differing across batch entries
    //    (pos0=0 diagonal stays false on both batches so pool update matches).
    std::vector<bool> sparse0(row_elems, false);
    std::vector<bool> sparse1(row_elems, false);
    for (int s = 0; s < c.seq_len; ++s) {
      for (int r = 0; r < c.ratio; ++r) {
        sparse0[s * c.kv_len + 1 * c.ratio + r] = true;
        for (int blk : {2, 127, 255}) {
          sparse1[s * c.kv_len + blk * c.ratio + r] = true;
        }
      }
    }
    verify(0, sparse0, sparse1, "high_non_contiguous");
    // 5) Back to zero active blocks.
    verify(0, empty, empty, "zero_final");
  }
}

TEST(QsaDelegateKernelTest, BoolMaskScanNonFourCompressRatios) {
  struct Case {
    int ratio;
    int max_blocks;
  };
  constexpr Case kCases[] = {{1, 200}, {3, 75}, {8, 30}, {65, 4}};
  constexpr int kSeqLen = 4;
  std::mt19937 rng(5050);

  for (const Case& tc : kCases) {
    const int ratio = tc.ratio;
    const int max_blocks = tc.max_blocks;
    const int kv_len = max_blocks * ratio + 2;
    std::vector<uint8_t> raw(static_cast<size_t>(kSeqLen) * kv_len, 0);
    std::vector<int32_t> selected_blocks;

    auto fill_mixed_complete = [&](uint8_t* row, int blk) {
      for (int r = 0; r < ratio; ++r) {
        row[blk * ratio + r] = (r % 2 == 0) ? 0x02 : 0xFF;
      }
    };

    if (ratio <= 64) {
      // Chunk 0 ([0, 64)) is all-zero; chunk 1 is mixed (for ratio=3, block 21
      // [63, 66) straddles byte 64 and is partial); chunk 2 is a 64-byte all-
      // 0x01 run (for ratio=3, [126, 190) completes blocks 42..62 while leaving
      // straddling block 63 [189, 192) partial); tail ends with a full block.
      const int bpc = 64 / ratio;
      const int full_blk1 = bpc + 1;
      const int ones_start = 2 * bpc * ratio;
      for (int s = 0; s < kSeqLen; ++s) {
        uint8_t* row = raw.data() + static_cast<size_t>(s) * kv_len;
        row[64] = 0x02;
        fill_mixed_complete(row, full_blk1);
        std::fill(row + ones_start, row + ones_start + 64, 0x01);
        fill_mixed_complete(row, max_blocks - 1);
        row[kv_len - 1] = 0x80;
      }
      selected_blocks = {full_blk1, 2 * bpc, 3 * bpc - 1, max_blocks - 1};
    } else {
      // Tail-only path (ratio > 64): empty, partial, all-0x01, mixed complete.
      for (int s = 0; s < kSeqLen; ++s) {
        uint8_t* row = raw.data() + static_cast<size_t>(s) * kv_len;
        row[ratio] = 0x02;
        std::fill(row + 2 * ratio, row + 3 * ratio, 0x01);
        fill_mixed_complete(row, max_blocks - 1);
        row[kv_len - 1] = 0x80;
      }
      selected_blocks = {2, max_blocks - 1, -1, -1};
    }

    const std::vector<bool> vis = RawMaskToBool(raw);
    const std::string label = "ratio=" + std::to_string(ratio);

    SdpaConfig sc;
    sc.type = kTfLiteFloat32;
    sc.num_q_heads = 4;
    sc.num_kv_heads = 2;
    sc.seq_len = kSeqLen;
    sc.head_dim = 16;
    sc.kv_len = kv_len;
    sc.ratio = ratio;
    sc.block_topk = 4;
    sc.num_threads = 2;
    std::vector<int32_t> topk;
    for (int s = 0; s < kSeqLen; ++s) {
      topk.insert(topk.end(), selected_blocks.begin(), selected_blocks.end());
    }
    SparseSdpaBoolMaskRunner(sc, rng).Verify(topk, vis, &raw, label);

    IndexerConfig ic;
    ic.type = kTfLiteFloat16;
    ic.seq_len = kSeqLen;
    ic.num_heads = 4;
    ic.dim = 16;
    ic.ratio = ratio;
    ic.max_blocks = max_blocks;
    ic.kv_len = kv_len;
    ic.rotary_dim = 8;
    ic.block_topk = 6;
    ic.pos0 = 0;
    ic.num_threads = 4;
    IndexerBoolMaskRunner(ic, rng).Verify(ic.pos0, vis, &raw, label);
  }
}

}  // namespace
}  // namespace xnnpack
}  // namespace tflite
