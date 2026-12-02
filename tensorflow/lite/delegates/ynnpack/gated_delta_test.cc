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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/delegates/ynnpack/gated_delta_model.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
namespace ynnpack {
namespace {

constexpr float kMaxAbsTol = 1e-4f;

float OutputAbsTol(TensorType io_type) {
  switch (io_type) {
    case TensorType_FLOAT16:
      return 2e-3f;
    case TensorType_BFLOAT16:
      return 1e-2f;
    default:
      return kMaxAbsTol;
  }
}

float OutputRelTol(TensorType io_type) {
  switch (io_type) {
    case TensorType_FLOAT16:
      return 2e-3f;
    case TensorType_BFLOAT16:
      return 2e-2f;
    default:
      return 0.0f;
  }
}

// Shared exact float64 recurrent core for both `gated_delta_update` (`float`
// I/O) and `odml.gated_delta_block` (`double` intermediates):
//   q, k:    [B, H_k, T, D_k]
//   v, out:  [B, H_v, T, D_v]
//   beta, g: [B, H_v, T]
//   state:   [B, H_v, D_k, D_v]
//   valid_mask (optional): [B, T] (false -> state-invariant skip, out = 0)
//
// The recurrence accumulates in `double` on purpose: an FP32 token-by-token
// reference accumulates its own sequential rounding drift (especially over
// 1024 steps or with correlated keys), so comparing the FP32 Chunked WY
// lowering against it would mix reference error into the measured lowering
// error.
template <typename InT, typename OutT>
void RunReferenceGatedDeltaCore(
    const GatedDeltaShape& shape, const std::vector<InT>& q,
    const std::vector<InT>& k, const std::vector<InT>& v,
    const std::vector<InT>& beta, const std::vector<InT>& g,
    const std::vector<float>& state_in, const std::vector<bool>* valid_mask,
    std::vector<OutT>& out, std::vector<float>& state_out) {
  const int B = shape.b;
  const int H_k = shape.h_k;
  const int H_v = shape.h_v;
  const int T = shape.t;
  const int D_k = shape.d_k;
  const int D_v = shape.d_v;
  const int g_ratio = H_v / H_k;

  out.assign(static_cast<size_t>(B) * H_v * T * D_v, static_cast<OutT>(0));
  state_out.assign(static_cast<size_t>(B) * H_v * D_k * D_v, 0.0f);

  std::vector<double> S(static_cast<size_t>(D_k) * D_v);
  std::vector<double> kv_mem(D_v);
  std::vector<double> delta(D_v);

  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < H_v; ++h) {
      const int hk = h / g_ratio;
      const size_t s_base = (static_cast<size_t>(b) * H_v + h) * D_k * D_v;
      for (size_t idx = 0; idx < S.size(); ++idx) {
        S[idx] = static_cast<double>(state_in[s_base + idx]);
      }

      for (int t = 0; t < T; ++t) {
        if (valid_mask != nullptr &&
            !(*valid_mask)[static_cast<size_t>(b) * T + t]) {
          continue;
        }
        const size_t gate_idx = (static_cast<size_t>(b) * H_v + h) * T + t;
        const double g_val = std::min(static_cast<double>(g[gate_idx]), 0.0);
        const double beta_val =
            std::max(static_cast<double>(beta[gate_idx]), 0.0);
        const double decay = std::exp(g_val);

        for (double& s_val : S) {
          s_val *= decay;
        }

        const size_t qk_base =
            ((static_cast<size_t>(b) * H_k + hk) * T + t) * D_k;
        const size_t v_base =
            ((static_cast<size_t>(b) * H_v + h) * T + t) * D_v;

        std::fill(kv_mem.begin(), kv_mem.end(), 0.0);
        for (int i = 0; i < D_k; ++i) {
          const double ki = static_cast<double>(k[qk_base + i]);
          const double* s_row = S.data() + static_cast<size_t>(i) * D_v;
          for (int j = 0; j < D_v; ++j) {
            kv_mem[j] += ki * s_row[j];
          }
        }

        for (int j = 0; j < D_v; ++j) {
          delta[j] =
              (static_cast<double>(v[v_base + j]) - kv_mem[j]) * beta_val;
        }

        for (int i = 0; i < D_k; ++i) {
          const double ki = static_cast<double>(k[qk_base + i]);
          double* s_row = S.data() + static_cast<size_t>(i) * D_v;
          for (int j = 0; j < D_v; ++j) {
            s_row[j] += ki * delta[j];
          }
        }

        for (int j = 0; j < D_v; ++j) {
          double acc = 0.0;
          for (int i = 0; i < D_k; ++i) {
            acc += static_cast<double>(q[qk_base + i]) *
                   S[static_cast<size_t>(i) * D_v + j];
          }
          out[v_base + j] = static_cast<OutT>(acc);
        }
      }

      for (size_t idx = 0; idx < S.size(); ++idx) {
        state_out[s_base + idx] = static_cast<float>(S[idx]);
      }
    }
  }
}

void RunReferenceGatedDeltaUpdate(const GatedDeltaShape& shape,
                                  const GatedDeltaUpdateInputs& inputs,
                                  const std::vector<int32_t>* valid_len,
                                  std::vector<float>& out,
                                  std::vector<float>& state_out) {
  std::vector<bool> valid_mask;
  if (valid_len != nullptr) {
    valid_mask.assign(static_cast<size_t>(shape.b) * shape.t, false);
    for (int b = 0; b < shape.b; ++b) {
      const int eff_len = std::clamp((*valid_len)[b], 0, shape.t);
      for (int t = 0; t < eff_len; ++t) {
        valid_mask[static_cast<size_t>(b) * shape.t + t] = true;
      }
    }
  }
  RunReferenceGatedDeltaCore<float, float>(
      shape, inputs.q, inputs.k, inputs.v, inputs.beta, inputs.g, inputs.state,
      valid_len != nullptr ? &valid_mask : nullptr, out, state_out);
}

void RunReferenceGatedDeltaBlock(const GatedDeltaShape& shape, double eps,
                                 double norm_eps, bool use_sigmoid_gate,
                                 const GatedDeltaBlockInputs& inputs,
                                 const std::vector<float>* valid_mask,
                                 std::vector<float>& out,
                                 std::vector<float>& state_out) {
  const int B = shape.b;
  const int H_k = shape.h_k;
  const int H_v = shape.h_v;
  const int T = shape.t;
  const int D_k = shape.d_k;
  const int D_v = shape.d_v;
  const int key_dim = shape.key_dim();
  const int value_dim = shape.value_dim();
  const int conv_dim = shape.conv_dim();
  const int zba_dim = shape.zba_dim();
  const double q_scale = 1.0 / std::sqrt(static_cast<double>(D_k));

  std::vector<bool> mask_bool;
  if (valid_mask != nullptr) {
    mask_bool.resize(static_cast<size_t>(B) * T);
    for (size_t i = 0; i < mask_bool.size(); ++i) {
      mask_bool[i] = ((*valid_mask)[i] != 0.0f);
    }
  }

  std::vector<double> q_bhtd(static_cast<size_t>(B) * H_k * T * D_k, 0.0);
  std::vector<double> k_bhtd(static_cast<size_t>(B) * H_k * T * D_k, 0.0);
  std::vector<double> v_bhtd(static_cast<size_t>(B) * H_v * T * D_v, 0.0);
  std::vector<double> beta_bht(static_cast<size_t>(B) * H_v * T, 0.0);
  std::vector<double> g_bht(static_cast<size_t>(B) * H_v * T, 0.0);

  for (int b = 0; b < B; ++b) {
    for (int t = 0; t < T; ++t) {
      if (valid_mask != nullptr && !mask_bool[static_cast<size_t>(b) * T + t]) {
        continue;
      }
      const size_t c_base = (static_cast<size_t>(b) * T + t) * conv_dim;
      const size_t z_base = (static_cast<size_t>(b) * T + t) * zba_dim;

      for (int hk = 0; hk < H_k; ++hk) {
        double q_sq = 0.0;
        double k_sq = 0.0;
        for (int d = 0; d < D_k; ++d) {
          const double qv =
              static_cast<double>(inputs.conv_out[c_base + hk * D_k + d]);
          const double kv = static_cast<double>(
              inputs.conv_out[c_base + key_dim + hk * D_k + d]);
          q_sq += qv * qv;
          k_sq += kv * kv;
        }
        const double q_inv = q_scale / std::sqrt(q_sq + eps);
        const double k_inv = 1.0 / std::sqrt(k_sq + eps);
        const size_t dst = ((static_cast<size_t>(b) * H_k + hk) * T + t) * D_k;
        for (int d = 0; d < D_k; ++d) {
          q_bhtd[dst + d] =
              static_cast<double>(inputs.conv_out[c_base + hk * D_k + d]) *
              q_inv;
          k_bhtd[dst + d] =
              static_cast<double>(
                  inputs.conv_out[c_base + key_dim + hk * D_k + d]) *
              k_inv;
        }
      }

      for (int hv = 0; hv < H_v; ++hv) {
        const size_t v_dst =
            ((static_cast<size_t>(b) * H_v + hv) * T + t) * D_v;
        for (int d = 0; d < D_v; ++d) {
          v_bhtd[v_dst + d] = static_cast<double>(
              inputs.conv_out[c_base + 2 * key_dim + hv * D_v + d]);
        }
        const double b_raw =
            static_cast<double>(inputs.zba[z_base + value_dim + hv]);
        const double a_raw =
            static_cast<double>(inputs.zba[z_base + value_dim + H_v + hv]);
        const double beta_v = 1.0 / (1.0 + std::exp(-b_raw));
        const double a_val = a_raw + static_cast<double>(inputs.dt_bias[hv]);
        const double sp =
            std::max(a_val, 0.0) + std::log1p(std::exp(-std::abs(a_val)));
        const double g_v =
            -std::exp(static_cast<double>(inputs.a_log[hv])) * sp;
        const size_t g_dst = (static_cast<size_t>(b) * H_v + hv) * T + t;
        beta_bht[g_dst] = beta_v;
        g_bht[g_dst] = g_v;
      }
    }
  }

  std::vector<double> core_bhtd;
  RunReferenceGatedDeltaCore<double, double>(
      shape, q_bhtd, k_bhtd, v_bhtd, beta_bht, g_bht, inputs.state,
      valid_mask != nullptr ? &mask_bool : nullptr, core_bhtd, state_out);

  out.assign(static_cast<size_t>(B) * T * value_dim, 0.0f);
  for (int b = 0; b < B; ++b) {
    for (int t = 0; t < T; ++t) {
      if (valid_mask != nullptr && !mask_bool[static_cast<size_t>(b) * T + t]) {
        continue;
      }
      const size_t z_base = (static_cast<size_t>(b) * T + t) * zba_dim;
      const size_t o_base = (static_cast<size_t>(b) * T + t) * value_dim;
      for (int hv = 0; hv < H_v; ++hv) {
        const size_t c_base =
            ((static_cast<size_t>(b) * H_v + hv) * T + t) * D_v;
        double sum_sq = 0.0;
        for (int d = 0; d < D_v; ++d) {
          const double x = core_bhtd[c_base + d];
          sum_sq += x * x;
        }
        const double inv_rms =
            1.0 / std::sqrt(sum_sq / static_cast<double>(D_v) + norm_eps);
        for (int d = 0; d < D_v; ++d) {
          const double x = core_bhtd[c_base + d];
          const double normed =
              x * inv_rms * static_cast<double>(inputs.norm_weight[d]);
          const double z =
              static_cast<double>(inputs.zba[z_base + hv * D_v + d]);
          const double sig_z = 1.0 / (1.0 + std::exp(-z));
          const double gate = use_sigmoid_gate ? sig_z : (z * sig_z);
          out[o_base + hv * D_v + d] = static_cast<float>(normed * gate);
        }
      }
    }
  }
}

void ExpectVectorsNear(const std::vector<float>& actual,
                       const std::vector<float>& expected, float abs_tol,
                       const char* label, float rel_tol = 0.0f) {
  ASSERT_EQ(actual.size(), expected.size()) << label;
  float worst_diff = 0.0f;
  float worst_tol = abs_tol;
  float worst_ratio = 0.0f;
  size_t worst_idx = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    ASSERT_TRUE(std::isfinite(actual[i]))
        << label << " non-finite at index " << i << ": " << actual[i];
    const float diff = std::abs(actual[i] - expected[i]);
    const float tol = std::max(abs_tol, rel_tol * std::abs(expected[i]));
    const float ratio = diff / tol;
    if (ratio > worst_ratio) {
      worst_ratio = ratio;
      worst_diff = diff;
      worst_tol = tol;
      worst_idx = i;
    }
  }
  EXPECT_LT(worst_diff, worst_tol)
      << label << " max_abs_diff=" << worst_diff << " (tol=" << worst_tol
      << ") at index " << worst_idx << " (actual=" << actual[worst_idx]
      << ", expected=" << expected[worst_idx] << ")";
}

std::vector<float> MakePrefixMask(int B, int T, const std::vector<int>& lens) {
  std::vector<float> mask(static_cast<size_t>(B) * T, 0.0f);
  for (int b = 0; b < B; ++b) {
    const int len = std::clamp(lens[b], 0, T);
    for (int t = 0; t < len; ++t) {
      mask[static_cast<size_t>(b) * T + t] = 1.0f;
    }
  }
  return mask;
}

std::vector<float> MakePrefixMask(int B, int T, int len) {
  return MakePrefixMask(B, T, std::vector<int>(B, len));
}

std::vector<float> MakeRangesMask(
    int B, int T, const std::vector<std::vector<std::pair<int, int>>>& ranges) {
  std::vector<float> mask(static_cast<size_t>(B) * T, 0.0f);
  for (int b = 0; b < B; ++b) {
    for (const auto& [lo, hi] : ranges[b]) {
      for (int t = std::max(lo, 0); t < std::min(hi, T); ++t) {
        mask[static_cast<size_t>(b) * T + t] = 1.0f;
      }
    }
  }
  return mask;
}

GatedDeltaBlockInputs MakeBlockInputsWithWeights(
    const GatedDeltaShape& shape, uint32_t seed,
    const GatedDeltaBlockInputs& weights) {
  GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(shape, seed);
  inputs.a_log = weights.a_log;
  inputs.dt_bias = weights.dt_bias;
  inputs.norm_weight = weights.norm_weight;
  return inputs;
}

void BindAliasedState(GatedDeltaModelBase& model, void* data, size_t bytes) {
  const TfLiteCustomAllocation alloc{data, bytes};
  ASSERT_EQ(model.SetCustomAllocationForTensor(model.state(), alloc),
            kTfLiteOk);
  ASSERT_EQ(model.SetCustomAllocationForTensor(model.new_state(), alloc),
            kTfLiteOk);
  ASSERT_EQ(model.AllocateTensors(), kTfLiteOk);
  ASSERT_EQ(model.TensorRawData(model.state()), data);
  ASSERT_EQ(model.TensorRawData(model.new_state()), data);
}

void PopulateAndVerifyUpdate(GatedDeltaUpdateModel& model,
                             const GatedDeltaShape& shape,
                             const GatedDeltaUpdateModelOptions& opts,
                             const GatedDeltaUpdateInputs& inputs,
                             const std::vector<int32_t>* valid_len = nullptr,
                             const char* label_prefix = "",
                             float abs_tol_override = -1.0f) {
  GatedDeltaUpdateInputs ref_inputs = inputs;
  if (opts.io_type != TensorType_FLOAT32) {
    ref_inputs.q = RoundToTensorType(inputs.q, opts.io_type);
    ref_inputs.k = RoundToTensorType(inputs.k, opts.io_type);
    ref_inputs.v = RoundToTensorType(inputs.v, opts.io_type);
    ref_inputs.beta = RoundToTensorType(inputs.beta, opts.io_type);
    ref_inputs.g = RoundToTensorType(inputs.g, opts.io_type);
  }

  std::vector<float> ref_out, ref_state;
  RunReferenceGatedDeltaUpdate(shape, ref_inputs, valid_len, ref_out,
                               ref_state);

  model.PopulateInputs(inputs, valid_len);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);

  const float out_abs_tol =
      (abs_tol_override > 0.0f) ? abs_tol_override : OutputAbsTol(opts.io_type);
  const float out_rel_tol =
      (abs_tol_override > 0.0f) ? 0.0f : OutputRelTol(opts.io_type);
  const float state_tol =
      (abs_tol_override > 0.0f) ? abs_tol_override : kMaxAbsTol;
  const std::string out_label = std::string(label_prefix) + "core_out";
  const std::string state_label = std::string(label_prefix) + "new_state";

  if (opts.expose_output) {
    ExpectVectorsNear(model.ExtractFloatVector(model.out()), ref_out,
                      out_abs_tol, out_label.c_str(), out_rel_tol);
  }
  if (opts.expose_new_state) {
    ExpectVectorsNear(model.ExtractFloatVector(model.new_state()), ref_state,
                      state_tol, state_label.c_str());
  }
  if (model.TensorRawData(model.state()) !=
      model.TensorRawData(model.new_state())) {
    EXPECT_EQ(model.ExtractFloatVector(model.state()), inputs.state)
        << label_prefix << "state_in mutated";
  }
}

void RunAndVerifyUpdate(const GatedDeltaShape& shape, uint32_t seed,
                        GatedDeltaUpdateModelOptions opts = {}) {
  const GatedDeltaUpdateInputs inputs = MakeRandomUpdateInputs(shape, seed);
  GatedDeltaUpdateModel model(shape, opts);
  ASSERT_TRUE(model.IsDelegated());
  PopulateAndVerifyUpdate(model, shape, opts, inputs);
}

void RunUpdateValidLenCases(const GatedDeltaShape& shape,
                            GatedDeltaUpdateModelOptions opts,
                            const std::vector<std::vector<int32_t>>& valid_lens,
                            uint32_t seed_base, const char* label_prefix) {
  opts.with_valid_len = true;
  GatedDeltaUpdateModel model(shape, opts);
  ASSERT_TRUE(model.IsDelegated());
  for (size_t i = 0; i < valid_lens.size(); ++i) {
    SCOPED_TRACE(::testing::Message() << label_prefix << "case=" << i);
    const GatedDeltaUpdateInputs inputs =
        MakeRandomUpdateInputs(shape, seed_base + static_cast<uint32_t>(i));
    PopulateAndVerifyUpdate(model, shape, opts, inputs, &valid_lens[i],
                            label_prefix);
  }
}

void PopulateAndVerifyBlock(GatedDeltaBlockModel& model,
                            const GatedDeltaShape& shape,
                            const GatedDeltaBlockModelOptions& opts,
                            const GatedDeltaBlockInputs& inputs,
                            const std::vector<float>* valid_mask = nullptr,
                            const char* label_prefix = "") {
  GatedDeltaBlockInputs ref_inputs = inputs;
  std::vector<float> ref_mask;
  const std::vector<float>* ref_mask_ptr = valid_mask;
  if (opts.io_type != TensorType_FLOAT32) {
    ref_inputs.conv_out = RoundToTensorType(inputs.conv_out, opts.io_type);
    ref_inputs.zba = RoundToTensorType(inputs.zba, opts.io_type);
    ref_inputs.a_log = RoundToTensorType(inputs.a_log, opts.io_type);
    ref_inputs.dt_bias = RoundToTensorType(inputs.dt_bias, opts.io_type);
    ref_inputs.norm_weight =
        RoundToTensorType(inputs.norm_weight, opts.io_type);
    if (valid_mask != nullptr && !opts.bool_valid_mask) {
      ref_mask = RoundToTensorType(*valid_mask, opts.io_type);
      ref_mask_ptr = &ref_mask;
    }
  }

  const bool use_sigmoid =
      opts.output_gate_type.has_value() && *opts.output_gate_type == "sigmoid";
  std::vector<float> ref_out, ref_state;
  RunReferenceGatedDeltaBlock(shape, opts.eps, opts.norm_eps, use_sigmoid,
                              ref_inputs, ref_mask_ptr, ref_out, ref_state);

  model.PopulateInputs(inputs, valid_mask);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);

  const std::string out_label = std::string(label_prefix) + "block_out";
  const std::string state_label = std::string(label_prefix) + "block_new_state";
  if (opts.expose_output) {
    ExpectVectorsNear(model.ExtractFloatVector(model.out()), ref_out,
                      OutputAbsTol(opts.io_type), out_label.c_str(),
                      OutputRelTol(opts.io_type));
  }
  if (opts.expose_new_state) {
    ExpectVectorsNear(model.ExtractFloatVector(model.new_state()), ref_state,
                      kMaxAbsTol, state_label.c_str());
  }
  if (model.TensorRawData(model.state()) !=
      model.TensorRawData(model.new_state())) {
    EXPECT_EQ(model.ExtractFloatVector(model.state()), inputs.state)
        << label_prefix << "state_in mutated";
  }
}

void RunAndVerifyBlock(const GatedDeltaShape& shape,
                       GatedDeltaBlockModelOptions opts, int valid_len,
                       uint32_t seed) {
  const GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(shape, seed);
  std::vector<float> valid_mask;
  if (opts.with_valid_mask) {
    std::vector<int> lens(shape.b);
    for (int b = 0; b < shape.b; ++b) lens[b] = valid_len - b * 5;
    valid_mask = MakePrefixMask(shape.b, shape.t, lens);
  }

  GatedDeltaBlockModel model(shape, inputs, opts);
  ASSERT_TRUE(model.IsDelegated());
  PopulateAndVerifyBlock(model, shape, opts, inputs,
                         opts.with_valid_mask ? &valid_mask : nullptr);
}

void VerifyUpdateResizeSequence(GatedDeltaUpdateModel& model,
                                const GatedDeltaUpdateModelOptions& opts,
                                const std::vector<GatedDeltaShape>& shapes,
                                uint32_t seed_base, const char* label_prefix) {
  for (size_t i = 0; i < shapes.size(); ++i) {
    const GatedDeltaShape& s = shapes[i];
    SCOPED_TRACE(::testing::Message()
                 << label_prefix << " B=" << s.b << " T=" << s.t);
    ASSERT_EQ(model.Resize(s), kTfLiteOk);
    const GatedDeltaUpdateInputs inputs =
        MakeRandomUpdateInputs(s, seed_base + static_cast<uint32_t>(i) * 17u);
    PopulateAndVerifyUpdate(model, s, opts, inputs, /*valid_len=*/nullptr,
                            label_prefix);
  }
}

void VerifyBlockResizeSequence(GatedDeltaBlockModel& model,
                               const GatedDeltaBlockModelOptions& opts,
                               const GatedDeltaBlockInputs& const_weights,
                               const std::vector<GatedDeltaShape>& shapes,
                               uint32_t seed_base, const char* label_prefix) {
  for (size_t i = 0; i < shapes.size(); ++i) {
    const GatedDeltaShape& s = shapes[i];
    SCOPED_TRACE(::testing::Message()
                 << label_prefix << " with_mask=" << opts.with_valid_mask
                 << " B=" << s.b << " T=" << s.t);
    ASSERT_EQ(model.Resize(s), kTfLiteOk);
    const GatedDeltaBlockInputs inputs = MakeBlockInputsWithWeights(
        s, seed_base + static_cast<uint32_t>(i) * 17u, const_weights);
    std::vector<float> valid_mask;
    if (opts.with_valid_mask) {
      valid_mask = MakePrefixMask(s.b, s.t, (s.t == 1) ? 1 : (s.t - 3));
    }
    PopulateAndVerifyBlock(model, s, opts, inputs,
                           opts.with_valid_mask ? &valid_mask : nullptr,
                           label_prefix);
  }
}

// -----------------------------------------------------------------------------
// Core Functional & Numerical Tests
// -----------------------------------------------------------------------------

TEST(GatedDeltaTest, UpdateDecodeT1StaticAndDynamicShape) {
  for (bool static_shape : {true, false}) {
    GatedDeltaUpdateModelOptions opts;
    opts.static_shape = static_shape;
    RunAndVerifyUpdate({/*b=*/1, /*h_k=*/16, /*h_v=*/16, /*t=*/1, /*d_k=*/128,
                        /*d_v=*/128},
                       static_shape ? 100u : 200u, opts);
  }
}

TEST(GatedDeltaTest, UpdatePrefillChunkSizesAndPadding) {
  // Exercises single-window C=16 (T=16), C=32 (T=32), C=64 (T=64), and
  // host-looped multi-window prefill (T=73 partial tail, T=128 exact 2
  // windows).
  for (int nt : {1, 2}) {
    for (int T : {16, 32, 64, 73, 128}) {
      SCOPED_TRACE(::testing::Message() << "nt=" << nt << " T=" << T);
      GatedDeltaUpdateModelOptions opts;
      opts.num_threads = nt;
      RunAndVerifyUpdate({/*b=*/1, /*h_k=*/4, /*h_v=*/4, T, /*d_k=*/32,
                          /*d_v=*/64},
                         static_cast<uint32_t>(300 + T), opts);
    }
  }
}

TEST(GatedDeltaTest, UpdatePrefillQwen35ShapeT1024MultiThread) {
  GatedDeltaUpdateModelOptions opts;
  opts.num_threads = 4;
  opts.gate_rank4 = true;
  RunAndVerifyUpdate(
      {/*b=*/1, /*h_k=*/16, /*h_v=*/16, /*t=*/1024, /*d_k=*/128, /*d_v=*/128},
      1024u, opts);
}

TEST(GatedDeltaTest, UpdateGqaDecodeAndPrefill) {
  GatedDeltaUpdateModelOptions opts;
  opts.num_threads = 2;
  RunAndVerifyUpdate(
      {/*b=*/2, /*h_k=*/4, /*h_v=*/16, /*t=*/1, /*d_k=*/32, /*d_v=*/64}, 501u,
      opts);
  RunAndVerifyUpdate(
      {/*b=*/2, /*h_k=*/4, /*h_v=*/16, /*t=*/64, /*d_k=*/32, /*d_v=*/64}, 502u,
      opts);
  // Single-head edge cases (`B * H_v == 1`): single-window Update (T=64),
  // multi-window host-looped Update (T=128), and single-window multi-chunk
  // Block (T=128 -> `N == 2` inside `RunInterChunkRecurrence` with `bh == 1`).
  opts.num_threads = 1;
  RunAndVerifyUpdate(
      {/*b=*/1, /*h_k=*/1, /*h_v=*/1, /*t=*/64, /*d_k=*/32, /*d_v=*/32}, 503u,
      opts);
  opts.num_threads = 2;
  RunAndVerifyUpdate(
      {/*b=*/1, /*h_k=*/1, /*h_v=*/1, /*t=*/128, /*d_k=*/32, /*d_v=*/32}, 504u,
      opts);
  {
    GatedDeltaBlockModelOptions block_opts;
    block_opts.num_threads = 2;
    RunAndVerifyBlock(
        {/*b=*/1, /*h_k=*/1, /*h_v=*/1, /*t=*/128, /*d_k=*/32, /*d_v=*/32},
        block_opts, /*valid_len=*/128, 505u);
  }
}

TEST(GatedDeltaTest, UpdateValidLenRightPaddingAndSentinels) {
  const GatedDeltaShape shape{/*b=*/2,  /*h_k=*/2,  /*h_v=*/4,
                              /*t=*/73, /*d_k=*/32, /*d_v=*/32};
  GatedDeltaUpdateInputs inputs = MakeRandomUpdateInputs(shape, 600u);
  // Stress large non-zero padded values and sentinel clamping (beta < 0, g >
  // 0).
  inputs.v = RandomNormal(inputs.v.size(), 603u, 5.0f);
  inputs.beta = RandomUniform(inputs.beta.size(), 604u, -0.2f, 0.9f);
  inputs.g = RandomUniform(inputs.g.size(), 605u, -0.4f, 0.2f);
  inputs.state = RandomNormal(inputs.state.size(), 606u, 0.5f);

  GatedDeltaUpdateModelOptions opts;
  opts.with_valid_len = true;
  opts.num_threads = 2;
  GatedDeltaUpdateModel model(shape, opts);
  ASSERT_TRUE(model.IsDelegated());

  const std::vector<std::vector<int32_t>> test_valid_lens = {{0, 17}, {1, 73}};
  for (const auto& valid_len : test_valid_lens) {
    PopulateAndVerifyUpdate(model, shape, opts, inputs, &valid_len, "padded_");
  }
}

TEST(GatedDeltaTest, UpdateAdversarialKeysStability) {
  // Regimes where naive Neumann series `(I-L)(I+L^2)...` overflows to ~1e10 in
  // FP32 at C=32/64; divide-and-conquer block inversion stays < 1e-4 vs FP64.
  const int B = 1, H = 4, D_k = 64, D_v = 64;
  for (int T : {32, 64}) {
    const GatedDeltaShape shape{B, H, H, T, D_k, D_v};
    GatedDeltaUpdateInputs inputs =
        MakeRandomUpdateInputs(shape, static_cast<uint32_t>(700 + T));

    std::vector<float> base_u = RandomNormal(D_k, 850u);
    L2NormalizeLastDim(base_u, 1, D_k, 1.0f);
    std::vector<float> noise =
        RandomNormal(static_cast<size_t>(T) * D_k, 860u, 0.05f);

    for (int t = 0; t < T; ++t) {
      // Head 0: identical unit keys, beta=1.0, g=0.0 (worst-case Neumann).
      for (int d = 0; d < D_k; ++d) {
        inputs.k[(0 * T + t) * D_k + d] = base_u[d];
      }
      inputs.beta[0 * T + t] = 1.0f;
      inputs.g[0 * T + t] = 0.0f;

      // Head 1: highly correlated keys (cos ~ 0.95), beta=0.95, g=-0.01.
      for (int d = 0; d < D_k; ++d) {
        inputs.k[(1 * T + t) * D_k + d] = base_u[d] + noise[t * D_k + d];
      }
      inputs.beta[1 * T + t] = 0.95f;
      inputs.g[1 * T + t] = -0.01f;

      // Head 2: alternating-sign unit keys, beta=1.0, g=0.0.
      const float sign = (t % 2 == 0) ? 1.0f : -1.0f;
      for (int d = 0; d < D_k; ++d) {
        inputs.k[(2 * T + t) * D_k + d] = sign * base_u[d];
      }
      inputs.beta[2 * T + t] = 1.0f;
      inputs.g[2 * T + t] = 0.0f;

      // Head 3: fast decay (g = -10.0) stressing exp(gamma_i - gamma_j) clamp.
      for (int d = 0; d < D_k; ++d) {
        inputs.k[(3 * T + t) * D_k + d] = base_u[d] + 0.3f * noise[t * D_k + d];
      }
      inputs.beta[3 * T + t] = 0.8f;
      inputs.g[3 * T + t] = -10.0f;
    }
    for (int h : {1, 3}) {
      L2NormalizeLastDim(inputs.k.data() + static_cast<size_t>(h) * T * D_k, T,
                         D_k, 1.0f);
    }

    GatedDeltaUpdateModelOptions opts;
    opts.static_shape = true;
    opts.num_threads = 2;
    GatedDeltaUpdateModel model(shape, opts);
    ASSERT_TRUE(model.IsDelegated());
    PopulateAndVerifyUpdate(model, shape, opts, inputs, /*valid_len=*/nullptr,
                            "adversarial_");
  }
}

TEST(GatedDeltaTest, BlockDecodeAndPrefillSiluAndSigmoid) {
  struct Case {
    GatedDeltaShape shape;
    const char* gate;
    bool with_mask;
    bool bool_mask;
    int num_threads;
    int valid_len;
    uint32_t seed;
  };
  const Case kCases[] = {
      {{1, 4, 8, 1, 32, 64}, "silu", false, false, 1, 1, 901u},
      {{1, 4, 8, 1, 32, 64}, "sigmoid", true, false, 1, 1, 902u},
      {{2, 4, 8, 64, 32, 64}, "silu", true, false, 2, 41, 903u},
      {{1, 4, 8, 73, 32, 32}, "silu", true, true, 2, 17, 904u},
      {{1, 4, 4, 73, 32, 32}, "silu", true, false, 2, 0, 905u},
  };
  for (const Case& c : kCases) {
    GatedDeltaBlockModelOptions opts;
    opts.output_gate_type = c.gate;
    opts.with_valid_mask = c.with_mask;
    opts.bool_valid_mask = c.bool_mask;
    opts.num_threads = c.num_threads;
    RunAndVerifyBlock(c.shape, opts, c.valid_len, c.seed);
  }
}

TEST(GatedDeltaTest, BlockPrefillQwen35ShapeT1024MultiThread) {
  GatedDeltaBlockModelOptions opts;
  opts.output_gate_type = "silu";
  opts.with_valid_mask = true;
  opts.num_threads = 4;
  RunAndVerifyBlock({1, 16, 16, 1024, 128, 128}, opts, /*valid_len=*/777,
                    1025u);
}

TEST(GatedDeltaTest, UnsupportedStateDtypeDeclinesDelegation) {
  GatedDeltaUpdateModelOptions opts;
  opts.static_shape = true;
  opts.state_dtype = "float16";
  GatedDeltaUpdateModel model({1, 2, 2, 16, 16, 16}, opts);
  EXPECT_FALSE(model.IsDelegated());
}

// -----------------------------------------------------------------------------
// Extended Precision, Padding, Masking, Stability & Edge-Case Tests
// -----------------------------------------------------------------------------

TEST(GatedDeltaTest, UpdateFp16AndBf16DecodeAndPrefill) {
  for (TensorType io_type : {TensorType_FLOAT16, TensorType_BFLOAT16}) {
    for (int T : {1, 32}) {
      SCOPED_TRACE(::testing::Message()
                   << "io_type=" << EnumNameTensorType(io_type) << " T=" << T);
      GatedDeltaUpdateModelOptions opts;
      opts.io_type = io_type;
      opts.num_threads = 2;
      RunAndVerifyUpdate({/*b=*/1, /*h_k=*/2, /*h_v=*/4, T, /*d_k=*/16,
                          /*d_v=*/16},
                         static_cast<uint32_t>(2000 + T), opts);
    }
  }
}

TEST(GatedDeltaTest, BlockFp16AndBf16DecodeAndPrefill) {
  for (TensorType io_type : {TensorType_FLOAT16, TensorType_BFLOAT16}) {
    for (int T : {1, 32}) {
      SCOPED_TRACE(::testing::Message()
                   << "io_type=" << EnumNameTensorType(io_type) << " T=" << T);
      GatedDeltaBlockModelOptions opts;
      opts.io_type = io_type;
      opts.with_valid_mask = true;
      opts.num_threads = 2;
      RunAndVerifyBlock({/*b=*/1, /*h_k=*/2, /*h_v=*/4, T, /*d_k=*/16,
                         /*d_v=*/16},
                        opts, /*valid_len=*/(T == 1 ? 1 : 21),
                        static_cast<uint32_t>(2100 + T));
    }
  }
}

TEST(GatedDeltaTest, SingleChunkPaddingUpdateAndBlock) {
  // Exercises `N == 1, pad > 0` across all three chunk sizes:
  // T=5 (C=16), T=23 (C=32), T=47 (C=64).
  for (int T : {5, 23, 47}) {
    SCOPED_TRACE(::testing::Message() << "T=" << T);
    const GatedDeltaShape shape{/*b=*/1, /*h_k=*/2,  /*h_v=*/4,
                                T,       /*d_k=*/16, /*d_v=*/16};
    {
      GatedDeltaUpdateModelOptions opts;
      opts.num_threads = 2;
      RunAndVerifyUpdate(shape, static_cast<uint32_t>(2200 + T), opts);
    }
    {
      GatedDeltaBlockModelOptions opts;
      opts.with_valid_mask = true;
      opts.num_threads = 2;
      RunAndVerifyBlock(shape, opts, /*valid_len=*/T - 2,
                        static_cast<uint32_t>(2300 + T));
    }
  }
}

TEST(GatedDeltaTest, MaskedDecodeZeroValidLenAndLargePaddedKv) {
  const GatedDeltaShape shape{/*b=*/1, /*h_k=*/2,  /*h_v=*/4,
                              /*t=*/1, /*d_k=*/16, /*d_v=*/16};
  {
    GatedDeltaUpdateInputs inputs = MakeRandomUpdateInputs(shape, 2401u);
    std::fill(inputs.k.begin(), inputs.k.end(), 1e20f);
    std::fill(inputs.v.begin(), inputs.v.end(), 1e20f);

    GatedDeltaUpdateModelOptions opts;
    opts.with_valid_len = true;
    GatedDeltaUpdateModel model(shape, opts);
    ASSERT_TRUE(model.IsDelegated());

    const std::vector<int32_t> valid_len = {0};
    PopulateAndVerifyUpdate(model, shape, opts, inputs, &valid_len,
                            "masked_decode_");
  }
  {
    GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(shape, 2402u);
    // Fill padded q/k/v slices of `conv_out` with 1e20f so any missing mask
    // overflows into `Inf * 0 = NaN`.
    std::fill(inputs.conv_out.begin(), inputs.conv_out.end(), 1e20f);

    GatedDeltaBlockModelOptions opts;
    opts.with_valid_mask = true;
    GatedDeltaBlockModel model(shape, inputs, opts);
    ASSERT_TRUE(model.IsDelegated());

    const std::vector<float> valid_mask = {0.0f};
    PopulateAndVerifyBlock(model, shape, opts, inputs, &valid_mask,
                           "masked_decode_");
  }
}

TEST(GatedDeltaTest, BlockPrefillSigmoidAndSwishGates) {
  const GatedDeltaShape shape{/*b=*/1,  /*h_k=*/2,  /*h_v=*/4,
                              /*t=*/32, /*d_k=*/16, /*d_v=*/16};
  for (const char* gate : {"sigmoid", "swish"}) {
    SCOPED_TRACE(gate);
    GatedDeltaBlockModelOptions opts;
    opts.output_gate_type = gate;
    opts.with_valid_mask = true;
    opts.num_threads = 2;
    RunAndVerifyBlock(shape, opts, /*valid_len=*/25,
                      std::string(gate) == "sigmoid" ? 2501u : 2502u);
  }
}

TEST(GatedDeltaTest, BlockRealQwen35FlexBufferAndGateActivationAlias) {
  // Real Qwen3.5 export shape: omitted `output_gate_type` (defaults to `silu`),
  // omitted `state_dtype`, 64-bit double `eps`/`norm_eps`, and extra `mode`.
  {
    GatedDeltaBlockModelOptions opts;
    opts.double_eps = true;
    opts.output_gate_type = std::nullopt;
    opts.state_dtype = std::nullopt;
    opts.mode = "chunk";
    opts.with_valid_mask = true;
    RunAndVerifyBlock({1, 2, 4, 24, 16, 16}, opts, /*valid_len=*/19, 2601u);
  }
  // `gate_activation` alias key name with omitted `state_dtype`.
  {
    GatedDeltaBlockModelOptions opts;
    opts.output_gate_key = "gate_activation";
    opts.output_gate_type = "sigmoid";
    opts.state_dtype = std::nullopt;
    RunAndVerifyBlock({1, 2, 4, 16, 16, 16}, opts, /*valid_len=*/16, 2602u);
  }
}

TEST(GatedDeltaTest, UpdateExtremeNegativeGAndNegInfStability) {
  // Verifies lower-clamping `g` to -104.0f eliminates FP32 `gamma` cancellation
  // (30x(-600) + 34x(-0.01), single -1e6 spike) and `g = -Inf` NaN poisoning.
  const GatedDeltaShape shape{/*b=*/1,  /*h_k=*/3,  /*h_v=*/3,
                              /*t=*/64, /*d_k=*/16, /*d_v=*/16};
  GatedDeltaUpdateInputs inputs = MakeRandomUpdateInputs(shape, 2700u);
  const int T = shape.t;
  for (int t = 0; t < T; ++t) {
    // Head 0: 30 tokens of -600 (Qwen3.5 layer-0 regime) + 34 tokens of -0.01.
    inputs.g[0 * T + t] = (t < 30) ? -600.0f : -0.01f;
    // Head 1: exact -Inf token mid-chunk followed by mild decay.
    inputs.g[1 * T + t] =
        (t == 5) ? -std::numeric_limits<float>::infinity() : -0.01f;
    // Head 2: extreme finite spike followed by mild decay.
    inputs.g[2 * T + t] = (t == 0) ? -1e6f : -0.01f;
  }

  GatedDeltaUpdateModelOptions opts;
  opts.static_shape = true;
  opts.num_threads = 2;
  GatedDeltaUpdateModel model(shape, opts);
  ASSERT_TRUE(model.IsDelegated());
  // Clamped -104.0f keeps 30x(-600) error ~1e-4 (vs ~2.5e-3 unclamped and
  // ~5e-2 / NaN for -1e6 / -Inf).
  PopulateAndVerifyUpdate(model, shape, opts, inputs, /*valid_len=*/nullptr,
                          "extreme_g_", /*abs_tol_override=*/5e-4f);
}

TEST(GatedDeltaTest, UpdatePrefillLargeFinitePaddedKv) {
  const GatedDeltaShape shape{/*b=*/2,  /*h_k=*/2,  /*h_v=*/4,
                              /*t=*/47, /*d_k=*/16, /*d_v=*/16};
  GatedDeltaUpdateInputs inputs = MakeRandomUpdateInputs(shape, 2800u);
  const std::vector<int32_t> valid_len = {0, 19};

  for (int b = 0; b < shape.b; ++b) {
    for (int t = valid_len[b]; t < shape.t; ++t) {
      for (int hk = 0; hk < shape.h_k; ++hk) {
        const size_t base =
            ((static_cast<size_t>(b) * shape.h_k + hk) * shape.t + t) *
            shape.d_k;
        for (int d = 0; d < shape.d_k; ++d) {
          inputs.q[base + d] = 1e20f;
          inputs.k[base + d] = 1e20f;
        }
      }
      for (int hv = 0; hv < shape.h_v; ++hv) {
        const size_t base =
            ((static_cast<size_t>(b) * shape.h_v + hv) * shape.t + t) *
            shape.d_v;
        for (int d = 0; d < shape.d_v; ++d) {
          inputs.v[base + d] = 1e20f;
        }
      }
    }
  }

  GatedDeltaUpdateModelOptions opts;
  opts.with_valid_len = true;
  opts.num_threads = 2;
  GatedDeltaUpdateModel model(shape, opts);
  ASSERT_TRUE(model.IsDelegated());
  PopulateAndVerifyUpdate(model, shape, opts, inputs, &valid_len,
                          "large_padded_kv_");
}

TEST(GatedDeltaTest, BlockNonCanonicalBoolValidMask) {
  const GatedDeltaShape shape{/*b=*/1,  /*h_k=*/2,  /*h_v=*/4,
                              /*t=*/16, /*d_k=*/16, /*d_v=*/16};
  const GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(shape, 2900u);

  const std::vector<uint8_t> raw_mask = {0xFF, 0x00, 0x02, 0xFF, 0x7F, 0x00,
                                         0x01, 0x80, 0xFF, 0x00, 0x03, 0xFF,
                                         0x00, 0x42, 0xFF, 0x00};
  std::vector<float> ref_mask(shape.t);
  for (int t = 0; t < shape.t; ++t) {
    ref_mask[t] = (raw_mask[t] != 0) ? 1.0f : 0.0f;
  }

  GatedDeltaBlockModelOptions opts;
  opts.with_valid_mask = true;
  opts.bool_valid_mask = true;
  GatedDeltaBlockModel model(shape, inputs, opts);
  ASSERT_TRUE(model.IsDelegated());

  std::vector<float> ref_out, ref_state;
  RunReferenceGatedDeltaBlock(shape, opts.eps, opts.norm_eps,
                              /*use_sigmoid_gate=*/false, inputs, &ref_mask,
                              ref_out, ref_state);

  model.PopulateInputs(inputs);
  model.PopulateRawBytes(model.valid_mask(), raw_mask);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);

  ExpectVectorsNear(model.ExtractFloatVector(model.out()), ref_out, kMaxAbsTol,
                    "non_canonical_bool_out");
  ExpectVectorsNear(model.ExtractFloatVector(model.new_state()), ref_state,
                    kMaxAbsTol, "non_canonical_bool_state");
}

TEST(GatedDeltaTest, UpdateLongSequenceBeyond8192HostLooped) {
  // Host-looped chunking lifts the unrolled 8192 cap on singleton partitions.
  GatedDeltaUpdateModelOptions opts;
  opts.static_shape = true;
  opts.num_threads = 2;
  RunAndVerifyUpdate({/*b=*/1, /*h_k=*/1, /*h_v=*/1, /*t=*/8193, /*d_k=*/4,
                      /*d_v=*/4},
                     3501u, opts);
}

TEST(GatedDeltaTest, UpdateScalarValidLenOutOfRangeAndChunkBoundary) {
  // 1. Rank-0 scalar `valid_len` (`B == 1`).
  GatedDeltaUpdateModelOptions scalar_opts;
  scalar_opts.scalar_valid_len = true;
  RunUpdateValidLenCases({1, 2, 4, 24, 16, 16}, scalar_opts, {{11}}, 3101u,
                         "scalar_vlen_");
  // 2. Out-of-range `valid_len` (`< 0` clamps to `0`; `> T` clamps to `T`).
  RunUpdateValidLenCases({2, 2, 4, 24, 16, 16}, {}, {{-5, 50}}, 3102u,
                         "oob_vlen_");
  // 3. Exact window/chunk boundary: `valid_len = 64` at `T = 128` (2 host
  //    windows of `C = 64`; window 1 skipped on host).
  GatedDeltaUpdateModelOptions boundary_opts;
  boundary_opts.num_threads = 2;
  RunUpdateValidLenCases({1, 2, 4, 128, 16, 16}, boundary_opts, {{64}}, 3103u,
                         "chunk_boundary_");
}

TEST(GatedDeltaTest, Block1DValidMaskNonPrefixMaskAndAllZeroConvOut) {
  // 1D `[T]` `valid_mask` (`B == 1`).
  {
    GatedDeltaBlockModelOptions opts;
    opts.with_valid_mask = true;
    opts.valid_mask_1d = true;
    RunAndVerifyBlock({1, 2, 4, 24, 16, 16}, opts, /*valid_len=*/15, 3201u);
  }
  // Non-prefix `valid_mask` (`[0, 1, 0, 1]`).
  {
    const GatedDeltaShape shape{1, 2, 4, 4, 16, 16};
    const GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(shape, 3202u);
    GatedDeltaBlockModelOptions opts;
    opts.with_valid_mask = true;
    GatedDeltaBlockModel model(shape, inputs, opts);
    ASSERT_TRUE(model.IsDelegated());
    const std::vector<float> valid_mask = {0.0f, 1.0f, 0.0f, 1.0f};
    PopulateAndVerifyBlock(model, shape, opts, inputs, &valid_mask,
                           "non_prefix_");
  }
  // All-zero `conv_out` stability (`eps` and `norm_eps` prevent div-by-zero).
  for (int T : {1, 24}) {
    SCOPED_TRACE(::testing::Message() << "zero_conv_out T=" << T);
    const GatedDeltaShape shape{1, 2, 4, T, 16, 16};
    GatedDeltaBlockInputs inputs =
        MakeRandomBlockInputs(shape, static_cast<uint32_t>(3210 + T));
    std::fill(inputs.conv_out.begin(), inputs.conv_out.end(), 0.0f);
    GatedDeltaBlockModelOptions opts;
    GatedDeltaBlockModel model(shape, inputs, opts);
    ASSERT_TRUE(model.IsDelegated());
    PopulateAndVerifyBlock(model, shape, opts, inputs, /*valid_mask=*/nullptr,
                           "zero_conv_");
  }
}

TEST(GatedDeltaTest, ShapesDkGreaterThanDvAndGqaRatio3) {
  // `D_k > D_v` (D_k=16, D_v=8) and GQA ratio 3 (H_k=2, H_v=6).
  const std::vector<GatedDeltaShape> shapes = {
      {/*b=*/1, /*h_k=*/2, /*h_v=*/4, /*t=*/1, /*d_k=*/16, /*d_v=*/8},
      {/*b=*/1, /*h_k=*/2, /*h_v=*/4, /*t=*/32, /*d_k=*/16, /*d_v=*/8},
      {/*b=*/1, /*h_k=*/2, /*h_v=*/6, /*t=*/1, /*d_k=*/16, /*d_v=*/16},
      {/*b=*/1, /*h_k=*/2, /*h_v=*/6, /*t=*/32, /*d_k=*/16, /*d_v=*/16},
  };
  uint32_t seed = 3300u;
  for (const GatedDeltaShape& shape : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "H_k=" << shape.h_k << " H_v=" << shape.h_v << " T="
                 << shape.t << " D_k=" << shape.d_k << " D_v=" << shape.d_v);
    RunAndVerifyUpdate(shape, seed++);
    GatedDeltaBlockModelOptions opts;
    opts.with_valid_mask = true;
    RunAndVerifyBlock(shape, opts, /*valid_len=*/shape.t, seed++);
  }
}

TEST(GatedDeltaTest, BlockNegativeDelegationCases) {
  const GatedDeltaShape shape{1, 2, 2, 16, 8, 8};
  const GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(shape, 3400u);
  auto expect_declined = [&](const GatedDeltaBlockModelOptions& opts) {
    GatedDeltaBlockModel model(shape, inputs, opts);
    EXPECT_FALSE(model.IsDelegated());
  };

  {
    GatedDeltaBlockModelOptions opts;
    opts.eps = std::numeric_limits<double>::infinity();
    expect_declined(opts);
  }
  for (double bad_norm_eps : {0.0, -1e-6}) {
    GatedDeltaBlockModelOptions opts;
    opts.norm_eps = bad_norm_eps;
    expect_declined(opts);
  }
  {
    GatedDeltaBlockModelOptions opts;
    opts.output_gate_type = "relu";
    expect_declined(opts);
  }
  {
    // Rank-9 `a_log` (`> YNN_MAX_TENSOR_RANK == 8`).
    GatedDeltaBlockModelOptions opts;
    opts.a_log_shape = {1, 1, 1, 1, 1, 1, 1, 1, shape.h_v};
    expect_declined(opts);
  }
}

// -----------------------------------------------------------------------------
// Host-Looped Multi-Window Runtime Tests
// -----------------------------------------------------------------------------

TEST(GatedDeltaTest, BlockMultiWindowWithoutValidMaskTailProtection) {
  // Multi-window `odml.gated_delta_block` (W=4, T_win=256) WITHOUT user
  // `valid_mask`: T=273 (2 windows, 17-token tail) and T=530 (3 windows,
  // 18-token tail) with strongly positive `dt_bias` so any unmasked tail would
  // corrupt `new_state` via `sigmoid(0)` / `softplus(dt_bias)`.
  uint32_t seed = 3600u;
  for (int B : {1, 2}) {
    for (int T : {273, 530}) {
      SCOPED_TRACE(::testing::Message() << "B=" << B << " T=" << T);
      const GatedDeltaShape shape{B,        /*h_k=*/2, /*h_v=*/4, T, /*d_k=*/8,
                                  /*d_v=*/8};
      GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(shape, seed++);
      for (int hv = 0; hv < shape.h_v; ++hv) {
        inputs.dt_bias[hv] = 1.5f + 0.25f * static_cast<float>(hv);
        inputs.a_log[hv] = 0.5f;
      }

      GatedDeltaBlockModelOptions opts;
      opts.num_threads = 2;
      GatedDeltaBlockModel model(shape, inputs, opts);
      ASSERT_TRUE(model.IsDelegated());
      PopulateAndVerifyBlock(model, shape, opts, inputs, /*valid_mask=*/nullptr,
                             "multi_win_nomask_");
    }
  }
}

TEST(GatedDeltaTest, BlockMultiWindowWithValidMaskSkippedAndZeroActive) {
  // 1. Float and bool masks on T=273 (B=1 1D `[T]` and B=2 2D `[B, T]`),
  //    covering both active partial tail (valid_len=265) and skipped tail
  //    (valid_len=200).
  uint32_t seed = 3700u;
  for (bool bool_mask : {false, true}) {
    for (int valid_len : {265, 200}) {
      for (int B : {1, 2}) {
        SCOPED_TRACE(::testing::Message()
                     << "bool_mask=" << bool_mask << " valid_len=" << valid_len
                     << " B=" << B);
        GatedDeltaBlockModelOptions opts;
        opts.with_valid_mask = true;
        opts.bool_valid_mask = bool_mask;
        opts.valid_mask_1d = (B == 1);
        opts.num_threads = 2;
        RunAndVerifyBlock({B, 2, 4, 273, 8, 8}, opts, valid_len, seed++);
      }
    }
  }

  // 2. Skipped all-zero middle window at T=530 (`[0..255]` active, `[256..511]`
  //    all-zero -> skipped, `[512..529]` active tail).
  auto run_skipped_mid =
      [](int B, bool bool_1d,
         const std::vector<std::vector<std::pair<int, int>>>& ranges,
         uint32_t s, const char* label) {
        const GatedDeltaShape shape{B, 2, 4, 530, 8, 8};
        const GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(shape, s);
        const std::vector<float> mask = MakeRangesMask(B, shape.t, ranges);
        GatedDeltaBlockModelOptions opts;
        opts.with_valid_mask = true;
        opts.bool_valid_mask = bool_1d;
        opts.valid_mask_1d = bool_1d;
        opts.num_threads = 2;
        GatedDeltaBlockModel model(shape, inputs, opts);
        ASSERT_TRUE(model.IsDelegated());
        PopulateAndVerifyBlock(model, shape, opts, inputs, &mask, label);
      };
  run_skipped_mid(1, /*bool_1d=*/true, {{{0, 256}, {512, 530}}}, 3750u,
                  "skip_mid_b1_bool_");
  run_skipped_mid(2, /*bool_1d=*/false,
                  {{{0, 256}, {512, 526}}, {{0, 100}, {512, 530}}}, 3751u,
                  "skip_mid_b2_f32_");

  // 3. Zero active windows (all-zero mask -> `out == 0`, `new_state == state`).
  for (bool bool_mask : {false, true}) {
    GatedDeltaBlockModelOptions opts;
    opts.with_valid_mask = true;
    opts.bool_valid_mask = bool_mask;
    opts.valid_mask_1d = bool_mask;
    opts.num_threads = 2;
    RunAndVerifyBlock({bool_mask ? 1 : 2, 2, 4, 273, 8, 8}, opts,
                      /*valid_len=*/0, bool_mask ? 3760u : 3761u);
  }
}

TEST(GatedDeltaTest, MultiWindowFp16AndBf16UpdateAndBlock) {
  for (TensorType io_type : {TensorType_FLOAT16, TensorType_BFLOAT16}) {
    SCOPED_TRACE(EnumNameTensorType(io_type));
    // Multi-window Update (W=1, T_win=64): T=135 -> 2 strided full windows +
    // 7-token partial tail scratch at 2 bytes/element.
    {
      GatedDeltaUpdateModelOptions opts;
      opts.io_type = io_type;
      opts.num_threads = 2;
      RunAndVerifyUpdate({/*b=*/2, /*h_k=*/2, /*h_v=*/4, /*t=*/135, /*d_k=*/8,
                          /*d_v=*/8},
                         3801u, opts);
    }
    // Multi-window Block (W=4, T_win=256): T=273 -> 1 contiguous full window +
    // 17-token partial tail scratch, both without and with `valid_mask`.
    for (bool with_mask : {false, true}) {
      GatedDeltaBlockModelOptions opts;
      opts.io_type = io_type;
      opts.with_valid_mask = with_mask;
      opts.num_threads = 2;
      RunAndVerifyBlock({/*b=*/1, /*h_k=*/2, /*h_v=*/4, /*t=*/273, /*d_k=*/8,
                         /*d_v=*/8},
                        opts, /*valid_len=*/265, with_mask ? 3803u : 3802u);
    }
  }
}

TEST(GatedDeltaTest, BlockMultiWindowFp16Bf16Batch2ConstMaskAndRuntimeWeights) {
  // 1. Multi-window FP16 & BF16 Block with B=2 and skipped / all-zero windows.
  for (TensorType io_type : {TensorType_FLOAT16, TensorType_BFLOAT16}) {
    SCOPED_TRACE(EnumNameTensorType(io_type));
    GatedDeltaBlockModelOptions opts;
    opts.io_type = io_type;
    opts.with_valid_mask = true;
    opts.num_threads = 2;
    {
      const GatedDeltaShape shape{2, 2, 4, 530, 8, 8};
      const GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(shape, 3810u);
      const std::vector<float> mask = MakeRangesMask(
          2, shape.t, {{{0, 256}, {512, 524}}, {{0, 120}, {512, 530}}});
      GatedDeltaBlockModel model(shape, inputs, opts);
      ASSERT_TRUE(model.IsDelegated());
      PopulateAndVerifyBlock(model, shape, opts, inputs, &mask, "b2_16b_skip_");
    }
    RunAndVerifyBlock({2, 2, 4, 273, 8, 8}, opts, /*valid_len=*/0, 3811u);
  }

  // 2. Constant (`kTfLiteMmapRo`) `valid_mask` (float and bool) in chunked
  //    multi-window Block.
  for (bool bool_mask : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "const_mask bool=" << bool_mask);
    const GatedDeltaShape shape{2, 2, 4, 273, 8, 8};
    const GatedDeltaBlockInputs inputs =
        MakeRandomBlockInputs(shape, bool_mask ? 3821u : 3820u);
    GatedDeltaBlockModelOptions opts;
    opts.bool_valid_mask = bool_mask;
    opts.const_valid_mask = MakePrefixMask(2, shape.t, {265, 200});
    opts.num_threads = 2;
    GatedDeltaBlockModel model(shape, inputs, opts);
    ASSERT_TRUE(model.IsDelegated());
    PopulateAndVerifyBlock(model, shape, opts, inputs, &opts.const_valid_mask,
                           "const_mask_");
  }

  // 3. Non-constant runtime `a_log`/`dt_bias`/`norm_weight` inputs across
  //    multiple invokes with distinct weights on multi-window Block.
  {
    const GatedDeltaShape shape{1, 2, 4, 273, 8, 8};
    GatedDeltaBlockModelOptions opts;
    opts.const_weights = false;
    opts.with_valid_mask = true;
    opts.num_threads = 2;
    GatedDeltaBlockModel model(shape, /*weights=*/{}, opts);
    ASSERT_TRUE(model.IsDelegated());

    const std::vector<float> valid_mask = MakePrefixMask(1, shape.t, 265);
    for (uint32_t run = 0; run < 2; ++run) {
      SCOPED_TRACE(::testing::Message() << "runtime_weights run=" << run);
      const GatedDeltaBlockInputs inputs =
          MakeRandomBlockInputs(shape, 3830u + run * 10u);
      PopulateAndVerifyBlock(model, shape, opts, inputs, &valid_mask,
                             "rt_weights_");
    }
  }
}

TEST(GatedDeltaTest, UpdateMultiWindowPingPongTailStridesAndRepeatedInvoke) {
  // 1. Even (T=128, 2 windows) vs odd (T=192, 3 windows) state ping-pong and
  //    strict `state_in` immutability.
  for (int T : {128, 192}) {
    SCOPED_TRACE(::testing::Message() << "ping_pong T=" << T);
    GatedDeltaUpdateModelOptions opts;
    opts.num_threads = 2;
    RunAndVerifyUpdate({/*b=*/2, /*h_k=*/2, /*h_v=*/4, T, /*d_k=*/8, /*d_v=*/8},
                       static_cast<uint32_t>(3900 + T), opts);
  }

  // 2. Repeated `Invoke()` on B=2, partial tail T=135, rank-4 `beta`/`g`:
  //    transitions across active partial tail (dense scratch strides), skipped
  //    final window (strided reset), 0 active windows, and full valid sequence.
  GatedDeltaUpdateModelOptions opts;
  opts.gate_rank4 = true;
  opts.num_threads = 2;
  RunUpdateValidLenCases(
      {/*b=*/2, /*h_k=*/2, /*h_v=*/4, /*t=*/135, /*d_k=*/8, /*d_v=*/8}, opts,
      {{131, 70}, {0, 70}, {0, 0}, {135, 135}}, 3950u, "repeated_");
}

TEST(GatedDeltaTest, UpdateMultiWindowScalarAndExtremeValidLen) {
  // 1. Multi-window `T = 135` with rank-0 scalar `valid_len`.
  GatedDeltaUpdateModelOptions scalar_opts;
  scalar_opts.scalar_valid_len = true;
  scalar_opts.num_threads = 2;
  RunUpdateValidLenCases(
      {1, 2, 4, 135, 8, 8}, scalar_opts,
      {{70}, {131}, {0}, {std::numeric_limits<int32_t>::max()}}, 3970u,
      "scalar_multi_");

  // 2. Multi-window `B = 2, T = 135` with extreme `valid_len` (`INT32_MIN`,
  //    `INT32_MAX`, negative).
  GatedDeltaUpdateModelOptions batch_opts;
  batch_opts.num_threads = 2;
  RunUpdateValidLenCases({2, 2, 4, 135, 8, 8}, batch_opts,
                         {{std::numeric_limits<int32_t>::min(),
                           std::numeric_limits<int32_t>::max()},
                          {-100, 131}},
                         3980u, "extreme_vlen_");
}

TEST(GatedDeltaTest, ChunkedUnusedOutputOrNewStateUpdateAndBlock) {
  // Verifies singleton gated-delta partitions with `T > T_win` when TFLite's
  // partitioner drops either `output` or `new_state` (leaving its
  // `data.raw == nullptr`): falls back to the unrolled subgraph so YNNPACK
  // DCEs the unused output cleanly (including all-zero masks and partial
  // tails).
  auto check_unexposed = [](const GatedDeltaModelBase& model, bool expose_out,
                            bool expose_state) {
    if (!expose_out) EXPECT_EQ(model.TensorRawData(model.out()), nullptr);
    if (!expose_state) {
      EXPECT_EQ(model.TensorRawData(model.new_state()), nullptr);
    }
  };
  {
    const GatedDeltaShape shape{2, 2, 4, 135, 8, 8};
    for (bool expose_out : {true, false}) {
      SCOPED_TRACE(::testing::Message() << "update expose_out=" << expose_out);
      GatedDeltaUpdateModelOptions opts;
      opts.with_valid_len = true;
      opts.expose_output = expose_out;
      opts.expose_new_state = !expose_out;
      opts.num_threads = 2;
      GatedDeltaUpdateModel model(shape, opts);
      ASSERT_TRUE(model.IsDelegated());
      check_unexposed(model, opts.expose_output, opts.expose_new_state);

      const std::vector<std::vector<int32_t>> valid_lens = {{131, 70}, {0, 0}};
      for (size_t i = 0; i < valid_lens.size(); ++i) {
        const GatedDeltaUpdateInputs inputs =
            MakeRandomUpdateInputs(shape, static_cast<uint32_t>(3990 + i));
        PopulateAndVerifyUpdate(model, shape, opts, inputs, &valid_lens[i],
                                "unused_upd_");
      }
    }
  }
  {
    const GatedDeltaShape shape{2, 2, 4, 273, 8, 8};
    for (bool with_mask : {true, false}) {
      for (bool expose_out : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "block with_mask=" << with_mask
                                          << " expose_out=" << expose_out);
        const GatedDeltaBlockInputs weights = MakeRandomBlockInputs(
            shape, 3995u + (with_mask ? 2u : 0u) + (expose_out ? 1u : 0u));
        GatedDeltaBlockModelOptions opts;
        opts.with_valid_mask = with_mask;
        opts.expose_output = expose_out;
        opts.expose_new_state = !expose_out;
        opts.num_threads = 2;
        GatedDeltaBlockModel model(shape, weights, opts);
        ASSERT_TRUE(model.IsDelegated());
        check_unexposed(model, opts.expose_output, opts.expose_new_state);

        if (with_mask) {
          for (int valid_len : {265, 0}) {
            const GatedDeltaBlockInputs inputs = MakeBlockInputsWithWeights(
                shape, static_cast<uint32_t>(3990 + valid_len), weights);
            const std::vector<float> mask =
                MakePrefixMask(shape.b, shape.t, valid_len);
            PopulateAndVerifyBlock(model, shape, opts, inputs, &mask,
                                   "unused_blk_");
          }
        } else {
          PopulateAndVerifyBlock(model, shape, opts, weights,
                                 /*valid_mask=*/nullptr, "unused_blk_nomask_");
        }
      }
    }
  }
}

TEST(GatedDeltaTest, DynamicResizeAcrossWindowBoundariesUpdateAndBlock) {
  const int B = 1, H_k = 2, H_v = 4, D_k = 8, D_v = 8;
  auto with_t = [&](int T) {
    return GatedDeltaShape{B, H_k, H_v, T, D_k, D_v};
  };

  // 1. `gated_delta_update`: single-window (16, 64) -> decode (1) ->
  //    multi-window with partial tail (273) -> even multi-window (128) ->
  //    invalid (0).
  {
    GatedDeltaUpdateModelOptions opts;
    opts.num_threads = 2;
    GatedDeltaUpdateModel model(with_t(16), opts);
    ASSERT_TRUE(model.IsDelegated());
    VerifyUpdateResizeSequence(
        model, opts,
        {with_t(16), with_t(64), with_t(1), with_t(273), with_t(128)}, 4000u,
        "win_resize_upd_");
    EXPECT_EQ(model.Resize(with_t(0)), kTfLiteError);
  }

  // 2. `odml.gated_delta_block`: single-window (16) -> decode (1) ->
  //    single-chunk padded (37) -> multi-window with partial tail (273) ->
  //    single-window (128) -> invalid (0), both with and without `valid_mask`
  //    (testing dynamic synthetic `tail_mask` addition/removal across
  //    rebuilds).
  for (bool with_mask : {true, false}) {
    GatedDeltaBlockInputs const_weights =
        MakeRandomBlockInputs(with_t(16), with_mask ? 4100u : 4200u);
    std::fill(const_weights.dt_bias.begin(), const_weights.dt_bias.end(),
              1.25f);

    GatedDeltaBlockModelOptions opts;
    opts.with_valid_mask = with_mask;
    opts.num_threads = 2;
    GatedDeltaBlockModel model(with_t(16), const_weights, opts);
    ASSERT_TRUE(model.IsDelegated());
    VerifyBlockResizeSequence(
        model, opts, const_weights,
        {with_t(16), with_t(1), with_t(37), with_t(273), with_t(128)}, 4300u,
        "win_resize_blk_");
    EXPECT_EQ(model.Resize(with_t(0)), kTfLiteError);
  }
}

TEST(GatedDeltaTest, AliasedStateInOutChunkedUpdateAndBlock) {
  constexpr std::align_val_t kAlign{64};
  struct AlignedBuffer {
    void* data = nullptr;
    size_t bytes = 0;
    explicit AlignedBuffer(size_t n_bytes)
        : data(::operator new(n_bytes, kAlign)), bytes(n_bytes) {}
    ~AlignedBuffer() { ::operator delete(data, kAlign); }
  };

  // 1. `odml.gated_delta_block` (W=4, T_win=256, T=1024): bind `state` and
  //    `new_state` to the same host buffer across 0, 1, 2, 3, and 4 active
  //    windows.
  {
    const GatedDeltaShape shape{/*b=*/1,    /*h_k=*/2,  /*h_v=*/4,
                                /*t=*/1024, /*d_k=*/16, /*d_v=*/16};
    AlignedBuffer state_buf(shape.state_size() * sizeof(float));
    const GatedDeltaBlockInputs const_weights =
        MakeRandomBlockInputs(shape, 4400u);
    GatedDeltaBlockModelOptions opts;
    opts.with_valid_mask = true;
    opts.num_threads = 2;
    GatedDeltaBlockModel model(shape, const_weights, opts);
    ASSERT_TRUE(model.IsDelegated());
    BindAliasedState(model, state_buf.data, state_buf.bytes);

    const std::vector<int> valid_lens = {0, 150, 400, 650, 1024};
    for (size_t i = 0; i < valid_lens.size(); ++i) {
      SCOPED_TRACE(::testing::Message()
                   << "block aliased valid_len=" << valid_lens[i]);
      const GatedDeltaBlockInputs inputs = MakeBlockInputsWithWeights(
          shape, static_cast<uint32_t>(4410 + i), const_weights);
      const std::vector<float> valid_mask =
          MakePrefixMask(1, shape.t, valid_lens[i]);
      PopulateAndVerifyBlock(model, shape, opts, inputs, &valid_mask,
                             "aliased_blk_");
    }
  }

  // 2. `CUSTOM:gated_delta_update` (W=1, T_win=64, T=256): aliased in-place
  //    `state` across 0, 1, 2, 3, and 4 active windows.
  {
    const GatedDeltaShape shape{/*b=*/2,   /*h_k=*/2,  /*h_v=*/4,
                                /*t=*/256, /*d_k=*/16, /*d_v=*/16};
    AlignedBuffer state_buf(shape.state_size() * sizeof(float));
    GatedDeltaUpdateModelOptions opts;
    opts.with_valid_len = true;
    opts.num_threads = 2;
    GatedDeltaUpdateModel model(shape, opts);
    ASSERT_TRUE(model.IsDelegated());
    BindAliasedState(model, state_buf.data, state_buf.bytes);

    const std::vector<std::vector<int32_t>> valid_lens = {
        {0, 0}, {45, 10}, {100, 64}, {150, 128}, {256, 200}};
    for (size_t i = 0; i < valid_lens.size(); ++i) {
      SCOPED_TRACE(::testing::Message() << "update aliased case=" << i);
      const GatedDeltaUpdateInputs inputs =
          MakeRandomUpdateInputs(shape, static_cast<uint32_t>(4450 + i));
      PopulateAndVerifyUpdate(model, shape, opts, inputs, &valid_lens[i],
                              "aliased_upd_");
    }
  }
}

TEST(GatedDeltaTest, DynamicSeqStartingAtT1IsolatesAndResizesToLargeT) {
  const GatedDeltaShape t1{/*b=*/1, /*h_k=*/1, /*h_v=*/1,
                           /*t=*/1, /*d_k=*/4, /*d_v=*/4};
  const std::vector<GatedDeltaShape> seq_shapes = {
      t1, {1, 1, 1, 512, 4, 4}, {1, 1, 1, 8193, 4, 4}};

  // 1. `gated_delta_update`: static `T == 1` fuses (1 partition), whereas
  //    dynamic-seq (`dims_signature[2] == -1`) isolates (2 partitions) and
  //    resizes to `T = 512` and `T = 8193`.
  {
    GatedDeltaUpdateModelOptions static_opts;
    static_opts.add_trailing_identity_op = true;
    GatedDeltaUpdateModel static_model(t1, static_opts);
    ASSERT_TRUE(static_model.IsDelegated());
    EXPECT_EQ(static_model.NumExecutionPlanNodes(), 1);

    GatedDeltaUpdateModelOptions dyn_opts;
    dyn_opts.dynamic_seq = true;
    dyn_opts.add_trailing_identity_op = true;
    dyn_opts.num_threads = 2;
    GatedDeltaUpdateModel model(t1, dyn_opts);
    ASSERT_TRUE(model.IsDelegated());
    EXPECT_EQ(model.NumExecutionPlanNodes(), 2);
    VerifyUpdateResizeSequence(model, dyn_opts, seq_shapes, 4500u,
                               "dyn_t1_upd_");
  }

  // 2. `odml.gated_delta_block`: static `T == 1` fuses (1 partition), whereas
  //    dynamic-seq (`dims_signature[1] == -1`) isolates (2 partitions) and
  //    resizes cleanly to `T = 512` and `T = 8193`.
  {
    const GatedDeltaBlockInputs const_weights =
        MakeRandomBlockInputs(t1, 4600u);
    GatedDeltaBlockModelOptions static_opts;
    static_opts.add_trailing_identity_op = true;
    GatedDeltaBlockModel static_model(t1, const_weights, static_opts);
    ASSERT_TRUE(static_model.IsDelegated());
    EXPECT_EQ(static_model.NumExecutionPlanNodes(), 1);

    GatedDeltaBlockModelOptions dyn_opts;
    dyn_opts.dynamic_seq = true;
    dyn_opts.add_trailing_identity_op = true;
    dyn_opts.num_threads = 2;
    GatedDeltaBlockModel model(t1, const_weights, dyn_opts);
    ASSERT_TRUE(model.IsDelegated());
    EXPECT_EQ(model.NumExecutionPlanNodes(), 2);
    VerifyBlockResizeSequence(model, dyn_opts, const_weights, seq_shapes, 4700u,
                              "dyn_t1_blk_");
  }
}

TEST(GatedDeltaTest, GroupedDynamicShapeDecodeResizesBatchRejectsSeq) {
  // `T == 1` decode with a dynamic batch (`dims_signature[0] == -1`) stays
  // grouped (non-isolated). With `static_shape = false` it lowers a
  // shape-polymorphic graph that never rebuilds on dim changes. It must handle
  // `B: 2 -> 3 -> 1` resizes, and a static-signature `T: 1 -> D_k` resize must
  // fail at reshape rather than silently broadcasting the decode step's outer
  // product.
  const GatedDeltaShape decode{/*b=*/2, /*h_k=*/2, /*h_v=*/4,
                               /*t=*/1, /*d_k=*/8, /*d_v=*/8};
  auto with_b = [&](int B) {
    GatedDeltaShape s = decode;
    s.b = B;
    return s;
  };
  GatedDeltaShape t_eq_dk = decode;
  t_eq_dk.t = decode.d_k;

  // 1. `gated_delta_update` with `valid_len` (masked and unmasked rows).
  {
    GatedDeltaUpdateModelOptions opts;
    opts.with_valid_len = true;
    opts.dynamic_batch = true;
    opts.add_trailing_identity_op = true;
    opts.num_threads = 2;
    GatedDeltaUpdateModel model(decode, opts);
    ASSERT_TRUE(model.IsDelegated());
    EXPECT_EQ(model.NumExecutionPlanNodes(), 1);
    const std::vector<std::vector<int32_t>> valid_lens = {
        {1, 0}, {1, 1}, {0, 1, 1}, {1}};
    for (size_t i = 0; i < valid_lens.size(); ++i) {
      const GatedDeltaShape s = with_b(static_cast<int>(valid_lens[i].size()));
      SCOPED_TRACE(::testing::Message() << "grouped update B=" << s.b);
      ASSERT_EQ(model.Resize(s), kTfLiteOk);
      const GatedDeltaUpdateInputs inputs =
          MakeRandomUpdateInputs(s, static_cast<uint32_t>(5000 + i));
      PopulateAndVerifyUpdate(model, s, opts, inputs, &valid_lens[i],
                              "grouped_upd_");
    }
    EXPECT_NE(model.Resize(t_eq_dk), kTfLiteOk);
  }

  // 2. `odml.gated_delta_block` with `valid_mask` (masked and unmasked rows).
  {
    const GatedDeltaBlockInputs const_weights =
        MakeRandomBlockInputs(decode, 5100u);
    GatedDeltaBlockModelOptions opts;
    opts.with_valid_mask = true;
    opts.dynamic_batch = true;
    opts.add_trailing_identity_op = true;
    opts.num_threads = 2;
    GatedDeltaBlockModel model(decode, const_weights, opts);
    ASSERT_TRUE(model.IsDelegated());
    EXPECT_EQ(model.NumExecutionPlanNodes(), 1);
    const std::vector<std::vector<int>> lens = {{1, 0}, {0, 1, 1}, {1}};
    for (size_t i = 0; i < lens.size(); ++i) {
      const GatedDeltaShape s = with_b(static_cast<int>(lens[i].size()));
      SCOPED_TRACE(::testing::Message() << "grouped block B=" << s.b);
      ASSERT_EQ(model.Resize(s), kTfLiteOk);
      const GatedDeltaBlockInputs inputs = MakeBlockInputsWithWeights(
          s, static_cast<uint32_t>(5110 + i), const_weights);
      const std::vector<float> valid_mask = MakePrefixMask(s.b, 1, lens[i]);
      PopulateAndVerifyBlock(model, s, opts, inputs, &valid_mask,
                             "grouped_blk_");
    }
    EXPECT_NE(model.Resize(t_eq_dk), kTfLiteOk);
  }
}

TEST(GatedDeltaTest, RejectsMalformedAndNonMapFlexBufferAttributes) {
  const GatedDeltaShape shape{/*b=*/1, /*h_k=*/2, /*h_v=*/2,
                              /*t=*/4, /*d_k=*/4, /*d_v=*/4};
  const GatedDeltaBlockInputs weights = MakeRandomBlockInputs(shape, 5200u);

  flexbuffers::Builder scalar_fbb;
  scalar_fbb.Int(42);
  scalar_fbb.Finish();

  flexbuffers::Builder bad_state_dtype_fbb;
  bad_state_dtype_fbb.Map([&]() { bad_state_dtype_fbb.Int("state_dtype", 1); });
  bad_state_dtype_fbb.Finish();

  flexbuffers::Builder bad_gate_type_fbb;
  bad_gate_type_fbb.Map(
      [&]() { bad_gate_type_fbb.Int("output_gate_type", 1); });
  bad_gate_type_fbb.Finish();

  auto build_map = [](auto fn) {
    flexbuffers::Builder fbb;
    fbb.Map([&]() { fn(fbb); });
    fbb.Finish();
    return fbb.GetBuffer();
  };

  struct Case {
    const char* name;
    std::vector<uint8_t> bytes;
    bool block_only = false;
  };
  const std::vector<Case> cases = {
      {"truncated_1", {0x01}},
      {"truncated_2", {0x01, 0x02}},
      {"invalid_byte_width", {0xFF, 0xFF, 0xFF, 0x08}},
      {"corrupted_map_offset", {0x7F, 0x00, 0x24, 0x01}},
      {"non_map_scalar", scalar_fbb.GetBuffer()},
      {"non_string_state_dtype", bad_state_dtype_fbb.GetBuffer()},
      {"non_string_output_gate_type", bad_gate_type_fbb.GetBuffer(),
       /*block_only=*/true},
      {"eps_double_overflow",
       build_map([](auto& fbb) { fbb.Double("eps", 1e300); }),
       /*block_only=*/true},
      {"eps_double_underflow",
       build_map([](auto& fbb) { fbb.Double("eps", 1e-300); }),
       /*block_only=*/true},
      {"eps_nan", build_map([](auto& fbb) {
         fbb.Double("eps", std::numeric_limits<double>::quiet_NaN());
       }),
       /*block_only=*/true},
      {"norm_eps_double_overflow",
       build_map([](auto& fbb) { fbb.Double("norm_eps", 1e300); }),
       /*block_only=*/true},
  };

  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    {
      GatedDeltaBlockModelOptions opts;
      opts.raw_attributes_override = c.bytes;
      GatedDeltaBlockModel model(shape, weights, opts);
      EXPECT_FALSE(model.IsDelegated());
    }
    if (!c.block_only) {
      GatedDeltaUpdateModelOptions opts;
      opts.raw_attributes_override = c.bytes;
      GatedDeltaUpdateModel model(shape, opts);
      EXPECT_FALSE(model.IsDelegated());
    }
  }

  // Empty attribute payloads are valid and fall back to default attributes.
  {
    GatedDeltaBlockModelOptions opts;
    opts.raw_attributes_override = std::vector<uint8_t>{};
    GatedDeltaBlockModel model(shape, weights, opts);
    EXPECT_TRUE(model.IsDelegated());
  }
  {
    GatedDeltaUpdateModelOptions opts;
    opts.raw_attributes_override = std::vector<uint8_t>{};
    GatedDeltaUpdateModel model(shape, opts);
    EXPECT_TRUE(model.IsDelegated());
  }
}

}  // namespace
}  // namespace ynnpack
}  // namespace tflite
