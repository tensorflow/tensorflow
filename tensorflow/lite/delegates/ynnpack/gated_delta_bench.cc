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
#include <initializer_list>
#include <iostream>
#include <streambuf>
#include <vector>

#include "benchmark/benchmark.h"  // from @com_google_benchmark
#include "Eigen/Core"  // from @eigen_archive
#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/delegates/ynnpack/gated_delta_model.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
namespace ynnpack {
namespace {

// Single-layer shapes:
//   - Qwen3.5-0.8B linear-attention layer: H_k=16, H_v=16, D_k=128, D_v=128
//   - GQA linear-attention layer:          H_k=4,  H_v=16, D_k=128, D_v=128
constexpr GatedDeltaShape kBenchShapes[] = {
    {/*b=*/1, /*h_k=*/16, /*h_v=*/16, /*t=*/1, /*d_k=*/128, /*d_v=*/128},
    {/*b=*/1, /*h_k=*/4, /*h_v=*/16, /*t=*/1, /*d_k=*/128, /*d_v=*/128},
};

struct BenchConfig {
  GatedDeltaShape shape;
  int num_threads = 1;
};

BenchConfig ParseBenchConfig(const benchmark::State& state) {
  return {
      GatedDeltaShape{
          /*b=*/1,
          /*h_k=*/static_cast<int>(state.range(1)),
          /*h_v=*/static_cast<int>(state.range(2)),
          /*t=*/static_cast<int>(state.range(0)),
          /*d_k=*/static_cast<int>(state.range(3)),
          /*d_v=*/static_cast<int>(state.range(4)),
      },
      /*num_threads=*/static_cast<int>(state.range(5)),
  };
}

// `SingleOpModel::ApplyDelegate` writes warnings to `std::cout` via
// `TFLITE_LOG`, which breaks `--benchmark_format=json` / benchy parsing.
// Redirect `std::cout` to `std::cerr` while running each benchmark body.
class ScopedCoutToCerr {
 public:
  ScopedCoutToCerr() : saved_(std::cout.rdbuf(std::cerr.rdbuf())) {}
  ~ScopedCoutToCerr() { std::cout.rdbuf(saved_); }

  ScopedCoutToCerr(const ScopedCoutToCerr&) = delete;
  ScopedCoutToCerr& operator=(const ScopedCoutToCerr&) = delete;

 private:
  std::streambuf* saved_;
};

// Single-threaded FP32 Eigen recurrent baseline for `gated_delta_update`.
TfLiteStatus EigenRecurrentGduEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteTensor& q_t = context->tensors[node->inputs->data[0]];
  const TfLiteTensor& k_t = context->tensors[node->inputs->data[1]];
  const TfLiteTensor& v_t = context->tensors[node->inputs->data[2]];
  const TfLiteTensor& beta_t = context->tensors[node->inputs->data[3]];
  const TfLiteTensor& g_t = context->tensors[node->inputs->data[4]];
  const TfLiteTensor& state_t = context->tensors[node->inputs->data[5]];
  TfLiteTensor& out_t = context->tensors[node->outputs->data[0]];
  TfLiteTensor& new_state_t = context->tensors[node->outputs->data[1]];

  const int B = v_t.dims->data[0];
  const int H_v = v_t.dims->data[1];
  const int T = v_t.dims->data[2];
  const int D_v = v_t.dims->data[3];
  const int H_k = q_t.dims->data[1];
  const int D_k = q_t.dims->data[3];
  const int g_ratio = H_v / H_k;

  using Matrix =
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using Vector = Eigen::Matrix<float, Eigen::Dynamic, 1>;

  Vector kv_mem(D_v);
  Vector delta(D_v);

  for (int bh = 0; bh < B * H_v; ++bh) {
    const int b = bh / H_v;
    const int h = bh % H_v;
    const int bh_k = b * H_k + (h / g_ratio);

    Eigen::Map<const Matrix> s_in(state_t.data.f + bh * D_k * D_v, D_k, D_v);
    Eigen::Map<Matrix> s_out(new_state_t.data.f + bh * D_k * D_v, D_k, D_v);
    s_out = s_in;

    const float* q_ptr = q_t.data.f + bh_k * T * D_k;
    const float* k_ptr = k_t.data.f + bh_k * T * D_k;
    const float* v_ptr = v_t.data.f + bh * T * D_v;
    const float* beta_ptr = beta_t.data.f + bh * T;
    const float* g_ptr = g_t.data.f + bh * T;
    float* o_ptr = out_t.data.f + bh * T * D_v;

    for (int t = 0; t < T; ++t) {
      const float g_val = std::min(g_ptr[t], 0.0f);
      const float beta_val = std::max(beta_ptr[t], 0.0f);
      s_out *= std::exp(g_val);

      Eigen::Map<const Vector> k_vec(k_ptr + t * D_k, D_k);
      Eigen::Map<const Vector> q_vec(q_ptr + t * D_k, D_k);
      Eigen::Map<const Vector> v_vec(v_ptr + t * D_v, D_v);
      Eigen::Map<Vector> o_vec(o_ptr + t * D_v, D_v);

      kv_mem.noalias() = s_out.transpose() * k_vec;
      delta.noalias() = (v_vec - kv_mem) * beta_val;
      s_out.noalias() += k_vec * delta.transpose();
      o_vec.noalias() = s_out.transpose() * q_vec;
    }
  }
  return kTfLiteOk;
}

TfLiteRegistration* Register_EigenRecurrentGatedDeltaUpdate() {
  static TfLiteRegistration reg = {
      /*.init=*/nullptr,
      /*.free=*/nullptr,
      /*.prepare=*/GatedDeltaUpdatePrepare,
      /*.invoke=*/EigenRecurrentGduEval,
      /*.profiling_string=*/nullptr,
      /*.builtin_code=*/tflite::BuiltinOperator_CUSTOM,
      /*.custom_name=*/"gated_delta_update",
      /*.version=*/1,
  };
  return &reg;
}

// Computes single-layer GDU FLOPs (exact recurrent GEMV/rank-1 FLOPs when
// `chunked == false` or `T == 1`; exact Chunked WY GEMM FLOPs when `chunked &&
// T > 1`, matching `gated_delta.cc`).
double ComputeGduFlops(const GatedDeltaShape& shape, bool chunked) {
  const double bh = static_cast<double>(shape.b) * shape.h_v;
  if (!chunked || shape.t == 1) {
    // Per step: k^T S (2*Dk*Dv) + k*delta^T (2*Dk*Dv) + q^T S (2*Dk*Dv).
    return 6.0 * bh * shape.t * shape.d_k * shape.d_v;
  }
  const int C = (shape.t <= 16) ? 16 : ((shape.t <= 32) ? 32 : 64);
  const int N = (shape.t + C - 1) / C;
  const double M = bh * N;
  const double c = static_cast<double>(C);
  const double dk = static_cast<double>(shape.d_k);
  const double dv = static_cast<double>(shape.d_v);

  // Stage A: cumsum + KK^T + block_inv + A@v + A@k + QK^T.
  double inv_flops = (c / 16.0) * 6.0 * 2.0 * 16.0 * 16.0 * 16.0;
  for (int blk = 16; blk < C; blk *= 2) {
    const double pairs = static_cast<double>(C / (2 * blk));
    const double b = static_cast<double>(blk);
    inv_flops += pairs * 2.0 * (2.0 * b * b * b);
  }
  const double stage_a = M * (2.0 * c * c +       // cumsum
                              2.0 * c * c * dk +  // KK^T
                              inv_flops +         // (I + L)^{-1}
                              2.0 * c * dv * c +  // A @ v_beta
                              2.0 * c * dk * c +  // A @ k_beta_exp
                              2.0 * c * c * dk);  // QK^T
  // Stage B: [q_exp; k_cumdecay] @ S + attn_intra @ v_new + k_scaled^T @ v_new.
  const double stage_b = M * (2.0 * (2.0 * c) * dv * dk +  // inter_both
                              2.0 * c * dv * c +           // attn_intra @ v_new
                              2.0 * dk * dv * c);          // k_scaled^T @ v_new
  return stage_a + stage_b;
}

template <typename ModelT>
void RunTimedLoop(benchmark::State& state, ModelT& model,
                  const GatedDeltaShape& shape, bool chunked) {
  if (model.Invoke() != kTfLiteOk) {
    state.SkipWithError("Warmup Invoke failed");
    return;
  }

  for (auto _ : state) {
    if (model.Invoke() != kTfLiteOk) {
      state.SkipWithError("Invoke failed");
      return;
    }
  }

  const double flops = ComputeGduFlops(shape, chunked);
  state.counters["FLOP"] =
      benchmark::Counter(static_cast<double>(state.iterations()) * flops,
                         benchmark::Counter::kIsRate);
  state.counters["tokens"] =
      benchmark::Counter(static_cast<double>(state.iterations()) *
                             static_cast<double>(shape.b * shape.t),
                         benchmark::Counter::kIsRate);
}

void BenchGatedDeltaUpdate(benchmark::State& state, bool use_delegate) {
  ScopedCoutToCerr redirect_tflite_logs;
  const BenchConfig cfg = ParseBenchConfig(state);
  const GatedDeltaUpdateInputs inputs = MakeRandomUpdateInputs(cfg.shape, 100u);

  GatedDeltaUpdateModelOptions opts;
  opts.use_delegate = use_delegate;
  opts.static_shape = true;
  opts.num_threads = cfg.num_threads;
  opts.register_op = use_delegate ? Register_FailingGatedDeltaUpdate
                                  : Register_EigenRecurrentGatedDeltaUpdate;
  GatedDeltaUpdateModel model(cfg.shape, opts);
  if (use_delegate && !model.IsDelegated()) {
    state.SkipWithError("Expected gated_delta_update to be delegated");
    return;
  }

  model.PopulateInputs(inputs);
  RunTimedLoop(state, model, cfg.shape, /*chunked=*/use_delegate);
}

void BenchGatedDeltaBlock(benchmark::State& state) {
  ScopedCoutToCerr redirect_tflite_logs;
  const BenchConfig cfg = ParseBenchConfig(state);
  const GatedDeltaBlockInputs inputs = MakeRandomBlockInputs(cfg.shape, 200u);
  const std::vector<float> valid_mask(
      static_cast<size_t>(cfg.shape.b) * cfg.shape.t, 1.0f);

  GatedDeltaBlockModelOptions opts;
  opts.with_valid_mask = true;
  opts.static_shape = true;
  opts.num_threads = cfg.num_threads;
  GatedDeltaBlockModel model(cfg.shape, inputs, opts);
  if (!model.IsDelegated()) {
    state.SkipWithError("Expected odml.gated_delta_block to be delegated");
    return;
  }

  model.PopulateInputs(inputs, &valid_mask);
  RunTimedLoop(state, model, cfg.shape, /*chunked=*/true);
}

void ConfigureBenchmark(benchmark::Benchmark* b,
                        std::initializer_list<int> seqs,
                        std::initializer_list<int> threads) {
  b->ArgNames({"seq", "hk", "hv", "dk", "dv", "threads"});
  b->UseRealTime();
  b->MeasureProcessCPUTime();
  b->Unit(benchmark::TimeUnit::kMillisecond);
  for (const GatedDeltaShape& sh : kBenchShapes) {
    for (int seq : seqs) {
      for (int nt : threads) {
        b->Args({seq, sh.h_k, sh.h_v, sh.d_k, sh.d_v, nt});
      }
    }
  }
}

void PrefillArguments(benchmark::Benchmark* b) {
  ConfigureBenchmark(b, {128, 1024}, {1, 4, 8});
}

void DecodeArguments(benchmark::Benchmark* b) {
  ConfigureBenchmark(b, {1}, {1, 4});
}

void RecurrentRefArguments(benchmark::Benchmark* b) {
  ConfigureBenchmark(b, {1, 128, 1024}, {1});
}

BENCHMARK(BenchGatedDeltaBlock)
    ->Name("GatedDeltaBlockPrefill")
    ->Apply(PrefillArguments);
BENCHMARK(BenchGatedDeltaBlock)
    ->Name("GatedDeltaBlockDecode")
    ->Apply(DecodeArguments);
BENCHMARK_CAPTURE(BenchGatedDeltaUpdate, Prefill, /*use_delegate=*/true)
    ->Name("GatedDeltaUpdatePrefill")
    ->Apply(PrefillArguments);
BENCHMARK_CAPTURE(BenchGatedDeltaUpdate, Decode, /*use_delegate=*/true)
    ->Name("GatedDeltaUpdateDecode")
    ->Apply(DecodeArguments);
BENCHMARK_CAPTURE(BenchGatedDeltaUpdate, RecurrentRef, /*use_delegate=*/false)
    ->Name("GatedDeltaUpdateRecurrentRef")
    ->Apply(RecurrentRefArguments);

}  // namespace
}  // namespace ynnpack
}  // namespace tflite
