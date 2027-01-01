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

#include <cstdint>

#include "benchmark/benchmark.h"  // from @com_google_benchmark
#include "xla/tsl/platform/status.h"
#include "tensorflow/core/common_runtime/kernel_benchmark_testlib.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/graph/graph.h"
#include "tensorflow/core/graph/node_builder.h"
#include "tensorflow/core/graph/testlib.h"

namespace tensorflow {
namespace {

struct ScaleAndTranslateConfig {
  int batch;
  int in_h;
  int in_w;
  int out_h;
  int out_w;
  const char* kernel_type = nullptr;
  bool antialias = true;
  float scale_h = 0.0f;
  float scale_w = 0.0f;
};

void RunScaleAndTranslateBenchmark(benchmark::State& state,
                                   const ScaleAndTranslateConfig& config) {
  auto* g = new Graph(OpRegistry::Global());
  Tensor in(DT_FLOAT, TensorShape({config.batch, config.in_h, config.in_w, 3}));
  in.flat<float>().setRandom();
  Tensor size(DT_INT32, TensorShape({2}));
  size.flat<int32_t>()(0) = config.out_h;
  size.flat<int32_t>()(1) = config.out_w;
  Tensor scale(DT_FLOAT, TensorShape({2}));
  scale.flat<float>()(0) = (config.scale_h > 0.0f)
                               ? config.scale_h
                               : static_cast<float>(config.out_h) / config.in_h;
  scale.flat<float>()(1) = (config.scale_w > 0.0f)
                               ? config.scale_w
                               : static_cast<float>(config.out_w) / config.in_w;
  Tensor translate(DT_FLOAT, TensorShape({2}));
  translate.flat<float>()(0) = 0.0f;
  translate.flat<float>()(1) = 0.0f;
  NodeBuilder builder(g->NewName("n"), "ScaleAndTranslate");
  builder.Input(test::graph::Constant(g, in))
      .Input(test::graph::Constant(g, size))
      .Input(test::graph::Constant(g, scale))
      .Input(test::graph::Constant(g, translate))
      .Attr("antialias", config.antialias);
  if (config.kernel_type != nullptr) {
    builder.Attr("kernel_type", config.kernel_type);
  }
  Node* ret;
  TF_CHECK_OK(builder.Finalize(g, &ret));
  test::Benchmark("cpu", g).Run(state);
}

void BM_ScaleAndTranslateOp(benchmark::State& state) {
  RunScaleAndTranslateBenchmark(state, {
                                           .batch = 1,
                                           .in_h = 768,
                                           .in_w = 768,
                                           .out_h = 772,
                                           .out_w = 772,
                                           .kernel_type = nullptr,
                                           .antialias = true,
                                           .scale_h = 1.0052f,
                                           .scale_w = 1.0052f,
                                       });
}

BENCHMARK(BM_ScaleAndTranslateOp)->UseRealTime()->MeasureProcessCPUTime();

void BM_ScaleAndTranslate(benchmark::State& state, const char* kernel_type) {
  RunScaleAndTranslateBenchmark(state,
                                {
                                    .batch = static_cast<int>(state.range(0)),
                                    .in_h = static_cast<int>(state.range(1)),
                                    .in_w = static_cast<int>(state.range(2)),
                                    .out_h = static_cast<int>(state.range(3)),
                                    .out_w = static_cast<int>(state.range(4)),
                                    .kernel_type = kernel_type,
                                    .antialias = state.range(5) != 0,
                                });
}

void AddScaleTranslateConfigs(benchmark::internal::Benchmark* b) {
  b->ArgNames({"B", "in_h", "in_w", "out_h", "out_w", "aa"})
      ->UseRealTime()
      ->MeasureProcessCPUTime();
  // Square 4x upscale & downscale (B = 1 and B = 4).
  b->Args({1, 256, 256, 1024, 1024, 0});
  b->Args({4, 256, 256, 1024, 1024, 0});
  b->Args({1, 1024, 1024, 256, 256, 1});
  b->Args({4, 1024, 1024, 256, 256, 1});
  // Non-square 1080p 16:9 downscale.
  b->Args({1, 1080, 1920, 256, 256, 1});
}

BENCHMARK_CAPTURE(BM_ScaleAndTranslate, Keyscubic, "keyscubic")
    ->Apply(AddScaleTranslateConfigs);
BENCHMARK_CAPTURE(BM_ScaleAndTranslate, Lanczos3, "lanczos3")
    ->Apply(AddScaleTranslateConfigs);

}  // namespace
}  // namespace tensorflow
