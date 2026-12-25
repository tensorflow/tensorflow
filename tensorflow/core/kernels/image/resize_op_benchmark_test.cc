/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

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

#include "absl/strings/string_view.h"
#include "benchmark/benchmark.h"  // from @com_google_benchmark
#include "xla/tsl/platform/status.h"
#include "tensorflow/core/common_runtime/kernel_benchmark_testlib.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/graph/graph.h"
#include "tensorflow/core/graph/node_builder.h"
#include "tensorflow/core/graph/testlib.h"

namespace tensorflow {

template <typename T>
static Graph* Resize(const char* algorithm, int batches, int in_h, int in_w,
                     int channels, int out_h, int out_w,
                     bool half_pixel_centers) {
  Graph* g = new Graph(OpRegistry::Global());
  Tensor in(DataTypeToEnum<T>::value,
            TensorShape({batches, in_h, in_w, channels}));
  in.flat<T>().setRandom();

  Tensor out_size(DT_INT32, TensorShape({2}));
  auto out_size_flat = out_size.flat<int32_t>();
  out_size_flat(0) = out_h;
  out_size_flat(1) = out_w;

  NodeBuilder builder(g->NewName("n"), algorithm);
  builder.Input(test::graph::Constant(g, in))
      .Input(test::graph::Constant(g, out_size));
  if (half_pixel_centers) {
    builder.Attr("half_pixel_centers", true);
  }
  Node* ret;
  TF_CHECK_OK(builder.Finalize(g, &ret));
  return g;
}

#define BM_ResizeDev(DEVICE, ALGORITHM, B, W, H)                             \
  static void BM_Resize_##ALGORITHM##_##DEVICE##_##B##_##W##_##H(            \
      benchmark::State& state) {                                             \
    test::Benchmark(                                                         \
        #DEVICE, Resize<float>(#ALGORITHM, B, W, H, 3, W * 2, H * 2, false), \
        /*old_benchmark_api*/ false)                                         \
        .Run(state);                                                         \
    state.SetItemsProcessed(state.iterations() * B * W * H * 3);             \
  }                                                                          \
  BENCHMARK(BM_Resize_##ALGORITHM##_##DEVICE##_##B##_##W##_##H)

BM_ResizeDev(cpu, ResizeNearestNeighbor, 10, 499, 499);
BM_ResizeDev(cpu, ResizeBilinear, 10, 499, 499);

template <typename T>
static void RunResizeBenchmark(benchmark::State& state, const char* algorithm) {
  const int batches = state.range(0);
  const int in_h = state.range(1);
  const int in_w = state.range(2);
  const int out_h = state.range(3);
  const int out_w = state.range(4);
  const int channels = state.range(5);
  const bool half_pixel_centers =
      (absl::string_view(algorithm) != "ResizeArea");
  test::Benchmark("cpu",
                  Resize<T>(algorithm, batches, in_h, in_w, channels, out_h,
                            out_w, half_pixel_centers),
                  /*old_benchmark_api=*/false)
      .Run(state);
  const int64_t pixels =
      static_cast<int64_t>(batches) * std::max(in_h * in_w, out_h * out_w);
  state.SetItemsProcessed(state.iterations() * pixels * channels);
}

static void BM_ResizeF32(benchmark::State& state, const char* algorithm) {
  RunResizeBenchmark<float>(state, algorithm);
}

static void BM_ResizeU8(benchmark::State& state, const char* algorithm) {
  RunResizeBenchmark<uint8_t>(state, algorithm);
}

static void AddResizeConfigs(benchmark::internal::Benchmark* b) {
  b->ArgNames({"B", "in_h", "in_w", "out_h", "out_w", "C"})
      ->UseRealTime()
      ->MeasureProcessCPUTime();
  // Square 4x upscale & downscale across C = 1, 3, 4 (B = 1).
  for (int c : {1, 3, 4}) {
    b->Args({1, 256, 256, 1024, 1024, c});
    b->Args({1, 1024, 1024, 256, 256, c});
  }
  // Same resolutions with B = 4 for direct batch-size comparison.
  b->Args({4, 256, 256, 1024, 1024, 3});
  b->Args({4, 1024, 1024, 256, 256, 3});
  // Large 4K square upscale & downscale.
  b->Args({1, 512, 512, 4096, 4096, 3});
  b->Args({1, 4096, 4096, 512, 512, 3});
  // Non-square 16:9 downscale (1080p) & upscale (4K).
  b->Args({1, 1080, 1920, 256, 256, 3});
  b->Args({1, 256, 448, 2160, 3840, 3});
}

static void AddUint8Configs(benchmark::internal::Benchmark* b) {
  b->ArgNames({"B", "in_h", "in_w", "out_h", "out_w", "C"})
      ->UseRealTime()
      ->MeasureProcessCPUTime();
  b->Args({1, 1024, 1024, 256, 256, 3});
  b->Args({4, 1024, 1024, 256, 256, 3});
}

static void AddBilinearExtraF32Configs(benchmark::internal::Benchmark* b) {
  // Multi-channel feature-map downscale and upscale (dynamic channels).
  for (int c : {16, 64}) {
    b->Args({1, 256, 256, 128, 128, c});
    b->Args({1, 128, 128, 256, 256, c});
  }
}

static void AddBilinearExtraU8Configs(benchmark::internal::Benchmark* b) {
  // Square 4x downscale & upscale across C = 1, 3, 4 (C = 3 downscale is
  // already included in AddUint8Configs).
  for (int c : {1, 4}) {
    b->Args({1, 1024, 1024, 256, 256, c});
    b->Args({1, 256, 256, 1024, 1024, c});
  }
  b->Args({1, 256, 256, 1024, 1024, 3});
  // Non-square camera downscales and narrow width.
  b->Args({1, 1080, 1920, 256, 256, 3});
  b->Args({1, 1280, 1920, 640, 960, 3});
  b->Args({1, 64, 17, 32, 9, 3});
}

BENCHMARK_CAPTURE(BM_ResizeF32, ResizeArea, "ResizeArea")
    ->Apply(AddResizeConfigs);
BENCHMARK_CAPTURE(BM_ResizeF32, ResizeBicubic, "ResizeBicubic")
    ->Apply(AddResizeConfigs);
BENCHMARK_CAPTURE(BM_ResizeF32, ResizeNearestNeighbor, "ResizeNearestNeighbor")
    ->Apply(AddResizeConfigs);
BENCHMARK_CAPTURE(BM_ResizeF32, ResizeBilinear, "ResizeBilinear")
    ->Apply(AddResizeConfigs)
    ->Apply(AddBilinearExtraF32Configs);

BENCHMARK_CAPTURE(BM_ResizeU8, ResizeArea, "ResizeArea")
    ->Apply(AddUint8Configs);
BENCHMARK_CAPTURE(BM_ResizeU8, ResizeBicubic, "ResizeBicubic")
    ->Apply(AddUint8Configs);
BENCHMARK_CAPTURE(BM_ResizeU8, ResizeNearestNeighbor, "ResizeNearestNeighbor")
    ->Apply(AddUint8Configs);
BENCHMARK_CAPTURE(BM_ResizeU8, ResizeBilinear, "ResizeBilinear")
    ->Apply(AddUint8Configs)
    ->Apply(AddBilinearExtraU8Configs);

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
BM_ResizeDev(gpu, ResizeNearestNeighbor, 10, 499, 499);
BM_ResizeDev(gpu, ResizeBilinear, 10, 499, 499);
#endif

}  // namespace tensorflow
