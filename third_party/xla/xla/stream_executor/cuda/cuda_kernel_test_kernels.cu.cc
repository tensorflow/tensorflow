/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/stream_executor/cuda/cuda_kernel_test_kernels.h"

#include "xla/stream_executor/kernel_spec.h"

namespace stream_executor::gpu {
namespace {

template <int kVariant>
__global__ void L1ReuseSmallSmemKernel(const float4* __restrict__ data,
                                       float* out) {
  extern __shared__ float l1_smem[];
  constexpr int kNumVecs = 128 * 1024 / sizeof(float4);
  constexpr int kMask = kNumVecs - 1;
  constexpr int kIters = 512;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int iter = 0; iter < kIters; ++iter) {
    const int base = (iter * blockDim.x) & kMask;
    for (int i = threadIdx.x; i < kNumVecs; i += blockDim.x) {
      const float4 v = data[(base + i) & kMask];
      acc.x = acc.x * 0.999999f + v.x;
      acc.y = acc.y * 0.999999f + v.y;
      acc.z = acc.z * 0.999999f + v.z;
      acc.w = acc.w * 0.999999f + v.w;
    }
  }
  l1_smem[threadIdx.x] = acc.x + acc.y + acc.z + acc.w;
  __syncthreads();
  if (threadIdx.x == 0) {
    out[blockIdx.x] = l1_smem[0];
  }
}

}  // namespace

KernelLoaderSpec GetL1ReuseSmallSmemKernelSpec(bool prefer_shared_variant) {
  void* sym = prefer_shared_variant
                  ? reinterpret_cast<void*>(L1ReuseSmallSmemKernel<1>)
                  : reinterpret_cast<void*>(L1ReuseSmallSmemKernel<0>);
  return KernelLoaderSpec::CreateInProcessSymbolSpec(
      sym, "L1ReuseSmallSmemKernel", /*arity=*/2);
}

}  // namespace stream_executor::gpu
