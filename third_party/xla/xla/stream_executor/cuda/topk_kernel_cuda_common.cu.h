#include "xla/stream_executor/kernel_symbol_registry.h"
/* Copyright 2023 The OpenXLA Authors.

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

#ifndef XLA_STREAM_EXECUTOR_CUDA_TOPK_KERNEL_CUDA_COMMON_CU_H_
#define XLA_STREAM_EXECUTOR_CUDA_TOPK_KERNEL_CUDA_COMMON_CU_H_

// This file contains bespoke and optimized implementation for TopK shapes. When
// adding support for new shapes/dtypes, you also need to modify the rewriter
// on topk_specializer.cc for these changes to be picked up.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "absl/base/casts.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/gpu/gpu_kernel_registry.h"
#include "xla/stream_executor/gpu/topk_kernel.h"
#include "xla/types.h"

#define WAVEFRONT_SIZE 32

namespace stream_executor::cuda {

enum class ShflType { kSync, kUp, kDown, kXor };

template <ShflType Type>
__device__ __forceinline__ uint32_t GpuShuffleWord(uint32_t val, uint32_t idx,
                                                   uint32_t allmsk) {
  if constexpr (Type == ShflType::kSync) {
    return __shfl_sync(allmsk, val, idx);
  } else if constexpr (Type == ShflType::kUp) {
    return __shfl_up_sync(allmsk, val, idx);
  } else if constexpr (Type == ShflType::kDown) {
    return __shfl_down_sync(allmsk, val, idx);
  } else {
    return __shfl_xor_sync(allmsk, val, idx);
  }
}

template <ShflType Type, class NT>
__device__ __forceinline__ NT GpuShuffle(NT val, uint32_t idx,
                                         uint32_t allmsk = 0xffffffffu) {
  static_assert(sizeof(NT) == 1 || sizeof(NT) == 2 || sizeof(NT) == 4 ||
                sizeof(NT) == 8);
  if constexpr (sizeof(NT) == 8) {
    uint64_t u = absl::bit_cast<uint64_t>(val);
    uint32_t lo = GpuShuffleWord<Type>(static_cast<uint32_t>(u), idx, allmsk);
    uint32_t hi =
        GpuShuffleWord<Type>(static_cast<uint32_t>(u >> 32), idx, allmsk);
    return absl::bit_cast<NT>((static_cast<uint64_t>(hi) << 32) | lo);
  } else if constexpr (sizeof(NT) == 4) {
    return absl::bit_cast<NT>(
        GpuShuffleWord<Type>(absl::bit_cast<uint32_t>(val), idx, allmsk));
  } else if constexpr (sizeof(NT) == 2) {
    uint32_t u = static_cast<uint32_t>(absl::bit_cast<uint16_t>(val));
    return absl::bit_cast<NT>(
        static_cast<uint16_t>(GpuShuffleWord<Type>(u, idx, allmsk)));
  } else {
    uint32_t u = static_cast<uint32_t>(absl::bit_cast<uint8_t>(val));
    return absl::bit_cast<NT>(
        static_cast<uint8_t>(GpuShuffleWord<Type>(u, idx, allmsk)));
  }
}

// Converts IEEE 754 floating-point keys (32-bit float and 16-bit bfloat16)
// to order-preserving unsigned integers. This establishes a well-defined total
// ordering, properly handling special values such as NaNs and signed zeroes
// during integer sorting.
namespace details {

template <typename T>
struct OrderedTraits {
  using Type = T;
  static __device__ __forceinline__ Type ToOrdered(T x) { return x; }
  static __device__ __forceinline__ T FromOrdered(Type val) { return val; }
};

template <>
struct OrderedTraits<float> {
  using Type = uint32_t;

  static __device__ __forceinline__ Type ToOrdered(float x) {
    uint32_t val = absl::bit_cast<uint32_t>(x);
    return (val & 0x80000000u) ? ~val : (val | 0x80000000u);
  }

  static __device__ __forceinline__ float FromOrdered(Type val) {
    uint32_t u = (val & 0x80000000u) ? (val ^ 0x80000000u) : ~val;
    return absl::bit_cast<float>(u);
  }
};

template <>
struct OrderedTraits<xla::bfloat16> {
  using Type = uint16_t;

  static __device__ __forceinline__ Type ToOrdered(xla::bfloat16 x) {
    uint16_t val = absl::bit_cast<uint16_t>(x);
    return (val & 0x8000u) ? static_cast<uint16_t>(~val)
                           : static_cast<uint16_t>(val | 0x8000u);
  }

  static __device__ __forceinline__ xla::bfloat16 FromOrdered(Type val) {
    uint16_t u = (val & 0x8000u) ? static_cast<uint16_t>(val ^ 0x8000u)
                                 : static_cast<uint16_t>(~val);
    return absl::bit_cast<xla::bfloat16>(u);
  }
};

template <>
struct OrderedTraits<xla::half> {
  using Type = uint16_t;

  static __device__ __forceinline__ Type ToOrdered(xla::half x) {
    uint16_t val = absl::bit_cast<uint16_t>(x);
    return (val & 0x8000u) ? static_cast<uint16_t>(~val)
                           : static_cast<uint16_t>(val | 0x8000u);
  }

  static __device__ __forceinline__ xla::half FromOrdered(Type val) {
    uint16_t u = (val & 0x8000u) ? static_cast<uint16_t>(val ^ 0x8000u)
                                 : static_cast<uint16_t>(~val);
    return absl::bit_cast<xla::half>(u);
  }
};

}  // namespace details

// Bitpacked total-order KV holder: packs `{OrderedKey, ~idx}` into a single
// `uint32_t` (when <= 32 bits, e.g. bf16/f16 + uint16_t) or `uint64_t` so
// `cmp` lowers to a single unsigned integer comparison with zero struct
// padding and register-clean warp shuffles.
template <typename T, typename V>
struct Descending {
  using OrderedKey = typename details::OrderedTraits<T>::Type;
  static_assert(std::is_unsigned_v<OrderedKey> && std::is_unsigned_v<V> &&
                sizeof(OrderedKey) + sizeof(V) <= sizeof(uint64_t));
  static constexpr bool kFits32 =
      sizeof(OrderedKey) + sizeof(V) <= sizeof(uint32_t);
  using Packed = std::conditional_t<kFits32, uint32_t, uint64_t>;
  static constexpr int kIdxBits = static_cast<int>(sizeof(V) * 8);

  struct KVT {
    Packed packed;
  };

  static __device__ __forceinline__ KVT Make(T x, V idx) {
    OrderedKey ok = details::OrderedTraits<T>::ToOrdered(x);
    Packed inv_idx = static_cast<Packed>(static_cast<V>(~idx));
    return {(static_cast<Packed>(ok) << kIdxBits) | inv_idx};
  }
  static __device__ __forceinline__ T Key(const KVT& kv) {
    return details::OrderedTraits<T>::FromOrdered(
        static_cast<OrderedKey>(kv.packed >> kIdxBits));
  }
  static __device__ __forceinline__ uint32_t Idx(const KVT& kv) {
    return static_cast<uint32_t>(static_cast<V>(~kv.packed));
  }

  __device__ __forceinline__ static bool cmp(const KVT& lhs, const KVT& rhs) {
    return lhs.packed > rhs.packed;
  }

  static __device__ __forceinline__ KVT ShflDown(const KVT& kv,
                                                 uint32_t offset) {
    return {GpuShuffle<ShflType::kDown>(kv.packed, offset)};
  }
};

template <typename T, typename V>
struct PartialOrderDescending {
  // Avoid 2-byte struct padding when pairing a 4-byte key with a 2-byte index.
  using IdxT =
      std::conditional_t<(sizeof(T) >= 4 && sizeof(V) < 4), uint32_t, V>;
  struct KVT {
    T key;
    IdxT idx;
  };

  static __device__ __forceinline__ KVT Make(T x, V idx) {
    return {x, static_cast<IdxT>(idx)};
  }
  static __device__ __forceinline__ T Key(const KVT& kv) { return kv.key; }
  static __device__ __forceinline__ uint32_t Idx(const KVT& kv) {
    return static_cast<uint32_t>(kv.idx);
  }

  __device__ __forceinline__ static bool cmp(const KVT& lhs, const KVT& rhs) {
    return lhs.key == rhs.key ? lhs.idx < rhs.idx : lhs.key > rhs.key;
  }

  static __device__ __forceinline__ KVT ShflDown(const KVT& kv,
                                                 uint32_t offset) {
    if constexpr (sizeof(KVT) == sizeof(uint32_t) &&
                  sizeof(T) + sizeof(IdxT) == sizeof(uint32_t)) {
      return absl::bit_cast<KVT>(
          GpuShuffle<ShflType::kDown>(absl::bit_cast<uint32_t>(kv), offset));
    } else {
      return {GpuShuffle<ShflType::kDown>(kv.key, offset),
              GpuShuffle<ShflType::kDown>(kv.idx, offset)};
    }
  }
};

// TopK implements a faster TopK for K < 16.
//
// To compute the final largest K elements, we shard the data threads and each
// of them computes the top k elements for the data in its slice. When all lanes
// in a warp are done with their TopK, we merge all the lane-local topks into
// lane 0 using warp-local reductions. The lane-local topk is computed at
// PerWarpTopK() and the warp reduction is computed in Reduce(). The warp-local
// results are stored in shared memory.
//
// Once all warps are done, we load all previously produced results into a
// single warp and repeat the reduction described above. This is implemented in
// MergeTopKs() and we reuse the Reduce() implementation described above. On
// MergeTopKs we also write the final results to the user-provided buffer.
//
// === Detailed Design
//
// The high level goals of this implementations are:
//  - Low latency for small N (i.e. kilobytes).
//  - High throughput for large N and/or large batch.
//
// Non-goals:
//  - K > 32. Register pressure will be too high.
//  - Sharding over multiple SMs. As explained later, we can use TopK's
//    structure to get this "for free".
//
// The core observation of this implementation is that reading/writing to main
// memory is the bottleneck in usual the Sort/TopK implementations and that for
// K<16 a linear scan with in-register data is faster than using a heap with
// shared memory, especially when K is a power of two.
//
// The heap for K=7 looks like:
//
//             a0
//        a1        a2
//      a3  a4    a5  a6
//
// When performing a push/pop, in the worst case scenario we need to compare it
// with the root, both of its children, and one of the two subtrees. This means
// that using a heap for K=7 only save us 2/7 comparison. Additionally, if the
// tree were unbalanced(e.g. K=8), we would not be able to unroll this
// computation.
//
// If we're using linear insertion, the worst case results in the full K
// comparisons comparisons, but with care all of those values can be kept in
// registers, replacing somewhat load/store instructions with movs. This
// performance are more than enough to surpass the heap.
//
// We split the data evenly over T (<=1024) threads, and use the algorithm above
// to maintain a sorted list of K elements in registers and perform linear
// insertions on every new element. Once a warp is done with their local slice,
// we reduce the slice-local data using shfl and the insertion described above,
// by adding the other lane's TopK results to the local lane. Once the warp is
// done, lane 0 writes its results to shared memory. This step has complexity:
//    theta(k * slice_size + k^2 * log2(k))
//
// On a second pass, we use a single warp to consume the results of the previous
// step and merge them into a final topk, using an analogous algorithm to what
// has been previously described. Complexity of this stage is:
//    theta(k^2 * log2(k)).
//
// This algorithm only uses a single block per batch dimension, but for large N,
// we can split the input into B batches of size N/B, calculate each of their
// topks and then compute a final topk, fixing the indices in the process.
//
// Future improvements:
//  - Use optimal sort/merge networks to reduce the complexity the algorithm and
//    allow better scaling past K=16. This is fairly tricky to implement
//    efficiently, so it was let out of v1.
//

template <size_t K, typename KT, typename VT,
          template <class, class> class Traits = Descending>
struct TopK {
  using Trait = Traits<KT, VT>;
  using KVT = typename Trait::KVT;

  __device__ __forceinline__ TopK(void* buffer, int num_outputs)
      : buffer_(reinterpret_cast<KVT*>(buffer)), num_outputs_(num_outputs) {}

  __device__ __forceinline__ uint32_t Idx(uint32_t i) {
    return blockDim.x * i + threadIdx.x;
  }

  // Compute a per-warp topk of a slice of data.
  __device__ __forceinline__ void PerWarpTopK(KT* key, int n) {
    KVT tmp[K];
    // TODO(doak): Use bitonic sort.
#pragma unroll
    for (int i = 0; i < static_cast<int>(K); i++) {
      tmp[i] = Trait::Make(key[Idx(i)], VT(Idx(i)));
    }
#pragma unroll
    for (int i = 0; i < static_cast<int>(K); i++) {
#pragma unroll
      for (int j = i + 1; j < static_cast<int>(K); j++) {
        KVT ti = tmp[i];
        KVT tj = tmp[j];
        bool res = Trait::cmp(ti, tj);
        tmp[i] = res ? ti : tj;
        tmp[j] = res ? tj : ti;
      }
    }
    constexpr uint32_t WarpSize = WAVEFRONT_SIZE;

    for (int idx = K; idx < n; idx++) {
      KVT kv = Trait::Make(key[Idx(idx)], VT(Idx(idx)));
      Push(tmp, kv);
    }
    Reduce(tmp, WarpSize);

    if (threadIdx.x % WarpSize != 0) {
      return;
    }
    int warp_id = threadIdx.x / WarpSize;
#pragma unroll
    for (int i = 0; i < static_cast<int>(K); i++) {
      buffer_[i * WarpSize + warp_id] = tmp[i];
    }
  }

  // Merge the per-warp topks into a single topk. The final data is written to
  // `keys` and `idxs`
  __device__ __forceinline__ void MergeTopKs(KT* keys, uint32_t* idxs) {
    constexpr uint32_t WarpSize = WAVEFRONT_SIZE;
    // Synchronize all warps before warp 0 reads per-warp results from
    // `buffer_`.
    __syncthreads();
    // We only use one warp for this step.
    if (threadIdx.x >= WarpSize) {
      return;
    }
    KVT tmp[K];
#pragma unroll
    for (int i = 0; i < static_cast<int>(K); i++) {
      tmp[i] = buffer_[i * WarpSize + threadIdx.x];
    }
    Reduce(tmp, blockDim.x / WarpSize);
    if (threadIdx.x != 0) {
      return;
    }
#pragma unroll
    for (int i = 0; i < static_cast<int>(K); ++i) {
      if (i < num_outputs_) {
        keys[i] = Trait::Key(tmp[i]);
        idxs[i] = Trait::Idx(tmp[i]);
      }
    }
  }

  // Merge `tmp` (a reverse-sorted array) from (0, `num_lanes`) lanes. The
  // resulting array is stored in the tmp array of lane 0. For all other lanes,
  // `tmp` is unspecified after this function is called.
  __device__ __forceinline__ void Reduce(KVT tmp[K], int num_lanes) {
    constexpr uint32_t WarpSize = WAVEFRONT_SIZE;
    int lane_id = threadIdx.x % WarpSize;
    for (int offset = num_lanes / 2; offset > 0; offset /= 2) {
#pragma unroll
      for (int i = 0; i < static_cast<int>(K); i++) {
        KVT kv = Trait::ShflDown(tmp[i], offset);
        if (lane_id >= offset) {
          continue;
        }
        Push(tmp, kv);
      }
    }
  }

  // Given a K-array of previously reverse-sorted KVTs, add kv to it and
  // remove the smallest element of the resulting array. Preserves the sorted
  // order of `tmp`.
  // We are careful to write this code in a way that nvcc/ptxas will use
  // predication rather than branching. If we don't get this right, then we
  // can greatly expands the code size of the generated PTX and SASS by
  // tens of thousands of instructions. This increased the size of the
  // compressed JAX wheel by 25MiB, so be very careful to check the generated
  // code size when changing this function.
  static __device__ __forceinline__ void Push(KVT tmp[K], const KVT& kv) {
    bool p = Trait::cmp(tmp[K - 1], kv);
    tmp[K - 1] = p ? tmp[K - 1] : kv;
#pragma unroll
    for (int i = static_cast<int>(K) - 2; i >= 0; --i) {
      // Note: even though we could exit early as soon as the first time we
      // see a value greater than kv, we don't do this because it makes nvcc
      // generate terrible code.
      bool p = Trait::cmp(tmp[i], kv);
      auto t = tmp[i];
      tmp[i] = p ? tmp[i] : tmp[i + 1];
      tmp[i + 1] = p ? tmp[i + 1] : t;
    }
  }

  KVT* buffer_;
  int num_outputs_;
};

// This shared memory buffer needs to be declared outside of the templated
// Run(), as otherwise it would generate name conflicts from the multiple
// instantiations of Run() from the multiple monomorphizations of Run().
extern __device__ __shared__ uint64_t shmem[];

template <size_t K, typename KT, typename VT>
__launch_bounds__(stream_executor::gpu::kTopKMaxThreadsPerBlock, 1) __global__
    void Run(KT* data, int n, KT* result, uint32_t* result_idxs, int k) {
  TopK<K, KT, VT> obj(shmem, k);

  const size_t bidx = blockIdx.x;
  auto in = data + static_cast<size_t>(n) * bidx;
  auto vals_out = result + static_cast<size_t>(k) * bidx;
  auto idxs_out = result_idxs + static_cast<size_t>(k) * bidx;
  int slice_size = n / blockDim.x;
  if (threadIdx.x < n % blockDim.x) {
    slice_size++;
  }

  obj.PerWarpTopK(in, slice_size);
  obj.MergeTopKs(vals_out, idxs_out);
}

template <size_t K, typename KT, typename VT>
__launch_bounds__(stream_executor::gpu::kTopKMaxThreadsPerBlock, 1) __global__
    void RunPartialOrder(KT* data, int n, KT* result, uint32_t* result_idxs,
                         int k) {
  TopK<K, KT, VT, PartialOrderDescending> obj(shmem, k);

  const size_t bidx = blockIdx.x;
  auto in = data + static_cast<size_t>(n) * bidx;
  auto vals_out = result + static_cast<size_t>(k) * bidx;
  auto idxs_out = result_idxs + static_cast<size_t>(k) * bidx;
  int slice_size = n / blockDim.x;
  if (threadIdx.x < n % blockDim.x) {
    slice_size++;
  }

  obj.PerWarpTopK(in, slice_size);
  obj.MergeTopKs(vals_out, idxs_out);
}

#define KERNEL_TRAIT(K_VAL, TYPE, VT) \
  stream_executor::gpu::TopKTotalOrderKernel<K_VAL, TYPE, VT>
#define REGISTER_TOPK_TOTAL_ORDER_KERNEL(K_VAL, TYPE, VT)                     \
  GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(                             \
      TopKKernelCuda_K##K_VAL##_##TYPE##_##VT, KERNEL_TRAIT(K_VAL, TYPE, VT), \
      stream_executor::cuda::kCudaPlatformId, ([](size_t arity) {             \
        return stream_executor::KernelLoaderSpec::                            \
            CreateSerializableInProcessSymbolSpec(                            \
                /*persistent_kernel_name=*/"topk_k" #K_VAL "_" #TYPE "_" #VT, \
                absl::bit_cast<void*>(&Run<K_VAL, TYPE, VT>),                 \
                "topk_k" #K_VAL "_" #TYPE "_" #VT, arity);                    \
      }));                                                                    \
  KERNEL_SYMBOL_REGISTRY_REGISTER_SYMBOL_STATICALLY(                          \
      topk_k##K_VAL##_##TYPE##_##VT, stream_executor::cuda::kCudaPlatformId,  \
      (&Run<K_VAL, TYPE, VT>));

#define PARTIAL_ORDER_KERNEL_TRAIT(K_VAL, TYPE, VT) \
  stream_executor::gpu::TopKPartialOrderKernel<K_VAL, TYPE, VT>
#define REGISTER_TOPK_PARTIAL_ORDER_KERNEL(K_VAL, TYPE, VT)               \
  GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(                         \
      TopKPartialOrderKernelCuda_K##K_VAL##_##TYPE##_##VT,                \
      PARTIAL_ORDER_KERNEL_TRAIT(K_VAL, TYPE, VT),                        \
      stream_executor::cuda::kCudaPlatformId, ([](size_t arity) {         \
        return stream_executor::KernelLoaderSpec::                        \
            CreateSerializableInProcessSymbolSpec(                        \
                /*persistent_kernel_name=*/"topk_partial_order_k" #K_VAL  \
                                           "_" #TYPE "_" #VT,             \
                absl::bit_cast<void*>(&RunPartialOrder<K_VAL, TYPE, VT>), \
                "topk_partial_order_k" #K_VAL "_" #TYPE "_" #VT, arity);  \
      }));                                                                \
  KERNEL_SYMBOL_REGISTRY_REGISTER_SYMBOL_STATICALLY(                      \
      topk_partial_order_k##K_VAL##_##TYPE##_##VT,                        \
      stream_executor::cuda::kCudaPlatformId,                             \
      (&RunPartialOrder<K_VAL, TYPE, VT>));

}  // namespace stream_executor::cuda

#endif  // XLA_STREAM_EXECUTOR_CUDA_TOPK_KERNEL_CUDA_COMMON_CU_H_
