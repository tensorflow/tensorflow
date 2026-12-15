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

#include <cstddef>
#include <cstdint>

#include "rocm/include/hip/hip_runtime.h"
#include "rocm/include/hipcub/backend/rocprim/device/device_radix_sort.hpp"
#include "rocm/include/hipcub/backend/rocprim/device/device_segmented_radix_sort.hpp"
#include "rocm/include/rocprim/iterator/counting_iterator.hpp"
#include "rocm/include/rocprim/iterator/transform_iterator.hpp"
#include "xla/stream_executor/rocm/cub_sort_kernel_rocm.h"

namespace stream_executor {
namespace rocm {
namespace {

// Start offset of segment `i` of equally sized segments.
struct SegmentOffset {
  int segment_size;
  __host__ __device__ int operator()(int i) const { return i * segment_size; }
};

using SegmentOffsetIterator =
    rocprim::transform_iterator<rocprim::counting_iterator<int>, SegmentOffset,
                                int>;

SegmentOffsetIterator SegmentBegins(int segment_size) {
  return SegmentOffsetIterator(rocprim::counting_iterator<int>(0),
                               SegmentOffset{segment_size});
}

SegmentOffsetIterator SegmentEnds(int segment_size) {
  return SegmentOffsetIterator(rocprim::counting_iterator<int>(1),
                               SegmentOffset{segment_size});
}

template <typename KeyT>
hipError_t CubSortKeysImpl(void* d_temp_storage, size_t& temp_bytes,
                           const void* d_keys_in, void* d_keys_out,
                           size_t num_items, bool descending,
                           hipStream_t stream) {
  auto err =
      descending
          ? hipcub::DeviceRadixSort::SortKeysDescending<KeyT>(
                d_temp_storage, temp_bytes, static_cast<const KeyT*>(d_keys_in),
                static_cast<KeyT*>(d_keys_out), num_items, /*begin_bit=*/0,
                /*end_bit=*/sizeof(KeyT) * 8, stream)
          : hipcub::DeviceRadixSort::SortKeys<KeyT>(
                d_temp_storage, temp_bytes, static_cast<const KeyT*>(d_keys_in),
                static_cast<KeyT*>(d_keys_out), num_items, /*begin_bit=*/0,
                /*end_bit=*/sizeof(KeyT) * 8, stream);
  return err;
}

template <typename KeyT>
hipError_t CubSortKeysImpl(void* d_temp_storage, size_t& temp_bytes,
                           const void* d_keys_in, void* d_keys_out,
                           size_t num_items, bool descending, size_t batch_size,
                           hipStream_t stream) {
  if (batch_size == 1) {
    return CubSortKeysImpl<KeyT>(d_temp_storage, temp_bytes, d_keys_in,
                                 d_keys_out, num_items, descending, stream);
  }
  const int segment_size = static_cast<int>(num_items / batch_size);
  auto err =
      descending
          ? hipcub::DeviceSegmentedRadixSort::SortKeysDescending<KeyT>(
                d_temp_storage, temp_bytes, static_cast<const KeyT*>(d_keys_in),
                static_cast<KeyT*>(d_keys_out), num_items, batch_size,
                SegmentBegins(segment_size), SegmentEnds(segment_size),
                /*begin_bit=*/0, /*end_bit=*/sizeof(KeyT) * 8, stream)
          : hipcub::DeviceSegmentedRadixSort::SortKeys<KeyT>(
                d_temp_storage, temp_bytes, static_cast<const KeyT*>(d_keys_in),
                static_cast<KeyT*>(d_keys_out), num_items, batch_size,
                SegmentBegins(segment_size), SegmentEnds(segment_size),
                /*begin_bit=*/0, /*end_bit=*/sizeof(KeyT) * 8, stream);
  return err;
}

template <typename KeyT, typename ValT>
hipError_t CubSortPairsImpl(void* d_temp_storage, size_t& temp_bytes,
                            const void* d_keys_in, void* d_keys_out,
                            const void* d_values_in, void* d_values_out,
                            size_t num_items, bool descending,
                            hipStream_t stream) {
  auto err =
      descending
          ? hipcub::DeviceRadixSort::SortPairsDescending<KeyT, ValT>(
                d_temp_storage, temp_bytes, static_cast<const KeyT*>(d_keys_in),
                static_cast<KeyT*>(d_keys_out),
                static_cast<const ValT*>(d_values_in),
                static_cast<ValT*>(d_values_out), num_items, /*begin_bit=*/0,
                /*end_bit=*/sizeof(KeyT) * 8, stream)
          : hipcub::DeviceRadixSort::SortPairs<KeyT, ValT>(
                d_temp_storage, temp_bytes, static_cast<const KeyT*>(d_keys_in),
                static_cast<KeyT*>(d_keys_out),
                static_cast<const ValT*>(d_values_in),
                static_cast<ValT*>(d_values_out), num_items, /*begin_bit=*/0,
                /*end_bit=*/sizeof(KeyT) * 8, stream);
  return err;
}

template <typename KeyT, typename ValT>
hipError_t CubSortPairsImpl(void* d_temp_storage, size_t& temp_bytes,
                            const void* d_keys_in, void* d_keys_out,
                            const void* d_values_in, void* d_values_out,
                            size_t num_items, bool descending,
                            size_t batch_size, hipStream_t stream) {
  if (batch_size == 1) {
    return CubSortPairsImpl<KeyT, ValT>(d_temp_storage, temp_bytes, d_keys_in,
                                        d_keys_out, d_values_in, d_values_out,
                                        num_items, descending, stream);
  }
  const int segment_size = static_cast<int>(num_items / batch_size);
  auto err =
      descending
          ? hipcub::DeviceSegmentedRadixSort::SortPairsDescending<KeyT, ValT>(
                d_temp_storage, temp_bytes, static_cast<const KeyT*>(d_keys_in),
                static_cast<KeyT*>(d_keys_out),
                static_cast<const ValT*>(d_values_in),
                static_cast<ValT*>(d_values_out), num_items, batch_size,
                SegmentBegins(segment_size), SegmentEnds(segment_size),
                /*begin_bit=*/0, /*end_bit=*/sizeof(KeyT) * 8, stream)
          : hipcub::DeviceSegmentedRadixSort::SortPairs<KeyT, ValT>(
                d_temp_storage, temp_bytes, static_cast<const KeyT*>(d_keys_in),
                static_cast<KeyT*>(d_keys_out),
                static_cast<const ValT*>(d_values_in),
                static_cast<ValT*>(d_values_out), num_items, batch_size,
                SegmentBegins(segment_size), SegmentEnds(segment_size),
                /*begin_bit=*/0, /*end_bit=*/sizeof(KeyT) * 8, stream);
  return err;
}

}  // namespace

// Template instantiations for CubSortKeys
template <typename KeyT>
hipError_t CubSortKeys(void* d_temp_storage, size_t& temp_bytes,
                       const void* d_keys_in, void* d_keys_out,
                       size_t num_items, bool descending, size_t batch_size,
                       hipStream_t stream) {
  return CubSortKeysImpl<KeyT>(d_temp_storage, temp_bytes, d_keys_in,
                               d_keys_out, num_items, descending, batch_size,
                               stream);
}

// Template instantiations for CubSortPairs
template <typename KeyT, typename ValT>
hipError_t CubSortPairs(void* d_temp_storage, size_t& temp_bytes,
                        const void* d_keys_in, void* d_keys_out,
                        const void* d_values_in, void* d_values_out,
                        size_t num_items, bool descending, size_t batch_size,
                        hipStream_t stream) {
  return CubSortPairsImpl<KeyT, ValT>(
      d_temp_storage, temp_bytes, d_keys_in, d_keys_out, d_values_in,
      d_values_out, num_items, descending, batch_size, stream);
}

#define XLA_CUB_DEFINE_SORT_KEYS(type)                                      \
  template hipError_t CubSortKeys<type>(void*, size_t&, const void*, void*, \
                                        size_t, bool, size_t, hipStream_t);

#define XLA_CUB_DEFINE_SORT_PAIRS(type1, type2)                             \
  template hipError_t CubSortPairs<type1, type2>(                           \
      void*, size_t&, const void*, void*, const void*, void*, size_t, bool, \
      size_t, hipStream_t);

// Floating point types.
#ifdef CUB_TYPE_BF16
XLA_CUB_DEFINE_SORT_KEYS(hip_bfloat16)
#endif
#ifdef CUB_TYPE_F16
XLA_CUB_DEFINE_SORT_KEYS(__half)
#endif
#ifdef CUB_TYPE_F32
XLA_CUB_DEFINE_SORT_KEYS(float)
#endif
#ifdef CUB_TYPE_F64
XLA_CUB_DEFINE_SORT_KEYS(double)
#endif

// Signed integer types.
#ifdef CUB_TYPE_S8
XLA_CUB_DEFINE_SORT_KEYS(int8_t)
#endif
#ifdef CUB_TYPE_S16
XLA_CUB_DEFINE_SORT_KEYS(int16_t)
#endif
#ifdef CUB_TYPE_S32
XLA_CUB_DEFINE_SORT_KEYS(int32_t)
#endif
#ifdef CUB_TYPE_S64
XLA_CUB_DEFINE_SORT_KEYS(int64_t)
#endif

// Unsigned integer types.
#ifdef CUB_TYPE_U8
XLA_CUB_DEFINE_SORT_KEYS(uint8_t)
#endif
#ifdef CUB_TYPE_U16
XLA_CUB_DEFINE_SORT_KEYS(uint16_t)
#endif
#ifdef CUB_TYPE_U32
XLA_CUB_DEFINE_SORT_KEYS(uint32_t)
#endif
#ifdef CUB_TYPE_U64
XLA_CUB_DEFINE_SORT_KEYS(uint64_t)
#endif

// Pairs with 8-bit key.
#ifdef CUB_TYPE_U8_B16
XLA_CUB_DEFINE_SORT_PAIRS(uint8_t, uint16_t)
#endif
#ifdef CUB_TYPE_U8_B32
XLA_CUB_DEFINE_SORT_PAIRS(uint8_t, uint32_t)
#endif
#ifdef CUB_TYPE_U8_B64
XLA_CUB_DEFINE_SORT_PAIRS(uint8_t, uint64_t)
#endif

// Pairs with 16-bit key.
#ifdef CUB_TYPE_U16_B16
XLA_CUB_DEFINE_SORT_PAIRS(uint16_t, uint16_t)
#endif
#ifdef CUB_TYPE_U16_B32
XLA_CUB_DEFINE_SORT_PAIRS(uint16_t, uint32_t)
#endif
#ifdef CUB_TYPE_U16_B64
XLA_CUB_DEFINE_SORT_PAIRS(uint16_t, uint64_t)
#endif

// Pairs with signed 32-bit key.
#ifdef CUB_TYPE_S32_B16
XLA_CUB_DEFINE_SORT_PAIRS(int32_t, uint16_t)
#endif
#ifdef CUB_TYPE_S32_B32
XLA_CUB_DEFINE_SORT_PAIRS(int32_t, uint32_t)
#endif
#ifdef CUB_TYPE_S32_B64
XLA_CUB_DEFINE_SORT_PAIRS(int32_t, uint64_t)
#endif

// Pairs with unsigned 32-bit key.
#ifdef CUB_TYPE_U32_B16
XLA_CUB_DEFINE_SORT_PAIRS(uint32_t, uint16_t)
#endif
#ifdef CUB_TYPE_U32_B32
XLA_CUB_DEFINE_SORT_PAIRS(uint32_t, uint32_t)
#endif
#ifdef CUB_TYPE_U32_B64
XLA_CUB_DEFINE_SORT_PAIRS(uint32_t, uint64_t)
#endif

// Pairs with 64-bit key.
#ifdef CUB_TYPE_U64_B16
XLA_CUB_DEFINE_SORT_PAIRS(uint64_t, uint16_t)
#endif
#ifdef CUB_TYPE_U64_B32
XLA_CUB_DEFINE_SORT_PAIRS(uint64_t, uint32_t)
#endif
#ifdef CUB_TYPE_U64_B64
XLA_CUB_DEFINE_SORT_PAIRS(uint64_t, uint64_t)
#endif

// Pairs with f32 key.
#ifdef CUB_TYPE_F32_B16
XLA_CUB_DEFINE_SORT_PAIRS(float, uint16_t)
#endif
#ifdef CUB_TYPE_F32_B32
XLA_CUB_DEFINE_SORT_PAIRS(float, uint32_t)
#endif
#ifdef CUB_TYPE_F32_B64
XLA_CUB_DEFINE_SORT_PAIRS(float, uint64_t)
#endif

}  // namespace rocm
}  // namespace stream_executor
