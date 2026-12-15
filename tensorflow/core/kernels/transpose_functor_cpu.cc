/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.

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

#define EIGEN_USE_THREADS

#include <algorithm>
#include <complex>
#include <cstdint>

#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/attr_value.pb.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/kernels/ops_util.h"
#include "tensorflow/core/kernels/transpose_functor.h"
#include "tensorflow/core/lib/core/status.h"
#include "tensorflow/core/lib/gtl/array_slice.h"
#include "tensorflow/core/lib/gtl/inlined_vector.h"
#ifdef TF_TRANSPOSE_USE_HIGHWAY
#include "hwy/highway.h"  // from @highway
#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128 && \
    !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
#define TF_TRANSPOSE_HIGHWAY 1
#endif
#endif

typedef Eigen::ThreadPoolDevice CPUDevice;

namespace tensorflow {
namespace {

template <typename T, bool conjugate>
void TransposeSimple(const CPUDevice& device, const Tensor& in,
                     const absl::Span<const int32_t> perm, Tensor* out) {
  const int ndims = in.dims();
  absl::InlinedVector<int64_t, 8UL> in_strides =
      ComputeStride<int64_t>(in.shape());
  absl::InlinedVector<int64_t, 8UL> out_strides =
      ComputeStride<int64_t>(out->shape());
  const T* p = reinterpret_cast<const T*>(in.tensor_data().data());
  T* q = reinterpret_cast<T*>(const_cast<char*>((out->tensor_data().data())));
  auto transpose_fn = [=, &in_strides, &out_strides, &perm](int64_t begin,
                                                            int64_t end) {
    for (int64_t o_idx = begin; o_idx < end; ++o_idx) {
      int64_t i_idx = 0;
      int64_t t = o_idx;
      for (int i = 0; i < ndims; ++i) {
        const int64_t ratio = t / out_strides[i];
        t -= ratio * out_strides[i];
        i_idx += ratio * in_strides[perm[i]];
      }
      if (conjugate) {
        q[o_idx] = Eigen::numext::conj(p[i_idx]);
      } else {
        q[o_idx] = p[i_idx];
      }
    }
  };
  double cycles_per_element =
      (conjugate ? 1 : 0) +
      ndims * (Eigen::TensorOpCost::DivCost<int64_t>() +
               2 * Eigen::TensorOpCost::MulCost<int64_t>() +
               2 * Eigen::TensorOpCost::AddCost<int64_t>());
  Eigen::TensorOpCost cost(/*bytes_loaded=*/sizeof(T),
                           /*bytes_stored=*/sizeof(T), cycles_per_element);
  device.parallelFor(in.NumElements(), cost, std::move(transpose_fn));
}

#ifdef TF_TRANSPOSE_HIGHWAY
constexpr int64_t kTile = 8;
constexpr int64_t kBlock = 32;

// Transposes an 8x8 tile of 1-byte or 2-byte elements via 3 cyclic 16-bit
// Highway interleave passes.
template <typename T>
void Transpose8x8(const T* src, int64_t src_stride, T* dst,
                  int64_t dst_stride) {
  namespace hn = hwy::HWY_NAMESPACE;
  constexpr hn::FixedTag<int16_t, 8> d16;
  constexpr hn::FixedTag<uint8_t, 8> d8;
  using V = hn::Vec<decltype(d16)>;
  V rows[8];
  for (int i = 0; i < 8; ++i) {
    if constexpr (sizeof(T) == 1) {
      rows[i] = hn::PromoteTo(d16, hn::LoadU(d8, src + i * src_stride));
    } else {
      rows[i] = hn::LoadU(d16, src + i * src_stride);
    }
  }
  for (int pass = 0; pass < 3; ++pass) {
    V next[8];
    for (int i = 0; i < 4; ++i) {
      next[2 * i] = hn::InterleaveLower(d16, rows[i], rows[i + 4]);
      next[2 * i + 1] = hn::InterleaveUpper(d16, rows[i], rows[i + 4]);
    }
    std::copy(next, next + 8, rows);
  }
  for (int i = 0; i < 8; ++i) {
    if constexpr (sizeof(T) == 1) {
      hn::StoreU(hn::DemoteTo(d8, rows[i]), d8, dst + i * dst_stride);
    } else {
      hn::StoreU(rows[i], d16, dst + i * dst_stride);
    }
  }
}

// Fast SIMD tiled transpose for 1-byte and 2-byte tensors (where Eigen lacks
// x86 packet_traits specializations and falls back to scalar gathers).
// Non-templated so shared callers keep it out-of-line from Transpose::run.
bool TryTransposeHighway(const CPUDevice& d, const Tensor& in,
                         const absl::Span<const int32_t> perm, int elem_size,
                         Tensor* out) {
  const int ndims = in.dims();
  if (ndims < 2 || static_cast<int>(perm.size()) != ndims ||
      (perm.back() == ndims - 1 && in.dim_size(ndims - 1) > 1)) {
    return false;
  }
  struct Dim {
    int64_t size;
    int64_t in_stride;
    int64_t out_stride;
  };
  const absl::InlinedVector<int64_t, 8> in_strides =
      ComputeStride<int64_t>(in.shape());
  absl::InlinedVector<Dim, 8> dims;
  int row_idx = -1;
  int64_t num_elems = 1;
  for (int i = ndims - 1; i >= 0; --i) {
    const int64_t size = in.dim_size(perm[i]);
    if (size == 1) continue;
    const int64_t stride = in_strides[perm[i]];
    if (!dims.empty() && stride == dims.back().size * dims.back().in_stride) {
      dims.back().size *= size;
    } else {
      if (stride == 1) row_idx = static_cast<int>(dims.size());
      dims.push_back({size, stride, num_elems});
    }
    num_elems *= size;
  }
  if (row_idx <= 0 || dims[0].size < kTile || dims[row_idx].size < kTile) {
    return false;
  }
  const Dim col = dims[0];
  const Dim row = dims[row_idx];
  // Reject tiny non-multiple planes where clamped 8x8 end-tile overlap does
  // > 2x redundant element work (impossible when either dim >= 64).
  if (col.size < 64 && row.size < 64 &&
      ((col.size + kTile - 1) / kTile) * ((row.size + kTile - 1) / kTile) *
              kTile * kTile >
          2 * col.size * row.size) {
    return false;
  }
  const void* src_data = in.data();
  void* dst_data = out->data();
  const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src_data);
  const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst_data);
  if (std::max(src_addr, dst_addr) - std::min(src_addr, dst_addr) <
      static_cast<uintptr_t>(num_elems) * elem_size) {
    return false;
  }
  dims.erase(dims.begin() + row_idx);

  struct Plan {
    const void* src;
    void* dst;
    absl::Span<const Dim> outer;
    Dim col;
    Dim row;
    int64_t col_blocks;
    int64_t row_blocks;
  };
  const Plan plan{src_data,
                  dst_data,
                  absl::Span<const Dim>(dims.data() + 1, dims.size() - 1),
                  col,
                  row,
                  std::max<int64_t>(1, col.size / kBlock),
                  std::max<int64_t>(1, row.size / kBlock)};
  const int64_t total_blocks =
      (num_elems / (col.size * row.size)) * plan.col_blocks * plan.row_blocks;
  const double per_block = static_cast<double>(num_elems) / total_blocks;
  const Eigen::TensorOpCost cost(elem_size * per_block, elem_size * per_block,
                                 0.5 * per_block);
  auto launch = [&](auto tag) {
    using T = decltype(tag);
    // Single-pointer capture keeps std::function in SBO; local copy prevents
    // uint8_t* stores from aliasing plan fields.
    d.parallelFor(total_blocks, cost, [&plan](int64_t begin, int64_t end) {
      const Plan p = plan;
      const T* src = static_cast<const T*>(p.src);
      T* dst = static_cast<T*>(p.dst);
      const int64_t plane_blocks = p.col_blocks * p.row_blocks;
      for (int64_t block_idx = begin; block_idx < end; ++block_idx) {
        int64_t outer = block_idx / plane_blocks;
        const int64_t rem = block_idx % plane_blocks;
        const int64_t row_block = rem / p.col_blocks;
        const int64_t col_block = rem % p.col_blocks;
        int64_t in_offset = 0;
        int64_t out_offset = 0;
        for (const Dim& dim : p.outer) {
          const int64_t coord = outer % dim.size;
          outer /= dim.size;
          in_offset += coord * dim.in_stride;
          out_offset += coord * dim.out_stride;
        }
        const int64_t col_start = col_block * kBlock;
        const int64_t row_start = row_block * kBlock;
        const int64_t col_end =
            col_block + 1 < p.col_blocks ? col_start + kBlock : p.col.size;
        const int64_t row_end =
            row_block + 1 < p.row_blocks ? row_start + kBlock : p.row.size;
        for (int64_t c = col_start; c < col_end; c += kTile) {
          const int64_t cc = std::min(c, col_end - kTile);
          for (int64_t r = row_start; r < row_end; r += kTile) {
            const int64_t rr = std::min(r, row_end - kTile);
            Transpose8x8(src + in_offset + cc * p.col.in_stride + rr,
                         p.col.in_stride,
                         dst + out_offset + rr * p.row.out_stride + cc,
                         p.row.out_stride);
          }
        }
      }
    });
  };
  if (elem_size == 1) {
    launch(uint8_t{});
  } else {
    launch(int16_t{});
  }
  return true;
}
#endif

}  // namespace

template <typename T, bool conjugate>
struct Transpose<CPUDevice, T, conjugate> {
  static void run(const CPUDevice& d, const Tensor& in,
                  const absl::Span<const int32_t> perm, Tensor* out) {
#ifdef TF_TRANSPOSE_HIGHWAY
    if constexpr (!conjugate && (sizeof(T) == 1 || sizeof(T) == 2)) {
      if (in.NumElements() >= 1024 &&
          TryTransposeHighway(d, in, perm, sizeof(T), out)) {
        return;
      }
    }
#endif
    switch (in.dims()) {
      case 2:
        internal::TransposeUsingEigen<CPUDevice, T, 2>(d, in, perm, conjugate,
                                                       out);
        break;
      case 3:
        internal::TransposeUsingEigen<CPUDevice, T, 3>(d, in, perm, conjugate,
                                                       out);
        break;
      case 4:
        internal::TransposeUsingEigen<CPUDevice, T, 4>(d, in, perm, conjugate,
                                                       out);
        break;
      case 5:
        internal::TransposeUsingEigen<CPUDevice, T, 5>(d, in, perm, conjugate,
                                                       out);
        break;
      case 6:
        internal::TransposeUsingEigen<CPUDevice, T, 6>(d, in, perm, conjugate,
                                                       out);
        break;
      case 7:
        internal::TransposeUsingEigen<CPUDevice, T, 7>(d, in, perm, conjugate,
                                                       out);
        break;
      case 8:
        internal::TransposeUsingEigen<CPUDevice, T, 8>(d, in, perm, conjugate,
                                                       out);
        break;
      default:
        TransposeSimple<T, conjugate>(d, in, perm, out);
        break;
    }
  }
};

#define INSTANTIATE(DEVICE)                                                 \
  template <>                                                               \
  Status DoTranspose(const DEVICE& device, const Tensor& in,                \
                     const gtl::ArraySlice<int32> perm, Tensor* out) {      \
    return internal::DoTransposeImpl(device, in, perm, /*conjugate=*/false, \
                                     out);                                  \
  }                                                                         \
  template <>                                                               \
  Status DoConjugateTranspose(const DEVICE& device, const Tensor& in,       \
                              const gtl::ArraySlice<int32> perm,            \
                              Tensor* out) {                                \
    return internal::DoTransposeImpl(device, in, perm, /*conjugate=*/true,  \
                                     out);                                  \
  }                                                                         \
  template <>                                                               \
  Status DoMatrixTranspose(const DEVICE& device, const Tensor& in,          \
                           Tensor* out) {                                   \
    return internal::DoMatrixTransposeImpl(device, in, /*conjugate=*/false, \
                                           out);                            \
  }                                                                         \
  template <>                                                               \
  Status DoConjugateMatrixTranspose(const DEVICE& device, const Tensor& in, \
                                    Tensor* out) {                          \
    return internal::DoMatrixTransposeImpl(device, in, /*conjugate=*/true,  \
                                           out);                            \
  }

INSTANTIATE(CPUDevice)


}  // namespace tensorflow
