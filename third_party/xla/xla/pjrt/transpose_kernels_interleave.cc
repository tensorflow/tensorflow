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

// On Arm CPUs with SVE/SVE2, Highway picks SVE2 over NEON by default. For
// deinterleave, SVE2 is slower here: its 3-way loads are slower than NEON's,
// and its stores cannot be paired into 32-byte writes.
//
// Disable SVE only in this file (before any header can pull in Highway) so
// interleave and deinterleave use NEON on Arm64 while the 2D transpose and
// sub-byte packing code in transpose_kernels.cc stays untouched. Also skip
// `HWY_NEON_BF16` and `HWY_AVX3_SPR` (which only add bfloat16/FP16 over
// NEON/AVX3_DL) since nothing here uses those types.
#include "xla/pjrt/transpose_kernels_internal.h"

#undef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS XLA_INTERLEAVE_DISABLED_TARGETS

#ifndef TENSORFLOW_COMPILER_XLA_PJRT_TRANSPOSE_KERNELS_INTERLEAVE_ONCE_
#define TENSORFLOW_COMPILER_XLA_PJRT_TRANSPOSE_KERNELS_INTERLEAVE_ONCE_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "absl/base/attributes.h"
#include "xla/pjrt/transpose_kernels.h"

namespace xla {
namespace {

// Plain fallback loops used for larger K (5, 6, 7), 16-byte interleave,
// unaligned buffers, and rows narrower than 8 bytes.
template <size_t kElemSize, int K>
inline void InterleaveScalarImpl(int64_t count, int64_t da, int64_t db,
                                 int64_t lda, int64_t n,
                                 const char* __restrict a, char* __restrict b) {
  for (int64_t r = 0; r < count; ++r) {
    const char* a_r = a + r * da;
    char* b_r = b + r * db;
    for (int64_t i = 0; i < n; ++i) {
      for (int k = 0; k < K; ++k) {
        std::memcpy(b_r + k * kElemSize, a_r + k * lda + i * kElemSize,
                    kElemSize);
      }
      b_r += K * kElemSize;
    }
  }
}

template <size_t kElemSize, int K>
ABSL_ATTRIBUTE_NOINLINE void InterleaveScalarFallback(int64_t count, int64_t da,
                                                      int64_t db, int64_t lda,
                                                      int64_t n,
                                                      const char* __restrict a,
                                                      char* __restrict b) {
  InterleaveScalarImpl<kElemSize, K>(count, da, db, lda, n, a, b);
}

template <typename T, int K>
ABSL_ATTRIBUTE_NOINLINE void DeinterleaveScalar(int64_t count, int64_t da,
                                                int64_t db, int64_t ldb,
                                                int64_t n,
                                                const char* __restrict a,
                                                char* __restrict b) {
  for (int64_t r = 0; r < count; ++r) {
    const char* a_r = a + r * da;
    char* b_r = b + r * db;
    for (int64_t i = 0; i < n; ++i) {
      for (int k = 0; k < K; ++k) {
        std::memcpy(b_r + k * ldb + i * sizeof(T),
                    a_r + (i * K + k) * sizeof(T), sizeof(T));
      }
    }
  }
}

}  // namespace
}  // namespace xla

#endif  // TENSORFLOW_COMPILER_XLA_PJRT_TRANSPOSE_KERNELS_INTERLEAVE_ONCE_

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "xla/pjrt/transpose_kernels_interleave.cc"  // NOLINT(whitespace/line_length)
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace xla {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

// Loads 4 interleaved streams (`[a0,b0,c0,d0, a1,b1,c1,d1, ...]`) into
// `v0..v3`.
//
// On 64-bit Arm NEON, the 4-way `ld4` instruction is much slower than 2-way
// `ld2` or regular loads:
//   - For 1- to 4-byte elements, two `T`-typed `ld2` loads split the stream
//     into `(a, c)` and `(b, d)` lanes, and `ConcatEven`/`ConcatOdd` separate
//     `a` from `c` and `b` from `d`.
//   - For 8-byte elements on 128-bit NEON (2 elements per vector), do four
//     plain loads and rearrange them in registers.
template <class D>
HWY_INLINE void FastLoadInterleaved4(
    D d, const hn::TFromD<D>* HWY_RESTRICT unaligned, hn::Vec<D>& v0,
    hn::Vec<D>& v1, hn::Vec<D>& v2, hn::Vec<D>& v3) {
#if HWY_ARCH_ARM_A64 && (HWY_TARGET & HWY_ALL_NEON)
  if constexpr (sizeof(hn::TFromD<D>) <= 4 && D().MaxLanes() >= 2) {
    const size_t lanes = hn::Lanes(d);
    hn::Vec<D> ac_lo, bd_lo, ac_hi, bd_hi;
    hn::LoadInterleaved2(d, unaligned, ac_lo, bd_lo);
    hn::LoadInterleaved2(d, unaligned + 2 * lanes, ac_hi, bd_hi);
    v0 = hn::ConcatEven(d, ac_hi, ac_lo);
    v1 = hn::ConcatEven(d, bd_hi, bd_lo);
    v2 = hn::ConcatOdd(d, ac_hi, ac_lo);
    v3 = hn::ConcatOdd(d, bd_hi, bd_lo);
    return;
  }
  if constexpr (sizeof(hn::TFromD<D>) == 8 && D().MaxLanes() == 2) {
    auto x0 = hn::LoadU(d, unaligned + 0);        // [a0, b0]
    const auto x1 = hn::LoadU(d, unaligned + 2);  // [c0, d0]
    const auto x2 = hn::LoadU(d, unaligned + 4);  // [a1, b1]
    const auto x3 = hn::LoadU(d, unaligned + 6);  // [c1, d1]
#if defined(__GNUC__) || defined(__clang__)
    // Stop the compiler from combining these back into a slow `ld4`.
    asm("" : "+w"(x0.raw));
#endif
    v0 = hn::InterleaveLower(d, x0, x2);  // [a0, a1]
    v1 = hn::InterleaveUpper(d, x0, x2);  // [b0, b1]
    v2 = hn::InterleaveLower(d, x1, x3);  // [c0, c1]
    v3 = hn::InterleaveUpper(d, x1, x3);  // [d0, d1]
    return;
  }
#endif
  hn::LoadInterleaved4(d, unaligned, v0, v1, v2, v3);
}

template <typename T, int K>
HWY_INLINE auto MainDeinterleaveTag() {
#if HWY_MIN_BYTES > 32
  if constexpr (HWY_TARGET == HWY_AVX3_ZEN4 || (sizeof(T) == 8 && K == 4)) {
    // HWY_AVX3_ZEN4 splits 512-bit ops into 256-bit halves, so 256-bit avoids
    // extra shuffles. On AVX-512, 8-byte K = 4 with 512-bit ops hits heavy L1
    // cache misses across 4 widely spaced rows; 256-bit avoids that.
    return hn::FixedTag<T, 32 / sizeof(T)>();
  } else {
    return hn::ScalableTag<T>();
  }
#else
  return hn::ScalableTag<T>();
#endif
}

// Number of vectors written to each output row per main-loop step. Writing a
// full 64-byte cache line per row avoids cache conflicts when `ldb` is large,
// and on 128-bit Arm NEON lets the compiler pair 16-byte stores into 32-byte
// `stp` instructions.
template <int K, class D>
constexpr int BatchVectors() {
#if HWY_ARCH_ARM_A64 && (HWY_TARGET & HWY_ALL_NEON)
  if constexpr (D().MaxBytes() == 16) {
    return 4;
  }
#elif HWY_ARCH_X86 && HWY_MIN_BYTES >= 32
  if constexpr (K == 4 && sizeof(hn::TFromD<D>) == 8 && D().MaxBytes() == 32) {
    return 2;
  }
#endif
  return 1;
}

// Loads `M` consecutive groups of `K` interleaved vectors from `in` and writes
// `M` adjacent vectors to each of the `K` output rows starting at `b`.
template <int K, int M, class D>
HWY_INLINE void DeinterleaveBatch(D d, const hn::TFromD<D>* in, char* b,
                                  int64_t ldb) {
  static_assert(K >= 2 && K <= 4);
  static_assert(M == 1 || M == 2 || M == 4);
  using T = hn::TFromD<D>;
  using V = hn::Vec<D>;
#if HWY_HAVE_SCALABLE
  static_assert(M == 1);
  if constexpr (K == 2) {
    V v0, v1;
    hn::LoadInterleaved2(d, in, v0, v1);
    hn::StoreU(v0, d, reinterpret_cast<T*>(b));
    hn::StoreU(v1, d, reinterpret_cast<T*>(b + ldb));
  } else if constexpr (K == 3) {
    V v0, v1, v2;
    hn::LoadInterleaved3(d, in, v0, v1, v2);
    hn::StoreU(v0, d, reinterpret_cast<T*>(b));
    hn::StoreU(v1, d, reinterpret_cast<T*>(b + ldb));
    hn::StoreU(v2, d, reinterpret_cast<T*>(b + 2 * ldb));
  } else {
    V v0, v1, v2, v3;
    FastLoadInterleaved4(d, in, v0, v1, v2, v3);
    hn::StoreU(v0, d, reinterpret_cast<T*>(b));
    hn::StoreU(v1, d, reinterpret_cast<T*>(b + ldb));
    hn::StoreU(v2, d, reinterpret_cast<T*>(b + 2 * ldb));
    hn::StoreU(v3, d, reinterpret_cast<T*>(b + 3 * ldb));
  }
#else
  const size_t lanes = hn::Lanes(d);
  V v[M][K];
  for (int m = 0; m < M; ++m) {
    const T* p = in + m * K * lanes;
    if constexpr (K == 2) {
      hn::LoadInterleaved2(d, p, v[m][0], v[m][1]);
    } else if constexpr (K == 3) {
      hn::LoadInterleaved3(d, p, v[m][0], v[m][1], v[m][2]);
    } else {
      FastLoadInterleaved4(d, p, v[m][0], v[m][1], v[m][2], v[m][3]);
    }
  }
  for (int k = 0; k < K; ++k) {
    T* out = reinterpret_cast<T*>(b + k * ldb);
    for (int m = 0; m < M; ++m) {
      hn::StoreU(v[m][k], d, out + m * lanes);
    }
  }
#endif
}

template <typename Body>
HWY_INLINE void ForEachRow(int64_t count, int64_t da, int64_t db, const char* a,
                           char* b, Body body) {
  for (int64_t r = 0;;) {
    const char* a_r = a;
    char* b_r = b;
    XLA_HIDE_POINTER_FROM_OPTIMIZER(a_r);
    XLA_HIDE_POINTER_FROM_OPTIMIZER(b_r);
    body(a_r, b_r);
    if (++r == count) {
      break;
    }
    a += da;
    b += db;
  }
}

// Unzips `count` slices of `n * K` interleaved elements in `a` into `K` rows of
// `n` elements in `b` (`ldb` bytes between rows): `b[k][i] = a[i * K + k]`,
// using vector tag `d` (requires `n >= Lanes(d)`). Any leftover elements after
// the full-vector steps are handled with one overlapping vector starting at
// `n - Lanes(d)`.
template <int K, class D>
HWY_INLINE void DeinterleaveRows(D d, int64_t count, int64_t da, int64_t db,
                                 int64_t ldb, int64_t n, const char* a,
                                 char* b) {
  using T = hn::TFromD<D>;
  constexpr int kBatch = BatchVectors<K, D>();
  constexpr int64_t kElemBytes = static_cast<int64_t>(sizeof(T));
  const int64_t lanes = static_cast<int64_t>(hn::Lanes(d));
  const int64_t step = kBatch * lanes;
  const int64_t chunks = n / step;
  const int64_t done = chunks * step;

  auto run_chunks = [&](const char* a_r, char* b_r) HWY_ATTR {
    const T* in = reinterpret_cast<const T*>(a_r);
    char* b_cur = b_r;
#if HWY_ARCH_ARM_A64 && (HWY_TARGET & HWY_ALL_NEON) && defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int64_t c = 0; c < chunks;
         ++c, in += K * step, b_cur += step * kElemBytes) {
      DeinterleaveBatch<K, kBatch>(d, in, b_cur, ldb);
    }
  };
  auto run_tail = [&](const char* a_r, char* b_r) HWY_ATTR {
    auto step_at = [&](auto batch_tag, int64_t i) HWY_ATTR {
      DeinterleaveBatch<K, decltype(batch_tag)::value>(
          d, reinterpret_cast<const T*>(a_r + i * K * kElemBytes),
          b_r + i * kElemBytes, ldb);
    };
    int64_t i = done;
    if constexpr (kBatch >= 4) {
      if (i + 2 * lanes <= n) {
        step_at(std::integral_constant<int, 2>{}, i);
        i += 2 * lanes;
      }
    }
    if constexpr (kBatch >= 2) {
      if (i + lanes <= n) {
        step_at(std::integral_constant<int, 1>{}, i);
        i += lanes;
      }
    }
    if (i < n) {
      step_at(std::integral_constant<int, 1>{}, n - lanes);
    }
  };

  if (done == n) {
    ForEachRow(count, da, db, a, b, run_chunks);
  } else if (chunks == 0) {
    ForEachRow(count, da, db, a, b, run_tail);
  } else {
    ForEachRow(count, da, db, a, b, [&](const char* a_r, char* b_r) HWY_ATTR {
      run_chunks(a_r, b_r);
      run_tail(a_r, b_r);
    });
  }
}

// Variant of `DeinterleaveRows` for rows with `Lanes(d) <= n < 2 * Lanes(d)`.
template <int K, class D>
HWY_INLINE void DeinterleaveOneOrTwo(D d, int64_t count, int64_t da, int64_t db,
                                     int64_t ldb, int64_t n,
                                     const char* HWY_RESTRICT a,
                                     char* HWY_RESTRICT b) {
  using T = hn::TFromD<D>;
  constexpr int64_t kElemBytes = static_cast<int64_t>(sizeof(T));
  const int64_t rem = n - static_cast<int64_t>(hn::Lanes(d));
  if (rem == 0) {
    ForEachRow(count, da, db, a, b, [&](const char* a_r, char* b_r) HWY_ATTR {
      DeinterleaveBatch<K, 1>(d, reinterpret_cast<const T*>(a_r), b_r, ldb);
    });
  } else {
    ForEachRow(count, da, db, a, b, [&](const char* a_r, char* b_r) HWY_ATTR {
      DeinterleaveBatch<K, 1>(d, reinterpret_cast<const T*>(a_r), b_r, ldb);
      DeinterleaveBatch<K, 1>(
          d, reinterpret_cast<const T*>(a_r + rem * K * kElemBytes),
          b_r + rem * kElemBytes, ldb);
    });
  }
}

#if HWY_TARGET != HWY_SCALAR
// Handles rows shorter than `Lanes(main_d)` out of line so the main loop does
// not spill registers or load shuffle tables for narrower vector widths.
template <typename T, int K, size_t kMainBytes>
HWY_NOINLINE HWY_FLATTEN void DeinterleaveNarrowRows(int64_t count, int64_t da,
                                                     int64_t db, int64_t ldb,
                                                     int64_t n,
                                                     const char* HWY_RESTRICT a,
                                                     char* HWY_RESTRICT b) {
#if HWY_MIN_BYTES > 32
  if constexpr (kMainBytes > 32) {
    if (n >= static_cast<int64_t>(32 / sizeof(T))) {
      DeinterleaveOneOrTwo<K>(hn::FixedTag<T, 32 / sizeof(T)>(), count, da, db,
                              ldb, n, a, b);
      return;
    }
  }
#endif
#if HWY_MIN_BYTES > 16 || HWY_HAVE_SCALABLE
  if constexpr (kMainBytes > 16) {
    if (n >= static_cast<int64_t>(16 / sizeof(T))) {
#if HWY_HAVE_SCALABLE
      DeinterleaveRows<K>(hn::Full128<T>(), count, da, db, ldb, n, a, b);
#else
      DeinterleaveOneOrTwo<K>(hn::Full128<T>(), count, da, db, ldb, n, a, b);
#endif
      return;
    }
  }
#endif
  if constexpr (sizeof(T) <= 4) {
    if (n >= static_cast<int64_t>(8 / sizeof(T))) {
      DeinterleaveOneOrTwo<K>(hn::FixedTag<T, 8 / sizeof(T)>(), count, da, db,
                              ldb, n, a, b);
      return;
    }
  }
  DeinterleaveScalar<T, K>(count, da, db, ldb, n, a, b);
}
#endif

template <typename T>
HWY_INLINE bool ArePointersAndStridesAligned(int64_t count, int64_t da,
                                             int64_t db, int64_t row_stride,
                                             const char* a, const char* b) {
  if constexpr (sizeof(T) == 1) {
    return true;
  }
  const uintptr_t stride_bits =
      static_cast<uintptr_t>(row_stride) |
      (count > 1 ? (static_cast<uintptr_t>(da) | static_cast<uintptr_t>(db))
                 : uintptr_t{0});
  return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
           stride_bits) &
          (sizeof(T) - 1)) == 0;
}

// Splits `op->count` contiguous runs of `op->b_elems * K` elements in
// `a + i*op->da` into `K` rows of `op->b_elems` elements spaced `op->ldb` bytes
// apart in `b + i*op->db`, computing `b[k][j] = a[K * j + k]`.
//
// Takes a single `Spec` type instead of `<elem_size, k>` because Highway 1.4.0
// passes the function name through `HWY_EXPORT_T` as one macro argument.
template <typename Spec>
ABSL_ATTRIBUTE_FUNC_ALIGN(64)
HWY_FLATTEN void OpDeinterleaveHwy(const TransposeOp* HWY_RESTRICT op,
                                   const char* a, char* b, char* /*scratch*/) {
  using T = hwy::UnsignedFromSize<Spec::kElemSize>;
  constexpr int k = Spec::kRows;
  const int64_t count = op->count;
  const int64_t da = op->da;
  const int64_t db = op->db;
  const int64_t ldb = op->ldb;
  const int b_elems = op->b_elems;
  if (count <= 0 || b_elems <= 0) {
    return;
  }
  if (HWY_UNLIKELY(
          !ArePointersAndStridesAligned<T>(count, da, db, ldb, a, b))) {
    DeinterleaveScalar<T, k>(count, da, db, ldb, b_elems, a, b);
    return;
  }
  const auto main_d = MainDeinterleaveTag<T, k>();
#if HWY_TARGET != HWY_SCALAR
  if (HWY_UNLIKELY(b_elems < static_cast<int64_t>(hn::Lanes(main_d)))) {
    DeinterleaveNarrowRows<T, k, decltype(main_d)().MaxBytes()>(
        count, da, db, ldb, b_elems, a, b);
    return;
  }
#endif
  DeinterleaveRows<k>(main_d, count, da, db, ldb, b_elems, a, b);
}

// Stores four vectors `v0..v3` interleaved into one stream
// (`[a0,b0,c0,d0, a1,b1,c1,d1, ...]`).
//
// On 64-bit Arm NEON, the 4-way `st4` instruction is much slower than 2-way
// `st2` or regular stores:
//   - For 1- to 4-byte elements, interleave `(a, c)` and `(b, d)` in registers
//     and write them using two `T`-typed 2-way `st2` stores.
//   - For 8-byte elements on 128-bit NEON (2 elements per vector), rearrange
//     them in registers and do four plain stores.
template <class D>
HWY_INLINE void FastStoreInterleaved4(const hn::Vec<D>& v0,
                                      const hn::Vec<D>& v1,
                                      const hn::Vec<D>& v2,
                                      const hn::Vec<D>& v3, D d,
                                      hn::TFromD<D>* HWY_RESTRICT unaligned) {
#if HWY_ARCH_ARM_A64 && (HWY_TARGET & HWY_ALL_NEON)
  if constexpr (sizeof(hn::TFromD<D>) <= 4 && D().MaxLanes() >= 2) {
    const size_t lanes = hn::Lanes(d);
    const auto ac_lo = hn::InterleaveWholeLower(d, v0, v2);
    const auto bd_lo = hn::InterleaveWholeLower(d, v1, v3);
    const auto ac_hi = hn::InterleaveWholeUpper(d, v0, v2);
    const auto bd_hi = hn::InterleaveWholeUpper(d, v1, v3);
    hn::StoreInterleaved2(ac_lo, bd_lo, d, unaligned);
    hn::StoreInterleaved2(ac_hi, bd_hi, d, unaligned + 2 * lanes);
    return;
  }
  if constexpr (sizeof(hn::TFromD<D>) == 8 && D().MaxLanes() == 2) {
    hn::StoreU(hn::InterleaveLower(d, v0, v1), d, unaligned + 0);  // [a0, b0]
    hn::StoreU(hn::InterleaveLower(d, v2, v3), d, unaligned + 2);  // [c0, d0]
    hn::StoreU(hn::InterleaveUpper(d, v0, v1), d, unaligned + 4);  // [a1, b1]
    hn::StoreU(hn::InterleaveUpper(d, v2, v3), d, unaligned + 6);  // [c1, d1]
    return;
  }
#endif
  hn::StoreInterleaved4(v0, v1, v2, v3, d, unaligned);
}

template <typename T>
HWY_INLINE auto MainInterleaveTag() {
#if HWY_MIN_BYTES > 32
  if constexpr (HWY_TARGET == HWY_AVX3_ZEN4) {
    // HWY_AVX3_ZEN4 splits 512-bit ops into 256-bit halves, so using 256-bit
    // directly avoids extra shuffles.
    return hn::FixedTag<T, 32 / sizeof(T)>();
  } else {
    return hn::ScalableTag<T>();
  }
#else
  return hn::ScalableTag<T>();
#endif
}

// Pairs two vectors per input row on 128-bit Arm NEON so loads use `ldp`
// without bursting 4 `st3` stores back-to-back (which stalls Neoverse V2's
// store queue / L1D).
template <class D>
constexpr int InterleaveBatchVectors() {
#if HWY_ARCH_ARM_A64 && (HWY_TARGET & HWY_ALL_NEON)
  if constexpr (D().MaxBytes() == 16) {
    return 2;
  }
#endif
  return 1;
}

// Loads `M` consecutive vectors from each of the `K` input rows at `a` and
// writes `M` interleaved groups of `K` vectors to `out`.
template <int K, int M, class D>
HWY_INLINE void InterleaveBatch(D d, const char* a, int64_t lda,
                                hn::TFromD<D>* out) {
  static_assert(K >= 2 && K <= 4);
  static_assert(M == 1 || M == 2);
  using T = hn::TFromD<D>;
#if HWY_HAVE_SCALABLE
  static_assert(M == 1);
  if constexpr (K == 2) {
    const auto v0 = hn::LoadU(d, reinterpret_cast<const T*>(a));
    const auto v1 = hn::LoadU(d, reinterpret_cast<const T*>(a + lda));
    hn::StoreInterleaved2(v0, v1, d, out);
  } else if constexpr (K == 3) {
    const auto v0 = hn::LoadU(d, reinterpret_cast<const T*>(a));
    const auto v1 = hn::LoadU(d, reinterpret_cast<const T*>(a + lda));
    const auto v2 = hn::LoadU(d, reinterpret_cast<const T*>(a + 2 * lda));
    hn::StoreInterleaved3(v0, v1, v2, d, out);
  } else {
    const auto v0 = hn::LoadU(d, reinterpret_cast<const T*>(a));
    const auto v1 = hn::LoadU(d, reinterpret_cast<const T*>(a + lda));
    const auto v2 = hn::LoadU(d, reinterpret_cast<const T*>(a + 2 * lda));
    const auto v3 = hn::LoadU(d, reinterpret_cast<const T*>(a + 3 * lda));
    FastStoreInterleaved4(v0, v1, v2, v3, d, out);
  }
#else
  constexpr int64_t kElemBytes = static_cast<int64_t>(sizeof(T));
  const int64_t lanes = static_cast<int64_t>(hn::Lanes(d));
  hn::Vec<D> rows[K][M];
  for (int row = 0; row < K; ++row) {
    const char* row_ptr = a + row * lda;
    for (int m = 0; m < M; ++m) {
      rows[row][m] = hn::LoadU(
          d, reinterpret_cast<const T*>(row_ptr + m * lanes * kElemBytes));
    }
  }
  for (int m = 0; m < M; ++m) {
    T* out_m = out + m * K * lanes;
    if constexpr (K == 2) {
      hn::StoreInterleaved2(rows[0][m], rows[1][m], d, out_m);
    } else if constexpr (K == 3) {
      hn::StoreInterleaved3(rows[0][m], rows[1][m], rows[2][m], d, out_m);
    } else if constexpr (K == 4) {
      FastStoreInterleaved4(rows[0][m], rows[1][m], rows[2][m], rows[3][m], d,
                            out_m);
    }
  }
#endif
}

template <int K, class D>
HWY_INLINE void InterleaveRows(D d, int64_t count, int64_t da, int64_t db,
                               int64_t lda, int64_t n,
                               const char* HWY_RESTRICT a,
                               char* HWY_RESTRICT b) {
  using T = hn::TFromD<D>;
  constexpr int64_t kElemBytes = static_cast<int64_t>(sizeof(T));
  constexpr int kBatch = InterleaveBatchVectors<D>();
  const int64_t lanes = static_cast<int64_t>(hn::Lanes(d));
  const int64_t step = kBatch * lanes;
  const int64_t chunks = n / step;
  const int64_t done = chunks * step;

  auto run_chunks = [&](const char* a_r, char* b_r) HWY_ATTR {
    T* out = reinterpret_cast<T*>(b_r);
    for (int64_t c = 0; c < chunks;
         ++c, a_r += step * kElemBytes, out += K * step) {
      InterleaveBatch<K, kBatch>(d, a_r, lda, out);
    }
  };
  auto run_tail = [&](const char* a_r, char* b_r) HWY_ATTR {
    int64_t i = done;
    if constexpr (kBatch == 2) {
      if (i + lanes <= n) {
        InterleaveBatch<K, 1>(d, a_r + i * kElemBytes, lda,
                              reinterpret_cast<T*>(b_r + i * K * kElemBytes));
        i += lanes;
      }
    }
    if (i < n) {
      const int64_t tail = n - lanes;
      InterleaveBatch<K, 1>(d, a_r + tail * kElemBytes, lda,
                            reinterpret_cast<T*>(b_r + tail * K * kElemBytes));
    }
  };

  if (done == n) {
    ForEachRow(count, da, db, a, b, run_chunks);
  } else if (chunks == 0) {
    ForEachRow(count, da, db, a, b, run_tail);
  } else {
    ForEachRow(count, da, db, a, b, [&](const char* a_r, char* b_r) HWY_ATTR {
      run_chunks(a_r, b_r);
      run_tail(a_r, b_r);
    });
  }
}

// Variant of `InterleaveRows` for rows with `Lanes(d) <= n < 2 * Lanes(d)`.
template <int K, class D>
HWY_INLINE void InterleaveOneOrTwo(D d, int64_t count, int64_t da, int64_t db,
                                   int64_t lda, int64_t n,
                                   const char* HWY_RESTRICT a,
                                   char* HWY_RESTRICT b) {
  using T = hn::TFromD<D>;
  constexpr int64_t kElemBytes = static_cast<int64_t>(sizeof(T));
  const int64_t rem = n - static_cast<int64_t>(hn::Lanes(d));
  if (rem == 0) {
    ForEachRow(count, da, db, a, b, [&](const char* a_r, char* b_r) HWY_ATTR {
      InterleaveBatch<K, 1>(d, a_r, lda, reinterpret_cast<T*>(b_r));
    });
  } else {
    ForEachRow(count, da, db, a, b, [&](const char* a_r, char* b_r) HWY_ATTR {
      InterleaveBatch<K, 1>(d, a_r, lda, reinterpret_cast<T*>(b_r));
      InterleaveBatch<K, 1>(d, a_r + rem * kElemBytes, lda,
                            reinterpret_cast<T*>(b_r + rem * K * kElemBytes));
    });
  }
}

#if HWY_TARGET != HWY_SCALAR
// Handles rows shorter than `Lanes(main_d)` out of line so the main loop does
// not spill registers or load shuffle tables for narrower vector widths.
template <typename T, int K, size_t kMainBytes>
HWY_NOINLINE HWY_FLATTEN void InterleaveNarrowRows(int64_t count, int64_t da,
                                                   int64_t db, int64_t lda,
                                                   int64_t n,
                                                   const char* HWY_RESTRICT a,
                                                   char* HWY_RESTRICT b) {
#if HWY_MIN_BYTES > 32
  if constexpr (kMainBytes > 32) {
    if (n >= static_cast<int64_t>(32 / sizeof(T))) {
      InterleaveOneOrTwo<K>(hn::FixedTag<T, 32 / sizeof(T)>(), count, da, db,
                            lda, n, a, b);
      return;
    }
  }
#endif
#if HWY_MIN_BYTES > 16 || HWY_HAVE_SCALABLE
  if constexpr (kMainBytes > 16) {
    if (n >= static_cast<int64_t>(16 / sizeof(T))) {
#if HWY_HAVE_SCALABLE
      InterleaveRows<K>(hn::Full128<T>(), count, da, db, lda, n, a, b);
#else
      InterleaveOneOrTwo<K>(hn::Full128<T>(), count, da, db, lda, n, a, b);
#endif
      return;
    }
  }
#endif
  if constexpr (sizeof(T) <= 4) {
    if (n >= static_cast<int64_t>(8 / sizeof(T))) {
      InterleaveOneOrTwo<K>(hn::FixedTag<T, 8 / sizeof(T)>(), count, da, db,
                            lda, n, a, b);
      return;
    }
  }
  InterleaveScalarFallback<sizeof(T), K>(count, da, db, lda, n, a, b);
}
#endif

// Zips `op->count` groups of `K` rows of `op->a_elems` elements spaced
// `op->lda` bytes apart in `a + i*op->da` into contiguous runs of
// `op->a_elems * K` elements in `b + i*op->db`, computing
// `b[K * j + k] = a[k][j]`.
template <typename Spec>
ABSL_ATTRIBUTE_FUNC_ALIGN(64)
HWY_FLATTEN void OpInterleaveHwy(const TransposeOp* HWY_RESTRICT op,
                                 const char* a, char* b, char* /*scratch*/) {
  using T = hwy::UnsignedFromSize<Spec::kElemSize>;
  constexpr int k = Spec::kRows;
  const int64_t count = op->count;
  const int64_t da = op->da;
  const int64_t db = op->db;
  const int64_t lda = op->lda;
  const int a_elems = op->a_elems;
  if (count <= 0 || a_elems <= 0) {
    return;
  }
  if (HWY_UNLIKELY(
          !ArePointersAndStridesAligned<T>(count, da, db, lda, a, b))) {
    InterleaveScalarFallback<sizeof(T), k>(count, da, db, lda, a_elems, a, b);
    return;
  }
  const auto main_d = MainInterleaveTag<T>();
#if HWY_TARGET != HWY_SCALAR
  if (HWY_UNLIKELY(a_elems < static_cast<int64_t>(hn::Lanes(main_d)))) {
    InterleaveNarrowRows<T, k, decltype(main_d)().MaxBytes()>(
        count, da, db, lda, a_elems, a, b);
    return;
  }
#endif
  InterleaveRows<k>(main_d, count, da, db, lda, a_elems, a, b);
}

// Sub-byte row interleave and deinterleave for `kBits` in `{1, 2, 4}`.
//
// Used for same-order 2D TPU sublane-packed layouts such as
// `s4[512, 512]{1,0}` <-> `{1,0}:T(8,128)(8,1)E(4)` (or `u2` with
// `T(16,128)(16,1)E(2)`, `u1` with `T(32,128)(32,1)E(1)`), where each of the
// 128 lanes holds a 32-bit word containing `K = 32 / kBits` consecutive rows.
//
// Unlike the contiguous 1D pack/unpack in `transpose_kernels.cc` (which packs
// horizontally along a row), `InterleaveSubbyteImpl` packs vertically down
// each column of `K` strided rows (`n` elements per row, `lda` bytes apart):
// `row[0][i], row[1][i], ..., row[K-1][i]` becomes 32-bit word `i` (with row 0
// in the lowest bits). Each vector step packs `8 / kBits` rows into one byte
// vector (`x0..x3`), then zips `x0..x3` into 4-byte words with
// `FastStoreInterleaved4`.
//
// `DeinterleaveSubbyteImpl` does the reverse: `FastLoadInterleaved4` unzips
// `n` 32-bit words into `x0..x3`, then unpacks each byte into `8 / kBits`
// zero-extended output rows spaced by `ldb` bytes.

template <int kBits, class D>
HWY_INLINE void InterleaveSubbyteLoop(D d8, const char* HWY_RESTRICT a,
                                      int64_t lda, char* HWY_RESTRICT b,
                                      int64_t& i, int64_t n) {
  using V8 = hn::Vec<D>;
  const int64_t lanes = static_cast<int64_t>(hn::Lanes(d8));
  constexpr uint8_t kLowMask = (1u << kBits) - 1u;
  const V8 mask = hn::Set(d8, kLowMask);
  for (; i + lanes <= n; i += lanes) {
    auto load_row = [&](int row) HWY_ATTR -> V8 {
      return hn::LoadU(d8, reinterpret_cast<const uint8_t*>(a + row * lda + i));
    };
    auto make_byte = [&](int base_row) HWY_ATTR -> V8 {
      if constexpr (kBits == 4) {
        V8 v0 = hn::And(load_row(base_row + 0), mask);
        V8 v1 = hn::ShiftLeft<4>(load_row(base_row + 1));
        return hn::Or(v0, v1);
      } else if constexpr (kBits == 2) {
        V8 v0 = hn::And(load_row(base_row + 0), mask);
        V8 v1 = hn::ShiftLeft<2>(hn::And(load_row(base_row + 1), mask));
        V8 v2 = hn::ShiftLeft<4>(hn::And(load_row(base_row + 2), mask));
        V8 v3 = hn::ShiftLeft<6>(load_row(base_row + 3));
        return hn::Or(hn::Or(v0, v1), hn::Or(v2, v3));
      } else {
        static_assert(kBits == 1);
        V8 v0 = hn::And(load_row(base_row + 0), mask);
        V8 v1 = hn::ShiftLeft<1>(hn::And(load_row(base_row + 1), mask));
        V8 v2 = hn::ShiftLeft<2>(hn::And(load_row(base_row + 2), mask));
        V8 v3 = hn::ShiftLeft<3>(hn::And(load_row(base_row + 3), mask));
        V8 v0123 = hn::Or3(hn::Or(v0, v1), v2, v3);
        V8 v4 = hn::ShiftLeft<4>(hn::And(load_row(base_row + 4), mask));
        V8 v5 = hn::ShiftLeft<5>(hn::And(load_row(base_row + 5), mask));
        V8 v6 = hn::ShiftLeft<6>(hn::And(load_row(base_row + 6), mask));
        V8 v7 = hn::ShiftLeft<7>(load_row(base_row + 7));
        V8 v4567 = hn::Or3(hn::Or(v4, v5), v6, v7);
        return hn::Or(v0123, v4567);
      }
    };
    constexpr int kElemsPerByte = 8 / kBits;
    const V8 x0 = make_byte(0 * kElemsPerByte);
    const V8 x1 = make_byte(1 * kElemsPerByte);
    const V8 x2 = make_byte(2 * kElemsPerByte);
    const V8 x3 = make_byte(3 * kElemsPerByte);
    FastStoreInterleaved4(x0, x1, x2, x3, d8,
                          reinterpret_cast<uint8_t*>(b + i * 4));
  }
}

template <int kBits>
HWY_FLATTEN void InterleaveSubbyteImpl(const char* HWY_RESTRICT a, int64_t lda,
                                       char* HWY_RESTRICT b, int64_t n) {
  int64_t i = 0;
  InterleaveSubbyteLoop<kBits>(hn::ScalableTag<uint8_t>(), a, lda, b, i, n);
#if HWY_MIN_BYTES > 32
  InterleaveSubbyteLoop<kBits>(hn::FixedTag<uint8_t, 32>(), a, lda, b, i, n);
#endif
#if HWY_MIN_BYTES > 16 || HWY_HAVE_SCALABLE
  InterleaveSubbyteLoop<kBits>(hn::Full128<uint8_t>(), a, lda, b, i, n);
#endif
#if HWY_TARGET != HWY_SCALAR
  if (const hn::Full128<uint8_t> d128;
      i < n && n >= static_cast<int64_t>(hn::Lanes(d128))) {
    i = n - static_cast<int64_t>(hn::Lanes(d128));
    InterleaveSubbyteLoop<kBits>(d128, a, lda, b, i, n);
    return;
  }
#endif
  constexpr int kElemsPerByte = 8 / kBits;
  constexpr uint8_t kMask = (1u << kBits) - 1u;
  for (; i < n; ++i) {
    for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
      uint8_t out_byte = 0;
      for (int j = 0; j < kElemsPerByte; ++j) {
        const int row = byte_idx * kElemsPerByte + j;
        const uint8_t val = static_cast<uint8_t>(a[row * lda + i]) & kMask;
        out_byte |= static_cast<uint8_t>(val << (j * kBits));
      }
      b[i * 4 + byte_idx] = static_cast<char>(out_byte);
    }
  }
}

template <int kBits, int kJ, class D>
HWY_INLINE void StoreUnpackedSubbyte(D d8, hn::Vec<D> byte, hn::Vec<D> mask,
                                     uint8_t* HWY_RESTRICT out) {
  constexpr int kShift = kJ * kBits;
  hn::Vec<D> v = kShift == 0 ? byte : hn::ShiftRight<kShift>(byte);
  if constexpr (kJ + 1 < 8 / kBits) {
    v = hn::And(v, mask);
  }
  hn::StoreU(v, d8, out);
}

#if HWY_HAVE_SCALABLE
template <int kBits, int kJ = 0, class D>
HWY_INLINE void UnpackSubbyteByte(D d8, hn::Vec<D> byte, hn::Vec<D> mask,
                                  char* HWY_RESTRICT row_b, int64_t ldb) {
  StoreUnpackedSubbyte<kBits, kJ>(d8, byte, mask,
                                  reinterpret_cast<uint8_t*>(row_b + kJ * ldb));
  if constexpr (kJ + 1 < 8 / kBits) {
    UnpackSubbyteByte<kBits, kJ + 1>(d8, byte, mask, row_b, ldb);
  }
}
#else
template <int kBits, int kBatch, int kJ = 0, class D>
HWY_INLINE void UnpackSubbyteBatch(D d8, const hn::Vec<D> (&x)[kBatch][4],
                                   int byte_idx, hn::Vec<D> mask,
                                   char* HWY_RESTRICT row_b, int64_t ldb,
                                   int64_t lanes) {
  auto* out = reinterpret_cast<uint8_t*>(row_b + kJ * ldb);
  for (int m = 0; m < kBatch; ++m) {
    StoreUnpackedSubbyte<kBits, kJ>(d8, x[m][byte_idx], mask, out + m * lanes);
  }
  if constexpr (kJ + 1 < 8 / kBits) {
    UnpackSubbyteBatch<kBits, kBatch, kJ + 1>(d8, x, byte_idx, mask, row_b, ldb,
                                              lanes);
  }
}
#endif

template <int kBits, int kBatch = 1, class D>
HWY_INLINE void DeinterleaveSubbyteLoop(D d8, const char* HWY_RESTRICT a,
                                        char* HWY_RESTRICT b, int64_t ldb,
                                        int64_t& i, int64_t n) {
  using V8 = hn::Vec<D>;
  const int64_t lanes = static_cast<int64_t>(hn::Lanes(d8));
  constexpr int kElemsPerByte = 8 / kBits;
  const V8 mask = hn::Set(d8, (1u << kBits) - 1u);
  for (; i + kBatch * lanes <= n; i += kBatch * lanes) {
#if HWY_HAVE_SCALABLE
    static_assert(kBatch == 1);
    V8 x0, x1, x2, x3;
    FastLoadInterleaved4(d8, reinterpret_cast<const uint8_t*>(a + i * 4), x0,
                         x1, x2, x3);
    UnpackSubbyteByte<kBits>(d8, x0, mask, b + i, ldb);
    UnpackSubbyteByte<kBits>(d8, x1, mask, b + kElemsPerByte * ldb + i, ldb);
    UnpackSubbyteByte<kBits>(d8, x2, mask, b + 2 * kElemsPerByte * ldb + i,
                             ldb);
    UnpackSubbyteByte<kBits>(d8, x3, mask, b + 3 * kElemsPerByte * ldb + i,
                             ldb);
#else
    V8 x[kBatch][4];
    for (int m = 0; m < kBatch; ++m) {
      FastLoadInterleaved4(
          d8, reinterpret_cast<const uint8_t*>(a + (i + m * lanes) * 4),
          x[m][0], x[m][1], x[m][2], x[m][3]);
    }
    for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
      UnpackSubbyteBatch<kBits, kBatch>(d8, x, byte_idx, mask,
                                        b + byte_idx * kElemsPerByte * ldb + i,
                                        ldb, lanes);
    }
#endif
  }
}

template <int kBits>
HWY_FLATTEN void DeinterleaveSubbyteImpl(const char* HWY_RESTRICT a,
                                         char* HWY_RESTRICT b, int64_t ldb,
                                         int64_t n) {
  int64_t i = 0;
#if HWY_ARCH_ARM_A64 && (HWY_TARGET & HWY_ALL_NEON)
  // Batch 4 vectors (a full 64-byte cache line per row) for 4-bit and 2
  // vectors (32-byte paired stores) for 1/2-bit on 128-bit NEON.
  DeinterleaveSubbyteLoop<kBits, kBits == 4 ? 4 : 2>(hn::Full128<uint8_t>(), a,
                                                     b, ldb, i, n);
#endif
  DeinterleaveSubbyteLoop<kBits>(hn::ScalableTag<uint8_t>(), a, b, ldb, i, n);
#if HWY_MIN_BYTES > 32
  DeinterleaveSubbyteLoop<kBits>(hn::FixedTag<uint8_t, 32>(), a, b, ldb, i, n);
#endif
#if HWY_MIN_BYTES > 16 || HWY_HAVE_SCALABLE
  DeinterleaveSubbyteLoop<kBits>(hn::Full128<uint8_t>(), a, b, ldb, i, n);
#endif
#if HWY_TARGET != HWY_SCALAR
  if (const hn::Full128<uint8_t> d128;
      i < n && n >= static_cast<int64_t>(hn::Lanes(d128))) {
    i = n - static_cast<int64_t>(hn::Lanes(d128));
    DeinterleaveSubbyteLoop<kBits>(d128, a, b, ldb, i, n);
    return;
  }
#endif
  constexpr int kElemsPerByte = 8 / kBits;
  constexpr uint8_t kMask = (1u << kBits) - 1u;
#if defined(__clang__)
  // This fallback only runs for `n < 16`; auto-vectorizing it bloats the frame
  // and regresses `BM_Transpose_Unpack4_threads_*_262157_perm_0_intile_`
  // `1024_128_8_1` by ~11% CPU / +17% instructions on AMD Milan.
// NOLINTNEXTLINE
#pragma clang loop vectorize(disable)
#endif
  for (; i < n; ++i) {
    for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
      const uint8_t in_byte = static_cast<uint8_t>(a[i * 4 + byte_idx]);
      for (int j = 0; j < kElemsPerByte; ++j) {
        const int row = byte_idx * kElemsPerByte + j;
        b[row * ldb + i] = static_cast<char>((in_byte >> (j * kBits)) & kMask);
      }
    }
  }
}

template <int kBits>
ABSL_ATTRIBUTE_FUNC_ALIGN(64)
HWY_FLATTEN void OpInterleaveSubbyteHwy(const TransposeOp* HWY_RESTRICT op,
                                        const char* HWY_RESTRICT a,
                                        char* HWY_RESTRICT b,
                                        char* HWY_RESTRICT /*scratch*/) {
  const int64_t count = op->count;
  const int64_t da = op->da;
  const int64_t db = op->db;
  const int64_t lda = op->lda;
  const int a_elems = op->a_elems;
  for (int64_t i = 0; i < count; ++i) {
    InterleaveSubbyteImpl<kBits>(a + i * da, lda, b + i * db, a_elems);
  }
}

template <int kBits>
ABSL_ATTRIBUTE_FUNC_ALIGN(64)
HWY_FLATTEN void OpDeinterleaveSubbyteHwy(const TransposeOp* HWY_RESTRICT op,
                                          const char* HWY_RESTRICT a,
                                          char* HWY_RESTRICT b,
                                          char* HWY_RESTRICT /*scratch*/) {
  const int64_t count = op->count;
  const int64_t da = op->da;
  const int64_t db = op->db;
  const int64_t ldb = op->ldb;
  const int b_elems = op->b_elems;
  for (int64_t i = 0; i < count; ++i) {
    DeinterleaveSubbyteImpl<kBits>(a + i * da, b + i * db, ldb, b_elems);
  }
}
}  // namespace HWY_NAMESPACE
}  // namespace xla
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace xla {
namespace {

// Bundles element size and row count into one type so `HWY_EXPORT_T` receives a
// single macro argument without a comma (required for Highway 1.4.0).
template <size_t elem_size, int k>
struct InterleaveSpec {
  static constexpr size_t kElemSize = elem_size;
  static constexpr int kRows = k;
};

template <size_t elem_size, int k>
TransposeOp::Fn GetInterleaveHwyOp() {
  EnsureHighwayTargetInitialized();
  using Spec = InterleaveSpec<elem_size, k>;
  HWY_EXPORT_T(Table, OpInterleaveHwy<Spec>);
  return HWY_DYNAMIC_POINTER_T(Table);
}

// Plain loop for larger K (5, 6, 7) or 16-byte interleave where the compiler's
// own codegen is used instead of an explicit Highway kernel.
template <size_t elem_size, int K>
ABSL_ATTRIBUTE_FUNC_ALIGN(64)
void OpInterleaveScalar(const TransposeOp* __restrict op,
                        const char* __restrict a, char* __restrict b,
                        char* __restrict /*scratch*/) {
  InterleaveScalarImpl<elem_size, K>(op->count, op->da, op->db, op->lda,
                                     op->a_elems, a, b);
}

template <size_t elem_size, int k>
TransposeOp::Fn PickInterleaveOp() {
  if constexpr (InterleaveKernelIsFaster(elem_size, k)) {
    if constexpr (elem_size <= 8 && k <= 4) {
      return GetInterleaveHwyOp<elem_size, k>();
    } else {
      return &OpInterleaveScalar<elem_size, k>;
    }
  }
  return nullptr;
}

template <size_t elem_size, int k>
TransposeOp::Fn GetDeinterleaveHwyOp() {
  EnsureHighwayTargetInitialized();
  using Spec = InterleaveSpec<elem_size, k>;
  HWY_EXPORT_T(Table, OpDeinterleaveHwy<Spec>);
  return HWY_DYNAMIC_POINTER_T(Table);
}

template <typename T, int K>
ABSL_ATTRIBUTE_FUNC_ALIGN(64)
void OpDeinterleaveScalar(const TransposeOp* __restrict op,
                          const char* __restrict a, char* __restrict b,
                          char* __restrict /*scratch*/) {
  DeinterleaveScalar<T, K>(op->count, op->da, op->db, op->ldb, op->b_elems, a,
                           b);
}

template <size_t elem_size, int k>
TransposeOp::Fn PickDeinterleaveOp() {
  if constexpr (DeinterleaveKernelIsFaster(elem_size, k)) {
    if constexpr (k <= 4) {
      return GetDeinterleaveHwyOp<elem_size, k>();
    } else {
      return &OpDeinterleaveScalar<hwy::UnsignedFromSize<elem_size>, k>;
    }
  }
  return nullptr;
}

template <int kBits>
TransposeOp::Fn GetInterleaveSubbyteHwyOp() {
  EnsureHighwayTargetInitialized();
  HWY_EXPORT_T(Table, OpInterleaveSubbyteHwy<kBits>);
  return HWY_DYNAMIC_POINTER_T(Table);
}

template <int kBits>
TransposeOp::Fn GetDeinterleaveSubbyteHwyOp() {
  EnsureHighwayTargetInitialized();
  HWY_EXPORT_T(Table, OpDeinterleaveSubbyteHwy<kBits>);
  return HWY_DYNAMIC_POINTER_T(Table);
}

}  // namespace

TransposeOp::Fn GetDeinterleaveOp(size_t elem_bits, int64_t k) {
  auto dispatch_k = [&](auto elem_tag) -> TransposeOp::Fn {
    constexpr size_t kSize = decltype(elem_tag)::value;
    switch (k) {
      case 2:
        return PickDeinterleaveOp<kSize, 2>();
      case 3:
        return PickDeinterleaveOp<kSize, 3>();
      case 4:
        return PickDeinterleaveOp<kSize, 4>();
      case 5:
        return PickDeinterleaveOp<kSize, 5>();
      case 6:
        return PickDeinterleaveOp<kSize, 6>();
      case 7:
        return PickDeinterleaveOp<kSize, 7>();
      default:
        return nullptr;
    }
  };
  switch (elem_bits) {
    case 1:
      return k == 32 ? GetDeinterleaveSubbyteHwyOp<1>() : nullptr;
    case 2:
      return k == 16 ? GetDeinterleaveSubbyteHwyOp<2>() : nullptr;
    case 4:
      return k == 8 ? GetDeinterleaveSubbyteHwyOp<4>() : nullptr;
    case 8:
      return dispatch_k(std::integral_constant<size_t, 1>{});
    case 16:
      return dispatch_k(std::integral_constant<size_t, 2>{});
    case 32:
      return dispatch_k(std::integral_constant<size_t, 4>{});
    case 64:
      return dispatch_k(std::integral_constant<size_t, 8>{});
    default:
      return nullptr;
  }
}

TransposeOp::Fn GetInterleaveOp(size_t elem_bits, int64_t k) {
  auto dispatch_k = [&](auto elem_tag) -> TransposeOp::Fn {
    constexpr size_t kSize = decltype(elem_tag)::value;
    switch (k) {
      case 2:
        return PickInterleaveOp<kSize, 2>();
      case 3:
        return PickInterleaveOp<kSize, 3>();
      case 4:
        return PickInterleaveOp<kSize, 4>();
      case 5:
        return PickInterleaveOp<kSize, 5>();
      case 6:
        return PickInterleaveOp<kSize, 6>();
      case 7:
        return PickInterleaveOp<kSize, 7>();
      default:
        return nullptr;
    }
  };
  switch (elem_bits) {
    case 1:
      return k == 32 ? GetInterleaveSubbyteHwyOp<1>() : nullptr;
    case 2:
      return k == 16 ? GetInterleaveSubbyteHwyOp<2>() : nullptr;
    case 4:
      return k == 8 ? GetInterleaveSubbyteHwyOp<4>() : nullptr;
    case 8:
      return dispatch_k(std::integral_constant<size_t, 1>{});
    case 16:
      return dispatch_k(std::integral_constant<size_t, 2>{});
    case 32:
      return dispatch_k(std::integral_constant<size_t, 4>{});
    case 64:
      return dispatch_k(std::integral_constant<size_t, 8>{});
    case 128:
      return dispatch_k(std::integral_constant<size_t, 16>{});
    default:
      return nullptr;
  }
}

}  // namespace xla
#endif
