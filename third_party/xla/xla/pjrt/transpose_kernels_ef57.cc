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

#include <cstdint>
#include <cstring>
#include <limits>  // IWYU pragma: keep

#include "absl/base/attributes.h"
#include "xla/ef57.h"
#include "xla/pjrt/transpose_kernels.h"
#include "xla/pjrt/transpose_kernels_internal.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "xla/pjrt/transpose_kernels_ef57.cc"  // NOLINT(whitespace/line_length)
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace xla {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

ABSL_ATTRIBUTE_FUNC_ALIGN(64)
HWY_FLATTEN void OpConvertF64ToEf57Hwy(const TransposeOp* HWY_RESTRICT op,
                                       const char* HWY_RESTRICT a,
                                       char* HWY_RESTRICT b,
                                       char* HWY_RESTRICT /*scratch*/) {
  const int64_t count = op->count;
  const int64_t da = op->da;
  const int64_t db = op->db;
  const int64_t doubles = op->lda;
  const bool use_simd =
      doubles > 1 &&
      ((reinterpret_cast<uintptr_t>(a) | static_cast<uintptr_t>(da)) %
           alignof(double) ==
       0) &&
      ((reinterpret_cast<uintptr_t>(b) | static_cast<uintptr_t>(db)) %
           alignof(float) ==
       0);
  for (int64_t i = 0; i < count; ++i) {
    const char* src = a + i * da;
    char* dst = b + i * db;
    int64_t j = 0;
    if (use_simd) {
      const double* in = reinterpret_cast<const double*>(src);
      float* out = reinterpret_cast<float*>(dst);
#if (HWY_TARGET & HWY_ALL_SVE)
      // SVE `fcvt` already places converted floats in even 32-bit lanes, so
      // `svtrn1_f32(hi, lo)` interleaves pairs directly without `uzp1`/`st2w`.
      const svbool_t pt = svptrue_b64();
      const svbool_t pf = svptrue_b32();
      const int64_t n = static_cast<int64_t>(svcntd());
      const svfloat32_t inf =
          svdup_n_f32(std::numeric_limits<float>::infinity());
      const svfloat32_t zero = svdup_n_f32(0.0f);
      for (; j + n <= doubles; j += n) {
        const svfloat64_t x = svld1_f64(pt, in + j);
        const svfloat32_t hi = svcvt_f32_f64_x(pt, x);
        const svfloat64_t hi_f64 = svcvt_f64_f32_x(pt, hi);
        const svfloat32_t lo_raw =
            svcvt_f32_f64_x(pt, svsub_f64_x(pt, x, hi_f64));
        const svbool_t finite = svcmplt_f32(pt, svabs_f32_x(pt, hi), inf);
        const svbool_t is_zero = svcmpeq_f32(pt, hi, zero);
        // Propagate -0.0f to lo so double(hi) + double(lo) preserves -0.0.
        const svfloat32_t lo =
            svsel_f32(is_zero, hi, svsel_f32(finite, lo_raw, zero));
        svst1_f32(pf, out + 2 * j, svtrn1_f32(hi, lo));
      }
#else
      const hn::ScalableTag<double> dd;
      const hn::Rebind<float, decltype(dd)> df;
      const int64_t n = static_cast<int64_t>(hn::Lanes(dd));
      const auto inf = hn::Inf(df);
      const auto zero = hn::Zero(df);
      for (; j + n <= doubles; j += n) {
        const auto x = hn::LoadU(dd, in + j);
        const auto hi = hn::DemoteTo(df, x);
        const auto lo_finite = hn::IfThenElseZero(
            hn::Lt(hn::Abs(hi), inf),
            hn::DemoteTo(df, hn::Sub(x, hn::PromoteTo(dd, hi))));
        // Propagate -0.0f to lo so double(hi) + double(lo) preserves -0.0.
        const auto lo = hn::IfThenElse(hn::Eq(hi, zero), hi, lo_finite);
        hn::StoreInterleaved2(hi, lo, df, out + 2 * j);
      }
#endif
    }
    for (; j < doubles; ++j) {
      double x;
      std::memcpy(&x, src + j * sizeof(double), sizeof(double));
      const auto [hi, lo] = SplitF64ToF32(x);
      std::memcpy(dst + 2 * j * sizeof(float), &hi, sizeof(float));
      std::memcpy(dst + (2 * j + 1) * sizeof(float), &lo, sizeof(float));
    }
  }
}

ABSL_ATTRIBUTE_FUNC_ALIGN(64)
HWY_FLATTEN void OpConvertEf57ToF64Hwy(const TransposeOp* HWY_RESTRICT op,
                                       const char* HWY_RESTRICT a,
                                       char* HWY_RESTRICT b,
                                       char* HWY_RESTRICT /*scratch*/) {
  const int64_t count = op->count;
  const int64_t da = op->da;
  const int64_t db = op->db;
  const int64_t doubles = op->lda;
  const bool use_simd =
      doubles > 1 &&
      ((reinterpret_cast<uintptr_t>(a) | static_cast<uintptr_t>(da)) %
           alignof(float) ==
       0) &&
      ((reinterpret_cast<uintptr_t>(b) | static_cast<uintptr_t>(db)) %
           alignof(double) ==
       0);
  for (int64_t i = 0; i < count; ++i) {
    const char* src = a + i * da;
    char* dst = b + i * db;
    int64_t j = 0;
    if (use_simd) {
      const float* in = reinterpret_cast<const float*>(src);
      double* out = reinterpret_cast<double*>(dst);
      const hn::ScalableTag<double> dd;
      const hn::Rebind<float, decltype(dd)> df;
      const int64_t n = static_cast<int64_t>(hn::Lanes(dd));
      for (; j + n <= doubles; j += n) {
        hn::Vec<decltype(df)> hi;
        hn::Vec<decltype(df)> lo;
        hn::LoadInterleaved2(df, in + 2 * j, hi, lo);
        hn::StoreU(hn::Add(hn::PromoteTo(dd, hi), hn::PromoteTo(dd, lo)), dd,
                   out + j);
      }
    }
    for (; j < doubles; ++j) {
      float hi;
      float lo;
      std::memcpy(&hi, src + 2 * j * sizeof(float), sizeof(float));
      std::memcpy(&lo, src + (2 * j + 1) * sizeof(float), sizeof(float));
      const double out = static_cast<double>(hi) + static_cast<double>(lo);
      std::memcpy(dst + j * sizeof(double), &out, sizeof(double));
    }
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace xla
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace xla {
namespace {
HWY_EXPORT(OpConvertF64ToEf57Hwy);
HWY_EXPORT(OpConvertEf57ToF64Hwy);
}  // namespace

TransposeOp::Fn GetConvertF64ToEf57Op() {
  EnsureHighwayTargetInitialized();
  return HWY_DYNAMIC_POINTER(OpConvertF64ToEf57Hwy);
}

TransposeOp::Fn GetConvertEf57ToF64Op() {
  EnsureHighwayTargetInitialized();
  return HWY_DYNAMIC_POINTER(OpConvertEf57ToF64Hwy);
}

}  // namespace xla
#endif  // HWY_ONCE
