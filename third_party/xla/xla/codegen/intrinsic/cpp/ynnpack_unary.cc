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

#if defined(__has_attribute) && __has_attribute(ext_vector_type) && \
    defined(__has_builtin) && __has_builtin(__builtin_vectorelements)

#include "xla/codegen/intrinsic/cpp/ynnpack_unary.h"

#include <cstddef>

#include "ynnpack/base/simd/gnu_vector.h"
#include "ynnpack/base/simd/vec.h"
#include "xla/codegen/intrinsic/cpp/vector_ops.h"

namespace xla::codegen {
namespace {

template <typename T, size_t N, typename VecType>
inline VecType VectorExp(VecType x) {
  return ynn::simd::exp(ynn::simd::vec<T, N>(x)).v_;
}

template <typename T, size_t N, typename VecType>
inline VecType VectorExpm1(VecType x) {
  return ynn::simd::expm1(ynn::simd::vec<T, N>(x)).v_;
}

template <typename T, size_t N, typename VecType>
inline VecType VectorLog(VecType x) {
  return ynn::simd::log(ynn::simd::vec<T, N>(x)).v_;
}

template <typename T, size_t N, typename VecType>
inline VecType VectorLog1p(VecType x) {
  ynn::simd::vec<T, N> v(x);
  return ynn::simd::copysign(ynn::simd::log1p(v), v).v_;
}

}  // namespace

Vec4f xla_exp_v4f32(Vec4f x) { return VectorExp<float, 4>(x); }
Vec2d xla_exp_v2f64(Vec2d x) { return VectorExp<double, 2>(x); }

Vec4f xla_expm1_v4f32(Vec4f x) { return VectorExpm1<float, 4>(x); }
Vec2d xla_expm1_v2f64(Vec2d x) { return VectorExpm1<double, 2>(x); }

Vec4f xla_log_v4f32(Vec4f x) { return VectorLog<float, 4>(x); }
Vec2d xla_log_v2f64(Vec2d x) { return VectorLog<double, 2>(x); }

Vec4f xla_log1p_v4f32(Vec4f x) { return VectorLog1p<float, 4>(x); }
Vec2d xla_log1p_v2f64(Vec2d x) { return VectorLog1p<double, 2>(x); }

}  // namespace xla::codegen
#endif  // defined(__has_attribute) && __has_attribute(ext_vector_type) &&
        // defined(__has_builtin) && __has_builtin(__builtin_vectorelements)
