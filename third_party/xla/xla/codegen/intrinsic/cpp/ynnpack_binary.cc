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

#include "xla/codegen/intrinsic/cpp/ynnpack_binary.h"

#include <cstddef>

#include "ynnpack/base/simd/gnu_vector.h"
#include "ynnpack/base/simd/vec.h"
#include "xla/codegen/intrinsic/cpp/vector_ops.h"

namespace xla::codegen {
namespace {

template <typename T, size_t N, typename VecType>
inline VecType VectorPow(VecType x, VecType y) {
  return ynn::simd::pow(ynn::simd::vec<T, N>(x), ynn::simd::vec<T, N>(y)).v_;
}

}  // namespace

float xla_pow_f32(float x, float y) {
  return VectorPow<float, 4>(Vec4f{x, 1.0f, 1.0f, 1.0f},
                             Vec4f{y, 1.0f, 1.0f, 1.0f})[0];
}
Vec2f xla_pow_v2f32(Vec2f x, Vec2f y) { return VectorPow<float, 2>(x, y); }
Vec4f xla_pow_v4f32(Vec4f x, Vec4f y) { return VectorPow<float, 4>(x, y); }
Vec8f xla_pow_v8f32(Vec8f x, Vec8f y) { return VectorPow<float, 8>(x, y); }
Vec16f xla_pow_v16f32(Vec16f x, Vec16f y) { return VectorPow<float, 16>(x, y); }

double xla_pow_f64(double x, double y) {
  return VectorPow<double, 2>(Vec2d{x, 1.0}, Vec2d{y, 1.0})[0];
}
Vec2d xla_pow_v2f64(Vec2d x, Vec2d y) { return VectorPow<double, 2>(x, y); }
Vec4d xla_pow_v4f64(Vec4d x, Vec4d y) { return VectorPow<double, 4>(x, y); }
Vec8d xla_pow_v8f64(Vec8d x, Vec8d y) { return VectorPow<double, 8>(x, y); }

}  // namespace xla::codegen
#endif  // defined(__has_attribute) && __has_attribute(ext_vector_type) &&
        // defined(__has_builtin) && __has_builtin(__builtin_vectorelements)
