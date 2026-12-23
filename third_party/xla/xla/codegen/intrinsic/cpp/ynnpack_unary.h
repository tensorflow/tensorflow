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

#ifndef XLA_CODEGEN_INTRINSIC_CPP_YNNPACK_UNARY_H_
#define XLA_CODEGEN_INTRINSIC_CPP_YNNPACK_UNARY_H_

#include "xla/codegen/intrinsic/cpp/vector_ops.h"

#if defined(__has_attribute) && __has_attribute(ext_vector_type) && \
    defined(__has_builtin) && __has_builtin(__builtin_vectorelements)

namespace xla::codegen {

Vec4f xla_exp_v4f32(Vec4f x) asm("xla.exp.v4f32");
Vec2d xla_exp_v2f64(Vec2d x) asm("xla.exp.v2f64");

Vec4f xla_expm1_v4f32(Vec4f x) asm("xla.expm1.v4f32");
Vec2d xla_expm1_v2f64(Vec2d x) asm("xla.expm1.v2f64");

Vec4f xla_log_v4f32(Vec4f x) asm("xla.log.v4f32");
Vec2d xla_log_v2f64(Vec2d x) asm("xla.log.v2f64");

Vec4f xla_log1p_v4f32(Vec4f x) asm("xla.log1p.v4f32");
Vec2d xla_log1p_v2f64(Vec2d x) asm("xla.log1p.v2f64");

}  // namespace xla::codegen

#endif  // defined(__has_attribute) && __has_attribute(ext_vector_type) &&
        // defined(__has_builtin) && __has_builtin(__builtin_vectorelements)

#endif  // XLA_CODEGEN_INTRINSIC_CPP_YNNPACK_UNARY_H_
