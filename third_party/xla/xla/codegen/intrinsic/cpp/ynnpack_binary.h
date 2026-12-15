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

#ifndef XLA_CODEGEN_INTRINSIC_CPP_YNNPACK_BINARY_H_
#define XLA_CODEGEN_INTRINSIC_CPP_YNNPACK_BINARY_H_

#include "xla/codegen/intrinsic/cpp/vector_ops.h"

namespace xla::codegen {

float xla_pow_f32(float x, float y) asm("xla.pow.f32.f32");
Vec2f xla_pow_v2f32(Vec2f x, Vec2f y) asm("xla.pow.v2f32.v2f32");
Vec4f xla_pow_v4f32(Vec4f x, Vec4f y) asm("xla.pow.v4f32.v4f32");
Vec8f xla_pow_v8f32(Vec8f x, Vec8f y) asm("xla.pow.v8f32.v8f32");
Vec16f xla_pow_v16f32(Vec16f x, Vec16f y) asm("xla.pow.v16f32.v16f32");

double xla_pow_f64(double x, double y) asm("xla.pow.f64.f64");
Vec2d xla_pow_v2f64(Vec2d x, Vec2d y) asm("xla.pow.v2f64.v2f64");
Vec4d xla_pow_v4f64(Vec4d x, Vec4d y) asm("xla.pow.v4f64.v4f64");
Vec8d xla_pow_v8f64(Vec8d x, Vec8d y) asm("xla.pow.v8f64.v8f64");

}  // namespace xla::codegen

#endif  // XLA_CODEGEN_INTRINSIC_CPP_YNNPACK_BINARY_H_
