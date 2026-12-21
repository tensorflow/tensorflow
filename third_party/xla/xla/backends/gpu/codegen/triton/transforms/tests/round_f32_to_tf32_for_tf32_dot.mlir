// Copyright 2026 The OpenXLA Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================
// RUN: xla-opt %s --round-f32-to-tf32-for-tf32-dot-rewrite | FileCheck %s

// CHECK-LABEL: func @rounds_both_plain_f32_operands
func.func @rounds_both_plain_f32_operands(
    %a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  // CHECK: %[[A:.*]] = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK-SAME: %arg0
  // CHECK: %[[B:.*]] = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK-SAME: %arg1
  // CHECK: tt.dot %[[A]], %[[B]], %arg2, inputPrecision = tf32
  %dot = tt.dot %a, %b, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @skips_rounding_for_bf16_extf_and_trans
func.func @skips_rounding_for_bf16_extf_and_trans(
    %a: tensor<16x16xf32>, %b: tensor<16x16xbf16>, %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %b_f32 = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
  %b_t = tt.trans %b_f32 {order = array<i32: 1, 0>}
      : tensor<16x16xf32> -> tensor<16x16xf32>
  // CHECK: %[[B_T:.*]] = tt.trans
  // CHECK: %[[A:.*]] = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK-SAME: %arg0
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot %[[A]], %[[B_T]], %arg2, inputPrecision = tf32
  %dot = tt.dot %a, %b_t, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @skips_rounding_for_f16_and_i8_operands
func.func @skips_rounding_for_f16_and_i8_operands(
    %a: tensor<16x16xf16>, %b: tensor<16x16xi8>, %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %a_f32 = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
  %b_f32 = arith.sitofp %b : tensor<16x16xi8> to tensor<16x16xf32>
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot {{.*}} inputPrecision = tf32
  %dot = tt.dot %a_f32, %b_f32, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @skips_rounding_for_fp8_fptofp_and_negf
func.func @skips_rounding_for_fp8_fptofp_and_negf(
    %a: tensor<16x16xf8E4M3FN>, %b: tensor<16x16xf32>, %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %a_f32 = tt.fp_to_fp %a : tensor<16x16xf8E4M3FN> -> tensor<16x16xf32>
  %a_neg = arith.negf %a_f32 : tensor<16x16xf32>
  // CHECK: %[[A_NEG:.*]] = arith.negf
  // CHECK: %[[B:.*]] = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK-SAME: %arg1
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot %[[A_NEG]], %[[B]], %arg2, inputPrecision = tf32
  %dot = tt.dot %a_neg, %b, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @rounds_wide_int_and_inexact_constant
func.func @rounds_wide_int_and_inexact_constant(
    %a: tensor<16x16xi16>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %a_f32 = arith.sitofp %a : tensor<16x16xi16> to tensor<16x16xf32>
  %b_inexact = arith.constant dense<1.0001234> : tensor<16x16xf32>
  // CHECK: tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK: tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK: tt.dot {{.*}} inputPrecision = tf32
  %dot = tt.dot %a_f32, %b_inexact, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @skips_rounding_for_exact_constant_and_select
func.func @skips_rounding_for_exact_constant_and_select(
    %cond: tensor<16x16xi1>, %a: tensor<16x16xbf16>, %b: tensor<16x16xi8>,
    %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %a_f32 = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %cst = arith.constant dense<1.5> : tensor<16x16xf32>
  %sel = arith.select %cond, %a_f32, %cst : tensor<16x16xi1>, tensor<16x16xf32>
  %b_f32 = arith.uitofp %b : tensor<16x16xi8> to tensor<16x16xf32>
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot {{.*}} inputPrecision = tf32
  %dot = tt.dot %sel, %b_f32, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @rounds_product_of_bf16_operands
func.func @rounds_product_of_bf16_operands(
    %a: tensor<16x16xbf16>, %b: tensor<16x16xbf16>, %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %a_f32 = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %b_f32 = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
  %prod = arith.mulf %a_f32, %b_f32 : tensor<16x16xf32>
  // CHECK: %[[PROD:.*]] = arith.mulf
  // CHECK: %[[ROUNDED:.*]] = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK-SAME: %[[PROD]]
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot %[[ROUNDED]], %{{.*}}, %arg2, inputPrecision = tf32
  %dot = tt.dot %prod, %b_f32, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @rounds_select_with_one_inexact_arm
func.func @rounds_select_with_one_inexact_arm(
    %cond: tensor<16x16xi1>, %a: tensor<16x16xbf16>, %b: tensor<16x16xf32>,
    %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %a_f32 = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %sel = arith.select %cond, %a_f32, %b : tensor<16x16xi1>, tensor<16x16xf32>
  // CHECK: %[[SEL:.*]] = arith.select
  // CHECK: %[[ROUNDED:.*]] = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK-SAME: %[[SEL]]
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot %[[ROUNDED]], %{{.*}}, %arg3, inputPrecision = tf32
  %dot = tt.dot %sel, %a_f32, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @handles_i12_signed_vs_unsigned_boundary
func.func @handles_i12_signed_vs_unsigned_boundary(
    %a: tensor<16x16xi12>, %b: tensor<16x16xi12>, %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %a_f32 = arith.sitofp %a : tensor<16x16xi12> to tensor<16x16xf32>
  %b_f32 = arith.uitofp %b : tensor<16x16xi12> to tensor<16x16xf32>
  // CHECK: %[[A:.*]] = arith.sitofp
  // CHECK: %[[B:.*]] = arith.uitofp
  // CHECK: %[[B_ROUNDED:.*]] = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK-SAME: %[[B]]
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot %[[A]], %[[B_ROUNDED]], %arg2, inputPrecision = tf32
  %dot = tt.dot %a_f32, %b_f32, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @rounds_f64_fptofp_operand
func.func @rounds_f64_fptofp_operand(
    %a: tensor<16x16xf64>, %b: tensor<16x16xbf16>, %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %a_f32 = tt.fp_to_fp %a, rounding = rtne
      : tensor<16x16xf64> -> tensor<16x16xf32>
  %b_f32 = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
  // CHECK: %[[A:.*]] = tt.fp_to_fp
  // CHECK: %[[B:.*]] = arith.extf
  // CHECK: %[[A_ROUNDED:.*]] = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK-SAME: %[[A]]
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot %[[A_ROUNDED]], %[[B]], %arg2, inputPrecision = tf32
  %dot = tt.dot %a_f32, %b_f32, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @skips_rounding_for_scalar_constant_and_passthrough_ops
func.func @skips_rounding_for_scalar_constant_and_passthrough_ops(
    %cond: i1, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %c1 = arith.constant 1.5 : f32
  %c2 = arith.constant -2.0 : f32
  %sel = arith.select %cond, %c1, %c2 : f32
  %abs = math.absf %sel : f32
  %splat_1d = tt.splat %abs : f32 -> tensor<16xf32>
  %exp = tt.expand_dims %splat_1d {axis = 1 : i32}
      : tensor<16xf32> -> tensor<16x1xf32>
  %bcast = tt.broadcast %exp : tensor<16x1xf32> -> tensor<16x16xf32>
  %splat_flat = tt.splat %sel : f32 -> tensor<256xf32>
  %resh = tt.reshape %splat_flat : tensor<256xf32> -> tensor<16x16xf32>
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot {{.*}} inputPrecision = tf32
  %dot = tt.dot %bcast, %resh, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}

// CHECK-LABEL: func @rounds_inexact_scalar_constant_splat
func.func @rounds_inexact_scalar_constant_splat(
    %cond: i1, %b: tensor<16x16xbf16>, %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %c1 = arith.constant 1.5 : f32
  %c2 = arith.constant 1.0001234 : f32
  %sel = arith.select %cond, %c1, %c2 : f32
  %splat = tt.splat %sel : f32 -> tensor<16x16xf32>
  %b_f32 = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
  // CHECK: %[[SPLAT:.*]] = tt.splat
  // CHECK: %[[ROUNDED:.*]] = tt.elementwise_inline_asm "cvt.rna.tf32.f32 $0, $1;"
  // CHECK-SAME: %[[SPLAT]]
  // CHECK-NOT: cvt.rna.tf32.f32
  // CHECK: tt.dot %[[ROUNDED]], %{{.*}}, %arg2, inputPrecision = tf32
  %dot = tt.dot %splat, %b_f32, %c, inputPrecision = tf32
      : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  return %dot : tensor<16x16xf32>
}
