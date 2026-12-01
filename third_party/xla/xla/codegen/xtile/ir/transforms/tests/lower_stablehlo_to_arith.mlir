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
// RUN: emitters_opt %s -split-input-file -stablehlo-lower-to-arith | FileCheck %s

func.func @lower_add_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.addi
  %0 = stablehlo.add %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_add_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: arith.addi
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xi32> to tensor<2x4xui32>
  %0 = stablehlo.add %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_add_with_float_operands(%arg0 : tensor<2x4xf32>, %arg1 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: arith.addf
  %0 = stablehlo.add %arg0, %arg1 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_sub_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.subi
  %0 = stablehlo.subtract %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_sub_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: arith.subi
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xi32> to tensor<2x4xui32>
  %0 = stablehlo.subtract %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_sub_with_float_operands(%arg0 : tensor<2x4xf32>, %arg1 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: arith.subf
  %0 = stablehlo.subtract %arg0, %arg1 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_divide_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.divsi
  %0 = stablehlo.divide %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_divide_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: arith.divui
  %0 = stablehlo.divide %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_divide_with_float_operands(%arg0 : tensor<2x4xf32>, %arg1 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: arith.divf
  %0 = stablehlo.divide %arg0, %arg1 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_rem_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.remsi
  %0 = stablehlo.remainder %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_rem_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: arith.remui
  %0 = stablehlo.remainder %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_rem_with_float_operands(%arg0 : tensor<2x4xf32>, %arg1 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: arith.remf
  %0 = stablehlo.remainder %arg0, %arg1 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_multiply_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.muli
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_multiply_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: arith.muli
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xi32> to tensor<2x4xui32>
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_multiply_with_float_operands(%arg0 : tensor<2x4xf32>, %arg1 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: arith.mulf
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_xor_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.xori
  %0 = stablehlo.xor %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_xor_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: arith.xori
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xi32> to tensor<2x4xui32>
  %0 = stablehlo.xor %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_or_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.ori
  %0 = stablehlo.or %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_or_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: arith.ori
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xi32> to tensor<2x4xui32>
  %0 = stablehlo.or %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_and_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.andi
  %0 = stablehlo.and %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_and_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: arith.andi
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xi32> to tensor<2x4xui32>
  %0 = stablehlo.and %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_maximum_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.maxsi
  %0 = stablehlo.maximum %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_maximum_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: arith.maxui
  %0 = stablehlo.maximum %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_maximum_with_float_operands(%arg0 : tensor<2x4xf32>, %arg1 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: arith.maximumf
  %0 = stablehlo.maximum %arg0, %arg1 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_minimum_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.minsi
  %0 = stablehlo.minimum %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_minimum_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: arith.minui
  %0 = stablehlo.minimum %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_minimum_with_float_operands(%arg0 : tensor<2x4xf32>, %arg1 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: arith.minimumf
  %0 = stablehlo.minimum %arg0, %arg1 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_abs_with_signless_operands(%arg0 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: math.absi
  %0 = stablehlo.abs %arg0 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_abs_with_float_operands(%arg0 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: math.absf
  %0 = stablehlo.abs %arg0 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_negate_with_signless_operands(%arg0 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: arith.subi
  %0 = stablehlo.negate %arg0 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_negate_with_unsigned_operands(%arg0 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: arith.subi
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xi32> to tensor<2x4xui32>
  %0 = stablehlo.negate %arg0 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

func.func @lower_negate_with_float_operands(%arg0 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: arith.negf
  %0 = stablehlo.negate %arg0 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_pow_with_float_operands(%arg0 : tensor<2x4xf32>, %arg1 : tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: math.powf
  %0 = stablehlo.power %arg0, %arg1 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

func.func @lower_pow_with_signless_operands(%arg0 : tensor<2x4xi32>, %arg1 : tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK: math.ipowi
  // CHECK-NOT: xla.is_unsigned
  %0 = stablehlo.power %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

func.func @lower_pow_with_unsigned_operands(%arg0 : tensor<2x4xui32>, %arg1 : tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: math.ipowi {{.*}} {xla.is_unsigned}
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xi32> to tensor<2x4xui32>
  %0 = stablehlo.power %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}
// -----

func.func @lower_convert_bf16_to_f32(%arg0: tensor<2x4xbf16>) -> tensor<2x4xf32> {
  // CHECK: %[[RES:.*]] = arith.extf %arg0 : tensor<2x4xbf16> to tensor<2x4xf32>
  // CHECK: return %[[RES]] : tensor<2x4xf32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xbf16>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @lower_convert_f32_to_bf16(%arg0: tensor<2x4xf32>) -> tensor<2x4xbf16> {
  // CHECK: %[[RES:.*]] = arith.truncf %arg0 : tensor<2x4xf32> to tensor<2x4xbf16>
  // CHECK: return %[[RES]] : tensor<2x4xbf16>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xf32>) -> tensor<2x4xbf16>
  return %0 : tensor<2x4xbf16>
}

// -----

func.func @lower_convert_i8_to_bf16(%arg0: tensor<2x4xi8>) -> tensor<2x4xbf16> {
  // CHECK: %[[RES:.*]] = arith.sitofp %arg0 : tensor<2x4xi8> to tensor<2x4xbf16>
  // CHECK: return %[[RES]] : tensor<2x4xbf16>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xi8>) -> tensor<2x4xbf16>
  return %0 : tensor<2x4xbf16>
}

// -----

func.func @lower_convert_f64_to_f32(%arg0: tensor<2x4xf64>) -> tensor<2x4xf32> {
  // CHECK: %[[RES:.*]] = arith.truncf %arg0 : tensor<2x4xf64> to tensor<2x4xf32>
  // CHECK: return %[[RES]] : tensor<2x4xf32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xf64>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @lower_convert_f16_to_f32(%arg0: tensor<2x4xf16>) -> tensor<2x4xf32> {
  // CHECK: %[[RES:.*]] = arith.extf %arg0 : tensor<2x4xf16> to tensor<2x4xf32>
  // CHECK: return %[[RES]] : tensor<2x4xf32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xf16>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @lower_convert_f8E4M3FN_to_f8E5M2(%arg0: tensor<2x4xf8E4M3FN>) -> tensor<2x4xf8E5M2> {
  // CHECK: %[[FP16:.*]] = arith.extf %arg0 : tensor<2x4xf8E4M3FN> to tensor<2x4xf16>
  // CHECK: %[[RES:.*]] = arith.truncf %[[FP16]] : tensor<2x4xf16> to tensor<2x4xf8E5M2>
  // CHECK: return %[[RES]] : tensor<2x4xf8E5M2>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xf8E4M3FN>) -> tensor<2x4xf8E5M2>
  return %0 : tensor<2x4xf8E5M2>
}

// -----

func.func @lower_convert_i8_to_i32(%arg0: tensor<2x4xi8>) -> tensor<2x4xi32> {
  // CHECK: %[[RES:.*]] = arith.extsi %arg0 : tensor<2x4xi8> to tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xi8>) -> tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

// -----

func.func @lower_convert_i1_to_i32(%arg0: tensor<2x4xi1>) -> tensor<2x4xi32> {
  // CHECK: %[[RES:.*]] = arith.extui %arg0 : tensor<2x4xi1> to tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xi1>) -> tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

// -----

func.func @lower_convert_ui8_to_ui32(%arg0: tensor<2x4xui8>) -> tensor<2x4xui32> {
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xui8> to tensor<2x4xi8>
  // CHECK: %[[RES:.*]] = arith.extui %{{.*}} : tensor<2x4xi8> to tensor<2x4xi32>
  // CHECK: builtin.unrealized_conversion_cast %{{.*}} : tensor<2x4xi32> to tensor<2x4xui32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xui8>) -> tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

// -----

func.func @lower_convert_i32_to_i8(%arg0: tensor<2x4xi32>) -> tensor<2x4xi8> {
  // CHECK: %[[RES:.*]] = arith.trunci %arg0 : tensor<2x4xi32> to tensor<2x4xi8>
  // CHECK: return %[[RES]] : tensor<2x4xi8>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xi32>) -> tensor<2x4xi8>
  return %0 : tensor<2x4xi8>
}

// -----

func.func @lower_convert_i32_to_i1(%arg0: tensor<2x4xi32>) -> tensor<2x4xi1> {
  // CHECK: %[[ZERO:.*]] = arith.constant dense<0> : tensor<2x4xi32> 
  // CHECK: %[[RES:.*]] = arith.cmpi ne, %arg0, %[[ZERO]] : tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi1>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xi32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

// -----

func.func @lower_convert_i1_to_f32(%arg0: tensor<2x4xi1>) -> tensor<2x4xf32> {
  // CHECK: %[[RES:.*]] = arith.uitofp %arg0 : tensor<2x4xi1> to tensor<2x4xf32>
  // CHECK: return %[[RES]] : tensor<2x4xf32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xi1>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @lower_convert_i32_to_f32(%arg0: tensor<2x4xi32>) -> tensor<2x4xf32> {
  // CHECK: %[[RES:.*]] = arith.sitofp %arg0 : tensor<2x4xi32> to tensor<2x4xf32>
  // CHECK: return %[[RES]] : tensor<2x4xf32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xi32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @lower_convert_f32_to_i1(%arg0: tensor<2x4xf32>) -> tensor<2x4xi1> {
  // CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<2x4xf32>
  // CHECK: %[[RES:.*]] = arith.cmpf une, %arg0, %[[ZERO]] : tensor<2x4xf32>
  // CHECK: return %[[RES]] : tensor<2x4xi1>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xf32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

// -----

func.func @lower_convert_f32_to_i32(%arg0: tensor<2x4xf32>) -> tensor<2x4xi32> {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<2x4xi32>
  // CHECK-DAG: %[[MAX_INT:.*]] = arith.constant dense<2147483647> : tensor<2x4xi32>
  // CHECK-DAG: %[[MAX_FLOAT:.*]] = arith.constant dense<2.14748365E+9> : tensor<2x4xf32>
  // CHECK-DAG: %[[MIN_INT:.*]] = arith.constant dense<-2147483648> : tensor<2x4xi32>
  // CHECK-DAG: %[[MIN_FLOAT:.*]] = arith.constant dense<-2.14748365E+9> : tensor<2x4xf32>
  // CHECK: %[[FP2SI:.*]] = arith.fptosi %arg0 : tensor<2x4xf32> to tensor<2x4xi32>
  // CHECK: %[[CMP_MIN:.*]] = arith.cmpf ole, %arg0, %[[MIN_FLOAT]] : tensor<2x4xf32>
  // CHECK: %[[CLAMPED_MIN:.*]] = arith.select %[[CMP_MIN]], %[[MIN_INT]], %[[FP2SI]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: %[[CMP_MAX:.*]] = arith.cmpf oge, %arg0, %[[MAX_FLOAT]] : tensor<2x4xf32>
  // CHECK: %[[CLAMPED_MAX:.*]] = arith.select %[[CMP_MAX]], %[[MAX_INT]], %[[CLAMPED_MIN]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: %[[NAN_CMP:.*]] = arith.cmpf uno, %arg0, %arg0 : tensor<2x4xf32>
  // CHECK: %[[RES:.*]] = arith.select %[[NAN_CMP]], %[[ZERO]], %[[CLAMPED_MAX]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xf32>) -> tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}


// -----

func.func @lower_compare_eq_f32(%arg0: tensor<2x4xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpf oeq, %arg0, %arg1 : tensor<2x4xf32>
  %0 = stablehlo.compare EQ, %arg0, %arg1 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_ne_f32(%arg0: tensor<2x4xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpf une, %arg0, %arg1 : tensor<2x4xf32>
  %0 = stablehlo.compare NE, %arg0, %arg1 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_lt_f32(%arg0: tensor<2x4xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpf olt, %arg0, %arg1 : tensor<2x4xf32>
  %0 = stablehlo.compare LT, %arg0, %arg1 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_gt_f32(%arg0: tensor<2x4xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpf ogt, %arg0, %arg1 : tensor<2x4xf32>
  %0 = stablehlo.compare GT, %arg0, %arg1 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_le_f32(%arg0: tensor<2x4xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpf ole, %arg0, %arg1 : tensor<2x4xf32>
  %0 = stablehlo.compare LE, %arg0, %arg1 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

// -----

func.func @lower_compare_ge_f32(%arg0: tensor<2x4xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpf oge, %arg0, %arg1 : tensor<2x4xf32>
  %0 = stablehlo.compare GE, %arg0, %arg1 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_eq_i32(%arg0: tensor<2x4xi32>, %arg1: tensor<2x4xi32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpi eq, %arg0, %arg1 : tensor<2x4xi32>
  %0 = stablehlo.compare EQ, %arg0, %arg1 : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_ne_i32(%arg0: tensor<2x4xi32>, %arg1: tensor<2x4xi32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpi ne, %arg0, %arg1 : tensor<2x4xi32>
  %0 = stablehlo.compare NE, %arg0, %arg1 : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_lt_i32(%arg0: tensor<2x4xi32>, %arg1: tensor<2x4xi32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpi slt, %arg0, %arg1 : tensor<2x4xi32>
  %0 = stablehlo.compare LT, %arg0, %arg1 : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_gt_i32(%arg0: tensor<2x4xi32>, %arg1: tensor<2x4xi32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpi sgt, %arg0, %arg1 : tensor<2x4xi32>
  %0 = stablehlo.compare GT, %arg0, %arg1 : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_le_i32(%arg0: tensor<2x4xi32>, %arg1: tensor<2x4xi32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpi sle, %arg0, %arg1 : tensor<2x4xi32>
  %0 = stablehlo.compare LE, %arg0, %arg1 : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_ge_i32(%arg0: tensor<2x4xi32>, %arg1: tensor<2x4xi32>) -> tensor<2x4xi1> {
  // CHECK: %[[RES:.*]] = arith.cmpi sge, %arg0, %arg1 : tensor<2x4xi32>
  %0 = stablehlo.compare GE, %arg0, %arg1 : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

// -----

func.func @lower_compare_eq_ui32(%arg0: tensor<2x4xui32>, %arg1: tensor<2x4xui32>) -> tensor<2x4xi1> {
  // CHECK: %[[ARG0_CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[ARG1_CAST:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.cmpi eq, %[[ARG0_CAST]], %[[ARG1_CAST]] : tensor<2x4xi32>
  %0 = stablehlo.compare EQ, %arg0, %arg1 : (tensor<2x4xui32>, tensor<2x4xui32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_ne_ui32(%arg0: tensor<2x4xui32>, %arg1: tensor<2x4xui32>) -> tensor<2x4xi1> {
  // CHECK: %[[ARG0_CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[ARG1_CAST:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.cmpi ne, %[[ARG0_CAST]], %[[ARG1_CAST]] : tensor<2x4xi32>
  %0 = stablehlo.compare NE, %arg0, %arg1 : (tensor<2x4xui32>, tensor<2x4xui32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_lt_ui32(%arg0: tensor<2x4xui32>, %arg1: tensor<2x4xui32>) -> tensor<2x4xi1> {
  // CHECK: %[[ARG0_CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[ARG1_CAST:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.cmpi ult, %[[ARG0_CAST]], %[[ARG1_CAST]] : tensor<2x4xi32>
  %0 = stablehlo.compare LT, %arg0, %arg1 : (tensor<2x4xui32>, tensor<2x4xui32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_gt_ui32(%arg0: tensor<2x4xui32>, %arg1: tensor<2x4xui32>) -> tensor<2x4xi1> {
  // CHECK: %[[ARG0_CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[ARG1_CAST:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.cmpi ugt, %[[ARG0_CAST]], %[[ARG1_CAST]] : tensor<2x4xi32>
  %0 = stablehlo.compare GT, %arg0, %arg1 : (tensor<2x4xui32>, tensor<2x4xui32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_le_ui32(%arg0: tensor<2x4xui32>, %arg1: tensor<2x4xui32>) -> tensor<2x4xi1> {
  // CHECK: %[[ARG0_CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[ARG1_CAST:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.cmpi ule, %[[ARG0_CAST]], %[[ARG1_CAST]] : tensor<2x4xi32>
  %0 = stablehlo.compare LE, %arg0, %arg1 : (tensor<2x4xui32>, tensor<2x4xui32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

func.func @lower_compare_ge_ui32(%arg0: tensor<2x4xui32>, %arg1: tensor<2x4xui32>) -> tensor<2x4xi1> {
  // CHECK: %[[ARG0_CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[ARG1_CAST:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.cmpi uge, %[[ARG0_CAST]], %[[ARG1_CAST]] : tensor<2x4xi32>
  %0 = stablehlo.compare GE, %arg0, %arg1 : (tensor<2x4xui32>, tensor<2x4xui32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

// -----

func.func @lower_convert_ui8_to_i32(%arg0: tensor<2x4xui8>) -> tensor<2x4xi32> {
  // CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui8> to tensor<2x4xi8>
  // CHECK: %[[RES:.*]] = arith.extui %[[CAST]] : tensor<2x4xi8> to tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xui8>) -> tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

// -----

func.func @lower_convert_i8_to_ui32(%arg0: tensor<2x4xi8>) -> tensor<2x4xui32> {
  // CHECK: %[[EXT:.*]] = arith.extsi %arg0 : tensor<2x4xi8> to tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = builtin.unrealized_conversion_cast %[[EXT]] : tensor<2x4xi32> to tensor<2x4xui32>
  // CHECK: return %[[RES]] : tensor<2x4xui32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xi8>) -> tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

// -----

func.func @lower_convert_ui32_to_ui8(%arg0: tensor<2x4xui32>) -> tensor<2x4xui8> {
  // CHECK: %[[CAST0:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[TRUNC:.*]] = arith.trunci %[[CAST0]] : tensor<2x4xi32> to tensor<2x4xi8>
  // CHECK: %[[RES:.*]] = builtin.unrealized_conversion_cast %[[TRUNC]] : tensor<2x4xi8> to tensor<2x4xui8>
  // CHECK: return %[[RES]] : tensor<2x4xui8>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xui32>) -> tensor<2x4xui8>
  return %0 : tensor<2x4xui8>
}

// -----

func.func @lower_convert_ui32_to_i1(%arg0: tensor<2x4xui32>) -> tensor<2x4xi1> {
  // CHECK-DAG: %[[CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.cmpi ne, %[[CAST]], %[[ZERO]] : tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi1>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xui32>) -> tensor<2x4xi1>
  return %0 : tensor<2x4xi1>
}

// -----

func.func @lower_convert_i32_to_ui32(%arg0: tensor<2x4xi32>) -> tensor<2x4xui32> {
  // CHECK: %[[RES:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xi32> to tensor<2x4xui32>
  // CHECK: return %[[RES]] : tensor<2x4xui32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xi32>) -> tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

// -----

func.func @lower_convert_ui32_to_i32(%arg0: tensor<2x4xui32>) -> tensor<2x4xi32> {
  // CHECK: %[[RES:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xui32>) -> tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

// -----

func.func @lower_convert_f32_to_ui32(%arg0: tensor<2x4xf32>) -> tensor<2x4xui32> {
  // CHECK-DAG: %[[ZERO_INT:.*]] = arith.constant dense<0> : tensor<2x4xi32>
  // CHECK-DAG: %[[ZERO_FLOAT:.*]] = arith.constant dense<0.000000e+00> : tensor<2x4xf32>
  // CHECK-DAG: %[[MAX_INT:.*]] = arith.constant dense<-1> : tensor<2x4xi32>
  // CHECK-DAG: %[[MAX_FLOAT:.*]] = arith.constant dense<4.2949673E+9> : tensor<2x4xf32>
  // CHECK: %[[FP2UI:.*]] = arith.fptoui %arg0 : tensor<2x4xf32> to tensor<2x4xi32>
  // CHECK: %[[CMP_MIN:.*]] = arith.cmpf ole, %arg0, %[[ZERO_FLOAT]] : tensor<2x4xf32>
  // CHECK: %[[CLAMPED_MIN:.*]] = arith.select %[[CMP_MIN]], %[[ZERO_INT]], %[[FP2UI]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: %[[CMP_MAX:.*]] = arith.cmpf oge, %arg0, %[[MAX_FLOAT]] : tensor<2x4xf32>
  // CHECK: %[[CLAMPED_MAX:.*]] = arith.select %[[CMP_MAX]], %[[MAX_INT]], %[[CLAMPED_MIN]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: %[[NAN_CMP:.*]] = arith.cmpf uno, %arg0, %arg0 : tensor<2x4xf32>
  // CHECK: %[[RES_SIGNLESS:.*]] = arith.select %[[NAN_CMP]], %[[ZERO_INT]], %[[CLAMPED_MAX]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = builtin.unrealized_conversion_cast %[[RES_SIGNLESS]] : tensor<2x4xi32> to tensor<2x4xui32>
  // CHECK: return %[[RES]] : tensor<2x4xui32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xf32>) -> tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

// -----

func.func @lower_convert_ui32_to_f32(%arg0: tensor<2x4xui32>)
    -> tensor<2x4xf32> {
  // CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.uitofp %[[CAST]] : tensor<2x4xi32> to tensor<2x4xf32>
  // CHECK: return %[[RES]] : tensor<2x4xf32>
  %0 = stablehlo.convert %arg0 : (tensor<2x4xui32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @lower_fma(%arg0: tensor<2x4xf32>, %arg1: tensor<2x4xf32>,
                     %arg2: tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK: %[[RES:.*]] = math.fma %arg0, %arg1, %arg2 : tensor<2x4xf32>
  // CHECK: return %[[RES]] : tensor<2x4xf32>
  %0 = stablehlo.fma %arg0, %arg1, %arg2 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @lower_sign_f32(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
  // CHECK-LABEL: func.func @lower_sign_f32
  // CHECK-SAME: (%[[ARG:.*]]: tensor<2x4xf32>)
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<2x4xf32>
  // CHECK-DAG: %[[ONE:.*]] = arith.constant dense<1.000000e+00> : tensor<2x4xf32>
  // CHECK-DAG: %[[NEG_ONE:.*]] = arith.constant dense<-1.000000e+00> : tensor<2x4xf32>
  // CHECK: %[[LT:.*]] = arith.cmpf olt, %[[ARG]], %[[ZERO]] : tensor<2x4xf32>
  // CHECK: %[[GT:.*]] = arith.cmpf ogt, %[[ARG]], %[[ZERO]] : tensor<2x4xf32>
  // CHECK: %[[SEL0:.*]] = arith.select %[[LT]], %[[NEG_ONE]], %[[ARG]] : tensor<2x4xi1>, tensor<2x4xf32>
  // CHECK: %[[RES:.*]] = arith.select %[[GT]], %[[ONE]], %[[SEL0]] : tensor<2x4xi1>, tensor<2x4xf32>
  // CHECK: return %[[RES]] : tensor<2x4xf32>
  %0 = stablehlo.sign %arg0 : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @lower_sign_f16(%arg0: tensor<2x4xf16>) -> tensor<2x4xf16> {
  // CHECK-LABEL: func.func @lower_sign_f16
  // CHECK-NOT: stablehlo.sign
  %0 = stablehlo.sign %arg0 : tensor<2x4xf16>
  return %0 : tensor<2x4xf16>
}

// -----

func.func @lower_sign_bf16(%arg0: tensor<2x4xbf16>) -> tensor<2x4xbf16> {
  // CHECK-LABEL: func.func @lower_sign_bf16
  // CHECK-NOT: stablehlo.sign
  %0 = stablehlo.sign %arg0 : tensor<2x4xbf16>
  return %0 : tensor<2x4xbf16>
}

// -----

func.func @lower_sign_f64(%arg0: tensor<2x4xf64>) -> tensor<2x4xf64> {
  // CHECK-LABEL: func.func @lower_sign_f64
  // CHECK-NOT: stablehlo.sign
  %0 = stablehlo.sign %arg0 : tensor<2x4xf64>
  return %0 : tensor<2x4xf64>
}

// -----

func.func @lower_sign_i32(%arg0: tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK-LABEL: func.func @lower_sign_i32
  // CHECK-SAME: (%[[ARG:.*]]: tensor<2x4xi32>)
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<2x4xi32>
  // CHECK-DAG: %[[ONE:.*]] = arith.constant dense<1> : tensor<2x4xi32>
  // CHECK-DAG: %[[NEG_ONE:.*]] = arith.constant dense<-1> : tensor<2x4xi32>
  // CHECK: %[[LT:.*]] = arith.cmpi slt, %[[ARG]], %[[ZERO]] : tensor<2x4xi32>
  // CHECK: %[[GT:.*]] = arith.cmpi sgt, %[[ARG]], %[[ZERO]] : tensor<2x4xi32>
  // CHECK: %[[SEL0:.*]] = arith.select %[[LT]], %[[NEG_ONE]], %[[ZERO]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.select %[[GT]], %[[ONE]], %[[SEL0]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi32>
  %0 = stablehlo.sign %arg0 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

// -----

func.func @lower_sign_i8(%arg0: tensor<2x4xi8>) -> tensor<2x4xi8> {
  // CHECK-LABEL: func.func @lower_sign_i8
  // CHECK-NOT: stablehlo.sign
  %0 = stablehlo.sign %arg0 : tensor<2x4xi8>
  return %0 : tensor<2x4xi8>
}

// -----

func.func @lower_sign_i16(%arg0: tensor<2x4xi16>) -> tensor<2x4xi16> {
  // CHECK-LABEL: func.func @lower_sign_i16
  // CHECK-NOT: stablehlo.sign
  %0 = stablehlo.sign %arg0 : tensor<2x4xi16>
  return %0 : tensor<2x4xi16>
}

// -----

func.func @lower_sign_i64(%arg0: tensor<2x4xi64>) -> tensor<2x4xi64> {
  // CHECK-LABEL: func.func @lower_sign_i64
  // CHECK-NOT: stablehlo.sign
  %0 = stablehlo.sign %arg0 : tensor<2x4xi64>
  return %0 : tensor<2x4xi64>
}

// -----

func.func @lower_sign_0d_i32(%arg0: tensor<i32>) -> tensor<i32> {
  // CHECK-LABEL: func.func @lower_sign_0d_i32
  // CHECK-NOT: stablehlo.sign
  %0 = stablehlo.sign %arg0 : tensor<i32>
  return %0 : tensor<i32>
}

// -----

func.func @lower_sign_fp8_unchanged(%arg0: tensor<2x4xf8E4M3FN>) -> tensor<2x4xf8E4M3FN> {
  // CHECK-LABEL: func.func @lower_sign_fp8_unchanged
  // CHECK-SAME: (%[[ARG:.*]]: tensor<2x4xf8E4M3FN>)
  // CHECK: %[[RES:.*]] = stablehlo.sign %[[ARG]] : tensor<2x4xf8E4M3FN>
  // CHECK: return %[[RES]] : tensor<2x4xf8E4M3FN>
  %0 = stablehlo.sign %arg0 : tensor<2x4xf8E4M3FN>
  return %0 : tensor<2x4xf8E4M3FN>
}

// -----

func.func @lower_sign_i4_unchanged(%arg0: tensor<2x4xi4>) -> tensor<2x4xi4> {
  // CHECK-LABEL: func.func @lower_sign_i4_unchanged
  // CHECK-SAME: (%[[ARG:.*]]: tensor<2x4xi4>)
  // CHECK: %[[RES:.*]] = stablehlo.sign %[[ARG]] : tensor<2x4xi4>
  // CHECK: return %[[RES]] : tensor<2x4xi4>
  %0 = stablehlo.sign %arg0 : tensor<2x4xi4>
  return %0 : tensor<2x4xi4>
}

// -----

func.func @lower_sign_complex_unchanged(%arg0: tensor<2x4xcomplex<f32>>) -> tensor<2x4xcomplex<f32>> {
  // CHECK-LABEL: func.func @lower_sign_complex_unchanged
  // CHECK-SAME: (%[[ARG:.*]]: tensor<2x4xcomplex<f32>>)
  // CHECK: %[[RES:.*]] = stablehlo.sign %[[ARG]] : tensor<2x4xcomplex<f32>>
  // CHECK: return %[[RES]] : tensor<2x4xcomplex<f32>>
  %0 = stablehlo.sign %arg0 : tensor<2x4xcomplex<f32>>
  return %0 : tensor<2x4xcomplex<f32>>
}

// -----

func.func @lower_shift_left_signless(%arg0: tensor<2x4xi32>, %arg1: tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK-DAG: %[[BW:.*]] = arith.constant dense<32> : tensor<2x4xi32>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<2x4xi32>
  // CHECK: %[[CMP:.*]] = arith.cmpi ult, %arg1, %[[BW]] : tensor<2x4xi32>
  // CHECK: %[[SHL:.*]] = arith.shli %arg0, %arg1 : tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.select %[[CMP]], %[[SHL]], %[[ZERO]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi32>
  %0 = stablehlo.shift_left %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

// -----

func.func @lower_shift_left_unsigned(%arg0: tensor<2x4xui32>, %arg1: tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK-DAG: %[[BW:.*]] = arith.constant dense<32> : tensor<2x4xi32>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<2x4xi32>
  // CHECK: %[[LHS:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[RHS:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[CMP:.*]] = arith.cmpi ult, %[[RHS]], %[[BW]] : tensor<2x4xi32>
  // CHECK: %[[SHL:.*]] = arith.shli %[[LHS]], %[[RHS]] : tensor<2x4xi32>
  // CHECK: %[[SEL:.*]] = arith.select %[[CMP]], %[[SHL]], %[[ZERO]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = builtin.unrealized_conversion_cast %[[SEL]] : tensor<2x4xi32> to tensor<2x4xui32>
  // CHECK: return %[[RES]] : tensor<2x4xui32>
  %0 = stablehlo.shift_left %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}

// -----

func.func @lower_shift_right_logical_signless(%arg0: tensor<2x4xi8>, %arg1: tensor<2x4xi8>) -> tensor<2x4xi8> {
  // CHECK-DAG: %[[BW:.*]] = arith.constant dense<8> : tensor<2x4xi8>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<2x4xi8>
  // CHECK: %[[CMP:.*]] = arith.cmpi ult, %arg1, %[[BW]] : tensor<2x4xi8>
  // CHECK: %[[SHR:.*]] = arith.shrui %arg0, %arg1 : tensor<2x4xi8>
  // CHECK: %[[RES:.*]] = arith.select %[[CMP]], %[[SHR]], %[[ZERO]] : tensor<2x4xi1>, tensor<2x4xi8>
  // CHECK: return %[[RES]] : tensor<2x4xi8>
  %0 = stablehlo.shift_right_logical %arg0, %arg1 : tensor<2x4xi8>
  return %0 : tensor<2x4xi8>
}

// -----

func.func @lower_shift_right_logical_unsigned(%arg0: tensor<2x4xui64>, %arg1: tensor<2x4xui64>) -> tensor<2x4xui64> {
  // CHECK-DAG: %[[BW:.*]] = arith.constant dense<64> : tensor<2x4xi64>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<2x4xi64>
  // CHECK: %[[LHS:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui64> to tensor<2x4xi64>
  // CHECK: %[[RHS:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2x4xui64> to tensor<2x4xi64>
  // CHECK: %[[CMP:.*]] = arith.cmpi ult, %[[RHS]], %[[BW]] : tensor<2x4xi64>
  // CHECK: %[[SHR:.*]] = arith.shrui %[[LHS]], %[[RHS]] : tensor<2x4xi64>
  // CHECK: %[[SEL:.*]] = arith.select %[[CMP]], %[[SHR]], %[[ZERO]] : tensor<2x4xi1>, tensor<2x4xi64>
  // CHECK: %[[RES:.*]] = builtin.unrealized_conversion_cast %[[SEL]] : tensor<2x4xi64> to tensor<2x4xui64>
  // CHECK: return %[[RES]] : tensor<2x4xui64>
  %0 = stablehlo.shift_right_logical %arg0, %arg1 : tensor<2x4xui64>
  return %0 : tensor<2x4xui64>
}

// -----

func.func @lower_shift_right_arithmetic_signless(%arg0: tensor<2x4xi32>, %arg1: tensor<2x4xi32>) -> tensor<2x4xi32> {
  // CHECK-DAG: %[[BW:.*]] = arith.constant dense<32> : tensor<2x4xi32>
  // CHECK-DAG: %[[MAX_SHIFT:.*]] = arith.constant dense<31> : tensor<2x4xi32>
  // CHECK: %[[CMP:.*]] = arith.cmpi ult, %arg1, %[[BW]] : tensor<2x4xi32>
  // CHECK: %[[CLAMPED:.*]] = arith.select %[[CMP]], %arg1, %[[MAX_SHIFT]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = arith.shrsi %arg0, %[[CLAMPED]] : tensor<2x4xi32>
  // CHECK: return %[[RES]] : tensor<2x4xi32>
  %0 = stablehlo.shift_right_arithmetic %arg0, %arg1 : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

// -----

func.func @lower_shift_right_arithmetic_unsigned(%arg0: tensor<2x4xui32>, %arg1: tensor<2x4xui32>) -> tensor<2x4xui32> {
  // CHECK-DAG: %[[BW:.*]] = arith.constant dense<32> : tensor<2x4xi32>
  // CHECK-DAG: %[[MAX_SHIFT:.*]] = arith.constant dense<31> : tensor<2x4xi32>
  // CHECK: %[[LHS:.*]] = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[RHS:.*]] = builtin.unrealized_conversion_cast %arg1 : tensor<2x4xui32> to tensor<2x4xi32>
  // CHECK: %[[CMP:.*]] = arith.cmpi ult, %[[RHS]], %[[BW]] : tensor<2x4xi32>
  // CHECK: %[[CLAMPED:.*]] = arith.select %[[CMP]], %[[RHS]], %[[MAX_SHIFT]] : tensor<2x4xi1>, tensor<2x4xi32>
  // CHECK: %[[SHR:.*]] = arith.shrsi %[[LHS]], %[[CLAMPED]] : tensor<2x4xi32>
  // CHECK: %[[RES:.*]] = builtin.unrealized_conversion_cast %[[SHR]] : tensor<2x4xi32> to tensor<2x4xui32>
  // CHECK: return %[[RES]] : tensor<2x4xui32>
  %0 = stablehlo.shift_right_arithmetic %arg0, %arg1 : tensor<2x4xui32>
  return %0 : tensor<2x4xui32>
}


