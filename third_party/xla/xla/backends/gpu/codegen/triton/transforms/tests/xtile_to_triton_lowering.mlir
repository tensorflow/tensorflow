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
// RUN: xla-opt %s -split-input-file \
// RUN: -xtile-lower-to-triton \
// RUN: -triton-xla-fold-reshape-around-for-loop \
// RUN: -canonicalize -cse \
// RUN: | FileCheck %s

// CHECK: func @lower_dot_scaled_add_to_triton(%[[LHS:.*]]: tensor<128x128xf8E5M2>, %[[LHS_SCALE:.*]]: tensor<128x4xi8>, %[[RHS:.*]]: tensor<128x256xf8E5M2>, %[[RHS_SCALE:.*]]: tensor<4x256xi8>, %[[ACC:.*]]: tensor<128x256xf32>) -> tensor<128x256xf32> {
func.func @lower_dot_scaled_add_to_triton(
  %lhs: tensor<128x128xf8E5M2>, %lhs_scale: tensor<128x4xi8>,
  %rhs: tensor<128x256xf8E5M2>, %rhs_scale: tensor<4x256xi8>,
  %acc: tensor<128x256xf32>) -> tensor<128x256xf32> {
  // CHECK: %[[RHS_SCALE_T:.*]] = tt.trans %[[RHS_SCALE]] {order = array<i32: 1, 0>} : tensor<4x256xi8> -> tensor<256x4xi8>
  // CHECK: %[[RES:.*]] = tt.dot_scaled %[[LHS]] scale %[[LHS_SCALE]], %[[RHS]] scale %[[RHS_SCALE_T]], %[[ACC]] lhs = e5m2 rhs = e5m2 {fastMath = true} : tensor<128x128xf8E5M2>, tensor<128x4xi8> * tensor<128x256xf8E5M2>, tensor<256x4xi8> -> tensor<128x256xf32>
  // CHECK-NOT: arith.addf
  %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs scale %rhs_scale
    <dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
     fastMath = true, lhs_elem_type = f8E5M2, rhs_elem_type = f8E5M2> : tensor<128x128xf8E5M2>,
    tensor<128x4xi8> * tensor<128x256xf8E5M2>, tensor<4x256xi8> -> tensor<128x256xf32>
  %1 = arith.addf %acc, %0 : tensor<128x256xf32>
  // CHECK: return %[[RES]] : tensor<128x256xf32>
  return %1 : tensor<128x256xf32>
}

// -----

// CHECK: func @lower_packed_dot_scaled_add_to_triton(%[[LHS:.*]]: tensor<128x32xi8>, %[[LHS_SCALE:.*]]: tensor<128x2xi8>, %[[RHS:.*]]: tensor<32x128xi8>, %[[RHS_SCALE:.*]]: tensor<2x128xi8>, %[[ACC:.*]]: tensor<128x128xf32>) -> tensor<128x128xf32> {
func.func @lower_packed_dot_scaled_add_to_triton(
  %lhs: tensor<128x32xi8>, %lhs_scale: tensor<128x2xi8>,
  %rhs: tensor<32x128xi8>, %rhs_scale: tensor<2x128xi8>,
  %acc: tensor<128x128xf32>) -> tensor<128x128xf32> {
  // CHECK: %[[RHS_SCALE_T:.*]] = tt.trans %[[RHS_SCALE]] {order = array<i32: 1, 0>} : tensor<2x128xi8> -> tensor<128x2xi8>
  // CHECK: %[[RES:.*]] = tt.dot_scaled %[[LHS]] scale %[[LHS_SCALE]], %[[RHS]] scale %[[RHS_SCALE_T]], %[[ACC]] lhs = e2m1 rhs = e2m1 {fastMath = true} : tensor<128x32xi8>, tensor<128x2xi8> * tensor<32x128xi8>, tensor<128x2xi8> -> tensor<128x128xf32>
  // CHECK-NOT: arith.addf
  %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs scale %rhs_scale
    <dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
     fastMath = true, lhs_elem_type = f4E2M1FN, rhs_elem_type = f4E2M1FN> : tensor<128x32xi8>,
    tensor<128x2xi8> * tensor<32x128xi8>, tensor<2x128xi8> -> tensor<128x128xf32>
  %1 = arith.addf %acc, %0 : tensor<128x128xf32>
  // CHECK: return %[[RES]] : tensor<128x128xf32>
  return %1 : tensor<128x128xf32>
}

// CHECK-LABEL: func @lower_dot_scaled_in_loop_non_canonical
func.func @lower_dot_scaled_in_loop_non_canonical(
  %lhs: tensor<1x128x128xf8E5M2>, %lhs_scale: tensor<1x128x4xi8>,
  %rhs: tensor<1x128x256xf8E5M2>, %rhs_scale: tensor<1x4x256xi8>,
  %acc: tensor<1x128x256xf32>) -> tensor<1x128x256xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index

  // CHECK: %[[INIT_R:.*]] = tt.reshape %arg4 : tensor<1x128x256xf32> -> tensor<128x256xf32>
  // CHECK: %[[LOOP:.*]] = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ACC_2D:.*]] = %[[INIT_R]]) -> (tensor<128x256xf32>) {
  %res = scf.for %iv = %c0 to %c4 step %c1 iter_args(%accum = %acc) -> tensor<1x128x256xf32> {
    // CHECK: %[[DOT:.*]] = tt.dot_scaled %{{.*}} scale %{{.*}}, %{{.*}} scale %{{.*}}, %[[ACC_2D]]
    // CHECK: scf.yield %[[DOT]] : tensor<128x256xf32>
    %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs scale %rhs_scale
      <dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>,
       fastMath = true, lhs_elem_type = f8E5M2, rhs_elem_type = f8E5M2> : tensor<1x128x128xf8E5M2>, tensor<1x128x4xi8> * tensor<1x128x256xf8E5M2>, tensor<1x4x256xi8> -> tensor<1x128x256xf32>
    %1 = arith.addf %accum, %0 : tensor<1x128x256xf32>
    scf.yield %1 : tensor<1x128x256xf32>
  }
  // CHECK: %[[FINAL:.*]] = tt.reshape %[[LOOP]] : tensor<128x256xf32> -> tensor<1x128x256xf32>
  // CHECK: return %[[FINAL]]
  return %res : tensor<1x128x256xf32>
}

// -----

// CHECK-LABEL: func @lower_dot_scaled_unit_scale_k_dim
func.func @lower_dot_scaled_unit_scale_k_dim(
  %lhs: tensor<1x16x32xf8E4M3FN>, %lhs_scale: tensor<1x16x1xi8>,
  %rhs: tensor<1x32x64xf8E4M3FN>, %rhs_scale: tensor<1x1x64xi8>,
  %acc: tensor<1x16x64xf32>) -> tensor<1x16x64xf32> {
  // CHECK: tt.dot_scaled {{.*}}, tensor<16x1xi8> * {{.*}}, tensor<64x1xi8> -> tensor<16x64xf32>
  %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs scale %rhs_scale
    <dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>,
     fastMath = true, lhs_elem_type = f8E4M3FN, rhs_elem_type = f8E4M3FN> : tensor<1x16x32xf8E4M3FN>,
    tensor<1x16x1xi8> * tensor<1x32x64xf8E4M3FN>, tensor<1x1x64xi8> -> tensor<1x16x64xf32>
  %1 = arith.addf %acc, %0 : tensor<1x16x64xf32>
  return %1 : tensor<1x16x64xf32>
}

// -----

// CHECK-LABEL: func.func @scan_lowering(
// CHECK-SAME: %[[INPUT0:.*]]: tensor<16x16x16xf32>, %[[INIT0:.*]]: tensor<16x16x1xf32>
func.func @scan_lowering(%input0: tensor<16x16x16xf32>, %init0: tensor<16x16x1xf32>) -> (tensor<16x16x16xf32>) {
  // CHECK: %[[SCAN:.*]] = "tt.scan"(%[[INPUT0]]) <{axis = 2 : i32, reverse = false}> ({
  // CHECK:   ^bb0(%[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32):
  // CHECK:     %[[ADD:.*]] = arith.addf %[[ARG0]], %[[ARG1]] : f32
  // CHECK:     tt.scan.return %[[ADD]] : f32
  // CHECK: }

  // CHECK-DAG: %[[BCAST_INIT0:.*]] = tt.broadcast %[[INIT0]] : tensor<16x16x1xf32> -> tensor<16x16x16xf32>
  // CHECK-DAG: %[[RES1:.*]] = arith.addf %[[BCAST_INIT0]], %[[SCAN]] : tensor<16x16x16xf32>
  // CHECK: return %[[RES1]] : tensor<16x16x16xf32>

  %0, %1 = xtile.scan(%input0) inits(%init0) dimension = 2 <scan_dim_size = 16> : (tensor<16x16x16xf32>), (tensor<16x16x1xf32>) -> (tensor<16x16x16xf32>), (tensor<16x16x1xf32>) {
  ^bb0(%arg0: f32, %arg1: f32):
    %add = arith.addf %arg0, %arg1 : f32
    xtile.yield %add : f32
  }
  return %0 : tensor<16x16x16xf32>
}

// -----

// CHECK-LABEL: func.func @scan_lowering_carry(
// CHECK-SAME: %[[INPUT0:.*]]: tensor<16x16x16xf32>, %[[INIT0:.*]]: tensor<16x16x1xf32>
func.func @scan_lowering_carry(%input0: tensor<16x16x16xf32>, %init0: tensor<16x16x1xf32>) -> (tensor<16x16x16xf32>, tensor<16x16x1xf32>) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<16x16x16xi32>
  // CHECK-DAG: %[[LAST:.*]] = arith.constant dense<15> : tensor<16x16x16xi32>
  // CHECK: %[[SCAN:.*]] = "tt.scan"(%[[INPUT0]]) <{axis = 2 : i32, reverse = false}> ({
  // CHECK: %[[BCAST_INIT0:.*]] = tt.broadcast %[[INIT0]] : tensor<16x16x1xf32> -> tensor<16x16x16xf32>
  // CHECK: %[[RES0:.*]] = arith.addf %[[BCAST_INIT0]], %[[SCAN]] : tensor<16x16x16xf32>

  // The carry is the last element along the scan dimension, which is selected
  // with a masked reduction over the bitcast integer values.
  // CHECK: %[[RANGE:.*]] = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  // CHECK: %[[EXPAND0:.*]] = tt.expand_dims %[[RANGE]] {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  // CHECK: %[[EXPAND1:.*]] = tt.expand_dims %[[EXPAND0]] {axis = 1 : i32} : tensor<1x16xi32> -> tensor<1x1x16xi32>
  // CHECK: %[[IOTA:.*]] = tt.broadcast %[[EXPAND1]] : tensor<1x1x16xi32> -> tensor<16x16x16xi32>
  // CHECK: %[[MASK:.*]] = arith.cmpi eq, %[[IOTA]], %[[LAST]] : tensor<16x16x16xi32>
  // CHECK: %[[BITCAST:.*]] = tt.bitcast %[[RES0]] : tensor<16x16x16xf32> -> tensor<16x16x16xi32>
  // CHECK: %[[MASKED:.*]] = arith.select %[[MASK]], %[[BITCAST]], %[[ZERO]]
  // CHECK: %[[REDUCE:.*]] = "tt.reduce"(%[[MASKED]]) <{axis = 2 : i32}> ({
  // CHECK:   ^bb0(%[[LHS:.*]]: i32, %[[RHS:.*]]: i32):
  // CHECK:     %[[OR:.*]] = arith.ori %[[LHS]], %[[RHS]] : i32
  // CHECK:     tt.reduce.return %[[OR]] : i32
  // CHECK: }) : (tensor<16x16x16xi32>) -> tensor<16x16xi32>
  // CHECK: %[[EXPAND:.*]] = tt.expand_dims %[[REDUCE]] {axis = 2 : i32} : tensor<16x16xi32> -> tensor<16x16x1xi32>
  // CHECK: %[[RES1:.*]] = tt.bitcast %[[EXPAND]] : tensor<16x16x1xi32> -> tensor<16x16x1xf32>
  // CHECK-NOT: tt.gather
  // CHECK-NOT: tt.reshape
  // CHECK: return %[[RES0]], %[[RES1]]

  %0, %1 = xtile.scan(%input0) inits(%init0) dimension = 2 <scan_dim_size = 16> : (tensor<16x16x16xf32>), (tensor<16x16x1xf32>) -> (tensor<16x16x16xf32>), (tensor<16x16x1xf32>) {
  ^bb0(%arg0: f32, %arg1: f32):
    %add = arith.addf %arg0, %arg1 : f32
    xtile.yield %add : f32
  }
  return %0, %1 : tensor<16x16x16xf32>, tensor<16x16x1xf32>
}

// -----

// The carry of a 1D scan is a rank-1 tensor, not a rank-zero tensor, which
// TritonGPU does not support.
// CHECK-LABEL: func.func @scan_lowering_1d_carry(
// CHECK-SAME: %[[INPUT0:.*]]: tensor<16xf32>, %[[INIT0:.*]]: tensor<1xf32>
func.func @scan_lowering_1d_carry(%input0: tensor<16xf32>, %init0: tensor<1xf32>) -> (tensor<16xf32>, tensor<1xf32>) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<16xi32>
  // CHECK-DAG: %[[LAST:.*]] = arith.constant dense<15> : tensor<16xi32>
  // CHECK: %[[SCAN:.*]] = "tt.scan"(%[[INPUT0]]) <{axis = 0 : i32, reverse = false}> ({
  // CHECK: %[[BCAST_INIT0:.*]] = tt.broadcast %[[INIT0]] : tensor<1xf32> -> tensor<16xf32>
  // CHECK: %[[RES0:.*]] = arith.addf %[[BCAST_INIT0]], %[[SCAN]] : tensor<16xf32>
  // CHECK: %[[RANGE:.*]] = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  // CHECK: %[[MASK:.*]] = arith.cmpi eq, %[[RANGE]], %[[LAST]] : tensor<16xi32>
  // CHECK: %[[BITCAST:.*]] = tt.bitcast %[[RES0]] : tensor<16xf32> -> tensor<16xi32>
  // CHECK: %[[MASKED:.*]] = arith.select %[[MASK]], %[[BITCAST]], %[[ZERO]]
  // CHECK: %[[REDUCE:.*]] = "tt.reduce"(%[[MASKED]]) <{axis = 0 : i32}> ({
  // CHECK:   ^bb0(%[[LHS:.*]]: i32, %[[RHS:.*]]: i32):
  // CHECK:     %[[OR:.*]] = arith.ori %[[LHS]], %[[RHS]] : i32
  // CHECK:     tt.reduce.return %[[OR]] : i32
  // CHECK: }) : (tensor<16xi32>) -> i32
  // Reducing a rank-1 tensor returns a scalar, which is splatted back to the
  // unit dimension of the carry.
  // CHECK: %[[SPLAT:.*]] = tt.splat %[[REDUCE]] : i32 -> tensor<1xi32>
  // CHECK: %[[RES1:.*]] = tt.bitcast %[[SPLAT]] : tensor<1xi32> -> tensor<1xf32>
  // CHECK-NOT: tt.gather
  // CHECK-NOT: tt.reshape
  // CHECK: return %[[RES0]], %[[RES1]]
  %0, %1 = xtile.scan(%input0) inits(%init0) dimension = 0 <scan_dim_size = 16> : (tensor<16xf32>), (tensor<1xf32>) -> (tensor<16xf32>), (tensor<1xf32>) {
  ^bb0(%arg0: f32, %arg1: f32):
    %add = arith.addf %arg0, %arg1 : f32
    xtile.yield %add : f32
  }
  return %0, %1 : tensor<16xf32>, tensor<1xf32>
}

// -----

// The carry of a reverse scan is the first element along the scan dimension.
// CHECK-LABEL: func.func @reverse_scan_lowering_carry(
func.func @reverse_scan_lowering_carry(%input0: tensor<16xf32>, %init0: tensor<1xf32>) -> (tensor<16xf32>, tensor<1xf32>) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<16xi32>
  // CHECK: %[[SCAN:.*]] = "tt.scan"(%{{.*}}) <{axis = 0 : i32, reverse = true}> ({
  // CHECK: %[[RES0:.*]] = arith.addf %{{.*}}, %[[SCAN]] : tensor<16xf32>
  // The mask therefore compares against index 0 instead of the last index.
  // CHECK: %[[RANGE:.*]] = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  // CHECK: %[[MASK:.*]] = arith.cmpi eq, %[[RANGE]], %[[ZERO]] : tensor<16xi32>
  // CHECK: %[[BITCAST:.*]] = tt.bitcast %[[RES0]] : tensor<16xf32> -> tensor<16xi32>
  // CHECK: %[[MASKED:.*]] = arith.select %[[MASK]], %[[BITCAST]], %[[ZERO]]
  // CHECK: %[[REDUCE:.*]] = "tt.reduce"(%[[MASKED]]) <{axis = 0 : i32}> ({
  // CHECK:   ^bb0(%[[LHS:.*]]: i32, %[[RHS:.*]]: i32):
  // CHECK:     %[[OR:.*]] = arith.ori %[[LHS]], %[[RHS]] : i32
  // CHECK:     tt.reduce.return %[[OR]] : i32
  // CHECK: }) : (tensor<16xi32>) -> i32
  // CHECK: %[[SPLAT:.*]] = tt.splat %[[REDUCE]] : i32 -> tensor<1xi32>
  // CHECK: %[[RES1:.*]] = tt.bitcast %[[SPLAT]] : tensor<1xi32> -> tensor<1xf32>
  // CHECK-NOT: tt.gather
  // CHECK-NOT: tt.reshape
  // CHECK: return %[[RES0]], %[[RES1]]
  %0, %1 = xtile.scan(%input0) inits(%init0) dimension = 0 <scan_dim_size = 16, is_reverse = true> : (tensor<16xf32>), (tensor<1xf32>) -> (tensor<16xf32>), (tensor<1xf32>) {
  ^bb0(%arg0: f32, %arg1: f32):
    %add = arith.addf %arg0, %arg1 : f32
    xtile.yield %add : f32
  }
  return %0, %1 : tensor<16xf32>, tensor<1xf32>
}

// -----

// CHECK: func @lower_dot_scaled_without_add_falls_back_to_xtile(%[[LHS:.*]]: tensor<128x128xf8E5M2>, %[[LHS_SCALE:.*]]: tensor<128x4xi8>, %[[RHS:.*]]: tensor<128x256xf8E5M2>, %[[RHS_SCALE:.*]]: tensor<4x256xi8>) -> tensor<128x256xf32> {
func.func @lower_dot_scaled_without_add_falls_back_to_xtile(
  %lhs: tensor<128x128xf8E5M2>, %lhs_scale: tensor<128x4xi8>,
  %rhs: tensor<128x256xf8E5M2>, %rhs_scale: tensor<4x256xi8>)
  -> tensor<128x256xf32> {
  // CHECK: %[[RES:.*]] = xtile.dot_scaled %[[LHS]] scale %[[LHS_SCALE]], %[[RHS]] scale %[[RHS_SCALE]] {{.*}}fastMath = true{{.*}} : tensor<128x128xf8E5M2>, tensor<128x4xi8> * tensor<128x256xf8E5M2>, tensor<4x256xi8> -> tensor<128x256xf32>
  %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs scale %rhs_scale
    <dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
     fastMath = true, lhs_elem_type = f8E5M2, rhs_elem_type = f8E5M2> : tensor<128x128xf8E5M2>,
    tensor<128x4xi8> * tensor<128x256xf8E5M2>, tensor<4x256xi8> -> tensor<128x256xf32>
  // CHECK: return %[[RES]] : tensor<128x256xf32>
  return %0 : tensor<128x256xf32>
}

// -----

// CHECK-LABEL: func @lower_dot_scaled_mismatched_lhs_scale_rank_falls_back_to_xtile
func.func @lower_dot_scaled_mismatched_lhs_scale_rank_falls_back_to_xtile(
  %lhs: tensor<16x32xf8E4M3FN>, %lhs_scale: tensor<1x16x1xi8>,
  %rhs: tensor<32x64xf8E4M3FN>, %acc: tensor<16x64xf32>) -> tensor<16x64xf32> {
  // CHECK: xtile.dot_scaled
  // CHECK-NOT: tt.dot_scaled
  %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs
    <dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
     fastMath = true, lhs_elem_type = f8E4M3FN, rhs_elem_type = f8E4M3FN> : tensor<16x32xf8E4M3FN>,
    tensor<1x16x1xi8> * tensor<32x64xf8E4M3FN> -> tensor<16x64xf32>
  %1 = arith.addf %acc, %0 : tensor<16x64xf32>
  return %1 : tensor<16x64xf32>
}
