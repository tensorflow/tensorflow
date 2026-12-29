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
// RUN: xla-opt %s --triton-xla-fold-transpose | FileCheck %s

// CHECK-LABEL: func @push_transpose_of_extract_tile_to_memref
// CHECK-SAME: (%[[INPUT:.*]]: memref
// CHECK-SAME: , %[[OFFSET0:.*]]: index, %[[OFFSET1:.*]]: index, %[[OFFSET2:.*]]: index)
func.func @push_transpose_of_extract_tile_to_memref(
  %input: memref<4x8x16xf32, #xtile.layout<[2, 0, 1]>>,
  %offset0: index, %offset1: index, %offset2: index)  ->  tensor<8x4xf32>
{
  // CHECK: %[[TRANSPOSE:.*]] = memref.transpose %[[INPUT]]

  // CHECK-SAME: (d0, d1, d2) -> (d2, d1, d0)
  // CHECK-SAME: : memref<4x8x16xf32, #xtile.layout<[2, 0, 1]>>
  // CHECK-SAME: to memref<16x8x4xf32, strided<[1, 64, 16]>>
  // CHECK: %[[EXTRACT:.*]] = xtile.extract %[[TRANSPOSE]]
  // CHECK-SAME: [%[[OFFSET2]], %[[OFFSET1]], %[[OFFSET0]]] [8, 1, 4] [1, 1, 1]
  // CHECK-SAME: : memref<16x8x4xf32, strided<[1, 64, 16]>> -> tensor<8x4xf32>
  %tile = xtile.extract %input[%offset0, %offset1, %offset2][4, 1, 8][1, 1, 1]
    : memref<4x8x16xf32, #xtile.layout<[2, 0, 1]>> -> tensor<4x8xf32>
  %transposed = tt.trans %tile {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  // CHECK: return %[[EXTRACT]] : tensor<8x4xf32>
  return %transposed : tensor<8x4xf32>
}

// CHECK-LABEL: func @push_transpose_up_through_broadcast
func.func @push_transpose_up_through_broadcast(%arg0: tensor<4x1xi1>) -> tensor<8x4xi1> {
  // CHECK: %[[TRANS:.*]] = tt.trans %arg0 {order = array<i32: 1, 0>} : tensor<4x1xi1> -> tensor<1x4xi1>
  // CHECK: tt.broadcast %[[TRANS]] : tensor<1x4xi1> -> tensor<8x4xi1>
  %0 = tt.broadcast %arg0 : tensor<4x1xi1> -> tensor<4x8xi1>
  %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<4x8xi1> -> tensor<8x4xi1>
  return %1 : tensor<8x4xi1>
}

// CHECK-LABEL: func @push_transpose_up_through_expand_dims
func.func @push_transpose_up_through_expand_dims(%arg0: tensor<4x8xi1>) -> tensor<1x8x4xi1> {
  // CHECK: %[[TRANS:.*]] = tt.trans %arg0 {order = array<i32: 1, 0>} : tensor<4x8xi1> -> tensor<8x4xi1>
  // CHECK: tt.expand_dims %[[TRANS]] {axis = 0 : i32} : tensor<8x4xi1> -> tensor<1x8x4xi1>
  %0 = tt.expand_dims %arg0 {axis = 1 : i32} : tensor<4x8xi1> -> tensor<4x1x8xi1>
  %1 = tt.trans %0 {order = array<i32: 1, 2, 0>} : tensor<4x1x8xi1> -> tensor<1x8x4xi1>
  return %1 : tensor<1x8x4xi1>
}

// CHECK-LABEL: func @push_transpose_up_through_elementwise
func.func @push_transpose_up_through_elementwise(%arg0: tensor<4x8xf32>) -> tensor<8x4xf32> {
  // CHECK: arith.negf {{.*}} : tensor<8x4xf32>
  %0 = arith.negf %arg0 : tensor<4x8xf32>
  %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  return %1 : tensor<8x4xf32>
}

// CHECK-LABEL: func @push_transpose_up_through_if
func.func @push_transpose_up_through_if(%arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>, %cond: i1) -> tensor<8x4xf32> {
  // CHECK-DAG: %[[TRANS0:.*]] = tt.trans %arg0 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  // CHECK-DAG: %[[TRANS1:.*]] = tt.trans %arg1 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  %0 = scf.if %cond -> tensor<4x8xf32> {
    // CHECK: scf.yield %[[TRANS0]] : tensor<8x4xf32>
    scf.yield %arg0 : tensor<4x8xf32>
  } else {
    // CHECK: scf.yield %[[TRANS1]] : tensor<8x4xf32>
    scf.yield %arg1 : tensor<4x8xf32>
  }
  // CHECK-NOT: tt.trans
  %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  return %1 : tensor<8x4xf32>
}

// CHECK-LABEL: func @push_transpose_up_through_reshape
func.func @push_transpose_up_through_reshape(%arg0: tensor<4x8x2xf32>) -> tensor<16x4xf32> {
  // CHECK: tt.reshape {{.*}} : tensor<8x2x4xf32> -> tensor<16x4xf32>
  %0 = tt.reshape %arg0 : tensor<4x8x2xf32> -> tensor<4x16xf32>
  %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<4x16xf32> -> tensor<16x4xf32>
  return %1 : tensor<16x4xf32>
}

// CHECK-LABEL: func @push_transpose_up_through_mask
func.func @push_transpose_up_through_mask(%arg0: tensor<4x8xf32>, %arg1: f32) -> tensor<8x4xf32> {
  // CHECK: xtile.mask %{{.*}} bounds [7, 3], %arg1 : tensor<8x4xf32>
  %0 = xtile.mask %arg0 bounds [3, 7], %arg1 : tensor<4x8xf32>
  %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  return %1 : tensor<8x4xf32>
}

// CHECK-LABEL: func @push_transpose_up_through_diamond_dag
func.func @push_transpose_up_through_diamond_dag(
  %input: memref<4x8xf32, #xtile.layout<[1, 0]>>,
  %offset0: index, %offset1: index) -> tensor<8x4xf32> {
  // CHECK: %[[TRANSPOSE:.*]] = memref.transpose %arg0 (d0, d1) -> (d1, d0)
  // CHECK-NEXT: %[[EXTRACT:.*]] = xtile.extract %[[TRANSPOSE]][%arg2, %arg1] [8, 4] [1, 1]
  // CHECK-NEXT: %[[SQ:.*]] = arith.mulf %[[EXTRACT]], %[[EXTRACT]] : tensor<8x4xf32>
  // CHECK-NEXT: %[[ADD:.*]] = arith.addf %[[EXTRACT]], %[[SQ]] : tensor<8x4xf32>
  // CHECK-NEXT: %[[MUL:.*]] = arith.mulf %[[SQ]], %[[ADD]] : tensor<8x4xf32>
  // CHECK-NOT: tt.trans
  // CHECK-NEXT: return %[[MUL]] : tensor<8x4xf32>
  %tile = xtile.extract %input[%offset0, %offset1][4, 8][1, 1]
    : memref<4x8xf32, #xtile.layout<[1, 0]>> -> tensor<4x8xf32>
  %sq = arith.mulf %tile, %tile : tensor<4x8xf32>
  %add = arith.addf %tile, %sq : tensor<4x8xf32>
  %mul = arith.mulf %sq, %add : tensor<4x8xf32>
  %res = tt.trans %mul {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  return %res : tensor<8x4xf32>
}

// CHECK-LABEL: func @push_transpose_up_through_if_multiple_uses
func.func @push_transpose_up_through_if_multiple_uses(
  %arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>, %cond: i1) -> tensor<8x4xf32> {
  // CHECK-DAG: %[[TRANS0:.*]] = tt.trans %arg0 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  // CHECK-DAG: %[[TRANS1:.*]] = tt.trans %arg1 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  // CHECK: %[[IF:.*]] = scf.if %arg2 -> (tensor<8x4xf32>) {
  // CHECK:   scf.yield %[[TRANS0]] : tensor<8x4xf32>
  // CHECK: } else {
  // CHECK:   scf.yield %[[TRANS1]] : tensor<8x4xf32>
  // CHECK: }
  // CHECK-NEXT: %[[SQ:.*]] = arith.mulf %[[IF]], %[[IF]] : tensor<8x4xf32>
  // CHECK-NEXT: %[[ADD:.*]] = arith.addf %[[IF]], %[[SQ]] : tensor<8x4xf32>
  // CHECK-NOT: tt.trans
  // CHECK-NEXT: return %[[ADD]] : tensor<8x4xf32>
  %0 = scf.if %cond -> tensor<4x8xf32> {
    scf.yield %arg0 : tensor<4x8xf32>
  } else {
    scf.yield %arg1 : tensor<4x8xf32>
  }
  %sq = arith.mulf %0, %0 : tensor<4x8xf32>
  %add = arith.addf %0, %sq : tensor<4x8xf32>
  %res = tt.trans %add {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  return %res : tensor<8x4xf32>
}

// CHECK-LABEL: func @do_not_push_transpose_when_producer_has_non_transpose_user
func.func @do_not_push_transpose_when_producer_has_non_transpose_user(
  %arg0: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<8x4xf32>) {
  // CHECK-NEXT: %[[NEG:.*]] = arith.negf %arg0 : tensor<4x8xf32>
  // CHECK-NEXT: %[[TRANS:.*]] = tt.trans %[[NEG]] {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  // CHECK-NEXT: return %[[NEG]], %[[TRANS]] : tensor<4x8xf32>, tensor<8x4xf32>
  %0 = arith.negf %arg0 : tensor<4x8xf32>
  %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  return %0, %1 : tensor<4x8xf32>, tensor<8x4xf32>
}

// CHECK-LABEL: func @push_transpose_up_through_splat
func.func @push_transpose_up_through_splat(%scalar: f32) -> tensor<8x4xf32> {
  // CHECK: %[[SPLAT:.*]] = tt.splat %arg0 : f32 -> tensor<8x4xf32>
  // CHECK-NOT: tt.trans
  // CHECK: return %[[SPLAT]] : tensor<8x4xf32>
  %splat = tt.splat %scalar : f32 -> tensor<4x8xf32>
  %t = tt.trans %splat {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
  return %t : tensor<8x4xf32>
}

// CHECK-LABEL: func @push_transpose_up_through_reshape_dropped_unit_dim
func.func @push_transpose_up_through_reshape_dropped_unit_dim(
  %arg0: tensor<2x64x1x16xf32>) -> tensor<16x64x2xf32> {
  // CHECK: %[[TRANS:.*]] = tt.trans %arg0 {order = array<i32: 2, 3, 1, 0>} : tensor<2x64x1x16xf32> -> tensor<1x16x64x2xf32>
  // CHECK: %[[RESHAPE:.*]] = tt.reshape %[[TRANS]] : tensor<1x16x64x2xf32> -> tensor<16x64x2xf32>
  // CHECK: return %[[RESHAPE]] : tensor<16x64x2xf32>
  %0 = tt.reshape %arg0 : tensor<2x64x1x16xf32> -> tensor<2x64x16xf32>
  %1 = tt.trans %0 {order = array<i32: 2, 1, 0>} : tensor<2x64x16xf32> -> tensor<16x64x2xf32>
  return %1 : tensor<16x64x2xf32>
}

// CHECK-LABEL: func @normalize_insert_tile_layout
func.func @normalize_insert_tile_layout(
  %in: memref<2x2x32768xf32, #xtile.layout<[1, 2, 0]>>,
  %out: memref<2x2x32768x128xf32, #xtile.layout<[1, 2, 3, 0]>>,
  %off0: index, %off1: index, %off2: index, %off3: index) {
  // CHECK-NOT: tt.trans
  // CHECK: %[[TR_IN:.*]] = memref.transpose %arg0
  // CHECK-SAME: to memref<2x32768x2xf32, strided<[65536, 2, 1]>>
  // CHECK: %[[EXT:.*]] = xtile.extract %[[TR_IN]][%arg2, %arg4, %arg3] [2, 64, 2] [1, 1, 1]
  // CHECK-SAME: -> tensor<2x64x2xf32>
  // CHECK: %[[NEG:.*]] = arith.negf %[[EXT]] : tensor<2x64x2xf32>
  // CHECK: %[[TR_OUT:.*]] = memref.transpose %arg1
  // CHECK-SAME: to memref<2x128x32768x2xf32, strided<[8388608, 65536, 2, 1]>>
  // CHECK: xtile.insert %[[NEG]] into %[[TR_OUT]][%arg2, %arg5, %arg4, %arg3] [2, 1, 64, 2] [1, 4, 3, 2]
  %tile = xtile.extract %in[%off0, %off1, %off2][2, 2, 64][1, 1, 1]
    : memref<2x2x32768xf32, #xtile.layout<[1, 2, 0]>> -> tensor<2x2x64xf32>
  %neg = arith.negf %tile : tensor<2x2x64xf32>
  xtile.insert %neg into %out[%off0, %off1, %off2, %off3][2, 2, 64, 1][1, 2, 3, 4]
    : tensor<2x2x64xf32> -> memref<2x2x32768x128xf32, #xtile.layout<[1, 2, 3, 0]>>
  return
}

// CHECK-LABEL: func @normalize_insert_tile_layout_non_trailing_reduced_dim
func.func @normalize_insert_tile_layout_non_trailing_reduced_dim(
  %tile: tensor<2x4x8xf32>,
  %out: memref<2x1x4x8xf32, #xtile.layout<[0, 3, 2, 1]>>,
  %off0: index, %off1: index, %off2: index, %off3: index) {
  // CHECK: %[[TR_OUT:.*]] = memref.transpose %arg1
  // CHECK-SAME: to memref<1x4x8x2xf32, strided<[64, 16, 2, 1]>>
  // CHECK: %[[TR_SRC:.*]] = tt.trans %arg0 {order = array<i32: 1, 2, 0>} : tensor<2x4x8xf32> -> tensor<4x8x2xf32>
  // CHECK: xtile.insert %[[TR_SRC]] into %[[TR_OUT]][%arg3, %arg4, %arg5, %arg2] [1, 4, 8, 2] [2, 3, 4, 1]
  xtile.insert %tile into %out[%off0, %off1, %off2, %off3][2, 1, 4, 8][1, 2, 3, 4]
    : tensor<2x4x8xf32> -> memref<2x1x4x8xf32, #xtile.layout<[0, 3, 2, 1]>>
  return
}

// CHECK-LABEL: func @normalize_insert_tile_layout_identity_trans_order
func.func @normalize_insert_tile_layout_identity_trans_order(
  %tile: tensor<2x64xf32>,
  %out: memref<2x1x64xf32, #xtile.layout<[2, 0, 1]>>,
  %off0: index, %off1: index, %off2: index) {
  // CHECK-NOT: tt.trans
  // CHECK: %[[TR_OUT:.*]] = memref.transpose %arg1
  // CHECK-SAME: to memref<1x2x64xf32, strided<[128, 64, 1]>>
  // CHECK: xtile.insert %arg0 into %[[TR_OUT]][%arg3, %arg2, %arg4] [1, 2, 64] [2, 1, 3]
  // CHECK-NOT: tt.trans
  xtile.insert %tile into %out[%off0, %off1, %off2][2, 1, 64][1, 2, 3]
    : tensor<2x64xf32> -> memref<2x1x64xf32, #xtile.layout<[2, 0, 1]>>
  return
}

// CHECK-LABEL: func @do_not_normalize_default_layout_insert_tile
func.func @do_not_normalize_default_layout_insert_tile(
  %tile: tensor<2x64xf32>,
  %out: memref<2x1x64xf32, #xtile.layout<[2, 1, 0]>>,
  %off0: index, %off1: index, %off2: index) {
  // CHECK-NOT: memref.transpose
  // CHECK-NOT: tt.trans
  // CHECK: xtile.insert %arg0 into %arg1[%arg2, %arg3, %arg4] [2, 1, 64] [1, 2, 3]
  // CHECK-NOT: memref.transpose
  // CHECK-NOT: tt.trans
  xtile.insert %tile into %out[%off0, %off1, %off2][2, 1, 64][1, 2, 3]
    : tensor<2x64xf32> -> memref<2x1x64xf32, #xtile.layout<[2, 1, 0]>>
  return
}

// CHECK-LABEL: func @do_not_normalize_non_permutation_insert_tile
func.func @do_not_normalize_non_permutation_insert_tile(
  %tile: tensor<4x8xf32>,
  %out: memref<4x8xf32, strided<[16, 1]>>,
  %off0: index, %off1: index) {
  // CHECK-NOT: memref.transpose
  // CHECK-NOT: tt.trans
  // CHECK: xtile.insert %arg0 into %arg1[%arg2, %arg3] [4, 8] [1, 2]
  // CHECK-NOT: memref.transpose
  // CHECK-NOT: tt.trans
  xtile.insert %tile into %out[%off0, %off1][4, 8][1, 2]
    : tensor<4x8xf32> -> memref<4x8xf32, strided<[16, 1]>>
  return
}
