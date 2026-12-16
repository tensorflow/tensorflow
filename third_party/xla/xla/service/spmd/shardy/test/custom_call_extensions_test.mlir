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
// RUN: sdy_opt %s -sdy-populate-op-sharding-rules -sdy-insert-explicit-reshards='enable-full-version=true' -verify-diagnostics | FileCheck %s

sdy.mesh @mesh = <["x"=4, "y"=2]>
sdy.mesh @mesh_xpq = <["x"=4, "p"=3, "q"=5]>

// CHECK-LABEL: func @custom_call_compact_wy_helper
func.func @custom_call_compact_wy_helper(%arg0: tensor<128x128xf32>) -> tensor<128x128xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=128, j=128} need_replication={i, j}>
  %0 = stablehlo.custom_call @CompactWyHelper(%arg0) : (tensor<128x128xf32>) -> tensor<128x128xf32>
  return %0 : tensor<128x128xf32>
}

// CHECK-LABEL: func @custom_call_compact_wy_helper_batched_complex
func.func @custom_call_compact_wy_helper_batched_complex(%arg0: tensor<8x64x64xf32>, %arg1: tensor<8x64x64xf32>) -> (tensor<8x64x64xf32>, tensor<8x64x64xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k], [i, j, k])->([i, j, k], [i, j, k]) {i=8, j=64, k=64} need_replication={j, k}>
  %0:2 = stablehlo.custom_call @CompactWyHelper(%arg0, %arg1) : (tensor<8x64x64xf32>, tensor<8x64x64xf32>) -> (tensor<8x64x64xf32>, tensor<8x64x64xf32>)
  return %0#0, %0#1 : tensor<8x64x64xf32>, tensor<8x64x64xf32>
}

// CHECK-LABEL: func @custom_call_invert_diag_blocks_lower_triangular
func.func @custom_call_invert_diag_blocks_lower_triangular(%arg0: tensor<8x32x32xf32>) -> tensor<8x32x32xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, j, k]) {i=8, j=32, k=32} need_replication={j, k}>
  %0 = stablehlo.custom_call @InvertDiagBlocksLowerTriangular(%arg0) : (tensor<8x32x32xf32>) -> tensor<8x32x32xf32>
  return %0 : tensor<8x32x32xf32>
}

// CHECK-LABEL: func @custom_call_invert_diag_blocks_upper_triangular_complex
func.func @custom_call_invert_diag_blocks_upper_triangular_complex(%arg0: tensor<32x32xf32>, %arg1: tensor<32x32xf32>) -> (tensor<32x32xf32>, tensor<32x32xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j])->([i, j], [i, j]) {i=32, j=32} need_replication={i, j}>
  %0:2 = stablehlo.custom_call @InvertDiagBlocksUpperTriangular(%arg0, %arg1) : (tensor<32x32xf32>, tensor<32x32xf32>) -> (tensor<32x32xf32>, tensor<32x32xf32>)
  return %0#0, %0#1 : tensor<32x32xf32>, tensor<32x32xf32>
}

// Nonsquare, dynamic, unranked, or mismatched shapes skip rule attachment without crashing.
// CHECK-LABEL: func @custom_call_compact_wy_and_invert_diag_invalid_shapes_no_rule
func.func @custom_call_compact_wy_and_invert_diag_invalid_shapes_no_rule(%arg0: tensor<8x16xf32>, %arg1: tensor<?x16x16xf32>, %arg2: tensor<8x8xf32>, %arg3: tensor<*xf32>, %arg4: tensor<8x5x3xf32>) -> (tensor<8x16xf32>, tensor<?x16x16xf32>, tensor<8x8xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<8x5x3xf32>) {
  // CHECK: stablehlo.custom_call @CompactWyHelper
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @InvertDiagBlocksLowerTriangular
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @CompactWyHelper
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @CompactWyHelper
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @QrDecompositionBlock
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @LuRealDecompositionBlock
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @LuRealDecompositionBlock
  // CHECK-NOT: sdy.sharding_rule
  // CHECK-NEXT: return
  %0 = stablehlo.custom_call @CompactWyHelper(%arg0) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %1 = stablehlo.custom_call @InvertDiagBlocksLowerTriangular(%arg1) : (tensor<?x16x16xf32>) -> tensor<?x16x16xf32>
  %2:2 = stablehlo.custom_call @CompactWyHelper(%arg2, %arg0) : (tensor<8x8xf32>, tensor<8x16xf32>) -> (tensor<8x8xf32>, tensor<8x16xf32>)
  %3 = stablehlo.custom_call @CompactWyHelper(%arg3) : (tensor<*xf32>) -> tensor<*xf32>
  %4:2 = stablehlo.custom_call @QrDecompositionBlock(%arg3) : (tensor<*xf32>) -> (tensor<*xf32>, tensor<*xf32>)
  %5:3 = stablehlo.custom_call @LuRealDecompositionBlock(%arg3) : (tensor<*xf32>) -> (tensor<*xf32>, tensor<*xi32>, tensor<*xi32>)
  %6:3 = stablehlo.custom_call @LuRealDecompositionBlock(%arg4) : (tensor<8x5x3xf32>) -> (tensor<8x5x3xf32>, tensor<8x3xi32>, tensor<8x4xi32>)
  return %0, %1, %2#0, %3, %4#0, %5#0, %6#0 : tensor<8x16xf32>, tensor<?x16x16xf32>, tensor<8x8xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<8x5x3xf32>
}

// CHECK-LABEL: func @custom_call_x64_combine
func.func @custom_call_x64_combine(%arg0: tensor<8x2xui32>, %arg1: tensor<8x2xui32>) -> tensor<8x2xui64> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j])->([i, j]) {i=8, j=2}>
  %0 = stablehlo.custom_call @X64Combine(%arg0, %arg1) {backend_config = ""} : (tensor<8x2xui32>, tensor<8x2xui32>) -> tensor<8x2xui64>
  return %0 : tensor<8x2xui64>
}

// CHECK-LABEL: func @custom_call_x64_split_high
func.func @custom_call_x64_split_high(%arg0: tensor<8x2xui64>) -> tensor<8x2xui32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=8, j=2}>
  %0 = stablehlo.custom_call @X64SplitHigh(%arg0) {backend_config = ""} : (tensor<8x2xui64>) -> tensor<8x2xui32>
  return %0 : tensor<8x2xui32>
}

// CHECK-LABEL: func @custom_call_x64_split_low
func.func @custom_call_x64_split_low(%arg0: tensor<8x2xui64>) -> tensor<8x2xui32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=8, j=2}>
  %0 = stablehlo.custom_call @X64SplitLow(%arg0) {backend_config = ""} : (tensor<8x2xui64>) -> tensor<8x2xui32>
  return %0 : tensor<8x2xui32>
}

// CHECK-LABEL: func @custom_call_compute_on_done
func.func @custom_call_compute_on_done(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=4, j=8}>
  %0 = stablehlo.custom_call @"compute-on-done"(%arg0) : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// CHECK-LABEL: func @custom_call_topk_batch_major_small_k
func.func @custom_call_topk_batch_major_small_k(%arg0: tensor<16x512xi32>) -> tensor<16x4xi32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=16, j=512, k=4} need_replication={i, j, k} blocked_propagation={i, j, k}>
  %0 = stablehlo.custom_call @TopKBatchMajorSmallK(%arg0) : (tensor<16x512xi32>) -> tensor<16x4xi32>
  return %0 : tensor<16x4xi32>
}

// CHECK-LABEL: func @custom_call_topk_batch_major_small_k_equal_dims
func.func @custom_call_topk_batch_major_small_k_equal_dims(%arg0: tensor<16x8xi32>) -> tensor<16x8xi32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=16, j=8, k=8} need_replication={i, j, k} blocked_propagation={i, j, k}>
  %0 = stablehlo.custom_call @TopKBatchMajorSmallK(%arg0) : (tensor<16x8xi32>) -> tensor<16x8xi32>
  return %0 : tensor<16x8xi32>
}

// CHECK-LABEL: func @custom_call_topk_batch_major_small_k_invalid_shapes_no_rule
func.func @custom_call_topk_batch_major_small_k_invalid_shapes_no_rule(%arg0: tensor<16xi32>, %arg1: tensor<16x32xi32>, %arg2: tensor<?x32xi32>) -> (tensor<4xi32>, tensor<8x4xi32>, tensor<?x4xi32>, tensor<16x4xi32>) {
  // CHECK: stablehlo.custom_call @TopKBatchMajorSmallK
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @TopKBatchMajorSmallK
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @TopKBatchMajorSmallK
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @TopKBatchMajorSmallK
  // CHECK-NOT: sdy.sharding_rule
  // CHECK-NEXT: return
  %0 = stablehlo.custom_call @TopKBatchMajorSmallK(%arg0) : (tensor<16xi32>) -> tensor<4xi32>
  %1 = stablehlo.custom_call @TopKBatchMajorSmallK(%arg1) : (tensor<16x32xi32>) -> tensor<8x4xi32>
  %2 = stablehlo.custom_call @TopKBatchMajorSmallK(%arg2) : (tensor<?x32xi32>) -> tensor<?x4xi32>
  %3:2 = stablehlo.custom_call @TopKBatchMajorSmallK(%arg1) : (tensor<16x32xi32>) -> (tensor<16x4xi32>, tensor<16x4xi32>)
  return %0, %1, %2, %3#0 : tensor<4xi32>, tensor<8x4xi32>, tensor<?x4xi32>, tensor<16x4xi32>
}

// CHECK-LABEL: func @custom_call_qr_decomposition_block
func.func @custom_call_qr_decomposition_block(%arg0: tensor<8x5x3xf32>) -> (tensor<8x5x3xf32>, tensor<8x3xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, j, k], [i, l]) {i=8, j=5, k=3, l=3} need_replication={j, k, l}>
  %0:2 = stablehlo.custom_call @QrDecompositionBlock(%arg0) : (tensor<8x5x3xf32>) -> (tensor<8x5x3xf32>, tensor<8x3xf32>)
  return %0#0, %0#1 : tensor<8x5x3xf32>, tensor<8x3xf32>
}

// CHECK-LABEL: func @custom_call_qr_decomposition_block_complex
func.func @custom_call_qr_decomposition_block_complex(%arg0: tensor<8x5x3xf32>, %arg1: tensor<8x5x3xf32>) -> (tensor<8x5x3xf32>, tensor<8x5x3xf32>, tensor<8x3xf32>, tensor<8x3xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k], [i, j, k])->([i, j, k], [i, j, k], [i, l], [i, l]) {i=8, j=5, k=3, l=3} need_replication={j, k, l}>
  %0:4 = stablehlo.custom_call @QrDecompositionBlock(%arg0, %arg1) : (tensor<8x5x3xf32>, tensor<8x5x3xf32>) -> (tensor<8x5x3xf32>, tensor<8x5x3xf32>, tensor<8x3xf32>, tensor<8x3xf32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8x5x3xf32>, tensor<8x5x3xf32>, tensor<8x3xf32>, tensor<8x3xf32>
}

// CHECK-LABEL: func @custom_call_lu_real_decomposition_block
func.func @custom_call_lu_real_decomposition_block(%arg0: tensor<4x8x5x3xf32>) -> (tensor<4x8x5x3xf32>, tensor<4x8x3xi32>, tensor<4x8x5xi32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k, l])->([i, j, k, l], [i, j, m], [i, j, k]) {i=4, j=8, k=5, l=3, m=3} need_replication={k, l, m}>
  %0:3 = stablehlo.custom_call @LuRealDecompositionBlock(%arg0) : (tensor<4x8x5x3xf32>) -> (tensor<4x8x5x3xf32>, tensor<4x8x3xi32>, tensor<4x8x5xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x8x5x3xf32>, tensor<4x8x3xi32>, tensor<4x8x5xi32>
}

// CHECK-LABEL: func @custom_call_lu_complex_decomposition_block
func.func @custom_call_lu_complex_decomposition_block(%arg0: tensor<8x5x3xf32>, %arg1: tensor<8x5x3xf32>) -> (tensor<8x5x3xf32>, tensor<8x5x3xf32>, tensor<8x3xi32>, tensor<8x5xi32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k], [i, j, k])->([i, j, k], [i, j, k], [i, l], [i, j]) {i=8, j=5, k=3, l=3} need_replication={j, k, l}>
  %0:4 = stablehlo.custom_call @LuComplexDecompositionBlock(%arg0, %arg1) : (tensor<8x5x3xf32>, tensor<8x5x3xf32>) -> (tensor<8x5x3xf32>, tensor<8x5x3xf32>, tensor<8x3xi32>, tensor<8x5xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8x5x3xf32>, tensor<8x5x3xf32>, tensor<8x3xi32>, tensor<8x5xi32>
}

// CHECK-LABEL: func @custom_call_eigh_tpu
func.func @custom_call_eigh_tpu(%arg0: tensor<4x8x8xf32>, %arg1: tensor<4x8x8xf32>, %arg2: tensor<4x8x8xf32>, %arg3: tensor<4x8x8xf32>) -> (tensor<4x8xf32>, tensor<4x8x8xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k], [i, j, k], [i, j, k], [i, j, k])->([i, j], [i, j], [i, j, k], [i, j, k], [i, j, k], [i, j, k]) {i=4, j=8, k=8} need_replication={j, k}>
  %0:6 = stablehlo.custom_call @EighTpu(%arg0, %arg1, %arg2, %arg3) : (tensor<4x8x8xf32>, tensor<4x8x8xf32>, tensor<4x8x8xf32>, tensor<4x8x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8x8xf32>, tensor<4x8x8xf32>, tensor<4x8x8xf32>, tensor<4x8x8xf32>)
  return %0#0, %0#2 : tensor<4x8xf32>, tensor<4x8x8xf32>
}

// Nonsquare, dynamic, unranked, wrong arity, or mismatched shapes skip rule attachment without warning.
// CHECK-LABEL: func @custom_call_eigh_tpu_invalid_shapes_no_rule
func.func @custom_call_eigh_tpu_invalid_shapes_no_rule(%arg0: tensor<8x8xf32>, %arg1: tensor<8x4xf32>, %arg2: tensor<?x8x8xf32>, %arg3: tensor<*xf32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<?x8xf32>, tensor<*xf32>) {
  // CHECK: stablehlo.custom_call @EighTpu
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @EighTpu
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @EighTpu
  // CHECK-NOT: sdy.sharding_rule
  // CHECK: stablehlo.custom_call @EighTpu
  // CHECK-NOT: sdy.sharding_rule
  // CHECK-NEXT: return
  %0:6 = stablehlo.custom_call @EighTpu(%arg1, %arg1, %arg1, %arg1) : (tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>)
  %1:6 = stablehlo.custom_call @EighTpu(%arg0, %arg0, %arg0, %arg0) : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) -> (tensor<8xf32>, tensor<4xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>)
  %2:6 = stablehlo.custom_call @EighTpu(%arg2, %arg2, %arg2, %arg2) : (tensor<?x8x8xf32>, tensor<?x8x8xf32>, tensor<?x8x8xf32>, tensor<?x8x8xf32>) -> (tensor<?x8xf32>, tensor<?x8xf32>, tensor<?x8x8xf32>, tensor<?x8x8xf32>, tensor<?x8x8xf32>, tensor<?x8x8xf32>)
  %3:2 = stablehlo.custom_call @EighTpu(%arg3) : (tensor<*xf32>) -> (tensor<*xf32>, tensor<*xf32>)
  return %0#0, %1#0, %2#0, %3#0 : tensor<8xf32>, tensor<8xf32>, tensor<?x8xf32>, tensor<*xf32>
}

// CHECK-LABEL: func @custom_call_topk_target_name
func.func @custom_call_topk_target_name(%arg0: tensor<16x8xf32>) -> (tensor<16x2xf32>, tensor<16x2xi32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j], [i, j]) {i=16, j=8} need_replication={j} blocked_propagation={j}>
  %0:2 = stablehlo.custom_call @TopK(%arg0) {
    mhlo.attributes = {
        k = 2 : i64,
        largest = true},
    mhlo.version = 1 : i64}
    : (tensor<16x8xf32>) -> (tensor<16x2xf32>, tensor<16x2xi32>)
  return %0#0, %0#1 : tensor<16x2xf32>, tensor<16x2xi32>
}

// CHECK-LABEL: func @custom_call_topk_k_equals_last_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16x8xf32>) -> (tensor<16x8xf32>, tensor<16x8xi32>)
func.func @custom_call_topk_k_equals_last_dim(%arg0: tensor<16x8xf32>) -> (tensor<16x8xf32>, tensor<16x8xi32>) {
  // CHECK-NEXT: %[[TOPK:.*]]:2 = stablehlo.custom_call @TopK(%[[ARG0]]) {mhlo.attributes = {k = 8 : i64, largest = true}, mhlo.version = 1 : i64, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j], [i, j]) {i=16, j=8} need_replication={j} blocked_propagation={j}>} : (tensor<16x8xf32>) -> (tensor<16x8xf32>, tensor<16x8xi32>)
  // CHECK-NEXT: return %[[TOPK]]#0, %[[TOPK]]#1 : tensor<16x8xf32>, tensor<16x8xi32>
  %0:2 = stablehlo.custom_call @TopK(%arg0) {
    mhlo.attributes = {
        k = 8 : i64,
        largest = true},
    mhlo.version = 1 : i64}
    : (tensor<16x8xf32>) -> (tensor<16x8xf32>, tensor<16x8xi32>)
  return %0#0, %0#1 : tensor<16x8xf32>, tensor<16x8xi32>
}

// Dynamic, unranked, rank-0, wrong-arity, or mismatched-rank/shape @TopK
// custom calls skip rule attachment cleanly without crashing.
// CHECK-LABEL: func @custom_call_topk_invalid_shapes_no_rule
// CHECK-SAME: (%[[ARG0:.*]]: tensor<?x8xf32>, %[[ARG1:.*]]: tensor<*xf32>, %[[ARG2:.*]]: tensor<f32>, %[[ARG3:.*]]: tensor<16x8xf32>) -> (tensor<?x2xf32>, tensor<*xf32>, tensor<f32>, tensor<16x2xf32>, tensor<16xf32>, tensor<8x2xf32>, tensor<16x2xf32>)
func.func @custom_call_topk_invalid_shapes_no_rule(
    %arg0: tensor<?x8xf32>, %arg1: tensor<*xf32>, %arg2: tensor<f32>,
    %arg3: tensor<16x8xf32>)
    -> (tensor<?x2xf32>, tensor<*xf32>, tensor<f32>, tensor<16x2xf32>,
        tensor<16xf32>, tensor<8x2xf32>, tensor<16x2xf32>) {
  // CHECK-NEXT: %[[R0:.*]]:2 = stablehlo.custom_call @TopK(%[[ARG0]]) : (tensor<?x8xf32>) -> (tensor<?x2xf32>, tensor<?x2xi32>)
  // CHECK-NEXT: %[[R1:.*]]:2 = stablehlo.custom_call @TopK(%[[ARG1]]) : (tensor<*xf32>) -> (tensor<*xf32>, tensor<*xi32>)
  // CHECK-NEXT: %[[R2:.*]]:2 = stablehlo.custom_call @TopK(%[[ARG2]]) : (tensor<f32>) -> (tensor<f32>, tensor<i32>)
  // CHECK-NEXT: %[[R3:.*]] = stablehlo.custom_call @TopK(%[[ARG3]]) : (tensor<16x8xf32>) -> tensor<16x2xf32>
  // CHECK-NEXT: %[[R4:.*]]:2 = stablehlo.custom_call @TopK(%[[ARG3]]) : (tensor<16x8xf32>) -> (tensor<16xf32>, tensor<16xi32>)
  // CHECK-NEXT: %[[R5:.*]]:2 = stablehlo.custom_call @TopK(%[[ARG3]]) : (tensor<16x8xf32>) -> (tensor<8x2xf32>, tensor<8x2xi32>)
  // CHECK-NEXT: %[[R6:.*]]:2 = stablehlo.custom_call @TopK(%[[ARG3]]) : (tensor<16x8xf32>) -> (tensor<16x2xf32>, tensor<16x4xi32>)
  // CHECK-NEXT: return %[[R0]]#0, %[[R1]]#0, %[[R2]]#0, %[[R3]], %[[R4]]#0, %[[R5]]#0, %[[R6]]#0 : tensor<?x2xf32>, tensor<*xf32>, tensor<f32>, tensor<16x2xf32>, tensor<16xf32>, tensor<8x2xf32>, tensor<16x2xf32>
  %0:2 = stablehlo.custom_call @TopK(%arg0) : (tensor<?x8xf32>) -> (tensor<?x2xf32>, tensor<?x2xi32>)
  %1:2 = stablehlo.custom_call @TopK(%arg1) : (tensor<*xf32>) -> (tensor<*xf32>, tensor<*xi32>)
  %2:2 = stablehlo.custom_call @TopK(%arg2) : (tensor<f32>) -> (tensor<f32>, tensor<i32>)
  %3 = stablehlo.custom_call @TopK(%arg3) : (tensor<16x8xf32>) -> tensor<16x2xf32>
  %4:2 = stablehlo.custom_call @TopK(%arg3) : (tensor<16x8xf32>) -> (tensor<16xf32>, tensor<16xi32>)
  %5:2 = stablehlo.custom_call @TopK(%arg3) : (tensor<16x8xf32>) -> (tensor<8x2xf32>, tensor<8x2xi32>)
  %6:2 = stablehlo.custom_call @TopK(%arg3) : (tensor<16x8xf32>) -> (tensor<16x2xf32>, tensor<16x4xi32>)
  return %0#0, %1#0, %2#0, %3, %4#0, %5#0, %6#0 : tensor<?x2xf32>, tensor<*xf32>, tensor<f32>, tensor<16x2xf32>, tensor<16xf32>, tensor<8x2xf32>, tensor<16x2xf32>
}

// CHECK-LABEL: func @custom_call_partial_reduce
func.func @custom_call_partial_reduce(%arg0: tensor<16x4xf32>, %arg1: tensor<16x4xf32>, %arg2: tensor<f32>, %arg3: tensor<i32>) -> (tensor<16x2xf32>, tensor<16x2xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j], [], [])->([i, k], [i, k]) {i=16, j=4, k=2} need_replication={k} permutation={j} blocked_propagation={k}>}
  %0:2 = stablehlo.custom_call @PartialReduce(%arg0, %arg1, %arg2, %arg3) {
    mhlo.backend_config = {
      aggregate_to_topk = true,
      recall_target = 0.9 : f32,
      reduction_dim = 1 : i64,
      reduction_input_size_override = -1 : i64,
      top_k = 2 : i64},
    called_computations = [@top_k_gt_f32_comparator]} :
    (tensor<16x4xf32>, tensor<16x4xf32>, tensor<f32>, tensor<i32>) -> (tensor<16x2xf32>, tensor<16x2xf32>)
  return %0#0, %0#1 : tensor<16x2xf32>, tensor<16x2xf32>
}

// CHECK-LABEL: func @custom_call_partial_reduce_string_backend_config
func.func @custom_call_partial_reduce_string_backend_config(%arg0: tensor<16x4xf32>, %arg1: tensor<16x4xf32>, %arg2: tensor<f32>, %arg3: tensor<i32>) -> (tensor<16x2xf32>, tensor<16x2xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j], [], [])->([i, k], [i, k]) {i=16, j=4, k=2} need_replication={k} permutation={j} blocked_propagation={k}>}
  %0:2 = stablehlo.custom_call @PartialReduce(%arg0, %arg1, %arg2, %arg3) {
    backend_config = "{\22log2_reduction\22: 5, \22reduction_dim\22: 1, \22to_apply_type\22: \22comparator\22, \22top_k\22: 2, \22recall_target\22: 0.950000}",
    called_computations = [@top_k_gt_f32_comparator]} :
    (tensor<16x4xf32>, tensor<16x4xf32>, tensor<f32>, tensor<i32>) -> (tensor<16x2xf32>, tensor<16x2xf32>)
  return %0#0, %0#1 : tensor<16x2xf32>, tensor<16x2xf32>
}

// Explicit `reduction_dim = 0` disambiguates when input and output shapes match.
// CHECK-LABEL: func @custom_call_partial_reduce_single_input_equal_dim
func.func @custom_call_partial_reduce_single_input_equal_dim(%arg0: tensor<4x16xf32>, %arg1: tensor<f32>) -> tensor<4x16xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, k], [])->([j, k]) {i=4, j=4, k=16} need_replication={j} permutation={i} blocked_propagation={j}>}
  %0 = stablehlo.custom_call @PartialReduce(%arg0, %arg1) {
    backend_config = "{\22log2_reduction\22: 0, \22reduction_dim\22: 0, \22to_apply_type\22: \22combiner\22, \22top_k\22: 4, \22recall_target\22: 0.950000}",
    called_computations = [@max_f32_combiner]} :
    (tensor<4x16xf32>, tensor<f32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// Infers `reduction_dim = 1` from the unique mismatched dimension (`K = 3`).
// CHECK-LABEL: func @custom_call_partial_reduce_no_backend_config
func.func @custom_call_partial_reduce_no_backend_config(%arg0: tensor<4x8x16xf32>, %arg1: tensor<4x8x16xi32>, %arg2: tensor<4x8x16xf32>, %arg3: tensor<f32>, %arg4: tensor<i32>, %arg5: tensor<f32>) -> (tensor<4x2x16xf32>, tensor<4x2x16xi32>, tensor<4x2x16xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, l], [i, j, l], [i, j, l], [], [], [])->([i, k, l], [i, k, l], [i, k, l]) {i=4, j=8, k=2, l=16} need_replication={k} permutation={j} blocked_propagation={k}>}
  %0:3 = stablehlo.custom_call @PartialReduce(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5) {
    called_computations = [@top_k_gt_f32_comparator]} :
    (tensor<4x8x16xf32>, tensor<4x8x16xi32>, tensor<4x8x16xf32>, tensor<f32>, tensor<i32>, tensor<f32>) -> (tensor<4x2x16xf32>, tensor<4x2x16xi32>, tensor<4x2x16xf32>)
  return %0#0, %0#1, %0#2 : tensor<4x2x16xf32>, tensor<4x2x16xi32>, tensor<4x2x16xf32>
}

// Out-of-bounds `reduction_dim = 5` skips rule attachment without warning.
// CHECK-LABEL: func @custom_call_partial_reduce_invalid_dim_no_rule
func.func @custom_call_partial_reduce_invalid_dim_no_rule(%arg0: tensor<4x16xf32>, %arg1: tensor<f32>) -> tensor<4x2xf32> {
  // CHECK: stablehlo.custom_call @PartialReduce
  // CHECK-NOT: sdy.sharding_rule
  %0 = stablehlo.custom_call @PartialReduce(%arg0, %arg1) {
    backend_config = "{\22log2_reduction\22: 3, \22reduction_dim\22: 5, \22to_apply_type\22: \22combiner\22, \22top_k\22: 2, \22recall_target\22: 0.950000}",
    called_computations = [@max_f32_combiner]} :
    (tensor<4x16xf32>, tensor<f32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// CHECK-LABEL: func @custom_call_compact_wy_helper_insert_explicit_reshards
func.func @custom_call_compact_wy_helper_insert_explicit_reshards(%arg0: tensor<128x128xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<128x128xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) {
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<128x128xf32>
  // CHECK-NEXT: %[[CUSTOM_CALL:.*]] = stablehlo.custom_call @CompactWyHelper(%[[RESHARD1]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=128, j=128} need_replication={i, j}>} : (tensor<128x128xf32>) -> tensor<128x128xf32>
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[CUSTOM_CALL]] <@mesh, [{"y"}, {"x"}]> : tensor<128x128xf32>
  // CHECK-NEXT: return %[[RESHARD2]] : tensor<128x128xf32>
  %0 = stablehlo.custom_call @CompactWyHelper(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<128x128xf32>) -> tensor<128x128xf32>
  return %0 : tensor<128x128xf32>
}

// CHECK-LABEL: func @custom_call_invert_diag_blocks_batched_insert_explicit_reshards
func.func @custom_call_invert_diag_blocks_batched_insert_explicit_reshards(%arg0: tensor<8x32x32xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"p"}, {"q"}]>}) -> (tensor<8x32x32xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"q"}, {"p"}]>}) {
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg0 <@mesh_xpq, [{"x"}, {}, {}]> : tensor<8x32x32xf32>
  // CHECK-NEXT: %[[CUSTOM_CALL:.*]] = stablehlo.custom_call @InvertDiagBlocksLowerTriangular(%[[RESHARD1]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xpq, [{"x"}, {}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, j, k]) {i=8, j=32, k=32} need_replication={j, k}>} : (tensor<8x32x32xf32>) -> tensor<8x32x32xf32>
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[CUSTOM_CALL]] <@mesh_xpq, [{"x"}, {"q"}, {"p"}]> : tensor<8x32x32xf32>
  // CHECK-NEXT: return %[[RESHARD2]] : tensor<8x32x32xf32>
  %0 = stablehlo.custom_call @InvertDiagBlocksLowerTriangular(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xpq, [{"x"}, {"q"}, {"p"}]>]>} : (tensor<8x32x32xf32>) -> tensor<8x32x32xf32>
  return %0 : tensor<8x32x32xf32>
}

// CHECK-LABEL: func @custom_call_x64_combine_insert_explicit_reshards
func.func @custom_call_x64_combine_insert_explicit_reshards(%arg0: tensor<8x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %arg1: tensor<8x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(1)2}]>}) -> (tensor<8x2xui64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
  // CHECK: %[[RESHARD:.*]] = sdy.reshard %arg1 <@mesh, [{"x"}, {"y"}]> : tensor<8x2xui32>
  // CHECK-NEXT: %[[CUSTOM_CALL:.*]] = stablehlo.custom_call @X64Combine(%arg0, %[[RESHARD]]) {backend_config = "", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j])->([i, j]) {i=8, j=2}>} : (tensor<8x2xui32>, tensor<8x2xui32>) -> tensor<8x2xui64>
  // CHECK-NEXT: return %[[CUSTOM_CALL]] : tensor<8x2xui64>
  %0 = stablehlo.custom_call @X64Combine(%arg0, %arg1) {backend_config = "", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x2xui32>, tensor<8x2xui32>) -> tensor<8x2xui64>
  return %0 : tensor<8x2xui64>
}

// CHECK-LABEL: func @custom_call_x64_split_high_insert_explicit_reshards
func.func @custom_call_x64_split_high_insert_explicit_reshards(%arg0: tensor<8x2xui64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<8x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(1)2}]>}) {
  // CHECK: %[[CUSTOM_CALL:.*]] = stablehlo.custom_call @X64SplitHigh(%arg0) {backend_config = "", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=8, j=2}>} : (tensor<8x2xui64>) -> tensor<8x2xui32>
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[CUSTOM_CALL]] <@mesh, [{"y"}, {"x":(1)2}]> : tensor<8x2xui32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<8x2xui32>
  %0 = stablehlo.custom_call @X64SplitHigh(%arg0) {backend_config = "", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x":(1)2}]>]>} : (tensor<8x2xui64>) -> tensor<8x2xui32>
  return %0 : tensor<8x2xui32>
}

// CHECK-LABEL: func @custom_call_x64_split_low_insert_explicit_reshards
func.func @custom_call_x64_split_low_insert_explicit_reshards(%arg0: tensor<8x2xui64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<8x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(1)2}]>}) {
  // CHECK: %[[CUSTOM_CALL:.*]] = stablehlo.custom_call @X64SplitLow(%arg0) {backend_config = "", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=8, j=2}>} : (tensor<8x2xui64>) -> tensor<8x2xui32>
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[CUSTOM_CALL]] <@mesh, [{"y"}, {"x":(1)2}]> : tensor<8x2xui32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<8x2xui32>
  %0 = stablehlo.custom_call @X64SplitLow(%arg0) {backend_config = "", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x":(1)2}]>]>} : (tensor<8x2xui64>) -> tensor<8x2xui32>
  return %0 : tensor<8x2xui32>
}

// CHECK-LABEL: func @custom_call_topk_batch_major_small_k_insert_explicit_reshards
func.func @custom_call_topk_batch_major_small_k_insert_explicit_reshards(%arg0: tensor<16x512xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> (tensor<16x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}) {
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<16x512xi32>
  // CHECK-NEXT: %[[CUSTOM_CALL:.*]] = stablehlo.custom_call @TopKBatchMajorSmallK(%[[RESHARD1]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=16, j=512, k=4} need_replication={i, j, k} blocked_propagation={i, j, k}>} : (tensor<16x512xi32>) -> tensor<16x4xi32>
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[CUSTOM_CALL]] <@mesh, [{"y"}, {}]> : tensor<16x4xi32>
  // CHECK-NEXT: return %[[RESHARD2]] : tensor<16x4xi32>
  %0 = stablehlo.custom_call @TopKBatchMajorSmallK(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<16x512xi32>) -> tensor<16x4xi32>
  return %0 : tensor<16x4xi32>
}

// CHECK-LABEL: func @custom_call_topk_k_equals_last_dim_insert_explicit_reshards
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, tensor<16x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
func.func @custom_call_topk_k_equals_last_dim_insert_explicit_reshards(%arg0: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, tensor<16x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
  // CHECK-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"x", "y"}, {}]> : tensor<16x8xf32>
  // CHECK-NEXT: %[[TOPK:.*]]:2 = stablehlo.custom_call @TopK(%[[RESHARD0]]) {mhlo.attributes = {k = 8 : i64, largest = true}, mhlo.version = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", "y"}, {}]>, <@mesh, [{"x", "y"}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j], [i, j]) {i=16, j=8} need_replication={j} blocked_propagation={j}>} : (tensor<16x8xf32>) -> (tensor<16x8xf32>, tensor<16x8xi32>)
  // CHECK-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[TOPK]]#0 <@mesh, [{"x"}, {"y"}]> : tensor<16x8xf32>
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[TOPK]]#1 <@mesh, [{"x"}, {"y"}]> : tensor<16x8xi32>
  // CHECK-NEXT: return %[[RESHARD1]], %[[RESHARD2]] : tensor<16x8xf32>, tensor<16x8xi32>
  %0:2 = stablehlo.custom_call @TopK(%arg0) {
    mhlo.attributes = {
        k = 8 : i64,
        largest = true},
    mhlo.version = 1 : i64,
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>, <@mesh, [{"x"}, {"y"}]>]>}
    : (tensor<16x8xf32>) -> (tensor<16x8xf32>, tensor<16x8xi32>)
  return %0#0, %0#1 : tensor<16x8xf32>, tensor<16x8xi32>
}

// CHECK-LABEL: func @custom_call_qr_decomposition_block_insert_explicit_reshards
func.func @custom_call_qr_decomposition_block_insert_explicit_reshards(%arg0: tensor<8x5x3xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"q"}, {"p"}]>}) -> (tensor<8x5x3xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"q"}, {"p"}]>}, tensor<8x3xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"p"}]>}) {
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg0 <@mesh_xpq, [{"x"}, {}, {}]> : tensor<8x5x3xf32>
  // CHECK-NEXT: %[[CUSTOM_CALL:.*]]:2 = stablehlo.custom_call @QrDecompositionBlock(%[[RESHARD1]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xpq, [{"x"}, {}, {}]>, <@mesh_xpq, [{"x"}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, j, k], [i, l]) {i=8, j=5, k=3, l=3} need_replication={j, k, l}>} : (tensor<8x5x3xf32>) -> (tensor<8x5x3xf32>, tensor<8x3xf32>)
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[CUSTOM_CALL]]#0 <@mesh_xpq, [{"x"}, {"q"}, {"p"}]> : tensor<8x5x3xf32>
  // CHECK-NEXT: %[[RESHARD3:.*]] = sdy.reshard %[[CUSTOM_CALL]]#1 <@mesh_xpq, [{"x"}, {"p"}]> : tensor<8x3xf32>
  // CHECK-NEXT: return %[[RESHARD2]], %[[RESHARD3]] : tensor<8x5x3xf32>, tensor<8x3xf32>
  %0:2 = stablehlo.custom_call @QrDecompositionBlock(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xpq, [{"x"}, {"q"}, {"p"}]>, <@mesh_xpq, [{"x"}, {"p"}]>]>} : (tensor<8x5x3xf32>) -> (tensor<8x5x3xf32>, tensor<8x3xf32>)
  return %0#0, %0#1 : tensor<8x5x3xf32>, tensor<8x3xf32>
}

// CHECK-LABEL: func @custom_call_partial_reduce_insert_explicit_reshards
func.func @custom_call_partial_reduce_insert_explicit_reshards(%arg0: tensor<16x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %arg1: tensor<16x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(2)2}]>}, %arg2: tensor<f32>, %arg3: tensor<i32>) -> (tensor<16x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"y"}]>}, tensor<16x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(1)2}]>}) {
  // CHECK-NEXT: %[[RESHARD1:.*]] = sdy.reshard %arg0 <@mesh, [{"y"}, {"x":(2)2}]>
  // CHECK-NEXT: %[[PARTIAL_REDUCE:.*]]:2 = stablehlo.custom_call @PartialReduce(%[[RESHARD1]], %arg1, %arg2, %arg3)
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>, <@mesh, [{"y"}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j], [], [])->([i, k], [i, k]) {i=16, j=4, k=2} need_replication={k} permutation={j} blocked_propagation={k}>}
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[PARTIAL_REDUCE]]#0 <@mesh, [{"x":(1)2}, {"y"}]>
  // CHECK-NEXT: %[[RESHARD3:.*]] = sdy.reshard %[[PARTIAL_REDUCE]]#1 <@mesh, [{"y"}, {"x":(1)2}]>
  // CHECK-NEXT: return %[[RESHARD2]], %[[RESHARD3]]
  %0:2 = stablehlo.custom_call @PartialReduce(%arg0, %arg1, %arg2, %arg3) {
    mhlo.backend_config = {
      aggregate_to_topk = true,
      recall_target = 0.9 : f32,
      reduction_dim = 1 : i64,
      reduction_input_size_override = -1 : i64,
      top_k = 2 : i64},
    called_computations = [@top_k_gt_f32_comparator], sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x":(1)2}, {"y"}]>, <@mesh, [{"y"}, {"x":(1)2}]>]>} :
    (tensor<16x4xf32>, tensor<16x4xf32>, tensor<f32>, tensor<i32>) -> (tensor<16x2xf32>, tensor<16x2xf32>)
  return %0#0, %0#1 : tensor<16x2xf32>, tensor<16x2xf32>
}

// CHECK-LABEL: func @custom_call_partial_reduce_string_backend_config_insert_explicit_reshards
func.func @custom_call_partial_reduce_string_backend_config_insert_explicit_reshards(%arg0: tensor<16x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}, %arg1: tensor<16x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(1)2}]>}, %arg2: tensor<f32>, %arg3: tensor<i32>) -> (tensor<16x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"y"}]>}, tensor<16x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(1)2}]>}) {
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg1 <@mesh, [{"y"}, {"x"}]>
  // CHECK-NEXT: %[[CUSTOM_CALL:.*]]:2 = stablehlo.custom_call @PartialReduce(%arg0, %[[RESHARD1]], %arg2, %arg3)
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>, <@mesh, [{"y"}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j], [], [])->([i, k], [i, k]) {i=16, j=4, k=2} need_replication={k} permutation={j} blocked_propagation={k}>}
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[CUSTOM_CALL]]#0 <@mesh, [{"x":(1)2}, {"y"}]>
  // CHECK-NEXT: %[[RESHARD3:.*]] = sdy.reshard %[[CUSTOM_CALL]]#1 <@mesh, [{"y"}, {"x":(1)2}]>
  // CHECK-NEXT: return %[[RESHARD2]], %[[RESHARD3]]
  %0:2 = stablehlo.custom_call @PartialReduce(%arg0, %arg1, %arg2, %arg3) {
    backend_config = "{\22log2_reduction\22: 5, \22reduction_dim\22: 1, \22to_apply_type\22: \22comparator\22, \22top_k\22: 2, \22recall_target\22: 0.950000}",
    called_computations = [@top_k_gt_f32_comparator], sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x":(1)2}, {"y"}]>, <@mesh, [{"y"}, {"x":(1)2}]>]>} :
    (tensor<16x4xf32>, tensor<16x4xf32>, tensor<f32>, tensor<i32>) -> (tensor<16x2xf32>, tensor<16x2xf32>)
  return %0#0, %0#1 : tensor<16x2xf32>, tensor<16x2xf32>
}

// CHECK-LABEL: func @custom_call_eigh_tpu_insert_explicit_reshards
func.func @custom_call_eigh_tpu_insert_explicit_reshards(%arg0: tensor<8x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"p"}, {"q"}]>}, %arg1: tensor<8x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"p"}, {"q"}]>}, %arg2: tensor<8x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"p"}, {"q"}]>}, %arg3: tensor<8x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"p"}, {"q"}]>}) -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"p"}]>}, tensor<8x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xpq, [{"x"}, {"q"}, {"p"}]>}) {
  // CHECK: %[[R0:.*]] = sdy.reshard %arg0 <@mesh_xpq, [{"x"}, {}, {}]> : tensor<8x16x16xf32>
  // CHECK-NEXT: %[[R1:.*]] = sdy.reshard %arg1 <@mesh_xpq, [{"x"}, {}, {}]> : tensor<8x16x16xf32>
  // CHECK-NEXT: %[[R2:.*]] = sdy.reshard %arg2 <@mesh_xpq, [{"x"}, {}, {}]> : tensor<8x16x16xf32>
  // CHECK-NEXT: %[[R3:.*]] = sdy.reshard %arg3 <@mesh_xpq, [{"x"}, {}, {}]> : tensor<8x16x16xf32>
  // CHECK-NEXT: %[[EIGH:.*]]:6 = stablehlo.custom_call @EighTpu(%[[R0]], %[[R1]], %[[R2]], %[[R3]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xpq, [{"x"}, {}]>, <@mesh_xpq, [{"x"}, {}]>, <@mesh_xpq, [{"x"}, {}, {}]>, <@mesh_xpq, [{"x"}, {}, {}]>, <@mesh_xpq, [{"x"}, {}, {}]>, <@mesh_xpq, [{"x"}, {}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k], [i, j, k], [i, j, k], [i, j, k])->([i, j], [i, j], [i, j, k], [i, j, k], [i, j, k], [i, j, k]) {i=8, j=16, k=16} need_replication={j, k}>}
  // CHECK-NEXT: %[[OUT0:.*]] = sdy.reshard %[[EIGH]]#0 <@mesh_xpq, [{"x"}, {"p"}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[OUT2:.*]] = sdy.reshard %[[EIGH]]#2 <@mesh_xpq, [{"x"}, {"q"}, {"p"}]> : tensor<8x16x16xf32>
  // CHECK-NEXT: return %[[OUT0]], %[[OUT2]] : tensor<8x16xf32>, tensor<8x16x16xf32>
  %0:6 = stablehlo.custom_call @EighTpu(%arg0, %arg1, %arg2, %arg3) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xpq, [{"x"}, {"p"}]>, <@mesh_xpq, [{"x"}, {}]>, <@mesh_xpq, [{"x"}, {"q"}, {"p"}]>, <@mesh_xpq, [{"x"}, {}, {}]>, <@mesh_xpq, [{"x"}, {}, {}]>, <@mesh_xpq, [{"x"}, {}, {}]>]>} : (tensor<8x16x16xf32>, tensor<8x16x16xf32>, tensor<8x16x16xf32>, tensor<8x16x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16x16xf32>, tensor<8x16x16xf32>, tensor<8x16x16xf32>, tensor<8x16x16xf32>)
  return %0#0, %0#2 : tensor<8x16xf32>, tensor<8x16x16xf32>
}

// CHECK-LABEL: func @custom_call_custom_spmd_partitioning
// CHECK-SAME: (%[[ARG0:.*]]: {{.*}}) -> {{.*}}
func.func @custom_call_custom_spmd_partitioning(%arg0: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}) {
  // CHECK-NEXT: %[[CUSTOM_CALL:.*]] = stablehlo.custom_call @CustomSPMDPartitioning(%[[ARG0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  // CHECK-NEXT: return %[[CUSTOM_CALL]] : tensor<8x4xf32>
  %0 = stablehlo.custom_call @CustomSPMDPartitioning(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>
  } : (tensor<8x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// CHECK-LABEL: func @unknown_custom_op
func.func @unknown_custom_op(%arg0: tensor<8x2xui32>, %arg1: tensor<8x2xui32>) -> tensor<8x2xui64> {
  // expected-warning@+1 {{custom call @unknown_custom_op is unknown to SDY sharding rule registry}}
  %0 = stablehlo.custom_call @unknown_custom_op(%arg0, %arg1) : (tensor<8x2xui32>, tensor<8x2xui32>) -> tensor<8x2xui64>
  return %0 : tensor<8x2xui64>
}

// CHECK-LABEL: func @custom_call_dce_sink_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
func.func @custom_call_dce_sink_sharded(%arg0: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
  // CHECK-NOT: sdy.reshard
  // CHECK-NEXT: stablehlo.custom_call @dce_sink(%[[ARG0]]) {api_version = 4 : i32, has_side_effect = true, operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = []} : (tensor<8x4xf32>) -> ()
  // CHECK-NEXT: return
  stablehlo.custom_call @dce_sink(%arg0) {api_version = 4 : i32, has_side_effect = true, operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = []} : (tensor<8x4xf32>) -> ()
  return
}
