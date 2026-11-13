// Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
// RUN: litert-opt %s -tfl-rank-reduction | FileCheck %s

module {
  // CHECK-LABEL: lift_reshape_through_cast
  func.func @lift_reshape_through_cast(%arg0: tensor<1x25xi1>) -> tensor<25xf32> {
    %cst = "tfl.pseudo_const"() {value = dense<[25]> : tensor<1xi32>} : () -> tensor<1xi32>

    // CHECK: %[[RESHAPE:.*]] = "tfl.reshape"(%arg0, %{{.*}}) : (tensor<1x25xi1>, tensor<1xi32>) -> tensor<25xi1>
    // CHECK: %[[CAST:.*]] = "tfl.cast"(%[[RESHAPE]]) : (tensor<25xi1>) -> tensor<25xf32>
    // CHECK: return %[[CAST]]
    %0 = "tfl.cast"(%arg0) : (tensor<1x25xi1>) -> tensor<1x25xf32>
    %1 = "tfl.reshape"(%0, %cst) : (tensor<1x25xf32>, tensor<1xi32>) -> tensor<25xf32>
    func.return %1 : tensor<25xf32>
  }

  // CHECK-LABEL: lift_reshape_through_concatenation
  func.func @lift_reshape_through_concatenation(%arg0: tensor<1x1x2x12x24xi1>, %arg1: tensor<1x1x2x12x24xi1>) -> tensor<1x2x12x48xi1> {
    // CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x2x12x24xi1>, %[[ARG1:.*]]: tensor<1x1x2x12x24xi1>)
    // CHECK: %[[RESHAPE_CONST:.*]] = "tfl.pseudo_const"() <{value = dense<[1, 2, 12, 24]> : tensor<4xi32>}>
    // CHECK: %[[RESHAPE_0:.*]] = "tfl.reshape"(%[[ARG0]], %[[RESHAPE_CONST]])
    // CHECK: %[[RESHAPE_1:.*]] = "tfl.reshape"(%[[ARG1]], %[[RESHAPE_CONST]])
    // CHECK: %[[CONCAT:.*]] = "tfl.concatenation"(%[[RESHAPE_0]], %[[RESHAPE_1]]) <{axis = 3 : i32, fused_activation_function = "NONE"}>
    // CHECK: return %[[CONCAT]]
    %0 = "tfl.concatenation"(%arg0, %arg1) {axis = 4 : i32, fused_activation_function = "NONE"} : (tensor<1x1x2x12x24xi1>, tensor<1x1x2x12x24xi1>) -> tensor<1x1x2x12x48xi1>
    %cst = "tfl.pseudo_const"() {value = dense<[1, 2, 12, 48]> : tensor<4xi32>} : () -> tensor<4xi32>
    %1 = "tfl.reshape"(%0, %cst) : (tensor<1x1x2x12x48xi1>, tensor<4xi32>) -> tensor<1x2x12x48xi1>
    func.return %1 : tensor<1x2x12x48xi1>
  }

  // CHECK-LABEL: testBMMRankReduction
  func.func @testBMMRankReduction(%arg0: tensor<1x2x8x48x24xf32>, %arg1: tensor<1x2x8x24x12xf32>) -> tensor<1x2x8x48x12xf32> {
    // CHECK: %[[LHS_RESHAPE:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x2x8x48x24xf32>, tensor<4xi32>) -> tensor<2x8x48x24xf32>
    // CHECK: %[[RHS_RESHAPE:.*]] = "tfl.reshape"(%arg1, {{.*}}) : (tensor<1x2x8x24x12xf32>, tensor<4xi32>) -> tensor<2x8x24x12xf32>
    // CHECK: %[[BMM:.*]] = "tfl.batch_matmul"(%[[LHS_RESHAPE]], %[[RHS_RESHAPE]]) <{adj_x = false, adj_y = false, asymmetric_quantize_inputs = false}> : (tensor<2x8x48x24xf32>, tensor<2x8x24x12xf32>) -> tensor<2x8x48x12xf32>
    // CHECK: %[[RES:.*]] = "tfl.reshape"(%[[BMM]], {{.*}}) : (tensor<2x8x48x12xf32>, tensor<5xi32>) -> tensor<1x2x8x48x12xf32>
    // CHECK: return %[[RES]]
    %0 = "tfl.batch_matmul"(%arg0, %arg1) {adj_x = false, adj_y = false, asymmetric_quantize_inputs = false} : (tensor<1x2x8x48x24xf32>, tensor<1x2x8x24x12xf32>) -> tensor<1x2x8x48x12xf32>
    func.return %0 : tensor<1x2x8x48x12xf32>
  }

  // CHECK-LABEL: testBMMRankReductionWithBroadcasting
  func.func @testBMMRankReductionWithBroadcasting(%arg0: tensor<1x1x8x48x24xf32>, %arg1: tensor<1x2x1x24x12xf32>) -> tensor<1x2x8x48x12xf32> {
    // CHECK: %[[LHS_RESHAPE:.*]] = "tfl.reshape"
    // CHECK: %[[RHS_RESHAPE:.*]] = "tfl.reshape"
    // CHECK: %[[BMM:.*]] = "tfl.batch_matmul"(%[[LHS_RESHAPE]], %[[RHS_RESHAPE]])
    // CHECK: %[[RES:.*]] = "tfl.reshape"(%[[BMM]], {{.*}}) : (tensor<2x8x48x12xf32>, tensor<5xi32>) -> tensor<1x2x8x48x12xf32>
    %0 = "tfl.batch_matmul"(%arg0, %arg1) {adj_x = false, adj_y = false, asymmetric_quantize_inputs = false} : (tensor<1x1x8x48x24xf32>, tensor<1x2x1x24x12xf32>) -> tensor<1x2x8x48x12xf32>
    func.return %0 : tensor<1x2x8x48x12xf32>
  }
  // CHECK-LABEL: fuse_consecutive_reshapes
  func.func @fuse_consecutive_reshapes(%arg0: tensor<1x2x8x48x24xf32>) -> tensor<16x48x24xf32> {
    // CHECK: %[[RESHAPE:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x2x8x48x24xf32>, tensor<3xi32>) -> tensor<16x48x24xf32>
    // CHECK-NOT: "tfl.reshape"
    // CHECK: return %[[RESHAPE]]
    %c1 = "tfl.pseudo_const"() {value = dense<[2, 8, 48, 24]> : tensor<4xi32>} : () -> tensor<4xi32>
    %0 = "tfl.reshape"(%arg0, %c1) : (tensor<1x2x8x48x24xf32>, tensor<4xi32>) -> tensor<2x8x48x24xf32>
    %c2 = "tfl.pseudo_const"() {value = dense<[16, 48, 24]> : tensor<3xi32>} : () -> tensor<3xi32>
    %1 = "tfl.reshape"(%0, %c2) : (tensor<2x8x48x24xf32>, tensor<3xi32>) -> tensor<16x48x24xf32>
    func.return %1 : tensor<16x48x24xf32>
  }

  // CHECK-LABEL: testBMMRankReductionWithFuse
  func.func @testBMMRankReductionWithFuse(%arg0: tensor<1x2x8x48x24xf32>, %arg1: tensor<1x2x8x24x12xf32>) -> tensor<16x48x12xf32> {
    // CHECK: %[[LHS_RES:.*]] = "tfl.reshape"(%arg0, {{.*}})
    // CHECK: %[[RHS_RES:.*]] = "tfl.reshape"(%arg1, {{.*}})
    // CHECK: %[[BMM:.*]] = "tfl.batch_matmul"(%[[LHS_RES]], %[[RHS_RES]])
    // CHECK: %[[FINAL_RES:.*]] = "tfl.reshape"(%[[BMM]], {{.*}}) : (tensor<2x8x48x12xf32>, tensor<3xi32>) -> tensor<16x48x12xf32>
    // CHECK-NOT: "tfl.reshape"
    // CHECK: return %[[FINAL_RES]]
    %0 = "tfl.batch_matmul"(%arg0, %arg1) {adj_x = false, adj_y = false} : (tensor<1x2x8x48x24xf32>, tensor<1x2x8x24x12xf32>) -> tensor<1x2x8x48x12xf32>
    %shape = "tfl.pseudo_const"() {value = dense<[16, 48, 12]> : tensor<3xi32>} : () -> tensor<3xi32>
    %1 = "tfl.reshape"(%0, %shape) : (tensor<1x2x8x48x12xf32>, tensor<3xi32>) -> tensor<16x48x12xf32>
    func.return %1 : tensor<16x48x12xf32>
  }

  // CHECK-LABEL: testBMMRankReductionRepro
  func.func @testBMMRankReductionRepro(%arg0: tensor<1x2x8x48x24xf32>, %arg1: tensor<1x2x8x24x12xf32>) -> tensor<1x2x8x48x12xf32> {
    // CHECK: %[[LHS_RESHAPE:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x2x8x48x24xf32>, tensor<4xi32>) -> tensor<2x8x48x24xf32>
    // CHECK: %[[RHS_RESHAPE:.*]] = "tfl.reshape"(%arg1, {{.*}}) : (tensor<1x2x8x24x12xf32>, tensor<4xi32>) -> tensor<2x8x24x12xf32>
    // CHECK: %[[BMM:.*]] = "tfl.batch_matmul"(%[[LHS_RESHAPE]], %[[RHS_RESHAPE]])
    // CHECK: %[[RES:.*]] = "tfl.reshape"(%[[BMM]], {{.*}}) : (tensor<2x8x48x12xf32>, tensor<5xi32>) -> tensor<1x2x8x48x12xf32>
    // CHECK: return %[[RES]]
    %0 = "tfl.batch_matmul"(%arg0, %arg1) {adj_x = false, adj_y = false, asymmetric_quantize_inputs = false} : (tensor<1x2x8x48x24xf32>, tensor<1x2x8x24x12xf32>) -> tensor<1x2x8x48x12xf32>
    func.return %0 : tensor<1x2x8x48x12xf32>
  }

  // CHECK-LABEL: lift_reshape_through_concat
  func.func @lift_reshape_through_concat(%arg0: tensor<2x1x1x12x8x48xf32>, %arg1: tensor<2x1x1x12x8x48xf32>) -> tensor<2x24x8x48xf32> {
    // CHECK-DAG: %[[RESHAPE_CONST:.*]] = "tfl.pseudo_const"() <{value = dense<[2, 12, 8, 48]> : tensor<4xi32>}>
    // CHECK: %[[RESHAPE_0:.*]] = "tfl.reshape"(%arg0, %[[RESHAPE_CONST]])
    // CHECK: %[[RESHAPE_1:.*]] = "tfl.reshape"(%arg1, %[[RESHAPE_CONST]])
    // CHECK: %[[CONCAT:.*]] = "tfl.concatenation"(%[[RESHAPE_0]], %[[RESHAPE_1]]) <{axis = 1 : i32, fused_activation_function = "NONE"}>
    // CHECK: return %[[CONCAT]]
    %8 = "tfl.pseudo_const"() {value = dense<[2, 24, 8, 48]> : tensor<4xi32>} : () -> tensor<4xi32>
    %2493 = "tfl.concatenation"(%arg0, %arg1) <{axis = 1 : i32, fused_activation_function = "NONE"}> : (tensor<2x1x1x12x8x48xf32>, tensor<2x1x1x12x8x48xf32>) -> tensor<2x2x1x12x8x48xf32>
    %2494 = "tfl.reshape"(%2493, %8) : (tensor<2x2x1x12x8x48xf32>, tensor<4xi32>) -> tensor<2x24x8x48xf32>
    func.return %2494 : tensor<2x24x8x48xf32>
  }

  func.func @squeeze_broadcast_to(%arg0: tensor<1x12xf32>, %arg1: tensor<5xi32>) -> tensor<1x12x32x1x32xf32> {
    // CHECK-DAG: %[[TARGET_SHAPE:.*]] = "tfl.pseudo_const"() <{value = dense<[1, 12, 32, 1, 32]> : tensor<5xi32>}> : () -> tensor<5xi32>
    // CHECK-DAG: %[[SQUEEZED_SHAPE:.*]] = "tfl.pseudo_const"() <{value = dense<[12, 32, 1, 32]> : tensor<4xi64>}> : () -> tensor<4xi64>
    // CHECK-DAG: %[[SQUEEZED_INPUT_SHAPE:.*]] = "tfl.pseudo_const"() <{value = dense<[12, 1, 1, 1]> : tensor<4xi32>}> : () -> tensor<4xi32>
    // CHECK: %[[SQUEEZED_INPUT:.*]] = "tfl.reshape"(%arg0, %[[SQUEEZED_INPUT_SHAPE]]) : (tensor<1x12xf32>, tensor<4xi32>) -> tensor<12x1x1x1xf32>
    // CHECK: %[[SQUEEZED_BROADCAST:.*]] = "tfl.broadcast_to"(%[[SQUEEZED_INPUT]], %[[SQUEEZED_SHAPE]]) : (tensor<12x1x1x1xf32>, tensor<4xi64>) -> tensor<12x32x1x32xf32>
    // CHECK: %[[OUT:.*]] = "tfl.reshape"(%[[SQUEEZED_BROADCAST]], %[[TARGET_SHAPE]]) : (tensor<12x32x1x32xf32>, tensor<5xi32>) -> tensor<1x12x32x1x32xf32>
    // CHECK: return %[[OUT]]
    %0 = "tfl.pseudo_const"() {value = dense<[1, 12, 32, 1, 32]> : tensor<5xi64>} : () -> tensor<5xi64>
    %1 = "tfl.reshape"(%arg0, %arg1) : (tensor<1x12xf32>, tensor<5xi32>) -> tensor<1x12x1x1x1xf32>
    %2 = "tfl.broadcast_to"(%1, %0) : (tensor<1x12x1x1x1xf32>, tensor<5xi64>) -> tensor<1x12x32x1x32xf32>
    func.return %2 : tensor<1x12x32x1x32xf32>
  }

  // CHECK-LABEL: reduce_mul_rank
  func.func @reduce_mul_rank(%arg0: tensor<1x25x64x128xf32>, %arg1: tensor<1x25xf32>) -> tensor<1x25x64x1x128xf32> {
    %cst_lhs = "tfl.pseudo_const"() {value = dense<[1, 25, 64, 1, 128]> : tensor<5xi32>} : () -> tensor<5xi32>
    %cst_rhs = "tfl.pseudo_const"() {value = dense<[1, 25, 1, 1, 1]> : tensor<5xi32>} : () -> tensor<5xi32>
    // CHECK-DAG: %[[OUT_CST:.*]] = "tfl.pseudo_const"() <{value = dense<[1, 25, 64, 1, 128]> : tensor<5xi32>}>
    // CHECK-DAG: %[[RHS_CST:.*]] = "tfl.pseudo_const"() <{value = dense<[25, 1, 1, 1]> : tensor<4xi32>}>
    // CHECK-DAG: %[[LHS_CST:.*]] = "tfl.pseudo_const"() <{value = dense<[25, 64, 1, 128]> : tensor<4xi32>}>
    // CHECK: %[[RESHAPE_LHS:.*]] = "tfl.reshape"(%arg0, %[[LHS_CST]]) : (tensor<1x25x64x128xf32>, tensor<4xi32>) -> tensor<25x64x1x128xf32>
    // CHECK: %[[RESHAPE_RHS:.*]] = "tfl.reshape"(%arg1, %[[RHS_CST]]) : (tensor<1x25xf32>, tensor<4xi32>) -> tensor<25x1x1x1xf32>
    // CHECK: %[[MUL:.*]] = tfl.mul(%[[RESHAPE_LHS]], %[[RESHAPE_RHS]])
    // CHECK: %[[RET:.*]] = "tfl.reshape"(%[[MUL]], %[[OUT_CST]])
    // CHECK: return %[[RET]]

    %0 = "tfl.reshape"(%arg0, %cst_lhs) : (tensor<1x25x64x128xf32>, tensor<5xi32>) -> tensor<1x25x64x1x128xf32>
    %1 = "tfl.reshape"(%arg1, %cst_rhs) : (tensor<1x25xf32>, tensor<5xi32>) -> tensor<1x25x1x1x1xf32>
    %2 = tfl.mul(%0, %1) {fused_activation_function = "NONE"} : (tensor<1x25x64x1x128xf32>, tensor<1x25x1x1x1xf32>) -> tensor<1x25x64x1x128xf32>
    func.return %2 : tensor<1x25x64x1x128xf32>
  }

  // CHECK-LABEL: @reduce_sum_rank
  func.func @reduce_sum_rank(%arg0: tensor<25x64x1x128xf32>) -> tensor<1x25x1x1x1xf32> {
    // CHECK-NOT: tfl.reshape
    // CHECK: %[[AXES:.*]] = "tfl.pseudo_const"() <{value = dense<[1, 3]> : tensor<2xi32>}> : () -> tensor<2xi32>
    // CHECK: %[[SUM:.*]] = "tfl.sum"(%arg0, %[[AXES]]) <{keep_dims = true}> : (tensor<25x64x1x128xf32>, tensor<2xi32>) -> tensor<25x1x1x1xf32>
    // CHECK: %[[RESHAPE:.*]] = "tfl.reshape"(%[[SUM]], %{{.*}}) : (tensor<25x1x1x1xf32>, tensor<5xi32>) -> tensor<1x25x1x1x1xf32>
    // CHECK: return %[[RESHAPE]]
    %cst_axes = "tfl.pseudo_const"() {value = dense<[2, 4]> : tensor<2xi32>} : () -> tensor<2xi32>
    %cst_shape = "tfl.pseudo_const"() {value = dense<[1, 25, 64, 1, 128]> : tensor<5xi32>} : () -> tensor<5xi32>
    %0 = "tfl.reshape"(%arg0, %cst_shape) : (tensor<25x64x1x128xf32>, tensor<5xi32>) -> tensor<1x25x64x1x128xf32>
    %1 = "tfl.sum"(%0, %cst_axes) {keep_dims = true} : (tensor<1x25x64x1x128xf32>, tensor<2xi32>) -> tensor<1x25x1x1x1xf32>
    func.return %1 : tensor<1x25x1x1x1xf32>
  }

  // Without keep_dims the output has one dimension fewer than the input; the
  // leading unit dimension is still squeezed and the axis shifted.
  // CHECK-LABEL: @reduce_sum_rank_no_keep_dims
  func.func @reduce_sum_rank_no_keep_dims(%arg0: tensor<25x64x1x128xf32>) -> tensor<1x25x64x1xf32> {
    // CHECK-NOT: tfl.reshape
    // CHECK: %[[AXES:.*]] = "tfl.pseudo_const"() <{value = dense<3> : tensor<1xi32>}> : () -> tensor<1xi32>
    // CHECK: %[[SUM:.*]] = "tfl.sum"(%arg0, %[[AXES]]) <{keep_dims = false}> : (tensor<25x64x1x128xf32>, tensor<1xi32>) -> tensor<25x64x1xf32>
    // CHECK: %[[RESHAPE:.*]] = "tfl.reshape"(%[[SUM]], %{{.*}}) : (tensor<25x64x1xf32>, tensor<4xi32>) -> tensor<1x25x64x1xf32>
    // CHECK: return %[[RESHAPE]]
    %cst_axes = "tfl.pseudo_const"() {value = dense<[4]> : tensor<1xi32>} : () -> tensor<1xi32>
    %cst_shape = "tfl.pseudo_const"() {value = dense<[1, 25, 64, 1, 128]> : tensor<5xi32>} : () -> tensor<5xi32>
    %0 = "tfl.reshape"(%arg0, %cst_shape) : (tensor<25x64x1x128xf32>, tensor<5xi32>) -> tensor<1x25x64x1x128xf32>
    %1 = "tfl.sum"(%0, %cst_axes) {keep_dims = false} : (tensor<1x25x64x1x128xf32>, tensor<1xi32>) -> tensor<1x25x64x1xf32>
    func.return %1 : tensor<1x25x64x1xf32>
  }

  // A reduced unit dimension cannot be squeezed without keep_dims (it is gone
  // from the output); the other leading unit dimension is.
  // CHECK-LABEL: @reduce_mean_rank_no_keep_dims_reduced_unit_dim
  func.func @reduce_mean_rank_no_keep_dims_reduced_unit_dim(%arg0: tensor<1x25x64x128xf32>) -> tensor<1x25x64x128xf32> {
    // CHECK-NOT: tfl.reshape
    // CHECK: %[[AXES:.*]] = "tfl.pseudo_const"() <{value = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
    // CHECK: %[[MEAN:.*]] = "tfl.mean"(%arg0, %[[AXES]]) <{keep_dims = false}> : (tensor<1x25x64x128xf32>, tensor<1xi32>) -> tensor<25x64x128xf32>
    // CHECK: %[[RESHAPE:.*]] = "tfl.reshape"(%[[MEAN]], %{{.*}}) : (tensor<25x64x128xf32>, tensor<4xi32>) -> tensor<1x25x64x128xf32>
    // CHECK: return %[[RESHAPE]]
    %cst_axes = "tfl.pseudo_const"() {value = dense<[1]> : tensor<1xi32>} : () -> tensor<1xi32>
    %cst_shape = "tfl.pseudo_const"() {value = dense<[1, 1, 25, 64, 128]> : tensor<5xi32>} : () -> tensor<5xi32>
    %0 = "tfl.reshape"(%arg0, %cst_shape) : (tensor<1x25x64x128xf32>, tensor<5xi32>) -> tensor<1x1x25x64x128xf32>
    %1 = "tfl.mean"(%0, %cst_axes) {keep_dims = false} : (tensor<1x1x25x64x128xf32>, tensor<1xi32>) -> tensor<1x25x64x128xf32>
    func.return %1 : tensor<1x25x64x128xf32>
  }

  // CHECK-LABEL: @reduce_cumsum_rank
  func.func @reduce_cumsum_rank(%arg0: tensor<25x1x1x1xf32>) -> tensor<1x25x1x1x1xf32> {
    // CHECK-NOT: tfl.reshape
    // CHECK: %[[AXIS:.*]] = "tfl.pseudo_const"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    // CHECK: %[[CUMSUM:.*]] = "tfl.cumsum"(%arg0, %[[AXIS]]) <{exclusive = false, reverse = false}> : (tensor<25x1x1x1xf32>, tensor<i32>) -> tensor<25x1x1x1xf32>
    // CHECK: %[[RESHAPE:.*]] = "tfl.reshape"(%[[CUMSUM]], %{{.*}}) : (tensor<25x1x1x1xf32>, tensor<5xi32>) -> tensor<1x25x1x1x1xf32>
    // CHECK: return %[[RESHAPE]]
    %cst_axis = "tfl.pseudo_const"() {value = dense<1> : tensor<i32>} : () -> tensor<i32>
    %cst_shape = "tfl.pseudo_const"() {value = dense<[1, 25, 1, 1, 1]> : tensor<5xi32>} : () -> tensor<5xi32>
    %0 = "tfl.reshape"(%arg0, %cst_shape) : (tensor<25x1x1x1xf32>, tensor<5xi32>) -> tensor<1x25x1x1x1xf32>
    %1 = "tfl.cumsum"(%0, %cst_axis) {exclusive = false, reverse = false} : (tensor<1x25x1x1x1xf32>, tensor<i32>) -> tensor<1x25x1x1x1xf32>
    func.return %1 : tensor<1x25x1x1x1xf32>
  }

  // CHECK-LABEL: @reduce_maximum_rank
  func.func @reduce_maximum_rank(%arg0: tensor<1x25x1x1x1xf32>, %arg1: tensor<f32>) -> tensor<1x25x1x1x1xf32> {
    // CHECK-DAG: %[[OUT_CST:.*]] = "tfl.pseudo_const"() <{value = dense<[1, 25, 1, 1, 1]> : tensor<5xi32>}> : () -> tensor<5xi32>
    // CHECK-DAG: %[[CST:.*]] = "tfl.pseudo_const"() <{value = dense<[25, 1, 1, 1]> : tensor<4xi32>}> : () -> tensor<4xi32>
    // CHECK: %[[LHS:.*]] = "tfl.reshape"(%arg0, %[[CST]]) : (tensor<1x25x1x1x1xf32>, tensor<4xi32>) -> tensor<25x1x1x1xf32>
    // CHECK: %[[OP:.*]] = "tfl.maximum"(%[[LHS]], %arg1) : (tensor<25x1x1x1xf32>, tensor<f32>) -> tensor<25x1x1x1xf32>
    // CHECK: %[[RES:.*]] = "tfl.reshape"(%[[OP]], %[[OUT_CST]]) : (tensor<25x1x1x1xf32>, tensor<5xi32>) -> tensor<1x25x1x1x1xf32>
    // CHECK: return %[[RES]]
    %0 = "tfl.maximum"(%arg0, %arg1) : (tensor<1x25x1x1x1xf32>, tensor<f32>) -> tensor<1x25x1x1x1xf32>
    func.return %0 : tensor<1x25x1x1x1xf32>
  }
 
  // CHECK-LABEL: @reduce_minimum_rank
  func.func @reduce_minimum_rank(%arg0: tensor<1x25x1x1x1xf32>, %arg1: tensor<1x1x1x1x1xf32>) -> tensor<1x25x1x1x1xf32> {
    // CHECK-DAG: %[[OUT_CST:.*]] = "tfl.pseudo_const"() <{value = dense<[1, 25, 1, 1, 1]> : tensor<5xi32>}> : () -> tensor<5xi32>
    // CHECK-DAG: %[[RHS_CST:.*]] = "tfl.pseudo_const"() <{value = dense<1> : tensor<4xi32>}> : () -> tensor<4xi32>
    // CHECK-DAG: %[[LHS_CST:.*]] = "tfl.pseudo_const"() <{value = dense<[25, 1, 1, 1]> : tensor<4xi32>}> : () -> tensor<4xi32>
    // CHECK: %[[LHS:.*]] = "tfl.reshape"(%arg0, %[[LHS_CST]]) : (tensor<1x25x1x1x1xf32>, tensor<4xi32>) -> tensor<25x1x1x1xf32>
    // CHECK: %[[RHS:.*]] = "tfl.reshape"(%arg1, %[[RHS_CST]]) : (tensor<1x1x1x1x1xf32>, tensor<4xi32>) -> tensor<1x1x1x1xf32>
    // CHECK: %[[OP:.*]] = "tfl.minimum"(%[[LHS]], %[[RHS]]) : (tensor<25x1x1x1xf32>, tensor<1x1x1x1xf32>) -> tensor<25x1x1x1xf32>
    // CHECK: %[[RES:.*]] = "tfl.reshape"(%[[OP]], %[[OUT_CST]]) : (tensor<25x1x1x1xf32>, tensor<5xi32>) -> tensor<1x25x1x1x1xf32>
    // CHECK: return %[[RES]]
    %0 = "tfl.minimum"(%arg0, %arg1) : (tensor<1x25x1x1x1xf32>, tensor<1x1x1x1x1xf32>) -> tensor<1x25x1x1x1xf32>
    func.return %0 : tensor<1x25x1x1x1xf32>
  }

  // CHECK-LABEL: lift_reshape_through_slice
  func.func @lift_reshape_through_slice(%arg0: tensor<1x1x1x128x128xf32>) -> tensor<1x1x64x128xf32> {
    %cst_s = "tfl.pseudo_const"() {value = dense<[0, 0, 0, 0, 0]> : tensor<5xi32>} : () -> tensor<5xi32>
    %cst_0 = "tfl.pseudo_const"() {value = dense<[1, 1, 1, 64, 128]> : tensor<5xi32>} : () -> tensor<5xi32>
    %cst_1 = "tfl.pseudo_const"() {value = dense<[1, 1, 64, 128]> : tensor<4xi32>} : () -> tensor<4xi32>

    // CHECK: "tfl.reshape"
    // CHECK-SAME: (tensor<1x1x1x128x128xf32>, tensor<4xi32>) -> tensor<1x1x128x128xf32>
    // CHECK: "tfl.slice"
    // CHECK-SAME: (tensor<1x1x128x128xf32>, tensor<4xi32>, tensor<4xi32>) -> tensor<1x1x64x128xf32>
    %0 = "tfl.slice"(%arg0, %cst_s, %cst_0) : (tensor<1x1x1x128x128xf32>, tensor<5xi32>, tensor<5xi32>) -> tensor<1x1x1x64x128xf32>
    %1 = "tfl.reshape"(%0, %cst_1) : (tensor<1x1x1x64x128xf32>, tensor<4xi32>) -> tensor<1x1x64x128xf32>

    func.return %1 : tensor<1x1x64x128xf32>
  }

  // CHECK-LABEL: @reduce_slice_rank
  func.func @reduce_slice_rank(%arg0: tensor<1x25x1x1x1xf32>) -> tensor<1x1x1x1x1xf32> {
    // CHECK-DAG: %[[OUT_CST:.*]] = "tfl.pseudo_const"() <{value = dense<1> : tensor<5xi32>}> : () -> tensor<5xi32>
    // CHECK-DAG: %[[BEGIN_CST:.*]] = "tfl.pseudo_const"() <{value = dense<[23, 0, 0, 0]> : tensor<4xi32>}> : () -> tensor<4xi32>
    // CHECK-DAG: %[[SIZE_CST:.*]] = "tfl.pseudo_const"() <{value = dense<1> : tensor<4xi32>}> : () -> tensor<4xi32>
    // CHECK-DAG: %[[IN_RESHAPE_CST:.*]] = "tfl.pseudo_const"() <{value = dense<[25, 1, 1, 1]> : tensor<4xi32>}> : () -> tensor<4xi32>
    // CHECK: %[[IN_RESHAPE:.*]] = "tfl.reshape"(%arg0, %[[IN_RESHAPE_CST]]) : (tensor<1x25x1x1x1xf32>, tensor<4xi32>) -> tensor<25x1x1x1xf32>
    // CHECK: %[[SLICE:.*]] = "tfl.slice"(%[[IN_RESHAPE]], %[[BEGIN_CST]], %[[SIZE_CST]]) : (tensor<25x1x1x1xf32>, tensor<4xi32>, tensor<4xi32>) -> tensor<1x1x1x1xf32>
    // CHECK: %[[OUT_RESHAPE:.*]] = "tfl.reshape"(%[[SLICE]], %[[OUT_CST]]) : (tensor<1x1x1x1xf32>, tensor<5xi32>) -> tensor<1x1x1x1x1xf32>
    // CHECK: return %[[OUT_RESHAPE]]
    %begin = "tfl.pseudo_const"() <{value = dense<[0, 23, 0, 0, 0]> : tensor<5xi32>}> : () -> tensor<5xi32>
    %size = "tfl.pseudo_const"() <{value = dense<1> : tensor<5xi32>}> : () -> tensor<5xi32>
    %0 = "tfl.slice"(%arg0, %begin, %size) : (tensor<1x25x1x1x1xf32>, tensor<5xi32>, tensor<5xi32>) -> tensor<1x1x1x1x1xf32>
    func.return %0 : tensor<1x1x1x1x1xf32>
  }

  // `begin` and `size` may also be i64 constants.
  // CHECK-LABEL: @reduce_slice_rank_i64
  func.func @reduce_slice_rank_i64(%arg0: tensor<1x25x1x1x1xf32>) -> tensor<1x1x1x1x1xf32> {
    // CHECK-DAG: %[[BEGIN_CST:.*]] = "tfl.pseudo_const"() <{value = dense<[23, 0, 0, 0]> : tensor<4xi64>}> : () -> tensor<4xi64>
    // CHECK-DAG: %[[SIZE_CST:.*]] = "tfl.pseudo_const"() <{value = dense<1> : tensor<4xi64>}> : () -> tensor<4xi64>
    // CHECK: %[[IN_RESHAPE:.*]] = "tfl.reshape"(%arg0, %{{.*}}) : (tensor<1x25x1x1x1xf32>, tensor<4xi32>) -> tensor<25x1x1x1xf32>
    // CHECK: %[[SLICE:.*]] = "tfl.slice"(%[[IN_RESHAPE]], %[[BEGIN_CST]], %[[SIZE_CST]]) : (tensor<25x1x1x1xf32>, tensor<4xi64>, tensor<4xi64>) -> tensor<1x1x1x1xf32>
    // CHECK: %[[OUT_RESHAPE:.*]] = "tfl.reshape"(%[[SLICE]], %{{.*}}) : (tensor<1x1x1x1xf32>, tensor<5xi32>) -> tensor<1x1x1x1x1xf32>
    // CHECK: return %[[OUT_RESHAPE]]
    %begin = "tfl.pseudo_const"() <{value = dense<[0, 23, 0, 0, 0]> : tensor<5xi64>}> : () -> tensor<5xi64>
    %size = "tfl.pseudo_const"() <{value = dense<1> : tensor<5xi64>}> : () -> tensor<5xi64>
    %0 = "tfl.slice"(%arg0, %begin, %size) : (tensor<1x25x1x1x1xf32>, tensor<5xi64>, tensor<5xi64>) -> tensor<1x1x1x1x1xf32>
    func.return %0 : tensor<1x1x1x1x1xf32>
  }

  func.func @repro(%arg0: tensor<2x1x12x8x48xf32>, %arg1: tensor<2x1x12x8x48xf32>) -> tensor<2x24x8x48xf32> {
    // CHECK-LABEL: func.func @repro
    // CHECK: %[[CST:.*]] = "tfl.pseudo_const"() <{value = dense<[2, 12, 8, 48]>
    // CHECK: %[[R1:.*]] = "tfl.reshape"(%arg0, %[[CST]])
    // CHECK: %[[R2:.*]] = "tfl.reshape"(%arg1, %[[CST]])
    // CHECK: %[[CONCAT:.*]] = "tfl.concatenation"(%[[R1]], %[[R2]]) <{axis = 1 : i32
    // CHECK: return %[[CONCAT]]
    %axis_size = "tfl.pseudo_const"() <{value = dense<[2, 24, 8, 48]> : tensor<4xi32>}> : () -> tensor<4xi32>
    %0 = "tfl.concatenation"(%arg0, %arg1) <{axis = 1 : i32, fused_activation_function = "NONE"}> : (tensor<2x1x12x8x48xf32>, tensor<2x1x12x8x48xf32>) -> tensor<2x2x12x8x48xf32>
    %1 = "tfl.reshape"(%0, %axis_size) : (tensor<2x2x12x8x48xf32>, tensor<4xi32>) -> tensor<2x24x8x48xf32>
    func.return %1 : tensor<2x24x8x48xf32>
  }

  func.func @repro_pad(%arg0: tensor<1x8x2x12x13xf32>) -> tensor<1x8x2x12x25xf32> {
    // CHECK-LABEL: func.func @repro_pad
    // CHECK: %[[R_IN:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x8x2x12x13xf32>, tensor<4xi32>) -> tensor<8x2x12x13xf32>
    // CHECK: %[[PAD:.*]] = "tfl.pad"(%[[R_IN]], {{.*}}) : (tensor<8x2x12x13xf32>, tensor<4x2xi32>) -> tensor<8x2x12x25xf32>
    // CHECK: %[[R_OUT:.*]] = "tfl.reshape"(%[[PAD]], {{.*}}) : (tensor<8x2x12x25xf32>, tensor<5xi32>) -> tensor<1x8x2x12x25xf32>
    %paddings = "tfl.pseudo_const"() <{value = dense<[[0, 0], [0, 0], [0, 0], [0, 0], [0, 12]]> : tensor<5x2xi32>}> : () -> tensor<5x2xi32>
    %0 = "tfl.pad"(%arg0, %paddings) : (tensor<1x8x2x12x13xf32>, tensor<5x2xi32>) -> tensor<1x8x2x12x25xf32>
    func.return %0 : tensor<1x8x2x12x25xf32>
  }

  func.func @repro_select(%arg0: tensor<1x1x2x12x24xi1>, %arg1: tensor<f32>, %arg2: tensor<1x8x2x12x24xf32>) -> tensor<1x8x2x12x24xf32> {
    // CHECK-LABEL: func.func @repro_select
    // CHECK: %[[R_COND:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x1x2x12x24xi1>, tensor<4xi32>) -> tensor<1x2x12x24xi1>
    // CHECK: %[[R_FALSE:.*]] = "tfl.reshape"(%arg2, {{.*}}) : (tensor<1x8x2x12x24xf32>, tensor<4xi32>) -> tensor<8x2x12x24xf32>
    // CHECK: %[[SELECT:.*]] = "tfl.select_v2"(%[[R_COND]], %arg1, %[[R_FALSE]])
    // CHECK: %[[R_OUT:.*]] = "tfl.reshape"(%[[SELECT]], {{.*}})
    // CHECK: return %[[R_OUT]]
    %0 = "tfl.select_v2"(%arg0, %arg1, %arg2) : (tensor<1x1x2x12x24xi1>, tensor<f32>, tensor<1x8x2x12x24xf32>) -> tensor<1x8x2x12x24xf32>
    func.return %0 : tensor<1x8x2x12x24xf32>
  }

  func.func @repro_softmax(%arg0: tensor<1x8x2x12x24xf32>) -> tensor<1x8x2x12x24xf32> {
    // CHECK-LABEL: func.func @repro_softmax
    // CHECK: %[[R_IN:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x8x2x12x24xf32>, tensor<4xi32>) -> tensor<8x2x12x24xf32>
    // CHECK: %[[SOFTMAX:.*]] = "tfl.softmax"(%[[R_IN]])
    // CHECK: %[[R_OUT:.*]] = "tfl.reshape"(%[[SOFTMAX]], {{.*}})
    // CHECK: return %[[R_OUT]]
    %0 = "tfl.softmax"(%arg0) <{beta = 1.0 : f32}> : (tensor<1x8x2x12x24xf32>) -> tensor<1x8x2x12x24xf32>
    func.return %0 : tensor<1x8x2x12x24xf32>
  }

  // CHECK-LABEL: reduce_slice_rank_generalized
  func.func @reduce_slice_rank_generalized(%arg0: tensor<4x1x12x8x48xf32>) -> tensor<2x1x12x8x48xf32> {
    %cst_39 = arith.constant dense<0> : tensor<5xi32>
    %cst_40 = arith.constant dense<[2, 1, 12, 8, 48]> : tensor<5xi32>
    // CHECK-DAG: %[[RES_SHAPE:.*]] = "tfl.pseudo_const"() <{value = dense<[2, 1, 12, 8, 48]> : tensor<5xi32>}>
    // CHECK-DAG: %[[BEGIN:.*]] = "tfl.pseudo_const"() <{value = dense<0> : tensor<4xi32>}>
    // CHECK-DAG: %[[SIZE:.*]] = "tfl.pseudo_const"() <{value = dense<[2, 12, 8, 48]> : tensor<4xi32>}>
    // CHECK-DAG: %[[NEW_IN_SHAPE:.*]] = "tfl.pseudo_const"() <{value = dense<[4, 12, 8, 48]> : tensor<4xi32>}>
    // CHECK: %[[RESHAPE_IN:.*]] = "tfl.reshape"(%arg0, %[[NEW_IN_SHAPE]]) : (tensor<4x1x12x8x48xf32>, tensor<4xi32>) -> tensor<4x12x8x48xf32>
    // CHECK: %[[SLICE:.*]] = "tfl.slice"(%[[RESHAPE_IN]], %[[BEGIN]], %[[SIZE]]) : (tensor<4x12x8x48xf32>, tensor<4xi32>, tensor<4xi32>) -> tensor<2x12x8x48xf32>
    // CHECK: %[[RESHAPE_OUT:.*]] = "tfl.reshape"(%[[SLICE]], %[[RES_SHAPE]]) : (tensor<2x12x8x48xf32>, tensor<5xi32>) -> tensor<2x1x12x8x48xf32>
    // CHECK: return %[[RESHAPE_OUT]]
    %0 = "tfl.slice"(%arg0, %cst_39, %cst_40) : (tensor<4x1x12x8x48xf32>, tensor<5xi32>, tensor<5xi32>) -> tensor<2x1x12x8x48xf32>
    func.return %0 : tensor<2x1x12x8x48xf32>
  }

  // CHECK-LABEL: dequantize_rank_reduction
  func.func @dequantize_rank_reduction(%arg0: tensor<1x8x17x128x24x!quant.uniform<i8:f32, 0.13367551565170288>>) -> tensor<1x8x17x128x24xf32> {
    // CHECK-DAG: %[[CST_OUT:.*]] = "tfl.pseudo_const"() <{value = dense<[1, 8, 17, 128, 24]> : tensor<5xi32>}>
    // CHECK-DAG: %[[CST_IN:.*]] = "tfl.pseudo_const"() <{value = dense<[8, 17, 128, 24]> : tensor<4xi32>}>
    // CHECK: %[[RESHAPE_IN:.*]] = "tfl.reshape"(%arg0, %[[CST_IN]])
    // CHECK: %[[DEQUANT:.*]] = "tfl.dequantize"(%[[RESHAPE_IN]])
    // CHECK: %[[RESHAPE_OUT:.*]] = "tfl.reshape"(%[[DEQUANT]], %[[CST_OUT]])
    // CHECK: return %[[RESHAPE_OUT]]
    %0 = "tfl.dequantize"(%arg0) : (tensor<1x8x17x128x24x!quant.uniform<i8:f32, 0.13367551565170288>>) -> tensor<1x8x17x128x24xf32>
    func.return %0 : tensor<1x8x17x128x24xf32>
  }

  // Do not lift reshape through concatenation when the concat axis is merged
  // with an outer non-unit dimension (interleave pattern).
  // CHECK-LABEL: func.func @lift_reshape_through_concat_interleave_no_rewrite
  func.func @lift_reshape_through_concat_interleave_no_rewrite(%a: tensor<1x14x14x32x1xf32>, %b: tensor<1x14x14x32x1xf32>) -> tensor<1x14x14x64xf32> {
    // CHECK: %[[R_A:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x14x14x32x1xf32>, tensor<4xi32>) -> tensor<14x14x32x1xf32>
    // CHECK: %[[R_B:.*]] = "tfl.reshape"(%arg1, {{.*}}) : (tensor<1x14x14x32x1xf32>, tensor<4xi32>) -> tensor<14x14x32x1xf32>
    // CHECK: %[[CONCAT:.*]] = "tfl.concatenation"(%[[R_A]], %[[R_B]]) <{axis = 3 : i32, fused_activation_function = "NONE"}> : (tensor<14x14x32x1xf32>, tensor<14x14x32x1xf32>) -> tensor<14x14x32x2xf32>
    // CHECK: %[[OUT:.*]] = "tfl.reshape"(%[[CONCAT]], {{.*}}) : (tensor<14x14x32x2xf32>, tensor<4xi32>) -> tensor<1x14x14x64xf32>
    // CHECK: return %[[OUT]]
    %0 = "tfl.concatenation"(%a, %b) {axis = 4 : i32, fused_activation_function = "NONE"} : (tensor<1x14x14x32x1xf32>, tensor<1x14x14x32x1xf32>) -> tensor<1x14x14x32x2xf32>
    %cst = arith.constant dense<[1, 14, 14, 64]> : tensor<4xi32>
    %1 = "tfl.reshape"(%0, %cst) : (tensor<1x14x14x32x2xf32>, tensor<4xi32>) -> tensor<1x14x14x64xf32>
    func.return %1 : tensor<1x14x14x64xf32>
  }

  // A fully_connected over a rank-6 input (Swin window partition) runs in 2-D.
  // The partition reshape before it and the window-reverse reshape after it
  // fold with the new ones, so no rank-6 tensor is left anywhere.
  // CHECK-LABEL: func.func @reduce_fully_connected_rank
  // CHECK-NOT: tensor<1x2x2x3x3x24xf32>
  func.func @reduce_fully_connected_rank(%arg0: tensor<4x9x3x8xf32>, %w: tensor<24x24xf32>, %b: tensor<24xf32>) -> tensor<1x6x6x24xf32> {
    // CHECK-DAG: %[[IN_SHAPE:.*]] = "tfl.pseudo_const"() <{value = dense<[36, 24]> : tensor<2xi32>}>
    // CHECK-DAG: %[[OUT_SHAPE:.*]] = arith.constant dense<[1, 6, 6, 24]> : tensor<4xi32>
    // CHECK-NOT: tensor<1x2x2x3x3x24xf32>
    // CHECK: %[[FLAT:.*]] = "tfl.reshape"(%arg0, %[[IN_SHAPE]]) : (tensor<4x9x3x8xf32>, tensor<2xi32>) -> tensor<36x24xf32>
    // CHECK-NEXT: %[[FC:.*]] = "tfl.fully_connected"(%[[FLAT]], %arg1, %arg2) <{fused_activation_function = "NONE", keep_num_dims = true, weights_format = "DEFAULT"}> : (tensor<36x24xf32>, tensor<24x24xf32>, tensor<24xf32>) -> tensor<36x24xf32>
    // CHECK-NEXT: %[[OUT:.*]] = "tfl.reshape"(%[[FC]], %[[OUT_SHAPE]]) : (tensor<36x24xf32>, tensor<4xi32>) -> tensor<1x6x6x24xf32>
    // CHECK-NEXT: return %[[OUT]]
    %cst = arith.constant dense<[1, 2, 2, 3, 3, 24]> : tensor<6xi32>
    %cst_1 = arith.constant dense<[1, 6, 6, 24]> : tensor<4xi32>
    %0 = "tfl.reshape"(%arg0, %cst) : (tensor<4x9x3x8xf32>, tensor<6xi32>) -> tensor<1x2x2x3x3x24xf32>
    %1 = "tfl.fully_connected"(%0, %w, %b) {fused_activation_function = "NONE", keep_num_dims = true, weights_format = "DEFAULT"} : (tensor<1x2x2x3x3x24xf32>, tensor<24x24xf32>, tensor<24xf32>) -> tensor<1x2x2x3x3x24xf32>
    %2 = "tfl.reshape"(%1, %cst_1) : (tensor<1x2x2x3x3x24xf32>, tensor<4xi32>) -> tensor<1x6x6x24xf32>
    func.return %2 : tensor<1x6x6x24xf32>
  }

  // Without keep_num_dims the result is already 2-D; only the input is
  // flattened.
  // CHECK-LABEL: func.func @reduce_fully_connected_rank_no_keep_dims
  func.func @reduce_fully_connected_rank_no_keep_dims(%arg0: tensor<1x2x2x3x3x24xf32>, %w: tensor<16x24xf32>) -> tensor<36x16xf32> {
    // CHECK: %[[FLAT:.*]] = "tfl.reshape"(%arg0, %{{.*}}) : (tensor<1x2x2x3x3x24xf32>, tensor<2xi32>) -> tensor<36x24xf32>
    // CHECK: %[[FC:.*]] = "tfl.fully_connected"(%[[FLAT]], %arg1, %[[NONE:.*]]) <{fused_activation_function = "NONE", keep_num_dims = false, weights_format = "DEFAULT"}> : (tensor<36x24xf32>, tensor<16x24xf32>, none) -> tensor<36x16xf32>
    // CHECK: return %[[FC]]
    %none = "tfl.no_value"() {value} : () -> none
    %0 = "tfl.fully_connected"(%arg0, %w, %none) {fused_activation_function = "NONE", keep_num_dims = false, weights_format = "DEFAULT"} : (tensor<1x2x2x3x3x24xf32>, tensor<16x24xf32>, none) -> tensor<36x16xf32>
    func.return %0 : tensor<36x16xf32>
  }

  // Without keep_num_dims the filter's K may span several trailing input
  // dimensions (here 2x2x3x8 = 96): the flattened input is [M, K] from the
  // filter, not [.., last dim].
  // CHECK-LABEL: func.func @reduce_fully_connected_rank_k_spans_dims
  func.func @reduce_fully_connected_rank_k_spans_dims(%arg0: tensor<2x1x2x2x3x8xf32>, %w: tensor<16x96xf32>) -> tensor<2x16xf32> {
    // CHECK: %[[FLAT:.*]] = "tfl.reshape"(%arg0, %{{.*}}) : (tensor<2x1x2x2x3x8xf32>, tensor<2xi32>) -> tensor<2x96xf32>
    // CHECK: %[[FC:.*]] = "tfl.fully_connected"(%[[FLAT]], %arg1, %{{.*}}) <{fused_activation_function = "NONE", keep_num_dims = false, weights_format = "DEFAULT"}> : (tensor<2x96xf32>, tensor<16x96xf32>, none) -> tensor<2x16xf32>
    // CHECK: return %[[FC]]
    %none = "tfl.no_value"() {value} : () -> none
    %0 = "tfl.fully_connected"(%arg0, %w, %none) {fused_activation_function = "NONE", keep_num_dims = false, weights_format = "DEFAULT"} : (tensor<2x1x2x2x3x8xf32>, tensor<16x96xf32>, none) -> tensor<2x16xf32>
    func.return %0 : tensor<2x16xf32>
  }

  // Rank-4 inputs are within the delegate limit and are left alone.
  // CHECK-LABEL: func.func @fully_connected_rank4_unchanged
  func.func @fully_connected_rank4_unchanged(%arg0: tensor<1x7x7x24xf32>, %w: tensor<24x24xf32>, %b: tensor<24xf32>) -> tensor<1x7x7x24xf32> {
    // CHECK-NOT: tfl.reshape
    // CHECK: "tfl.fully_connected"(%arg0, %arg1, %arg2)
    %0 = "tfl.fully_connected"(%arg0, %w, %b) {fused_activation_function = "NONE", keep_num_dims = true, weights_format = "DEFAULT"} : (tensor<1x7x7x24xf32>, tensor<24x24xf32>, tensor<24xf32>) -> tensor<1x7x7x24xf32>
    func.return %0 : tensor<1x7x7x24xf32>
  }

  // The pass reads every dimension and writes shapes back as constants, so a
  // function with an unranked tensor or a dynamic dimension anywhere is left
  // alone as a whole (and must not crash the pass).
  // CHECK-LABEL: func.func @unranked_unary_no_rewrite
  func.func @unranked_unary_no_rewrite(%arg0: tensor<*xf32>) -> tensor<*xf32> {
    // CHECK: %[[ABS:.*]] = "tfl.abs"(%arg0) : (tensor<*xf32>) -> tensor<*xf32>
    // CHECK-NEXT: return %[[ABS]]
    %0 = "tfl.abs"(%arg0) : (tensor<*xf32>) -> tensor<*xf32>
    func.return %0 : tensor<*xf32>
  }

  // CHECK-LABEL: func.func @unranked_binary_no_rewrite
  func.func @unranked_binary_no_rewrite(%arg0: tensor<*xf32>, %arg1: tensor<1x1x2x3x4xf32>) -> tensor<*xf32> {
    // CHECK: %[[ADD:.*]] = tfl.add(%arg0, %arg1) {{.*}} -> tensor<*xf32>
    // CHECK-NEXT: return %[[ADD]]
    %0 = "tfl.add"(%arg0, %arg1) {fused_activation_function = "NONE"} : (tensor<*xf32>, tensor<1x1x2x3x4xf32>) -> tensor<*xf32>
    func.return %0 : tensor<*xf32>
  }

  // CHECK-LABEL: func.func @dynamic_dim_unary_no_rewrite
  func.func @dynamic_dim_unary_no_rewrite(%arg0: tensor<1x1x?x3x4xf32>) -> tensor<1x1x?x3x4xf32> {
    // CHECK: %[[ABS:.*]] = "tfl.abs"(%arg0) : (tensor<1x1x?x3x4xf32>) -> tensor<1x1x?x3x4xf32>
    // CHECK-NEXT: return %[[ABS]]
    %0 = "tfl.abs"(%arg0) : (tensor<1x1x?x3x4xf32>) -> tensor<1x1x?x3x4xf32>
    func.return %0 : tensor<1x1x?x3x4xf32>
  }

  // CHECK-LABEL: func.func @dynamic_dim_binary_no_rewrite
  func.func @dynamic_dim_binary_no_rewrite(%arg0: tensor<?x1x2x3x4xf32>, %arg1: tensor<?x1x2x3x4xf32>) -> tensor<?x1x2x3x4xf32> {
    // CHECK: %[[ADD:.*]] = tfl.add %arg0, %arg1 {{.*}} : tensor<?x1x2x3x4xf32>
    // CHECK-NEXT: return %[[ADD]]
    %0 = "tfl.add"(%arg0, %arg1) {fused_activation_function = "NONE"} : (tensor<?x1x2x3x4xf32>, tensor<?x1x2x3x4xf32>) -> tensor<?x1x2x3x4xf32>
    func.return %0 : tensor<?x1x2x3x4xf32>
  }

  // CHECK-LABEL: func.func @unranked_reshape_of_unary_no_rewrite
  func.func @unranked_reshape_of_unary_no_rewrite(%arg0: tensor<*xf32>) -> tensor<25xf32> {
    // CHECK: %[[ABS:.*]] = "tfl.abs"(%arg0)
    // CHECK: %[[RESHAPE:.*]] = "tfl.reshape"(%[[ABS]], %{{.*}})
    // CHECK-NEXT: return %[[RESHAPE]]
    %cst = "tfl.pseudo_const"() {value = dense<[25]> : tensor<1xi32>} : () -> tensor<1xi32>
    %0 = "tfl.abs"(%arg0) : (tensor<*xf32>) -> tensor<*xf32>
    %1 = "tfl.reshape"(%0, %cst) : (tensor<*xf32>, tensor<1xi32>) -> tensor<25xf32>
    func.return %1 : tensor<25xf32>
  }

  // CHECK-LABEL: func.func @static_op_in_dynamic_function_no_rewrite
  func.func @static_op_in_dynamic_function_no_rewrite(%arg0: tensor<1x1x2x3x4xf32>, %arg1: tensor<?x4xf32>) -> (tensor<1x1x2x3x4xf32>, tensor<?x4xf32>) {
    // CHECK: %[[ABS:.*]] = "tfl.abs"(%arg0) : (tensor<1x1x2x3x4xf32>) -> tensor<1x1x2x3x4xf32>
    // CHECK-NEXT: return %[[ABS]], %arg1
    %0 = "tfl.abs"(%arg0) : (tensor<1x1x2x3x4xf32>) -> tensor<1x1x2x3x4xf32>
    func.return %0, %arg1 : tensor<1x1x2x3x4xf32>, tensor<?x4xf32>
  }

  // A nested region (here a `tfl.while` body) has block arguments of its own,
  // which the function's arguments and op results do not show. An unranked one
  // feeding a static-result reshape must still keep the pass off the function.
  // CHECK-LABEL: func.func @unranked_block_arg_in_while_body_no_rewrite
  func.func @unranked_block_arg_in_while_body_no_rewrite(%arg0: tensor<1x1x2x3x4xf32>) -> tensor<1x1x2x3x4xf32> {
    // CHECK: "tfl.while"
    // CHECK: %[[RESHAPE:.*]] = "tfl.reshape"(%{{.*}}, %{{.*}}) : (tensor<*xf32>, tensor<5xi32>) -> tensor<1x1x2x3x4xf32>
    // CHECK-NEXT: %[[ABS:.*]] = "tfl.abs"(%[[RESHAPE]]) : (tensor<1x1x2x3x4xf32>) -> tensor<1x1x2x3x4xf32>
    // CHECK-NEXT: "tfl.yield"(%[[ABS]])
    %0 = "tfl.while"(%arg0) ({
    ^bb0(%carg0: tensor<*xf32>):
      %false = "tfl.pseudo_const"() {value = dense<false> : tensor<i1>} : () -> tensor<i1>
      "tfl.yield"(%false) : (tensor<i1>) -> ()
    }, {
    ^bb0(%barg0: tensor<*xf32>):
      %cst = "tfl.pseudo_const"() {value = dense<[1, 1, 2, 3, 4]> : tensor<5xi32>} : () -> tensor<5xi32>
      %1 = "tfl.reshape"(%barg0, %cst) : (tensor<*xf32>, tensor<5xi32>) -> tensor<1x1x2x3x4xf32>
      %2 = "tfl.abs"(%1) : (tensor<1x1x2x3x4xf32>) -> tensor<1x1x2x3x4xf32>
      "tfl.yield"(%2) : (tensor<1x1x2x3x4xf32>) -> ()
    }) : (tensor<1x1x2x3x4xf32>) -> tensor<1x1x2x3x4xf32>
    func.return %0 : tensor<1x1x2x3x4xf32>
  }

  // Softmax normalizes over the trailing axis: a trailing unit axis is not
  // squeezed (the result would be normalized over a different axis).
  // CHECK-LABEL: func.func @softmax_keeps_trailing_unit_axis
  func.func @softmax_keeps_trailing_unit_axis(%arg0: tensor<1x2x3x4x5x1xf32>) -> tensor<1x2x3x4x5x1xf32> {
    // CHECK: %[[R_IN:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x2x3x4x5x1xf32>, tensor<5xi32>) -> tensor<2x3x4x5x1xf32>
    // CHECK: %[[SM:.*]] = "tfl.softmax"(%[[R_IN]]) <{beta = 1.000000e+00 : f32}> : (tensor<2x3x4x5x1xf32>) -> tensor<2x3x4x5x1xf32>
    // CHECK: %[[OUT:.*]] = "tfl.reshape"(%[[SM]], {{.*}}) : (tensor<2x3x4x5x1xf32>, tensor<6xi32>) -> tensor<1x2x3x4x5x1xf32>
    // CHECK: return %[[OUT]]
    %0 = "tfl.softmax"(%arg0) <{beta = 1.0 : f32}> : (tensor<1x2x3x4x5x1xf32>) -> tensor<1x2x3x4x5x1xf32>
    func.return %0 : tensor<1x2x3x4x5x1xf32>
  }

  // CHECK-LABEL: func.func @softmax_only_trailing_unit_axis_no_rewrite
  func.func @softmax_only_trailing_unit_axis_no_rewrite(%arg0: tensor<2x3x4x5x1xf32>) -> tensor<2x3x4x5x1xf32> {
    // CHECK: %[[SM:.*]] = "tfl.softmax"(%arg0) <{beta = 1.000000e+00 : f32}> : (tensor<2x3x4x5x1xf32>) -> tensor<2x3x4x5x1xf32>
    // CHECK-NEXT: return %[[SM]]
    %0 = "tfl.softmax"(%arg0) <{beta = 1.0 : f32}> : (tensor<2x3x4x5x1xf32>) -> tensor<2x3x4x5x1xf32>
    func.return %0 : tensor<2x3x4x5x1xf32>
  }

  // A negative permutation entry is normalized rather than used as an index.
  // CHECK-LABEL: func.func @transpose_negative_perm
  func.func @transpose_negative_perm(%arg0: tensor<1x2x3x4x5xf32>) -> tensor<1x5x2x3x4xf32> {
    // CHECK: %[[R_IN:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x2x3x4x5xf32>, tensor<4xi32>) -> tensor<2x3x4x5xf32>
    // CHECK: %[[T:.*]] = "tfl.transpose"(%[[R_IN]], {{.*}}) : (tensor<2x3x4x5xf32>, tensor<4xi32>) -> tensor<5x2x3x4xf32>
    // CHECK: %[[OUT:.*]] = "tfl.reshape"(%[[T]], {{.*}}) : (tensor<5x2x3x4xf32>, tensor<5xi32>) -> tensor<1x5x2x3x4xf32>
    // CHECK: return %[[OUT]]
    %perm = arith.constant dense<[0, -1, 1, 2, 3]> : tensor<5xi32>
    %0 = "tfl.transpose"(%arg0, %perm) : (tensor<1x2x3x4x5xf32>, tensor<5xi32>) -> tensor<1x5x2x3x4xf32>
    func.return %0 : tensor<1x5x2x3x4xf32>
  }

  // The concatenation axis is never squeezed, even when a single operand
  // leaves it at size 1.
  // CHECK-LABEL: func.func @concat_single_operand_unit_axis
  func.func @concat_single_operand_unit_axis(%arg0: tensor<1x2x3x4x1xf32>) -> tensor<1x2x3x4x1xf32> {
    // CHECK: %[[R_IN:.*]] = "tfl.reshape"(%arg0, {{.*}}) : (tensor<1x2x3x4x1xf32>, tensor<4xi32>) -> tensor<2x3x4x1xf32>
    // CHECK: %[[C:.*]] = "tfl.concatenation"(%[[R_IN]]) <{axis = 3 : i32, fused_activation_function = "NONE"}> : (tensor<2x3x4x1xf32>) -> tensor<2x3x4x1xf32>
    // CHECK: %[[OUT:.*]] = "tfl.reshape"(%[[C]], {{.*}}) : (tensor<2x3x4x1xf32>, tensor<5xi32>) -> tensor<1x2x3x4x1xf32>
    // CHECK: return %[[OUT]]
    %0 = "tfl.concatenation"(%arg0) {axis = 4 : i32, fused_activation_function = "NONE"} : (tensor<1x2x3x4x1xf32>) -> tensor<1x2x3x4x1xf32>
    func.return %0 : tensor<1x2x3x4x1xf32>
  }

  // A rank-5 concatenation that is returned directly (no consumer reshape to
  // fuse with) must converge: the trailing reshape it leaves behind is not
  // lifted back through the concatenation.
  // CHECK-LABEL: func.func @concat_without_consumer_reshape_converges
  func.func @concat_without_consumer_reshape_converges(%arg0: tensor<1x2x3x4x1xf32>, %arg1: tensor<1x2x3x4x1xf32>) -> tensor<1x2x3x4x2xf32> {
    // CHECK: %[[C:.*]] = "tfl.concatenation"(%{{.*}}, %{{.*}}) <{axis = 3 : i32, fused_activation_function = "NONE"}> : (tensor<2x3x4x1xf32>, tensor<2x3x4x1xf32>) -> tensor<2x3x4x2xf32>
    // CHECK: %[[OUT:.*]] = "tfl.reshape"(%[[C]], {{.*}}) : (tensor<2x3x4x2xf32>, tensor<5xi32>) -> tensor<1x2x3x4x2xf32>
    // CHECK: return %[[OUT]]
    %0 = "tfl.concatenation"(%arg0, %arg1) {axis = 4 : i32, fused_activation_function = "NONE"} : (tensor<1x2x3x4x1xf32>, tensor<1x2x3x4x1xf32>) -> tensor<1x2x3x4x2xf32>
    func.return %0 : tensor<1x2x3x4x2xf32>
  }

  // A broadcast_to whose shape constant does not match the output rank is
  // left alone instead of being read out of bounds.
  // CHECK-LABEL: func.func @broadcast_to_short_shape_no_rewrite
  func.func @broadcast_to_short_shape_no_rewrite(%arg0: tensor<1x1x3x1x5xf32>) -> tensor<1x2x3x4x5xf32> {
    // CHECK: %[[B:.*]] = "tfl.broadcast_to"(%arg0, %{{.*}}) : (tensor<1x1x3x1x5xf32>, tensor<3xi32>) -> tensor<1x2x3x4x5xf32>
    // CHECK-NEXT: return %[[B]]
    %shape = arith.constant dense<[2, 3, 4]> : tensor<3xi32>
    %0 = "tfl.broadcast_to"(%arg0, %shape) : (tensor<1x1x3x1x5xf32>, tensor<3xi32>) -> tensor<1x2x3x4x5xf32>
    func.return %0 : tensor<1x2x3x4x5xf32>
  }

  // With keep_dims, a reduction over unit axes only is the identity: once
  // they are squeezed, no reduction axis is left, and the op becomes a
  // reshape (folded away here) rather than a reduction with an empty axes
  // tensor.
  // CHECK-LABEL: func.func @mean_over_unit_axes_only_becomes_reshape
  func.func @mean_over_unit_axes_only_becomes_reshape(%arg0: tensor<1x2x3x4x5xf32>) -> tensor<1x2x3x4x5xf32> {
    // CHECK-NOT: tfl.mean
    // CHECK: return %arg0
    %axes = arith.constant dense<[0]> : tensor<1xi32>
    %0 = "tfl.mean"(%arg0, %axes) {keep_dims = true} : (tensor<1x2x3x4x5xf32>, tensor<1xi32>) -> tensor<1x2x3x4x5xf32>
    func.return %0 : tensor<1x2x3x4x5xf32>
  }

  // A reshape cannot requantize: a quantized mean over unit axes whose output
  // scale differs from its input scale is left as is.
  // CHECK-LABEL: func.func @quantized_mean_over_unit_axes_requantizes_no_rewrite
  func.func @quantized_mean_over_unit_axes_requantizes_no_rewrite(%arg0: tensor<1x2x3x4x5x!quant.uniform<i8:f32, 0.5>>) -> tensor<1x2x3x4x5x!quant.uniform<i8:f32, 0.25>> {
    // CHECK: %[[M:.*]] = "tfl.mean"(%arg0, %{{.*}}) <{keep_dims = true}> : (tensor<1x2x3x4x5x!quant.uniform<i8:f32, 5.000000e-01>>, tensor<1xi32>) -> tensor<1x2x3x4x5x!quant.uniform<i8:f32, 2.500000e-01>>
    // CHECK-NOT: tfl.reshape
    // CHECK: return %[[M]]
    %axes = arith.constant dense<[0]> : tensor<1xi32>
    %0 = "tfl.mean"(%arg0, %axes) {keep_dims = true} : (tensor<1x2x3x4x5x!quant.uniform<i8:f32, 0.5>>, tensor<1xi32>) -> tensor<1x2x3x4x5x!quant.uniform<i8:f32, 0.25>>
    func.return %0 : tensor<1x2x3x4x5x!quant.uniform<i8:f32, 0.25>>
  }

  // Padding constants are read element by element; a resource-backed one is
  // not touched.
  // CHECK-LABEL: func.func @pad_resource_paddings_no_rewrite
  func.func @pad_resource_paddings_no_rewrite(%arg0: tensor<1x8x2x12x13xf32>) -> tensor<1x8x2x12x25xf32> {
    // CHECK: %[[P:.*]] = "tfl.pad"(%arg0, %{{.*}}) : (tensor<1x8x2x12x13xf32>, tensor<5x2xi32>) -> tensor<1x8x2x12x25xf32>
    // CHECK-NEXT: return %[[P]]
    %paddings = "tfl.pseudo_const"() <{value = dense_resource<paddings> : tensor<5x2xi32>}> : () -> tensor<5x2xi32>
    %0 = "tfl.pad"(%arg0, %paddings) : (tensor<1x8x2x12x13xf32>, tensor<5x2xi32>) -> tensor<1x8x2x12x25xf32>
    func.return %0 : tensor<1x8x2x12x25xf32>
  }

  // A per-axis quantized tensor above rank 4 keeps the whole function out of
  // the pass: squeezing would move its quantized dimension.
  // CHECK-LABEL: func.func @per_axis_quantized_function_no_rewrite
  func.func @per_axis_quantized_function_no_rewrite(%arg0: tensor<1x2x3x4x5x!quant.uniform<i8:f32:1, {1.0, 2.0}>>) -> tensor<1x2x3x4x5x!quant.uniform<i8:f32:1, {1.0, 2.0}>> {
    // CHECK: %[[A:.*]] = "tfl.abs"(%arg0)
    // CHECK-NEXT: return %[[A]]
    %0 = "tfl.abs"(%arg0) : (tensor<1x2x3x4x5x!quant.uniform<i8:f32:1, {1.0, 2.0}>>) -> tensor<1x2x3x4x5x!quant.uniform<i8:f32:1, {1.0, 2.0}>>
    func.return %0 : tensor<1x2x3x4x5x!quant.uniform<i8:f32:1, {1.0, 2.0}>>
  }

  // Rank-4 per-axis quantized tensors (such as 4-D Conv2D weights or batched
  // matmul RHS) do not disable the pass on other ops in the function, while
  // patterns that touch rank <= 4 ops leave per-axis quantized ops alone.
  // CHECK-LABEL: func.func @per_axis_quantized_rank4_bmm_guarded_but_func_rewritten
  func.func @per_axis_quantized_rank4_bmm_guarded_but_func_rewritten(
      %x: tensor<1x2x3x4x!quant.uniform<i8:f32, 0.5>>,
      %y: tensor<1x2x4x2x!quant.uniform<i8:f32:3, {1.0, 2.0}>>,
      %z: tensor<1x1x2x3x4xf32>)
      -> (tensor<1x2x3x2x!quant.uniform<i8:f32, 0.5>>, tensor<1x1x2x3x4xf32>) {
    // CHECK: %[[BMM:.*]] = "tfl.batch_matmul"(%arg0, %arg1) <{adj_x = false, adj_y = false, asymmetric_quantize_inputs = false}> : (tensor<1x2x3x4x!quant.uniform<i8:f32, 5.000000e-01>>, tensor<1x2x4x2x!quant.uniform<i8:f32:3, {1.000000e+00,2.000000e+00}>>) -> tensor<1x2x3x2x!quant.uniform<i8:f32, 5.000000e-01>>
    // CHECK: %[[R_IN:.*]] = "tfl.reshape"(%arg2, {{.*}}) : (tensor<1x1x2x3x4xf32>, tensor<4xi32>) -> tensor<1x2x3x4xf32>
    // CHECK: %[[ABS:.*]] = "tfl.abs"(%[[R_IN]]) : (tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
    // CHECK: %[[R_OUT:.*]] = "tfl.reshape"(%[[ABS]], {{.*}}) : (tensor<1x2x3x4xf32>, tensor<5xi32>) -> tensor<1x1x2x3x4xf32>
    // CHECK: return %[[BMM]], %[[R_OUT]]
    %0 = "tfl.batch_matmul"(%x, %y) {adj_x = false, adj_y = false, asymmetric_quantize_inputs = false} : (tensor<1x2x3x4x!quant.uniform<i8:f32, 0.5>>, tensor<1x2x4x2x!quant.uniform<i8:f32:3, {1.0, 2.0}>>) -> tensor<1x2x3x2x!quant.uniform<i8:f32, 0.5>>
    %1 = "tfl.abs"(%z) : (tensor<1x1x2x3x4xf32>) -> tensor<1x1x2x3x4xf32>
    func.return %0, %1 : tensor<1x2x3x2x!quant.uniform<i8:f32, 0.5>>, tensor<1x1x2x3x4xf32>
  }

  // Lifting a rank-collapsing reshape through a rank-4 per-axis concatenation
  // is skipped so the quantized dimension is not invalidated.
  // CHECK-LABEL: func.func @per_axis_quantized_rank4_concat_reshape_no_rewrite
  func.func @per_axis_quantized_rank4_concat_reshape_no_rewrite(
      %a: tensor<1x1x2x2x!quant.uniform<i8:f32:3, {1.0, 2.0}>>,
      %b: tensor<1x1x2x2x!quant.uniform<i8:f32:3, {1.0, 2.0}>>)
      -> tensor<1x4x2x!quant.uniform<i8:f32:2, {1.0, 2.0}>> {
    // CHECK: %[[CONCAT:.*]] = "tfl.concatenation"(%arg0, %arg1) <{axis = 2 : i32, fused_activation_function = "NONE"}>
    // CHECK-NEXT: %[[RESHAPE:.*]] = "tfl.reshape"(%[[CONCAT]], %{{.*}}) : (tensor<1x1x4x2x!quant.uniform<i8:f32:3, {1.000000e+00,2.000000e+00}>>, tensor<3xi32>) -> tensor<1x4x2x!quant.uniform<i8:f32:2, {1.000000e+00,2.000000e+00}>>
    // CHECK-NEXT: return %[[RESHAPE]]
    %shape = "tfl.pseudo_const"() {value = dense<[1, 4, 2]> : tensor<3xi32>} : () -> tensor<3xi32>
    %0 = "tfl.concatenation"(%a, %b) {axis = 2 : i32, fused_activation_function = "NONE"} : (tensor<1x1x2x2x!quant.uniform<i8:f32:3, {1.0, 2.0}>>, tensor<1x1x2x2x!quant.uniform<i8:f32:3, {1.0, 2.0}>>) -> tensor<1x1x4x2x!quant.uniform<i8:f32:3, {1.0, 2.0}>>
    %1 = "tfl.reshape"(%0, %shape) : (tensor<1x1x4x2x!quant.uniform<i8:f32:3, {1.0, 2.0}>>, tensor<3xi32>) -> tensor<1x4x2x!quant.uniform<i8:f32:2, {1.0, 2.0}>>
    func.return %1 : tensor<1x4x2x!quant.uniform<i8:f32:2, {1.0, 2.0}>>
  }
}

{-#
  dialect_resources: {
    builtin: {
      paddings: "0x08000000000000000000000000000000000000000000000000000000000000000C000000"
    }
  }
#-}
