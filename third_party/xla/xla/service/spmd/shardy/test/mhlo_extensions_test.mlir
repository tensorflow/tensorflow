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
// RUN: sdy_opt %s -sdy-populate-op-sharding-rules -sdy-insert-explicit-reshards -verify-diagnostics 2>&1 | FileCheck %s
// TODO(enver): Seperate into a sharding rule and explicit reshard tests.

sdy.mesh @mesh_abcd = <["a"=2, "b"=2, "c"=2, "d"=2]>

// CHECK-LABEL: func @copy
func.func @copy(%arg0: tensor<16x8xf32>) -> tensor<16x8xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=16, j=8}>
  %0 = mhlo.copy %arg0 : tensor<16x8xf32>
  return %0 : tensor<16x8xf32>
}

// CHECK-LABEL: func @pointwise_unary_ops
func.func @pointwise_unary_ops(%arg0: tensor<16x8xf32>) -> tensor<16x8xf32> {
  // CHECK-NEXT: mhlo.acos %arg0 {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=16, j=8}>}
  %0 = mhlo.acos %arg0 : tensor<16x8xf32>
  // CHECK-NEXT: mhlo.acosh %0 {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=16, j=8}>}
  %1 = mhlo.acosh %0 : tensor<16x8xf32>
  // CHECK-NEXT: mhlo.asin %1 {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=16, j=8}>}
  %2 = mhlo.asin %1 : tensor<16x8xf32>
  // CHECK-NEXT: mhlo.asinh %2 {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=16, j=8}>}
  %3 = mhlo.asinh %2 : tensor<16x8xf32>
  // CHECK-NEXT: mhlo.atanh %3 {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=16, j=8}>}
  %4 = mhlo.atanh %3 : tensor<16x8xf32>
  // CHECK-NEXT: mhlo.cosh %4 {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=16, j=8}>}
  %5 = mhlo.cosh %4 : tensor<16x8xf32>
  // CHECK-NEXT: mhlo.erf %5 {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=16, j=8}>}
  %6 = mhlo.erf %5 : tensor<16x8xf32>
  // CHECK-NEXT: mhlo.sinh %6 {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=16, j=8}>}
  %7 = mhlo.sinh %6 : tensor<16x8xf32>
  return %7 : tensor<16x8xf32>
}

// CHECK-LABEL: func @pointwise_binary_ops
func.func @pointwise_binary_ops(%arg0: tensor<16x8xi32>, %arg1: tensor<16x8xf32>, %arg2: tensor<16x8xui32>) -> (tensor<16x8xi32>, tensor<16x8xf16>) {
  // CHECK-NEXT: mhlo.mulhi %arg0, %arg0 {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j])->([i, j]) {i=16, j=8}>}
  %0 = mhlo.mulhi %arg0, %arg0 : tensor<16x8xi32>
  // CHECK-NEXT: "mhlo.stochastic_convert"(%arg1, %arg2) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j])->([i, j]) {i=16, j=8}>}
  %1 = "mhlo.stochastic_convert"(%arg1, %arg2) : (tensor<16x8xf32>, tensor<16x8xui32>) -> tensor<16x8xf16>
  return %0, %1 : tensor<16x8xi32>, tensor<16x8xf16>
}

// CHECK-LABEL: func @ragged_dot_mode_non_contracting
func.func @ragged_dot_mode_non_contracting(
    %arg0: tensor<16x32x64xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>},
    %arg1: tensor<4x16x64x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}, {"d"}]>},
    %arg2: tensor<16x4xi32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}]>}) -> (tensor<16x32x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>}) {
  // CHECK: %[[RESHARD0:.*]] = sdy.reshard %arg0 <@mesh_abcd, [{"a"}, {}, {"c"}]> : tensor<16x32x64xf32>
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg1 <@mesh_abcd, [{}, {"a"}, {"c"}, {"d"}]> : tensor<4x16x64x8xf32>
  // CHECK: %[[RESHARD2:.*]] = sdy.reshard %arg2 <@mesh_abcd, [{"a"}, {}]> : tensor<16x4xi32>

  // CHECK: %[[RAGGED_DOT:.*]] = "mhlo.ragged_dot"(%[[RESHARD0]], %[[RESHARD1]], %[[RESHARD2]]) <{
  // CHECK: }>
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{"a"}, {}, {"d"}]>]>
  // CHECK-SAME: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, l], [m, i, l, k], [i, m])->([i, j, k]) {i=16, j=32, k=8, l=64, m=4} reduction={l} need_replication={j, m}>

  // CHECK: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"c"} %[[RAGGED_DOT]] out_sharding=<@mesh_abcd, [{"a"}, {}, {"d"}]> : tensor<16x32x8xf32>
  // CHECK: %[[RESHARD3:.*]] = sdy.reshard %[[ALL_REDUCE]] <@mesh_abcd, [{"a"}, {"b"}, {"c"}]> : tensor<16x32x8xf32>
  // CHECK: return %[[RESHARD3]] : tensor<16x32x8xf32>
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
      lhs_batching_dimensions = [0], rhs_batching_dimensions = [1],
      lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [2]>,
      lhs_ragged_dimensions = [1], rhs_group_dimensions = [0]>}>
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>]>}
    : (tensor<16x32x64xf32>, tensor<4x16x64x8xf32>, tensor<16x4xi32>) -> tensor<16x32x8xf32>
  return %0 : tensor<16x32x8xf32>
}

// CHECK-LABEL: func @ragged_dot_mode_contracting
func.func @ragged_dot_mode_contracting(
    %arg0: tensor<16x32x64xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>},
    %arg1: tensor<16x64x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>},
    %arg2: tensor<16x4xi32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}]>}) -> (tensor<4x16x32x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}, {"d"}]>}) {
  // CHECK: %[[RESHARD0:.*]] = sdy.reshard %arg0 <@mesh_abcd, [{"a"}, {"b"}, {}]> : tensor<16x32x64xf32>
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg1 <@mesh_abcd, [{"a"}, {}, {"d"}]> : tensor<16x64x8xf32>
  // CHECK: %[[RESHARD2:.*]] = sdy.reshard %arg2 <@mesh_abcd, [{"a"}, {}]> : tensor<16x4xi32>

  // CHECK: %[[RAGGED_DOT:.*]] = "mhlo.ragged_dot"(%[[RESHARD0]], %[[RESHARD1]], %[[RESHARD2]]) <{
  // CHECK: }>
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{}, {"a"}, {"b"}, {"d"}]>]>
  // CHECK-SAME: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, l], [i, l, k], [i, m])->([m, i, j, k]) {i=16, j=32, k=8, l=64, m=4} need_replication={l, m}>

  // CHECK: %[[RESHARD3:.*]] = sdy.reshard %[[RAGGED_DOT]] <@mesh_abcd, [{"a"}, {"b"}, {"c"}, {"d"}]> : tensor<4x16x32x8xf32>
  // CHECK: return %[[RESHARD3]] : tensor<4x16x32x8xf32>
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
    lhs_batching_dimensions = [0], rhs_batching_dimensions = [0],
    lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>,
    lhs_ragged_dimensions = [2]>}>
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{"a"}, {"b"}, {"c"}, {"d"}]>]>}
    : (tensor<16x32x64xf32>, tensor<16x64x8xf32>, tensor<16x4xi32>) -> tensor<4x16x32x8xf32>
  return %0 : tensor<4x16x32x8xf32>
}

// CHECK-LABEL: func @ragged_dot_mode_batch
func.func @ragged_dot_mode_batch(
    %arg0: tensor<16x32x64xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>},
    %arg1: tensor<16x64x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"c"}, {"d"}]>},
    %arg2: tensor<4xi32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}]>}) -> (tensor<16x32x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"d"}]>}) {
  // CHECK: %[[RESHARD:.*]] = sdy.reshard %arg2 <@mesh_abcd, [{}]> : tensor<4xi32>
  // CHECK: %[[RAGGED_DOT:.*]] = "mhlo.ragged_dot"(%arg0, %arg1, %[[RESHARD]]) <{
  // CHECK: }>
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{"a"}, {"b"}, {"d"}]>]>
  // CHECK-SAME: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, l], [i, l, k], [m])->([i, j, k]) {i=16, j=32, k=8, l=64, m=4} reduction={l} need_replication={m}>
  // CHECK: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"c"} %[[RAGGED_DOT]] out_sharding=<@mesh_abcd, [{"a"}, {"b"}, {"d"}]> : tensor<16x32x8xf32>
  // CHECK: return %[[ALL_REDUCE]] : tensor<16x32x8xf32>
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
    lhs_batching_dimensions = [0], rhs_batching_dimensions = [0],
    lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>,
    lhs_ragged_dimensions = [0]>}>
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{"a"}, {"b"}, {"d"}]>]>}
    : (tensor<16x32x64xf32>, tensor<16x64x8xf32>, tensor<4xi32>) -> tensor<16x32x8xf32>
  return %0 : tensor<16x32x8xf32>
}

// Replicates group_sizes in kBatch mode even when its sharding axis ("d") does
// not overlap with any axis used by lhs, rhs, or the output.
// CHECK-LABEL: func @ragged_dot_mode_batch_non_overlapping_group_sizes
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16x32x64xf32> {sdy.sharding = #sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {}]>}, %[[ARG1:.*]]: tensor<16x64x8xf32> {sdy.sharding = #sdy.sharding<@mesh_abcd, [{"a"}, {}, {"c"}]>}, %[[ARG2:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_abcd, [{"d"}]>}) -> (tensor<16x32x8xf32> {sdy.sharding = #sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>})
func.func @ragged_dot_mode_batch_non_overlapping_group_sizes(
    %arg0: tensor<16x32x64xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {}]>},
    %arg1: tensor<16x64x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {}, {"c"}]>},
    %arg2: tensor<4xi32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"d"}]>}) -> (tensor<16x32x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>}) {
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG2]] <@mesh_abcd, [{}]> : tensor<4xi32>
  // CHECK-NEXT: %[[RAGGED_DOT:.*]] = "mhlo.ragged_dot"(%[[ARG0]], %[[ARG1]], %[[RESHARD]])
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>]>
  // CHECK-SAME: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, l], [i, l, k], [m])->([i, j, k]) {i=16, j=32, k=8, l=64, m=4} reduction={l} need_replication={m}>
  // CHECK-NEXT: return %[[RAGGED_DOT]] : tensor<16x32x8xf32>
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
    lhs_batching_dimensions = [0], rhs_batching_dimensions = [0],
    lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>,
    lhs_ragged_dimensions = [0]>}>
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>]>}
    : (tensor<16x32x64xf32>, tensor<16x64x8xf32>, tensor<4xi32>) -> tensor<16x32x8xf32>
  return %0 : tensor<16x32x8xf32>
}

// CHECK-LABEL: func @ragged_dot_mode_non_contracting_multiple_dims
func.func @ragged_dot_mode_non_contracting_multiple_dims(%arg0: tensor<41x21x11x42x22x12x43xf32>, %arg1: tensor<41x11x31x42x32x12x43x7xf32>, %arg2: tensor<11x12x21x7xi32>) -> tensor<11x12x21x22x31x32xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([o, k, i, p, l, j, q], [o, i, m, p, n, j, q, r], [i, j, k, r])->([i, j, k, l, m, n]) {i=11, j=12, k=21, l=22, m=31, n=32, o=41, p=42, q=43, r=7} reduction={o, p, q} need_replication={l, r}>
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
    lhs_batching_dimensions = [2, 5], rhs_batching_dimensions = [1, 5],
    lhs_contracting_dimensions = [0, 3, 6], rhs_contracting_dimensions = [0, 3, 6]>,
    lhs_ragged_dimensions = [4], rhs_group_dimensions = [7]>}>
    : (tensor<41x21x11x42x22x12x43xf32>, tensor<41x11x31x42x32x12x43x7xf32>, tensor<11x12x21x7xi32>) -> tensor<11x12x21x22x31x32xf32>
  return %0 : tensor<11x12x21x22x31x32xf32>
}

// CHECK-LABEL: func @ragged_dot_mode_contracting_multiple_dims
func.func @ragged_dot_mode_contracting_multiple_dims(%arg0: tensor<41x21x11x42x22x12x43xf32>, %arg1: tensor<41x11x31x42x32x12x43xf32>, %arg2: tensor<11x12x41x7xi32>) -> tensor<7x11x12x21x22x31x32xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([o, k, i, p, l, j, q], [o, i, m, p, n, j, q], [i, j, o, r])->([r, i, j, k, l, m, n]) {i=11, j=12, k=21, l=22, m=31, n=32, o=41, p=42, q=43, r=7} reduction={o, q} need_replication={p, r}>}
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
    lhs_batching_dimensions = [2, 5], rhs_batching_dimensions = [1, 5],
    lhs_contracting_dimensions = [0, 3, 6], rhs_contracting_dimensions = [0, 3, 6]>,
    lhs_ragged_dimensions = [3]>}>
    : (tensor<41x21x11x42x22x12x43xf32>, tensor<41x11x31x42x32x12x43xf32>, tensor<11x12x41x7xi32>) -> tensor<7x11x12x21x22x31x32xf32>
  return %0 : tensor<7x11x12x21x22x31x32xf32>
}

// CHECK-LABEL: func @ragged_dot_mode_batch_multiple_dims
func.func @ragged_dot_mode_batch_multiple_dims(%arg0: tensor<41x21x11x42x22x12x43xf32>, %arg1: tensor<41x11x31x42x32x12x43xf32>, %arg2: tensor<11x7xi32>) -> tensor<11x12x21x22x31x32xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([o, k, i, p, l, j, q], [o, i, m, p, n, j, q], [r, s])->([i, j, k, l, m, n]) {i=11, j=12, k=21, l=22, m=31, n=32, o=41, p=42, q=43, r=11, s=7} reduction={o, p, q} need_replication={r, s}>
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
    lhs_batching_dimensions = [2, 5], rhs_batching_dimensions = [1, 5],
    lhs_contracting_dimensions = [0, 3, 6], rhs_contracting_dimensions = [0, 3, 6]>,
    lhs_ragged_dimensions = [5]>}>
    : (tensor<41x21x11x42x22x12x43xf32>, tensor<41x11x31x42x32x12x43xf32>, tensor<11x7xi32>) -> tensor<11x12x21x22x31x32xf32>
  return %0 : tensor<11x12x21x22x31x32xf32>
}

// CHECK-LABEL: func @ragged_dot_mode_non_contracting_1d_group_sizes
func.func @ragged_dot_mode_non_contracting_1d_group_sizes(
    %arg0: tensor<16x32x64xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>},
    %arg1: tensor<4x16x64x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}, {"d"}]>},
    %arg2: tensor<4xi32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}]>}) -> (tensor<16x32x8xf32> {sdy.sharding=#sdy.sharding<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>}) {
  // CHECK: %[[RESHARD0:.*]] = sdy.reshard %arg0 <@mesh_abcd, [{"a"}, {}, {"c"}]> : tensor<16x32x64xf32>
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg1 <@mesh_abcd, [{}, {"a"}, {"c"}, {"d"}]> : tensor<4x16x64x8xf32>
  // CHECK: %[[RESHARD2:.*]] = sdy.reshard %arg2 <@mesh_abcd, [{}]> : tensor<4xi32>
  // CHECK: %[[RAGGED_DOT:.*]] = "mhlo.ragged_dot"(%[[RESHARD0]], %[[RESHARD1]], %[[RESHARD2]]) <{
  // CHECK: }>
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{"a"}, {}, {"d"}]>]>
  // CHECK-SAME: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, l], [m, i, l, k], [m])->([i, j, k]) {i=16, j=32, k=8, l=64, m=4} reduction={l} need_replication={j, m}>
  // CHECK: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"c"} %[[RAGGED_DOT]] out_sharding=<@mesh_abcd, [{"a"}, {}, {"d"}]> : tensor<16x32x8xf32>
  // CHECK: %[[RESHARD3:.*]] = sdy.reshard %[[ALL_REDUCE]] <@mesh_abcd, [{"a"}, {"b"}, {"c"}]> : tensor<16x32x8xf32>
  // CHECK: return %[[RESHARD3]] : tensor<16x32x8xf32>
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
      lhs_batching_dimensions = [0], rhs_batching_dimensions = [1],
      lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [2]>,
      lhs_ragged_dimensions = [1], rhs_group_dimensions = [0]>}>
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_abcd, [{"a"}, {"b"}, {"c"}]>]>}
    : (tensor<16x32x64xf32>, tensor<4x16x64x8xf32>, tensor<4xi32>) -> tensor<16x32x8xf32>
  return %0 : tensor<16x32x8xf32>
}

// CHECK-LABEL: func @ragged_dot_mode_non_contracting_multiple_dims_1d_group_sizes
func.func @ragged_dot_mode_non_contracting_multiple_dims_1d_group_sizes(%arg0: tensor<41x21x11x42x22x12x43xf32>, %arg1: tensor<41x11x31x42x32x12x43x7xf32>, %arg2: tensor<7xi32>) -> tensor<11x12x21x22x31x32xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([o, k, i, p, l, j, q], [o, i, m, p, n, j, q, r], [r])->([i, j, k, l, m, n]) {i=11, j=12, k=21, l=22, m=31, n=32, o=41, p=42, q=43, r=7} reduction={o, p, q} need_replication={l, r}>
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
    lhs_batching_dimensions = [2, 5], rhs_batching_dimensions = [1, 5],
    lhs_contracting_dimensions = [0, 3, 6], rhs_contracting_dimensions = [0, 3, 6]>,
    lhs_ragged_dimensions = [4], rhs_group_dimensions = [7]>}>
    : (tensor<41x21x11x42x22x12x43xf32>, tensor<41x11x31x42x32x12x43x7xf32>, tensor<7xi32>) -> tensor<11x12x21x22x31x32xf32>
  return %0 : tensor<11x12x21x22x31x32xf32>
}

// CHECK-LABEL: func @ragged_dot_mode_contracting_multiple_dims_1d_group_sizes
func.func @ragged_dot_mode_contracting_multiple_dims_1d_group_sizes(%arg0: tensor<41x21x11x42x22x12x43xf32>, %arg1: tensor<41x11x31x42x32x12x43xf32>, %arg2: tensor<7xi32>) -> tensor<7x11x12x21x22x31x32xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([o, k, i, p, l, j, q], [o, i, m, p, n, j, q], [r])->([r, i, j, k, l, m, n]) {i=11, j=12, k=21, l=22, m=31, n=32, o=41, p=42, q=43, r=7} reduction={o, q} need_replication={p, r}>}
  %0 = "mhlo.ragged_dot"(%arg0, %arg1, %arg2) <{ragged_dot_dimension_numbers =
    #mhlo.ragged_dot<dot_dimension_numbers = #mhlo.dot<
    lhs_batching_dimensions = [2, 5], rhs_batching_dimensions = [1, 5],
    lhs_contracting_dimensions = [0, 3, 6], rhs_contracting_dimensions = [0, 3, 6]>,
    lhs_ragged_dimensions = [3]>}>
    : (tensor<41x21x11x42x22x12x43xf32>, tensor<41x11x31x42x32x12x43xf32>, tensor<7xi32>) -> tensor<7x11x12x21x22x31x32xf32>
  return %0 : tensor<7x11x12x21x22x31x32xf32>
}

// CHECK-LABEL: func @topk_1d
func.func @topk_1d(%arg0: tensor<10xf32>) -> tensor<3xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i])->([i], [i]) {i=10} need_replication={i} blocked_propagation={i}>
  %0:2 = mhlo.topk(%arg0, k=3, largest=true) : tensor<10xf32> -> (tensor<3xf32>, tensor<3xi32>)
  return %0#0 : tensor<3xf32>
}

// CHECK-LABEL: func @topk_1d_k_equals_one
func.func @topk_1d_k_equals_one(%arg0: tensor<10xf32>) -> tensor<1xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i])->([i], [i]) {i=10} need_replication={i} blocked_propagation={i}>
  %0:2 = mhlo.topk(%arg0, k=1, largest=true) : tensor<10xf32> -> (tensor<1xf32>, tensor<1xi32>)
  return %0#0 : tensor<1xf32>
}

// CHECK-LABEL: func @topk_2d
func.func @topk_2d(%arg0: tensor<16x10xf32>) -> tensor<16x3xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j], [i, j]) {i=16, j=10} need_replication={j} blocked_propagation={j}>
  %0:2 = mhlo.topk(%arg0, k=3, largest=true) : tensor<16x10xf32> -> (tensor<16x3xf32>, tensor<16x3xi32>)
  return %0#0 : tensor<16x3xf32>
}

// CHECK-LABEL: func @topk_2d_k_equals_one
func.func @topk_2d_k_equals_one(%arg0: tensor<16x10xf32>) -> tensor<16x1xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j], [i, j]) {i=16, j=10} need_replication={j} blocked_propagation={j}>
  %0:2 = mhlo.topk(%arg0, k=1, largest=true) : tensor<16x10xf32> -> (tensor<16x1xf32>, tensor<16x1xi32>)
  return %0#0 : tensor<16x1xf32>
}

// CHECK-LABEL: func @topk_2d_k_equals_last_dim
func.func @topk_2d_k_equals_last_dim(%arg0: tensor<16x10xf32>) -> tensor<16x10xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j], [i, j]) {i=16, j=10} need_replication={j} blocked_propagation={j}>
  %0:2 = mhlo.topk(%arg0, k=10, largest=true) : tensor<16x10xf32> -> (tensor<16x10xf32>, tensor<16x10xi32>)
  return %0#0 : tensor<16x10xf32>
}

// Associative scans expose the scan dim as a permutation factor (parallel-prefix
// can shard it at the cost of inter-shard combine traffic).
// CHECK-LABEL: func @scan_1d_associative
func.func @scan_1d_associative(%input: tensor<10xf32>, %init: tensor<f32>)
    -> tensor<10xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i], [])->([i], []) {i=10} permutation={i}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=0 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<f32>, %carry0: tensor<f32>):
    %1 = stablehlo.add %input0, %carry0 : tensor<f32>
    stablehlo.return %1, %1 : tensor<f32>, tensor<f32>
  } : (tensor<10xf32>, tensor<f32>) -> (tensor<10xf32>, tensor<f32>)
  return %0#0 : tensor<10xf32>
}

// Non-associative scans require sequential evaluation along the scan dim, so
// it must be replicated.
// CHECK-LABEL: func @scan_1d_non_associative
func.func @scan_1d_non_associative(%input: tensor<10xf32>, %init: tensor<f32>)
    -> tensor<10xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i], [])->([i], []) {i=10} need_replication={i}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=0 attributes {
      is_associative = false
  } {
  ^bb0(%input0: tensor<f32>, %carry0: tensor<f32>):
    %1 = stablehlo.add %input0, %carry0 : tensor<f32>
    stablehlo.return %1, %1 : tensor<f32>, tensor<f32>
  } : (tensor<10xf32>, tensor<f32>) -> (tensor<10xf32>, tensor<f32>)
  return %0#0 : tensor<10xf32>
}

// Missing `is_associative` defaults to non-associative for the rule (safe).
// CHECK-LABEL: func @scan_1d_unspecified_is_associative
func.func @scan_1d_unspecified_is_associative(%input: tensor<10xf32>, %init: tensor<f32>)
    -> tensor<10xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i], [])->([i], []) {i=10} need_replication={i}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=0 {
  ^bb0(%input0: tensor<f32>, %carry0: tensor<f32>):
    %1 = stablehlo.add %input0, %carry0 : tensor<f32>
    stablehlo.return %1, %1 : tensor<f32>, tensor<f32>
  } : (tensor<10xf32>, tensor<f32>) -> (tensor<10xf32>, tensor<f32>)
  return %0#0 : tensor<10xf32>
}

// 2D shape-preserving scan with the scan dim as the leading (major) dim. The
// non-scan dim is shared across input/output/init/carry as a pass-through
// factor, allowing it to be sharded freely.
// CHECK-LABEL: func @scan_2d_scan_dim_0
func.func @scan_2d_scan_dim_0(%input: tensor<2x3xf32>, %init: tensor<3xf32>)
    -> tensor<2x3xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [j])->([i, j], [j]) {i=2, j=3} permutation={i}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=0 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<3xf32>, %carry0: tensor<3xf32>):
    %1 = stablehlo.add %input0, %carry0 : tensor<3xf32>
    stablehlo.return %1, %1 : tensor<3xf32>, tensor<3xf32>
  } : (tensor<2x3xf32>, tensor<3xf32>) -> (tensor<2x3xf32>, tensor<3xf32>)
  return %0#0 : tensor<2x3xf32>
}

// 2D shape-preserving scan with the scan dim as the trailing (minor) dim.
// CHECK-LABEL: func @scan_2d_scan_dim_1
func.func @scan_2d_scan_dim_1(%input: tensor<3x2xf32>, %init: tensor<3xf32>)
    -> tensor<3x2xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i])->([i, j], [i]) {i=3, j=2} permutation={j}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=1 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<3xf32>, %carry0: tensor<3xf32>):
    %1 = stablehlo.add %input0, %carry0 : tensor<3xf32>
    stablehlo.return %1, %1 : tensor<3xf32>, tensor<3xf32>
  } : (tensor<3x2xf32>, tensor<3xf32>) -> (tensor<3x2xf32>, tensor<3xf32>)
  return %0#0 : tensor<3x2xf32>
}

// 3D shape-preserving scan with the scan dim in the middle. Both surrounding
// dims pass through identically across input/output/init/carry.
// CHECK-LABEL: func @scan_3d_scan_dim_middle
func.func @scan_3d_scan_dim_middle(%input: tensor<4x5x6xf32>, %init: tensor<4x6xf32>)
    -> tensor<4x5x6xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k], [i, k])->([i, j, k], [i, k]) {i=4, j=5, k=6} permutation={j}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=1 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<4x6xf32>, %carry0: tensor<4x6xf32>):
    %1 = stablehlo.add %input0, %carry0 : tensor<4x6xf32>
    stablehlo.return %1, %1 : tensor<4x6xf32>, tensor<4x6xf32>
  } : (tensor<4x5x6xf32>, tensor<4x6xf32>) -> (tensor<4x5x6xf32>, tensor<4x6xf32>)
  return %0#0 : tensor<4x5x6xf32>
}

// Multi-input/output shape-preserving scan: every input/output/init/carry
// shares the same dim factors, the scan dim still permutation, the non-scan
// dim still pass-through.
// CHECK-LABEL: func @scan_2d_multi_input
func.func @scan_2d_multi_input(%input1: tensor<2x3xf32>, %input2: tensor<2x3xf32>,
                               %init1: tensor<3xf32>, %init2: tensor<3xf32>)
    -> (tensor<2x3xf32>, tensor<2x3xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j], [j], [j])->([i, j], [i, j], [j], [j]) {i=2, j=3} permutation={i}>
  %0:4 = mhlo.scan (%input1, %input2) inits (%init1, %init2) dimension=0 attributes {
      is_associative = true
  } {
  ^bb0(%in1: tensor<3xf32>, %in2: tensor<3xf32>, %c1: tensor<3xf32>, %c2: tensor<3xf32>):
    %a = stablehlo.add %in1, %c1 : tensor<3xf32>
    %b = stablehlo.add %in2, %c2 : tensor<3xf32>
    stablehlo.return %a, %b, %a, %b : tensor<3xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>
  } : (tensor<2x3xf32>, tensor<2x3xf32>, tensor<3xf32>, tensor<3xf32>)
   -> (tensor<2x3xf32>, tensor<2x3xf32>, tensor<3xf32>, tensor<3xf32>)
  return %0#0, %0#1 : tensor<2x3xf32>, tensor<2x3xf32>
}

// Shape-changing scan (output shape != input shape): falls back to the
// conservative rule that requires replication on the scan dim and every
// non-scan dim of every operand and result.
// CHECK-LABEL: func @scan_2d_shape_changing
func.func @scan_2d_shape_changing(%input: tensor<10xf32>, %init: tensor<f32>)
    -> tensor<10x3xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i], [])->([i, j], []) {i=10, j=3} need_replication={i, j}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=0 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<f32>, %carry0: tensor<f32>):
    %1 = stablehlo.broadcast_in_dim %input0, dims = [] : (tensor<f32>) -> tensor<3xf32>
    stablehlo.return %1, %carry0 : tensor<3xf32>, tensor<f32>
  } : (tensor<10xf32>, tensor<f32>) -> (tensor<10x3xf32>, tensor<f32>)
  return %0#0 : tensor<10x3xf32>
}

// An associative, shape-preserving scan whose body is not pointwise (the
// reverse couples the slice elements): the scan dim stays partitionable,
// since sharding it never changes the slice shapes, but the non-scan dims
// need replication because the body cannot be evaluated on slices of them.
// CHECK-LABEL: func @scan_2d_non_elementwise_body
func.func @scan_2d_non_elementwise_body(%input: tensor<3x2xf32>, %init: tensor<3xf32>)
    -> tensor<3x2xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i])->([i, j], [i]) {i=3, j=2} need_replication={i} permutation={j}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=1 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<3xf32>, %carry0: tensor<3xf32>):
    %1 = stablehlo.reverse %input0, dims = [0] : tensor<3xf32>
    %2 = stablehlo.add %1, %carry0 : tensor<3xf32>
    stablehlo.return %2, %2 : tensor<3xf32>, tensor<3xf32>
  } : (tensor<3x2xf32>, tensor<3xf32>) -> (tensor<3x2xf32>, tensor<3xf32>)
  return %0#0 : tensor<3x2xf32>
}

// Scalar constants and broadcasts of scalars are rebuildable alongside
// elementwise ops, so they keep the scan partitionable.
// CHECK-LABEL: func @scan_2d_scalar_broadcast_body
func.func @scan_2d_scalar_broadcast_body(%input: tensor<3x2xf32>, %init: tensor<3xf32>)
    -> tensor<3x2xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i])->([i, j], [i]) {i=3, j=2} permutation={j}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=1 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<3xf32>, %carry0: tensor<3xf32>):
    %cst = stablehlo.constant dense<1.0> : tensor<f32>
    %b = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %1 = stablehlo.multiply %input0, %b : tensor<3xf32>
    %2 = stablehlo.add %1, %carry0 : tensor<3xf32>
    stablehlo.return %2, %2 : tensor<3xf32>, tensor<3xf32>
  } : (tensor<3x2xf32>, tensor<3xf32>) -> (tensor<3x2xf32>, tensor<3xf32>)
  return %0#0 : tensor<3x2xf32>
}

// A constant that is not a scalar cannot be rebuilt for per-shard slice
// shapes, so the body is not pointwise: the non-scan dim needs replication
// while the scan dim stays partitionable.
// CHECK-LABEL: func @scan_2d_non_scalar_constant_body
func.func @scan_2d_non_scalar_constant_body(%input: tensor<3x2xf32>, %init: tensor<3xf32>)
    -> tensor<3x2xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i])->([i, j], [i]) {i=3, j=2} need_replication={i} permutation={j}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=1 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<3xf32>, %carry0: tensor<3xf32>):
    %cst = stablehlo.constant dense<1.0> : tensor<3xf32>
    %1 = stablehlo.add %input0, %cst : tensor<3xf32>
    %2 = stablehlo.add %1, %carry0 : tensor<3xf32>
    stablehlo.return %2, %2 : tensor<3xf32>, tensor<3xf32>
  } : (tensor<3x2xf32>, tensor<3xf32>) -> (tensor<3x2xf32>, tensor<3xf32>)
  return %0#0 : tensor<3x2xf32>
}

// A same-shape select (with its predicate) applies pointwise, matching the
// partitioner's body analysis, so the non-scan dim stays pass-through.
// CHECK-LABEL: func @scan_2d_select_body
func.func @scan_2d_select_body(%input: tensor<3x2xf32>, %init: tensor<3xf32>)
    -> tensor<3x2xf32> {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i])->([i, j], [i]) {i=3, j=2} permutation={j}>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=1 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<3xf32>, %carry0: tensor<3xf32>):
    %cmp = stablehlo.compare GT, %input0, %carry0 : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xi1>
    %sel = stablehlo.select %cmp, %input0, %carry0 : tensor<3xi1>, tensor<3xf32>
    stablehlo.return %sel, %sel : tensor<3xf32>, tensor<3xf32>
  } : (tensor<3x2xf32>, tensor<3xf32>) -> (tensor<3x2xf32>, tensor<3xf32>)
  return %0#0 : tensor<3x2xf32>
}

// Multi-input scan whose inputs have different ranks: the shape-preserving
// mapping would index the lower-rank input out of bounds, so the rule falls
// back to the conservative all-need-replication form.
// CHECK-LABEL: func @scan_multi_input_mixed_ranks
func.func @scan_multi_input_mixed_ranks(
    %input1: tensor<4x3x7xf32>, %input2: tensor<4x5xf32>,
    %init1: tensor<3x7xf32>, %init2: tensor<5xf32>)
    -> (tensor<4x3x7xf32>, tensor<4x5xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k], [i, l], [m, n], [o])->([i, p, q], [i, r], [s, t], [u]) {i=4, j=3, k=7, l=5, m=3, n=7, o=5, p=3, q=7, r=5, s=3, t=7, u=5} need_replication={i, j, k, l, m, n, o, p, q, r, s, t, u}>
  %0:4 = mhlo.scan (%input1, %input2) inits (%init1, %init2) dimension=0 attributes {
      is_associative = true
  } {
  ^bb0(%in1: tensor<3x7xf32>, %in2: tensor<5xf32>, %c1: tensor<3x7xf32>, %c2: tensor<5xf32>):
    %a = stablehlo.add %in1, %c1 : tensor<3x7xf32>
    %b = stablehlo.add %in2, %c2 : tensor<5xf32>
    stablehlo.return %a, %b, %a, %b : tensor<3x7xf32>, tensor<5xf32>, tensor<3x7xf32>, tensor<5xf32>
  } : (tensor<4x3x7xf32>, tensor<4x5xf32>, tensor<3x7xf32>, tensor<5xf32>)
   -> (tensor<4x3x7xf32>, tensor<4x5xf32>, tensor<3x7xf32>, tensor<5xf32>)
  return %0#0, %0#1 : tensor<4x3x7xf32>, tensor<4x5xf32>
}

// Multi-input scan whose inputs have equal rank but different non-scan dim
// sizes: mapping one factor across differently sized dims would misdescribe
// the op, so the rule falls back to the conservative all-need-replication form.
// CHECK-LABEL: func @scan_multi_input_mismatched_sizes
func.func @scan_multi_input_mismatched_sizes(
    %input1: tensor<4x3xf32>, %input2: tensor<4x5xf32>,
    %init1: tensor<3xf32>, %init2: tensor<5xf32>)
    -> (tensor<4x3xf32>, tensor<4x5xf32>) {
  // CHECK: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, k], [l], [m])->([i, n], [i, o], [p], [q]) {i=4, j=3, k=5, l=3, m=5, n=3, o=5, p=3, q=5} need_replication={i, j, k, l, m, n, o, p, q}>
  %0:4 = mhlo.scan (%input1, %input2) inits (%init1, %init2) dimension=0 attributes {
      is_associative = true
  } {
  ^bb0(%in1: tensor<3xf32>, %in2: tensor<5xf32>, %c1: tensor<3xf32>, %c2: tensor<5xf32>):
    %a = stablehlo.add %in1, %c1 : tensor<3xf32>
    %b = stablehlo.add %in2, %c2 : tensor<5xf32>
    stablehlo.return %a, %b, %a, %b : tensor<3xf32>, tensor<5xf32>, tensor<3xf32>, tensor<5xf32>
  } : (tensor<4x3xf32>, tensor<4x5xf32>, tensor<3xf32>, tensor<5xf32>)
   -> (tensor<4x3xf32>, tensor<4x5xf32>, tensor<3xf32>, tensor<5xf32>)
  return %0#0, %0#1 : tensor<4x3xf32>, tensor<4x5xf32>
}

// Dynamically shaped mhlo.scan skips rule attachment cleanly.
// CHECK-LABEL: func @scan_dynamic_shape_no_rule
// CHECK-SAME: (%[[INPUT:.*]]: tensor<?x3xf32>, %[[INIT:.*]]: tensor<3xf32>) -> tensor<?x3xf32>
func.func @scan_dynamic_shape_no_rule(%input: tensor<?x3xf32>, %init: tensor<3xf32>)
    -> tensor<?x3xf32> {
  // CHECK-NEXT: %[[SCAN:.*]]:2 = mhlo.scan(%[[INPUT]]) inits (%[[INIT]]) dimension=0 attributes {is_associative = true} {
  // CHECK-NEXT: ^bb0(%[[IN0:.*]]: tensor<3xf32>, %[[CARRY0:.*]]: tensor<3xf32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[IN0]], %[[CARRY0]] {sdy.sharding_rule = #sdy.op_sharding_rule<([i], [i])->([i]) {i=3}>} : tensor<3xf32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]], %[[ADD]] : tensor<3xf32>, tensor<3xf32>
  // CHECK-NEXT: } : (tensor<?x3xf32>, tensor<3xf32>) -> (tensor<?x3xf32>, tensor<3xf32>)
  // CHECK-NEXT: return %[[SCAN]]#0 : tensor<?x3xf32>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=0 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<3xf32>, %carry0: tensor<3xf32>):
    %1 = stablehlo.add %input0, %carry0 : tensor<3xf32>
    stablehlo.return %1, %1 : tensor<3xf32>, tensor<3xf32>
  } : (tensor<?x3xf32>, tensor<3xf32>) -> (tensor<?x3xf32>, tensor<3xf32>)
  return %0#0 : tensor<?x3xf32>
}

// 0-operand mhlo.scan skips rule attachment cleanly (OpShardingRuleAttr
// requires at least one operand).
// CHECK-LABEL: func @scan_zero_operands_no_rule
// CHECK-SAME: () -> tensor<4x3xf32>
func.func @scan_zero_operands_no_rule() -> tensor<4x3xf32> {
  // CHECK-NEXT: %[[SCAN:.*]] = mhlo.scan() inits () dimension=0 attributes {scan_dim_size = 4 : i64} {
  // CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<3xf32>
  // CHECK-NEXT:   stablehlo.return %[[CST]] : tensor<3xf32>
  // CHECK-NEXT: } : () -> tensor<4x3xf32>
  // CHECK-NEXT: return %[[SCAN]] : tensor<4x3xf32>
  %0 = mhlo.scan () inits () dimension=0 attributes {
      scan_dim_size = 4 : i64
  } {
  ^bb0:
    %cst = stablehlo.constant dense<1.0> : tensor<3xf32>
    stablehlo.return %cst : tensor<3xf32>
  } : () -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}

// 0-result mhlo.scan skips rule attachment cleanly (OpShardingRuleAttr
// requires at least one result).
// CHECK-LABEL: func @scan_zero_results_no_rule
// CHECK-SAME: (%[[INPUT:.*]]: tensor<4x3xf32>)
func.func @scan_zero_results_no_rule(%input: tensor<4x3xf32>) {
  // CHECK-NEXT: mhlo.scan(%[[INPUT]]) inits () dimension=0 {
  // CHECK-NEXT: ^bb0(%[[IN0:.*]]: tensor<3xf32>):
  // CHECK-NEXT:   stablehlo.return
  // CHECK-NEXT: } : (tensor<4x3xf32>) -> ()
  // CHECK-NEXT: return
  mhlo.scan (%input) inits () dimension=0 {
  ^bb0(%input0: tensor<3xf32>):
    stablehlo.return
  } : (tensor<4x3xf32>) -> ()
  return
}

// Carry shape/rank differs from init while input/output/init match the
// shape-preserving pattern: falls back to the conservative all-need-replication
// rule with exact dim sizes instead of indexing carry out of bounds.
// CHECK-LABEL: func @scan_mismatched_carry_shape
// CHECK-SAME: (%[[INPUT:.*]]: tensor<4x3x7xf32>, %[[INIT:.*]]: tensor<3x7xf32>) -> (tensor<4x3x7xf32>, tensor<5xf32>)
func.func @scan_mismatched_carry_shape(
    %input: tensor<4x3x7xf32>, %init: tensor<3x7xf32>)
    -> (tensor<4x3x7xf32>, tensor<5xf32>) {
  // CHECK-NEXT: %[[SCAN:.*]]:2 = mhlo.scan(%[[INPUT]]) inits (%[[INIT]]) dimension=0 attributes {is_associative = true, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k], [l, m])->([i, n, o], [p]) {i=4, j=3, k=7, l=3, m=7, n=3, o=7, p=5} need_replication={i, j, k, l, m, n, o, p}>} {
  // CHECK-NEXT: ^bb0(%[[IN0:.*]]: tensor<3x7xf32>, %[[CARRY0:.*]]: tensor<3x7xf32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[IN0]], %[[CARRY0]] {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j])->([i, j]) {i=3, j=7}>} : tensor<3x7xf32>
  // CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<5xf32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]], %[[CST]] : tensor<3x7xf32>, tensor<5xf32>
  // CHECK-NEXT: } : (tensor<4x3x7xf32>, tensor<3x7xf32>) -> (tensor<4x3x7xf32>, tensor<5xf32>)
  // CHECK-NEXT: return %[[SCAN]]#0, %[[SCAN]]#1 : tensor<4x3x7xf32>, tensor<5xf32>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=0 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<3x7xf32>, %carry0: tensor<3x7xf32>):
    %1 = stablehlo.add %input0, %carry0 : tensor<3x7xf32>
    %cst = stablehlo.constant dense<0.0> : tensor<5xf32>
    stablehlo.return %1, %cst : tensor<3x7xf32>, tensor<5xf32>
  } : (tensor<4x3x7xf32>, tensor<3x7xf32>) -> (tensor<4x3x7xf32>, tensor<5xf32>)
  return %0#0, %0#1 : tensor<4x3x7xf32>, tensor<5xf32>
}

// Non-shape-preserving scan with dimension=1 and rank-2 init/carry: skips
// dim == scanDim only on inputs and outputs while still mapping dim 1 on init
// and carry as need_replication.
// CHECK-LABEL: func @scan_non_shape_preserving_dim_1
// CHECK-SAME: (%[[INPUT:.*]]: tensor<3x4x5xf32>, %[[INIT:.*]]: tensor<6x7xf32>) -> (tensor<3x4x9xf32>, tensor<6x7xf32>)
func.func @scan_non_shape_preserving_dim_1(
    %input: tensor<3x4x5xf32>, %init: tensor<6x7xf32>)
    -> (tensor<3x4x9xf32>, tensor<6x7xf32>) {
  // CHECK-NEXT: %[[SCAN:.*]]:2 = mhlo.scan(%[[INPUT]]) inits (%[[INIT]]) dimension=1 attributes {is_associative = true, sdy.sharding_rule = #sdy.op_sharding_rule<([j, i, k], [l, m])->([n, i, o], [p, q]) {i=4, j=3, k=5, l=6, m=7, n=3, o=9, p=6, q=7} need_replication={i, j, k, l, m, n, o, p, q}>} {
  // CHECK-NEXT: ^bb0(%[[IN0:.*]]: tensor<3x5xf32>, %[[CARRY0:.*]]: tensor<6x7xf32>):
  // CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<3x9xf32>
  // CHECK-NEXT:   stablehlo.return %[[CST]], %[[CARRY0]] : tensor<3x9xf32>, tensor<6x7xf32>
  // CHECK-NEXT: } : (tensor<3x4x5xf32>, tensor<6x7xf32>) -> (tensor<3x4x9xf32>, tensor<6x7xf32>)
  // CHECK-NEXT: return %[[SCAN]]#0, %[[SCAN]]#1 : tensor<3x4x9xf32>, tensor<6x7xf32>
  %0:2 = mhlo.scan (%input) inits (%init) dimension=1 attributes {
      is_associative = true
  } {
  ^bb0(%input0: tensor<3x5xf32>, %carry0: tensor<6x7xf32>):
    %cst = stablehlo.constant dense<0.0> : tensor<3x9xf32>
    stablehlo.return %cst, %carry0 : tensor<3x9xf32>, tensor<6x7xf32>
  } : (tensor<3x4x5xf32>, tensor<6x7xf32>) -> (tensor<3x4x9xf32>, tensor<6x7xf32>)
  return %0#0, %0#1 : tensor<3x4x9xf32>, tensor<6x7xf32>
}

// 0-input scan with non-empty init and output: uses the first output to
// determine the scan dimension size and marks all dimensions need_replication.
// CHECK-LABEL: func @scan_zero_inputs_with_init_and_output
// CHECK-SAME: (%[[INIT:.*]]: tensor<5xf32>) -> (tensor<4x3xf32>, tensor<5xf32>)
func.func @scan_zero_inputs_with_init_and_output(%init: tensor<5xf32>)
    -> (tensor<4x3xf32>, tensor<5xf32>) {
  // CHECK-NEXT: %[[SCAN:.*]]:2 = mhlo.scan() inits (%[[INIT]]) dimension=0 attributes {scan_dim_size = 4 : i64, sdy.sharding_rule = #sdy.op_sharding_rule<([j])->([i, k], [l]) {i=4, j=5, k=3, l=5} need_replication={i, j, k, l}>} {
  // CHECK-NEXT: ^bb0(%[[CARRY0:.*]]: tensor<5xf32>):
  // CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<3xf32>
  // CHECK-NEXT:   stablehlo.return %[[CST]], %[[CARRY0]] : tensor<3xf32>, tensor<5xf32>
  // CHECK-NEXT: } : (tensor<5xf32>) -> (tensor<4x3xf32>, tensor<5xf32>)
  // CHECK-NEXT: return %[[SCAN]]#0, %[[SCAN]]#1 : tensor<4x3xf32>, tensor<5xf32>
  %0:2 = mhlo.scan () inits (%init) dimension=0 attributes {
      scan_dim_size = 4 : i64
  } {
  ^bb0(%carry0: tensor<5xf32>):
    %cst = stablehlo.constant dense<1.0> : tensor<3xf32>
    stablehlo.return %cst, %carry0 : tensor<3xf32>, tensor<5xf32>
  } : (tensor<5xf32>) -> (tensor<4x3xf32>, tensor<5xf32>)
  return %0#0, %0#1 : tensor<4x3xf32>, tensor<5xf32>
}
