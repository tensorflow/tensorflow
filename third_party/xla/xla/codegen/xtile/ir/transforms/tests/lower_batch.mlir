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
// RUN: emitters_opt %s -xtile-lower-batch -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: @indirect_extract_and_ops
// CHECK-SAME: (%[[IDX:.*]]: tensor<4xi32>, %[[SRC:.*]]: memref<200x64xf32>, %[[BIAS:.*]]: tensor<32x1xf32>, %[[OFF:.*]]: index)
func.func @indirect_extract_and_ops(
    %idx: tensor<4xi32>, %src: memref<200x64xf32>, %bias: tensor<32x1xf32>,
    %off: index) -> tensor<4x32x1xf32> {
  %0 = xtile.batch (%idx) sizes = [4] : (tensor<4xi32>) -> (tensor<4x32x1xf32>) {
  ^bb0(%iv: index, %i: i32):
    %i_idx = arith.index_cast %i : i32 to index
    %tile = xtile.extract %src[%i_idx, %off][1, 32][1, 1]
      : memref<200x64xf32> -> tensor<1x32xf32>
    %t = stablehlo.transpose %tile, dims = [1, 0]
      : (tensor<1x32xf32>) -> tensor<32x1xf32>
    %sum = arith.addf %t, %bias : tensor<32x1xf32>
    xtile.yield %sum : tensor<32x1xf32>
  }
  return %0 : tensor<4x32x1xf32>
}
// CHECK-NOT: xtile.batch
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[IDX]], %[[OFF]] : tensor<4xi32>, index]
// CHECK-SAME: strides = [1, 1]
// CHECK-SAME: batch_bounds = [4]
// CHECK-SAME: index_batch_dims = [0]
// CHECK-SAME: memref<200x64xf32> -> tensor<4x1x32xf32>
// CHECK: %[[T:.*]] = stablehlo.transpose %[[G]], dims = [0, 2, 1] : (tensor<4x1x32xf32>) -> tensor<4x32x1xf32>
// CHECK: %[[B:.*]] = stablehlo.broadcast_in_dim %[[BIAS]], dims = [1, 2] : (tensor<32x1xf32>) -> tensor<4x32x1xf32>
// CHECK: %[[S:.*]] = arith.addf %[[T]], %[[B]] : tensor<4x32x1xf32>
// CHECK: return %[[S]]

// -----

// CHECK-LABEL: @rank_reducing_extract
// CHECK-SAME: (%[[IDX:.*]]: tensor<4xi32>, %[[SRC:.*]]: memref<200x64xf32>, %[[OFF:.*]]: index)
func.func @rank_reducing_extract(
    %idx: tensor<4xi32>, %src: memref<200x64xf32>, %off: index)
    -> tensor<4x32xf32> {
  %0 = xtile.batch (%idx) sizes = [4] : (tensor<4xi32>) -> (tensor<4x32xf32>) {
  ^bb0(%iv: index, %i: i32):
    %i_idx = arith.index_cast %i : i32 to index
    %tile = xtile.extract %src[%i_idx, %off][1, 32][1, 1]
      : memref<200x64xf32> -> tensor<32xf32>
    xtile.yield %tile : tensor<32xf32>
  }
  return %0 : tensor<4x32xf32>
}
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[IDX]], %[[OFF]] : tensor<4xi32>, index]
// CHECK-SAME: memref<200x64xf32> -> tensor<4x1x32xf32>
// CHECK: %[[R:.*]] = stablehlo.reshape %[[G]] : (tensor<4x1x32xf32>) -> tensor<4x32xf32>
// CHECK: return %[[R]]

// -----

// CHECK: #[[$MAP:.*]] = #xla.indexing_map<"(d0) -> (d0 * 2), domain: d0 in [0, 3]">
// CHECK-LABEL: @windowed_apply_indexing
// CHECK-SAME: (%[[SRC:.*]]: memref<32xf32>, %[[BASE:.*]]: index)
func.func @windowed_apply_indexing(
    %src: memref<32xf32>, %base: index) -> tensor<4x8xf32> {
  %0 = xtile.batch () sizes = [3] : () -> (tensor<4x8xf32>) {
  ^bb0(%iv: index):
    %off = xla.apply_indexing #xla.indexing_map<
        "(d0)[s0] -> (d0 * 2 + s0 * 2), domain: d0 in [0, 3], s0 in [0, 2]">(
        %base)[%iv]
    %tile = xtile.extract %src[%off][8][2] : memref<32xf32> -> tensor<8xf32>
    xtile.yield %tile : tensor<8xf32>
  }
  return %0 : tensor<4x8xf32>
}
// CHECK: %[[BOFF:.*]] = xla.apply_indexing #[[$MAP]](%[[BASE]])
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[BOFF]] : index]
// CHECK-SAME: strides = [2]
// CHECK-SAME: batch_bounds = [3]
// CHECK-SAME: window_dims = [0]
// CHECK-SAME: window_steps = [2]
// CHECK-SAME: memref<32xf32> -> tensor<4x8xf32>
// CHECK: return %[[G]]

// -----

// CHECK-LABEL: @nested_2d_window
// CHECK-SAME: (%[[SRC:.*]]: memref<16x16xf32>, %[[O0:.*]]: index, %[[O1:.*]]: index)
func.func @nested_2d_window(
    %src: memref<16x16xf32>, %o0: index, %o1: index) -> tensor<4x4x8x8xf32> {
  %outer = xtile.batch () sizes = [3] : () -> (tensor<4x4x8x8xf32>) {
  ^bb0(%w0: index):
    %inner = xtile.batch () sizes = [3] : () -> (tensor<4x8x8xf32>) {
    ^bb0(%w1: index):
      %a0 = arith.addi %o0, %w0 : index
      %a1 = arith.addi %o1, %w1 : index
      %tile = xtile.extract %src[%a0, %a1][8, 8][1, 1]
        : memref<16x16xf32> -> tensor<8x8xf32>
      xtile.yield %tile : tensor<8x8xf32>
    }
    xtile.yield %inner : tensor<4x8x8xf32>
  }
  return %outer : tensor<4x4x8x8xf32>
}
// CHECK-NOT: xtile.batch
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[O0]], %[[O1]] : index, index]
// CHECK-SAME: strides = [1, 1]
// CHECK-SAME: batch_bounds = [3, 3]
// CHECK-SAME: window_dims = [0, 1]
// CHECK-SAME: window_steps = [1, 1]
// CHECK-SAME: memref<16x16xf32> -> tensor<4x4x8x8xf32>
// CHECK: return %[[G]]

// -----

// Indirect outer batch wrapping a windowed inner batch inserts the indirect
// axis after existing window axes and transposes it back to dim 0.
// CHECK-LABEL: @indirect_outside_window
// CHECK-SAME: (%[[IDX:.*]]: tensor<8xi32>, %[[SRC:.*]]: memref<100x64xf32>, %[[OFF:.*]]: index)
func.func @indirect_outside_window(
    %idx: tensor<8xi32>, %src: memref<100x64xf32>, %off: index)
    -> tensor<8x4x1x8xf32> {
  %outer = xtile.batch (%idx) sizes = [8]
      : (tensor<8xi32>) -> (tensor<8x4x1x8xf32>) {
  ^bb0(%iv: index, %i: i32):
    %i_idx = arith.index_cast %i : i32 to index
    %inner = xtile.batch () sizes = [3] : () -> (tensor<4x1x8xf32>) {
    ^bb0(%w: index):
      %o = arith.addi %off, %w : index
      %tile = xtile.extract %src[%i_idx, %o][1, 8][1, 1]
        : memref<100x64xf32> -> tensor<1x8xf32>
      xtile.yield %tile : tensor<1x8xf32>
    }
    xtile.yield %inner : tensor<4x1x8xf32>
  }
  return %outer : tensor<8x4x1x8xf32>
}
// CHECK-NOT: xtile.batch
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[IDX]], %[[OFF]] : tensor<8xi32>, index]
// CHECK-SAME: strides = [1, 1]
// CHECK-SAME: batch_bounds = [3, 8]
// CHECK-SAME: index_batch_dims = [1]
// CHECK-SAME: window_dims = [1]
// CHECK-SAME: window_steps = [1]
// CHECK-SAME: memref<100x64xf32> -> tensor<4x8x1x8xf32>
// CHECK: %[[T:.*]] = stablehlo.transpose %[[G]], dims = [1, 0, 2, 3] : (tensor<4x8x1x8xf32>) -> tensor<8x4x1x8xf32>
// CHECK: return %[[T]]

// -----

// CHECK-LABEL: @nested_2d_indirect
// CHECK-SAME: (%[[IDX:.*]]: tensor<4x8xi32>, %[[SRC:.*]]: memref<100x16xf32>, %[[OFF:.*]]: index)
func.func @nested_2d_indirect(
    %idx: tensor<4x8xi32>, %src: memref<100x16xf32>, %off: index)
    -> tensor<4x8x1x16xf32> {
  %outer = xtile.batch (%idx) sizes = [4]
      : (tensor<4x8xi32>) -> (tensor<4x8x1x16xf32>) {
  ^bb0(%iv0: index, %row: tensor<8xi32>):
    %inner = xtile.batch (%row) sizes = [8]
        : (tensor<8xi32>) -> (tensor<8x1x16xf32>) {
    ^bb0(%iv1: index, %i: i32):
      %i_idx = arith.index_cast %i : i32 to index
      %tile = xtile.extract %src[%i_idx, %off][1, 16][1, 1]
        : memref<100x16xf32> -> tensor<1x16xf32>
      xtile.yield %tile : tensor<1x16xf32>
    }
    xtile.yield %inner : tensor<8x1x16xf32>
  }
  return %outer : tensor<4x8x1x16xf32>
}
// CHECK-NOT: xtile.batch
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[IDX]], %[[OFF]] : tensor<4x8xi32>, index]
// CHECK-SAME: batch_bounds = [4, 8]
// CHECK-SAME: index_batch_dims = [0, 1]
// CHECK-SAME: memref<100x16xf32> -> tensor<4x8x1x16xf32>
// CHECK: return %[[G]]

// -----

// CHECK-LABEL: @unbatched_yield_and_data_ops
// CHECK-SAME: (%[[X:.*]]: tensor<4x8xf32>, %[[COND:.*]]: tensor<4xi1>)
func.func @unbatched_yield_and_data_ops(
    %x: tensor<4x8xf32>, %cond: tensor<4xi1>)
    -> (tensor<4x8xf32>, tensor<4xf32>, tensor<4x2x4xf32>) {
  %zero = arith.constant 0.0 : f32
  %c = stablehlo.constant dense<1.0> : tensor<8xf32>
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %r0, %r1, %r2 = xtile.batch (%x, %cond) sizes = [4]
      : (tensor<4x8xf32>, tensor<4xi1>)
      -> (tensor<4x8xf32>, tensor<4xf32>, tensor<4x2x4xf32>) {
  ^bb0(%iv: index, %row: tensor<8xf32>, %p: i1):
    %m = xtile.mask %row bounds [6], %zero : tensor<8xf32>
    %sel = arith.select %p, %m, %c : tensor<8xf32>
    %red = stablehlo.reduce(%sel init: %init) across dimensions = [0]
        : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
      reducer(%a: tensor<f32>, %b: tensor<f32>) {
        %s = stablehlo.add %a, %b : tensor<f32>
        stablehlo.return %s : tensor<f32>
      }
    %sh = stablehlo.reshape %sel : (tensor<8xf32>) -> tensor<2x4xf32>
    xtile.yield %c, %red, %sh : tensor<8xf32>, tensor<f32>, tensor<2x4xf32>
  }
  return %r0, %r1, %r2 : tensor<4x8xf32>, tensor<4xf32>, tensor<4x2x4xf32>
}
// CHECK: %[[MASK:.*]] = xtile.mask %[[X]] bounds [4, 6]
// CHECK: %[[CB:.*]] = stablehlo.broadcast_in_dim
// CHECK-SAME: dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
// CHECK: %[[PB:.*]] = stablehlo.broadcast_in_dim %[[COND]], dims = [0] : (tensor<4xi1>) -> tensor<4x8xi1>
// CHECK: %[[SEL:.*]] = arith.select %[[PB]], %[[MASK]], %[[CB]] : tensor<4x8xi1>, tensor<4x8xf32>
// CHECK: %[[RED:.*]] = stablehlo.reduce(%[[SEL]]
// CHECK-SAME: across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK: %[[SH:.*]] = stablehlo.reshape %[[SEL]] : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
// CHECK: %[[CY:.*]] = stablehlo.broadcast_in_dim
// CHECK-SAME: dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
// CHECK: return %[[CY]], %[[RED]], %[[SH]]

// -----

// CHECK-LABEL: @batched_gather_referencing_window_axis
// CHECK-SAME: (%[[SRC:.*]]: memref<16x16xf32>, %[[IDX:.*]]: tensor<8x4xi32>, %[[OFF0:.*]]: index)
func.func @batched_gather_referencing_window_axis(
    %src: memref<16x16xf32>, %idx: tensor<8x4xi32>, %off0: index)
    -> tensor<8x4x1x8xf32> {
  %0 = xtile.batch (%idx) sizes = [8]
      : (tensor<8x4xi32>) -> (tensor<8x4x1x8xf32>) {
  ^bb0(%iv: index, %win_off: tensor<4xi32>):
    %g = xtile.gather %src[%off0, %win_off : index, tensor<4xi32>] <
      strides = [1, 1],
      batch_bounds = [3],
      index_batch_dims = [0],
      window_dims = [0],
      window_steps = [1]
    > : memref<16x16xf32> -> tensor<4x1x8xf32>
    xtile.yield %g : tensor<4x1x8xf32>
  }
  return %0 : tensor<8x4x1x8xf32>
}
// CHECK-NOT: xtile.batch
// CHECK: %[[TIDX:.*]] = stablehlo.transpose %[[IDX]], dims = [1, 0] : (tensor<8x4xi32>) -> tensor<4x8xi32>
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[OFF0]], %[[TIDX]] : index, tensor<4x8xi32>]
// CHECK-SAME: batch_bounds = [3, 8]
// CHECK-SAME: index_batch_dims = [0, 1]
// CHECK-SAME: window_dims = [0]
// CHECK-SAME: window_steps = [1]
// CHECK-SAME: memref<16x16xf32> -> tensor<4x8x1x8xf32>
// CHECK: %[[T:.*]] = stablehlo.transpose %[[G]], dims = [1, 0, 2, 3] : (tensor<4x8x1x8xf32>) -> tensor<8x4x1x8xf32>
// CHECK: return %[[T]]

// -----

// CHECK-LABEL: @index_castui_zero_extends
// CHECK-SAME: (%[[IDX:.*]]: tensor<4xi8>, %[[SRC:.*]]: memref<512xf32>)
func.func @index_castui_zero_extends(
    %idx: tensor<4xi8>, %src: memref<512xf32>) -> tensor<4x1xf32> {
  %0 = xtile.batch (%idx) sizes = [4] : (tensor<4xi8>) -> (tensor<4x1xf32>) {
  ^bb0(%iv: index, %i: i8):
    %i_idx = arith.index_castui %i : i8 to index
    %tile = xtile.extract %src[%i_idx][1][1] : memref<512xf32> -> tensor<1xf32>
    xtile.yield %tile : tensor<1xf32>
  }
  return %0 : tensor<4x1xf32>
}
// CHECK: %[[EXT:.*]] = arith.extui %[[IDX]] : tensor<4xi8> to tensor<4xi64>
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[EXT]] : tensor<4xi64>]
// CHECK-SAME: memref<512xf32> -> tensor<4x1xf32>
// CHECK: return %[[G]]

// -----

// CHECK-LABEL: @narrow_idx_with_base
// CHECK-SAME: (%[[IDX:.*]]: tensor<4xi8>, %[[SRC:.*]]: memref<512xf32>)
func.func @narrow_idx_with_base(
    %idx: tensor<4xi8>, %src: memref<512xf32>) -> tensor<4x1xf32> {
  %c200 = arith.constant 200 : index
  %0 = xtile.batch (%idx) sizes = [4] : (tensor<4xi8>) -> (tensor<4x1xf32>) {
  ^bb0(%iv: index, %i: i8):
    %i_idx = arith.index_cast %i : i8 to index
    %off = arith.addi %i_idx, %c200 : index
    %tile = xtile.extract %src[%off][1][1] : memref<512xf32> -> tensor<1xf32>
    xtile.yield %tile : tensor<1xf32>
  }
  return %0 : tensor<4x1xf32>
}
// CHECK: %[[C200:.*]] = arith.constant 200 : index
// CHECK: %[[EXT:.*]] = arith.extsi %[[IDX]] : tensor<4xi8> to tensor<4xi64>
// CHECK: %[[BASE:.*]] = arith.index_cast %[[C200]] : index to i64
// CHECK: %[[ADD:.*]] = arith.addi %[[EXT]], {{.*}} : tensor<4xi64>
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[ADD]] : tensor<4xi64>]
// CHECK: return %[[G]]

// -----

// CHECK-LABEL: @index_cast_to_i1
func.func @index_cast_to_i1() -> tensor<4xi1> {
  %0 = xtile.batch () sizes = [4] : () -> (tensor<4xi1>) {
  ^bb0(%iv: index):
    %b = arith.index_cast %iv : index to i1
    xtile.yield %b : i1
  }
  return %0 : tensor<4xi1>
}
// CHECK: %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<4xi32>
// CHECK: %[[TRUNC:.*]] = arith.trunci %[[IOTA]] : tensor<4xi32> to tensor<4xi1>
// CHECK: return %[[TRUNC]]

// -----

func.func @batched_index_from_elements_unsupported() -> tensor<4xi32> {
  %0 = xtile.batch () sizes = [4] : () -> (tensor<4xi32>) {
  ^bb0(%iv: index):
    // expected-error@+1 {{unsupported op inside xtile.batch: tensor.from_elements}}
    %t = tensor.from_elements %iv : tensor<index>
    %e = tensor.extract %t[] : tensor<index>
    %i = arith.index_cast %e : index to i32
    xtile.yield %i : i32
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batched_reduce_capture_unsupported(
    %x: tensor<4xf32>, %in: tensor<8xf32>) -> tensor<4xf32> {
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %0 = xtile.batch (%x) sizes = [4] : (tensor<4xf32>) -> (tensor<4xf32>) {
  ^bb0(%iv: index, %v: f32):
    %vt = tensor.from_elements %v : tensor<f32>
    // expected-error@+1 {{batched capture inside reduce body in xtile.batch is unsupported}}
    %red = stablehlo.reduce(%in init: %init) across dimensions = [0]
        : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
      reducer(%a: tensor<f32>, %b: tensor<f32>) {
        %s = stablehlo.add %a, %b : tensor<f32>
        %s2 = stablehlo.add %s, %vt : tensor<f32>
        stablehlo.return %s2 : tensor<f32>
      }
    xtile.yield %red : tensor<f32>
  }
  return %0 : tensor<4xf32>
}

// -----

func.func @unsupported_op_inside_batch(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = xtile.batch (%x) sizes = [4] : (tensor<4x8xf32>) -> (tensor<4x8xf32>) {
  ^bb0(%iv: index, %row: tensor<8xf32>):
    %c0 = arith.constant dense<0.0> : tensor<f32>
    // expected-error@+1 {{unsupported op inside xtile.batch: stablehlo.pad}}
    %s = stablehlo.pad %row, %c0, low = [0], high = [0], interior = [0]
      : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
    xtile.yield %s : tensor<8xf32>
  }
  return %0 : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: @index_arith_and_extract_fallback
// CHECK-SAME: (%[[SRC:.*]]: memref<16x16xf32>, %[[BASE:.*]]: index)
func.func @index_arith_and_extract_fallback(
    %src: memref<16x16xf32>, %base: index)
    -> (tensor<4xi32>, tensor<4xi64>, tensor<4x1x1xf32>) {
  %c2 = arith.constant 2 : index
  %r32, %r64, %g = xtile.batch () sizes = [4]
      : () -> (tensor<4xi32>, tensor<4xi64>, tensor<4x1x1xf32>) {
  ^bb0(%iv: index):
    %i32 = arith.index_cast %iv : index to i32
    %i64 = arith.index_cast %iv : index to i64
    %scaled = arith.muli %iv, %c2 : index
    %sub = arith.subi %base, %scaled : index
    %tile = xtile.extract %src[%sub, %iv][1, 1][1, 1]
      : memref<16x16xf32> -> tensor<1x1xf32>
    xtile.yield %i32, %i64, %tile : i32, i64, tensor<1x1xf32>
  }
  return %r32, %r64, %g : tensor<4xi32>, tensor<4xi64>, tensor<4x1x1xf32>
}
// CHECK: %[[IOTA0:.*]] = stablehlo.iota dim = 0 : tensor<4xi32>
// CHECK: %[[IOTA1:.*]] = stablehlo.iota dim = 0 : tensor<4xi32>
// CHECK: %[[EXT64:.*]] = arith.extsi %[[IOTA1]] : tensor<4xi32> to tensor<4xi64>
// CHECK: %[[IOTA2:.*]] = stablehlo.iota dim = 0 : tensor<4xi32>
// CHECK: %[[IOTA2_64:.*]] = arith.extsi %[[IOTA2]] : tensor<4xi32> to tensor<4xi64>
// CHECK: %[[CNEG2:.*]] = arith.constant dense<-2> : tensor<4xi64>
// CHECK: %[[MUL:.*]] = arith.muli %[[IOTA2_64]], %[[CNEG2]] : tensor<4xi64>
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%{{.*}}, %{{.*}} : tensor<4xi64>, tensor<4xi32>]
// CHECK-SAME: batch_bounds = [4]
// CHECK-SAME: index_batch_dims = [0, 0]
// CHECK: return %[[IOTA0]], %[[EXT64]], %[[G]]

// -----

// CHECK-LABEL: @dedicated_data_ops_and_stablehlo_select
// CHECK-SAME: (%[[X:.*]]: tensor<4x2xf32>, %[[P:.*]]: tensor<4xi1>)
func.func @dedicated_data_ops_and_stablehlo_select(
    %x: tensor<4x2xf32>, %p: tensor<4xi1>)
    -> (tensor<4x2x2xf32>, tensor<4x4xf32>, tensor<4xf32>, tensor<4x2xf32>) {
  %0, %1, %2, %3 = xtile.batch (%x, %p) sizes = [4]
      : (tensor<4x2xf32>, tensor<4xi1>)
      -> (tensor<4x2x2xf32>, tensor<4x4xf32>, tensor<4xf32>, tensor<4x2xf32>) {
  ^bb0(%iv: index, %row: tensor<2xf32>, %cond: i1):
    %bcast = stablehlo.broadcast_in_dim %row, dims = [0]
      : (tensor<2xf32>) -> tensor<2x2xf32>
    %rev = stablehlo.reverse %row, dims = [0] : tensor<2xf32>
    %cat = stablehlo.concatenate %row, %rev, dim = 0
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
    %t0 = tensor.from_elements %cond : tensor<i1>
    %sel = stablehlo.select %t0, %row, %rev
      : tensor<i1>, tensor<2xf32>
    %c0 = arith.constant 0.0 : f32
    %t1 = tensor.from_elements %c0 : tensor<f32>
    %e1 = tensor.extract %t1[] : tensor<f32>
    %bc = tensor.bitcast %row : tensor<2xf32> to tensor<2xf32>
    %e0 = tensor.extract %t0[] : tensor<i1>
    %sel2 = arith.select %e0, %bc, %sel : tensor<2xf32>
    xtile.yield %bcast, %cat, %e1, %sel2
      : tensor<2x2xf32>, tensor<4xf32>, f32, tensor<2xf32>
  }
  return %0, %1, %2, %3
    : tensor<4x2x2xf32>, tensor<4x4xf32>, tensor<4xf32>, tensor<4x2xf32>
}
// CHECK: stablehlo.broadcast_in_dim %[[X]], dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
// CHECK: stablehlo.reverse %[[X]], dims = [1] : tensor<4x2xf32>
// CHECK: stablehlo.concatenate %[[X]], %{{.*}}, dim = 1 : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
// CHECK: %[[PB:.*]] = stablehlo.broadcast_in_dim %[[P]], dims = [0] : (tensor<4xi1>) -> tensor<4x2xi1>
// CHECK: stablehlo.select %[[PB]], %[[X]], %{{.*}} : tensor<4x2xi1>, tensor<4x2xf32>
// CHECK: tensor.bitcast %[[X]] : tensor<4x2xf32> to tensor<4x2xf32>

// -----

// CHECK-LABEL: @apply_indexing_scaled_sym_and_invariant
// CHECK-SAME: (%[[IDX:.*]]: tensor<4xi32>, %[[SRC:.*]]: memref<32xf32>, %[[S:.*]]: index)
func.func @apply_indexing_scaled_sym_and_invariant(
    %idx: tensor<4xi32>, %src: memref<32xf32>, %s: index) -> tensor<4x1xf32> {
  %0 = xtile.batch (%idx) sizes = [4] : (tensor<4xi32>) -> (tensor<4x1xf32>) {
  ^bb0(%iv: index, %i: i32):
    %ii = arith.index_cast %i : i32 to index
    %off, %inv = xla.apply_indexing #xla.indexing_map<
      "(d0)[s0] -> (d0 * 3 + s0, s0), domain: d0 in [0, 7], s0 in [0, 7]">(
      %ii)[%s]
    %tile = xtile.extract %src[%off][1][1] : memref<32xf32> -> tensor<1xf32>
    %tile2 = xtile.extract %src[%inv][1][1] : memref<32xf32> -> tensor<1xf32>
    %sum = arith.addf %tile, %tile2 : tensor<1xf32>
    xtile.yield %sum : tensor<1xf32>
  }
  return %0 : tensor<4x1xf32>
}
// CHECK-NOT: xla.apply_indexing
// CHECK: %[[EXT:.*]] = arith.extsi %[[IDX]] : tensor<4xi32> to tensor<4xi64>
// CHECK: %[[C3:.*]] = arith.constant dense<3> : tensor<4xi64>
// CHECK: %[[MUL:.*]] = arith.muli %[[EXT]], %[[C3]] : tensor<4xi64>
// CHECK: %[[S64:.*]] = arith.index_cast %[[S]] : index to i64
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%{{.*}} : tensor<4xi64>]
// CHECK: %[[INV_E:.*]] = xtile.extract %[[SRC]][%[[S]]] [1] [1]
// CHECK: arith.addf %[[G]], %{{.*}} : tensor<4x1xf32>

// -----

func.func @apply_indexing_floordiv_by_batched(
    %src: memref<16xf32>, %d: index) -> tensor<4x1xf32> {
  %0 = xtile.batch () sizes = [4] : () -> (tensor<4x1xf32>) {
  ^bb0(%iv: index):
    // expected-error@+1 {{non-linear batch index expression in apply_indexing}}
    %off = xla.apply_indexing #xla.indexing_map<
        "(d0)[s0] -> (d0 floordiv s0), domain: d0 in [0, 15], s0 in [1, 4]">(
        %d)[%iv]
    %tile = xtile.extract %src[%off][1][1] : memref<16xf32> -> tensor<1xf32>
    xtile.yield %tile : tensor<1xf32>
  }
  return %0 : tensor<4x1xf32>
}

// -----

// CHECK-LABEL: @window_outside_indirect_and_mixed_gather
// CHECK-SAME: (%[[SRC:.*]]: memref<32x32xf32>, %[[IDX:.*]]: tensor<4xi32>, %[[BIDX:.*]]: tensor<4x4xi32>, %[[OFF:.*]]: index)
func.func @window_outside_indirect_and_mixed_gather(
    %src: memref<32x32xf32>, %idx: tensor<4xi32>, %bidx: tensor<4x4xi32>,
    %off: index) -> (tensor<4x4x1x4xf32>, tensor<4x4x1x4xf32>) {
  %r0, %r1 = xtile.batch (%bidx) sizes = [4]
      : (tensor<4x4xi32>) -> (tensor<4x4x1x4xf32>, tensor<4x4x1x4xf32>) {
  ^bb0(%w: index, %row_idx: tensor<4xi32>):
    %ow = arith.addi %off, %w : index
    %g0 = xtile.gather %src[%idx, %ow : tensor<4xi32>, index] <
      strides = [1, 1],
      batch_bounds = [4],
      index_batch_dims = [0]
    > : memref<32x32xf32> -> tensor<4x1x4xf32>
    %g1 = xtile.gather %src[%row_idx, %ow : tensor<4xi32>, index] <
      strides = [1, 1],
      batch_bounds = [4],
      index_batch_dims = [0]
    > : memref<32x32xf32> -> tensor<4x1x4xf32>
    xtile.yield %g0, %g1 : tensor<4x1x4xf32>, tensor<4x1x4xf32>
  }
  return %r0, %r1 : tensor<4x4x1x4xf32>, tensor<4x4x1x4xf32>
}
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[G0:.*]] = xtile.gather %[[SRC]][%[[IDX]], %[[OFF]] : tensor<4xi32>, index]
// CHECK-SAME: batch_bounds = [4, 4]
// CHECK-SAME: index_batch_dims = [1]
// CHECK-SAME: window_dims = [1]
// CHECK-SAME: window_steps = [1]
// CHECK: %[[G1:.*]] = xtile.gather %[[SRC]][%[[BIDX]], %{{.*}} : tensor<4x4xi32>, tensor<4xi64>]
// CHECK-SAME: batch_bounds = [4, 4]
// CHECK-SAME: index_batch_dims = [0, 1, 0]
// CHECK: return %[[G0]], %[[G1]]

// -----

func.func @invariant_insert_rejected(
    %dst: memref<16xf32>, %val: tensor<4xf32>, %off: index) -> tensor<4xf32> {
  %c = arith.constant 0.0 : f32
  %0 = xtile.batch () sizes = [4] : () -> (tensor<4xf32>) {
  ^bb0(%iv: index):
    // expected-error@+1 {{unsupported op inside xtile.batch: xtile.insert}}
    xtile.insert %val into %dst[%off][4][1] : tensor<4xf32> -> memref<16xf32>
    xtile.yield %c : f32
  }
  return %0 : tensor<4xf32>
}

// -----

func.func private @side_effect()
func.func @unknown_effect_call_rejected() -> tensor<4xf32> {
  %c = arith.constant 0.0 : f32
  %0 = xtile.batch () sizes = [4] : () -> (tensor<4xf32>) {
  ^bb0(%iv: index):
    // expected-error@+1 {{unsupported op inside xtile.batch: func.call}}
    func.call @side_effect() : () -> ()
    xtile.yield %c : f32
  }
  return %0 : tensor<4xf32>
}

// -----

func.func @multi_dim_2d_indirect(
    %idx0: tensor<4x8xi32>, %idx1: tensor<4x8xi32>,
    %src: memref<16x32x8xf32>, %off: index) -> tensor<4x8x1x1x8xf32> {
  %0 = xtile.batch (%idx0, %idx1) sizes = [3, 6]
      : (tensor<4x8xi32>, tensor<4x8xi32>) -> (tensor<4x8x1x1x8xf32>) {
  ^bb0(%iv0: index, %iv1: index, %i0: i32, %i1: i32):
    %a0 = arith.index_cast %i0 : i32 to index
    %a1 = arith.index_cast %i1 : i32 to index
    %tile = xtile.extract %src[%a0, %a1, %off][1, 1, 8][1, 1, 1]
      : memref<16x32x8xf32> -> tensor<1x1x8xf32>
    xtile.yield %tile : tensor<1x1x8xf32>
  }
  return %0 : tensor<4x8x1x1x8xf32>
}
// CHECK-LABEL: @multi_dim_2d_indirect
// CHECK-SAME: (%[[I0:[^:]+]]: tensor<4x8xi32>, %[[I1:[^:]+]]: tensor<4x8xi32>,
// CHECK-SAME: %[[SRC:[^:]+]]: memref<16x32x8xf32>, %[[OFF:[^:]+]]: index)
// CHECK-NOT: xtile.batch
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[I0]], %[[I1]], %[[OFF]]
// CHECK-SAME: : tensor<4x8xi32>, tensor<4x8xi32>, index]
// CHECK-SAME: batch_bounds = [3, 6]
// CHECK-SAME: index_batch_dims = [0, 1, 0, 1]
// CHECK-SAME: memref<16x32x8xf32> -> tensor<4x8x1x1x8xf32>
// CHECK: return %[[G]]

// -----

func.func @multi_dim_2d_window(
    %src: memref<16x16xf32>, %o0: index, %o1: index) -> tensor<4x4x8x8xf32> {
  %0 = xtile.batch () sizes = [3, 3] : () -> (tensor<4x4x8x8xf32>) {
  ^bb0(%w0: index, %w1: index):
    %a0 = arith.addi %o0, %w0 : index
    %a1 = arith.addi %o1, %w1 : index
    %tile = xtile.extract %src[%a0, %a1][8, 8][1, 1]
      : memref<16x16xf32> -> tensor<8x8xf32>
    xtile.yield %tile : tensor<8x8xf32>
  }
  return %0 : tensor<4x4x8x8xf32>
}
// CHECK-LABEL: @multi_dim_2d_window
// CHECK-SAME: (%[[SRC:[^:]+]]: memref<16x16xf32>, %[[O0:[^:]+]]: index,
// CHECK-SAME: %[[O1:[^:]+]]: index)
// CHECK-NOT: xtile.batch
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[O0]], %[[O1]] : index, index]
// CHECK-SAME: batch_bounds = [3, 3]
// CHECK-SAME: window_dims = [0, 1]
// CHECK-SAME: window_steps = [1, 1]
// CHECK-SAME: memref<16x16xf32> -> tensor<4x4x8x8xf32>
// CHECK: return %[[G]]

// -----

func.func @multi_dim_2d_indirect_over_window_and_select(
    %idx: tensor<2x4xi32>, %cond: tensor<2x4xi1>, %zero: tensor<4x8x2xf32>,
    %src: memref<16x32xf32>, %off: index) -> tensor<2x4x4x2x8xf32> {
  %0 = xtile.batch(%idx, %cond) sizes = [2, 3]
      : (tensor<2x4xi32>, tensor<2x4xi1>) -> tensor<2x4x4x2x8xf32> {
  ^bb0(%iv0: index, %iv1: index, %i: i32, %p: i1):
    %ii = arith.index_cast %i : i32 to index
    %g = xtile.gather %src[%off, %ii : index, index] <
      strides = [1, 1],
      batch_bounds = [3],
      index_batch_dims = [],
      window_dims = [0],
      window_steps = [1]
    > : memref<16x32xf32> -> tensor<4x8x2xf32>
    %sel = arith.select %p, %g, %zero : tensor<4x8x2xf32>
    %tr = stablehlo.transpose %sel, dims = [0, 2, 1]
      : (tensor<4x8x2xf32>) -> tensor<4x2x8xf32>
    xtile.yield %tr : tensor<4x2x8xf32>
  }
  return %0 : tensor<2x4x4x2x8xf32>
}
// CHECK-LABEL: @multi_dim_2d_indirect_over_window_and_select
// CHECK-SAME: (%[[IDX:[^:]+]]: tensor<2x4xi32>,
// CHECK-SAME: %[[COND:[^:]+]]: tensor<2x4xi1>,
// CHECK-SAME: %[[ZERO:[^:]+]]: tensor<4x8x2xf32>,
// CHECK-SAME: %[[SRC:[^:]+]]: memref<16x32xf32>, %[[OFF:[^:]+]]: index)
// CHECK-NOT: xtile.batch
// CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[OFF]], %[[IDX]]
// CHECK-SAME: : index, tensor<2x4xi32>]
// CHECK-SAME: batch_bounds = [3, 2, 3]
// CHECK-SAME: index_batch_dims = [1, 2]
// CHECK-SAME: window_dims = [0]
// CHECK-SAME: window_steps = [1]
// CHECK-SAME: memref<16x32xf32> -> tensor<4x2x4x8x2xf32>
// CHECK: %[[GT:.*]] = stablehlo.transpose %[[G]], dims = [1, 2, 0, 3, 4]
// CHECK-SAME: : (tensor<4x2x4x8x2xf32>) -> tensor<2x4x4x8x2xf32>
// CHECK: %[[CB:.*]] = stablehlo.broadcast_in_dim %[[COND]], dims = [0, 1]
// CHECK-SAME: : (tensor<2x4xi1>) -> tensor<2x4x4x8x2xi1>
// CHECK: %[[SEL:.*]] = arith.select %[[CB]], %[[GT]],
// CHECK-SAME: : tensor<2x4x4x8x2xi1>, tensor<2x4x4x8x2xf32>
// CHECK: %[[TR:.*]] = stablehlo.transpose %[[SEL]], dims = [0, 1, 2, 4, 3]
// CHECK-SAME: : (tensor<2x4x4x8x2xf32>) -> tensor<2x4x4x2x8xf32>
// CHECK: return %[[TR]]

// -----

func.func @slice_inside_batch(%x: tensor<4x2x8xi32>) -> tensor<4x1x8xi32> {
  %0 = xtile.batch(%x) sizes = [4] : (tensor<4x2x8xi32>) -> tensor<4x1x8xi32> {
  ^bb0(%iv: index, %row: tensor<2x8xi32>):
    %s = stablehlo.slice %row [1:2, 0:8] : (tensor<2x8xi32>) -> tensor<1x8xi32>
    xtile.yield %s : tensor<1x8xi32>
  }
  return %0 : tensor<4x1x8xi32>
}
// CHECK-LABEL: @slice_inside_batch
// CHECK-SAME: (%[[X:[^:]+]]: tensor<4x2x8xi32>)
// CHECK-NOT: xtile.batch
// CHECK: %[[S:.*]] = stablehlo.slice %[[X]] [0:4, 1:2, 0:8]
// CHECK-SAME: : (tensor<4x2x8xi32>) -> tensor<4x1x8xi32>
// CHECK: return %[[S]]

// -----

func.func @passthrough_block_arg(%in: tensor<4x8xi32>) -> tensor<4x8xi32> {
  %0 = xtile.batch(%in) sizes = [4] : (tensor<4x8xi32>) -> (tensor<4x8xi32>) {
  ^bb0(%iv: index, %row: tensor<8xi32>):
    xtile.yield %row : tensor<8xi32>
  }
  return %0 : tensor<4x8xi32>
}
// CHECK-LABEL: @passthrough_block_arg
// CHECK-SAME: (%[[IN:[^:]+]]: tensor<4x8xi32>)
// CHECK-NOT: xtile.batch
// CHECK: return %[[IN]] : tensor<4x8xi32>

// -----

func.func @nested_batch_out_of_order(
    %x: tensor<4xf32>, %y: tensor<2xf32>, %z: tensor<2xf32>)
    -> tensor<2x4xf32> {
  %outer = xtile.batch(%y, %z) sizes = [2]
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2x4xf32> {
  ^bb0(%iv0: index, %vy: f32, %vz: f32):
    %a = arith.negf %vy : f32
    %b = arith.addf %a, %vz : f32
    %inner = xtile.batch(%x) sizes = [4] : (tensor<4xf32>) -> tensor<4xf32> {
    ^bb1(%iv1: index, %vx: f32):
      %s = arith.addf %vx, %b : f32
      xtile.yield %s : f32
    }
    xtile.yield %inner : tensor<4xf32>
  }
  return %outer : tensor<2x4xf32>
}
// CHECK-LABEL: @nested_batch_out_of_order
// CHECK-SAME: (%[[X:[^:]+]]: tensor<4xf32>, %[[Y:[^:]+]]: tensor<2xf32>,
// CHECK-SAME: %[[Z:[^:]+]]: tensor<2xf32>)
// CHECK-NOT: xtile.batch
// CHECK: %[[NEG:.*]] = arith.negf %[[Y]] : tensor<2xf32>
// CHECK: %[[ADD:.*]] = arith.addf %[[NEG]], %[[Z]] : tensor<2xf32>
// CHECK: %[[BB:.*]] = stablehlo.broadcast_in_dim %[[ADD]], dims = [0]
// CHECK-SAME: (tensor<2xf32>) -> tensor<2x4xf32>
// CHECK: %[[BX:.*]] = stablehlo.broadcast_in_dim %[[X]], dims = [1]
// CHECK-SAME: (tensor<4xf32>) -> tensor<2x4xf32>
// CHECK: %[[OUT:.*]] = arith.addf %[[BX]], %[[BB]] : tensor<2x4xf32>
// CHECK: return %[[OUT]] : tensor<2x4xf32>

// -----

func.func @no_batch_op_skips_dce(%x: f32) -> f32 {
  %dead = arith.negf %x : f32
  return %x : f32
}
// CHECK-LABEL: @no_batch_op_skips_dce
// CHECK-SAME: (%[[X:[^:]+]]: f32)
// CHECK: arith.negf %[[X]] : f32
// CHECK: return %[[X]] : f32
