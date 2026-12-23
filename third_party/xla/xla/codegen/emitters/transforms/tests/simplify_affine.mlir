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
// RUN: emitters_opt --allow-unregistered-dialect %s -split-input-file -xla-simplify-affine | FileCheck %s

func.func @op_and_for_ranges(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %0 = gpu.thread_id  x {xla.range = [0 : index, 127 : index]}
  %1 = gpu.block_id  x {xla.range = [0 : index, 3071 : index]}
  scf.for %arg3 = %c0 to %c4 step %c1 {
    %2 = affine.apply affine_map<()[s0, s1, s2] -> (s0 * 512 + s1 * 4 + s2 + (s1 floordiv 128) + (s2 floordiv 4))>()[%1, %0, %arg3]
    %3 = arith.index_castui %2 : index to i64
    %4 = llvm.getelementptr %arg0[%3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %5 = llvm.load %4 invariant : !llvm.ptr -> f32
    %8 = llvm.getelementptr %arg1[%3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %9 = llvm.load %8 invariant : !llvm.ptr -> f32
    %10 = arith.cmpf oge, %5, %9 : f32
    %11 = llvm.getelementptr %arg2[%3] : (!llvm.ptr, i64) -> !llvm.ptr, i1
    llvm.store %10, %11 : i1, !llvm.ptr
  }
  return
}

// CHECK-LABEL: @op_and_for_ranges
// CHECK-DAG: %[[C512:.*]] = arith.constant 512
// CHECK-DAG: %[[C4:.*]] = arith.constant 4
// CHECK-DAG: %[[TID_X:.*]] = gpu.thread_id x
// CHECK-DAG: %[[BID_X:.*]] = gpu.block_id x
// CHECK:     scf.for %[[I:.*]] =
// CHECK:       %[[BLOCK_OFFSET:.*]] = arith.muli %[[BID_X]], %[[C512]] overflow<nsw>
// CHECK:       %[[THREAD_OFFSET:.*]] = arith.muli %[[TID_X]], %[[C4]] overflow<nsw>
// CHECK:       %[[OFFSET:.*]] = arith.addi %[[BLOCK_OFFSET]], %[[THREAD_OFFSET]] overflow<nsw>
// CHECK:       arith.addi %[[OFFSET]], %[[I]] overflow<nsw>

// -----

func.func @arg_ranges(%arg0: index {xla.range = [0 : index, 42 : index]}, %arg1: index {xla.range = [0 : index, 1000 : index]}) -> index {
  %0 = affine.apply affine_map<()[s0, s1] -> (s0 floordiv 100 + s1 floordiv 100)>()[%arg0, %arg1]
  return %0 : index
}

// CHECK-LABEL: @arg_ranges
// CHECK-NEXT:  %[[C100:.*]] = arith.constant 100
// CHECK-NEXT:  %[[RET:.*]] = arith.divui %{{.*}}, %[[C100]]
// CHECK-NEXT:  return %[[RET]]

// -----

func.func @cant_lower(%arg0: index {xla.range = [-10 : index, 42 : index]}, %arg1: index {xla.range = [0 : index, 1000 : index]}) -> index {
  %0 = affine.apply affine_map<()[s0, s1] -> (s0 floordiv 100 + s1 floordiv 100)>()[%arg0, %arg1]
  return %0 : index
}

// CHECK-LABEL:       @cant_lower
// CHECK:       affine.apply

// -----

func.func @op_and_for_ranges(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %0 = gpu.thread_id  x
  %1 = gpu.block_id  x
  scf.for %i = %c0 to %c4 step %c1 {
    %2 = xla.apply_indexing
      #xla.indexing_map<
        "()[s0, s1, s2] -> (s0 * 512 + s1 * 4 + s2 + (s1 floordiv 128) + (s2 floordiv 4)),"
        "domain: s0 in [0, 3071], s1 in [0, 127], s2 in [0, 3]">[%1, %0, %i]
    %3 = arith.index_castui %2 : index to i64
    %4 = llvm.getelementptr %arg0[%3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %5 = llvm.load %4 invariant : !llvm.ptr -> f32
    %8 = llvm.getelementptr %arg1[%3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %9 = llvm.load %8 invariant : !llvm.ptr -> f32
    %10 = arith.cmpf oge, %5, %9 : f32
    %11 = llvm.getelementptr %arg2[%3] : (!llvm.ptr, i64) -> !llvm.ptr, i1
    llvm.store %10, %11 : i1, !llvm.ptr
  }
  return
}

// CHECK-LABEL: @op_and_for_ranges
// CHECK-DAG: %[[C512:.*]] = arith.constant 512
// CHECK-DAG: %[[C4:.*]] = arith.constant 4
// CHECK-DAG: %[[TID_X:.*]] = gpu.thread_id x
// CHECK-DAG: %[[BID_X:.*]] = gpu.block_id x
// CHECK:     scf.for %[[I:.*]] =
// CHECK:       %[[BLOCK_OFFSET:.*]] = arith.muli %[[BID_X]], %[[C512]] overflow<nsw>
// CHECK:       %[[THREAD_OFFSET:.*]] = arith.muli %[[TID_X]], %[[C4]] overflow<nsw>
// CHECK:       %[[OFFSET:.*]] = arith.addi %[[BLOCK_OFFSET]], %[[THREAD_OFFSET]] overflow<nsw>
// CHECK:       arith.addi %[[OFFSET]], %[[I]] overflow<nsw>

// -----

func.func @arg_ranges(%arg0: index, %arg1: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0, s1] -> (s0 floordiv 100 + s1 floordiv 100),"
      "domain: s0 in [0, 42], s1 in [0, 1000]">[%arg0, %arg1]
  return %0 : index
}

// CHECK-LABEL: @arg_ranges
// CHECK-NEXT:  %[[C100:.*]] = arith.constant 100
// CHECK-NEXT:  %[[RET:.*]] = arith.divui %{{.*}}, %[[C100]]
// CHECK-NEXT:  return %[[RET]]

// -----

func.func @cant_lower(%arg0: index, %arg1: index) -> (index, index) {
  %0:2 = xla.apply_indexing
    #xla.indexing_map<"()[s0, s1] -> (s0 floordiv 100 + s1 floordiv 100, s0 + s1),"
  "domain: s0 in [-10, 42], s1 in [0, 1000]">[%arg0, %arg1]
  return %0#0, %0#1 : index, index
}

// CHECK-LABEL: @cant_lower
// CHECK:         affine.apply
// CHECK-NEXT:    arith.addi

// -----

func.func @order_summands(%arg1: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %arg2 = %c0 to %c4 step %c1 {
    scf.for %arg3 = %c0 to %c4 step %c1 {
      %0 = xla.apply_indexing
        #xla.indexing_map<
          "()[s0, s1, s2] -> ((s0 + s1) floordiv 3 + s0 * 512 + s1 * 4 + s2 * 10),"
          "domain: s0 in [0, 3], s1 in [0, 3], s2 in [0, 3]">[%arg2, %arg1, %arg3]
      "dummy.op"(%0) : (index) -> ()
    }
  }
  return
}

// CHECK-LABEL: @order_summands
// CHECK-SAME:    (%[[ARG1:.*]]: index)
// CHECK: scf.for %[[ARG2:.*]] =
// CHECK: scf.for %[[ARG3:.*]] =
// CHECK: arith.muli %[[ARG1]]
// CHECK: arith.muli %[[ARG2]]
// CHECK: arith.addi
// CHECK: arith.addi %[[ARG1]], %[[ARG2]]
// CHECK: arith.divui
// CHECK: arith.addi
// CHECK: arith.muli %[[ARG3]]
// CHECK: arith.addi %5, %6 overflow<nsw> : index

// -----

func.func @simplify_max_to_const(%arg0: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0] -> (max(s0, 5)),"
      "domain: s0 in [0, 4]">[%arg0]
  return %0 : index
}
// CHECK-LABEL: @simplify_max_to_const
// CHECK-NEXT:  %[[C5:.*]] = arith.constant 5
// CHECK-NEXT:  return %[[C5]]

// -----

func.func @simplify_max_canonical(%arg0: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0] -> (max(s0, s0 + 5)),"
      "domain: s0 in [0, 10]">[%arg0]
  return %0 : index
}
// CHECK-LABEL: @simplify_max_canonical
// CHECK-NEXT:  %[[C5:.*]] = arith.constant 5
// CHECK-NEXT:  %[[RET:.*]] = arith.addi %{{.*}}, %[[C5]]
// CHECK-NEXT:  return %[[RET]]

// -----

func.func @lower_max(%arg0: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0] -> (max(s0, 5)),"
      "domain: s0 in [0, 10]">[%arg0]
  return %0 : index
}
// CHECK-LABEL: @lower_max
// CHECK-DAG:   %[[C5:.*]] = arith.constant 5
// CHECK:       %[[RET:.*]] = arith.maxui %{{.*}}, %[[C5]]
// CHECK-NEXT:  return %[[RET]]

// -----

func.func @simplify_min_to_const(%arg0: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0] -> (min(s0, 5)),"
      "domain: s0 in [6, 10]">[%arg0]
  return %0 : index
}
// CHECK-LABEL: @simplify_min_to_const
// CHECK-NEXT:  %[[C5:.*]] = arith.constant 5
// CHECK-NEXT:  return %[[C5]]

// -----

func.func @simplify_min_canonical(%arg0: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0] -> (min(s0, s0 + 5)),"
      "domain: s0 in [0, 10]">[%arg0]
  return %0 : index
}
// CHECK-LABEL: @simplify_min_canonical
// CHECK-NEXT:  return %{{.*}}

// -----

func.func @lower_min(%arg0: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0] -> (min(s0, 5)),"
      "domain: s0 in [0, 10]">[%arg0]
  return %0 : index
}
// CHECK-LABEL: @lower_min
// CHECK-DAG:   %[[C5:.*]] = arith.constant 5
// CHECK:       %[[RET:.*]] = arith.minui %{{.*}}, %[[C5]]
// CHECK-NEXT:  return %[[RET]]

// -----

func.func @lower_ceildiv_constant(%arg0: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0] -> (s0 ceilDiv 5),"
      "domain: s0 in [0, 10]">[%arg0]
  return %0 : index
}
// CHECK-LABEL: @lower_ceildiv_constant
// CHECK-DAG:   %[[C4:.*]] = arith.constant 4
// CHECK-DAG:   %[[C5:.*]] = arith.constant 5
// CHECK:       %[[ADD:.*]] = arith.addi %{{.*}}, %[[C4]]
// CHECK:       %[[RET:.*]] = arith.divui %[[ADD]], %[[C5]]
// CHECK:       return %[[RET]]

// -----

func.func @signed_max(%arg0: index {xla.range = [-10 : index, 10 : index]}, %arg1: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0, s1] -> (max(s0, s1)),"
      "domain: s0 in [-10, 10], s1 in [0, 5]">[%arg0, %arg1]
  return %0 : index
}
// CHECK-LABEL: @signed_max
// CHECK-SAME:    (%[[ARG0:.*]]: index {{.*}}, %[[ARG1:.*]]: index)
// CHECK-NOT:   xla.apply_indexing
// CHECK:       %[[RET:.*]] = arith.maxsi %[[ARG0]], %[[ARG1]]
// CHECK-NEXT:  return %[[RET]]

// -----

// min/max can't be expressed with affine.apply, so possibly negative operands
// are lowered to signed arith ops. Operations with provably non-negative
// operands still use unsigned ops.
func.func @signed_clamp_of_floordiv(%arg0: index, %arg1: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "(d0, d1) -> (min(max((-(d1 mod 3) - (d1 floordiv 3) * 24 - d0 * 13920 + 111317) floordiv 3, 0), 8)),"
      "domain: d0 in [0, 7], d1 in [0, 1739]">(%arg0, %arg1)
  return %0 : index
}
// CHECK-LABEL: @signed_clamp_of_floordiv
// CHECK-NOT:   xla.apply_indexing
// CHECK-NOT:   affine.apply
// CHECK-NOT:   arith.floordivsi
// CHECK:       arith.divui
// CHECK:       %[[MAX:.*]] = arith.maxsi
// CHECK:       %[[MIN:.*]] = arith.minui %[[MAX]]
// CHECK-NEXT:  return %[[MIN]]

// -----

func.func @signed_clamp_of_unsimplifiable_floordiv(%arg0: index, %arg1: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "(d0, d1) -> (min(max((-d1 - d0 * 5 + 35) floordiv 3, 0), 8)),"
      "domain: d0 in [0, 7], d1 in [0, 10]">(%arg0, %arg1)
  return %0 : index
}
// CHECK-LABEL: @signed_clamp_of_unsimplifiable_floordiv
// CHECK-NOT:   xla.apply_indexing
// CHECK-NOT:   affine.apply
// CHECK:       %[[DIV:.*]] = arith.floordivsi
// CHECK:       %[[MAX:.*]] = arith.maxsi %[[DIV]]
// CHECK:       %[[MIN:.*]] = arith.minui %[[MAX]]
// CHECK-NEXT:  return %[[MIN]]

// -----

// Shared subexpressions across multiple indexing results are emitted once.
func.func @shared_subexpr_across_results(%arg0: index, %arg1: index) -> (index, index) {
  %0:2 = xla.apply_indexing
    #xla.indexing_map<
      "(d0, d1) -> ((d0 * 7 + d1) floordiv 5, (d0 * 7 + d1) mod 5),"
      "domain: d0 in [0, 15], d1 in [0, 6]">(%arg0, %arg1)
  return %0#0, %0#1 : index, index
}
// CHECK-LABEL: @shared_subexpr_across_results
// CHECK:       %[[MUL:.*]] = arith.muli
// CHECK-NOT:   arith.muli
// CHECK:       %[[SUM:.*]] = arith.addi
// CHECK-NOT:   arith.addi
// CHECK:       %[[DIV:.*]] = arith.divui %[[SUM]]
// CHECK:       %[[REM:.*]] = arith.remui %[[SUM]]
// CHECK:       return %[[DIV]], %[[REM]]

// -----

// Shared interior additive prefix is emitted once when lowered after a shorter
// user and reused inside the enclosing sum instead of flattened away.
func.func @shared_add_prefix_after_user(
    %arg0: index, %arg1: index, %arg2: index) -> (index, index) {
  %0:2 = xla.apply_indexing
    #xla.indexing_map<
      "(d0, d1, d2) -> ((d0 + d1) floordiv 5, d0 + d1 + d2),"
      "domain: d0 in [0, 15], d1 in [0, 15], d2 in [0, 15]">(%arg0, %arg1, %arg2)
  return %0#0, %0#1 : index, index
}
// CHECK-LABEL: @shared_add_prefix_after_user(
// CHECK-SAME:    %[[ARG0:.*]]: index, %[[ARG1:.*]]: index, %[[ARG2:.*]]: index)
// CHECK-DAG:   %[[C5:.*]] = arith.constant 5 : index
// CHECK:       %[[PREFIX:.*]] = arith.addi %[[ARG0]], %[[ARG1]]
// CHECK-NEXT:  %[[DIV:.*]] = arith.divui %[[PREFIX]], %[[C5]]
// CHECK-NEXT:  %[[TOTAL:.*]] = arith.addi %[[PREFIX]], %[[ARG2]]
// CHECK-NEXT:  return %[[DIV]], %[[TOTAL]]

// -----

// Shared interior additive and multiplicative prefixes are also emitted once
// when the longer chain is lowered before the second user (via precomputed
// DAG-wide use counts).
func.func @shared_add_prefix_before_user(
    %arg0: index, %arg1: index, %arg2: index) -> (index, index) {
  %0:2 = xla.apply_indexing
    #xla.indexing_map<
      "(d0, d1, d2) -> (d0 + d1 + d2, (d0 + d1) floordiv 5),"
      "domain: d0 in [0, 15], d1 in [0, 15], d2 in [0, 15]">(%arg0, %arg1, %arg2)
  return %0#0, %0#1 : index, index
}
// CHECK-LABEL: @shared_add_prefix_before_user(
// CHECK-SAME:    %[[ARG0:.*]]: index, %[[ARG1:.*]]: index, %[[ARG2:.*]]: index)
// CHECK-DAG:   %[[C5:.*]] = arith.constant 5 : index
// CHECK:       %[[PREFIX:.*]] = arith.addi %[[ARG0]], %[[ARG1]]
// CHECK-NEXT:  %[[TOTAL:.*]] = arith.addi %[[PREFIX]], %[[ARG2]]
// CHECK-NEXT:  %[[DIV:.*]] = arith.divui %[[PREFIX]], %[[C5]]
// CHECK-NEXT:  return %[[TOTAL]], %[[DIV]]

// -----

func.func @shared_mul_prefix_before_user(
    %arg0: index, %arg1: index, %arg2: index) -> (index, index) {
  %0:2 = xla.apply_indexing
    #xla.indexing_map<
      "(d0, d1, d2) -> (d0 * d1 * d2, (d0 * d1) mod 5),"
      "domain: d0 in [0, 15], d1 in [0, 15], d2 in [0, 15]">(%arg0, %arg1, %arg2)
  return %0#0, %0#1 : index, index
}
// CHECK-LABEL: @shared_mul_prefix_before_user(
// CHECK-SAME:    %[[ARG0:.*]]: index, %[[ARG1:.*]]: index, %[[ARG2:.*]]: index)
// CHECK-DAG:   %[[C5:.*]] = arith.constant 5 : index
// CHECK:       %[[PREFIX:.*]] = arith.muli %[[ARG0]], %[[ARG1]]
// CHECK-NEXT:  %[[TOTAL:.*]] = arith.muli %[[PREFIX]], %[[ARG2]]
// CHECK-NEXT:  %[[REM:.*]] = arith.remui %[[PREFIX]], %[[C5]]
// CHECK-NEXT:  return %[[TOTAL]], %[[REM]]

// -----

// Shared additive prefix within a single affine.apply result is also reused.
func.func @shared_add_prefix_in_affine_apply(
    %arg0: index {xla.range = [0 : index, 15 : index]},
    %arg1: index {xla.range = [0 : index, 15 : index]},
    %arg2: index {xla.range = [0 : index, 15 : index]}) -> index {
  %0 = affine.apply
    affine_map<(d0, d1, d2) -> ((d0 + d1 + d2) mod 7 + (d0 + d1) floordiv 5)>(
      %arg0, %arg1, %arg2)
  return %0 : index
}
// CHECK-LABEL: @shared_add_prefix_in_affine_apply(
// CHECK-SAME:    %[[ARG0:[^:]+]]: index {{.*}}, %[[ARG1:[^:]+]]: index {{.*}}, %[[ARG2:[^:]+]]: index
// CHECK-DAG:   %[[C5:.*]] = arith.constant 5 : index
// CHECK-DAG:   %[[C7:.*]] = arith.constant 7 : index
// CHECK:       %[[PREFIX:.*]] = arith.addi %[[ARG0]], %[[ARG1]]
// CHECK-NEXT:  %[[TOTAL:.*]] = arith.addi %[[PREFIX]], %[[ARG2]]
// CHECK-NEXT:  %[[REM:.*]] = arith.remui %[[TOTAL]], %[[C7]]
// CHECK-NEXT:  %[[DIV:.*]] = arith.divui %[[PREFIX]], %[[C5]]
// CHECK-NEXT:  %[[OUT:.*]] = arith.addi %[[REM]], %[[DIV]]
// CHECK-NEXT:  return %[[OUT]]

// -----

func.func @unsafe_div(%arg0: index) -> index {
  %0 = xla.apply_indexing
    #xla.indexing_map<
      "()[s0] -> (s0 floorDiv -5),"
      "domain: s0 in [0, 10]">[%arg0]
  return %0 : index
}
// CHECK-LABEL: @unsafe_div
// CHECK:       {{xla.apply_indexing|affine.apply}}

