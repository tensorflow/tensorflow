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
// RUN: emitters_opt %s -xtile-lower-concatenate -split-input-file | FileCheck %s

#aligned_oob = #xla.indexing_map<"(d0) -> (d0 * 8), domain: d0 in [0, 9]">

// Tile offsets are multiples of 8 (matching the 24 boundary), so the tile never
// crosses the boundary and lowers to a nested `scf.if` chain. The offset can
// reach past 64, so the last branch keeps an upper-bound guard.
// CHECK-LABEL: @aligned_can_exceed_upper_bound
// CHECK-SAME: (%[[LHS:.*]]: memref<24xf32>, %[[RHS:.*]]: memref<40xf32>, %[[PID:.*]]: index, %[[RHS_OFFSET:.*]]: index)
func.func @aligned_can_exceed_upper_bound(
    %lhs: memref<24xf32>, %rhs: memref<40xf32>, %pid: index,
    %rhs_offset: index) -> tensor<8xf32> {
  %offset = xla.apply_indexing #aligned_oob(%pid)
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24, 40]
      : tensor<8xf32> {
    %lhs_tile = xtile.extract %lhs[%offset] [8] [1]
        : memref<24xf32> -> tensor<8xf32>
    xtile.yield %lhs_tile : tensor<8xf32>
  }, {
    %rhs_tile = xtile.extract %rhs[%rhs_offset] [8] [1]
        : memref<40xf32> -> tensor<8xf32>
    xtile.yield %rhs_tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
// CHECK-DAG:  %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf32>
// CHECK-DAG:  %[[C64:.*]] = arith.constant 64 : index
// CHECK-DAG:  %[[C24:.*]] = arith.constant 24 : index
// CHECK:      %[[OFFSET:.*]] = xla.apply_indexing #{{.*}}(%[[PID]])
// CHECK:      %[[IN_LHS:.*]] = arith.cmpi slt, %[[OFFSET]], %[[C24]] : index
// CHECK:      %[[RESULT:.*]] = scf.if %[[IN_LHS]] -> (tensor<8xf32>) {
// CHECK-NEXT:   %[[LHS_TILE:.*]] = xtile.extract %[[LHS]][%[[OFFSET]]]
// CHECK-NEXT:   scf.yield %[[LHS_TILE]] : tensor<8xf32>
// CHECK-NEXT: } else {
// CHECK-NEXT:   %[[IN_RHS:.*]] = arith.cmpi slt, %[[OFFSET]], %[[C64]] : index
// CHECK-NEXT:   %[[NESTED:.*]] = scf.if %[[IN_RHS]] -> (tensor<8xf32>) {
// CHECK-NEXT:     %[[RHS_TILE:.*]] = xtile.extract %[[RHS]][%[[RHS_OFFSET]]]
// CHECK-NEXT:     scf.yield %[[RHS_TILE]] : tensor<8xf32>
// CHECK-NEXT:   } else {
// CHECK-NEXT:     scf.yield %[[ZERO]] : tensor<8xf32>
// CHECK-NEXT:   }
// CHECK-NEXT:   scf.yield %[[NESTED]] : tensor<8xf32>
// CHECK-NEXT: }
// CHECK-NEXT: return %[[RESULT]] : tensor<8xf32>
// CHECK-NOT:  xtile.concatenate

// -----

#aligned_inbounds = #xla.indexing_map<"(d0) -> (d0 * 8), domain: d0 in [0, 7]">

// Aligned offsets staying within the concatenation omit the last branch guard.
// CHECK-LABEL: @aligned_within_concatenation
// CHECK-SAME: (%[[LHS:.*]]: memref<24xf32>, %[[RHS:.*]]: memref<40xf32>, %[[PID:.*]]: index, %[[RHS_OFFSET:.*]]: index)
func.func @aligned_within_concatenation(
    %lhs: memref<24xf32>, %rhs: memref<40xf32>, %pid: index,
    %rhs_offset: index) -> tensor<8xf32> {
  %offset = xla.apply_indexing #aligned_inbounds(%pid)
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24, 40]
      : tensor<8xf32> {
    %lhs_tile = xtile.extract %lhs[%offset] [8] [1]
        : memref<24xf32> -> tensor<8xf32>
    xtile.yield %lhs_tile : tensor<8xf32>
  }, {
    %rhs_tile = xtile.extract %rhs[%rhs_offset] [8] [1]
        : memref<40xf32> -> tensor<8xf32>
    xtile.yield %rhs_tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
// CHECK:      %[[C24:.*]] = arith.constant 24 : index
// CHECK:      %[[OFFSET:.*]] = xla.apply_indexing
// CHECK:      %[[IN_LHS:.*]] = arith.cmpi slt, %[[OFFSET]], %[[C24]] : index
// CHECK:      %[[RESULT:.*]] = scf.if %[[IN_LHS]] -> (tensor<8xf32>) {
// CHECK-NEXT:   %[[LHS_TILE:.*]] = xtile.extract %[[LHS]][%[[OFFSET]]]
// CHECK-NEXT:   scf.yield %[[LHS_TILE]] : tensor<8xf32>
// CHECK-NEXT: } else {
// CHECK-NEXT:   %[[RHS_TILE:.*]] = xtile.extract %[[RHS]][%[[RHS_OFFSET]]]
// CHECK-NEXT:   scf.yield %[[RHS_TILE]] : tensor<8xf32>
// CHECK-NEXT: }
// CHECK-NEXT: return %[[RESULT]] : tensor<8xf32>

// -----

#aligned_symbolic = #xla.indexing_map<"()[s0] -> (s0 * 8), domain: s0 in [0, 7]">

// Aligned symbolic offsets (e.g. sequential loop indices) also lower to nested
// `scf.if` rather than `LowerToGuardedSelects`.
// CHECK-LABEL: @aligned_symbolic_offset
// CHECK-SAME: (%[[LHS:.*]]: memref<24xf32>, %[[RHS:.*]]: memref<40xf32>, %[[K:.*]]: index, %[[RHS_OFFSET:.*]]: index)
func.func @aligned_symbolic_offset(
    %lhs: memref<24xf32>, %rhs: memref<40xf32>, %k: index,
    %rhs_offset: index) -> tensor<8xf32> {
  %offset = xla.apply_indexing #aligned_symbolic[%k]
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24, 40]
      : tensor<8xf32> {
    %lhs_tile = xtile.extract %lhs[%offset] [8] [1]
        : memref<24xf32> -> tensor<8xf32>
    xtile.yield %lhs_tile : tensor<8xf32>
  }, {
    %rhs_tile = xtile.extract %rhs[%rhs_offset] [8] [1]
        : memref<40xf32> -> tensor<8xf32>
    xtile.yield %rhs_tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
// CHECK-NOT:  stablehlo.iota
// CHECK:      %[[C24:.*]] = arith.constant 24 : index
// CHECK:      %[[OFFSET:.*]] = xla.apply_indexing #{{.*}}[%[[K]]]
// CHECK:      %[[IN_LHS:.*]] = arith.cmpi slt, %[[OFFSET]], %[[C24]] : index
// CHECK:      %[[RESULT:.*]] = scf.if %[[IN_LHS]] -> (tensor<8xf32>) {
// CHECK-NEXT:   %[[LHS_TILE:.*]] = xtile.extract %[[LHS]][%[[OFFSET]]]
// CHECK-NEXT:   scf.yield %[[LHS_TILE]] : tensor<8xf32>
// CHECK-NEXT: } else {
// CHECK-NEXT:   %[[RHS_TILE:.*]] = xtile.extract %[[RHS]][%[[RHS_OFFSET]]]
// CHECK-NEXT:   scf.yield %[[RHS_TILE]] : tensor<8xf32>
// CHECK-NEXT: }
// CHECK-NEXT: return %[[RESULT]] : tensor<8xf32>

// -----

// A single operand that always contains the tile needs no control flow.
// CHECK-LABEL: @single_branch
// CHECK-SAME: (%[[SRC:.*]]: memref<24xf32>, %[[OFFSET:.*]]: index {{.*}})
func.func @single_branch(
    %src: memref<24xf32>,
    %offset: index {xla.range = [0 : index, 16 : index]}) -> tensor<8xf32> {
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24]
      : tensor<8xf32> {
    %tile = xtile.extract %src[%offset] [8] [1]
        : memref<24xf32> -> tensor<8xf32>
    xtile.yield %tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
// CHECK-NEXT: %[[TILE:.*]] = xtile.extract %[[SRC]][%[[OFFSET]]]
// CHECK-NEXT: return %[[TILE]] : tensor<8xf32>

// -----

#outer_map = #xla.indexing_map<"(d0) -> (d0 * 8), domain: d0 in [0, 3]">
#inner_map = #xla.indexing_map<"(d0) -> (d0 * 8), domain: d0 in [0, 1]">

// The inner concatenate is lowered inside the branch that holds it.
// CHECK-LABEL: @nested
// CHECK-SAME: (%[[A:.*]]: memref<8xf32>, %[[B:.*]]: memref<8xf32>, %[[C:.*]]: memref<16xf32>, %[[OUTER_PID:.*]]: index, %[[INNER_PID:.*]]: index)
func.func @nested(
    %a: memref<8xf32>, %b: memref<8xf32>, %c: memref<16xf32>,
    %outer_pid: index, %inner_pid: index) -> tensor<8xf32> {
  %offset = xla.apply_indexing #outer_map(%outer_pid)
  %inner_offset = xla.apply_indexing #inner_map(%inner_pid)
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [16, 16]
      : tensor<8xf32> {
    %inner = xtile.concatenate %inner_offset dimension = 0 operand_sizes = [8, 8]
        : tensor<8xf32> {
      %a_tile = xtile.extract %a[%inner_offset] [8] [1]
          : memref<8xf32> -> tensor<8xf32>
      xtile.yield %a_tile : tensor<8xf32>
    }, {
      %b_tile = xtile.extract %b[%inner_offset] [8] [1]
          : memref<8xf32> -> tensor<8xf32>
      xtile.yield %b_tile : tensor<8xf32>
    }
    xtile.yield %inner : tensor<8xf32>
  }, {
    %c_tile = xtile.extract %c[%offset] [8] [1]
        : memref<16xf32> -> tensor<8xf32>
    xtile.yield %c_tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
// CHECK:      %[[OUTER_OFF:.*]] = xla.apply_indexing #{{.*}}(%[[OUTER_PID]])
// CHECK:      %[[INNER_OFF:.*]] = xla.apply_indexing #{{.*}}(%[[INNER_PID]])
// CHECK:      %[[OUTER_COND:.*]] = arith.cmpi slt, %[[OUTER_OFF]], %{{.*}} : index
// CHECK:      %[[RESULT:.*]] = scf.if %[[OUTER_COND]] -> (tensor<8xf32>) {
// CHECK:        %[[INNER_COND:.*]] = arith.cmpi slt, %[[INNER_OFF]], %{{.*}} : index
// CHECK:        %[[INNER:.*]] = scf.if %[[INNER_COND]] -> (tensor<8xf32>) {
// CHECK:          xtile.extract %[[A]]
// CHECK:        } else {
// CHECK:          xtile.extract %[[B]]
// CHECK:        }
// CHECK-NEXT:   scf.yield %[[INNER]] : tensor<8xf32>
// CHECK-NEXT: } else {
// CHECK:        xtile.extract %[[C]]
// CHECK:      }
// CHECK-NEXT: return %[[RESULT]] : tensor<8xf32>
// CHECK-NOT:  xtile.concatenate

// -----

#unaligned_map = #xla.indexing_map<"(d0) -> (d0 * 8), domain: d0 in [0, 1]">

// Tile size 8 does not divide boundary 5, so both branches are guarded by
// overlap checks and combined with `arith.select`.
// CHECK-LABEL: @straddling_1d
// CHECK-SAME: (%[[LHS:.*]]: memref<5xf32>, %[[RHS:.*]]: memref<11xf32>, %[[PID:.*]]: index, %[[RHS_OFFSET:.*]]: index)
func.func @straddling_1d(
    %lhs: memref<5xf32>, %rhs: memref<11xf32>, %pid: index,
    %rhs_offset: index) -> tensor<8xf32> {
  %offset = xla.apply_indexing #unaligned_map(%pid)
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [5, 11]
      : tensor<8xf32> {
    %lhs_tile = xtile.extract %lhs[%offset] [8] [1]
        : memref<5xf32> -> tensor<8xf32>
    xtile.yield %lhs_tile : tensor<8xf32>
  }, {
    %rhs_tile = xtile.extract %rhs[%rhs_offset] [8] [1]
        : memref<11xf32> -> tensor<8xf32>
    xtile.yield %rhs_tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
// CHECK-DAG:  %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf32>
// CHECK-DAG:  %[[C5_IDX:.*]] = arith.constant 5 : index
// CHECK-DAG:  %[[C5_I32:.*]] = arith.constant 5 : i32
// CHECK:      %[[OFFSET:.*]] = xla.apply_indexing #{{.*}}(%[[PID]])
// CHECK:      %[[OFF_I32:.*]] = arith.index_cast %[[OFFSET]] : index to i32
// CHECK:      %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<8xi32>
// CHECK:      %[[OVERLAP_LHS:.*]] = arith.cmpi slt, %[[OFFSET]], %[[C5_IDX]] : index
// CHECK:      %[[ACC1:.*]] = scf.if %[[OVERLAP_LHS]] -> (tensor<8xf32>) {
// CHECK:        %[[LHS_TILE:.*]] = xtile.extract %[[LHS]][%[[OFFSET]]]
// CHECK:        %[[THRESH0:.*]] = arith.subi %[[C5_I32]], %[[OFF_I32]] : i32
// CHECK:        %[[MASK0:.*]] = arith.cmpi slt, %[[IOTA]], %{{.*}} : tensor<8xi32>
// CHECK:        %[[SEL0:.*]] = arith.select %[[MASK0]], %[[LHS_TILE]], %[[ZERO]] : tensor<8xi1>, tensor<8xf32>
// CHECK:        scf.yield %[[SEL0]] : tensor<8xf32>
// CHECK:      } else {
// CHECK:        scf.yield %[[ZERO]] : tensor<8xf32>
// CHECK:      }
// RHS always overlaps when offset is in [0, 8] (min_overlap = 5 - 7 = -2), and
// high bound 16 never clips (8 <= 16 - 8), so RHS runs unguarded with only a
// low-side mask.
// CHECK-NOT:  scf.if
// CHECK:      %[[RHS_TILE:.*]] = xtile.extract %[[RHS]][%[[RHS_OFFSET]]]
// CHECK:      %[[MASK1:.*]] = arith.cmpi sge, %[[IOTA]], %{{.*}} : tensor<8xi32>
// CHECK:      %[[SEL1:.*]] = arith.select %[[MASK1]], %[[RHS_TILE]], %[[ACC1]] : tensor<8xi1>, tensor<8xf32>
// CHECK-NEXT: return %[[SEL1]] : tensor<8xf32>

// -----

// 2D straddling concatenate along dimension 1 broadcasts the 1D mask to [4, 8].
// CHECK-LABEL: @straddling_2d_dim1
func.func @straddling_2d_dim1(
    %lhs: memref<4x3xf32>, %rhs: memref<4x5xf32>,
    %offset: index {xla.range = [0 : index, 0 : index]},
    %rhs_offset: index) -> tensor<4x8xf32> {
  %c0 = arith.constant 0 : index
  %0 = xtile.concatenate %offset dimension = 1 operand_sizes = [3, 5]
      : tensor<4x8xf32> {
    %lhs_tile = xtile.extract %lhs[%c0, %offset] [4, 8] [1, 1]
        : memref<4x3xf32> -> tensor<4x8xf32>
    xtile.yield %lhs_tile : tensor<4x8xf32>
  }, {
    %rhs_tile = xtile.extract %rhs[%c0, %rhs_offset] [4, 8] [1, 1]
        : memref<4x5xf32> -> tensor<4x8xf32>
    xtile.yield %rhs_tile : tensor<4x8xf32>
  }
  return %0 : tensor<4x8xf32>
}
// CHECK:      stablehlo.broadcast_in_dim {{.*}}, dims = [1] : (tensor<8xi1>) -> tensor<4x8xi1>
// CHECK:      arith.select {{.*}} : tensor<4x8xi1>, tensor<4x8xf32>

// -----

// An unknown offset range forces i64 mask arithmetic and full overlap/lane guards.
// CHECK-LABEL: @straddling_unknown_offset_range
// CHECK-SAME: (%[[LHS:.*]]: memref<5xf32>, %[[RHS:.*]]: memref<11xf32>, %[[OFFSET:.*]]: index, %[[RHS_OFFSET:.*]]: index)
func.func @straddling_unknown_offset_range(
    %lhs: memref<5xf32>, %rhs: memref<11xf32>, %offset: index,
    %rhs_offset: index) -> tensor<8xf32> {
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [5, 11]
      : tensor<8xf32> {
    %lhs_tile = xtile.extract %lhs[%offset] [8] [1]
        : memref<5xf32> -> tensor<8xf32>
    xtile.yield %lhs_tile : tensor<8xf32>
  }, {
    %rhs_tile = xtile.extract %rhs[%rhs_offset] [8] [1]
        : memref<11xf32> -> tensor<8xf32>
    xtile.yield %rhs_tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
// CHECK:      %[[OFF_I64:.*]] = arith.index_cast %[[OFFSET]] : index to i64
// CHECK:      %[[IOTA_I32:.*]] = stablehlo.iota dim = 0 : tensor<8xi32>
// CHECK:      %[[IOTA_I64:.*]] = stablehlo.convert %[[IOTA_I32]] : (tensor<8xi32>) -> tensor<8xi64>
// CHECK:      %[[LHS_LO:.*]] = arith.cmpi sge, %[[OFFSET]], %{{.*}} : index
// CHECK:      %[[LHS_HI:.*]] = arith.cmpi slt, %[[OFFSET]], %{{.*}} : index
// CHECK:      %[[LHS_OV:.*]] = arith.andi %[[LHS_LO]], %[[LHS_HI]] : i1
// CHECK:      %[[ACC1:.*]] = scf.if %[[LHS_OV]] -> (tensor<8xf32>) {
// CHECK:        %[[M0_LO:.*]] = arith.cmpi sge, %[[IOTA_I64]], %{{.*}} : tensor<8xi64>
// CHECK:        %[[M0_HI:.*]] = arith.cmpi slt, %[[IOTA_I64]], %{{.*}} : tensor<8xi64>
// CHECK:        %[[M0:.*]] = arith.andi %[[M0_LO]], %[[M0_HI]] : tensor<8xi1>
// CHECK:        arith.select %[[M0]], %{{.*}}, %{{.*}} : tensor<8xi1>, tensor<8xf32>
// CHECK:      } else {
// CHECK:      }
// CHECK:      %[[RHS_LO:.*]] = arith.cmpi sge, %[[OFFSET]], %{{.*}} : index
// CHECK:      %[[RHS_HI:.*]] = arith.cmpi slt, %[[OFFSET]], %{{.*}} : index
// CHECK:      %[[RHS_OV:.*]] = arith.andi %[[RHS_LO]], %[[RHS_HI]] : i1
// CHECK:      scf.if %[[RHS_OV]] -> (tensor<8xf32>) {
// CHECK:        %[[M1_LO:.*]] = arith.cmpi sge, %[[IOTA_I64]], %{{.*}} : tensor<8xi64>
// CHECK:        %[[M1_HI:.*]] = arith.cmpi slt, %[[IOTA_I64]], %{{.*}} : tensor<8xi64>
// CHECK:        %[[M1:.*]] = arith.andi %[[M1_LO]], %[[M1_HI]] : tensor<8xi1>
// CHECK:        arith.select %[[M1]], %{{.*}}, %[[ACC1]] : tensor<8xi1>, tensor<8xf32>
// CHECK:      } else {
// CHECK:      }

// -----

#aligned_exact_bound = #xla.indexing_map<"(d0) -> (d0 * 8), domain: d0 in [0, 8]">

// An upper bound equal to the concatenation size (closed `[0, 64]`, so 64 is
// reachable) keeps the guard on the last branch.
// CHECK-LABEL: @aligned_offset_at_upper_bound
func.func @aligned_offset_at_upper_bound(
    %lhs: memref<24xf32>, %rhs: memref<40xf32>, %pid: index,
    %rhs_offset: index) -> tensor<8xf32> {
  %offset = xla.apply_indexing #aligned_exact_bound(%pid)
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24, 40]
      : tensor<8xf32> {
    %lhs_tile = xtile.extract %lhs[%offset] [8] [1]
        : memref<24xf32> -> tensor<8xf32>
    xtile.yield %lhs_tile : tensor<8xf32>
  }, {
    %rhs_tile = xtile.extract %rhs[%rhs_offset] [8] [1]
        : memref<40xf32> -> tensor<8xf32>
    xtile.yield %rhs_tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
// CHECK-DAG:  %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf32>
// CHECK-DAG:  %[[C64:.*]] = arith.constant 64 : index
// CHECK:      scf.if
// CHECK:      } else {
// CHECK:        %[[IN_RHS:.*]] = arith.cmpi slt, %{{.*}}, %[[C64]] : index
// CHECK:        scf.if %[[IN_RHS]] -> (tensor<8xf32>) {
// CHECK:        } else {
// CHECK-NEXT:     scf.yield %[[ZERO]] : tensor<8xf32>
// CHECK-NEXT:   }

// -----

#aligned_oob_complex = #xla.indexing_map<"(d0) -> (d0 * 8), domain: d0 in [0, 9]">

// CHECK-LABEL: @aligned_can_exceed_upper_bound_complex
func.func @aligned_can_exceed_upper_bound_complex(
    %lhs: memref<24xcomplex<f32>>, %rhs: memref<40xcomplex<f32>>, %pid: index,
    %rhs_offset: index) -> tensor<8xcomplex<f32>> {
  %offset = xla.apply_indexing #aligned_oob_complex(%pid)
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24, 40]
      : tensor<8xcomplex<f32>> {
    %lhs_tile = xtile.extract %lhs[%offset] [8] [1]
        : memref<24xcomplex<f32>> -> tensor<8xcomplex<f32>>
    xtile.yield %lhs_tile : tensor<8xcomplex<f32>>
  }, {
    %rhs_tile = xtile.extract %rhs[%rhs_offset] [8] [1]
        : memref<40xcomplex<f32>> -> tensor<8xcomplex<f32>>
    xtile.yield %rhs_tile : tensor<8xcomplex<f32>>
  }
  return %0 : tensor<8xcomplex<f32>>
}
// CHECK-DAG:  %[[ZERO:.*]] = arith.constant dense<(0.000000e+00,0.000000e+00)> : tensor<8xcomplex<f32>>
// CHECK:      scf.yield %[[ZERO]] : tensor<8xcomplex<f32>>
