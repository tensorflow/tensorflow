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

// The offset has no known range, so it may lie past the last operand and the
// last branch needs a guard too.
// CHECK-LABEL: @unknown_offset_range
// CHECK-SAME: (%[[LHS:.*]]: memref<24xf32>, %[[RHS:.*]]: memref<40xf32>, %[[OFFSET:.*]]: index, %[[RHS_OFFSET:.*]]: index)
func.func @unknown_offset_range(
    %lhs: memref<24xf32>, %rhs: memref<40xf32>, %offset: index,
    %rhs_offset: index) -> tensor<8xf32> {
  %0 = xtile.concatenate %offset operand_sizes = [24, 40] : tensor<8xf32> {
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

// The offset stays within the concatenation, so the last branch is the
// unguarded else of the previous operand's check.
// CHECK-LABEL: @offset_within_concatenation
// CHECK-SAME: (%[[LHS:.*]]: memref<24xf32>, %[[RHS:.*]]: memref<40xf32>, %[[OFFSET:.*]]: index {{.*}}, %[[RHS_OFFSET:.*]]: index)
func.func @offset_within_concatenation(
    %lhs: memref<24xf32>, %rhs: memref<40xf32>,
    %offset: index {xla.range = [0 : index, 56 : index]},
    %rhs_offset: index) -> tensor<8xf32> {
  %0 = xtile.concatenate %offset operand_sizes = [24, 40] : tensor<8xf32> {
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
  %0 = xtile.concatenate %offset operand_sizes = [24] : tensor<8xf32> {
    %tile = xtile.extract %src[%offset] [8] [1]
        : memref<24xf32> -> tensor<8xf32>
    xtile.yield %tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
// CHECK-NEXT: %[[TILE:.*]] = xtile.extract %[[SRC]][%[[OFFSET]]]
// CHECK-NEXT: return %[[TILE]] : tensor<8xf32>

// -----

// The inner concatenate is lowered inside the branch that holds it.
// CHECK-LABEL: @nested
// CHECK-SAME: (%[[A:.*]]: memref<8xf32>, %[[B:.*]]: memref<8xf32>, %[[C:.*]]: memref<16xf32>, %[[OFFSET:.*]]: index {{.*}}, %[[INNER_OFFSET:.*]]: index {{.*}})
func.func @nested(
    %a: memref<8xf32>, %b: memref<8xf32>, %c: memref<16xf32>,
    %offset: index {xla.range = [0 : index, 24 : index]},
    %inner_offset: index {xla.range = [0 : index, 8 : index]})
    -> tensor<8xf32> {
  %0 = xtile.concatenate %offset operand_sizes = [16, 16] : tensor<8xf32> {
    %inner = xtile.concatenate %inner_offset operand_sizes = [8, 8]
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
// CHECK:      %[[OUTER_COND:.*]] = arith.cmpi slt, %[[OFFSET]], %{{.*}} : index
// CHECK:      %[[RESULT:.*]] = scf.if %[[OUTER_COND]] -> (tensor<8xf32>) {
// CHECK:        %[[INNER_COND:.*]] = arith.cmpi slt, %[[INNER_OFFSET]], %{{.*}} : index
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

// An upper bound equal to the concatenation size can land past the last
// operand (Interval is closed `[0, 64]`, so 64 is reachable), so the last
// branch needs a guard.
// CHECK-LABEL: @offset_at_upper_bound
// CHECK-SAME: (%[[LHS:.*]]: memref<24xf32>, %[[RHS:.*]]: memref<40xf32>, %[[OFFSET:.*]]: index {{.*}}, %[[RHS_OFFSET:.*]]: index)
func.func @offset_at_upper_bound(
    %lhs: memref<24xf32>, %rhs: memref<40xf32>,
    %offset: index {xla.range = [0 : index, 64 : index]},
    %rhs_offset: index) -> tensor<8xf32> {
  %0 = xtile.concatenate %offset operand_sizes = [24, 40] : tensor<8xf32> {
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

// -----

// CHECK-LABEL: @unknown_offset_range_complex
// CHECK-SAME: (%[[LHS:.*]]: memref<24xcomplex<f32>>, %[[RHS:.*]]: memref<40xcomplex<f32>>, %[[OFFSET:.*]]: index, %[[RHS_OFFSET:.*]]: index)
func.func @unknown_offset_range_complex(
    %lhs: memref<24xcomplex<f32>>, %rhs: memref<40xcomplex<f32>>,
    %offset: index, %rhs_offset: index) -> tensor<8xcomplex<f32>> {
  %0 = xtile.concatenate %offset operand_sizes = [24, 40]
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
// CHECK-DAG:  %[[C64:.*]] = arith.constant 64 : index
// CHECK-DAG:  %[[C24:.*]] = arith.constant 24 : index
// CHECK:      %[[IN_LHS:.*]] = arith.cmpi slt, %[[OFFSET]], %[[C24]] : index
// CHECK:      %[[RESULT:.*]] = scf.if %[[IN_LHS]] -> (tensor<8xcomplex<f32>>) {
// CHECK-NEXT:   %[[LHS_TILE:.*]] = xtile.extract %[[LHS]][%[[OFFSET]]]
// CHECK-NEXT:   scf.yield %[[LHS_TILE]] : tensor<8xcomplex<f32>>
// CHECK-NEXT: } else {
// CHECK-NEXT:   %[[IN_RHS:.*]] = arith.cmpi slt, %[[OFFSET]], %[[C64]] : index
// CHECK-NEXT:   %[[NESTED:.*]] = scf.if %[[IN_RHS]] -> (tensor<8xcomplex<f32>>) {
// CHECK-NEXT:     %[[RHS_TILE:.*]] = xtile.extract %[[RHS]][%[[RHS_OFFSET]]]
// CHECK-NEXT:     scf.yield %[[RHS_TILE]] : tensor<8xcomplex<f32>>
// CHECK-NEXT:   } else {
// CHECK-NEXT:     scf.yield %[[ZERO]] : tensor<8xcomplex<f32>>
// CHECK-NEXT:   }
// CHECK-NEXT:   scf.yield %[[NESTED]] : tensor<8xcomplex<f32>>
// CHECK-NEXT: }
// CHECK-NEXT: return %[[RESULT]] : tensor<8xcomplex<f32>>
