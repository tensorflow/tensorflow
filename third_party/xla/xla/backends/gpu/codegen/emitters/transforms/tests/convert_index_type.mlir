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
// RUN: emitters_opt --allow-unregistered-dialect %s -split-input-file -xla-gpu-convert-index-type | FileCheck %s

func.func @addi_default(%arg0: index, %arg1: index) -> index {
  %i0 = arith.addi %arg0, %arg1 : index
  return %i0 : index
}

// CHECK-LABEL: @addi_default
// CHECK-SAME: (%[[ARG0:.*]]: index, %[[ARG1:.*]]: index) -> index {
// CHECK: %[[V1:.*]] = arith.index_cast %[[ARG0]] : index to i64
// CHECK: %[[V2:.*]] = arith.index_cast %[[ARG1]] : index to i64
// CHECK: %[[RI:.*]] = arith.addi %[[V1]], %[[V2]] : i64
// CHECK: %[[R:.*]] = arith.index_cast %[[RI]] : i64 to index
// CHECK: return %[[R]] : index

// -----

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32 : i32>>} {
  func.func @addi_32(%arg0: index, %arg1: index) -> index {
    %i0 = arith.addi %arg0, %arg1 : index
    return %i0 : index
  }
}

// CHECK-LABEL: @addi_32
// CHECK-SAME: (%[[ARG0:.*]]: index, %[[ARG1:.*]]: index) -> index {
// CHECK: %[[V1:.*]] = arith.index_cast %[[ARG0]] : index to i32
// CHECK: %[[V2:.*]] = arith.index_cast %[[ARG1]] : index to i32
// CHECK: %[[RI:.*]] = arith.addi %[[V1]], %[[V2]] : i32
// CHECK: %[[R:.*]] = arith.index_cast %[[RI]] : i32 to index
// CHECK: return %[[R]] : index

// -----

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32 : i32>>} {
  func.func @addi_const(%arg0: index) -> index {
    %c0 = arith.constant 4 : index
    %i0 = arith.addi %c0, %arg0 : index
    return %i0 : index
  }
}

// CHECK-LABEL: @addi_const
// CHECK-SAME: (%[[ARG0:.*]]: index) -> index {
// CHECK: %[[C:.*]] = arith.constant 4 : i32
// CHECK: %[[V1:.*]] = arith.index_cast %[[ARG0]] : index to i32
// CHECK: %[[RI:.*]] = arith.addi %[[V1]], %[[C]] : i32
// CHECK: %[[R:.*]] = arith.index_cast %[[RI]] : i32 to index
// CHECK: return %[[R]] : index

// -----

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 8 : i8>>} {
func.func @divui(%arg0: index, %arg1: index) -> index {
  %i0 = arith.divui %arg0, %arg1 : index
  return %i0 : index
}
}

// CHECK-LABEL: @divui
// CHECK-SAME: (%[[ARG0:.*]]: index, %[[ARG1:.*]]: index) -> index {
// CHECK: %[[V1:.*]] = arith.index_cast %[[ARG0]] : index to i8
// CHECK: %[[V2:.*]] = arith.index_cast %[[ARG1]] : index to i8
// CHECK: %[[RI:.*]] = arith.divui %[[V1]], %[[V2]] : i8
// CHECK: %[[R:.*]] = arith.index_cast %[[RI]] : i8 to index
// CHECK: return %[[R]] : index

// -----

func.func @muli(%arg0: index, %arg1: index) -> index {
  %i0 = arith.muli %arg0, %arg1 : index
  return %i0 : index
}

// CHECK-LABEL: @muli
// CHECK-SAME: (%[[ARG0:.*]]: index, %[[ARG1:.*]]: index) -> index {
// CHECK: %[[V1:.*]] = arith.index_cast %[[ARG0]] : index to i64
// CHECK: %[[V2:.*]] = arith.index_cast %[[ARG1]] : index to i64
// CHECK: %[[RI:.*]] = arith.muli %[[V1]], %[[V2]] : i64
// CHECK: %[[R:.*]] = arith.index_cast %[[RI]] : i64 to index
// CHECK: return %[[R]] : index


// -----

func.func @remui(%arg0: index, %arg1: index) -> index {
  %i0 = arith.remui %arg0, %arg1 : index
  return %i0 : index
}

// CHECK-LABEL: @remui
// CHECK-SAME: (%[[ARG0:.*]]: index, %[[ARG1:.*]]: index) -> index {
// CHECK: %[[V1:.*]] = arith.index_cast %[[ARG0]] : index to i64
// CHECK: %[[V2:.*]] = arith.index_cast %[[ARG1]] : index to i64
// CHECK: %[[RI:.*]] = arith.remui %[[V1]], %[[V2]] : i64
// CHECK: %[[R:.*]] = arith.index_cast %[[RI]] : i64 to index
// CHECK: return %[[R]] : index

// -----

func.func @subi(%arg0: index, %arg1: index) -> index {
  %i0 = arith.subi %arg0, %arg1 : index
  return %i0 : index
}

// CHECK-LABEL: @subi
// CHECK-SAME: (%[[ARG0:.*]]: index, %[[ARG1:.*]]: index) -> index {
// CHECK: %[[V1:.*]] = arith.index_cast %[[ARG0]] : index to i64
// CHECK: %[[V2:.*]] = arith.index_cast %[[ARG1]] : index to i64
// CHECK: %[[RI:.*]] = arith.subi %[[V1]], %[[V2]] : i64
// CHECK: %[[R:.*]] = arith.index_cast %[[RI]] : i64 to index
// CHECK: return %[[R]] : index

// -----

func.func @xori(%arg0: index, %arg1: index) -> index {
  %i0 = arith.xori %arg0, %arg1 : index
  return %i0 : index
}

// CHECK-LABEL: @xori
// CHECK-SAME: (%[[ARG0:.*]]: index, %[[ARG1:.*]]: index) -> index {
// CHECK: %[[V1:.*]] = arith.index_cast %[[ARG0]] : index to i64
// CHECK: %[[V2:.*]] = arith.index_cast %[[ARG1]] : index to i64
// CHECK: %[[RI:.*]] = arith.xori %[[V1]], %[[V2]] : i64
// CHECK: %[[R:.*]] = arith.index_cast %[[RI]] : i64 to index
// CHECK: return %[[R]] : index

// -----

func.func @complex(%arg0: index, %arg1: index, %arg2: index) -> index {
  %i0 = arith.subi %arg0, %arg1 : index
  %i1 = arith.addi %arg0, %arg1 : index
  %i2 = arith.muli %i0, %arg2 : index
  %i3 = arith.muli %i1, %arg2 : index
  %i5 = arith.remui %i2, %i3 : index
  return %i5 : index
}

// CHECK-LABEL: @complex
// CHECK: arith.subi %{{.*}} : i64
// CHECK: arith.addi %{{.*}} : i64
// CHECK: arith.muli %{{.*}} : i64
// CHECK: arith.muli %{{.*}} : i64
// CHECK: arith.remui %{{.*}} : i64
// CHECK: %[[R:.*]] = arith.index_cast %{{.*}} : i64 to index
// CHECK: return %[[R]] : index

// -----

func.func @fold_index_cast_i32_to_i64(%arg0: i32) -> i64 {
  %0 = arith.index_cast %arg0 : i32 to index
  %1 = arith.index_cast %0 : index to i64
  return %1 : i64
}

// CHECK-LABEL: @fold_index_cast_i32_to_i64
// CHECK-SAME: (%[[ARG0:.*]]: i32) -> i64 {
// CHECK-NOT: arith.index_cast
// CHECK: %[[R:.*]] = arith.extsi %[[ARG0]] : i32 to i64
// CHECK: return %[[R]] : i64

// -----

func.func @fold_index_cast_i64_to_i32(%arg0: i64) -> i32 {
  %0 = arith.index_cast %arg0 : i64 to index
  %1 = arith.index_cast %0 : index to i32
  return %1 : i32
}

// CHECK-LABEL: @fold_index_cast_i64_to_i32
// CHECK-SAME: (%[[ARG0:.*]]: i64) -> i32 {
// CHECK-NOT: arith.index_cast
// CHECK: %[[R:.*]] = arith.trunci %[[ARG0]] : i64 to i32
// CHECK: return %[[R]] : i32

// -----

func.func @fold_index_cast_same_width(%arg0: i32) -> i32 {
  %0 = arith.index_cast %arg0 : i32 to index
  %1 = arith.index_cast %0 : index to i32
  return %1 : i32
}

// CHECK-LABEL: @fold_index_cast_same_width
// CHECK-SAME: (%[[ARG0:.*]]: i32) -> i32 {
// CHECK-NOT: arith.index_cast
// CHECK: return %[[ARG0]] : i32

// -----

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 16 : i16>>} {
  func.func @fold_index_cast_narrow_index(%arg0: i32) -> i64 {
    %0 = arith.index_cast %arg0 : i32 to index
    %1 = arith.index_cast %0 : index to i64
    return %1 : i64
  }
}

// CHECK-LABEL: @fold_index_cast_narrow_index
// CHECK-SAME: (%[[ARG0:.*]]: i32) -> i64 {
// CHECK-NOT: arith.index_cast
// CHECK: %[[T:.*]] = arith.trunci %[[ARG0]] : i32 to i16
// CHECK: %[[E:.*]] = arith.extsi %[[T]] : i16 to i64
// CHECK: return %[[E]] : i64

// -----

func.func @fold_index_cast_tensor(%arg0: tensor<4xi32>) -> tensor<4xi64> {
  %0 = arith.index_cast %arg0 : tensor<4xi32> to tensor<4xindex>
  %1 = arith.index_cast %0 : tensor<4xindex> to tensor<4xi64>
  return %1 : tensor<4xi64>
}

// CHECK-LABEL: @fold_index_cast_tensor
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32>) -> tensor<4xi64> {
// CHECK-NOT: arith.index_cast
// CHECK: %[[R:.*]] = arith.extsi %[[ARG0]] : tensor<4xi32> to tensor<4xi64>
// CHECK: return %[[R]] : tensor<4xi64>

// -----

func.func @fold_index_cast_memref_not_folded(%arg0: memref<4xi32>) -> memref<4xi64> {
  %0 = arith.index_cast %arg0 : memref<4xi32> to memref<4xindex>
  %1 = arith.index_cast %0 : memref<4xindex> to memref<4xi64>
  return %1 : memref<4xi64>
}

// CHECK-LABEL: @fold_index_cast_memref_not_folded
// CHECK-SAME: (%[[ARG0:.*]]: memref<4xi32>) -> memref<4xi64> {
// CHECK-NOT: arith.extsi
// CHECK: %[[C0:.*]] = arith.index_cast %[[ARG0]] : memref<4xi32> to memref<4xindex>
// CHECK: %[[C1:.*]] = arith.index_cast %[[C0]] : memref<4xindex> to memref<4xi64>
// CHECK: return %[[C1]] : memref<4xi64>
