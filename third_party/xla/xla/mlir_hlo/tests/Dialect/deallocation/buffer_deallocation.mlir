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
// RUN: mlir-hlo-opt %s -split-input-file -buffer-deallocation | FileCheck %s

// Verifies that cloning an unknown-origin ranked memref argument emits
// memref.alloc + memref.copy instead of bufferization.clone.
// CHECK-LABEL: func.func @clone_ranked_arg
// CHECK-SAME: (%[[ARG:.*]]: memref<?xf32>, %[[COND:.*]]: i1, %[[N:.*]]: index)
func.func @clone_ranked_arg(%arg: memref<?xf32>, %cond: i1, %n: index) -> memref<?xf32> {
  // CHECK: %[[IF:.*]] = scf.if %[[COND]]
  // CHECK:   %[[DIM:.*]] = memref.dim %[[ARG]], %{{.*}} : memref<?xf32>
  // CHECK:   %[[CLONE:.*]] = memref.alloc(%[[DIM]]) : memref<?xf32>
  // CHECK:   memref.copy %[[ARG]], %[[CLONE]] : memref<?xf32> to memref<?xf32>
  // CHECK:   scf.yield %[[CLONE]] : memref<?xf32>
  // CHECK: } else {
  // CHECK:   %[[LOCAL:.*]] = memref.alloc(%[[N]]) : memref<?xf32>
  // CHECK:   scf.yield %{{.*}} : memref<?xf32>
  // CHECK: }
  // CHECK: return %[[IF]]
  %res = scf.if %cond -> (memref<?xf32>) {
    scf.yield %arg : memref<?xf32>
  } else {
    %local = memref.alloc(%n) : memref<?xf32>
    scf.yield %local : memref<?xf32>
  }
  return %res : memref<?xf32>
}

// -----

// Verifies that cloning an unknown-origin unranked memref argument emits a
// dynamic shape loop + memref.alloc + memref.reshape + memref.copy.
// CHECK-LABEL: func.func @clone_unranked_arg
// CHECK-SAME: (%[[ARG:.*]]: memref<*xf32>, %[[COND:.*]]: i1, %[[N:.*]]: index)
func.func @clone_unranked_arg(%arg: memref<*xf32>, %cond: i1, %n: index) -> memref<*xf32> {
  // CHECK: %[[IF:.*]] = scf.if %[[COND]]
  // CHECK:   %[[RANK:.*]] = memref.rank %[[ARG]] : memref<*xf32>
  // CHECK:   %[[SHAPE:.*]] = memref.alloca(%[[RANK]]) : memref<?xindex>
  // CHECK:   %[[SIZE:.*]] = scf.for
  // CHECK:   %[[FLAT:.*]] = memref.alloc(%[[SIZE]]) : memref<?xf32>
  // CHECK:   %[[RESHAPED:.*]] = memref.reshape %[[FLAT]](%[[SHAPE]]) : (memref<?xf32>, memref<?xindex>) -> memref<*xf32>
  // CHECK:   memref.copy %[[ARG]], %[[RESHAPED]] : memref<*xf32> to memref<*xf32>
  // CHECK:   scf.yield %[[RESHAPED]] : memref<*xf32>
  %res = scf.if %cond -> (memref<*xf32>) {
    scf.yield %arg : memref<*xf32>
  } else {
    %local = memref.alloc(%n) : memref<?xf32>
    %cast = memref.cast %local : memref<?xf32> to memref<*xf32>
    scf.yield %cast : memref<*xf32>
  }
  return %res : memref<*xf32>
}

// -----

// Verifies that cloning an unranked memref in a non-default memory space
// preserves the memory space on the temporary 1D allocation and memref.reshape.
// CHECK-LABEL: func.func @clone_unranked_arg_memspace
// CHECK-SAME: (%[[ARG:.*]]: memref<*xf32, 1>, %[[COND:.*]]: i1, %[[N:.*]]: index)
func.func @clone_unranked_arg_memspace(
    %arg: memref<*xf32, 1>, %cond: i1, %n: index) -> memref<*xf32, 1> {
  // CHECK: %[[IF:.*]] = scf.if %[[COND]]
  // CHECK:   %[[RANK:.*]] = memref.rank %[[ARG]] : memref<*xf32, 1>
  // CHECK:   %[[SHAPE:.*]] = memref.alloca(%[[RANK]]) : memref<?xindex>
  // CHECK:   %[[SIZE:.*]] = scf.for
  // CHECK:   %[[FLAT:.*]] = memref.alloc(%[[SIZE]]) : memref<?xf32, 1>
  // CHECK:   %[[RESHAPED:.*]] = memref.reshape %[[FLAT]](%[[SHAPE]]) : (memref<?xf32, 1>, memref<?xindex>) -> memref<*xf32, 1>
  // CHECK:   memref.copy %[[ARG]], %[[RESHAPED]] : memref<*xf32, 1> to memref<*xf32, 1>
  // CHECK:   scf.yield %[[RESHAPED]] : memref<*xf32, 1>
  %res = scf.if %cond -> (memref<*xf32, 1>) {
    scf.yield %arg : memref<*xf32, 1>
  } else {
    %local = memref.alloc(%n) : memref<?xf32, 1>
    %cast = memref.cast %local : memref<?xf32, 1> to memref<*xf32, 1>
    scf.yield %cast : memref<*xf32, 1>
  }
  return %res : memref<*xf32, 1>
}
