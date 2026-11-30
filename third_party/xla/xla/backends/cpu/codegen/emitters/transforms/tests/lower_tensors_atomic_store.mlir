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
// RUN: emitters_opt %s -split-input-file --verify-diagnostics \
// RUN: -xla-cpu-lower-tensors="max_atomic_store_bit_width=128" \
// RUN: | FileCheck %s

// Direct monotonic CPU atomic stores lower when `max_atomic_rmw_bit_width` is 0
// (for example on AArch64 with `-lse,+outline-atomics`) while still rejecting
// `atomic_rmw`, and avoid `cmpxchg` on `i1`.

func.func @atomic_store_i1(
    %in: tensor<8xi1>, %val: i1, %i: index) -> tensor<8xi1> {
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xi1>
  return %ret : tensor<8xi1>
}
// CHECK-LABEL: @atomic_store_i1
// CHECK-NOT:     llvm.cmpxchg
// CHECK:         %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK:         %[[EXT:.*]] = arith.extui %{{.*}} : i1 to i8
// CHECK:         llvm.store %[[EXT]], %[[ADDR]] atomic monotonic <alignment = 1> : i8, !llvm.ptr
// CHECK-NOT:     llvm.cmpxchg

// -----

func.func @atomic_store_f32(
    %in: tensor<8xf32>, %val: f32, %i: index) -> tensor<8xf32> {
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xf32>
  return %ret : tensor<8xf32>
}
// CHECK-LABEL: @atomic_store_f32
// CHECK-NOT:     llvm.cmpxchg
// CHECK:         %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK:         llvm.store %{{.*}}, %[[ADDR]] atomic monotonic <alignment = 4> : f32, !llvm.ptr

// -----

func.func @atomic_store_f8(
    %in: tensor<8xf8E5M2>, %val: f8E5M2, %i: index) -> tensor<8xf8E5M2> {
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xf8E5M2>
  return %ret : tensor<8xf8E5M2>
}
// CHECK-LABEL: @atomic_store_f8
// CHECK-NOT:     llvm.cmpxchg
// CHECK:         %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK:         %[[BITS:.*]] = arith.bitcast %{{.*}} : f8E5M2 to i8
// CHECK:         llvm.store %[[BITS]], %[[ADDR]] atomic monotonic <alignment = 1> : i8, !llvm.ptr

// -----

func.func @atomic_store_c64(
    %in: tensor<8xcomplex<f32>>, %val: complex<f32>, %i: index)
    -> tensor<8xcomplex<f32>> {
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xcomplex<f32>>
  return %ret : tensor<8xcomplex<f32>>
}
// CHECK-LABEL: @atomic_store_c64
// CHECK-NOT:     llvm.cmpxchg
// CHECK:         %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK:         llvm.store %{{.*}}, %[[ADDR]] atomic monotonic <alignment = 8> : i64, !llvm.ptr

// -----

func.func @atomic_store_c128_without_cmpxchg(
    %in: tensor<8xcomplex<f64>>, %val: complex<f64>, %i: index)
    -> tensor<8xcomplex<f64>> {
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xcomplex<f64>>
  return %ret : tensor<8xcomplex<f64>>
}
// CHECK-LABEL: @atomic_store_c128_without_cmpxchg
// CHECK-NOT:     llvm.cmpxchg
// CHECK:         %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK:         llvm.store %{{.*}}, %[[ADDR]] atomic monotonic <alignment = 16> : i128, !llvm.ptr

// -----

func.func @store_only_rejects_atomic_rmw(
    %in: tensor<8xi32>, %val: i32, %i: index) -> tensor<8xi32> {
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_rmw %in[%i] : tensor<8xi32> {
    ^bb0(%current : i32):
      %sum = arith.addi %current, %val : i32
      xla.yield %sum : i32
  }
  return %ret : tensor<8xi32>
}
