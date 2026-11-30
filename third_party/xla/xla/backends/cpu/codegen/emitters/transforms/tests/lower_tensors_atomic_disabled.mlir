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
// Default `-xla-cpu-lower-tensors` options are fail closed for all atomics.
// RUN: emitters_opt %s -split-input-file --verify-diagnostics \
// RUN: -xla-cpu-lower-tensors

func.func @default_rejects_atomic_store_i32(
    %in: tensor<8xi32>, %val: i32, %i: index) -> tensor<8xi32> {
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xi32>
  return %ret : tensor<8xi32>
}

// -----

func.func @default_rejects_atomic_store_i1(
    %in: tensor<8xi1>, %val: i1, %i: index) -> tensor<8xi1> {
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xi1>
  return %ret : tensor<8xi1>
}

// -----

func.func @default_rejects_atomic_rmw_i32(
    %in: tensor<8xi32>, %val: i32, %i: index) -> tensor<8xi32> {
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_rmw %in[%i] : tensor<8xi32> {
    ^bb0(%current : i32):
      %sum = arith.addi %current, %val : i32
      xla.yield %sum : i32
  }
  return %ret : tensor<8xi32>
}

// -----

func.func @default_rejects_atomic_rmw_f32(
    %in: tensor<8xf32>, %val: f32, %i: index) -> tensor<8xf32> {
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_rmw %in[%i] : tensor<8xf32> {
    ^bb0(%current : f32):
      %sum = arith.addf %current, %val : f32
      xla.yield %sum : f32
  }
  return %ret : tensor<8xf32>
}

// -----

func.func @default_rejects_cross_lane_vector_atomic_rmw(
    %in: tensor<8xi32> {llvm.align = 16 : index}) -> tensor<8xi32> {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_rmw %in[%c0] : tensor<8xi32> {
    ^bb0(%current : vector<2xi32>):
      %rev = vector.shuffle %current, %current [1, 0] : vector<2xi32>, vector<2xi32>
      xla.yield %rev : vector<2xi32>
  }
  return %ret : tensor<8xi32>
}
