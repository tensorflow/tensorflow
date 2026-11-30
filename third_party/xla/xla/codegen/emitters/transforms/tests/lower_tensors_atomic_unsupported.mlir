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
// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: --verify-diagnostics \
// RUN: -xla-cpu-lower-tensors="max_atomic_store_bit_width=64 max_atomic_rmw_bit_width=64"

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: --verify-diagnostics \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='cuda_compute_capability {major: 8}'"

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: --verify-diagnostics \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='rocm_compute_capability {gcn_arch_name: \"gfx942:sramecc+:xnack\"}'"

// Targets capped at 64 bit atomics reject 128 bit atomic operations.

func.func @atomic_rmw_i128(
    %in: tensor<8xi128>, %val: i128, %i: index) -> tensor<8xi128> {
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_rmw %in[%i] : tensor<8xi128> {
    ^bb0(%current : i128):
      %m = arith.muli %current, %val : i128
      xla.yield %m : i128
  }
  return %ret : tensor<8xi128>
}

// -----

func.func @atomic_store_f128(
    %in: tensor<8xf128>, %val: f128, %i: index) -> tensor<8xf128> {
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xf128>
  return %ret : tensor<8xf128>
}

// -----

func.func @atomic_store_c128(
    %in: tensor<8xcomplex<f64>>, %val: complex<f64>, %i: index)
    -> tensor<8xcomplex<f64>> {
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xcomplex<f64>>
  return %ret : tensor<8xcomplex<f64>>
}

// -----

// Cross lane vector atomicCAS requires proven vector word alignment because the
// vector width exceeds the element stride.

func.func @unaligned_cross_lane_vector_atomic_rmw(
    %in: tensor<8xi32> {llvm.align = 16 : index}) -> tensor<8xi32> {
  %c1 = arith.constant 1 : index
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_rmw %in[%c1] : tensor<8xi32> {
    ^bb0(%current : vector<2xi32>):
      %rev = vector.shuffle %current, %current [1, 0] : vector<2xi32>, vector<2xi32>
      xla.yield %rev : vector<2xi32>
  }
  return %ret : tensor<8xi32>
}

// -----

// No buffer backs the result of an unknown op, so there is no address to store
// to.

func.func @atomic_store_untraceable_destination(%val: f32, %i: index)
    -> tensor<8xf32> {
  %unknown = "dummy.op"() : () -> tensor<8xf32>
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_store %val into %unknown[%i] : tensor<8xf32>
  return %ret : tensor<8xf32>
}

// -----

func.func @atomic_rmw_untraceable_destination(%val: i32, %i: index)
    -> tensor<8xi32> {
  %unknown = "dummy.op"() : () -> tensor<8xi32>
  // expected-error @+1 {{failed to lower to LLVM atomic operation}}
  %ret = xla.atomic_rmw %unknown[%i] : tensor<8xi32> {
    ^bb0(%current : i32):
      %a = arith.addi %current, %val : i32
      xla.yield %a : i32
  }
  return %ret : tensor<8xi32>
}
