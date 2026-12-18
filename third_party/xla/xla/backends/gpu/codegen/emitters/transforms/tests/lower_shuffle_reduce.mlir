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
// RUN: emitters_opt %s -xla-gpu-lower-shuffle-reduce --split-input-file \
// RUN:   -verify-diagnostics | FileCheck %s
// RUN: emitters_opt %s -xla-gpu-lower-shuffle-reduce="warp_size=64" \
// RUN:   --split-input-file -verify-diagnostics \
// RUN: | FileCheck %s --check-prefix=CHECK-W64

func.func @combiner(%a: f32, %b: i32, %c: f32, %d: i32) -> (f32, i32) {
  return %a, %b : f32, i32
}

func.func @shuffler(%a: f32, %b: i32) -> (f32, i32) {
  %ret:2 = xla_gpu.shuffle_reduce (%a, %b) to 4 combiner=@combiner: f32, i32
  return %ret#0, %ret#1 : f32, i32
}
// CHECK: @shuffler(%[[A:.*]]: f32, %[[B:.*]]: i32)
// CHECK-DAG: %[[C1:.*]] = arith.constant 1
// CHECK-DAG: %[[C2:.*]] = arith.constant 2
// CHECK-DAG: %[[C4:.*]] = arith.constant 4
// CHECK-DAG: %[[C32:.*]] = arith.constant 32
// CHECK: %[[A4H:.*]], {{.*}} = gpu.shuffle down %[[A]], %[[C4]], %[[C32]]
// CHECK: %[[B4H:.*]], {{.*}} = gpu.shuffle down %[[B]], %[[C4]], %[[C32]]
// CHECK: %[[AB4_0:.*]], %[[AB4_1:.*]] = xla.pure_call @combiner(%[[A]], %[[B]], %[[A4H]], %[[B4H]])
// CHECK: %[[A2H:.*]], {{.*}} = gpu.shuffle down %[[AB4_0]], %[[C2]], %[[C32]]
// CHECK: %[[B2H:.*]], {{.*}} = gpu.shuffle down %[[AB4_1]], %[[C2]], %[[C32]]
// CHECK: %[[AB2_0:.*]], %[[AB2_1:.*]] = xla.pure_call @combiner(%[[AB4_0]], %[[AB4_1]], %[[A2H]], %[[B2H]])
// CHECK: %[[A1H:.*]], {{.*}} = gpu.shuffle down %[[AB2_0]], %[[C1]], %[[C32]]
// CHECK: %[[B1H:.*]], {{.*}} = gpu.shuffle down %[[AB2_1]], %[[C1]], %[[C32]]
// CHECK: %[[AB1_0:.*]], %[[AB1_1:.*]] = xla.pure_call @combiner(%[[AB2_0]], %[[AB2_1]], %[[A1H]], %[[B1H]])
// CHECK: return %[[AB1_0]], %[[AB1_1]]
// CHECK-W64: @shuffler(%[[A:.*]]: f32, %[[B:.*]]: i32)
// CHECK-W64-DAG: %[[C1:.*]] = arith.constant 1
// CHECK-W64-DAG: %[[C2:.*]] = arith.constant 2
// CHECK-W64-DAG: %[[C4:.*]] = arith.constant 4
// CHECK-W64-DAG: %[[C64:.*]] = arith.constant 64
// CHECK-W64: gpu.shuffle down %[[A]], %[[C4]], %[[C64]]
// CHECK-W64: gpu.shuffle down %[[B]], %[[C4]], %[[C64]]
// CHECK-W64: gpu.shuffle down {{.*}}, %[[C2]], %[[C64]]
// CHECK-W64: gpu.shuffle down {{.*}}, %[[C2]], %[[C64]]
// CHECK-W64: gpu.shuffle down {{.*}}, %[[C1]], %[[C64]]
// CHECK-W64: gpu.shuffle down {{.*}}, %[[C1]], %[[C64]]

// -----

func.func @combiner(%a: f64, %b: f64) -> f64 {
  return %a : f64
}

func.func @shuffler(%a: f64) -> f64 {
  %ret = xla_gpu.shuffle_reduce(%a) to 1 combiner=@combiner : f64
  return %ret : f64
}
// CHECK: @shuffler(%[[A:.*]]: f64
// CHECK: gpu.shuffle down {{.*}}, %[[C1]]
// CHECK: gpu.shuffle down {{.*}}, %[[C1]]

// -----

func.func @combiner(%a: complex<f64>, %b: complex<f64>) -> complex<f64> {
  return %a : complex<f64>
}

func.func @shuffler(%a: complex<f64>) -> complex<f64> {
  %ret = xla_gpu.shuffle_reduce(%a) to 1 combiner=@combiner : complex<f64>
  return %ret : complex<f64>
}
// CHECK: @shuffler
// CHECK-COUNT-4: gpu.shuffle down {{.*}}, %[[C1]]

// -----

func.func @combiner(%a: ui64, %b: ui64) -> ui64 {
  return %a : ui64
}

func.func @shuffler(%a: ui64) -> ui64 {
  %ret = xla_gpu.shuffle_reduce (%a) to 1 combiner=@combiner : ui64
  return %ret : ui64
}
// CHECK: @shuffler
// CHECK: unrealized_conversion_cast
// CHECK-COUNT-2: gpu.shuffle down {{.*}}, %[[C1]]

// -----

func.func @combiner(%a: i8, %b: i8) -> i8 {
  return %a : i8
}

func.func @shuffler_i8(%a: i8) -> i8 {
  %ret = xla_gpu.shuffle_reduce (%a) to 1 combiner=@combiner : i8
  return %ret : i8
}
// CHECK: @shuffler_i8(
// CHECK-NOT: vector
// CHECK-COUNT-1: gpu.shuffle down {{.*}}, %[[C1]]

// -----

func.func @combiner(%a: f32, %b: f32) -> f32 {
  return %a : f32
}

func.func @shuffler_zero(%a: f32) -> f32 {
  %ret = xla_gpu.shuffle_reduce (%a) to 0 combiner=@combiner : f32
  return %ret : f32
}
// CHECK: @shuffler_zero(%[[A:.*]]: f32)
// CHECK-NOT: gpu.shuffle
// CHECK-NOT: xla.pure_call
// CHECK: return %[[A]]

// -----

func.func @combiner(%a: f32, %b: f32) -> f32 {
  return %a : f32
}

func.func @shuffler_negative(%a: f32) -> f32 {
  // expected-error @+1 {{'xla_gpu.shuffle_reduce' op max_distance must be 0 or a power of 2 < warp_size}}
  %ret = xla_gpu.shuffle_reduce (%a) to -1 combiner=@combiner : f32
  return %ret : f32
}

// -----

func.func @combiner(%a: f32, %b: f32) -> f32 {
  return %a : f32
}

func.func @shuffler_int64_min(%a: f32) -> f32 {
  // expected-error @+1 {{'xla_gpu.shuffle_reduce' op max_distance must be 0 or a power of 2 < warp_size}}
  %ret = xla_gpu.shuffle_reduce (%a) to -9223372036854775808 combiner=@combiner : f32
  return %ret : f32
}

// -----

func.func @combiner(%a: f32, %b: f32) -> f32 {
  return %a : f32
}

func.func @shuffler_non_power_of_two(%a: f32) -> f32 {
  // expected-error @+1 {{'xla_gpu.shuffle_reduce' op max_distance must be 0 or a power of 2 < warp_size}}
  %ret = xla_gpu.shuffle_reduce (%a) to 3 combiner=@combiner : f32
  return %ret : f32
}

// -----

func.func @combiner(%a: f32, %b: f32) -> f32 {
  return %a : f32
}

func.func @shuffler_too_large(%a: f32) -> f32 {
  // expected-error @+1 {{'xla_gpu.shuffle_reduce' op max_distance must be 0 or a power of 2 < warp_size}}
  %ret = xla_gpu.shuffle_reduce (%a) to 64 combiner=@combiner : f32
  return %ret : f32
}
