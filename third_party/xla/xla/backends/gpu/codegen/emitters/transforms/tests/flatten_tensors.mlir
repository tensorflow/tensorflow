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
// RUN: emitters_opt %s -split-input-file -xla-gpu-flatten-tensors \
// RUN: --verify-diagnostics | FileCheck %s

func.func @allocate_shared() -> tensor<10x15xf32> {
  %shmem = xla_gpu.allocate_shared : tensor<10x15xf32>
  func.return %shmem : tensor<10x15xf32>
}
// CHECK-LABEL: func.func @allocate_shared() -> tensor<150xf32>
// CHECK:         xla_gpu.allocate_shared : tensor<150xf32>
// CHECK-NOT:     builtin.unrealized_conversion_cast

// -----

func.func @sync() -> (tensor<8x4xf32>, tensor<8x4xf32>) {
  %shared1 = xla_gpu.allocate_shared : tensor<8x4xf32>
  %shared2 = xla_gpu.allocate_shared : tensor<8x4xf32>
  %sync:2 = xla_gpu.sync_threads %shared1, %shared2
    : tensor<8x4xf32>, tensor<8x4xf32>
  return %sync#0, %sync#1 : tensor<8x4xf32>, tensor<8x4xf32>
}
// CHECK-LABEL: func.func @sync() -> (tensor<32xf32>, tensor<32xf32>) {
// CHECK:         %[[SHARED1:.*]] = xla_gpu.allocate_shared : tensor<32xf32>
// CHECK:         %[[SHARED2:.*]] = xla_gpu.allocate_shared : tensor<32xf32>
// CHECK:         %[[SYNC:.*]] = xla_gpu.sync_threads %[[SHARED1]], %[[SHARED2]]
// CHECK-SAME:      : tensor<32xf32>, tensor<32xf32>
// CHECK-NEXT:    return

// -----

func.func @sync_cluster() -> tensor<8x4xf32> {
  %shared = xla_gpu.allocate_shared : tensor<8x4xf32>
  %sync = xla_gpu.sync_threads scope <cluster> %shared : tensor<8x4xf32>
  return %sync : tensor<8x4xf32>
}
// CHECK-LABEL: func.func @sync_cluster() -> tensor<32xf32> {
// CHECK:         %[[SHARED:.*]] = xla_gpu.allocate_shared : tensor<32xf32>
// CHECK:         %[[SYNC:.*]] = xla_gpu.sync_threads scope <cluster> %[[SHARED]]
// CHECK-SAME:      : tensor<32xf32>
// CHECK-NEXT:    return

// -----

func.func @sync_mixed_rank(%i: index) -> (tensor<16xf32>, f32) {
  %shared1 = xla_gpu.allocate_shared : tensor<16xf32>
  %shared2 = xla_gpu.allocate_shared : tensor<8x4xf32>
  %sync:2 = xla_gpu.sync_threads %shared1, %shared2
    : tensor<16xf32>, tensor<8x4xf32>
  %v = tensor.extract %sync#1[%i, %i] : tensor<8x4xf32>
  return %sync#0, %v : tensor<16xf32>, f32
}
// CHECK-LABEL: func.func @sync_mixed_rank(
// CHECK:         %[[SHARED1:.*]] = xla_gpu.allocate_shared : tensor<16xf32>
// CHECK:         %[[SHARED2:.*]] = xla_gpu.allocate_shared : tensor<32xf32>
// CHECK:         %[[SYNC0:.*]], %[[SYNC1:.*]] = xla_gpu.sync_threads %[[SHARED1]], %[[SHARED2]]
// CHECK-SAME:      : tensor<16xf32>, tensor<32xf32>
// CHECK:         %[[V:.*]] = tensor.extract %[[SYNC1]][{{.*}}] : tensor<32xf32>
// CHECK-NEXT:    return %[[SYNC0]], %[[V]] : tensor<16xf32>, f32

// -----

func.func @sync_dynamic(%arg0: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %sync = xla_gpu.sync_threads %arg0 : tensor<?x4xf32>
  return %sync : tensor<?x4xf32>
}
// CHECK-LABEL: func.func @sync_dynamic(
// CHECK-SAME:      %[[ARG:.*]]: tensor<?x4xf32>) -> tensor<?x4xf32> {
// CHECK-NOT:     builtin.unrealized_conversion_cast
// CHECK:         %[[SYNC:.*]] = xla_gpu.sync_threads %[[ARG]] : tensor<?x4xf32>
// CHECK-NEXT:    return %[[SYNC]] : tensor<?x4xf32>

// -----

func.func @sync_mixed_dynamic(%arg0: tensor<?x4xf32>) -> (tensor<?x4xf32>, tensor<8x4xf32>) {
  %shared = xla_gpu.allocate_shared : tensor<8x4xf32>
  %sync:2 = xla_gpu.sync_threads %arg0, %shared
    : tensor<?x4xf32>, tensor<8x4xf32>
  return %sync#0, %sync#1 : tensor<?x4xf32>, tensor<8x4xf32>
}
// CHECK-LABEL: func.func @sync_mixed_dynamic(
// CHECK-SAME:      %[[ARG:.*]]: tensor<?x4xf32>) -> (tensor<?x4xf32>, tensor<32xf32>) {
// CHECK-NOT:     builtin.unrealized_conversion_cast
// CHECK:         %[[SHARED:.*]] = xla_gpu.allocate_shared : tensor<32xf32>
// CHECK:         %[[SYNC0:.*]], %[[SYNC1:.*]] = xla_gpu.sync_threads %[[ARG]], %[[SHARED]]
// CHECK-SAME:      : tensor<?x4xf32>, tensor<32xf32>
// CHECK-NEXT:    return %[[SYNC0]], %[[SYNC1]] : tensor<?x4xf32>, tensor<32xf32>
