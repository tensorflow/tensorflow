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
// RUN: emitters_opt %s --split-input-file | FileCheck %s
// Verify the printed output can be parsed.
// RUN: emitters_opt %s --split-input-file | emitters_opt --split-input-file | FileCheck %s
// Verify the generic form can be parsed.
// RUN: emitters_opt %s --split-input-file --mlir-print-op-generic | emitters_opt --split-input-file | FileCheck %s

func.func @shared_and_sync() -> (tensor<2xf32>, tensor<2xf32>) {
  %shared1 = xla_gpu.allocate_shared : tensor<2xf32>
  %shared2 = xla_gpu.allocate_shared : tensor<2xf32>
  %sync:2 = xla_gpu.sync_threads %shared1, %shared2
    : tensor<2xf32>, tensor<2xf32>
  return %sync#0, %sync#1 : tensor<2xf32>, tensor<2xf32>
}
// CHECK-LABEL: @shared_and_sync
// CHECK-NEXT: allocate_shared
// CHECK-NEXT: allocate_shared
// CHECK-NEXT: sync_threads
// CHECK-NEXT: return

// -----

func.func @do_nothing(%a: f32, %b: i32, %c: f32, %d: i32) -> (f32, i32) {
  return %a, %b : f32, i32
}
func.func @shuffler(%a: f32, %b: i32) -> (f32, i32) {
  %ret:2 = xla_gpu.shuffle_reduce(%a, %b) to 4 combiner=@do_nothing
    {xla.range = [0 : index, 42 : index]} : f32, i32
  return %ret#0, %ret#1 : f32, i32
}
// CHECK-LABEL: func.func @shuffler(
// CHECK-SAME:    %[[IN1:.*]]: f32, %[[IN2:.*]]: i32)

// CHECK:        xla_gpu.shuffle_reduce(%[[IN1]], %[[IN2]]) to 4
// CHECK-SAME:    combiner=@do_nothing {xla.range = [0 : index, 42 : index]}
// CHECK-SAME:    : f32, i32

// -----

func.func @dsmem_extract_insert(%cta: index, %idx: index, %val: f32) -> f32 {
  %shared = xla_gpu.allocate_shared : tensor<16xf32>
  %ins = xla_gpu.dsmem_insert %val into %shared[%cta, %idx] : tensor<16xf32>
  %sync = xla_gpu.sync_threads scope <cluster> %ins : tensor<16xf32>
  %ext = xla_gpu.dsmem_extract %sync[%cta, %idx] : tensor<16xf32>
  return %ext : f32
}
// CHECK-LABEL: func.func @dsmem_extract_insert(
// CHECK-SAME:    %[[CTA:.*]]: index, %[[IDX:.*]]: index, %[[VAL:.*]]: f32)
// CHECK:         %[[SHMEM:.*]] = xla_gpu.allocate_shared : tensor<16xf32>
// CHECK:         %[[INS:.*]] = xla_gpu.dsmem_insert %[[VAL]] into %[[SHMEM]][%[[CTA]], %[[IDX]]] : tensor<16xf32>
// CHECK:         %[[SYNC:.*]] = xla_gpu.sync_threads scope <cluster> %[[INS]] : tensor<16xf32>
// CHECK:         %[[EXT:.*]] = xla_gpu.dsmem_extract %[[SYNC]][%[[CTA]], %[[IDX]]] : tensor<16xf32>
// CHECK:         return %[[EXT]] : f32
