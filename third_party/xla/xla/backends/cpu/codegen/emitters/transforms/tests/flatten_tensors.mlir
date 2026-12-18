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
// RUN: emitters_opt %s -split-input-file -xla-cpu-flatten-tensors \
// RUN: --verify-diagnostics | FileCheck %s

func.func @cpu_load(%arg0: !xla_cpu.call_frame) -> tensor<10x10x4xf32> {
  %0 = xla_cpu.load %arg0, 0 : tensor<10x10x4xf32>
  return %0 : tensor<10x10x4xf32>
}
// CHECK-LABEL: func.func @cpu_load
// CHECK-SAME: -> tensor<400xf32>
// CHECK-NOT:  builtin.unrealized_conversion_cast

// -----

func.func @cpu_load_extract(%arg0: !xla_cpu.call_frame, %i: index, %j: index)
    -> f32 {
  %0 = xla_cpu.load %arg0, 0 : tensor<2x4xf32>
  %v = tensor.extract %0[%i, %j] : tensor<2x4xf32>
  return %v : f32
}
// CHECK: #[[$MAP:.+]] = #xla.indexing_map<"(d0, d1) -> (d0 * 4 + d1), domain: d0 in [0, 1], d1 in [0, 3]">
// CHECK-LABEL: func.func @cpu_load_extract(
// CHECK-SAME:      %[[CF:.*]]: !xla_cpu.call_frame, %[[I:.*]]: index, %[[J:.*]]: index) -> f32 {
// CHECK-NOT:     builtin.unrealized_conversion_cast
// CHECK:         %[[LOAD:.*]] = xla_cpu.load %[[CF]], 0 : tensor<8xf32>
// CHECK:         %[[IDX:.*]] = xla.apply_indexing #[[$MAP]](%[[I]], %[[J]])
// CHECK:         %[[VAL:.*]] = tensor.extract %[[LOAD]][%[[IDX]]] : tensor<8xf32>
// CHECK:         return %[[VAL]] : f32

// -----

func.func @cpu_load_flat(%arg0: !xla_cpu.call_frame) -> tensor<8xf32> {
  %0 = xla_cpu.load %arg0, 0 : tensor<8xf32>
  return %0 : tensor<8xf32>
}
// CHECK-LABEL: func.func @cpu_load_flat
// CHECK-SAME: -> tensor<8xf32>
// CHECK-NOT:  builtin.unrealized_conversion_cast
// CHECK:      %[[LOAD:.*]] = xla_cpu.load %{{.*}}, 0 : tensor<8xf32>
// CHECK:      return %[[LOAD]] : tensor<8xf32>

// -----

func.func @cpu_load_memref(%arg0: !xla_cpu.call_frame) -> memref<2x4xf32> {
  %0 = xla_cpu.load %arg0, 0 : memref<2x4xf32>
  return %0 : memref<2x4xf32>
}
// CHECK-LABEL: func.func @cpu_load_memref
// CHECK-SAME: -> memref<2x4xf32>
// CHECK-NOT:  builtin.unrealized_conversion_cast
// CHECK:      %[[LOAD:.*]] = xla_cpu.load %{{.*}}, 0 : memref<2x4xf32>
// CHECK:      return %[[LOAD]] : memref<2x4xf32>

// -----

func.func @cpu_load_dynamic(%arg0: !xla_cpu.call_frame) -> tensor<?x4xf32> {
  %0 = xla_cpu.load %arg0, 0 : tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}
// CHECK-LABEL: func.func @cpu_load_dynamic
// CHECK-SAME: -> tensor<?x4xf32>
// CHECK-NOT:  builtin.unrealized_conversion_cast
// CHECK:      %[[LOAD:.*]] = xla_cpu.load %{{.*}}, 0 : tensor<?x4xf32>
// CHECK:      return %[[LOAD]] : tensor<?x4xf32>
