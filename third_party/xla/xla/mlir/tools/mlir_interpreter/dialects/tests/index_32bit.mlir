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
// RUN: mlir-interpreter-runner %s -run-all --index-bitwidth=32 | FileCheck %s

func.func @constants() -> (index, vector<4xindex>, tensor<2xindex>) {
  %s = arith.constant 4294967301 : index
  %v = arith.constant dense<[1, 2147483647, -1, 4294967298]> : vector<4xindex>
  %t = arith.constant dense<4294967305> : tensor<2xindex>
  return %s, %v, %t : index, vector<4xindex>, tensor<2xindex>
}

// CHECK-LABEL: @constants
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 5
// CHECK-NEXT{LITERAL}: vector<4xi32>: [1, 2147483647, -1, 2]
// CHECK-NEXT{LITERAL}: TensorOrMemref<2xi32>: [9, 9]

func.func @addi_wraparound() -> index {
  %max = arith.constant 2147483647 : index
  %one = arith.constant 1 : index
  %sum = arith.addi %max, %one : index
  return %sum : index
}

// CHECK-LABEL: @addi_wraparound
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: -2147483648

func.func @shrui_high_bit() -> index {
  %neg_one = arith.constant -1 : index
  %one = arith.constant 1 : index
  %shifted = arith.shrui %neg_one, %one : index
  return %shifted : index
}

// CHECK-LABEL: @shrui_high_bit
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 2147483647

func.func @cmpi_ult() -> (i1, i1) {
  %high = arith.constant 2147483648 : index
  %one = arith.constant 1 : index
  %ult = arith.cmpi ult, %high, %one : index
  %slt = arith.cmpi slt, %high, %one : index
  return %ult, %slt : i1, i1
}

// CHECK-LABEL: @cmpi_ult
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i1: false
// CHECK-NEXT{LITERAL}: i1: true

func.func @index_cast() -> (index, i64, tensor<2xindex>, vector<2xi64>) {
  %wide = arith.constant 4294967303 : i64
  %idx = arith.index_cast %wide : i64 to index
  %high = arith.constant 2147483648 : index
  %sext = arith.index_cast %high : index to i64
  %wide_t = arith.constant dense<[4294967303, -1]> : tensor<2xi64>
  %idx_t = arith.index_cast %wide_t : tensor<2xi64> to tensor<2xindex>
  %idx_v = arith.constant dense<[2147483648, 3]> : vector<2xindex>
  %sext_v = arith.index_cast %idx_v : vector<2xindex> to vector<2xi64>
  return %idx, %sext, %idx_t, %sext_v : index, i64, tensor<2xindex>, vector<2xi64>
}

// CHECK-LABEL: @index_cast
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 7
// CHECK-NEXT{LITERAL}: i64: -2147483648
// CHECK-NEXT{LITERAL}: TensorOrMemref<2xi32>: [7, -1]
// CHECK-NEXT{LITERAL}: vector<2xi64>: [-2147483648, 3]

func.func @alloc_empty_alloca_and_dims() -> (tensor<2xindex>, tensor<2xindex>, memref<2xindex>, index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  %c20 = arith.constant 20 : index

  %alloc_t = bufferization.alloc_tensor() : tensor<2xindex>
  %alloc_t1 = tensor.insert %c10 into %alloc_t[%c0] : tensor<2xindex>
  %alloc_t2 = tensor.insert %c20 into %alloc_t1[%c1] : tensor<2xindex>

  %empty_t = tensor.empty() : tensor<2xindex>
  %empty_t1 = tensor.insert %c20 into %empty_t[%c0] : tensor<2xindex>
  %empty_t2 = tensor.insert %c10 into %empty_t1[%c1] : tensor<2xindex>

  %alloca = memref.alloca() : memref<2xindex>
  memref.store %c10, %alloca[%c0] : memref<2xindex>
  memref.store %c20, %alloca[%c1] : memref<2xindex>

  %tdim = tensor.dim %empty_t2, %c0 : tensor<2xindex>
  %mdim = memref.dim %alloca, %c0 : memref<2xindex>
  return %alloc_t2, %empty_t2, %alloca, %tdim, %mdim : tensor<2xindex>, tensor<2xindex>, memref<2xindex>, index, index
}

// CHECK-LABEL: @alloc_empty_alloca_and_dims
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: TensorOrMemref<2xi32>: [10, 20]
// CHECK-NEXT{LITERAL}: TensorOrMemref<2xi32>: [20, 10]
// CHECK-NEXT{LITERAL}: TensorOrMemref<2xi32>: [10, 20]
// CHECK-NEXT{LITERAL}: i32: 2
// CHECK-NEXT{LITERAL}: i32: 2

func.func @tensor_from_elements_and_generate() -> (tensor<2xindex>, tensor<3xindex>) {
  %c10 = arith.constant 10 : index
  %c20 = arith.constant 20 : index
  %from = tensor.from_elements %c10, %c20 : tensor<2xindex>
  %c3 = arith.constant 3 : index
  %gen = tensor.generate %c3 {
  ^bb0(%i: index):
    %val = arith.addi %i, %c10 : index
    tensor.yield %val : index
  } : tensor<?xindex>
  %cast = tensor.cast %gen : tensor<?xindex> to tensor<3xindex>
  return %from, %cast : tensor<2xindex>, tensor<3xindex>
}

// CHECK-LABEL: @tensor_from_elements_and_generate
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: TensorOrMemref<2xi32>: [10, 20]
// CHECK-NEXT{LITERAL}: TensorOrMemref<3xi32>: [10, 11, 12]

func.func @tensor_pad() -> tensor<3xindex> {
  %c1 = arith.constant 1 : index
  %in = tensor.from_elements %c1 : tensor<1xindex>
  %padded = tensor.pad %in low[1] high[1] {
  ^bb0(%i: index):
    tensor.yield %i : index
  } : tensor<1xindex> to tensor<3xindex>
  return %padded : tensor<3xindex>
}

// CHECK-LABEL: @tensor_pad
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: TensorOrMemref<3xi32>: [0, 1, 2]

memref.global "private" constant @idx_cst : memref<3xindex> = dense<[10, -2, 4294967299]>

func.func @memref_get_global() -> memref<3xindex> {
  %g = memref.get_global @idx_cst : memref<3xindex>
  return %g : memref<3xindex>
}

// CHECK-LABEL: @memref_get_global
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: TensorOrMemref<3xi32>: [10, -2, 3]

func.func @affine_and_linalg_index() -> (index, index, index, tensor<3xindex>) {
  %c2 = arith.constant 2 : index
  %c5 = arith.constant 5 : index
  %applied = affine.apply affine_map<(d0) -> (d0 * 3 + 1)>(%c2)
  %min = affine.min affine_map<(d0, d1) -> (d0, d1)>(%c2, %c5)
  %max = affine.max affine_map<(d0, d1) -> (d0, d1)>(%c2, %c5)
  %init = tensor.empty() : tensor<3xindex>
  %idx_tensor = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } outs(%init : tensor<3xindex>) {
  ^bb0(%out: index):
    %i = linalg.index 0 : index
    linalg.yield %i : index
  } -> tensor<3xindex>
  return %applied, %min, %max, %idx_tensor : index, index, index, tensor<3xindex>
}

// CHECK-LABEL: @affine_and_linalg_index
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 7
// CHECK-NEXT{LITERAL}: i32: 2
// CHECK-NEXT{LITERAL}: i32: 5
// CHECK-NEXT{LITERAL}: TensorOrMemref<3xi32>: [0, 1, 2]

#dotp_trait = {
  indexing_maps = [
    affine_map<(i) -> (i)>,
    affine_map<(i) -> (i)>,
    affine_map<(i) -> ()>
  ],
  iterator_types = ["reduction"]
}

func.func @vector_ops() -> (index, index, index, vector<2xindex>, index, vector<2x2xindex>) {
  %vscale = vector.vscale
  %v = arith.constant dense<[10, 20, 30]> : vector<3xindex>
  %red = vector.reduction <add>, %v : vector<3xindex> into index

  %false_mask = arith.constant dense<[false, false, false]> : vector<3xi1>
  %masked_minsi = vector.mask %false_mask {
    vector.reduction <minsi>, %v : vector<3xindex> into index
  } : vector<3xi1> -> index

  %mat = arith.constant dense<[[1, 2], [3, 4]]> : vector<2x2xindex>
  %acc2 = arith.constant dense<[10, 20]> : vector<2xindex>
  %mred = vector.multi_reduction <add>, %mat, %acc2 [1] : vector<2x2xindex> to vector<2xindex>

  %lhs = arith.constant dense<[2, 3]> : vector<2xindex>
  %rhs = arith.constant dense<[4, 5]> : vector<2xindex>
  %c0 = arith.constant 0 : index
  %dot = vector.contract #dotp_trait %lhs, %rhs, %c0 : vector<2xindex>, vector<2xindex> into index

  %outer = vector.outerproduct %lhs, %rhs : vector<2xindex>, vector<2xindex>
  return %vscale, %red, %masked_minsi, %mred, %dot, %outer : index, index, index, vector<2xindex>, index, vector<2x2xindex>
}

// CHECK-LABEL: @vector_ops
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 1
// CHECK-NEXT{LITERAL}: i32: 60
// CHECK-NEXT{LITERAL}: i32: 2147483647
// CHECK-NEXT{LITERAL}: vector<2xi32>: [13, 27]
// CHECK-NEXT{LITERAL}: i32: 23
// CHECK-NEXT{LITERAL}: TensorOrMemref<2x2xi32>: [[8, 10], [12, 15]]

func.func @scf_loops() -> (index, memref<3xindex>, memref<3xindex>, memref<2xindex>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %sum = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> index {
    %next = arith.addi %acc, %i : index
    scf.yield %next : index
  }
  %buf = memref.alloc(%c3) : memref<?xindex>
  scf.forall (%i) in (%c3) {
    memref.store %i, %buf[%i] : memref<?xindex>
  }
  // Static lower bound 4294967297, upper bound 4294967299, and step 4294967297
  // narrow to 1, 3, and 1 respectively under 32-bit index.
  %narrow_buf = memref.alloc() : memref<3xindex>
  memref.store %c0, %narrow_buf[%c0] : memref<3xindex>
  scf.forall (%i) = (4294967297) to (4294967299) step (4294967297) {
    memref.store %i, %narrow_buf[%i] : memref<3xindex>
  }
  // Static upper bound 4294967297 narrows to 1 < %c2 (empty range, 0 trips).
  %c99 = arith.constant 99 : index
  scf.forall (%i) = (%c2) to (4294967297) step (1) {
    memref.store %c99, %narrow_buf[%c0] : memref<3xindex>
  }
  %par_buf = memref.alloc() : memref<2xindex>
  scf.parallel (%i) = (%c0) to (%c2) step (%c1) {
    %v = arith.addi %i, %c1 : index
    memref.store %v, %par_buf[%i] : memref<2xindex>
  }
  %cast = memref.cast %buf : memref<?xindex> to memref<3xindex>
  return %sum, %cast, %narrow_buf, %par_buf : index, memref<3xindex>, memref<3xindex>, memref<2xindex>
}

// CHECK-LABEL: @scf_loops
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 3
// CHECK-NEXT{LITERAL}: TensorOrMemref<3xi32>: [0, 1, 2]
// CHECK-NEXT{LITERAL}: TensorOrMemref<3xi32>: [0, 1, 2]
// CHECK-NEXT{LITERAL}: TensorOrMemref<2xi32>: [1, 2]
