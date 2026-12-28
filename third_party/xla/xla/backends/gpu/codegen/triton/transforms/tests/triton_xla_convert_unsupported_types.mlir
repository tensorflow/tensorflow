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
// RUN: xla-opt --convert-unsupported-types --split-input-file %s | FileCheck %s

module {
  // CHECK:   xtile.entry_func @triton_fn(
  // CHECK-SAME:   %arg0: memref<64x512xf8E4M3FN, #xtile.layout<[1, 0]>>,
  // CHECK-SAME:   %arg1: memref<64x16xi8, #xtile.layout<[1, 0]>>,
  // CHECK-SAME:   %arg2: memref<512x64xf8E4M3FN, #xtile.layout<[1, 0]>>,
  // CHECK-SAME:   %arg3: memref<16x64xi8, #xtile.layout<[1, 0]>>,
  xtile.entry_func @triton_fn(
      %arg0: memref<64x512xf8E4M3FN, #xtile.layout<[1, 0]>>,
      %arg1: memref<64x16xf8E8M0FNU, #xtile.layout<[1, 0]>>,
      %arg2: memref<512x64xf8E4M3FN, #xtile.layout<[1, 0]>>,
      %arg3: memref<16x64xf8E8M0FNU, #xtile.layout<[1, 0]>>,
      %tile_id: index) {
    // CHECK-DAG: %[[C_0:.*]] = arith.constant 0 : index
    %c_0 = arith.constant 0 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
    %extracted_tile = xtile.extract %arg0[%c_0, %c_0] [16, 32] [1, 1] : memref<64x512xf8E4M3FN, #xtile.layout<[1, 0]>> -> tensor<16x32xf8E4M3FN>
    // CHECK: %[[arg_0:.*]] = xtile.extract %arg0[%[[C_0]], %[[C_0]]] [16, 32] [1, 1] : memref<64x512xf8E4M3FN, #xtile.layout<[1, 0]>> -> tensor<16x32xf8E4M3FN>
    %extracted_tile_0 = xtile.extract %arg1[%c_0, %c_0] [16, 1] [1, 1] : memref<64x16xf8E8M0FNU, #xtile.layout<[1, 0]>> -> tensor<16x1xf8E8M0FNU>
    // CHECK: %[[arg_1:.*]] = xtile.extract %arg1[%[[C_0]], %[[C_0]]] [16, 1] [1, 1] : memref<64x16xi8, #xtile.layout<[1, 0]>> -> tensor<16x1xi8>
    %extracted_tile_1 = xtile.extract %arg2[%c_0, %c_0] [32, 16] [1, 1] : memref<512x64xf8E4M3FN, #xtile.layout<[1, 0]>> -> tensor<32x16xf8E4M3FN>
    // CHECK: %[[arg_2:.*]] = xtile.extract %arg2[%[[C_0]], %[[C_0]]] [32, 16] [1, 1] : memref<512x64xf8E4M3FN, #xtile.layout<[1, 0]>> -> tensor<32x16xf8E4M3FN>
    %extracted_tile_2 = xtile.extract %arg3[%c_0, %c_0] [1, 16] [1, 1] : memref<16x64xf8E8M0FNU, #xtile.layout<[1, 0]>> -> tensor<1x16xf8E8M0FNU>
    // CHECK: %[[arg_3:.*]] = xtile.extract %arg3[%[[C_0]], %[[C_0]]] [1, 16] [1, 1] : memref<16x64xi8, #xtile.layout<[1, 0]>> -> tensor<1x16xi8>
    %16 = arith.bitcast %extracted_tile_0 : tensor<16x1xf8E8M0FNU> to tensor<16x1xi8>
    %17 = arith.bitcast %extracted_tile_2 : tensor<1x16xf8E8M0FNU> to tensor<1x16xi8>
    %18 = tt.trans %17 {order = array<i32: 1, 0>} : tensor<1x16xi8> -> tensor<16x1xi8>
    %19 = tt.dot_scaled %extracted_tile scale %16, %extracted_tile_1 scale %18, %cst lhs = e4m3 rhs = e4m3 {fastMath = true} : tensor<16x32xf8E4M3FN>, tensor<16x1xi8> * tensor<32x16xf8E4M3FN>, tensor<16x1xi8> -> tensor<16x16xf32>
    // arith.constant with f8E8M0FNU dense → i8
    %cst_scale = arith.constant dense<5.877470e-39> : tensor<16x1xf8E8M0FNU>
    // CHECK-DAG: %[[CST_SCALE:.*]] = arith.constant dense<0> : tensor<16x1xi8>
    // tensor.extract from 0-d f8E8M0FNU tensor → i8
    %cst_scalar = arith.constant dense<5.877470e-39> : tensor<f8E8M0FNU>
    // CHECK-DAG: %[[CST_SCALAR:.*]] = arith.constant dense<0> : tensor<i8>
    %extracted_scalar = tensor.extract %cst_scalar[] : tensor<f8E8M0FNU>
    // CHECK: %[[EXTRACTED:.*]] = tensor.extract %[[CST_SCALAR]][] : tensor<i8>
    // arith.select with f8E8M0FNU operands → i8 (mask derived from
    // non-constant values to prevent constant folding)
    %mask = arith.cmpi sge, %16, %18 : tensor<16x1xi8>
    // CHECK: %[[MASK:.*]] = arith.cmpi sge, {{.*}} : tensor<16x1xi8>
    %selected = arith.select %mask, %extracted_tile_0, %cst_scale : tensor<16x1xi1>, tensor<16x1xf8E8M0FNU>
    // CHECK: %[[SELECTED:.*]] = arith.select %[[MASK]], %[[arg_1]], %[[CST_SCALE]] : tensor<16x1xi1>, tensor<16x1xi8>
    xtile.return
  }
}


// -----

// f8E8M0FNU values are converted to i8 even if the module has no tt.dot_scaled.
module {
  // CHECK:   xtile.entry_func @move_e8m0(
  // CHECK-SAME:   %arg0: memref<4x16xi8, #xtile.layout<[1, 0]>>,
  // CHECK-SAME:   %arg1: memref<4x16xi8, #xtile.layout<[1, 0]>>,
  xtile.entry_func @move_e8m0(
      %arg0: memref<4x16xf8E8M0FNU, #xtile.layout<[1, 0]>>,
      %arg1: memref<4x16xf8E8M0FNU, #xtile.layout<[1, 0]>>,
      %tile_id: index) {
    %c_0 = arith.constant 0 : index
    // CHECK: %[[EXTRACTED:.*]] = xtile.extract %arg0{{.*}} -> tensor<4x16xi8>
    %extracted = xtile.extract %arg0[%c_0, %c_0] [4, 16] [1, 1] : memref<4x16xf8E8M0FNU, #xtile.layout<[1, 0]>> -> tensor<4x16xf8E8M0FNU>
    // CHECK: %[[CST:.*]] = arith.constant dense<0> : tensor<4x16xi8>
    %cst = arith.constant dense<5.877470e-39> : tensor<4x16xf8E8M0FNU>
    %as_int = arith.bitcast %extracted : tensor<4x16xf8E8M0FNU> to tensor<4x16xi8>
    %zero = arith.constant dense<0> : tensor<4x16xi8>
    %mask = arith.cmpi sge, %as_int, %zero : tensor<4x16xi8>
    // CHECK: %[[SELECTED:.*]] = arith.select %{{.*}}, %[[EXTRACTED]], %[[CST]] : tensor<4x16xi1>, tensor<4x16xi8>
    %selected = arith.select %mask, %extracted, %cst : tensor<4x16xi1>, tensor<4x16xf8E8M0FNU>
    // CHECK: xtile.insert %[[SELECTED]] into %arg1{{.*}} : tensor<4x16xi8> -> memref<4x16xi8, #xtile.layout<[1, 0]>>
    xtile.insert %selected into %arg1[%c_0, %c_0] [4, 16] [1, 1] : tensor<4x16xf8E8M0FNU> -> memref<4x16xf8E8M0FNU, #xtile.layout<[1, 0]>>
    xtile.return
  }
}

// -----

module {
  // CHECK-LABEL: xtile.entry_func @gather_e8m0(
  // CHECK-SAME: %[[SRC:[^:]+]]: memref<16x8xi8, #xtile.layout<[1, 0]>>,
  // CHECK-SAME: %[[IDX:[^:]+]]: memref<4xi32>,
  // CHECK-SAME: %[[DST:[^:]+]]: memref<4x1x4xi8, #xtile.layout<[2, 1, 0]>>,
  xtile.entry_func @gather_e8m0(
      %src: memref<16x8xf8E8M0FNU, #xtile.layout<[1, 0]>>,
      %idx: memref<4xi32>,
      %dst: memref<4x1x4xf8E8M0FNU, #xtile.layout<[2, 1, 0]>>,
      %tile_id: index) {
    %c0 = arith.constant 0 : index
    // CHECK: %[[TIDX:.*]] = xtile.extract %[[IDX]]
    // CHECK: %[[G:.*]] = xtile.gather %[[SRC]][%[[TIDX]], %{{.*}} : tensor<4xi32>, index]
    // CHECK-SAME: <strides = [1, 1], batch_bounds = [4], index_batch_dims = [0]>
    // CHECK-SAME: : memref<16x8xi8, #xtile.layout<[1, 0]>> -> tensor<4x1x4xi8>
    // CHECK: xtile.insert %[[G]] into %[[DST]]
    %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
    %g = xtile.gather %src[%tidx, %c0 : tensor<4xi32>, index] <
      strides = [1, 1],
      batch_bounds = [4],
      index_batch_dims = [0]
    > : memref<16x8xf8E8M0FNU, #xtile.layout<[1, 0]>> -> tensor<4x1x4xf8E8M0FNU>
    xtile.insert %g into %dst[%c0, %c0, %c0] [4, 1, 4] [1, 1, 1]
      : tensor<4x1x4xf8E8M0FNU>
      -> memref<4x1x4xf8E8M0FNU, #xtile.layout<[2, 1, 0]>>
    xtile.return
  }
}

// -----

module {
  // CHECK-LABEL: xtile.entry_func @scatter_e8m0(
  // CHECK-SAME: %[[VAL:[^:]+]]: memref<4x1x4xi8, #xtile.layout<[2, 1, 0]>>,
  // CHECK-SAME: %[[IDX:[^:]+]]: memref<4xi32>,
  // CHECK-SAME: %[[DST:[^:]+]]: memref<16x8xi8, #xtile.layout<[1, 0]>>,
  xtile.entry_func @scatter_e8m0(
      %val: memref<4x1x4xf8E8M0FNU, #xtile.layout<[2, 1, 0]>>,
      %idx: memref<4xi32>,
      %dst: memref<16x8xf8E8M0FNU, #xtile.layout<[1, 0]>>,
      %tile_id: index) {
    %c0 = arith.constant 0 : index
    // CHECK: %[[TVAL:.*]] = xtile.extract %[[VAL]]
    // CHECK: %[[TIDX:.*]] = xtile.extract %[[IDX]]
    // CHECK: xtile.scatter %[[TVAL]] into
    // CHECK-SAME: %[[DST]][%[[TIDX]], %{{.*}} : tensor<4xi32>, index]
    // CHECK-SAME: <unique = true> : tensor<4x1x4xi8>
    // CHECK-SAME: -> memref<16x8xi8, #xtile.layout<[1, 0]>>
    %tval = xtile.extract %val[%c0, %c0, %c0] [4, 1, 4] [1, 1, 1]
      : memref<4x1x4xf8E8M0FNU, #xtile.layout<[2, 1, 0]>>
      -> tensor<4x1x4xf8E8M0FNU>
    %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
    xtile.scatter %tval into %dst[%tidx, %c0 : tensor<4xi32>, index]
      <unique = true> : tensor<4x1x4xf8E8M0FNU>
      -> memref<16x8xf8E8M0FNU, #xtile.layout<[1, 0]>>
    xtile.return
  }
}

// -----

module {
  xtile.entry_func @scatter_variadic_e8m0(
      %v0: memref<4x1x4xf8E8M0FNU, #xtile.layout<[2, 1, 0]>>,
      %v1: memref<4x1x4xf32, #xtile.layout<[2, 1, 0]>>,
      %idx: memref<4xi32>,
      %d0: memref<16x8xf8E8M0FNU, #xtile.layout<[1, 0]>>,
      %d1: memref<16x8xf32, #xtile.layout<[1, 0]>>,
      %tile_id: index) {
    %c0 = arith.constant 0 : index
    %tv0 = xtile.extract %v0[%c0, %c0, %c0] [4, 1, 4] [1, 1, 1]
      : memref<4x1x4xf8E8M0FNU, #xtile.layout<[2, 1, 0]>>
      -> tensor<4x1x4xf8E8M0FNU>
    %tv1 = xtile.extract %v1[%c0, %c0, %c0] [4, 1, 4] [1, 1, 1]
      : memref<4x1x4xf32, #xtile.layout<[2, 1, 0]>> -> tensor<4x1x4xf32>
    %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
    xtile.scatter %tv0, %tv1 into %d0, %d1[%tidx, %c0 : tensor<4xi32>, index]
      <unique = true> : tensor<4x1x4xf8E8M0FNU>, tensor<4x1x4xf32>
      -> memref<16x8xf8E8M0FNU, #xtile.layout<[1, 0]>>,
         memref<16x8xf32, #xtile.layout<[1, 0]>>
    xtile.return
  }
}
// CHECK-LABEL: xtile.entry_func @scatter_variadic_e8m0(
// CHECK-SAME: %[[V0:[^:]+]]: memref<4x1x4xi8, #xtile.layout<[2, 1, 0]>>,
// CHECK-SAME: %[[V1:[^:]+]]: memref<4x1x4xf32, #xtile.layout<[2, 1, 0]>>,
// CHECK-SAME: %[[IDX:[^:]+]]: memref<4xi32>,
// CHECK-SAME: %[[D0:[^:]+]]: memref<16x8xi8, #xtile.layout<[1, 0]>>,
// CHECK-SAME: %[[D1:[^:]+]]: memref<16x8xf32, #xtile.layout<[1, 0]>>,
// CHECK: %[[TV0:.*]] = xtile.extract %[[V0]]
// CHECK: %[[TV1:.*]] = xtile.extract %[[V1]]
// CHECK: %[[TIDX:.*]] = xtile.extract %[[IDX]]
// CHECK: xtile.scatter %[[TV0]], %[[TV1]] into %[[D0]], %[[D1]]
// CHECK-SAME: [%[[TIDX]], %{{.*}} : tensor<4xi32>, index]
// CHECK-SAME: <unique = true> : tensor<4x1x4xi8>, tensor<4x1x4xf32>
// CHECK-SAME: -> memref<16x8xi8, #xtile.layout<[1, 0]>>,
// CHECK-SAME: memref<16x8xf32, #xtile.layout<[1, 0]>>
