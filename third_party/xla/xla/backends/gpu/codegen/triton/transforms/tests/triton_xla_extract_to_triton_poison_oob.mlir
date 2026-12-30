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
// RUN: xla-opt %s -split-input-file \
// RUN: -triton-xla-extract-insert-to-triton \
// RUN: | FileCheck %s --check-prefix=CHECK-ZERO

// RUN: xla-opt %s -split-input-file \
// RUN: -triton-xla-extract-insert-to-triton="poison_oob_loads=1" \
// RUN: | FileCheck %s

// RUN: xla-opt %s -split-input-file \
// RUN: -triton-xla-extract-insert-to-triton="allow_tma=1 poison_oob_loads=1" \
// RUN: | FileCheck %s --check-prefix=CHECK-TMA

// RUN: xla-opt %s -split-input-file \
// RUN: -triton-xla-extract-insert-to-triton="allow_tdm=1 poison_oob_loads=1" \
// RUN: | FileCheck %s --check-prefix=CHECK-TDM

func.func @poison_f32(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
  %tile = triton_xla.extract from %arg0
      as memref<5x128xf32, #xtile.layout<[1, 0]>>
      [0, 0] [8, 32] [1, 1] : tensor<8x32xf32>
  triton_xla.insert %tile into %arg1
      as memref<8x32xf32, #xtile.layout<[1, 0]>>
      [0, 0] [8, 32] [1, 1] : tensor<8x32xf32>
  func.return
}

// CHECK-ZERO-LABEL: tt.func @poison_f32
// CHECK-ZERO:         %[[OTHER:.*]] = arith.constant dense<0.000000e+00> : tensor<8x32xf32>
// CHECK-ZERO:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]

// CHECK-LABEL: tt.func @poison_f32
// CHECK:         %[[OTHER:.*]] = arith.constant dense<0x7FC00000> : tensor<8x32xf32>
// CHECK:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]

// CHECK-TMA-LABEL: tt.func @poison_f32
// CHECK-TMA-SAME:      %arg0: !tt.tensordesc<8x32xf32> {tt.nv_tma_desc = 1 : i32, tt.tma_descriptor = #triton_xla.tma_descriptor<global_shape = [5, 128], tile_shape = [8, 32], tile_strides = [1, 1], layout = [1, 0], element_byte_size = 4, float_oob_fill = "nan_request_zero_fma">}
// CHECK-TMA-SAME:      %arg1: !tt.tensordesc<8x32xf32> {tt.nv_tma_desc = 1 : i32, tt.tma_descriptor = #triton_xla.tma_descriptor<global_shape = [8, 32], tile_shape = [8, 32], tile_strides = [1, 1], layout = [1, 0], element_byte_size = 4>}
// CHECK-TMA:         tt.descriptor_load %arg0
// CHECK-TMA:         tt.descriptor_store %arg1

// -----

func.func @poison_bf16(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %tile = triton_xla.extract from %arg0
      as memref<5x3xbf16, #xtile.layout<[1, 0]>>
      [0, 0] [8, 4] [1, 1] : tensor<8x4xbf16>
  triton_xla.insert %tile into %arg1
      as memref<8x4xbf16, #xtile.layout<[1, 0]>>
      [0, 0] [8, 4] [1, 1] : tensor<8x4xbf16>
  func.return
}

// CHECK-LABEL: tt.func @poison_bf16
// CHECK:         %[[OTHER:.*]] = arith.constant dense<0x7FC0> : tensor<8x4xbf16>
// CHECK:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]

// -----

func.func @poison_f8(%arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>) {
  %tile = triton_xla.extract from %arg0
      as memref<5x3xf8E4M3FN, #xtile.layout<[1, 0]>>
      [0, 0] [8, 4] [1, 1] : tensor<8x4xf8E4M3FN>
  triton_xla.insert %tile into %arg1
      as memref<8x4xf8E4M3FN, #xtile.layout<[1, 0]>>
      [0, 0] [8, 4] [1, 1] : tensor<8x4xf8E4M3FN>
  func.return
}

// CHECK-LABEL: tt.func @poison_f8
// CHECK:         %[[OTHER:.*]] = arith.constant dense<0x7F> : tensor<8x4xf8E4M3FN>
// CHECK:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]

// -----

func.func @poison_i32(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  %tile = triton_xla.extract from %arg0
      as memref<5x128xi32, #xtile.layout<[1, 0]>>
      [0, 0] [8, 32] [1, 1] : tensor<8x32xi32>
  triton_xla.insert %tile into %arg1
      as memref<8x32xi32, #xtile.layout<[1, 0]>>
      [0, 0] [8, 32] [1, 1] : tensor<8x32xi32>
  func.return
}

// CHECK-LABEL: tt.func @poison_i32
// CHECK:         %[[OTHER:.*]] = arith.constant dense<1515870810> : tensor<8x32xi32>
// CHECK:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]

// CHECK-TMA-LABEL: tt.func @poison_i32
// CHECK-TMA-SAME:      %arg0: !tt.tensordesc<8x32xi32> {tt.nv_tma_desc = 1 : i32, tt.tma_descriptor = #triton_xla.tma_descriptor<global_shape = [5, 128], tile_shape = [8, 32], tile_strides = [1, 1], layout = [1, 0], element_byte_size = 4, float_oob_fill = "nan_request_zero_fma">}
// CHECK-TMA-SAME:      %arg1: !tt.tensordesc<8x32xi32> {tt.nv_tma_desc = 1 : i32, tt.tma_descriptor = #triton_xla.tma_descriptor<global_shape = [8, 32], tile_shape = [8, 32], tile_strides = [1, 1], layout = [1, 0], element_byte_size = 4>}
// CHECK-TMA:         tt.descriptor_load %arg0
// CHECK-TMA:         tt.descriptor_store %arg1

// -----

func.func @poison_i8(%arg0: !tt.ptr<i8>, %arg1: !tt.ptr<i8>) {
  %tile = triton_xla.extract from %arg0
      as memref<5x128xi8, #xtile.layout<[1, 0]>>
      [0, 0] [8, 32] [1, 1] : tensor<8x32xi8>
  triton_xla.insert %tile into %arg1
      as memref<8x32xi8, #xtile.layout<[1, 0]>>
      [0, 0] [8, 32] [1, 1] : tensor<8x32xi8>
  func.return
}

// CHECK-LABEL: tt.func @poison_i8
// CHECK:         %[[OTHER:.*]] = arith.constant dense<90> : tensor<8x32xi8>
// CHECK:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]

// TMA can fill 1-byte elements only with zero, so the load is not lowered to
// TMA. The store still uses TMA without float_oob_fill.
// CHECK-TMA-LABEL: tt.func @poison_i8
// CHECK-TMA-SAME:      %arg0: !tt.ptr<i8>
// CHECK-TMA-SAME:      %arg1: !tt.tensordesc<8x32xi8> {tt.nv_tma_desc = 1 : i32, tt.tma_descriptor = #triton_xla.tma_descriptor<global_shape = [8, 32], tile_shape = [8, 32], tile_strides = [1, 1], layout = [1, 0], element_byte_size = 1>}
// CHECK-TMA:         %[[OTHER:.*]] = arith.constant dense<90> : tensor<8x32xi8>
// CHECK-TMA:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]
// CHECK-TMA:         tt.descriptor_store %arg1

// -----

func.func @poison_i4(%arg0: !tt.ptr<i4>, %arg1: !tt.ptr<i4>) {
  %tile = triton_xla.extract from %arg0
      as memref<5x3xi4, #xtile.layout<[1, 0]>>
      [0, 0] [8, 4] [1, 1] : tensor<8x4xi4>
  triton_xla.insert %tile into %arg1
      as memref<8x4xi4, #xtile.layout<[1, 0]>>
      [0, 0] [8, 4] [1, 1] : tensor<8x4xi4>
  func.return
}

// CHECK-LABEL: tt.func @poison_i4
// CHECK:         %[[OTHER:.*]] = arith.constant dense<-6> : tensor<8x4xi4>
// CHECK:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]

// -----

func.func @poison_i1(%arg0: !tt.ptr<i1>, %arg1: !tt.ptr<i1>) {
  %tile = triton_xla.extract from %arg0
      as memref<5x3xi1, #xtile.layout<[1, 0]>>
      [0, 0] [8, 4] [1, 1] : tensor<8x4xi1>
  triton_xla.insert %tile into %arg1
      as memref<8x4xi1, #xtile.layout<[1, 0]>>
      [0, 0] [8, 4] [1, 1] : tensor<8x4xi1>
  func.return
}

// CHECK-LABEL: tt.func @poison_i1
// CHECK:         %[[OTHER:.*]] = arith.constant dense<true> : tensor<8x4xi1>
// CHECK:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]

// -----

func.func @poison_disables_tdm(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %tile = triton_xla.extract from %arg0
      as memref<5x8x128xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 3, 0] [16, 1, 64] [1, 1, 1] : tensor<16x64xbf16>
  triton_xla.insert %tile into %arg1
      as memref<256x16x256xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 5, 0] [16, 1, 64] [1, 1, 1] : tensor<16x64xbf16>
  func.return
}

// TDM can fill out-of-bounds elements only with zero, so loads do not use it.
// CHECK-TDM-LABEL: tt.func @poison_disables_tdm
// CHECK-TDM:         %[[OTHER:.*]] = arith.constant dense<0x7FC0> : tensor<16x64xbf16>
// CHECK-TDM:         tt.load %{{.*}}, %{{.*}}, %[[OTHER]]
// CHECK-TDM:         tt.make_tensor_descriptor
// CHECK-TDM:         tt.descriptor_store
