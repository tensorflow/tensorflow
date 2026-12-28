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
// RUN: | FileCheck %s

// RUN: xla-opt %s -split-input-file \
// RUN: -triton-xla-extract-insert-to-triton="allow_tma=1 num_stages=3" \
// RUN: | FileCheck %s --check-prefix=CHECK-TMA

// RUN: xla-opt %s -split-input-file \
// RUN: -triton-xla-extract-insert-to-triton="allow_tma=1 num_stages=1" \
// RUN: | FileCheck %s --check-prefix=CHECK-TMA-1STAGE

// RUN: xla-opt %s -split-input-file \
// RUN: -triton-xla-extract-insert-to-triton="allow_tdm=1" \
// RUN: | FileCheck %s --check-prefix=CHECK-TDM

func.func @lower_extract_insert(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<512x8x128xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 3, 0] [16, 1, 64] [1, 1, 1] : tensor<16x64xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<256x16x256xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 5, 0] [16, 1, 64] [1, 1, 1] : tensor<16x64xbf16>
  func.return
}

// CHECK-LABEL: tt.func @lower_extract_insert(
// CHECK-SAME:      %arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
// CHECK-SAME:      %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
// CHECK:         %[[LOAD:.*]] = tt.load
// CHECK:         tt.store {{.*}}, %[[LOAD]]
// CHECK:         tt.return

// CHECK-TMA-LABEL: tt.func @lower_extract_insert
// CHECK-TMA-SAME:      %arg0: !tt.tensordesc<16x1x64xbf16>
// CHECK-TMA-SAME:      %arg1: !tt.tensordesc<16x1x64xbf16>
// CHECK-TMA:         %[[LOAD:.*]] = tt.descriptor_load %arg0
// CHECK-TMA:         tt.descriptor_store %arg1[{{.*}}],
// CHECK-TMA:         tt.return

// CHECK-TDM-LABEL: tt.func @lower_extract_insert(
// CHECK-TDM-SAME:      %arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
// CHECK-TDM-SAME:      %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
// CHECK-TDM:         %[[PTR0:.*]] = tt.addptr %arg0, %{{.*}} : !tt.ptr<bf16>, i64
// CHECK-TDM:         %[[DESC0:.*]] = tt.make_tensor_descriptor %[[PTR0]]
// CHECK-TDM-SAME:       <bf16>, <16x64xbf16>
// CHECK-TDM:         %[[LOAD:.*]] = tt.descriptor_load %[[DESC0]]
// CHECK-TDM:         %[[PTR1:.*]] = tt.addptr %arg1, %{{.*}} : !tt.ptr<bf16>, i64
// CHECK-TDM:         %[[DESC1:.*]] = tt.make_tensor_descriptor %[[PTR1]]
// CHECK-TDM-SAME:       <bf16>, <16x64xbf16>
// CHECK-TDM:         tt.descriptor_store %[[DESC1]]{{.*}}, %[[LOAD]]
// CHECK-TDM:         tt.return

// -----

func.func @lower_extract_insert_batch_major_dim(
    %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<4x32x256xbf16, #xtile.layout<[2, 1, 0]>>
      [2, 0, 0] [1, 32, 256] [1, 1, 1] : tensor<32x256xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<4x32x256xbf16, #xtile.layout<[2, 1, 0]>>
      [1, 0, 0] [1, 32, 256] [1, 1, 1] : tensor<32x256xbf16>
  func.return
}

// CHECK-TDM-LABEL: tt.func @lower_extract_insert_batch_major_dim(
// CHECK-TDM:         %[[PTR0:.*]] = tt.addptr %arg0, %{{.*}} : !tt.ptr<bf16>, i64
// CHECK-TDM:         %[[DESC0:.*]] = tt.make_tensor_descriptor %[[PTR0]]
// CHECK-TDM-SAME:       <bf16>, <32x256xbf16>
// CHECK-TDM:         %[[LOAD:.*]] = tt.descriptor_load %[[DESC0]]
// CHECK-TDM:         %[[PTR1:.*]] = tt.addptr %arg1, %{{.*}} : !tt.ptr<bf16>, i64
// CHECK-TDM:         %[[DESC1:.*]] = tt.make_tensor_descriptor %[[PTR1]]
// CHECK-TDM-SAME:       <bf16>, <32x256xbf16>
// CHECK-TDM:         tt.descriptor_store %[[DESC1]]{{.*}}, %[[LOAD]]
// CHECK-TDM:         tt.return

// -----

func.func @lower_extract_insert_small_minor_dim(
    %arg0: !tt.ptr<f8E4M3FN>, %arg1: !tt.ptr<f8E4M3FN>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<4x128x4xf8E4M3FN, #xtile.layout<[2, 1, 0]>>
      [2, 0, 0] [1, 128, 4] [1, 1, 1] : tensor<128x4xf8E4M3FN>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<4x128x4xf8E4M3FN, #xtile.layout<[2, 1, 0]>>
      [1, 0, 0] [1, 128, 4] [1, 1, 1] : tensor<128x4xf8E4M3FN>
  func.return
}

// CHECK-TDM-LABEL: tt.func @lower_extract_insert_small_minor_dim(
// CHECK-TDM-NOT:     tt.make_tensor_descriptor
// CHECK-TDM-NOT:     tt.descriptor_load
// CHECK-TDM-NOT:     tt.descriptor_store
// CHECK-TDM:         %[[LOAD:.*]] = tt.load
// CHECK-TDM:         tt.store {{.*}}, %[[LOAD]]
// CHECK-TDM:         tt.return

// -----

func.func @lower_extract_insert_trivial_batch_dim(
    %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<32x256x4xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 0, 2] [32, 256, 1] [1, 1, 1] : tensor<32x256xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<32x256x4xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 0, 1] [32, 256, 1] [1, 1, 1] : tensor<32x256xbf16>
  func.return
}

// CHECK-TDM-LABEL: tt.func @lower_extract_insert_trivial_batch_dim(
// CHECK-TDM-NOT:     tt.make_tensor_descriptor
// CHECK-TDM-NOT:     tt.descriptor_load
// CHECK-TDM-NOT:     tt.descriptor_store
// CHECK-TDM:         %[[LOAD:.*]] = tt.load
// CHECK-TDM:         tt.store {{.*}}, %[[LOAD]]
// CHECK-TDM:         tt.return

// -----

func.func @lower_extract_insert_nontrivial_batch_dim(
    %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<32x256x8xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 0, 0] [32, 256, 8] [1, 1, 1] : tensor<32x256x8xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<32x256x8xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 0, 0] [32, 256, 8] [1, 1, 1] : tensor<32x256x8xbf16>
  func.return
}

// CHECK-LABEL: tt.func @lower_extract_insert_nontrivial_batch_dim
// CHECK:         %[[LOAD:.*]] = tt.load
// CHECK:         tt.store {{.*}}, %[[LOAD]]

// CHECK-TDM-LABEL: tt.func @lower_extract_insert_nontrivial_batch_dim(
// CHECK-TDM-NOT:     tt.addptr
// CHECK-TDM:         %[[DESC0:.*]] = tt.make_tensor_descriptor %arg0
// CHECK-TDM-SAME:       <bf16>, <32x256x8xbf16>
// CHECK-TDM:         %[[LOAD:.*]] = tt.descriptor_load %[[DESC0]]
// CHECK-TDM:         %[[DESC1:.*]] = tt.make_tensor_descriptor %arg1
// CHECK-TDM-SAME:       <bf16>, <32x256x8xbf16>
// CHECK-TDM:         tt.descriptor_store %[[DESC1]]{{.*}}, %[[LOAD]]
// CHECK-TDM:         tt.return

// -----

func.func @non_perfect_tile_shape(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
    as memref<300x300xbf16, #xtile.layout<[1, 0]>>
    [0, 0] [8, 8] [1, 1] : tensor<8x8xbf16>
  triton_xla.insert %extracted_tensor into %arg1
    as memref<300x300xbf16, #xtile.layout<[1, 0]>>
    [0, 0] [8, 8] [1, 1] : tensor<8x8xbf16>
  func.return
}

// CHECK-LABEL: tt.func @non_perfect_tile_shape
// CHECK:         %[[LOAD:.*]] = tt.load {{.*}}, %{{.*}}, %{{.*}} :
// CHECK:         tt.store {{.*}}, %[[LOAD]], %{{.*}} :

// CHECK-TDM-LABEL: tt.func @non_perfect_tile_shape
// CHECK-TDM:         %[[DESC0:.*]] = tt.make_tensor_descriptor %arg0
// CHECK-TDM:         tt.descriptor_load %[[DESC0]]
// CHECK-TDM:         %[[DESC1:.*]] = tt.make_tensor_descriptor %arg1
// CHECK-TDM:         tt.descriptor_store %[[DESC1]]

// -----

func.func @incompatible_tma_global_strides(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<234x234xbf16, #xtile.layout<[1, 0]>>
      [0, 0] [16, 64] [128, 1] : tensor<16x64xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<123x123xbf16, #xtile.layout<[1, 0]>>
      [0, 0] [16, 64] [128, 1] : tensor<16x64xbf16>
  func.return
}

// CHECK-TMA-LABEL: tt.func @incompatible_tma_global_strides
// CHECK-TMA:         tt.load
// CHECK-TMA:         tt.store

// CHECK-TDM-LABEL: tt.func @incompatible_tma_global_strides
// CHECK-TDM-NOT:     tt.make_tensor_descriptor
// CHECK-TDM:         tt.load
// CHECK-TDM:         tt.store

// -----

#indexing_map = #xla.indexing_map<"(pid_0) -> (pid_0 * 32), domain: pid_0 in [0, 1]">
module {
  func.func @slice_with_tiling_that_needs_padding_has_boundary_checks(
          %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32xf32>
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.index_cast %1 : i64 to index
    %3 = xla.apply_indexing #indexing_map(%2)
    %extracted_tile = triton_xla.extract from %arg0
        as memref<64xf32, #xtile.layout<[0]>>
        [%3][32][1] : tensor<32xf32>
    %4 = math.absf %extracted_tile : tensor<32xf32>
    %5 = arith.subf %cst, %4 : tensor<32xf32>
    triton_xla.insert %5 into %arg1 as memref<63xf32, #xtile.layout<[0]>>
        [%3][32][1] : tensor<32xf32>
    triton_xla.insert %4 into %arg2 as memref<63xf32, #xtile.layout<[0]>>
        [%3][32][1] : tensor<32xf32>
    func.return
  }
}

// CHECK-LABEL:   tt.func @slice_with_tiling_that_needs_padding_has_boundary_checks
// CHECK-COUNT-1: tt.load
// CHECK:         tt.store {{.*}}, %{{.*}}, %{{.*}}
// CHECK:         tt.store {{.*}}, %{{.*}}, %{{.*}}

// CHECK-TDM-LABEL: tt.func @slice_with_tiling_that_needs_padding_has_boundary_checks
// CHECK-TDM:       tt.descriptor_load
// CHECK-TDM:       tt.descriptor_store
// CHECK-TDM:       tt.descriptor_store

// -----

#indexing_map = #xla.indexing_map<"(pid_0) -> (pid_0 * 32), domain: pid_0 in [0, 1]">
module {
  func.func @slice_with_extra_output_that_can_reuse_tile_due_to_padding(
            %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32xf32>
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.index_cast %1 : i64 to index
    %3 = xla.apply_indexing #indexing_map(%2)
    %extracted_tile = triton_xla.extract from %arg0
        as memref<64xf32, #xtile.layout<[0]>>
        [%3][32][1] : tensor<32xf32>
    %4 = math.absf %extracted_tile : tensor<32xf32>
    %5 = arith.subf %cst, %4 : tensor<32xf32>
    triton_xla.insert %5 into %arg1 as memref<63xf32, #xtile.layout<[0]>>
        [%3][32][1] : tensor<32xf32>
    triton_xla.insert %4 into %arg2 as memref<64xf32, #xtile.layout<[0]>>
        [%3][32][1] : tensor<32xf32>
    func.return
  }
}

// CHECK-LABEL:   tt.func @slice_with_extra_output_that_can_reuse_tile_due_to_padding
// CHECK-COUNT-1: tt.load
// CHECK:         tt.store {{.*}}, %{{.*}}, %{{.*}}
// CHECK:         tt.store {{.*}}, %{{.*}} :

// CHECK-TDM-LABEL: tt.func @slice_with_extra_output_that_can_reuse_tile_due_to_padding
// CHECK-TDM:       tt.descriptor_load
// CHECK-TDM:       tt.descriptor_store
// CHECK-TDM:       tt.descriptor_store

// -----

func.func @extract_with_non_unit_minor_dim_stride(%arg0: !tt.ptr<bf16>,
                          %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<1024x1024xbf16, #xtile.layout<[1, 0]>>
      [0, 0] [16, 64] [2, 2] : tensor<16x64xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<256x256xbf16, #xtile.layout<[1, 0]>>
      [0, 0] [16, 64] [1, 1] : tensor<16x64xbf16>
  func.return
}

// CHECK-LABEL: tt.func @extract_with_non_unit_minor_dim_stride
// CHECK-TMA:   tt.load
// CHECK-TMA:   tt.descriptor_store

// CHECK-TDM-LABEL: tt.func @extract_with_non_unit_minor_dim_stride
// CHECK-TDM:   tt.load
// CHECK-TDM:   tt.descriptor_store

// -----

func.func @lower_extract_insert_1d(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<128xbf16, #xtile.layout<[0]>>
      [0] [16] [1] : tensor<16xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<256xbf16, #xtile.layout<[0]>>
      [0] [16] [1] : tensor<16xbf16>
  func.return
}

// CHECK-LABEL: tt.func @lower_extract_insert_1d
// CHECK-SAME:      %arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
// CHECK-SAME:      %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}
// CHECK:         %[[LOAD:.*]] = tt.load
// CHECK:         tt.store {{.*}}, %[[LOAD]]
// CHECK:         tt.return

// CHECK-TMA-LABEL: tt.func @lower_extract_insert_1d
// CHECK-TMA-SAME:      %arg0: !tt.tensordesc<16xbf16>
// CHECK-TMA-SAME:      %arg1: !tt.tensordesc<16xbf16>
// CHECK-TMA:         %[[LOAD:.*]] = tt.descriptor_load %arg0
// CHECK-TMA:         tt.descriptor_store %arg1[{{.*}}], %[[LOAD]]
// CHECK-TMA:         tt.return

// CHECK-TDM-LABEL: tt.func @lower_extract_insert_1d(
// CHECK-TDM-SAME:      %arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
// CHECK-TDM-SAME:      %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
// CHECK-TDM:         %[[DESC0:.*]] = tt.make_tensor_descriptor %arg0
// CHECK-TDM:         %[[LOAD:.*]] = tt.descriptor_load %[[DESC0]]
// CHECK-TDM:         %[[DESC1:.*]] = tt.make_tensor_descriptor %arg1
// CHECK-TDM:         tt.descriptor_store %[[DESC1]][{{.*}}], %[[LOAD]]
// CHECK-TDM:         tt.return

// -----

func.func @lower_extract_insert_5d(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<16x16x16x16x16xbf16, #xtile.layout<[4, 3, 2, 1, 0]>>
      [0, 0, 0, 0, 0] [8, 8, 8, 8, 8] [1, 1, 1, 1, 1] : tensor<8x8x8x8x8xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<32x32x32x32x32xbf16, #xtile.layout<[4, 3, 2, 1, 0]>>
      [0, 0, 0, 0, 0] [8, 8, 8, 8, 8] [1, 1, 1, 1, 1] : tensor<8x8x8x8x8xbf16>
  func.return
}

// CHECK-LABEL: tt.func @lower_extract_insert_5d
// CHECK-SAME:      %arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
// CHECK-SAME:      %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}
// CHECK:         %[[LOAD:.*]] = tt.load
// CHECK:         tt.store {{.*}}, %[[LOAD]]
// CHECK:         tt.return

// CHECK-TMA-LABEL: tt.func @lower_extract_insert_5d
// CHECK-TMA-SAME:      %arg0: !tt.tensordesc<8x8x8x8x8xbf16>
// CHECK-TMA-SAME:      %arg1: !tt.tensordesc<8x8x8x8x8xbf16>
// CHECK-TMA:         %[[LOAD:.*]] = tt.descriptor_load %arg0
// CHECK-TMA:         tt.descriptor_store %arg1[{{.*}}], %[[LOAD]]
// CHECK-TMA:         tt.return

// CHECK-TDM-LABEL: tt.func @lower_extract_insert_5d(
// CHECK-TDM-SAME:      %arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
// CHECK-TDM-SAME:      %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
// CHECK-TDM:         %[[DESC0:.*]] = tt.make_tensor_descriptor %arg0
// CHECK-TDM:         %[[LOAD:.*]] = tt.descriptor_load %[[DESC0]]
// CHECK-TDM:         %[[DESC1:.*]] = tt.make_tensor_descriptor %arg1
// CHECK-TDM:         tt.descriptor_store %[[DESC1]][{{.*}}], %[[LOAD]]
// CHECK-TDM:         tt.return

// -----

func.func @extract_insert_with_zero_stride(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<512x128xbf16, #xtile.layout<[1, 0]>>
      [0, 0] [1, 64] [0, 1] : tensor<1x64xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<256x256xbf16, #xtile.layout<[1, 0]>>
      [0, 0] [1, 64] [0, 1] : tensor<1x64xbf16>
  func.return
}

// CHECK-TMA-LABEL: tt.func @extract_insert_with_zero_stride
// CHECK-TMA-SAME:      %arg0: !tt.tensordesc<1x64xbf16>
// CHECK-TMA-SAME:      %arg1: !tt.tensordesc<1x64xbf16>

// CHECK-TDM-LABEL: tt.func @extract_insert_with_zero_stride
// CHECK-TDM-NOT:     tt.make_tensor_descriptor
// CHECK-TDM:         tt.load
// CHECK-TDM:         tt.store

// -----

func.func @incompatible_tma_const_offset_not_divisible_by_16_bytes(
          %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<512x128xbf16, #xtile.layout<[1, 0]>>
      [0, 15] [1, 64] [1, 1] : tensor<1x64xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<256x256xbf16, #xtile.layout<[1, 0]>>
      [0, 0] [1, 64] [0, 1] : tensor<1x64xbf16>
  func.return
}

// CHECK-TMA-LABEL: tt.func @incompatible_tma_const_offset_not_divisible_by_16_bytes
// CHECK-TMA:         tt.load
// CHECK-TMA:         tt.descriptor_store

// CHECK-TDM-LABEL: tt.func @incompatible_tma_const_offset_not_divisible_by_16_bytes
// CHECK-TDM:         %[[DESC0:.*]] = tt.make_tensor_descriptor %arg0
// CHECK-TDM-SAME:       <bf16>, <64xbf16>
// CHECK-TDM:         %[[LOAD:.*]] = tt.descriptor_load %[[DESC0]]
// CHECK-TDM-NOT:     tt.descriptor_store
// CHECK-TDM:         tt.store

// -----

#indexing_map = #xla.indexing_map<"(pid_0) -> ((pid_0 mod 9) * 16 + (pid_0 floordiv 9) * 130), domain: pid_0 in [0, 575]">
#indexing_map1 = #xla.indexing_map<"(pid_0) -> (pid_0 floordiv 9), domain: pid_0 in [0, 575]">
#indexing_map2 = #xla.indexing_map<"(pid_0) -> ((pid_0 mod 9) * 16), domain: pid_0 in [0, 575]">
module {
  func.func @incompatible_tma_dynamic_offset_not_divisible_by_16_bytes(
            %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.index_cast %1 : i64 to index
    %3 = xla.apply_indexing #indexing_map(%2)
    %extracted_tile = triton_xla.extract from %arg0
        as memref<16x16xbf16, #xtile.layout<[1, 0]>>
        [0, %3] [16, 16] [1, 1] : tensor<16x16xbf16>
    %4 = tt.reshape %extracted_tile : tensor<16x16xbf16> -> tensor<16x1x16xbf16>
    %5 = xla.apply_indexing #indexing_map1(%2)
    %6 = xla.apply_indexing #indexing_map2(%2)
    triton_xla.insert %4 into %arg1
        as memref<16x1x16xbf16, #xtile.layout<[2, 1, 0]>>
        [0, %5, %6] [16, 1, 16] [1, 1, 1] : tensor<16x1x16xbf16>
    func.return
  }
}

// CHECK-TMA-LABEL: tt.func @incompatible_tma_dynamic_offset_not_divisible_by_16_bytes
// CHECK-TMA:         tt.load
// CHECK-TMA:         tt.descriptor_store

// CHECK-TDM-LABEL: tt.func @incompatible_tma_dynamic_offset_not_divisible_by_16_bytes
// CHECK-TDM:         tt.descriptor_load
// The insert's singleton dim 1 (size 1) has offsets in [0, 63], which are not
// provably in bounds, so TDM is declined and the masked pointer path is used.
// CHECK-TDM-NOT:     tt.descriptor_store
// CHECK-TDM:         tt.store

// =============================================================================
// Tests for TMA condition: (num_stages > 1 && HasBroadcast && (tile_bytes % 128 != 0))
// =============================================================================

// Case 1: Broadcast + Unaligned tile (64B) + Pipelined (num_stages=3) -> SKIPS TMA
// Case 3: Broadcast + Unaligned tile (64B) + Unpipelined (num_stages=1) -> USES TMA
func.func @broadcast_unaligned_tile_pipelining_tma_test(
          %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<16x64xf32>
  %extracted_tile = triton_xla.extract from %arg0 as
      memref<16xf32, #xtile.layout<[0]>> [0] [16] [1] : tensor<16xf32>
  %0 = tt.expand_dims %extracted_tile {axis = 1 : i32}
      : tensor<16xf32> -> tensor<16x1xf32>
  %1 = tt.broadcast %0 : tensor<16x1xf32> -> tensor<16x64xf32>
  %extracted_tile_0 = triton_xla.extract from %arg1 as
      memref<64x64xf32, #xtile.layout<[1, 0]>> [0, 0] [64, 64] [1, 1]
      : tensor<64x64xf32>
  %2 = tt.dot %1, %extracted_tile_0, %cst, inputPrecision = tf32
      : tensor<16x64xf32> * tensor<64x64xf32> -> tensor<16x64xf32>
  triton_xla.insert %2 into %arg2 as
      memref<16x64xf32, #xtile.layout<[1, 0]>> [0, 0] [16, 64] [1, 1]
      : tensor<16x64xf32>
  return
}

// Case 1 (num_stages=3): Skips TMA for unaligned broadcast operand (%arg0), but keeps TMA for %arg1.
// CHECK-TMA-LABEL: tt.func @broadcast_unaligned_tile_pipelining_tma_test
// CHECK-TMA-NOT:         tt.descriptor_load %arg0
// CHECK-TMA:             tt.descriptor_load %arg1

// Case 3 (num_stages=1): Uses TMA for unaligned broadcast operand (%arg0) when unpipelined.
// CHECK-TMA-1STAGE-LABEL: tt.func @broadcast_unaligned_tile_pipelining_tma_test
// CHECK-TMA-1STAGE:         tt.descriptor_load %arg0
// CHECK-TMA-1STAGE:         tt.descriptor_load %arg1

// CHECK-TDM-LABEL: tt.func @broadcast_unaligned_tile_pipelining_tma_test
// CHECK-TDM:         tt.descriptor_load
// CHECK-TDM:         tt.descriptor_load
// CHECK-TDM:         tt.descriptor_store

// -----

// Case 2: Broadcast + Aligned tile (256B) + Pipelined (num_stages=3) -> USES TMA
func.func @broadcast_aligned_tile_pipelined_uses_tma(
          %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
  %extracted_tile = triton_xla.extract from %arg0 as
      memref<64xf32, #xtile.layout<[0]>> [0] [64] [1] : tensor<64xf32>
  %0 = tt.expand_dims %extracted_tile {axis = 1 : i32}
      : tensor<64xf32> -> tensor<64x1xf32>
  %1 = tt.broadcast %0 : tensor<64x1xf32> -> tensor<64x64xf32>
  %extracted_tile_0 = triton_xla.extract from %arg1 as
      memref<64x64xf32, #xtile.layout<[1, 0]>> [0, 0] [64, 64] [1, 1]
      : tensor<64x64xf32>
  %2 = tt.dot %1, %extracted_tile_0, %cst, inputPrecision = tf32
      : tensor<64x64xf32> * tensor<64x64xf32> -> tensor<64x64xf32>
  triton_xla.insert %2 into %arg2 as
      memref<64x64xf32, #xtile.layout<[1, 0]>> [0, 0] [64, 64] [1, 1]
      : tensor<64x64xf32>
  return
}

// CHECK-TMA-LABEL: tt.func @broadcast_aligned_tile_pipelined_uses_tma
// CHECK-TMA:         tt.descriptor_load %arg0
// CHECK-TMA:         tt.descriptor_load %arg1

// CHECK-TMA-1STAGE-LABEL: tt.func @broadcast_aligned_tile_pipelined_uses_tma
// CHECK-TMA-1STAGE:         tt.descriptor_load %arg0
// CHECK-TMA-1STAGE:         tt.descriptor_load %arg1

// -----

#indexing_map_unaligned = #xla.indexing_map<"(d0) -> (d0 * 2816), domain: d0 in [0, 2047]">
module {
  func.func @apply_mask_to_unaligned_offset_with_perfect_total_size(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.index_cast %1 : i64 to index
    %3 = xla.apply_indexing #indexing_map_unaligned(%2)
    // Total size 5767168 is divisible by 4096 (1408 * 4096)
    // But offset stride 2816 is not divisible by 4096.
    %extracted_tile = triton_xla.extract from %arg0
        as memref<5767168xf32, #xtile.layout<[0]>>
        [%3] [4096] [1] : tensor<4096xf32>
    triton_xla.insert %extracted_tile into %arg1
        as memref<5767168xf32, #xtile.layout<[0]>>
        [%3] [4096] [1] : tensor<4096xf32>
    func.return
  }
}

// CHECK-LABEL: tt.func @apply_mask_to_unaligned_offset_with_perfect_total_size
// CHECK: %[[RIGHT_MASK:.*]] = arith.cmpi slt
// CHECK: %[[LEFT_MASK:.*]] = arith.cmpi sge
// CHECK: %[[MASK:.*]] = arith.andi %[[LEFT_MASK]], %[[RIGHT_MASK]]
// CHECK: tt.load {{.*}}, %[[MASK]], {{.*}}

// CHECK-TDM-LABEL: tt.func @apply_mask_to_unaligned_offset_with_perfect_total_size
// CHECK-TDM:         tt.descriptor_load
// CHECK-TDM:         tt.descriptor_store

// -----

#indexing_map_aligned_with_oob_at_end = #xla.indexing_map<"(pid, d1) -> ((pid floordiv 64) * 384 + d1 * 32), domain: pid in [0, 1023], d1 in [0, 11]">
module {
  func.func @apply_mask_to_aligned_offset_with_out_of_bounds_reads_at_end(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: index) {
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.index_cast %1 : i64 to index
    %3 = xla.apply_indexing #indexing_map_aligned_with_oob_at_end(%2, %arg2)
    // The total size 6080 is divisble by 32 (190 * 32).
    // The offset stride 384 is also divisible by 32 (12 * 32).
    // However, the elements addressed by the indexing map can go beyond the
    // original size, e.g. for pid 15 and loop iteration 11 we have
    // 15 * 384 + 11*32 =  5760 + 352 = 6112 > 6080.
    %extracted_tile = triton_xla.extract from %arg0
        as memref<6080xf32, #xtile.layout<[0]>>
        [%3] [32] [1] : tensor<32xf32>
    triton_xla.insert %extracted_tile into %arg1
        as memref<6080xf32, #xtile.layout<[0]>>
        [%3] [32] [1] : tensor<32xf32>
    func.return
  }
}

// CHECK-LABEL: tt.func @apply_mask_to_aligned_offset_with_out_of_bounds_reads_at_end
// CHECK: %[[RIGHT_MASK:.*]] = arith.cmpi slt
// CHECK: %[[LEFT_MASK:.*]] = arith.cmpi sge
// CHECK: %[[MASK:.*]] = arith.andi %[[LEFT_MASK]], %[[RIGHT_MASK]]
// CHECK: tt.load {{.*}}, %[[MASK]], {{.*}}

// CHECK-TDM-LABEL: tt.func @apply_mask_to_aligned_offset_with_out_of_bounds_reads_at_end
// CHECK-TDM:         tt.descriptor_load
// CHECK-TDM:         tt.descriptor_store

// -----

#indexing_map_reduced_oob = #xla.indexing_map<"(pid) -> (pid floordiv 2), domain: pid in [0, 7]">
module {
  func.func @apply_mask_to_reduced_dim_with_out_of_bounds_offset(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = xla.apply_indexing #indexing_map_reduced_oob(%1)
    // Dimension 0 has size 3, while %2 ranges in [0, 3]. Even though the tile
    // size along dimension 0 is 1 and rank-reduced, a bounds mask must still be
    // emitted for dimension 0.
    %extracted_tile = triton_xla.extract from %arg0
        as memref<3x8xbf16, #xtile.layout<[1, 0]>>
        [%2, 0] [1, 8] [1, 1] : tensor<8xbf16>
    triton_xla.insert %extracted_tile into %arg1
        as memref<4x8xbf16, #xtile.layout<[1, 0]>>
        [%2, 0] [1, 8] [1, 1] : tensor<8xbf16>
    func.return
  }
}

// CHECK-LABEL: tt.func @apply_mask_to_reduced_dim_with_out_of_bounds_offset
// CHECK-DAG: %[[C3:.*]] = arith.constant 3 : i64
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : i64
// CHECK: %[[OFFSET:.*]] = arith.index_cast %{{.*}} : index to i64
// CHECK: %[[RIGHT_MASK:.*]] = arith.cmpi slt, %[[OFFSET]], %[[C3]] : i64
// CHECK: %[[LEFT_MASK:.*]] = arith.cmpi sge, %[[OFFSET]], %[[C0]] : i64
// CHECK: %[[MASK:.*]] = arith.andi %[[LEFT_MASK]], %[[RIGHT_MASK]] : i1
// CHECK: %[[SPLAT_MASK:.*]] = tt.splat %[[MASK]] : i1 -> tensor<8xi1>
// CHECK: tt.load {{.*}}, %[[SPLAT_MASK]], {{.*}}
// CHECK: tt.store {{.*}}, %{{.*}} : tensor<8x!tt.ptr<bf16>>

// -----

func.func @extract_insert_with_unit_dim_only_layout_permutation(
    %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<16x8512x256xbf16, #xtile.layout<[2, 0, 1]>>
      [0, 0, 0] [1, 64, 128] [1, 1, 1] : tensor<64x128xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<16x8512x256xbf16, #xtile.layout<[2, 0, 1]>>
      [0, 0, 0] [1, 64, 128] [1, 1, 1] : tensor<64x128xbf16>
  func.return
}

// CHECK-TMA-LABEL: tt.func @extract_insert_with_unit_dim_only_layout_permutation
// CHECK-TMA-SAME:      %arg0: !tt.tensordesc<64x1x128xbf16>
// CHECK-TMA-SAME:      %arg1: !tt.tensordesc<64x1x128xbf16>
// CHECK-TMA-NOT:     tt.trans
// CHECK-TMA:         %[[LOAD:.*]] = tt.descriptor_load %arg0
// CHECK-TMA-SAME:        -> tensor<64x1x128xbf16>
// CHECK-TMA-NOT:     tt.trans
// CHECK-TMA:         %[[RESHAPE0:.*]] = tt.reshape %[[LOAD]]
// CHECK-TMA-SAME:        tensor<64x1x128xbf16> -> tensor<64x128xbf16>
// CHECK-TMA-NOT:     tt.trans
// CHECK-TMA:         %[[RESHAPE1:.*]] = tt.reshape %[[RESHAPE0]]
// CHECK-TMA-SAME:        tensor<64x128xbf16> -> tensor<64x1x128xbf16>
// CHECK-TMA-NOT:     tt.trans
// CHECK-TMA:         tt.descriptor_store %arg1[{{.*}}], %[[RESHAPE1]]

// -----

func.func @extract_with_transposing_layout(
    %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<16x8512x256xbf16, #xtile.layout<[2, 0, 1]>>
      [0, 0, 0] [2, 64, 128] [1, 1, 1] : tensor<2x64x128xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<2x64x128xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 0, 0] [2, 64, 128] [1, 1, 1] : tensor<2x64x128xbf16>
  func.return
}

// CHECK-TMA-LABEL: tt.func @extract_with_transposing_layout
// CHECK-TMA-SAME:      %arg0: !tt.tensordesc<64x2x128xbf16>
// CHECK-TMA:         %[[LOAD:.*]] = tt.descriptor_load %arg0
// CHECK-TMA:         %[[TRANS:.*]] = tt.trans %[[LOAD]]
// CHECK-TMA-SAME:        tensor<64x2x128xbf16> -> tensor<2x64x128xbf16>
// CHECK-TMA:         tt.descriptor_store %arg1[{{.*}}], %[[TRANS]]

// -----

func.func @extract_with_unit_dim_and_transposing_layout(
    %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<16x4096x128xbf16, #xtile.layout<[1, 2, 0]>>
      [0, 0, 0] [1, 64, 128] [1, 1, 1] : tensor<1x64x128xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<1x64x128xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 0, 0] [1, 64, 128] [1, 1, 1] : tensor<1x64x128xbf16>
  func.return
}

// CHECK-TMA-LABEL: tt.func @extract_with_unit_dim_and_transposing_layout
// CHECK-TMA:         %[[LOAD:.*]] = tt.descriptor_load %arg0
// CHECK-TMA-SAME:        -> tensor<1x128x64xbf16>
// CHECK-TMA:         %[[SQUEEZE:.*]] = tt.reshape %[[LOAD]]
// CHECK-TMA-SAME:        tensor<1x128x64xbf16> -> tensor<128x64xbf16>
// CHECK-TMA:         %[[TRANS:.*]] = tt.trans %[[SQUEEZE]] {order = array<i32: 1, 0>}
// CHECK-TMA-SAME:        tensor<128x64xbf16> -> tensor<64x128xbf16>
// CHECK-TMA:         %[[RESHAPE:.*]] = tt.reshape %[[TRANS]]
// CHECK-TMA-SAME:        tensor<64x128xbf16> -> tensor<1x64x128xbf16>
// CHECK-TMA:         tt.descriptor_store %arg1[{{.*}}], %[[RESHAPE]]

// -----

func.func @extract_rank_reduced_4d_asymmetric_transpose(
    %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<4x16x32x64xbf16, #xtile.layout<[1, 3, 2, 0]>>
      [0, 0, 0, 0] [1, 16, 32, 64] [1, 1, 1, 1] : tensor<16x32x64xbf16>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<16x32x64xbf16, #xtile.layout<[2, 1, 0]>>
      [0, 0, 0] [16, 32, 64] [1, 1, 1] : tensor<16x32x64xbf16>
  func.return
}

// CHECK-TMA-LABEL: tt.func @extract_rank_reduced_4d_asymmetric_transpose
// CHECK-TMA-SAME:      %arg0: !tt.tensordesc<1x32x64x16xbf16>
// CHECK-TMA:         %[[LOAD:.*]] = tt.descriptor_load %arg0
// CHECK-TMA-SAME:        -> tensor<1x32x64x16xbf16>
// CHECK-TMA:         %[[RESHAPE:.*]] = tt.reshape %[[LOAD]]
// CHECK-TMA-SAME:        tensor<1x32x64x16xbf16> -> tensor<32x64x16xbf16>
// CHECK-TMA:         %[[TRANS:.*]] = tt.trans %[[RESHAPE]] {order = array<i32: 2, 0, 1>}
// CHECK-TMA-SAME:        tensor<32x64x16xbf16> -> tensor<16x32x64xbf16>
// CHECK-TMA-NOT:     tt.reshape
// CHECK-TMA:         tt.descriptor_store %arg1[{{.*}}], %[[TRANS]]

// -----

// A strided tile whose last element lies past the end of the dimension
// (indices 0, 4, 8, 12 into a dimension of size 12) must be masked, even
// though the offset is divisible by and in bounds for the tile size.
func.func @strided_tile_past_end_has_mask(%arg0: !tt.ptr<f32>,
                                          %arg1: !tt.ptr<f32>) {
  %extracted_tensor = triton_xla.extract from %arg0
      as memref<12xf32, #xtile.layout<[0]>>
      [0] [4] [4] : tensor<4xf32>
  triton_xla.insert %extracted_tensor into %arg1
      as memref<16xf32, #xtile.layout<[0]>>
      [0] [4] [1] : tensor<4xf32>
  func.return
}

// CHECK-LABEL: tt.func @strided_tile_past_end_has_mask
// CHECK:         %[[RIGHT_MASK:.*]] = arith.cmpi slt
// CHECK:         %[[LEFT_MASK:.*]] = arith.cmpi sge
// CHECK:         %[[MASK:.*]] = arith.andi %[[LEFT_MASK]], %[[RIGHT_MASK]]
// CHECK:         tt.load {{.*}}, %[[MASK]], {{.*}}
// CHECK-NOT:     arith.cmpi
// CHECK:         tt.store {{.*}} : tensor<4x!tt.ptr<f32>>

// -----

// Tiles of a high-padded operand: the singleton dim 0 offset (pid mod 16)
// ranges over [0, 15] for a dimension of size 4. TDM would fold that offset into
// the base pointer without a bounds check, so it must be declined in favor of
// the masked pointer lowering.
#indexing_map_pad_oob = #xla.indexing_map<"(pid) -> (pid mod 16), domain: pid in [0, 63]">
#indexing_map_pad_in_bounds = #xla.indexing_map<"(pid) -> (pid floordiv 16), domain: pid in [0, 63]">
module {
  func.func @tdm_declined_for_out_of_bounds_singleton_offset(
      %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = xla.apply_indexing #indexing_map_pad_oob(%1)
    %3 = xla.apply_indexing #indexing_map_pad_in_bounds(%1)
    %extracted_tile = triton_xla.extract from %arg0
        as memref<4x64xbf16, #xtile.layout<[1, 0]>>
        [%2, 0] [1, 64] [1, 1] : tensor<64xbf16>
    triton_xla.insert %extracted_tile into %arg1
        as memref<4x64xbf16, #xtile.layout<[1, 0]>>
        [%3, 0] [1, 64] [1, 1] : tensor<64xbf16>
    func.return
  }
}

// CHECK-TDM-LABEL: tt.func @tdm_declined_for_out_of_bounds_singleton_offset
// CHECK-TDM-NOT:     tt.descriptor_load
// CHECK-TDM:         arith.cmpi slt
// CHECK-TDM:         tt.load
// CHECK-TDM:         tt.make_tensor_descriptor
// CHECK-TDM:         tt.descriptor_store

// -----

#indexing_map_concat_rhs = #xla.indexing_map<"(pid) -> ((pid mod 12) * 128 - 1024), domain: pid in [0, 95], pid mod 12 in [8, 11]">
module {
  func.func @extract_with_indexing_map_constraint_has_no_mask(
      %arg0: !tt.ptr<i8>, %arg1: !tt.ptr<i8>) {
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    // Without the `pid mod 12 in [8, 11]` constraint, the indexing map range is
    // [-1024, 384], which would require both lower and upper bounds masks for a
    // dimension of size 512. With the constraint, the range is [0, 384], so the
    // slice [offset, offset + 128) is guaranteed to be within [0, 512) and no
    // mask is needed.
    %2 = xla.apply_indexing #indexing_map_concat_rhs(%1)
    %extracted_tile = triton_xla.extract from %arg0
        as memref<10240x512xi8, #xtile.layout<[1, 0]>>
        [0, %2] [64, 128] [1, 1] : tensor<64x128xi8>
    triton_xla.insert %extracted_tile into %arg1
        as memref<10240x512xi8, #xtile.layout<[1, 0]>>
        [0, %2] [64, 128] [1, 1] : tensor<64x128xi8>
    func.return
  }
}

// CHECK-LABEL: tt.func @extract_with_indexing_map_constraint_has_no_mask
// CHECK-NOT:     arith.cmpi
// CHECK:         %[[LOAD:.*]] = tt.load %{{.*}} : tensor<64x128x!tt.ptr<i8>>
// CHECK:         tt.store %{{.*}}, %[[LOAD]] : tensor<64x128x!tt.ptr<i8>>

// -----

module {
  func.func @insert_with_xla_range_offset_has_no_mask(
      %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %0 = tt.get_program_id x : i32
    // The offset is not a constant or an `xla.apply_indexing` op, so its range
    // [0, 15] is only known from the `xla.range` attribute.
    %1 = arith.index_cast %0 {xla.range = [0 : index, 15 : index]} : i32 to index
    %extracted_tile = triton_xla.extract from %arg0
        as memref<32x1xf32, #xtile.layout<[1, 0]>>
        [0, 0] [32, 1] [1, 1] : tensor<32x1xf32>
    triton_xla.insert %extracted_tile into %arg1
        as memref<32x16xf32, #xtile.layout<[1, 0]>>
        [0, %1] [32, 1] [1, 1] : tensor<32x1xf32>
    func.return
  }
}

// CHECK-LABEL: tt.func @insert_with_xla_range_offset_has_no_mask
// CHECK-NOT:     arith.cmpi
// CHECK:         %[[LOAD:.*]] = tt.load %{{.*}} : tensor<32x1x!tt.ptr<f32>>
// CHECK:         tt.store %{{.*}}, %[[LOAD]] : tensor<32x1x!tt.ptr<f32>>

// -----

module {
  func.func @insert_with_non_divisible_shape_in_bounds_has_no_mask(
      %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %0 = tt.get_program_id x : i32
    // 10 is not a multiple of the tile size 4, but every accessed element
    // `offset + i`, i in [0, 4), lies in [0, 6] which is within [0, 10).
    %1 = arith.index_cast %0 {xla.range = [0 : index, 3 : index]} : i32 to index
    %extracted_tile = triton_xla.extract from %arg0
        as memref<32x4xf32, #xtile.layout<[1, 0]>>
        [0, 0] [32, 4] [1, 1] : tensor<32x4xf32>
    triton_xla.insert %extracted_tile into %arg1
        as memref<32x10xf32, #xtile.layout<[1, 0]>>
        [0, %1] [32, 4] [1, 1] : tensor<32x4xf32>
    func.return
  }
}

// CHECK-LABEL: tt.func @insert_with_non_divisible_shape_in_bounds_has_no_mask
// CHECK-NOT:     arith.cmpi
// CHECK:         %[[LOAD:.*]] = tt.load %{{.*}} : tensor<32x4x!tt.ptr<f32>>
// CHECK:         tt.store %{{.*}}, %[[LOAD]] : tensor<32x4x!tt.ptr<f32>>

// -----

module {
  func.func @insert_with_non_divisible_shape_out_of_bounds_has_mask(
      %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %0 = tt.get_program_id x : i32
    // The last accessed element can be 7 + 3 = 10, which is out of bounds.
    %1 = arith.index_cast %0 {xla.range = [0 : index, 7 : index]} : i32 to index
    %extracted_tile = triton_xla.extract from %arg0
        as memref<32x4xf32, #xtile.layout<[1, 0]>>
        [0, 0] [32, 4] [1, 1] : tensor<32x4xf32>
    triton_xla.insert %extracted_tile into %arg1
        as memref<32x10xf32, #xtile.layout<[1, 0]>>
        [0, %1] [32, 4] [1, 1] : tensor<32x4xf32>
    func.return
  }
}

// CHECK-LABEL: tt.func @insert_with_non_divisible_shape_out_of_bounds_has_mask
// CHECK:         %[[LOAD:.*]] = tt.load %{{.*}} : tensor<32x4x!tt.ptr<f32>>
// CHECK:         arith.cmpi
// CHECK:         tt.store %{{.*}}, %[[LOAD]], %{{.*}} : tensor<32x4x!tt.ptr<f32>>

// -----

// AMD TDM clamps negative offsets to zero extent, so TDM must be declined when
// a non-singleton tile dim offset can be negative (e.g. from reverse tiling).
#indexing_map_neg_offset = #xla.indexing_map<"(pid) -> (-pid * 32 + 25), domain: pid in [0, 1]">
module {
  func.func @tdm_declined_for_negative_offset(
      %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = xla.apply_indexing #indexing_map_neg_offset(%1)
    %extracted_tile = triton_xla.extract from %arg0
        as memref<57x64xbf16, #xtile.layout<[1, 0]>>
        [%2, 0] [32, 64] [1, 1] : tensor<32x64xbf16>
    triton_xla.insert %extracted_tile into %arg1
        as memref<57x64xbf16, #xtile.layout<[1, 0]>>
        [0, 0] [32, 64] [1, 1] : tensor<32x64xbf16>
    func.return
  }
}

// CHECK-TDM-LABEL: tt.func @tdm_declined_for_negative_offset
// CHECK-TDM-NOT:     tt.descriptor_load
// CHECK-TDM:         arith.cmpi slt
// CHECK-TDM:         tt.load
// CHECK-TDM:         tt.make_tensor_descriptor
// CHECK-TDM:         tt.descriptor_store

// -----

// TMA stores do not support negative coordinates, so TMA must be declined for
// triton_xla.insert when any offset can be negative (TMA loads still allow it).
#indexing_map_neg_store = #xla.indexing_map<"(pid) -> (pid * 32 - 16), domain: pid in [0, 1]">
module {
  func.func @tma_store_declined_for_negative_offset(
      %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = xla.apply_indexing #indexing_map_neg_store(%1)
    %extracted_tile = triton_xla.extract from %arg0
        as memref<64x64xbf16, #xtile.layout<[1, 0]>>
        [%2, 0] [32, 64] [1, 1] : tensor<32x64xbf16>
    triton_xla.insert %extracted_tile into %arg1
        as memref<64x64xbf16, #xtile.layout<[1, 0]>>
        [%2, 0] [32, 64] [1, 1] : tensor<32x64xbf16>
    func.return
  }
}

// CHECK-TMA-LABEL: tt.func @tma_store_declined_for_negative_offset
// CHECK-TMA:         tt.descriptor_load
// CHECK-TMA-NOT:     tt.descriptor_store
// CHECK-TMA:         tt.store

// -----

// TMA stores must also be declined when an offset's range is unknown (negative
// coordinates cannot be ruled out), while TMA loads still allow it.
module {
  func.func @tma_store_declined_for_unknown_offset_range(
      %arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %offset: index) {
    %extracted_tile = triton_xla.extract from %arg0
        as memref<64x64xbf16, #xtile.layout<[1, 0]>>
        [%offset, 0] [32, 64] [1, 1] : tensor<32x64xbf16>
    triton_xla.insert %extracted_tile into %arg1
        as memref<64x64xbf16, #xtile.layout<[1, 0]>>
        [%offset, 0] [32, 64] [1, 1] : tensor<32x64xbf16>
    func.return
  }
}

// CHECK-TMA-LABEL: tt.func @tma_store_declined_for_unknown_offset_range
// CHECK-TMA:         tt.descriptor_load
// CHECK-TMA-NOT:     tt.descriptor_store
// CHECK-TMA:         tt.store

// -----

#indexing_map_ub = #xla.indexing_map<"(pid) -> (pid * 4), domain: pid in [0, 8]">
module {
  func.func @insert_with_dynamic_upper_bounds_bypasses_tma_and_masks(
      %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %off = xla.apply_indexing #indexing_map_ub(%1)
    %c10 = arith.constant 10 : index
    %ub = arith.addi %off, %c10 : index
    %extracted_tile = triton_xla.extract from %arg0
        as memref<32xf32, #xtile.layout<[0]>>
        [0] [32] [1] : tensor<32xf32>
    triton_xla.insert %extracted_tile into %arg1
        as memref<64xf32, #xtile.layout<[0]>>
        [%off] [32] [1] upper_bounds[%ub] : tensor<32xf32>
    func.return
  }
}

// CHECK-LABEL: tt.func @insert_with_dynamic_upper_bounds_bypasses_tma_and_masks
// CHECK:         %[[OFF:.*]] = xla.apply_indexing
// CHECK:         %[[UB:.*]] = arith.addi %[[OFF]], %{{.*}} : index
// CHECK:         %[[LOAD:.*]] = tt.load
// CHECK:         %[[OFF_I64:.*]] = arith.index_cast %[[OFF]] : index to i64
// CHECK:         %[[UB_I64:.*]] = arith.index_cast %[[UB]] : index to i64
// CHECK:         %[[CLAMP_HI:.*]] = arith.minsi %[[UB_I64]], %{{.*}} : i64
// CHECK:         %[[CLAMP_LO:.*]] = arith.maxsi %[[CLAMP_HI]], %{{.*}} : i64
// CHECK:         %[[LIMIT:.*]] = arith.subi %[[CLAMP_LO]], %[[OFF_I64]] : i64
// CHECK:         %[[LIMIT_SPLAT:.*]] = tt.splat %[[LIMIT]] : i64 -> tensor<32xi64>
// CHECK:         %[[UB_MASK:.*]] = arith.cmpi slt, %{{.*}}, %[[LIMIT_SPLAT]] : tensor<32xi64>
// CHECK:         %[[MASK:.*]] = arith.andi %{{.*}}, %[[UB_MASK]] : tensor<32xi1>
// CHECK:         tt.store %{{.*}}, %[[LOAD]], %[[MASK]] : tensor<32x!tt.ptr<f32>>

// CHECK-TMA-LABEL: tt.func @insert_with_dynamic_upper_bounds_bypasses_tma_and_masks
// CHECK-TMA:         %[[OFF:.*]] = xla.apply_indexing
// CHECK-TMA:         %[[UB:.*]] = arith.addi %[[OFF]], %{{.*}} : index
// CHECK-TMA:         %[[LOAD:.*]] = tt.descriptor_load
// CHECK-TMA-NOT:     tt.descriptor_store
// CHECK-TMA:         %[[OFF_I64:.*]] = arith.index_cast %[[OFF]] : index to i64
// CHECK-TMA:         %[[UB_I64:.*]] = arith.index_cast %[[UB]] : index to i64
// CHECK-TMA:         %[[CLAMP_HI:.*]] = arith.minsi %[[UB_I64]], %{{.*}} : i64
// CHECK-TMA:         %[[CLAMP_LO:.*]] = arith.maxsi %[[CLAMP_HI]], %{{.*}} : i64
// CHECK-TMA:         %[[LIMIT:.*]] = arith.subi %[[CLAMP_LO]], %[[OFF_I64]] : i64
// CHECK-TMA:         %[[LIMIT_SPLAT:.*]] = tt.splat %[[LIMIT]] : i64 -> tensor<32xi64>
// CHECK-TMA:         %[[UB_MASK:.*]] = arith.cmpi slt, %{{.*}}, %[[LIMIT_SPLAT]] : tensor<32xi64>
// CHECK-TMA:         %[[MASK:.*]] = arith.andi %{{.*}}, %[[UB_MASK]] : tensor<32xi1>
// CHECK-TMA:         tt.store %{{.*}}, %[[LOAD]], %[[MASK]] : tensor<32x!tt.ptr<f32>>

// CHECK-TDM-LABEL: tt.func @insert_with_dynamic_upper_bounds_bypasses_tma_and_masks
// CHECK-TDM:         %[[OFF:.*]] = xla.apply_indexing
// CHECK-TDM:         %[[UB:.*]] = arith.addi %[[OFF]], %{{.*}} : index
// CHECK-TDM:         %[[LOAD:.*]] = tt.descriptor_load
// CHECK-TDM-NOT:     tt.descriptor_store
// CHECK-TDM:         %[[OFF_I64:.*]] = arith.index_cast %[[OFF]] : index to i64
// CHECK-TDM:         %[[UB_I64:.*]] = arith.index_cast %[[UB]] : index to i64
// CHECK-TDM:         %[[CLAMP_HI:.*]] = arith.minsi %[[UB_I64]], %{{.*}} : i64
// CHECK-TDM:         %[[CLAMP_LO:.*]] = arith.maxsi %[[CLAMP_HI]], %{{.*}} : i64
// CHECK-TDM:         %[[LIMIT:.*]] = arith.subi %[[CLAMP_LO]], %[[OFF_I64]] : i64
// CHECK-TDM:         %[[LIMIT_SPLAT:.*]] = tt.splat %[[LIMIT]] : i64 -> tensor<32xi64>
// CHECK-TDM:         %[[UB_MASK:.*]] = arith.cmpi slt, %{{.*}}, %[[LIMIT_SPLAT]] : tensor<32xi64>
// CHECK-TDM:         %[[MASK:.*]] = arith.andi %{{.*}}, %[[UB_MASK]] : tensor<32xi1>
// CHECK-TDM:         tt.store %{{.*}}, %[[LOAD]], %[[MASK]] : tensor<32x!tt.ptr<f32>>

// -----

module {
  func.func @insert_reduced_dim_with_dynamic_upper_bounds_masks(
      %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %ub0: index, %ub1: index) {
    %0 = tt.get_program_id x : i32
    %row = arith.index_cast %0 {xla.range = [0 : index, 3 : index]} : i32 to index
    %extracted_tile = triton_xla.extract from %arg0
        as memref<32xf32, #xtile.layout<[0]>>
        [0] [32] [1] : tensor<32xf32>
    triton_xla.insert %extracted_tile into %arg1
        as memref<4x64xf32, #xtile.layout<[1, 0]>>
        [%row, 0] [1, 32] [1, 1] upper_bounds[%ub0, %ub1] : tensor<32xf32>
    func.return
  }
}

// CHECK-LABEL: tt.func @insert_reduced_dim_with_dynamic_upper_bounds_masks
// CHECK-SAME:    (%{{.*}}: !tt.ptr<f32> {{.*}}, %{{.*}}: !tt.ptr<f32> {{.*}}, %[[UB0:.*]]: index {{.*}}, %[[UB1:.*]]: index {{.*}})
// CHECK:         %[[UB0_I64:.*]] = arith.index_cast %[[UB0]] : index to i64
// CHECK:         %[[ROW_UB_HI:.*]] = arith.minsi %[[UB0_I64]], %{{.*}} : i64
// CHECK:         %[[ROW_UB:.*]] = arith.maxsi %[[ROW_UB_HI]], %{{.*}} : i64
// CHECK:         %[[ROW_MASK_R:.*]] = arith.cmpi slt, %{{.*}}, %[[ROW_UB]] : i64
// CHECK:         %[[ROW_MASK:.*]] = arith.andi %{{.*}}, %[[ROW_MASK_R]] : i1
// CHECK:         %[[ROW_SPLAT:.*]] = tt.splat %[[ROW_MASK]] : i1 -> tensor<32xi1>
// CHECK:         %[[FULL_MASK:.*]] = arith.andi %[[ROW_SPLAT]], %{{.*}} : tensor<32xi1>
// CHECK:         tt.store %{{.*}}, %{{.*}}, %[[FULL_MASK]] : tensor<32x!tt.ptr<f32>>
