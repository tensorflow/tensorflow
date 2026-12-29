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
// RUN: emitters_opt %s --split-input-file --verify-roundtrip -verify-diagnostics

xtile.entry_func @happy_path(%input: memref<1024x4xf32>, %output: memref<128x1024xf32>, %tile_id: index) {
  %tile = xtile.extract %input[%tile_id, %tile_id][10, 1][1, 1] : memref<1024x4xf32> -> tensor<10xf32>
  xtile.insert %tile into %output[%tile_id, %tile_id][10, 1][1, 1] : tensor<10xf32> -> memref<128x1024xf32>
  xtile.return
}

// -----

xtile.entry_func @with_attributes(
  %input: memref<1024xf32> {xla.some_attr = 1}, %tile_id: index) {
  xtile.return
}

// -----

// expected-error@+1 {{entry function arguments should be of the form (arg: memref..., tile_id: index)}}
xtile.entry_func @tile_id_at_start(%tile_id: index, %input: memref<1024xf32>, %output: memref<1024xf32>) {
  xtile.return
}

// -----

// expected-error@+1 {{entry function arguments should be of the form (arg: memref..., tile_id: index)}}
xtile.entry_func @too_many_tile_ids(%input: memref<1024xf32>, %id0: index, %id1: index) {
  xtile.return
}

// -----

xtile.entry_func @collective_signal_and_rank_only(
  %input: memref<1024xf32>, %output: memref<2xi64>, %signal: memref<2xi64>,
  %rank: index, %tile_id: index)
  attributes {has_rank, has_signal_buffer} {
  xtile.return
}

// -----

xtile.entry_func @collective_scratch_signal_and_rank(
  %input: memref<1024xf32>, %output: memref<1024xf32>,
  %scratch: memref<2xi64>, %signal: memref<2xi64>,
  %rank: index, %tile_id: index)
  attributes {has_rank, has_signal_buffer, num_scratch_buffers = 1 : i32} {
  xtile.return
}

// -----

// expected-error@+1 {{signal buffer and rank must either both be present or both be absent}}
xtile.entry_func @signal_without_rank(
  %input: memref<1024xf32>, %signal: memref<2xi64>, %tile_id: index)
  attributes {has_signal_buffer} {
  xtile.return
}

// -----

// expected-error@+1 {{signal buffer and rank must either both be present or both be absent}}
xtile.entry_func @rank_without_signal(
  %input: memref<1024xf32>, %rank: index, %tile_id: index)
  attributes {has_rank} {
  xtile.return
}

// -----

// expected-error@+1 {{signal buffer and rank must either both be present or both be absent}}
xtile.entry_func @scratch_with_only_rank(
  %input: memref<1024xf32>, %scratch: memref<2xi64>, %rank: index, %tile_id: index)
  attributes {has_rank, num_scratch_buffers = 1 : i32} {
  xtile.return
}

// -----

// expected-error@+1 {{scratch buffers require signal buffer and rank}}
xtile.entry_func @scratch_without_signal_and_rank(
  %input: memref<1024xf32>, %scratch: memref<2xi64>, %tile_id: index)
  attributes {num_scratch_buffers = 1 : i32} {
  xtile.return
}

// -----

// expected-error@+1 {{signal buffer must be a static contiguous 1D i64 memref}}
xtile.entry_func @invalid_signal_buffer_type(
  %input: memref<1024xf32>, %signal: memref<2xf32>, %rank: index, %tile_id: index)
  attributes {has_rank, has_signal_buffer} {
  xtile.return
}

// -----

// The GPU count must fit in i32.
// expected-error@+1 {{signal buffer must be a static contiguous 1D i64 memref}}
xtile.entry_func @signal_buffer_world_size_overflows_i32(
  %signal: memref<4294967296xi64>, %rank: index, %tile_id: index)
  attributes {has_rank, has_signal_buffer} {
  xtile.return
}

// -----

// expected-error@+1 {{scratch buffer must be a static contiguous 1D i64 memref with size a multiple of signal buffer size}}
xtile.entry_func @scratch_signal_world_size_mismatch(
  %input: memref<1024xf32>, %scratch: memref<3xi64>, %signal: memref<2xi64>,
  %rank: index, %tile_id: index)
  attributes {has_rank, has_signal_buffer, num_scratch_buffers = 1 : i32} {
  xtile.return
}

// -----

// Flattened scratch table (multiple of signal buffer size) is accepted.
xtile.entry_func @scratch_flattened_table(
  %input: memref<2xi64>, %scratch: memref<4xi64>, %signal: memref<2xi64>,
  %rank: index, %tile_id: index)
  attributes {has_rank, has_signal_buffer, num_scratch_buffers = 1 : i32} {
  xtile.return
}

// -----

func.func @incorrect_full_shape_extract(%arg: memref<1024xf32>) -> tensor<10xf32> {
  %offset = arith.constant 0 : index
  // expected-error@+1 {{full tile shape size: 2 does not match rank of buffer: 1}}
  %tile = xtile.extract %arg[%offset][10, 1][1] : memref<1024xf32> -> tensor<10xf32>
  return %tile : tensor<10xf32>
}

// -----

func.func @incorrect_offset_count_extract(%arg: memref<1024xf32>) -> tensor<10xf32> {
  %offset = arith.constant 0 : index
  // expected-error@+1 {{expected 1 offset operands, got 2}}
  %tile = xtile.extract %arg[%offset, %offset][10][1] : memref<1024xf32> -> tensor<10xf32>
  return %tile : tensor<10xf32>
}

// -----

func.func @incorrect_rank_reduction_extract(%arg: memref<16x1024xf32>) -> tensor<10xf32> {
  %offset = arith.constant 0 : index
  // expected-error@+1 {{full tile shape: [16, 10] does not reduce to tile shape: [10]}}
  %tile = xtile.extract %arg[%offset, %offset][16, 10][1, 1] : memref<16x1024xf32> -> tensor<10xf32>
  return %tile : tensor<10xf32>
}

// -----

func.func @type_mismatch_extract(%arg: memref<1024xf32>) -> tensor<10xf64> {
  %offset = arith.constant 0 : index
  // expected-error@+1 {{buffer element type: 'f32' does not match element type of tile: 'f64'}}
  %tile = xtile.extract %arg[%offset][10][1] : memref<1024xf32> -> tensor<10xf64>
  return %tile : tensor<10xf64>
}

// -----

func.func @incorrect_full_shape_insert(%src: tensor<24xf32>, %dst: memref<1024xf32>) {
  %offset = arith.constant 0 : index
  // expected-error@+1 {{full tile shape size: 2 does not match rank of buffer: 1}}
  xtile.insert %src into %dst[%offset][24, 1][1] : tensor<24xf32> -> memref<1024xf32>
  return
}

// -----

func.func @incorrect_offset_count_insert(%src: tensor<24xf32>, %dst: memref<1024xf32>) {
  %offset = arith.constant 0 : index
  // expected-error@+1 {{expected 1 offset operands, got 2}}
  xtile.insert %src into %dst[%offset, %offset][24][1] : tensor<24xf32> -> memref<1024xf32>
  return
}

// -----

func.func @incorrect_rank_reduction_insert(%src: tensor<24xf32>, %dst: memref<16x1024xf32>) {
  %offset = arith.constant 0 : index
  // expected-error@+1 {{full tile shape: [16, 24] does not reduce to tile shape: [24]}}
  xtile.insert %src into %dst[%offset, %offset][16, 24][1, 1] : tensor<24xf32> -> memref<16x1024xf32>
  return
}

// -----

func.func @valid_upper_bounds_insert(%src: tensor<32xf32>, %dst: memref<64xf32>, %offset: index, %ub: index) {
  xtile.insert %src into %dst[%offset][32][1] upper_bounds[%ub] : tensor<32xf32> -> memref<64xf32>
  return
}

// -----

func.func @incorrect_upper_bounds_count_insert(%src: tensor<32xf32>, %dst: memref<64xf32>, %offset: index, %ub: index) {
  // expected-error@+1 {{upper_bounds count (2) must match destination rank (1)}}
  xtile.insert %src into %dst[%offset][32][1] upper_bounds[%ub, %ub] : tensor<32xf32> -> memref<64xf32>
  return
}

// -----

func.func @type_mismatch_insert(%src: tensor<24xf64>, %dst: memref<1024xf32>) {
  %offset = arith.constant 0 : index
  // expected-error@+1 {{buffer element type: 'f32' does not match element type of tile: 'f64'}}
  xtile.insert %src into %dst[%offset][24][1] : tensor<24xf64> -> memref<1024xf32>
  return
}

// -----

func.func @dot_scaled(%lhs: tensor<128x128xf32>, %lhs_scale: tensor<128x4xi8>, %rhs: tensor<128x256xf32>, %rhs_scale: tensor<4x256xi8>, %acc: tensor<128x256xf32>) -> tensor<128x256xf32> {
  %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs scale %rhs_scale <fastMath = true, lhs_elem_type = f32, rhs_elem_type = f32> : tensor<128x128xf32>, tensor<128x4xi8> * tensor<128x256xf32>, tensor<4x256xi8> -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>
}

// -----

func.func @invalid_dot_scaled_scale_type(%lhs: tensor<128x128xf32>, %lhs_scale: tensor<128x4xbf16>, %rhs: tensor<128x256xf32>, %rhs_scale: tensor<4x256xi8>) -> tensor<128x256xf32> {
  // expected-error@+1 {{LHS scale element type 'bf16' is not supported}}
  %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs scale %rhs_scale <fastMath = true, lhs_elem_type = f32, rhs_elem_type = f32> : tensor<128x128xf32>, tensor<128x4xbf16> * tensor<128x256xf32>, tensor<4x256xi8> -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>
}

// -----

func.func @invalid_dot_scaled_operand_type(%lhs: tensor<128x128xi32>, %lhs_scale: tensor<128x4xi8>, %rhs: tensor<128x256xf32>, %rhs_scale: tensor<4x256xi8>) -> tensor<128x256xf32> {
  // expected-error@+1 {{'xtile.dot_scaled' op operand #0 must be ranked tensor of floating-point or 8-bit signless integer values, but got 'tensor<128x128xi32>'}}
  %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs scale %rhs_scale <fastMath = true, lhs_elem_type = f32, rhs_elem_type = f32> : tensor<128x128xi32>, tensor<128x4xi8> * tensor<128x256xf32>, tensor<4x256xi8> -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>
}

// -----

func.func @invalid_dot_scaled_logical_elem_type(%lhs: tensor<128x128xf32>, %lhs_scale: tensor<128x4xi8>, %rhs: tensor<128x256xf32>, %rhs_scale: tensor<4x256xi8>) -> tensor<128x256xf32> {
  // expected-error@+1 {{LHS logical element type 'i32' is not supported}}
  %0 = xtile.dot_scaled %lhs scale %lhs_scale, %rhs scale %rhs_scale <fastMath = true, lhs_elem_type = i32, rhs_elem_type = f32> : tensor<128x128xf32>, tensor<128x4xi8> * tensor<128x256xf32>, tensor<4x256xi8> -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>
}


// -----

func.func @legal_mask_op(%src: tensor<32xf64>, %mask: f64) -> tensor<32xf64> {
  %masked = xtile.mask %src bounds [10], %mask : tensor<32xf64>
  return %masked : tensor<32xf64>
}

// -----

func.func @illegal_mask_bound_rank_mismatch(
    %src: tensor<32xf64>, %mask: f64) -> tensor<32xf64> {
  // expected-error@+1 {{tensor rank: 1 does not match mask bounds rank: 2}}
  %masked = xtile.mask %src bounds [10, 1], %mask : tensor<32xf64>
  return %masked : tensor<32xf64>
}

// -----

func.func @illegal_mask_out_of_bounds(%src: tensor<32xf64>, %mask: f64) -> tensor<32xf64> {
  // expected-error@+1 {{mask bound not less than or equal to the tensor size}}
  %masked = xtile.mask %src bounds [33], %mask : tensor<32xf64>
  return %masked : tensor<32xf64>
}

// -----

func.func @scan_op(%input: tensor<10x20x30xf32>, %init: tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>, tensor<10x20x1xf32>) {
  %output, %carry = xtile.scan(%input) inits(%init) dimension = 2 <scan_dim_size = 30> : (tensor<10x20x30xf32>), (tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>), (tensor<10x20x1xf32>) {
  ^bb0(%arg0: tensor<10x20xf32>, %arg1: tensor<10x20xf32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<10x20xf32>
    stablehlo.return %add : tensor<10x20xf32>
  }
  return %output, %carry : tensor<10x20x30xf32>, tensor<10x20x1xf32>
}

// -----

func.func @scan_op_rank_reduced_init(%input: tensor<10x20x30xf32>, %init: tensor<10x20xf32>) -> (tensor<10x20x30xf32>, tensor<10x20xf32>) {
  // expected-error @+1 {{init #0 type 'tensor<10x20xf32>' does not match expected type 'tensor<10x20x1xf32>'}}
  %output, %carry = xtile.scan(%input) inits(%init) dimension = 2 <scan_dim_size = 30> : (tensor<10x20x30xf32>), (tensor<10x20xf32>) -> (tensor<10x20x30xf32>), (tensor<10x20xf32>) {
  ^bb0(%arg0: tensor<10x20xf32>, %arg1: tensor<10x20xf32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<10x20xf32>
    stablehlo.return %add : tensor<10x20xf32>
  }
  return %output, %carry : tensor<10x20x30xf32>, tensor<10x20xf32>
}

// -----

func.func @scan_op_dimension_out_of_range(%input: tensor<10x20x30xf32>, %init: tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>, tensor<10x20x1xf32>) {
  // expected-error @+1 {{scan dimension 3 is out of range for input #0 of rank 3}}
  %output, %carry = xtile.scan(%input) inits(%init) dimension = 3 <scan_dim_size = 30> : (tensor<10x20x30xf32>), (tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>), (tensor<10x20x1xf32>) {
  ^bb0(%arg0: tensor<10x20xf32>, %arg1: tensor<10x20xf32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<10x20xf32>
    stablehlo.return %add : tensor<10x20xf32>
  }
  return %output, %carry : tensor<10x20x30xf32>, tensor<10x20x1xf32>
}

// -----

func.func @scan_op_init_count_mismatch(%input: tensor<10x20x30xf32>, %init: tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>, tensor<10x20x1xf32>) {
  // expected-error @+1 {{expects one init, output and carry per input, but got 1 inputs, 2 inits, 1 outputs and 1 carries}}
  %output, %carry = xtile.scan(%input) inits(%init, %init) dimension = 2 <scan_dim_size = 30> : (tensor<10x20x30xf32>), (tensor<10x20x1xf32>, tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>), (tensor<10x20x1xf32>) {
  ^bb0(%arg0: tensor<10x20xf32>, %arg1: tensor<10x20xf32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<10x20xf32>
    stablehlo.return %add : tensor<10x20xf32>
  }
  return %output, %carry : tensor<10x20x30xf32>, tensor<10x20x1xf32>
}

// -----

func.func @scan_op_negative_dimension(%input: tensor<10x20x30xf32>, %init: tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>, tensor<10x20x1xf32>) {
  // expected-error @+1 {{scan dimension -1 is out of range for input #0 of rank 3}}
  %output, %carry = xtile.scan(%input) inits(%init) dimension = -1 <scan_dim_size = 30> : (tensor<10x20x30xf32>), (tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>), (tensor<10x20x1xf32>) {
  ^bb0(%arg0: tensor<10x20xf32>, %arg1: tensor<10x20xf32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<10x20xf32>
    stablehlo.return %add : tensor<10x20xf32>
  }
  return %output, %carry : tensor<10x20x30xf32>, tensor<10x20x1xf32>
}

// -----

func.func @scan_op_output_type_mismatch(%input: tensor<10x20x30xf32>, %init: tensor<10x20x1xf32>) -> (tensor<10x20x30xf64>, tensor<10x20x1xf32>) {
  // expected-error @+1 {{output #0 type 'tensor<10x20x30xf64>' does not match input type 'tensor<10x20x30xf32>'}}
  %output, %carry = xtile.scan(%input) inits(%init) dimension = 2 <scan_dim_size = 30> : (tensor<10x20x30xf32>), (tensor<10x20x1xf32>) -> (tensor<10x20x30xf64>), (tensor<10x20x1xf32>) {
  ^bb0(%arg0: tensor<10x20xf32>, %arg1: tensor<10x20xf32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<10x20xf32>
    stablehlo.return %add : tensor<10x20xf32>
  }
  return %output, %carry : tensor<10x20x30xf64>, tensor<10x20x1xf32>
}

// -----

func.func @scan_op_carry_type_mismatch(%input: tensor<10x20x30xf32>, %init: tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>, tensor<10x20x30xf32>) {
  // expected-error @+1 {{carry #0 type 'tensor<10x20x30xf32>' does not match expected type 'tensor<10x20x1xf32>'}}
  %output, %carry = xtile.scan(%input) inits(%init) dimension = 2 <scan_dim_size = 30> : (tensor<10x20x30xf32>), (tensor<10x20x1xf32>) -> (tensor<10x20x30xf32>), (tensor<10x20x30xf32>) {
  ^bb0(%arg0: tensor<10x20xf32>, %arg1: tensor<10x20xf32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<10x20xf32>
    stablehlo.return %add : tensor<10x20xf32>
  }
  return %output, %carry : tensor<10x20x30xf32>, tensor<10x20x30xf32>
}

// -----

func.func @reduce_scatter_op(%input0: tensor<2x64xf32>, %input1: tensor<2x8xf32>) -> (tensor<1x64xf32>, tensor<1x8xf32>) {
  %out0, %out1 = xtile.reduce_scatter(%input0, %input1) scatter_dimension = 0 <replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>> : (tensor<2x64xf32>, tensor<2x8xf32>) -> (tensor<1x64xf32>, tensor<1x8xf32>) {
  ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<f32>
    stablehlo.return %add : tensor<f32>
  }
  return %out0, %out1 : tensor<1x64xf32>, tensor<1x8xf32>
}

// -----

func.func @reduce_scatter_op_output_count_mismatch(%input0: tensor<2x64xf32>, %input1: tensor<2x8xf32>) -> tensor<1x64xf32> {
  // expected-error @+1 {{expects one output per input, but got 2 inputs and 1 outputs}}
  %out0 = xtile.reduce_scatter(%input0, %input1) scatter_dimension = 0 <replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>> : (tensor<2x64xf32>, tensor<2x8xf32>) -> (tensor<1x64xf32>) {
  ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<f32>
    stablehlo.return %add : tensor<f32>
  }
  return %out0 : tensor<1x64xf32>
}

// -----

func.func @reduce_scatter_op_element_type_mismatch(%input0: tensor<2x64xf32>, %input1: tensor<2x8xbf16>) -> (tensor<1x64xf32>, tensor<1x8xbf16>) {
  // expected-error @+1 {{input #1 element type 'bf16' does not match the element type of input #0 'f32'}}
  %out0, %out1 = xtile.reduce_scatter(%input0, %input1) scatter_dimension = 0 <replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>> : (tensor<2x64xf32>, tensor<2x8xbf16>) -> (tensor<1x64xf32>, tensor<1x8xbf16>) {
  ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<f32>
    stablehlo.return %add : tensor<f32>
  }
  return %out0, %out1 : tensor<1x64xf32>, tensor<1x8xbf16>
}

// -----

func.func @reduce_scatter_op_scatter_dimension_out_of_range(%input: tensor<2x64xf32>) -> tensor<1x64xf32> {
  // expected-error @+1 {{scatter dimension 2 is out of range for input #0 of rank 2}}
  %out = xtile.reduce_scatter(%input) scatter_dimension = 2 <replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>> : (tensor<2x64xf32>) -> (tensor<1x64xf32>) {
  ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<f32>
    stablehlo.return %add : tensor<f32>
  }
  return %out : tensor<1x64xf32>
}

// -----

func.func @reduce_scatter_op_non_scatter_dimension_mismatch(%input: tensor<2x64xf32>) -> tensor<1x32xf32> {
  // expected-error @+1 {{output #0 type 'tensor<1x32xf32>' differs from input type 'tensor<2x64xf32>' in non-scatter dimension 1}}
  %out = xtile.reduce_scatter(%input) scatter_dimension = 0 <replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>> : (tensor<2x64xf32>) -> (tensor<1x32xf32>) {
  ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<f32>
    stablehlo.return %add : tensor<f32>
  }
  return %out : tensor<1x32xf32>
}

// -----

func.func @reduce_scatter_op_non_scalar_reducer(%input: tensor<2x64xf32>) -> tensor<1x64xf32> {
  // expected-error @+1 {{expects reduction computation arguments of type 'tensor<f32>', but got 'tensor<1xf32>'}}
  %out = xtile.reduce_scatter(%input) scatter_dimension = 0 <replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>> : (tensor<2x64xf32>) -> (tensor<1x64xf32>) {
  ^bb0(%arg0: tensor<1xf32>, %arg1: tensor<1xf32>):
    %add = stablehlo.add %arg0, %arg1 : tensor<1xf32>
    stablehlo.return %add : tensor<1xf32>
  }
  return %out : tensor<1x64xf32>
}

// -----

// expected-error @+1 {{layout has 0 dimensions, but shape has 1}}
func.func @memref_layout_shape_size_mismatch(%arg0: memref<1024xf32, #xtile.layout<[]>>) {
  return
}

// -----

// expected-error @+1 {{layout is not a permutation}}
func.func @memref_layout_is_not_a_permutation(%arg0: memref<1024xf32, #xtile.layout<[1]>>) {
  return
}

// -----

func.func @memref_bitcast(%arg0: memref<4x16xbf16, #xtile.layout<[0, 1]>>)
    -> memref<4x16xi16, #xtile.layout<[0, 1]>> {
  %0 = xtile.memref_bitcast %arg0 : memref<4x16xbf16, #xtile.layout<[0, 1]>> -> memref<4x16xi16, #xtile.layout<[0, 1]>>
  return %0 : memref<4x16xi16, #xtile.layout<[0, 1]>>
}

// -----

func.func @memref_bitcast_shape_mismatch(%arg0: memref<4x16xbf16>) -> memref<16x4xi16> {
  // expected-error@+1 {{requires the same shape for all operands and results}}
  %0 = xtile.memref_bitcast %arg0 : memref<4x16xbf16> -> memref<16x4xi16>
  return %0 : memref<16x4xi16>
}

// -----

func.func @memref_bitcast_layout_mismatch(%arg0: memref<4x16xbf16, #xtile.layout<[0, 1]>>)
    -> memref<4x16xi16, #xtile.layout<[1, 0]>> {
  // expected-error@+1 {{does not match result layout}}
  %0 = xtile.memref_bitcast %arg0 : memref<4x16xbf16, #xtile.layout<[0, 1]>> -> memref<4x16xi16, #xtile.layout<[1, 0]>>
  return %0 : memref<4x16xi16, #xtile.layout<[1, 0]>>
}

// -----

func.func @memref_bitcast_width_mismatch(%arg0: memref<16xbf16>) -> memref<16xi32> {
  // expected-error@+1 {{element bit widths differ: 'bf16' vs 'i32'}}
  %0 = xtile.memref_bitcast %arg0 : memref<16xbf16> -> memref<16xi32>
  return %0 : memref<16xi32>
}

// -----

func.func @select_buffer_roundtrip(%src: memref<4xi64>, %r: index, %off: index) -> (memref<128xf32>, memref<128xf32>) {
  %0 = xtile.select_buffer %src[%r] : memref<4xi64> -> memref<128xf32>
  %1 = xtile.select_buffer %src[%r] offset %off : memref<4xi64> -> memref<128xf32>
  return %0, %1 : memref<128xf32>, memref<128xf32>
}

// -----

func.func @select_buffer_2d_source(%src: memref<2x2xi64>, %r: index) -> memref<128xf32> {
  // expected-error@+1 {{expected source to be a static contiguous 1D i64 memref}}
  %0 = xtile.select_buffer %src[%r] : memref<2x2xi64> -> memref<128xf32>
  return %0 : memref<128xf32>
}

// -----

func.func @select_buffer_non_i64_source(%src: memref<4xf32>, %r: index) -> memref<128xf32> {
  // expected-error@+1 {{expected source to be a static contiguous 1D i64 memref}}
  %0 = xtile.select_buffer %src[%r] : memref<4xf32> -> memref<128xf32>
  return %0 : memref<128xf32>
}

// -----

func.func @select_buffer_strided_source(%src: memref<4xi64, strided<[2], offset: 1>>, %r: index) -> memref<128xf32> {
  // expected-error@+1 {{expected source to be a static contiguous 1D i64 memref}}
  %0 = xtile.select_buffer %src[%r] : memref<4xi64, strided<[2], offset: 1>> -> memref<128xf32>
  return %0 : memref<128xf32>
}

// -----

func.func @select_buffer_zero_sized_source(%src: memref<0xi64>, %r: index) -> memref<128xf32> {
  // expected-error@+1 {{expected source to be a static contiguous 1D i64 memref}}
  %0 = xtile.select_buffer %src[%r] : memref<0xi64> -> memref<128xf32>
  return %0 : memref<128xf32>
}

// -----

func.func @select_buffer_nonzero_result_offset(%src: memref<4xi64>, %r: index) -> memref<128xf32, strided<[1], offset: 4>> {
  // expected-error@+1 {{expected result memref to have zero offset}}
  %0 = xtile.select_buffer %src[%r] : memref<4xi64> -> memref<128xf32, strided<[1], offset: 4>>
  return %0 : memref<128xf32, strided<[1], offset: 4>>
}

// -----

xtile.entry_func @kernel_epoch(%signal: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  %epoch = xtile.kernel_epoch %signal, %rank, %tile_id : memref<2xi64>
  xtile.return
}

// -----

xtile.entry_func @kernel_epoch_read_barrier_slot(%signal: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  %epoch = xtile.kernel_epoch %signal, %rank, %tile_id <read_barrier_slot> : memref<2xi64>
  xtile.return
}

// -----

func.func @kernel_epoch_outside_entry_func(%signal: memref<2xi64>, %rank: index) -> index {
  // expected-error@+1 {{expects parent op 'xtile.entry_func'}}
  %epoch = xtile.kernel_epoch %signal, %rank, %rank : memref<2xi64>
  return %epoch : index
}

// -----

xtile.entry_func @kernel_epoch_without_signal_buffer(%buffer: memref<2xi64>, %tile_id: index) {
  // expected-error@+1 {{requires the parent entry function to have a signal buffer and rank}}
  %epoch = xtile.kernel_epoch %buffer, %tile_id, %tile_id : memref<2xi64>
  xtile.return
}

// -----

xtile.entry_func @kernel_epoch_wrong_signal_buffer(%output: memref<2xi64>,
    %signal: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  // expected-error@+1 {{expected the signal buffer of the parent entry function}}
  %epoch = xtile.kernel_epoch %output, %rank, %tile_id : memref<2xi64>
  xtile.return
}

// -----

xtile.entry_func @kernel_epoch_wrong_rank(%signal: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  // expected-error@+1 {{expected the rank of the parent entry function}}
  %epoch = xtile.kernel_epoch %signal, %tile_id, %tile_id : memref<2xi64>
  xtile.return
}

// -----

xtile.entry_func @kernel_epoch_wrong_pid(%signal: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  // expected-error@+1 {{expected the program id of the parent entry function}}
  %epoch = xtile.kernel_epoch %signal, %rank, %rank : memref<2xi64>
  xtile.return
}

// -----

xtile.entry_func @kernel_epoch_non_i64_buffer(%input: memref<2xf32>,
    %signal: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  // expected-error@+1 {{operand #0 must be 1D memref of 64-bit signless integer values}}
  %epoch = xtile.kernel_epoch %input, %rank, %tile_id : memref<2xf32>
  xtile.return
}

// -----

xtile.entry_func @kernel_epoch_inside_scf_if(%signal: memref<2xi64>,
    %rank: index, %tile_id: index) attributes {has_rank, has_signal_buffer} {
  %cond = arith.cmpi eq, %tile_id, %rank : index
  scf.if %cond {
    // expected-error@+1 {{expects parent op 'xtile.entry_func'}}
    %epoch = xtile.kernel_epoch %signal, %rank, %tile_id : memref<2xi64>
  }
  xtile.return
}

// -----

xtile.entry_func @duplicate_kernel_epoch(%signal: memref<2xi64>,
    %rank: index, %tile_id: index) attributes {has_rank, has_signal_buffer} {
  %epoch0 = xtile.kernel_epoch %signal, %rank, %tile_id : memref<2xi64>
  // expected-error@+1 {{at most one xtile.kernel_epoch is allowed per entry function}}
  %epoch1 = xtile.kernel_epoch %signal, %rank, %tile_id : memref<2xi64>
  xtile.return
}

// -----

xtile.entry_func @barrier_symmetric_and_producer(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p <read_barrier_slot> : memref<2xi64>
  xtile.barrier %s, %r, %e <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64>
  xtile.barrier %s, %r, %e, %p <barrier_mode = producer_symmetric, signal_stride = 8, barrier_index = 1> : memref<2xi64>
  xtile.return }
xtile.entry_func @barrier_pairwise(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  %cond = arith.cmpi eq, %p, %r : index
  scf.if %cond { xtile.barrier %s, %r, %e, %p <barrier_mode = pairwise_symmetric, signal_stride = 8, barrier_index = 0> : memref<2xi64> }
  xtile.return }
xtile.entry_func @barrier_consumer(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e, %p <barrier_mode = consumer_symmetric, signal_stride = 8, barrier_index = 0> : memref<2xi64>
  xtile.return }

// -----
func.func @barrier_outside_entry_func(%s: memref<2xi64>, %r: index) {
  xtile.barrier %s, %r, %r <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64> // expected-error {{requires an enclosing entry function with a signal buffer and rank}}
  return }
xtile.entry_func @barrier_missing_attrs(%s: memref<2xi64>, %p: index) {
  xtile.barrier %s, %p, %p <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64> // expected-error {{requires an enclosing entry function with a signal buffer and rank}}
  xtile.return }
xtile.entry_func @barrier_wrong_signal(%o: memref<2xi64>, %s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %o, %r, %e <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64> // expected-error {{expected the signal buffer of the parent entry function}}
  xtile.return }
xtile.entry_func @barrier_wrong_rank(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %p, %e <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64> // expected-error {{expected the rank of the parent entry function}}
  xtile.return }
xtile.entry_func @barrier_bad_epoch(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  xtile.barrier %s, %r, %p <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64> // expected-error {{expected epoch to be produced by xtile.kernel_epoch}}
  xtile.return }
xtile.entry_func @barrier_sym_with_stride(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e <barrier_mode = symmetric, signal_stride = 8, barrier_index = 0> : memref<2xi64> // expected-error {{symmetric barrier_mode requires signal_slot to be omitted and signal_stride to be 0}}
  xtile.return }
xtile.entry_func @barrier_sym_with_slot(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e, %p <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64> // expected-error {{symmetric barrier_mode requires signal_slot to be omitted and signal_stride to be 0}}
  xtile.return }
xtile.entry_func @barrier_asym_no_stride(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e, %p <barrier_mode = consumer_symmetric, barrier_index = 0> : memref<2xi64> // expected-error {{asymmetric barrier_mode requires a positive signal_stride and a signal_slot}}
  xtile.return }
xtile.entry_func @barrier_asym_no_slot(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e <barrier_mode = pairwise_symmetric, signal_stride = 8, barrier_index = 0> : memref<2xi64> // expected-error {{asymmetric barrier_mode requires a positive signal_stride and a signal_slot}}
  xtile.return }
xtile.entry_func @barrier_neg_index(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e <barrier_mode = symmetric, barrier_index = -1> : memref<2xi64> // expected-error {{failed to satisfy constraint: 32-bit signless integer attribute whose value is non-negative}}
  xtile.return }
xtile.entry_func @barrier_neg_stride(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e, %p <barrier_mode = pairwise_symmetric, signal_stride = -1, barrier_index = 0> : memref<2xi64> // expected-error {{failed to satisfy constraint: 32-bit signless integer attribute whose value is non-negative}}
  xtile.return }
xtile.entry_func @barrier_index_too_large(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e <barrier_mode = symmetric, barrier_index = 2147483647> : memref<2xi64> // expected-error {{whose maximum value is 2147483646}}
  xtile.return }
xtile.entry_func @barrier_stride_times_world_size_overflows_i32(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e, %p <barrier_mode = pairwise_symmetric, signal_stride = 1073741824, barrier_index = 0> : memref<2xi64> // expected-error {{signal_stride * world_size must fit in i32}}
  xtile.return }
xtile.entry_func @barrier_in_loop(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  scf.for %i = %p to %r step %r { xtile.barrier %s, %r, %e <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64> } // expected-error {{cannot be nested inside a loop}}
  xtile.return }
xtile.entry_func @barrier_mixed_modes(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64>
  xtile.barrier %s, %r, %e, %p <barrier_mode = pairwise_symmetric, signal_stride = 8, barrier_index = 1> : memref<2xi64> // expected-error {{incompatible barrier mode or signal_stride in entry function}}
  xtile.return }
xtile.entry_func @barrier_mismatched_stride(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.barrier %s, %r, %e, %p <barrier_mode = pairwise_symmetric, signal_stride = 8, barrier_index = 0> : memref<2xi64>
  xtile.barrier %s, %r, %e, %p <barrier_mode = pairwise_symmetric, signal_stride = 4, barrier_index = 1> : memref<2xi64> // expected-error {{incompatible barrier mode or signal_stride in entry function}}
  xtile.return }

// -----

xtile.entry_func @phase(%input: memref<64xf32>, %output: memref<64xf32>,
    %signal: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  %epoch = xtile.kernel_epoch %signal, %rank, %tile_id <read_barrier_slot> : memref<2xi64>
  xtile.phase <pid_offset = 0, num_pids = 4, output_tiles = [array<i64: 16>], num_tiles_per_pid = 1> {
  ^bb0(%local_pid: index):
    %tile = xtile.extract %input[%local_pid][16][1] : memref<64xf32> -> tensor<16xf32>
    xtile.insert %tile into %output[%local_pid][16][1] : tensor<16xf32> -> memref<64xf32>
  }
  xtile.barrier %signal, %rank, %epoch <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64>
  xtile.phase <pid_offset = 0, num_pids = 4> {
  ^bb0(%local_pid: index):
    %tile = xtile.extract %output[%local_pid][16][1] : memref<64xf32> -> tensor<16xf32>
    xtile.insert %tile into %input[%local_pid][16][1] : tensor<16xf32> -> memref<64xf32>
  }
  xtile.return }
xtile.entry_func @phase_disjoint_barriers(%s: memref<2xi64>, %r: index, %p: index)
    attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.phase <pid_offset = 0, num_pids = 8> {
  ^bb0(%lp: index):
    xtile.barrier %s, %r, %e, %lp <barrier_mode = pairwise_symmetric, signal_stride = 4, barrier_index = 0> : memref<2xi64>
  }
  xtile.phase <pid_offset = 8, num_pids = 4> {
  ^bb0(%lp: index):
    xtile.barrier %s, %r, %e, %lp <barrier_mode = pairwise_symmetric, signal_stride = 2, barrier_index = 1> : memref<2xi64>
  }
  xtile.return }

// -----

xtile.entry_func @phase_zero_pids(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 0> { // expected-error {{failed to satisfy constraint: 32-bit signless integer attribute whose value is positive}}
  ^bb0(%lp: index): }
  xtile.return }
xtile.entry_func @phase_neg_offset(%p: index) {
  xtile.phase <pid_offset = -1, num_pids = 1> { // expected-error {{failed to satisfy constraint: 32-bit signless integer attribute whose value is non-negative}}
  ^bb0(%lp: index): }
  xtile.return }
xtile.entry_func @phase_pid_end_overflow(%p: index) {
  xtile.phase <pid_offset = 2147483647, num_pids = 1> { // expected-error {{pid_offset + num_pids must fit in i32}}
  ^bb0(%lp: index): }
  xtile.return }
xtile.entry_func @nested_phase(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 2> {
  ^bb0(%lp: index):
    xtile.phase <pid_offset = 0, num_pids = 1> { // expected-error {{expects parent op 'xtile.entry_func'}}
    ^bb0(%ip: index): }
  }
  xtile.return }
func.func @phase_outside_entry_func() {
  xtile.phase <pid_offset = 0, num_pids = 1> { // expected-error {{expects parent op 'xtile.entry_func'}}
  ^bb0(%lp: index): }
  return }
xtile.entry_func @phase_non_index_pid(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 1> { // expected-error {{expects the body to have one index argument, the phase-local pid}}
  ^bb0(%lp: i32): }
  xtile.return }
xtile.entry_func @phase_missing_pid_arg(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 1> {} // expected-error {{expects the body to have one index argument, the phase-local pid}}
  xtile.return }
xtile.entry_func @phase_two_pid_args(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 1> { // expected-error {{expects the body to have one index argument, the phase-local pid}}
  ^bb0(%a: index, %b: index): }
  xtile.return }
xtile.entry_func @phase_empty_region(%p: index) {
  "xtile.phase"() <{num_pids = 1 : i32, pid_offset = 0 : i32}> ({}) : () -> () // expected-error {{failed to verify constraint: region with 1 blocks}}
  xtile.return }
xtile.entry_func @phase_unpaired_num_tiles(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 1, num_tiles_per_pid = 2> { // expected-error {{output_tiles and num_tiles_per_pid must be set together}}
  ^bb0(%lp: index): }
  xtile.return }
xtile.entry_func @phase_unpaired_output_tiles(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 1, output_tiles = [array<i64: 16>]> { // expected-error {{output_tiles and num_tiles_per_pid must be set together}}
  ^bb0(%lp: index): }
  xtile.return }
xtile.entry_func @phase_zero_tiles_per_pid(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 1, output_tiles = [array<i64: 16>], num_tiles_per_pid = 0> { // expected-error {{failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
  ^bb0(%lp: index): }
  xtile.return }
xtile.entry_func @phase_empty_output_tiles(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 1, output_tiles = [], num_tiles_per_pid = 1> { // expected-error {{output_tiles must not be empty}}
  ^bb0(%lp: index): }
  xtile.return }
xtile.entry_func @phase_non_positive_tile(%p: index) {
  xtile.phase <pid_offset = 0, num_pids = 1, output_tiles = [array<i64: 0>], num_tiles_per_pid = 1> { // expected-error {{output_tiles sizes must be positive}}
  ^bb0(%lp: index): }
  xtile.return }
xtile.entry_func @phase_overlapping_barriers(%s: memref<2xi64>, %r: index, %p: index) attributes {has_rank, has_signal_buffer} {
  %e = xtile.kernel_epoch %s, %r, %p : memref<2xi64>
  xtile.phase <pid_offset = 0, num_pids = 8> {
  ^bb0(%lp: index):
    xtile.barrier %s, %r, %e, %lp <barrier_mode = pairwise_symmetric, signal_stride = 4, barrier_index = 0> : memref<2xi64> }
  xtile.phase <pid_offset = 4, num_pids = 4> {
  ^bb0(%lp: index):
    xtile.barrier %s, %r, %e, %lp <barrier_mode = pairwise_symmetric, signal_stride = 2, barrier_index = 1> : memref<2xi64> } // expected-error {{incompatible barrier mode or signal_stride in entry function}}
  xtile.return }

// -----

func.func @gather_indirect(
    %src: memref<200x64xf32>, %idx: tensor<4xi32>, %off: index)
    -> tensor<4x1x32xf32> {
  %0 = xtile.gather %src[%idx, %off : tensor<4xi32>, index] <
    strides = [1, 1],
    batch_bounds = [4],
    index_batch_dims = [0]
  > : memref<200x64xf32> -> tensor<4x1x32xf32>
  return %0 : tensor<4x1x32xf32>
}

// -----

func.func @gather_windowed(
    %src: memref<16x16xf32>, %off0: index, %off1: index)
    -> tensor<4x4x8x8xf32> {
  %0 = xtile.gather %src[%off0, %off1 : index, index] <
    strides = [2, 2],
    batch_bounds = [3, 3],
    window_dims = [0, 1],
    window_steps = [1, 1]
  > : memref<16x16xf32> -> tensor<4x4x8x8xf32>
  return %0 : tensor<4x4x8x8xf32>
}

// -----

func.func @gather_combined_window_and_index(
    %src: memref<100x64xf32>, %idx: tensor<4xi32>, %off: index)
    -> tensor<4x4x1x8xf32> {
  %0 = xtile.gather %src[%idx, %off : tensor<4xi32>, index] <
    strides = [1, 1],
    batch_bounds = [3, 4],
    index_batch_dims = [1],
    window_dims = [1],
    window_steps = [1]
  > : memref<100x64xf32> -> tensor<4x4x1x8xf32>
  return %0 : tensor<4x4x1x8xf32>
}

// -----

func.func @gather_bad_result_shape(
    %src: memref<200x64xf32>, %idx: tensor<4xi32>, %off: index)
    -> tensor<4x32xf32> {
  // expected-error@+1 {{result rank (2) must be greater than source rank (2)}}
  %0 = xtile.gather %src[%idx, %off : tensor<4xi32>, index] <
    strides = [1, 1],
    batch_bounds = [4],
    index_batch_dims = [0]
  > : memref<200x64xf32> -> tensor<4x32xf32>
  return %0 : tensor<4x32xf32>
}

// -----

func.func @gather_bad_offset_shape(
    %src: memref<200x64xf32>, %idx: tensor<8xi32>, %off: index)
    -> tensor<4x1x32xf32> {
  // expected-error@+1 {{offset #0 dim 0 (8) does not match batch_shape[0] (4)}}
  %0 = xtile.gather %src[%idx, %off : tensor<8xi32>, index] <
    strides = [1, 1],
    batch_bounds = [4],
    index_batch_dims = [0]
  > : memref<200x64xf32> -> tensor<4x1x32xf32>
  return %0 : tensor<4x1x32xf32>
}

// -----

func.func @gather_bad_window_dim(
    %src: memref<16x16xf32>, %off0: index, %off1: index)
    -> tensor<4x8x8xf32> {
  // expected-error@+1 {{window_dims[0] (2) out of range [0, 2)}}
  %0 = xtile.gather %src[%off0, %off1 : index, index] <
    strides = [1, 1],
    batch_bounds = [3],
    window_dims = [2],
    window_steps = [1]
  > : memref<16x16xf32> -> tensor<4x8x8xf32>
  return %0 : tensor<4x8x8xf32>
}

// -----

func.func @gather_shared_batch_axis(
    %src: memref<16x16xf32>, %idx0: tensor<4xi32>, %idx1: tensor<4xi32>)
    -> tensor<4x1x1xf32> {
  %0 = xtile.gather %src[%idx0, %idx1 : tensor<4xi32>, tensor<4xi32>] <
    strides = [1, 1],
    batch_bounds = [4],
    index_batch_dims = [0, 0]
  > : memref<16x16xf32> -> tensor<4x1x1xf32>
  return %0 : tensor<4x1x1xf32>
}

// -----

func.func @gather_unsorted_offset_batch_dims(
    %src: memref<16xf32>, %idx: tensor<4x8xi32>) -> tensor<8x4x1xf32> {
  // expected-error@+1 {{index_batch_dims for offset #0 must be strictly ascending}}
  %0 = xtile.gather %src[%idx : tensor<4x8xi32>] <
    strides = [1],
    batch_bounds = [8, 4],
    index_batch_dims = [1, 0]
  > : memref<16xf32> -> tensor<8x4x1xf32>
  return %0 : tensor<8x4x1xf32>
}

// -----

func.func @gather_duplicate_offset_batch_dims(
    %src: memref<16xf32>, %idx: tensor<4x4xi32>) -> tensor<4x1xf32> {
  // expected-error@+1 {{index_batch_dims for offset #0 must be strictly ascending}}
  %0 = xtile.gather %src[%idx : tensor<4x4xi32>] <
    strides = [1],
    batch_bounds = [4],
    index_batch_dims = [0, 0]
  > : memref<16xf32> -> tensor<4x1xf32>
  return %0 : tensor<4x1xf32>
}

// -----

func.func @gather_dynamic_tile_dim(
    %src: memref<16xf32>, %off: index) -> tensor<4x?xf32> {
  // expected-error@+1 {{tile_shape[0] must be a positive static dimension}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xf32> -> tensor<4x?xf32>
  return %0 : tensor<4x?xf32>
}

// -----

func.func @gather_zero_tile_dim(
    %src: memref<16xf32>, %off: index) -> tensor<4x0xf32> {
  // expected-error@+1 {{tile_shape[0] must be a positive static dimension}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xf32> -> tensor<4x0xf32>
  return %0 : tensor<4x0xf32>
}

// -----

func.func @gather_dynamic_source_dim(
    %src: memref<?xf32>, %off: index) -> tensor<4x4xf32> {
  // expected-error@+1 {{source must have static shape, got 'memref<?xf32>'}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [1]
  > : memref<?xf32> -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

func.func @gather_rank0_tensor_offset(
    %src: memref<16xf32>, %idx: tensor<i32>) -> tensor<4x4xf32> {
  // expected-error@+1 {{offset #0 must have rank >= 1; use a scalar index}}
  %0 = xtile.gather %src[%idx : tensor<i32>] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xf32> -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

func.func @gather_element_type_mismatch(
    %src: memref<16xf32>, %off: index) -> tensor<4x4xf16> {
  // expected-error@+1 {{source element type: 'f32' does not match element type of result: 'f16'}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xf32> -> tensor<4x4xf16>
  return %0 : tensor<4x4xf16>
}

// -----

func.func @gather_wrong_offset_count(
    %src: memref<16x16xf32>, %off: index) -> tensor<4x4x4xf32> {
  // expected-error@+1 {{expected 2 offset operands, got 1}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1, 1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [1]
  > : memref<16x16xf32> -> tensor<4x4x4xf32>
  return %0 : tensor<4x4x4xf32>
}

// -----

func.func @gather_wrong_strides_size(
    %src: memref<16x16xf32>, %off: index) -> tensor<4x4x4xf32> {
  // expected-error@+1 {{strides size: 1 does not match rank of source: 2}}
  %0 = xtile.gather %src[%off, %off : index, index] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [1]
  > : memref<16x16xf32> -> tensor<4x4x4xf32>
  return %0 : tensor<4x4x4xf32>
}

// -----

func.func @gather_wrong_batch_bounds_size(
    %src: memref<16xf32>, %off: index) -> tensor<4x4xf32> {
  // expected-error@+1 {{batch_bounds size (2) must match batch_shape size (1)}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [3, 1],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xf32> -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

func.func @gather_zero_batch_dim(
    %src: memref<16xf32>, %off: index) -> tensor<0x4xf32> {
  // expected-error@+1 {{batch_shape[0] must be positive, got 0}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [0],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xf32> -> tensor<0x4xf32>
  return %0 : tensor<0x4xf32>
}

// -----

func.func @gather_dynamic_batch_dim(
    %src: memref<16xf32>, %off: index) -> tensor<?x4xf32> {
  // expected-error@+1 {{batch_shape[0] must be positive}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [1],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xf32> -> tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}

// -----

func.func @gather_batch_bound_too_large(
    %src: memref<16xf32>, %off: index) -> tensor<4x4xf32> {
  // expected-error@+1 {{batch_bounds[0] (5) must be in [0, 4]}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [5],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xf32> -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

func.func @gather_batch_bound_negative(
    %src: memref<16xf32>, %off: index) -> tensor<4x4xf32> {
  // expected-error@+1 {{batch_bounds[0] (-1) must be in [0, 4]}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [-1],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xf32> -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

func.func @gather_non_integer_tensor_offset(
    %src: memref<16xf32>, %idx: tensor<4xf32>) -> tensor<4x1xf32> {
  // expected-error@+1 {{offset #0 must be an index or an integer tensor}}
  %0 = xtile.gather %src[%idx : tensor<4xf32>] <
    strides = [1],
    batch_bounds = [4],
    index_batch_dims = [0]
  > : memref<16xf32> -> tensor<4x1xf32>
  return %0 : tensor<4x1xf32>
}

// -----

func.func @gather_too_few_index_batch_dims(
    %src: memref<16xf32>, %idx: tensor<4xi32>) -> tensor<4x1xf32> {
  // expected-error@+1 {{index_batch_dims has too few entries for offset #0}}
  %0 = xtile.gather %src[%idx : tensor<4xi32>] <
    strides = [1],
    batch_bounds = [4],
    index_batch_dims = []
  > : memref<16xf32> -> tensor<4x1xf32>
  return %0 : tensor<4x1xf32>
}

// -----

func.func @gather_index_batch_dim_out_of_range(
    %src: memref<16xf32>, %idx: tensor<4xi32>) -> tensor<4x1xf32> {
  // expected-error@+1 {{index_batch_dims entry 1 out of range}}
  %0 = xtile.gather %src[%idx : tensor<4xi32>] <
    strides = [1],
    batch_bounds = [4],
    index_batch_dims = [1]
  > : memref<16xf32> -> tensor<4x1xf32>
  return %0 : tensor<4x1xf32>
}

// -----

func.func @gather_too_many_index_batch_dims(
    %src: memref<16xf32>, %idx: tensor<4xi32>) -> tensor<4x1xf32> {
  // expected-error@+1 {{sum of tensor offset ranks (1) does not match index_batch_dims size (2)}}
  %0 = xtile.gather %src[%idx : tensor<4xi32>] <
    strides = [1],
    batch_bounds = [4],
    index_batch_dims = [0, 0]
  > : memref<16xf32> -> tensor<4x1xf32>
  return %0 : tensor<4x1xf32>
}

// -----

func.func @gather_window_steps_size_mismatch(
    %src: memref<16xf32>, %off: index) -> tensor<4x4xf32> {
  // expected-error@+1 {{window_dims size (1) must match window_steps size (0)}}
  %0 = xtile.gather %src[%off : index] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = []
  > : memref<16xf32> -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

func.func @gather_excess_window_dims(
    %src: memref<16x16xf32>, %off: index) -> tensor<4x4x4xf32> {
  // expected-error@+1 {{window_dims size (2) exceeds batch_shape size (1)}}
  %0 = xtile.gather %src[%off, %off : index, index] <
    strides = [1, 1],
    batch_bounds = [3],
    window_dims = [0, 1],
    window_steps = [1, 1]
  > : memref<16x16xf32> -> tensor<4x4x4xf32>
  return %0 : tensor<4x4x4xf32>
}

// -----

func.func @batch_with_input(
    %idx: tensor<4xi32>, %src: memref<200x64xf32>, %off: index)
    -> tensor<4x1x32xf32> {
  %0 = xtile.batch (%idx) sizes = [4] : (tensor<4xi32>) -> (tensor<4x1x32xf32>) {
  ^bb0(%iv: index, %i: i32):
    %i_idx = arith.index_cast %i : i32 to index
    %tile = xtile.extract %src[%i_idx, %off][1, 32][1, 1]
      : memref<200x64xf32> -> tensor<1x32xf32>
    xtile.yield %tile : tensor<1x32xf32>
  }
  return %0 : tensor<4x1x32xf32>
}

// -----

func.func @batch_no_inputs_and_multi_rank_input(
    %in: tensor<4x8xi32>, %src: memref<16xf32>)
    -> (tensor<4x4xf32>, tensor<4x8xi32>) {
  %0 = xtile.batch () sizes = [3] : () -> (tensor<4x4xf32>) {
  ^bb0(%iv: index):
    %tile = xtile.extract %src[%iv][4][1] : memref<16xf32> -> tensor<4xf32>
    xtile.yield %tile : tensor<4xf32>
  }
  %1 = xtile.batch (%in) sizes = [4] : (tensor<4x8xi32>) -> (tensor<4x8xi32>) {
  ^bb0(%iv: index, %row: tensor<8xi32>):
    xtile.yield %row : tensor<8xi32>
  }
  return %0, %1 : tensor<4x4xf32>, tensor<4x8xi32>
}

// -----

func.func @batch_scalar_yield(%in: tensor<4xi32>) -> tensor<4xi32> {
  %0 = xtile.batch (%in) sizes = [4] : (tensor<4xi32>) -> (tensor<4xi32>) {
  ^bb0(%iv: index, %x: i32):
    xtile.yield %x : i32
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batch_non_positive_size(%in: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{sizes[0] must be positive, got 0}}
  %0 = xtile.batch (%in) sizes = [0] : (tensor<4xi32>) -> (tensor<4xi32>) {
  ^bb0(%iv: index, %x: i32):
    xtile.yield %x : i32
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batch_no_results() {
  // expected-error@+1 {{expects at least one result}}
  xtile.batch () sizes = [1] : () -> () {
  ^bb0(%iv: index):
    xtile.yield
  }
  return
}

// -----

func.func @batch_size_exceeds_padded(%in: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{sizes[0] (5) exceeds padded batch dimension (4)}}
  %0 = xtile.batch (%in) sizes = [5] : (tensor<4xi32>) -> (tensor<4xi32>) {
  ^bb0(%iv: index, %x: i32):
    xtile.yield %x : i32
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batch_input_leading_dim_mismatch(
    %in: tensor<8xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{input #0 type 'tensor<8xi32>' must have leading dimensions 4}}
  %0 = xtile.batch (%in) sizes = [4] : (tensor<8xi32>) -> (tensor<4xi32>) {
  ^bb0(%iv: index, %x: i32):
    xtile.yield %x : i32
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batch_result_leading_dim_mismatch(
    %in: tensor<4xi32>) -> (tensor<4xi32>, tensor<8xi32>) {
  // expected-error@+1 {{result #1 type 'tensor<8xi32>' must have leading dimensions 4}}
  %0, %1 = xtile.batch (%in) sizes = [4]
      : (tensor<4xi32>) -> (tensor<4xi32>, tensor<8xi32>) {
  ^bb0(%iv: index, %x: i32):
    xtile.yield %x, %x : i32, i32
  }
  return %0, %1 : tensor<4xi32>, tensor<8xi32>
}

// -----

func.func @batch_wrong_arg_count(%in: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{body expects 2 arguments (indices plus inputs), got 1}}
  %0 = xtile.batch (%in) sizes = [4] : (tensor<4xi32>) -> (tensor<4xi32>) {
  ^bb0(%x: i32):
    xtile.yield %x : i32
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batch_wrong_iv_type(%in: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{body argument #0 must have type index, got 'i32'}}
  %0 = xtile.batch (%in) sizes = [4] : (tensor<4xi32>) -> (tensor<4xi32>) {
  ^bb0(%iv: i32, %x: i32):
    xtile.yield %x : i32
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batch_wrong_input_arg_type(%in: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{body argument #1 has type 'i64', expected 'i32'}}
  %0 = xtile.batch (%in) sizes = [4] : (tensor<4xi32>) -> (tensor<4xi32>) {
  ^bb0(%iv: index, %x: i64):
    %c = arith.constant 0 : i32
    xtile.yield %c : i32
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batch_wrong_yield_type(%in: tensor<4xi32>) -> tensor<4xf32> {
  // expected-error@+1 {{yielded value #0 has type 'i32', expected 'f32'}}
  %0 = xtile.batch (%in) sizes = [4] : (tensor<4xi32>) -> (tensor<4xf32>) {
  ^bb0(%iv: index, %x: i32):
    xtile.yield %x : i32
  }
  return %0 : tensor<4xf32>
}

// -----

func.func @batch_empty_region() -> tensor<1xf32> {
  // expected-error@+1 {{failed to verify constraint: region with 1 blocks}}
  %0 = "xtile.batch"() <{sizes = array<i64: 1>}> ({}) : () -> tensor<1xf32>
  return %0 : tensor<1xf32>
}

// -----

func.func @batch_missing_terminator() -> tensor<1xf32> {
  // expected-error@+1 {{expects a non-empty block}}
  %0 = xtile.batch () sizes = [1] : () -> (tensor<1xf32>) {
  ^bb0(%iv: index):
  }
  return %0 : tensor<1xf32>
}

// -----

func.func @batch_index_input(%in: tensor<4xindex>) -> tensor<4xi32> {
  // expected-error@+1 {{input #0 cannot have index element type}}
  %0 = xtile.batch (%in) sizes = [4] : (tensor<4xindex>) -> (tensor<4xi32>) {
  ^bb0(%iv: index, %x: index):
    %c = arith.constant 0 : i32
    xtile.yield %c : i32
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batch_index_result() -> tensor<4xindex> {
  // expected-error@+1 {{result #0 cannot have index element type}}
  %0 = xtile.batch () sizes = [4] : () -> (tensor<4xindex>) {
  ^bb0(%iv: index):
    xtile.yield %iv : index
  }
  return %0 : tensor<4xindex>
}

// -----

func.func @batch_multi_dim(
    %in0: tensor<4x8xi32>, %in1: tensor<4x8x2xf32>) -> tensor<4x8x2xf32> {
  %0 = xtile.batch (%in0, %in1) sizes = [3, 6]
      : (tensor<4x8xi32>, tensor<4x8x2xf32>) -> (tensor<4x8x2xf32>) {
  ^bb0(%iv0: index, %iv1: index, %i: i32, %v: tensor<2xf32>):
    xtile.yield %v : tensor<2xf32>
  }
  return %0 : tensor<4x8x2xf32>
}

// -----

func.func @batch_empty_sizes(%in: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{sizes must be non-empty}}
  %0 = xtile.batch (%in) sizes = [] : (tensor<4xi32>) -> (tensor<4xi32>) {
  ^bb0(%x: tensor<4xi32>):
    xtile.yield %x : tensor<4xi32>
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @batch_dynamic_leading_result() -> tensor<?xf32> {
  // expected-error@+1 {{result #0 must have 1 static leading batch dimension(s), got 'tensor<?xf32>'}}
  %0 = xtile.batch () sizes = [1] : () -> (tensor<?xf32>) {
  ^bb0(%iv: index):
    %c = arith.constant 0.0 : f32
    xtile.yield %c : f32
  }
  return %0 : tensor<?xf32>
}

// -----

func.func @batch_rank0_result() -> tensor<f32> {
  // expected-error@+1 {{result #0 must have 1 static leading batch dimension(s), got 'tensor<f32>'}}
  %0 = xtile.batch () sizes = [1] : () -> (tensor<f32>) {
  ^bb0(%iv: index):
    %c = arith.constant 0.0 : f32
    xtile.yield %c : f32
  }
  return %0 : tensor<f32>
}

// -----

func.func @batch_non_yield_terminator() -> tensor<1xf32> {
  // expected-error@+1 {{body must terminate with xtile.yield}}
  %0 = xtile.batch () sizes = [1] : () -> (tensor<1xf32>) {
  ^bb0(%iv: index):
    %c = arith.constant 0.0 : f32
    stablehlo.return %c : f32
  }
  return %0 : tensor<1xf32>
}

// -----

func.func @batch_mismatched_yield_count() -> (tensor<1xf32>, tensor<1xf32>) {
  // expected-error@+1 {{yields 1 values, expected 2}}
  %0, %1 = xtile.batch () sizes = [1] : () -> (tensor<1xf32>, tensor<1xf32>) {
  ^bb0(%iv: index):
    %c = arith.constant 0.0 : f32
    xtile.yield %c : f32
  }
  return %0, %1 : tensor<1xf32>, tensor<1xf32>
}

// -----

func.func @scatter_indirect(
    %val: tensor<4x1x32xf32>, %dst: memref<200x64xf32>,
    %idx: tensor<4xi32>, %off: index) {
  xtile.scatter %val into %dst[%idx, %off : tensor<4xi32>, index]
    : tensor<4x1x32xf32> -> memref<200x64xf32>
  return
}

// -----

func.func @scatter_with_mask_and_multi_dim(
    %val: tensor<4x1x1xf32>, %dst: memref<16x32xf32>,
    %idx0: tensor<4xi32>, %idx1: tensor<4xi32>, %mask: tensor<4xi1>) {
  xtile.scatter %val into %dst[%idx0, %idx1 : tensor<4xi32>, tensor<4xi32>]
    mask %mask : tensor<4xi1>
    : tensor<4x1x1xf32> -> memref<16x32xf32>
  return
}

// -----

func.func @scatter_bad_shape(
    %val: tensor<4x32xf32>, %dst: memref<200x64xf32>,
    %idx: tensor<4xi32>, %off: index) {
  // expected-error@+1 {{source rank (2) must be destination rank + 1 (3)}}
  xtile.scatter %val into %dst[%idx, %off : tensor<4xi32>, index]
    : tensor<4x32xf32> -> memref<200x64xf32>
  return
}

// -----

func.func @scatter_bad_offset_rank(
    %val: tensor<4x1x32xf32>, %dst: memref<200x64xf32>,
    %idx: tensor<4x1xi32>, %off: index) {
  // expected-error@+1 {{offset #0 must be an index or a 1D signless integer tensor of size 4, got 'tensor<4x1xi32>'}}
  xtile.scatter %val into %dst[%idx, %off : tensor<4x1xi32>, index]
    : tensor<4x1x32xf32> -> memref<200x64xf32>
  return
}

// -----

func.func @scatter_bad_mask_shape(
    %val: tensor<4x1x32xf32>, %dst: memref<200x64xf32>,
    %idx: tensor<4xi32>, %off: index, %mask: tensor<8xi1>) {
  // expected-error@+1 {{mask must be tensor<4xi1>, got 'tensor<8xi1>'}}
  xtile.scatter %val into %dst[%idx, %off : tensor<4xi32>, index]
    mask %mask : tensor<8xi1>
    : tensor<4x1x32xf32> -> memref<200x64xf32>
  return
}

// -----

func.func @scatter_with_combiner(
    %val: tensor<4x1x32xf32>, %dst: memref<200x64xf32>,
    %idx: tensor<4xi32>, %off: index) {
  xtile.scatter %val into %dst[%idx, %off : tensor<4xi32>, index]
    <unique = false> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: tensor<f32>, %upd: tensor<f32>):
    %sum = stablehlo.add %cur, %upd : tensor<f32>
    xtile.yield %sum : tensor<f32>
  }
  return
}

// -----

func.func @scatter_unique_scalar_combiner(
    %val: tensor<4x1x32xf32>, %dst: memref<200x64xf32>,
    %idx: tensor<4xi32>, %off: index) {
  xtile.scatter %val into %dst[%idx, %off : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: f32, %upd: f32):
    %sum = arith.addf %cur, %upd : f32
    xtile.yield %sum : f32
  }
  return
}

// -----

func.func @scatter_bad_combiner_args(
    %val: tensor<4x1x32xf32>, %dst: memref<200x64xf32>,
    %idx: tensor<4xi32>, %off: index) {
  // expected-error@+1 {{combiner operand #0 arguments must both have type 'f32' or 'tensor<f32>', got 'i32' and 'i32'}}
  xtile.scatter %val into %dst[%idx, %off : tensor<4xi32>, index]
    : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: i32, %upd: i32):
    %sum = arith.addi %cur, %upd : i32
    xtile.yield %sum : i32
  }
  return
}

// -----

func.func @scatter_combiner_non_yield_terminator(
    %val: tensor<4x1x32xf32>, %dst: memref<200x64xf32>,
    %idx: tensor<4xi32>, %off: index) {
  // expected-error@+1 {{combiner region must terminate with xtile.yield}}
  xtile.scatter %val into %dst[%idx, %off : tensor<4xi32>, index]
    <unique = false> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: tensor<f32>, %upd: tensor<f32>):
    %sum = stablehlo.add %cur, %upd : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }
  return
}

// -----

func.func @concatenate(
    %lhs: memref<24xf32>, %rhs: memref<40xf32>, %offset: index,
    %rhs_offset: index) -> tensor<8xf32> {
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24, 40] : tensor<8xf32> {
    %lhs_tile = xtile.extract %lhs[%offset] [8] [1]
        : memref<24xf32> -> tensor<8xf32>
    xtile.yield %lhs_tile : tensor<8xf32>
  }, {
    %rhs_tile = xtile.extract %rhs[%rhs_offset] [8] [1]
        : memref<40xf32> -> tensor<8xf32>
    xtile.yield %rhs_tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

func.func @concatenate_branch_count_mismatch(
    %tile: tensor<8xf32>, %offset: index) -> tensor<8xf32> {
  // expected-error@+1 {{expects one branch per operand size, but got 1 branches and 2 operand sizes}}
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24, 40] : tensor<8xf32> {
    xtile.yield %tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

func.func @concatenate_no_branches(%offset: index) -> tensor<8xf32> {
  // expected-error@+1 {{expects at least one branch}}
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [] : tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

func.func @concatenate_negative_operand_size(
    %tile: tensor<8xf32>, %offset: index) -> tensor<8xf32> {
  // expected-error@+1 {{operand size #0 must be non-negative, got -8}}
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [-8] : tensor<8xf32> {
    xtile.yield %tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

func.func @concatenate_non_yield_terminator(
    %tile: tensor<8xf32>, %offset: index) -> tensor<8xf32> {
  // expected-error@+1 {{branch #0 must terminate with xtile.yield}}
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24] : tensor<8xf32> {
    stablehlo.return %tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

func.func @concatenate_mismatched_yield_count(
    %tile: tensor<8xf32>, %offset: index) -> tensor<8xf32> {
  // expected-error@+1 {{branch #0 yields 2 values, expected 1}}
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24] : tensor<8xf32> {
    xtile.yield %tile, %tile : tensor<8xf32>, tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

func.func @concatenate_wrong_yield_type(
    %tile: tensor<4xf32>, %offset: index) -> tensor<8xf32> {
  // expected-error@+1 {{branch #0 yields a value of type 'tensor<4xf32>', expected 'tensor<8xf32>'}}
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24] : tensor<8xf32> {
    xtile.yield %tile : tensor<4xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

func.func @concatenate_with_block_arg(
    %tile: tensor<8xf32>, %offset: index) -> tensor<8xf32> {
  // expected-error@+1 {{branch #0 must have no block arguments, got 1}}
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24] : tensor<8xf32> {
  ^bb0(%arg0: index):
    xtile.yield %tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

func.func @scatter_variadic_valid(
    %v0: tensor<4x1x32xf32>, %v1: tensor<4x1x32xi32>,
    %d0: memref<200x64xf32>, %d1: memref<200x64xi32>,
    %idx: tensor<4xi32>, %off: index) {
  xtile.scatter %v0, %v1 into %d0, %d1[%idx, %off : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32>, tensor<4x1x32xi32>
    -> memref<200x64xf32>, memref<200x64xi32>
  xtile.scatter %v0, %v1 into %d0, %d1[%idx, %off : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32>, tensor<4x1x32xi32>
    -> memref<200x64xf32>, memref<200x64xi32> {
  ^bb0(%c0: f32, %c1: i32, %u0: f32, %u1: i32):
    %gt = arith.cmpf ogt, %u0, %c0 : f32
    %r0 = arith.select %gt, %u0, %c0 : f32
    %r1 = arith.select %gt, %u1, %c1 : i32
    xtile.yield %r0, %r1 : f32, i32
  }
  return
}

// -----

func.func @scatter_variadic_empty(%idx: tensor<4xi32>) {
  // expected-error@+1 {{requires at least one source and destination}}
  "xtile.scatter"(%idx) <{operandSegmentSizes = array<i32: 0, 0, 1, 0>}> ({})
    : (tensor<4xi32>) -> ()
  return
}

// -----

func.func @scatter_variadic_count_mismatch(
    %v0: tensor<4x1x32xf32>, %v1: tensor<4x1x32xi32>,
    %d0: memref<200x64xf32>, %idx: tensor<4xi32>, %off: index) {
  // expected-error@+1 {{number of sources (2) must match number of destinations (1)}}
  xtile.scatter %v0, %v1 into %d0[%idx, %off : tensor<4xi32>, index]
    : tensor<4x1x32xf32>, tensor<4x1x32xi32> -> memref<200x64xf32>
  return
}

// -----

func.func @scatter_variadic_source_shape_mismatch(
    %v0: tensor<4x1x32xf32>, %v1: tensor<4x1x16xi32>,
    %d0: memref<200x64xf32>, %d1: memref<200x64xi32>,
    %idx: tensor<4xi32>, %off: index) {
  // expected-error@+1 {{source #1 shape ('tensor<4x1x16xi32>') must match source #0 shape ('tensor<4x1x32xf32>')}}
  xtile.scatter %v0, %v1 into %d0, %d1[%idx, %off : tensor<4xi32>, index]
    : tensor<4x1x32xf32>, tensor<4x1x16xi32>
    -> memref<200x64xf32>, memref<200x64xi32>
  return
}

// -----

func.func @scatter_variadic_dest_shape_mismatch(
    %v0: tensor<4x1x32xf32>, %v1: tensor<4x1x32xi32>,
    %d0: memref<200x64xf32>, %d1: memref<100x64xi32>,
    %idx: tensor<4xi32>, %off: index) {
  // expected-error@+1 {{destination #1 shape ('memref<100x64xi32>') must match destination #0 shape ('memref<200x64xf32>')}}
  xtile.scatter %v0, %v1 into %d0, %d1[%idx, %off : tensor<4xi32>, index]
    : tensor<4x1x32xf32>, tensor<4x1x32xi32>
    -> memref<200x64xf32>, memref<100x64xi32>
  return
}

// -----

func.func @scatter_variadic_bad_combiner_yield_type(
    %v0: tensor<4x1x32xf32>, %v1: tensor<4x1x32xi32>,
    %d0: memref<200x64xf32>, %d1: memref<200x64xi32>,
    %idx: tensor<4xi32>, %off: index) {
  // expected-error@+1 {{combiner region xtile.yield result #1 must have type 'i32', got 'f32'}}
  xtile.scatter %v0, %v1 into %d0, %d1[%idx, %off : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32>, tensor<4x1x32xi32>
    -> memref<200x64xf32>, memref<200x64xi32> {
  ^bb0(%c0: f32, %c1: i32, %u0: f32, %u1: i32):
    xtile.yield %c0, %u0 : f32, f32
  }
  return
}

// -----

func.func @concatenate_strided(
    %tile: tensor<4xi32>, %offset: index) -> tensor<4xi32> {
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [4, 4]
      <{stride = 2 : i64}> : tensor<4xi32> {
    xtile.yield %tile : tensor<4xi32>
  }, {
    xtile.yield %tile : tensor<4xi32>
  }
  return %0 : tensor<4xi32>
}

// -----

func.func @concatenate_dimension_out_of_range(
    %tile: tensor<8xf32>, %offset: index) -> tensor<8xf32> {
  // expected-error@+1 {{dimension 1 is out of range for result of rank 1}}
  %0 = xtile.concatenate %offset dimension = 1 operand_sizes = [24]
      : tensor<8xf32> {
    xtile.yield %tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}

// -----

func.func @concatenate_dynamic_dimension(
    %tile: tensor<?xf32>, %offset: index) -> tensor<?xf32> {
  // expected-error@+1 {{result dimension 0 must be a positive static size, got 'tensor<?xf32>'}}
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24]
      : tensor<?xf32> {
    xtile.yield %tile : tensor<?xf32>
  }
  return %0 : tensor<?xf32>
}

// -----

func.func @concatenate_non_positive_stride(
    %tile: tensor<8xf32>, %offset: index) -> tensor<8xf32> {
  // expected-error@+1 {{stride must be positive, got 0}}
  %0 = xtile.concatenate %offset dimension = 0 operand_sizes = [24]
      <{stride = 0 : i64}> : tensor<8xf32> {
    xtile.yield %tile : tensor<8xf32>
  }
  return %0 : tensor<8xf32>
}
