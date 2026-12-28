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
// RUN: xla-opt %s -split-input-file -verify-diagnostics -triton-xla-lower-xtile | FileCheck %s

xtile.entry_func @extract_insert_no_layout(%input: memref<1024xf32, #nvvm.memory_space<global>>,
                         %output: memref<32xf32, #nvvm.memory_space<global>>,
                         %tile_id: index) {
  %tile = xtile.extract %input[%tile_id][1][1] : memref<1024xf32, #nvvm.memory_space<global>> -> tensor<1xf32>
  xtile.insert %tile into %output[%tile_id][1][1] : tensor<1xf32> -> memref<32xf32, #nvvm.memory_space<global>>
  xtile.return
}

// CHECK: func.func @extract_insert_no_layout(%[[ARG0:.*]]: !tt.ptr<f32>, %[[ARG1:.*]]: !tt.ptr<f32>) {
// CHECK:   %[[PID:.*]] = tt.get_program_id x : i32
// CHECK:   %[[PID_IDX:.*]] = arith.index_cast %[[PID]] : i32 to index
// CHECK:   %[[TILE:.*]] = triton_xla.extract from %[[ARG0]] as memref<1024xf32, #xtile.layout<[0]>> [%[[PID_IDX]]] [1] [1] : tensor<1xf32>
// CHECK:   triton_xla.insert %[[TILE]] into %[[ARG1]] as memref<32xf32, #xtile.layout<[0]>> [%[[PID_IDX]]] [1] [1] : tensor<1xf32>
// CHECK:   return
// CHECK: }

// -----

!arg_type = memref<1024x32x1x1xbf16, #xtile.layout<[2, 3, 0, 1]>, #nvvm.memory_space<global>>
xtile.entry_func @layout_preserved(%input: !arg_type,
                                   %tile_id: index) {
  %c_0 = arith.constant 0 : index
  %tile = xtile.extract %input[%tile_id, %c_0, %c_0, %c_0][1, 1, 1, 1][1, 1, 1, 1] : !arg_type -> tensor<1x1x1x1xbf16>
  xtile.return
}

// CHECK: func.func @layout_preserved(%[[ARG0:.*]]: !tt.ptr<bf16>) {
// CHECK:   %[[PID:.*]] = tt.get_program_id x : i32
// CHECK:   %[[PID_IDX:.*]] = arith.index_cast %[[PID]] : i32 to index
// CHECK:   %[[TILE:.*]] = triton_xla.extract from %[[ARG0]]
// CHECK-SAME: as memref<1024x32x1x1xbf16, #xtile.layout<[3, 2, 0, 1]>>
// CHECK-SAME: [%[[PID_IDX]], 0, 0, 0]
// CHECK-SAME: [1, 1, 1, 1] [1, 1, 1, 1] : tensor<1x1x1x1xbf16>
// CHECK:   return
// CHECK: }

// -----

!memref_type = memref<32xf64, #nvvm.memory_space<global>>
// CHECK:func.func @scalar_insert_extract(
// CHECK-SAME: %[[ARG0:.*]]: !tt.ptr<f64>, %[[ARG1:.*]]: !tt.ptr<f64>) {
xtile.entry_func @scalar_insert_extract(%input: !memref_type,
                                        %output: !memref_type,
                                        %tile_id: index) {
  // CHECK: %[[SCALAR_VALUE:.*]] = tt.load %[[ARG0]] : !tt.ptr<f64>
  %tile = xtile.extract %input[%tile_id][1][1] : !memref_type -> tensor<f64>
  // CHECK: tt.store %[[ARG1]], %[[SCALAR_VALUE]] : !tt.ptr<f64>
  xtile.insert %tile into %output[%tile_id][1][1] : tensor<f64> -> !memref_type
  xtile.return
}

// -----

!memref_type = memref<32xf64, #nvvm.memory_space<global>>
// CHECK-LABEL: func.func @collective_entry_signal_and_rank_only(
// CHECK-SAME: %[[ARG0:.*]]: !tt.ptr<f64>, %[[ARG1:.*]]: !tt.ptr<f64>, %[[SIG:.*]]: !tt.ptr<i64>, %[[RANK:.*]]: i32) {
xtile.entry_func @collective_entry_signal_and_rank_only(
    %input: !memref_type,
    %output: !memref_type,
    %signal_buffers: memref<2xi64>,
    %rank: index {xla.range = [0 : index, 1 : index]},
    %tile_id: index) attributes {has_rank, has_signal_buffer} {
  // CHECK: %[[RANK_IDX:.*]] = arith.index_cast %[[RANK]] {xla.range = [0 : index, 1 : index]} : i32 to index
  // CHECK: %[[TILE:.*]] = triton_xla.extract from %[[ARG0]] as memref<32xf64, #xtile.layout<[0]>> [%[[RANK_IDX]]] [1] [1] : tensor<1xf64>
  %tile = xtile.extract %input[%rank][1][1] : !memref_type -> tensor<1xf64>
  // CHECK: triton_xla.insert %[[TILE]] into %[[ARG1]]
  xtile.insert %tile into %output[%tile_id][1][1] : tensor<1xf64> -> !memref_type
  xtile.return
}

// -----

// CHECK-LABEL: func.func @fold_transpose_into_ptr
// CHECK-SAME: (%[[ARG0:.*]]: memref<32x16xf64, #xtile.layout<[0, 1]>>)
func.func @fold_transpose_into_ptr(
    %arg0: memref<32x16xf64, #xtile.layout<[0, 1]>>) -> !tt.ptr<f64> {
  %transposed = memref.transpose %arg0 (d0, d1) -> (d1, d0)
    : memref<32x16xf64, #xtile.layout<[0, 1]>> to memref<16x32xf64>
  // CHECK: %[[PTR:.*]] = triton_xla.memref_to_ptr %[[ARG0]] from memref<32x16xf64, #xtile.layout<[0, 1]>> to <f64>
  %ptr = triton_xla.memref_to_ptr %transposed from memref<16x32xf64> to !tt.ptr<f64>
  // CHECK: return %[[PTR]] : !tt.ptr<f64>
  return %ptr : !tt.ptr<f64>
}

// -----

// memref_to_ptr only accepts a zero offset, so the cast here only reshapes.
// CHECK-LABEL: func.func @fold_reinterpret_cast_into_ptr
// CHECK-SAME: (%[[ARG0:.*]]: memref<128xf32>) -> !tt.ptr<f32>
func.func @fold_reinterpret_cast_into_ptr(%arg0: memref<128xf32>) -> !tt.ptr<f32> {
  %cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8, 16], strides: [16, 1]
    : memref<128xf32> to memref<8x16xf32>
  // CHECK-NOT: memref.reinterpret_cast
  // CHECK: %[[PTR:.*]] = triton_xla.memref_to_ptr %[[ARG0]] from memref<128xf32> to <f32>
  // CHECK-NOT: tt.addptr
  %ptr = triton_xla.memref_to_ptr %cast from memref<8x16xf32> to !tt.ptr<f32>
  // CHECK: return %[[PTR]] : !tt.ptr<f32>
  return %ptr : !tt.ptr<f32>
}

// -----

// CHECK-LABEL: @mask_lowers_to_stable_hlo(%arg0: tensor<32xf64>, %arg1: f64) -> tensor<32xf64>
func.func @mask_lowers_to_stable_hlo(%arg0: tensor<32xf64>, %arg1: f64) -> tensor<32xf64> {
  // CHECK: %[[BOUND:.*]] = arith.constant dense<10> : tensor<32xi32>
  // CHECK: %[[IDX:.*]] = stablehlo.iota dim = 0 : tensor<32xi32>
  // CHECK: %[[IDX_BROADCASTED:.*]] = stablehlo.broadcast_in_dim %[[IDX]],
  // CHECK-SAME: dims = [0] : (tensor<32xi32>) -> tensor<32xi32>
  // CHECK: %[[MASK:.*]] = arith.cmpi slt, %[[IDX_BROADCASTED]], %[[BOUND]]
  // CHECK-SAME: : tensor<32xi32>
  // CHECK: %[[INIT:.*]] = tensor.from_elements %arg1 : tensor<f64>
  // CHECK: %[[INIT_TENSOR:.*]] = stablehlo.broadcast_in_dim %[[INIT]],
  // CHECK-SAME: dims = [] : (tensor<f64>) -> tensor<32xf64>
  // CHECK: %[[RESULT:.*]] = arith.select %[[MASK]], %arg0, %[[INIT_TENSOR]]
  // CHECK-SAME: : tensor<32xi1>, tensor<32xf64>
  %paded = xtile.mask %arg0 bounds [10], %arg1 : tensor<32xf64>
  // CHECK: return %[[RESULT]] : tensor<32xf64>
  return %paded : tensor<32xf64>
}

// -----

// CHECK-LABEL: @select_buffer_test
func.func @select_buffer_test(%src: memref<2xi64>, %replica_id: index) -> memref<128xf32> {
  // CHECK-SAME: (%[[SRC:.*]]: memref<2xi64>, %[[REPLICA_ID:.*]]: index) -> memref<128xf32> {
  // CHECK: %[[PTR:.*]] = triton_xla.memref_to_ptr %[[SRC]] from memref<2xi64> to <i64>
  // CHECK: %[[REPLICA_I64:.*]] = arith.index_cast %[[REPLICA_ID]] : index to i64
  // CHECK: %[[ADDR:.*]] = tt.addptr %[[PTR]], %[[REPLICA_I64]] : !tt.ptr<i64>, i64
  // CHECK: %[[LOADED_ADDR:.*]] = tt.load %[[ADDR]] : !tt.ptr<i64>
  // CHECK: %[[FINAL_PTR:.*]] = tt.int_to_ptr %[[LOADED_ADDR]] {tt.divisibility = 16 : i32} : i64 -> !tt.ptr<f32>
  // CHECK: %[[RES_MEMREF:.*]] = triton_xla.ptr_to_memref %[[FINAL_PTR]] from <f32> to memref<128xf32>
  %0 = xtile.select_buffer %src[%replica_id] : memref<2xi64> -> memref<128xf32>
  // CHECK: return %[[RES_MEMREF]] : memref<128xf32>
  return %0 : memref<128xf32>
}

// -----

xtile.entry_func @tile_id_range_preserved(
    %input: memref<8xf32, #nvvm.memory_space<global>>,
    %output: memref<8xf32, #nvvm.memory_space<global>>,
    %tile_id: index {xla.range = [0 : index, 7 : index]}) {
  %tile = xtile.extract %input[%tile_id][1][1] : memref<8xf32, #nvvm.memory_space<global>> -> tensor<1xf32>
  xtile.insert %tile into %output[%tile_id][1][1] : tensor<1xf32> -> memref<8xf32, #nvvm.memory_space<global>>
  xtile.return
}

// CHECK-LABEL: func.func @tile_id_range_preserved
// CHECK:         %[[PID:.*]] = tt.get_program_id x : i32
// CHECK-NEXT:    %[[PID_IDX:.*]] = arith.index_cast %[[PID]] {xla.range = [0 : index, 7 : index]} : i32 to index

// -----

// CHECK-LABEL: @select_buffer_with_offset_test
func.func @select_buffer_with_offset_test(%src: memref<2xi64>, %replica_id: index, %offset: index) -> memref<128xf32> {
  // CHECK-SAME: (%[[SRC:.*]]: memref<2xi64>, %[[REPLICA_ID:.*]]: index, %[[OFFSET:.*]]: index) -> memref<128xf32> {
  // CHECK: %[[PTR:.*]] = triton_xla.memref_to_ptr %[[SRC]] from memref<2xi64> to <i64>
  // CHECK: %[[REPLICA_I64:.*]] = arith.index_cast %[[REPLICA_ID]] : index to i64
  // CHECK: %[[ADDR:.*]] = tt.addptr %[[PTR]], %[[REPLICA_I64]] : !tt.ptr<i64>, i64
  // CHECK: %[[LOADED_ADDR:.*]] = tt.load %[[ADDR]] : !tt.ptr<i64>
  // CHECK: %[[BASE_PTR:.*]] = tt.int_to_ptr %[[LOADED_ADDR]] {tt.divisibility = 16 : i32} : i64 -> !tt.ptr<f32>
  // CHECK: %[[OFFSET_I64:.*]] = arith.index_cast %[[OFFSET]] : index to i64
  // CHECK: %[[FINAL_PTR:.*]] = tt.addptr %[[BASE_PTR]], %[[OFFSET_I64]] : !tt.ptr<f32>, i64
  // CHECK: %[[RES_MEMREF:.*]] = triton_xla.ptr_to_memref %[[FINAL_PTR]] from <f32> to memref<128xf32>
  %0 = xtile.select_buffer %src[%replica_id] offset %offset : memref<2xi64> -> memref<128xf32>
  // CHECK: return %[[RES_MEMREF]] : memref<128xf32>
  return %0 : memref<128xf32>
}

// -----

// CHECK-LABEL: func.func @collective_entry_with_scratch_signal_and_rank(
// CHECK-SAME:    %[[IN:[^:]+]]: !tt.ptr<f32>, %[[OUT:[^:]+]]: !tt.ptr<f32>,
// CHECK-SAME:    %[[REMOTE_USED:[^:]+]]: !tt.ptr<i64>, %{{[^:]+}}: !tt.ptr<i64>,
// CHECK-SAME:    %[[SIG_BUFS:[^:]+]]: !tt.ptr<i64>, %[[RANK:[^:]+]]: i32) {
xtile.entry_func @collective_entry_with_scratch_signal_and_rank(
    %input: memref<8xf32>,
    %output: memref<8xf32>,
    %remote_used: memref<2xi64>,
    %remote_unused: memref<2xi64>,
    %signal_buffers: memref<2xi64>,
    %rank: index,
    %tile_id: index) attributes {
      has_rank, has_signal_buffer, num_scratch_buffers = 2 : i32} {
  // CHECK: %[[RANK_IDX:.*]] = arith.index_cast %[[RANK]] : i32 to index
  // CHECK-NOT: triton_xla.ptr_to_memref
  // CHECK: %[[RANK_I64:.*]] = arith.index_cast %[[RANK_IDX]] : index to i64
  // CHECK: %[[ADDPTR:.*]] = tt.addptr %[[REMOTE_USED]], %[[RANK_I64]] : !tt.ptr<i64>, i64
  // CHECK: %[[BASE_I64:.*]] = tt.load %[[ADDPTR]] : !tt.ptr<i64>
  // CHECK: %[[BASE_PTR:.*]] = tt.int_to_ptr %[[BASE_I64]] {tt.divisibility = 16 : i32} : i64 -> !tt.ptr<f32>
  // CHECK: %[[OFF_I64:.*]] = arith.index_cast %{{.*}} : index to i64
  // CHECK: %[[SLOT_PTR:.*]] = tt.addptr %[[BASE_PTR]], %[[OFF_I64]] : !tt.ptr<f32>, i64
  // CHECK: triton_xla.insert %{{.*}} into %[[SLOT_PTR]] as memref<8xf32, #xtile.layout<[0]>>
  // CHECK: tt.store %[[SIG_BUFS]]
  %c0_i64 = arith.constant 0 : i64
  %tile = xtile.extract %input[%tile_id][1][1] : memref<8xf32> -> tensor<1xf32>
  %slot = xtile.select_buffer %remote_used[%rank] offset %tile_id : memref<2xi64> -> memref<8xf32>
  xtile.insert %tile into %slot[%tile_id][1][1] : tensor<1xf32> -> memref<8xf32>
  xtile.insert %tile into %output[%tile_id][1][1] : tensor<1xf32> -> memref<8xf32>
  %sig_ptr = triton_xla.memref_to_ptr %signal_buffers from memref<2xi64> to !tt.ptr<i64>
  tt.store %sig_ptr, %c0_i64 : !tt.ptr<i64>
  xtile.return
}

// -----

func.func @unlowered_xtile_op_fails(%arg0: memref<16xf32>) -> memref<16xi32> {
  // expected-error@+1 {{'xtile.memref_bitcast' op unlowered xtile op}}
  %0 = xtile.memref_bitcast %arg0 : memref<16xf32> -> memref<16xi32>
  return %0 : memref<16xi32>
}

// -----

// expected-error@+1 {{'xtile.entry_func' op unlegalized i1 storage; run xtile-legalize-i1-storage first}}
xtile.entry_func @unlegalized_i1_entry_arg_fails(%input: memref<32xi1>, %tile_id: index) {
  xtile.return
}

// -----

func.func @unlegalized_i1_select_buffer_fails(%src: memref<2xi64>, %replica_id: index) -> memref<128xi1> {
  // expected-error@+1 {{'xtile.select_buffer' op unlegalized i1 storage; run xtile-legalize-i1-storage first}}
  %0 = xtile.select_buffer %src[%replica_id] : memref<2xi64> -> memref<128xi1>
  return %0 : memref<128xi1>
}

// -----

func.func @unlegalized_i1_extract_fails(%input: memref<32xi1>, %off: index) -> tensor<4xi1> {
  // expected-error@+1 {{'xtile.extract' op unlegalized i1 storage; run xtile-legalize-i1-storage first}}
  %tile = xtile.extract %input[%off][4][1] : memref<32xi1> -> tensor<4xi1>
  return %tile : tensor<4xi1>
}

// -----

func.func @unlegalized_i1_insert_fails(%output: memref<32xi1>, %off: index, %tile: tensor<4xi1>) {
  // expected-error@+1 {{'xtile.insert' op unlegalized i1 storage; run xtile-legalize-i1-storage first}}
  xtile.insert %tile into %output[%off][4][1] : tensor<4xi1> -> memref<32xi1>
  return
}

// -----

func.func @unlegalized_i1_gather_fails(
    %input: memref<32xi1>, %off: index) -> tensor<4x4xi1> {
  // expected-error@+1 {{'xtile.gather' op unlegalized i1 storage; run xtile-legalize-i1-storage first}}
  %tile = xtile.gather %input[%off : index] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [1]
  > : memref<32xi1> -> tensor<4x4xi1>
  return %tile : tensor<4x4xi1>
}

// -----

func.func @unlegalized_i1_scatter_fails(
    %val: tensor<4x1xi1>, %dst: memref<16xi1>, %idx: tensor<4xi32>) {
  // expected-error@+1 {{'xtile.scatter' op unlegalized i1 storage; run xtile-legalize-i1-storage first}}
  xtile.scatter %val into %dst[%idx : tensor<4xi32>]
    : tensor<4x1xi1> -> memref<16xi1>
  return
}

// -----

xtile.entry_func @negative_constant_offset(
    %input: memref<25xf32, #nvvm.memory_space<global>>,
    %output: memref<25xf32, #nvvm.memory_space<global>>,
    %tile_id: index) {
  %c_neg7 = arith.constant -7 : index
  %tile = xtile.extract %input[%c_neg7][32][1] : memref<25xf32, #nvvm.memory_space<global>> -> tensor<32xf32>
  xtile.insert %tile into %output[%c_neg7][32][1] : tensor<32xf32> -> memref<25xf32, #nvvm.memory_space<global>>
  xtile.return
}

// CHECK-LABEL: func.func @negative_constant_offset(
// CHECK-SAME:    %[[ARG0:.*]]: !tt.ptr<f32>, %[[ARG1:.*]]: !tt.ptr<f32>) {
// CHECK:         %[[NEG7:.*]] = arith.constant -7 : index
// CHECK:         %[[TILE:.*]] = triton_xla.extract from %[[ARG0]]
// CHECK-SAME:      as memref<25xf32, #xtile.layout<[0]>> [%[[NEG7]]] [32] [1] : tensor<32xf32>
// CHECK:         triton_xla.insert %[[TILE]] into %[[ARG1]]
// CHECK-SAME:      as memref<25xf32, #xtile.layout<[0]>> [%[[NEG7]]] [32] [1] : tensor<32xf32>
// CHECK:         return
// CHECK:       }

// -----

!memref_type = memref<32xf64, #nvvm.memory_space<global>>
// CHECK-LABEL: func.func @kernel_epoch_lowers_to_plain_counter_load(
// CHECK-SAME: %[[INPUT:.*]]: !tt.ptr<f64>, %{{.*}}: !tt.ptr<f64>, %[[SIG:.*]]: !tt.ptr<i64>, %[[RANK:.*]]: i32) {
xtile.entry_func @kernel_epoch_lowers_to_plain_counter_load(
    %input: !memref_type,
    %output: !memref_type,
    %signal_buffers: memref<2xi64>,
    %rank: index,
    %tile_id: index) attributes {has_rank, has_signal_buffer} {
  // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[C1:.*]] = arith.constant 1 : i32
  // CHECK-DAG: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK-DAG: %[[PID:.*]] = tt.get_program_id x : i32
  // CHECK: %[[TABLE_SLOT:.*]] = tt.addptr %[[SIG]], %[[RANK]] : !tt.ptr<i64>, i32
  // CHECK: %[[LOCAL_ADDR:.*]] = tt.load %[[TABLE_SLOT]] : !tt.ptr<i64>
  // CHECK: %[[LOCAL_PTR:.*]] = tt.int_to_ptr %[[LOCAL_ADDR]] : i64 -> !tt.ptr<i32>
  // CHECK: %[[NUM_BLOCKS:.*]] = tt.get_num_programs x : i32
  // CHECK: %[[MUL:.*]] = arith.muli %[[NUM_BLOCKS]], %[[C2]] : i32
  // CHECK: %[[IDX:.*]] = arith.addi %[[MUL]], %[[PID]] : i32
  // CHECK: %[[COUNTER_PTR:.*]] = tt.addptr %[[LOCAL_PTR]], %[[IDX]] : !tt.ptr<i32>, i32
  // CHECK-NOT: isVolatile
  // CHECK: %[[COUNTER:.*]] = tt.load %[[COUNTER_PTR]] : !tt.ptr<i32>
  // CHECK: ttg.barrier global_read
  // CHECK: %[[TID:.*]] = triton_xla.get_tid : () -> i32
  // CHECK: %[[IS_TID0:.*]] = arith.cmpi eq, %[[TID]], %[[C0]] : i32
  // CHECK: %[[EPOCH_I32:.*]] = arith.addi %[[COUNTER]], %[[C1]] : i32
  // CHECK: scf.if %[[IS_TID0]] {
  // CHECK:   triton_xla.atomic_write gpu, relaxed, %[[COUNTER_PTR]], %[[EPOCH_I32]] : (!tt.ptr<i32>, i32) -> ()
  // CHECK: }
  // CHECK: %[[EPOCH:.*]] = arith.index_cast %[[EPOCH_I32]] : i32 to index
  %epoch = xtile.kernel_epoch %signal_buffers, %rank, %tile_id : memref<2xi64>
  // CHECK: triton_xla.extract from %[[INPUT]] as memref<32xf64, #xtile.layout<[0]>> [%[[EPOCH]]] [1] [1] : tensor<1xf64>
  %tile = xtile.extract %input[%epoch][1][1] : !memref_type -> tensor<1xf64>
  xtile.insert %tile into %output[%tile_id][1][1] : tensor<1xf64> -> !memref_type
  xtile.return
}

// -----

xtile.entry_func @kernel_epoch_read_barrier_slot_without_barriers(
    %signal_buffers: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  // expected-error@+2 {{read_barrier_slot requires at least one barrier}}
  // expected-error@+1 {{unlowered xtile op}}
  %epoch = xtile.kernel_epoch %signal_buffers, %rank, %tile_id <read_barrier_slot> : memref<2xi64>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @barrier_symmetric_and_producer(
// CHECK-SAME:    %[[SIG:[^:]+]]: !tt.ptr<i64>, %[[RANK:[^:]+]]: i32) {
xtile.entry_func @barrier_symmetric_and_producer(
    %signal_buffers: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  // CHECK-DAG:  %[[C1:.*]] = arith.constant 1 : i32
  // CHECK-DAG:  %[[C2:.*]] = arith.constant 2 : i32
  // CHECK-DAG:  %[[C3:.*]] = arith.constant 3 : i32
  // CHECK-DAG:  %[[PID:.*]] = tt.get_program_id x : i32
  // Example (2 GPUs, 3 barrier slots): block pid loads local[pid * 2 + rank],
  // divides by 3, and adds 1, with no barrier or write.
  // CHECK:      %[[BASE:.*]] = arith.muli %[[PID]], %[[C2]] : i32
  // CHECK:      %[[IDX:.*]] = arith.addi %[[BASE]], %[[RANK]] : i32
  // CHECK:      %[[SLOT_PTR:.*]] = tt.addptr %{{[^ ]+}}, %[[IDX]] : !tt.ptr<i32>, i32
  // CHECK-NOT:  isVolatile
  // CHECK:      %[[LAST:.*]] = tt.load %[[SLOT_PTR]] : !tt.ptr<i32>
  // CHECK-NOT:  ttg.barrier global_read
  // CHECK:      %[[DIV:.*]] = arith.divui %[[LAST]], %[[C3]] : i32
  // CHECK:      %[[EPOCH:.*]] = arith.addi %[[DIV]], %[[C1]] : i32
  // CHECK-NOT:  ttg.barrier global_read
  // CHECK-NOT:  triton_xla.atomic_write
  // The highest barrier_index is 2, so each launch uses 3 signal values.
  // CHECK:      %[[SIGNAL0:.*]] = arith.muli %[[EPOCH]], %[[C3]] : i32
  // CHECK-NEXT: ttg.barrier local|global_read|global_write
  // CHECK-NEXT: triton_xla.block_barrier %[[SIG]], %[[RANK]], %[[SIGNAL0]] <world_size = 2> : (!tt.ptr<i64>, i32, i32) -> ()
  // CHECK:      %[[SCALED:.*]] = arith.muli %[[EPOCH]], %[[C3]] : i32
  // CHECK-NEXT: %[[SIGNAL2:.*]] = arith.addi %[[SCALED]], %[[C2]] : i32
  // CHECK:      %[[SLOT:.*]] = arith.index_cast %{{.*}} : index to i32
  // CHECK-NEXT: ttg.barrier local|global_read|global_write
  // CHECK-NEXT: triton_xla.block_barrier %[[SIG]], %[[RANK]], %[[SIGNAL2]], %[[SLOT]] <world_size = 2, signal_stride = 4, barrier_mode = producer_symmetric> : (!tt.ptr<i64>, i32, i32, i32) -> ()
  // CHECK-NOT:  xtile.barrier
  %c4 = arith.constant 4 : index
  %epoch = xtile.kernel_epoch %signal_buffers, %rank, %tile_id <read_barrier_slot> : memref<2xi64>
  xtile.barrier %signal_buffers, %rank, %epoch <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64>
  %slot = arith.divui %tile_id, %c4 : index
  xtile.barrier %signal_buffers, %rank, %epoch, %slot <barrier_mode = producer_symmetric, signal_stride = 4, barrier_index = 2> : memref<2xi64>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @barrier_pairwise_single(
// CHECK-SAME:    %[[SIG:[^:]+]]: !tt.ptr<i64>, %[[RANK:[^:]+]]: i32) {
xtile.entry_func @barrier_pairwise_single(
    %signal_buffers: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  // Example (1 barrier): adds 1 to the loaded slot with no divide, barrier,
  // or write.
  // CHECK-DAG:  %[[C1:.*]] = arith.constant 1 : i32
  // CHECK-DAG:  %[[C2:.*]] = arith.constant 2 : i32
  // CHECK-DAG:  %[[PID:.*]] = tt.get_program_id x : i32
  // CHECK:      %[[BASE:.*]] = arith.muli %[[PID]], %[[C2]] : i32
  // CHECK:      %[[IDX:.*]] = arith.addi %[[BASE]], %[[RANK]] : i32
  // CHECK:      %[[SLOT_PTR:.*]] = tt.addptr %{{[^ ]+}}, %[[IDX]] : !tt.ptr<i32>, i32
  // CHECK:      %[[LAST:.*]] = tt.load %[[SLOT_PTR]] : !tt.ptr<i32>
  // CHECK-NOT:  ttg.barrier global_read
  // CHECK-NOT:  arith.divui
  // CHECK:      %[[EPOCH:.*]] = arith.addi %[[LAST]], %[[C1]] : i32
  // CHECK-NOT:  ttg.barrier global_read
  // CHECK-NOT:  triton_xla.atomic_write
  // CHECK:      ttg.barrier local|global_read|global_write
  // CHECK-NEXT: triton_xla.block_barrier %[[SIG]], %[[RANK]], %{{.*}}, %{{.*}} <world_size = 2, signal_stride = 4, barrier_mode = pairwise_symmetric> : (!tt.ptr<i64>, i32, i32, i32) -> ()
  %epoch = xtile.kernel_epoch %signal_buffers, %rank, %tile_id <read_barrier_slot> : memref<2xi64>
  xtile.barrier %signal_buffers, %rank, %epoch, %tile_id <barrier_mode = pairwise_symmetric, signal_stride = 4, barrier_index = 0> : memref<2xi64>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @barrier_consumer(
// CHECK-SAME:    %[[SIG:[^:]+]]: !tt.ptr<i64>, %[[RANK:[^:]+]]: i32) {
xtile.entry_func @barrier_consumer(
    %signal_buffers: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  // Without read_barrier_slot: uses the tail counter with a barrier and write.
  // CHECK:      tt.get_num_programs x : i32
  // CHECK:      tt.load %{{[^ ]+}} : !tt.ptr<i32>
  // CHECK:      ttg.barrier global_read
  // CHECK:      scf.if %{{.*}} {
  // CHECK:        triton_xla.atomic_write gpu, relaxed, %{{.*}}, %{{.*}} : (!tt.ptr<i32>, i32) -> ()
  // CHECK:      }
  // CHECK:      ttg.barrier local|global_read|global_write
  // CHECK-NEXT: triton_xla.block_barrier %[[SIG]], %[[RANK]], %{{.*}}, %{{.*}} <world_size = 2, signal_stride = 4, barrier_mode = consumer_symmetric> : (!tt.ptr<i64>, i32, i32, i32) -> ()
  %epoch = xtile.kernel_epoch %signal_buffers, %rank, %tile_id : memref<2xi64>
  xtile.barrier %signal_buffers, %rank, %epoch, %tile_id <barrier_mode = consumer_symmetric, signal_stride = 4, barrier_index = 0> : memref<2xi64>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @barrier_mixed_with_consumer(
// CHECK-SAME:    %[[SIG:[^:]+]]: !tt.ptr<i64>, %[[RANK:[^:]+]]: i32) {
xtile.entry_func @barrier_mixed_with_consumer(
    %signal_buffers: memref<2xi64>, %rank: index, %tile_id: index)
    attributes {has_rank, has_signal_buffer} {
  // Consumer-symmetric barrier lets peers overwrite this block's slot, so
  // read_barrier_slot is off and epoch uses the tail counter.
  // CHECK:      tt.get_num_programs x : i32
  // CHECK:      ttg.barrier global_read
  // CHECK:      triton_xla.atomic_write gpu, relaxed,
  // CHECK:      triton_xla.block_barrier %[[SIG]], %[[RANK]], %{{.*}} <world_size = 2>
  // CHECK:      triton_xla.block_barrier %[[SIG]], %[[RANK]], %{{.*}}, %{{.*}} <world_size = 2, signal_stride = 4, barrier_mode = consumer_symmetric>
  %epoch = xtile.kernel_epoch %signal_buffers, %rank, %tile_id : memref<2xi64>
  xtile.phase <pid_offset = 0, num_pids = 2> {
  ^bb0(%local_pid: index):
    xtile.barrier %signal_buffers, %rank, %epoch <barrier_mode = symmetric, barrier_index = 0> : memref<2xi64>
  }
  xtile.phase <pid_offset = 2, num_pids = 2> {
  ^bb0(%local_pid: index):
    xtile.barrier %signal_buffers, %rank, %epoch, %local_pid <barrier_mode = consumer_symmetric, signal_stride = 4, barrier_index = 0> : memref<2xi64>
  }
  xtile.return
}

// -----


// CHECK-LABEL: @reinterpret_cast_with_and_without_offset
xtile.entry_func @reinterpret_cast_with_and_without_offset(%src: memref<128xf32>, %dst: memref<128xf32>, %offset: index) {
  // CHECK-SAME: (%[[SRC:.*]]: !tt.ptr<f32>, %[[DST:.*]]: !tt.ptr<f32>)
  // CHECK-NOT: memref.reinterpret_cast
  // CHECK: %[[C8:.*]] = arith.constant 8 : i64
  // CHECK: %[[C12:.*]] = arith.constant 12 : i64
  // CHECK: %[[OFF0:.*]] = arith.index_cast %{{.*}} : index to i64
  // CHECK: %[[P0:.*]] = tt.addptr %[[SRC]], %[[OFF0]] : !tt.ptr<f32>, i64
  // CHECK: %[[T0:.*]] = triton_xla.extract from %[[P0]] as memref<64xf32, #xtile.layout<[0]>> [0] [4] [1] : tensor<4xf32>
  // CHECK: triton_xla.insert %[[T0]] into %[[DST]] as memref<64xf32, #xtile.layout<[0]>> [0] [4] [1] : tensor<4xf32>
  // CHECK: %[[P1:.*]] = tt.addptr %[[SRC]], %[[C8]] : !tt.ptr<f32>, i64
  // CHECK: triton_xla.extract from %[[P1]] as memref<64xf32, #xtile.layout<[0]>> [0] [4] [1] : tensor<4xf32>
  // CHECK: %[[P2:.*]] = tt.addptr %[[SRC]], %[[C12]] : !tt.ptr<f32>, i64
  // CHECK: triton_xla.extract from %[[P2]] as memref<4x8xf32, #xtile.layout<[1, 0]>> [0, 0] [4, 4] [1, 1] : tensor<4x4xf32>
  %c0 = arith.constant 0 : index
  %0 = memref.reinterpret_cast %src to offset: [%offset], sizes: [64], strides: [1] : memref<128xf32> to memref<64xf32, strided<[1], offset: ?>>
  %t0 = xtile.extract %0[%c0] [4] [1] : memref<64xf32, strided<[1], offset: ?>> -> tensor<4xf32>
  %1 = memref.reinterpret_cast %dst to offset: [0], sizes: [64], strides: [1] : memref<128xf32> to memref<64xf32, strided<[1], offset: 0>>
  xtile.insert %t0 into %1[%c0] [4] [1] : tensor<4xf32> -> memref<64xf32, strided<[1], offset: 0>>
  %chain = memref.reinterpret_cast %0 to offset: [8], sizes: [64], strides: [1] : memref<64xf32, strided<[1], offset: ?>> to memref<64xf32, strided<[1], offset: 8>>
  %t1 = xtile.extract %chain[%c0] [4] [1] : memref<64xf32, strided<[1], offset: 8>> -> tensor<4xf32>
  %m2d = memref.reinterpret_cast %src to offset: [%offset], sizes: [8, 4], strides: [4, 1] : memref<128xf32> to memref<8x4xf32, strided<[4, 1], offset: ?>>
  %tr = memref.transpose %m2d (d0, d1) -> (d1, d0) : memref<8x4xf32, strided<[4, 1], offset: ?>> to memref<4x8xf32, strided<[1, 4], offset: ?>>
  %chain_tr = memref.reinterpret_cast %tr to offset: [12], sizes: [4, 8], strides: [8, 1] : memref<4x8xf32, strided<[1, 4], offset: ?>> to memref<4x8xf32, strided<[8, 1], offset: 12>>
  %t3 = xtile.extract %chain_tr[%c0, %c0] [4, 4] [1, 1] : memref<4x8xf32, strided<[8, 1], offset: 12>> -> tensor<4x4xf32>
  xtile.return
}

// -----

func.func @unlegalized_i1_reinterpret_cast_fails(%src: memref<128xi1>, %offset: index) -> memref<64xi1, strided<[1], offset: ?>> {
  // expected-error@+1 {{'memref.reinterpret_cast' op unlegalized i1 storage; run xtile-legalize-i1-storage first}}
  %0 = memref.reinterpret_cast %src to offset: [%offset], sizes: [64], strides: [1] : memref<128xi1> to memref<64xi1, strided<[1], offset: ?>>
  return %0 : memref<64xi1, strided<[1], offset: ?>>
}

// -----

// CHECK-LABEL: @reinterpret_cast_dynamic_insert_and_transpose
xtile.entry_func @reinterpret_cast_dynamic_insert_and_transpose(%src: memref<128xf32>, %dst: memref<128xf32>, %offset: index) {
  // CHECK-SAME: (%[[SRC:.*]]: !tt.ptr<f32>, %[[DST:.*]]: !tt.ptr<f32>)
  // CHECK: %[[OFF_S:.*]] = arith.index_cast %{{.*}} : index to i64
  // CHECK: %[[PS:.*]] = tt.addptr %[[SRC]], %[[OFF_S]] : !tt.ptr<f32>, i64
  // CHECK: %[[T:.*]] = triton_xla.extract from %[[PS]] as memref<4x8xf32, #xtile.layout<[0, 1]>> [0, 0] [4, 4] [1, 1] : tensor<4x4xf32>
  // CHECK: %[[OFF_D:.*]] = arith.index_cast %{{.*}} : index to i64
  // CHECK: %[[PD:.*]] = tt.addptr %[[DST]], %[[OFF_D]] : !tt.ptr<f32>, i64
  // CHECK: triton_xla.insert %[[T]] into %[[PD]] as memref<4x8xf32, #xtile.layout<[1, 0]>> [0, 0] [4, 4] [1, 1] : tensor<4x4xf32>
  %c0 = arith.constant 0 : index
  %m2d = memref.reinterpret_cast %src to offset: [%offset], sizes: [8, 4], strides: [4, 1] : memref<128xf32> to memref<8x4xf32, strided<[4, 1], offset: ?>>
  %tr = memref.transpose %m2d (d0, d1) -> (d1, d0) : memref<8x4xf32, strided<[4, 1], offset: ?>> to memref<4x8xf32, strided<[1, 4], offset: ?>>
  %t = xtile.extract %tr[%c0, %c0] [4, 4] [1, 1] : memref<4x8xf32, strided<[1, 4], offset: ?>> -> tensor<4x4xf32>
  %dst_dyn = memref.reinterpret_cast %dst to offset: [%offset], sizes: [4, 8], strides: [8, 1] : memref<128xf32> to memref<4x8xf32, strided<[8, 1], offset: ?>>
  xtile.insert %t into %dst_dyn[%c0, %c0] [4, 4] [1, 1] : tensor<4x4xf32> -> memref<4x8xf32, strided<[8, 1], offset: ?>>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_indirect
xtile.entry_func @gather_indirect(
    %src: memref<64x200xf32>, %idx: memref<4xi32>,
    %dst: memref<4x32x1xf32>, %tile_id: index) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4x32x1xf32>
  // CHECK-DAG: %[[C0:.*]] = arith.constant dense<0> : tensor<4x32x1xi64>
  // CHECK-DAG: %[[C64:.*]] = arith.constant dense<64> : tensor<4x32x1xi64>
  // CHECK-DAG: %[[C200:.*]] = arith.constant dense<200> : tensor<4x32x1xi64>
  // CHECK: tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
  // CHECK: arith.extsi {{.*}} : tensor<32xi32> to tensor<32xi64>
  // CHECK: %[[GE0:.*]] = arith.cmpi sge, {{.*}}, %[[C0]] : tensor<4x32x1xi64>
  // CHECK: %[[LT64:.*]] = arith.cmpi slt, {{.*}}, %[[C64]] : tensor<4x32x1xi64>
  // CHECK: %[[M0:.*]] = arith.andi %[[GE0]], %[[LT64]] : tensor<4x32x1xi1>
  // CHECK: arith.muli {{.*}}, %[[C200]] : tensor<4x32x1xi64>
  // CHECK: arith.extsi {{.*}} : tensor<4xi32> to tensor<4xi64>
  // CHECK: %[[GE1:.*]] = arith.cmpi sge, {{.*}}, %[[C0]] : tensor<4x32x1xi64>
  // CHECK: %[[LT200:.*]] = arith.cmpi slt, {{.*}}, %[[C200]] : tensor<4x32x1xi64>
  // CHECK: %[[M1:.*]] = arith.andi %[[GE1]], %[[LT200]] : tensor<4x32x1xi1>
  // CHECK: %[[MASK:.*]] = arith.andi %[[M0]], %[[M1]] : tensor<4x32x1xi1>
  // CHECK: %[[PTRS:.*]] = tt.addptr {{.*}} : tensor<4x32x1x!tt.ptr<f32>>, tensor<4x32x1xi64>
  // CHECK: tt.load %[[PTRS]], %[[MASK]], %[[ZERO]] : tensor<4x32x1x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  %t = xtile.gather %src[%c0, %t_idx : index, tensor<4xi32>] <
    strides = [1, 1],
    batch_bounds = [4],
    index_batch_dims = [0]
  > : memref<64x200xf32> -> tensor<4x32x1xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0] [4, 32, 1] [1, 1, 1]
    : tensor<4x32x1xf32> -> memref<4x32x1xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_windowed
xtile.entry_func @gather_windowed(
    %src: memref<10x16xf32>, %dst: memref<4x8x4xf32>, %tile_id: index) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4x8x4xf32>
  // CHECK-DAG: %[[BOUND:.*]] = arith.constant dense<3> : tensor<4xi32>
  // CHECK-DAG: %[[MAX:.*]] = arith.constant dense<2> : tensor<4xi32>
  // CHECK: %[[BBOX:.*]] = triton_xla.extract from %{{.*}} as memref<10x16xf32, #xtile.layout<[1, 0]>> [0, 0] [8, 8] [1, 1] : tensor<8x8xf32>
  // CHECK: arith.minsi {{.*}}, %[[MAX]] : tensor<4xi32>
  // CHECK: %[[GATHERED:.*]] = tt.gather %[[BBOX]][%{{.*}}] {axis = 1 : i32} : (tensor<8x8xf32>, tensor<8x16xi32>) -> tensor<8x16xf32>
  // CHECK: %[[UNFLAT:.*]] = tt.reshape %[[GATHERED]] : tensor<8x16xf32> -> tensor<8x4x4xf32>
  // CHECK: %[[TRANS:.*]] = tt.trans %[[UNFLAT]] {order = array<i32: 1, 0, 2>} : tensor<8x4x4xf32> -> tensor<4x8x4xf32>
  // CHECK: arith.cmpi slt, {{.*}}, %[[BOUND]] : tensor<4xi32>
  // CHECK: arith.select %{{.*}}, %[[TRANS]], %[[ZERO]] : tensor<4x8x4xi1>, tensor<4x8x4xf32>
  %c0 = arith.constant 0 : index
  %t = xtile.gather %src[%c0, %c0 : index, index] <
    strides = [1, 1],
    batch_bounds = [3],
    window_dims = [1],
    window_steps = [1]
  > : memref<10x16xf32> -> tensor<4x8x4xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0] [4, 8, 4] [1, 1, 1]
    : tensor<4x8x4xf32> -> memref<4x8x4xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_combined_window_and_index
xtile.entry_func @gather_combined_window_and_index(
    %src: memref<100x64xf32>, %idx: memref<4xi32>,
    %dst: memref<4x4x1x8xf32>, %tile_id: index) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4x4x1x8xf32>
  // CHECK-DAG: %[[C64:.*]] = arith.constant dense<64> : tensor<4x4x1x8xi64>
  // CHECK-DAG: %[[C100:.*]] = arith.constant dense<100> : tensor<4x4x1x8xi64>
  // CHECK-DAG: %[[BOUND:.*]] = arith.constant dense<3> : tensor<4xi32>
  // CHECK: arith.extsi {{.*}} : tensor<4xi32> to tensor<4xi64>
  // CHECK: arith.cmpi slt, {{.*}}, %[[C100]] : tensor<4x4x1x8xi64>
  // CHECK: arith.muli {{.*}}, %[[C64]] : tensor<4x4x1x8xi64>
  // CHECK: arith.cmpi slt, {{.*}}, %[[C64]] : tensor<4x4x1x8xi64>
  // CHECK: arith.cmpi slt, {{.*}}, %[[BOUND]] : tensor<4xi32>
  // CHECK: %[[MASK:.*]] = arith.andi {{.*}} : tensor<4x4x1x8xi1>
  // CHECK: %[[PTRS:.*]] = tt.addptr {{.*}} : tensor<4x4x1x8x!tt.ptr<f32>>, tensor<4x4x1x8xi64>
  // CHECK: tt.load %[[PTRS]], %[[MASK]], %[[ZERO]] : tensor<4x4x1x8x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  %t = xtile.gather %src[%t_idx, %c0 : tensor<4xi32>, index] <
    strides = [1, 1],
    batch_bounds = [3, 4],
    index_batch_dims = [1],
    window_dims = [1],
    window_steps = [1]
  > : memref<100x64xf32> -> tensor<4x4x1x8xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0, %c0] [4, 4, 1, 8] [1, 1, 1, 1]
    : tensor<4x4x1x8xf32> -> memref<4x4x1x8xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_windowed_clamps_padded_index
xtile.entry_func @gather_windowed_clamps_padded_index(
    %src: memref<4x16xf32>, %dst: memref<8x4x4xf32>, %tile_id: index) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<8x4x4xf32>
  // CHECK-DAG: %[[BOUND:.*]] = arith.constant dense<5> : tensor<8xi32>
  // CHECK-DAG: %[[MAX:.*]] = arith.constant dense<4> : tensor<8xi32>
  // CHECK: triton_xla.extract
  // CHECK-SAME: tensor<4x16xf32>
  // CHECK: arith.minsi {{.*}}, %[[MAX]] : tensor<8xi32>
  // CHECK: arith.muli {{.*}} : tensor<8xi32>
  // CHECK: tt.gather
  // CHECK: arith.cmpi slt, {{.*}}, %[[BOUND]] : tensor<8xi32>
  // CHECK: arith.select {{.*}}, %[[ZERO]] : tensor<8x4x4xi1>, tensor<8x4x4xf32>
  %c0 = arith.constant 0 : index
  %t = xtile.gather %src[%c0, %c0 : index, index] <
    strides = [1, 1],
    batch_bounds = [5],
    window_dims = [1],
    window_steps = [2]
  > : memref<4x16xf32> -> tensor<8x4x4xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0] [8, 4, 4] [1, 1, 1]
    : tensor<8x4x4xf32> -> memref<8x4x4xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_windowed_negative_step_fallback
xtile.entry_func @gather_windowed_negative_step_fallback(
    %src: memref<16xf32>, %dst: memref<4x4xf32>, %tile_id: index) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4x4xf32>
  // CHECK-DAG: %[[NEG1:.*]] = arith.constant dense<-1> : tensor<4xi64>
  // CHECK-DAG: %[[C16:.*]] = arith.constant dense<16> : tensor<4x4xi64>
  // CHECK-DAG: %[[BOUND:.*]] = arith.constant dense<3> : tensor<4xi32>
  // CHECK-NOT: tt.gather
  // CHECK: arith.muli {{.*}}, %[[NEG1]] : tensor<4xi64>
  // CHECK: arith.cmpi slt, {{.*}}, %[[C16]] : tensor<4x4xi64>
  // CHECK: arith.cmpi slt, {{.*}}, %[[BOUND]] : tensor<4xi32>
  // CHECK: %[[MASK:.*]] = arith.andi {{.*}} : tensor<4x4xi1>
  // CHECK: %[[PTRS:.*]] = tt.addptr {{.*}} : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi64>
  // CHECK: tt.load %[[PTRS]], %[[MASK]], %[[ZERO]] : tensor<4x4x!tt.ptr<f32>>
  %c3 = arith.constant 3 : index
  %t = xtile.gather %src[%c3 : index] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [-1]
  > : memref<16xf32> -> tensor<4x4xf32>
  xtile.insert %t into %dst[%c3, %c3] [4, 4] [1, 1]
    : tensor<4x4xf32> -> memref<4x4xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_windowed_zero_stride_fallback
xtile.entry_func @gather_windowed_zero_stride_fallback(
    %src: memref<8x16xf32>, %dst: memref<4x4x4xf32>, %tile_id: index) {
  // CHECK-NOT: tt.gather
  // CHECK: tt.addptr
  // CHECK: tt.load {{.*}} : tensor<4x4x4x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %t = xtile.gather %src[%c0, %c0 : index, index] <
    strides = [0, 1],
    batch_bounds = [3],
    window_dims = [1],
    window_steps = [1]
  > : memref<8x16xf32> -> tensor<4x4x4xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0] [4, 4, 4] [1, 1, 1]
    : tensor<4x4x4xf32> -> memref<4x4x4xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_windowed_large_intermediate_fallback
xtile.entry_func @gather_windowed_large_intermediate_fallback(
    %src: memref<1024x128xf32>, %dst: memref<128x4x256x4xf32>,
    %tile_id: index) {
  // CHECK-NOT: tt.gather
  // CHECK: tt.addptr
  // CHECK: tt.load {{.*}} : tensor<128x4x256x4x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %t = xtile.gather %src[%c0, %c0 : index, index] <
    strides = [1, 1],
    batch_bounds = [128, 4],
    window_dims = [0, 1],
    window_steps = [1, 16]
  > : memref<1024x128xf32> -> tensor<128x4x256x4xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0, %c0] [128, 4, 256, 4] [1, 1, 1, 1]
    : tensor<128x4x256x4xf32> -> memref<128x4x256x4xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_mixed_width_col_major_multi_offset
xtile.entry_func @gather_mixed_width_col_major_multi_offset(
    %src: memref<16x32xf32, #xtile.layout<[0, 1]>>,
    %idx0: memref<4xi32>, %idx1: memref<8xi64>,
    %dst: memref<4x8x1x1xf32>, %tile_id: index) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4x8x1x1xf32>
  // CHECK-DAG: %[[C16:.*]] = arith.constant dense<16> : tensor<4x8x1x1xi64>
  // CHECK-DAG: %[[C32:.*]] = arith.constant dense<32> : tensor<4x8x1x1xi64>
  // CHECK: arith.extsi {{.*}} : tensor<4xi32> to tensor<4xi64>
  // CHECK: arith.cmpi slt, {{.*}}, %[[C16]] : tensor<4x8x1x1xi64>
  // CHECK: arith.cmpi slt, {{.*}}, %[[C32]] : tensor<4x8x1x1xi64>
  // CHECK: arith.muli {{.*}}, %[[C16]] : tensor<4x8x1x1xi64>
  // CHECK: %[[PTRS:.*]] = tt.addptr {{.*}} : tensor<4x8x1x1x!tt.ptr<f32>>, tensor<4x8x1x1xi64>
  // CHECK: tt.load %[[PTRS]], %{{.*}}, %[[ZERO]] : tensor<4x8x1x1x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %t0 = xtile.extract %idx0[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  %t1 = xtile.extract %idx1[%c0] [8] [1] : memref<8xi64> -> tensor<8xi64>
  %t = xtile.gather %src[%t0, %t1 : tensor<4xi32>, tensor<8xi64>] <
    strides = [1, 1],
    batch_bounds = [4, 8],
    index_batch_dims = [0, 1]
  > : memref<16x32xf32, #xtile.layout<[0, 1]>> -> tensor<4x8x1x1xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0, %c0] [4, 8, 1, 1] [1, 1, 1, 1]
    : tensor<4x8x1x1xf32> -> memref<4x8x1x1xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_windowed_2d_strided
xtile.entry_func @gather_windowed_2d_strided(
    %src: memref<64x64xf32>, %dst: memref<4x4x4x4xf32>, %tile_id: index) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4x4x4x4xf32>
  // CHECK-DAG: %[[BOUND:.*]] = arith.constant dense<3> : tensor<4xi32>
  // CHECK: %[[BBOX:.*]] = triton_xla.extract from %{{.*}} as memref<64x64xf32, #xtile.layout<[1, 0]>> [0, 0] [16, 16] [2, 2] : tensor<16x16xf32>
  // CHECK: %[[G0:.*]] = tt.gather %[[BBOX]][%{{.*}}] {axis = 0 : i32} : (tensor<16x16xf32>, tensor<16x16xi32>) -> tensor<16x16xf32>
  // CHECK: %[[G1:.*]] = tt.gather %[[G0]][%{{.*}}] {axis = 1 : i32} : (tensor<16x16xf32>, tensor<16x16xi32>) -> tensor<16x16xf32>
  // CHECK: %[[UNFLAT:.*]] = tt.reshape %[[G1]] : tensor<16x16xf32> -> tensor<4x4x4x4xf32>
  // CHECK: %[[TRANS:.*]] = tt.trans %[[UNFLAT]] {order = array<i32: 2, 0, 1, 3>} : tensor<4x4x4x4xf32> -> tensor<4x4x4x4xf32>
  // CHECK: arith.cmpi slt, {{.*}}, %[[BOUND]] : tensor<4xi32>
  // CHECK: arith.select %{{.*}}, %[[TRANS]], %[[ZERO]] : tensor<4x4x4x4xi1>, tensor<4x4x4x4xf32>
  %c0 = arith.constant 0 : index
  %t = xtile.gather %src[%c0, %c0 : index, index] <
    strides = [2, 4],
    batch_bounds = [3, 4],
    window_dims = [1, 0],
    window_steps = [2, 4]
  > : memref<64x64xf32> -> tensor<4x4x4x4xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0, %c0] [4, 4, 4, 4] [1, 1, 1, 1]
    : tensor<4x4x4x4xf32> -> memref<4x4x4x4xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_windowed_duplicate_dim_fallback
xtile.entry_func @gather_windowed_duplicate_dim_fallback(
    %src: memref<32xf32>, %dst: memref<2x4x4xf32>, %tile_id: index) {
  // CHECK-NOT: tt.gather
  // CHECK: tt.addptr {{.*}} : tensor<2x4x4x!tt.ptr<f32>>, tensor<2x4x4xi64>
  // CHECK: tt.load {{.*}} : tensor<2x4x4x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %t = xtile.gather %src[%c0 : index] <
    strides = [1],
    batch_bounds = [2, 4],
    window_dims = [0, 0],
    window_steps = [4, 1]
  > : memref<32xf32> -> tensor<2x4x4xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0] [2, 4, 4] [1, 1, 1]
    : tensor<2x4x4xf32> -> memref<2x4x4xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @gather_windowed_large_bbox_fallback
xtile.entry_func @gather_windowed_large_bbox_fallback(
    %src: memref<65536x8xf32>, %dst: memref<4x4096x8xf32>, %tile_id: index) {
  // CHECK-NOT: tt.gather
  // CHECK: tt.addptr {{.*}} : tensor<4x4096x8x!tt.ptr<f32>>, tensor<4x4096x8xi64>
  // CHECK: tt.load {{.*}} : tensor<4x4096x8x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %t = xtile.gather %src[%c0, %c0 : index, index] <
    strides = [1, 1],
    batch_bounds = [4],
    window_dims = [0],
    window_steps = [2048]
  > : memref<65536x8xf32> -> tensor<4x4096x8xf32>
  xtile.insert %t into %dst[%c0, %c0, %c0] [4, 4096, 8] [1, 1, 1]
    : tensor<4x4096x8xf32> -> memref<4x4096x8xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_unique_overwrite
xtile.entry_func @scatter_unique_overwrite(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-NOT: dense<true>
  // CHECK-DAG: %[[C64:.*]] = arith.constant dense<64> : tensor<4xi32>
  // CHECK-DAG: %[[C200:.*]] = arith.constant dense<200> : tensor<4xi32>
  // CHECK-NOT: arith.cmpi sge
  // CHECK-NOT: arith.cmpi slt
  // CHECK: arith.muli {{.*}}, %[[C64]] : tensor<4xi32>
  // CHECK: %[[M_1D:.*]] = arith.cmpi ult, {{.*}}, %[[C200]] : tensor<4xi32>
  // CHECK: %[[M_E1:.*]] = tt.expand_dims %[[M_1D]] {axis = 1 : i32}
  // CHECK: %[[M_E2:.*]] = tt.expand_dims %[[M_E1]] {axis = 2 : i32}
  // CHECK: %[[M_3D:.*]] = tt.broadcast %[[M_E2]]
  // CHECK-NOT: arith.cmpi sge
  // CHECK-NOT: arith.cmpi slt
  // CHECK-NOT: dense<true>
  // CHECK-NOT: tt.atomic_store
  // CHECK-NOT: tt.atomic_rmw
  // CHECK: tt.store %{{[^,]+}}, %{{[^,]+}}, %[[M_3D]]
  // CHECK-SAME: : tensor<4x1x32x!tt.ptr<f32>>
  // CHECK-NOT: tt.atomic_store
  // CHECK-NOT: tt.atomic_rmw
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_non_unique_overwrite
xtile.entry_func @scatter_non_unique_overwrite(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK: tt.atomic_store relaxed, gpu,
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = false> : tensor<4x1x32xf32> -> memref<200x64xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_unique_combiner
xtile.entry_func @scatter_unique_combiner(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-NOT: tt.atomic_rmw
  // CHECK: %[[LOADED:.*]] = tt.load {{.*}} : tensor<4x1x32x!tt.ptr<f32>>
  // CHECK: %[[SUM:.*]] = arith.addf %[[LOADED]], {{.*}} : tensor<4x1x32xf32>
  // CHECK: tt.store {{.*}}, %[[SUM]], {{.*}} : tensor<4x1x32x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: tensor<f32>, %upd: tensor<f32>):
    %e0 = tensor.extract %cur[] : tensor<f32>
    %e1 = tensor.extract %upd[] : tensor<f32>
    %sum = arith.addf %e0, %e1 : f32
    %res = tensor.from_elements %sum : tensor<f32>
    xtile.yield %res : tensor<f32>
  }
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_non_unique_combiner
xtile.entry_func @scatter_non_unique_combiner(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK: tt.atomic_rmw fadd, relaxed, gpu,
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = false> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: tensor<f32>, %upd: tensor<f32>):
    %e0 = tensor.extract %cur[] : tensor<f32>
    %e1 = tensor.extract %upd[] : tensor<f32>
    %sum = arith.addf %e0, %e1 : f32
    %res = tensor.from_elements %sum : tensor<f32>
    xtile.yield %res : tensor<f32>
  }
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_masked_dynamic_offset
xtile.entry_func @scatter_masked_dynamic_offset(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-DAG: %[[C2:.*]] = arith.constant dense<2> : tensor<4xi32>
  // CHECK-DAG: %[[C200:.*]] = arith.constant dense<200> : tensor<4xi32>
  // CHECK-DAG: %[[C64:.*]] = arith.constant dense<64> : tensor<32xi32>
  // CHECK-DAG: %[[M_IN:.*]] = arith.cmpi ult, {{.*}}, %[[C2]] : tensor<4xi32>
  // CHECK-DAG: %[[M_IDX:.*]] = arith.cmpi ult, {{.*}}, %[[C200]] : tensor<4xi32>
  // CHECK-DAG: %[[M_SGE:.*]] = arith.cmpi sge, {{.*}} : i64
  // CHECK-DAG: %[[M_SLT:.*]] = arith.cmpi slt, {{.*}} : i64
  // CHECK-DAG: %[[M_COL:.*]] = arith.cmpi ult, {{.*}}, %[[C64]] : tensor<32xi32>
  // CHECK-DAG: %[[M_COL_E0:.*]] = tt.expand_dims %[[M_COL]] {axis = 0 : i32}
  // CHECK-DAG: %[[M_COL_E1:.*]] = tt.expand_dims %[[M_COL_E0]] {axis = 1 : i32}
  // CHECK-DAG: %[[M_COL_3D:.*]] = tt.broadcast %[[M_COL_E1]]
  // CHECK-DAG: %[[M_ROW:.*]] = arith.andi %[[M_IN]], %[[M_IDX]] : tensor<4xi1>
  // CHECK-DAG: %[[M_ROW_E1:.*]] = tt.expand_dims %[[M_ROW]] {axis = 1 : i32}
  // CHECK-DAG: %[[M_ROW_E2:.*]] = tt.expand_dims %[[M_ROW_E1]] {axis = 2 : i32}
  // CHECK-DAG: %[[M_ROW_3D:.*]] = tt.broadcast %[[M_ROW_E2]]
  // CHECK-DAG: %[[M_SCALAR:.*]] = arith.andi %[[M_SGE]], %[[M_SLT]] : i1
  // CHECK-DAG: %[[M_SCALAR_3D:.*]] = tt.splat %[[M_SCALAR]] : i1 -> tensor<4x1x32xi1>
  // CHECK-NOT: tt.addptr
  // CHECK: %[[M_01:.*]] = arith.andi %[[M_COL_3D]], %[[M_ROW_3D]]
  // CHECK: %[[M_ALL:.*]] = arith.andi %[[M_01]], %[[M_SCALAR_3D]]
  // CHECK: tt.addptr {{.*}} : tensor<4x1x32x!tt.ptr<f32>>, tensor<4x1x32xi32>
  // CHECK-NOT: tt.addptr
  // CHECK: tt.store %{{[^,]+}}, %{{[^,]+}}, %[[M_ALL]]
  // CHECK-SAME: : tensor<4x1x32x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %c2 = arith.constant dense<2> : tensor<4xi32>
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  %mask = arith.cmpi ult, %t_idx, %c2 : tensor<4xi32>
  xtile.scatter %t_val into %dst[%t_idx, %tile_id : tensor<4xi32>, index]
    mask %mask : tensor<4xi1> <unique = true>
    : tensor<4x1x32xf32> -> memref<200x64xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_static_in_bounds_no_mask
xtile.entry_func @scatter_static_in_bounds_no_mask(
    %val: memref<4x1x32xf32>, %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-NOT: arith.cmpi
  // CHECK: tt.store %{{[^,]+}}, %{{[^,]+}} : tensor<4x1x32x!tt.ptr<f32>>
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  xtile.scatter %t_val into %dst[%c0, %c0 : index, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32>
  xtile.return
}

// -----

xtile.entry_func @scatter_non_unique_float_max_rejected(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  // expected-error@+1 {{unlowered xtile op}}
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = false> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: f32, %upd: f32):
    %m = arith.maximumf %cur, %upd : f32
    xtile.yield %m : f32
  }
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_large_dynamic_index_offset
xtile.entry_func @scatter_large_dynamic_index_offset(
    %val: memref<4x1x32xf32>, %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-DAG: %[[C200:.*]] = arith.constant 200 : i64
  // CHECK-DAG: %[[CM31:.*]] = arith.constant -31 : i64
  // CHECK-DAG: %[[C64:.*]] = arith.constant 64 : i64
  // CHECK-DAG: %[[OFF0_I64:.*]] = arith.index_cast {{.*}} : index to i64
  // CHECK-DAG: arith.cmpi ult, %[[OFF0_I64]], %[[C200]] : i64
  // CHECK-DAG: arith.cmpi sge, {{.*}}, %[[CM31]] : i64
  // CHECK-DAG: arith.cmpi slt, {{.*}}, %[[C64]] : i64
  // CHECK-DAG: arith.trunci {{.*}} : i64 to i32
  // CHECK: tt.addptr {{.*}} : tensor<4x1x32x!tt.ptr<f32>>, tensor<4x1x32xi32>
  // CHECK: tt.store
  %c0 = arith.constant 0 : index
  %c_wrap = arith.constant 4294967296 : index
  %off0 = arith.addi %tile_id, %c_wrap : index
  %off1 = arith.addi %off0, %c_wrap : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  xtile.scatter %t_val into %dst[%off0, %off1 : index, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_neg_scalar_offset_i32_wrap
xtile.entry_func @scatter_neg_scalar_offset_i32_wrap(
    %val: memref<1x256x1xf32>,
    %dst: memref<200x10737418xf32>, %tile_id: index) {
  // CHECK-DAG: %[[NEG:.*]] = arith.constant dense<-1073741800>
  // CHECK-SAME: : tensor<1x256x1xi32>
  // CHECK-NOT: tt.addptr
  // CHECK: %[[OFF:.*]] = arith.addi %{{[^,]+}}, %[[NEG]] : tensor<1x256x1xi32>
  // CHECK: %[[BASE:.*]] = tt.splat %{{[^ ]+}} : !tt.ptr<f32>
  // CHECK: tt.addptr %[[BASE]], %[[OFF]] : tensor<1x256x1x!tt.ptr<f32>>,
  // CHECK-SAME: tensor<1x256x1xi32>
  // CHECK-NOT: tt.addptr
  // CHECK: tt.store
  %c0 = arith.constant 0 : index
  %c_neg100 = arith.constant -100 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [1, 256, 1] [1, 1, 1]
    : memref<1x256x1xf32> -> tensor<1x256x1xf32>
  xtile.scatter %t_val into %dst[%c_neg100, %c0 : index, index]
    <unique = true> : tensor<1x256x1xf32> -> memref<200x10737418xf32>
  xtile.return
}

// -----

xtile.entry_func @scatter_non_unique_i8_add_rejected(
    %val: memref<4x1x32xi8>, %idx: memref<4xi32>,
    %dst: memref<200x64xi8>, %tile_id: index) {
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xi8> -> tensor<4x1x32xi8>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  // expected-error@+1 {{unlowered xtile op}}
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = false> : tensor<4x1x32xi8> -> memref<200x64xi8> {
  ^bb0(%cur: i8, %upd: i8):
    %sum = arith.addi %cur, %upd : i8
    xtile.yield %sum : i8
  }
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_unique_captured_and_shlo_const
xtile.entry_func @scatter_unique_captured_and_shlo_const(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-DAG: %[[TWO:.*]] = arith.constant dense<2.000000e+00>
  // CHECK-SAME: : tensor<4x1x32xf32>
  // CHECK-DAG: %[[ONE:.*]] = arith.constant dense<1.000000e+00>
  // CHECK-SAME: : tensor<4x1x32xf32>
  // CHECK: %[[MUL:.*]] = arith.mulf %{{[^,]+}}, %[[TWO]] : tensor<4x1x32xf32>
  // CHECK: %[[ADD:.*]] = arith.addf %[[MUL]], %[[ONE]] : tensor<4x1x32xf32>
  // CHECK: tt.store %{{[^,]+}}, %[[ADD]], %{{[^ ]+}}
  %c0 = arith.constant 0 : index
  %scale = arith.constant 2.0 : f32
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: f32, %upd: f32):
    %c1 = stablehlo.constant dense<1.0> : tensor<f32>
    %c1_s = tensor.extract %c1[] : tensor<f32>
    %scaled = arith.mulf %upd, %scale : f32
    %shifted = arith.addf %scaled, %c1_s : f32
    xtile.yield %shifted : f32
  }
  xtile.return
}

// -----

xtile.entry_func @scatter_unique_nested_region_rejected(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  %c0 = arith.constant 0 : index
  %cond = arith.constant true
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  // expected-error@+1 {{unlowered xtile op}}
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: f32, %upd: f32):
    %r = scf.if %cond -> (f32) {
      scf.yield %cur : f32
    } else {
      scf.yield %upd : f32
    }
    xtile.yield %r : f32
  }
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_large_buffer_uses_i64
xtile.entry_func @scatter_large_buffer_uses_i64(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<65536x65536xf32>, %tile_id: index) {
  // CHECK-DAG: %[[C65536:.*]] = arith.constant dense<65536> : tensor<4xi64>
  // CHECK: %[[IDX_I64:.*]] = arith.extsi %{{[^ ]+}}
  // CHECK-SAME: : tensor<4xi32> to tensor<4xi64>
  // CHECK: arith.muli %[[IDX_I64]], %[[C65536]] : tensor<4xi64>
  // CHECK: arith.cmpi ult, %[[IDX_I64]], %[[C65536]] : tensor<4xi64>
  // CHECK: tt.store
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<65536x65536xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_static_partial_oob_masked
xtile.entry_func @scatter_static_partial_oob_masked(
    %val: memref<4x1x32xf32>, %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-DAG: %[[C48_T:.*]] = arith.constant dense<48> : tensor<32xi32>
  // CHECK-DAG: %[[C64_T:.*]] = arith.constant dense<64> : tensor<32xi32>
  // CHECK-DAG: %[[C48_3D:.*]] = arith.constant dense<48> : tensor<4x1x32xi32>
  // CHECK: %[[COORD:.*]] = arith.addi %{{[^,]+}}, %[[C48_T]] : tensor<32xi32>
  // CHECK: %[[M_1D:.*]] = arith.cmpi ult, %[[COORD]], %[[C64_T]]
  // CHECK: %[[M_E0:.*]] = tt.expand_dims %[[M_1D]] {axis = 0 : i32}
  // CHECK: %[[M_E1:.*]] = tt.expand_dims %[[M_E0]] {axis = 1 : i32}
  // CHECK: %[[M_3D:.*]] = tt.broadcast %[[M_E1]]
  // CHECK: arith.addi %{{[^,]+}}, %[[C48_3D]] : tensor<4x1x32xi32>
  // CHECK: tt.store %{{[^,]+}}, %{{[^,]+}}, %[[M_3D]]
  %c0 = arith.constant 0 : index
  %c48 = arith.constant 48 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  xtile.scatter %t_val into %dst[%c0, %c48 : index, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_static_full_oob_erased
xtile.entry_func @scatter_static_full_oob_erased(
    %val: memref<4x1x32xf32>, %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-NOT: tt.store
  // CHECK-NOT: tt.atomic_store
  // CHECK-NOT: tt.atomic_rmw
  // CHECK: return
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  xtile.scatter %t_val into %dst[%c0, %c64 : index, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_tensor_offset_non_unit_tile
xtile.entry_func @scatter_tensor_offset_non_unit_tile(
    %val: memref<4x8x1xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-DAG: %[[C64:.*]] = arith.constant dense<64> : tensor<8xi32>
  // CHECK-DAG: %[[C200:.*]] = arith.constant dense<200> : tensor<4x8xi32>
  // CHECK: arith.muli %{{[^,]+}}, %[[C64]] : tensor<8xi32>
  // CHECK: %[[COORD:.*]] = arith.addi %{{[^,]+}}, %{{[^ ]+}} : tensor<4x8xi32>
  // CHECK: %[[M_2D:.*]] = arith.cmpi ult, %[[COORD]], %[[C200]]
  // CHECK: %[[M_3D:.*]] = tt.expand_dims %[[M_2D]] {axis = 2 : i32}
  // CHECK: tt.store %{{[^,]+}}, %{{[^,]+}}, %[[M_3D]]
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 8, 1] [1, 1, 1]
    : memref<4x8x1xf32> -> tensor<4x8x1xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x8x1xf32> -> memref<200x64xf32>
  xtile.return
}

// -----

// CHECK-LABEL: func.func @scatter_unique_combiner_with_constant_and_cmp
xtile.entry_func @scatter_unique_combiner_with_constant_and_cmp(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
  // CHECK-SAME: : tensor<4x1x32xf32>
  // CHECK: %[[LOADED:.*]] = tt.load %{{[^,]+}}
  // CHECK: %[[SUM:.*]] = arith.addf %[[LOADED]], %{{[^ ]+}} : tensor<4x1x32xf32>
  // CHECK: %[[COND:.*]] = arith.cmpf ogt, %[[SUM]], %[[ZERO]]
  // CHECK-SAME: : tensor<4x1x32xf32>
  // CHECK: %[[RES:.*]] = arith.select %[[COND]], %[[SUM]], %[[ZERO]]
  // CHECK-SAME: : tensor<4x1x32xi1>, tensor<4x1x32xf32>
  // CHECK: tt.store %{{[^,]+}}, %[[RES]], %{{[^ ]+}}
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: f32, %upd: f32):
    %zero = arith.constant 0.0 : f32
    %sum = arith.addf %cur, %upd : f32
    %cond = arith.cmpf ogt, %sum, %zero : f32
    %res = arith.select %cond, %sum, %zero : f32
    xtile.yield %res : f32
  }
  xtile.return
}

// -----

func.func private @side_effect()

xtile.entry_func @scatter_non_unique_extra_op_rejected(
    %val: memref<4x1x32xf32>, %idx: memref<4xi32>,
    %dst: memref<200x64xf32>, %tile_id: index) {
  %c0 = arith.constant 0 : index
  %t_val = xtile.extract %val[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %t_idx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  // expected-error@+1 {{unlowered xtile op}}
  xtile.scatter %t_val into %dst[%t_idx, %c0 : tensor<4xi32>, index]
    <unique = false> : tensor<4x1x32xf32> -> memref<200x64xf32> {
  ^bb0(%cur: f32, %upd: f32):
    func.call @side_effect() : () -> ()
    %sum = arith.addf %cur, %upd : f32
    xtile.yield %sum : f32
  }
  xtile.return
}

// -----

xtile.entry_func @scatter_variadic_unique_overwrite_shared_layout(
    %v0: memref<4x1x32xf32>, %v1: memref<4x1x32xi32>, %idx: memref<4xi32>,
    %d0: memref<200x64xf32>, %d1: memref<200x64xi32>, %tile_id: index) {
  %c0 = arith.constant 0 : index
  %tv0 = xtile.extract %v0[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %tv1 = xtile.extract %v1[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xi32> -> tensor<4x1x32xi32>
  %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %tv0, %tv1 into %d0, %d1[%tidx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32>, tensor<4x1x32xi32>
    -> memref<200x64xf32>, memref<200x64xi32>
  xtile.return
}
// CHECK-LABEL: func.func @scatter_variadic_unique_overwrite_shared_layout
// CHECK-SAME: %[[V0:[^:]+]]: !tt.ptr<f32>, %[[V1:[^:]+]]: !tt.ptr<i32>,
// CHECK-SAME: %[[IDX:[^:]+]]: !tt.ptr<i32>,
// CHECK-SAME: %[[D0:[^:]+]]: !tt.ptr<f32>, %[[D1:[^:]+]]: !tt.ptr<i32>
// CHECK: %[[OFF:.*]] = arith.addi {{.*}} : tensor<4x1x32xi32>
// CHECK: %[[SPLAT0:.*]] = tt.splat %[[D0]] : !tt.ptr<f32>
// CHECK: %[[P0:.*]] = tt.addptr %[[SPLAT0]], %[[OFF]]
// CHECK: %[[SPLAT1:.*]] = tt.splat %[[D1]] : !tt.ptr<i32>
// CHECK: %[[P1:.*]] = tt.addptr %[[SPLAT1]], %[[OFF]]
// CHECK: tt.store %[[P0]], %{{[^,]+}}, %[[MASK:.*]] :
// CHECK-SAME: tensor<4x1x32x!tt.ptr<f32>>
// CHECK: tt.store %[[P1]], %{{[^,]+}}, %[[MASK]] :
// CHECK-SAME: tensor<4x1x32x!tt.ptr<i32>>

// -----

xtile.entry_func @scatter_variadic_unique_argmax(
    %v0: memref<4x1x32xf32>, %v1: memref<4x1x32xi32>, %idx: memref<4xi32>,
    %d0: memref<200x64xf32>, %d1: memref<200x64xi32>, %tile_id: index) {
  %c0 = arith.constant 0 : index
  %tv0 = xtile.extract %v0[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %tv1 = xtile.extract %v1[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xi32> -> tensor<4x1x32xi32>
  %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %tv0, %tv1 into %d0, %d1[%tidx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32>, tensor<4x1x32xi32>
    -> memref<200x64xf32>, memref<200x64xi32> {
  ^bb0(%c_v: f32, %c_i: i32, %u_v: f32, %u_i: i32):
    %gt = arith.cmpf ogt, %u_v, %c_v : f32
    %bv = arith.select %gt, %u_v, %c_v : f32
    %bi = arith.select %gt, %u_i, %c_i : i32
    xtile.yield %bv, %bi : f32, i32
  }
  xtile.return
}
// CHECK-LABEL: func.func @scatter_variadic_unique_argmax
// CHECK: %[[L0:.*]] = tt.load %[[P0:[^,]+]], %[[MASK:[^,]+]], %{{[^ ]+}}
// CHECK-SAME: : tensor<4x1x32x!tt.ptr<f32>>
// CHECK: %[[L1:.*]] = tt.load %[[P1:[^,]+]], %[[MASK]], %{{[^ ]+}}
// CHECK-SAME: : tensor<4x1x32x!tt.ptr<i32>>
// CHECK: %[[COND:.*]] = arith.cmpf ogt, %[[U0:[^,]+]], %[[L0]]
// CHECK-SAME: : tensor<4x1x32xf32>
// CHECK: %[[R0:.*]] = arith.select %[[COND]], %[[U0]], %[[L0]]
// CHECK-SAME: : tensor<4x1x32xi1>, tensor<4x1x32xf32>
// CHECK: %[[R1:.*]] = arith.select %[[COND]], %{{[^,]+}}, %[[L1]]
// CHECK-SAME: : tensor<4x1x32xi1>, tensor<4x1x32xi32>
// CHECK: tt.store %[[P0]], %[[R0]], %[[MASK]]
// CHECK: tt.store %[[P1]], %[[R1]], %[[MASK]]

// -----

xtile.entry_func @scatter_variadic_unique_mixed_layouts(
    %v0: memref<4x1x32xf32>, %v1: memref<4x1x32xi32>, %idx: memref<4xi32>,
    %d0: memref<200x64xf32, #xtile.layout<[1, 0]>>,
    %d1: memref<200x64xi32, #xtile.layout<[0, 1]>>, %tile_id: index) {
  %c0 = arith.constant 0 : index
  %tv0 = xtile.extract %v0[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %tv1 = xtile.extract %v1[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xi32> -> tensor<4x1x32xi32>
  %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %tv0, %tv1 into %d0, %d1[%tidx, %c0 : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x32xf32>, tensor<4x1x32xi32>
    -> memref<200x64xf32, #xtile.layout<[1, 0]>>,
       memref<200x64xi32, #xtile.layout<[0, 1]>>
  xtile.return
}
// CHECK-LABEL: func.func @scatter_variadic_unique_mixed_layouts
// CHECK-DAG: %[[S64:.*]] = arith.constant dense<64> : tensor<4xi32>
// CHECK-DAG: %[[S200:.*]] = arith.constant dense<200> : tensor<32xi32>
// CHECK: arith.muli %{{[^,]+}}, %[[S64]] : tensor<4xi32>
// CHECK: arith.muli %{{[^,]+}}, %[[S200]] : tensor<32xi32>
// CHECK: tt.store %{{[^,]+}}, %{{[^,]+}}, %[[MASK:.*]] :
// CHECK-SAME: tensor<4x1x32x!tt.ptr<f32>>
// CHECK: tt.store %{{[^,]+}}, %{{[^,]+}}, %[[MASK]] :
// CHECK-SAME: tensor<4x1x32x!tt.ptr<i32>>

// -----

xtile.entry_func @scatter_variadic_non_unique_rejected(
    %v0: memref<4x1x32xf32>, %v1: memref<4x1x32xi32>, %idx: memref<4xi32>,
    %d0: memref<200x64xf32>, %d1: memref<200x64xi32>, %tile_id: index) {
  %c0 = arith.constant 0 : index
  %tv0 = xtile.extract %v0[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xf32> -> tensor<4x1x32xf32>
  %tv1 = xtile.extract %v1[%c0, %c0, %c0] [4, 1, 32] [1, 1, 1]
    : memref<4x1x32xi32> -> tensor<4x1x32xi32>
  %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  // expected-error@+1 {{unlowered xtile op}}
  xtile.scatter %tv0, %tv1 into %d0, %d1[%tidx, %c0 : tensor<4xi32>, index]
    <unique = false> : tensor<4x1x32xf32>, tensor<4x1x32xi32>
    -> memref<200x64xf32>, memref<200x64xi32>
  xtile.return
}
