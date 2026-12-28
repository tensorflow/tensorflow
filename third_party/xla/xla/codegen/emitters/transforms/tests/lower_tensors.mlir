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
// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='cuda_compute_capability {major: 6}'" \
// RUN: | FileCheck %s --check-prefixes=CHECK,CHECK-GPU

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-cpu-lower-tensors="max_atomic_store_bit_width=64 max_atomic_rmw_bit_width=64" \
// RUN: | FileCheck %s --check-prefixes=CHECK,CHECK-CPU

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='cuda_compute_capability {major: 6}'" \
// RUN: | FileCheck %s --check-prefix=CHECK-PASCAL

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='cuda_compute_capability {major: 8}'" \
// RUN: | FileCheck %s --check-prefix=CHECK-AMPERE

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='cuda_compute_capability {major: 9}'" \
// RUN: | FileCheck %s --check-prefix=CHECK-HOPPER

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='rocm_compute_capability {gcn_arch_name: \"gfx908:sramecc+:xnack\"}'" \
// RUN: | FileCheck %s --check-prefix=CHECK-GFX908-MI100

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='rocm_compute_capability {gcn_arch_name: \"gfx942:sramecc+:xnack\"}'" \
// RUN: | FileCheck %s --check-prefix=CHECK-GFX942-MI300

// RUN: emitters_opt %s --allow-unregistered-dialect -split-input-file \
// RUN: -xla-gpu-lower-tensors="gpu_compute_capability='oneapi_compute_capability {architecture: \"xe2hpg\"}'" \
// RUN: | FileCheck %s --check-prefix=CHECK-BMG

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32 : i32>>} {
  func.func private @add(%arg0: f32, %arg1: f32) -> f32 {
    %sum = arith.addf %arg0, %arg1 : f32
    func.return %sum : f32
  }

  func.func private @tensorarg(%arg0: tensor<43xf32> {xla.invariant, xla.slice_index = 0}, %arg1: index) -> f32 {
    %v1 = arith.constant 2.0 : f32
    %v2 = tensor.extract %arg0[%arg1] : tensor<43xf32>
    %sum = func.call @add(%v1, %v2) : (f32, f32) -> f32
    func.return %sum : f32
  }

  func.func @tensorcall(%arg0: tensor<43xf32> {xla.slice_index = 0}, %arg1: index) -> f32 {
    %call = func.call @tensorarg(%arg0, %arg1) : (tensor<43xf32>, index) -> f32
    func.return %call : f32
  }

  func.func @stores(%arg0: tensor<17xf32> {xla.slice_index = 0}, %arg1: tensor<43xf32> {xla.slice_index = 1}) -> tensor<43xf32> {
    %c17 = arith.constant 17 : index
    %c23 = arith.constant 23 : index
    %cst = arith.constant 3.0 : f32
    %out = tensor.insert %cst into %arg1[%c17] : tensor<43xf32>
    %out2 = tensor.insert %cst into %out[%c23] : tensor<43xf32>
    func.return %out2 : tensor<43xf32>
  }
}

// CHECK:        func.func private @add(%{{.*}}: f32, %{{.*}}: f32) -> f32 {
// CHECK-NEXT:     arith.addf
// CHECK-NEXT:     return

// The kernel only reads the buffer, but other kernels may write it, so the
// argument is readonly and its loads are not invariant.
// CHECK:        func.func private @tensorarg(%[[ARG0:.*]]: !llvm.ptr
// CHECK-SAME:        {llvm.readonly, xla.invariant, xla.slice_index = 0 : i64}, %[[ARG1:.*]]: index) -> f32 {
// CHECK-DAG:       %[[C2:.*]] = arith.constant 2.000000e+00
// CHECK-DAG:       %[[IDX:.*]] = arith.index_castui %[[ARG1]] : index to i32
// CHECK-DAG:       %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[IDX]]]
// CHECK-DAG:       %[[V2:.*]] = llvm.load %[[PTR]] : !llvm.ptr -> f32
// CHECK:           %[[RET:.*]] = call @add(%[[C2]], %[[V2]])
// CHECK:           return %[[RET]]

// CHECK:        func.func @tensorcall(%[[ARG0:.*]]: !llvm.ptr
// CHECK-SAME:        {xla.slice_index = 0 : i64}, %[[ARG1:.*]]: index)
// CHECK:           %[[RET:.*]] = call @tensorarg(%[[ARG0]], %[[ARG1]])
// CHECK:           return %[[RET]]

// CHECK:        func.func @stores(
// CHECK-SAME:        %[[ARG0:.*]]: !llvm.ptr {xla.slice_index = 0 : i64},
// CHECK-SAME:        %[[ARG1:.*]]: !llvm.ptr {xla.slice_index = 1 : i64})
// CHECK-NEXT:      %[[CST:.*]] = arith.constant 3.000000e+00 : f32
// CHECK-NEXT:      %[[PTR1:.*]] = llvm.getelementptr inbounds %[[ARG1]][0, 17]
// CHECK-NEXT:      llvm.store %[[CST]], %[[PTR1]]
// CHECK-NEXT:      %[[PTR2:.*]] = llvm.getelementptr inbounds %[[ARG1]][0, 23]
// CHECK-NEXT:      llvm.store %[[CST]], %[[PTR2]]
// CHECK-NEXT:      return

// -----

func.func @store_control_flow( %arg0: tensor<2xf32>, %arg1: index)
    -> tensor<2xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %cst = arith.constant 0.0 : f32
  %cst2 = arith.constant 1.0 : f32

  %for = scf.for %i = %c0 to %c2 step %c1 iter_args(%arg2 = %arg0) -> tensor<2xf32> {
    %new_out = tensor.insert %cst into %arg2[%i] : tensor<2xf32>
    scf.yield %new_out : tensor<2xf32>
  }

  %inbounds = arith.cmpi sle, %arg1, %c1 : index
  %result = scf.if %inbounds -> tensor<2xf32> {
    %if = tensor.insert %cst2 into %for[%arg1] : tensor<2xf32>
    scf.yield %if : tensor<2xf32>
  } else {
    scf.yield %for : tensor<2xf32>
  }
  func.return %result : tensor<2xf32>
}
// CHECK-LABEL:     @store_control_flow(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr, %[[X:.*]]: index) {
// CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:   %[[C2:.*]] = arith.constant 2 : index
// CHECK:       scf.for %[[I:.*]] = %[[C0]] to %[[C2]] step %[[C1]] {
// CHECK:         %[[CAST:.*]] = arith.index_castui %[[I]] : index to i64
// CHECK:         %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[CAST]]]
// CHECK:         llvm.store {{.*}}, %[[PTR]]
// CHECK:       %[[INBOUNDS:.*]] = arith.cmpi
// CHECK:       scf.if %[[INBOUNDS]] {
// CHECK:         llvm.store
// CHECK-NEXT:  }
// CHECK-NEXT:  return

// -----

func.func @large_tensor(%arg0: tensor<8000000000xf32>, %arg1: index) -> f32 {
  %v = tensor.extract %arg0[%arg1] : tensor<8000000000xf32>
  func.return %v : f32
}
// CHECK-LABEL: @large_tensor
// CHECK: arith.index_castui {{.*}} : index to i64

// -----

func.func @extract_from_constant(%arg0: tensor<2xf32>, %arg1: index) -> f32 {
  %cst = arith.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
  %extracted = tensor.extract %arg0[%arg1] : tensor<2xf32>
  %extracted_0 = tensor.extract %cst[%arg1] : tensor<2xf32>
  %0 = arith.addf %extracted, %extracted_0 : f32
  return %0 : f32
}
// CHECK: llvm.mlir.global private constant @global_cst_0(dense<
// CHECK-SAME: [1.000000e+00, 2.000000e+00]> : tensor<2xf32>) {addr_space = 0 : i32} : !llvm.array<2 x f32>
// CHECK-LABEL: @extract_from_constant
// CHECK: %[[ADDR_OF:.*]] = llvm.mlir.addressof @global_cst_0 : !llvm.ptr
// CHECK: %[[GEP:.*]] = llvm.getelementptr inbounds %[[ADDR_OF]][0, %{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x f32>
// CHECK: %[[LOAD:.*]] = llvm.load %[[GEP]] : !llvm.ptr -> f32
// CHECK: %[[ADD:.*]] = arith.addf %{{.*}}, %[[LOAD]] : f32
// CHECK: return %[[ADD]] : f32

// -----

func.func @vector_constant() -> vector<2xindex> {
  %c1 = arith.constant dense<[1, 2]> : vector<2xindex>
  func.return %c1 : vector<2xindex>
}
// vector constants should not be rewritten.
// CHECK-LABEL: @vector_constant
// CHECK-NEXT: arith.constant

// -----

func.func @complex_tensor_insert(
    %arg0: tensor<10xcomplex<f32>>) -> tensor<10xcomplex<f32>> {
  %c1 = arith.constant 1 : index
  %real = arith.constant 3.0 : f32
  %imag = arith.constant 2.0 : f32
  %complex = complex.create %real, %imag : complex<f32>
  %out = tensor.insert %complex into %arg0[%c1] : tensor<10xcomplex<f32>>
  func.return %out : tensor<10xcomplex<f32>>
}
// CHECK-LABEL: @complex_tensor_insert(
// CHECK-SAME: %[[ARG0:.*]]: !llvm.ptr
// CHECK: %[[C:.*]] = complex.create
// CHECK: %[[GEP:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<10 x struct<(f32, f32)>>
// CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %[[C]] : complex<f32> to !llvm.struct<(f32, f32)>
// CHECK: llvm.store %[[CAST]], %[[GEP]] : !llvm.struct<(f32, f32)>, !llvm.ptr

// -----

func.func @complex_tensor_extract(
    %arg0: tensor<10xcomplex<f32>>) -> complex<f32> {
  %c1 = arith.constant 1 : index
  %v2 = tensor.extract %arg0[%c1] : tensor<10xcomplex<f32>>
  func.return %v2 : complex<f32>
}
// CHECK-LABEL: @complex_tensor_extract(
// CHECK-SAME: %[[ARG0:.*]]: !llvm.ptr
// CHECK: %[[GEP:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<10 x struct<(f32, f32)>>
// CHECK: %[[LOAD:.*]] = llvm.load %[[GEP]] : !llvm.ptr -> !llvm.struct<(f32, f32)>
// CHECK: builtin.unrealized_conversion_cast %[[LOAD]] : !llvm.struct<(f32, f32)> to complex<f32>

// -----

func.func @atomic_rmw_f32(%in: tensor<8xf32>, %i: index) -> (tensor<8xf32>) {
  %ret = xla.atomic_rmw %in[%i] : tensor<8xf32> {
    ^bb0(%current : f32):
      %c42 = arith.constant 1.0 : f32
      %add = arith.minimumf %current, %c42 : f32
      xla.yield %add : f32
  }
  return %ret : tensor<8xf32>
}
// CHECK-LABEL: @atomic_rmw_f32
// CHECK: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-GPU-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-CPU-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK: %[[RES:.*]] = arith.bitcast %{{.*}} : f32 to i32
// CHECK-NEXT: llvm.cmpxchg %[[ADDR]], %[[VAR]], %[[RES]] monotonic monotonic : !llvm.ptr, i32

// CHECK-AMPERE-LABEL: @atomic_rmw_f32
// CHECK-AMPERE: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-AMPERE-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-AMPERE-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK-AMPERE: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32

// CHECK-HOPPER-LABEL: @atomic_rmw_f32
// CHECK-HOPPER: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-HOPPER-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-HOPPER-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK-HOPPER: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32

// CHECK-GFX908-MI100-LABEL: @atomic_rmw_f32
// CHECK-GFX908-MI100: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-GFX908-MI100-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX908-MI100-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK-GFX908-MI100: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32

// CHECK-GFX942-MI300-LABEL: @atomic_rmw_f32
// CHECK-GFX942-MI300: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-GFX942-MI300-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX942-MI300-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK-GFX942-MI300: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32

// CHECK-BMG-LABEL: @atomic_rmw_f32
// CHECK-BMG: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-BMG-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-BMG-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK-BMG: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32

// -----

func.func @atomic_rmw_f16(%in: tensor<8xf16>, %i: index)
    -> (tensor<8xf16>) {
  %ret = xla.atomic_rmw %in[%i] : tensor<8xf16> {
    ^bb0(%current : f16):
      %c1 = arith.constant 1.0 : f16
      %add = arith.addf %current, %c1 : f16
      xla.yield %add : f16
  }
  return %ret : tensor<8xf16>
}
// CHECK-LABEL: @atomic_rmw_f16
// CHECK: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-GPU-NEXT: %[[ADDR_INT:.*]] = llvm.ptrtoint %[[ADDR]]
// CHECK-GPU-NEXT: %[[OFFSET:.*]] = llvm.and %[[ADDR_INT]], %{{.*}}
// CHECK-GPU-NEXT: %[[BASE:.*]] = llvm.intr.ptrmask %[[ADDR]], %{{.*}}
// CHECK-GPU: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK-GPU-NEXT: %[[VAR_SHIFT:.*]] = llvm.lshr %[[VAR]], %{{.*}}
// CHECK-GPU-NEXT: %[[VAR_TRUNC:.*]] = llvm.trunc %[[VAR_SHIFT]]
// CHECK-GPU-NEXT: arith.bitcast %[[VAR_TRUNC]] : i16 to f16
// CHECK-GPU: %[[RES:.*]] = arith.bitcast %{{.*}} : f16 to i16
// CHECK-GPU-NEXT: %[[RES_WIDE:.*]] = llvm.zext %[[RES]]
// CHECK-GPU-NEXT: %[[NEW_MASKED:.*]] = llvm.and %[[VAR]], %{{.*}}
// CHECK-GPU-NEXT: %[[RES_SHIFT:.*]] = llvm.shl %[[RES_WIDE]], %{{.*}}
// CHECK-GPU-NEXT: %[[NEW:.*]] = llvm.or %[[NEW_MASKED]], %[[RES_SHIFT]]
// CHECK-GPU-NEXT: llvm.cmpxchg %[[BASE]], %[[VAR]], %[[NEW]]
// CHECK-CPU-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic monotonic <alignment = 2> : !llvm.ptr -> i16
// CHECK-CPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i16) -> i16
// CHECK-CPU-NEXT: %[[CUR:.*]] = arith.bitcast %[[VAR]] : i16 to f16
// CHECK-CPU-NEXT: %[[ADD:.*]] = arith.addf %[[CUR]], %{{.*}} : f16
// CHECK-CPU-NEXT: %[[RES:.*]] = arith.bitcast %[[ADD]] : f16 to i16
// CHECK-CPU-NEXT: llvm.cmpxchg %[[ADDR]], %[[VAR]], %[[RES]] monotonic monotonic : !llvm.ptr, i16

// -----

func.func @atomic_rmw_f8E4M3(%in: tensor<8xf8E4M3>, %i: index)
    -> (tensor<8xf8E4M3>) {
  %ret = xla.atomic_rmw %in[%i] : tensor<8xf8E4M3> {
    ^bb0(%current : f8E4M3):
      %c1 = arith.constant 1.0 : f8E4M3
      %add = arith.addf %current, %c1 : f8E4M3
      xla.yield %add : f8E4M3
  }
  return %ret : tensor<8xf8E4M3>
}
// CHECK-LABEL: @atomic_rmw_f8E4M3
// CHECK: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-GPU-NEXT: %[[ADDR_INT:.*]] = llvm.ptrtoint %[[ADDR]]
// CHECK-GPU-NEXT: %[[OFFSET:.*]] = llvm.and %[[ADDR_INT]], %{{.*}}
// CHECK-GPU-NEXT: %[[BASE:.*]] = llvm.intr.ptrmask %[[ADDR]], %{{.*}}
// CHECK-GPU: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK-GPU-NEXT: %[[VAR_SHIFT:.*]] = llvm.lshr %[[VAR]], %{{.*}}
// CHECK-GPU-NEXT: %[[VAR_TRUNC:.*]] = llvm.trunc %[[VAR_SHIFT]]
// CHECK-GPU-NEXT: arith.bitcast %[[VAR_TRUNC]] : i8 to f8E4M3
// CHECK-GPU: %[[RES:.*]] = arith.bitcast %{{.*}} : f8E4M3 to i8
// CHECK-GPU-NEXT: %[[RES_WIDE:.*]] = llvm.zext %[[RES]]
// CHECK-GPU-DAG: %[[RES_SHIFT:.*]] = llvm.shl %[[RES_WIDE]], %{{.*}}
// CHECK-GPU-DAG: %[[NEW_MASKED:.*]] = llvm.and %[[VAR]], %{{.*}}
// CHECK-GPU-NEXT: %[[NEW:.*]] = llvm.or %[[NEW_MASKED]], %[[RES_SHIFT]]
// CHECK-GPU-NEXT: llvm.cmpxchg %[[BASE]], %[[VAR]], %[[NEW]]
// CHECK-CPU-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic monotonic <alignment = 1> : !llvm.ptr -> i8
// CHECK-CPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i8) -> i8
// CHECK-CPU-NEXT: %[[CUR:.*]] = arith.bitcast %[[VAR]] : i8 to f8E4M3
// CHECK-CPU-NEXT: %[[ADD:.*]] = arith.addf %[[CUR]], %{{.*}} : f8E4M3
// CHECK-CPU-NEXT: %[[RES:.*]] = arith.bitcast %[[ADD]] : f8E4M3 to i8
// CHECK-CPU-NEXT: llvm.cmpxchg %[[ADDR]], %[[VAR]], %[[RES]] monotonic monotonic : !llvm.ptr, i8
// CHECK-GFX908-MI100-LABEL: @atomic_rmw_f8E4M3
// CHECK-GFX908-MI100: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-GFX908-MI100: %[[INIT:.*]] = llvm.load %[[BASE]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX908-MI100-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GFX908-MI100: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX942-MI300-LABEL: @atomic_rmw_f8E4M3
// CHECK-GFX942-MI300: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-GFX942-MI300: %[[INIT:.*]] = llvm.load %[[BASE]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX942-MI300-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GFX942-MI300: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-BMG-LABEL: @atomic_rmw_f8E4M3
// CHECK-BMG: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-BMG: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-BMG-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-BMG: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32

// -----

func.func @atomic_rmw_i4(%in: tensor<8xi4>, %i: index) -> (tensor<8xi4>) {
  %ret = xla.atomic_rmw %in[%i] : tensor<8xi4> {
    ^bb0(%current : i4):
      %c1 = arith.constant 1 : i4
      %add = arith.addi %current, %c1 : i4
      xla.yield %add : i4
  }
  return %ret : tensor<8xi4>
}

// CHECK-LABEL: @atomic_rmw_i4(
// CHECK-SAME:    %[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: index) {
// CHECK-GPU:       %[[C1_I4:.*]] = arith.constant 1 : i4
// CHECK-GPU:       %[[C1_I64:.*]] = arith.constant 1 : i64
// CHECK-GPU:       %[[C4_I8:.*]] = arith.constant 4 : i8
// CHECK-GPU:       %[[C3_I64:.*]] = llvm.mlir.constant(3 : i64) : i64
// CHECK-GPU:       %[[C_NEG4_I64:.*]] = llvm.mlir.constant(-4 : i64) : i64
// CHECK-GPU:       %[[C8_I32:.*]] = llvm.mlir.constant(8 : i32) : i32
// CHECK-GPU:       %[[C_NEG1_I32:.*]] = llvm.mlir.constant(-1 : i32) : i32
// CHECK-GPU:       %[[C15_I32:.*]] = llvm.mlir.constant(15 : i32) : i32
// CHECK-GPU:       %[[C_TRUE:.*]] = llvm.mlir.constant(true) : i1
// CHECK-GPU:       %[[ARG1_I64:.*]] = arith.index_castui %[[ARG1]] : index to i64
// CHECK-GPU:       %[[AND_1:.*]] = arith.andi %[[ARG1_I64]], %[[C1_I64]] : i64
// CHECK-GPU:       %[[TRUNC_I8:.*]] = arith.trunci %[[AND_1]] : i64 to i8
// CHECK-GPU:       %[[MUL_4:.*]] = arith.muli %[[TRUNC_I8]], %[[C4_I8]] : i8
// CHECK-GPU:       %[[SHR_1:.*]] = arith.shrui %[[ARG1_I64]], %[[C1_I64]] : i64
// CHECK-GPU:       %[[GEP_BASE:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[SHR_1]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i8>
// CHECK-GPU:       %[[PTR_INT:.*]] = llvm.ptrtoint %[[GEP_BASE]] : !llvm.ptr to i64
// CHECK-GPU:       %[[AND_3:.*]] = llvm.and %[[PTR_INT]], %[[C3_I64]] : i64
// CHECK-GPU:       %[[GEP_OFFSET:.*]] = llvm.intr.ptrmask %[[GEP_BASE]], %[[C_NEG4_I64]] : (!llvm.ptr, i64) -> !llvm.ptr
// CHECK-GPU:       %[[TRUNC_I32:.*]] = llvm.trunc %[[AND_3]] : i64 to i32
// CHECK-GPU:       %[[MUL_8:.*]] = llvm.mul %[[TRUNC_I32]], %[[C8_I32]] : i32
// CHECK-GPU:       %[[ZEXT_I32:.*]] = llvm.zext %[[MUL_4]] : i8 to i32
// CHECK-GPU:       %[[ADD_19:.*]] = llvm.add %[[MUL_8]], %[[ZEXT_I32]] : i32
// CHECK-GPU:       %[[SHL_20:.*]] = llvm.shl %[[C15_I32]], %[[ADD_19]] : i32
// CHECK-GPU:       %[[XOR_21:.*]] = llvm.xor %[[SHL_20]], %[[C_NEG1_I32]] : i32
// CHECK-GPU:       %[[LOADED_I32:.*]] = llvm.load %[[GEP_OFFSET]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU:       %[[WHILE_RES:.*]] = scf.while (%[[ARG2:.*]] = %[[LOADED_I32]]) : (i32) -> i32 {
// CHECK-GPU:         %[[LSHR:.*]] = llvm.lshr %[[ARG2]], %[[ADD_19]] : i32
// CHECK-GPU:         %[[TRUNC_I4:.*]] = llvm.trunc %[[LSHR]] : i32 to i4
// CHECK-GPU:         %[[ADDI:.*]] = arith.addi %[[TRUNC_I4]], %[[C1_I4]] : i4
// CHECK-GPU:         %[[ZEXT_I32_2:.*]] = llvm.zext %[[ADDI]] : i4 to i32
// CHECK-GPU:         %[[AND_MASK_I32:.*]] = llvm.and %[[ARG2]], %[[XOR_21]] : i32
// CHECK-GPU:         %[[SHL_NEW:.*]] = llvm.shl %[[ZEXT_I32_2]], %[[ADD_19]] : i32
// CHECK-GPU:         %[[OR_NEW:.*]] = llvm.or %[[AND_MASK_I32]], %[[SHL_NEW]] : i32
// CHECK-GPU:         %[[CMPXCHG:.*]] = llvm.cmpxchg %[[GEP_OFFSET]], %[[ARG2]], %[[OR_NEW]] monotonic monotonic : !llvm.ptr, i32
// CHECK-GPU:         %[[EXTRACT0:.*]] = llvm.extractvalue %[[CMPXCHG]][0] : !llvm.struct<(i32, i1)>
// CHECK-GPU:         %[[EXTRACT1:.*]] = llvm.extractvalue %[[CMPXCHG]][1] : !llvm.struct<(i32, i1)>
// CHECK-GPU:         %[[XOR_34:.*]] = llvm.xor %[[EXTRACT1]], %[[C_TRUE]] : i1
// CHECK-GPU:         scf.condition
// CHECK-CPU:       %[[C1_I4:.*]] = arith.constant 1 : i4
// CHECK-CPU:       %[[C1_I64:.*]] = arith.constant 1 : i64
// CHECK-CPU:       %[[C4_I8:.*]] = arith.constant 4 : i8
// CHECK-CPU:       %[[C_NEG1_I8:.*]] = llvm.mlir.constant(-1 : i8) : i8
// CHECK-CPU:       %[[C15_I8:.*]] = llvm.mlir.constant(15 : i8) : i8
// CHECK-CPU:       %[[C_TRUE:.*]] = llvm.mlir.constant(true) : i1
// CHECK-CPU:       %[[ARG1_I64:.*]] = arith.index_castui %[[ARG1]] : index to i64
// CHECK-CPU:       %[[AND_1:.*]] = arith.andi %[[ARG1_I64]], %[[C1_I64]] : i64
// CHECK-CPU:       %[[TRUNC_I8:.*]] = arith.trunci %[[AND_1]] : i64 to i8
// CHECK-CPU:       %[[MUL_4:.*]] = arith.muli %[[TRUNC_I8]], %[[C4_I8]] : i8
// CHECK-CPU:       %[[SHR_1:.*]] = arith.shrui %[[ARG1_I64]], %[[C1_I64]] : i64
// CHECK-CPU:       %[[GEP_BASE:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[SHR_1]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i8>
// CHECK-CPU-NEXT:  %[[SHL_MASK:.*]] = llvm.shl %[[C15_I8]], %[[MUL_4]] : i8
// CHECK-CPU-NEXT:  %[[INV_MASK:.*]] = llvm.xor %[[SHL_MASK]], %[[C_NEG1_I8]] : i8
// CHECK-CPU-NEXT:  %[[LOADED_I8:.*]] = llvm.load %[[GEP_BASE]] atomic monotonic <alignment = 1> : !llvm.ptr -> i8
// CHECK-CPU-NEXT:  %[[WHILE_RES:.*]] = scf.while (%[[ARG2:.*]] = %[[LOADED_I8]]) : (i8) -> i8 {
// CHECK-CPU-NEXT:    %[[LSHR:.*]] = llvm.lshr %[[ARG2]], %[[MUL_4]] : i8
// CHECK-CPU-NEXT:    %[[TRUNC_I4:.*]] = llvm.trunc %[[LSHR]] : i8 to i4
// CHECK-CPU-NEXT:    %[[ADDI:.*]] = arith.addi %[[TRUNC_I4]], %[[C1_I4]] : i4
// CHECK-CPU-NEXT:    %[[ZEXT_I8:.*]] = llvm.zext %[[ADDI]] : i4 to i8
// CHECK-CPU-NEXT:    %[[AND_MASK_I8:.*]] = llvm.and %[[ARG2]], %[[INV_MASK]] : i8
// CHECK-CPU-NEXT:    %[[SHL_NEW:.*]] = llvm.shl %[[ZEXT_I8]], %[[MUL_4]] : i8
// CHECK-CPU-NEXT:    %[[OR_NEW:.*]] = llvm.or %[[AND_MASK_I8]], %[[SHL_NEW]] : i8
// CHECK-CPU-NEXT:    %[[CMPXCHG:.*]] = llvm.cmpxchg %[[GEP_BASE]], %[[ARG2]], %[[OR_NEW]] monotonic monotonic : !llvm.ptr, i8
// CHECK-CPU-NEXT:    %[[EXTRACT0:.*]] = llvm.extractvalue %[[CMPXCHG]][0] : !llvm.struct<(i8, i1)>
// CHECK-CPU-NEXT:    %[[EXTRACT1:.*]] = llvm.extractvalue %[[CMPXCHG]][1] : !llvm.struct<(i8, i1)>
// CHECK-CPU-NEXT:    %[[XOR_OK:.*]] = llvm.xor %[[EXTRACT1]], %[[C_TRUE]] : i1
// CHECK-CPU-NEXT:    scf.condition

// -----

func.func @atomic_rmw_overwrite(%in: tensor<8xf16>, %i: index)
    -> (tensor<8xf16>) {
  %c1 = arith.constant 1.0 : f16
  %ret = xla.atomic_rmw %in[%i] : tensor<8xf16> {
    ^bb0(%current : f16):
      xla.yield %c1 : f16
  }
  return %ret : tensor<8xf16>
}
// CHECK-LABEL: @atomic_rmw_overwrite
// CHECK: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-GPU-NEXT: %[[ADDR_INT:.*]] = llvm.ptrtoint %[[ADDR]]
// CHECK-GPU-NEXT: %[[OFFSET:.*]] = llvm.and %[[ADDR_INT]], %{{.*}}
// CHECK-GPU-NEXT: %[[BASE:.*]] = llvm.intr.ptrmask %[[ADDR]], %{{.*}}
// CHECK-GPU: %[[MASK:.*]] = llvm.xor %{{.*}}, %{{.*}}
// CHECK-GPU-NEXT: %[[RES_SHIFT:.*]] = llvm.shl %{{.*}}, %{{.*}}
// CHECK-GPU-NEXT: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK-GPU-NEXT: %[[NEW_MASKED:.*]] = llvm.and %[[VAR]], %[[MASK]]
// CHECK-GPU-NEXT: %[[NEW:.*]] = llvm.or %[[NEW_MASKED]], %[[RES_SHIFT]]
// CHECK-GPU-NEXT: llvm.cmpxchg %[[BASE]], %[[VAR]], %[[NEW]] monotonic monotonic : !llvm.ptr, i32
// CHECK-CPU-NEXT: llvm.store %{{.*}}, %[[ADDR]] atomic monotonic <alignment = 2> : f16, !llvm.ptr
// CHECK-HOPPER-LABEL: @atomic_rmw_overwrite(
// CHECK-HOPPER: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-HOPPER: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-HOPPER-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-HOPPER: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX908-MI100-LABEL: @atomic_rmw_overwrite(
// CHECK-GFX908-MI100: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-GFX908-MI100: %[[INIT:.*]] = llvm.load %[[BASE]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX908-MI100-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GFX908-MI100: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX942-MI300-LABEL: @atomic_rmw_overwrite(
// CHECK-GFX942-MI300: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-GFX942-MI300: %[[INIT:.*]] = llvm.load %[[BASE]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX942-MI300-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GFX942-MI300: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-BMG-LABEL: @atomic_rmw_overwrite(
// CHECK-BMG: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-BMG: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-BMG-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-BMG: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32

// -----

func.func @atomic_rmw_overwrite_f8E4M3(%in: tensor<8xf8E4M3>, %i: index)
    -> (tensor<8xf8E4M3>) {
  %c1 = arith.constant 1.0 : f8E4M3
  %ret = xla.atomic_rmw %in[%i] : tensor<8xf8E4M3> {
    ^bb0(%current : f8E4M3):
      xla.yield %c1 : f8E4M3
  }
  return %ret : tensor<8xf8E4M3>
}
// CHECK-LABEL: @atomic_rmw_overwrite_f8E4M3
// CHECK: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-GPU-NEXT: %[[ADDR_INT:.*]] = llvm.ptrtoint %[[ADDR]]
// CHECK-GPU-NEXT: %[[OFFSET:.*]] = llvm.and %[[ADDR_INT]], %{{.*}}
// CHECK-GPU-NEXT: %[[BASE:.*]] = llvm.intr.ptrmask %[[ADDR]], %{{.*}}
// CHECK-GPU: %[[MASK:.*]] = llvm.xor %{{.*}}, %{{.*}}
// CHECK-GPU-NEXT: %[[RES_SHIFT:.*]] = llvm.shl %{{.*}}, %{{.*}}
// CHECK-GPU-NEXT: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]])
// CHECK-GPU-NEXT: %[[NEW_MASKED:.*]] = llvm.and %[[VAR]], %[[MASK]]
// CHECK-GPU-NEXT: %[[NEW:.*]] = llvm.or %[[NEW_MASKED]], %[[RES_SHIFT]]
// CHECK-GPU-NEXT: llvm.cmpxchg %[[BASE]], %[[VAR]], %[[NEW]] monotonic monotonic : !llvm.ptr, i32
// CHECK-CPU-NEXT: llvm.store %{{.*}}, %[[ADDR]] atomic monotonic <alignment = 1> : i8, !llvm.ptr

// -----

func.func @i4_load(%arg: tensor<10xi4>, %i: index)
    -> i4 {
  %v = tensor.extract %arg[%i] : tensor<10xi4>
  return %v : i4
}

// CHECK-LABEL: @i4_load(
// CHECK-SAME:      %[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: index) -> i4 {
// CHECK-DAG:     %[[C1_I64:.*]] = arith.constant 1 : i64
// CHECK-DAG:     %[[C4_I8:.*]] = arith.constant 4 : i8
// CHECK:         %[[ARG1_I64:.*]] = arith.index_castui %[[ARG1]] : index to i64
// CHECK:         %[[AND_1:.*]] = arith.andi %[[ARG1_I64]], %[[C1_I64]] : i64
// CHECK:         %[[TRUNC_I8:.*]] = arith.trunci %[[AND_1]] : i64 to i8
// CHECK:         %[[MUL_4:.*]] = arith.muli %[[TRUNC_I8]], %[[C4_I8]] : i8
// CHECK:         %[[SHR_1:.*]] = arith.shrui %[[ARG1_I64]], %[[C1_I64]] : i64
// CHECK:         %[[GEP_BASE:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[SHR_1]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<5 x i8>
// CHECK:         %[[LOADED_I8:.*]] = llvm.load %[[GEP_BASE]] : !llvm.ptr -> i8
// CHECK:         %[[SHR_VAL:.*]] = arith.shrui %[[LOADED_I8]], %[[MUL_4]] : i8
// CHECK:         %[[TRUNC_I4:.*]] = arith.trunci %[[SHR_VAL]] : i8 to i4
// CHECK:         return %[[TRUNC_I4]] : i4

// -----

func.func @i4_store(%arg: tensor<10xi4>, %v: i4, %i: index)
    -> tensor<10xi4> {
  %r = tensor.insert %v into %arg[%i] : tensor<10xi4>
  return %r : tensor<10xi4>
}

// CHECK-LABEL: @i4_store(
// CHECK-SAME:      %[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: i4, %[[ARG2:.*]]: index) {
// CHECK-DAG:     %[[C1_I64:.*]] = arith.constant 1 : i64
// CHECK-DAG:     %[[C4_I8:.*]] = arith.constant 4 : i8
// CHECK-DAG:     %[[C15_I8:.*]] = arith.constant 15 : i8
// CHECK-DAG:     %[[C_NEG1_I8:.*]] = arith.constant -1 : i8
// CHECK-GPU-DAG: %[[C3_I64:.*]] = llvm.mlir.constant(3 : i64) : i64
// CHECK-GPU-DAG: %[[C_NEG4_I64:.*]] = llvm.mlir.constant(-4 : i64) : i64
// CHECK-GPU-DAG: %[[C8_I32:.*]] = llvm.mlir.constant(8 : i32) : i32
// CHECK-GPU-DAG: %[[C_NEG1_I32:.*]] = llvm.mlir.constant(-1 : i32) : i32
// CHECK-GPU-DAG: %[[C255_I32:.*]] = llvm.mlir.constant(255 : i32) : i32
// CHECK-GPU-DAG: %[[C_TRUE:.*]] = llvm.mlir.constant(true) : i1
// CHECK-GPU:     %[[CAST_ARG0:.*]] = builtin.unrealized_conversion_cast %[[ARG0]] : !llvm.ptr to tensor<10xi4>
// CHECK:         %[[ARG2_I64:.*]] = arith.index_castui %[[ARG2]] : index to i64
// CHECK:         %[[AND_1:.*]] = arith.andi %[[ARG2_I64]], %[[C1_I64]] : i64
// CHECK:         %[[TRUNC_I8:.*]] = arith.trunci %[[AND_1]] : i64 to i8
// CHECK:         %[[MUL_4:.*]] = arith.muli %[[TRUNC_I8]], %[[C4_I8]] : i8
// CHECK:         %[[SHR_1:.*]] = arith.shrui %[[ARG2_I64]], %[[C1_I64]] : i64
// CHECK:         %[[EXT_ARG1:.*]] = arith.extui %[[ARG1]] : i4 to i8
// CHECK:         %[[SHL_15:.*]] = arith.shli %[[C15_I8]], %[[MUL_4]] : i8
// CHECK:         %[[XOR_NEG1_I8:.*]] = arith.xori %[[SHL_15]], %[[C_NEG1_I8]] : i8
// CHECK:         %[[SHL_EXT:.*]] = arith.shli %[[EXT_ARG1]], %[[MUL_4]] : i8
// CHECK-GPU:     %[[CAST_TENSOR:.*]] = builtin.unrealized_conversion_cast %[[CAST_ARG0]] : tensor<10xi4> to tensor<10xi8>
// CHECK-GPU:     %[[CAST_TENSOR_PTR:.*]] = builtin.unrealized_conversion_cast %[[CAST_TENSOR]] : tensor<10xi8> to !llvm.ptr
// CHECK-GPU:     %[[GEP_BASE:.*]] = llvm.getelementptr inbounds %[[CAST_TENSOR_PTR]][0, %[[SHR_1]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<10 x i8>
// CHECK-GPU:     %[[PTR_INT:.*]] = llvm.ptrtoint %[[GEP_BASE]] : !llvm.ptr to i64
// CHECK-GPU:     %[[AND_3:.*]] = llvm.and %[[PTR_INT]], %[[C3_I64]] : i64
// CHECK-GPU:     %[[GEP_OFFSET:.*]] = llvm.intr.ptrmask %[[GEP_BASE]], %[[C_NEG4_I64]] : (!llvm.ptr, i64) -> !llvm.ptr
// CHECK-GPU:     %[[TRUNC_I32:.*]] = llvm.trunc %[[AND_3]] : i64 to i32
// CHECK-GPU:     %[[MUL_8:.*]] = llvm.mul %[[TRUNC_I32]], %[[C8_I32]] : i32
// CHECK-GPU:     %[[SHL_255:.*]] = llvm.shl %[[C255_I32]], %[[MUL_8]] : i32
// CHECK-GPU:     %[[XOR_NEG1_I32:.*]] = llvm.xor %[[SHL_255]], %[[C_NEG1_I32]] : i32
// CHECK-GPU:     %[[LOADED_I32:.*]] = llvm.load %[[GEP_OFFSET]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU:     %[[WHILE_RES:.*]] = scf.while (%[[INIT:.*]] = %[[LOADED_I32]]) : (i32) -> i32 {
// CHECK-GPU:       %[[LSHR:.*]] = llvm.lshr %[[INIT]], %[[MUL_8]] : i32
// CHECK-GPU:       %[[TRUNC_I8_2:.*]] = llvm.trunc %[[LSHR]] : i32 to i8
// CHECK-GPU:       %[[AND_MASK_I8:.*]] = arith.andi %[[TRUNC_I8_2]], %[[XOR_NEG1_I8]] : i8
// CHECK-GPU:       %[[ORI_NEW_I8:.*]] = arith.ori %[[AND_MASK_I8]], %[[SHL_EXT]] : i8
// CHECK-GPU:       %[[ZEXT_I32:.*]] = llvm.zext %[[ORI_NEW_I8]] : i8 to i32
// CHECK-GPU:       %[[AND_MASK_I32:.*]] = llvm.and %[[INIT]], %[[XOR_NEG1_I32]] : i32
// CHECK-GPU:       %[[SHL_NEW:.*]] = llvm.shl %[[ZEXT_I32]], %[[MUL_8]] : i32
// CHECK-GPU:       %[[OR_NEW:.*]] = llvm.or %[[AND_MASK_I32]], %[[SHL_NEW]] : i32
// CHECK-GPU:       llvm.cmpxchg %[[GEP_OFFSET]], %[[INIT]], %[[OR_NEW]] monotonic monotonic : !llvm.ptr, i32
// CHECK-GPU:       scf.condition
// CHECK-CPU-NOT: llvm.cmpxchg
// CHECK-CPU:     %[[GEP_BASE:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[SHR_1]]] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<5 x i8>
// CHECK-CPU-NEXT: %[[LOADED_I8:.*]] = llvm.load %[[GEP_BASE]] : !llvm.ptr -> i8
// CHECK-CPU-NEXT: %[[AND_MASK_I8:.*]] = arith.andi %[[LOADED_I8]], %[[XOR_NEG1_I8]] : i8
// CHECK-CPU-NEXT: %[[ORI_NEW_I8:.*]] = arith.ori %[[AND_MASK_I8]], %[[SHL_EXT]] : i8
// CHECK-CPU-NEXT: llvm.store %[[ORI_NEW_I8]], %[[GEP_BASE]] : i8, !llvm.ptr
// CHECK-CPU-NEXT: return


// -----

func.func @direct_atomic_store_f64(%in: tensor<8xf64>, %val: f64, %i: index)
    -> tensor<8xf64> {
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xf64>
  return %ret : tensor<8xf64>
}
// CHECK-LABEL: @direct_atomic_store_f64
// CHECK: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-GPU: llvm.store %{{.*}}, %[[ADDR]] atomic unordered <alignment = 8> : f64, !llvm.ptr
// CHECK-CPU: llvm.store %{{.*}}, %[[ADDR]] atomic monotonic <alignment = 8> : f64, !llvm.ptr

// CHECK-GFX942-MI300-LABEL: @direct_atomic_store_f64
// CHECK-GFX942-MI300: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-GFX942-MI300: llvm.store %{{.*}}, %[[ADDR]] atomic syncscope("agent-one-as") monotonic <alignment = 8> : f64, !llvm.ptr

// CHECK-BMG-LABEL: @direct_atomic_store_f64
// CHECK-BMG: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-BMG: %[[BITS:.*]] = arith.bitcast %{{.*}} : f64 to i64
// CHECK-BMG: llvm.store %[[BITS]], %[[ADDR]] atomic unordered <alignment = 8> : i64, !llvm.ptr

// -----

func.func @direct_atomic_rmw_subi(%in: tensor<8xi32>, %x: i32, %i: index)
    -> tensor<8xi32> {
  %ret = xla.atomic_rmw %in[%i] : tensor<8xi32> {
    ^bb0(%current : i32):
      %sub = arith.subi %current, %x : i32
      xla.yield %sub : i32
  }
  return %ret : tensor<8xi32>
}
// CHECK-PASCAL-LABEL: @direct_atomic_rmw_subi
// CHECK-PASCAL: llvm.atomicrmw sub %{{.*}}, %{{.*}} monotonic

// CHECK-GFX942-MI300-LABEL: @direct_atomic_rmw_subi
// CHECK-GFX942-MI300: llvm.atomicrmw sub %{{.*}}, %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory}

// CHECK-GFX908-MI100-LABEL: @direct_atomic_rmw_subi
// CHECK-GFX908-MI100: llvm.atomicrmw sub %{{.*}}, %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory}

// CHECK-BMG-LABEL: @direct_atomic_rmw_subi
// CHECK-BMG: llvm.atomicrmw sub %{{.*}}, %{{.*}} monotonic

// CHECK-CPU-LABEL: @direct_atomic_rmw_subi
// CHECK-CPU: llvm.atomicrmw sub %{{.*}}, %{{.*}} monotonic

// -----

func.func @atomic_store_c64_in_scf_if(
    %in: tensor<8xcomplex<f32>> {llvm.align = 8 : index}, %val: complex<f32>,
    %i: index, %cond: i1) -> tensor<8xcomplex<f32>> {
  %ret = scf.if %cond -> (tensor<8xcomplex<f32>>) {
    %s = xla.atomic_store %val into %in[%i] : tensor<8xcomplex<f32>>
    scf.yield %s : tensor<8xcomplex<f32>>
  } else {
    scf.yield %in : tensor<8xcomplex<f32>>
  }
  return %ret : tensor<8xcomplex<f32>>
}
// CHECK-LABEL: @atomic_store_c64_in_scf_if
// CHECK-NOT: llvm.alloca
// CHECK-NOT: llvm.cmpxchg
// CHECK: scf.if
// CHECK-NOT: llvm.alloca
// CHECK-NOT: llvm.cmpxchg
// CHECK: %[[RE:.*]] = complex.re %{{.*}} : complex<f32>
// CHECK: %[[IM:.*]] = complex.im %{{.*}} : complex<f32>
// CHECK: %[[VEC:.*]] = vector.from_elements %[[RE]], %[[IM]] : vector<2xf32>
// CHECK: %[[BITS:.*]] = llvm.bitcast %[[VEC]] : vector<2xf32> to i64
// CHECK-GPU: llvm.store %[[BITS]], %{{.*}} atomic unordered <alignment = 8> : i64, !llvm.ptr
// CHECK-CPU: llvm.store %[[BITS]], %{{.*}} atomic monotonic <alignment = 8> : i64, !llvm.ptr
// CHECK-NOT: llvm.cmpxchg
// CHECK: return
// CHECK-GFX942-MI300-LABEL: @atomic_store_c64_in_scf_if
// CHECK-GFX942-MI300-NOT: llvm.cmpxchg
// CHECK-GFX942-MI300: llvm.store %{{.*}}, %{{.*}} atomic syncscope("agent-one-as") monotonic <alignment = 8> : i64, !llvm.ptr
// CHECK-GFX942-MI300-NOT: llvm.cmpxchg
// CHECK-GFX942-MI300: return

// -----

func.func @atomic_store_unpacked_f6(%in: tensor<8xf6E2M3FN>, %val: f6E2M3FN,
    %i: index) -> tensor<8xf6E2M3FN> {
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xf6E2M3FN>
  return %ret : tensor<8xf6E2M3FN>
}
// CHECK-LABEL: @atomic_store_unpacked_f6
// CHECK-GPU: llvm.mlir.constant(255 : i32) : i32
// CHECK-GPU: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-GPU: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GPU: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32
// CHECK-CPU: %[[ALL_ONES:.*]] = llvm.mlir.constant(-1 : i8) : i8
// CHECK-CPU: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-CPU: %[[MASK:.*]] = llvm.xor %[[ALL_ONES]], %[[ALL_ONES]] : i8
// CHECK-CPU: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic monotonic <alignment = 1> : !llvm.ptr -> i8
// CHECK-CPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i8) -> i8
// CHECK-CPU: llvm.and %[[VAR]], %[[MASK]] : i8
// CHECK-CPU: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i8

// -----

func.func @atomic_store_packed_i4(%in: tensor<8xi4>, %val: i4, %i: index)
    -> tensor<8xi4> {
  %ret = xla.atomic_store %val into %in[%i] : tensor<8xi4>
  return %ret : tensor<8xi4>
}
// CHECK-LABEL: @atomic_store_packed_i4
// CHECK-GPU: llvm.mlir.constant(15 : i32) : i32
// CHECK-GPU: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-GPU: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GPU: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32
// CHECK-CPU: llvm.mlir.constant(15 : i8) : i8
// CHECK-CPU: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-CPU: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic monotonic <alignment = 1> : !llvm.ptr -> i8
// CHECK-CPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i8) -> i8
// CHECK-CPU: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i8
// CHECK-GFX908-MI100-LABEL: @atomic_store_packed_i4
// CHECK-GFX908-MI100: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-GFX908-MI100: %[[INIT:.*]] = llvm.load %[[BASE]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX908-MI100-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GFX908-MI100: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX942-MI300-LABEL: @atomic_store_packed_i4
// CHECK-GFX942-MI300: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-GFX942-MI300: %[[INIT:.*]] = llvm.load %[[BASE]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX942-MI300-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GFX942-MI300: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-BMG-LABEL: @atomic_store_packed_i4
// CHECK-BMG: %[[BASE:.*]] = llvm.intr.ptrmask
// CHECK-BMG: %[[INIT:.*]] = llvm.load %[[BASE]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-BMG-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-BMG: llvm.cmpxchg %[[BASE]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32

// -----

func.func @unsupported_vector_atomic_rmw(
    %in: tensor<8xbf16>, %vec: vector<2xbf16>, %i: index) -> tensor<8xbf16> {
  %r0 = xla.atomic_rmw %in[%i] : tensor<8xbf16> {
  ^bb0(%cur: vector<2xbf16>):
    xla.yield %vec : vector<2xbf16>
  }
  %c = arith.constant dense<[1.5, -2.0]> : vector<2xf32>
  %r1 = xla.atomic_rmw %r0[%i] : tensor<8xbf16> {
  ^bb0(%cur: vector<2xbf16>):
    %ext = arith.extf %cur : vector<2xbf16> to vector<2xf32>
    %add = arith.addf %ext, %c : vector<2xf32>
    %res = arith.truncf %add : vector<2xf32> to vector<2xbf16>
    xla.yield %res : vector<2xbf16>
  }
  return %r1 : tensor<8xbf16>
}
// CHECK-HOPPER-LABEL: @unsupported_vector_atomic_rmw
// CHECK-HOPPER-DAG: %[[C1_5:.*]] = arith.constant 1.500000e+00 : bf16
// CHECK-HOPPER-DAG: %[[CM2:.*]] = arith.constant -2.000000e+00 : bf16
// CHECK-HOPPER: llvm.cmpxchg {{.*}} : !llvm.ptr, i32
// CHECK-HOPPER: arith.addi %{{.*}}, %{{.*}} : index
// CHECK-HOPPER: llvm.cmpxchg {{.*}} : !llvm.ptr, i32
// CHECK-HOPPER: llvm.atomicrmw ignore_denormal_mode fadd %{{.*}}, %[[C1_5]] monotonic : !llvm.ptr, bf16
// CHECK-HOPPER: llvm.atomicrmw ignore_denormal_mode fadd %{{.*}}, %[[CM2]] monotonic : !llvm.ptr, bf16

// CHECK-GFX942-MI300-LABEL: @unsupported_vector_atomic_rmw
// CHECK-GFX942-MI300: llvm.cmpxchg {{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX942-MI300: llvm.cmpxchg {{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX942-MI300: llvm.atomicrmw ignore_denormal_mode fadd %{{.*}}, %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory} : !llvm.ptr<1>, vector<2xbf16>
// CHECK-GFX942-MI300: llvm.atomicrmw ignore_denormal_mode fadd %{{.*}}, %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory} : !llvm.ptr<1>, vector<2xbf16>

// CHECK-GFX908-MI100-LABEL: @unsupported_vector_atomic_rmw
// CHECK-GFX908-MI100: llvm.cmpxchg {{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX908-MI100: llvm.cmpxchg {{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX908-MI100: llvm.atomicrmw ignore_denormal_mode fadd %{{.*}}, %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory} : !llvm.ptr, bf16
// CHECK-GFX908-MI100: llvm.atomicrmw ignore_denormal_mode fadd %{{.*}}, %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory} : !llvm.ptr, bf16

// CHECK-CPU-LABEL: @unsupported_vector_atomic_rmw
// CHECK-CPU: llvm.store %{{.*}}, %{{.*}} atomic monotonic <alignment = 2> : bf16, !llvm.ptr
// CHECK-CPU: llvm.store %{{.*}}, %{{.*}} atomic monotonic <alignment = 2> : bf16, !llvm.ptr
// CHECK-CPU: llvm.cmpxchg {{.*}} : !llvm.ptr, i16
// CHECK-CPU: llvm.cmpxchg {{.*}} : !llvm.ptr, i16

// -----

func.func @vector_fma_atomic_rmw_scalarized(
    %in: tensor<8xf32>, %i: index, %a: vector<2xf32>, %b: vector<2xf32>)
    -> tensor<8xf32> {
  %ret = xla.atomic_rmw %in[%i] : tensor<8xf32> {
  ^bb0(%cur: vector<2xf32>):
    %fma = vector.fma %cur, %a, %b : vector<2xf32>
    xla.yield %fma : vector<2xf32>
  }
  return %ret : tensor<8xf32>
}
// CHECK-LABEL: @vector_fma_atomic_rmw_scalarized
// CHECK: scf.while (%{{.*}} = %{{.*}}) : (i32) -> i32
// CHECK: llvm.intr.fma(%{{.*}}, %{{.*}}, %{{.*}}) : (f32, f32, f32) -> f32
// CHECK: llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} monotonic monotonic : !llvm.ptr, i32
// CHECK: scf.while (%{{.*}} = %{{.*}}) : (i32) -> i32
// CHECK: llvm.intr.fma(%{{.*}}, %{{.*}}, %{{.*}}) : (f32, f32, f32) -> f32
// CHECK: llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} monotonic monotonic : !llvm.ptr, i32

// -----

func.func @vector_atomic_rmw_mulf_scalarized(
    %in: tensor<8xf32>, %vec: vector<2xf32>, %i: index) -> tensor<8xf32> {
  %r = xla.atomic_rmw %in[%i] : tensor<8xf32> {
  ^bb0(%cur: vector<2xf32>):
    %p = arith.mulf %cur, %vec : vector<2xf32>
    xla.yield %p : vector<2xf32>
  }
  return %r : tensor<8xf32>
}
// CHECK-LABEL: @vector_atomic_rmw_mulf_scalarized
// CHECK: scf.while (%{{.*}} = %{{.*}}) : (i32) -> i32
// CHECK: arith.mulf %{{.*}}, %{{.*}} : f32
// CHECK: llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} monotonic monotonic : !llvm.ptr, i32
// CHECK: scf.while (%{{.*}} = %{{.*}}) : (i32) -> i32
// CHECK: arith.mulf %{{.*}}, %{{.*}} : f32
// CHECK: llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} monotonic monotonic : !llvm.ptr, i32

// -----

func.func @aligned_cross_lane_vector_atomic_rmw_cas(
    %in: tensor<8xf32> {llvm.align = 16 : index}) -> tensor<8xf32> {
  %c0 = arith.constant 0 : index
  %r = xla.atomic_rmw %in[%c0] : tensor<8xf32> {
  ^bb0(%cur: vector<2xf32>):
    %e0 = vector.extract %cur[0] : f32 from vector<2xf32>
    %e1 = vector.extract %cur[1] : f32 from vector<2xf32>
    %sw = vector.from_elements %e1, %e0 : vector<2xf32>
    xla.yield %sw : vector<2xf32>
  }
  return %r : tensor<8xf32>
}
// CHECK-LABEL: @aligned_cross_lane_vector_atomic_rmw_cas(
// CHECK-SAME: %[[ADDR:.*]]: !llvm.ptr
// CHECK-GPU: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic unordered <alignment = 8> : !llvm.ptr -> i64
// CHECK-CPU: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic monotonic <alignment = 8> : !llvm.ptr -> i64
// CHECK-NEXT: scf.while (%{{.*}} = %[[INIT]]) : (i64) -> i64
// CHECK: vector.from_elements %{{.*}}, %{{.*}} : vector<2xf32>
// CHECK: llvm.cmpxchg %[[ADDR]], %{{.*}}, %{{.*}} monotonic monotonic : !llvm.ptr, i64
// CHECK-GFX942-MI300-LABEL: @aligned_cross_lane_vector_atomic_rmw_cas(
// CHECK-GFX942-MI300-SAME: %[[ADDR:.*]]: !llvm.ptr
// CHECK-GFX942-MI300: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic syncscope("agent-one-as") monotonic <alignment = 8> : !llvm.ptr -> i64
// CHECK-GFX942-MI300-NEXT: scf.while (%{{.*}} = %[[INIT]]) : (i64) -> i64
// CHECK-GFX942-MI300: llvm.cmpxchg %[[ADDR]], %{{.*}}, %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i64
// CHECK-BMG-LABEL: @aligned_cross_lane_vector_atomic_rmw_cas(
// CHECK-BMG-SAME: %[[ADDR:.*]]: !llvm.ptr
// CHECK-BMG: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic unordered <alignment = 8> : !llvm.ptr -> i64
// CHECK-BMG-NEXT: scf.while (%{{.*}} = %[[INIT]]) : (i64) -> i64
// CHECK-BMG: llvm.cmpxchg %[[ADDR]], %{{.*}}, %{{.*}} monotonic monotonic : !llvm.ptr, i64

// -----

func.func @dynamic_index_stride_aligned_vector_cas(
    %in: tensor<8xf64> {llvm.align = 16 : index}, %i: index) -> tensor<8xf64> {
  %r = xla.atomic_rmw %in[%i] : tensor<8xf64> {
  ^bb0(%cur: vector<1xf64>):
    %e = vector.extract %cur[0] : f64 from vector<1xf64>
    %s = arith.addf %e, %e : f64
    %v = vector.from_elements %s : vector<1xf64>
    xla.yield %v : vector<1xf64>
  }
  return %r : tensor<8xf64>
}
// CHECK-LABEL: @dynamic_index_stride_aligned_vector_cas
// CHECK: scf.while (%{{.*}} = %{{.*}}) : (i64) -> i64
// CHECK: llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} monotonic monotonic : !llvm.ptr, i64

// -----

func.func @direct_atomic_rmw_bitwise(%in: tensor<8xi32>, %x: i32, %i: index)
    -> tensor<8xi32> {
  %r0 = xla.atomic_rmw %in[%i] : tensor<8xi32> {
    ^bb0(%current : i32):
      %v = arith.andi %current, %x : i32
      xla.yield %v : i32
  }
  %r1 = xla.atomic_rmw %r0[%i] : tensor<8xi32> {
    ^bb0(%current : i32):
      %v = arith.ori %current, %x : i32
      xla.yield %v : i32
  }
  %r2 = xla.atomic_rmw %r1[%i] : tensor<8xi32> {
    ^bb0(%current : i32):
      %v = arith.xori %current, %x : i32
      xla.yield %v : i32
  }
  return %r2 : tensor<8xi32>
}
// CHECK-LABEL: @direct_atomic_rmw_bitwise
// CHECK: llvm.atomicrmw _and %{{.*}}, %{{.*}} monotonic
// CHECK: llvm.atomicrmw _or %{{.*}}, %{{.*}} monotonic
// CHECK: llvm.atomicrmw _xor %{{.*}}, %{{.*}} monotonic

// -----

func.func @direct_atomic_rmw_maximumf(%in: tensor<8xf32>,
  %i: index) -> (tensor<8xf32>) {
  %c2 = arith.constant 2.0 : f32
  %ret = xla.atomic_rmw %in[%i] : tensor<8xf32> {
    ^bb0(%current : f32):
      %min = arith.maximumf %current, %c2 : f32
      xla.yield %min : f32
  }
  return %ret : tensor<8xf32>
}
// CHECK-PASCAL-LABEL: @direct_atomic_rmw_maximumf

// CHECK-PASCAL: %[[MODIFIER:.*]] = arith.constant 2.000000e+00 : f32
// CHECK-PASCAL: %[[NAN:.*]] = llvm.mlir.constant(0x7FC00000 : f32) : f32
// CHECK-PASCAL: %[[C0:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-PASCAL: %[[ADDR:.*]] = llvm.getelementptr
// CHECK-PASCAL: %[[CURRENT:.*]] = llvm.load %[[ADDR]] atomic unordered <alignment = 4> : !llvm.ptr -> f32
// CHECK-PASCAL: %[[CURRENT_IS_NAN:.*]] = llvm.fcmp "uno" %[[CURRENT]], %[[CURRENT]] : f32
// CHECK-PASCAL: scf.if %[[CURRENT_IS_NAN]] {
// CHECK-PASCAL: } else {
// CHECK-PASCAL:   %[[MODIFIER_IS_NAN:.*]] = llvm.fcmp "uno" %[[MODIFIER]], %[[MODIFIER]] : f32
// CHECK-PASCAL:   %[[MODIFIER_OR_NAN:.*]] = llvm.select %[[MODIFIER_IS_NAN]], %[[NAN]], %[[MODIFIER]] : i1, f32
// CHECK-PASCAL:   %[[VAL_13:.*]] = llvm.fcmp "ult" %[[CURRENT]], %[[MODIFIER_OR_NAN]] : f32
// CHECK-PASCAL:   scf.if %[[VAL_13]] {
// CHECK-PASCAL:     %[[INT_MODIFIER_OR_NAN:.*]] = arith.bitcast %[[MODIFIER_OR_NAN]] : f32 to i32
// CHECK-PASCAL:     %[[IS_POSITIVE:.*]] = llvm.icmp "sge" %[[INT_MODIFIER_OR_NAN]], %[[C0]] : i32
// CHECK-PASCAL:     scf.if %[[IS_POSITIVE]] {
// CHECK-PASCAL:       llvm.atomicrmw max %[[ADDR]], %[[INT_MODIFIER_OR_NAN]] monotonic
// CHECK-PASCAL:     } else {
// CHECK-PASCAL:       llvm.atomicrmw umin %[[ADDR]], %[[INT_MODIFIER_OR_NAN]] monotonic
// CHECK-PASCAL:     }
// CHECK-PASCAL:   }
// CHECK-PASCAL: }
// CHECK-PASCAL: return

// CHECK-CPU-LABEL: @direct_atomic_rmw_maximumf
// CHECK-CPU: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-CPU-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-CPU-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-CPU: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32

// CHECK-AMPERE-LABEL: @direct_atomic_rmw_maximumf
// CHECK-AMPERE: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-AMPERE-NEXT: llvm.load %[[ADDR]] atomic unordered <alignment = 4> : !llvm.ptr -> f32
// CHECK-AMPERE: llvm.atomicrmw max %[[ADDR]], %{{.*}} monotonic
// CHECK-AMPERE: llvm.atomicrmw umin %[[ADDR]], %{{.*}} monotonic

// CHECK-HOPPER-LABEL: @direct_atomic_rmw_maximumf
// CHECK-HOPPER: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-HOPPER-NEXT: llvm.load %[[ADDR]] atomic unordered <alignment = 4> : !llvm.ptr -> f32
// CHECK-HOPPER: llvm.atomicrmw max %[[ADDR]], %{{.*}} monotonic
// CHECK-HOPPER: llvm.atomicrmw umin %[[ADDR]], %{{.*}} monotonic

// CHECK-GFX908-MI100-LABEL: @direct_atomic_rmw_maximumf
// CHECK-GFX908-MI100: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-GFX908-MI100-NEXT: llvm.load %[[ADDR]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> f32
// CHECK-GFX908-MI100: llvm.atomicrmw max %[[ADDR]], %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory}
// CHECK-GFX908-MI100: llvm.atomicrmw umin %[[ADDR]], %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory}

// CHECK-GFX942-MI300-LABEL: @direct_atomic_rmw_maximumf
// CHECK-GFX942-MI300: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-GFX942-MI300-NEXT: llvm.load %[[ADDR]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> f32
// CHECK-GFX942-MI300: llvm.atomicrmw max %[[ADDR]], %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory}
// CHECK-GFX942-MI300: llvm.atomicrmw umin %[[ADDR]], %{{.*}} syncscope("agent-one-as") monotonic {rocdl.no_fine_grained_memory, rocdl.no_remote_memory}

// CHECK-BMG-LABEL: @direct_atomic_rmw_maximumf
// CHECK-BMG: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-BMG-NEXT: llvm.load %[[ADDR]] atomic unordered <alignment = 4> : !llvm.ptr -> f32
// CHECK-BMG: llvm.atomicrmw max %[[ADDR]], %{{.*}} monotonic
// CHECK-BMG: llvm.atomicrmw umin %[[ADDR]], %{{.*}} monotonic

// -----

func.func @atomic_rmw_c32(
    %in: tensor<8xcomplex<f32>> {llvm.align = 8 : index}, %i: index)
    -> (tensor<8xcomplex<f32>>) {
  %ret = xla.atomic_rmw %in[%i] : tensor<8xcomplex<f32>> {
    ^bb0(%current : complex<f32>):
      %a = complex.add %current, %current : complex<f32>
      xla.yield %a : complex<f32>
  }
  return %ret : tensor<8xcomplex<f32>>
}
// CHECK-LABEL: @atomic_rmw_c32
// CHECK-NOT: llvm.alloca
// CHECK: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-GPU-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic unordered <alignment = 8> : !llvm.ptr -> i64
// CHECK-CPU-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic monotonic <alignment = 8> : !llvm.ptr -> i64
// CHECK-NEXT: scf.while (%[[ITER_ARG:.*]] = %[[INIT]]) : (i64) -> i64
// CHECK: %[[VEC:.*]] = llvm.bitcast %[[ITER_ARG]] : i64 to vector<2xf32>
// CHECK: %[[RE:.*]] = vector.extract %[[VEC]][0] : f32 from vector<2xf32>
// CHECK: %[[IM:.*]] = vector.extract %[[VEC]][1] : f32 from vector<2xf32>
// CHECK: %[[CPLX:.*]] = complex.create %[[RE]], %[[IM]] : complex<f32>
// CHECK: %[[ADD:.*]] = complex.add %[[CPLX]], %[[CPLX]] : complex<f32>
// CHECK: %[[OUT_RE:.*]] = complex.re %[[ADD]] : complex<f32>
// CHECK: %[[OUT_IM:.*]] = complex.im %[[ADD]] : complex<f32>
// CHECK: %[[OUT_VEC:.*]] = vector.from_elements %[[OUT_RE]], %[[OUT_IM]] : vector<2xf32>
// CHECK: %[[NEW:.*]] = llvm.bitcast %[[OUT_VEC]] : vector<2xf32> to i64
// CHECK: llvm.cmpxchg %[[ADDR]], %[[ITER_ARG]], %[[NEW]] monotonic monotonic : !llvm.ptr, i64
// CHECK-NOT: llvm.alloca
// CHECK: return
// CHECK-GFX908-MI100-LABEL: @atomic_rmw_c32
// CHECK-GFX908-MI100: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-GFX908-MI100-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic syncscope("agent-one-as") monotonic <alignment = 8> : !llvm.ptr -> i64
// CHECK-GFX908-MI100-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i64) -> i64
// CHECK-GFX908-MI100: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i64
// CHECK-BMG-LABEL: @atomic_rmw_c32
// CHECK-BMG: %[[ADDR:.*]] = llvm.getelementptr inbounds
// CHECK-BMG-NEXT: %[[INIT:.*]] = llvm.load %[[ADDR]] atomic unordered <alignment = 8> : !llvm.ptr -> i64
// CHECK-BMG-NEXT: scf.while (%[[VAR:.*]] = %[[INIT]]) : (i64) -> i64
// CHECK-BMG: llvm.cmpxchg %[[ADDR]], %[[VAR]], %{{.*}} monotonic monotonic : !llvm.ptr, i64

// -----

func.func @atomic_store_through_index_switch(
    %in: tensor<8xf32>, %val: f32, %i: index, %c: index) -> tensor<8xf32> {
  %sw = scf.index_switch %c -> tensor<8xf32>
  case 0 {
    scf.yield %in : tensor<8xf32>
  }
  default {
    scf.yield %in : tensor<8xf32>
  }
  %s = xla.atomic_store %val into %sw[%i] : tensor<8xf32>
  return %s : tensor<8xf32>
}
// The address must come from the traced buffer: a cast of the switch result
// would keep the tensor result of the switch alive.
// CHECK-LABEL: @atomic_store_through_index_switch
// CHECK-SAME:      (%[[BUF:.*]]: !llvm.ptr,
// CHECK-NOT:     tensor<
// CHECK:         %[[ADDR:.*]] = llvm.getelementptr inbounds %[[BUF]]
// CHECK-NOT:     tensor<
// CHECK:         llvm.store %{{.*}}, %[[ADDR]] atomic
// CHECK-NOT:     tensor<
// CHECK:         return

// -----

func.func @atomic_rmw_through_index_switch(
    %in: tensor<8xi32>, %val: i32, %i: index, %c: index) -> tensor<8xi32> {
  %sw = scf.index_switch %c -> tensor<8xi32>
  case 0 {
    scf.yield %in : tensor<8xi32>
  }
  default {
    scf.yield %in : tensor<8xi32>
  }
  %add = xla.atomic_rmw %sw[%i] : tensor<8xi32> {
    ^bb0(%current : i32):
      %a = arith.addi %current, %val : i32
      xla.yield %a : i32
  }
  %mul = xla.atomic_rmw %add[%i] : tensor<8xi32> {
    ^bb0(%current : i32):
      %m = arith.muli %current, %val : i32
      xla.yield %m : i32
  }
  return %mul : tensor<8xi32>
}
// CHECK-LABEL: @atomic_rmw_through_index_switch
// CHECK-SAME:      (%[[BUF:.*]]: !llvm.ptr,
// CHECK-NOT:     tensor<
// CHECK:         %[[ADD_ADDR:.*]] = llvm.getelementptr inbounds %[[BUF]]
// CHECK:         llvm.atomicrmw add %[[ADD_ADDR]]
// CHECK-NOT:     tensor<
// CHECK:         %[[CAS_ADDR:.*]] = llvm.getelementptr inbounds %[[BUF]]
// CHECK:         llvm.cmpxchg %[[CAS_ADDR]]
// CHECK-NOT:     tensor<
// CHECK:         return

// -----

func.func @atomic_rmw_through_index_switch_and_element_cast(
    %in: tensor<8xi4>, %val: i8, %i: index, %c: index) -> tensor<8xi8> {
  %sw = scf.index_switch %c -> tensor<8xi4>
  case 0 {
    scf.yield %in : tensor<8xi4>
  }
  default {
    scf.yield %in : tensor<8xi4>
  }
  %bytes = builtin.unrealized_conversion_cast %sw : tensor<8xi4> to tensor<8xi8>
  %ret = xla.atomic_rmw %bytes[%i] : tensor<8xi8> {
    ^bb0(%current : i8):
      %m = arith.muli %current, %val : i8
      xla.yield %m : i8
  }
  return %ret : tensor<8xi8>
}
// The address keeps the i8 stride of the cast tensor type.
// CHECK-LABEL: @atomic_rmw_through_index_switch_and_element_cast
// CHECK-NOT:     scf.index_switch
// CHECK:         llvm.getelementptr inbounds %{{.*}} : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
// CHECK-NOT:     scf.index_switch
// CHECK:         llvm.cmpxchg
// CHECK-NOT:     scf.index_switch
// CHECK:         return

// -----

func.func @unused_index_switch_results(%i: index) -> index {
  %ret, %ret2 = scf.index_switch %i -> tensor<8xi32>, tensor<3xf32>
  case 0 {
    %x, %y = "dummy.op1"() : () -> (tensor<8xi32>, tensor<3xf32>)
    scf.yield %x, %y : tensor<8xi32>, tensor<3xf32>
  }
  default {
    %x, %y = "dummy.op2"() : () -> (tensor<8xi32>, tensor<3xf32>)
    scf.yield %x, %y : tensor<8xi32>, tensor<3xf32>
  }
  return %i : index
}
// CHECK-LABEL: func.func @unused_index_switch_results
// CHECK-SAME:      (%[[I:.*]]: index)
// CHECK-NEXT:    scf.index_switch %[[I]]
// CHECK-NEXT:    case 0 {
// CHECK-NEXT:      "dummy.op1"
// CHECK-NEXT:      scf.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    default {
// CHECK-NEXT:      "dummy.op2"
// CHECK-NEXT:    }
// CHECK-NEXT:    return %[[I]] : index

// -----

func.func @transfer_write(%arg0: tensor<43xf32> {xla.slice_index = 1}) -> tensor<43xf32> {
  %c16 = arith.constant 16 : index
  %c22 = arith.constant 22 : index
  %cst = arith.constant dense<[1.0, 2.0]> : vector<2xf32>
  %out = vector.transfer_write %cst, %arg0[%c16] : vector<2xf32>, tensor<43xf32>
  %out2 = vector.transfer_write %cst, %out[%c22] : vector<2xf32>, tensor<43xf32>
  func.return %out2 : tensor<43xf32>
}
// CHECK-LABEL: @transfer_write
// CHECK:           %[[PTR1:.*]] = llvm.getelementptr inbounds %[[BUF:.*]][0, 16]
// CHECK-NEXT:      llvm.store %[[CST:.*]], %[[PTR1]]
// CHECK-NEXT:      %[[PTR2:.*]] = llvm.getelementptr inbounds %[[BUF]][0, 22]
// CHECK-NEXT:      llvm.store %[[CST]], %[[PTR2]]

// -----

func.func @transfer_read(%arg0: tensor<43xf32> {xla.slice_index = 1}) -> vector<2xf32> {
  %c16 = arith.constant 16 : index
  %c0 = arith.constant 0.0 : f32
  %out = vector.transfer_read %arg0[%c16], %c0 : tensor<43xf32>, vector<2xf32>
  func.return %out : vector<2xf32>
}
// CHECK-LABEL: @transfer_read
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %{{.*}}[0, 16]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 4> : !llvm.ptr -> vector<2xf32>

// -----

func.func @transfer_read_alignment(%arg0: tensor<8xi64> {llvm.align = 32 : index}) -> vector<8xi64> {
  %c0 = arith.constant 0 : index
  %c0_i64 = arith.constant 0 : i64
  %0 = vector.transfer_read %arg0[%c0], %c0_i64 {in_bounds = [true]} : tensor<8xi64>, vector<8xi64>
  return %0 : vector<8xi64>
}
// CHECK-LABEL: @transfer_read_alignment(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK:           %[[LOADED:.*]] = llvm.load %[[ARG0]] <alignment = 32> : !llvm.ptr
// CHECK:           return %[[LOADED]] : vector<8xi64>

// -----

func.func @transfer_read_alignment_non_zero_index(%arg0: tensor<16xi64> {llvm.align = 32 : index}) -> vector<8xi64> {
  %c8 = arith.constant 8 : index
  %c0_i64 = arith.constant 0 : i64
  %0 = vector.transfer_read %arg0[%c8], %c0_i64 {in_bounds = [true]} : tensor<16xi64>, vector<8xi64>
  return %0 : vector<8xi64>
}
// CHECK-LABEL: @transfer_read_alignment_non_zero_index(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, 8]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 32> : !llvm.ptr -> vector<8xi64>

// -----

func.func @transfer_read_alignment_partial_offset(%arg0: tensor<16xi64> {llvm.align = 32 : index}) -> vector<2xi64> {
  %c2 = arith.constant 2 : index
  %c0_i64 = arith.constant 0 : i64
  %0 = vector.transfer_read %arg0[%c2], %c0_i64 {in_bounds = [true]} : tensor<16xi64>, vector<2xi64>
  return %0 : vector<2xi64>
}
// CHECK-LABEL: @transfer_read_alignment_partial_offset(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, 2]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 16> : !llvm.ptr -> vector<2xi64>

// -----

#align_map = #xla.indexing_map<"(d0) -> (d0 * 4 + 8), domain: d0 in [0, 3]">
func.func @transfer_read_alignment_apply_indexing(%arg0: tensor<32xf32> {llvm.align = 16 : index}, %idx: index) -> vector<4xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = xla.apply_indexing #align_map(%idx)
  %1 = vector.transfer_read %arg0[%0], %cst {in_bounds = [true]} : tensor<32xf32>, vector<4xf32>
  return %1 : vector<4xf32>
}
// CHECK-LABEL: @transfer_read_alignment_apply_indexing(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK:           %[[IDX:.*]] = xla.apply_indexing
// CHECK:           %[[IDX_I64:.*]] = arith.index_castui %[[IDX]] : index to i64
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[IDX_I64]]]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 16> : !llvm.ptr -> vector<4xf32>

// -----

#align_sym_map = #xla.indexing_map<"(d0)[s0] -> (d0 * 4 + s0), domain: d0 in [0, 3], s0 in [0, 16]">
func.func @transfer_read_alignment_apply_indexing_symbol(
    %arg0: tensor<32xf32> {llvm.align = 16 : index},
    %idx: index, %sym: index) -> vector<4xf32> {
  %c2 = arith.constant 2 : index
  %aligned_sym = arith.shli %sym, %c2 : index
  %cst = arith.constant 0.0 : f32
  %0 = xla.apply_indexing #align_sym_map(%idx)[%aligned_sym]
  %1 = vector.transfer_read %arg0[%0], %cst {in_bounds = [true]} : tensor<32xf32>, vector<4xf32>
  return %1 : vector<4xf32>
}
// CHECK-LABEL: @transfer_read_alignment_apply_indexing_symbol(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK:           %[[IDX:.*]] = xla.apply_indexing
// CHECK:           %[[IDX_I64:.*]] = arith.index_castui %[[IDX]] : index to i64
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[IDX_I64]]]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 16> : !llvm.ptr -> vector<4xf32>

// -----

#align_multi_result_map = #xla.indexing_map<"(d0) -> (d0 + 1, d0 * 4 + 8), domain: d0 in [0, 3]">
func.func @transfer_read_alignment_apply_indexing_multi_result(%arg0: tensor<32xf32> {llvm.align = 16 : index}, %idx: index, %other: tensor<32xf32>) -> (f32, vector<4xf32>) {
  %cst = arith.constant 0.0 : f32
  %0:2 = xla.apply_indexing #align_multi_result_map(%idx)
  %1 = tensor.extract %other[%0#0] : tensor<32xf32>
  %2 = vector.transfer_read %arg0[%0#1], %cst {in_bounds = [true]} : tensor<32xf32>, vector<4xf32>
  return %1, %2 : f32, vector<4xf32>
}
// CHECK-LABEL: @transfer_read_alignment_apply_indexing_multi_result(
// CHECK-SAME:  %[[ARG0:[^:]*]]: !llvm.ptr
// CHECK:           %[[IDX:.*]]:2 = xla.apply_indexing
// CHECK:           %[[IDX_I64:.*]] = arith.index_castui %[[IDX]]#1 : index to i64
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[IDX_I64]]]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 16> : !llvm.ptr -> vector<4xf32>

// -----

#align_max_map = #xla.indexing_map<"(d0) -> (max(d0 * 4, 8)), domain: d0 in [0, 3]">
func.func @transfer_read_alignment_apply_indexing_max(%arg0: tensor<32xf32> {llvm.align = 16 : index}, %idx: index) -> vector<4xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = xla.apply_indexing #align_max_map(%idx)
  %1 = vector.transfer_read %arg0[%0], %cst {in_bounds = [true]} : tensor<32xf32>, vector<4xf32>
  return %1 : vector<4xf32>
}
// CHECK-LABEL: @transfer_read_alignment_apply_indexing_max(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK:           %[[IDX:.*]] = xla.apply_indexing
// CHECK:           %[[IDX_I64:.*]] = arith.index_castui %[[IDX]] : index to i64
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[IDX_I64]]]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 16> : !llvm.ptr -> vector<4xf32>

// -----

#align_mod_min_map = #xla.indexing_map<"(d0) -> (min((d0 * 8) mod 24, 12)), domain: d0 in [0, 7]">
func.func @transfer_read_alignment_apply_indexing_mod_min(%arg0: tensor<32xf32> {llvm.align = 16 : index}, %idx: index) -> vector<4xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = xla.apply_indexing #align_mod_min_map(%idx)
  %1 = vector.transfer_read %arg0[%0], %cst {in_bounds = [true]} : tensor<32xf32>, vector<4xf32>
  return %1 : vector<4xf32>
}
// CHECK-LABEL: @transfer_read_alignment_apply_indexing_mod_min(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK:           %[[IDX:.*]] = xla.apply_indexing
// CHECK:           %[[IDX_I64:.*]] = arith.index_castui %[[IDX]] : index to i64
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[IDX_I64]]]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 16> : !llvm.ptr -> vector<4xf32>

// -----

#align_div_map = #xla.indexing_map<"(d0) -> (d0 floordiv 3), domain: d0 in [0, 11]">
func.func @transfer_read_alignment_apply_indexing_floordiv(%arg0: tensor<32xf32> {llvm.align = 16 : index}, %idx: index) -> vector<4xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = xla.apply_indexing #align_div_map(%idx)
  %1 = vector.transfer_read %arg0[%0], %cst {in_bounds = [true]} : tensor<32xf32>, vector<4xf32>
  return %1 : vector<4xf32>
}
// CHECK-LABEL: @transfer_read_alignment_apply_indexing_floordiv(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK:           %[[IDX:.*]] = xla.apply_indexing
// CHECK:           %[[IDX_I64:.*]] = arith.index_castui %[[IDX]] : index to i64
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[IDX_I64]]]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 4> : !llvm.ptr -> vector<4xf32>

// -----

func.func @transfer_read_alignment_block_arg_index(%arg0: tensor<32xf32> {llvm.align = 16 : index}, %idx: index) -> vector<4xf32> {
  %cst = arith.constant 0.0 : f32
  %0 = vector.transfer_read %arg0[%idx], %cst {in_bounds = [true]} : tensor<32xf32>, vector<4xf32>
  return %0 : vector<4xf32>
}
// CHECK-LABEL: @transfer_read_alignment_block_arg_index(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK:           %[[IDX_I64:.*]] = arith.index_castui %{{.*}} : index to i64
// CHECK:           %[[PTR:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[IDX_I64]]]
// CHECK-NEXT:      llvm.load %[[PTR]] <alignment = 4> : !llvm.ptr -> vector<4xf32>

// -----

#write_align_map = #xla.indexing_map<"(d0) -> (d0 * 4 + 4), domain: d0 in [0, 3]">
func.func @transfer_write_alignment_chained_apply_indexing(%arg0: tensor<32xf32> {llvm.align = 16 : index}, %idx: index) -> tensor<32xf32> {
  %c0 = arith.constant 0 : index
  %v = arith.constant dense<0.0> : vector<4xf32>
  %0 = vector.transfer_write %v, %arg0[%c0] {in_bounds = [true]} : vector<4xf32>, tensor<32xf32>
  %1 = xla.apply_indexing #write_align_map(%idx)
  %2 = vector.transfer_write %v, %0[%1] {in_bounds = [true]} : vector<4xf32>, tensor<32xf32>
  return %2 : tensor<32xf32>
}
// CHECK-LABEL: @transfer_write_alignment_chained_apply_indexing(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK-DAG:       %[[V:.*]] = arith.constant dense<0.000000e+00> : vector<4xf32>
// CHECK:           llvm.store %[[V]], %{{.*}} <alignment = 16> : vector<4xf32>, !llvm.ptr
// CHECK:           %[[IDX:.*]] = xla.apply_indexing
// CHECK:           %[[IDX_I64:.*]] = arith.index_castui %[[IDX]] : index to i64
// CHECK:           %[[GEP:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %[[IDX_I64]]]
// CHECK-NEXT:      llvm.store %[[V]], %[[GEP]] <alignment = 16> : vector<4xf32>, !llvm.ptr

// -----

func.func @transfer_write_alignment(%arg0: tensor<8xi64> {llvm.align = 32 : index}) -> tensor<8xi64> {
  %c0 = arith.constant 0 : index
  %c0_i64 = arith.constant dense<0> : vector<8xi64>
  %0 = vector.transfer_write %c0_i64, %arg0[%c0] {in_bounds = [true]} : vector<8xi64>, tensor<8xi64>
  return %0 : tensor<8xi64>
}
// CHECK-LABEL: @transfer_write_alignment(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK-DAG:       %[[C0_I64:.*]] = arith.constant dense<0> : vector<8xi64>
// CHECK:           llvm.store %[[C0_I64]], %[[ARG0]] <alignment = 32> : vector<8xi64>, !llvm.ptr

// -----

func.func @transfer_write_alignment_non_zero_index(%arg0: tensor<8xi64> {llvm.align = 32 : index}) -> tensor<8xi64> {
  %c8 = arith.constant 8 : index
  %c0_i64 = arith.constant dense<0> : vector<8xi64>
  %0 = vector.transfer_write %c0_i64, %arg0[%c8] {in_bounds = [true]} : vector<8xi64>, tensor<8xi64>
  return %0 : tensor<8xi64>
}
// CHECK-LABEL: @transfer_write_alignment_non_zero_index(
// CHECK-SAME:  %[[ARG0:.*]]: !llvm.ptr
// CHECK-DAG:       %[[C0_I64:.*]] = arith.constant dense<0> : vector<8xi64>
// CHECK:           %[[GEP:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, 8] :
// CHECK-SAME:        !llvm.array<8 x i64>
// CHECK:           llvm.store %[[C0_I64]], %[[GEP]] <alignment = 32> : vector<8xi64>, !llvm.ptr

// -----

func.func @transfer_read_non_entry_block_arg(
    %arg0: tensor<8xi64> {llvm.align = 32 : index},
    %cond: i1, %p0: !llvm.ptr, %p1: !llvm.ptr) -> vector<8xi64> {
  llvm.cond_br %cond,
      ^bb2(%p0, %p1, %p0, %p1, %p0 : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr),
      ^bb1
^bb1:
  "dummy.side_effect"() : () -> ()
  llvm.br ^bb2(%p1, %p0, %p1, %p0, %p1 : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
^bb2(%bb0: !llvm.ptr, %bb1: !llvm.ptr, %bb2: !llvm.ptr, %bb3: !llvm.ptr, %bb4: !llvm.ptr):
  "dummy.use"(%bb0, %bb1, %bb2, %bb3, %bb4)
      : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
  %c0 = arith.constant 0 : index
  %c0_i64 = arith.constant 0 : i64
  %t0 = builtin.unrealized_conversion_cast %bb0 : !llvm.ptr to tensor<8xi64>
  %t4 = builtin.unrealized_conversion_cast %bb4 : !llvm.ptr to tensor<8xi64>
  %v0 = vector.transfer_read %t0[%c0], %c0_i64 {in_bounds = [true]} : tensor<8xi64>, vector<8xi64>
  %v4 = vector.transfer_read %t4[%c0], %c0_i64 {in_bounds = [true]} : tensor<8xi64>, vector<8xi64>
  %sum = arith.addi %v0, %v4 : vector<8xi64>
  return %sum : vector<8xi64>
}
// CHECK-LABEL: @transfer_read_non_entry_block_arg(
// CHECK:         ^bb2(%[[BB0:.*]]: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %[[BB4:.*]]: !llvm.ptr):
// CHECK:           llvm.load %[[BB0]] <alignment = 8> : !llvm.ptr -> vector<8xi64>
// CHECK-NEXT:      llvm.load %[[BB4]] <alignment = 8> : !llvm.ptr -> vector<8xi64>

// -----

func.func @transfer_read_scf_if_mismatched_alignment(
    %cond: i1,
    %arg0: tensor<16xi64> {llvm.align = 32 : index},
    %arg1: tensor<16xi64> {llvm.align = 16 : index}) -> vector<2xi64> {
  %t = scf.if %cond -> tensor<16xi64> {
    scf.yield %arg0 : tensor<16xi64>
  } else {
    scf.yield %arg1 : tensor<16xi64>
  }
  %c0 = arith.constant 0 : index
  %c0_i64 = arith.constant 0 : i64
  %0 = vector.transfer_read %t[%c0], %c0_i64 {in_bounds = [true]} : tensor<16xi64>, vector<2xi64>
  return %0 : vector<2xi64>
}
// CHECK-LABEL: @transfer_read_scf_if_mismatched_alignment(
// CHECK:           llvm.load %{{.*}} <alignment = 16> : !llvm.ptr -> vector<2xi64>

// -----

func.func @transfer_alignment_scf_for(
    %arg0: tensor<64xi4> {llvm.align = 16 : index},
    %arg1: tensor<64xi4> {llvm.align = 16 : index}) -> tensor<64xi4> {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %c0_i4 = arith.constant 0 : i4
  %out = scf.for %iv = %c0 to %c64 step %c8 iter_args(%acc = %arg1) -> (tensor<64xi4>) {
    %v = vector.transfer_read %arg0[%iv], %c0_i4 {in_bounds = [true]} : tensor<64xi4>, vector<8xi4>
    %w = vector.transfer_write %v, %acc[%iv] {in_bounds = [true]} : vector<8xi4>, tensor<64xi4>
    scf.yield %w : tensor<64xi4>
  }
  return %out : tensor<64xi4>
}
// CHECK-LABEL: @transfer_alignment_scf_for(
// CHECK:           %[[LD:.*]] = llvm.load %{{.*}} <alignment = 4> : !llvm.ptr -> i32
// CHECK:           llvm.store %[[LD]], %{{.*}} <alignment = 4> : i32, !llvm.ptr

// -----

#div_mod_map = #xla.indexing_map<"(d0) -> ((d0 floordiv 2) + (d0 mod 16)), domain: d0 in [0, 63]">
func.func @transfer_alignment_div_mod_shl(
    %arg0: tensor<64xi4> {llvm.align = 16 : index}, %tid: index) -> vector<8xi4> {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c0_i4 = arith.constant 0 : i4
  %shifted = arith.shli %tid, %c3 : index
  %scaled = arith.muli %shifted, %c2 : index
  %idx = xla.apply_indexing #div_mod_map(%scaled)
  %v = vector.transfer_read %arg0[%idx], %c0_i4 {in_bounds = [true]} : tensor<64xi4>, vector<8xi4>
  return %v : vector<8xi4>
}
// CHECK-LABEL: @transfer_alignment_div_mod_shl(
// CHECK:           llvm.load %{{.*}} <alignment = 4> : !llvm.ptr -> i32

// -----

module {
  llvm.mlir.global private @raw_shmem() {addr_space = 3 : i32} : !llvm.array<32 x i8>
  llvm.mlir.global private @aligned_shmem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<32 x i8>

  func.func @transfer_alignment_global_ops() -> (vector<8xi4>, vector<8xi4>, vector<2xi64>) {
    %c0 = arith.constant 0 : index
    %c0_i4 = arith.constant 0 : i4
    %c0_i64 = arith.constant 0 : i64
    %raw_ptr3 = llvm.mlir.addressof @raw_shmem : !llvm.ptr<3>
    %raw_ptr = llvm.addrspacecast %raw_ptr3 : !llvm.ptr<3> to !llvm.ptr
    %raw_t = builtin.unrealized_conversion_cast %raw_ptr : !llvm.ptr to tensor<64xi4>
    %v_raw = vector.transfer_read %raw_t[%c0], %c0_i4 {in_bounds = [true]} : tensor<64xi4>, vector<8xi4>

    %al_ptr3 = llvm.mlir.addressof @aligned_shmem : !llvm.ptr<3>
    %al_ptr = llvm.addrspacecast %al_ptr3 : !llvm.ptr<3> to !llvm.ptr
    %al_t = builtin.unrealized_conversion_cast %al_ptr : !llvm.ptr to tensor<64xi4>
    %v_al = vector.transfer_read %al_t[%c0], %c0_i4 {in_bounds = [true]} : tensor<64xi4>, vector<8xi4>

    %cst = arith.constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xi64>
    %v_cst = vector.transfer_read %cst[%c0], %c0_i64 {in_bounds = [true]} : tensor<8xi64>, vector<2xi64>
    return %v_raw, %v_al, %v_cst : vector<8xi4>, vector<8xi4>, vector<2xi64>
  }
}
// CHECK-LABEL: @transfer_alignment_global_ops(
// CHECK:           llvm.load %{{.*}} <alignment = 1> : !llvm.ptr -> i32
// CHECK:           llvm.load %{{.*}} <alignment = 16> : !llvm.ptr -> i32
// CHECK:           llvm.load %{{.*}} <alignment = 8> : !llvm.ptr -> vector<2xi64>

// -----

func.func @int4_constant(%arg0: tensor<3xi4>, %arg1: index) -> i4 {
  %cst = arith.constant dense<[1, 2, 3]> : tensor<3xi4>
  %extracted = tensor.extract %arg0[%arg1] : tensor<3xi4>
  %extracted_0 = tensor.extract %cst[%arg1] : tensor<3xi4>
  %0 = arith.addi %extracted, %extracted_0 : i4
  return %0 : i4
}
// CHECK: llvm.mlir.global private constant
// CHECK-SAME: dense<[33, 3]>
// CHECK-LABEL: @int4_constant

// -----

func.func @for_op(%arg0: tensor<500xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index

  %cst = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
  %for:2 = scf.for %i = %c0 to %c2 step %c1
      iter_args(%cst_ = %cst, %arg_ = %arg0)
        -> (vector<4xf32>, tensor<500xf32>) {
    %nested_for:2 = scf.for %j = %c0 to %c2 step %c1
        iter_args(%cst__ = %cst_, %arg__ = %arg_)
          -> (vector<4xf32>, tensor<500xf32>) {
      %index = arith.addi %i, %j : index
      %tensor_elem = tensor.extract %arg__[%index] : tensor<500xf32>
      %vector_elem = vector.extract %cst__[%index] : f32 from vector<4xf32>
      %sum = arith.addf %tensor_elem, %vector_elem : f32
      %v_update = vector.insert %sum, %cst__[%index] : f32 into vector<4xf32>
      %t_update = tensor.insert %sum into %arg__[%index] : tensor<500xf32>
      scf.yield %v_update, %t_update : vector<4xf32>, tensor<500xf32>
    }
    scf.yield %nested_for#0, %nested_for#1 : vector<4xf32>, tensor<500xf32>
  }
  %result = tensor.extract %for#1[%c0] : tensor<500xf32>
  func.return %result : f32
}

// CHECK-LABEL: @for_op
// CHECK:  scf.for {{.*}} -> (vector<4xf32>) {
// CHECK-NEXT:  scf.for {{.*}} -> (vector<4xf32>) {

// -----

func.func @f4_constant(%arg0: tensor<3xf4E2M1FN>, %arg1: index) -> f4E2M1FN {
  %cst = arith.constant dense<[0.5, -0.5, 2.5]> : tensor<3xf4E2M1FN>
  %extracted = tensor.extract %arg0[%arg1] : tensor<3xf4E2M1FN>
  %extracted_0 = tensor.extract %cst[%arg1] : tensor<3xf4E2M1FN>
  %0 = arith.addf %extracted, %extracted_0 : f4E2M1FN
  return %0 : f4E2M1FN
}
// CHECK: llvm.mlir.global private constant
// CHECK-SAME: dense<[-111, 4]>
// CHECK-LABEL: @f4_constant

// -----

func.func @transfer_read_f4(%arg0: tensor<43xf4E2M1FN> {xla.slice_index = 1}) -> vector<2xf4E2M1FN> {
  %c16 = arith.constant 16 : index
  %c0 = arith.constant 0.0 : f4E2M1FN
  %out = vector.transfer_read %arg0[%c16], %c0 : tensor<43xf4E2M1FN>, vector<2xf4E2M1FN>
  func.return %out : vector<2xf4E2M1FN>
}
// CHECK-LABEL: @transfer_read_f4
// CHECK: %[[PTR:.*]] = llvm.getelementptr inbounds %{{.*}}[0, 8] :
// CHECK-SAME: (!llvm.ptr) -> !llvm.ptr, !llvm.array<22 x i8>
// CHECK: %[[LD:.*]] = llvm.load %[[PTR]] <alignment = 1> : !llvm.ptr -> i8
// CHECK: %[[VEC:.*]] = llvm.bitcast %[[LD]] : i8 to vector<2xi4>
// CHECK: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[VEC]] : vector<2xi4> to vector<2xf4E2M1FN>
// CHECK: return %[[OUT]] : vector<2xf4E2M1FN>

// -----

func.func @transfer_write_f4(%arg0: tensor<43xf4E2M1FN> {xla.slice_index = 1},
                             %arg1: vector<2xf4E2M1FN>) -> tensor<43xf4E2M1FN> {
  %c10 = arith.constant 10 : index
  %out = vector.transfer_write %arg1, %arg0[%c10] : vector<2xf4E2M1FN>, tensor<43xf4E2M1FN>
  func.return %out : tensor<43xf4E2M1FN>
}
// CHECK-LABEL: @transfer_write_f4
// CHECK: %[[PTR:.*]] = llvm.getelementptr inbounds %arg0[0, 5] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<22 x i8>
// CHECK: %[[OUT:.*]] = builtin.unrealized_conversion_cast %{{.*}} : vector<2xf4E2M1FN> to vector<2xi4>
// CHECK: %[[INT:.*]] = llvm.bitcast %[[OUT]] : vector<2xi4> to i8
// CHECK: llvm.store %[[INT]], %[[PTR]] <alignment = 1> : i8, !llvm.ptr

// -----

func.func @get_dynamic_dim_size(%arg0: tensor<512xf32>) -> i32 {
  %0 = xla.get_dynamic_dim_size %arg0 1 : tensor<512xf32>
  func.return %0 : i32
}
// CHECK-LABEL: @get_dynamic_dim_size
// CHECK: llvm.mlir.constant(2052 : i64) : i64

// -----

func.func @get_dynamic_dim_size_sub_byte_width(%arg0: tensor<512xi4>) -> i32 {
  %0 = xla.get_dynamic_dim_size %arg0 1 : tensor<512xi4>
  func.return %0 : i32
}
// CHECK-LABEL: @get_dynamic_dim_size_sub_byte_width
// CHECK: llvm.mlir.constant(260 : i64) : i64

// -----

func.func @get_dynamic_dim_size_unaligned(%arg0: tensor<7xf16>) -> i32 {
  %0 = xla.get_dynamic_dim_size %arg0 1 : tensor<7xf16>
  func.return %0 : i32
}
// CHECK-LABEL: @get_dynamic_dim_size_unaligned
// CHECK: llvm.mlir.constant(18 : i64) : i64
// CHECK: llvm.load %{{.*}} <alignment = 1> : !llvm.ptr -> i32

// -----

func.func @get_dynamic_dim_size_unaligned_odd(%arg0: tensor<3xi8>) -> i32 {
  %0 = xla.get_dynamic_dim_size %arg0 0 : tensor<3xi8>
  func.return %0 : i32
}
// CHECK-LABEL: @get_dynamic_dim_size_unaligned_odd
// CHECK: llvm.mlir.constant(3 : i64) : i64
// CHECK: llvm.load %{{.*}} <alignment = 1> : !llvm.ptr -> i32

// -----

func.func @set_dynamic_dim_size(%arg0: tensor<512xf32>, %size: i32) -> tensor<512xf32> {
  %0 = xla.set_dynamic_dim_size %size into %arg0[1] : tensor<512xf32>
  func.return %0 : tensor<512xf32>
}
// CHECK-LABEL: @set_dynamic_dim_size
// CHECK: llvm.mlir.constant(2052 : i64) : i64
// CHECK: llvm.store %{{.*}}, %{{.*}} <alignment = 4> : i32, !llvm.ptr

// -----

func.func @set_dynamic_dim_size_unaligned_sub_byte(%arg0: tensor<5xi4>, %size: i32) -> tensor<5xi4> {
  %0 = xla.set_dynamic_dim_size %size into %arg0[0] : tensor<5xi4>
  func.return %0 : tensor<5xi4>
}
// CHECK-LABEL: @set_dynamic_dim_size_unaligned_sub_byte
// CHECK-SAME:    (%[[ARG0:.*]]: !llvm.ptr, %[[SIZE:.*]]: i32)
// CHECK-CPU:     llvm.mlir.constant(3 : i64) : i64
// CHECK-CPU:     llvm.store %{{.*}}, %{{.*}} <alignment = 1> : i32, !llvm.ptr
// CHECK-GPU-DAG: %[[MASK:.*]] = llvm.mlir.constant(16777215 : i32) : i32
// CHECK-GPU-DAG: %[[SHIFT24:.*]] = llvm.mlir.constant(24 : i32) : i32
// CHECK-GPU-DAG: %[[SHIFT8:.*]] = llvm.mlir.constant(8 : i32) : i32
// CHECK-GPU-DAG: %[[SHIFT16:.*]] = llvm.mlir.constant(16 : i32) : i32
// CHECK-GPU-DAG: %[[TAIL_OFF:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK-GPU-DAG: %[[TOP_OFF:.*]] = llvm.mlir.constant(6 : i64) : i64
// CHECK-GPU:     %[[SHL:.*]] = llvm.shl %[[SIZE]], %[[SHIFT24]] : i32
// CHECK-GPU:     %[[INIT:.*]] = llvm.load %[[ARG0]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU:     scf.while (%[[CUR:.*]] = %[[INIT]]) : (i32) -> i32 {
// CHECK-GPU:       %[[KEPT:.*]] = llvm.and %[[CUR]], %[[MASK]] : i32
// CHECK-GPU:       %[[NEW:.*]] = llvm.or %[[KEPT]], %[[SHL]] : i32
// CHECK-GPU:       llvm.cmpxchg %[[ARG0]], %[[CUR]], %[[NEW]] monotonic monotonic : !llvm.ptr, i32
// CHECK-GPU:       scf.condition
// CHECK-GPU:     }
// CHECK-GPU:     %[[TAIL_INT:.*]] = llvm.add %{{.*}}, %[[TAIL_OFF]] : i64
// CHECK-GPU:     %[[TAIL_PTR:.*]] = llvm.inttoptr %[[TAIL_INT]] : i64 to !llvm.ptr
// CHECK-GPU:     %[[HIGH_SHIFTED:.*]] = llvm.lshr %[[SIZE]], %[[SHIFT8]] : i32
// CHECK-GPU:     %[[LOW_I16:.*]] = llvm.trunc %[[HIGH_SHIFTED]] : i32 to i16
// CHECK-GPU:     llvm.store %[[LOW_I16]], %[[TAIL_PTR]] <alignment = 2> : i16, !llvm.ptr
// CHECK-GPU:     %[[TOP_SHIFTED:.*]] = llvm.lshr %[[HIGH_SHIFTED]], %[[SHIFT16]] : i32
// CHECK-GPU:     %[[TOP_I8:.*]] = llvm.trunc %[[TOP_SHIFTED]] : i32 to i8
// CHECK-GPU:     %[[TOP_INT:.*]] = llvm.add %{{.*}}, %[[TOP_OFF]] : i64
// CHECK-GPU:     %[[TOP_PTR:.*]] = llvm.inttoptr %[[TOP_INT]] : i64 to !llvm.ptr
// CHECK-GPU:     llvm.store %[[TOP_I8]], %[[TOP_PTR]] <alignment = 1> : i8, !llvm.ptr
// CHECK-HOPPER-LABEL: @set_dynamic_dim_size_unaligned_sub_byte
// CHECK-HOPPER-SAME: (%[[ARG0:.*]]: !llvm.ptr,
// CHECK-HOPPER: %[[INIT:.*]] = llvm.load %[[ARG0]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-HOPPER-NEXT: scf.while (%[[CUR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-HOPPER: llvm.cmpxchg %[[ARG0]], %[[CUR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX908-MI100-LABEL: @set_dynamic_dim_size_unaligned_sub_byte
// CHECK-GFX908-MI100-SAME: (%[[ARG0:.*]]: !llvm.ptr,
// CHECK-GFX908-MI100: %[[INIT:.*]] = llvm.load %[[ARG0]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX908-MI100-NEXT: scf.while (%[[CUR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GFX908-MI100: llvm.cmpxchg %[[ARG0]], %[[CUR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-GFX942-MI300-LABEL: @set_dynamic_dim_size_unaligned_sub_byte
// CHECK-GFX942-MI300-SAME: (%[[ARG0:.*]]: !llvm.ptr,
// CHECK-GFX942-MI300: %[[INIT:.*]] = llvm.load %[[ARG0]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX942-MI300-NEXT: scf.while (%[[CUR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GFX942-MI300: llvm.cmpxchg %[[ARG0]], %[[CUR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32
// CHECK-BMG-LABEL: @set_dynamic_dim_size_unaligned_sub_byte
// CHECK-BMG-SAME: (%[[ARG0:.*]]: !llvm.ptr,
// CHECK-BMG: %[[INIT:.*]] = llvm.load %[[ARG0]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-BMG-NEXT: scf.while (%[[CUR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-BMG: llvm.cmpxchg %[[ARG0]], %[[CUR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32

// -----

func.func @set_dynamic_dim_size_unaligned_sub_byte_misalign1(%arg0: tensor<9xi4>, %size: i32) -> tensor<9xi4> {
  %0 = xla.set_dynamic_dim_size %size into %arg0[0] : tensor<9xi4>
  func.return %0 : tensor<9xi4>
}
// CHECK-LABEL: @set_dynamic_dim_size_unaligned_sub_byte_misalign1
// CHECK-CPU:     llvm.mlir.constant(5 : i64) : i64
// CHECK-CPU:     llvm.store %{{.*}}, %{{.*}} <alignment = 1> : i32, !llvm.ptr
// CHECK-GPU-DAG: %[[WORD_OFF:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK-GPU-DAG: %[[MASK:.*]] = llvm.mlir.constant(255 : i32) : i32
// CHECK-GPU-DAG: %[[SHIFT8:.*]] = llvm.mlir.constant(8 : i32) : i32
// CHECK-GPU-DAG: %[[TAIL_OFF:.*]] = llvm.mlir.constant(8 : i64) : i64
// CHECK-GPU-DAG: %[[SHIFT24:.*]] = llvm.mlir.constant(24 : i32) : i32
// CHECK-GPU:     %[[WORD_INT:.*]] = llvm.add %{{.*}}, %[[WORD_OFF]] : i64
// CHECK-GPU:     %[[WORD_PTR:.*]] = llvm.inttoptr %[[WORD_INT]] : i64 to !llvm.ptr
// CHECK-GPU:     %[[INIT:.*]] = llvm.load %[[WORD_PTR]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU-NEXT: scf.while (%[[CUR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GPU:     llvm.cmpxchg %[[WORD_PTR]], %[[CUR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32
// CHECK-GPU:     llvm.add %{{.*}}, %[[TAIL_OFF]] : i64
// CHECK-GPU:     llvm.store %{{.*}}, %{{.*}} <alignment = 1> : i8, !llvm.ptr
// CHECK-GFX942-MI300-LABEL: @set_dynamic_dim_size_unaligned_sub_byte_misalign1
// CHECK-GFX942-MI300: %[[WORD_PTR:.*]] = llvm.inttoptr %{{.*}} : i64 to !llvm.ptr
// CHECK-GFX942-MI300: %[[INIT:.*]] = llvm.load %[[WORD_PTR]] atomic syncscope("agent-one-as") monotonic <alignment = 4> : !llvm.ptr -> i32
// CHECK-GFX942-MI300-NEXT: scf.while (%[[CUR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GFX942-MI300: llvm.cmpxchg %[[WORD_PTR]], %[[CUR]], %{{.*}} syncscope("agent-one-as") monotonic monotonic : !llvm.ptr, i32

// -----

func.func @set_dynamic_dim_size_unaligned_sub_byte_misalign2(%arg0: tensor<3xi4>, %size: i32) -> tensor<3xi4> {
  %0 = xla.set_dynamic_dim_size %size into %arg0[0] : tensor<3xi4>
  func.return %0 : tensor<3xi4>
}
// CHECK-LABEL: @set_dynamic_dim_size_unaligned_sub_byte_misalign2
// CHECK-SAME:    (%[[ARG0:.*]]: !llvm.ptr,
// CHECK-CPU:     llvm.mlir.constant(2 : i64) : i64
// CHECK-CPU:     llvm.store %{{.*}}, %{{.*}} <alignment = 1> : i32, !llvm.ptr
// CHECK-GPU-DAG: %[[MASK:.*]] = llvm.mlir.constant(65535 : i32) : i32
// CHECK-GPU-DAG: %[[SHIFT16:.*]] = llvm.mlir.constant(16 : i32) : i32
// CHECK-GPU-DAG: %[[TAIL_OFF:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK-GPU:     %[[INIT:.*]] = llvm.load %[[ARG0]] atomic unordered <alignment = 4> : !llvm.ptr -> i32
// CHECK-GPU-NEXT: scf.while (%[[CUR:.*]] = %[[INIT]]) : (i32) -> i32
// CHECK-GPU:     llvm.cmpxchg %[[ARG0]], %[[CUR]], %{{.*}} monotonic monotonic : !llvm.ptr, i32
// CHECK-GPU:     llvm.add %{{.*}}, %[[TAIL_OFF]] : i64
// CHECK-GPU:     llvm.store %{{.*}}, %{{.*}} <alignment = 2> : i16, !llvm.ptr

// -----

func.func @set_dynamic_dim_size_sub_byte_dim1(%arg0: tensor<5xi4>, %size: i32) -> tensor<5xi4> {
  %0 = xla.set_dynamic_dim_size %size into %arg0[1] : tensor<5xi4>
  func.return %0 : tensor<5xi4>
}
// CHECK-LABEL: @set_dynamic_dim_size_sub_byte_dim1
// CHECK-NOT:     llvm.cmpxchg
// CHECK:         llvm.mlir.constant(7 : i64) : i64
// CHECK:         llvm.store %{{.*}}, %{{.*}} <alignment = 1> : i32, !llvm.ptr

// -----

func.func @set_dynamic_dim_size_aligned_sub_byte(%arg0: tensor<8xi4>, %size: i32) -> tensor<8xi4> {
  %0 = xla.set_dynamic_dim_size %size into %arg0[0] : tensor<8xi4>
  func.return %0 : tensor<8xi4>
}
// CHECK-LABEL: @set_dynamic_dim_size_aligned_sub_byte
// CHECK-NOT:     llvm.cmpxchg
// CHECK:         llvm.mlir.constant(4 : i64) : i64
// CHECK:         llvm.store %{{.*}}, %{{.*}} <alignment = 4> : i32, !llvm.ptr

// -----

func.func @set_dynamic_dim_size_before_sub_byte_insert(
    %arg0: tensor<5xi4>, %size: i32, %val: i4, %idx: index, %cond0: i1,
    %cond1: i1) -> tensor<5xi4> {
  %with_dim = scf.if %cond0 -> (tensor<5xi4>) {
    %updated = xla.set_dynamic_dim_size %size into %arg0[0] : tensor<5xi4>
    scf.yield %updated : tensor<5xi4>
  } else {
    scf.yield %arg0 : tensor<5xi4>
  }
  %res = scf.if %cond1 -> (tensor<5xi4>) {
    %ins = tensor.insert %val into %with_dim[%idx] : tensor<5xi4>
    scf.yield %ins : tensor<5xi4>
  } else {
    scf.yield %with_dim : tensor<5xi4>
  }
  func.return %res : tensor<5xi4>
}
// CHECK-LABEL: @set_dynamic_dim_size_before_sub_byte_insert
// CHECK: scf.if %{{.*}} {
// CHECK-GPU:   llvm.cmpxchg
// CHECK-CPU:   llvm.store %{{.*}}, %{{.*}} <alignment = 1> : i32, !llvm.ptr
// CHECK: }
// CHECK: scf.if %{{.*}} {
// CHECK-GPU: llvm.cmpxchg
// CHECK-CPU: llvm.store
// CHECK: return

// -----

func.func @get_destination_buffer_through_cast(
    %arg0: tensor<2x4xf32>, %val: f32, %idx: index) -> tensor<2x4xf32> {
  %flat = builtin.unrealized_conversion_cast %arg0 : tensor<2x4xf32> to tensor<8xf32>
  %ins = tensor.insert %val into %flat[%idx] : tensor<8xf32>
  %res = builtin.unrealized_conversion_cast %ins : tensor<8xf32> to tensor<2x4xf32>
  func.return %res : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @get_destination_buffer_through_cast(
// CHECK-SAME:    %[[ARG0:.*]]: !llvm.ptr,
// CHECK:         %[[GEP:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x f32>
// CHECK:         llvm.store %{{.*}}, %[[GEP]] : f32, !llvm.ptr
// CHECK:         return

// -----

func.func @get_destination_buffer_through_atomic_rmw(
    %arg0: tensor<8xf32>, %val: f32, %idx: index) -> tensor<8xf32> {
  %rmw = xla.atomic_rmw %arg0[%idx] : tensor<8xf32> {
    ^bb0(%cur: f32):
      %add = arith.addf %cur, %val : f32
      xla.yield %add : f32
  }
  %ins = tensor.insert %val into %rmw[%idx] : tensor<8xf32>
  func.return %ins : tensor<8xf32>
}
// CHECK-LABEL: func.func @get_destination_buffer_through_atomic_rmw(
// CHECK-SAME:    %[[ARG0:.*]]: !llvm.ptr,
// CHECK-GPU:     llvm.atomicrmw ignore_denormal_mode fadd
// CHECK-CPU:     llvm.cmpxchg
// CHECK:         %[[GEP:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x f32>
// CHECK:         llvm.store %{{.*}}, %[[GEP]] : f32, !llvm.ptr
// CHECK:         return

// -----

func.func @get_destination_buffer_through_atomic_store(
    %arg0: tensor<8xf32>, %val: f32, %idx: index) -> tensor<8xf32> {
  %st = xla.atomic_store %val into %arg0[%idx] : tensor<8xf32>
  %ins = tensor.insert %val into %st[%idx] : tensor<8xf32>
  func.return %ins : tensor<8xf32>
}
// CHECK-LABEL: func.func @get_destination_buffer_through_atomic_store(
// CHECK-SAME:    %[[ARG0:.*]]: !llvm.ptr,
// CHECK-GPU:     llvm.store %{{.*}}, %{{.*}} atomic unordered <alignment = 4> : f32, !llvm.ptr
// CHECK-CPU:     llvm.store %{{.*}}, %{{.*}} atomic monotonic <alignment = 4> : f32, !llvm.ptr
// CHECK:         %[[GEP:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x f32>
// CHECK:         llvm.store %{{.*}}, %[[GEP]] : f32, !llvm.ptr
// CHECK:         return

// -----

func.func @f6_store(%arg: tensor<10xf6E2M3FN>, %v: f6E2M3FN, %i: index)
    -> tensor<10xf6E2M3FN> {
  %r = tensor.insert %v into %arg[%i] : tensor<10xf6E2M3FN>
  return %r : tensor<10xf6E2M3FN>
}

// CHECK-LABEL: @f6_store(
// CHECK-SAME:      %[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: f6E2M3FN, %[[ARG2:.*]]: index) {
// CHECK:         %[[GEP:.*]] = llvm.getelementptr inbounds %[[ARG0]][0, %{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<10 x i6>
// CHECK:         %[[BITS:.*]] = arith.bitcast %[[ARG1]] : f6E2M3FN to i6
// CHECK:         %[[EXT:.*]] = arith.extui %[[BITS]] : i6 to i8
// CHECK:         llvm.store %[[EXT]], %[[GEP]] : i8, !llvm.ptr
// CHECK:         return
