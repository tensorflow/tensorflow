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
// RUN: xla-opt %s -split-input-file --triton-xla-pipeline='target=9.0 num-warps=1' \
// RUN:   | FileCheck %s
// RUN: xla-opt %s -split-input-file --triton-xla-pipeline='target=gfx950 num-warps=1' \
// RUN:   | FileCheck %s

func.func @negf_f16(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>) {
  %in = triton_xla.extract from %arg0
      as memref<64xf16, #xtile.layout<[0]>>
      [0] [64] [1] : tensor<64xf16>
  %neg = arith.negf %in : tensor<64xf16>
  triton_xla.insert %neg into %arg1
      as memref<64xf16, #xtile.layout<[0]>>
      [0] [64] [1] : tensor<64xf16>
  func.return
}
// CHECK-LABEL: llvm.func @negf_f16
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.fneg {{.*}} : f16
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.return

// -----

func.func @negf_bf16(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>) {
  %in = triton_xla.extract from %arg0
      as memref<64xbf16, #xtile.layout<[0]>>
      [0] [64] [1] : tensor<64xbf16>
  %neg = arith.negf %in : tensor<64xbf16>
  triton_xla.insert %neg into %arg1
      as memref<64xbf16, #xtile.layout<[0]>>
      [0] [64] [1] : tensor<64xbf16>
  func.return
}
// CHECK-LABEL: llvm.func @negf_bf16
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.fneg {{.*}} : bf16
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.return

// -----

func.func @negf_f32(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
  %in = triton_xla.extract from %arg0
      as memref<64xf32, #xtile.layout<[0]>>
      [0] [64] [1] : tensor<64xf32>
  %neg = arith.negf %in : tensor<64xf32>
  triton_xla.insert %neg into %arg1
      as memref<64xf32, #xtile.layout<[0]>>
      [0] [64] [1] : tensor<64xf32>
  func.return
}
// CHECK-LABEL: llvm.func @negf_f32
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.fneg {{.*}} : f32
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.return

// -----

func.func @negf_f64(%arg0: !tt.ptr<f64>, %arg1: !tt.ptr<f64>) {
  %in = triton_xla.extract from %arg0
      as memref<64xf64, #xtile.layout<[0]>>
      [0] [64] [1] : tensor<64xf64>
  %neg = arith.negf %in : tensor<64xf64>
  triton_xla.insert %neg into %arg1
      as memref<64xf64, #xtile.layout<[0]>>
      [0] [64] [1] : tensor<64xf64>
  func.return
}
// CHECK-LABEL: llvm.func @negf_f64
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.fneg {{.*}} : f64
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.return

// -----

func.func @negf_scalar_f32(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
  %in = tt.load %arg0 : !tt.ptr<f32>
  %neg = arith.negf %in : f32
  tt.store %arg1, %neg : !tt.ptr<f32>
  func.return
}
// CHECK-LABEL: llvm.func @negf_scalar_f32
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.fneg {{.*}} : f32
// CHECK-NOT:   llvm.fsub
// CHECK:       llvm.return
