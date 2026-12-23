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
// RUN: mlir-hlo-opt %s -split-input-file -buffer-deallocation -verify-diagnostics

// Verifies that cloning an unknown-origin memref argument returns an error
// instead of inserting a fallback allocation.
func.func @clone_unknown_origin_arg(%arg: memref<?xf32>, %cond: i1, %n: index) -> memref<?xf32> {
  %res = scf.if %cond -> (memref<?xf32>) {
    // expected-error @+1 {{allocations without compatible clone ops are not supported}}
    scf.yield %arg : memref<?xf32>
  } else {
    %local = memref.alloc(%n) : memref<?xf32>
    scf.yield %local : memref<?xf32>
  }
  return %res : memref<?xf32>
}
