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
// RUN: mlir-interpreter-runner %s -run-all | FileCheck %s

func.func @for() -> memref<4xi64> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %alloc = memref.alloc() : memref<4xi64>
  scf.for %i = %c0 to %c4 step %c2 {
    %1 = arith.index_cast %i: index to i64
    memref.store %1, %alloc[%i]: memref<4xi64>
  }
  return %alloc : memref<4xi64>
}

// CHECK-LABEL: @for
// CHECK: Results
// CHECK-NEXT{LITERAL}: [0, 0, 2, 0]

func.func @nested() -> memref<2x2xindex> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %alloc = memref.alloc() : memref<2x2xindex>
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c2 step %c1 {
      memref.store %c1, %alloc[%i, %j]: memref<2x2xindex>
    }
  }
  return %alloc : memref<2x2xindex>
}

// CHECK-LABEL: @nested
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: [[1, 1], [1, 1]]

func.func @iter_arg() -> index {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %sum = scf.for %i = %c0 to %c4 step %c1 iter_args(%x = %c1) -> index {
    %sum = arith.addi %i, %x : index
    scf.yield %sum : index
  }
  return %sum : index
}

// CHECK-LABEL: @iter_arg
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i64: 7

func.func @int32() -> memref<4xi32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %alloc = memref.alloc() : memref<4xi32>
  scf.for %i = %c0 to %c4 step %c1 : i32 {
    %index = arith.index_cast %i : i32 to index
    memref.store %i, %alloc[%index]: memref<4xi32>
  }
  return %alloc : memref<4xi32>
}

// CHECK-LABEL: int32
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: <4xi32>: [0, 1, 2, 3]

func.func @int16() -> memref<4xi16> {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c4 = arith.constant 4 : i16
  %alloc = memref.alloc() : memref<4xi16>
  scf.for %i = %c0 to %c4 step %c1 : i16 {
    %index = arith.index_cast %i : i16 to index
    memref.store %i, %alloc[%index]: memref<4xi16>
  }
  return %alloc : memref<4xi16>
}

// CHECK-LABEL: int16
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: <4xi16>: [0, 1, 2, 3]

func.func @zero_trip() -> (i32, i32) {
  %c4 = arith.constant 4 : i32
  %c2 = arith.constant 2 : i32
  %c1 = arith.constant 1 : i32
  %init = arith.constant 99 : i32
  %eq = scf.for %i = %c4 to %c4 step %c1 iter_args(%acc = %init) -> (i32) : i32 {
    %next = arith.addi %acc, %i : i32
    scf.yield %next : i32
  }
  %gt = scf.for %i = %c4 to %c2 step %c1 iter_args(%acc = %init) -> (i32) : i32 {
    %next = arith.addi %acc, %i : i32
    scf.yield %next : i32
  }
  return %eq, %gt : i32, i32
}

// CHECK-LABEL: @zero_trip
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 99
// CHECK-NEXT{LITERAL}: i32: 99

func.func @negative_bounds() -> i32 {
  %lb = arith.constant -3 : i32
  %ub = arith.constant 2 : i32
  %step = arith.constant 2 : i32
  %init = arith.constant 0 : i32
  // IV values: -3, -1, 1 -> sum = -3.
  %sum = scf.for %i = %lb to %ub step %step iter_args(%acc = %init) -> (i32) : i32 {
    %next = arith.addi %acc, %i : i32
    scf.yield %next : i32
  }
  return %sum : i32
}

// CHECK-LABEL: @negative_bounds
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: -3

func.func @unsigned_crossing_sign_bit() -> (i32, i64) {
  %lb = arith.constant 2147483646 : i32
  %ub = arith.constant -2147483646 : i32
  %step = arith.constant 1 : i32
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c0_i64 = arith.constant 0 : i64
  // Unsigned range [0x7ffffffe, 0x80000002): 4 iterations,
  // sum = 2147483646 + 2147483647 + 2147483648 + 2147483649 = 8589934590.
  %count, %sum = scf.for unsigned %i = %lb to %ub step %step
      iter_args(%n = %c0, %acc = %c0_i64) -> (i32, i64) : i32 {
    %next_n = arith.addi %n, %c1 : i32
    %i64 = arith.extui %i : i32 to i64
    %next_acc = arith.addi %acc, %i64 : i64
    scf.yield %next_n, %next_acc : i32, i64
  }
  return %count, %sum : i32, i64
}

// CHECK-LABEL: @unsigned_crossing_sign_bit
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 4
// CHECK-NEXT{LITERAL}: i64: 8589934590

func.func @signed_max_boundary() -> (i32, i64) {
  %lb = arith.constant 2147483645 : i32
  %ub = arith.constant 2147483647 : i32
  %step = arith.constant 1 : i32
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c0_i64 = arith.constant 0 : i64
  // Signed range [INT32_MAX - 2, INT32_MAX): 2147483645 + 2147483646.
  %count, %sum = scf.for %i = %lb to %ub step %step
      iter_args(%n = %c0, %acc = %c0_i64) -> (i32, i64) : i32 {
    %next_n = arith.addi %n, %c1 : i32
    %i64 = arith.extsi %i : i32 to i64
    %next_acc = arith.addi %acc, %i64 : i64
    scf.yield %next_n, %next_acc : i32, i64
  }
  return %count, %sum : i32, i64
}

// CHECK-LABEL: @signed_max_boundary
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 2
// CHECK-NEXT{LITERAL}: i64: 4294967291

func.func @unsigned_i1() -> i32 {
  %lb = arith.constant false
  %ub = arith.constant true
  %step = arith.constant true
  %init = arith.constant 10 : i32
  %one = arith.constant 1 : i32
  // Half-open unsigned [0, 1) step 1 executes once with %i == false.
  %res = scf.for unsigned %i = %lb to %ub step %step iter_args(%acc = %init) -> (i32) : i1 {
    %iv = arith.extui %i : i1 to i32
    %next = arith.addi %acc, %one : i32
    %sum = arith.addi %next, %iv : i32
    scf.yield %sum : i32
  }
  return %res : i32
}

// CHECK-LABEL: @unsigned_i1
// CHECK-NEXT: Results
// CHECK-NEXT{LITERAL}: i32: 11
