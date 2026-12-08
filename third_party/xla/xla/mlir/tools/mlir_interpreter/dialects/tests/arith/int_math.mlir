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

func.func @addi() -> i32 {
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %ret = arith.addi %c1, %c2 : i32
  return %ret : i32
}

// CHECK-LABEL: @addi
// CHECK-NEXT: Results
// CHECK-NEXT: i32: 3

func.func @muli() -> i32 {
  %c3 = arith.constant 3 : i32
  %c5 = arith.constant 5 : i32
  %ret = arith.muli %c3, %c5 : i32
  return %ret : i32
}

// CHECK-LABEL: @muli
// CHECK-NEXT: Results
// CHECK-NEXT: i32: 15

func.func @divsi() -> i32 {
  %c10 = arith.constant 10 : i32
  %c-2 = arith.constant -2 : i32
  %ret = arith.divsi %c10, %c-2 : i32
  return %ret : i32
}

// CHECK-LABEL: @divsi
// CHECK-NEXT: Results
// CHECK-NEXT: i32: -5

func.func @subi() -> i32 {
  %c10 = arith.constant 10 : i32
  %c3 = arith.constant 3 : i32
  %ret = arith.subi %c10, %c3 : i32
  return %ret : i32
}

// CHECK-LABEL: @subi
// CHECK-NEXT: Results
// CHECK-NEXT: i32: 7

func.func @andi() -> i32 {
  %c63 = arith.constant 63 : i32
  %c131 = arith.constant 131 : i32
  %ret = arith.andi %c63, %c131 : i32
  return %ret : i32
}

// CHECK-LABEL: @andi
// CHECK-NEXT: Results
// CHECK-NEXT: i32: 3

func.func @ori() -> i32 {
  %c3 = arith.constant 3 : i32
  %c10 = arith.constant 10 : i32
  %ret = arith.ori %c3, %c10 : i32
  return %ret : i32
}

// CHECK-LABEL: @ori
// CHECK-NEXT: Results
// CHECK-NEXT: i32: 11

func.func @shrui() -> i32 {
  %c20 = arith.constant 20 : i32
  %c-1 = arith.constant -1 : i32
  %ret = arith.shrui %c-1, %c20 : i32
  return %ret : i32
}

// CHECK-LABEL: @shrui
// CHECK-NEXT: Results
// CHECK-NEXT: 4095

func.func @shli() -> i32 {
  %c2 = arith.constant 2 : i32
  %c42 = arith.constant 42 : i32
  %ret = arith.shli %c42, %c2 : i32
  return %ret : i32
}

// CHECK-LABEL: @shli
// CHECK-NEXT: Results
// CHECK-NEXT: 168

func.func @shrsi() -> i32 {
  %c3 = arith.constant 3 : i32
  %c-1023 = arith.constant -1023 : i32
  %ret = arith.shrsi %c-1023, %c3 : i32
  return %ret : i32
}

// CHECK-LABEL: @shrsi
// CHECK-NEXT: Results
// CHECK-NEXT: -128

func.func @remsi() -> i32 {
  %c7 = arith.constant 7 : i32
  %c-1023 = arith.constant -1023 : i32
  %ret = arith.remsi %c-1023, %c7 : i32
  return %ret : i32
}

// CHECK-LABEL: @remsi
// CHECK-NEXT: Results
// CHECK-NEXT: -1

func.func @addi_wraps() -> i32 {
  %max = arith.constant 2147483647 : i32
  %c1 = arith.constant 1 : i32
  %ret = arith.addi %max, %c1 : i32
  return %ret : i32
}

// CHECK-LABEL: @addi_wraps
// CHECK-NEXT: Results
// CHECK-NEXT: i32: -2147483648

func.func @addi_wraps_i64() -> i64 {
  %max = arith.constant 9223372036854775807 : i64
  %c1 = arith.constant 1 : i64
  %ret = arith.addi %max, %c1 : i64
  return %ret : i64
}

// CHECK-LABEL: @addi_wraps_i64
// CHECK-NEXT: Results
// CHECK-NEXT: i64: -9223372036854775808

func.func @subi_wraps() -> i32 {
  %min = arith.constant -2147483648 : i32
  %c1 = arith.constant 1 : i32
  %ret = arith.subi %min, %c1 : i32
  return %ret : i32
}

// CHECK-LABEL: @subi_wraps
// CHECK-NEXT: Results
// CHECK-NEXT: i32: 2147483647

func.func @muli_wraps() -> i32 {
  %max = arith.constant 2147483647 : i32
  %c2 = arith.constant 2 : i32
  %ret = arith.muli %max, %c2 : i32
  return %ret : i32
}

// CHECK-LABEL: @muli_wraps
// CHECK-NEXT: Results
// CHECK-NEXT: i32: -2{{$}}

// Signed 16-bit operands: without the widening to `unsigned`, integer promotion
// turns the `uint16_t` operands into 32-bit signed `int`, and the product
// overflows.
func.func @muli_wraps_i16() -> i16 {
  %a = arith.constant -10000 : i16
  %ret = arith.muli %a, %a : i16
  return %ret : i16
}

// CHECK-LABEL: @muli_wraps_i16
// CHECK-NEXT: Results
// CHECK-NEXT: i16: -7936
