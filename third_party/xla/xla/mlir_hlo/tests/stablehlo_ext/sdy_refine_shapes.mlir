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
// RUN: mlir-hlo-opt %s -stablehlo-ext-refine-shapes --split-input-file 2>&1 | FileCheck %s

// Only the operand is manual.

sdy.mesh @mesh = <["a"=2, "b"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<16x32xf32>) -> tensor<8x32xf32>
func.func @main(%arg0: tensor<16x32xf32>) -> tensor<?x32xf32> {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 : tensor<16x32xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%0)
  // CHECK-SAME:     in_shardings=[<@mesh, [{"a", ?}, {?}]>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{?}, {?}], replicated={"a"}>]
  // CHECK-SAME:     manual_axes={"a"} (%arg1: tensor<8x32xf32>) {
  // CHECK-NEXT:  %[[ADD_2:.*]] = stablehlo.add %arg1, %arg1 : tensor<8x32xf32>
  // CHECK-NEXT:  sdy.return %[[ADD_2]] : tensor<8x32xf32>
  // CHECK-NEXT: } : (tensor<16x32xf32>) -> tensor<8x32xf32>
  // CHECK-NEXT: return %[[MC]] : tensor<8x32xf32>
  %0 = stablehlo.add %arg0, %arg0 : (tensor<16x32xf32>, tensor<16x32xf32>) -> tensor<?x32xf32>
  %1 = sdy.manual_computation(%0) in_shardings=[<@mesh, [{"a", ?}, {?}]>] out_shardings=[<@mesh, [{?}, {?}], replicated={"a"}>] manual_axes={"a"} (%arg1: tensor<?x32xf32>) {
    %2 = stablehlo.add %arg1, %arg1 : tensor<?x32xf32>
    sdy.return %2 : tensor<?x32xf32>
  } : (tensor<?x32xf32>) -> tensor<?x32xf32>
  return %1: tensor<?x32xf32>
}

// -----

// Only the result is manual.

sdy.mesh @mesh = <["a"=2, "b"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<16x32xf32>) -> tensor<32x32xf32>
func.func @main(%arg0: tensor<16x32xf32>) -> tensor<?x32xf32> {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 : tensor<16x32xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%0)
  // CHECK-SAME:     in_shardings=[<@mesh, [{?}, {?}], replicated={"a"}>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{"a", ?}, {?}]>]
  // CHECK-SAME:     manual_axes={"a"} (%arg1: tensor<16x32xf32>) {
  // CHECK-NEXT:  %[[ADD_2:.*]] = stablehlo.add %arg1, %arg1 : tensor<16x32xf32>
  // CHECK-NEXT:  sdy.return %[[ADD_2]] : tensor<16x32xf32>
  // CHECK-NEXT: } : (tensor<16x32xf32>) -> tensor<32x32xf32>
  // CHECK-NEXT: return %[[MC]] : tensor<32x32xf32>
  %0 = stablehlo.add %arg0, %arg0 : (tensor<16x32xf32>, tensor<16x32xf32>) -> tensor<?x32xf32>
  %1 = sdy.manual_computation(%0) in_shardings=[<@mesh, [{?}, {?}], replicated={"a"}>] out_shardings=[<@mesh, [{"a", ?}, {?}]>] manual_axes={"a"} (%arg1: tensor<?x32xf32>) {
    %2 = stablehlo.add %arg1, %arg1 : tensor<?x32xf32>
    sdy.return %2 : tensor<?x32xf32>
  } : (tensor<?x32xf32>) -> tensor<?x32xf32>
  return %1: tensor<?x32xf32>
}

// -----

// Both operand and result are manual.

sdy.mesh @mesh = <["a"=2, "b"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<16x32xf32>) -> tensor<16x32xf32>
func.func @main(%arg0: tensor<16x32xf32>) -> tensor<?x32xf32> {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 : tensor<16x32xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%0)
  // CHECK-SAME:     in_shardings=[<@mesh, [{"a", ?}, {?}]>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{"a", ?}, {?}]>]
  // CHECK-SAME:     manual_axes={"a"} (%arg1: tensor<8x32xf32>) {
  // CHECK-NEXT:  %[[ADD_2:.*]] = stablehlo.add %arg1, %arg1 : tensor<8x32xf32>
  // CHECK-NEXT:  sdy.return %[[ADD_2]] : tensor<8x32xf32>
  // CHECK-NEXT: } : (tensor<16x32xf32>) -> tensor<16x32xf32>
  // CHECK-NEXT: return %[[MC]] : tensor<16x32xf32>
  %0 = stablehlo.add %arg0, %arg0 : (tensor<16x32xf32>, tensor<16x32xf32>) -> tensor<?x32xf32>
  %1 = sdy.manual_computation(%0) in_shardings=[<@mesh, [{"a", ?}, {?}]>] out_shardings=[<@mesh, [{"a", ?}, {?}]>] manual_axes={"a"} (%arg1: tensor<?x32xf32>) {
    %2 = stablehlo.add %arg1, %arg1 : tensor<?x32xf32>
    sdy.return %2 : tensor<?x32xf32>
  } : (tensor<?x32xf32>) -> tensor<?x32xf32>
  return %1: tensor<?x32xf32>
}

// -----

// Sub-axis manual axis with merged full axis in sharding.

sdy.mesh @mesh = <["a"=4, "b"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<16x32xf32>) -> tensor<16x32xf32>
func.func @main(%arg0: tensor<16x32xf32>) -> tensor<?x32xf32> {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 : tensor<16x32xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ADD]])
  // CHECK-SAME:     in_shardings=[<@mesh, [{"a", ?}, {?}]>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{"a", ?}, {?}]>]
  // CHECK-SAME:     manual_axes={"a":(1)2} (%arg1: tensor<8x32xf32>) {
  // CHECK-NEXT:  %[[ADD_2:.*]] = stablehlo.add %arg1, %arg1 : tensor<8x32xf32>
  // CHECK-NEXT:  sdy.return %[[ADD_2]] : tensor<8x32xf32>
  // CHECK-NEXT: } : (tensor<16x32xf32>) -> tensor<16x32xf32>
  // CHECK-NEXT: return %[[MC]] : tensor<16x32xf32>
  %0 = stablehlo.add %arg0, %arg0 : (tensor<16x32xf32>, tensor<16x32xf32>) -> tensor<?x32xf32>
  %1 = sdy.manual_computation(%0) in_shardings=[<@mesh, [{"a", ?}, {?}]>] out_shardings=[<@mesh, [{"a", ?}, {?}]>] manual_axes={"a":(1)2} (%arg1: tensor<?x32xf32>) {
    %2 = stablehlo.add %arg1, %arg1 : tensor<?x32xf32>
    sdy.return %2 : tensor<?x32xf32>
  } : (tensor<?x32xf32>) -> tensor<?x32xf32>
  return %1: tensor<?x32xf32>
}

// -----

// The dimension being refined is not the one which is manually sharded.

sdy.mesh @mesh = <["x"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<4x4xf32>) -> tensor<4x4xf32>
func.func @main(%arg0: tensor<4x4xf32>) -> tensor<4x?xf32> {
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %arg0 : tensor<4x4xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ABS]])
  // CHECK-SAME:     in_shardings=[<@mesh, [{"x"}, {}]>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{"x"}, {}]>]
  // CHECK-SAME:     manual_axes={"x"} (%arg1: tensor<2x4xf32>) {
  // CHECK-NEXT:  %[[ADD:.*]] = stablehlo.add %arg1, %arg1 : tensor<2x4xf32>
  // CHECK-NEXT:  sdy.return %[[ADD]] : tensor<2x4xf32>
  // CHECK-NEXT: } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  // CHECK-NEXT: return %[[MC]] : tensor<4x4xf32>
  %9 = stablehlo.abs %arg0 : (tensor<4x4xf32>) -> tensor<4x?xf32>
  %0 = sdy.manual_computation(%9) in_shardings=[<@mesh, [{"x"}, {}]>] out_shardings=[<@mesh, [{"x"}, {}]>] manual_axes={"x"} (%arg1: tensor<2x?xf32>) {
    %1 = stablehlo.add %arg1, %arg1 : tensor<2x?xf32>
    sdy.return %1 : tensor<2x?xf32>
  } : (tensor<4x?xf32>) -> tensor<4x?xf32>
  return %0 : tensor<4x?xf32>
}

// -----

// Body of named computation has all SDY operations.

sdy.mesh @mesh = <["a"=2, "b"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<16x32xf32>) -> tensor<16x32xf32>
func.func @main(%arg0: tensor<16x32xf32>) -> tensor<?x32xf32> {
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %arg0 : tensor<16x32xf32>
  // CHECK-NEXT: %[[NC:.*]] = sdy.named_computation<"foo">(%[[ABS]]) (%arg1: tensor<16x32xf32>) {
  // CHECK-NEXT:   %[[SC:.*]] = sdy.sharding_constraint %arg1 <@mesh, [{"b"}, {?}]> : tensor<16x32xf32>
  // CHECK-NEXT:   %[[RESHARD:.*]] = sdy.reshard %[[SC]] <@mesh, [{"b", "a"}, {?}]> : tensor<16x32xf32>
  // CHECK-NEXT:   sdy.sharding_group %[[RESHARD]] group_id=0 : tensor<16x32xf32>
  // CHECK-NEXT:   sdy.return %[[RESHARD]] : tensor<16x32xf32>
  // CHECK-NEXT: } : (tensor<16x32xf32>) -> tensor<16x32xf32>
  // CHECK-NEXT: return %[[NC]] : tensor<16x32xf32>
  %0 = stablehlo.abs %arg0 : (tensor<16x32xf32>) -> tensor<?x32xf32>
  %1 = sdy.named_computation<"foo">(%0) (%arg1: tensor<?x32xf32>) {
    %2 = sdy.sharding_constraint %arg1 <@mesh, [{"b"}, {?}]> : tensor<?x32xf32>
    %3 = sdy.reshard %2 <@mesh, [{"b", "a"}, {?}]> : tensor<?x32xf32>
    sdy.sharding_group %3 group_id=0 : tensor<?x32xf32>
    sdy.return %3 : tensor<?x32xf32>
  } : (tensor<?x32xf32>) -> tensor<?x32xf32>
  return %1: tensor<?x32xf32>
}

// -----

// Body of manual computation has all SDY operations.

sdy.mesh @mesh = <["a"=2, "b"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<16x32xf32>) -> tensor<16x32xf32>
func.func @main(%arg0: tensor<16x32xf32>) -> tensor<?x32xf32> {
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %arg0 : tensor<16x32xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%0)
  // CHECK-SAME:     in_shardings=[<@mesh, [{?}, {?}]>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{?}, {?}]>]
  // CHECK-SAME:     manual_axes={} (%arg1: tensor<16x32xf32>) {
  // CHECK-NEXT:   %[[SC:.*]] = sdy.sharding_constraint %arg1 <@mesh, [{"b"}, {?}]> : tensor<16x32xf32>
  // CHECK-NEXT:   %[[RESHARD:.*]] = sdy.reshard %[[SC]] <@mesh, [{"b", "a"}, {?}]> : tensor<16x32xf32>
  // CHECK-NEXT:   sdy.sharding_group %[[RESHARD]] group_id=0 : tensor<16x32xf32>
  // CHECK-NEXT:   sdy.return %[[RESHARD]] : tensor<16x32xf32>
  // CHECK-NEXT: } : (tensor<16x32xf32>) -> tensor<16x32xf32>
  // CHECK-NEXT: return %[[MC]] : tensor<16x32xf32>
  %0 = stablehlo.abs %arg0 : (tensor<16x32xf32>) -> tensor<?x32xf32>
  %1 = sdy.manual_computation(%0) in_shardings=[<@mesh, [{?}, {?}]>] out_shardings=[<@mesh, [{?}, {?}]>] manual_axes={} (%arg1: tensor<?x32xf32>) {
    %2 = sdy.sharding_constraint %arg1 <@mesh, [{"b"}, {?}]> : tensor<?x32xf32>
    %3 = sdy.reshard %2 <@mesh, [{"b", "a"}, {?}]> : tensor<?x32xf32>
    sdy.sharding_group %3 group_id=0 : tensor<?x32xf32>
    sdy.return %3 : tensor<?x32xf32>
  } : (tensor<?x32xf32>) -> tensor<?x32xf32>
  return %1: tensor<?x32xf32>
}

// -----

// Body of the manual computation has a call.
// TODO(b/385323320): the function is not being fully refined due to the call.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<4xf32>) -> tensor<?xf32>
func.func @main(%arg0: tensor<4xf32>) -> (tensor<?xf32>) {
  // CHECK-NEXT: %[[C:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // CHECK-NEXT: %[[CONVERT:.*]] = stablehlo.bitcast_convert %arg0 : (tensor<4xf32>) -> tensor<4xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[CONVERT]], %[[C]])
  // CHECK-SAME:     in_shardings=[<@mesh, [{"a"}]>, <@mesh, []>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{?}], replicated={"a"}>]
  // CHECK-SAME:     manual_axes={"a"} (%arg1: tensor<2xf32>, %arg2: tensor<i32>) {
  // CHECK-NEXT:   %[[CALL:.*]] = func.call @refine_call_callee(%arg2, %arg1) : (tensor<i32>, tensor<2xf32>) -> tensor<?xf32>
  // CHECK-NEXT:   sdy.return %[[CALL]] : tensor<?xf32>
  // CHECK-NEXT: } : (tensor<4xf32>, tensor<i32>) -> tensor<?xf32>
  // CHECK-NEXT: return %[[MC]] : tensor<?xf32>
  %0 = stablehlo.bitcast_convert %arg0 : (tensor<4xf32>) -> tensor<?xf32>
  %1 = stablehlo.constant dense<4> : tensor<i32>
  %2 = sdy.manual_computation(%0, %1) in_shardings=[<@mesh, [{"a"}]>, <@mesh, []>] out_shardings=[<@mesh, [{?}], replicated={"a"}>] manual_axes={"a"} (%arg1: tensor<?xf32>, %arg2: tensor<i32>) {
    %3 = func.call @refine_call_callee(%arg2, %arg1) : (tensor<i32>, tensor<?xf32>) -> tensor<?xf32>
    sdy.return %3 : tensor<?xf32>
  } : (tensor<?xf32>, tensor<i32>) -> tensor<?xf32>
  return %2: tensor<?xf32>
}

// CHECK-LABEL: func @refine_call_callee
// CHECK-SAME:  (%arg0: tensor<i32>, %arg1: tensor<2xf32>) -> tensor<?xf32>
func.func @refine_call_callee(%arg0: tensor<i32>, %arg1: tensor<?xf32>) -> tensor<?xf32> {
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.dynamic_iota %[[RESHAPE]], dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  // CHECK-NEXT: return %[[IOTA]] : tensor<?xf32>
  %0 = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
  %1 = stablehlo.dynamic_iota %0, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  return %1 : tensor<?xf32>
}


// -----

// Body of the named computation has a call.
// TODO(b/385323320): the function is not being fully refined due to the call.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<4xf32>) -> tensor<?xf32>
func.func @main(%arg0: tensor<4xf32>) -> (tensor<?xf32>) {
  // CHECK-NEXT: %[[C:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // CHECK-NEXT: %[[CONVERT:.*]] = stablehlo.bitcast_convert %arg0 : (tensor<4xf32>) -> tensor<4xf32>
  // CHECK-NEXT: %[[NC:.*]] = sdy.named_computation<"foo">(%[[CONVERT]], %[[C]]) (%arg1: tensor<4xf32>, %arg2: tensor<i32>) {
  // CHECK-NEXT:   %[[CALL:.*]] = func.call @refine_call_callee(%arg2, %arg1) : (tensor<i32>, tensor<4xf32>) -> tensor<?xf32>
  // CHECK-NEXT:   sdy.return %[[CALL]] : tensor<?xf32>
  // CHECK-NEXT: } : (tensor<4xf32>, tensor<i32>) -> tensor<?xf32>
  // CHECK-NEXT: return %[[NC]] : tensor<?xf32>
  %0 = stablehlo.bitcast_convert %arg0 : (tensor<4xf32>) -> tensor<?xf32>
  %1 = stablehlo.constant dense<4> : tensor<i32>
  %2 = sdy.named_computation<"foo">(%0, %1) (%arg1: tensor<?xf32>, %arg2: tensor<i32>) {
    %3 = func.call @refine_call_callee(%arg2, %arg1) : (tensor<i32>, tensor<?xf32>) -> tensor<?xf32>
    sdy.return %3 : tensor<?xf32>
  } : (tensor<?xf32>, tensor<i32>) -> tensor<?xf32>
  return %2: tensor<?xf32>
}

// CHECK-LABEL: func @refine_call_callee
// CHECK-SAME:  (%arg0: tensor<i32>, %arg1: tensor<4xf32>) -> tensor<?xf32>
func.func @refine_call_callee(%arg0: tensor<i32>, %arg1: tensor<?xf32>) -> tensor<?xf32> {
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.dynamic_iota %[[RESHAPE]], dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  // CHECK-NEXT: return %[[IOTA]] : tensor<?xf32>
  %0 = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
  %1 = stablehlo.dynamic_iota %0, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  return %1 : tensor<?xf32>
}

// -----

// Static-typed dim-var constant propagated into sdy.manual_computation
// (including through a replicated sdy.sharding_constraint) to refine a dynamic op.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<8xf32>) -> tensor<8xf32>
func.func @main(%arg0: tensor<8xf32>) -> tensor<?xf32> {
  // CHECK: sdy.manual_computation
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<4xf32>
  // CHECK: } : (tensor<8xf32>, tensor<i64>) -> tensor<8xf32>
  %c = stablehlo.constant dense<4> : tensor<i64>
  %sc = sdy.sharding_constraint %c <@mesh, []> : tensor<i64>
  %mc = sdy.manual_computation(%arg0, %sc)
      in_shardings=[<@mesh, [{"a"}]>, <@mesh, []>]
      out_shardings=[<@mesh, [{"a"}]>]
      manual_axes={"a"} (%arg1: tensor<4xf32>, %arg2: tensor<i64>) {
    %shape = stablehlo.reshape %arg2 : (tensor<i64>) -> tensor<1xi64>
    %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi64>) -> tensor<?xf32>
    %sum = stablehlo.add %arg1, %iota : (tensor<4xf32>, tensor<?xf32>) -> tensor<?xf32>
    sdy.return %sum : tensor<?xf32>
  } : (tensor<8xf32>, tensor<i64>) -> tensor<?xf32>
  return %mc : tensor<?xf32>
}

// -----

// Token operand and result in sdy.manual_computation pass through unchanged.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<8xf32>, %arg1: !stablehlo.token) -> (tensor<8xf32>, !stablehlo.token)
func.func @main(%arg0: tensor<8xf32>, %arg1: !stablehlo.token) -> (tensor<?xf32>, !stablehlo.token) {
  // CHECK: sdy.manual_computation
  // CHECK-SAME: (%arg2: tensor<4xf32>, %arg3: !stablehlo.token)
  // CHECK: } : (tensor<8xf32>, !stablehlo.token) -> (tensor<8xf32>, !stablehlo.token)
  %0 = stablehlo.abs %arg0 : (tensor<8xf32>) -> tensor<?xf32>
  %mc:2 = sdy.manual_computation(%0, %arg1)
      in_shardings=[<@mesh, [{"a"}]>, <@mesh, []>]
      out_shardings=[<@mesh, [{"a"}]>, <@mesh, []>]
      manual_axes={"a"} (%arg2: tensor<?xf32>, %arg3: !stablehlo.token) {
    %1 = stablehlo.add %arg2, %arg2 : tensor<?xf32>
    sdy.return %1, %arg3 : tensor<?xf32>, !stablehlo.token
  } : (tensor<?xf32>, !stablehlo.token) -> (tensor<?xf32>, !stablehlo.token)
  return %mc#0, %mc#1 : tensor<?xf32>, !stablehlo.token
}

// -----

// Nested sdy.manual_computation with stablehlo.case (exercises single-driver
// convergence without nested applyPatternsGreedily).

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<8xf32>, %arg1: tensor<i32>) -> tensor<8xf32>
func.func @main(%arg0: tensor<8xf32>, %arg1: tensor<i32>) -> tensor<?xf32> {
  // CHECK: sdy.manual_computation
  // CHECK: stablehlo.case
  // CHECK: } : (tensor<8xf32>, tensor<i32>) -> tensor<8xf32>
  %0 = stablehlo.abs %arg0 : (tensor<8xf32>) -> tensor<?xf32>
  %mc = sdy.manual_computation(%0, %arg1)
      in_shardings=[<@mesh, [{"a"}]>, <@mesh, []>]
      out_shardings=[<@mesh, [{"a"}]>]
      manual_axes={"a"} (%arg2: tensor<?xf32>, %arg3: tensor<i32>) {
    %1 = "stablehlo.case"(%arg3) ({
      %a = stablehlo.add %arg2, %arg2 : tensor<?xf32>
      stablehlo.return %a : tensor<?xf32>
    }, {
      %b = stablehlo.negate %arg2 : tensor<?xf32>
      stablehlo.return %b : tensor<?xf32>
    }) : (tensor<i32>) -> tensor<?xf32>
    sdy.return %1 : tensor<?xf32>
  } : (tensor<?xf32>, tensor<i32>) -> tensor<?xf32>
  return %mc : tensor<?xf32>
}

// -----

// Intermediate integer shape ops (add, reshape, concatenate) and
// @shape_assertion after replicated sdy.sharding_constraint ops fold and refine.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  () -> tensor<6x4xf32>
func.func @main() -> tensor<?x?xf32> {
  // CHECK-NOT: sdy.sharding_constraint
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<6x4xf32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %sc0 = sdy.sharding_constraint %c4 <@mesh, []> : tensor<i32>
  %gt = stablehlo.compare GT, %sc0, %c0 : (tensor<i32>, tensor<i32>) -> tensor<i1>
  stablehlo.custom_call @shape_assertion(%gt, %sc0) {error_message = "dim > 0", has_side_effect = true} : (tensor<i1>, tensor<i32>) -> ()
  %sum = stablehlo.add %sc0, %c2 : tensor<i32>
  %r0 = stablehlo.reshape %sum : (tensor<i32>) -> tensor<1xi32>
  %r1 = stablehlo.reshape %sc0 : (tensor<i32>) -> tensor<1xi32>
  %shape = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<2xi32>) -> tensor<?x?xf32>
  return %iota : tensor<?x?xf32>
}

// -----

// Replicated rank-1 shape constant feeding an intermediate stablehlo.add inside
// sdy.manual_computation materializes and refines.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<12xf32>) -> tensor<12xf32>
func.func @main(%arg0: tensor<12xf32>) -> tensor<?xf32> {
  // CHECK: sdy.manual_computation
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<6xf32>
  // CHECK: } : (tensor<12xf32>, tensor<1xi64>) -> tensor<12xf32>
  %c = stablehlo.constant dense<4> : tensor<1xi64>
  %mc = sdy.manual_computation(%arg0, %c)
      in_shardings=[<@mesh, [{"a"}]>, <@mesh, [{}]>]
      out_shardings=[<@mesh, [{"a"}]>]
      manual_axes={"a"} (%arg1: tensor<6xf32>, %arg2: tensor<1xi64>) {
    %two = stablehlo.constant dense<2> : tensor<1xi64>
    %shape = stablehlo.add %arg2, %two : tensor<1xi64>
    %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi64>) -> tensor<?xf32>
    %sum = stablehlo.add %arg1, %iota : (tensor<6xf32>, tensor<?xf32>) -> tensor<?xf32>
    sdy.return %sum : tensor<?xf32>
  } : (tensor<12xf32>, tensor<1xi64>) -> tensor<?xf32>
  return %mc : tensor<?xf32>
}

// -----

// Nested sdy.manual_computation -> sdy.named_computation resolves directly to
// the outer dim-var constant without intermediate clones.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  () -> tensor<4xf32>
func.func @main() -> tensor<?xf32> {
  // CHECK: sdy.manual_computation
  // CHECK-NOT: stablehlo.constant
  // CHECK: sdy.named_computation<"inner">
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<4xf32>
  // CHECK: } : (tensor<i32>) -> tensor<4xf32>
  %c = stablehlo.constant dense<4> : tensor<i32>
  %mc = sdy.manual_computation(%c)
      in_shardings=[<@mesh, []>]
      out_shardings=[<@mesh, [{}]>]
      manual_axes={"a"} (%arg0: tensor<i32>) {
    %nc = sdy.named_computation<"inner">(%arg0) (%arg1: tensor<i32>) {
      %shape = stablehlo.reshape %arg1 : (tensor<i32>) -> tensor<1xi32>
      %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
      sdy.return %iota : tensor<?xf32>
    } : (tensor<i32>) -> tensor<?xf32>
    sdy.return %nc : tensor<?xf32>
  } : (tensor<i32>) -> tensor<?xf32>
  return %mc : tensor<?xf32>
}

// -----

// Mixed shape and data uses on sdy.sharding_constraint refine the shape path
// while preserving the constraint on the data use.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<i32>) -> (tensor<4xf32>, tensor<i32>)
func.func @main(%arg0: tensor<i32>) -> (tensor<?xf32>, tensor<i32>) {
  // CHECK: %[[SC:.*]] = sdy.sharding_constraint
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<4xf32>
  // CHECK: stablehlo.add %arg0, %[[SC]]
  %c = stablehlo.constant dense<4> : tensor<i32>
  %sc = sdy.sharding_constraint %c <@mesh, []> : tensor<i32>
  %shape = stablehlo.reshape %sc : (tensor<i32>) -> tensor<1xi32>
  %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  %sum = stablehlo.add %arg0, %sc : tensor<i32>
  return %iota, %sum : tensor<?xf32>, tensor<i32>
}

// -----

// Mixed shape and collective uses inside sdy.manual_computation and
// sdy.named_computation refine shape uses via unsharded clones while leaving
// collectives on the block argument (avoiding sharding/mesh conflicts).

sdy.mesh @mesh_a = <["a"=2]>
sdy.mesh @mesh_b = <["b"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  () -> (tensor<4xf32>, tensor<i32>, tensor<4xf32>, tensor<i32>)
func.func @main() -> (tensor<?xf32>, tensor<i32>, tensor<?xf32>, tensor<i32>) {
  // CHECK: sdy.manual_computation
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<4xf32>
  // CHECK: sdy.replicated_to_unreduced {"b"} %arg0
  // CHECK: sdy.named_computation<"foo">
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<4xf32>
  // CHECK: sdy.all_reduce {"a"} %arg0
  %c = stablehlo.constant dense<4> : tensor<i32>
  %mc:2 = sdy.manual_computation(%c)
      in_shardings=[<@mesh_b, []>]
      out_shardings=[<@mesh_b, [{}]>, <@mesh_b, [], unreduced={"b"}>]
      manual_axes={} (%arg0: tensor<i32>) {
    %shape = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
    %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    %r2u = sdy.replicated_to_unreduced {"b"} %arg0 out_sharding=<@mesh_b, [], unreduced={"b"}> : tensor<i32>
    sdy.return %iota, %r2u : tensor<?xf32>, tensor<i32>
  } : (tensor<i32>) -> (tensor<?xf32>, tensor<i32>)
  %sc = sdy.sharding_constraint %c <@mesh_b, []> : tensor<i32>
  %nc:2 = sdy.named_computation<"foo">(%sc) (%arg0: tensor<i32>) {
    %shape = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
    %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    %ar = sdy.all_reduce {"a"} %arg0 out_sharding=<@mesh_a, []> : tensor<i32>
    sdy.return %iota, %ar : tensor<?xf32>, tensor<i32>
  } : (tensor<i32>) -> (tensor<?xf32>, tensor<i32>)
  return %mc#0, %mc#1, %nc#0, %nc#1 : tensor<?xf32>, tensor<i32>, tensor<?xf32>, tensor<i32>
}

// -----

// Chained and repeated sdy.sharding_constraint operands on a multi-operand
// shape op unwrap cleanly without double-erasure.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  () -> tensor<4x4xf32>
func.func @main() -> tensor<?x?xf32> {
  // CHECK-NOT: sdy.sharding_constraint
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<4x4xf32>
  %c = stablehlo.constant dense<4> : tensor<1xi32>
  %sc1 = sdy.sharding_constraint %c <@mesh, [{}]> : tensor<1xi32>
  %sc2 = sdy.sharding_constraint %sc1 <@mesh, [{}]> : tensor<1xi32>
  %shape = stablehlo.concatenate %sc2, %sc1, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<2xi32>) -> tensor<?x?xf32>
  return %iota : tensor<?x?xf32>
}

// -----

// Rank-2 shape operand (dynamic_conv padding) materializes through
// sdy.sharding_constraint and sdy.named_computation.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<1x4x1xf32>, %arg1: tensor<3x1x1xf32>) -> tensor<1x4x1xf32>
func.func @main(%arg0: tensor<1x4x1xf32>, %arg1: tensor<3x1x1xf32>) -> tensor<1x?x1xf32> {
  // CHECK: "stablehlo.dynamic_conv"{{.*}} -> tensor<1x4x1xf32>
  %pad = stablehlo.constant dense<[[1, 1]]> : tensor<1x2xi32>
  %sc = sdy.sharding_constraint %pad <@mesh, [{}, {}]> : tensor<1x2xi32>
  %nc = sdy.named_computation<"conv">(%arg0, %arg1, %sc) (%lhs: tensor<1x4x1xf32>, %rhs: tensor<3x1x1xf32>, %p: tensor<1x2xi32>) {
    %conv = "stablehlo.dynamic_conv"(%lhs, %rhs, %p) <{
        batch_group_count = 1 : i64,
        dimension_numbers = #stablehlo.conv<[b, 0, f]x[0, i, o]->[b, 0, f]>,
        feature_group_count = 1 : i64,
        lhs_dilation = array<i64: 1>,
        rhs_dilation = array<i64: 1>,
        window_reversal = array<i1: false>,
        window_strides = array<i64: 1>
    }> : (tensor<1x4x1xf32>, tensor<3x1x1xf32>, tensor<1x2xi32>) -> tensor<1x?x1xf32>
    sdy.return %conv : tensor<1x?x1xf32>
  } : (tensor<1x4x1xf32>, tensor<3x1x1xf32>, tensor<1x2xi32>) -> tensor<1x?x1xf32>
  return %nc : tensor<1x?x1xf32>
}

// -----

// Dead pure ops and unused SDY block arguments do not prevent single-pass
// convergence.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<4xf32>) -> (tensor<6xf32>, tensor<4xf32>)
func.func @main(%arg0: tensor<4xf32>) -> (tensor<?xf32>, tensor<4xf32>) {
  // CHECK: sdy.named_computation<"dead_branch">
  // CHECK:   stablehlo.dynamic_iota {{.*}} -> tensor<6xf32>
  // CHECK: sdy.named_computation<"unused_block_arg">
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %sc = sdy.sharding_constraint %c4 <@mesh, []> : tensor<i32>
  %sum = stablehlo.add %sc, %c2 : tensor<i32>
  %nc = sdy.named_computation<"dead_branch">(%sum) (%d: tensor<i32>) {
    %dead = stablehlo.add %d, %d : tensor<i32>
    %dead_neg = stablehlo.negate %d : tensor<i32>
    %shape = stablehlo.reshape %d : (tensor<i32>) -> tensor<1xi32>
    %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    sdy.return %iota : tensor<?xf32>
  } : (tensor<i32>) -> tensor<?xf32>
  %nc_unused = sdy.named_computation<"unused_block_arg">(%arg0, %sum) (%x: tensor<4xf32>, %unused: tensor<i32>) {
    sdy.return %x : tensor<4xf32>
  } : (tensor<4xf32>, tensor<i32>) -> tensor<4xf32>
  return %nc, %nc_unused : tensor<?xf32>, tensor<4xf32>
}

// -----

// Pure-data integer constants (rank-0 and rank-1) are NOT unwrapped on
// sdy.sharding_constraint or cloned into SDY regions.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
func.func @main(%arg0: tensor<i32>, %arg1: tensor<4xi32>) -> (tensor<i32>, tensor<4xi32>) {
  // CHECK: %[[SC:.*]] = sdy.sharding_constraint
  // CHECK: sdy.named_computation<"foo">(%arg0, %[[SC]]) (%arg2: tensor<i32>, %arg3: tensor<i32>)
  // CHECK-NOT: stablehlo.constant
  // CHECK: stablehlo.add %arg2, %arg3 : tensor<i32>
  // CHECK: sdy.manual_computation(%arg1, %{{.*}})
  // CHECK-NOT: stablehlo.constant
  // CHECK: stablehlo.add %arg2, %arg3 : tensor<4xi32>
  %c0 = stablehlo.constant dense<4> : tensor<i32>
  %sc = sdy.sharding_constraint %c0 <@mesh, []> : tensor<i32>
  %nc = sdy.named_computation<"foo">(%arg0, %sc) (%a: tensor<i32>, %b: tensor<i32>) {
    %sum = stablehlo.add %a, %b : tensor<i32>
    sdy.return %sum : tensor<i32>
  } : (tensor<i32>, tensor<i32>) -> tensor<i32>
  %c1 = stablehlo.constant dense<[0, 1, 2, 3]> : tensor<4xi32>
  %mc = sdy.manual_computation(%arg1, %c1)
      in_shardings=[<@mesh, [{}]>, <@mesh, [{}]>]
      out_shardings=[<@mesh, [{}]>]
      manual_axes={"a"} (%a: tensor<4xi32>, %b: tensor<4xi32>) {
    %sum = stablehlo.add %a, %b : tensor<4xi32>
    sdy.return %sum : tensor<4xi32>
  } : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
  return %nc, %mc : tensor<i32>, tensor<4xi32>
}

// -----

// Sharding constraint on the DATA operand (operand 0) of dynamic_reshape is
// preserved (only shape operands are unwrapped).

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
func.func @main(%shape: tensor<2xi32>) -> tensor<?x?xi32> {
  // CHECK: %[[SC:.*]] = sdy.sharding_constraint
  // CHECK: stablehlo.dynamic_reshape %[[SC]], %arg0
  %c = stablehlo.constant dense<[0, 1, 2, 3]> : tensor<4xi32>
  %sc = sdy.sharding_constraint %c <@mesh, [{}]> : tensor<4xi32>
  %res = stablehlo.dynamic_reshape %sc, %shape : (tensor<4xi32>, tensor<2xi32>) -> tensor<?x?xi32>
  return %res : tensor<?x?xi32>
}

// -----

// Non-replicated shardings (unreduced, free-axis sharded, single-device) are
// never materialized or unwrapped even when feeding dynamic_iota.

sdy.mesh @mesh = <["a"=2, "b"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

// CHECK-LABEL: func @main
func.func @main() -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>) {
  // CHECK: sdy.manual_computation
  // CHECK-NOT: stablehlo.constant
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<?xf32>
  // CHECK: sdy.manual_computation
  // CHECK-NOT: stablehlo.constant
  // CHECK: stablehlo.dynamic_iota %arg0
  // CHECK: %[[SC:.*]] = sdy.sharding_constraint {{.*}} <@single_dev_0, []>
  // CHECK: stablehlo.dynamic_iota %[[SC]]
  %c0 = stablehlo.constant dense<4> : tensor<i32>
  %mc0 = sdy.manual_computation(%c0)
      in_shardings=[<@mesh, [], unreduced={"a"}>]
      out_shardings=[<@mesh, [{}]>]
      manual_axes={"a"} (%arg0: tensor<i32>) {
    %shape = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>
    %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    sdy.return %iota : tensor<?xf32>
  } : (tensor<i32>) -> tensor<?xf32>
  %c1 = stablehlo.constant dense<4> : tensor<1xi32>
  %mc1 = sdy.manual_computation(%c1)
      in_shardings=[<@mesh, [{"b"}]>]
      out_shardings=[<@mesh, [{}]>]
      manual_axes={"a"} (%arg0: tensor<1xi32>) {
    %iota = stablehlo.dynamic_iota %arg0, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    sdy.return %iota : tensor<?xf32>
  } : (tensor<1xi32>) -> tensor<?xf32>
  %sc = sdy.sharding_constraint %c1 <@single_dev_0, []> : tensor<1xi32>
  %iota = stablehlo.dynamic_iota %sc, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  return %mc0, %mc1, %iota : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>
}

// -----

// Non-foldable shape ops (dynamic sibling, division by zero, FLOAT integer
// compare), sdy.propagation_edges, and sharded set_dimension_size do not crash
// and preserve sdy.sharding_constraint.

sdy.mesh @mesh = <["a"=2, "b"=2]>

// CHECK-LABEL: func @main
func.func @main(%arg0: tensor<4xf32>, %dyn: tensor<?xi32>) -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<4xf32>) {
  // CHECK: %[[SC1:.*]] = sdy.sharding_constraint {{.*}} <@mesh, [{}]>
  // CHECK: stablehlo.add %[[SC1]]
  // CHECK: stablehlo.divide %[[SC1]]
  // CHECK: stablehlo.dynamic_iota %[[SC1]]
  // CHECK: %[[SC0:.*]] = sdy.sharding_constraint {{.*}} <@mesh, []>
  // CHECK: stablehlo.compare GT, %[[SC0]], %{{.*}}, FLOAT
  // CHECK: %[[SDS:.*]] = stablehlo.set_dimension_size %arg0, %[[SC0]], dim = 0
  // CHECK: sdy.replicated_to_unreduced {"b"} %[[SDS]]
  %c4_1d = stablehlo.constant dense<4> : tensor<1xi32>
  %c0_1d = stablehlo.constant dense<0> : tensor<1xi32>
  %sc1 = sdy.sharding_constraint %c4_1d <@mesh, [{}]> : tensor<1xi32>
  %bcast = stablehlo.broadcast_in_dim %dyn, dims = [0] : (tensor<?xi32>) -> tensor<1xi32>
  %s0 = stablehlo.add %sc1, %bcast : tensor<1xi32>
  %i0 = stablehlo.dynamic_iota %s0, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  %s1 = stablehlo.divide %sc1, %c0_1d : tensor<1xi32>
  %i1 = stablehlo.dynamic_iota %s1, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  %i2 = stablehlo.dynamic_iota %sc1, dim = 0
      {sdy.propagation_edges = #sdy.propagation_edges<[{step-0 = [{"a" = operand-0 -> [result-0]}]}]>}
      : (tensor<1xi32>) -> tensor<?xf32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %sc0 = sdy.sharding_constraint %c4 <@mesh, []> : tensor<i32>
  %cmp = stablehlo.compare GT, %sc0, %c0, FLOAT : (tensor<i32>, tensor<i32>) -> tensor<i1>
  stablehlo.custom_call @shape_assertion(%cmp, %sc0) {error_message = "dim > 0", has_side_effect = true} : (tensor<i1>, tensor<i32>) -> ()
  %sds = stablehlo.set_dimension_size %arg0, %sc0, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<4xf32>, tensor<i32>) -> tensor<4xf32>
  %r2u = sdy.replicated_to_unreduced {"b"} %sds out_sharding=<@mesh, [{}], unreduced={"b"}> : tensor<4xf32>
  return %i0, %i1, %i2, %r2u : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<4xf32>
}

// -----

// Rank-2 tensor whose element count overflows int64_t does not crash,
// sdy.propagation_edges on sdy.sharding_constraint is preserved, and live
// get_dimension_size / trivial set_dimension_size consumers converge cleanly.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  () -> (tensor<3037000500x3037000500xi32>, tensor<?xf32>, tensor<4xf32>, tensor<i32>, tensor<4xf32>)
func.func @main() -> (tensor<3037000500x3037000500xi32>, tensor<?xf32>, tensor<?xf32>, tensor<i32>, tensor<?xf32>) {
  // CHECK: %[[SC_OVER:.*]] = sdy.sharding_constraint {{.*}} <@mesh, []>
  // CHECK: stablehlo.broadcast_in_dim %[[SC_OVER]], dims = []
  // CHECK: %[[SC_PE:.*]] = sdy.sharding_constraint {{.*}}{sdy.propagation_edges
  // CHECK: stablehlo.dynamic_iota %[[SC_PE]]
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<4xf32>
  // CHECK: stablehlo.dynamic_iota {{.*}} -> tensor<4xf32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %sc_over = sdy.sharding_constraint %c1 <@mesh, []> : tensor<i32>
  %bcast = stablehlo.broadcast_in_dim %sc_over, dims = [] : (tensor<i32>) -> tensor<3037000500x3037000500xi32>
  %c2_1d = stablehlo.constant dense<2> : tensor<1xi32>
  %sc_pe = sdy.sharding_constraint %c2_1d <@mesh, [{}]>
      {sdy.propagation_edges = #sdy.propagation_edges<[{step-0 = [{"a" = operand-0 -> [result-0]}]}]>}
      : tensor<1xi32>
  %iota_pe = stablehlo.dynamic_iota %sc_pe, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  %sc0 = sdy.sharding_constraint %c2_1d <@mesh, [{}]> : tensor<1xi32>
  %add0 = stablehlo.add %sc0, %c2_1d : tensor<1xi32>
  %sc1 = sdy.sharding_constraint %add0 <@mesh, [{}]> : tensor<1xi32>
  %gds = stablehlo.get_dimension_size %sc1, dim = 0 : (tensor<1xi32>) -> tensor<i32>
  %iota_gds = stablehlo.dynamic_iota %sc1, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  %add1 = stablehlo.add %sc0, %c2_1d : tensor<1xi32>
  %sds = stablehlo.set_dimension_size %add1, %c1, dim = 0 : (tensor<1xi32>, tensor<i32>) -> tensor<1xi32>
  %iota_sds = stablehlo.dynamic_iota %sds, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  return %bcast, %iota_pe, %iota_gds, %gds, %iota_sds : tensor<3037000500x3037000500xi32>, tensor<?xf32>, tensor<?xf32>, tensor<i32>, tensor<?xf32>
}

// -----

// Custom call shape operands (`indices_of_shape_operands` and
// `stablehlo.dynamic_top_k`) materialize through sdy.sharding_constraint and
// SDY region boundaries.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<16xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xi32>)
func.func @main(%arg0: tensor<16xf32>) -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xi32>) {
  // CHECK: stablehlo.custom_call @my_custom_call({{.*}}) {indices_of_shape_operands = dense<1> : tensor<2xi64>} : (tensor<16xf32>, tensor<1xi32>) -> (tensor<4xf32>, tensor<4xf32>)
  // CHECK: stablehlo.custom_call @stablehlo.dynamic_top_k({{.*}}) : (tensor<16xf32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
  %shape = stablehlo.constant dense<4> : tensor<1xi32>
  %sc_shape = sdy.sharding_constraint %shape <@mesh, [{}]> : tensor<1xi32>
  %k = stablehlo.constant dense<4> : tensor<i32>
  %sc_k = sdy.sharding_constraint %k <@mesh, []> : tensor<i32>
  %res:4 = sdy.named_computation<"custom_calls">(%arg0, %sc_shape, %sc_k)
      (%x: tensor<16xf32>, %s: tensor<1xi32>, %kv: tensor<i32>) {
    %cc:2 = stablehlo.custom_call @my_custom_call(%x, %s)
        {indices_of_shape_operands = dense<1> : tensor<2xi64>}
        : (tensor<16xf32>, tensor<1xi32>) -> (tensor<?xf32>, tensor<?xf32>)
    %topk:2 = stablehlo.custom_call @stablehlo.dynamic_top_k(%x, %kv)
        : (tensor<16xf32>, tensor<i32>) -> (tensor<?xf32>, tensor<?xi32>)
    sdy.return %cc#0, %cc#1, %topk#0, %topk#1 : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xi32>
  } : (tensor<16xf32>, tensor<1xi32>, tensor<i32>) -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xi32>)
  return %res#0, %res#1, %res#2, %res#3 : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xi32>
}

// -----

// `sdy.block_arg_propagation_edges` on an SDY region op and non-replicated or
// single-device `sdy.sharding` directly on `stablehlo.constant` prevent
// materialization.

sdy.mesh @mesh = <["a"=2, "b"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

// CHECK-LABEL: func @main
func.func @main() -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>) {
  // CHECK: sdy.named_computation<"with_edges">
  // CHECK-NOT: stablehlo.constant
  // CHECK: stablehlo.dynamic_iota %arg0, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  // CHECK: sdy.named_computation<"sharded_const">
  // CHECK-NOT: stablehlo.constant
  // CHECK: stablehlo.dynamic_iota %arg0, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  // CHECK: %[[SC_SINGLE:.*]] = sdy.sharding_constraint
  // CHECK: stablehlo.dynamic_iota %[[SC_SINGLE]], dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  %c = stablehlo.constant dense<4> : tensor<1xi32>
  %nc_edges = sdy.named_computation<"with_edges">(%c) (%d: tensor<1xi32>) {
    %iota = stablehlo.dynamic_iota %d, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    sdy.return %iota : tensor<?xf32>
  } {sdy.block_arg_propagation_edges = [#sdy.propagation_edges<[{step-0 = [{"a" = operand-0 -> [result-0]}]}]>]}
    : (tensor<1xi32>) -> tensor<?xf32>
  %c_sharded = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"b"}]>]>} dense<6> : tensor<1xi32>
  %nc_sharded = sdy.named_computation<"sharded_const">(%c_sharded) (%d: tensor<1xi32>) {
    %iota = stablehlo.dynamic_iota %d, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
    sdy.return %iota : tensor<?xf32>
  } : (tensor<1xi32>) -> tensor<?xf32>
  %c_single = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@single_dev_0, []>]>} dense<8> : tensor<1xi32>
  %sc_single = sdy.sharding_constraint %c_single <@mesh, [{}]> : tensor<1xi32>
  %iota_single = stablehlo.dynamic_iota %sc_single, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  return %nc_edges, %nc_sharded, %iota_single : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>
}

// -----

// Statically-typed shape op feeding a dynamically-typed downstream shape op
// (`tensor<?xi32>`) converges in a single refinement pass, and
// `stablehlo.dynamic_approx_top_k`'s scalar `k` operand (at `2 * num_results`)
// is materialized across SDY boundaries.

sdy.mesh @mesh = <["a"=2]>

// CHECK-LABEL: func @main
// CHECK-SAME:  (%arg0: tensor<16xf32>, %arg1: tensor<16xi32>, %arg2: tensor<f32>, %arg3: tensor<i32>) -> (tensor<?xf32>, tensor<4xf32>, tensor<4xi32>)
func.func @main(%arg0: tensor<16xf32>, %arg1: tensor<16xi32>, %arg2: tensor<f32>, %arg3: tensor<i32>) -> (tensor<?xf32>, tensor<4xf32>, tensor<4xi32>) {
  // CHECK-NOT: sdy.sharding_constraint %{{.*}} <@mesh, [{}]>
  // CHECK: %[[FOLDED:.*]] = stablehlo.constant dense<4> : tensor<1xi32>
  // CHECK: stablehlo.add %[[FOLDED]], %{{.*}} : tensor<1xi32>
  // CHECK: sdy.named_computation<"approx_topk">
  // CHECK:   %[[LOCAL_K:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // CHECK:   stablehlo.custom_call @stablehlo.dynamic_approx_top_k(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[LOCAL_K]])
  %c2 = stablehlo.constant dense<2> : tensor<1xi32>
  %sc = sdy.sharding_constraint %c2 <@mesh, [{}]> : tensor<1xi32>
  %add0 = stablehlo.add %sc, %c2 : tensor<1xi32>
  %c1 = stablehlo.constant dense<1> : tensor<1xi32>
  %c4_s = stablehlo.constant dense<4> : tensor<i32>
  %c4_dyn = stablehlo.dynamic_broadcast_in_dim %c4_s, %c1, dims = [] : (tensor<i32>, tensor<1xi32>) -> tensor<?xi32>
  %add1 = stablehlo.add %add0, %c4_dyn : (tensor<1xi32>, tensor<?xi32>) -> tensor<?xi32>
  %shape = stablehlo.reshape %add1 : (tensor<?xi32>) -> tensor<1xi32>
  %iota = stablehlo.dynamic_iota %shape, dim = 0 : (tensor<1xi32>) -> tensor<?xf32>
  %k = stablehlo.constant dense<4> : tensor<i32>
  %sc_k = sdy.sharding_constraint %k <@mesh, []> : tensor<i32>
  %topk:2 = sdy.named_computation<"approx_topk">(%arg0, %arg1, %arg2, %arg3, %sc_k)
      (%v: tensor<16xf32>, %i: tensor<16xi32>, %iv: tensor<f32>, %ii: tensor<i32>, %kv: tensor<i32>) {
    %res:2 = stablehlo.custom_call @stablehlo.dynamic_approx_top_k(%v, %i, %iv, %ii, %kv) {
      called_computations = [@comparator],
      mhlo.backend_config = {aggregate_to_topk = true, is_fallback = true, recall_target = 0.95 : f32, reduction_dim = 0 : i64, reduction_input_size_override = -1 : i64}
    } : (tensor<16xf32>, tensor<16xi32>, tensor<f32>, tensor<i32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
    sdy.return %res#0, %res#1 : tensor<4xf32>, tensor<4xi32>
  } : (tensor<16xf32>, tensor<16xi32>, tensor<f32>, tensor<i32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
  return %iota, %topk#0, %topk#1 : tensor<?xf32>, tensor<4xf32>, tensor<4xi32>
}

func.func private @comparator(%a: tensor<f32>, %b: tensor<f32>, %c: tensor<i32>, %d: tensor<i32>) -> tensor<i1> {
  %0 = stablehlo.compare GT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
  return %0 : tensor<i1>
}
