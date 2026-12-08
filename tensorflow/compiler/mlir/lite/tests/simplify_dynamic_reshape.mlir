// RUN: litert-opt %s -tfl-simplify-dynamic-reshape -canonicalize | FileCheck %s

// CHECK-LABEL: @ReplaceDynamicBatchReshapeShapeWithConst
func.func @ReplaceDynamicBatchReshapeShapeWithConst(%arg0: tensor<?x64x64x32xf32>) -> tensor<?x64x32x64xf32> {
  %cst_0 = arith.constant dense<[0]> : tensor<1xi32>
  %cst_1 = arith.constant dense<[1]> : tensor<1xi32>
  %cst_64 = arith.constant dense<64> : tensor<i32>
  %cst_32 = arith.constant dense<32> : tensor<i32>
  %0 = "tfl.shape"(%arg0) : (tensor<?x64x64x32xf32>) -> tensor<4xi32>
  %1 = "tfl.strided_slice"(%0, %cst_0, %cst_1, %cst_1) <{begin_mask = 0 : i32, ellipsis_mask = 0 : i32, end_mask = 0 : i32, new_axis_mask = 0 : i32, offset = false, shrink_axis_mask = 1 : i32}> : (tensor<4xi32>, tensor<1xi32>, tensor<1xi32>, tensor<1xi32>) -> tensor<i32>
  %2 = "tfl.pack"(%1, %cst_64, %cst_32, %cst_64) <{axis = 0 : i32, values_count = 4 : i32}> : (tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4xi32>
  %3 = "tfl.reshape"(%arg0, %2) : (tensor<?x64x64x32xf32>, tensor<4xi32>) -> tensor<?x64x32x64xf32>
  func.return %3 : tensor<?x64x32x64xf32>

  // CHECK-NOT: tfl.shape
  // CHECK-NOT: tfl.strided_slice
  // CHECK-NOT: tfl.pack
  // CHECK: %[[CST:.*]] = arith.constant dense<[-1, 64, 32, 64]> : tensor<4xi32>
  // CHECK: %[[RES:.*]] = "tfl.reshape"(%arg0, %[[CST]]) : (tensor<?x64x64x32xf32>, tensor<4xi32>) -> tensor<?x64x32x64xf32>
  // CHECK: return %[[RES]]
}

// CHECK-LABEL: @DoNotReplaceStaticInputOrOutputReshape
func.func @DoNotReplaceStaticInputOrOutputReshape(%arg0: tensor<1x64x64x32xf32>, %arg1: tensor<i32>) -> tensor<?x64x32x64xf32> {
  %cst_64 = arith.constant dense<64> : tensor<i32>
  %cst_32 = arith.constant dense<32> : tensor<i32>
  %0 = "tfl.pack"(%arg1, %cst_64, %cst_32, %cst_64) <{axis = 0 : i32, values_count = 4 : i32}> : (tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4xi32>
  %1 = "tfl.reshape"(%arg0, %0) : (tensor<1x64x64x32xf32>, tensor<4xi32>) -> tensor<?x64x32x64xf32>
  func.return %1 : tensor<?x64x32x64xf32>

  // CHECK: %[[PACK:.*]] = "tfl.pack"
  // CHECK: %[[RES:.*]] = "tfl.reshape"(%arg0, %[[PACK]]) : (tensor<1x64x64x32xf32>, tensor<4xi32>) -> tensor<?x64x32x64xf32>
  // CHECK: return %[[RES]]
}

// CHECK-LABEL: @DoNotReplaceBlockArgReshapeShape
func.func @DoNotReplaceBlockArgReshapeShape(%arg0: tensor<?x10x1xf32>, %arg1: tensor<3xi32>) -> tensor<?x5x2xf32> {
  %0 = "tfl.reshape"(%arg0, %arg1) : (tensor<?x10x1xf32>, tensor<3xi32>) -> tensor<?x5x2xf32>
  func.return %0 : tensor<?x5x2xf32>

  // CHECK: %[[RES:.*]] = "tfl.reshape"(%arg0, %arg1) : (tensor<?x10x1xf32>, tensor<3xi32>) -> tensor<?x5x2xf32>
  // CHECK: return %[[RES]]
}

// CHECK-LABEL: @DoNotReplaceUnrankedReshapeOutput
func.func @DoNotReplaceUnrankedReshapeOutput(%arg0: tensor<?x4xf32>, %arg1: tensor<i32>) -> tensor<*xf32> {
  %cst_4 = arith.constant dense<4> : tensor<i32>
  %0 = "tfl.pack"(%arg1, %cst_4) <{axis = 0 : i32, values_count = 2 : i32}> : (tensor<i32>, tensor<i32>) -> tensor<2xi32>
  %1 = "tfl.reshape"(%arg0, %0) : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<*xf32>
  func.return %1 : tensor<*xf32>

  // CHECK: %[[PACK:.*]] = "tfl.pack"
  // CHECK: %[[RES:.*]] = "tfl.reshape"(%arg0, %[[PACK]]) : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<*xf32>
  // CHECK: return %[[RES]]
}

// CHECK-LABEL: @DoNotReplaceMultiDynamicDimReshapeShape
func.func @DoNotReplaceMultiDynamicDimReshapeShape(%arg0: tensor<?x?x64xf32>, %arg1: tensor<i32>, %arg2: tensor<i32>) -> tensor<?x?x64xf32> {
  %cst_64 = arith.constant dense<64> : tensor<i32>
  %0 = "tfl.pack"(%arg1, %arg2, %cst_64) <{axis = 0 : i32, values_count = 3 : i32}> : (tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3xi32>
  %1 = "tfl.reshape"(%arg0, %0) : (tensor<?x?x64xf32>, tensor<3xi32>) -> tensor<?x?x64xf32>
  func.return %1 : tensor<?x?x64xf32>

  // CHECK: %[[PACK:.*]] = "tfl.pack"
  // CHECK: %[[RES:.*]] = "tfl.reshape"(%arg0, %[[PACK]]) : (tensor<?x?x64xf32>, tensor<3xi32>) -> tensor<?x?x64xf32>
  // CHECK: return %[[RES]]
}

// CHECK-LABEL: @DoNotReplaceDynamicAndZeroDimReshapeShape
func.func @DoNotReplaceDynamicAndZeroDimReshapeShape(%arg0: tensor<?x0x64xf32>, %arg1: tensor<i32>) -> tensor<?x0x64xf32> {
  %cst_0 = arith.constant dense<0> : tensor<i32>
  %cst_64 = arith.constant dense<64> : tensor<i32>
  %0 = "tfl.pack"(%arg1, %cst_0, %cst_64) <{axis = 0 : i32, values_count = 3 : i32}> : (tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3xi32>
  %1 = "tfl.reshape"(%arg0, %0) : (tensor<?x0x64xf32>, tensor<3xi32>) -> tensor<?x0x64xf32>
  func.return %1 : tensor<?x0x64xf32>

  // CHECK: %[[PACK:.*]] = "tfl.pack"
  // CHECK: %[[RES:.*]] = "tfl.reshape"(%arg0, %[[PACK]]) : (tensor<?x0x64xf32>, tensor<3xi32>) -> tensor<?x0x64xf32>
  // CHECK: return %[[RES]]
}

// CHECK-LABEL: @DoNotReplaceDynamicPseudoConstInputReshape
func.func @DoNotReplaceDynamicPseudoConstInputReshape(%arg0: tensor<i32>) -> tensor<?x2xi32> {
  %cst_input = "tfl.pseudo_const"() <{value = dense<[1, 2, 3, 4]> : tensor<4xi32>}> : () -> tensor<?xi32>
  %cst_2 = arith.constant dense<2> : tensor<i32>
  %0 = "tfl.pack"(%arg0, %cst_2) <{axis = 0 : i32, values_count = 2 : i32}> : (tensor<i32>, tensor<i32>) -> tensor<2xi32>
  %1 = "tfl.reshape"(%cst_input, %0) : (tensor<?xi32>, tensor<2xi32>) -> tensor<?x2xi32>
  func.return %1 : tensor<?x2xi32>

  // CHECK: %[[PACK:.*]] = "tfl.pack"
  // CHECK: %[[RES:.*]] = "tfl.reshape"(%{{.*}}, %[[PACK]]) : (tensor<?xi32>, tensor<2xi32>) -> tensor<?x2xi32>
  // CHECK: return %[[RES]]
}

// CHECK-LABEL: @DoNotReplaceOverflowingStaticOutputDimsReshape
func.func @DoNotReplaceOverflowingStaticOutputDimsReshape(%arg0: tensor<?xf32>, %arg1: tensor<i32>) -> tensor<?x2147483647x2147483647x2147483647xf32> {
  %cst_max = arith.constant dense<2147483647> : tensor<i32>
  %0 = "tfl.pack"(%arg1, %cst_max, %cst_max, %cst_max) <{axis = 0 : i32, values_count = 4 : i32}> : (tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4xi32>
  %1 = "tfl.reshape"(%arg0, %0) : (tensor<?xf32>, tensor<4xi32>) -> tensor<?x2147483647x2147483647x2147483647xf32>
  func.return %1 : tensor<?x2147483647x2147483647x2147483647xf32>

  // CHECK: %[[PACK:.*]] = "tfl.pack"
  // CHECK: %[[RES:.*]] = "tfl.reshape"(%arg0, %[[PACK]]) : (tensor<?xf32>, tensor<4xi32>) -> tensor<?x2147483647x2147483647x2147483647xf32>
  // CHECK: return %[[RES]]
}
