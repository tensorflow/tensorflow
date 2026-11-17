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
// RUN: sdy_opt %s --split-input-file -xla-sdy-stablehlo-export-manual-reduction-collectives 2>&1 | FileCheck %s

sdy.mesh @mesh_x_2_y_2 = <["x"=2, "y"=2]>
sdy.mesh @mesh_x_2_y_4_z_2 = <["x"=2, "y"=4, "z"=2]>
sdy.mesh @mesh_x_4_y_2_z_2 = <["x"=4, "y"=2, "z"=2]>
sdy.mesh @mesh_x_4_y_6 = <["x"=4, "y"=6]>
sdy.mesh @mesh_x_2_y_2_non_iota = <["x"=2, "y"=2], device_ids=[3, 2, 1, 0]>

// CHECK-LABEL: func @all_reduce_input_no_unreduced_axes
func.func @all_reduce_input_no_unreduced_axes(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}]>}) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh_x_2_y_2, [{"y"}, {}]>
  // CHECK-NEXT: return %[[ALL_REDUCE]] : tensor<8x8xf32>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh_x_2_y_2, [{"y"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @all_reduce_f32
func.func @all_reduce_f32(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>}) -> tensor<8x8xf32> {
  // CHECK-NEXT:          %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:              in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>]
  // CHECK-SAME:              out_shardings=[<@mesh_x_2_y_2, [{"y"}, {}]>]
  // CHECK-SAME:              manual_axes={"x", "y"} (%arg1: tensor<4x8xf32>) {
  // CHECK-NEXT:            %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[ADD:.*]] = stablehlo.add %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT:            }) : (tensor<4x8xf32>) -> tensor<4x8xf32>
  // CHECK-NEXT:            sdy.return %[[ALL_REDUCE]] : tensor<4x8xf32>
  // CHECK-NEXT:          } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT:          return %[[MANUAL_COMP]] : tensor<8x8xf32>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh_x_2_y_2, [{"y"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @all_reduce_i64
func.func @all_reduce_i64(%arg0: tensor<8x8xi64> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{}, {"x"}], unreduced={"y"}>}) -> tensor<8x8xi64> {
  // CHECK-NEXT:          %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:              in_shardings=[<@mesh_x_2_y_2, [{}, {"x"}], unreduced={"y"}>]
  // CHECK-SAME:              out_shardings=[<@mesh_x_2_y_2, [{}, {"x"}]>]
  // CHECK-SAME:              manual_axes={"x", "y"} (%arg1: tensor<8x4xi64>) {
  // CHECK-NEXT:            %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK-NEXT:            ^bb0(%arg2: tensor<i64>, %arg3: tensor<i64>):
  // CHECK-NEXT:              %[[ADD:.*]] = stablehlo.add %arg2, %arg3 : tensor<i64>
  // CHECK-NEXT:              stablehlo.return %[[ADD]] : tensor<i64>
  // CHECK-NEXT:            }) : (tensor<8x4xi64>) -> tensor<8x4xi64>
  // CHECK-NEXT:            sdy.return %[[ALL_REDUCE]] : tensor<8x4xi64>
  // CHECK-NEXT:          } : (tensor<8x8xi64>) -> tensor<8x8xi64>
  // CHECK-NEXT:          return %[[MANUAL_COMP]] : tensor<8x8xi64>
  %0 = sdy.all_reduce {"y"} %arg0 out_sharding=<@mesh_x_2_y_2, [{}, {"x"}]> : tensor<8x8xi64>
  return %0 : tensor<8x8xi64>
}

// CHECK-LABEL: func @all_reduce_to_fully_replicated
func.func @all_reduce_to_fully_replicated(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{}, {}], unreduced={"x", "y"}>}) -> tensor<8x8xf32> {
  // CHECK-NEXT:          %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:              in_shardings=[<@mesh_x_2_y_2, [{}, {}], unreduced={"x", "y"}>]
  // CHECK-SAME:              out_shardings=[<@mesh_x_2_y_2, [{}, {}]>]
  // CHECK-SAME:              manual_axes={"x", "y"} (%arg1: tensor<8x8xf32>) {
  // CHECK-NEXT:            %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[ADD:.*]] = stablehlo.add %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT:            }) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT:            sdy.return %[[ALL_REDUCE]] : tensor<8x8xf32>
  // CHECK-NEXT:          } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT:          return %[[MANUAL_COMP]] : tensor<8x8xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh_x_2_y_2, [{}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @all_reduce_single_axis
func.func @all_reduce_single_axis(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>}) -> tensor<8x8xf32> {
  // CHECK{LITERAL}: replica_groups = dense<[[0, 2], [1, 3]]>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh_x_2_y_2, [{"y"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @all_reduce_single_axis_2
func.func @all_reduce_single_axis_2(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"x"}, {}], unreduced={"y"}>}) -> tensor<8x8xf32> {
  // CHECK{LITERAL}: replica_groups = dense<[[0, 1], [2, 3]]>
  %0 = sdy.all_reduce {"y"} %arg0 out_sharding=<@mesh_x_2_y_2, [{"x"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @all_reduce_single_axis_3
func.func @all_reduce_single_axis_3(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_4_z_2, [{"x"}, {"z"}], unreduced={"y"}>}) -> tensor<8x8xf32> {
  // CHECK{LITERAL}: replica_groups = dense<[[0, 2, 4, 6], [1, 3, 5, 7], [8, 10, 12, 14], [9, 11, 13, 15]]>
  %0 = sdy.all_reduce {"y"} %arg0 out_sharding=<@mesh_x_2_y_4_z_2, [{"x"}, {"z"}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @all_reduce_multiple_axes
func.func @all_reduce_multiple_axes(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{}, {}], unreduced={"x", "y"}>}) -> tensor<8x8xf32> {
  // CHECK{LITERAL}: replica_groups = dense<[[0, 1, 2, 3]]>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh_x_2_y_2, [{}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @all_reduce_non_iota_device_order
func.func @all_reduce_non_iota_device_order(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2_non_iota, [{"y"}, {}], unreduced={"x"}>}) -> tensor<8x8xf32> {
  // CHECK{LITERAL}: replica_groups = dense<[[3, 1], [2, 0]]>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh_x_2_y_2_non_iota, [{"y"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @all_reduce_sub_axis
func.func @all_reduce_sub_axis(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_4_y_6, [{}, {}], unreduced={"x", "y"}>}) -> tensor<8x8xf32> {
  // CHECK{LITERAL}: replica_groups = dense<[[0, 1, 2, 6, 7, 8, 12, 13, 14, 18, 19, 20], [3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23]]>
  %0 = sdy.all_reduce {"x", "y":(2)3} %arg0 out_sharding=<@mesh_x_4_y_6, [{}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @partial_all_reduce
func.func @partial_all_reduce(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{}, {}], unreduced={"x", "y"}>}) -> tensor<8x8xf32> {
  // CHECK-NEXT:          %[[MANUAL_COMP_X:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:              in_shardings=[<@mesh_x_2_y_2, [{}, {}], unreduced={"x", "y"}>]
  // CHECK-SAME:              out_shardings=[<@mesh_x_2_y_2, [{}, {}], unreduced={"y"}>]
  // CHECK-SAME:              manual_axes={"x", "y"} (%arg1: tensor<8x8xf32>) {
  // CHECK-NEXT:            %[[ALL_REDUCE_X:.*]] = "stablehlo.all_reduce"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = 10, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
  // CHECK-SAME:              use_global_device_ids}>
  // CHECK:                 sdy.return %[[ALL_REDUCE_X]]
  // CHECK-NEXT:          } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT:          %[[ADD:.*]] = stablehlo.add %[[MANUAL_COMP_X]], %[[MANUAL_COMP_X]]
  // CHECK-SAME:            {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{}, {}], unreduced={"y"}>]>}
  // CHECK-NEXT:          %[[MANUAL_COMP_Y:.*]] = sdy.manual_computation(%[[ADD]])
  // CHECK-SAME:              in_shardings=[<@mesh_x_2_y_2, [{}, {}], unreduced={"y"}>]
  // CHECK-SAME:              out_shardings=[<@mesh_x_2_y_2, [{}, {}]>]
  // CHECK-SAME:              manual_axes={"x", "y"} (%arg1: tensor<8x8xf32>) {
  // CHECK-NEXT:            %[[ALL_REDUCE_Y:.*]] = "stablehlo.all_reduce"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = 11, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>,
  // CHECK-SAME:              use_global_device_ids}>
  // CHECK:                 sdy.return %[[ALL_REDUCE_X]]
  // CHECK-NEXT:          } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT:          return %[[MANUAL_COMP_Y]]
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh_x_2_y_2, [{}, {}], unreduced={"y"}> : tensor<8x8xf32>
  %1 = stablehlo.add %0, %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{}, {}], unreduced={"y"}>]>} : tensor<8x8xf32>
  %2 = sdy.all_reduce {"y"} %1 out_sharding=<@mesh_x_2_y_2, [{}, {}]> : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_single_dim
func.func @reduce_scatter_single_dim(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>}) -> tensor<8x8xf32> {
  // CHECK-NEXT:          %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:              in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>]
  // CHECK-SAME:              out_shardings=[<@mesh_x_2_y_2, [{"y"}, {"x"}]>]
  // CHECK-SAME:              manual_axes={"x", "y"} (%arg1: tensor<4x8xf32>) {
  // CHECK-NEXT:            %[[REDUCE_SCATTER:.*]] = "stablehlo.reduce_scatter"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = 12, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
  // CHECK-SAME:              scatter_dimension = 1 : i64,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[ADD:.*]] = stablehlo.add %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT:            }) : (tensor<4x8xf32>) -> tensor<4x4xf32>
  // CHECK-NEXT:            sdy.return %[[REDUCE_SCATTER]] : tensor<4x4xf32>
  // CHECK-NEXT:          } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT:          return %[[MANUAL_COMP]] : tensor<8x8xf32>
  %0 = sdy.reduce_scatter [{}, {"x"}] %arg0 out_sharding=<@mesh_x_2_y_2, [{"y"}, {"x"}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_multiple_dims
func.func @reduce_scatter_multiple_dims(%arg0: tensor<8x8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_4_y_2_z_2, [{}, {}, {}], unreduced={"x", "y", "z"}>}) -> tensor<8x8x8xf32> {
  // CHECK-NEXT:          %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:              in_shardings=[<@mesh_x_4_y_2_z_2, [{}, {}, {}], unreduced={"x", "y", "z"}>]
  // CHECK-SAME:              out_shardings=[<@mesh_x_4_y_2_z_2, [{"z", "x"}, {}, {"y"}]>]
  // CHECK-SAME:              manual_axes={"x", "y", "z"} (%arg1: tensor<8x8x8xf32>) {
  // CHECK-NEXT:            %[[REDUCE_SCATTER_1:.*]] = "stablehlo.reduce_scatter"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = 13, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 4, 8, 12, 1, 5, 9, 13], [2, 6, 10, 14, 3, 7, 11, 15]]> : tensor<2x8xi64>,
  // CHECK-SAME:              scatter_dimension = 0 : i64,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK:                 }) : (tensor<8x8x8xf32>) -> tensor<1x8x8xf32>
  // CHECK-NEXT:            %[[REDUCE_SCATTER_2:.*]] = "stablehlo.reduce_scatter"(%[[REDUCE_SCATTER_1]]) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = 14, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 2], [1, 3], [4, 6], [5, 7], [8, 10], [9, 11], [12, 14], [13, 15]]> : tensor<8x2xi64>,
  // CHECK-SAME:              scatter_dimension = 2 : i64,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK:                 }) : (tensor<1x8x8xf32>) -> tensor<1x8x4xf32>
  // CHECK-NEXT:            sdy.return %[[REDUCE_SCATTER_2]] : tensor<1x8x4xf32>
  // CHECK-NEXT:          } : (tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
  // CHECK-NEXT:          return %[[MANUAL_COMP]] : tensor<8x8x8xf32>
  %0 = sdy.reduce_scatter [{"z", "x"}, {}, {"y"}] %arg0 out_sharding=<@mesh_x_4_y_2_z_2, [{"z", "x"}, {}, {"y"}]> : tensor<8x8x8xf32>
  return %0 : tensor<8x8x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_further_shard_single_dim
func.func @reduce_scatter_further_shard_single_dim(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>}) -> tensor<8x8xf32> {
  // CHECK-NEXT:          %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:              in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>]
  // CHECK-SAME:              out_shardings=[<@mesh_x_2_y_2, [{"y", "x"}, {}]>]
  // CHECK-SAME:              manual_axes={"x", "y"} (%arg1: tensor<4x8xf32>) {
  // CHECK-NEXT:            %[[REDUCE_SCATTER:.*]] = "stablehlo.reduce_scatter"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = 15, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
  // CHECK-SAME:              scatter_dimension = 0 : i64,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK:                 }) : (tensor<4x8xf32>) -> tensor<2x8xf32>
  // CHECK-NEXT:            sdy.return %[[REDUCE_SCATTER]] : tensor<2x8xf32>
  // CHECK-NEXT:          } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT:          return %[[MANUAL_COMP]] : tensor<8x8xf32>
  %0 = sdy.reduce_scatter [{"x"}, {}] %arg0 out_sharding=<@mesh_x_2_y_2, [{"y", "x"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// CHECK-LABEL: func @unique_channel_handle
func.func @unique_channel_handle(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>},
    %arg1: !stablehlo.token) -> tensor<16x16xf32> {
  %token = "stablehlo.send"(%arg0, %arg1) <{
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 2>,
      is_host_transfer = true}> :
      (tensor<8x8xf32>, !stablehlo.token) -> !stablehlo.token
  // CHECK:               "stablehlo.all_reduce"
  // CHECK-SAME:            channel_handle = #stablehlo.channel_handle<handle = 6, type = 1>,
  // CHECK-SAME{LITERAL}:   replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>, use_global_device_ids
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xf32>
  %1 = stablehlo.add %0, %0 : tensor<8x8xf32>
  %2 = "stablehlo.all_gather"(%1) <{
      all_gather_dim = 0 : i64,
      replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>
    }> : (tensor<8x8xf32>) -> tensor<16x8xf32>
  %3 = "stablehlo.all_gather"(%2) <{
      all_gather_dim = 1 : i64,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
      replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
      use_global_device_ids
    }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"y"}>]>} : (tensor<16x8xf32>) -> tensor<16x16xf32>
  // CHECK:               "stablehlo.all_reduce"
  // CHECK-SAME:            channel_handle = #stablehlo.channel_handle<handle = 7, type = 1>,
  // CHECK-SAME{LITERAL}:   replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, use_global_device_ids
  %4 = sdy.all_reduce {"y"} %3 out_sharding=<@mesh, [{}, {}]> : tensor<16x16xf32>
  return %4 : tensor<16x16xf32>
}

// CHECK-LABEL: func @unique_channel_handle_2
func.func @unique_channel_handle_2(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>}) -> tensor<8x8xf32> {
  // CHECK:               "stablehlo.all_reduce"
  // CHECK-SAME:            channel_handle = #stablehlo.channel_handle<handle = 8, type = 1>,
  // CHECK-SAME{LITERAL}:   replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>, use_global_device_ids
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=4, "y"=2]>

// CHECK-LABEL: func @unreduced_transpose_of_unreduced_dot
func.func @unreduced_transpose_of_unreduced_dot(%arg0: tensor<8x4xf32>, %arg1: tensor<4x2xf32>) -> tensor<2x8xf32> {
  // CHECK-NEXT: %[[DOT_GENERAL:.*]] = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x", "y"}>]>}
  // CHECK-NEXT: %[[TRANSPOSE:.*]] = stablehlo.transpose %[[DOT_GENERAL]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x", "y"}>]>}
  // CHECK-NEXT: return %[[TRANSPOSE]]
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x", "y"}>]>} : (tensor<8x4xf32>, tensor<4x2xf32>) -> tensor<8x2xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x", "y"}>]>} : (tensor<8x2xf32>) -> tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}

// CHECK-LABEL: func @unreduced_transpose_of_dot_without_sharding
func.func @unreduced_transpose_of_dot_without_sharding(%arg0: tensor<8x4xf32>, %arg1: tensor<4x2xf32>) -> tensor<2x8xf32> {
  // CHECK-NEXT: %[[DOT_GENERAL:.*]] = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x", "y"}>]>}
  // CHECK-NEXT: %[[TRANSPOSE:.*]] = stablehlo.transpose %[[DOT_GENERAL]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x", "y"}>]>}
  // CHECK-NEXT: return %[[TRANSPOSE]]
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x4xf32>, tensor<4x2xf32>) -> tensor<8x2xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x", "y"}>]>} : (tensor<8x2xf32>) -> tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}

// CHECK-LABEL: func @unreduced_sharded_transpose_of_sharded_dot_without_unreduced
func.func @unreduced_sharded_transpose_of_sharded_dot_without_unreduced(%arg0: tensor<8x4xf32>, %arg1: tensor<4x2xf32>) -> tensor<2x8xf32> {
  // CHECK-NEXT: %[[DOT_GENERAL:.*]] = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}], unreduced={"y"}>]>}
  // CHECK-NEXT: %[[TRANSPOSE:.*]] = stablehlo.transpose %[[DOT_GENERAL]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}], unreduced={"y"}>]>}
  // CHECK-NEXT: return %[[TRANSPOSE]]
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<8x4xf32>, tensor<4x2xf32>) -> tensor<8x2xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}], unreduced={"y"}>]>} : (tensor<8x2xf32>) -> tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}

// CHECK-LABEL: func @unreduced_transpose_of_dot_with_overlapping_dim_sharding
func.func @unreduced_transpose_of_dot_with_overlapping_dim_sharding(%arg0: tensor<8x4xf32>, %arg1: tensor<4x2xf32>) -> tensor<2x8xf32> {
  // CHECK-NEXT: %[[DOT_GENERAL:.*]] = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x":(2)2}]>]>}
  // CHECK-NEXT: %[[TRANSPOSE:.*]] = stablehlo.transpose %[[DOT_GENERAL]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x", "y"}>]>}
  // CHECK-NEXT: return %[[TRANSPOSE]]
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x":(2)2}]>]>} : (tensor<8x4xf32>, tensor<4x2xf32>) -> tensor<8x2xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x", "y"}>]>} : (tensor<8x2xf32>) -> tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}

// CHECK-LABEL: func @propagate_unreduced_backwards_through_chain_of_ops
func.func @propagate_unreduced_backwards_through_chain_of_ops(%arg0: tensor<8x4xf32>, %arg1: tensor<4x2xf32>) -> tensor<2x4x2xf32> {
  // CHECK-NEXT: %[[DOT_GENERAL:.*]] = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}], unreduced={"y"}>]>}
  // CHECK-NEXT: %[[TRANSPOSE:.*]] = stablehlo.transpose %[[DOT_GENERAL]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}], unreduced={"y"}>]>}
  // CHECK-NEXT: %[[COPY:.*]] = mhlo.copy %[[TRANSPOSE]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"y"}>]>}
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[COPY]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}], unreduced={"y"}>]>}
  // CHECK-NEXT: return %[[RESHAPE]]
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<8x4xf32>, tensor<4x2xf32>) -> tensor<8x2xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x2xf32>) -> tensor<2x8xf32>
  %2 = mhlo.copy %1 : tensor<2x8xf32>
  %3 = stablehlo.reshape %2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}], unreduced={"y"}>]>} : (tensor<2x8xf32>) -> tensor<2x4x2xf32>
  return %3 : tensor<2x4x2xf32>
}

// CHECK-LABEL: func @unreduced_sine_of_replicated_dot
func.func @unreduced_sine_of_replicated_dot(%arg0: tensor<8x4xf32>, %arg1: tensor<4x2xf32>) -> tensor<8x2xf32> {
  // CHECK-NEXT: %[[DOT_GENERAL:.*]] = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // CHECK-NEXT: %[[SINE:.*]] = stablehlo.sine %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x"}>]>}
  // CHECK-NEXT: return %[[SINE]]
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xf32>, tensor<4x2xf32>) -> tensor<8x2xf32>
  %1 = stablehlo.sine %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x"}>]>} : tensor<8x2xf32>
  return %1 : tensor<8x2xf32>
}

// CHECK-LABEL: func @sharded_to_unreduced
func.func @sharded_to_unreduced(%arg0: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> tensor<16x16xf32> {
  // CHECK-NEXT: %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:     in_shardings=[<@mesh, [{"x"}, {"y"}]>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{}, {"y"}], unreduced={"x"}>]
  // CHECK-SAME:     manual_axes={"x", "y"} (%arg1: tensor<4x8xf32>) {
  // CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT:   %[[BROADCAST:.*]] = stablehlo.broadcast %[[CST]], sizes = [16, 8] : (tensor<f32>) -> tensor<16x8xf32>
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[PID_I32:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // CHECK-NEXT:   %[[C2:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT:   %[[REM2:.*]] = stablehlo.remainder %[[PID_I32]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID_I32]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[C4:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // CHECK-NEXT:   %[[REM4:.*]] = stablehlo.remainder %[[DIV2]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV4:.*]] = stablehlo.divide %[[DIV2]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT:   %[[C4_2:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // CHECK-NEXT:   %[[MULT:.*]] = stablehlo.multiply %[[REM4]], %[[C4_2]] : tensor<i32>
  // CHECK-NEXT:   %[[DUS:.*]] = stablehlo.dynamic_update_slice %[[BROADCAST]], %arg1, %[[MULT]], %[[C0]] : (tensor<16x8xf32>, tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<16x8xf32>
  // CHECK-NEXT:   sdy.return %[[DUS]] : tensor<16x8xf32>
  // CHECK-NEXT: } : (tensor<16x16xf32>) -> tensor<16x16xf32>
  // CHECK-NEXT: return %[[MANUAL_COMP]] : tensor<16x16xf32>
  %0 = sdy.sharded_to_unreduced [{"x"}, {}] %arg0 out_sharding=<@mesh, [{}, {"y"}], unreduced={"x"}> : tensor<16x16xf32>
  return %0 : tensor<16x16xf32>
}

// -----

sdy.mesh @mesh_x_2_y_4 = <["x"=2, "y"=4]>
sdy.mesh @mesh_x_2_y_4_z_3 = <["x"=2, "y"=4, "z"=3]>

// CHECK-LABEL: func @sharded_to_unreduced_two_axes
func.func @sharded_to_unreduced_two_axes(%arg0: tensor<8x5xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_4, [{"x", "y"}, {}]>}) -> tensor<8x5xf32> {
  // CHECK-NEXT: %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:     in_shardings=[<@mesh_x_2_y_4, [{"x", "y"}, {}]>]
  // CHECK-SAME:     out_shardings=[<@mesh_x_2_y_4, [{}, {}], unreduced={"x", "y"}>]
  // CHECK-SAME:     manual_axes={"x", "y"} (%arg1: tensor<1x5xf32>) {
  // CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT:   %[[BROADCAST:.*]] = stablehlo.broadcast %[[CST]], sizes = [8, 5] : (tensor<f32>) -> tensor<8x5xf32>
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[PID_I32:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // CHECK-NEXT:   %[[C4:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // CHECK-NEXT:   %[[REM_Y:.*]] = stablehlo.remainder %[[PID_I32]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_Y:.*]] = stablehlo.divide %[[PID_I32]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[C2:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT:   %[[REM_X:.*]] = stablehlo.remainder %[[DIV_Y]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_X:.*]] = stablehlo.divide %[[DIV_Y]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT:   %[[MUL_X:.*]] = stablehlo.multiply %[[REM_X]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[ADD_Y:.*]] = stablehlo.add %[[MUL_X]], %[[REM_Y]] : tensor<i32>
  // CHECK-NEXT:   %[[LOCAL_DIM:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // CHECK-NEXT:   %[[OFFSET:.*]] = stablehlo.multiply %[[ADD_Y]], %[[LOCAL_DIM]] : tensor<i32>
  // CHECK-NEXT:   %[[DUS:.*]] = stablehlo.dynamic_update_slice %[[BROADCAST]], %arg1, %[[OFFSET]], %[[C0]] : (tensor<8x5xf32>, tensor<1x5xf32>, tensor<i32>, tensor<i32>) -> tensor<8x5xf32>
  // CHECK-NEXT:   sdy.return %[[DUS]] : tensor<8x5xf32>
  // CHECK-NEXT: } : (tensor<8x5xf32>) -> tensor<8x5xf32>
  // CHECK-NEXT: return %[[MANUAL_COMP]] : tensor<8x5xf32>
  %0 = sdy.sharded_to_unreduced [{"x", "y"}, {}] %arg0 out_sharding=<@mesh_x_2_y_4, [{}, {}], unreduced={"x", "y"}> : tensor<8x5xf32>
  return %0 : tensor<8x5xf32>
}

// CHECK-LABEL: func @sharded_to_unreduced_three_axes
func.func @sharded_to_unreduced_three_axes(%arg0: tensor<48x5xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_4_z_3, [{"x", "y", "z"}, {}]>}) -> tensor<48x5xf32> {
  // CHECK-NEXT: %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:     in_shardings=[<@mesh_x_2_y_4_z_3, [{"x", "y", "z"}, {}]>]
  // CHECK-SAME:     out_shardings=[<@mesh_x_2_y_4_z_3, [{}, {}], unreduced={"x", "y", "z"}>]
  // CHECK-SAME:     manual_axes={"x", "y", "z"} (%arg1: tensor<2x5xf32>) {
  // CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT:   %[[BROADCAST:.*]] = stablehlo.broadcast %[[CST]], sizes = [48, 5] : (tensor<f32>) -> tensor<48x5xf32>
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[PID_I32:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // CHECK-NEXT:   %[[C3:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // CHECK-NEXT:   %[[REM_Z:.*]] = stablehlo.remainder %[[PID_I32]], %[[C3]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_Z:.*]] = stablehlo.divide %[[PID_I32]], %[[C3]] : tensor<i32>
  // CHECK-NEXT:   %[[C4:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // CHECK-NEXT:   %[[REM_Y:.*]] = stablehlo.remainder %[[DIV_Z]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_Y:.*]] = stablehlo.divide %[[DIV_Z]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[C2:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT:   %[[REM_X:.*]] = stablehlo.remainder %[[DIV_Y]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_X:.*]] = stablehlo.divide %[[DIV_Y]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT:   %[[MUL_X:.*]] = stablehlo.multiply %[[REM_X]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[ADD_Y:.*]] = stablehlo.add %[[MUL_X]], %[[REM_Y]] : tensor<i32>
  // CHECK-NEXT:   %[[MUL_XY:.*]] = stablehlo.multiply %[[ADD_Y]], %[[C3]] : tensor<i32>
  // CHECK-NEXT:   %[[ADD_Z:.*]] = stablehlo.add %[[MUL_XY]], %[[REM_Z]] : tensor<i32>
  // CHECK-NEXT:   %[[LOCAL_DIM:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT:   %[[OFFSET:.*]] = stablehlo.multiply %[[ADD_Z]], %[[LOCAL_DIM]] : tensor<i32>
  // CHECK-NEXT:   %[[DUS:.*]] = stablehlo.dynamic_update_slice %[[BROADCAST]], %arg1, %[[OFFSET]], %[[C0]] : (tensor<48x5xf32>, tensor<2x5xf32>, tensor<i32>, tensor<i32>) -> tensor<48x5xf32>
  // CHECK-NEXT:   sdy.return %[[DUS]] : tensor<48x5xf32>
  // CHECK-NEXT: } : (tensor<48x5xf32>) -> tensor<48x5xf32>
  // CHECK-NEXT: return %[[MANUAL_COMP]] : tensor<48x5xf32>
  %0 = sdy.sharded_to_unreduced [{"x", "y", "z"}, {}] %arg0 out_sharding=<@mesh_x_2_y_4_z_3, [{}, {}], unreduced={"x", "y", "z"}> : tensor<48x5xf32>
  return %0 : tensor<48x5xf32>
}

// -----

sdy.mesh @mesh = <["x"=4, "y"=2, "z"=3]>

// CHECK-LABEL: func @replicated_to_unreduced
func.func @replicated_to_unreduced(%arg0: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"y"}>}) -> tensor<16x16xf32> {
  // CHECK-NEXT: %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:     in_shardings=[<@mesh, [{}, {}], unreduced={"y"}>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{}, {}], unreduced={"x", "y", "z"}>]
  // CHECK-SAME:     manual_axes={"x", "y", "z"} (%arg1: tensor<16x16xf32>) {
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[PID_I32:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // CHECK-NEXT:   %[[C3:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // CHECK-NEXT:   %[[REM_Z:.*]] = stablehlo.remainder %[[PID_I32]], %[[C3]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_Z:.*]] = stablehlo.divide %[[PID_I32]], %[[C3]] : tensor<i32>
  // CHECK-NEXT:   %[[C2:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT:   %[[REM_Y:.*]] = stablehlo.remainder %[[DIV_Z]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_Y:.*]] = stablehlo.divide %[[DIV_Z]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[C4:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // CHECK-NEXT:   %[[REM_X:.*]] = stablehlo.remainder %[[DIV_Y]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_X:.*]] = stablehlo.divide %[[DIV_Y]], %[[C4]] : tensor<i32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT:   %[[CMP_X:.*]] = stablehlo.compare  EQ, %[[REM_X]], %[[C0]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // CHECK-NEXT:   %[[CMP_Z:.*]] = stablehlo.compare  EQ, %[[REM_Z]], %[[C0]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // CHECK-NEXT:   %[[PRED:.*]] = stablehlo.and %[[CMP_X]], %[[CMP_Z]] : tensor<i1>
  // CHECK-NEXT:   %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT:   %[[ZERO_BCAST:.*]] = stablehlo.broadcast %[[ZERO]], sizes = [16, 16] : (tensor<f32>) -> tensor<16x16xf32>
  // CHECK-NEXT:   %[[SELECT:.*]] = stablehlo.select %[[PRED]], %arg1, %[[ZERO_BCAST]] : tensor<i1>, tensor<16x16xf32>
  // CHECK-NEXT:   sdy.return %[[SELECT]] : tensor<16x16xf32>
  // CHECK-NEXT: } : (tensor<16x16xf32>) -> tensor<16x16xf32>
  // CHECK-NEXT: return %[[MANUAL_COMP]] : tensor<16x16xf32>
  %0 = sdy.replicated_to_unreduced {"x", "z"} %arg0 out_sharding=<@mesh, [{}, {}], unreduced={"x", "y", "z"}> : tensor<16x16xf32>
  return %0 : tensor<16x16xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// CHECK-LABEL: func @unreduced_constant
func.func @unreduced_constant() -> tensor<2x2xf32> {
  // CHECK-NEXT: %[[CONST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<{{\[\[}}0.000000e+00, 1.000000e+00], [2.000000e+00, 3.000000e+00]]> : tensor<2x2xf32>
  // CHECK-NEXT: %[[MANUAL_COMP:.*]] = sdy.manual_computation(%[[CONST]])
  // CHECK-SAME:     in_shardings=[<@mesh, [{"x"}, {}]>]
  // CHECK-SAME:     out_shardings=[<@mesh, [{"x"}, {}], unreduced={"y"}>]
  // CHECK-SAME:     manual_axes={"x", "y"} (%arg0: tensor<1x2xf32>) {
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[PID_I32:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // CHECK-NEXT:   %[[C2:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT:   %[[REM:.*]] = stablehlo.remainder %[[PID_I32]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID_I32]], %[[C2]] : tensor<i32>
  // CHECK-NEXT:   %[[C2_0:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT:   %[[REM_0:.*]] = stablehlo.remainder %[[DIV]], %[[C2_0]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_0:.*]] = stablehlo.divide %[[DIV]], %[[C2_0]] : tensor<i32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT:   %[[CMP:.*]] = stablehlo.compare  EQ, %[[REM]], %[[C0]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // CHECK-NEXT:   %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT:   %[[ZERO_BCAST:.*]] = stablehlo.broadcast %[[ZERO]], sizes = [1, 2] : (tensor<f32>) -> tensor<1x2xf32>
  // CHECK-NEXT:   %[[SELECT:.*]] = stablehlo.select %[[CMP]], %arg0, %[[ZERO_BCAST]] : tensor<i1>, tensor<1x2xf32>
  // CHECK-NEXT:   sdy.return %[[SELECT]] : tensor<1x2xf32>
  // CHECK-NEXT: } : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[MANUAL_COMP]] : tensor<2x2xf32>
  %0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}], unreduced={"y"}>]>} dense<[[0.0, 1.0], [2.0, 3.0]]> : tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}

// -----

sdy.mesh @mesh_x_2_y_2_max_min = <["x"=2, "y"=2]>

// CHECK-LABEL: func @all_reduce_max
func.func @all_reduce_max(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2_max_min, [{"y"}, {}], unreduced=max{"x"}>}) -> tensor<8x8xf32> {
  // CHECK:            %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1)
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[MAX:.*]] = stablehlo.maximum %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[MAX]] : tensor<f32>
  %0 = sdy.all_reduce max {"x"} %arg0 out_sharding=<@mesh_x_2_y_2_max_min, [{"y"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @all_reduce_min
func.func @all_reduce_min(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2_max_min, [{"y"}, {}], unreduced=min{"x"}>}) -> tensor<8x8xf32> {
  // CHECK:            %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1)
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[MIN:.*]] = stablehlo.minimum %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[MIN]] : tensor<f32>
  %0 = sdy.all_reduce min {"x"} %arg0 out_sharding=<@mesh_x_2_y_2_max_min, [{"y"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_x_2_y_2_rs = <["x"=2, "y"=2]>

// CHECK-LABEL: func @reduce_scatter_max
func.func @reduce_scatter_max(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2_rs, [{"y"}, {}], unreduced=max{"x"}>}) -> tensor<8x8xf32> {
  // CHECK:            %[[REDUCE_SCATTER:.*]] = "stablehlo.reduce_scatter"(%arg1)
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[MAX:.*]] = stablehlo.maximum %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[MAX]] : tensor<f32>
  %0 = sdy.reduce_scatter max [{}, {"x"}] %arg0 out_sharding=<@mesh_x_2_y_2_rs, [{"y"}, {"x"}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_min
func.func @reduce_scatter_min(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2_rs, [{"y"}, {}], unreduced=min{"x"}>}) -> tensor<8x8xf32> {
  // CHECK:            %[[REDUCE_SCATTER:.*]] = "stablehlo.reduce_scatter"(%arg1)
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[MIN:.*]] = stablehlo.minimum %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[MIN]] : tensor<f32>
  %0 = sdy.reduce_scatter min [{}, {"x"}] %arg0 out_sharding=<@mesh_x_2_y_2_rs, [{"y"}, {"x"}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_x_2_y_2 = <["x"=2, "y"=2]>

// CHECK-LABEL: func @all_reduce_max_multiple_axes
func.func @all_reduce_max_multiple_axes(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{}, {}], unreduced=max{"x", "y"}>}) -> tensor<8x8xf32> {
  // CHECK:            %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[MAX:.*]] = stablehlo.maximum %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[MAX]] : tensor<f32>
  %0 = sdy.all_reduce max {"x", "y"} %arg0 out_sharding=<@mesh_x_2_y_2, [{}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_x_2_y_2_non_iota = <["x"=2, "y"=2], device_ids=[3, 2, 1, 0]>

// CHECK-LABEL: func @all_reduce_min_non_iota_device_order
func.func @all_reduce_min_non_iota_device_order(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2_non_iota, [{"y"}, {}], unreduced=min{"x"}>}) -> tensor<8x8xf32> {
  // CHECK:            %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[3, 1], [2, 0]]> : tensor<2x2xi64>,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[MIN:.*]] = stablehlo.minimum %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[MIN]] : tensor<f32>
  %0 = sdy.all_reduce min {"x"} %arg0 out_sharding=<@mesh_x_2_y_2_non_iota, [{"y"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_x_2_y_4_z_2 = <["x"=2, "y"=4, "z"=2]>

// CHECK-LABEL: func @all_reduce_max_three_axes
func.func @all_reduce_max_three_axes(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_4_z_2, [{"x"}, {"z"}], unreduced=max{"y"}>}) -> tensor<8x8xf32> {
  // CHECK:            %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 2, 4, 6], [1, 3, 5, 7], [8, 10, 12, 14], [9, 11, 13, 15]]> : tensor<4x4xi64>,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[MAX:.*]] = stablehlo.maximum %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[MAX]] : tensor<f32>
  %0 = sdy.all_reduce max {"y"} %arg0 out_sharding=<@mesh_x_2_y_4_z_2, [{"x"}, {"z"}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_x_4_y_2_z_2 = <["x"=4, "y"=2, "z"=2]>

// CHECK-LABEL: func @reduce_scatter_max_multiple_dims
func.func @reduce_scatter_max_multiple_dims(%arg0: tensor<8x8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_4_y_2_z_2, [{}, {}, {}], unreduced=max{"x", "y", "z"}>}) -> tensor<8x8x8xf32> {
  // CHECK:            %[[REDUCE_SCATTER_1:.*]] = "stablehlo.reduce_scatter"(%arg1) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 4, 8, 12, 1, 5, 9, 13], [2, 6, 10, 14, 3, 7, 11, 15]]> : tensor<2x8xi64>,
  // CHECK-SAME:              scatter_dimension = 0 : i64,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[MAX_1:.*]] = stablehlo.maximum %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[MAX_1]] : tensor<f32>
  // CHECK:            %[[REDUCE_SCATTER_2:.*]] = "stablehlo.reduce_scatter"(%[[REDUCE_SCATTER_1]]) <{
  // CHECK-SAME:              channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // CHECK-SAME{LITERAL}:     replica_groups = dense<[[0, 2], [1, 3], [4, 6], [5, 7], [8, 10], [9, 11], [12, 14], [13, 15]]> : tensor<8x2xi64>,
  // CHECK-SAME:              scatter_dimension = 2 : i64,
  // CHECK-SAME:              use_global_device_ids}> ({
  // CHECK-NEXT:            ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
  // CHECK-NEXT:              %[[MAX_2:.*]] = stablehlo.maximum %arg2, %arg3 : tensor<f32>
  // CHECK-NEXT:              stablehlo.return %[[MAX_2]] : tensor<f32>
  %0 = sdy.reduce_scatter max [{"z", "x"}, {}, {"y"}] %arg0 out_sharding=<@mesh_x_4_y_2_z_2, [{"z", "x"}, {}, {"y"}]> : tensor<8x8x8xf32>
  return %0 : tensor<8x8x8xf32>
}

// -----

sdy.mesh @mesh_x_2_y_2 = <["x"=2, "y"=2]>

// CHECK-LABEL: func @all_reduce_sum_non_divisible
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>}) -> tensor<7x8xf32> {
// CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:   %[[MANUAL_COMP:.*]] = sdy.manual_computation(%[[PAD]])
// CHECK-SAME:       in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>]
// CHECK-SAME:       out_shardings=[<@mesh_x_2_y_2, [{"y"}, {}]>]
// CHECK-SAME:       manual_axes={"x", "y"} (%arg1: tensor<4x8xf32>) {
// CHECK-NEXT:     %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
// CHECK-SAME:       channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
// CHECK-SAME{LITERAL}: replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
// CHECK-SAME:       use_global_device_ids}> ({
// CHECK-NEXT:     ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
// CHECK-NEXT:       %[[ADD:.*]] = stablehlo.add %arg2, %arg3 : tensor<f32>
// CHECK-NEXT:       stablehlo.return %[[ADD]] : tensor<f32>
// CHECK-NEXT:     }) : (tensor<4x8xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:     sdy.return %[[ALL_REDUCE]] : tensor<4x8xf32>
// CHECK-NEXT:   } : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[MANUAL_COMP]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
// CHECK-NEXT:   return %[[SLICE]] : tensor<7x8xf32>
func.func @all_reduce_sum_non_divisible(%arg0: tensor<7x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>}) -> tensor<7x8xf32> {
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh_x_2_y_2, [{"y"}, {}]> : tensor<7x8xf32>
  return %0 : tensor<7x8xf32>
}

// CHECK-LABEL: func @all_reduce_max_non_divisible
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced=max{"x"}>}) -> tensor<7x8xf32> {
// CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
// CHECK-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y"}, {}], unreduced=max{"x"}>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:   %[[MANUAL_COMP:.*]] = sdy.manual_computation(%[[PAD]])
// CHECK-SAME:       in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced=max{"x"}>]
// CHECK-SAME:       out_shardings=[<@mesh_x_2_y_2, [{"y"}, {}]>]
// CHECK-SAME:       manual_axes={"x", "y"} (%arg1: tensor<4x8xf32>) {
// CHECK-NEXT:     %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
// CHECK-SAME:       channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
// CHECK-SAME{LITERAL}: replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
// CHECK-SAME:       use_global_device_ids}> ({
// CHECK-NEXT:     ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
// CHECK-NEXT:       %[[MAX:.*]] = stablehlo.maximum %arg2, %arg3 : tensor<f32>
// CHECK-NEXT:       stablehlo.return %[[MAX]] : tensor<f32>
// CHECK-NEXT:     }) : (tensor<4x8xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:     sdy.return %[[ALL_REDUCE]] : tensor<4x8xf32>
// CHECK-NEXT:   } : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[MANUAL_COMP]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
// CHECK-NEXT:   return %[[SLICE]] : tensor<7x8xf32>
func.func @all_reduce_max_non_divisible(%arg0: tensor<7x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced=max{"x"}>}) -> tensor<7x8xf32> {
  %0 = sdy.all_reduce max {"x"} %arg0 out_sharding=<@mesh_x_2_y_2, [{"y"}, {}]> : tensor<7x8xf32>
  return %0 : tensor<7x8xf32>
}

// CHECK-LABEL: func @all_reduce_min_non_divisible_i32
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7x8xi32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced=min{"x"}>}) -> tensor<7x8xi32> {
// CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<2147483647> : tensor<i32>
// CHECK-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y"}, {}], unreduced=min{"x"}>]>} : (tensor<7x8xi32>, tensor<i32>) -> tensor<8x8xi32>
// CHECK-NEXT:   %[[MANUAL_COMP:.*]] = sdy.manual_computation(%[[PAD]])
// CHECK-SAME:       in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced=min{"x"}>]
// CHECK-SAME:       out_shardings=[<@mesh_x_2_y_2, [{"y"}, {}]>]
// CHECK-SAME:       manual_axes={"x", "y"} (%arg1: tensor<4x8xi32>) {
// CHECK-NEXT:     %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
// CHECK-SAME:       channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
// CHECK-SAME{LITERAL}: replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
// CHECK-SAME:       use_global_device_ids}> ({
// CHECK-NEXT:     ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>):
// CHECK-NEXT:       %[[MIN:.*]] = stablehlo.minimum %arg2, %arg3 : tensor<i32>
// CHECK-NEXT:       stablehlo.return %[[MIN]] : tensor<i32>
// CHECK-NEXT:     }) : (tensor<4x8xi32>) -> tensor<4x8xi32>
// CHECK-NEXT:     sdy.return %[[ALL_REDUCE]] : tensor<4x8xi32>
// CHECK-NEXT:   } : (tensor<8x8xi32>) -> tensor<8x8xi32>
// CHECK-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[MANUAL_COMP]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y"}, {}]>]>} : (tensor<8x8xi32>) -> tensor<7x8xi32>
// CHECK-NEXT:   return %[[SLICE]] : tensor<7x8xi32>
func.func @all_reduce_min_non_divisible_i32(%arg0: tensor<7x8xi32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced=min{"x"}>}) -> tensor<7x8xi32> {
  %0 = sdy.all_reduce min {"x"} %arg0 out_sharding=<@mesh_x_2_y_2, [{"y"}, {}]> : tensor<7x8xi32>
  return %0 : tensor<7x8xi32>
}

// CHECK-LABEL: func @all_reduce_min_non_divisible_ui32
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7x8xui32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced=min{"x"}>}) -> tensor<7x8xui32> {
// CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<4294967295> : tensor<ui32>
// CHECK-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y"}, {}], unreduced=min{"x"}>]>} : (tensor<7x8xui32>, tensor<ui32>) -> tensor<8x8xui32>
// CHECK-NEXT:   %[[MANUAL_COMP:.*]] = sdy.manual_computation(%[[PAD]])
// CHECK-SAME:       in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced=min{"x"}>]
// CHECK-SAME:       out_shardings=[<@mesh_x_2_y_2, [{"y"}, {}]>]
// CHECK-SAME:       manual_axes={"x", "y"} (%arg1: tensor<4x8xui32>) {
// CHECK-NEXT:     %[[ALL_REDUCE:.*]] = "stablehlo.all_reduce"(%arg1) <{
// CHECK-SAME:       channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
// CHECK-SAME{LITERAL}: replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
// CHECK-SAME:       use_global_device_ids}> ({
// CHECK-NEXT:     ^bb0(%arg2: tensor<ui32>, %arg3: tensor<ui32>):
// CHECK-NEXT:       %[[MIN:.*]] = stablehlo.minimum %arg2, %arg3 : tensor<ui32>
// CHECK-NEXT:       stablehlo.return %[[MIN]] : tensor<ui32>
// CHECK-NEXT:     }) : (tensor<4x8xui32>) -> tensor<4x8xui32>
// CHECK-NEXT:     sdy.return %[[ALL_REDUCE]] : tensor<4x8xui32>
// CHECK-NEXT:   } : (tensor<8x8xui32>) -> tensor<8x8xui32>
// CHECK-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[MANUAL_COMP]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y"}, {}]>]>} : (tensor<8x8xui32>) -> tensor<7x8xui32>
// CHECK-NEXT:   return %[[SLICE]] : tensor<7x8xui32>
func.func @all_reduce_min_non_divisible_ui32(%arg0: tensor<7x8xui32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced=min{"x"}>}) -> tensor<7x8xui32> {
  %0 = sdy.all_reduce min {"x"} %arg0 out_sharding=<@mesh_x_2_y_2, [{"y"}, {}]> : tensor<7x8xui32>
  return %0 : tensor<7x8xui32>
}

// -----

sdy.mesh @mesh = <["x"=4, "y"=2]>

// CHECK-LABEL: func @sharded_to_unreduced_non_divisible
// CHECK-SAME: (%[[ARG0:.*]]: tensor<15x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> tensor<15x16xf32> {
// CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<15x16xf32>, tensor<f32>) -> tensor<16x16xf32>
// CHECK-NEXT:   %[[MANUAL_COMP:.*]] = sdy.manual_computation(%[[PAD]])
// CHECK-SAME:       in_shardings=[<@mesh, [{"x"}, {"y"}]>]
// CHECK-SAME:       out_shardings=[<@mesh, [{}, {"y"}], unreduced={"x"}>]
// CHECK-SAME:       manual_axes={"x", "y"} (%arg1: tensor<4x8xf32>) {
// CHECK-NEXT:     %[[CST_0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:     %[[BCAST:.*]] = stablehlo.broadcast %[[CST_0]], sizes = [16, 8] : (tensor<f32>) -> tensor<16x8xf32>
// CHECK-NEXT:     %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
// CHECK-NEXT:     %[[PID_I32:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
// CHECK-NEXT:     %[[C2:.*]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK-NEXT:     %[[REM2:.*]] = stablehlo.remainder %[[PID_I32]], %[[C2]] : tensor<i32>
// CHECK-NEXT:     %[[DIV2:.*]] = stablehlo.divide %[[PID_I32]], %[[C2]] : tensor<i32>
// CHECK-NEXT:     %[[C4:.*]] = stablehlo.constant dense<4> : tensor<i32>
// CHECK-NEXT:     %[[REM4:.*]] = stablehlo.remainder %[[DIV2]], %[[C4]] : tensor<i32>
// CHECK-NEXT:     %[[DIV4:.*]] = stablehlo.divide %[[DIV2]], %[[C4]] : tensor<i32>
// CHECK-NEXT:     %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-NEXT:     %[[C4_2:.*]] = stablehlo.constant dense<4> : tensor<i32>
// CHECK-NEXT:     %[[MULT:.*]] = stablehlo.multiply %[[REM4]], %[[C4_2]] : tensor<i32>
// CHECK-NEXT:     %[[DUS:.*]] = stablehlo.dynamic_update_slice %[[BCAST]], %arg1, %[[MULT]], %[[C0]] : (tensor<16x8xf32>, tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<16x8xf32>
// CHECK-NEXT:     sdy.return %[[DUS]] : tensor<16x8xf32>
// CHECK-NEXT:   } : (tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[MANUAL_COMP]] [0:15, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}], unreduced={"x"}>]>} : (tensor<16x16xf32>) -> tensor<15x16xf32>
// CHECK-NEXT:   return %[[SLICE]] : tensor<15x16xf32>
func.func @sharded_to_unreduced_non_divisible(%arg0: tensor<15x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> tensor<15x16xf32> {
  %0 = sdy.sharded_to_unreduced [{"x"}, {}] %arg0 out_sharding=<@mesh, [{}, {"y"}], unreduced={"x"}> : tensor<15x16xf32>
  return %0 : tensor<15x16xf32>
}

// -----

sdy.mesh @mesh = <["x"=4, "y"=2]>

// CHECK-LABEL: func @replicated_to_unreduced_non_divisible
// CHECK-SAME: (%[[ARG0:.*]]: tensor<15x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}) -> tensor<15x16xf32> {
// CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<15x16xf32>, tensor<f32>) -> tensor<16x16xf32>
// CHECK-NEXT:   %[[MANUAL_COMP:.*]] = sdy.manual_computation(%[[PAD]])
// CHECK-SAME:       in_shardings=[<@mesh, [{"y"}, {}]>]
// CHECK-SAME:       out_shardings=[<@mesh, [{"y"}, {}], unreduced={"x"}>]
// CHECK-SAME:       manual_axes={"x", "y"} (%arg1: tensor<8x16xf32>) {
// CHECK-NEXT:     %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
// CHECK-NEXT:     %[[PID_I32:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
// CHECK-NEXT:     %[[C2:.*]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK-NEXT:     %[[REM_Y:.*]] = stablehlo.remainder %[[PID_I32]], %[[C2]] : tensor<i32>
// CHECK-NEXT:     %[[DIV_Y:.*]] = stablehlo.divide %[[PID_I32]], %[[C2]] : tensor<i32>
// CHECK-NEXT:     %[[C4:.*]] = stablehlo.constant dense<4> : tensor<i32>
// CHECK-NEXT:     %[[REM_X:.*]] = stablehlo.remainder %[[DIV_Y]], %[[C4]] : tensor<i32>
// CHECK-NEXT:     %[[DIV_X:.*]] = stablehlo.divide %[[DIV_Y]], %[[C4]] : tensor<i32>
// CHECK-NEXT:     %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-NEXT:     %[[CMP_X:.*]] = stablehlo.compare EQ, %[[REM_X]], %[[C0]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
// CHECK-NEXT:     %[[CST_0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:     %[[BCAST:.*]] = stablehlo.broadcast %[[CST_0]], sizes = [8, 16] : (tensor<f32>) -> tensor<8x16xf32>
// CHECK-NEXT:     %[[SELECT:.*]] = stablehlo.select %[[CMP_X]], %arg1, %[[BCAST]] : tensor<i1>, tensor<8x16xf32>
// CHECK-NEXT:     sdy.return %[[SELECT]] : tensor<8x16xf32>
// CHECK-NEXT:   } : (tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[MANUAL_COMP]] [0:15, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}], unreduced={"x"}>]>} : (tensor<16x16xf32>) -> tensor<15x16xf32>
// CHECK-NEXT:   return %[[SLICE]] : tensor<15x16xf32>
func.func @replicated_to_unreduced_non_divisible(%arg0: tensor<15x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}) -> tensor<15x16xf32> {
  %0 = sdy.replicated_to_unreduced {"x"} %arg0 out_sharding=<@mesh, [{"y"}, {}], unreduced={"x"}> : tensor<15x16xf32>
  return %0 : tensor<15x16xf32>
}

// -----

sdy.mesh @mesh_x_2_y_2 = <["x"=2, "y"=2]>

// CHECK-LABEL: func @reduce_scatter_further_shard_non_divisible
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>}) -> tensor<2x4xf32> {
// CHECK-NEXT:   %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [2, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>]>} : (tensor<2x4xf32>, tensor<f32>) -> tensor<4x4xf32>
// CHECK-NEXT:   %[[MANUAL_COMP:.*]] = sdy.manual_computation(%[[PAD]])
// CHECK-SAME:       in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>]
// CHECK-SAME:       out_shardings=[<@mesh_x_2_y_2, [{"y", "x"}, {}]>]
// CHECK-SAME:       manual_axes={"x", "y"} (%arg1: tensor<2x4xf32>) {
// CHECK-NEXT:     %[[REDUCE_SCATTER:.*]] = "stablehlo.reduce_scatter"(%arg1) <{
// CHECK-SAME:       channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
// CHECK-SAME{LITERAL}: replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>,
// CHECK-SAME:       scatter_dimension = 0 : i64,
// CHECK-SAME:       use_global_device_ids}> ({
// CHECK-NEXT:     ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
// CHECK-NEXT:       %[[ADD:.*]] = stablehlo.add %arg2, %arg3 : tensor<f32>
// CHECK-NEXT:       stablehlo.return %[[ADD]] : tensor<f32>
// CHECK-NEXT:     }) : (tensor<2x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:     sdy.return %[[REDUCE_SCATTER]] : tensor<1x4xf32>
// CHECK-NEXT:   } : (tensor<4x4xf32>) -> tensor<4x4xf32>
// CHECK-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[MANUAL_COMP]] [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x_2_y_2, [{"y", "x"}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
// CHECK-NEXT:   return %[[SLICE]] : tensor<2x4xf32>
func.func @reduce_scatter_further_shard_non_divisible(%arg0: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced={"x"}>}) -> tensor<2x4xf32> {
  %0 = sdy.reduce_scatter [{"x"}, {}] %arg0 out_sharding=<@mesh_x_2_y_2, [{"y", "x"}, {}]> : tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

sdy.mesh @mesh_x_2_y_2 = <["x"=2, "y"=2]>

// CHECK-LABEL: func @all_reduce_max_inside_manual_computation
// CHECK:         sdy.manual_computation(%arg0)
// CHECK-SAME:      in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced=max{"x"}>]
// CHECK-SAME:      out_shardings=[<@mesh_x_2_y_2, [{"y"}, {}]>]
// CHECK-SAME:      manual_axes={"y"} (%[[IN0:.*]]: tensor<2x4xf32>) {
// CHECK:           sdy.manual_computation(%[[IN0]])
// CHECK-SAME:        in_shardings=[<@mesh_x_2_y_2, [{}, {}], unreduced=max{"x"}>]
// CHECK-SAME:        out_shardings=[<@mesh_x_2_y_2, [{}, {}]>]
// CHECK-SAME:        manual_axes={"x"} (%[[IN1:.*]]: tensor<2x4xf32>) {
// CHECK:             "stablehlo.all_reduce"(%[[IN1]])
// CHECK-SAME:          replica_groups = dense<{{\[\[0, 2\], \[1, 3\]\]}}>
// CHECK:               stablehlo.maximum
func.func @all_reduce_max_inside_manual_computation(%arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"y"}, {}], unreduced=max{"x"}>}) -> tensor<4x4xf32> {
  %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh_x_2_y_2, [{"y"}, {}], unreduced=max{"x"}>] out_shardings=[<@mesh_x_2_y_2, [{"y"}, {}]>] manual_axes={"y"} (%in0: tensor<2x4xf32>) {
    %1 = sdy.all_reduce max {"x"} %in0 out_sharding=<@mesh_x_2_y_2, [{}, {}]> : tensor<2x4xf32>
    sdy.return %1 : tensor<2x4xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// CHECK-LABEL: func @unreduced_max_sharded_transpose_of_sharded_dot_without_unreduced
func.func @unreduced_max_sharded_transpose_of_sharded_dot_without_unreduced(%arg0: tensor<8x4xf32>, %arg1: tensor<4x2xf32>) -> tensor<2x8xf32> {
  // CHECK-NEXT: %[[DOT_GENERAL:.*]] = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}], unreduced=max{"y"}>]>}
  // CHECK-NEXT: %[[TRANSPOSE:.*]] = stablehlo.transpose %[[DOT_GENERAL]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}], unreduced=max{"y"}>]>}
  // CHECK-NEXT: return %[[TRANSPOSE]]
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<8x4xf32>, tensor<4x2xf32>) -> tensor<8x2xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}], unreduced=max{"y"}>]>} : (tensor<8x2xf32>) -> tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}

// -----

sdy.mesh @mesh_x_2_y_2 = <["x"=2, "y"=2]>
sdy.mesh @mesh_x_4_y_2 = <["x"=4, "y"=2]>

// localDimSize = 2147483648 (> INT32_MAX) and output dim = 4294967296.
// CHECK-LABEL: func @sharded_to_unreduced_large_local_dim
func.func @sharded_to_unreduced_large_local_dim(%arg0: tensor<4294967296x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_2_y_2, [{"x"}, {"y"}]>}) -> tensor<4294967296x8xf32> {
  // CHECK-NEXT: %[[MANUAL_COMP:.*]] = sdy.manual_computation(%arg0)
  // CHECK-SAME:     in_shardings=[<@mesh_x_2_y_2, [{"x"}, {"y"}]>]
  // CHECK-SAME:     out_shardings=[<@mesh_x_2_y_2, [{}, {"y"}], unreduced={"x"}>]
  // CHECK-SAME:     manual_axes={"x", "y"} (%arg1: tensor<2147483648x4xf32>) {
  // CHECK:        %[[BROADCAST:.*]] = stablehlo.broadcast %{{.*}}, sizes = [4294967296, 4] : (tensor<f32>) -> tensor<4294967296x4xf32>
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[PID_I32:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // CHECK-NEXT:   %[[C2_Y:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT:   %[[REM_Y:.*]] = stablehlo.remainder %[[PID_I32]], %[[C2_Y]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_Y:.*]] = stablehlo.divide %[[PID_I32]], %[[C2_Y]] : tensor<i32>
  // CHECK-NEXT:   %[[C2_X:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // CHECK-NEXT:   %[[REM_X:.*]] = stablehlo.remainder %[[DIV_Y]], %[[C2_X]] : tensor<i32>
  // CHECK-NEXT:   %[[DIV_X:.*]] = stablehlo.divide %[[DIV_Y]], %[[C2_X]] : tensor<i32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // CHECK-NEXT:   %[[REM_X_I64:.*]] = stablehlo.convert %[[REM_X]] : (tensor<i32>) -> tensor<i64>
  // CHECK-NEXT:   %[[LOCAL_DIM:.*]] = stablehlo.constant dense<2147483648> : tensor<i64>
  // CHECK-NEXT:   %[[MULT:.*]] = stablehlo.multiply %[[REM_X_I64]], %[[LOCAL_DIM]] : tensor<i64>
  // CHECK-NEXT:   %[[DUS:.*]] = stablehlo.dynamic_update_slice %[[BROADCAST]], %arg1, %[[MULT]], %[[C0]] : (tensor<4294967296x4xf32>, tensor<2147483648x4xf32>, tensor<i64>, tensor<i64>) -> tensor<4294967296x4xf32>
  // CHECK-NEXT:   sdy.return %[[DUS]] : tensor<4294967296x4xf32>
  // CHECK-NEXT: } : (tensor<4294967296x8xf32>) -> tensor<4294967296x8xf32>
  // CHECK-NEXT: return %[[MANUAL_COMP]] : tensor<4294967296x8xf32>
  %0 = sdy.sharded_to_unreduced [{"x"}, {}] %arg0 out_sharding=<@mesh_x_2_y_2, [{}, {"y"}], unreduced={"x"}> : tensor<4294967296x8xf32>
  return %0 : tensor<4294967296x8xf32>
}

// localDimSize = 1073741824 (fits in i32), but offset * localDimSize reaches
// 3 * 1073741824 = 3221225472 (> INT32_MAX).
// CHECK-LABEL: func @sharded_to_unreduced_large_output_dim_small_local_dim
func.func @sharded_to_unreduced_large_output_dim_small_local_dim(%arg0: tensor<4294967296x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_4_y_2, [{"x"}, {"y"}]>}) -> tensor<4294967296x8xf32> {
  // CHECK:        %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // CHECK-NEXT:   %[[OFFSET_I64:.*]] = stablehlo.convert %{{.*}} : (tensor<i32>) -> tensor<i64>
  // CHECK-NEXT:   %[[LOCAL_DIM:.*]] = stablehlo.constant dense<1073741824> : tensor<i64>
  // CHECK-NEXT:   %[[MULT:.*]] = stablehlo.multiply %[[OFFSET_I64]], %[[LOCAL_DIM]] : tensor<i64>
  // CHECK-NEXT:   %[[DUS:.*]] = stablehlo.dynamic_update_slice %{{.*}}, %arg1, %[[MULT]], %[[C0]] : (tensor<4294967296x4xf32>, tensor<1073741824x4xf32>, tensor<i64>, tensor<i64>) -> tensor<4294967296x4xf32>
  // CHECK-NEXT:   sdy.return %[[DUS]] : tensor<4294967296x4xf32>
  %0 = sdy.sharded_to_unreduced [{"x"}, {}] %arg0 out_sharding=<@mesh_x_4_y_2, [{}, {"y"}], unreduced={"x"}> : tensor<4294967296x8xf32>
  return %0 : tensor<4294967296x8xf32>
}

// Unpadded global dim is INT32_MAX (2147483647), padded output dim crosses
// INT32_MAX to 2147483648.
// CHECK-LABEL: func @sharded_to_unreduced_non_divisible_pads_past_int32_max
func.func @sharded_to_unreduced_non_divisible_pads_past_int32_max(%arg0: tensor<2147483647x8xf32> {sdy.sharding = #sdy.sharding<@mesh_x_4_y_2, [{"x"}, {"y"}]>}) -> tensor<2147483647x8xf32> {
  // CHECK:        stablehlo.pad %arg0, %{{.*}}, low = [0, 0], high = [1, 0], interior = [0, 0] {{.*}} : (tensor<2147483647x8xf32>, tensor<f32>) -> tensor<2147483648x8xf32>
  // CHECK:        %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // CHECK-NEXT:   %[[OFFSET_I64:.*]] = stablehlo.convert %{{.*}} : (tensor<i32>) -> tensor<i64>
  // CHECK-NEXT:   %[[LOCAL_DIM:.*]] = stablehlo.constant dense<536870912> : tensor<i64>
  // CHECK-NEXT:   %[[MULT:.*]] = stablehlo.multiply %[[OFFSET_I64]], %[[LOCAL_DIM]] : tensor<i64>
  // CHECK-NEXT:   %[[DUS:.*]] = stablehlo.dynamic_update_slice %{{.*}}, %arg1, %[[MULT]], %[[C0]] : (tensor<2147483648x4xf32>, tensor<536870912x4xf32>, tensor<i64>, tensor<i64>) -> tensor<2147483648x4xf32>
  // CHECK-NEXT:   sdy.return %[[DUS]] : tensor<2147483648x4xf32>
  // CHECK:        stablehlo.slice %{{.*}} [0:2147483647, 0:8] {{.*}} : (tensor<2147483648x8xf32>) -> tensor<2147483647x8xf32>
  %0 = sdy.sharded_to_unreduced [{"x"}, {}] %arg0 out_sharding=<@mesh_x_4_y_2, [{}, {"y"}], unreduced={"x"}> : tensor<2147483647x8xf32>
  return %0 : tensor<2147483647x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// CHECK-LABEL: func @sharded_and_replicated_to_unreduced_complex
func.func @sharded_and_replicated_to_unreduced_complex(
    %arg0: tensor<4x4xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<3x4xcomplex<f64>> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
    -> (tensor<4x4xcomplex<f32>>, tensor<3x4xcomplex<f64>>) {
  // CHECK-NEXT: sdy.manual_computation(%arg0)
  // CHECK:        %[[ZERO0:.*]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>
  // CHECK-NEXT:   %[[BCAST0:.*]] = stablehlo.broadcast %[[ZERO0]], sizes = [4, 4]
  // CHECK:        stablehlo.dynamic_update_slice %[[BCAST0]], %{{.*}}
  // CHECK:      %[[PAD_ZERO:.*]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f64>>
  // CHECK-NEXT: %[[PADDED:.*]] = stablehlo.pad %arg1, %[[PAD_ZERO]], low = [0, 0], high = [1, 0], interior = [0, 0] {{.*}} : (tensor<3x4xcomplex<f64>>, tensor<complex<f64>>) -> tensor<4x4xcomplex<f64>>
  // CHECK-NEXT: sdy.manual_computation(%[[PADDED]])
  // CHECK:        %[[ZERO1:.*]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f64>>
  // CHECK-NEXT:   %[[BCAST1:.*]] = stablehlo.broadcast %[[ZERO1]], sizes = [2, 4]
  // CHECK-NEXT:   stablehlo.select %{{.*}}, %{{.*}}, %[[BCAST1]]
  %0 = sdy.sharded_to_unreduced [{"x"}, {}] %arg0 out_sharding=<@mesh, [{}, {}], unreduced={"x"}> : tensor<4x4xcomplex<f32>>
  %1 = sdy.replicated_to_unreduced {"x"} %arg1 out_sharding=<@mesh, [{"y"}, {}], unreduced={"x"}> : tensor<3x4xcomplex<f64>>
  return %0, %1 : tensor<4x4xcomplex<f32>>, tensor<3x4xcomplex<f64>>
}

