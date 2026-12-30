// Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
// RUN: flatbuffer_translate -mlir-to-tflite-flatbuffer %s -o - | flatbuffer_to_string - | FileCheck %s
// RUN: flatbuffer_translate -mlir-to-tflite-flatbuffer -disable-buffer-deduping %s -o - | flatbuffer_to_string - | FileCheck %s --check-prefix=NO_DEDUPE

// Identical blockwise quantization parameter payloads share their backing
// buffer within and across subgraphs, while payloads with different shapes do
// not.

module {
func.func @prefill() -> (tensor<2x4xf32>, tensor<2x4xf32>)
    attributes {tf.entry_function = {inputs = "", outputs = "prefill_y,prefill_z"}} {
  %w = "tfl.pseudo_qconst"() {qtype = tensor<2x4x!tfl.blockwise_quant<i8 -> f32, block_shape = [1, 4], scales = dense<[[0.5], [0.25]]> : tensor<2x1xf32>, zero_points = dense<-0.5> : tensor<1x1xf32>>>, value = dense<1> : tensor<2x4xi8>} : () -> tensor<2x4x!tfl.blockwise_quant<i8 -> f32, block_shape = [1, 4], scales = dense<[[0.5], [0.25]]> : tensor<2x1xf32>, zero_points = dense<-0.5> : tensor<1x1xf32>>> loc("w")
  %v = "tfl.pseudo_qconst"() {qtype = tensor<2x4x!tfl.blockwise_quant<i8 -> f32, block_shape = [2, 2], scales = dense<[[0.5, 0.25]]> : tensor<1x2xf32>, zero_points = dense<-0.5> : tensor<1x1xf32>>>, value = dense<2> : tensor<2x4xi8>} : () -> tensor<2x4x!tfl.blockwise_quant<i8 -> f32, block_shape = [2, 2], scales = dense<[[0.5, 0.25]]> : tensor<1x2xf32>, zero_points = dense<-0.5> : tensor<1x1xf32>>> loc("v")
  %0 = "tfl.dequantize"(%w) : (tensor<2x4x!tfl.blockwise_quant<i8 -> f32, block_shape = [1, 4], scales = dense<[[0.5], [0.25]]> : tensor<2x1xf32>, zero_points = dense<-0.5> : tensor<1x1xf32>>>) -> tensor<2x4xf32>
  %1 = "tfl.dequantize"(%v) : (tensor<2x4x!tfl.blockwise_quant<i8 -> f32, block_shape = [2, 2], scales = dense<[[0.5, 0.25]]> : tensor<1x2xf32>, zero_points = dense<-0.5> : tensor<1x1xf32>>>) -> tensor<2x4xf32>
  func.return %0, %1 : tensor<2x4xf32>, tensor<2x4xf32>
}

func.func @decode() -> tensor<2x4xf32>
    attributes {tf.entry_function = {inputs = "", outputs = "decode_y"}} {
  %w = "tfl.pseudo_qconst"() {qtype = tensor<2x4x!tfl.blockwise_quant<i8 -> f32, block_shape = [1, 4], scales = dense<[[0.5], [0.25]]> : tensor<2x1xf32>, zero_points = dense<-0.5> : tensor<1x1xf32>>>, value = dense<3> : tensor<2x4xi8>} : () -> tensor<2x4x!tfl.blockwise_quant<i8 -> f32, block_shape = [1, 4], scales = dense<[[0.5], [0.25]]> : tensor<2x1xf32>, zero_points = dense<-0.5> : tensor<1x1xf32>>> loc("dw")
  %0 = "tfl.dequantize"(%w) : (tensor<2x4x!tfl.blockwise_quant<i8 -> f32, block_shape = [1, 4], scales = dense<[[0.5], [0.25]]> : tensor<2x1xf32>, zero_points = dense<-0.5> : tensor<1x1xf32>>>) -> tensor<2x4xf32>
  func.return %0 : tensor<2x4xf32>
}
}

// CHECK:      subgraphs: [ {
// CHECK:        shape: [ 2, 1 ],
// CHECK-NEXT:   buffer: [[W_SCALES_BUF:[0-9]+]],
// CHECK-NEXT:   name: "w_scales",
// CHECK:        shape: [ 1, 1 ],
// CHECK-NEXT:   buffer: [[ZP_BUF:[0-9]+]],
// CHECK-NEXT:   name: "w_zero_points",
// CHECK:        shape: [ 1, 2 ],
// CHECK-NOT:    buffer: [[W_SCALES_BUF]],
// CHECK-NEXT:   buffer: {{[0-9]+}},
// CHECK-NEXT:   name: "v_scales",
// CHECK:        shape: [ 1, 1 ],
// CHECK-NEXT:   buffer: [[ZP_BUF]],
// CHECK-NEXT:   name: "v_zero_points",
// CHECK:        name: "prefill"
// CHECK:        shape: [ 2, 1 ],
// CHECK-NEXT:   buffer: [[W_SCALES_BUF]],
// CHECK-NEXT:   name: "dw_scales",
// CHECK:        shape: [ 1, 1 ],
// CHECK-NEXT:   buffer: [[ZP_BUF]],
// CHECK-NEXT:   name: "dw_zero_points",
// CHECK:        name: "decode"

// NO_DEDUPE:      subgraphs: [ {
// NO_DEDUPE:        shape: [ 2, 1 ],
// NO_DEDUPE-NEXT:   buffer: [[ND_W_SCALES_BUF:[0-9]+]],
// NO_DEDUPE-NEXT:   name: "w_scales",
// NO_DEDUPE:        shape: [ 1, 1 ],
// NO_DEDUPE-NEXT:   buffer: [[ND_W_ZP_BUF:[0-9]+]],
// NO_DEDUPE-NEXT:   name: "w_zero_points",
// NO_DEDUPE:        shape: [ 1, 2 ],
// NO_DEDUPE-NOT:    buffer: [[ND_W_SCALES_BUF]],
// NO_DEDUPE-NEXT:   buffer: {{[0-9]+}},
// NO_DEDUPE-NEXT:   name: "v_scales",
// NO_DEDUPE:        shape: [ 1, 1 ],
// NO_DEDUPE-NOT:    buffer: [[ND_W_ZP_BUF]],
// NO_DEDUPE-NEXT:   buffer: [[ND_V_ZP_BUF:[0-9]+]],
// NO_DEDUPE-NEXT:   name: "v_zero_points",
// NO_DEDUPE:        name: "prefill"
// NO_DEDUPE:        shape: [ 2, 1 ],
// NO_DEDUPE-NOT:    buffer: [[ND_W_SCALES_BUF]],
// NO_DEDUPE-NEXT:   buffer: {{[0-9]+}},
// NO_DEDUPE-NEXT:   name: "dw_scales",
// NO_DEDUPE:        shape: [ 1, 1 ],
// NO_DEDUPE-NOT:    buffer: [[ND_W_ZP_BUF]],
// NO_DEDUPE-NOT:    buffer: [[ND_V_ZP_BUF]],
// NO_DEDUPE-NEXT:   buffer: {{[0-9]+}},
// NO_DEDUPE-NEXT:   name: "dw_zero_points",
// NO_DEDUPE:        name: "decode"
