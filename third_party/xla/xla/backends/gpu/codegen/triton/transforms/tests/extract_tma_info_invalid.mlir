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
// RUN: xla-opt %s -split-input-file \
// RUN: -extract-tma-info \
// RUN: --verify-diagnostics

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
tt.func @extract_tma_info_no_tma_descriptor(
// expected-error @+1 {{Argument of type tt.tensordesc must have attribute tt.tma_descriptor}}
  %arg0: !tt.tensordesc<16x32xf32, #shared>
  {tt.nv_tma_desc = 1 : i32}) {
  tt.return
}

// -----

// The cluster tile's M extent (129) is not divisible by the 2-CTA split of the
// shared layout, so no per-CTA TMA box shape exists.
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
module attributes {"ttg.num-ctas" = 2 : i32} {
  tt.func @extract_tma_info_two_ctas_indivisible_tile(
  // expected-error @+1 {{Unable to split the TMA tile shape across CTAs}}
    %arg0: !tt.tensordesc<256x64xbf16, #shared>
    {tt.nv_tma_desc = 1 : i32,
     tt.tma_descriptor = #triton_xla.tma_descriptor<global_shape = [1024, 512],
                                                    tile_shape = [129, 64],
                                                    tile_strides = [1, 1],
                                                    layout = [1, 0],
                                                    element_byte_size = 2>}) {
    tt.return
  }
}

// -----

// Malformed layout containing an out-of-bounds dimension index must be rejected
// instead of indexing out of bounds into `tile_shape`.
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
module attributes {"ttg.num-ctas" = 2 : i32} {
  tt.func @extract_tma_info_two_ctas_oob_layout_dim(
  // expected-error @+1 {{Unable to split the TMA tile shape across CTAs}}
    %arg0: !tt.tensordesc<256x64xbf16, #shared>
    {tt.nv_tma_desc = 1 : i32,
     tt.tma_descriptor = #triton_xla.tma_descriptor<global_shape = [1024, 512],
                                                    tile_shape = [256, 64],
                                                    tile_strides = [1, 1],
                                                    layout = [1, 2],
                                                    element_byte_size = 2>}) {
    tt.return
  }
}
