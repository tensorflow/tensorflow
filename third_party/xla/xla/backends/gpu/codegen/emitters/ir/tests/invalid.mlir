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
// RUN: emitters_opt  %s -split-input-file -verify-diagnostics

func.func @dsmem_extract_non_1d(%t: tensor<4x4xf32>, %cta: index, %idx: index) -> f32 {
  // expected-error @+1 {{expected a 1D tensor}}
  %v = xla_gpu.dsmem_extract %t[%cta, %idx] : tensor<4x4xf32>
  return %v : f32
}

// -----

func.func @dsmem_insert_non_1d(%t: tensor<4x4xf32>, %cta: index, %idx: index, %v: f32) -> tensor<4x4xf32> {
  // expected-error @+1 {{expected a 1D tensor}}
  %ins = xla_gpu.dsmem_insert %v into %t[%cta, %idx] : tensor<4x4xf32>
  return %ins : tensor<4x4xf32>
}
