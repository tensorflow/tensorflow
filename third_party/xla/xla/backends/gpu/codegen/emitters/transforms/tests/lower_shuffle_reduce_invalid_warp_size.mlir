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
// RUN: emitters_opt %s -xla-gpu-lower-shuffle-reduce="warp_size=0" \
// RUN:   -split-input-file -verify-diagnostics
// RUN: emitters_opt %s -xla-gpu-lower-shuffle-reduce="warp_size=-1" \
// RUN:   -split-input-file -verify-diagnostics
// RUN: emitters_opt %s -xla-gpu-lower-shuffle-reduce="warp_size=2147483648" \
// RUN:   -split-input-file -verify-diagnostics

// Functions without shuffle_reduce ignore an invalid warp_size (e.g. callers
// passing a partial DeviceDescription without threads_per_warp).
func.func @empty() {
  return
}

// -----

func.func @combiner(%a: f32, %b: f32) -> f32 {
  return %a : f32
}

// expected-error @+1 {{warp_size must be in (0, 2147483647]}}
func.func @shuffler(%a: f32) -> f32 {
  %ret = xla_gpu.shuffle_reduce (%a) to 1 combiner=@combiner : f32
  return %ret : f32
}
