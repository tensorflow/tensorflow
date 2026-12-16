/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_BACKENDS_CPU_CODEGEN_DEVICE_SPEC_H_
#define XLA_BACKENDS_CPU_CODEGEN_DEVICE_SPEC_H_

#include <cstdint>

namespace xla::cpu {

struct DeviceSpec {
  // Maximum bit width (0, 32, 64, or 128) for which the target CPU lowers a
  // naturally aligned monotonic atomic load and store directly without a
  // cmpxchg loop or runtime helper call.
  int64_t max_atomic_store_bit_width = 0;
  // Maximum bit width (0, 32, 64, or 128) for which the target CPU lowers
  // naturally aligned atomicrmw and cmpxchg inline without runtime helper calls
  // (0 for example on AArch64 when outline atomics are enabled without LSE).
  int64_t max_atomic_rmw_bit_width = 0;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_CODEGEN_DEVICE_SPEC_H_
