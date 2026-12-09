/* Copyright 2026 The OpenXLA Authors.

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

#ifndef XLA_TSL_UTIL_NO_CFI_CALL_H_
#define XLA_TSL_UTIL_NO_CFI_CALL_H_

#include <utility>

#include "absl/base/attributes.h"

namespace tsl {

// Invokes a C function pointer with Control Flow Integrity (CFI) checks
// disabled. Use this only when calling across a shared-library C ABI boundary
// into a separately built plugin (such as a PJRT or profiler plugin) that may
// lack kCFI type hashes.
template <typename R, typename... Params, typename... Args>
ABSL_ATTRIBUTE_NO_SANITIZE_CFI R NoCfiCall(R (*fn)(Params...), Args&&... args) {
  return fn(std::forward<Args>(args)...);
}

}  // namespace tsl

#endif  // XLA_TSL_UTIL_NO_CFI_CALL_H_
