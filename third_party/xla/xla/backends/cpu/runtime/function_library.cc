/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/cpu/runtime/function_library.h"

#include <atomic>
#include <cstdint>

#include "absl/base/config.h"  // IWYU pragma: keep

namespace xla::cpu {
namespace {

#ifdef ABSL_HAVE_MEMORY_SANITIZER
constexpr bool kHostMsanEnabled = true;
#else
constexpr bool kHostMsanEnabled = false;
#endif

}  // namespace

FunctionLibrary::FunctionLibrary() : is_msan_instrumented_(kHostMsanEnabled) {}

FunctionLibrary::TypeId FunctionLibrary::GetNextTypeId() {
  static auto* counter = new std::atomic<int64_t>(1);
  return TypeId(counter->fetch_add(1));
}

}  // namespace xla::cpu
