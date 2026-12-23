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

#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/any_span.h"
#include "xla/backends/cpu/runtime/shared_object_function_library.h"

namespace xla::cpu {

bool SharedObjectFunctionLibrary::IsSupported() { return false; }

absl::StatusOr<std::unique_ptr<SharedObjectFunctionLibrary>>
SharedObjectFunctionLibrary::Load(absl::string_view shared_object,
                                  absl::AnySpan<const std::string> imports,
                                  absl::AnySpan<const Symbol> symbols) {
  return absl::UnimplementedError(
      "Loading XLA:CPU shared objects is only supported on Linux");
}

SharedObjectFunctionLibrary::~SharedObjectFunctionLibrary() = default;

}  // namespace xla::cpu
