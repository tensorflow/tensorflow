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

#include "xla/backends/cpu/runtime/shared_object_function_library.h"

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"

namespace xla::cpu {

absl::StatusOr<void*> SharedObjectFunctionLibrary::ResolveFunction(
    TypeId type_id, absl::string_view name) {
  auto it = symbols_map_.find(name);
  if (it == symbols_map_.end()) {
    return absl::NotFoundError(absl::StrFormat(
        "Function %s not found (type id: %d)", name, type_id.value()));
  }
  if (it->second.type_id != type_id) {
    return absl::InternalError(
        absl::StrFormat("Symbol %s has type id %d, expected %d", name,
                        it->second.type_id.value(), type_id.value()));
  }
  return it->second.ptr;
}

}  // namespace xla::cpu
