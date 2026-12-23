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
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "xla/backends/cpu/lite_aot/xla_aot_function.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/orc_function_library_loader.h"

namespace xla::cpu {

absl::StatusOr<std::unique_ptr<XlaAotFunction>> XlaAotFunction::Create(
    const CompilationResultProto& compilation_result) {
  return Create(compilation_result, LoadFunctionLibraryWithOrc);
}

absl::StatusOr<std::unique_ptr<XlaAotFunction>> XlaAotFunction::Create(
    const CompilationResultProto& compilation_result,
    std::vector<std::string> arg_names, std::vector<std::string> result_names) {
  return Create(compilation_result, LoadFunctionLibraryWithOrc,
                std::move(arg_names), std::move(result_names));
}

}  // namespace xla::cpu
