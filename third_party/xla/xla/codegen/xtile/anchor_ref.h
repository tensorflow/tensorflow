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

#ifndef XLA_CODEGEN_XTILE_ANCHOR_REF_H_
#define XLA_CODEGEN_XTILE_ANCHOR_REF_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla::xtile {

struct AnchorRef {
  const HloInstruction* instruction = nullptr;
  // Present for a tuple output, absent for an array instruction.
  std::optional<int64_t> output_index;
};

// Resolves root, param.N, opcode, opcode.K, or %name in the fusion body. K is
// the zero-based occurrence in instruction postorder and is required for
// ambiguous opcodes. A tuple instruction selects element zero unless suffixed
// with @I. The selected output must be an array.
absl::StatusOr<AnchorRef> ResolveAnchorRef(const HloComputation& computation,
                                           absl::string_view ref);

// Returns a canonical structural selector for `anchor` in `computation` (see
// `TilingConfig::Anchor::instruction` in xtile_config.proto for syntax).
// Uses root in preference to other selectors and never emits %name. Emits @I
// for tuples only.
absl::StatusOr<std::string> FormatAnchorRef(const HloComputation& computation,
                                            AnchorRef anchor);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_ANCHOR_REF_H_
