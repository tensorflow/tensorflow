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

#ifndef XLA_HLO_PARALLEL_HLO_PARALLEL_UTILS_H_
#define XLA_HLO_PARALLEL_HLO_PARALLEL_UTILS_H_

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla::parallel {

inline constexpr absl::string_view kInlineableAttr = "inlineable";
inline constexpr absl::string_view kXlaEarlyInlinePolicy = "xla_early";
inline constexpr absl::string_view kXlaLateInlinePolicy = "xla_late";

// Returns true if `inst` carries `frontend_attributes={inlineable="xla_late"}`.
bool HasXlaLateInlineableAttr(const HloInstruction* inst);

// Returns true if `inst` is a `kCall` instruction annotated with
// `inlineable="xla_late"`.
bool IsXlaLateCall(const HloInstruction* inst);

}  // namespace xla::parallel

#endif  // XLA_HLO_PARALLEL_HLO_PARALLEL_UTILS_H_
