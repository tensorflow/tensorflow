/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#ifndef XLA_CODEGEN_XTILE_PEER_OPS_H_
#define XLA_CODEGEN_XTILE_PEER_OPS_H_

#include "absl/base/nullability.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla::xtile {

// __xla_xtile$all_to_all is an HLO all-to-all on dim 0:
//
//   y = all-to-all(x), dimensions={0}
//
// It differs from the HLO op in two ways:
// - The GPU groups come from an AllToAllConfig backend config, which allows
//   every group mode, including global device ids.
// - x and y always have the same shape [W, ...], where W is the group size.
//
// Example, group {0, 2}:
//   device 0: x = [a0, a1]  ->  y = [a0, b0]
//   device 2: x = [b0, b1]  ->  y = [a1, b1]
//
// Dim 0 is the GPU dim. The layout decides where it sits in memory:
// f32[2,128,64]{2,0,1} is stored as [dim1][gpu][dim2].
inline constexpr absl::string_view kXTileAllToAllCustomCallTarget =
    "__xla_xtile$all_to_all";

inline bool IsXTileAllToAll(const HloInstruction* absl_nullable instr) {
  return instr != nullptr &&
         instr->IsCustomCall(kXTileAllToAllCustomCallTarget);
}

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_PEER_OPS_H_
