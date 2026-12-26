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

#ifndef XLA_HLO_UTILS_HLO_INVARIANTS_H_
#define XLA_HLO_UTILS_HLO_INVARIANTS_H_

#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/util.h"

namespace xla {

// Returns true if `gather` has 2-D `start_indices` with `index_vector_dim ==
// 1`, empty `collapsed_slice_dims`, and `offset_dims == [1, ..., n]` for
// some `n >= 1`. Batching dimensions are not inspected.
bool IsSimplifiedGather(const HloGatherInstruction* absl_nonnull gather);

// Returns true if `scatter` has trailing `index_vector_dim`
// (`index_vector_dim + 1 == rank(scatter_indices)`), a single scatter
// dimension, sorted `update_window_dims` excluding `0`, and empty
// `inserted_window_dims`. Batching dimensions are not inspected.
bool IsSimplifiedScatter(const HloScatterInstruction* absl_nonnull scatter);

// Names and checks a per-instruction invariant. `predicate` must be non-null.
// When `opcode` is set, `predicate` is evaluated only on instructions with that
// opcode; when `std::nullopt`, `predicate` is evaluated on every instruction.
struct HloInstructionInvariant {
  std::string name = {};
  std::optional<HloOpcode> opcode = std::nullopt;
  HloPredicate predicate = {};
};

// Requires every `kSort` instruction to have `is_stable() == false`.
HloInstructionInvariant NoStableSortInvariant();
// Requires every `kGather` instruction to satisfy `IsSimplifiedGather`.
HloInstructionInvariant SimplifiedGatherInvariant();
// Requires every `kScatter` instruction to satisfy `IsSimplifiedScatter`.
HloInstructionInvariant SimplifiedScatterInvariant();

// What a pipeline stage guarantees about its output, beyond the well-formedness
// that `HloVerifier` checks at every stage.
struct HloInvariants {
  std::vector<HloOpcode> forbidden_opcodes = {};
  std::vector<HloInstructionInvariant> instruction_invariants = {};
  // Computations on other threads are not checked. Empty means all threads.
  absl::flat_hash_set<std::string> execution_threads = {};
};

// Returns InternalError for the first instruction that violates `invariants`.
// Only computations on a thread in `execution_threads` are checked (empty means
// all), in addition to the restriction in `invariants.execution_threads`.
absl::Status VerifyHloInvariants(
    const HloModule& module, const HloInvariants& invariants,
    const absl::flat_hash_set<absl::string_view>& execution_threads = {});

}  // namespace xla

#endif  // XLA_HLO_UTILS_HLO_INVARIANTS_H_
