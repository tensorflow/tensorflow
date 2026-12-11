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

#ifndef XLA_HLO_TRANSFORMS_SIMPLIFIERS_UNFLATTEN_CALL_GRAPH_H_
#define XLA_HLO_TRANSFORMS_SIMPLIFIERS_UNFLATTEN_CALL_GRAPH_H_

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/util.h"

namespace xla {

// Unflatten a call graph. This pass will find called computations that are
// identical and replace them with calls to a single computation.
// Only computations called by kCall instructions will be unflattened.
class UnflattenCallGraph : public HloModulePass {
 public:
  explicit UnflattenCallGraph(
      HloPredicate should_unflatten_call = HloPredicateTrue)
      : print_options_(
            HloPrintOptions::Canonical()
                .set_print_ids(false)
                .set_print_metadata(true)
                .set_print_original_value(false)
                // HloPrintOptions::Canonical() sets print_large_constants to
                // false, which prints "{...}" for array constants with >10
                // elements and all tuple constants. Print full constant
                // literals so computations with differing large or tuple
                // constants are not falsely merged.
                .set_print_large_constants(true)
                .set_print_backend_config(true)),
        should_unflatten_call_(std::move(should_unflatten_call)) {}

  absl::string_view name() const override { return "unflatten-call-graph"; }

 protected:
  // Struct to hold all call instructions and called computations in a module.
  struct HloCalls {
    // All callsites are guaranteed to be `kCall` instructions.
    std::vector<HloInstruction*> call_sites;
    std::vector<HloComputation*> targets;
  };

  // Iterates through all instructions in the module's computations and
  // collects all `HloInstruction`s with opcode `kCall` into `call_sites` and
  // all unique computations targeted by these calls into `targets`. Only
  // retains call sites and targets that could potentially be duplicates by
  // filtering out computations with unique properties (instruction count,
  // parameter count).
  HloCalls CollectHloCalls(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

  // Find called computations that are identical and replace them with calls to
  // a single computation. Returns true if the module was changed.
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  // Struct to hold the result of hashing a computation.
  struct ComputationHashResult {
    uint64_t hash;
    std::string fingerprint;
    HloComputation* computation;
  };

  // Hashes computations to produce a fingerprint and hash value.
  // Uses canonical HLO text without IDs for stable, content-based hashing.
  absl::StatusOr<std::vector<ComputationHashResult>> HashComputations(
      absl::Span<HloComputation* const> called_computations);

  // Verifies that computations with the same hash are identical to prevent
  // incorrect merging due to hash collisions, using progressively more
  // expensive checks.
  absl::Status ValidateComputationHashes(
      const std::vector<ComputationHashResult>& hash_results,
      const absl::flat_hash_map<uint64_t, const ComputationHashResult*>&
          hash_to_canonical);

  HloPrintOptions print_options_;
  HloPredicate should_unflatten_call_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_SIMPLIFIERS_UNFLATTEN_CALL_GRAPH_H_
