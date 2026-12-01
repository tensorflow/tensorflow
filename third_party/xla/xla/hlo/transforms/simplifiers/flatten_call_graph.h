/* Copyright 2017 The OpenXLA Authors.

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

// Flatten the call graph for an HLO module into a tree.

#ifndef XLA_HLO_TRANSFORMS_SIMPLIFIERS_FLATTEN_CALL_GRAPH_H_
#define XLA_HLO_TRANSFORMS_SIMPLIFIERS_FLATTEN_CALL_GRAPH_H_

#include <concepts>
#include <type_traits>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Flattening associates each call site with a unique computation (for
// sequential calling contexts) This simplifies buffer assignment and
// points-to analysis (see b/36865746 for details).
class FlattenCallGraph : public HloModulePass {
 public:
  FlattenCallGraph()
      : skip_cloning_handler_([](const HloComputation&) { return false; }),
        flatten_non_inlineable_calls_(false) {}
  template <typename T>
    requires std::same_as<T, bool>
  explicit FlattenCallGraph(T flatten_non_inlineable_calls)
      : skip_cloning_handler_([](const HloComputation&) { return false; }),
        flatten_non_inlineable_calls_(flatten_non_inlineable_calls) {}
  explicit FlattenCallGraph(
      absl::AnyInvocable<bool(const HloComputation&)> skip_cloning_handler,
      bool flatten_non_inlineable_calls = false)
      : skip_cloning_handler_(std::move(skip_cloning_handler)),
        flatten_non_inlineable_calls_(flatten_non_inlineable_calls) {}

  // A skip cloning handler that skips cloning for computations that are only
  // called by kCall instructions.
  static bool SkipCloningForCalls(const HloComputation& computation);

  // A skip cloning handler that only clones asynchronous computations (i.e.,
  // computations called by kAsyncStart, kAsyncUpdate, or kAsyncDone).
  static bool SkipCloningForNonAsync(const HloComputation& computation);

  absl::string_view name() const override { return "flatten-call-graph"; }

 protected:
  // Duplicates computations called from multiple call- or while-nodes to
  // flatten the call graph.
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  bool ShouldSkipNonInlineableCall(const HloInstruction* instruction) const;

  absl::AnyInvocable<bool(const HloComputation&)> skip_cloning_handler_;
  bool flatten_non_inlineable_calls_ = false;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_SIMPLIFIERS_FLATTEN_CALL_GRAPH_H_
