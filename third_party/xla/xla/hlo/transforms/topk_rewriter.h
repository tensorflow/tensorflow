/* Copyright 2020 The OpenXLA Authors.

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

#ifndef XLA_HLO_TRANSFORMS_TOPK_REWRITER_H_
#define XLA_HLO_TRANSFORMS_TOPK_REWRITER_H_

#include <functional>
#include <memory>
#include <optional>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// This pass pattern-matches soups of HLOs executing a TopK operation and
// replaces them with a TopK CustomCall when the given values are supported by
// the CustomCall and it is more efficient to use that implementation.
class TopkRewriter : public HloModulePass {
 public:
  explicit TopkRewriter(std::function<bool(const HloSortInstruction*, int64_t)>
                            is_profitable_to_convert = {})
      : is_profitable_to_convert_(std::move(is_profitable_to_convert)) {}

  absl::string_view name() const override { return "topk-rewriter"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

  // Checks if the sort instruction is in TopK with direct slice users
  // (excluding intermediate batch-only reshapes).
  std::optional<int64_t> SortIsInTopK(HloInstruction* inst,
                                      ComparisonOrder* order = nullptr,
                                      bool* is_stable_expanded = nullptr);

  // Replaces `slice` with `topk_output` when `slice` starts at 0 (so its
  // dimensions match `topk_output`), or retargets operand 0 of `slice` to
  // `topk_output` when `slice` has a non-zero start index (so its dimensions
  // differ from `topk_output`).
  static absl::Status ReplaceSliceWithTopKOutput(HloInstruction* slice,
                                                 HloInstruction* topk_output);

  // Transform to CustomCall.
  absl::StatusOr<bool> TransformToCustomCall(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

 private:
  // Predicate that returns true if a sort instruction is profitable to be
  // converted into a custom call.
  std::function<bool(const HloSortInstruction*, int64_t)>
      is_profitable_to_convert_;

  // Matches the input to the sort+iota+slice pattern and converts to custom
  // call if profitable. Returns the custom call if one was created.
  absl::StatusOr<HloInstruction*> TransformPatternToCustomCall(
      HloInstruction* inst);
};

class TopkDecomposer : public HloModulePass {
 public:
  struct Options {
    HloPredicate should_decompose;
    // When true, packs BF16 values and 16-bit indices into a single S32 operand
    // for sorting (N < 65,536). Set to false to fall back to a standard sort
    // decomposition so downstream passes such as TopkRewriter can match it.
    bool enable_packed_bf16_sort = true;
  };

  explicit TopkDecomposer(HloPredicate should_decompose = {})
      : options_{std::move(should_decompose)} {}
  explicit TopkDecomposer(Options options) : options_(std::move(options)) {}

  absl::string_view name() const override { return "topk-decomposer"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  Options options_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_TOPK_REWRITER_H_
