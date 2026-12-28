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

// Helpers for resolving, formatting, and structurally validating anchor-based
// `TilingConfig` protos, plus `TilingConfigBuilder`. Does not check whether
// tiles can propagate through the fusion body.

#ifndef XLA_HLO_ANALYSIS_TILING_TILING_CONFIG_H_
#define XLA_HLO_ANALYSIS_TILING_TILING_CONFIG_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/tiling/tiling_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla {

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
// `TilingConfig::Anchor::instruction` in tiling_config.proto for syntax).
// Uses root in preference to other selectors and never emits %name. Emits @I
// for tuples only.
absl::StatusOr<std::string> FormatAnchorRef(const HloComputation& computation,
                                            AnchorRef anchor);

// Returns true if `fusion` has a tuple root and a reachable instruction with
// independent outputs, requiring one output sizing anchor per non-scalar root
// element.
bool RequiresPerOutputSizingAnchors(const HloComputation& fusion);

// Returns `InvalidArgumentError` if `root` itself has independent outputs
// (e.g., a bare variadic collective not decomposed through get-tuple-element
// into a tuple root).
absl::Status ValidateNotIndependentOutputRoot(const HloInstruction& root);

// Checks anchor references and tile sizes against the fusion body. Tiling
// analysis separately checks whether the tiles can propagate through the body.
absl::Status VerifyTilingConfig(const HloComputation& fusion,
                                const TilingConfig& config);

// Builds a tiling config from instructions rather than HLO names. The fusion
// body must outlive the builder and remain unchanged while building the config.
class TilingConfigBuilder {
 public:
  explicit TilingConfigBuilder(const HloComputation* absl_nonnull fusion_body
                                   ABSL_ATTRIBUTE_LIFETIME_BOUND)
      : fusion_body_(fusion_body) {}

  // Not copyable or movable.
  TilingConfigBuilder(const TilingConfigBuilder&) = delete;
  TilingConfigBuilder& operator=(const TilingConfigBuilder&) = delete;

  // Adds an anchor in canonical form. For tuple instructions, specify extra
  // sizes on output zero only. An invalid reference leaves the builder
  // unchanged.
  absl::Status AddAnchor(AnchorRef ref, absl::Span<const int64_t> output,
                         absl::Span<const int64_t> extra = {});

  void set_num_tiles_per_pid(int32_t value) {
    config_.set_num_tiles_per_pid(value);
  }
  void set_group_size(int32_t value) { config_.set_group_size(value); }

  // Checks the tile sizes and the complete set of anchors before returning it.
  absl::StatusOr<TilingConfig> Build() const;

 private:
  const HloComputation* absl_nonnull fusion_body_;
  TilingConfig config_;
};

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_TILING_TILING_CONFIG_H_
