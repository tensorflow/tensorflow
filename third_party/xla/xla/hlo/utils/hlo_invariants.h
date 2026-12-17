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

#include "absl/base/nullability.h"
#include "xla/hlo/ir/hlo_instructions.h"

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

}  // namespace xla

#endif  // XLA_HLO_UTILS_HLO_INVARIANTS_H_
