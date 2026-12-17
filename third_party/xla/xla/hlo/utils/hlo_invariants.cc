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

#include "xla/hlo/utils/hlo_invariants.h"

#include <cstdint>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace xla {

bool IsSimplifiedGather(const HloGatherInstruction* absl_nonnull gather) {
  auto* start_indices = gather->operands()[1];
  const auto& dims = gather->gather_dimension_numbers();
  // A gather from a scalar (rank-0) operand is not in simplified form; it is
  // rewritten to a broadcast of the operand by ExpandInstruction. Returning
  // false here also avoids dereferencing an empty offset_dims below.
  const int64_t operand_rank =
      dims.collapsed_slice_dims().size() + dims.offset_dims().size();
  if (operand_rank == 0) {
    return false;
  }
  return start_indices->shape().dimensions().size() == 2 &&
         dims.index_vector_dim() == 1 && dims.collapsed_slice_dims().empty() &&
         *dims.offset_dims().begin() == 1 &&
         *dims.offset_dims().rbegin() == dims.offset_dims().size();
}

bool IsSimplifiedScatter(const HloScatterInstruction* absl_nonnull scatter) {
  const auto& dims = scatter->scatter_dimension_numbers();
  bool standard_index_vector_dim =
      dims.index_vector_dim() + 1 ==
      scatter->scatter_indices()->shape().dimensions().size();
  int64_t num_scatter_dims =
      scatter->scatter_updates().front()->shape().dimensions().size() -
      dims.update_window_dims().size();
  bool first_dim_not_in_update_window_dims =
      !absl::c_linear_search(dims.update_window_dims(), 0);
  bool update_window_dims_sorted = absl::c_is_sorted(dims.update_window_dims());

  return standard_index_vector_dim && num_scatter_dims == 1 &&
         first_dim_not_in_update_window_dims && update_window_dims_sorted &&
         dims.inserted_window_dims().empty();
}

}  // namespace xla
