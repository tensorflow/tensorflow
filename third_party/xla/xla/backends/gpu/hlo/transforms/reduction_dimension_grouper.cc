/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/reduction_dimension_grouper.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/layout_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace gpu {
namespace {

// Remaps `dims` to their new indices after removing `deleted_dims` from a
// shape, dropping any dimension present in `deleted_dims`.
std::vector<int64_t> RemapDimensionsAfterDeletion(
    absl::Span<const int64_t> dims, absl::Span<const int64_t> deleted_dims) {
  std::vector<int64_t> remapped;
  remapped.reserve(dims.size());
  for (int64_t dim : dims) {
    if (absl::c_linear_search(deleted_dims, dim)) {
      continue;
    }
    int64_t num_deleted_before = absl::c_count_if(
        deleted_dims, [dim](int64_t deleted) { return deleted < dim; });
    remapped.push_back(dim - num_deleted_before);
  }
  return remapped;
}

}  // namespace

class ReduceDimensionGroupVisitor : public DfsHloRewriteVisitor {
 public:
  absl::Status HandleReduce(HloInstruction* hlo) override {
    auto reduce = Cast<HloReduceInstruction>(hlo);

    VLOG(4) << "Input: " << reduce->ToString();

    const Shape& first_shape = reduce->inputs()[0]->shape();
    // All variadic reduce inputs must have the same layout so that merging
    // reduced dimensions preserves element pairing across inputs.
    if (absl::c_any_of(reduce->inputs(), [&](const HloInstruction* operand) {
          return operand->shape().layout() != first_shape.layout();
        })) {
      return absl::OkStatus();
    }

    auto is_reduced = [&](int64_t dim) {
      return absl::c_linear_search(reduce->dimensions(), dim);
    };

    Shape grouped_shape = first_shape;
    absl::InlinedVector<int64_t, 4> dims_to_delete;
    const int64_t rank = first_shape.dimensions().size();

    // Iterate in major-to-minor physical order so physically consecutive
    // reduced dimensions are grouped regardless of the tensor's layout.
    for (int64_t phys_start = 0; phys_start < rank;) {
      int64_t start_dim = LayoutUtil::Major(first_shape.layout(), phys_start);
      if (!is_reduced(start_dim)) {
        ++phys_start;
        continue;
      }
      int64_t group_size = first_shape.dimensions(start_dim);
      int64_t phys_end = phys_start + 1;
      for (; phys_end < rank; ++phys_end) {
        int64_t dim = LayoutUtil::Major(first_shape.layout(), phys_end);
        if (!is_reduced(dim)) {
          break;
        }
        group_size *= first_shape.dimensions(dim);
        dims_to_delete.push_back(dim);
      }
      grouped_shape.set_dimensions(start_dim, group_size);
      phys_start = phys_end;
    }

    if (dims_to_delete.empty()) {
      return absl::OkStatus();
    }

    grouped_shape = ShapeUtil::DeleteDimensions(dims_to_delete, grouped_shape);
    std::vector<int64_t> reduced_dims_grouped =
        RemapDimensionsAfterDeletion(reduce->dimensions(), dims_to_delete);

    absl::InlinedVector<HloInstruction*, 2> reduce_inputs_grouped;
    for (HloInstruction* operand : reduce->inputs()) {
      Shape operand_grouped_shape = grouped_shape;
      operand_grouped_shape.set_element_type(operand->shape().element_type());
      reduce_inputs_grouped.push_back(reduce->parent()->AddInstruction(
          HloInstruction::CreateBitcast(operand_grouped_shape, operand),
          &operand->metadata()));
      VLOG(5) << "Adding bitcast: " << reduce_inputs_grouped.back()->ToString();
    }

    std::unique_ptr<HloInstruction> new_reduce = HloInstruction::CreateReduce(
        reduce->shape(), reduce_inputs_grouped, reduce->init_values(),
        reduced_dims_grouped, reduce->to_apply());
    VLOG(5) << "Generated new reduction: " << new_reduce->ToString();
    return ReplaceWithNewInstruction(reduce, std::move(new_reduce));
  }
};

absl::StatusOr<bool> ReductionDimensionGrouper::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  ABSL_ASSIGN_OR_RETURN(bool changed, ReduceDimensionGroupVisitor().RunOnModule(
                                     module, execution_threads));
  return changed;
}

}  // namespace gpu
}  // namespace xla
