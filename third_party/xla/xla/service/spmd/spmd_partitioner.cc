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

#include "xla/service/spmd/spmd_partitioner.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/container/node_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "xla/array.h"
#include "xla/comparison_util.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/hlo/pass/hlo_pass_context.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_options.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/transforms/simplifiers/hlo_cse.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/hlo/transforms/simplifiers/while_loop_constant_sinking.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/permutation_util.h"
#include "xla/primitive_util.h"
#include "xla/protobuf_util.h"
#include "xla/service/call_graph.h"
#include "xla/service/collective_combiner_utils.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/shape_inference.h"
#include "xla/service/spmd/custom_call_handler.h"
#include "xla/service/spmd/halo_shard_aligner.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/spmd_partitioner_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/types.h"
#include "xla/union_find.h"
#include "xla/util.h"
#include "xla/window_util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/numbers.h"

namespace xla {
namespace spmd {

namespace {
using hlo_sharding_util::GroupedSharding;

// Heuristic limits for narrow-boundary dynamic-update-slice localization.
// Maximum instructions visited per NarrowBoundaryLocalizer attempt before
// falling back.
constexpr int kNarrowBoundaryMaxVisited = 128;
// Maximum shard-count ratio when regrouping a transposed halo dimension across
// mesh axes with different shard counts.
constexpr int64_t kNarrowBoundaryMaxRegroupFactor = 16;
// Maximum ratio between pre-halo source elements and the requested window
// elements before declining halo-sliced extraction (avoids permuting full
// shards to crop out a tiny slice).
constexpr int64_t kNarrowBoundaryMaxPreHaloToWindowRatio = 2;
// Maximum total unary-op clones permitted when distributing a unary chain over
// (possibly nested) single-use concatenates in ProcessUpdatePiece.
constexpr size_t kMaxDistributedUnaries = 64;
// Maximum ratio between a local value's element count and the update piece's
// active shard element count when evaluating pending distributed unaries.
constexpr int64_t kMaxUnaryElementCountFactor = 2;

// If `[start, limit)` lies entirely within one shard of size `shard_size`,
// returns that shard's tile index; otherwise returns nullopt.
std::optional<int64_t> SingleCoveringShardIndex(int64_t start, int64_t limit,
                                                int64_t shard_size) {
  if (shard_size <= 0 || start < 0 || start >= limit) {
    return std::nullopt;
  }
  const int64_t first_shard = start / shard_size;
  if ((limit - 1) / shard_size != first_shard) {
    return std::nullopt;
  }
  return first_shard;
}

std::optional<Literal> ClonePadValue(const std::optional<Literal>& pad_value) {
  if (!pad_value.has_value()) {
    return std::nullopt;
  }
  return pad_value->Clone();
}

void MergeMemorySpace(const Shape& old_shape, Shape* new_shape) {
  if (old_shape.IsTuple() && new_shape->IsTuple()) {
    CHECK_EQ(ShapeUtil::TupleElementCount(old_shape),
             ShapeUtil::TupleElementCount(*new_shape));
    for (int64_t i = 0; i < ShapeUtil::TupleElementCount(old_shape); ++i) {
      MergeMemorySpace(old_shape.tuple_shapes(i),
                       new_shape->mutable_tuple_shapes(i));
    }
  } else if (old_shape.IsArray() && new_shape->IsArray()) {
    if (old_shape.has_layout()) {
      new_shape->mutable_layout()->set_memory_space(
          old_shape.layout().memory_space());
    }
  }
}

// Returns true if `hlo` is a custom call whose `to_apply` computation executes
// sequentially with the caller's operands forwarded 1:1 to its parameters,
// i.e. a call-like custom call. `CallGraph` classifies all custom calls as
// `CallContext::kEmbedded`, so the partitioner has to recognize these itself in
// order to partition their called computations like `kCall` callees.
bool IsCallLikeCustomCall(const HloInstruction* hlo) {
  return hlo->IsCustomCall("compute-on-start");
}

// Returns true if the computation of `node` is invoked in a context the
// partitioner must treat like a control-flow callee (`kCall`, `kWhile`,
// `kConditional`), either because `CallGraph` says so or because all of its
// callers are call-like custom calls. Computations without callers (including
// the entry computation) are excluded.
bool IsControlFlowLikeCallee(const CallGraphNode& node) {
  if (node.caller_callsites().empty()) {
    return false;
  }
  if (node.context() == CallContext::kControlFlow) {
    return true;
  }
  return node.context() == CallContext::kEmbedded &&
         absl::c_all_of(node.caller_callsites(), [](const CallSite& call_site) {
           return IsCallLikeCustomCall(call_site.instruction());
         });
}

// Packs `operands` into a single flat tuple by unpacking one level of any
// tuple-shaped operand. Nested tuple operands are not supported.
HloInstruction* PackFlatTuple(absl::Span<HloInstruction* const> operands,
                              SpmdBuilder* b) {
  std::vector<HloInstruction*> flat_elements;
  for (HloInstruction* operand : operands) {
    if (operand->shape().IsTuple()) {
      for (int64_t j = 0; j < operand->shape().tuple_shapes().size(); ++j) {
        CHECK(!operand->shape().tuple_shapes(j).IsTuple());
        flat_elements.push_back(b->AddInstruction(
            HloInstruction::CreateGetTupleElement(operand, j)));
      }
    } else {
      flat_elements.push_back(operand);
    }
  }
  return b->AddInstruction(HloInstruction::CreateTuple(flat_elements));
}

// Reconstructs all `prototype_operands` in order from `flat_param`.
// Exact inverse of `PackFlatTuple`. Nested tuple operands are not supported.
std::vector<HloInstruction*> UnpackFlatTuple(
    HloInstruction* flat_param,
    absl::Span<const HloInstruction* const> prototype_operands,
    SpmdBuilder* b) {
  CHECK(flat_param->shape().IsTuple());
  std::vector<HloInstruction*> unpacked;
  unpacked.reserve(prototype_operands.size());
  int64_t flat_idx = 0;
  for (const HloInstruction* op : prototype_operands) {
    const Shape& shape = op->shape();
    if (shape.IsTuple()) {
      const int64_t n = shape.tuple_shapes().size();
      std::vector<HloInstruction*> elements;
      elements.reserve(n);
      for (int64_t j = 0; j < n; ++j) {
        CHECK(!shape.tuple_shapes(j).IsTuple());
        CHECK_LT(flat_idx, flat_param->shape().tuple_shapes().size());
        elements.push_back(b->AddInstruction(
            HloInstruction::CreateGetTupleElement(flat_param, flat_idx++)));
      }
      unpacked.push_back(
          b->AddInstruction(HloInstruction::CreateTuple(elements)));
    } else {
      CHECK_LT(flat_idx, flat_param->shape().tuple_shapes().size());
      unpacked.push_back(b->AddInstruction(
          HloInstruction::CreateGetTupleElement(flat_param, flat_idx++)));
    }
  }
  CHECK_EQ(flat_idx, flat_param->shape().tuple_shapes().size());
  return unpacked;
}

// Slices `data` to match `target_shape` if shapes are not already compatible.
// Supports array shapes and flat tuple shapes. Nested tuple shapes are not
// supported.
HloInstruction* MaybeSliceOutfeedData(HloInstruction* data,
                                      const Shape& target_shape,
                                      SpmdBuilder* b) {
  if (ShapeUtil::Compatible(data->shape(), target_shape)) {
    return data;
  }
  if (target_shape.IsTuple()) {
    CHECK(data->shape().IsTuple());
    const int64_t n = target_shape.tuple_shapes().size();
    CHECK_EQ(n, data->shape().tuple_shapes().size());
    std::vector<HloInstruction*> elements;
    elements.reserve(n);
    for (int64_t j = 0; j < n; ++j) {
      CHECK(!target_shape.tuple_shapes(j).IsTuple());
      CHECK(!data->shape().tuple_shapes(j).IsTuple());
      HloInstruction* elem =
          data->opcode() == HloOpcode::kTuple
              ? data->mutable_operand(j)
              : b->AddInstruction(
                    HloInstruction::CreateGetTupleElement(data, j));
      elements.push_back(
          MaybeSliceOutfeedData(elem, target_shape.tuple_shapes(j), b));
    }
    return b->AddInstruction(HloInstruction::CreateTuple(elements));
  }
  CHECK(data->shape().IsArray());
  CHECK(target_shape.IsArray());
  std::vector<int64_t> start_indices(target_shape.dimensions().size(), 0);
  std::vector<int64_t> slice_strides(target_shape.dimensions().size(), 1);
  return b->AddInstruction(
      HloInstruction::CreateSlice(target_shape, data, start_indices,
                                  target_shape.dimensions(), slice_strides));
}

}  // namespace

std::string SpmdLogger::MakeReport() {
  std::string report;
  absl::StrAppend(&report,
                  "\n\n***** SPMD memory during transformation *****\n");

  absl::c_sort(entries_, [](auto const& entry0, auto const& entry1) {
    return entry0.first > entry1.first;
  });
  for (int64_t i = 0;
       i < std::min<int64_t>(report_instruction_count_, entries_.size()); ++i) {
    absl::StrAppend(&report, "\n  ",
                    tsl::strings::HumanReadableNumBytes(entries_[i].first),
                    " : ", entries_[i].second, "\n");
  }

  return report;
}

void SpmdLogger::RegisterLogEntry(HloInstruction* hlo,
                                  const std::vector<HloInstruction*>& group) {
  if (disabled_) {
    return;
  }
  std::string report = hlo->ToString();
  int64_t max_value = -1;
  for (HloInstruction* inst : group) {
    if (!inst->shape().IsArray()) {
      continue;
    }
    max_value = std::max<int64_t>(max_value, ShapeSizeInBytes(inst->shape()));
    absl::StrAppend(&report, "     * ", inst->ToString(), "\n");
  }
  entries_.push_back({max_value, report});
}

/* static */ std::string SpmdLogger::ReportBeforePartition(
    const HloModule& module, int64_t report_instruction_count) {
  std::string report;
  absl::StrAppend(&report,
                  "\n\n***** SPMD memory usage before partition *****\n");
  absl::StrAppend(&report, "\n  ** Replicated instructions\n");
  absl::StrAppend(&report, ReportMemoryUsage(
                               module,
                               [](const HloInstruction* hlo) {
                                 return !hlo->has_sharding() ||
                                        hlo->sharding().IsReplicated();
                               },
                               report_instruction_count));
  absl::StrAppend(&report, "\n  ** All instructions\n");
  absl::StrAppend(&report, ReportMemoryUsage(module, HloPredicateTrue,
                                             report_instruction_count));
  return report;
}

/* static */ std::string SpmdLogger::ReportAfterPartition(
    const HloModule& module, int64_t report_instruction_count) {
  std::string report;
  absl::StrAppend(&report,
                  "\n\n***** SPMD memory usage after partition *****\n");
  absl::StrAppend(&report, ReportMemoryUsage(module, HloPredicateTrue,
                                             report_instruction_count));
  return report;
}

template <typename F>
/* static */ std::string SpmdLogger::ReportMemoryUsage(
    const HloModule& module, const F& filter,
    int64_t report_instruction_count) {
  std::string report;
  std::vector<HloInstruction*> instructions;
  instructions.reserve(module.instruction_count());

  for (auto computation : module.computations()) {
    if (computation->IsFusionComputation()) {
      continue;
    }
    for (auto hlo : computation->instructions()) {
      if (!hlo->shape().IsArray() ||
          ShapeUtil::IsEffectiveScalar(hlo->shape())) {
        continue;
      }
      if (filter(hlo)) {
        instructions.push_back(hlo);
      }
    }
  }

  const auto add_report = [&](std::vector<HloInstruction*>& insts) {
    absl::c_sort(insts,
                 [](const HloInstruction* inst0, const HloInstruction* inst1) {
                   return ShapeSizeInBytes(inst0->shape()) >
                          ShapeSizeInBytes(inst1->shape());
                 });
    for (int64_t i = 0;
         i < std::min<int64_t>(report_instruction_count, insts.size()); ++i) {
      absl::StrAppend(&report, "  ",
                      tsl::strings::HumanReadableNumBytes(
                          ShapeSizeInBytes(insts[i]->shape())),
                      " : ", insts[i]->ToString(), "\n");
    }
  };

  add_report(instructions);
  return report;
}

namespace {

bool ShouldKeepSharding(const HloInstruction* hlo,
                        const bool keep_valid_shardings,
                        const int64_t num_devices) {
  // Keep sharding annotation on Infeed/SendRecv instructions.
  if (hlo->opcode() == HloOpcode::kInfeed ||
      hlo->opcode() == HloOpcode::kOutfeed ||
      DynCast<HloSendRecvInstruction>(hlo) != nullptr) {
    return true;
  }
  if (keep_valid_shardings && hlo->has_sharding()) {
    // SPMD partitioner can generate invalid shardings since sharding is
    // meaningless after this pass. We only keep valid shardings to avoid
    // verification error and should be only for debugging.
    return hlo->sharding().Validate(hlo->shape(), num_devices).ok();
  }
  return false;
}

// Clears all sharding attributes from instructions in the module. This must be
// called only after all SPMD transformation is complete.
absl::Status ClearShardingAttributes(
    HloModule* module, int64_t num_devices,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  auto has_unreduced_axes = [](const HloInstruction* hlo) -> bool {
    return hlo->has_frontend_attribute(sdy::kHasUnreducedAxes);
  };
  const bool keep_shardings_after_spmd =
      module->config().debug_options().xla_keep_shardings_after_spmd();
  for (HloComputation* computation : module->computations(execution_threads)) {
    for (HloInstruction* hlo : computation->instructions()) {
      if (has_unreduced_axes(hlo)) {
        hlo->erase_frontend_attribute(sdy::kHasUnreducedAxes);
      }
      if (ShouldKeepSharding(hlo, keep_shardings_after_spmd, num_devices)) {
        continue;
      }
      hlo->clear_sharding();
    }
  }
  return absl::OkStatus();
}

// Returns a sharding that is replicated on all the dimensions where the given
// window is not unary.
HloSharding GetShardingReplicatedOnWindowedDimension(
    const HloSharding& sharding, const Window& window) {
  std::vector<int64_t> dimensions_to_replicate;
  for (int i = 0; i < window.dimensions_size(); ++i) {
    const WindowDimension& wd = window.dimensions(i);
    if (window_util::IsTrivialWindowDimension(wd)) {
      continue;
    }
    dimensions_to_replicate.push_back(i);
  }
  return hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
      sharding, dimensions_to_replicate);
}

bool ShouldStripWindowBoundsAttrs(const HloInstruction& hlo,
                                  const HloInstruction& visiting_hlo) {
  return hlo.opcode() != visiting_hlo.opcode() ||
         !ShapeUtil::CompatibleIgnoringElementType(hlo.shape(),
                                                   visiting_hlo.shape()) ||
         !absl::c_equal(hlo.operands(), visiting_hlo.operands(),
                        [](const HloInstruction* a, const HloInstruction* b) {
                          return ShapeUtil::CompatibleIgnoringElementType(
                              a->shape(), b->shape());
                        });
}

}  // namespace

HloInstruction* SpmdBuilder::AddInstruction(
    std::unique_ptr<HloInstruction> instruction) {
  HloInstruction* hlo =
      HloComputation::Builder::AddInstruction(std::move(instruction));
  if (visiting_hlo_) {
    std::shared_ptr<const HloSharding> prev_sharding = hlo->sharding_ptr();
    visiting_hlo_->SetupDerivedInstruction(hlo);
    // Prevent the `sdy.has_unreduced_axes` attribute from propagating to new
    // instructions, unless they have the same opcode as the original.
    // This is similar to how backend_config is handled and allows cloned
    // instructions to have the attribute.
    if (visiting_hlo_->opcode() != hlo->opcode()) {
      hlo->erase_frontend_attribute(sdy::kHasUnreducedAxes);
    }
    // Strip shape coupled window bounds when partitioning changes opcode or
    // output/operand dimensions.
    if (hlo->has_any_frontend_attribute(
            {kOutputWindowBoundsAttr, kKernelWindowBoundsAttr}) &&
        ShouldStripWindowBoundsAttrs(*hlo, *visiting_hlo_)) {
      hlo->erase_frontend_attribute(kOutputWindowBoundsAttr);
      hlo->erase_frontend_attribute(kKernelWindowBoundsAttr);
    }
    if (prev_sharding != nullptr) {
      hlo->set_sharding(*prev_sharding);
    } else {
      hlo->clear_sharding();
    }
    instructions_[visiting_hlo_].push_back(hlo);
  }
  SetBroadcastDimsForAddedHlo(*hlo);
  return hlo;
}

void SpmdBuilder::SetBroadcastDimsForAddedHlo(const HloInstruction& hlo) {
  if (hlo.opcode() == HloOpcode::kBroadcast) {
    for (int64_t i = 0; i < hlo.shape().dimensions().size(); ++i) {
      if (!absl::c_linear_search(hlo.dimensions(), i)) {
        broadcast_dims_[&hlo].insert(i);
      }
    }
  }
  if (hlo.IsElementwise() && hlo.operand_count() > 0 &&
      // Copy can have a tuple result.
      hlo.shape().IsArray()) {
    SetBroadcastDimsForElementwise(hlo);
  }
  if (hlo.opcode() == HloOpcode::kTranspose) {
    SetBroadcastDimsForTranspose(hlo);
  }
  if (hlo.opcode() == HloOpcode::kReshape &&
      Product(hlo.shape().dimensions()) > 0) {
    SetBroadcastDimsForReshape(hlo);
  }
  if (hlo.opcode() == HloOpcode::kSlice ||
      hlo.opcode() == HloOpcode::kDynamicSlice) {
    SetBroadcastDimsForSlice(hlo);
  }
  if (hlo.opcode() == HloOpcode::kPad) {
    SetBroadcastDimsForPad(hlo);
  }
}

void SpmdBuilder::SetBroadcastDimsForReshape(const HloInstruction& hlo) {
  CHECK(hlo.opcode() == HloOpcode::kReshape);

  auto it = broadcast_dims_.find(hlo.operand(0));
  if (it == broadcast_dims_.end()) {
    return;
  }
  if (visiting_hlo_ == nullptr ||
      visiting_hlo_->opcode() != HloOpcode::kReshape ||
      visiting_hlo_->operand(0)->shape().dimensions().size() !=
          hlo.operand(0)->shape().dimensions().size() ||
      visiting_hlo_->shape().dimensions().size() !=
          hlo.shape().dimensions().size()) {
    return;
  }
  std::vector<int64_t> iota_dims(hlo.shape().dimensions().size());
  absl::c_iota(iota_dims, 0);
  absl::flat_hash_set<int64_t> reshape_broadcast_dims(iota_dims.begin(),
                                                      iota_dims.end());

  absl::Span<const int64_t> operand_dims =
      visiting_hlo_->operand(0)->shape().dimensions();
  absl::Span<const int64_t> hlo_dims = visiting_hlo_->shape().dimensions();
  std::vector<int64_t> before_dim_size_stack(operand_dims.rbegin(),
                                             operand_dims.rend());
  std::vector<int64_t> after_dim_size_stack(hlo_dims.rbegin(), hlo_dims.rend());

  auto erase_reshape_broadcast_dims = [&reshape_broadcast_dims](int64_t from,
                                                                int64_t to) {
    for (int64_t i = from; i < to; ++i) {
      reshape_broadcast_dims.erase(i);
    }
  };

  while (!before_dim_size_stack.empty() && !after_dim_size_stack.empty()) {
    int64_t before_size = before_dim_size_stack.back();
    int64_t after_size = after_dim_size_stack.back();
    int64_t current_before_dim = hlo.operand(0)->shape().dimensions().size() -
                                 before_dim_size_stack.size();
    int64_t current_after_dim =
        hlo.shape().dimensions().size() - after_dim_size_stack.size();
    before_dim_size_stack.pop_back();
    after_dim_size_stack.pop_back();
    if (!it->second.contains(current_before_dim)) {
      reshape_broadcast_dims.erase(current_after_dim);
    }
    if (before_size == after_size) {
      continue;
    }
    if (before_size % after_size == 0) {
      // Split dim.
      before_dim_size_stack.push_back(before_size / after_size);
    } else if (after_size % before_size == 0) {
      // Merge dim.
      after_dim_size_stack.push_back(after_size / before_size);
    } else {
      // Other cases, mark all remaining dims as non-broadcast.
      erase_reshape_broadcast_dims(current_after_dim,
                                   hlo.shape().dimensions().size());
      break;
    }
  }

  bool has_broadcast_dims = !reshape_broadcast_dims.empty() &&
                            before_dim_size_stack.empty() &&
                            after_dim_size_stack.empty();
  if (has_broadcast_dims) {
    broadcast_dims_[&hlo] = std::move(reshape_broadcast_dims);
  }
}

void SpmdBuilder::SetBroadcastDimsForTranspose(const HloInstruction& hlo) {
  CHECK(hlo.opcode() == HloOpcode::kTranspose);
  auto it = broadcast_dims_.find(hlo.operand(0));
  if (it == broadcast_dims_.end()) {
    return;
  }
  absl::flat_hash_set<int64_t> xpose_broadcast_dims;
  std::vector<int64_t> reverse_map(hlo.shape().dimensions().size());
  for (int64_t i = 0; i < reverse_map.size(); ++i) {
    reverse_map[hlo.dimensions(i)] = i;
  }
  for (int64_t dim : it->second) {
    xpose_broadcast_dims.insert(reverse_map[dim]);
  }
  broadcast_dims_[&hlo] = std::move(xpose_broadcast_dims);
}

void SpmdBuilder::SetBroadcastDimsForPad(const HloInstruction& hlo) {
  CHECK(hlo.opcode() == HloOpcode::kPad);
  auto it = broadcast_dims_.find(hlo.operand(0));
  if (it == broadcast_dims_.end()) {
    return;
  }
  absl::flat_hash_set<int64_t> pad_broadcast_dims;
  for (int64_t i = 0; i < hlo.shape().dimensions().size(); ++i) {
    const auto& dim = hlo.padding_config().dimensions(i);
    if (dim.edge_padding_low() == 0 && dim.edge_padding_high() == 0 &&
        dim.interior_padding() == 0 && it->second.contains(i)) {
      pad_broadcast_dims.insert(i);
    }
  }
  if (!pad_broadcast_dims.empty()) {
    broadcast_dims_[&hlo] = std::move(pad_broadcast_dims);
  }
}

void SpmdBuilder::SetBroadcastDimsForSlice(const HloInstruction& hlo) {
  CHECK(hlo.opcode() == HloOpcode::kSlice ||
        hlo.opcode() == HloOpcode::kDynamicSlice);
  auto it = broadcast_dims_.find(hlo.operand(0));
  if (it != broadcast_dims_.end()) {
    auto dims = it->second;
    broadcast_dims_[&hlo] = std::move(dims);
  }
}

void SpmdBuilder::SetBroadcastDimsForElementwise(const HloInstruction& hlo) {
  CHECK(hlo.IsElementwise());
  if (hlo.operand_count() == 0 || hlo.shape().IsTuple()) {
    return;
  }
  absl::flat_hash_set<int64_t> broadcast_dims;
  for (int64_t i = 0; i < hlo.shape().dimensions().size(); ++i) {
    broadcast_dims.insert(i);
  }
  for (int64_t i = 0; i < hlo.operand_count(); ++i) {
    auto it = broadcast_dims_.find(hlo.operand(i));
    if (it == broadcast_dims_.end()) {
      broadcast_dims.clear();
      break;
    }
    for (int64_t i = 0; i < hlo.shape().dimensions().size(); ++i) {
      if (!it->second.contains(i)) {
        broadcast_dims.erase(i);
      }
    }
  }
  if (!broadcast_dims.empty()) {
    broadcast_dims_[&hlo] = std::move(broadcast_dims);
  }
}

void PartitionedHlo::AddReshardCache(const HloSharding& sharding,
                                     const PartitionedHlo& phlo) {
  state_.reshard_cache->per_hlo_cache[hlo_].reshard_cache.insert_or_assign(
      sharding, phlo);
};

PartitionedHlo PartitionedHlo::Reshard(const HloSharding& target,
                                       std::optional<Literal> pad_value) const {
  if (sharding() == target) {
    return *this;
  }
  // Handling for constant resharding from non-manual sharding to manual.
  // (This could happen for Tuple, While, etc. since manual sharding is not
  // propagated to constant.)
  if (hlo()->opcode() == HloOpcode::kConstant && !sharding().IsManual() &&
      target.IsManual()) {
    PartitionedHlo pconstant = this->Replicate();
    pconstant.hlo()->set_sharding(target);
    return pconstant;
  }
  auto& cache = state_.reshard_cache->per_hlo_cache[hlo()].reshard_cache;
  // Bypass cache reads and writes when a custom pad_value is specified so
  // subsequent default-padded reshards cannot observe custom-padded entries.
  const bool has_pad_value = pad_value.has_value();
  const bool is_to_replicate =
      hlo_->shape().IsArray() && target.NumTiles() < sharding().NumTiles();
  const bool use_cache =
      !is_to_replicate || state_.partitioner->options().cache_all_gather;
  if (!has_pad_value && use_cache) {
    auto it = cache.find(target);
    if (it != cache.end()) {
      return it->second;
    }
  }

  auto resharded = ReshardNoCache(target, std::move(pad_value));
  if (has_pad_value) {
    return resharded;
  }
  // Update cache for resharded hlo.
  {
    auto& cache =
        state_.reshard_cache->per_hlo_cache[resharded.hlo()].reshard_cache;
    cache.insert_or_assign(sharding(), *this);
  }
  // Update cache for to-reshard hlo.
  if (use_cache) {
    // Get the cache again as it might be invalidated by the insertion above.
    auto& cache = state_.reshard_cache->per_hlo_cache[hlo()].reshard_cache;
    auto [it, _] = cache.insert_or_assign(target, std::move(resharded));
    return it->second;
  }
  return resharded;
}

PartitionedHlo PartitionedHlo::ReshardNoCache(
    const HloSharding& target, std::optional<Literal> pad_value,
    bool allow_full_replication) const {
  VLOG(2) << "Resharding " << hlo_->ToString() << " from "
          << hlo_->sharding().ToString() << " to " << target.ToString();
  const Shape& shape = hlo_->shape();
  if (shape.element_type() == TOKEN) {
    return *this;
  }
  CHECK(shape.IsTuple() || !target.IsTuple());

  // Tuple shape instructions may have non-tuple sharding, which means that the
  // same sharding applies to all the leaves.
  if (shape.IsTuple() && !target.IsTuple()) {
    return Reshard(target.GetTupleSharding(shape).value());
  }

  // For a tuple shape, recursively apply Reshard to all the leaves and return
  // a tuple instruction.
  if (shape.IsTuple()) {
    std::vector<HloInstruction*> elements;
    for (int64_t i = 0; i < ShapeUtil::TupleElementCount(shape); ++i) {
      auto subshape = ShapeUtil::GetTupleElementShape(shape, i);
      auto element = state_.b->AddInstruction(
          HloInstruction::CreateGetTupleElement(subshape, hlo(), i));
      element->set_sharding(sharding().GetSubSharding(shape, {i}));
      elements.push_back(
          PartitionedHlo(
              element, ShapeUtil::GetTupleElementShape(base_shape_, i), state_)
              .Reshard(target.GetSubSharding(shape, {i}))
              .hlo());
    }
    auto tuple =
        state_.b->AddInstruction(HloInstruction::CreateTuple(elements));
    tuple->set_sharding(target);
    return PartitionedHlo(tuple, base_shape_, state_);
  }

  if (sharding() == target) {
    return *this;
  }

  if (auto resharded = TryReshardWithManualSubgroup(target, pad_value)) {
    return *resharded;
  }

  CHECK_EQ(target.IsManualSubgroup(), sharding().IsManualSubgroup());

  if (hlo_->opcode() == HloOpcode::kBroadcast &&
      hlo_->operand(0)->shape().dimensions().empty()) {
    const Shape sharded_broadcast_shape =
        MakePartitionedShape(base_shape_, target);
    HloInstruction* new_broadcast =
        state_.b->AddInstruction(HloInstruction::CreateBroadcast(
            sharded_broadcast_shape, hlo_->mutable_operand(0), {}));
    new_broadcast->set_sharding(target);
    PartitionedHlo result(new_broadcast, base_shape_, state_);
    if (pad_value.has_value() && !target.IsReplicatedOrSingleDevice() &&
        !EvenlyPartitions(base_shape_, target) &&
        !(hlo_->operand(0)->opcode() == HloOpcode::kConstant &&
          hlo_->operand(0)->literal() == *pad_value)) {
      HloInstruction* pad_hlo = CreateConstant(
          ShapeUtil::MakeScalarShape(hlo_->shape().element_type()),
          std::move(*pad_value), state_.b);
      return result.PadWithValue(pad_hlo);
    }
    return result;
  }

  if (CanReshardWithCollectivePermute(sharding(), target)) {
    return ReshardWithCollectivePermute(target);
  }

  if (auto src_tgt_dims =
          GetReshardAllToAllSourceTargetDims(sharding(), target)) {
    return ReshardWithAllToAll(target, *src_tgt_dims,
                               /*try_multiple_source_target_dims=*/true,
                               pad_value);
  }

  if (!target.IsReplicatedOrSingleDevice() &&
      sharding().HasPartialReplication()) {
    auto try_reshard =
        ReshardFromPartialReplicateWithDynamicSlice(target, pad_value);
    if (try_reshard.has_value()) {
      return *try_reshard;
    }
    try_reshard = ReshardPartialReplicateWithAllToAll(target, pad_value);
    if (try_reshard.has_value()) {
      return *try_reshard;
    }
  }

  if (!sharding().IsReplicatedOrSingleDevice() &&
      target.HasPartialReplication()) {
    auto try_reshard =
        ReshardToPartialReplicateWithAllGather(target, pad_value);
    if (try_reshard.has_value()) {
      return *try_reshard;
    }
    try_reshard = ReshardPartialReplicateWithAllToAll(target, pad_value);
    if (try_reshard.has_value()) {
      return *try_reshard;
    }
  }

  // If not replicated yet, first replicate and then reshard to use one of the
  // two implementations below.
  if (!sharding().IsReplicated()) {
    if (!target.IsReplicated()) {
      if (sharding().IsTiled() && target.IsTiled()) {
        if (std::optional<PartitionedHlo> reshard =
                TryComplexReshardHandling(target, pad_value)) {
          return *reshard;
        }
        // Try to simplify the resharding by grouping those equal-sized sharding
        // dims first.
        std::vector<int64_t> equal_dims;
        for (int64_t dim = 0; dim < hlo_->shape().dimensions().size(); ++dim) {
          if (sharding().dimension(dim) == 1 ||
              target.dimension(dim) != sharding().dimension(dim)) {
            continue;
          }
          equal_dims.push_back(dim);
        }
        if (!equal_dims.empty()) {
          auto grouped =
              hlo_sharding_util::GroupShardingOnDims(sharding(), equal_dims);
          auto grouped_target = AlignGroupsWith(
              hlo_sharding_util::GroupShardingOnDims(target, equal_dims),
              grouped);
          Shape inner_base_shape = base_shape_;
          for (int64_t dim : equal_dims) {
            inner_base_shape.set_dimensions(dim, hlo_->shape().dimensions(dim));
          }
          auto state = CreatePerGroupPartitioningState(
              state_, grouped.device_groups, state_.b);
          HloInstruction* copy =
              state_.b->AddInstruction(HloInstruction::CreateUnary(
                  hlo_->shape(), HloOpcode::kCopy, hlo_));
          copy->set_sharding(grouped.sharding);
          HloInstruction* resharded =
              PartitionedHlo(copy, inner_base_shape, state)
                  .ReshardNoCache(grouped_target.sharding,
                                  ClonePadValue(pad_value))
                  .hlo();
          resharded->set_sharding(
              hlo_sharding_util::UngroupSharding(grouped_target));
          return PartitionedHlo(resharded, base_shape_, state_)
              .ReshardNoCache(target, std::move(pad_value));
        }
      }
      if (!allow_full_replication) {
        return *this;
      }
      LOG(WARNING) << "[SPMD] Involuntary full rematerialization. The compiler "
                      "cannot go from sharding "
                   << sharding().ToString(/*include_metadata=*/true) << " to "
                   << target.ToString(/*include_metadata=*/true)
                   << " efficiently for HLO operation " << hlo_->ToString()
                   << ". As the last resort, SPMD will replicate the tensor "
                      "and then partition it to obtain the target sharding, "
                      "which is inefficient. This issue will be fixed by "
                      "Shardy partitioner in the future, which is tracked in "
                      "b/433785288. Contact Shardy or XLA team for help.";
    }
    return Replicate().Reshard(target, std::move(pad_value));
  }

  // 'Replicated' to 'SingleDevice'.
  if (target.IsReplicatedOrSingleDevice()) {
    auto copy = state_.b->AddInstruction(
        HloInstruction::CreateUnary(hlo_->shape(), HloOpcode::kCopy, hlo_));
    copy->set_sharding(target);
    return PartitionedHlo(copy, base_shape_, state_);
  }

  // 'Replicated' to partial replicated.
  if (target.HasPartialReplication()) {
    HloSharding target_v2 =
        target.UseNamedShardingLeaf()
            ? HloSharding::V3ToV2Sharding(target.named_sharding())
            : target;
    std::vector<int64_t> group_dims(target_v2.num_dimensions());
    absl::c_iota(group_dims, 0);
    int64_t replication_dim = target_v2.SubgroupReplicationDim();
    group_dims.erase(group_dims.begin() + replication_dim);
    auto target_grouped =
        hlo_sharding_util::GroupShardingOnDims(target_v2, group_dims);
    auto partially_sharded = PerGroupSliceFromReplicated(
        hlo_, state_.partition_id, target_grouped.device_groups, group_dims,
        target_grouped.group_dim_sizes, state_.b, std::move(pad_value));
    partially_sharded->set_sharding(target);
    return PartitionedHlo(partially_sharded, base_shape(), state_);
  }

  // 'Replicated' to 'Tiled'.
  auto padded_hlo = PadBaseShapeBeforeUnevenTiledSharding(
      hlo_, target, state_.b, std::move(pad_value));
  auto shard_shape = MakePartitionedShape(shape, target);
  auto slice = state_.b->AddInstruction(HloInstruction::CreateDynamicSlice(
      shard_shape, padded_hlo,
      MakePartitionOffsets(padded_hlo->shape(), target, state_.partition_id,
                           state_.b),
      shard_shape.dimensions()));
  slice->set_sharding(target);
  return PartitionedHlo(slice, base_shape_, state_);
}

std::optional<PartitionedHlo> PartitionedHlo::TryReshardWithManualSubgroup(
    const HloSharding& target, const std::optional<Literal>& pad_value) const {
  if (!sharding().IsManualSubgroup() && !target.IsManualSubgroup()) {
    return std::nullopt;
  }

  std::optional<GroupedSharding> grouped;
  std::optional<GroupedSharding> target_grouped;

  auto make_replicated_grouped = [](const GroupedSharding& ref) {
    return GroupedSharding(ref.device_groups, ref.group_dims,
                           ref.group_dim_sizes, ref.data_rank,
                           HloSharding::Replicate(),
                           /*subgroup_manual=*/false);
  };

  // Decompose manual subgroup shardings into device groups and an inner
  // automatic sharding.
  if (sharding().IsManualSubgroup() && target.IsManualSubgroup()) {
    // If both are manual subgroups, then we require them to be
    // compatible/aligned.
    grouped = hlo_sharding_util::GetManualSubgroupSharding(sharding());
    target_grouped = AlignGroupsWithIfCompatible(
        hlo_sharding_util::GetManualSubgroupSharding(target), *grouped);
  } else if (sharding().IsManualSubgroup() && target.IsReplicated()) {
    // If transitioning from a manual subgroup to replicated, we represent the
    // replicated target sharding as grouped replicated sharding using the same
    // device groups. GSPMD will compile communication only for the automatic
    // dimensions, keeping manual subgroup dimensions unchanged.
    grouped = hlo_sharding_util::GetManualSubgroupSharding(sharding());
    target_grouped = make_replicated_grouped(*grouped);
  } else if (sharding().IsReplicated() && target.IsManualSubgroup()) {
    // Similarly, if transitioning from replicated to a manual subgroup, we
    // group the replicated input using the target's manual subgroup device
    // groups.
    target_grouped = hlo_sharding_util::GetManualSubgroupSharding(target);
    grouped = make_replicated_grouped(*target_grouped);
  }

  if (grouped.has_value() && target_grouped.has_value()) {
    HloSharding original_sharding = sharding();
    hlo_->set_sharding(grouped->sharding);
    HloInstruction* partitioned =
        PartitionedHlo(hlo_, base_shape_,
                       CreatePerGroupPartitioningState(
                           state(), grouped->device_groups, state_.b))
            .ReshardNoCache(target_grouped->sharding, ClonePadValue(pad_value))
            .hlo();
    hlo_->set_sharding(original_sharding);
    partitioned->set_sharding(target);
    return PartitionedHlo(partitioned, base_shape_, state_);
  }

  return std::nullopt;
}

PartitionedHlo PartitionedHlo::PadWithValue(
    HloInstruction* pad_value, absl::Span<const int64_t> left_padded_dims,
    absl::Span<const int64_t> skipped_dims) const {
  HloInstruction* result =
      PadWithValueHlo(pad_value, left_padded_dims, skipped_dims);
  if (hlo_ != result) {
    result->set_sharding(hlo_->sharding());
  }
  return PartitionedHlo(result, base_shape_, state_);
}

HloInstruction* PartitionedHlo::PadWithValueHlo(
    HloInstruction* pad_value, absl::Span<const int64_t> left_padded_dims,
    absl::Span<const int64_t> skipped_dims) const {
  const HloSharding& sharding = hlo_->sharding();
  const Shape& shape = hlo_->shape();
  CHECK(!shape.IsTuple() && shape.element_type() != TOKEN);
  if (sharding.IsReplicated() || EvenlyPartitions(base_shape_, sharding)) {
    return hlo_;
  }
  CHECK(!sharding.IsReplicatedOrSingleDevice());
  Shape padded_base_shape =
      spmd::GetPaddedShapeForUnevenPartitioning(base_shape_, sharding);
  const PrimitiveType index_type = spmd::GetOffsetType(padded_base_shape);
  auto index_shape = ShapeUtil::ChangeElementType(shape, index_type);
  auto mask_shape = ShapeUtil::ChangeElementType(index_shape, PRED);
  auto get_mask_for_dim = [&](int64_t dim, HloInstruction* start_index) {
    // Comparison: iota + start_index < valid_size
    auto iota =
        state_.b->AddInstruction(HloInstruction::CreateIota(index_shape, dim));
    auto broadcast_start_index = state_.b->AddInstruction(
        HloInstruction::CreateBroadcast(index_shape, start_index, {}));
    auto index_in_full_shape =
        state_.b->AddInstruction(HloInstruction::CreateBinary(
            index_shape, HloOpcode::kAdd, iota, broadcast_start_index));
    ComparisonDirection direction = ComparisonDirection::kLt;
    int64_t index_limit = base_shape_.dimensions(dim);
    if (absl::c_linear_search(left_padded_dims, dim)) {
      direction = ComparisonDirection::kGe;
      index_limit =
          index_shape.dimensions(dim) * sharding.dimension(dim) - index_limit;
    }
    auto limit = state_.b->AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR0(index_type, index_limit)));
    auto broadcast_limit = state_.b->AddInstruction(
        HloInstruction::CreateBroadcast(index_shape, limit, {}));
    return state_.b->AddInstruction(HloInstruction::CreateCompare(
        mask_shape, index_in_full_shape, broadcast_limit, direction));
  };

  HloInstruction* mask = nullptr;
  auto offsets = MakePartitionOffsets(
      padded_base_shape, sharding, state_.partition_id, state_.b, index_type);
  for (int64_t i = 0; i < shape.dimensions().size(); ++i) {
    if (base_shape_.dimensions(i) % sharding.dimension(i) == 0 ||
        absl::c_linear_search(skipped_dims, i)) {
      continue;
    }
    if (mask == nullptr) {
      mask = get_mask_for_dim(i, offsets[i]);
    } else {
      mask = state_.b->AddInstruction(
          HloInstruction::CreateBinary(mask->shape(), HloOpcode::kAnd, mask,
                                       get_mask_for_dim(i, offsets[i])));
    }
  }

  if (mask == nullptr) {
    return hlo_;
  }

  if (pad_value->shape().element_type() != shape.element_type()) {
    pad_value = state_.b->AddInstruction(HloInstruction::CreateConvert(
        ShapeUtil::ChangeElementType(pad_value->shape(), shape.element_type()),
        pad_value));
  }
  auto broadcast_pad_value = state_.b->AddInstruction(
      HloInstruction::CreateBroadcast(shape, pad_value, {}));
  return state_.b->AddInstruction(HloInstruction::CreateTernary(
      shape, HloOpcode::kSelect, mask, hlo_, broadcast_pad_value));
}

PartitionedHlo PartitionedHlo::PadWithZero(
    absl::Span<const int64_t> left_padded_dims,
    absl::Span<const int64_t> skipped_dims) const {
  auto zero = state_.b->AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::Zero(hlo_->shape().element_type())));
  return PadWithValue(zero, left_padded_dims, skipped_dims);
}

PartitionedHlo PartitionedHlo::PadWithZeroOnSpecifiedDims(
    absl::Span<const int64_t> dims,
    absl::Span<const int64_t> left_padded_dims) const {
  std::vector<int64_t> skipped_dims;
  skipped_dims.reserve(base_shape_.dimensions().size() - dims.size());
  for (int64_t i = 0; i < base_shape_.dimensions().size(); ++i) {
    if (!absl::c_linear_search(dims, i)) {
      skipped_dims.push_back(i);
    }
  }
  return PadWithZero(left_padded_dims, skipped_dims);
}

std::optional<PartitionedHlo::WindowedInputShardReturnValue>
PartitionedHlo::ReshardAsWindowedInput(const Window& window,
                                       const HloSharding& raw_target,
                                       HloInstruction* pad_value,
                                       bool mask_invalid_region,
                                       bool force_mask_in_compact) {
  auto& cache = state_.reshard_cache->per_hlo_cache[hlo()].window_reshard_cache;
  HloSharding target =
      raw_target.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(raw_target.named_sharding())
          : raw_target;
  // Instructions added during windowed resharding inherit frontend_attributes
  // from visiting_hlo() (except kXlaComputeTypeAttr), and callers may return
  // sharded_input directly.
  absl::flat_hash_map<std::string, std::string> frontend_attributes;
  if (const HloInstruction* visiting =
          state_.b != nullptr ? state_.b->visiting_hlo() : nullptr;
      visiting != nullptr && visiting->has_frontend_attributes()) {
    // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
    for (const auto& [key, value] : visiting->frontend_attributes().map()) {
      if (key != kXlaComputeTypeAttr) {
        frontend_attributes.emplace(key, value);
      }
    }
  }
  for (auto& entry : cache) {
    if ((!mask_invalid_region || entry.mask_invalid_region) &&
        (!force_mask_in_compact || entry.force_mask_in_compact) &&
        entry.sharding == target && entry.pad_value->Identical(*pad_value) &&
        entry.frontend_attributes == frontend_attributes &&
        protobuf_util::HaveSameSerialization(entry.window, window)) {
      return entry.result;
    }
  }
  auto update_cache = [&](WindowedInputShardReturnValue result) {
    cache.push_back({target, window, pad_value, mask_invalid_region,
                     force_mask_in_compact, std::move(frontend_attributes),
                     std::move(result)});
    return cache.back().result;
  };
  VLOG(2) << "ReshardAsWindowedInput()\n"
          << "\twindow:" << window_util::ToString(window)
          << "\ttarget sharding:" << target.ToString();

  CHECK(!target.IsReplicatedOrSingleDevice());
  auto partition_ordinals =
      MakeTiledPartitionOrdinals(target, state_.partition_id, state_.b);
  auto shard_shape = base_shape_;

  std::vector<MultiplyAddDivideOffsetCalculation> start_on_padded_calculations(
      base_shape_.dimensions().size());
  std::vector<MultiplyAddDivideOffsetCalculation> limit_on_padded_calculations(
      base_shape_.dimensions().size());
  std::vector<HloInstruction*> dynamic_slice_offset_on_output(
      base_shape_.dimensions().size(), nullptr);

  Window shard_window = window;
  Shape padded_shape = base_shape_;
  std::vector<HloInstruction*> offsets_on_padded_shape(
      base_shape_.dimensions().size());
  std::vector<int64_t> per_shard_window_counts(base_shape_.dimensions().size());
  std::vector<int64_t> explicit_left_padding(base_shape_.dimensions().size(),
                                             0);
  // Track if any shards can be skipped.
  std::vector<int64_t> trimmed_target_sharding_tile_shape(
      base_shape_.dimensions().size());
  // There can be at most 2 ranges of skipped shards on a dimension: 1) on the
  // right side, 2) in the middle. The following vector tracks the middle range
  // (i.e., <start, size>). The leftmost shard must not be skipped because
  // outputs are left-aligned.
  std::vector<std::pair<int64_t, int64_t>> trimmed_target_sharding_middle_range(
      base_shape_.dimensions().size(), std::pair<int64_t, int64_t>(-1, -1));
  bool trimmed_shards = false;
  std::vector<int64_t> dims_needs_pre_masking;
  Shape halo_exchange_base_shape = base_shape_;
  // If all useful input data are in a single shard, we can skip in-shard data
  // (e.g., those that belong to negative padding) via a local slice.
  bool trimmed_in_shard = false;
  std::vector<int64_t> pre_halo_exchange_slice_starts(
      base_shape_.dimensions().size(), 0);
  std::vector<int64_t> pre_halo_exchange_slice_limits(
      hlo_->shape().dimensions().begin(), hlo_->shape().dimensions().end());
  std::vector<bool> can_leave_dimension_partitioned(
      base_shape_.dimensions().size(), false);
  for (int64_t i = 0; i < base_shape_.dimensions().size(); ++i) {
    can_leave_dimension_partitioned[i] =
        window_util::IsTrivialWindowDimension(window.dimensions(i));
  }
  PrimitiveType offset_type = spmd::GetOffsetType(base_shape_);
  for (int64_t i = 0; i < base_shape_.dimensions().size(); ++i) {
    int64_t shard_count = target.dimension(i);
    if (shard_count > 1) {
      int64_t shard_size = CeilOfRatio(base_shape_.dimensions(i), shard_count);
      if (shard_size * shard_count >= std::numeric_limits<int32_t>::max()) {
        offset_type = S64;
        break;
      }
    }
  }
  for (int64_t i = 0; i < base_shape_.dimensions().size(); ++i) {
    // Do not pad non-partitioned dimensions.
    int64_t shard_count = target.dimension(i);
    trimmed_target_sharding_tile_shape[i] = shard_count;
    if (shard_count == 1) {
      offsets_on_padded_shape[i] = state_.b->AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::Zero(offset_type)));
      shard_shape.set_dimensions(
          i, CeilOfRatio(base_shape_.dimensions(i), shard_count));
      continue;
    }
    if (can_leave_dimension_partitioned[i]) {
      int64_t shard_size = CeilOfRatio(base_shape_.dimensions(i), shard_count);
      padded_shape.set_dimensions(i, shard_size * shard_count);
      HloInstruction* shard_ordinal = partition_ordinals[i];
      if (shard_ordinal->shape().element_type() != offset_type) {
        shard_ordinal = state_.b->AddInstruction(HloInstruction::CreateConvert(
            ShapeUtil::MakeShape(offset_type, {}), shard_ordinal));
      }
      offsets_on_padded_shape[i] =
          state_.b->AddInstruction(HloInstruction::CreateBinary(
              ShapeUtil::MakeShape(offset_type, {}), HloOpcode::kMultiply,
              shard_ordinal,
              state_.b->AddInstruction(HloInstruction::CreateConstant(
                  LiteralUtil::CreateR0(offset_type, shard_size)))));
      shard_shape.set_dimensions(i, shard_size);
      continue;
    }
    const WindowDimension& wd = window.dimensions(i);
    WindowDimension* swd = shard_window.mutable_dimensions(i);
    const int64_t dilated_size = 1 + (wd.size() - 1) * wd.window_dilation();
    const int64_t full_size =
        1 + (base_shape_.dimensions(i) - 1) * wd.base_dilation() +
        wd.padding_high() + wd.padding_low();
    int64_t window_count = (full_size - dilated_size) / wd.stride() + 1;
    per_shard_window_counts[i] = CeilOfRatio(window_count, shard_count);
    // Find skippable shards on the right side. This could only happen when
    // window_count < shard_count so that the right-most shard does not have any
    // output.
    int64_t input_shard_size = hlo_->shape().dimensions(i);
    if (window_count < shard_count && wd.window_dilation() == 1 &&
        wd.base_dilation() == 1) {
      // Test if some shards do not have any useful input (all uneven padding or
      // window negative padding).
      int64_t useful_input_shards = CeilOfRatio(
          base_shape_.dimensions(i) + wd.padding_high(), input_shard_size);
      if (useful_input_shards < shard_count) {
        shard_count = std::max<int64_t>(useful_input_shards, window_count);
        trimmed_shards = true;
        trimmed_target_sharding_tile_shape[i] = shard_count;
        if (shard_count == 1) {
          offsets_on_padded_shape[i] = state_.b->AddInstruction(
              HloInstruction::CreateConstant(LiteralUtil::Zero(offset_type)));
          swd->set_padding_high(base_shape_.dimensions(i) + wd.padding_high() -
                                hlo_->shape().dimensions(i));
          continue;
        }
        // Make sure the halo-exchange base shape is evenly sharded on the new
        // shard count.
        halo_exchange_base_shape.set_dimensions(i,
                                                input_shard_size * shard_count);
        if (input_shard_size * shard_count > base_shape_.dimensions(i) &&
            wd.padding_high() > 0) {
          // The new shape has paddings, make sure it's masked.
          dims_needs_pre_masking.push_back(i);
        } else if (wd.padding_high() < 0 &&
                   full_size - wd.padding_low() < input_shard_size) {
          // If the useful input is smaller than a shard, we treat the shard
          // size as the useful input size and slice later.
          input_shard_size = full_size - wd.padding_low();
          halo_exchange_base_shape.set_dimensions(
              i, input_shard_size * shard_count);
          pre_halo_exchange_slice_limits[i] = input_shard_size;
          trimmed_in_shard = true;
        }
      }
    }

    // We use explicit padding for full dilations, then use padding_low and
    // padding_high on the sharded op for the remaining. padding_low and
    // padding_high are now given initial values, which will be later updated if
    // dilation is not 1.
    explicit_left_padding[i] = wd.padding_low() / wd.base_dilation();
    swd->set_padding_low(wd.padding_low() % wd.base_dilation());
    swd->set_padding_high(0);

    // Find potential skippable range in the middle. This could happen when only
    // a few shards have outputs (window_count < shard_count), but there is a
    // large negative left padding such that the start shard that has useful
    // input does not have any outputs.
    if (window_count < shard_count && wd.window_dilation() == 1 &&
        wd.base_dilation() == 1) {
      int64_t middle_empty_shards =
          (-explicit_left_padding[i]) / input_shard_size - window_count;
      if (middle_empty_shards > 0) {
        if (input_shard_size * shard_count > base_shape_.dimensions(i) &&
            wd.padding_high() > 0 &&
            !absl::c_linear_search(dims_needs_pre_masking, i)) {
          // Overwriting halo_exchange_base_shape hides uneven tail padding in
          // the last active shard, so mask it before halo exchange.
          dims_needs_pre_masking.push_back(i);
        }
        shard_count -= middle_empty_shards;
        CHECK_GT(shard_count, 1);
        trimmed_target_sharding_middle_range[i].first = window_count;
        trimmed_target_sharding_middle_range[i].second = middle_empty_shards;
        trimmed_shards = true;
        trimmed_target_sharding_tile_shape[i] = shard_count;
        // Reduce negative padding.
        explicit_left_padding[i] += middle_empty_shards * input_shard_size;
        halo_exchange_base_shape.set_dimensions(i,
                                                input_shard_size * shard_count);
        HloInstruction* ordinal = partition_ordinals[i];
        HloInstruction* left_count = CreateR0WithType<int32_t>(
            ordinal->shape().element_type(), window_count, state_.b);
        HloInstruction* on_left =
            state_.b->AddInstruction(HloInstruction::CreateCompare(
                ShapeUtil::ChangeElementType(ordinal->shape(), PRED), ordinal,
                left_count, ComparisonDirection::kLt));
        HloInstruction* middle_count = CreateR0WithType<int32_t>(
            ordinal->shape().element_type(), middle_empty_shards, state_.b);
        HloInstruction* right_ordinal =
            state_.b->AddInstruction(HloInstruction::CreateBinary(
                ordinal->shape(), HloOpcode::kSubtract, ordinal, middle_count));
        partition_ordinals[i] =
            state_.b->AddInstruction(HloInstruction::CreateTernary(
                partition_ordinals[i]->shape(), HloOpcode::kSelect, on_left,
                partition_ordinals[i], right_ordinal));
        if (-explicit_left_padding[i] > input_shard_size * (shard_count - 1)) {
          // If all useful data is on the last shard, we can skip extra negative
          // left padding.
          int64_t skip_amount =
              -explicit_left_padding[i] - input_shard_size * (shard_count - 1);
          input_shard_size -= skip_amount;
          explicit_left_padding[i] += skip_amount * shard_count;
          pre_halo_exchange_slice_starts[i] = skip_amount;
          trimmed_in_shard = true;
          // We may have enabled a new skipping opportunity on the right side
          // within the only shard that has useful input, because we excluded
          // negative left padding regions this time.
          if (full_size < input_shard_size) {
            skip_amount = input_shard_size - full_size;
            pre_halo_exchange_slice_limits[i] -= skip_amount;
            explicit_left_padding[i] += skip_amount * (shard_count - 1);
            input_shard_size = full_size;
          }
          halo_exchange_base_shape.set_dimensions(
              i, input_shard_size * shard_count);
        }
      }
    }
    if (full_size < dilated_size) {
      VLOG(2) << "Failed to reshard window operand because the window size is "
                 "larger than padded base size";
      return std::nullopt;
    }
    if (wd.stride() != 1 &&
        (wd.stride() * per_shard_window_counts[i]) % wd.base_dilation() != 0) {
      // TODO(yuanzx): Support this case.
      VLOG(2) << "Failed to reshard window operand due to non-trivial dilation";
      return std::nullopt;
    }

    // Calculation for the first element needed on the 'padded-but-not-dilated'
    // shape. The start on the dilated shape could be a hole, so we add
    // wd.base_dilation() - 1 to the constant term to skip the leading holes.
    start_on_padded_calculations[i] = MultiplyAddDivideOffsetCalculation(
        wd.stride() * per_shard_window_counts[i],
        wd.base_dilation() - 1 - swd->padding_low(), wd.base_dilation());
    int64_t dilated_shard_size =
        wd.stride() * (per_shard_window_counts[i] - 1) + dilated_size;
    limit_on_padded_calculations[i] = MultiplyAddDivideOffsetCalculation(
        wd.stride() * per_shard_window_counts[i],
        dilated_shard_size + wd.base_dilation() - 1 - swd->padding_low(),
        wd.base_dilation());

    HloInstruction* shard_ordinal = partition_ordinals[i];
    if (shard_ordinal->shape().element_type() != offset_type) {
      shard_ordinal = state_.b->AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::MakeShape(offset_type, {}), shard_ordinal));
    }
    offsets_on_padded_shape[i] =
        start_on_padded_calculations[i].Calculate(shard_ordinal, state_.b);

    auto shard_size_function =
        limit_on_padded_calculations[i] - start_on_padded_calculations[i];
    int64_t max_shard_size = shard_size_function.MaxInRange(0, shard_count);
    shard_shape.set_dimensions(i, max_shard_size);
    padded_shape.set_dimensions(
        i, limit_on_padded_calculations[i].Calculate(shard_count - 1));

    // For base dilation, calculate the needed padding_low and padding_high, as
    // well as the offset for the output if a dynamic slice is needed after the
    // sharded op.
    if (wd.base_dilation() != 1) {
      // Returns the offset of a shard's first valid element in the dilated
      // shard.
      auto get_first_valid_element_offset_on_dilated_shard =
          [&](int64_t shard_ordinal) {
            return start_on_padded_calculations[i].Calculate(shard_ordinal) *
                       wd.base_dilation() +
                   swd->padding_low() -
                   wd.stride() * per_shard_window_counts[i] * shard_ordinal;
          };
      CHECK_EQ(get_first_valid_element_offset_on_dilated_shard(0),
               swd->padding_low());

      // Determine swd->padding_high.
      for (int64_t shard_ordinal = 0; shard_ordinal < shard_count;
           ++shard_ordinal) {
        int64_t wanted_limit_on_dilated_shard =
            wd.stride() * (per_shard_window_counts[i] - 1) + dilated_size;
        int64_t actual_limit_on_dilated_shard_without_pad_high =
            get_first_valid_element_offset_on_dilated_shard(shard_ordinal) +
            (max_shard_size - 1) * wd.base_dilation() + 1;
        swd->set_padding_high(std::max<int64_t>(
            swd->padding_high(),
            wanted_limit_on_dilated_shard -
                actual_limit_on_dilated_shard_without_pad_high));
      }

      // Determine swd->padding_low and output dynamic slice index.
      if (wd.stride() == 1) {
        int64_t max_pad_low =
            get_first_valid_element_offset_on_dilated_shard(0);
        bool all_same = true;
        for (int64_t shard_ordinal = 1; shard_ordinal < shard_count;
             ++shard_ordinal) {
          int64_t start =
              get_first_valid_element_offset_on_dilated_shard(shard_ordinal);
          if (start != swd->padding_low()) {
            all_same = false;
          }
          max_pad_low = std::max(max_pad_low, start);
        }
        if (!all_same) {
          HloInstruction* shard_ordinal = partition_ordinals[i];
          if (shard_ordinal->shape().element_type() != offset_type) {
            shard_ordinal =
                state_.b->AddInstruction(HloInstruction::CreateConvert(
                    ShapeUtil::MakeShape(offset_type, {}), shard_ordinal));
          }
          auto start_on_padded_input =
              start_on_padded_calculations[i].Calculate(shard_ordinal,
                                                        state_.b);
          // We will calculate
          //   max_pad_low - (first_window - required_first_window)
          // which equals
          //   required_first_window - (first_window - max_pad_low)
          auto first_window_minus_max_pad_low =
              MultiplyAddDivideOffsetCalculation(
                  wd.base_dilation(), swd->padding_low() - max_pad_low, 1)
                  .Calculate(start_on_padded_input, state_.b);
          auto required_first_window = MultiplyAddDivideOffsetCalculation(
                                           per_shard_window_counts[i], 0, 1)
                                           .Calculate(shard_ordinal, state_.b);
          PrimitiveType sub_type =
              (first_window_minus_max_pad_low->shape().element_type() == S64 ||
               required_first_window->shape().element_type() == S64)
                  ? S64
                  : S32;
          if (required_first_window->shape().element_type() != sub_type) {
            required_first_window =
                state_.b->AddInstruction(HloInstruction::CreateConvert(
                    ShapeUtil::MakeShape(sub_type, {}), required_first_window));
          }
          if (first_window_minus_max_pad_low->shape().element_type() !=
              sub_type) {
            first_window_minus_max_pad_low =
                state_.b->AddInstruction(HloInstruction::CreateConvert(
                    ShapeUtil::MakeShape(sub_type, {}),
                    first_window_minus_max_pad_low));
          }
          dynamic_slice_offset_on_output[i] =
              state_.b->AddInstruction(HloInstruction::CreateBinary(
                  ShapeUtil::MakeShape(sub_type, {}), HloOpcode::kSubtract,
                  required_first_window, first_window_minus_max_pad_low));
        }
        swd->set_padding_low(max_pad_low);
      } else {
        if ((wd.stride() * per_shard_window_counts[i]) % wd.base_dilation() !=
            0) {
          // General base dilation not yet implemented.
          return std::nullopt;
        }
        // padding_low on all shards should equal the initially assigned
        // swd->padding_low(), i.e., the padding_low() on the original window.
      }
    }
  }

  // Returns the output dynamic slice offset when needed, and std::nullopt
  // otherwise.
  auto get_dynamic_slice_offset_on_output_if_needed =
      [&]() -> std::optional<std::vector<HloInstruction*>> {
    if (absl::c_all_of(
            dynamic_slice_offset_on_output,
            [](HloInstruction* offset) { return offset == nullptr; })) {
      return std::nullopt;
    }
    PrimitiveType output_offset_type = S32;
    for (HloInstruction* offset : dynamic_slice_offset_on_output) {
      if (offset != nullptr && offset->shape().element_type() == S64) {
        output_offset_type = S64;
        break;
      }
    }
    auto zero = state_.b->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::Zero(output_offset_type)));
    for (int64_t i = 0; i < dynamic_slice_offset_on_output.size(); ++i) {
      if (dynamic_slice_offset_on_output[i] == nullptr) {
        dynamic_slice_offset_on_output[i] = zero;
      } else if (dynamic_slice_offset_on_output[i]->shape().element_type() !=
                 output_offset_type) {
        dynamic_slice_offset_on_output[i] =
            state_.b->AddInstruction(HloInstruction::CreateConvert(
                ShapeUtil::MakeShape(output_offset_type, {}),
                dynamic_slice_offset_on_output[i]));
      }
    }
    return dynamic_slice_offset_on_output;
  };

  auto handle_all_windowed_dimensions_are_replicated = [&]() {
    PaddingConfig padding_config;
    auto pad_hlo_shape = padded_shape;
    Window cleared_shard_window = shard_window;
    for (int64_t i = 0; i < base_shape_.dimensions().size(); ++i) {
      auto padding_config_dim = padding_config.add_dimensions();
      padding_config_dim->set_interior_padding(0);
      // Do not pad non-partitioned dimensions or partitioned dimensions that
      // are already sharded in a way that where the windowed sharding matches
      // the sharding we want.
      if (target.dimension(i) == 1 ||
          (can_leave_dimension_partitioned[i] && !sharding().IsReplicated())) {
        // For can_leave_dimension_partitioned[i], we also check sharding() is
        // not replicated, because handle_all_windowed_dimensions_are_replicated
        // is invoked in 2 cases: 1) sharding on this dim is consistent, 2)
        // current sharding is fully replicated. Case 2) still needs resharding.
        padding_config_dim->set_edge_padding_low(0);
        padding_config_dim->set_edge_padding_high(0);
        pad_hlo_shape.set_dimensions(i, hlo_->shape().dimensions(i));
      } else {
        padding_config_dim->set_edge_padding_low(explicit_left_padding[i]);
        padding_config_dim->set_edge_padding_high(padded_shape.dimensions(i) -
                                                  explicit_left_padding[i] -
                                                  base_shape_.dimensions(i));
        // Clear padding in shard_window for this dimension as it is handled
        // here.
        cleared_shard_window.mutable_dimensions(i)->set_padding_low(0);
        cleared_shard_window.mutable_dimensions(i)->set_padding_high(0);
      }
    }
    auto padded_hlo =
        ShapeUtil::Compatible(pad_hlo_shape, base_shape_)
            ? hlo_
            : state_.b->AddInstruction(HloInstruction::CreatePad(
                  pad_hlo_shape, hlo_, pad_value, padding_config));
    for (int64_t i = 0; i < offsets_on_padded_shape.size(); ++i) {
      if (offsets_on_padded_shape[i]->shape().element_type() != offset_type) {
        offsets_on_padded_shape[i] = state_.b->AddInstruction(
            HloInstruction::CreateConvert(ShapeUtil::MakeShape(offset_type, {}),
                                          offsets_on_padded_shape[i]));
      }
    }
    auto sharded_input =
        state_.b->AddInstruction(HloInstruction::CreateDynamicSlice(
            shard_shape, padded_hlo, offsets_on_padded_shape,
            shard_shape.dimensions()));
    return update_cache(WindowedInputShardReturnValue{
        sharded_input, cleared_shard_window,
        get_dynamic_slice_offset_on_output_if_needed()});
  };

  auto sharding_with_windowed_dims_replicated =
      GetShardingReplicatedOnWindowedDimension(target, window);
  // If the current HLO is replicated or all windows dimensions are replicated,
  // pad then slice. If the target sharding and current sharding are not the
  // same then give the halo exchange system a chance to run as it can skip
  // generating a dynamic slice.
  if (sharding().IsReplicated() ||
      (target != sharding() &&
       sharding_with_windowed_dims_replicated == sharding())) {
    return handle_all_windowed_dimensions_are_replicated();
  }
  if (target != sharding() &&
      sharding_with_windowed_dims_replicated != sharding()) {
    return Reshard(target).ReshardAsWindowedInput(
        window, target, pad_value, mask_invalid_region, force_mask_in_compact);
  }
  if (Product(trimmed_target_sharding_tile_shape) == 1) {
    // The trimmed sharding may have just one shard left. We can simply return
    // hlo_ in this case.
    return update_cache(WindowedInputShardReturnValue{
        hlo_, shard_window, get_dynamic_slice_offset_on_output_if_needed()});
  }
  if (target.ReplicateOnLastTileDim()) {
    trimmed_target_sharding_tile_shape.push_back(target.dimensions().back());
  }
  std::optional<HloSharding> trimmed_target;
  const HloSharding* halo_exchange_target = &target;
  if (trimmed_shards) {
    TileAssignment target_device_assignment = target.device_assignment();
    // Remove devices on the right side.
    Array<int64_t> trimmed_devices(trimmed_target_sharding_tile_shape);
    trimmed_devices.Each([&](absl::Span<const int64_t> indices, int64_t* d) {
      std::vector<int64_t> target_indices(indices.begin(), indices.end());
      for (int64_t i = 0; i < base_shape_.dimensions().size(); ++i) {
        const auto& range = trimmed_target_sharding_middle_range[i];
        if (range.first >= 0 && indices[i] >= range.first) {
          target_indices[i] += range.second;
        }
      }
      *d = target_device_assignment(target_indices);
    });
    trimmed_target = target.ReplicateOnLastTileDim()
                         ? HloSharding::PartialTile(trimmed_devices)
                         : HloSharding::Tile(trimmed_devices);
    halo_exchange_target = &*trimmed_target;
  }

  // Halo exchange.
  HloInstruction* visiting_hlo = hlo_;

  if (!dims_needs_pre_masking.empty()) {
    std::vector<int64_t> skipped_dims;
    for (int dim = 0; dim < base_shape_.dimensions().size(); ++dim) {
      if (!absl::c_linear_search(dims_needs_pre_masking, dim)) {
        skipped_dims.push_back(dim);
      }
    }
    visiting_hlo = PadWithValueHlo(pad_value, /*left_padded_dims=*/{},
                                   /*skipped_dims=*/skipped_dims);
  }

  // If we skipped unused data within a shard, we need to slice the input shard.
  if (trimmed_in_shard) {
    std::vector<int64_t> slice_sizes(
        halo_exchange_base_shape.dimensions().size());
    for (int64_t i = 0; i < slice_sizes.size(); ++i) {
      slice_sizes[i] =
          pre_halo_exchange_slice_limits[i] - pre_halo_exchange_slice_starts[i];
    }
    visiting_hlo = state_.b->AddInstruction(HloInstruction::CreateSlice(
        ShapeUtil::MakeShape(halo_exchange_base_shape.element_type(),
                             slice_sizes),
        visiting_hlo,
        /*start_indices=*/pre_halo_exchange_slice_starts,
        /*limit_indices=*/pre_halo_exchange_slice_limits,
        /*strides=*/
        std::vector<int64_t>(halo_exchange_base_shape.dimensions().size(), 1)));
  }

  // TODO(yuanzx): We are concatenating on each sharded dimension one at time,
  // and in the second dimension (and beyond) we create halos by slicing the
  // concat in the previous dimension, which is not optimal. We should generate
  // halos only concating slices, instead of slicing concats.
  for (int dim = 0; dim < base_shape_.dimensions().size(); ++dim) {
    int64_t shard_count = halo_exchange_target->dimension(dim);
    if (shard_count == 1 || can_leave_dimension_partitioned[dim]) {
      continue;
    }
    int64_t input_shard_size =
        CeilOfRatio(halo_exchange_base_shape.dimensions(dim), shard_count);

    // Left halo. The size of the halo is derived by subtracting the first read
    // element offset of the i'th partition from the limit of the (i-1)'th
    // partition.
    MultiplyAddDivideOffsetCalculation shard_limit_of_previous_on_padded(
        input_shard_size, explicit_left_padding[dim], 1);
    OffsetCalculation left_halo_size_functions =
        shard_limit_of_previous_on_padded - start_on_padded_calculations[dim];

    // Right halo.
    MultiplyAddDivideOffsetCalculation shard_start_of_next_on_padded(
        input_shard_size, input_shard_size + explicit_left_padding[dim], 1);
    OffsetCalculation right_halo_size_functions =
        limit_on_padded_calculations[dim] - shard_start_of_next_on_padded;

    auto resharded = ExchangeHaloAndGetValidData(
        visiting_hlo, halo_exchange_base_shape, left_halo_size_functions,
        right_halo_size_functions, explicit_left_padding[dim],
        padded_shape.dimensions(dim), shard_shape.dimensions(dim), dim,
        *halo_exchange_target, offsets_on_padded_shape[dim], pad_value,
        partition_ordinals[dim], state_.collective_ops_creator,
        state_.next_channel_id, state_.b, mask_invalid_region,
        force_mask_in_compact);
    if (!resharded) {
      VLOG(1) << "ReshardAsWindowedInput failed without replicate first: halo "
                 "is beyond the neighbor.";
      // If we are already sharded in such a way that all windowed dimensions
      // are replicated then just handle it with pad + slice.
      if (sharding_with_windowed_dims_replicated == sharding()) {
        return handle_all_windowed_dimensions_are_replicated();
      }
      return Reshard(sharding_with_windowed_dims_replicated)
          .ReshardAsWindowedInput(window, target, pad_value,
                                  mask_invalid_region, force_mask_in_compact);
    }
    visiting_hlo = *resharded;
  }
  return update_cache(WindowedInputShardReturnValue{
      visiting_hlo, shard_window,
      get_dynamic_slice_offset_on_output_if_needed()});
}

PartitionedHlo PartitionedHlo::Replicate() const {
  auto& cache = state_.reshard_cache->per_hlo_cache[hlo()].reshard_cache;
  if (state_.partitioner->options().cache_all_gather) {
    for (auto& entry : cache) {
      if (entry.first.IsReplicated()) {
        return entry.second;
      }
    }
  }
  // Do not use a reference as the HLO's sharding can be temporarily replaced.
  const HloSharding sharding = hlo_->sharding();
  const Shape& shape = hlo_->shape();
  CHECK(!shape.IsTuple() && shape.element_type() != TOKEN);

  if (sharding.IsReplicated()) {
    return *this;
  }
  for (auto& entry : cache) {
    if (entry.first.IsReplicated()) {
      return entry.second;
    }
  }
  auto update_cache = [&](PartitionedHlo resharded) {
    state_.reshard_cache->per_hlo_cache[resharded.hlo()]
        .reshard_cache.insert_or_assign(sharding, *this);
    // Get the cache again as it might be invalidated by the insertion above.
    auto& cache = state_.reshard_cache->per_hlo_cache[hlo()].reshard_cache;
    if (state_.partitioner->options().cache_all_gather) {
      auto [it, _] = cache.insert_or_assign(HloSharding::Replicate(),
                                            std::move(resharded));
      return it->second;
    }
    return resharded;
  };
  // 'Single Device' to 'Repliated'.
  if (sharding.IsReplicatedOrSingleDevice()) {
    return update_cache(Broadcast());
  }

  // 'Tiled' to 'Replicated'.
  std::vector<int64_t> all_dims(shape.dimensions().size());
  absl::c_iota(all_dims, 0);
  HloInstruction* result = ReplicatePartial(all_dims);
  result->set_sharding(HloSharding::Replicate());
  return update_cache(PartitionedHlo(result, base_shape_, state_));
}

HloInstruction* PartitionedHlo::ReplicatePartial(
    absl::Span<const int64_t> dims) const {
  CHECK(!sharding().IsReplicatedOrSingleDevice());
  const Shape& shard_shape = hlo()->shape();
  Shape final_result_shape = shard_shape;
  Shape ag_result_shape = shard_shape;
  std::vector<int64_t> broadcast_dims;
  std::vector<int64_t> dus_ar_dims;
  std::vector<int64_t> ag_dims;
  // Find dimensions that can be replicated with Broadcast() (shard size 1) and
  // others that need all-gather. dus_ar_dims is a generalization of
  // broadcast_dims where the full size is less than half of allgather size, and
  // we will use dus->allreduce on them.
  for (int64_t i : dims) {
    int64_t partitions = sharding().dimension(i);
    if (partitions == 1) {
      continue;
    }
    final_result_shape.set_dimensions(i, base_shape().dimensions(i));
    if (base_shape().dimensions(i) == shard_shape.dimensions(i)) {
      broadcast_dims.push_back(i);
    } else if (base_shape().dimensions(i) <= partitions / 2) {
      dus_ar_dims.push_back(i);
    } else {
      ag_result_shape.set_dimensions(i, base_shape().dimensions(i));
      ag_dims.push_back(i);
    }
  }

  HloInstruction* broadcast = hlo_;
  if (!broadcast_dims.empty()) {
    HloSharding v2_sharding =
        sharding().UseNamedShardingLeaf()
            ? HloSharding::V3ToV2Sharding(sharding().named_sharding())
            : sharding();
    std::vector<int64_t> other_dims;
    for (int64_t i = 0; i < v2_sharding.num_dimensions(); ++i) {
      if (!absl::c_linear_search(broadcast_dims, i)) {
        other_dims.push_back(i);
      }
    }
    HloSharding original_sharding = sharding();
    auto grouped =
        hlo_sharding_util::GroupShardingOnDims(v2_sharding, other_dims);
    std::vector<int64_t> dev_indices(grouped.sharding.num_dimensions(), 0);
    // TODO(b/476984041): Update tile_assignment() use case once GroupedSharding
    // supports HloShardingV3
    hlo_->set_sharding(HloSharding::SingleDevice(
        grouped.sharding.tile_assignment()(dev_indices)));
    auto per_group_partitioner_state = CreatePerGroupPartitioningState(
        state(), grouped.device_groups, state().b);
    auto partial_replicate_hlo =
        PartitionedHlo(hlo_, shard_shape, per_group_partitioner_state)
            .Broadcast();
    hlo_->set_sharding(original_sharding);
    partial_replicate_hlo.hlo()->clear_sharding();
    broadcast = partial_replicate_hlo.hlo();
  }

  if (ag_dims.empty() && dus_ar_dims.empty()) {
    return broadcast;
  }

  HloInstruction* result = state_.partitioner->AllGatherShards(
      state_.b, broadcast, sharding(), state_.next_channel_id, ag_dims,
      state_.collective_ops_creator);
  // We create all-gather instructions, which may contain padding. Add a slice
  // to remove the padding.
  if (!ShapeUtil::Compatible(result->shape(), ag_result_shape)) {
    std::vector<int64_t> start_indices(ag_result_shape.dimensions().size(), 0);
    std::vector<int64_t> strides(ag_result_shape.dimensions().size(), 1);
    result = state_.b->AddInstruction(
        HloInstruction::CreateSlice(ag_result_shape, result, start_indices,
                                    ag_result_shape.dimensions(), strides));
  }

  if (!dus_ar_dims.empty()) {
    const PrimitiveType type = shard_shape.element_type();
    result = BitcastTo(state_.b, result, type == F8E8M0FNU ? U8 : type);
    final_result_shape.set_element_type(result->shape().element_type());
    auto zero = state_.b->AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::Zero(final_result_shape.element_type())));
    std::vector<int64_t> skipped_dims;
    for (int64_t i = 0; i < base_shape().dimensions().size(); ++i) {
      if (!absl::c_linear_search(dus_ar_dims, i)) {
        skipped_dims.push_back(i);
      }
    }
    result->copy_sharding(hlo_);
    result = PartitionedHlo(result, final_result_shape, state_)
                 .PadWithValue(zero, /*left_padded_dims=*/{}, skipped_dims)
                 .hlo();
    auto zero_bcast = state_.b->AddInstruction(
        HloInstruction::CreateBroadcast(final_result_shape, zero, {}));
    auto offsets = MakePartitionOffsets(
        final_result_shape,
        hlo_sharding_util::PartiallyReplicateTiledShardingOnAllDimsExcept(
            sharding(), dus_ar_dims),
        state_.partition_id, state_.b, dus_ar_dims);
    auto dus =
        state_.b->AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
            final_result_shape, zero_bcast, result, offsets));
    ReductionOp reduction_op = ReductionOp::kSum;
    if (sharding().UseNamedShardingLeaf()) {
      reduction_op = sharding().named_sharding().reduction_op();
    }
    CHECK(reduction_op == ReductionOp::kSum);
    HloComputation* reduction =
        MakeBinaryAdd(final_result_shape.element_type(), state_.module);
    result = state_.partitioner->AllReduceAlongShardingDims(
        state_.b, dus, sharding(), state_.next_channel_id, dus_ar_dims,
        state_.collective_ops_creator, reduction);
    result = BitcastTo(state_.b, result, type);
  }
  return result;
}

std::optional<PartitionedHlo>
PartitionedHlo::ReshardToPartialReplicateWithAllGather(
    const HloSharding& target, const std::optional<Literal>& pad_value) const {
  if (!target.HasPartialReplication()) {
    return std::nullopt;
  }
  // Tiled/partial replicate to partial replicate
  // Get the compatible sharding to target with resharding by all reduce.
  auto compatible_sharding =
      PartialReplicateReshardCompatibleSharding(target, sharding());
  if (!compatible_sharding.has_value()) {
    return std::nullopt;
  }

  const auto& temp_sharding = *compatible_sharding;
  auto partitioned_hlo = *this;
  // Use collective permute to adjust device assignment if needed.
  if (CanReshardWithCollectivePermute(sharding(), temp_sharding)) {
    partitioned_hlo =
        partitioned_hlo.ReshardWithCollectivePermute(temp_sharding);
  }

  // Get replicate dims and replicate factor of each dimensions.
  int64_t rank = hlo_->shape().dimensions().size();
  std::vector<int64_t> replicate_dims;
  std::vector<int64_t> replicate_factors;
  for (int64_t dim = 0; dim < rank; dim++) {
    int64_t replicate_factor =
        temp_sharding.dimension(dim) / target.dimension(dim);
    if (replicate_factor > 1) {
      replicate_dims.push_back(dim);
      replicate_factors.push_back(replicate_factor);
    }
  }

  // Do left halo exchange if all-reduce directly will remove useful data
  // from the source.
  auto halo_exchange = TileToPartialReplicateHaloExchange(
      partitioned_hlo.hlo_, base_shape_, temp_sharding, target, replicate_dims,
      partitioned_hlo.state().collective_ops_creator,
      partitioned_hlo.state().next_channel_id,
      partitioned_hlo.state().partition_id, partitioned_hlo.state().b,
      pad_value);
  if (!halo_exchange.has_value()) {
    return std::nullopt;
  }
  auto halo_exchange_hlo = *halo_exchange;
  // Grouped on replicate dimensions.
  auto sharding_grouped = hlo_sharding_util::GroupShardingOnDims(
      temp_sharding, replicate_dims, replicate_factors);
  auto per_group_partitioner_state = CreatePerGroupPartitioningState(
      partitioned_hlo.state(), sharding_grouped.device_groups,
      partitioned_hlo.state().b);
  auto base_shape = MakePartitionedShape(base_shape_, target);
  // It's possible that halo_exchange_hlo == hlo.hlo().
  // Record the sharding of hlo here, and reset it before return.
  auto original_sharding = partitioned_hlo.sharding();
  halo_exchange_hlo->set_sharding(sharding_grouped.sharding);
  auto partial_replicate_hlo = PartitionedHlo(halo_exchange_hlo, base_shape,
                                              per_group_partitioner_state);
  HloInstruction* result =
      partial_replicate_hlo.ReplicatePartial(replicate_dims);
  partitioned_hlo.hlo()->set_sharding(original_sharding);
  result->set_sharding(target);
  return PartitionedHlo(result, base_shape_, partitioned_hlo.state());
}

std::optional<PartitionedHlo>
PartitionedHlo::ReshardFromPartialReplicateWithDynamicSlice(
    const HloSharding& target, const std::optional<Literal>& pad_value) const {
  if (!sharding().HasPartialReplication()) {
    return std::nullopt;
  }

  // Get the temp sharding target from partial replicate to target tile dims.
  // target_compatible_sharding has the same tile_assignment dimensions
  // as the target and can reshard to target by collective permute.
  // target_compatible_sharding could have different device assignment as
  // targe. sharding() can reshard to target_compatible_sharding by
  // dynamic slice.
  auto target_compatible_sharding =
      PartialReplicateReshardCompatibleSharding(sharding(), target);
  // Reshard to target_compatible_sharding by dynamic slice.
  if (!target_compatible_sharding.has_value()) {
    return std::nullopt;
  }
  std::vector<int64_t> expand_tile_dims;
  int64_t rank = hlo_->shape().dimensions().size();
  const auto& temp_target_sharding = *target_compatible_sharding;
  for (int64_t dim = 0; dim < rank; dim++) {
    if (temp_target_sharding.dimension(dim) > sharding().dimension(dim)) {
      expand_tile_dims.push_back(dim);
    }
  }

  // 2. Get the padded_hlo, do right halo exchange if needed.
  auto padded_hlo = PadFromPartialReplicateShape(
      hlo_, base_shape_, sharding(), temp_target_sharding, expand_tile_dims,
      state_.collective_ops_creator, state_.next_channel_id,
      state_.partition_id, state_.b, pad_value);
  if (!padded_hlo.has_value()) {
    return std::nullopt;
  }
  // 3. Slice out the tile from replicate ones.
  auto shard_shape = MakePartitionedShape(base_shape_, temp_target_sharding);
  // Since we are just slicing, we can just use the differences between the new
  // and old offsets in the full shape as the dynamic-slice offsets.
  auto padded_base_shape = shard_shape;
  for (int64_t i = 0; i < padded_base_shape.dimensions().size(); ++i) {
    padded_base_shape.set_dimensions(
        i, padded_base_shape.dimensions(i) * temp_target_sharding.dimension(i));
  }
  const PrimitiveType offset_type =
      (GetOffsetType(padded_base_shape, temp_target_sharding) == S64 ||
       GetOffsetType(padded_base_shape, sharding()) == S64)
          ? S64
          : S32;
  auto offsets =
      MakePartitionOffsets(padded_base_shape, temp_target_sharding,
                           state_.partition_id, state_.b, offset_type);
  auto old_offsets =
      MakePartitionOffsets(padded_base_shape, sharding(), state_.partition_id,
                           state_.b, offset_type);
  for (int64_t i = 0; i < offsets.size(); ++i) {
    offsets[i] = state_.b->AddInstruction(HloInstruction::CreateBinary(
        offsets[i]->shape(), HloOpcode::kSubtract, offsets[i], old_offsets[i]));
  }
  auto slice = state_.b->AddInstruction(HloInstruction::CreateDynamicSlice(
      shard_shape, *padded_hlo, offsets, shard_shape.dimensions()));
  slice->set_sharding(temp_target_sharding);
  auto result = PartitionedHlo(slice, base_shape_, state_);
  // If temp_target_sharding's device assignment is different from target,
  // use collective permute to reshard.
  if (CanReshardWithCollectivePermute(temp_target_sharding, target)) {
    return result.ReshardWithCollectivePermute(target);
  }
  // If device assignment in temp_target_sharding and target are the same,
  // return result directly.
  return result;
}

PartitionedHlo PartitionedHlo::Broadcast() const {
  Shape shape = hlo_->shape();
  const HloSharding& sharding = hlo_->sharding();
  CHECK(sharding.IsSingleDevice());
  CHECK(!shape.IsTuple() && shape.element_type() != TOKEN);
  const PrimitiveType type = shape.element_type();
  auto* src = BitcastTo(state_.b, hlo_, type == F8E8M0FNU ? U8 : type);
  shape.set_element_type(src->shape().element_type());

  auto src_core_id = state_.b->AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR0<uint32_t>(sharding.GetUniqueDevice())));
  Shape bcast_shape = ShapeUtil::ChangeElementType(shape, PRED);
  auto is_src_core = state_.b->AddInstruction(HloInstruction::CreateBroadcast(
      bcast_shape,
      state_.b->AddInstruction(HloInstruction::CreateCompare(
          ShapeUtil::MakeShape(PRED, {}), state_.partition_id, src_core_id,
          ComparisonDirection::kEq)),
      {}));

  auto zero = state_.b->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::Zero(shape.element_type())));
  auto zero_bcast = state_.b->AddInstruction(
      HloInstruction::CreateBroadcast(shape, zero, {}));
  auto operand = state_.b->AddInstruction(HloInstruction::CreateTernary(
      shape, HloOpcode::kSelect, is_src_core, src, zero_bcast));
  HloComputation* reduction =
      MakeBinaryAdd(shape.element_type(), state_.module);

  auto result = state_.collective_ops_creator.create_all_reduce(
      state_.b, operand, reduction, CollectiveDeviceList(), NewChannel());
  result = BitcastTo(state_.b, result, type);
  result->set_sharding(HloSharding::Replicate());
  return PartitionedHlo(result, base_shape_, state_);
}

namespace {

HloSharding GetAllToAllSharding(const HloSharding& source_sharding,
                                absl::Span<const int64_t> source_dims,
                                absl::Span<const int64_t> target_dims) {
  CHECK_EQ(source_dims.size(), target_dims.size());
  if (source_sharding.UseNamedShardingLeaf()) {
    const NamedSharding& old_named_sharding = source_sharding.named_sharding();
    std::vector<NamedSharding::DimensionSharding> new_dim_shardings(
        old_named_sharding.dim_shardings().begin(),
        old_named_sharding.dim_shardings().end());
    for (int64_t i = 0; i < source_dims.size(); ++i) {
      const int64_t source_dim = source_dims[i];
      const int64_t target_dim = target_dims[i];
      CHECK_NE(source_dim, target_dim);
      int64_t target_size = old_named_sharding.dimension(target_dim);
      CHECK_EQ(old_named_sharding.dimension(source_dim) % target_size, 0);

      NamedSharding::DimensionSharding& src_sharding =
          new_dim_shardings[source_dim];
      NamedSharding::DimensionSharding& tgt_sharding =
          new_dim_shardings[target_dim];

      NamedSharding::DimensionSharding to_move = src_sharding;
      std::optional<NamedSharding::DimensionSharding> keep =
          to_move.Slice(old_named_sharding.mesh(), target_size);
      CHECK(keep.has_value());

      src_sharding = *keep;
      tgt_sharding.Append(to_move, old_named_sharding.mesh());
    }
    return HloSharding(NamedSharding(
        old_named_sharding.mesh(), new_dim_shardings,
        old_named_sharding.replicated_axes(),
        old_named_sharding.unreduced_axes(), old_named_sharding.manual_axes(),
        old_named_sharding.metadata(), old_named_sharding.reduction_op()));
  }

  TileAssignment result = source_sharding.tile_assignment();

  for (int64_t i = 0; i < source_dims.size(); ++i) {
    const int64_t source_dim = source_dims[i];
    const int64_t target_dim = target_dims[i];
    CHECK_NE(source_dim, target_dim);
    CHECK_EQ(result.dim(source_dim) % result.dim(target_dim), 0);

    std::vector<int64_t> shape_1_dims;
    shape_1_dims.reserve(result.num_dimensions() + 2);
    int64_t added_source_dim;
    int64_t added_target_dim;
    for (int64_t i = 0; i < result.num_dimensions(); ++i) {
      if (i == source_dim) {
        shape_1_dims.push_back(result.dim(target_dim));
        shape_1_dims.push_back(result.dim(source_dim) / result.dim(target_dim));
        added_source_dim = shape_1_dims.size() - 1;
      } else if (i == target_dim) {
        shape_1_dims.push_back(result.dim(i));
        shape_1_dims.push_back(1);
        added_target_dim = shape_1_dims.size() - 1;
      } else {
        shape_1_dims.push_back(result.dim(i));
      }
    }

    std::vector<int> permutation(shape_1_dims.size());
    absl::c_iota(permutation, 0);
    std::swap(permutation[added_source_dim], permutation[added_target_dim]);
    std::vector<int64_t> shape_2_dims(result.dimensions().begin(),
                                      result.dimensions().end());
    std::swap(shape_2_dims[source_dim], shape_2_dims[target_dim]);
    result = result.Reshape(shape_1_dims)
                 .Transpose(permutation)
                 .Reshape(shape_2_dims);
  }

  return source_sharding.ReplicateOnLastTileDim()
             ? HloSharding::PartialTile(result)
             : HloSharding::Subgroup(result, source_sharding.subgroup_types());
}

}  // namespace

PartitionedHlo PartitionedHlo::ReshardWithAllToAll(
    const HloSharding& target,
    absl::Span<const std::pair<int64_t, int64_t>> source_target_dims,
    bool try_multiple_source_target_dims,
    const std::optional<Literal>& pad_value) const {
  if (target == sharding()) {
    return *this;
  }
  VLOG(5) << "Source: " << sharding().ToString();
  VLOG(5) << "Target: " << target.ToString();
  if (source_target_dims.empty()) {
    // If the device order is different in the target, fix the order with
    // ReshardWithCollectivePermute.
    return ReshardWithCollectivePermute(target);
  }

  if (try_multiple_source_target_dims) {
    return TryMultipleSourceTargetDims(target, source_target_dims, pad_value);
  }

  // Swap one pair of dimensions.
  const int64_t source_dim = source_target_dims[0].first;
  const int64_t target_dim = source_target_dims[0].second;
  VLOG(5) << "Source dim: " << source_dim;
  VLOG(5) << "Target dim: " << target_dim;
  CHECK_NE(source_dim, target_dim);
  const int64_t group_size =
      sharding().dimension(source_dim) / sharding().dimension(target_dim);
  VLOG(5) << "Group size: " << group_size;
  const HloSharding temp_target =
      GetAllToAllSharding(sharding(), {source_dim}, {target_dim});

  PaddingConfig pc;
  for (int64_t i = 0; i < hlo_->shape().dimensions().size(); ++i) {
    auto* pd = pc.add_dimensions();
    pd->set_edge_padding_low(0);
    if (i == target_dim) {
      pd->set_edge_padding_high(
          RoundUpTo(base_shape_.dimensions(i), temp_target.dimension(i)) -
          hlo_->shape().dimensions(i) * sharding().dimension(i));
    } else {
      pd->set_edge_padding_high(0);
    }
    pd->set_interior_padding(0);
  }
  PartitionedHlo p_hlo = *this;
  VLOG(5) << "Before reshard: " << p_hlo.hlo_->ToString();
  HloInstruction* pad_hlo =
      CreatePadValueOrZero(hlo_->shape().element_type(), pad_value, state_.b);
  HloSharding sharding_copy = sharding();
  auto padded_phlo =
      ReshardDataForPad(pad_hlo, pc, p_hlo, sharding_copy, state_.b);
  CHECK(padded_phlo.has_value());
  VLOG(5) << "Resharded: " << padded_phlo->sharded_input->ToString();
  VLOG(5) << "Padded Window: " << padded_phlo->shard_window.DebugString();
  HloInstruction* padded_hlo =
      PadDataFromWindowReshard(*padded_phlo, pad_hlo, state_.b);
  VLOG(5) << "Padded data: " << padded_hlo->ToString();

  // Split along the split dimension (target_dim) of the all-to-all output.
  std::vector<int64_t> target_ata_dims(padded_hlo->shape().dimensions().begin(),
                                       padded_hlo->shape().dimensions().end());
  target_ata_dims.insert(target_ata_dims.begin() + target_dim, group_size);
  target_ata_dims[target_dim + 1] /= group_size;
  auto reshape = state_.b->AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(base_shape_.element_type(), target_ata_dims),
      padded_hlo));
  VLOG(5) << "Target ata shape: " << reshape->shape().ToString();

  HloInstruction* all_to_all = nullptr;
  const bool enable_rgv3 = this->enable_rgv3();
  std::unique_ptr<CollectiveDeviceListBase> groups =
      GetPartitionGroupsAcrossTargetDims(temp_target, {target_dim},
                                         {group_size}, enable_rgv3);
  all_to_all = state_.collective_ops_creator.create_all_to_all(
      state_.b, {reshape}, *groups, (*state_.next_channel_id)++, target_dim);
  CHECK_NE(all_to_all, nullptr);

  // Reorder the split dimension of the reshape to be located in front of the
  // input partition dimension, so the two dimensions can be combined.
  int64_t new_source_dim =
      (target_dim < source_dim) ? source_dim + 1 : source_dim;
  std::vector<int64_t> permutation;
  for (int64_t i = 0; i < all_to_all->shape().dimensions().size(); ++i) {
    if (i == target_dim) {
      continue;
    }
    if (i == new_source_dim) {
      permutation.push_back(target_dim);
    }
    permutation.push_back(i);
  }
  auto transpose = state_.b->AddInstruction(HloInstruction::CreateTranspose(
      ShapeInference::InferTransposeShape(all_to_all->shape(), permutation)
          .value(),
      all_to_all, permutation));

  // Combine the split dimension and the input partition dimension.
  auto new_shape = ShapeInference::InferAllToAllShape(
                       padded_hlo->shape(), target_dim, source_dim, group_size)
                       .value();
  HloInstruction* result = state_.b->AddInstruction(
      HloInstruction::CreateReshape(new_shape, transpose));
  CHECK_EQ(result->shape().dimensions().size(),
           base_shape_.dimensions().size());
  result->set_sharding(temp_target);

  auto padded_source_base_shape = base_shape_;
  auto current_source_base_padded_shape = base_shape_;
  padded_source_base_shape.set_dimensions(
      source_dim, RoundUpTo(base_shape_.dimensions(source_dim),
                            temp_target.dimension(source_dim)));
  current_source_base_padded_shape.set_dimensions(
      source_dim,
      hlo_->shape().dimensions(source_dim) * sharding().dimension(source_dim));

  VLOG(5) << "Original sharded shape: " << hlo_->shape();
  VLOG(5) << "Base shape: " << base_shape_.ToString();
  VLOG(5) << "Padded source base shape: "
          << padded_source_base_shape.ToString();
  VLOG(5) << "Current source padded shape: "
          << current_source_base_padded_shape.ToString();

  std::vector<int64_t> strides(result->shape().dimensions().size(), 1);
  std::vector<int64_t> starts(result->shape().dimensions().size(), 0);
  auto sliced_phlo = ReshardDataForSlicing(
      strides, starts, padded_source_base_shape.dimensions(),
      PartitionedHlo(result, current_source_base_padded_shape, state_),
      temp_target, state_.b);
  CHECK(sliced_phlo.has_value());
  result = SliceDataFromWindowReshard(*sliced_phlo, strides, base_shape_,
                                      temp_target, state_.b);
  result->set_sharding(temp_target);
  return PartitionedHlo(result, base_shape_, state_)
      .ReshardWithAllToAll(
          target, source_target_dims.last(source_target_dims.size() - 1),
          /*try_multiple_source_target_dims=*/true, pad_value);
}

PartitionedHlo PartitionedHlo::TryMultipleSourceTargetDims(
    const HloSharding& target,
    absl::Span<const std::pair<int64_t, int64_t>> source_target_dims,
    const std::optional<Literal>& pad_value) const {
  std::vector<int64_t> eligible_source_dims;
  std::vector<int64_t> eligible_target_dims;
  std::vector<int64_t> group_sizes;
  std::vector<std::pair<int64_t, int64_t>> ineligible_source_target_dims;
  absl::flat_hash_set<int64_t> seen_dims;

  std::vector<std::pair<int64_t, int64_t>> sorted_pairs_by_target_dim(
      source_target_dims.begin(), source_target_dims.end());
  absl::c_stable_sort(
      sorted_pairs_by_target_dim,
      [](const std::pair<int64_t, int64_t>& a,
         const std::pair<int64_t, int64_t>& b) { return a.second < b.second; });
  for (const auto& [source_dim, target_dim] : sorted_pairs_by_target_dim) {
    CHECK_NE(source_dim, target_dim);
    bool dims_already_seen =
        seen_dims.contains(source_dim) || seen_dims.contains(target_dim);
    bool source_dim_divisible =
        base_shape_.dimensions(source_dim) % sharding().dimension(source_dim) ==
        0;
    bool target_dim_divisible =
        base_shape_.dimensions(target_dim) % target.dimension(target_dim) == 0;
    if (!dims_already_seen && source_dim_divisible && target_dim_divisible) {
      eligible_source_dims.push_back(source_dim);
      eligible_target_dims.push_back(target_dim);
      group_sizes.push_back(sharding().dimension(source_dim) /
                            sharding().dimension(target_dim));
      seen_dims.insert(source_dim);
      seen_dims.insert(target_dim);
    } else {
      ineligible_source_target_dims.push_back({source_dim, target_dim});
    }
  }

  const int64_t num_eligible_dims = eligible_source_dims.size();
  if (num_eligible_dims < 2) {
    return ReshardWithAllToAll(target, source_target_dims,
                               /*try_multiple_source_target_dims=*/false,
                               pad_value);
  }

  // We go through 3 steps with the following example:
  // base shape: (32,32,32,32)
  // old sharding: [1,4,2,1], local shape (32,8,16,32)
  // new sharding: [2,1,1,4], local shape (16,32,32,8)
  // source_target_dims sorted by target_dims: {{2, 0}, {1, 3}}

  // Step 1. Merge sharding axes to a single dimension
  // 1. reshape_0 (32,8,16,32) -> shape_0 (2,16,8,16,4,8)
  // 2. transpose_0 (2,16,8,16,4,8) -> (2,4,16,8,16,8) with permutation_0
  // (0,4,1,2,3,5)
  // 3. reshape_1 (2,4,16,8,16,8) -> (8,16,8,16,8)
  std::vector<int64_t> shape_0_dims;
  shape_0_dims.reserve(hlo_->shape().dimensions().size() + num_eligible_dims);
  std::vector<int64_t> permutation_0;
  for (int64_t i = 0; i < hlo_->shape().dimensions().size(); ++i) {
    auto it = absl::c_find(eligible_target_dims, i);
    if (it != eligible_target_dims.end()) {
      int64_t group_size =
          group_sizes[std::distance(eligible_target_dims.begin(), it)];
      permutation_0.push_back(shape_0_dims.size());
      shape_0_dims.push_back(group_size);
      shape_0_dims.push_back(hlo_->shape().dimensions(i) / group_size);
    } else {
      shape_0_dims.push_back(hlo_->shape().dimensions(i));
    }
  }
  HloInstruction* reshape_0 =
      state_.b->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(base_shape_.element_type(), shape_0_dims),
          hlo_));

  for (int64_t i = 0; i < shape_0_dims.size(); ++i) {
    if (!absl::c_linear_search(permutation_0, i)) {
      permutation_0.push_back(i);
    }
  }
  HloInstruction* transpose_0 =
      state_.b->AddInstruction(HloInstruction::CreateTranspose(
          ShapeInference::InferTransposeShape(reshape_0->shape(), permutation_0)
              .value(),
          reshape_0, permutation_0));

  absl::Span<const int64_t> transpose_shape_dims =
      transpose_0->shape().dimensions();
  std::vector<int64_t> shape_1_dims;
  shape_1_dims.reserve(1 + base_shape_.dimensions().size());
  shape_1_dims.push_back(
      std::accumulate(transpose_shape_dims.begin(),
                      transpose_shape_dims.begin() + num_eligible_dims, 1,
                      std::multiplies<int64_t>()));
  std::copy(transpose_shape_dims.begin() + num_eligible_dims,
            transpose_shape_dims.end(), std::back_inserter(shape_1_dims));
  HloInstruction* reshape_1 =
      state_.b->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(base_shape_.element_type(), shape_1_dims),
          transpose_0));

  // // Step 2. Apply the all-to-all
  // all-to-all on (8,16,8,16,8) with split_dimension = 0
  const HloSharding temp_target = GetAllToAllSharding(
      sharding(), eligible_source_dims, eligible_target_dims);

  HloInstruction* all_to_all = nullptr;
  const bool enable_rgv3 = this->enable_rgv3();
  std::unique_ptr<CollectiveDeviceListBase> groups =
      GetPartitionGroupsAcrossTargetDims(temp_target, eligible_target_dims,
                                         group_sizes, enable_rgv3);
  all_to_all = state_.collective_ops_creator.create_all_to_all(
      state_.b, {reshape_1}, *groups, (*state_.next_channel_id)++, 0);

  // Step 3. Split sharding axes to multiple dimensions
  // 1. reshape_2 (8,16,8,16,8) -> (2,4,16,8,16,8)
  // 2. transpose_1 (2,4,16,8,16,8) -> (16,4,8,2,16,8) with permutation_1
  // (2,1,3,0,4,5)
  // 3. reshape_3 (16,4,8,2,16,8) -> shape_3 (16,32,32,8)
  HloInstruction* reshape_2 = state_.b->AddInstruction(
      HloInstruction::CreateReshape(transpose_0->shape(), all_to_all));

  std::vector<int64_t> permutation_1(base_shape_.dimensions().size());
  absl::c_iota(permutation_1, num_eligible_dims);
  for (int64_t i = 0; i < num_eligible_dims; ++i) {
    auto it = absl::c_find(permutation_1,
                           eligible_source_dims[i] + num_eligible_dims);
    CHECK(it != permutation_1.end());
    permutation_1.insert(it, i);
  }
  HloInstruction* transpose_1 =
      state_.b->AddInstruction(HloInstruction::CreateTranspose(
          ShapeInference::InferTransposeShape(reshape_2->shape(), permutation_1)
              .value(),
          reshape_2, permutation_1));

  std::vector<int64_t> shape_3_dims;
  shape_3_dims.reserve(base_shape_.dimensions().size());
  for (int64_t i = 0; i < permutation_1.size(); ++i) {
    if (permutation_1[i] < num_eligible_dims) {
      shape_3_dims.push_back(transpose_1->shape().dimensions(i) *
                             transpose_1->shape().dimensions(i + 1));
      i++;
    } else {
      shape_3_dims.push_back(transpose_1->shape().dimensions(i));
    }
  }
  HloInstruction* reshape_3 =
      state_.b->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(base_shape_.element_type(), shape_3_dims),
          transpose_1));
  reshape_3->set_sharding(temp_target);

  return PartitionedHlo(reshape_3, base_shape_, state_)
      .ReshardWithAllToAll(target, ineligible_source_target_dims,
                           /*try_multiple_source_target_dims=*/false,
                           pad_value);
}

namespace {

std::tuple<HloSharding, HloSharding, int64_t> CreateSplitShardingTuple(
    const HloSharding& source, const HloSharding& target, int64_t dim,
    int64_t new_dim_size) {
  HloSharding split_source =
      hlo_sharding_util::SplitShardingDimension(source, dim, new_dim_size);
  HloSharding split_target =
      hlo_sharding_util::SplitShardingDimension(target, dim, new_dim_size);
  return {std::move(split_source), std::move(split_target), dim};
}

// Matching the following patterns, where X and Y cannot be 1.
// 1. [..,X,..,Y,..] <-> [..,X*Y,..,1,..]
// 2. [..,Y,..,X,..] <-> [..,1,..,X*Y,..]
// 3. [..,X*Y,..] -> [..,X,..], Y can be in any other dimension in the result.
// Output tuple:
// - HloSharding: Split source sharding with the new dimension added.
// - HloSharding: Split target sharding with the new dimension added.
// - int64_t: The index of X.
std::optional<std::tuple<HloSharding, HloSharding, int64_t>>
PatternMatchMergeOrSplitSharding(const Shape& base_shape,
                                 const HloSharding& source,
                                 const HloSharding& target) {
  if (!source.IsTiled() || !target.IsTiled()) {
    return std::nullopt;
  }
  if (source.TiledDataRank() != target.TiledDataRank()) {
    return std::nullopt;
  }
  if (source.HasPartialReplication() ^ target.HasPartialReplication()) {
    return std::nullopt;
  }
  if (source.HasPartialReplication()) {
    if (source.ReplicationFactor() != target.ReplicationFactor()) {
      return std::nullopt;
    }
  }

  // Collect dimension indices with different tile assignment sizes.
  // 1. diff_index_1: one of the source/target tile_assignment dimension is 1.
  // 2. diff_index_2: two tile assignment dimensions are not 1.
  std::vector<int64_t> diff_index_1;
  std::vector<int64_t> diff_index_2;
  for (int64_t i = 0; i < target.TiledDataRank(); ++i) {
    int64_t si = source.dimension(i);
    int64_t ti = target.dimension(i);
    if (si == ti) {
      continue;
    }
    auto [min, max] = std::minmax(si, ti);
    if (min == 1) {
      diff_index_1.push_back(i);
      continue;
    }
    if (max % min != 0) {
      continue;
    }
    if (CeilOfRatio(base_shape.dimensions(i), min) * min % max != 0) {
      continue;
    }
    diff_index_2.push_back(i);
  }

  for (int64_t i : diff_index_2) {
    for (int64_t j : diff_index_1) {
      if (source.dimension(i) * source.dimension(j) !=
          target.dimension(i) * target.dimension(j)) {
        continue;
      }
      int64_t new_dim_size = std::min(source.dimension(i), target.dimension(i));
      return CreateSplitShardingTuple(source, target, i, new_dim_size);
    }
  }

  // Iterate each index in diff_index_2.
  for (int64_t i : diff_index_2) {
    if (source.dimension(i) > target.dimension(i)) {
      return CreateSplitShardingTuple(source, target, i, target.dimension(i));
    }
  }

  return std::nullopt;
}

// Match patterns like [..,X,..,Z,..,Y,..] -> [..,Y,..,Z,..,X]
// last_tile_dim_replicate, where X gets replicated and Y also changes
// position. We try to perform the replication, so we can match some other
// targets instead.
std::optional<HloSharding> PatternMatchPartiallyReplicateDim(
    const HloSharding& source, const HloSharding& target) {
  if (!target.HasPartialReplication()) {
    return std::nullopt;
  }

  const int64_t target_replicated_size = target.ReplicationFactor();
  const int64_t source_replicated_size = source.ReplicationFactor();

  for (int i = 0; i < source.TiledDataRank(); ++i) {
    if (source.dimension(i) == 1 ||
        source.dimension(i) * source_replicated_size !=
            target_replicated_size) {
      continue;
    }

    return hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(source,
                                                                    {i});
  }
  return std::nullopt;
}

// Helper to split a PartitionedHlo over a specific dimension.
PartitionedHlo SplitReshapeHelper(const PartitionedHlo& to_reshape,
                                  int64_t dim_to_split, int64_t dim_size,
                                  const HloSharding& target_sharding) {
  Shape original_shape = to_reshape.hlo()->shape();
  std::vector<int64_t> shape_dim(original_shape.dimensions().begin(),
                                 original_shape.dimensions().end());
  shape_dim.insert(shape_dim.begin() + dim_to_split + 1, dim_size);
  shape_dim[dim_to_split] /= dim_size;
  std::vector<int64_t> base_shape_dim(
      to_reshape.base_shape().dimensions().begin(),
      to_reshape.base_shape().dimensions().end());
  base_shape_dim.insert(base_shape_dim.begin() + dim_to_split + 1,
                        dim_size * target_sharding.dimension(dim_to_split + 1));
  base_shape_dim[dim_to_split] /=
      dim_size * target_sharding.dimension(dim_to_split + 1);
  Shape shape = ShapeUtil::MakeShape(original_shape.element_type(), shape_dim);
  HloInstruction* reshaped_instr = to_reshape.state().b->AddInstruction(
      HloInstruction::CreateReshape(shape, to_reshape.hlo()));
  reshaped_instr->set_sharding(target_sharding);
  return PartitionedHlo{
      reshaped_instr,
      ShapeUtil::MakeShape(to_reshape.base_shape().element_type(),
                           base_shape_dim),
      to_reshape.state()};
}
// Merge a PartitionedHlo over a specific dimension.
PartitionedHlo MergeReshapeHelper(const PartitionedHlo& to_reshape,
                                  int64_t dim_to_merge,
                                  const HloSharding& target_sharding) {
  Shape original_shape = to_reshape.hlo()->shape();
  std::vector<int64_t> shape_dim(original_shape.dimensions().begin(),
                                 original_shape.dimensions().end());
  shape_dim[dim_to_merge] *= shape_dim[dim_to_merge + 1];
  shape_dim.erase(shape_dim.begin() + dim_to_merge + 1);
  std::vector<int64_t> base_shape_dim(
      to_reshape.base_shape().dimensions().begin(),
      to_reshape.base_shape().dimensions().end());
  base_shape_dim[dim_to_merge] *= base_shape_dim[dim_to_merge + 1];
  base_shape_dim.erase(base_shape_dim.begin() + dim_to_merge + 1);
  Shape shape = ShapeUtil::MakeShape(original_shape.element_type(), shape_dim);
  HloInstruction* reshaped_instr = to_reshape.state().b->AddInstruction(
      HloInstruction::CreateReshape(shape, to_reshape.hlo()));
  reshaped_instr->set_sharding(target_sharding);
  return PartitionedHlo(
      reshaped_instr,
      ShapeUtil::MakeShape(original_shape.element_type(), base_shape_dim),
      to_reshape.state());
}

}  // namespace

std::optional<PartitionedHlo> PartitionedHlo::TryComplexReshardHandling(
    const HloSharding& target, const std::optional<Literal>& pad_value) const {
  HloSharding source_sharding =
      sharding().UseNamedShardingLeaf() && !target.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(sharding().named_sharding())
          : sharding();
  HloSharding target_sharding =
      target.UseNamedShardingLeaf() && !sharding().UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(target.named_sharding())
          : target;

  VLOG(5) << "Trying to split complicated reshard: "
          << source_sharding.ToString() << " to " << target_sharding.ToString();
  const bool is_source_partially_replicated =
      source_sharding.HasPartialReplication();
  const bool is_target_partially_replicated =
      target_sharding.HasPartialReplication();
  if (auto reshape = PatternMatchMergeOrSplitSharding(
          this->base_shape(), source_sharding, target_sharding)) {
    auto& [before_sharding, new_reshaped_sharding, source_dim] = *reshape;
    PartitionedHlo reshaped = SplitReshapeHelper(
        *this, source_dim, this->hlo()->shape().dimensions(source_dim),
        before_sharding);
    auto reshard =
        reshaped.ReshardNoCache(new_reshaped_sharding, ClonePadValue(pad_value),
                                /*allow_full_replication=*/false);
    if (reshard.sharding() != new_reshaped_sharding) {
      return std::nullopt;
    }
    auto reshaped_sharding = hlo_sharding_util::MergeShardingDimension(
        reshard.sharding(), source_dim);
    reshaped = MergeReshapeHelper(reshard, source_dim, reshaped_sharding);
    if (reshaped.sharding() != target_sharding) {
      reshaped =
          reshaped.ReshardNoCache(target_sharding, ClonePadValue(pad_value),
                                  /*allow_full_replication=*/false);
      if (reshaped.sharding() != target_sharding) {
        return std::nullopt;
      }
    }

    // SplitReshapeHelper and MergeReshapeHelper may change the base shape. We
    // need to recover it.
    reshaped.set_base_shape(base_shape());
    return reshaped;
  }
  if (auto intermediate_target =
          PatternMatchPartiallyReplicateDim(source_sharding, target_sharding)) {
    VLOG(5) << "Matched \"pattern_match_partially_replicate_dim()\": "
            << intermediate_target->ToString();
    auto intermediate_reshard =
        ReshardNoCache(*intermediate_target, ClonePadValue(pad_value));
    auto final_reshard = intermediate_reshard.ReshardNoCache(
        target_sharding, ClonePadValue(pad_value),
        /*allow_full_replication=*/false);
    if (final_reshard.sharding() != target_sharding) {
      return std::nullopt;
    }
    return final_reshard;
  }
  if (is_source_partially_replicated && !is_target_partially_replicated) {
    const int64_t partial_repl_amount = source_sharding.ReplicationFactor();
    int64_t first_different_dimension = -1;
    // Find a dimension that is unsharded in source but sharded in target,
    // where the replication factor divides the target sharding multiplier.
    // This dimension will absorb the replicated axes.
    for (int64_t i = 0; i < target_sharding.num_dimensions(); ++i) {
      if (target_sharding.dimension(i) != source_sharding.dimension(i) &&
          source_sharding.dimension(i) == 1 &&
          target_sharding.dimension(i) % partial_repl_amount == 0) {
        first_different_dimension = i;
        break;
      }
    }
    if (first_different_dimension == -1) {
      return std::nullopt;
    }

    if (source_sharding.UseNamedShardingLeaf() &&
        target_sharding.UseNamedShardingLeaf()) {
      const NamedSharding& ns = source_sharding.named_sharding();
      VLOG(5)
          << "Matched partially replicated to non partially replicated for V3: "
          << source_sharding.ToString();

      std::vector<AxisRef> all_replicated_axes(ns.replicated_axes().begin(),
                                               ns.replicated_axes().end());
      std::vector<AxisRef> implicit = ns.GetImplicitlyReplicatedAxes();
      all_replicated_axes.insert(all_replicated_axes.end(), implicit.begin(),
                                 implicit.end());
      SortAndMergeAxes(all_replicated_axes, ns.mesh());

      // Create an intermediate sharding by moving all replicated axes to the
      // chosen dimension sharding.
      std::vector<NamedSharding::DimensionSharding> new_dim_shardings(
          ns.dim_shardings().begin(), ns.dim_shardings().end());
      new_dim_shardings[first_different_dimension] =
          NamedSharding::DimensionSharding(
              all_replicated_axes,
              ns.dim_sharding(first_different_dimension).is_closed());

      NamedSharding intermediate_named(
          ns.mesh(), new_dim_shardings, /*replicated_axes=*/{},
          ns.unreduced_axes(), ns.manual_axes(), ns.metadata());
      HloSharding intermediate_sharding = HloSharding(intermediate_named);

      PartitionedHlo intermediate_reshard =
          ReshardNoCache(intermediate_sharding, ClonePadValue(pad_value));
      auto reshard = intermediate_reshard.ReshardNoCache(
          target_sharding, ClonePadValue(pad_value),
          /*allow_full_replication=*/false);
      if (reshard.sharding() != target_sharding) {
        return std::nullopt;
      }
      return reshard;
    }
    const int64_t replication_dim = source_sharding.SubgroupReplicationDim();
    VLOG(5) << "Matched partially replicated to non partially replicated: "
            << source_sharding.ToString();
    std::vector<int64_t> transpose_dims(source_sharding.num_dimensions(), 0);
    absl::c_iota(transpose_dims, 0);
    std::swap(transpose_dims[first_different_dimension],
              transpose_dims[replication_dim]);
    auto intermediate_sharding =
        hlo_sharding_util::TransposeSharding(source_sharding, transpose_dims);
    auto intermediate_reshard =
        ReshardNoCache(intermediate_sharding, ClonePadValue(pad_value));
    auto reshard = intermediate_reshard.ReshardNoCache(
        target_sharding, ClonePadValue(pad_value),
        /*allow_full_replication=*/false);
    if (reshard.sharding() != target_sharding) {
      return std::nullopt;
    }
    return reshard;
  }
  return std::nullopt;
}

std::optional<PartitionedHlo>
PartitionedHlo::ReshardPartialReplicateWithAllToAll(
    const HloSharding& target, const std::optional<Literal>& pad_value) const {
  // TODO(b/485512834): We can probably support named sharding here, but it
  // requires some thought about how the last tile dimension extraction can
  // be reflected in the new representation.
  HloSharding source_sharding =
      sharding().UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(sharding().named_sharding())
          : sharding();
  HloSharding target_sharding =
      target.UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(target.named_sharding())
          : target;

  bool source_is_partial_replicate = source_sharding.ReplicateOnLastTileDim();
  const auto& partial_replicate_sharding =
      source_is_partial_replicate ? source_sharding : target_sharding;
  // If neither the source nor the target is partial replicate, return null.
  if (!partial_replicate_sharding.ReplicateOnLastTileDim()) {
    return std::nullopt;
  }
  const auto& tile_sharding =
      source_is_partial_replicate ? target_sharding : source_sharding;
  // If both source and target are partial replicate, should be supported in
  // Reshard with AllToAll already.
  if (tile_sharding.ReplicateOnLastTileDim() ||
      tile_sharding.IsReplicatedOrSingleDevice()) {
    return std::nullopt;
  }

  // Only support resharding from sharding={devices=[2,3]0,1,2,3,4,5}
  // to sharding={devices=[1,2,3]0,1,2,3,4,5 last_tile_dim_replicate}, where
  // the last tile dim will be replicate first before all-to-all.
  // Or resharding from
  // sharding={devices=[1,2,3]0,1,2,3,4,5 last_tile_dim_replicate}
  // to sharding={devices=[2,3]0,1,2,3,4,5}, where
  // the last tile dim will be sharded after all-to-all.
  const int num_replicas = partial_replicate_sharding.dimensions().back();
  if (((tile_sharding.num_dimensions() + 1) !=
       partial_replicate_sharding.num_dimensions()) ||
      (partial_replicate_sharding.dimension(0) != 1)) {
    return std::nullopt;
  }
  int to_replicate_dim = -1;
  for (int i = tile_sharding.num_dimensions() - 1; i >= 0; --i) {
    if (tile_sharding.dimension(i) > 1 && (to_replicate_dim == -1)) {
      if (tile_sharding.dimension(i) != num_replicas) {
        return std::nullopt;
      }
      to_replicate_dim = i;
    }

    if (tile_sharding.dimension(i) !=
        partial_replicate_sharding.dimension(i + 1)) {
      return std::nullopt;
    }
  }

  if (to_replicate_dim == -1) {
    return std::nullopt;
  }

  // Check if core assignments for source and the target are the same.
  auto reshape_tile_assignment =
      partial_replicate_sharding.tile_assignment().Reshape(
          tile_sharding.dimensions());
  if (reshape_tile_assignment != tile_sharding.tile_assignment()) {
    return std::nullopt;
  }

  std::vector<int64_t> tmp_sharding_dimensions(
      tile_sharding.dimensions().begin(), tile_sharding.dimensions().end());
  tmp_sharding_dimensions[to_replicate_dim] = 1;
  tmp_sharding_dimensions.push_back(num_replicas);
  auto tmp_tile_assignment =
      tile_sharding.tile_assignment().Reshape(tmp_sharding_dimensions);
  auto tmp_partial_replicate_sharding =
      HloSharding::PartialTile(tmp_tile_assignment);

  if (source_is_partial_replicate) {
    if (auto src_tgt_dims = GetReshardAllToAllSourceTargetDims(
            source_sharding, tmp_partial_replicate_sharding)) {
      auto partitioned_hlo = ReshardWithAllToAll(
          tmp_partial_replicate_sharding, *src_tgt_dims,
          /*try_multiple_source_target_dims=*/true, pad_value);
      return partitioned_hlo.ReshardNoCache(target_sharding,
                                            ClonePadValue(pad_value));
    }
  } else {
    auto partitioned_hlo = ReshardNoCache(tmp_partial_replicate_sharding,
                                          ClonePadValue(pad_value));

    if (auto src_tgt_dims = GetReshardAllToAllSourceTargetDims(
            partitioned_hlo.sharding(), target_sharding)) {
      return partitioned_hlo.ReshardWithAllToAll(
          target_sharding, *src_tgt_dims,
          /*try_multiple_source_target_dims=*/true, pad_value);
    }
  }

  return std::nullopt;
}

PartitionedHlo PartitionedHlo::ReshardWithCollectivePermute(
    const HloSharding& target) const {
  CHECK(CanReshardWithCollectivePermute(sharding(), target))
      << sharding().ToString() << " to " << target.ToString();
  if (auto broadcast_dims = state_.b->BroadcastDimsForCreatedHlo(hlo())) {
    if (!(*broadcast_dims)->empty()) {
      // If hlo() has broadcast dims, check if data is already the same between
      // source/destination pairs.
      std::vector<int64_t> broadcast_dims_vector;
      for (int64_t i = 0; i < hlo()->shape().dimensions().size(); ++i) {
        if ((*broadcast_dims)->contains(i)) {
          broadcast_dims_vector.push_back(i);
        }
      }
      if (hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
              sharding(), broadcast_dims_vector) ==
          hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
              target, broadcast_dims_vector)) {
        auto copy = state_.b->AddInstruction(HloInstruction::CreateUnary(
            hlo()->shape(), HloOpcode::kCopy, hlo()));
        copy->set_sharding(target);
        return PartitionedHlo(copy, base_shape_, state_);
      }
    }
  }

  TileAssignment target_device_assignment = target.device_assignment();
  std::vector<std::pair<int64_t, int64_t>> src_dst_pairs;
  sharding().EachTile(
      [&](absl::Span<const int64_t> indices, int64_t src_device) {
        int64_t dst_device = target_device_assignment(indices);
        src_dst_pairs.emplace_back(src_device, dst_device);
      });
  auto cp = state_.collective_ops_creator.create_collective_permute(
      state_.b, hlo(), src_dst_pairs, (*state_.next_channel_id)++);
  cp->set_sharding(target);
  return PartitionedHlo(cp, base_shape_, state_);
}

SpmdPartitioningVisitor::SpmdPartitioningVisitor(
    HloComputation* computation, int64_t num_partitions, int64_t num_replicas,
    const SPMDCollectiveOpsCreator& collective_ops_creator,
    int64_t* next_channel_id, SpmdLogger* logger,
    SpmdPartitionerOptions options, SpmdPartitioner* partitioner,
    const CallGraph& call_graph)
    : changed_(false),
      module_(computation->parent()),
      num_partitions_(num_partitions),
      num_replicas_(num_replicas),
      collective_ops_creator_(collective_ops_creator),
      next_channel_id_(next_channel_id),
      b_(SpmdBuilder(absl::StrCat(computation->name(), "_spmd"),
                     /*hlo=*/nullptr)),
      partition_id_(collective_ops_creator_.create_partition_id(&b_)),
      logger_(logger),
      options_(std::move(options)),
      partitioner_(partitioner),
      call_graph_(call_graph) {}

SpmdPartitioningVisitor::SpmdPartitioningVisitor(
    const SpmdPartitioningVisitor& src)
    : changed_(src.changed_),
      module_(src.module_),
      num_partitions_(src.num_partitions_),
      num_replicas_(src.num_replicas_),
      collective_ops_creator_(src.collective_ops_creator_),
      next_channel_id_(src.next_channel_id_),
      b_(absl::StrCat(module_->entry_computation()->name(), "_spmd"),
         /*hlo=*/nullptr),
      partition_id_(collective_ops_creator_.create_partition_id(&b_)),
      logger_(src.logger_),
      options_(src.options_),
      partitioner_(src.partitioner_),
      call_graph_(src.call_graph_) {}

std::unique_ptr<SpmdPartitioningVisitor> SpmdPartitioningVisitor::Clone()
    const {
  return std::make_unique<SpmdPartitioningVisitor>(*this);
}

SPMDCollectiveOpsCreator::~SPMDCollectiveOpsCreator() = default;
SPMDCollectiveOpsCreator& SPMDCollectiveOpsCreator::operator=(
    const SPMDCollectiveOpsCreator&) = default;

PartitionedHlo::PartitioningState::PartitioningState() = default;
PartitionedHlo::PartitioningState::~PartitioningState() = default;
PartitionedHlo::PartitioningState::PartitioningState(const PartitioningState&) =
    default;
PartitionedHlo::PartitioningState::PartitioningState(
    PartitioningState&& other) noexcept
    : b(other.b),
      module(other.module),
      num_replicas(other.num_replicas),
      partition_id(other.partition_id),
      collective_ops_creator{
          std::move(other.collective_ops_creator.create_partition_id),
          std::move(other.collective_ops_creator.create_all_reduce),
          std::move(other.collective_ops_creator.create_collective_permute),
          std::move(other.collective_ops_creator.create_all_to_all),
          std::move(other.collective_ops_creator.create_all_gather)},
      next_channel_id(other.next_channel_id),
      reshard_cache(other.reshard_cache),
      partitioner(other.partitioner) {}
PartitionedHlo::PartitioningState& PartitionedHlo::PartitioningState::operator=(
    const PartitioningState&) = default;
PartitionedHlo::PartitioningState& PartitionedHlo::PartitioningState::operator=(
    PartitioningState&& other) noexcept {
  b = other.b;
  module = other.module;
  num_replicas = other.num_replicas;
  partition_id = other.partition_id;
  collective_ops_creator.create_partition_id =
      std::move(other.collective_ops_creator.create_partition_id);
  collective_ops_creator.create_all_reduce =
      std::move(other.collective_ops_creator.create_all_reduce);
  collective_ops_creator.create_collective_permute =
      std::move(other.collective_ops_creator.create_collective_permute);
  collective_ops_creator.create_all_to_all =
      std::move(other.collective_ops_creator.create_all_to_all);
  collective_ops_creator.create_all_gather =
      std::move(other.collective_ops_creator.create_all_gather);
  next_channel_id = other.next_channel_id;
  reshard_cache = other.reshard_cache;
  partitioner = other.partitioner;
  return *this;
}

PartitionedHlo::PartitionedHlo(HloInstruction* hlo, Shape base_shape,
                               PartitioningState state)
    : hlo_(hlo), base_shape_(std::move(base_shape)), state_(std::move(state)) {}
PartitionedHlo::~PartitionedHlo() = default;
PartitionedHlo::PartitionedHlo(PartitionedHlo&& other) noexcept = default;
PartitionedHlo::PartitionedHlo(const PartitionedHlo& other) = default;
PartitionedHlo& PartitionedHlo::operator=(PartitionedHlo&& other) noexcept =
    default;
PartitionedHlo& PartitionedHlo::operator=(const PartitionedHlo& other) =
    default;

PartitionedHlo PartitionedHlo::CloneWithNewHlo(HloInstruction* hlo) const {
  PartitionedHlo new_phlo = *this;
  new_phlo.hlo_ = hlo;
  if (!hlo->has_sharding() && hlo_->has_sharding()) {
    hlo->copy_sharding(hlo_);
  }
  return new_phlo;
}

PartitionedHlo::PartitioningState
SpmdPartitioningVisitor::MakePartitioningState() {
  PartitionedHlo::PartitioningState state;
  state.b = &b_;
  state.module = module_;
  state.num_replicas = num_replicas_;
  state.next_channel_id = next_channel_id_;
  state.reshard_cache = &reshard_cache_;
  state.partitioner = partitioner_;
  if (device_groups_.has_value()) {
    // Use the original collective creator and partition_id to call
    // CreatePerGroupPartitioningState(). Current collective_ops_creator_ and
    // partition_id_ have been rewritten to be subgrouped.
    state.collective_ops_creator = *visiting_collective_ops_creator_;
    state.partition_id = *visiting_partition_id_;
    return CreatePerGroupPartitioningState(state, *device_groups_, &b_);
  }
  state.collective_ops_creator = collective_ops_creator_;
  state.partition_id = partition_id_;
  return state;
}

std::unique_ptr<CollectiveDeviceListBase>
SpmdPartitioningVisitor::CreateReplicaGroups(
    std::vector<std::vector<int64_t>>& groups) {
  std::vector<ReplicaGroup> device_groups;
  device_groups.reserve(groups.size() * num_replicas_);
  for (int64_t i = 0; i < num_replicas_; ++i) {
    for (const auto& group : groups) {
      device_groups.emplace_back();
      for (int64_t id : group) {
        device_groups.back().add_replica_ids(i * num_partitions_ + id);
      }
    }
  }
  return std::make_unique<CollectiveDeviceList>(device_groups);
}

std::unique_ptr<CollectiveDeviceListBase>
SpmdPartitioningVisitor::CreateReplicaGroups(
    const hlo_sharding_util::DeviceGroupTileAssignment& groups) {
  if (groups.has_iota() &&
      groups.num_groups() * groups.num_devices_per_group() == num_partitions_) {
    IotaReplicaGroupList iota_list(
        groups.num_groups(), groups.num_devices_per_group(), *groups.iota());
    return std::make_unique<IotaReplicaGroupList>(
        ExpandPartitionGroupListAcrossReplicas(iota_list, num_replicas_,
                                               num_partitions_));
  }

  std::vector<ReplicaGroup> device_groups;
  device_groups.reserve(groups.num_groups() * num_replicas_);
  for (int64_t i = 0; i < num_replicas_; ++i) {
    for (int64_t g = 0; g < groups.num_groups(); ++g) {
      device_groups.emplace_back();
      for (int64_t d = 0; d < groups.num_devices_per_group(); ++d) {
        device_groups.back().add_replica_ids(i * num_partitions_ +
                                             groups(g, d));
      }
    }
  }
  return std::make_unique<CollectiveDeviceList>(device_groups);
}

absl::Status SpmdPartitioningVisitor::HandleCall(HloInstruction* hlo) {
  std::vector<HloInstruction*> call_args;
  call_args.reserve(hlo->operand_count());
  for (int64_t i = 0; i < hlo->operand_count(); ++i) {
    call_args.push_back(GetPartitionedHlo(hlo->operand(i)).hlo());
  }
  SetPartitionedHlo(hlo, [&] {
    auto* call = b_.AddInstruction(HloInstruction::CreateCall(
        MakePartitionedShape(hlo->shape(), hlo->sharding()), call_args,
        hlo->to_apply()));
    call->set_raw_backend_config_string(hlo->raw_backend_config_string());
    call->set_frontend_attributes(hlo->frontend_attributes());
    return call;
  });
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::DefaultAction(HloInstruction* hlo) {
  if (hlo->HasSideEffect() && !hlo->sharding().IsSingleDevice()) {
    return Unimplemented("Side-effect ops cannot be replicated: %s",
                         hlo->ToString());
  }

  if (hlo->IsElementwise() && hlo->operand_count() > 0) {
    return HandleElementwise(hlo);
  }

  // The base sharding is a non-tuple sharding that is either assigned to a
  // specific device or replicated.
  const HloSharding base_sharding = [&]() {
    if (hlo->sharding().IsSingleDevice()) {
      return HloSharding::SingleDevice(hlo->sharding().GetUniqueDevice());
    }
    return HloSharding::Replicate();
  }();

  // Reshard operands according to the base_sharding for the instruction.
  std::vector<HloInstruction*> new_operands;
  for (HloInstruction* operand : hlo->operands()) {
    HloSharding operand_sharding =
        base_sharding.NormalizeTupleSharding(operand->shape());
    new_operands.push_back(
        GetPartitionedHlo(operand).Reshard(operand_sharding).hlo());
  }
  auto clone =
      b_.AddInstruction(hlo->CloneWithNewOperands(hlo->shape(), new_operands));
  clone->set_frontend_attributes(hlo->frontend_attributes());
  clone->set_sharding(base_sharding.NormalizeTupleSharding(clone->shape()));
  SetPartitionedHlo(hlo,
                    PartitionedHlo(clone, hlo->shape(), MakePartitioningState())
                        .Reshard(hlo->sharding()));
  return absl::OkStatus();
}

std::shared_ptr<const HloSharding>
SpmdPartitioningVisitor::ManualToOneDeviceSharding(HloOpcode opcode,
                                                   const HloInstruction* inst) {
  const HloSharding& sharding = inst->sharding();
  // A custom call is partitioned with the manual shardings left in place.
  if (opcode == HloOpcode::kCustomCall) {
    return nullptr;
  }
  if (!sharding.IsTuple()) {
    // A partition id also keeps its manual sharding.
    if (!sharding.IsManual() || opcode == HloOpcode::kPartitionId) {
      return nullptr;
    }
    static const auto kSingleDevice0 =
        std::make_shared<const HloSharding>(HloSharding::SingleDevice(0));
    return kSingleDevice0;
  }
  // The replacement of a tuple sharding is cached by the identity of the
  // sharding object. Every decision that depends on the opcode is made above,
  // so a cached replacement is valid for every user of the tuple.
  std::shared_ptr<const HloSharding> key = inst->sharding_ptr();
  auto [it, inserted] =
      manual_to_one_device_shardings_.try_emplace(key, nullptr);
  if (!inserted) {
    return it->second;
  }
  std::shared_ptr<const HloSharding> result;
  if (absl::c_any_of(sharding.tuple_elements(),
                     [](const HloSharding& s) { return s.IsManual(); })) {
    std::vector<HloSharding> subshardings = sharding.tuple_elements();
    for (HloSharding& subsharding : subshardings) {
      if (subsharding.IsManual()) {
        subsharding = HloSharding::SingleDevice(0);
      }
    }
    result = std::make_shared<const HloSharding>(
        HloSharding::FlatTuple(std::move(subshardings)));
  }
  it->second = result;
  return result;
}

absl::Status SpmdPartitioningVisitor::Preprocess(HloInstruction* hlo) {
  visiting_hlo_ = hlo;
  b_.set_visiting_hlo(hlo);

  if (hlo->opcode() == HloOpcode::kAllReduce ||
      hlo->opcode() == HloOpcode::kCall ||
      hlo->opcode() == HloOpcode::kConditional ||
      hlo->opcode() == HloOpcode::kInfeed ||
      hlo->opcode() == HloOpcode::kOutfeed ||
      hlo->opcode() == HloOpcode::kParameter ||
      hlo->opcode() == HloOpcode::kRng || hlo->opcode() == HloOpcode::kTuple ||
      hlo->opcode() == HloOpcode::kWhile) {
    return absl::OkStatus();
  }

  if (hlo->sharding().IsManual() &&
      !hlo->IsCustomCall("SPMDFullToShardShape")) {
    // Temporarily replace the manual shardings with one device shardings so
    // that the partitioner does not change the HLOs.
    visiting_hlo_sharding_ = hlo->sharding_ptr();
    if (std::shared_ptr<const HloSharding> new_sharding =
            ManualToOneDeviceSharding(hlo->opcode(), hlo)) {
      hlo->set_sharding(std::move(new_sharding));
    }

    visiting_hlo_operand_shardings_.reserve(hlo->operand_count());
    for (HloInstruction* operand : hlo->unique_operands()) {
      visiting_hlo_operand_shardings_.push_back(operand->sharding_ptr());
      if (std::shared_ptr<const HloSharding> new_op_sharding =
              ManualToOneDeviceSharding(hlo->opcode(), operand)) {
        operand->set_sharding(std::move(new_op_sharding));
      }
      GetPartitionedHlo(operand).hlo()->copy_sharding(operand);
    }
  } else if (hlo->sharding().IsManualSubgroup() &&
             !hlo->IsCustomCall("SPMDFullToShardShape") &&
             !hlo->IsCustomCall("SPMDShardToFullShape") &&
             hlo->opcode() != HloOpcode::kGetTupleElement) {
    auto get_grouped_sharding =
        [&](const HloSharding& sharding, const Shape& shape,
            const GroupedSharding* ref =
                nullptr) -> absl::StatusOr<GroupedSharding> {
      if (!sharding.IsTuple()) {
        GroupedSharding grouped =
            hlo_sharding_util::GetManualSubgroupSharding(sharding);
        if (ref != nullptr) {
          auto aligned = AlignGroupsWithIfCompatible(std::move(grouped), *ref);
          TF_RET_CHECK(aligned.has_value())
              << "Incompatible manual sharding at " << hlo->ToString();
          return *aligned;
        }
        return grouped;
      }
      std::vector<HloSharding> elements;
      elements.reserve(sharding.tuple_elements().size());
      CHECK(!sharding.tuple_elements().empty());
      GroupedSharding grouped0 = hlo_sharding_util::GetManualSubgroupSharding(
          sharding.tuple_elements()[0]);
      if (ref != nullptr) {
        auto aligned = AlignGroupsWithIfCompatible(std::move(grouped0), *ref);
        TF_RET_CHECK(aligned.has_value())
            << "Incompatible manual sharding at " << hlo->ToString();
        grouped0 = std::move(*aligned);
      }
      elements.push_back(std::move(grouped0.sharding));
      for (int64_t i = 1; i < sharding.tuple_elements().size(); ++i) {
        auto grouped_i = AlignGroupsWithIfCompatible(
            hlo_sharding_util::GetManualSubgroupSharding(
                sharding.tuple_elements()[i]),
            grouped0);
        TF_RET_CHECK(grouped_i.has_value())
            << "Incompatible manual sharding between tuple elements: "
            << hlo->ToString();
        elements.push_back(std::move(grouped_i->sharding));
      }
      grouped0.sharding = HloSharding::Tuple(shape, elements);
      return grouped0;
    };
    ABSL_ASSIGN_OR_RETURN(auto group_sharding,
                     get_grouped_sharding(hlo->sharding(), hlo->shape()));
    // Update sharding.
    visiting_hlo_sharding_ = hlo->sharding_ptr();
    hlo->set_sharding(group_sharding.sharding);
    // Update device_groups and num_partitions.
    // Set device_groups_, visiting_partition_id_ and
    // visiting_collective_ops_creator_ before MakePartitioningState() which
    // uses them.
    device_groups_ = group_sharding.device_groups;
    visiting_num_partitions_ = num_partitions_;
    num_partitions_ =
        num_partitions_ / group_sharding.device_groups.num_groups();
    visiting_partition_id_ = partition_id_;
    visiting_collective_ops_creator_ = std::move(collective_ops_creator_);
    auto grouped_state = MakePartitioningState();
    collective_ops_creator_ = std::move(grouped_state.collective_ops_creator);
    partition_id_ = grouped_state.partition_id;

    // Update sharding for the operands.
    visiting_hlo_operand_shardings_.reserve(hlo->operand_count());
    visiting_state_.reserve(hlo->operand_count());
    for (HloInstruction* operand : hlo->unique_operands()) {
      visiting_hlo_operand_shardings_.push_back(operand->sharding_ptr());
      auto old_state = GetPartitionedHlo(operand).state();
      visiting_state_.push_back(old_state);
      if (operand->shape().IsArray() && operand->IsConstant() &&
          operand->shape().dimensions().size() == 0 &&
          !operand->sharding().IsManualSubgroup()) {
        // We allowed scalar constants to be CSE'ed between manual/auto
        // subgraphs. It's possible that it doesn't have a manual subgroup.
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(auto op_group_sharding,
                       get_grouped_sharding(operand->sharding(),
                                            operand->shape(), &group_sharding));
      operand->set_sharding(op_group_sharding.sharding);
      GetPartitionedHlo(operand).hlo()->copy_sharding(operand);
      auto group_state = CreatePerGroupPartitioningState(
          old_state, op_group_sharding.device_groups, &b_);
      GetPartitionedHlo(operand).set_state(group_state);
    }
  }

  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::Postprocess(HloInstruction* hlo) {
  logger_->RegisterLogEntry(hlo, b_.derived_instructions(hlo));
  visiting_hlo_ = nullptr;
  b_.set_visiting_hlo(nullptr);
  // Revert fake one-device shardings for manually partitioned ops.
  if (visiting_hlo_sharding_ != nullptr) {
    hlo->set_sharding(visiting_hlo_sharding_);
    GetPartitionedHlo(hlo).hlo()->set_sharding(visiting_hlo_sharding_);
    int64_t i = 0;
    for (HloInstruction* operand : hlo->unique_operands()) {
      operand->set_sharding(visiting_hlo_operand_shardings_[i++]);
      GetPartitionedHlo(operand).hlo()->copy_sharding(operand);
    }
    visiting_hlo_sharding_ = nullptr;
    visiting_hlo_operand_shardings_.clear();
  }

  if (device_groups_.has_value()) {
    device_groups_.reset();
    num_partitions_ = *visiting_num_partitions_;
    visiting_num_partitions_.reset();
    collective_ops_creator_ = *visiting_collective_ops_creator_;
    visiting_collective_ops_creator_.reset();
    partition_id_ = *visiting_partition_id_;
    visiting_partition_id_.reset();
    GetPartitionedHlo(hlo).set_state(MakePartitioningState());
  }

  if (!visiting_state_.empty()) {
    int64_t i = 0;
    for (const HloInstruction* operand : hlo->unique_operands()) {
      GetPartitionedHlo(operand).set_state(std::move(visiting_state_[i++]));
    }
    visiting_state_.clear();
  }

  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleElementwise(HloInstruction* hlo) {
  bool multi_operand_same_sharding =
      hlo->operand_count() > 1 &&
      std::all_of(hlo->operands().begin() + 1, hlo->operands().end(),
                  [&](const HloInstruction* operand) {
                    return operand->sharding() == hlo->operand(0)->sharding();
                  });
  if (multi_operand_same_sharding) {
    // Do the element-wise operation. Then reshard the result to the specified
    // sharding.
    std::vector<HloInstruction*> original_operands;
    for (HloInstruction* operand : hlo->operands()) {
      original_operands.push_back(GetPartitionedHlo(operand).hlo());
    }

    HloInstruction* result_with_operand_sharding =
        b_.AddInstruction(hlo->CloneWithNewOperands(
            MakePartitionedShape(hlo->shape(), hlo->operand(0)->sharding()),
            original_operands));
    result_with_operand_sharding->set_sharding(hlo->operand(0)->sharding());
    SetPartitionedHlo(hlo, PartitionedHlo(result_with_operand_sharding,
                                          hlo->shape(), MakePartitioningState())
                               .Reshard(hlo->sharding()));
    return absl::OkStatus();
  }

  // Reshard the operands to the result's sharding. Then do the element-wise
  // operation.
  std::vector<HloInstruction*> new_operands;
  for (HloInstruction* operand : hlo->operands()) {
    new_operands.push_back(
        GetPartitionedHlo(operand).Reshard(hlo->sharding()).hlo());
  }
  SetPartitionedHlo(
      hlo,
      b_.AddInstruction(hlo->CloneWithNewOperands(
          MakePartitionedShape(hlo->shape(), hlo->sharding()), new_operands)));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleCollectivePermute(
    HloInstruction* hlo) {
  if (hlo->channel_id()) {
    return HandleElementwise(hlo);
  }
  return DefaultAction(hlo);
}

absl::Status SpmdPartitioningVisitor::HandleElementwiseWithDimsToReplicate(
    HloInstruction* hlo, absl::Span<const int64_t> dims_to_replicate) {
  const HloSharding& sharding = hlo->sharding();
  if (sharding.IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }

  // 1. Obtain the temp_sharding by moving or replicating the sharding tiles.
  HloSharding temp_sharding = sharding;
  std::function<bool(int64_t)> not_in_dims_to_replicate = [&](int64_t dim) {
    return !absl::c_linear_search(dims_to_replicate, dim);
  };
  for (int64_t dim : dims_to_replicate) {
    if (std::optional<int64_t> target_dim =
            hlo_sharding_util::GetFirstTargetDimToMoveShardingTiles(
                hlo->shape(), temp_sharding, dim, not_in_dims_to_replicate)) {
      temp_sharding = hlo_sharding_util::MoveAndMergeShardingTiles(
          temp_sharding, dim, *target_dim);
    } else {
      temp_sharding = hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
          temp_sharding, {dim});
    }
  }

  // 2. Reshard the operands to temp_sharding.
  std::vector<HloInstruction*> new_operands;
  new_operands.reserve(hlo->operands().size());
  for (HloInstruction* operand : hlo->operands()) {
    new_operands.push_back(
        GetPartitionedHlo(operand).Reshard(temp_sharding).hlo());
  }

  // 3. Apply the operation to get result in temp_sharding.
  auto result_in_temp_sharding = b_.AddInstruction(hlo->CloneWithNewOperands(
      MakePartitionedShape(hlo->shape(), temp_sharding), new_operands));
  result_in_temp_sharding->set_sharding(temp_sharding);

  // 4. Reshard the result from temp_sharding to the final sharding.
  SetPartitionedHlo(hlo, PartitionedHlo(result_in_temp_sharding, hlo->shape(),
                                        MakePartitioningState())
                             .Reshard(sharding));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleCholesky(HloInstruction* hlo) {
  CHECK_GE(hlo->shape().dimensions().size(), 2);
  return HandleElementwiseWithDimsToReplicate(
      hlo,
      {hlo->shape().dimensions_size() - 2, hlo->shape().dimensions_size() - 1});
}

absl::Status SpmdPartitioningVisitor::HandleTriangularSolve(
    HloInstruction* hlo) {
  CHECK_GE(hlo->shape().dimensions().size(), 2);
  return HandleElementwiseWithDimsToReplicate(
      hlo,
      {hlo->shape().dimensions_size() - 2, hlo->shape().dimensions_size() - 1});
}

absl::Status SpmdPartitioningVisitor::HandleConcatenate(HloInstruction* hlo) {
  if (module_->config().debug_options().xla_enable_enzyme_comms_opt()) {
    ABSL_ASSIGN_OR_RETURN(bool handled,
                     TryHandleConcatenateWithConstantOffsets(hlo));
    if (handled) {
      return absl::OkStatus();
    }
  }
  return HandleElementwiseWithDimsToReplicate(hlo,
                                              {hlo->concatenate_dimension()});
}

namespace {

struct PreSlicedOperand {
  PartitionedHlo operand;
  std::vector<int64_t> starts;
  std::vector<int64_t> limits;
  std::vector<int64_t> strides;
};

// Slices unpartitioned dimensions locally before windowed halo exchange on
// partitioned dimensions so halo exchanges only transfer the sliced extent.
std::optional<PreSlicedOperand> MaybePreSliceUnpartitionedDims(
    const Shape& shape, absl::Span<const int64_t> slice_starts,
    absl::Span<const int64_t> slice_limits,
    absl::Span<const int64_t> slice_strides, const HloSharding& sharding,
    const PartitionedHlo& resharded_operand, SpmdBuilder* b) {
  if (resharded_operand.state().module == nullptr ||
      !resharded_operand.state()
           .module->config()
           .debug_options()
           .xla_enable_enzyme_comms_opt() ||
      !sharding.IsTiled() || shape.is_dynamic() ||
      resharded_operand.base_shape().is_dynamic() ||
      resharded_operand.hlo()->shape().is_dynamic()) {
    return std::nullopt;
  }

  const int64_t rank = shape.dimensions().size();
  bool has_unpartitioned_slice = false;
  bool has_partitioned_slice = false;
  for (int64_t d = 0; d < rank; ++d) {
    if (slice_starts[d] == 0 &&
        slice_limits[d] == resharded_operand.base_shape().dimensions(d) &&
        slice_strides[d] == 1) {
      continue;
    }
    if (sharding.dimension(d) == 1) {
      has_unpartitioned_slice = true;
    } else {
      has_partitioned_slice = true;
    }
  }
  if (!has_unpartitioned_slice || !has_partitioned_slice) {
    return std::nullopt;
  }

  PartitionedHlo::ReshardCache::PreSliceKey pre_slice_key{
      std::vector<int64_t>(rank, 0),
      std::vector<int64_t>(
          resharded_operand.hlo()->shape().dimensions().begin(),
          resharded_operand.hlo()->shape().dimensions().end()),
      std::vector<int64_t>(rank, 1)};
  std::vector<int64_t> rem_starts(slice_starts.begin(), slice_starts.end());
  std::vector<int64_t> rem_limits(slice_limits.begin(), slice_limits.end());
  std::vector<int64_t> rem_strides(slice_strides.begin(), slice_strides.end());
  Shape pre_base_shape = resharded_operand.base_shape();
  Shape pre_shard_shape = resharded_operand.hlo()->shape();
  for (int64_t d = 0; d < rank; ++d) {
    if (sharding.dimension(d) != 1) {
      continue;
    }
    pre_slice_key.starts[d] = slice_starts[d];
    pre_slice_key.limits[d] = slice_limits[d];
    pre_slice_key.strides[d] = slice_strides[d];
    pre_base_shape.set_dimensions(d, shape.dimensions(d));
    pre_shard_shape.set_dimensions(d, shape.dimensions(d));
    rem_starts[d] = 0;
    rem_limits[d] = shape.dimensions(d);
    rem_strides[d] = 1;
  }

  HloInstruction*& pre_sliced =
      resharded_operand.state()
          .reshard_cache->per_hlo_cache[resharded_operand.hlo()]
          .pre_slice_cache[pre_slice_key];
  if (pre_sliced == nullptr) {
    pre_sliced = b->AddInstruction(HloInstruction::CreateSlice(
        pre_shard_shape, resharded_operand.hlo(), pre_slice_key.starts,
        pre_slice_key.limits, pre_slice_key.strides));
    pre_sliced->set_sharding(sharding);
  }
  return PreSlicedOperand{PartitionedHlo(pre_sliced, std::move(pre_base_shape),
                                         resharded_operand.state()),
                          std::move(rem_starts), std::move(rem_limits),
                          std::move(rem_strides)};
}

}  // namespace

absl::StatusOr<std::optional<PartitionedHlo>> HandleSliceHelper(
    const Shape& shape, absl::Span<const int64_t> slice_starts,
    absl::Span<const int64_t> slice_limits,
    absl::Span<const int64_t> slice_strides, const HloSharding& result_sharding,
    const PartitionedHlo& poperand, const HloSharding& sharding,
    SpmdBuilder* b) {
  if (sharding.IsReplicatedOrSingleDevice()) {
    return std::nullopt;
  }

  PartitionedHlo resharded_operand = poperand.Reshard(sharding);
  std::optional<PreSlicedOperand> pre_sliced = MaybePreSliceUnpartitionedDims(
      shape, slice_starts, slice_limits, slice_strides, sharding,
      resharded_operand, b);
  if (pre_sliced.has_value()) {
    resharded_operand = std::move(pre_sliced->operand);
    slice_starts = pre_sliced->starts;
    slice_limits = pre_sliced->limits;
    slice_strides = pre_sliced->strides;
  }

  auto reshard_operand =
      ReshardDataForSlicing(slice_strides, slice_starts, slice_limits,
                            resharded_operand, sharding, b);
  if (!reshard_operand.has_value()) {
    return std::nullopt;
  }
  TF_RET_CHECK(!reshard_operand->dynamic_slice_index_on_output.has_value());

  HloInstruction* final_operand = SliceDataFromWindowReshard(
      *reshard_operand, slice_strides, shape, sharding, b);
  final_operand->set_sharding(sharding);

  CHECK_NE(reshard_operand->sharded_input, nullptr);
  // When pre-slicing ran and windowed resharding produced a new instruction
  // (not `pre_sliced` itself), it is only cached under `(pre_sliced,
  // rem_window)` for this exact `shape`, so it cannot collide in reshard_cache
  // with a different base shape.
  if (final_operand != reshard_operand->sharded_input ||
      (pre_sliced.has_value() && final_operand != resharded_operand.hlo())) {
    return PartitionedHlo(final_operand, shape, poperand.state())
        .Reshard(result_sharding);
  }
  // Use a temporary reshard cache so resharding does not reuse or overwrite
  // entries for `reshard_operand->sharded_input`, which may have a different
  // base shape.
  PartitionedHlo::ReshardCache tmp_cache;
  PartitionedHlo::PartitioningState slice_state = poperand.state();
  slice_state.reshard_cache = &tmp_cache;
  PartitionedHlo resharded = PartitionedHlo(final_operand, shape, slice_state)
                                 .Reshard(result_sharding);
  resharded.set_state(poperand.state());
  if (resharded.hlo() == reshard_operand->sharded_input) {
    // Create a copy so that subsequent reshards will not share the resharding
    // cache with `reshard_operand->sharded_input`.
    HloInstruction* copy = b->AddInstruction(HloInstruction::CreateUnary(
        resharded.hlo()->shape(), HloOpcode::kCopy, resharded.hlo()));
    copy->set_sharding(resharded.sharding());
    return PartitionedHlo(copy, shape, poperand.state());
  }
  return resharded;
}

absl::StatusOr<HloInstruction*> HandleSliceHelper(
    HloInstruction* hlo, const PartitionedHlo& poperand,
    const HloSharding& sharding, SpmdBuilder* b) {
  ABSL_ASSIGN_OR_RETURN(std::optional<PartitionedHlo> final_partitioned_hlo,
                   HandleSliceHelper(hlo->shape(), hlo->slice_starts(),
                                     hlo->slice_limits(), hlo->slice_strides(),
                                     hlo->sharding(), poperand, sharding, b));
  return final_partitioned_hlo.has_value() ? final_partitioned_hlo->hlo()
                                           : nullptr;
}

absl::Status SpmdPartitioningVisitor::HandleSlice(HloInstruction* hlo) {
  const HloSharding& operand_sharding = hlo->operand(0)->sharding();
  const HloSharding& result_sharding = hlo->sharding();
  const PartitionedHlo& poperand = GetPartitionedHlo(hlo->operand(0));
  HloInstruction* final_operand = nullptr;
  if (operand_sharding.NumTiles() > result_sharding.NumTiles()) {
    ABSL_ASSIGN_OR_RETURN(final_operand,
                     HandleSliceHelper(hlo, poperand, operand_sharding, &b_));
  }
  if (final_operand == nullptr) {
    ABSL_ASSIGN_OR_RETURN(final_operand,
                     HandleSliceHelper(hlo, poperand, result_sharding, &b_));
  }
  if (final_operand == nullptr) {
    return DefaultAction(hlo);
  }

  SetPartitionedHlo(hlo, final_operand);
  return absl::OkStatus();
}

namespace {

// Per-dimension analysis of a scan body for rebuilding it with new
// parameter shapes. Every (instruction, dimension) is a union-find node:
// elementwise ops unify their operands' dimensions with their result's
// dimensions, and the shape-preserving scan contract pairs root element k
// with parameter k. Parameter dimensions then seed the classes with the new
// per-shard sizes; dimensions whose class stays unseeded are partition
// independent and keep their old size.
class ScanBodyDimAnalysis {
 public:
  // Runs the analysis. Returns std::nullopt when the body cannot be
  // modeled: an op that is neither elementwise, a scalar constant, nor a
  // broadcast of a scalar, or two seeds in one class that disagree on the
  // new size.
  static std::optional<ScanBodyDimAnalysis> Run(
      HloComputation* body, absl::Span<const Shape> new_param_shapes) {
    ScanBodyDimAnalysis analysis;
    const auto& params = body->parameter_instructions();
    HloInstruction* root = body->root_instruction();

    // Validate the body's op set and unify dimension classes.
    for (HloInstruction* instr : body->MakeInstructionPostOrder()) {
      if (instr->opcode() == HloOpcode::kParameter || instr == root) {
        continue;
      }
      if (instr->opcode() == HloOpcode::kConstant) {
        // Only scalar constants are shape-independent.
        if (!ShapeUtil::IsScalar(instr->shape())) {
          return std::nullopt;
        }
        continue;
      }
      if (instr->opcode() == HloOpcode::kBroadcast &&
          ShapeUtil::IsScalar(instr->operand(0)->shape())) {
        // Broadcast of a scalar: its dimensions unify through its consumers.
        continue;
      }
      // Ops with called computations (fusions, maps, calls) may be
      // elementwise, but cloning them with new shapes would not resize their
      // inner computations.
      if (!instr->IsElementwise() || !instr->shape().IsArray() ||
          !instr->called_computations().empty()) {
        return std::nullopt;
      }
      for (const HloInstruction* operand : instr->operands()) {
        if (operand->shape().dimensions().size() !=
            instr->shape().dimensions().size()) {
          return std::nullopt;
        }
        for (int64_t d = 0; d < instr->shape().dimensions().size(); ++d) {
          analysis.uf_map_[DimKey(instr, d)].Merge(
              &analysis.uf_map_[DimKey(operand, d)]);
        }
      }
    }
    // The shape-preserving contract: root element k has parameter k's shape.
    for (int64_t k = 0; k < root->operand_count(); ++k) {
      const HloInstruction* value = root->operand(k);
      if (value->shape().dimensions().size() !=
          params[k]->shape().dimensions().size()) {
        return std::nullopt;
      }
      for (int64_t d = 0; d < value->shape().dimensions().size(); ++d) {
        analysis.uf_map_[DimKey(value, d)].Merge(
            &analysis.uf_map_[DimKey(params[k], d)]);
      }
    }
    // Seed parameter dimensions with the new sizes; seeds in one class must
    // agree.
    for (int64_t i = 0; i < params.size(); ++i) {
      for (int64_t d = 0; d < new_param_shapes[i].dimensions().size(); ++d) {
        DimState& state = analysis.uf_map_[DimKey(params[i], d)].Get();
        if (state.size != -1 &&
            state.size != new_param_shapes[i].dimensions(d)) {
          return std::nullopt;
        }
        state.size = new_param_shapes[i].dimensions(d);
      }
    }
    return analysis;
  }

  // Returns `instr`'s shape with every analyzed dimension set to its class's
  // new size.
  Shape NewShape(const HloInstruction* instr) {
    Shape new_shape = instr->shape();
    for (int64_t d = 0; d < new_shape.dimensions().size(); ++d) {
      auto it = uf_map_.find(DimKey(instr, d));
      if (it == uf_map_.end()) {
        continue;  // Never unified nor seeded: partition independent.
      }
      const int64_t size = it->second.Get().size;
      if (size != -1) {
        new_shape.set_dimensions(d, size);
      }
    }
    return new_shape;
  }

 private:
  using DimKey = std::pair<const HloInstruction*, int64_t>;
  struct DimState {
    int64_t size = -1;  // -1 while the new size is unknown.
  };
  // node_hash_map: UnionFind::Merge stores pointers to other nodes, so the
  // map must not move its values.
  absl::node_hash_map<DimKey, UnionFind<DimState>> uf_map_;
};

// Rebuilds a scan body computation for new (per-shard) parameter shapes.
//
// Scan bodies operate on rank-reduced slices of the scanned operands, so
// partitioning a non-scan dimension changes the shape of every slice-shaped
// value in the body; ScanBodyDimAnalysis computes the per-value new shapes.
//
// Returns nullptr when the analysis cannot model the body. Partitioning a
// non-scan dimension of such a scan is unsupported; callers fall back
// (ultimately to replication). Note that sharding only the scan dimension
// never changes the slice shapes, so it needs no rebuild at all.
HloComputation* CloneScanBodyWithNewShapes(
    HloComputation* body, absl::Span<const Shape> new_param_shapes) {
  const auto& old_params = body->parameter_instructions();
  CHECK_EQ(old_params.size(), new_param_shapes.size());
  HloInstruction* root = body->root_instruction();
  if (root->opcode() != HloOpcode::kTuple ||
      root->operand_count() != old_params.size()) {
    return nullptr;
  }
  for (int64_t i = 0; i < old_params.size(); ++i) {
    if (!old_params[i]->shape().IsArray() || !new_param_shapes[i].IsArray() ||
        old_params[i]->shape().dimensions().size() !=
            new_param_shapes[i].dimensions().size()) {
      return nullptr;
    }
  }

  std::optional<ScanBodyDimAnalysis> analysis =
      ScanBodyDimAnalysis::Run(body, new_param_shapes);
  if (!analysis.has_value()) {
    return nullptr;
  }
  auto map_shape = [&](const HloInstruction* instr) {
    return analysis->NewShape(instr);
  };

  HloComputation::Builder builder(absl::StrCat(body->name(), ".spmd"));
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> cloned;
  auto cloned_operands = [&](const HloInstruction* instr) {
    std::vector<HloInstruction*> operands;
    operands.reserve(instr->operand_count());
    for (const HloInstruction* operand : instr->operands()) {
      operands.push_back(cloned.at(operand));
    }
    return operands;
  };
  for (HloInstruction* instr : body->MakeInstructionPostOrder()) {
    HloInstruction* new_instr = nullptr;
    if (instr->opcode() == HloOpcode::kParameter) {
      new_instr = builder.AddInstruction(HloInstruction::CreateParameter(
          instr->parameter_number(),
          new_param_shapes[instr->parameter_number()], instr->name()));
    } else if (instr == root) {
      new_instr = builder.AddInstruction(
          HloInstruction::CreateTuple(cloned_operands(instr)));
    } else if (instr->opcode() == HloOpcode::kConstant) {
      new_instr = builder.AddInstruction(instr->Clone());
    } else if (instr->opcode() == HloOpcode::kBroadcast) {
      new_instr = builder.AddInstruction(HloInstruction::CreateBroadcast(
          map_shape(instr), cloned.at(instr->operand(0)), {}));
    } else {
      new_instr = builder.AddInstruction(instr->CloneWithNewOperands(
          map_shape(instr), cloned_operands(instr)));
    }
    cloned[instr] = new_instr;
  }
  return body->parent()->AddEmbeddedComputation(builder.Build(cloned.at(root)));
}

// Computes the per-shard body parameter shapes for a scan whose inputs use
// `input_sharding` and whose carries use `carry_sharding`: input shard
// shapes with the scan dimension deleted, then carry shard shapes.
std::vector<Shape> ScanShardBodyParamShapes(const HloScanInstruction* scan,
                                            const HloSharding& input_sharding,
                                            const HloSharding& carry_sharding) {
  const int64_t scan_dim = scan->scan_dimension();
  const int64_t num_inputs = scan->inputs().size();
  const int64_t num_carries = scan->num_carries();
  std::vector<Shape> param_shapes;
  param_shapes.reserve(num_inputs + num_carries);
  for (int64_t i = 0; i < num_inputs; ++i) {
    Shape shard_shape =
        MakePartitionedShape(scan->operand(i)->shape(), input_sharding);
    param_shapes.push_back(ShapeUtil::DeleteDimension(scan_dim, shard_shape));
  }
  for (int64_t i = 0; i < num_carries; ++i) {
    param_shapes.push_back(MakePartitionedShape(
        scan->operand(num_inputs + i)->shape(), carry_sharding));
  }
  return param_shapes;
}

// Rebuilds the scan body for the given per-shard parameter shapes. Returns
// the original body when the shapes match the current parameters, or nullptr
// when the body cannot be rebuilt.
HloComputation* RebuildScanBodyForShards(const HloScanInstruction* scan,
                                         absl::Span<const Shape> param_shapes) {
  HloComputation* body = scan->to_apply();
  for (int64_t i = 0; i < param_shapes.size(); ++i) {
    if (!ShapeUtil::Compatible(param_shapes[i],
                               body->parameter_instruction(i)->shape())) {
      return CloneScanBodyWithNewShapes(body, param_shapes);
    }
  }
  return body;
}

}  // namespace

absl::StatusOr<bool>
SpmdPartitioningVisitor::TryPartitionScanAlongScanDimension(
    HloInstruction* hlo, const HloSharding& output_sharding) {
  HloScanInstruction* scan = Cast<HloScanInstruction>(hlo);
  const int64_t scan_dim = scan->scan_dimension();
  const int64_t num_inputs = scan->inputs().size();
  const int64_t num_carries = scan->num_carries();
  const bool reverse = scan->is_reverse();

  // The parallel prefix below reassociates the combine across shards and
  // seeds each shard's total with its boundary slice, so it needs an
  // associative scan with one carry per input whose carry shape matches the
  // input slice shape.
  if (scan->is_associative() != TRI_STATE_TRUE || num_carries != num_inputs) {
    return false;
  }
  // It also feeds combined carries (the prefix scan's outputs) back to each
  // shard as incoming carries, which is only sound when the body emits its
  // new carries as the outputs: root element k must be the very instruction
  // that is carry element num_inputs + k.
  const HloInstruction* body_root = scan->to_apply()->root_instruction();
  if (body_root->opcode() != HloOpcode::kTuple) {
    return false;
  }
  for (int64_t i = 0; i < num_carries; ++i) {
    if (body_root->operand(i) != body_root->operand(num_inputs + i)) {
      return false;
    }
  }

  const int64_t num_shards = output_sharding.dimension(scan_dim);
  const int64_t scan_len = scan->inputs()[0]->shape().dimensions(scan_dim);
  // Shard totals fold whole shards, so a padded last shard would fold
  // garbage into its total: require evenly divisible shards.
  if (scan_len == 0 || scan_len % num_shards != 0) {
    return false;
  }
  const int64_t shard_len = scan_len / num_shards;
  const int64_t rank = hlo->shape().tuple_shapes(0).dimensions().size();
  for (const HloInstruction* input : scan->inputs()) {
    if (input->shape().dimensions().size() != rank ||
        input->shape().dimensions(scan_dim) != scan_len) {
      return false;
    }
  }

  const HloSharding& input_sharding = output_sharding;
  const HloSharding partially_replicated =
      hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(input_sharding,
                                                               {scan_dim});
  const HloSharding carry_sharding =
      partially_replicated.IsTiled() ? hlo_sharding_util::RemoveShapeDimensions(
                                           partially_replicated, {scan_dim})
                                     : partially_replicated;

  // Per-shard body parameter shapes: input slices, then carry shards. The
  // parallel prefix seeds shard totals with boundary input slices, so each
  // carry shard must have its input slice shape.
  const std::vector<Shape> body_param_shapes =
      ScanShardBodyParamShapes(scan, input_sharding, carry_sharding);
  const absl::Span<const Shape> slice_shapes =
      absl::MakeConstSpan(body_param_shapes).first(num_inputs);
  const absl::Span<const Shape> carry_shard_shapes =
      absl::MakeConstSpan(body_param_shapes).subspan(num_inputs);
  for (int64_t i = 0; i < num_carries; ++i) {
    if (!ShapeUtil::Compatible(carry_shard_shapes[i], slice_shapes[i])) {
      return false;
    }
  }
  // Rebuild the body for the per-shard slice shapes, as in the shard-local
  // path.
  HloComputation* slice_body =
      RebuildScanBodyForShards(scan, body_param_shapes);
  if (slice_body == nullptr) {
    return false;
  }

  // All gates passed; emit the partitioned program.
  PartitionedHlo::PartitioningState state = MakePartitioningState();
  std::vector<HloInstruction*> local_inputs;
  local_inputs.reserve(num_inputs);
  std::vector<Shape> shard_input_shapes;
  shard_input_shapes.reserve(num_inputs);
  for (int64_t i = 0; i < num_inputs; ++i) {
    local_inputs.push_back(
        GetPartitionedHlo(hlo->operand(i)).Reshard(input_sharding).hlo());
    shard_input_shapes.push_back(local_inputs.back()->shape());
  }
  std::vector<HloInstruction*> local_inits;
  local_inits.reserve(num_carries);
  for (int64_t i = 0; i < num_carries; ++i) {
    local_inits.push_back(GetPartitionedHlo(hlo->operand(num_inputs + i))
                              .Reshard(carry_sharding)
                              .hlo());
  }

  // Phase 1: fold each shard's elements into a carry-shaped shard total.
  // There is no identity element to seed a plain reduce with, so scan the
  // shard's remaining elements seeded with its boundary slice (the first
  // slice, or the last one for reverse scans); the scan's final carry is
  // the shard total.
  std::vector<HloInstruction*> shard_totals(num_inputs);
  std::vector<HloInstruction*> boundary_seeds(num_inputs);
  std::vector<HloInstruction*> rest_slices(num_inputs);
  std::vector<Shape> rest_shapes(num_inputs);
  for (int64_t i = 0; i < num_inputs; ++i) {
    const Shape& in_shape = shard_input_shapes[i];
    std::vector<int64_t> starts(rank, 0);
    std::vector<int64_t> limits(in_shape.dimensions().begin(),
                                in_shape.dimensions().end());
    std::vector<int64_t> strides(rank, 1);
    starts[scan_dim] = reverse ? shard_len - 1 : 0;
    limits[scan_dim] = starts[scan_dim] + 1;
    Shape boundary_shape = in_shape;
    boundary_shape.set_dimensions(scan_dim, 1);
    HloInstruction* boundary = b_.AddInstruction(HloInstruction::CreateSlice(
        boundary_shape, local_inputs[i], starts, limits, strides));
    boundary_seeds[i] = b_.AddInstruction(
        HloInstruction::CreateReshape(carry_shard_shapes[i], boundary));
    if (shard_len > 1) {
      starts[scan_dim] = reverse ? 0 : 1;
      limits[scan_dim] = starts[scan_dim] + shard_len - 1;
      rest_shapes[i] = in_shape;
      rest_shapes[i].set_dimensions(scan_dim, shard_len - 1);
      rest_slices[i] = b_.AddInstruction(HloInstruction::CreateSlice(
          rest_shapes[i], local_inputs[i], starts, limits, strides));
    }
  }
  if (shard_len == 1) {
    shard_totals = boundary_seeds;
  } else {
    std::vector<Shape> totals_shapes = rest_shapes;
    totals_shapes.insert(totals_shapes.end(), carry_shard_shapes.begin(),
                         carry_shard_shapes.end());
    HloInstruction* totals_scan = b_.AddInstruction(HloInstruction::CreateScan(
        ShapeUtil::MakeTupleShape(totals_shapes), rest_slices, boundary_seeds,
        slice_body, scan_dim, reverse, TRI_STATE_TRUE));
    for (int64_t i = 0; i < num_inputs; ++i) {
      shard_totals[i] = b_.AddInstruction(HloInstruction::CreateGetTupleElement(
          carry_shard_shapes[i], totals_scan, num_inputs + i));
    }
  }

  // Phase 2: all-gather the carry-sized shard totals along the scan mesh
  // axis (stacked on the scan dimension in shard order) and scan the stack
  // once. Inclusive prefix k is then the incoming carry of shard k+1 (k-1
  // for reverse scans), and the stack scan's final carry is the global
  // final carry, identical on every shard of the scan axis.
  std::vector<HloInstruction*> gathered(num_inputs);
  std::vector<Shape> gathered_shapes(num_inputs);
  for (int64_t i = 0; i < num_inputs; ++i) {
    Shape stacked_shape = shard_input_shapes[i];
    stacked_shape.set_dimensions(scan_dim, 1);
    HloInstruction* stacked = b_.AddInstruction(
        HloInstruction::CreateReshape(stacked_shape, shard_totals[i]));
    gathered[i] = state.partitioner->AllGatherShards(
        &b_, stacked, input_sharding, state.next_channel_id, {scan_dim},
        state.collective_ops_creator);
    gathered_shapes[i] = gathered[i]->shape();
  }
  std::vector<Shape> prefix_shapes = gathered_shapes;
  prefix_shapes.insert(prefix_shapes.end(), carry_shard_shapes.begin(),
                       carry_shard_shapes.end());
  HloInstruction* prefix_scan = b_.AddInstruction(HloInstruction::CreateScan(
      ShapeUtil::MakeTupleShape(prefix_shapes), gathered, local_inits,
      slice_body, scan_dim, reverse, TRI_STATE_TRUE));

  // Each shard's incoming carry: the neighbor shard's inclusive prefix, or
  // the original init on the boundary shard.
  const Shape scalar_s32 = ShapeUtil::MakeShape(S32, {});
  std::vector<HloInstruction*> ordinals =
      MakeTiledPartitionOrdinals(input_sharding, state.partition_id, &b_);
  HloInstruction* ordinal = ordinals[scan_dim];
  HloInstruction* zero = b_.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));
  HloInstruction* one = b_.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(1)));
  HloInstruction* neighbor;
  HloInstruction* boundary_ordinal;
  if (reverse) {
    HloInstruction* next = b_.AddInstruction(HloInstruction::CreateBinary(
        scalar_s32, HloOpcode::kAdd, ordinal, one));
    boundary_ordinal = b_.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR0<int32_t>(num_shards - 1)));
    neighbor = b_.AddInstruction(HloInstruction::CreateBinary(
        scalar_s32, HloOpcode::kMinimum, next, boundary_ordinal));
  } else {
    HloInstruction* prev = b_.AddInstruction(HloInstruction::CreateBinary(
        scalar_s32, HloOpcode::kSubtract, ordinal, one));
    boundary_ordinal = zero;
    neighbor = b_.AddInstruction(HloInstruction::CreateBinary(
        scalar_s32, HloOpcode::kMaximum, prev, zero));
  }
  HloInstruction* is_boundary = b_.AddInstruction(HloInstruction::CreateCompare(
      ShapeUtil::MakeShape(PRED, {}), ordinal, boundary_ordinal,
      ComparisonDirection::kEq));

  std::vector<HloInstruction*> incoming_carries(num_carries);
  for (int64_t i = 0; i < num_carries; ++i) {
    HloInstruction* prefixes =
        b_.AddInstruction(HloInstruction::CreateGetTupleElement(
            gathered_shapes[i], prefix_scan, i));
    Shape ds_shape = gathered_shapes[i];
    ds_shape.set_dimensions(scan_dim, 1);
    std::vector<HloInstruction*> ds_starts(rank, zero);
    ds_starts[scan_dim] = neighbor;
    HloInstruction* neighbor_prefix =
        b_.AddInstruction(HloInstruction::CreateDynamicSlice(
            ds_shape, prefixes, ds_starts, ds_shape.dimensions()));
    HloInstruction* neighbor_carry = b_.AddInstruction(
        HloInstruction::CreateReshape(carry_shard_shapes[i], neighbor_prefix));
    HloInstruction* pred_broadcast =
        b_.AddInstruction(HloInstruction::CreateBroadcast(
            ShapeUtil::ChangeElementType(carry_shard_shapes[i], PRED),
            is_boundary, {}));
    incoming_carries[i] = b_.AddInstruction(HloInstruction::CreateTernary(
        carry_shard_shapes[i], HloOpcode::kSelect, pred_broadcast,
        local_inits[i], neighbor_carry));
  }

  // Phase 3: rerun the shard-local scan seeded with the true incoming
  // carries; its outputs are the final per-shard outputs.
  std::vector<Shape> final_shapes = shard_input_shapes;
  final_shapes.insert(final_shapes.end(), carry_shard_shapes.begin(),
                      carry_shard_shapes.end());
  HloInstruction* final_scan = b_.AddInstruction(HloInstruction::CreateScan(
      ShapeUtil::MakeTupleShape(final_shapes), local_inputs, incoming_carries,
      slice_body, scan_dim, reverse, TRI_STATE_TRUE));

  std::vector<HloInstruction*> result_elements;
  result_elements.reserve(num_inputs + num_carries);
  for (int64_t i = 0; i < num_inputs; ++i) {
    result_elements.push_back(
        b_.AddInstruction(HloInstruction::CreateGetTupleElement(
            shard_input_shapes[i], final_scan, i)));
  }
  for (int64_t i = 0; i < num_carries; ++i) {
    result_elements.push_back(
        b_.AddInstruction(HloInstruction::CreateGetTupleElement(
            carry_shard_shapes[i], prefix_scan, num_inputs + i)));
  }
  HloInstruction* result =
      b_.AddInstruction(HloInstruction::CreateTuple(result_elements));

  std::vector<HloSharding> element_shardings;
  element_shardings.reserve(num_inputs + num_carries);
  for (int64_t i = 0; i < num_inputs; ++i) {
    element_shardings.push_back(input_sharding);
  }
  for (int64_t i = 0; i < num_carries; ++i) {
    element_shardings.push_back(carry_sharding);
  }
  result->set_sharding(HloSharding::Tuple(hlo->shape(), element_shardings));
  PartitionedHlo partitioned_scan(result, hlo->shape(), state);
  SetPartitionedHlo(hlo, partitioned_scan.Reshard(hlo->sharding()));
  return true;
}

absl::Status SpmdPartitioningVisitor::HandleScan(HloInstruction* hlo) {
  HloScanInstruction* scan = Cast<HloScanInstruction>(hlo);
  const HloSharding& sharding = hlo->sharding();
  if (sharding.IsSingleDevice()) {
    return DefaultAction(hlo);
  }
  // Scans with num_carries=0 and a single result are array shaped.
  if (!hlo->shape().IsTuple() || !sharding.IsTuple()) {
    return DefaultAction(hlo);
  }

  const int64_t scan_dim = scan->scan_dimension();
  const int64_t num_carries = scan->num_carries();
  const int64_t num_results = hlo->shape().tuple_shapes().size();
  const int64_t num_outputs = num_results - num_carries;
  const int64_t num_inputs = scan->inputs().size();
  if (num_inputs == 0 || num_inputs != num_outputs) {
    return DefaultAction(hlo);
  }

  // All outputs must share one sharding; the carries then use that sharding
  // with the scan dimension removed.
  HloSharding output_sharding = sharding.GetSubSharding(hlo->shape(), {0});
  for (int64_t i = 1; i < num_outputs; ++i) {
    if (output_sharding != sharding.GetSubSharding(hlo->shape(), {i})) {
      return DefaultAction(hlo);
    }
  }
  if (!output_sharding.IsTiled()) {
    return DefaultAction(hlo);
  }
  // Both paths below apply the output sharding to the scan inputs and derive
  // the carry sharding from it by removing the scan dimension, so they
  // support exactly the shape-preserving scan form: output k has input k's
  // shape, and every carry is an array of rank input_rank - 1. Everything
  // else (shape-changing scans, scalar or higher-rank or non-array carries)
  // is replicated, as it was before scan partitioning existed.
  const int64_t output_rank = hlo->shape().tuple_shapes(0).dimensions().size();
  for (int64_t i = 0; i < num_inputs; ++i) {
    if (!ShapeUtil::Compatible(hlo->shape().tuple_shapes(i),
                               scan->inputs()[i]->shape()) ||
        scan->inputs()[i]->shape().dimensions().size() != output_rank) {
      return DefaultAction(hlo);
    }
  }
  for (int64_t i = 0; i < num_carries; ++i) {
    const Shape& carry_shape = scan->inits()[i]->shape();
    if (!carry_shape.IsArray() ||
        carry_shape.dimensions().size() != output_rank - 1) {
      return DefaultAction(hlo);
    }
  }

  const Shape& input_shape = scan->inputs()[0]->shape();
  HloSharding input_sharding = output_sharding;
  if (input_sharding.dimension(scan_dim) != 1) {
    // Associative scans sharded on the scan dimension are partitioned in
    // place with a distributed parallel prefix.
    ABSL_ASSIGN_OR_RETURN(bool handled,
                     TryPartitionScanAlongScanDimension(hlo, output_sharding));
    if (handled) {
      return absl::OkStatus();
    }
    // Otherwise the scan runs shard-local with the scan dimension unsharded:
    // move its tiles to another dimension when possible, or partially
    // replicate them (mirroring HandleSort).
    if (std::optional<int64_t> picked_dim =
            hlo_sharding_util::GetFirstTargetDimToMoveShardingTiles(
                input_shape, input_sharding, scan_dim)) {
      input_sharding = hlo_sharding_util::MoveAndMergeShardingTiles(
          input_sharding, scan_dim, *picked_dim);
    } else {
      input_sharding = hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
          input_sharding, {scan_dim});
    }
  }
  if (!input_sharding.IsTiled()) {
    return DefaultAction(hlo);
  }
  const HloSharding carry_sharding =
      hlo_sharding_util::RemoveShapeDimensions(input_sharding, {scan_dim});

  // Rebuild the scan body for the per-shard slice shapes. If the body cannot
  // be rebuilt, fall back to replicating the scan.
  HloComputation* new_body = RebuildScanBodyForShards(
      scan, ScanShardBodyParamShapes(scan, input_sharding, carry_sharding));
  if (new_body == nullptr) {
    return DefaultAction(hlo);
  }

  std::vector<HloInstruction*> new_operands;
  new_operands.reserve(num_inputs + num_carries);
  for (int64_t i = 0; i < num_inputs; ++i) {
    new_operands.push_back(
        GetPartitionedHlo(hlo->operand(i)).Reshard(input_sharding).hlo());
  }
  for (int64_t i = 0; i < num_carries; ++i) {
    new_operands.push_back(GetPartitionedHlo(hlo->operand(num_inputs + i))
                               .Reshard(carry_sharding)
                               .hlo());
  }

  std::vector<HloSharding> element_shardings;
  element_shardings.reserve(num_results);
  for (int64_t i = 0; i < num_outputs; ++i) {
    element_shardings.push_back(input_sharding);
  }
  for (int64_t i = 0; i < num_carries; ++i) {
    element_shardings.push_back(carry_sharding);
  }
  HloSharding new_sharding =
      HloSharding::Tuple(hlo->shape(), element_shardings);

  HloInstruction* new_scan = b_.AddInstruction(hlo->CloneWithNewOperands(
      MakePartitionedShape(hlo->shape(), new_sharding), new_operands));
  new_scan->set_to_apply(new_body);
  new_scan->set_sharding(new_sharding);
  PartitionedHlo partitioned_scan(new_scan, hlo->shape(),
                                  MakePartitioningState());
  SetPartitionedHlo(hlo, partitioned_scan.Reshard(hlo->sharding()));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleSort(HloInstruction* hlo) {
  HloSharding sharding = hlo->sharding();
  int64_t input_count = 1;
  if (hlo->shape().IsTuple()) {
    input_count = hlo->shape().tuple_shapes().size();
    CHECK_GT(input_count, 0);
  }
  if (sharding.IsSingleDevice()) {
    std::vector<HloInstruction*> new_operands(input_count, nullptr);
    for (int64_t i = 0; i != input_count; ++i) {
      // Handle variadic sort sharding.
      HloSharding subsharding =
          hlo->sharding().IsTuple()
              ? hlo->sharding().GetSubSharding(hlo->shape(), {i})
              : hlo->sharding();
      CHECK(!subsharding.IsTuple() && subsharding.IsSingleDevice());
      new_operands[i] =
          GetPartitionedHlo(hlo->operand(i)).Reshard(subsharding).hlo();
    }
    auto clone = b_.AddInstruction(
        hlo->CloneWithNewOperands(hlo->shape(), new_operands));
    SetPartitionedHlo(hlo, clone);
    return absl::OkStatus();
  }
  // Special handling for sort in TopK when first operand partitioined at
  // sort dimension.
  if (std::optional<int64_t> k = GetKValueInTopKWhenPartitionSortDim(hlo)) {
    // When the first operand partitioned at sort dimension:
    //   1. Partition sort computation to different partitions;
    //   2. Slice TopK value and index from different partitions;
    //   3. Gather and replicate value and index from different partitions,
    //      the shape of replicated value and index will be
    //      [batch_size, ..., partition_count * k, ...];
    //   4. Final sort uses replicated value and index from different partitions
    //      as input.
    // GetTupleElement and Slice after the non-partitoned sort won't change
    // at this point, as HandleGetTupleElement and HandleSlice will update them.
    HloSortInstruction* sort = DynCast<HloSortInstruction>(hlo);
    const int64_t sort_dim = sort->sort_dimension();
    auto input = hlo->operand(0);
    auto index = hlo->operand(1);
    const HloSharding& input_sharding = input->sharding();
    const int64_t partition_count = input_sharding.dimension(sort_dim);
    const int64_t input_size = input->shape().dimensions(sort_dim);
    const auto element_type = input->shape().element_type();
    const auto index_type = index->shape().element_type();

    // Partition and pad input and index.
    // Pad input with minimal value.
    auto partitioned_input = GetPartitionedHlo(input).PadWithValue(
        CreateFirstWithType(element_type, &b_));
    // Pad index with max value.
    auto partitioned_index =
        GetPartitionedHlo(index)
            .Reshard(input_sharding)
            .PadWithValue(CreateLastWithType(index_type, &b_));

    // Each partition needs to do TopK separately, thus the base shape
    // becomes the padded shape.
    std::vector<int64_t> replicated_dimensions(
        input->shape().dimensions().begin(), input->shape().dimensions().end());
    replicated_dimensions[sort_dim] = RoundUpTo(input_size, partition_count);
    const Shape replicated_shape = ShapeUtil::MakeTupleShape(
        {ShapeUtil::MakeShape(element_type, replicated_dimensions),
         ShapeUtil::MakeShape(index_type, replicated_dimensions)});

    // Partition original topk to different shards.
    auto topk_sharding =
        input_sharding.GetTupleSharding(replicated_shape).value();
    auto shard_shape = MakePartitionedShape(replicated_shape, topk_sharding);
    auto topk = b_.AddInstruction(hlo->CloneWithNewOperands(
        shard_shape, {partitioned_input.hlo(), partitioned_index.hlo()}));

    // Get value from first sort.
    HloInstruction* value_gte =
        b_.AddInstruction(HloInstruction::CreateGetTupleElement(
            topk->shape().tuple_shapes(0), topk, 0));
    HloInstruction* index_gte =
        b_.AddInstruction(HloInstruction::CreateGetTupleElement(
            topk->shape().tuple_shapes(1), topk, 1));

    // Slice top K value from the first partitioned sort.
    replicated_dimensions[sort_dim] = *k * partition_count;
    auto slice_input = SliceFirstK(value_gte, &b_, sort_dim, *k);
    slice_input->set_sharding(input_sharding);
    PartitionedHlo partitioned_slice_input(
        slice_input, ShapeUtil::MakeShape(element_type, replicated_dimensions),
        MakePartitioningState());
    // Reshard value to be replicated.
    auto replicated_slice_input = partitioned_slice_input.Replicate().hlo();

    // Slice top K index from the first parttioned sort.
    auto slice_index = SliceFirstK(index_gte, &b_, sort_dim, *k);
    slice_index->set_sharding(input_sharding);
    PartitionedHlo partitioned_slice_index(
        slice_index, ShapeUtil::MakeShape(index_type, replicated_dimensions),
        MakePartitioningState());
    // Reshard value to be replicated.
    auto replicated_slice_index = partitioned_slice_index.Replicate().hlo();

    // Creates replicated sort to do TopK, the input is value and index pairs
    // from all the partitions.
    const Shape final_topk_shape = ShapeUtil::MakeTupleShape(
        {ShapeUtil::MakeShape(element_type, replicated_dimensions),
         ShapeUtil::MakeShape(index_type, replicated_dimensions)});
    HloInstruction* final_sort = b_.AddInstruction(HloInstruction::CreateSort(
        final_topk_shape, sort_dim,
        {replicated_slice_input, replicated_slice_index}, sort->to_apply(),
        sort->is_stable()));
    final_sort->set_sharding(
        HloSharding::Replicate().GetTupleSharding(final_sort->shape()).value());
    PartitionedHlo replicated_sort(final_sort, final_sort->shape(),
                                   MakePartitioningState());
    SetPartitionedHlo(hlo, replicated_sort.Reshard(hlo->sharding()));

    return absl::OkStatus();
  }
  auto sort = DynCast<HloSortInstruction>(hlo);
  auto sort_dim = sort->sort_dimension();
  VLOG(2) << "sort dim: " << sort_dim;
  auto cur_sharding = sharding;
  bool same_subsharding = true;
  if (sharding.IsTuple()) {
    cur_sharding = sharding.GetSubSharding(hlo->shape(), {0});
    for (int64_t i = 1; i != input_count; ++i) {
      if (cur_sharding != hlo->sharding().GetSubSharding(hlo->shape(), {i})) {
        same_subsharding = false;
        break;
      }
    }
  }
  auto subshape = hlo->operand(0)->shape();
  // If the sort is sharded along the sorting dimension, then we try to move the
  // sharding into another dimension and apply it to all operands if
  // -- operand rank is at least two
  // -- output tuple elements have the same sharding
  // -- the current sharding is tiled
  if (subshape.dimensions().size() > 1 && same_subsharding &&
      cur_sharding.IsTiled() && cur_sharding.dimension(sort_dim) != 1) {
    // Pick the new dimension to move the sharding into
    std::vector<HloInstruction*> new_operands;
    std::vector<HloSharding> new_shardings;
    std::optional<HloSharding> new_output_sharding;
    if (std::optional<int64_t> picked_dim =
            hlo_sharding_util::GetFirstTargetDimToMoveShardingTiles(
                subshape, cur_sharding, sort_dim)) {
      // We can move the sharding tiles from the sort dimension to the picked
      // dimension.
      auto new_sharding = hlo_sharding_util::MoveAndMergeShardingTiles(
          cur_sharding, sort_dim, *picked_dim);
      VLOG(2) << "Move sharding tiles from sort dim " << sort_dim
              << " to target dim " << *picked_dim << " to get the new sharding "
              << new_sharding.ToString();
      for (auto& operand : hlo->operands()) {
        new_operands.push_back(
            GetPartitionedHlo(operand).Reshard(new_sharding).hlo());
        new_shardings.push_back(new_sharding);
      }
      new_output_sharding = new_sharding;
      if (sharding.IsTuple()) {
        new_output_sharding = HloSharding::Tuple(sort->shape(), new_shardings);
      }
    } else {
      // AllGather the sort dim.
      auto new_sharding =
          hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(cur_sharding,
                                                                   {sort_dim});
      for (auto& operand : hlo->operands()) {
        new_operands.push_back(
            GetPartitionedHlo(operand).Reshard(new_sharding).hlo());
        new_shardings.push_back(new_sharding);
      }
      new_output_sharding = new_sharding;
      if (sharding.IsTuple()) {
        new_output_sharding = HloSharding::Tuple(sort->shape(), new_shardings);
      }
    }
    auto final_sort = b_.AddInstruction(hlo->CloneWithNewOperands(
        MakePartitionedShape(sort->shape(), *new_output_sharding),
        new_operands));
    final_sort->set_sharding(*new_output_sharding);
    PartitionedHlo psort(final_sort, sort->shape(), MakePartitioningState());
    SetPartitionedHlo(sort, psort.Reshard(sort->sharding()));
    return absl::OkStatus();
  }
  if (hlo->shape().IsTuple()) {
    // Check that all elements are sharded in the same way.
    if (hlo->shape().tuple_shapes().size() == 0) {
      return DefaultAction(hlo);
    }
    sharding = hlo->sharding().GetSubSharding(hlo->shape(), {0});
    for (int64_t i = 1; i < hlo->operand_count(); ++i) {
      if (sharding != hlo->sharding().GetSubSharding(hlo->shape(), {i})) {
        return DefaultAction(hlo);
      }
    }
  }
  if (sharding.IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }
  for (int64_t dim : hlo->dimensions()) {
    if (sharding.dimension(dim) > 1) {
      return DefaultAction(hlo);
    }
  }
  // Reshard operands to the same as the output.
  std::vector<HloInstruction*> new_operands;
  for (HloInstruction* operand : hlo->operands()) {
    new_operands.push_back(GetPartitionedHlo(operand).Reshard(sharding).hlo());
  }
  SetPartitionedHlo(
      hlo,
      b_.AddInstruction(hlo->CloneWithNewOperands(
          MakePartitionedShape(hlo->shape(), hlo->sharding()), new_operands)));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleTranspose(HloInstruction* hlo) {
  const HloSharding& sharding = hlo->sharding();
  if (sharding.IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }

  std::vector<int64_t> inverse_dimensions(hlo->shape().dimensions().size());
  for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
    inverse_dimensions[hlo->dimensions(i)] = i;
  }
  auto desired_operand_sharding =
      hlo_sharding_util::TransposeSharding(sharding, inverse_dimensions);

  auto operand = GetPartitionedHlo(hlo->operand(0))
                     .Reshard(desired_operand_sharding)
                     .hlo();
  SetPartitionedHlo(
      hlo,
      b_.AddInstruction(hlo->CloneWithNewOperands(
          MakePartitionedShape(hlo->shape(), hlo->sharding()), {operand})));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleReshape(HloInstruction* hlo) {
  if (hlo->sharding().IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }

  // Convert NamedSharding to V2. This is necessary because
  // `hlo_sharding_util::ReshapeSharding` and `PropagateShardingThroughReshape`
  // do not yet support NamedSharding.
  // Instead of converting shardings in utilities we convert them here to avoid
  // multiple conversions.
  const HloSharding& sharding =
      hlo->sharding().UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(hlo->sharding().named_sharding())
          : hlo->sharding();

  const Shape& in_shape = hlo->operand(0)->shape();
  const Shape& out_shape = hlo->shape();
  auto operand = GetPartitionedHlo(hlo->operand(0));

  const HloSharding& operand_sharding =
      operand.sharding().UseNamedShardingLeaf()
          ? HloSharding::V3ToV2Sharding(operand.sharding().named_sharding())
          : operand.sharding();

  std::vector<std::pair<const HloSharding, const HloSharding>> sharding_pairs;
  auto insert_sharding_pair = [&](const HloSharding& in_sharding,
                                  const HloSharding& out_sharding) {
    if (in_sharding.NumTiles() == out_sharding.NumTiles()) {
      sharding_pairs.push_back({in_sharding, out_sharding});
    }
  };

  if (std::optional<HloSharding> in_sharding =
          hlo_sharding_util::ReshapeSharding(out_shape, in_shape, sharding)) {
    insert_sharding_pair(std::move(*in_sharding), sharding);
  }
  const bool enable_enzyme_comms_opt =
      module_->config().debug_options().xla_enable_enzyme_comms_opt();
  if (std::optional<HloSharding> out_sharding =
          hlo_sharding_util::ReshapeSharding(in_shape, out_shape,
                                             operand_sharding)) {
    if (enable_enzyme_comms_opt &&
        operand_sharding.NumTiles() == out_sharding->NumTiles()) {
      // Keeping `operand_sharding` avoids a round-trip reverse reshape that
      // can pick a different size-1 dimension and trigger a redundant reshard.
      insert_sharding_pair(operand_sharding, std::move(*out_sharding));
    } else if (std::optional<HloSharding> in_sharding =
                   hlo_sharding_util::ReshapeSharding(out_shape, in_shape,
                                                      *out_sharding)) {
      // `in_sharding` and `operand_sharding` may be different.
      insert_sharding_pair(std::move(*in_sharding), std::move(*out_sharding));
    }
  }

  if (!sharding_pairs.empty()) {
    // Prefer a zero-reshard pair when the reverse-inferred pair requires
    // resharding the input (e.g., ambiguous size-1 dimensions).
    int64_t chosen_idx = 0;
    if (enable_enzyme_comms_opt && sharding_pairs.size() == 2 &&
        sharding_pairs[0].first != operand_sharding &&
        sharding_pairs[1].first == operand_sharding &&
        sharding_pairs[1].second == sharding) {
      chosen_idx = 1;
    }
    const auto& [in_sharding, out_sharding] = sharding_pairs[chosen_idx];
    PartitionedHlo reshard_input = operand.Reshard(in_sharding);
    HloInstruction* reshape = b_.AddInstruction(hlo->CloneWithNewOperands(
        MakePartitionedShape(hlo->shape(), out_sharding),
        {reshard_input.hlo()}));
    reshape->set_sharding(out_sharding);
    PartitionedHlo reshard_reshape =
        PartitionedHlo(reshape, hlo->shape(), MakePartitioningState())
            .Reshard(sharding);
    SetPartitionedHlo(hlo, reshard_reshape.hlo());

    if (chosen_idx == 0 && sharding_pairs.size() == 2 &&
        sharding_pairs[1].first == operand_sharding &&
        sharding_pairs[1].second != sharding) {
      // The first pair is used above. We add a reshard cache with the second
      // pair.
      const auto& out_sharding_cache = sharding_pairs[1].second;
      HloInstruction* reshape = b_.AddInstruction(hlo->CloneWithNewOperands(
          MakePartitionedShape(hlo->shape(), out_sharding_cache),
          {operand.hlo()}));
      reshape->set_sharding(out_sharding_cache);
      reshard_reshape.AddReshardCache(
          out_sharding_cache,
          PartitionedHlo(reshape, hlo->shape(), MakePartitioningState()));
    }
    return absl::OkStatus();
  }

  auto shard_reshape =
      [](PartitionedHlo& operand, const HloSharding& sharding,
         const Shape& base_shape) -> absl::StatusOr<HloInstruction*> {
    auto replicate = [&] {
      HloInstruction* rep = operand.Replicate().hlo();
      HloInstruction* reshape = operand.state().b->AddInstruction(
          HloInstruction::CreateReshape(base_shape, rep));
      reshape->set_sharding(HloSharding::Replicate());
      return PartitionedHlo(reshape, base_shape, operand.state())
          .Reshard(sharding)
          .hlo();
    };
    const HloSharding& operand_sharding =
        operand.sharding().UseNamedShardingLeaf()
            ? HloSharding::V3ToV2Sharding(operand.sharding().named_sharding())
            : operand.sharding();

    // Check if operand sharding and sharding have the same number of tiles.
    if (operand_sharding.NumTiles() != sharding.NumTiles()) {
      return replicate();
    }

    // Try use halo exchange for certain split-dim/merge-dims cases.
    // ReshapeSharding failed in these cases probably due to uneven
    // partitioning, where halo exchange could help. Specifically we check the
    // following conditions to detect supported cases: 1) Both input and output
    // are partitioned on one dimension. 2) The combined size of dimensions
    // before the partitioned dimension are the same on input and output. This
    // means we don't need to consider the major dimensions. 3) Let A = the
    // input size on the partitioned dimension, and
    //        B = the output size on the partitioned dimension; then
    //    either A % B == 0 (split dim) or B % A == 0 (merge dims).
    auto maybe_input_sharded_dim = UniqueTiledDim(operand_sharding);
    auto maybe_output_sharded_dim = UniqueTiledDim(sharding);
    if (!maybe_input_sharded_dim || !maybe_output_sharded_dim) {
      return replicate();
    }
    int64_t input_sharded_dim = *maybe_input_sharded_dim;
    int64_t output_sharded_dim = *maybe_output_sharded_dim;
    // Check that the major dims before the sharded dim have the same total size
    // for input and output.
    int64_t input_major_dims_size = 1;
    for (int64_t i = 0; i < input_sharded_dim; ++i) {
      input_major_dims_size *= operand.base_shape().dimensions(i);
    }
    int64_t output_major_dims_size = 1;
    for (int64_t i = 0; i < output_sharded_dim; ++i) {
      output_major_dims_size *= base_shape.dimensions(i);
    }
    if (input_major_dims_size != output_major_dims_size) {
      return replicate();
    }
    // Fix potential device ordering mismatch in tile assignment.
    auto new_input_tile_assignment =
        sharding.tile_assignment().Reshape(operand_sharding.dimensions());
    auto aligned_sharding =
        sharding.ReplicateOnLastTileDim()
            ? HloSharding::PartialTile(new_input_tile_assignment)
            : HloSharding::Tile(new_input_tile_assignment);
    operand = operand.Reshard(aligned_sharding);
    auto replication_count =
        sharding.ReplicateOnLastTileDim() ? sharding.dimensions().back() : 1;

    int64_t input_dim_size = operand.base_shape().dimensions(input_sharded_dim);
    int64_t output_dim_size = base_shape.dimensions(output_sharded_dim);
    auto input_shard_shape =
        MakePartitionedShape(operand.base_shape(), operand.sharding());
    auto output_shard_shape = MakePartitionedShape(base_shape, sharding);
    if (input_dim_size % output_dim_size == 0) {
      // Split dim.
      int64_t split_factor = input_dim_size / output_dim_size;
      int64_t output_shard_size =
          output_shard_shape.dimensions(output_sharded_dim);
      // Use halo exchange to fix misaligned data.
      Window window;
      for (int64_t i = 0; i < base_shape.dimensions().size(); ++i) {
        WindowDimension* dim = window.add_dimensions();
        dim->set_size(1);
        dim->set_stride(1);
        dim->set_window_dilation(1);
        dim->set_window_reversal(false);
        dim->set_base_dilation(1);
        dim->set_padding_low(0);
        if (i == input_sharded_dim) {
          dim->set_padding_high(output_shard_size * split_factor *
                                    sharding.num_devices() / replication_count -
                                input_dim_size);
        } else {
          dim->set_padding_high(0);
        }
      }

      auto reshard_operand = operand.ReshardAsWindowedInput(
          window, operand.sharding(),
          CreateZero(ShapeUtil::MakeShape(base_shape.element_type(), {}),
                     operand.state().b),
          /*mask_invalid_region=*/false);
      if (!reshard_operand.has_value()) {
        return replicate();
      }
      TF_RET_CHECK(!reshard_operand->dynamic_slice_index_on_output.has_value());
      CHECK_EQ(
          reshard_operand->sharded_input->shape().dimensions(input_sharded_dim),
          output_shard_size * split_factor);
      return operand.state().b->AddInstruction(HloInstruction::CreateReshape(
          output_shard_shape, reshard_operand->sharded_input));
    }
    if (output_dim_size % input_dim_size == 0) {
      // Merge dims.
      int64_t merge_factor = output_dim_size / input_dim_size;
      // First reshape locally. (The sharded dimension could include padded
      // data.)
      auto tmp_shard_shape = output_shard_shape;
      tmp_shard_shape.set_dimensions(
          output_sharded_dim,
          input_shard_shape.dimensions(input_sharded_dim) * merge_factor);
      auto tmp_reshape = operand.state().b->AddInstruction(
          HloInstruction::CreateReshape(tmp_shard_shape, operand.hlo()));
      tmp_reshape->set_sharding(sharding);
      auto tmp_full_shape = tmp_shard_shape;
      tmp_full_shape.set_dimensions(
          output_sharded_dim, tmp_shard_shape.dimensions(output_sharded_dim) *
                                  sharding.num_devices() / replication_count);
      auto tmp_output =
          PartitionedHlo(tmp_reshape, tmp_full_shape, operand.state());

      // Use halo exchange to fix misaligned data.
      Window window;
      for (int64_t i = 0; i < tmp_shard_shape.dimensions().size(); ++i) {
        WindowDimension* dim = window.add_dimensions();
        dim->set_size(1);
        dim->set_stride(1);
        dim->set_window_dilation(1);
        dim->set_window_reversal(false);
        dim->set_base_dilation(1);
        dim->set_padding_low(0);
        if (i == output_sharded_dim) {
          dim->set_padding_high(output_dim_size -
                                tmp_shard_shape.dimensions(output_sharded_dim) *
                                    sharding.num_devices() / replication_count);
        } else {
          dim->set_padding_high(0);
        }
      }

      auto reshard_output = tmp_output.ReshardAsWindowedInput(
          window, sharding,
          CreateZero(ShapeUtil::MakeShape(base_shape.element_type(), {}),
                     operand.state().b),
          /*mask_invalid_region=*/false);
      if (!reshard_output.has_value()) {
        return replicate();
      }
      TF_RET_CHECK(!reshard_output->dynamic_slice_index_on_output.has_value());
      CHECK_EQ(
          reshard_output->sharded_input->shape().dimensions(output_sharded_dim),
          output_shard_shape.dimensions(output_sharded_dim));
      return reshard_output->sharded_input;
    }
    return replicate();
  };

  // Try to use PropagateShardingThroughReshape to find compatible dimensions,
  // then group them and recursively partition other dimensions.
  std::function<absl::StatusOr<HloInstruction*>(
      PartitionedHlo&, const HloSharding&, const Shape&)>
      recursive_shard =
          [&](PartitionedHlo& operand, const HloSharding& sharding,
              const Shape& base_shape) -> absl::StatusOr<HloInstruction*> {
    const HloSharding& operand_sharding =
        operand.sharding().UseNamedShardingLeaf()
            ? HloSharding::V3ToV2Sharding(operand.sharding().named_sharding())
            : operand.sharding();
    const Shape& operand_base_shape = operand.base_shape();
    HloSharding propagated = hlo_sharding_util::PropagateShardingThroughReshape(
        operand_base_shape, base_shape, operand_sharding);
    if (propagated.IsTiled()) {
      // We should be able to call ReshapeSharding in the reverse direction to
      // get an operand sharding that's fully compatible with propagated. This
      // helps us find the compatible dimensions on the operand.
      auto operand_propagated_back = hlo_sharding_util::ReshapeSharding(
          base_shape, operand_base_shape, propagated);
      std::vector<int64_t> operand_group_dims;
      if (!operand_propagated_back.has_value()) {
        // Unlikely, but if certain case is not implemented properly in
        // ReshapeSharding we fallback to shard_reshape().
        return shard_reshape(operand, sharding, base_shape);
      }
      CHECK(operand_propagated_back->IsTiled());
      Shape inner_operand_base_shape = operand_base_shape;
      for (int64_t i = 0; i < operand_base_shape.dimensions().size(); ++i) {
        if (operand_propagated_back->dimension(i) > 1) {
          operand_group_dims.push_back(i);
          inner_operand_base_shape.set_dimensions(
              i, operand.hlo()->shape().dimensions(i));
        }
      }
      Shape inner_base_shape = base_shape;
      // If original output sharding is compatible with propagated in all tiled
      // dims, but is more sharded more ways, we use that instead of propagated.
      bool use_original_output_sharding =
          sharding.NumTiles() > propagated.NumTiles();
      std::vector<int64_t> output_group_dims;
      for (int64_t i = 0; i < inner_base_shape.dimensions().size(); ++i) {
        int64_t num_shards = propagated.dimension(i);
        if (num_shards > 1) {
          inner_base_shape.set_dimensions(
              i, CeilOfRatio(base_shape.dimensions(i), num_shards));
          output_group_dims.push_back(i);
          if (num_shards != sharding.dimension(i)) {
            use_original_output_sharding = false;
          }
        }
      }
      auto operand_group = hlo_sharding_util::GroupShardingOnDims(
          operand_sharding, operand_group_dims);
      auto output_group = hlo_sharding_util::GroupShardingOnDims(
          use_original_output_sharding ? sharding : propagated,
          output_group_dims);
      if (use_original_output_sharding) {
        output_group = AlignGroupsWith(std::move(output_group), operand_group);
      }
      auto inner_state = CreatePerGroupPartitioningState(
          operand.state(), operand_group.device_groups, operand.state().b);
      HloInstruction* inner_operand_hlo =
          b_.AddInstruction(HloInstruction::CreateUnary(
              operand.hlo()->shape(), HloOpcode::kCopy, operand.hlo()));
      inner_operand_hlo->set_sharding(operand_group.sharding);
      auto inner_operand = PartitionedHlo(
          inner_operand_hlo, inner_operand_base_shape, inner_state);
      ABSL_ASSIGN_OR_RETURN(HloInstruction * reshape,
                       recursive_shard(inner_operand, output_group.sharding,
                                       inner_base_shape));
      reshape->set_sharding(hlo_sharding_util::UngroupSharding(output_group));
      return PartitionedHlo(reshape, base_shape, operand.state())
          .Reshard(sharding)
          .hlo();
    }
    return shard_reshape(operand, sharding, base_shape);
  };
  ABSL_ASSIGN_OR_RETURN(HloInstruction * partitioned,
                   recursive_shard(operand, sharding, hlo->shape()));
  SetPartitionedHlo(hlo, partitioned);
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleIota(HloInstruction* hlo) {
  const HloSharding& sharding = hlo->sharding();
  if (sharding.IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }

  SetPartitionedHlo(hlo, [&] {
    int64_t dimension = Cast<HloIotaInstruction>(hlo)->iota_dimension();
    const Shape shard = MakePartitionedShape(hlo->shape(), sharding);
    const PrimitiveType type = shard.element_type();
    const PrimitiveType comp = ShapeUtil::ElementIsComplex(shard)
                                   ? primitive_util::ComplexComponentType(type)
                                   : type;
    // Compute local iota and partition offset in an exact integer type before a
    // single conversion when values exceed float significand precision or zero
    // is unrepresentable.
    const int64_t dim_size =
        shard.dimensions(dimension) * sharding.dimension(dimension);
    const Shape iota_shape =
        (sharding.dimension(dimension) > 1 &&
         primitive_util::IsFloatingPointType(comp) &&
         (!primitive_util::HasPositiveZero(comp) ||
          dim_size > (int64_t{1} << primitive_util::SignificandWidth(comp))))
            ? ShapeUtil::ChangeElementType(shard, GetOffsetType({dim_size}))
            : shard;
    HloInstruction* iota =
        b_.AddInstruction(HloInstruction::CreateIota(iota_shape, dimension));

    if (sharding.dimension(dimension) > 1) {
      const int64_t dims_for_offset[] = {dimension};
      HloInstruction* offset = MakePartitionOffsets(
          hlo->shape(), sharding, MakePartitioningState().partition_id, &b_,
          iota->shape().element_type(), dims_for_offset)[dimension];
      HloInstruction* broadcast = b_.AddInstruction(
          HloInstruction::CreateBroadcast(iota->shape(), offset, {}));
      HloInstruction* add = b_.AddInstruction(HloInstruction::CreateBinary(
          iota->shape(), HloOpcode::kAdd, iota, broadcast));
      return iota_shape.element_type() == type
                 ? add
                 : b_.AddInstruction(HloInstruction::CreateConvert(shard, add));
    }

    return iota;
  });

  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleSingleDevice(
    const HloInstruction* hlo) {
  int64_t device = hlo->sharding().GetUniqueDevice();
  const HloSharding sharding = HloSharding::SingleDevice(device);

  std::vector<HloInstruction*> resharded_operands;
  resharded_operands.reserve(hlo->operand_count());
  for (const HloInstruction* old_operand : hlo->operands()) {
    resharded_operands.push_back(
        GetPartitionedHlo(old_operand).Reshard(sharding).hlo());
  }
  HloInstruction* operand = PackFlatTuple(resharded_operands, &b_);

  auto on_device = b_.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<uint32_t>(device)));
  auto pred = b_.AddInstruction(HloInstruction::CreateCompare(
      ShapeUtil::MakeShape(PRED, {}), MakePartitioningState().partition_id,
      on_device, ComparisonDirection::kEq));

  SpmdBuilder true_b("true_computation", visiting_hlo_);
  HloComputation* true_computation;
  {
    HloInstruction* param =
        true_b.AddInstruction(HloInstruction::CreateParameter(
            /*parameter_number=*/0, operand->shape(), "true_branch_param"));
    std::vector<HloInstruction*> new_operands =
        UnpackFlatTuple(param, resharded_operands, &true_b);
    auto root = true_b.AddInstruction(
        hlo->CloneWithNewOperands(hlo->shape(), new_operands));
    true_computation = module_->AddEmbeddedComputation(true_b.Build(root));
  }

  SpmdBuilder false_b("false_computation", visiting_hlo_);
  HloComputation* false_computation;
  {
    false_b.AddInstruction(HloInstruction::CreateParameter(
        /*parameter_number=*/0, operand->shape(), "false_branch_param"));
    auto root = CreateZero(hlo->shape(), &false_b);
    false_computation = module_->AddEmbeddedComputation(false_b.Build(root));
  }

  SetPartitionedHlo(hlo, b_.AddInstruction(HloInstruction::CreateConditional(
                             hlo->shape(), pred, operand, true_computation,
                             operand, false_computation)));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleAllReduce(HloInstruction* hlo) {
  if (hlo->IsCrossReplicaAllReduce() && hlo->operand_count() == 1) {
    return HandleElementwise(hlo);
  }
  if (hlo->channel_id()) {
    TF_RET_CHECK(hlo->operand_count() == 1)
        << "SPMD partitioner supports only single-operand allreduce in manual "
           "partitioning mode.";
    if (hlo->sharding().IsManual() || hlo->sharding().IsReplicated()) {
      return HandleElementwise(hlo);
    }
    TF_RET_CHECK(hlo->sharding().IsManualSubgroup())
        << "Cross-partition allreduce must be in (partial) manual partitioning "
           "mode.";
    auto* ar = Cast<HloAllReduceInstruction>(hlo);
    TF_RET_CHECK(ar->use_global_device_ids())
        << "Cross-partition allreduce in partial manual partitioning mode must "
           "use global device IDs.";
    std::vector<int64_t> partition_to_group_id(hlo->sharding().num_devices());
    HloSharding tile_based_sharding =
        hlo->sharding().UseNamedShardingLeaf()
            ? HloSharding::V3ToV2Sharding(hlo->sharding().named_sharding())
            : hlo->sharding();
    tile_based_sharding.EachTile(
        [&](absl::Span<const int64_t> indices, int64_t partition) {
          int64_t group_id = 0;
          for (int64_t i = 0; i < indices.size(); ++i) {
            if (i == tile_based_sharding.SubgroupManualDim()) {
              continue;
            }
            group_id *= tile_based_sharding.dimension(i);
            group_id += indices[i];
          }
          partition_to_group_id[partition] = group_id;
        });
    for (const auto& group : ar->replica_groups()) {
      int64_t first_partition = group.replica_ids(0) % num_partitions_;
      for (int64_t device : group.replica_ids()) {
        int64_t partition = device % num_partitions_;
        if (partition_to_group_id[partition] !=
            partition_to_group_id[first_partition]) {
          return InvalidArgumentStrCat(
              "Manual all-reduce across devices that belong to different "
              "manual subgroups: ",
              ar->ToString());
        }
      }
    }
    return HandleElementwise(hlo);
  }
  return DefaultAction(hlo);
}

absl::Status SpmdPartitioningVisitor::HandleBitcastConvert(
    HloInstruction* hlo) {
  const Shape& input_shape = hlo->operand(0)->shape();
  const Shape& output_shape = hlo->shape();
  if (input_shape.dimensions().size() == output_shape.dimensions().size()) {
    return HandleElementwise(hlo);
  }

  if (hlo->sharding().IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }
  PartitionedHlo& operand = GetPartitionedHlo(hlo->operand(0));
  HloSharding temp_input_sharding = HloSharding::Replicate();
  HloSharding temp_output_sharding = HloSharding::Replicate();
  if (input_shape.dimensions().size() > output_shape.dimensions().size()) {
    CHECK_EQ(input_shape.dimensions_size(), output_shape.dimensions_size() + 1);
    std::vector<int64_t> extra_dim = {output_shape.dimensions_size()};
    temp_input_sharding =
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            operand.sharding(), extra_dim);
    temp_output_sharding = hlo_sharding_util::RemoveShapeDimensions(
        temp_input_sharding, extra_dim);
  } else {
    CHECK_EQ(input_shape.dimensions_size() + 1, output_shape.dimensions_size());
    std::vector<int64_t> extra_dim = {input_shape.dimensions_size()};
    temp_output_sharding =
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            hlo->sharding(), extra_dim);
    temp_input_sharding = hlo_sharding_util::RemoveShapeDimensions(
        temp_output_sharding, extra_dim);
  }
  Shape temp_output_shape =
      MakePartitionedShape(output_shape, temp_output_sharding);
  HloInstruction* temp_output = b_.AddInstruction(hlo->CloneWithNewOperands(
      temp_output_shape, {operand.Reshard(temp_input_sharding).hlo()}));
  temp_output->set_sharding(temp_output_sharding);
  SetPartitionedHlo(
      hlo, PartitionedHlo(temp_output, hlo->shape(), MakePartitioningState())
               .Reshard(hlo->sharding()));
  return absl::OkStatus();
}

namespace {

// If `hlo` broadcasts a `reshape` into sharded size-1 output dimensions whose
// device placement matches `reshape`'s input via `ReshapeSharding`, reshapes
// the partitioned input directly to avoid replicating those size-1 dimensions.
// Partitions with tile index > 0 along a sharded size-1 output dimension hold
// only out-of-bounds padding.
HloInstruction* TryPartitionBroadcastThroughReshape(
    const HloInstruction* hlo, const Shape& output_shard_shape,
    const PartitionedHlo& source_operand, SpmdBuilder* b) {
  const Shape& output_shape = hlo->shape();
  const HloSharding& output_sharding = hlo->sharding();
  const HloInstruction* reshape = hlo->operand(0);
  const HloInstruction* source = reshape->operand(0);
  if (!output_sharding.IsTiled() ||
      output_sharding.HasNonReplicatedSubgroup() || output_shape.is_dynamic() ||
      ShapeUtil::IsZeroElementArray(output_shape) ||
      !absl::c_is_sorted(hlo->dimensions()) ||
      hlo->has_frontend_attribute(sdy::kHasUnreducedAxes) ||
      reshape->has_frontend_attribute(sdy::kHasUnreducedAxes) ||
      !reshape->control_predecessors().empty() ||
      !reshape->control_successors().empty() || source->shape().is_dynamic() ||
      source->has_frontend_attribute(sdy::kHasUnreducedAxes)) {
    return nullptr;
  }

  const HloSharding& source_sharding = source_operand.sharding();
  if (!source_sharding.IsTiled() ||
      source_sharding.HasNonReplicatedSubgroup()) {
    return nullptr;
  }

  // Keep original broadcast dims plus sharded size-1 output dims; replicate all
  // remaining broadcast dims.
  const HloSharding output_v2 = HloSharding::V3ToV2Sharding(output_sharding);
  absl::InlinedVector<int64_t, 8> kept_dims;
  absl::InlinedVector<int64_t, 8> replicated_dims;
  DimensionVector mid_dims;
  DimensionVector local_mid_dims;
  bool has_sharded_unit_new_dim = false;
  for (int64_t i = 0; i < output_shape.dimensions().size(); ++i) {
    const bool is_bcast_dim = absl::c_linear_search(hlo->dimensions(), i);
    const bool is_sharded_unit =
        output_shape.dimensions(i) == 1 && output_v2.dimension(i) > 1;
    if (is_bcast_dim || is_sharded_unit) {
      kept_dims.push_back(i);
      mid_dims.push_back(output_shape.dimensions(i));
      local_mid_dims.push_back(output_shard_shape.dimensions(i));
      has_sharded_unit_new_dim |= !is_bcast_dim;
    } else {
      replicated_dims.push_back(i);
    }
  }
  if (!has_sharded_unit_new_dim) {
    return nullptr;
  }

  const Shape mid_shape =
      ShapeUtil::MakeShape(output_shape.element_type(), mid_dims);
  const HloSharding mid_v2 = hlo_sharding_util::RemoveShapeDimensions(
      hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(output_v2,
                                                               replicated_dims),
      replicated_dims);
  const HloSharding source_v2 = HloSharding::V3ToV2Sharding(source_sharding);
  if (!mid_v2.IsTiled() || source_v2.NumTiles() != mid_v2.NumTiles() ||
      hlo_sharding_util::ReshapeSharding(source->shape(), mid_shape,
                                         source_v2) != mid_v2) {
    return nullptr;
  }

  const Shape local_mid_shape =
      ShapeUtil::MakeShape(output_shard_shape.element_type(), local_mid_dims);
  if (ShapeUtil::ElementsIn(source_operand.hlo()->shape()) !=
      ShapeUtil::ElementsIn(local_mid_shape)) {
    return nullptr;
  }

  HloInstruction* local_mid =
      ShapeUtil::SameDimensions(source_operand.hlo()->shape(), local_mid_shape)
          ? source_operand.hlo()
          : b->AddInstruction(HloInstruction::CreateReshape(
                local_mid_shape, source_operand.hlo()));
  return b->AddInstruction(HloInstruction::CreateBroadcast(
      output_shard_shape, local_mid, kept_dims));
}

}  // namespace

absl::Status SpmdPartitioningVisitor::HandleBroadcast(HloInstruction* hlo) {
  if (hlo->sharding().IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }

  auto output_shard_shape = MakePartitionedShape(hlo->shape(), hlo->sharding());
  if (module_->config().debug_options().xla_enable_enzyme_comms_opt() &&
      visiting_hlo_sharding_ == nullptr &&
      hlo->operand(0)->opcode() == HloOpcode::kReshape) {
    if (HloInstruction* result = TryPartitionBroadcastThroughReshape(
            hlo, output_shard_shape,
            GetPartitionedHlo(hlo->operand(0)->operand(0)), &b_)) {
      SetPartitionedHlo(hlo, result);
      return absl::OkStatus();
    }
  }

  auto& operand = GetPartitionedHlo(hlo->operand(0));

  // Tiled output.
  std::vector<int64_t> new_dims;
  for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
    if (!absl::c_linear_search(hlo->dimensions(), i)) {
      new_dims.push_back(i);
    }
  }
  auto desired_input_sharding = hlo_sharding_util::RemoveShapeDimensions(
      hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(hlo->sharding(),
                                                               new_dims),
      new_dims);
  auto input = operand.Reshard(desired_input_sharding).hlo();
  SetPartitionedHlo(hlo, b_.AddInstruction(hlo->CloneWithNewOperands(
                             output_shard_shape, {input})));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleConstant(HloInstruction* hlo) {
  const Literal& literal = hlo->literal();
  if (literal.shape().IsTuple() ||
      (!hlo->sharding().IsReplicatedOrSingleDevice() &&
       (!EvenlyPartitions(hlo->shape(), hlo->sharding()) ||
        !literal.IsAllFirst()))) {
    return DefaultAction(hlo);
  }

  if (hlo->sharding().IsReplicatedOrSingleDevice()) {
    SetPartitionedHlo(hlo, b_.AddInstruction(hlo->Clone()));
    return absl::OkStatus();
  }

  TF_RET_CHECK(literal.IsAllFirst());
  auto shard_shape = MakePartitionedShape(hlo->shape(), hlo->sharding());
  ABSL_ASSIGN_OR_RETURN(Literal shard_literal, Literal::Make(shard_shape));
  if (shard_literal.element_count() > 0) {
    primitive_util::ByteWidthTypeSwitch(
        [&](auto type) {
          using NativeT = primitive_util::NativeTypeOf<type>;
          const NativeT first =
              *static_cast<const NativeT*>(literal.untyped_data());
          absl::Span<NativeT> dest(
              static_cast<NativeT*>(shard_literal.untyped_data()),
              shard_literal.element_count());
          absl::c_fill(dest, first);
        },
        literal.shape().element_type());
  }
  auto constant = b_.AddInstruction(
      HloInstruction::CreateConstant(std::move(shard_literal)));
  *constant->mutable_shape() = shard_shape;

  SetPartitionedHlo(hlo, constant);
  return absl::OkStatus();
}

// Rewrites a replicated dynamic-slice from an operand that is tiled only along
// a single slicing dimension into a single-slice collective broadcast.
//
// The targeted pattern is intentionally narrow:
//
//   operand: T[N, ...] sharded as {devices=[P,1,...]<=[P]}
//   index:   s32[] replicated
//   result = dynamic-slice(operand, index, 0, ...),
//            dynamic_slice_sizes={1, ..., ...}, sharding={replicated}
//
// Without this rewrite, producing the replicated result generally reshares the
// whole operand first, which becomes an all-gather of T[N, ...]. Instead, this
// helper computes the clamped global index, derives the owning tile as
// `owner = clamped_index / shard_size`, slices the local shard at
// `local_index = clamped_index % shard_size`, and then builds:
//
//   conditional(owner,
//     branch 0: collective-broadcast(local_slice),  // source is tile 0
//     branch 1: collective-broadcast(local_slice),  // source is tile 1
//     ...)
//
// Each branch's replica group lists the owning partition first. Collective
// broadcast therefore forwards only that partition's local one-element slice to
// every partition, yielding the same replicated result without all-gathering
// the full operand.
//
// Keep the guard conditions conservative. The rewrite relies on one-to-one
// ownership between tiles of the slicing dimension and partitions: no tuple
// shapes, one slicing dimension of size 1, scalar S32 index, no partial
// replication or other subgroups, no sharding on non-slicing dimensions, an
// evenly divisible shard size, and a bounded number of owner branches.
//
// Collective-broadcast supports replica groups, but this lowering assigns one
// static root partition to each slicing tile. Partial replication maps a tile
// to multiple partitions, so supporting it would require selecting a canonical
// root for each replicated tile instead of using the one-to-one mapping below.
absl::StatusOr<bool>
SpmdPartitioningVisitor::TryDynamicSliceWithCollectiveBroadcast(
    HloInstruction* hlo) {
  if (!options_.enable_dynamic_slice_collective_broadcast ||
      !hlo->sharding().IsReplicated() || hlo->shape().IsTuple()) {
    return false;
  }

  HloInstruction* input = hlo->mutable_operand(0);
  if (input->shape().IsTuple()) {
    return false;
  }

  const int64_t rank = input->shape().dimensions().size();
  // Dynamic-slice also supports one rank-1 operand containing all indices.
  // DynamicIndexSplitter runs after SPMD partitioning, so leave that form to
  // the generic fallback instead of indexing nonexistent scalar operands.
  if (hlo->operand_count() != rank + 1) {
    return false;
  }

  std::optional<int64_t> sliced_dim;
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (hlo->dynamic_slice_sizes()[dim] != input->shape().dimensions(dim)) {
      if (sliced_dim.has_value()) {
        return false;
      }
      sliced_dim = dim;
    }
  }
  if (!sliced_dim.has_value() || hlo->dynamic_slice_sizes()[*sliced_dim] != 1) {
    return false;
  }

  const Shape& index_shape = hlo->operand(*sliced_dim + 1)->shape();
  if (!ShapeUtil::IsScalar(index_shape) ||
      !primitive_util::IsIntegralType(index_shape.element_type())) {
    return false;
  }

  PartitionedHlo input_partitioned = GetPartitionedHlo(input);
  const HloSharding& input_sharding = input_partitioned.sharding();
  if (!input_sharding.IsTiled() || input_sharding.HasPartialReplication() ||
      input_sharding.num_devices() != num_partitions_) {
    return false;
  }

  const int64_t input_dim_size = input->shape().dimensions(*sliced_dim);
  if (index_shape.element_type() == S32 &&
      input_dim_size > std::numeric_limits<int32_t>::max()) {
    return false;
  }

  const int64_t num_slice_partitions = input_sharding.dimension(*sliced_dim);
  if (num_slice_partitions <= 1 || num_slice_partitions != num_partitions_ ||
      num_slice_partitions >
          options_.max_dynamic_slice_collective_broadcast_partitions ||
      input_dim_size % num_slice_partitions != 0) {
    return false;
  }
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (dim == *sliced_dim) {
      continue;
    }
    if (input_sharding.dimension(dim) != 1) {
      return false;
    }
  }

  std::vector<int64_t> owner_partition(num_slice_partitions, -1);
  // Verified shardings have rank-consistent tile coordinates and unique,
  // in-range device IDs. After the eligibility checks above, every slicing
  // tile must map to exactly one partition.
  bool valid_tile_assignment = true;
  input_sharding.EachTile(
      [&](absl::Span<const int64_t> indices, int64_t device) {
        if (indices.size() <= *sliced_dim || device < 0 ||
            device >= num_partitions_) {
          valid_tile_assignment = false;
          return;
        }
        for (int64_t dim = 0; dim < rank; ++dim) {
          if (dim != *sliced_dim && indices[dim] != 0) {
            valid_tile_assignment = false;
            return;
          }
        }
        const int64_t slice_index = indices[*sliced_dim];
        if (slice_index < 0 || slice_index >= num_slice_partitions ||
            owner_partition[slice_index] != -1) {
          valid_tile_assignment = false;
          return;
        }
        owner_partition[slice_index] = device;
      });
  TF_RET_CHECK(valid_tile_assignment)
      << "Invalid tile assignment for dynamic-slice collective-broadcast: "
      << input_sharding.ToString();
  TF_RET_CHECK(!absl::c_any_of(owner_partition,
                               [](int64_t device) { return device < 0; }))
      << "Tile assignment does not contain an owner for every slicing tile: "
      << input_sharding.ToString();

  HloInstruction* index =
      GetPartitionedHlo(hlo->operand(*sliced_dim + 1)).Replicate().hlo();
  const PrimitiveType index_type = index_shape.element_type();
  auto make_index_constant = [&](int64_t value) {
    return b_.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR0(index_type, value)));
  };
  HloInstruction* zero = make_index_constant(0);
  HloInstruction* max_index = make_index_constant(input_dim_size - 1);
  HloInstruction* clamped_index =
      b_.AddInstruction(HloInstruction::CreateTernary(
          index_shape, HloOpcode::kClamp, zero, index, max_index));

  const int64_t shard_size = input_dim_size / num_slice_partitions;
  HloInstruction* shard_size_hlo = make_index_constant(shard_size);
  HloInstruction* owner = b_.AddInstruction(HloInstruction::CreateBinary(
      index_shape, HloOpcode::kDivide, clamped_index, shard_size_hlo));
  HloInstruction* owner_offset = b_.AddInstruction(HloInstruction::CreateBinary(
      index_shape, HloOpcode::kMultiply, owner, shard_size_hlo));
  HloInstruction* local_index = b_.AddInstruction(HloInstruction::CreateBinary(
      index_shape, HloOpcode::kSubtract, clamped_index, owner_offset));

  std::vector<HloInstruction*> local_indices(rank, zero);
  local_indices[*sliced_dim] = local_index;
  HloInstruction* local_slice =
      b_.AddInstruction(HloInstruction::CreateDynamicSlice(
          hlo->shape(), input_partitioned.hlo(), local_indices,
          hlo->dynamic_slice_sizes()));

  std::vector<HloComputation*> branch_computations;
  branch_computations.reserve(num_slice_partitions);
  std::vector<HloInstruction*> branch_args(num_slice_partitions, local_slice);
  for (int64_t branch_owner = 0; branch_owner < num_slice_partitions;
       ++branch_owner) {
    std::vector<ReplicaGroup> replica_groups(1);
    replica_groups[0].add_replica_ids(owner_partition[branch_owner]);
    for (int64_t i = 0; i < num_slice_partitions; ++i) {
      if (i != branch_owner) {
        replica_groups[0].add_replica_ids(owner_partition[i]);
      }
    }

    SpmdBuilder branch_builder(
        absl::StrCat("dynamic_slice_collective_broadcast_owner_", branch_owner),
        hlo);
    HloInstruction* branch_param =
        branch_builder.AddInstruction(HloInstruction::CreateParameter(
            /*parameter_number=*/0, local_slice->shape(), "operand"));
    HloInstruction* broadcast =
        branch_builder.AddInstruction(HloInstruction::CreateCollectiveBroadcast(
            local_slice->shape(), {branch_param},
            std::make_shared<CollectiveDeviceList>(replica_groups),
            /*constrain_layout=*/false, NewChannel()));
    broadcast->set_metadata(hlo->metadata());
    broadcast->set_frontend_attributes(hlo->frontend_attributes());
    broadcast->set_frontend_attribute(kSpmdGeneratedAttr, "true");
    branch_computations.push_back(
        module_->AddEmbeddedComputation(branch_builder.Build(broadcast)));
  }

  HloInstruction* branch_index = owner;
  if (branch_index->shape().element_type() != S32) {
    branch_index = b_.AddInstruction(HloInstruction::CreateConvert(
        ShapeUtil::MakeShape(S32, {}), branch_index));
  }
  HloInstruction* conditional =
      b_.AddInstruction(HloInstruction::CreateConditional(
          hlo->shape(), branch_index, branch_computations, branch_args));
  conditional->set_metadata(hlo->metadata());
  conditional->set_frontend_attributes(hlo->frontend_attributes());
  SetPartitionedHlo(hlo, conditional);
  return true;
}

absl::Status SpmdPartitioningVisitor::HandleDynamicSlice(HloInstruction* hlo) {
  ABSL_ASSIGN_OR_RETURN(bool handled, TryDynamicSliceWithCollectiveBroadcast(hlo));
  if (handled) {
    return absl::OkStatus();
  }

  if (hlo->sharding().IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }
  for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
    if (hlo->sharding().dimension(i) != 1 &&
        hlo->dynamic_slice_sizes()[i] !=
            hlo->operand(0)->shape().dimensions(i)) {
      // We currently do not partition the sliced dimensions.
      return DefaultAction(hlo);
    }
  }
  std::vector<HloInstruction*> new_indices(hlo->shape().dimensions().size());
  auto new_input =
      GetPartitionedHlo(hlo->operand(0)).Reshard(hlo->sharding()).hlo();
  for (int64_t i = 0; i < new_indices.size(); ++i) {
    if (hlo->dynamic_slice_sizes()[i] ==
        hlo->operand(0)->shape().dimensions(i)) {
      // Trivial slice dim: index must be clampped to 0.
      new_indices[i] = CreateZero(hlo->operand(i + 1)->shape(), &b_);
      continue;
    }
    // Replicate the indices.;
    new_indices[i] = GetPartitionedHlo(hlo->operand(i + 1)).Replicate().hlo();
  }
  SetPartitionedHlo(hlo, [&]() {
    auto partitioned_shape =
        MakePartitionedShape(hlo->shape(), hlo->sharding());
    return b_.AddInstruction(HloInstruction::CreateDynamicSlice(
        partitioned_shape, new_input, new_indices,
        partitioned_shape.dimensions()));
  });
  return absl::OkStatus();
}

HloInstruction* PadHelper(SpmdPartitioningVisitor& visitor,
                          PartitionedHlo operand,
                          HloInstruction* replicated_padding_value,
                          const PaddingConfig& padding_config,
                          const Shape& base_shape, const HloSharding& sharding,
                          bool mask_invalid_region = true) {
  if (sharding.IsReplicatedOrSingleDevice()) {
    return nullptr;
  }

  std::optional<PartitionedHlo::WindowedInputShardReturnValue> reshard_operand =
      ReshardDataForPad(replicated_padding_value, padding_config, operand,
                        sharding, visitor.builder(), mask_invalid_region);

  if (!reshard_operand.has_value()) {
    return nullptr;
  }

  HloInstruction* sharded_pad = PadDataFromWindowReshard(
      *reshard_operand, replicated_padding_value, visitor.builder());

  if (!reshard_operand->dynamic_slice_index_on_output) {
    return sharded_pad;
  }
  Shape shard_shape = MakePartitionedShape(base_shape, sharding);

  HloInstruction* result =
      visitor.builder()->AddInstruction(HloInstruction::CreateDynamicSlice(
          shard_shape, sharded_pad,
          *reshard_operand->dynamic_slice_index_on_output,
          shard_shape.dimensions()));
  return result;
}

absl::Status SpmdPartitioningVisitor::HandleDUSDefault(
    HloInstruction* hlo, const HloInstruction* input_tensor,
    const HloInstruction* update_tensor,
    std::vector<HloInstruction*>& new_indices,
    std::vector<int64_t> slice_dims) {
  const HloSharding& input_sharding = input_tensor->sharding();
  const HloSharding& output_sharding = hlo->sharding();
  const HloSharding& better_sharding =
      input_sharding.NumTiles() > output_sharding.NumTiles() ? input_sharding
                                                             : output_sharding;

  HloSharding replicated_sharding =
      hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(better_sharding,
                                                               slice_dims);
  auto base = GetPartitionedHlo(input_tensor).Reshard(replicated_sharding);
  auto operand = GetPartitionedHlo(update_tensor).Reshard(replicated_sharding);
  auto dus = b_.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
      base.hlo()->shape(), base.hlo(), operand.hlo(), new_indices));
  dus->set_sharding(replicated_sharding);
  SetPartitionedHlo(hlo, PartitionedHlo(dus, base.base_shape(), base.state())
                             .Reshard(hlo->sharding()));
  return absl::OkStatus();
};

absl::Status SpmdPartitioningVisitor::HandleDUSSinglePartitionUpdate(
    HloInstruction* hlo, const HloInstruction* input_tensor,
    const HloInstruction* update_tensor,
    std::vector<HloInstruction*>& new_indices, std::vector<int64_t> slice_dims,
    std::vector<int64_t> partitioned_slice_dims) {
  auto add_hlo = [&](std::unique_ptr<HloInstruction> to_add) {
    return b_.AddInstruction(std::move(to_add));
  };
  // Get partitioned input.
  const auto& dus_sharding = hlo->sharding();
  const auto& partitioned_input =
      GetPartitionedHlo(input_tensor).Reshard(dus_sharding).hlo();

  HloSharding update_sharding =
      hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(dus_sharding,
                                                               slice_dims);

  HloInstruction* replicate_update =
      GetPartitionedHlo(update_tensor).Reshard(update_sharding).hlo();

  const Shape& partitioned_shape = partitioned_input->shape();
  std::vector<HloInstruction*> partition_ordinals = MakeTiledPartitionOrdinals(
      hlo->sharding(), MakePartitioningState().partition_id, &b_);
  HloInstruction* all_dims_within_partition = add_hlo(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));

  for (int64_t dim : partitioned_slice_dims) {
    // Calculate per partition size.
    const int64_t per_partition_size = partitioned_shape.dimensions(dim);

    // within_partition = (offset >= partition_id * per_partition_size) &&
    //                    (offset < (partition_id + 1) * per_partition_size)
    const Shape& compare_shape =
        ShapeUtil::ChangeElementType(partition_id_->shape(), PRED);
    const PrimitiveType index_type = new_indices[dim]->shape().element_type();
    const Shape offset_shape = ShapeUtil::MakeShape(index_type, {});
    auto per_partition_size_hlo = add_hlo(HloInstruction::CreateConstant(
        LiteralUtil::CreateR0(index_type, per_partition_size)));
    HloInstruction* partition_ordinal = partition_ordinals[dim];
    if (partition_ordinal->shape().element_type() != index_type) {
      partition_ordinal = add_hlo(
          HloInstruction::CreateConvert(offset_shape, partition_ordinal));
    }
    HloInstruction* partition_offset = add_hlo(HloInstruction::CreateBinary(
        offset_shape, HloOpcode::kMultiply, partition_ordinal,
        per_partition_size_hlo));
    // offset >= partition_id * per_partition_size
    HloInstruction* offset_ge = add_hlo(HloInstruction::CreateCompare(
        compare_shape, new_indices[dim], partition_offset,
        ComparisonDirection::kGe));
    // offset < (partition_id + 1) * per_partition_size
    HloInstruction* one = add_hlo(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0(index_type, 1)));
    HloInstruction* offset_lt = add_hlo(HloInstruction::CreateCompare(
        compare_shape, new_indices[dim],
        add_hlo(HloInstruction::CreateBinary(
            offset_shape, HloOpcode::kMultiply,
            add_hlo(HloInstruction::CreateBinary(offset_shape, HloOpcode::kAdd,
                                                 partition_ordinal, one)),
            per_partition_size_hlo)),
        ComparisonDirection::kLt));
    HloInstruction* update_within_partition =
        add_hlo(HloInstruction::CreateBinary(compare_shape, HloOpcode::kAnd,
                                             offset_ge, offset_lt));

    all_dims_within_partition = add_hlo(HloInstruction::CreateBinary(
        compare_shape, HloOpcode::kAnd, all_dims_within_partition,
        update_within_partition));

    // Calculate offset.
    // slice dim offset = within_partition ?
    //                    offset - partition_id * per_partition_size : 0
    HloInstruction* zero = add_hlo(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0(index_type, 0)));
    new_indices[dim] = add_hlo(HloInstruction::CreateTernary(
        offset_shape, HloOpcode::kSelect, update_within_partition,
        add_hlo(HloInstruction::CreateBinary(offset_shape, HloOpcode::kSubtract,
                                             new_indices[dim],
                                             partition_offset)),
        zero));
  }

  // Create dynamic update slice.
  HloInstruction* dus = add_hlo(HloInstruction::CreateDynamicUpdateSlice(
      partitioned_shape, partitioned_input, replicate_update, new_indices));
  // Select if update is needed
  SetPartitionedHlo(hlo,
                    add_hlo(HloInstruction::CreateTernary(
                        dus->shape(), HloOpcode::kSelect,
                        add_hlo(HloInstruction::CreateBroadcast(
                            ShapeUtil::ChangeElementType(dus->shape(), PRED),
                            all_dims_within_partition, {})),
                        dus, partitioned_input)));
  return absl::OkStatus();
};

namespace {

// Returns true if `node` is a side-effect-free elementwise op (excluding copy)
// with at least one operand.
bool IsExpandableElementwise(const HloInstruction* node) {
  return HloInstruction::IsOpElementwise(node->opcode()) &&
         node->IsElementwise() && node->operand_count() > 0 &&
         node->opcode() != HloOpcode::kCopy && !node->HasSideEffect();
}

// Returns true if an element of `node` takes no more bytes than one element of
// each of its distinct operands together.
bool IsNoWiderThanOperands(const HloInstruction* node) {
  int64_t operand_bytes = 0;
  for (const HloInstruction* operand : node->unique_operands()) {
    operand_bytes +=
        ShapeUtil::ByteSizeOfPrimitiveType(operand->shape().element_type());
  }
  return ShapeUtil::ByteSizeOfPrimitiveType(node->shape().element_type()) <=
         operand_bytes;
}

// Returns true if `node` is a static-shape, shape-preserving unary elementwise
// op without control dependencies that can be pushed through a concatenate.
bool IsDistributableUnary(const HloInstruction* node) {
  return IsExpandableElementwise(node) && node->operand_count() == 1 &&
         ShapeUtil::Compatible(node->operand(0)->shape(), node->shape()) &&
         !node->shape().is_dynamic() && node->control_predecessors().empty() &&
         node->control_successors().empty();
}

// Applies `pending_unaries` (stored outermost first) to `value` in
// innermost-first order, returning the resulting instruction.
HloInstruction* ApplyPendingUnaries(
    HloInstruction* value,
    absl::Span<const HloInstruction* const> pending_unaries,
    SpmdBuilder* builder) {
  for (auto it = pending_unaries.rbegin(); it != pending_unaries.rend(); ++it) {
    value = builder->AddInstruction(
        (*it)->CloneWithNewOperands(value->shape(), {value}));
    value->clear_sharding();
  }
  return value;
}

// Returns true if `node` is a single-use identity op (copy or single-operand
// concatenate) that can be peeled iteratively without changing values or shape.
bool IsSingleUsePassThrough(const HloInstruction* node) {
  return node->user_count() == 1 &&
         (node->opcode() == HloOpcode::kCopy ||
          (node->opcode() == HloOpcode::kConcatenate &&
           node->operand_count() == 1));
}

// Returns true if `node` is a single-use, non-empty, multi-operand concatenate
// with distinct operands that can have pending unary ops distributed across it.
bool IsUnarySplittableConcatenate(const HloInstruction* node) {
  return node->opcode() == HloOpcode::kConcatenate && node->user_count() == 1 &&
         !ShapeUtil::IsZeroElementArray(node->shape()) &&
         node->operand_count() >= 2 &&
         node->operand_count() == node->unique_operands().size();
}

// Counts total unary-op clones across all leaf updates that distributing
// `pending_unary_count` unaries through `root` (and nested single-use
// concatenates, copies, unary-over-concat chains, or DUSes) would produce.
// Stops early and returns `max_unaries + 1` once `max_unaries` is exceeded.
size_t CountDistributedUnaryOps(const HloInstruction* root,
                                size_t pending_unary_count,
                                size_t max_unaries) {
  if (pending_unary_count == 0) {
    return 0;
  }
  if (pending_unary_count > max_unaries) {
    return max_unaries + 1;
  }
  // `total` tracks the minimum total unary clones committed across all
  // processed leaves plus every entry currently queued on `worklist`.
  size_t total = pending_unary_count;
  std::vector<std::pair<const HloInstruction*, size_t>> worklist;
  worklist.emplace_back(root, pending_unary_count);
  while (!worklist.empty()) {
    auto [node, pending] = worklist.back();
    worklist.pop_back();
    if (ShapeUtil::IsZeroElementArray(node->shape())) {
      continue;
    }
    while (IsSingleUsePassThrough(node)) {
      node = node->operand(0);
    }
    if (IsUnarySplittableConcatenate(node)) {
      const size_t num_operands = node->operand_count();
      if (num_operands - 1 > (max_unaries - total) / pending) {
        return max_unaries + 1;
      }
      total += (num_operands - 1) * pending;
      for (const HloInstruction* operand : node->operands()) {
        worklist.emplace_back(operand, pending);
      }
      continue;
    }
    if (node->opcode() == HloOpcode::kDynamicUpdateSlice &&
        node->user_count() == 1) {
      if (pending > max_unaries - total) {
        return max_unaries + 1;
      }
      total += pending;
      worklist.emplace_back(node->operand(0), pending);
      worklist.emplace_back(node->operand(1), pending);
      continue;
    }
    // Walk up to `max_unaries` (the same per-chain cap used by
    // ProcessUpdatePiece), not just the remaining sibling budget, so an inner
    // unary-over-concat chain is never undercounted as a single leaf.
    size_t extra_unaries = 0;
    const HloInstruction* cur = node;
    while (cur->user_count() == 1 && pending + extra_unaries <= max_unaries) {
      if (IsSingleUsePassThrough(cur)) {
        cur = cur->operand(0);
      } else if (IsDistributableUnary(cur)) {
        ++extra_unaries;
        cur = cur->operand(0);
      } else {
        break;
      }
    }
    if (extra_unaries > 0 && pending + extra_unaries <= max_unaries &&
        IsUnarySplittableConcatenate(cur)) {
      const size_t new_pending = pending + extra_unaries;
      const size_t num_operands = cur->operand_count();
      const size_t base_without_node = total - pending;
      if (num_operands > (max_unaries - base_without_node) / new_pending) {
        return max_unaries + 1;
      }
      total = base_without_node + num_operands * new_pending;
      for (const HloInstruction* operand : cur->operands()) {
        worklist.emplace_back(operand, new_pending);
      }
      continue;
    }
  }
  return total;
}

// Estimates the per-active-shard element count of `piece_shape` placed at
// `piece_dus_starts` in a tensor of `target_shape` with `sharding`.
int64_t PieceActiveShardElements(const Shape& piece_shape,
                                 absl::Span<const int64_t> piece_dus_starts,
                                 const Shape& target_shape,
                                 const HloSharding& sharding) {
  const Shape target_shard_shape = MakePartitionedShape(target_shape, sharding);
  int64_t elements = 1;
  for (int64_t d = 0; d < piece_shape.dimensions().size(); ++d) {
    const int64_t size = piece_shape.dimensions(d);
    const int64_t num_shards = ShardCountAtDim(sharding, d);
    if (num_shards <= 1) {
      elements *= size;
      continue;
    }
    const int64_t shard_size = target_shard_shape.dimensions(d);
    const int64_t start = piece_dus_starts[d];
    if (size < target_shape.dimensions(d) &&
        SingleCoveringShardIndex(start, start + size, shard_size).has_value()) {
      elements *= size;
    } else {
      elements *= CeilOfRatio(size, num_shards);
    }
  }
  return elements;
}

// Returns true if evaluating `pending_unaries` on `local_value_shape` would
// operate on more than `kMaxUnaryElementCountFactor` times the element count of
// the update piece's active shard.
bool ExceedsPendingUnaryElementLimit(
    const Shape& local_value_shape, const Shape& piece_shape,
    absl::Span<const int64_t> piece_dus_starts, const Shape& target_shape,
    const HloSharding& sharding,
    absl::Span<const HloInstruction* const> pending_unaries) {
  if (pending_unaries.empty()) {
    return false;
  }
  return ShapeUtil::ElementsIn(local_value_shape) >
         kMaxUnaryElementCountFactor *
             PieceActiveShardElements(piece_shape, piece_dus_starts,
                                      target_shape, sharding);
}

}  // namespace

absl::StatusOr<HloInstruction*> SpmdPartitioningVisitor::ProcessUpdatePiece(
    HloInstruction* hlo, const HloInstruction* input_tensor,
    const HloInstruction* piece_update_tensor,
    std::vector<int64_t> piece_dus_starts, HloInstruction* current_input,
    const Shape* region_shape,
    absl::Span<const HloInstruction* const> pending_unaries) {
  auto add_hlo = [&](std::unique_ptr<HloInstruction> to_add) {
    return b_.AddInstruction(std::move(to_add));
  };
  const Shape& target_shape =
      region_shape != nullptr ? *region_shape : hlo->shape();

  if (ShapeUtil::IsZeroElementArray(piece_update_tensor->shape())) {
    return current_input;
  }

  while (IsSingleUsePassThrough(piece_update_tensor)) {
    piece_update_tensor = piece_update_tensor->operand(0);
  }

  if (pending_unaries.empty()
          ? (piece_update_tensor->opcode() == HloOpcode::kConcatenate &&
             piece_update_tensor->user_count() == 1 &&
             piece_update_tensor->operand_count() >= 2)
          : IsUnarySplittableConcatenate(piece_update_tensor)) {
    int64_t concat_dim = piece_update_tensor->concatenate_dimension();

    for (const HloInstruction* operand : piece_update_tensor->operands()) {
      if (pending_unaries.empty() && region_shape == nullptr &&
          operand->opcode() == HloOpcode::kSlice &&
          operand->operand(0) == input_tensor) {
        bool is_self_update = true;
        for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
          if (operand->slice_starts(i) != piece_dus_starts[i] ||
              operand->slice_strides(i) != 1) {
            is_self_update = false;
            break;
          }
        }
        // Self update is handled for free, so we can skip it.
        if (is_self_update) {
          piece_dus_starts[concat_dim] +=
              operand->shape().dimensions(concat_dim);
          continue;
        }
      }
      ABSL_ASSIGN_OR_RETURN(
          current_input,
          ProcessUpdatePiece(hlo, input_tensor, operand, piece_dus_starts,
                             current_input, region_shape, pending_unaries));
      piece_dus_starts[concat_dim] += operand->shape().dimensions(concat_dim);
    }
    return current_input;
  }

  // A narrow piece that is itself a dynamic-update-slice with constant starts
  // on partitioned dimensions is written as its base followed by its update, so
  // that each of the two can be handled by the existing shard-local paths.
  // Non-constant starts on unsharded dimensions are applied via dynamic-slice
  // and dynamic-update-slice after clamping against the nested base.
  if (piece_update_tensor->opcode() == HloOpcode::kDynamicUpdateSlice &&
      piece_update_tensor->user_count() == 1) {
    const HloInstruction* base = piece_update_tensor->operand(0);
    const HloInstruction* update = piece_update_tensor->operand(1);
    const Shape target_shard_shape =
        MakePartitionedShape(target_shape, hlo->sharding());
    const int64_t rank = target_shape.dimensions().size();
    bool is_narrow = false;
    bool can_unpack = true;
    bool has_dynamic_start = false;
    bool overwrites_base = true;
    std::vector<int64_t> update_starts = piece_dus_starts;
    Shape sub_region_shape = target_shape;
    for (int64_t d = 0; d < rank; ++d) {
      const bool is_partitioned = ShardCountAtDim(hlo->sharding(), d) > 1;
      is_narrow |= is_partitioned && base->shape().dimensions(d) <=
                                         target_shard_shape.dimensions(d);
      const int64_t max_start =
          base->shape().dimensions(d) - update->shape().dimensions(d);
      if (max_start == 0) {
        continue;
      }
      overwrites_base = false;
      const HloInstruction* start = piece_update_tensor->operand(2 + d);
      if (start->IsConstant()) {
        if (start->shape().element_type() == U64) {
          uint64_t uval = start->literal().Get<uint64_t>({});
          update_starts[d] += static_cast<int64_t>(
              std::min<uint64_t>(uval, static_cast<uint64_t>(max_start)));
        } else {
          int64_t val = start->literal().GetIntegralAsS64({}).value();
          update_starts[d] += std::clamp<int64_t>(val, 0, max_start);
        }
        continue;
      }
      if (is_partitioned) {
        can_unpack = false;
        break;
      }
      has_dynamic_start = true;
      sub_region_shape.set_dimensions(d, update->shape().dimensions(d));
      update_starts[d] = 0;
    }
    if (is_narrow && can_unpack) {
      if (overwrites_base) {
        return ProcessUpdatePiece(hlo, input_tensor, update, piece_dus_starts,
                                  current_input, region_shape, pending_unaries);
      }
      ABSL_ASSIGN_OR_RETURN(
          current_input,
          ProcessUpdatePiece(hlo, input_tensor, base, piece_dus_starts,
                             current_input, region_shape, pending_unaries));
      if (!has_dynamic_start) {
        return ProcessUpdatePiece(hlo, input_tensor, update, update_starts,
                                  current_input, region_shape, pending_unaries);
      }
      const PrimitiveType raw_index_type =
          piece_update_tensor->operand(2)->shape().element_type();
      const PrimitiveType offset_type = GetOffsetType(target_shape);
      const PrimitiveType index_type =
          (raw_index_type == U64 || raw_index_type == S64 ||
           (raw_index_type == U32 && offset_type == S32))
              ? raw_index_type
              : offset_type;
      const Shape index_shape = ShapeUtil::MakeShape(index_type, {});
      std::vector<HloInstruction*> sub_region_starts(rank, nullptr);
      for (int64_t d = 0; d < rank; ++d) {
        const int64_t max_start =
            base->shape().dimensions(d) - update->shape().dimensions(d);
        const HloInstruction* start = piece_update_tensor->operand(2 + d);
        if (max_start == 0 || start->IsConstant()) {
          sub_region_starts[d] = CreateZero(index_shape, &b_);
          continue;
        }
        // Clamp against the nested base before shifting by `piece_dus_starts`,
        // matching the nested DUS's clamping semantics.
        HloInstruction* replicated_start =
            GetPartitionedHlo(start).Replicate().hlo();
        if (index_type != raw_index_type) {
          replicated_start = add_hlo(
              HloInstruction::CreateConvert(index_shape, replicated_start));
        }
        HloInstruction* clamped = add_hlo(HloInstruction::CreateTernary(
            index_shape, HloOpcode::kClamp, CreateZero(index_shape, &b_),
            replicated_start, CreateR0WithType(index_type, max_start, &b_)));
        if (piece_dus_starts[d] != 0) {
          clamped = add_hlo(HloInstruction::CreateBinary(
              index_shape, HloOpcode::kAdd, clamped,
              CreateR0WithType(index_type, piece_dus_starts[d], &b_)));
        }
        sub_region_starts[d] = clamped;
      }
      const Shape shard_sub_region_shape =
          MakePartitionedShape(sub_region_shape, hlo->sharding());
      HloInstruction* sub_region = add_hlo(HloInstruction::CreateDynamicSlice(
          shard_sub_region_shape, current_input, sub_region_starts,
          shard_sub_region_shape.dimensions()));
      ABSL_ASSIGN_OR_RETURN(
          sub_region,
          ProcessUpdatePiece(hlo, input_tensor, update, update_starts,
                             sub_region, &sub_region_shape, pending_unaries));
      return add_hlo(HloInstruction::CreateDynamicUpdateSlice(
          current_input->shape(), current_input, sub_region,
          sub_region_starts));
    }
  }

  auto zeroElemOp = add_hlo(HloInstruction::CreateConstant(
      LiteralUtil::Zero(hlo->shape().element_type())));

  // Extracting the operand from the input relies on absolute positions.
  HloInstruction* newOperand = nullptr;
  if (region_shape == nullptr) {
    ABSL_ASSIGN_OR_RETURN(newOperand, ProcessUpdatePieceExtractOperand(
                                     hlo, input_tensor, piece_update_tensor,
                                     piece_dus_starts, current_input,
                                     zeroElemOp, pending_unaries));
  }
  if (!newOperand) {
    ABSL_ASSIGN_OR_RETURN(newOperand,
                     TryLocalizeNarrowBoundaryUpdate(
                         hlo, piece_update_tensor, piece_dus_starts,
                         target_shape, zeroElemOp, pending_unaries));
  }

  if (!newOperand) {
    // Distribute a single-use chain of elementwise unary ops (and copies) over
    // a single-use concatenate when leaving it intact would require a reshard
    // or a concatenate along a partitioned dimension.
    std::vector<const HloInstruction*> unaries(pending_unaries.begin(),
                                               pending_unaries.end());
    const HloInstruction* cur = piece_update_tensor;
    bool has_sharding_mismatch = false;
    while (cur->user_count() == 1 && unaries.size() <= kMaxDistributedUnaries) {
      has_sharding_mismatch |=
          !cur->has_sharding() || cur->sharding() != hlo->sharding();
      if (IsSingleUsePassThrough(cur)) {
        cur = cur->operand(0);
      } else if (IsDistributableUnary(cur)) {
        unaries.push_back(cur);
        cur = cur->operand(0);
      } else {
        break;
      }
    }
    if (unaries.size() > pending_unaries.size() &&
        unaries.size() <= kMaxDistributedUnaries &&
        IsUnarySplittableConcatenate(cur) &&
        CountDistributedUnaryOps(cur, unaries.size(), kMaxDistributedUnaries) <=
            kMaxDistributedUnaries) {
      has_sharding_mismatch |=
          !cur->has_sharding() || cur->sharding() != hlo->sharding();
      if (ShardCountAtDim(hlo->sharding(), cur->concatenate_dimension()) > 1 ||
          has_sharding_mismatch) {
        return ProcessUpdatePiece(hlo, input_tensor, cur,
                                  std::move(piece_dus_starts), current_input,
                                  region_shape, unaries);
      }
    }
  }

  if (!newOperand) {
    PaddingConfig padding_config;
    for (int64_t input_tensor_dim = 0;
         input_tensor_dim < target_shape.dimensions().size();
         ++input_tensor_dim) {
      auto padding_dim = padding_config.add_dimensions();
      padding_dim->set_interior_padding(0);

      int64_t start_index = piece_dus_starts[input_tensor_dim];
      int64_t end_index = start_index + piece_update_tensor->shape().dimensions(
                                            input_tensor_dim);
      int64_t padding_high =
          target_shape.dimensions(input_tensor_dim) - end_index;
      padding_dim->set_edge_padding_low(start_index);
      padding_dim->set_edge_padding_high(padding_high);
    }

    PartitionedHlo update_phlo = GetPartitionedHlo(piece_update_tensor);
    if (!pending_unaries.empty()) {
      update_phlo = update_phlo.CloneWithNewHlo(
          ApplyPendingUnaries(update_phlo.hlo(), pending_unaries, &b_));
    }
    newOperand = PadHelper(*this, update_phlo, zeroElemOp, padding_config,
                           target_shape, hlo->sharding(),
                           /*mask_invalid_region=*/false);
    if (!newOperand) {
      newOperand = add_hlo(HloInstruction::CreatePad(
          target_shape, update_phlo.hlo(), zeroElemOp, padding_config));
      newOperand->set_sharding(hlo->sharding());
    }
  }

  // Build the predicate mask (true outside the update box, false inside)
  // directly at the shard shape, from the index of each shard element in the
  // full shape. Padding a replicated full-shape mask instead would materialize
  // a tensor that grows with the number of shards on every partition.
  const Shape shard_result_shape =
      MakePartitionedShape(target_shape, hlo->sharding());
  const Shape shard_pred_shape =
      ShapeUtil::ChangeElementType(shard_result_shape, PRED);
  auto or_into = [&](HloInstruction* mask, HloInstruction* term) {
    return mask == nullptr ? term
                           : add_hlo(HloInstruction::CreateBinary(
                                 term->shape(), HloOpcode::kOr, mask, term));
  };
  HloInstruction* maskOp = nullptr;
  for (int64_t d = 0; d < target_shape.dimensions().size(); ++d) {
    const int64_t start = piece_dus_starts[d];
    const int64_t limit = start + piece_update_tensor->shape().dimensions(d);
    const int64_t num_shards = ShardCountAtDim(hlo->sharding(), d);
    const int64_t shard_dim = shard_result_shape.dimensions(d);
    // Uneven sharding pads the dimension to `padded_dim`; that padding is
    // outside the box as well.
    const int64_t padded_dim = num_shards * shard_dim;
    const bool check_start = start > 0;
    const bool check_limit = limit < padded_dim;
    if (!check_start && !check_limit) {
      continue;
    }
    const Shape index_shape =
        ShapeUtil::MakeShape(GetOffsetType({padded_dim}), {shard_dim});
    const Shape pred_shape = ShapeUtil::MakeShape(PRED, {shard_dim});
    // Index of each shard element along `d` in the full shape.
    HloInstruction* index =
        add_hlo(HloInstruction::CreateIota(index_shape, /*iota_dimension=*/0));
    if (num_shards > 1) {
      const int64_t dims_for_offset[] = {d};
      HloInstruction* offset = MakePartitionOffsets(
          target_shape, hlo->sharding(), MakePartitioningState().partition_id,
          &b_, index_shape.element_type(), dims_for_offset)[d];
      index = add_hlo(HloInstruction::CreateBinary(
          index_shape, HloOpcode::kAdd, index,
          add_hlo(HloInstruction::CreateBroadcast(index_shape, offset, {}))));
    }
    auto compare = [&](int64_t bound, ComparisonDirection direction) {
      HloInstruction* bound_hlo = add_hlo(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0(index_shape.element_type(), bound)));
      return add_hlo(HloInstruction::CreateCompare(
          pred_shape, index,
          add_hlo(HloInstruction::CreateBroadcast(index_shape, bound_hlo, {})),
          direction));
    };
    HloInstruction* outside = nullptr;
    if (check_start) {
      outside = compare(start, ComparisonDirection::kLt);
    }
    if (check_limit) {
      outside = or_into(outside, compare(limit, ComparisonDirection::kGe));
    }
    maskOp = or_into(maskOp, add_hlo(HloInstruction::CreateBroadcast(
                                 shard_pred_shape, outside, {d})));
  }
  if (maskOp == nullptr) {
    maskOp = add_hlo(HloInstruction::CreateBroadcast(
        shard_pred_shape, CreateZero(Shape(PRED, {}), &b_), {}));
  }

  auto result = add_hlo(
      HloInstruction::CreateTernary(shard_result_shape, HloOpcode::kSelect,
                                    maskOp, current_input, newOperand));
  return result;
}

namespace {

// A slice of `source`, as an instruction or as one result of an
// _SPMDInternalOp_MultiSlice custom call (result i is the slice shifted by i
// along the multislice dimension).
struct SliceDesc {
  const HloInstruction* source;
  std::vector<int64_t> starts;
  std::vector<int64_t> limits;
  std::vector<int64_t> strides;
  Shape shape;
  HloSharding sharding;
};

std::optional<int64_t> ParseMultiSliceInt(absl::string_view config,
                                          absl::string_view key) {
  for (absl::string_view item : absl::StrSplit(config, ',')) {
    item = absl::StripAsciiWhitespace(item);
    if (absl::ConsumePrefix(&item, key) && absl::ConsumePrefix(&item, "=")) {
      int64_t v;
      if (absl::SimpleAtoi(item, &v)) {
        return v;
      }
      return std::nullopt;
    }
  }
  return std::nullopt;
}

std::optional<std::vector<int64_t>> ParseMultiSliceList(
    absl::string_view config, absl::string_view key) {
  size_t pos = config.find(absl::StrCat(key, "=["));
  if (pos == absl::string_view::npos) {
    return std::nullopt;
  }
  pos += key.size() + 2;
  size_t end = config.find(']', pos);
  if (end == absl::string_view::npos) {
    return std::nullopt;
  }
  std::vector<int64_t> out;
  for (absl::string_view item :
       absl::StrSplit(config.substr(pos, end - pos), ',', absl::SkipEmpty())) {
    int64_t v;
    if (!absl::SimpleAtoi(absl::StripAsciiWhitespace(item), &v)) {
      return std::nullopt;
    }
    out.push_back(v);
  }
  return out;
}

std::optional<SliceDesc> DescribeSliceLeaf(const HloInstruction* leaf) {
  if (leaf->opcode() == HloOpcode::kSlice) {
    if (!leaf->has_sharding() || !leaf->operand(0)->has_sharding()) {
      return std::nullopt;
    }
    return SliceDesc{leaf->operand(0),
                     std::vector<int64_t>(leaf->slice_starts().begin(),
                                          leaf->slice_starts().end()),
                     std::vector<int64_t>(leaf->slice_limits().begin(),
                                          leaf->slice_limits().end()),
                     std::vector<int64_t>(leaf->slice_strides().begin(),
                                          leaf->slice_strides().end()),
                     leaf->shape(),
                     leaf->sharding()};
  }
  if (leaf->opcode() != HloOpcode::kGetTupleElement) {
    return std::nullopt;
  }
  const HloInstruction* call = leaf->operand(0);
  if (call->opcode() != HloOpcode::kCustomCall ||
      call->custom_call_target() != "_SPMDInternalOp_MultiSlice" ||
      !leaf->has_sharding() || call->operand_count() == 0 ||
      !call->operand(0)->has_sharding()) {
    return std::nullopt;
  }
  absl::string_view config = call->raw_backend_config_string();
  std::optional<int64_t> dim = ParseMultiSliceInt(config, "dimension");
  std::optional<std::vector<int64_t>> starts =
      ParseMultiSliceList(config, "start_indices");
  std::optional<std::vector<int64_t>> limits =
      ParseMultiSliceList(config, "limit_indices");
  std::optional<std::vector<int64_t>> strides =
      ParseMultiSliceList(config, "strides");
  const int64_t rank = leaf->shape().dimensions().size();
  if (!dim.has_value() || !starts.has_value() || !limits.has_value() ||
      !strides.has_value() || *dim < 0 || *dim >= rank ||
      starts->size() != rank || limits->size() != rank ||
      strides->size() != rank) {
    return std::nullopt;
  }
  const int64_t shift = leaf->tuple_index();
  (*starts)[*dim] += shift;
  (*limits)[*dim] += shift;
  return SliceDesc{call->operand(0), *starts,       *limits,
                   *strides,         leaf->shape(), leaf->sharding()};
}

}  // namespace

bool SpmdPartitioningVisitor::IsSliceExpansionCommunicationFree(
    const HloInstruction* hlo, const HloInstruction* leaf,
    const std::vector<int64_t>& piece_dus_starts) const {
  while (leaf->opcode() == HloOpcode::kCopy) {
    leaf = leaf->operand(0);
  }
  std::optional<SliceDesc> sd = DescribeSliceLeaf(leaf);
  if (!sd.has_value()) {
    return false;
  }
  const HloInstruction* source = sd->source;
  if (!source->has_sharding() || source->sharding() != hlo->sharding()) {
    return false;
  }
  for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
    if (sd->strides[i] != 1) {
      return false;
    }
    if (ShardCountAtDim(hlo->sharding(), i) <= 1) {
      continue;
    }
    const int64_t dus_start = piece_dus_starts[i];
    const int64_t slice_start = sd->starts[i];
    const int64_t slice_size = sd->shape.dimensions(i);
    const int64_t source_shard =
        MakePartitionedShape(source->shape(), hlo->sharding()).dimensions(i);
    const int64_t target_shard =
        MakePartitionedShape(hlo->shape(), hlo->sharding()).dimensions(i);
    if (source_shard <= 0 || target_shard <= 0) {
      return false;
    }
    if (slice_start == dus_start && source_shard == target_shard) {
      continue;
    }
    // The window may also sit within one shard of both tensors.
    const int64_t s0 = slice_start / source_shard;
    const int64_t s1 = (slice_start + slice_size - 1) / source_shard;
    const int64_t t0 = dus_start / target_shard;
    const int64_t t1 = (dus_start + slice_size - 1) / target_shard;
    if (!(s0 == s1 && t0 == t1 && s0 == t0)) {
      return false;
    }
  }
  return true;
}

namespace {

// The ops reachable from `node` through elementwise ops and copies; what
// they read from (slices, broadcasts, constants) is left out as leaves.
void CollectElementwiseChain(
    const HloInstruction* node,
    absl::flat_hash_set<const HloInstruction*>& chain) {
  if (chain.contains(node) ||
      !(IsExpandableElementwise(node) || node->opcode() == HloOpcode::kCopy)) {
    return;
  }
  chain.insert(node);
  for (const HloInstruction* operand : node->operands()) {
    CollectElementwiseChain(operand, chain);
  }
}

}  // namespace

absl::StatusOr<HloInstruction*>
SpmdPartitioningVisitor::ExpandElementwiseUpdate(
    HloInstruction* hlo, const HloInstruction* input_tensor,
    const HloInstruction* update, const std::vector<int64_t>& piece_dus_starts,
    HloInstruction* current_input, HloInstruction* zeroElemOp,
    const absl::flat_hash_set<const HloInstruction*>& chain,
    absl::flat_hash_map<const HloInstruction*, HloInstruction*>& memo,
    bool* any_comm_free) {
  if (auto it = memo.find(update); it != memo.end()) {
    return it->second;
  }
  HloInstruction* expanded = nullptr;
  if (!chain.contains(update)) {
    const Shape leaf_shard_shape = ShapeUtil::ChangeElementType(
        MakePartitionedShape(hlo->shape(), hlo->sharding()),
        update->shape().element_type());
    if (update->opcode() == HloOpcode::kConstant &&
        update->literal().IsAllFirst()) {
      // A splat constant is the same everywhere: broadcast its value.
      HloInstruction* scalar = b_.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::GetFirstScalarLiteral(update->literal())));
      expanded = b_.AddInstruction(
          HloInstruction::CreateBroadcast(leaf_shard_shape, scalar, {}));
      expanded->set_sharding(hlo->sharding());
    } else if (update->opcode() == HloOpcode::kBroadcast &&
               update->operand(0)->shape().dimensions().empty()) {
      // A scalar broadcast, of whatever element type the chain uses here.
      expanded = b_.AddInstruction(HloInstruction::CreateBroadcast(
          leaf_shard_shape,
          GetPartitionedHlo(update->operand(0)).Replicate().hlo(), {}));
      expanded->set_sharding(hlo->sharding());
    } else if (update->shape().element_type() != hlo->shape().element_type()) {
      // The single-piece paths below build at the target's element type.
      return nullptr;
    } else {
      // A leaf: a slice or multislice result (possibly reversed or copied)
      // or a scalar broadcast, handled as a single-piece update would be.
      if (IsSliceExpansionCommunicationFree(hlo, update, piece_dus_starts)) {
        *any_comm_free = true;
      }
      ABSL_ASSIGN_OR_RETURN(expanded,
                       ProcessUpdatePieceExtractOperand(
                           hlo, input_tensor, update, piece_dus_starts,
                           current_input, zeroElemOp));
    }
  } else if (update->opcode() == HloOpcode::kCopy) {
    ABSL_ASSIGN_OR_RETURN(
        expanded, ExpandElementwiseUpdate(
                      hlo, input_tensor, update->operand(0), piece_dus_starts,
                      current_input, zeroElemOp, chain, memo, any_comm_free));
  } else {
    std::vector<HloInstruction*> new_operands;
    new_operands.reserve(update->operand_count());
    for (const HloInstruction* operand : update->operands()) {
      if (!ShapeUtil::SameDimensions(operand->shape(), update->shape())) {
        return nullptr;
      }
      ABSL_ASSIGN_OR_RETURN(
          HloInstruction * new_operand,
          ExpandElementwiseUpdate(hlo, input_tensor, operand, piece_dus_starts,
                                  current_input, zeroElemOp, chain, memo,
                                  any_comm_free));
      if (new_operand == nullptr) {
        return nullptr;
      }
      new_operands.push_back(new_operand);
    }
    Shape shard_shape = ShapeUtil::ChangeElementType(
        MakePartitionedShape(hlo->shape(), hlo->sharding()),
        update->shape().element_type());
    expanded = b_.AddInstruction(
        update->CloneWithNewOperands(shard_shape, new_operands));
    expanded->set_sharding(hlo->sharding());
  }
  if (expanded != nullptr) {
    memo[update] = expanded;
  }
  return expanded;
}

namespace {

// Takes the window [slice_starts, slice_limits) with slice_strides of a source
// of shape `source_shape` and sharding `operand_sharding` out of `replacement`,
// its partitioned form, producing it in `result_sharding`. Slicing in the
// source's own sharding is tried first when it has more tiles than the
// result's, falling back to resharding to the result's sharding.
absl::StatusOr<PartitionedHlo> SliceUpdatePieceSource(
    const Shape& source_shape, const HloSharding& operand_sharding,
    const HloSharding& result_sharding, const PartitionedHlo& replacement,
    absl::Span<const int64_t> slice_starts,
    absl::Span<const int64_t> slice_limits,
    absl::Span<const int64_t> slice_strides, SpmdBuilder* b) {
  ABSL_ASSIGN_OR_RETURN(Shape new_shape, ShapeInference::InferSliceShape(
                                        source_shape, slice_starts,
                                        slice_limits, slice_strides));
  std::optional<PartitionedHlo> final_operand;
  if (operand_sharding.NumTiles() > result_sharding.NumTiles()) {
    ABSL_ASSIGN_OR_RETURN(
        final_operand,
        HandleSliceHelper(new_shape, slice_starts, slice_limits, slice_strides,
                          result_sharding, replacement, operand_sharding, b));
  }
  if (!final_operand.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        final_operand,
        HandleSliceHelper(new_shape, slice_starts, slice_limits, slice_strides,
                          result_sharding, replacement, result_sharding, b));
  }
  if (!final_operand.has_value()) {
    HloInstruction* sliced = b->AddInstruction(
        HloInstruction::CreateSlice(new_shape, replacement.Replicate().hlo(),
                                    slice_starts, slice_limits, slice_strides));
    sliced->set_sharding(HloSharding::Replicate());
    return PartitionedHlo(sliced, new_shape, replacement.state())
        .Reshard(result_sharding);
  }
  return *final_operand;
}

// Slices `replacement` when `needs_slice` is true and applies
// `pending_unaries`, returning nullopt if evaluating `pending_unaries` would
// exceed the active-shard element-count limit.
absl::StatusOr<std::optional<PartitionedHlo>> SliceSourceAndApplyPendingUnaries(
    const HloInstruction* hlo, const HloInstruction* piece_update_tensor,
    absl::Span<const int64_t> piece_dus_starts, const SliceDesc& slice_desc,
    const HloSharding& slice_sharding, PartitionedHlo replacement,
    bool needs_slice, absl::Span<const int64_t> new_slice_starts,
    absl::Span<const int64_t> new_slice_limits,
    absl::Span<const int64_t> new_slice_strides,
    absl::Span<const HloInstruction* const> pending_unaries,
    SpmdBuilder* builder) {
  if (!pending_unaries.empty()) {
    Shape unary_shape = replacement.hlo()->shape();
    if (needs_slice) {
      ABSL_ASSIGN_OR_RETURN(Shape sliced_base,
                       ShapeInference::InferSliceShape(
                           slice_desc.source->shape(), new_slice_starts,
                           new_slice_limits, new_slice_strides));
      unary_shape = MakePartitionedShape(sliced_base, slice_sharding);
    }
    if (ExceedsPendingUnaryElementLimit(
            unary_shape, piece_update_tensor->shape(), piece_dus_starts,
            hlo->shape(), hlo->sharding(), pending_unaries)) {
      return std::nullopt;
    }
  }
  if (needs_slice) {
    ABSL_ASSIGN_OR_RETURN(
        replacement,
        SliceUpdatePieceSource(slice_desc.source->shape(),
                               slice_desc.source->sharding(), slice_sharding,
                               replacement, new_slice_starts, new_slice_limits,
                               new_slice_strides, builder));
  }
  if (!pending_unaries.empty()) {
    replacement = replacement.CloneWithNewHlo(
        ApplyPendingUnaries(replacement.hlo(), pending_unaries, builder));
  }
  return replacement;
}

// Builds a slice update locally without communication when `replacement` and
// `hlo` share the same sharding and every partitioned dimension is aligned or
// stays within one matching shard, applying `pending_unaries` before padding.
// Returns nullptr if communication is needed or if `pending_unaries` would
// exceed the active-shard element-count limit.
absl::StatusOr<HloInstruction*> TryExtractCommunicationFreeSliceOperand(
    const HloInstruction* hlo, const HloInstruction* piece_update_tensor,
    absl::Span<const int64_t> piece_dus_starts, const SliceDesc& slice_desc,
    absl::Span<const int64_t> reverse_dims, const PartitionedHlo& replacement,
    absl::Span<const int64_t> new_slice_starts,
    absl::Span<const int64_t> new_slice_limits,
    absl::Span<const int64_t> new_slice_strides,
    const PaddingConfig& padding_config, HloInstruction* zero_elem_op,
    absl::Span<const HloInstruction* const> pending_unaries,
    SpmdBuilder* builder) {
  if (replacement.sharding() != hlo->sharding()) {
    return nullptr;
  }
  const int64_t rank = hlo->shape().dimensions().size();
  std::vector<int64_t> local_slice_starts(new_slice_starts.begin(),
                                          new_slice_starts.end());
  std::vector<int64_t> local_slice_limits(new_slice_limits.begin(),
                                          new_slice_limits.end());
  PaddingConfig local_padding_config = padding_config;

  for (int64_t i = 0; i < rank; ++i) {
    if (ShardCountAtDim(hlo->sharding(), i) > 1) {
      // Use the current piece start offset rather than the outer DUS index so
      // concatenate sub-pieces and full-size dims reflect actual placement.
      const int64_t dus_start = piece_dus_starts[i];
      int64_t slice_start = slice_desc.starts[i];
      if (absl::c_linear_search(reverse_dims, i)) {
        slice_start =
            slice_desc.source->shape().dimensions(i) - slice_desc.limits[i];
      }
      const int64_t slice_size = piece_update_tensor->shape().dimensions(i);
      const int64_t operand_shard_size =
          MakePartitionedShape(slice_desc.source->shape(), hlo->sharding())
              .dimensions(i);
      const int64_t input_shard_size =
          MakePartitionedShape(hlo->shape(), hlo->sharding()).dimensions(i);
      const bool perfectly_aligned = (slice_start == dus_start) &&
                                     (operand_shard_size > 0) &&
                                     (operand_shard_size == input_shard_size);

      bool single_matching_shard = false;
      int64_t local_slice_start = 0;
      int64_t local_slice_limit = operand_shard_size;
      int64_t local_pad_low = 0;
      int64_t local_pad_high = 0;
      if (!perfectly_aligned || !pending_unaries.empty()) {
        std::optional<int64_t> source_shard = SingleCoveringShardIndex(
            slice_start, slice_start + slice_size, operand_shard_size);
        std::optional<int64_t> input_shard = SingleCoveringShardIndex(
            dus_start, dus_start + slice_size, input_shard_size);
        if (source_shard.has_value() && source_shard == input_shard) {
          single_matching_shard = true;
          local_slice_start = slice_start % operand_shard_size;
          local_slice_limit = local_slice_start + slice_size;
          local_pad_low = dus_start % input_shard_size;
          local_pad_high = input_shard_size - (local_pad_low + slice_size);
        }
      }

      if (single_matching_shard) {
        local_slice_starts[i] = local_slice_start;
        local_slice_limits[i] = local_slice_limit;
        auto* dims = local_padding_config.mutable_dimensions(i);
        dims->set_edge_padding_low(local_pad_low);
        dims->set_edge_padding_high(local_pad_high);
        dims->set_interior_padding(0);
      } else if (perfectly_aligned) {
        local_slice_starts[i] = 0;
        local_slice_limits[i] = operand_shard_size;
        auto* dims = local_padding_config.mutable_dimensions(i);
        dims->set_edge_padding_low(0);
        dims->set_edge_padding_high(0);
        dims->set_interior_padding(0);
      } else {
        return nullptr;
      }
    } else if (!pending_unaries.empty()) {
      const int64_t dus_start = piece_dus_starts[i];
      int64_t slice_start = slice_desc.starts[i];
      if (absl::c_linear_search(reverse_dims, i)) {
        slice_start =
            slice_desc.source->shape().dimensions(i) - slice_desc.limits[i];
      }
      const int64_t slice_size = piece_update_tensor->shape().dimensions(i);
      local_slice_starts[i] = slice_start;
      local_slice_limits[i] = slice_start + slice_size;
      auto* dims = local_padding_config.mutable_dimensions(i);
      dims->set_edge_padding_low(dus_start);
      dims->set_edge_padding_high(hlo->shape().dimensions(i) -
                                  (dus_start + slice_size));
      dims->set_interior_padding(0);
    }
  }

  if (!pending_unaries.empty()) {
    Shape local_unary_shape = replacement.hlo()->shape();
    for (int64_t i = 0; i < rank; ++i) {
      local_unary_shape.set_dimensions(
          i, local_slice_limits[i] - local_slice_starts[i]);
    }
    if (ExceedsPendingUnaryElementLimit(
            local_unary_shape, piece_update_tensor->shape(), piece_dus_starts,
            hlo->shape(), hlo->sharding(), pending_unaries)) {
      return nullptr;
    }
  }

  HloInstruction* new_operand = replacement.hlo();
  bool local_needs_slice = false;
  for (int64_t i = 0; i < rank; ++i) {
    if (local_slice_starts[i] > 0 ||
        local_slice_limits[i] < new_operand->shape().dimensions(i)) {
      local_needs_slice = true;
      break;
    }
  }
  if (local_needs_slice) {
    ABSL_ASSIGN_OR_RETURN(Shape local_shape,
                     ShapeInference::InferSliceShape(
                         new_operand->shape(), local_slice_starts,
                         local_slice_limits, new_slice_strides));
    new_operand = builder->AddInstruction(HloInstruction::CreateSlice(
        local_shape, new_operand, local_slice_starts, local_slice_limits,
        new_slice_strides));
  }

  new_operand = ApplyPendingUnaries(new_operand, pending_unaries, builder);

  bool local_needs_pad = false;
  for (int64_t i = 0; i < rank; ++i) {
    if (local_padding_config.dimensions(i).edge_padding_low() > 0 ||
        local_padding_config.dimensions(i).edge_padding_high() > 0) {
      local_needs_pad = true;
      break;
    }
  }
  if (local_needs_pad) {
    new_operand = builder->AddInstruction(HloInstruction::CreatePad(
        MakePartitionedShape(hlo->shape(), hlo->sharding()), new_operand,
        zero_elem_op, local_padding_config));
  }
  return new_operand;
}

// If reshaping `from` into `to` only moves size-1 dimensions, returns the
// dimension of `from` that each dimension of `to` is, as a transpose would.
std::optional<std::vector<int64_t>> ReshapeAsTranspose(const Shape& from,
                                                       const Shape& to) {
  const int64_t rank = to.dimensions().size();
  if (from.is_dynamic() || to.is_dynamic() ||
      from.dimensions().size() != rank) {
    return std::nullopt;
  }
  std::vector<int64_t> unit_dims;
  std::vector<int64_t> other_dims;
  for (int64_t d = 0; d < rank; ++d) {
    (from.dimensions(d) == 1 ? unit_dims : other_dims).push_back(d);
  }
  std::vector<int64_t> permutation(rank);
  auto next_unit_dim = unit_dims.begin();
  auto next_other_dim = other_dims.begin();
  for (int64_t d = 0; d < rank; ++d) {
    if (to.dimensions(d) == 1) {
      if (next_unit_dim == unit_dims.end()) {
        return std::nullopt;
      }
      permutation[d] = *next_unit_dim++;
    } else {
      if (next_other_dim == other_dims.end() ||
          from.dimensions(*next_other_dim) != to.dimensions(d)) {
        return std::nullopt;
      }
      permutation[d] = *next_other_dim++;
    }
  }
  return permutation;
}

// Builds the ops that compute a narrow dynamic-update-slice update on the
// shards that the update is written to. The update is narrow along
// `narrow_dims`: along each of them it lies within one shard of the target,
// the update shard. An op is built as its local shard, which is its shard under
// the sharding of the target with the narrow dimensions replicated. Only the
// devices of the update shard get the values of the op, as no other device
// reads the update.
class NarrowBoundaryLocalizer {
 public:
  // `update_shard[d]` is the shard of the target that the update lies within
  // along `d`, for every `d` of `narrow_dims`.
  NarrowBoundaryLocalizer(SpmdPartitioningVisitor& visitor,
                          const HloSharding& target_sharding,
                          const Shape& target_shard_shape,
                          absl::Span<const int64_t> narrow_dims,
                          absl::Span<const int64_t> update_shard)
      : visitor_(visitor),
        target_sharding_(target_sharding),
        local_sharding_(
            hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
                target_sharding, narrow_dims)),
        target_shard_shape_(target_shard_shape),
        narrow_dims_(narrow_dims.begin(), narrow_dims.end()),
        update_shard_(update_shard.begin(), update_shard.end()) {}

  // Returns the local shard of `node`, or nullptr if it cannot be built.
  absl::StatusOr<HloInstruction*> Localize(const HloInstruction* node) {
    if (auto it = memo_.find(node); it != memo_.end()) {
      return it->second;
    }
    const Shape& shape = node->shape();
    if (!shape.IsArray() || shape.is_dynamic() ||
        ShapeUtil::IsZeroElementArray(shape) ||
        shape.dimensions().size() != target_shard_shape_.dimensions().size()) {
      return nullptr;
    }
    // Holding more than a shard of a dimension on one device would defeat the
    // partitioning.
    for (int64_t dim : narrow_dims_) {
      if (shape.dimensions(dim) > target_shard_shape_.dimensions(dim)) {
        return nullptr;
      }
    }
    if (++num_visited_ > kNarrowBoundaryMaxVisited) {
      return nullptr;
    }
    const Shape local_shape = MakePartitionedShape(shape, local_sharding_);
    ABSL_ASSIGN_OR_RETURN(HloInstruction * local, LocalizeNode(node, local_shape));
    if (local == nullptr ||
        !ShapeUtil::Compatible(local->shape(), local_shape)) {
      return nullptr;
    }
    memo_[node] = local;
    return local;
  }

  // Returns the local shard of `node` extended by `padding` along the
  // partitioned dimensions, or nullptr if it cannot be built. The extension
  // holds what surrounds `node` in the arrays it is a window of, and zeros
  // beyond them, so that the window does not have to be cut out of their
  // shards.
  absl::StatusOr<HloInstruction*> LocalizeWithSurroundings(
      const HloInstruction* node, const PaddingConfig& padding) {
    const Shape& shape = node->shape();
    if (!shape.IsArray() || shape.is_dynamic() ||
        ShapeUtil::IsZeroElementArray(shape) ||
        shape.dimensions().size() != target_shard_shape_.dimensions().size()) {
      return nullptr;
    }
    View view = WholeView(shape);
    Shape padded_shape = shape;
    for (int64_t d = 0; d < view.dims.size(); ++d) {
      if (IsPartitioned(d)) {
        view.starts[d] -= padding.dimensions(d).edge_padding_low();
        view.limits[d] += padding.dimensions(d).edge_padding_high();
        padded_shape.set_dimensions(d, view.limits[d] - view.starts[d]);
      }
    }
    ABSL_ASSIGN_OR_RETURN(HloInstruction * local, LocalizeView(node, view));
    if (local == nullptr ||
        !ShapeUtil::Compatible(
            local->shape(),
            MakePartitionedShape(padded_shape, local_sharding_))) {
      return nullptr;
    }
    return local;
  }

  // Pads `local`, the local shard of an array of `full_shape`, by `padding`.
  // Returns nullptr if it cannot.
  absl::StatusOr<HloInstruction*> Pad(HloInstruction* local,
                                      const Shape& full_shape,
                                      const PaddingConfig& padding,
                                      HloInstruction* pad_value,
                                      bool mask_invalid_region = true) {
    const int64_t rank = full_shape.dimensions().size();
    PaddingConfig partitioned_padding = MakeNoPaddingConfig(rank);
    PaddingConfig replicated_padding = MakeNoPaddingConfig(rank);
    Shape partitioned_padded_shape = full_shape;
    bool pads_partitioned = false;
    bool pads_replicated = false;
    for (int64_t d = 0; d < rank; ++d) {
      const PaddingConfig::PaddingConfigDimension& dimension =
          padding.dimensions(d);
      if (dimension.interior_padding() != 0 ||
          dimension.edge_padding_low() < 0 ||
          dimension.edge_padding_high() < 0) {
        return nullptr;
      }
      if (dimension.edge_padding_low() == 0 &&
          dimension.edge_padding_high() == 0) {
        continue;
      }
      if (IsPartitioned(d)) {
        *partitioned_padding.mutable_dimensions(d) = dimension;
        partitioned_padded_shape.set_dimensions(
            d, full_shape.dimensions(d) + dimension.edge_padding_low() +
                   dimension.edge_padding_high());
        pads_partitioned = true;
      } else {
        *replicated_padding.mutable_dimensions(d) = dimension;
        pads_replicated = true;
      }
    }
    if (pads_partitioned) {
      local = PadHelper(visitor_, AsPartitioned(local, full_shape), pad_value,
                        partitioned_padding,
                        TiledShapeForHalo(partitioned_padded_shape),
                        target_sharding_, mask_invalid_region);
      if (local == nullptr) {
        return nullptr;
      }
    }
    if (pads_replicated) {
      ABSL_ASSIGN_OR_RETURN(
          Shape padded_shape,
          ShapeInference::InferPadShape(local->shape(), pad_value->shape(),
                                        replicated_padding));
      PreserveLayoutOrderAndElementSize(local->shape(), padded_shape);
      local = visitor_.builder()->AddInstruction(HloInstruction::CreatePad(
          padded_shape, local, pad_value, replicated_padding));
    }
    return local;
  }

 private:
  // A window of an array with its dimensions permuted and reversed: dimension
  // `d` of the view is the range [starts[d], limits[d]) of dimension `dims[d]`
  // of the array, read backwards where `reversed[d]`.
  struct View {
    std::vector<int64_t> dims;
    std::vector<int64_t> starts;
    std::vector<int64_t> limits;
    std::vector<bool> reversed;

    bool operator==(const View& other) const = default;

    template <typename H>
    friend H AbslHashValue(H h, const View& view) {
      h = H::combine(std::move(h), view.dims, view.starts, view.limits,
                     view.reversed.size());
      for (bool r : view.reversed) {
        h = H::combine(std::move(h), r);
      }
      return h;
    }
  };

  // Whether a local shard is one of several shards along `dim`.
  bool IsPartitioned(int64_t dim) const {
    return ShardCountAtDim(local_sharding_, dim) > 1;
  }

  HloInstruction* Broadcast(const Shape& local_shape, HloInstruction* scalar) {
    return visitor_.builder()->AddInstruction(
        HloInstruction::CreateBroadcast(local_shape, scalar, {}));
  }

  // Expands the narrow dimensions of `shape` by their shard counts in
  // `target_sharding_` so that halo helpers can run under `target_sharding_`
  // without communicating along the narrow dimensions. Using `target_sharding_`
  // instead of `local_sharding_` keeps halo transfers within the active update
  // shards even when `target_sharding_` has a non-monotonic device assignment
  // whose replication groups `PartiallyReplicateTiledShardingOnDims` would
  // sort.
  Shape TiledShapeForHalo(const Shape& shape) const {
    Shape tiled = shape;
    for (int64_t dim : narrow_dims_) {
      tiled.set_dimensions(
          dim, shape.dimensions(dim) * ShardCountAtDim(target_sharding_, dim));
    }
    return tiled;
  }

  // Wraps `local` as a shard under `target_sharding_` with the narrow
  // dimensions expanded by `TiledShapeForHalo`. The copy carries the sharding,
  // because `local` may also be the shard of an instruction under another
  // sharding.
  PartitionedHlo AsPartitioned(HloInstruction* local, const Shape& full_shape) {
    HloInstruction* copy = visitor_.builder()->AddInstruction(
        HloInstruction::CreateUnary(local->shape(), HloOpcode::kCopy, local));
    copy->set_sharding(target_sharding_);
    return PartitionedHlo(copy, TiledShapeForHalo(full_shape),
                          visitor_.MakePartitioningState());
  }

  // Applies the local dimension permutation and reversal of `view` to `local`.
  HloInstruction* TransposeAndReverseLocal(HloInstruction* local,
                                           const View& view) {
    SpmdBuilder* builder = visitor_.builder();
    if (!absl::c_is_sorted(view.dims)) {
      local = builder->AddInstruction(HloInstruction::CreateTranspose(
          ShapeUtil::PermuteDimensions(view.dims, local->shape()), local,
          view.dims));
    }
    std::vector<int64_t> reversed_dims;
    for (int64_t d = 0; d < view.reversed.size(); ++d) {
      if (view.reversed[d]) {
        reversed_dims.push_back(d);
      }
    }
    if (!reversed_dims.empty()) {
      local = builder->AddInstruction(
          HloInstruction::CreateReverse(local->shape(), local, reversed_dims));
    }
    return local;
  }

  // Preserves `source`'s minor-to-major order and element_size_in_bits on a
  // same-rank, same-element-type derived shape such as a slice or pad.
  static void PreserveLayoutOrderAndElementSize(const Shape& source,
                                                Shape& target) {
    if (!source.has_layout() || !target.has_layout()) {
      return;
    }
    target.mutable_layout()->clear_minor_to_major();
    for (int64_t dim : source.layout().minor_to_major()) {
      target.mutable_layout()->add_minor_to_major(dim);
    }
    target.mutable_layout()->set_element_size_in_bits(
        source.layout().element_size_in_bits());
  }

  static View WholeView(const Shape& shape) {
    const int64_t rank = shape.dimensions().size();
    View view;
    view.dims.resize(rank);
    std::iota(view.dims.begin(), view.dims.end(), 0);
    view.starts.assign(rank, 0);
    view.limits.assign(shape.dimensions().begin(), shape.dimensions().end());
    view.reversed.assign(rank, false);
    return view;
  }

  // Returns the local shard of `view` of `source`, or nullptr if it cannot be
  // built. `source`, or its transpose by `view.dims`, has to be partitioned
  // like the target. Along a dimension that the local shard holds
  // unpartitioned, the range has to lie within one shard of `source`. Along a
  // partitioned one, each shard of the view is cut out of the shard of `source`
  // at the same tile index along the dimension that the view runs along, or at
  // the reversed index if the view is reversed, and the range is then taken
  // with a halo exchange. One collective-permute brings every cut to the
  // device of its local shard. Where the view reaches beyond `source` along a
  // partitioned dimension, it holds zeros.
  //
  // When `source` itself is partitioned like the target, a transposed view may
  // run along a mesh axis of `source` with another shard count than the axis
  // its local shards lie along. Along one dimension a local shard may then be a
  // whole number of shards of `source`, concatenated, or one of a whole number
  // of equal parts of a shard, each of which takes a collective-permute.
  absl::StatusOr<HloInstruction*> ExtractSourceView(
      const HloInstruction* source, View view) {
    if (source->shape().is_dynamic() || !source->has_sharding()) {
      return nullptr;
    }
    const HloSharding& source_sharding = source->sharding();
    if (source_sharding != target_sharding_ &&
        (!source_sharding.IsTiled() ||
         hlo_sharding_util::TransposeSharding(source_sharding, view.dims) !=
             target_sharding_)) {
      return nullptr;
    }
    const int64_t rank = view.dims.size();
    PaddingConfig beyond_source = MakeNoPaddingConfig(rank);
    bool reaches_beyond_source = false;
    for (int64_t d = 0; d < rank; ++d) {
      if (!IsPartitioned(d)) {
        continue;
      }
      const int64_t before = std::max<int64_t>(0, -view.starts[d]);
      const int64_t after = std::max<int64_t>(
          0, view.limits[d] - source->shape().dimensions(view.dims[d]));
      view.starts[d] += before;
      view.limits[d] -= after;
      beyond_source.mutable_dimensions(d)->set_edge_padding_low(
          view.reversed[d] ? after : before);
      beyond_source.mutable_dimensions(d)->set_edge_padding_high(
          view.reversed[d] ? before : after);
      reaches_beyond_source |= before > 0 || after > 0;
    }
    const Shape shard_shape =
        MakePartitionedShape(source->shape(), source_sharding);
    std::vector<int64_t> shard_starts(rank, 0);
    std::vector<int64_t> shard_limits(shard_shape.dimensions().begin(),
                                      shard_shape.dimensions().end());
    // Tile index of the single source shard along each dimension that the view
    // holds unpartitioned.
    std::vector<std::optional<int64_t>> single_source_shard(rank);
    std::vector<int64_t> halo_starts(rank, 0);
    std::vector<int64_t> halo_limits(rank, 0);
    Shape window_shape = source->shape();
    Shape pre_halo_shape = source->shape();
    bool needs_halo_slice = false;
    // The dimension of the view along which the shards are regrouped, if any,
    // and how: `shards_per_local` shards of `source` make one local shard, or
    // one shard of `source` makes `locals_per_shard` local shards.
    int64_t regrouped_dim = -1;
    int64_t shards_per_local = 1;
    int64_t locals_per_shard = 1;
    for (int64_t d = 0; d < rank; ++d) {
      const int64_t source_dim = view.dims[d];
      const int64_t size = view.limits[d] - view.starts[d];
      CHECK_GE(view.starts[d], 0);
      CHECK_GT(size, 0);
      CHECK_LE(view.limits[d], source->shape().dimensions(source_dim));
      window_shape.set_dimensions(d, size);
      const int64_t num_shards = ShardCountAtDim(source_sharding, source_dim);
      const int64_t shard_size = shard_shape.dimensions(source_dim);
      if (IsPartitioned(d)) {
        const int64_t num_local_shards = ShardCountAtDim(target_sharding_, d);
        if (num_shards != num_local_shards) {
          if (regrouped_dim >= 0 || num_shards <= 1) {
            return nullptr;
          }
          if (num_shards % num_local_shards == 0 &&
              num_shards / num_local_shards <=
                  kNarrowBoundaryMaxRegroupFactor) {
            shards_per_local = num_shards / num_local_shards;
          } else if (num_local_shards % num_shards == 0 &&
                     num_local_shards / num_shards <=
                         kNarrowBoundaryMaxRegroupFactor &&
                     shard_size % (num_local_shards / num_shards) == 0) {
            locals_per_shard = num_local_shards / num_shards;
          } else {
            return nullptr;
          }
          regrouped_dim = d;
        }
        // Uneven sharding pads the last source shard to `shard_size`. Reversing
        // the shards moves that trailing padding to the front of the reversed
        // axis, and regrouping retains the padded length (`num_shards *
        // shard_size`), shifting [starts[d], limits[d]) to [extent - limits[d],
        // extent - starts[d]) when reversed. The halo slice then crops
        // `pre_halo_shape` (length `extent`) to `size`.
        const int64_t extent = view.reversed[d] || regrouped_dim == d
                                   ? num_shards * shard_size
                                   : source->shape().dimensions(source_dim);
        halo_starts[d] =
            view.reversed[d] ? extent - view.limits[d] : view.starts[d];
        halo_limits[d] = halo_starts[d] + size;
        pre_halo_shape.set_dimensions(d, extent);
        needs_halo_slice |= size != extent;
        continue;
      }
      // Unpartitioned view dimension: the requested range must stay inside a
      // single source shard so each device can slice it locally before
      // permuting.
      pre_halo_shape.set_dimensions(d, size);
      halo_limits[d] = size;
      std::optional<int64_t> shard_index =
          SingleCoveringShardIndex(view.starts[d], view.limits[d], shard_size);
      if (!shard_index.has_value()) {
        return nullptr;
      }
      single_source_shard[source_dim] = *shard_index;
      shard_starts[source_dim] = view.starts[d] % shard_size;
      shard_limits[source_dim] = shard_starts[source_dim] + size;
    }

    // Avoid permuting full source shards across the mesh only to crop away most
    // of each shard afterwards.
    if (needs_halo_slice && ShapeUtil::ElementsIn(pre_halo_shape) >
                                kNarrowBoundaryMaxPreHaloToWindowRatio *
                                    ShapeUtil::ElementsIn(window_shape)) {
      return nullptr;
    }

    const HloSharding sharding =
        target_sharding_.UseNamedShardingLeaf()
            ? HloSharding::V3ToV2Sharding(target_sharding_.named_sharding())
            : target_sharding_;
    const HloSharding source_v2 =
        source_sharding.UseNamedShardingLeaf()
            ? HloSharding::V3ToV2Sharding(source_sharding.named_sharding())
            : source_sharding;
    const int64_t num_pieces = shards_per_local * locals_per_shard;
    std::vector<std::vector<std::pair<int64_t, int64_t>>> piece_pairs(
        num_pieces);
    std::vector<uint8_t> piece_moves(num_pieces, 0);
    sharding.EachTile([&](absl::Span<const int64_t> indices, int64_t device) {
      for (int64_t dim : narrow_dims_) {
        if (indices[dim] != update_shard_[dim]) {
          return;
        }
      }
      std::vector<int64_t> source_indices(rank);
      for (int64_t d = 0; d < rank; ++d) {
        if (d == regrouped_dim) {
          continue;
        }
        const int64_t source_dim = view.dims[d];
        if (single_source_shard[source_dim].has_value()) {
          source_indices[source_dim] = *single_source_shard[source_dim];
        } else if (view.reversed[d]) {
          source_indices[source_dim] =
              ShardCountAtDim(sharding, d) - 1 - indices[d];
        } else {
          source_indices[source_dim] = indices[d];
        }
      }
      if (regrouped_dim < 0) {
        const int64_t source_device =
            source_v2.tile_assignment()(source_indices);
        piece_moves[0] |= source_device != device;
        piece_pairs[0].emplace_back(source_device, device);
        return;
      }
      const int64_t regrouped_source_dim = view.dims[regrouped_dim];
      const int64_t regrouped_source_shards =
          ShardCountAtDim(source_v2, regrouped_source_dim);
      auto record_piece = [&](int64_t piece, int64_t index) {
        source_indices[regrouped_source_dim] =
            view.reversed[regrouped_dim] ? regrouped_source_shards - 1 - index
                                         : index;
        const int64_t source_device =
            source_v2.tile_assignment()(source_indices);
        piece_moves[piece] |= source_device != device;
        piece_pairs[piece].emplace_back(source_device, device);
      };
      if (locals_per_shard > 1) {
        const int64_t piece = indices[regrouped_dim] % locals_per_shard;
        record_piece(piece, indices[regrouped_dim] / locals_per_shard);
      } else {
        for (int64_t piece = 0; piece < shards_per_local; ++piece) {
          record_piece(piece,
                       indices[regrouped_dim] * shards_per_local + piece);
        }
      }
    });

    SpmdBuilder* builder = visitor_.builder();
    const std::vector<int64_t> strides(rank, 1);
    // Piece `piece` of every local shard along the regrouped dimension: the
    // shard of `source` number `piece` of those that make the local shard, or
    // the local shards that are part number `piece` of their shard of `source`.
    std::vector<HloInstruction*> pieces;
    pieces.reserve(num_pieces);
    for (int64_t piece = 0; piece < num_pieces; ++piece) {
      std::vector<int64_t> piece_starts = shard_starts;
      std::vector<int64_t> piece_limits = shard_limits;
      if (locals_per_shard > 1) {
        const int64_t source_dim = view.dims[regrouped_dim];
        const int64_t part_size =
            shard_shape.dimensions(source_dim) / locals_per_shard;
        const int64_t part =
            view.reversed[regrouped_dim] ? locals_per_shard - 1 - piece : piece;
        piece_starts[source_dim] = part * part_size;
        piece_limits[source_dim] = (part + 1) * part_size;
      }
      HloInstruction* window = visitor_.GetPartitionedHlo(source).hlo();
      ABSL_ASSIGN_OR_RETURN(Shape cut_shape, ShapeInference::InferSliceShape(
                                            window->shape(), piece_starts,
                                            piece_limits, strides));
      if (!ShapeUtil::Compatible(cut_shape, window->shape())) {
        PreserveLayoutOrderAndElementSize(window->shape(), cut_shape);
        window = builder->AddInstruction(HloInstruction::CreateSlice(
            cut_shape, window, piece_starts, piece_limits, strides));
      }
      if (piece_moves[piece]) {
        absl::c_sort(piece_pairs[piece]);
        window = visitor_.collective_ops_creator().create_collective_permute(
            builder, window, piece_pairs[piece], visitor_.NewChannel());
      }
      window = TransposeAndReverseLocal(window, view);
      pieces.push_back(window);
    }

    HloInstruction* window = pieces[0];
    if (shards_per_local > 1) {
      Shape local_shape = window->shape();
      local_shape.set_dimensions(
          regrouped_dim,
          shards_per_local * window->shape().dimensions(regrouped_dim));
      window = builder->AddInstruction(HloInstruction::CreateConcatenate(
          local_shape, pieces, regrouped_dim));
    } else if (locals_per_shard > 1) {
      // Only the collective-permute of its own part sends to a device.
      HloInstruction* ordinal = MakeTiledPartitionOrdinals(
          target_sharding_, visitor_.MakePartitioningState().partition_id,
          builder)[regrouped_dim];
      const PrimitiveType ordinal_type = ordinal->shape().element_type();
      HloInstruction* part =
          builder->AddInstruction(HloInstruction::CreateBinary(
              ordinal->shape(), HloOpcode::kRemainder, ordinal,
              builder->AddInstruction(HloInstruction::CreateConstant(
                  LiteralUtil::CreateR0(ordinal_type, locals_per_shard)))));
      for (int64_t piece = 1; piece < locals_per_shard; ++piece) {
        HloInstruction* is_part =
            builder->AddInstruction(HloInstruction::CreateCompare(
                ShapeUtil::MakeScalarShape(PRED), part,
                builder->AddInstruction(HloInstruction::CreateConstant(
                    LiteralUtil::CreateR0(ordinal_type, piece))),
                ComparisonDirection::kEq));
        window = builder->AddInstruction(HloInstruction::CreateTernary(
            window->shape(), HloOpcode::kSelect,
            Broadcast(ShapeUtil::ChangeElementType(window->shape(), PRED),
                      is_part),
            pieces[piece], window));
      }
    }
    if (needs_halo_slice) {
      const Shape tiled_window_shape = TiledShapeForHalo(window_shape);
      for (int64_t dim : narrow_dims_) {
        halo_limits[dim] = tiled_window_shape.dimensions(dim);
      }
      ABSL_ASSIGN_OR_RETURN(auto sliced,
                       HandleSliceHelper(tiled_window_shape, halo_starts,
                                         halo_limits, strides, target_sharding_,
                                         AsPartitioned(window, pre_halo_shape),
                                         target_sharding_, builder));
      if (!sliced.has_value()) {
        return nullptr;
      }
      window = sliced->hlo();
    }
    if (!reaches_beyond_source) {
      return window;
    }
    return Pad(
        window, window_shape, beyond_source,
        CreateZero(ShapeUtil::MakeScalarShape(window_shape.element_type()),
                   builder),
        /*mask_invalid_region=*/false);
  }

  // Returns the local shard of `view` of `node` built from views of its
  // operands, or nullptr if it cannot be built that way. A slice, a reverse, a
  // transpose and a reshape that moves size-1 dimensions only change which
  // elements of their operand the view reads, and an elementwise op is the
  // same op on the views of its operands.
  absl::StatusOr<HloInstruction*> LocalizeViewOfOperands(
      const HloInstruction* node, View view) {
    const int64_t rank = view.dims.size();
    switch (node->opcode()) {
      case HloOpcode::kCopy:
        return LocalizeView(node->operand(0), std::move(view));
      case HloOpcode::kSlice:
        for (int64_t d = 0; d < rank; ++d) {
          if (node->slice_strides(view.dims[d]) != 1) {
            return nullptr;
          }
          view.starts[d] += node->slice_starts(view.dims[d]);
          view.limits[d] += node->slice_starts(view.dims[d]);
        }
        return LocalizeView(node->operand(0), std::move(view));
      case HloOpcode::kReverse:
        for (int64_t d = 0; d < rank; ++d) {
          if (!absl::c_linear_search(node->dimensions(), view.dims[d])) {
            continue;
          }
          const int64_t size = node->shape().dimensions(view.dims[d]);
          const int64_t start = view.starts[d];
          view.starts[d] = size - view.limits[d];
          view.limits[d] = size - start;
          view.reversed[d] = !view.reversed[d];
        }
        return LocalizeView(node->operand(0), std::move(view));
      case HloOpcode::kTranspose:
        for (int64_t d = 0; d < rank; ++d) {
          view.dims[d] = node->dimensions(view.dims[d]);
        }
        return LocalizeView(node->operand(0), std::move(view));
      case HloOpcode::kReshape: {
        std::optional<std::vector<int64_t>> moved =
            ReshapeAsTranspose(node->operand(0)->shape(), node->shape());
        if (!moved.has_value()) {
          return nullptr;
        }
        for (int64_t d = 0; d < rank; ++d) {
          view.dims[d] = (*moved)[view.dims[d]];
        }
        return LocalizeView(node->operand(0), std::move(view));
      }
      default: {
        if (!IsExpandableElementwise(node)) {
          return nullptr;
        }
        std::vector<HloInstruction*> local_operands;
        local_operands.reserve(node->operand_count());
        for (const HloInstruction* operand : node->operands()) {
          if (!ShapeUtil::SameDimensions(operand->shape(), node->shape())) {
            return nullptr;
          }
          ABSL_ASSIGN_OR_RETURN(HloInstruction * local_operand,
                           LocalizeView(operand, view));
          if (local_operand == nullptr) {
            return nullptr;
          }
          local_operands.push_back(local_operand);
        }
        Shape local_shape = ShapeUtil::ChangeElementType(
            local_operands[0]->shape(), node->shape().element_type());
        if (local_shape.has_layout()) {
          if (node->shape().has_layout()) {
            local_shape.mutable_layout()->set_element_size_in_bits(
                node->shape().layout().element_size_in_bits());
          } else if (local_operands[0]->shape().element_type() !=
                     node->shape().element_type()) {
            local_shape.mutable_layout()->set_element_size_in_bits(0);
          }
        }
        return visitor_.builder()->AddInstruction(
            node->CloneWithNewOperands(local_shape, local_operands));
      }
    }
  }

  // Returns the local shard of `view` of `node`, or nullptr if it cannot be
  // built.
  absl::StatusOr<HloInstruction*> LocalizeView(const HloInstruction* node,
                                               const View& view) {
    const std::pair<const HloInstruction*, View> key(node, view);
    if (auto it = view_memo_.find(key); it != view_memo_.end()) {
      return it->second;
    }
    if (node->shape().is_dynamic() ||
        ++num_visited_ > kNarrowBoundaryMaxVisited) {
      return nullptr;
    }
    HloInstruction* local = nullptr;
    // An elementwise op with other users is computed for them anyway, so a view
    // of it costs one slice of its shard. Walking past it moves a view of each
    // operand instead, which only pays off when the operands are narrower.
    if (IsExpandableElementwise(node) && node->user_count() > 1 &&
        IsNoWiderThanOperands(node)) {
      ABSL_ASSIGN_OR_RETURN(local, ExtractSourceView(node, view));
    }
    if (local == nullptr) {
      ABSL_ASSIGN_OR_RETURN(local, LocalizeViewOfOperands(node, view));
    }
    if (local == nullptr) {
      // A view that leaves the partitioned dimensions as they are is a slice, a
      // transpose and a reverse of the local shard of `node`.
      const int64_t rank = view.dims.size();
      bool keeps_partitioned_dims = true;
      for (int64_t d = 0; d < rank; ++d) {
        const bool keeps_dim = view.dims[d] == d && !view.reversed[d] &&
                               view.starts[d] == 0 &&
                               view.limits[d] == node->shape().dimensions(d);
        keeps_partitioned_dims &=
            keeps_dim || (!IsPartitioned(d) && !IsPartitioned(view.dims[d]));
      }
      if (keeps_partitioned_dims) {
        ABSL_ASSIGN_OR_RETURN(local, Localize(node));
      }
      if (local == nullptr) {
        ABSL_ASSIGN_OR_RETURN(local, ExtractSourceView(node, view));
      } else {
        std::vector<int64_t> starts(rank, 0);
        std::vector<int64_t> limits(local->shape().dimensions().begin(),
                                    local->shape().dimensions().end());
        for (int64_t d = 0; d < rank; ++d) {
          if (!IsPartitioned(d)) {
            starts[view.dims[d]] = view.starts[d];
            limits[view.dims[d]] = view.limits[d];
          }
        }
        const std::vector<int64_t> strides(rank, 1);
        ABSL_ASSIGN_OR_RETURN(Shape cut_shape,
                         ShapeInference::InferSliceShape(local->shape(), starts,
                                                         limits, strides));
        if (!ShapeUtil::Compatible(cut_shape, local->shape())) {
          PreserveLayoutOrderAndElementSize(local->shape(), cut_shape);
          local =
              visitor_.builder()->AddInstruction(HloInstruction::CreateSlice(
                  cut_shape, local, starts, limits, strides));
        }
        local = TransposeAndReverseLocal(local, view);
      }
    }
    view_memo_.emplace(key, local);
    return local;
  }

  // When all sharded dimensions are narrow (so only the single update shard
  // reads the result), localize a scalar reshaped from an all-size-1 tensor of
  // target rank directly onto the update shard instead of replicating it across
  // all devices.
  absl::StatusOr<HloInstruction*> LocalizeScalar(const HloInstruction* scalar) {
    if (local_sharding_.IsReplicated() &&
        scalar->opcode() == HloOpcode::kReshape &&
        scalar->control_predecessors().empty() &&
        scalar->control_successors().empty() && !scalar->shape().is_dynamic()) {
      const HloInstruction* source = scalar->operand(0);
      if (!source->shape().is_dynamic() &&
          ShapeUtil::IsEffectiveScalar(source->shape()) &&
          source->shape().dimensions().size() ==
              target_shard_shape_.dimensions().size()) {
        ABSL_ASSIGN_OR_RETURN(HloInstruction * local, Localize(source));
        if (local != nullptr) {
          return visitor_.builder()->AddInstruction(
              HloInstruction::CreateReshape(scalar->shape(), local));
        }
      }
    }
    return visitor_.GetPartitionedHlo(scalar).Replicate().hlo();
  }

  absl::StatusOr<HloInstruction*> LocalizeNode(const HloInstruction* node,
                                               const Shape& local_shape) {
    switch (node->opcode()) {
      case HloOpcode::kCopy:
        return Localize(node->operand(0));
      case HloOpcode::kConstant:
        if (!node->literal().IsAllFirst()) {
          return LocalizeConstant(node, local_sharding_);
        }
        return Broadcast(
            local_shape,
            visitor_.builder()->AddInstruction(HloInstruction::CreateConstant(
                LiteralUtil::GetFirstScalarLiteral(node->literal()))));
      case HloOpcode::kBroadcast:
        return LocalizeBroadcast(node, local_shape);
      case HloOpcode::kIota:
        return LocalizeIndices(
            node->shape(), local_shape,
            Cast<HloIotaInstruction>(node)->iota_dimension());
      case HloOpcode::kPad:
        return LocalizePad(node, local_shape);
      case HloOpcode::kConcatenate:
        return LocalizeConcatenate(node, local_shape);
      case HloOpcode::kSlice:
      case HloOpcode::kReverse:
      case HloOpcode::kTranspose:
      case HloOpcode::kReshape: {
        const View view = WholeView(node->shape());
        ABSL_ASSIGN_OR_RETURN(HloInstruction * local,
                         LocalizeViewOfOperands(node, view));
        if (local != nullptr) {
          return local;
        }
        return ExtractSourceView(node, view);
      }
      case HloOpcode::kDynamicUpdateSlice:
        return LocalizeDynamicUpdateSlice(node, local_shape);
      case HloOpcode::kCustomCall:
        if (node->custom_call_target() != "_SPMDInternalOp_Wrap") {
          return nullptr;
        }
        return LocalizeWrap(node);
      default:
        if (!IsExpandableElementwise(node)) {
          return nullptr;
        }
        return LocalizeElementwise(node, local_shape);
    }
  }

  // Returns the local shard of the indices along `dim` of an array of
  // `full_shape`, or nullptr if it cannot be built.
  absl::StatusOr<HloInstruction*> LocalizeIndices(const Shape& full_shape,
                                                  const Shape& local_shape,
                                                  int64_t dim) {
    SpmdBuilder* builder = visitor_.builder();
    if (!IsPartitioned(dim)) {
      return builder->AddInstruction(
          HloInstruction::CreateIota(local_shape, dim));
    }
    // The indices of a shard start at its offset, which is exact in an integer
    // type.
    const PrimitiveType type = local_shape.element_type();
    if (!primitive_util::IsIntegralType(type)) {
      return nullptr;
    }
    const int64_t offset_dims[] = {dim};
    HloInstruction* offset =
        MakePartitionOffsets(full_shape, local_sharding_,
                             visitor_.MakePartitioningState().partition_id,
                             builder, type, offset_dims)[dim];
    return builder->AddInstruction(HloInstruction::CreateBinary(
        local_shape, HloOpcode::kAdd,
        builder->AddInstruction(HloInstruction::CreateIota(local_shape, dim)),
        Broadcast(local_shape, offset)));
  }

  // Returns the shard of `constant` under `sharding`. Every device holds the
  // whole constant, so it cuts its shard out of it without communication.
  HloInstruction* LocalizeConstant(const HloInstruction* constant,
                                   const HloSharding& sharding) {
    SpmdBuilder* builder = visitor_.builder();
    HloInstruction* whole = builder->AddInstruction(constant->Clone());
    whole->clear_sharding();
    if (sharding.IsReplicated()) {
      return whole;
    }
    HloInstruction* padded =
        PadBaseShapeBeforeUnevenTiledSharding(whole, sharding, builder);
    const Shape shard_shape = MakePartitionedShape(constant->shape(), sharding);
    return builder->AddInstruction(HloInstruction::CreateDynamicSlice(
        shard_shape, padded,
        MakePartitionOffsets(padded->shape(), sharding,
                             visitor_.MakePartitioningState().partition_id,
                             builder),
        shard_shape.dimensions()));
  }

  absl::StatusOr<HloInstruction*> LocalizeBroadcast(
      const HloInstruction* broadcast, const Shape& local_shape) {
    const HloInstruction* operand = broadcast->operand(0);
    // A rank-1 iota broadcast along one dimension holds the indices along
    // that dimension, as an iota of the result shape does.
    if (operand->opcode() == HloOpcode::kIota &&
        broadcast->dimensions().size() == 1) {
      return LocalizeIndices(broadcast->shape(), local_shape,
                             broadcast->dimensions(0));
    }
    if (ShapeUtil::IsScalar(operand->shape())) {
      ABSL_ASSIGN_OR_RETURN(HloInstruction * scalar, LocalizeScalar(operand));
      return Broadcast(local_shape, scalar);
    }
    if (operand->shape().is_dynamic()) {
      return nullptr;
    }
    absl::Span<const int64_t> dims = broadcast->dimensions();
    // Identity same-rank broadcast: localize its operand directly.
    if (ShapeUtil::SameDimensions(operand->shape(), broadcast->shape()) &&
        IsIdentityPermutation(dims)) {
      return Localize(operand);
    }
    // A constant operand has the dimensions `dims` of the broadcast, so its
    // local shard is its shard under `local_sharding_` without the other
    // dimensions. Removing dimensions keeps the rest in order, so `dims` has
    // to be sorted.
    if (operand->opcode() == HloOpcode::kConstant && absl::c_is_sorted(dims)) {
      std::vector<int64_t> new_dims;
      for (int64_t d = 0; d < local_shape.dimensions().size(); ++d) {
        if (!absl::c_linear_search(dims, d)) {
          new_dims.push_back(d);
        }
      }
      HloInstruction* local_operand = LocalizeConstant(
          operand, hlo_sharding_util::RemoveShapeDimensions(
                       hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
                           local_sharding_, new_dims),
                       new_dims));
      return visitor_.builder()->AddInstruction(
          HloInstruction::CreateBroadcast(local_shape, local_operand, dims));
    }
    // Degenerate broadcast lowered as broadcast(reshape(source)), where the
    // reshape drops only size-1 dimensions that are not partitioned in
    // `local_sharding_` and keeps the remaining dimensions in order. Localizing
    // `source` onto the update shard avoids replicating the squeezed tensor
    // across narrow dimensions via an all-reduce.
    if (operand->opcode() != HloOpcode::kReshape ||
        !operand->control_predecessors().empty() ||
        !operand->control_successors().empty()) {
      return nullptr;
    }
    const HloInstruction* source = operand->operand(0);
    const int64_t rank = broadcast->shape().dimensions().size();
    if (source->shape().is_dynamic() ||
        source->shape().dimensions().size() != rank) {
      return nullptr;
    }
    int64_t op_dim = 0;
    std::vector<int64_t> local_operand_dims;
    local_operand_dims.reserve(dims.size());
    for (int64_t d = 0; d < rank; ++d) {
      if (op_dim < dims.size() && dims[op_dim] == d) {
        if (source->shape().dimensions(d) !=
            operand->shape().dimensions(op_dim)) {
          return nullptr;
        }
        local_operand_dims.push_back(local_shape.dimensions(d));
        ++op_dim;
      } else if (source->shape().dimensions(d) != 1 || IsPartitioned(d)) {
        return nullptr;
      }
    }
    if (op_dim != dims.size()) {
      return nullptr;
    }
    ABSL_ASSIGN_OR_RETURN(HloInstruction * local_source, Localize(source));
    if (local_source == nullptr) {
      return nullptr;
    }
    const Shape local_operand_shape =
        ShapeUtil::MakeShape(local_shape.element_type(), local_operand_dims);
    HloInstruction* local_operand = visitor_.builder()->AddInstruction(
        HloInstruction::CreateReshape(local_operand_shape, local_source));
    return visitor_.builder()->AddInstruction(
        HloInstruction::CreateBroadcast(local_shape, local_operand, dims));
  }

  absl::StatusOr<HloInstruction*> LocalizePad(const HloInstruction* pad,
                                              const Shape& local_shape) {
    const HloInstruction* operand = pad->operand(0);
    // Negative padding drops elements, so the pad is taken as a padded window
    // of its operand.
    const int64_t rank = pad->shape().dimensions().size();
    View view = WholeView(operand->shape());
    Shape window_shape = operand->shape();
    PaddingConfig window_padding = MakeNoPaddingConfig(rank);
    for (int64_t d = 0; d < rank; ++d) {
      const PaddingConfig::PaddingConfigDimension& dimension =
          pad->padding_config().dimensions(d);
      if (dimension.interior_padding() != 0) {
        return nullptr;
      }
      // The part of the result that comes from the operand.
      const int64_t low = dimension.edge_padding_low();
      const int64_t first = std::max<int64_t>(0, low);
      const int64_t last = std::min(pad->shape().dimensions(d),
                                    low + operand->shape().dimensions(d));
      if (first >= last) {
        ABSL_ASSIGN_OR_RETURN(HloInstruction * pad_value,
                         LocalizeScalar(pad->operand(1)));
        return Broadcast(local_shape, pad_value);
      }
      view.starts[d] = first - low;
      view.limits[d] = last - low;
      window_shape.set_dimensions(d, last - first);
      window_padding.mutable_dimensions(d)->set_edge_padding_low(first);
      window_padding.mutable_dimensions(d)->set_edge_padding_high(
          pad->shape().dimensions(d) - last);
    }
    ABSL_ASSIGN_OR_RETURN(HloInstruction * window, LocalizeView(operand, view));
    if (window == nullptr) {
      return nullptr;
    }
    ABSL_ASSIGN_OR_RETURN(HloInstruction * pad_value,
                     LocalizeScalar(pad->operand(1)));
    return Pad(window, window_shape, window_padding, pad_value);
  }

  absl::StatusOr<HloInstruction*> LocalizeConcatenate(
      const HloInstruction* concatenate, const Shape& local_shape) {
    if (IsPartitioned(concatenate->concatenate_dimension())) {
      return nullptr;
    }
    std::vector<HloInstruction*> local_operands;
    local_operands.reserve(concatenate->operand_count());
    for (const HloInstruction* operand : concatenate->operands()) {
      ABSL_ASSIGN_OR_RETURN(HloInstruction * local_operand, Localize(operand));
      if (local_operand == nullptr) {
        return nullptr;
      }
      local_operands.push_back(local_operand);
    }
    return visitor_.builder()->AddInstruction(HloInstruction::CreateConcatenate(
        local_shape, local_operands, concatenate->concatenate_dimension()));
  }

  absl::StatusOr<HloInstruction*> LocalizeDynamicUpdateSlice(
      const HloInstruction* dus, const Shape& local_shape) {
    const HloInstruction* base = dus->operand(0);
    const HloInstruction* update = dus->operand(1);
    const int64_t rank = dus->shape().dimensions().size();
    for (int64_t d = 0; d < rank; ++d) {
      if (IsPartitioned(d) &&
          update->shape().dimensions(d) != base->shape().dimensions(d)) {
        return nullptr;
      }
    }
    ABSL_ASSIGN_OR_RETURN(HloInstruction * local_base, Localize(base));
    if (local_base == nullptr) {
      return nullptr;
    }
    ABSL_ASSIGN_OR_RETURN(HloInstruction * local_update, Localize(update));
    if (local_update == nullptr) {
      return nullptr;
    }
    std::vector<HloInstruction*> starts(rank);
    for (int64_t d = 0; d < rank; ++d) {
      const HloInstruction* start = dus->operand(2 + d);
      if (IsPartitioned(d) ||
          update->shape().dimensions(d) == base->shape().dimensions(d)) {
        // `update` covers `base` along `d`, so any start clamps to 0.
        starts[d] = CreateZero(start->shape(), visitor_.builder());
      } else {
        starts[d] = visitor_.GetPartitionedHlo(start).Replicate().hlo();
      }
    }
    return visitor_.builder()->AddInstruction(
        HloInstruction::CreateDynamicUpdateSlice(local_shape, local_base,
                                                 local_update, starts));
  }

  absl::StatusOr<HloInstruction*> LocalizeWrap(const HloInstruction* wrap) {
    // The handler of the op has partitioned this wrap under the same sharding,
    // so its halo exchange is known to fit the shards.
    absl::StatusOr<SpmdWrapConfig> config = ParseSpmdWrapConfig(wrap);
    if (!config.ok() || !IsPartitioned(config->dimension)) {
      return nullptr;
    }
    const HloInstruction* operand = wrap->operand(0);
    if (!operand->has_sharding() || operand->sharding() != target_sharding_) {
      return nullptr;
    }
    ABSL_ASSIGN_OR_RETURN(HloInstruction * local_operand, Localize(operand));
    if (local_operand == nullptr) {
      return nullptr;
    }
    const int64_t dim = config->dimension;
    Shape pre_wrap_shape = TiledShapeForHalo(operand->shape());
    pre_wrap_shape.set_dimensions(dim,
                                  config->LogicalInputSize(operand->shape()));
    const bool has_padded_input = config->input_size.has_value();
    return visitor_.EmitWrapOnLocalShard(
        local_operand, pre_wrap_shape, target_sharding_, dim,
        config->left_amount, config->right_amount,
        has_padded_input
            ? std::optional<int64_t>(operand->shape().dimensions(dim))
            : std::nullopt,
        has_padded_input ? std::optional<int64_t>(wrap->shape().dimensions(dim))
                         : std::nullopt);
  }

  absl::StatusOr<HloInstruction*> LocalizeElementwise(
      const HloInstruction* node, const Shape& local_shape) {
    std::vector<HloInstruction*> local_operands;
    local_operands.reserve(node->operand_count());
    for (const HloInstruction* operand : node->operands()) {
      if (!ShapeUtil::SameDimensions(operand->shape(), node->shape())) {
        return nullptr;
      }
      ABSL_ASSIGN_OR_RETURN(HloInstruction * local_operand, Localize(operand));
      if (local_operand == nullptr) {
        return nullptr;
      }
      local_operands.push_back(local_operand);
    }
    return visitor_.builder()->AddInstruction(
        node->CloneWithNewOperands(local_shape, local_operands));
  }

  SpmdPartitioningVisitor& visitor_;
  const HloSharding& target_sharding_;
  // `target_sharding_` with the narrow dimensions replicated.
  const HloSharding local_sharding_;
  const Shape& target_shard_shape_;
  const std::vector<int64_t> narrow_dims_;
  const std::vector<int64_t> update_shard_;
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> memo_;
  absl::flat_hash_map<std::pair<const HloInstruction*, View>, HloInstruction*>
      view_memo_;
  int num_visited_ = 0;
};

}  // namespace

absl::StatusOr<HloInstruction*>
SpmdPartitioningVisitor::TryLocalizeNarrowBoundaryUpdate(
    const HloInstruction* hlo, const HloInstruction* piece_update_tensor,
    const std::vector<int64_t>& piece_dus_starts, const Shape& target_shape,
    HloInstruction* zero_elem_op,
    absl::Span<const HloInstruction* const> pending_unaries) {
  const HloSharding& sharding = hlo->sharding();
  // Preprocess strips manual subgroups only from direct operands, while
  // NarrowBoundaryLocalizer traverses deeper operands.
  if (!sharding.IsTiled() || sharding.HasPartialReplication() ||
      sharding.HasNonReplicatedSubgroup() || device_groups_.has_value()) {
    return nullptr;
  }
  const Shape& update_shape = piece_update_tensor->shape();
  if (target_shape.is_dynamic() || update_shape.is_dynamic()) {
    return nullptr;
  }
  const Shape target_shard_shape = MakePartitionedShape(target_shape, sharding);
  const int64_t rank = target_shape.dimensions().size();
  std::vector<int64_t> narrow_dims;
  std::vector<int64_t> update_shard(rank, -1);
  // Where the update goes within the part of the target that its local shard
  // stands for: one shard along the narrow dimensions and the whole target
  // along the others.
  PaddingConfig placement = MakeNoPaddingConfig(rank);
  for (int64_t d = 0; d < rank; ++d) {
    const int64_t start = piece_dus_starts[d];
    const int64_t size = update_shape.dimensions(d);
    int64_t part_start = 0;
    int64_t part_size = target_shape.dimensions(d);
    if (ShardCountAtDim(sharding, d) > 1 && size < part_size) {
      const int64_t shard_size = target_shard_shape.dimensions(d);
      if (std::optional<int64_t> shard =
              SingleCoveringShardIndex(start, start + size, shard_size);
          shard.has_value()) {
        narrow_dims.push_back(d);
        update_shard[d] = *shard;
        part_start = *shard * shard_size;
        part_size = shard_size;
      }
    }
    placement.mutable_dimensions(d)->set_edge_padding_low(start - part_start);
    placement.mutable_dimensions(d)->set_edge_padding_high(
        part_start + part_size - start - size);
  }
  if (narrow_dims.empty()) {
    return nullptr;
  }

  // The callers read the result only where the update is written. Along the
  // partitioned dimensions the rest of the target may therefore hold what
  // surrounds the update in its sources, which saves the halo exchanges that
  // cut the update out of them and pad it into place.
  Shape placed_shape = update_shape;
  Shape placed_local_shape = update_shape;
  PaddingConfig remaining_placement = placement;
  bool extends_partitioned = false;
  for (int64_t d = 0; d < rank; ++d) {
    const int64_t num_shards = ShardCountAtDim(sharding, d);
    if (num_shards > 1 && update_shard[d] < 0) {
      if (placement.dimensions(d).edge_padding_low() > 0 ||
          placement.dimensions(d).edge_padding_high() > 0) {
        placed_shape.set_dimensions(d, target_shape.dimensions(d));
        placed_local_shape.set_dimensions(d, target_shard_shape.dimensions(d));
        remaining_placement.mutable_dimensions(d)->set_edge_padding_low(0);
        remaining_placement.mutable_dimensions(d)->set_edge_padding_high(0);
        extends_partitioned = true;
      } else {
        placed_local_shape.set_dimensions(
            d, CeilOfRatio(update_shape.dimensions(d), num_shards));
      }
    }
  }
  std::optional<NarrowBoundaryLocalizer> localizer;
  HloInstruction* update = nullptr;
  const bool exceeds_unary_element_limit = ExceedsPendingUnaryElementLimit(
      placed_local_shape, update_shape, piece_dus_starts, target_shape,
      sharding, pending_unaries);
  if (extends_partitioned && !exceeds_unary_element_limit) {
    localizer.emplace(*this, sharding, target_shard_shape, narrow_dims,
                      update_shard);
    ABSL_ASSIGN_OR_RETURN(update, localizer->LocalizeWithSurroundings(
                                 piece_update_tensor, placement));
  }
  if (update == nullptr) {
    placed_shape = update_shape;
    remaining_placement = placement;
    // Use a fresh localizer for the fallback so a failed surroundings probe
    // neither consumes its visit budget nor leaves stale entries in view_memo_.
    localizer.emplace(*this, sharding, target_shard_shape, narrow_dims,
                      update_shard);
    ABSL_ASSIGN_OR_RETURN(update, localizer->Localize(piece_update_tensor));
  }
  if (update == nullptr) {
    return nullptr;
  }
  update = ApplyPendingUnaries(update, pending_unaries, &b_);
  ABSL_ASSIGN_OR_RETURN(update,
                   localizer->Pad(update, placed_shape, remaining_placement,
                                  zero_elem_op, /*mask_invalid_region=*/false));
  if (update == nullptr ||
      !ShapeUtil::Compatible(update->shape(), target_shard_shape)) {
    return nullptr;
  }
  return update;
}

absl::StatusOr<HloInstruction*>
SpmdPartitioningVisitor::ProcessUpdatePieceExtractOperand(
    HloInstruction* hlo, const HloInstruction* input_tensor,
    const HloInstruction* piece_update_tensor,
    std::vector<int64_t> piece_dus_starts, HloInstruction* current_input,
    HloInstruction* zeroElemOp,
    absl::Span<const HloInstruction* const> pending_unaries) {
  auto add_hlo = [&](std::unique_ptr<HloInstruction> to_add) {
    return b_.AddInstruction(std::move(to_add));
  };

  // An update computed by elementwise ops from slices: build it from the
  // slices' operands at the shard shape instead of padding the narrow result,
  // when that lets at least one slice skip its communication.
  if (IsExpandableElementwise(piece_update_tensor) &&
      piece_update_tensor->user_count() == 1 &&
      !ExceedsPendingUnaryElementLimit(
          MakePartitionedShape(hlo->shape(), hlo->sharding()),
          piece_update_tensor->shape(), piece_dus_starts, hlo->shape(),
          hlo->sharding(), pending_unaries)) {
    // Every op of the chain must be used only within it, so that the narrow
    // chain and the partitioned slices feeding it die afterwards.
    absl::flat_hash_set<const HloInstruction*> chain;
    CollectElementwiseChain(piece_update_tensor, chain);
    bool closed = true;
    for (const HloInstruction* node : chain) {
      if (node == piece_update_tensor) {
        continue;
      }
      for (const HloInstruction* user : node->users()) {
        if (!chain.contains(user)) {
          closed = false;
          break;
        }
      }
      if (!closed) {
        break;
      }
    }
    if (closed) {
      bool any_comm_free = false;
      absl::flat_hash_map<const HloInstruction*, HloInstruction*> memo;
      ABSL_ASSIGN_OR_RETURN(
          HloInstruction * expanded,
          ExpandElementwiseUpdate(hlo, input_tensor, piece_update_tensor,
                                  piece_dus_starts, current_input, zeroElemOp,
                                  chain, memo, &any_comm_free));
      if (expanded != nullptr && any_comm_free) {
        if (!pending_unaries.empty()) {
          expanded = ApplyPendingUnaries(expanded, pending_unaries, &b_);
          expanded->set_sharding(hlo->sharding());
        }
        return expanded;
      }
    }
  }

  const HloInstruction* actual_update = piece_update_tensor;
  std::optional<ShapeUtil::ShapeEqualityDescriptor> reshape_desc;
  while (actual_update->user_count() == 1) {
    if (actual_update->has_sharding() &&
        actual_update->sharding().IsReplicated()) {
      break;
    }
    if (actual_update->opcode() == HloOpcode::kCopy) {
      actual_update = actual_update->operand(0);
    } else if (actual_update->opcode() == HloOpcode::kReshape &&
               !reshape_desc.has_value()) {
      auto desc = ShapeUtil::InsertedOrDeleted1SizedDimensions(
          actual_update->operand(0)->shape(), actual_update->shape());
      if (desc.has_value()) {
        reshape_desc = desc;
        actual_update = actual_update->operand(0);
      } else {
        break;
      }
    } else if (actual_update->opcode() == HloOpcode::kDynamicUpdateSlice &&
               !reshape_desc.has_value()) {
      const HloInstruction* update_operand = actual_update->operand(1);
      bool update_covers_whole_piece = true;
      bool all_constant = true;

      for (int i = 0; i < actual_update->shape().dimensions().size(); ++i) {
        if (actual_update->operand(2 + i)->opcode() != HloOpcode::kConstant) {
          all_constant = false;
          break;
        }
        if (update_operand->shape().dimensions(i) !=
            actual_update->shape().dimensions(i)) {
          update_covers_whole_piece = false;
          break;
        }
      }

      if (!all_constant) {
        break;
      }

      if (!update_covers_whole_piece) {
        break;
      }

      actual_update = update_operand;
    } else {
      break;
    }
  }

  HloInstruction* newOperand = nullptr;

  if (actual_update->opcode() == HloOpcode::kBroadcast) {
    // Check if we are broadcasting a scalar, in which case we can simply
    // broadcast the operand to the output shape instead of padding.
    bool enableBroadcastOptimization =
        actual_update->operand(0)->shape().dimensions().empty();
    if (enableBroadcastOptimization) {
      const HloInstruction* scalar = actual_update->operand(0);
      if (scalar->opcode() == HloOpcode::kReshape &&
          GetPartitionedHlo(scalar->operand(0)).sharding().IsTiled()) {
        ABSL_ASSIGN_OR_RETURN(HloInstruction * localized,
                         TryLocalizeNarrowBoundaryUpdate(
                             hlo, piece_update_tensor, piece_dus_starts,
                             hlo->shape(), zeroElemOp, pending_unaries));
        if (localized != nullptr) {
          return localized;
        }
      }
      // Use the result shard shape; input_tensor may be null (concatenate
      // handler) or have a different sharding.
      Shape broadcast_shape =
          MakePartitionedShape(hlo->shape(), hlo->sharding());
      HloInstruction* scalar_val = ApplyPendingUnaries(
          GetPartitionedHlo(scalar).Replicate().hlo(), pending_unaries, &b_);
      newOperand = add_hlo(
          HloInstruction::CreateBroadcast(broadcast_shape, scalar_val, {}));
      newOperand->set_sharding(hlo->sharding());
    }
  } else {
    const HloInstruction* leaf = piece_update_tensor;
    std::vector<int64_t> reverse_dims;
    while (leaf->opcode() == HloOpcode::kCopy ||
           leaf->opcode() == HloOpcode::kReverse) {
      if (leaf->opcode() == HloOpcode::kReverse) {
        for (int64_t d : leaf->dimensions()) {
          if (absl::c_linear_search(reverse_dims, d)) {
            std::erase(reverse_dims, d);
          } else {
            reverse_dims.push_back(d);
          }
        }
      }
      leaf = leaf->operand(0);
    }

    std::optional<SliceDesc> sd = DescribeSliceLeaf(leaf);
    if (sd.has_value()) {
      bool slice_expand_eligible = true;

      bool needs_slice = false;
      bool needs_pad = false;

      std::vector<int64_t> post_to_pre;

      if (!reverse_dims.empty()) {
        const HloSharding& source_sharding =
            GetPartitionedHlo(sd->source).sharding();
        for (int64_t dim : reverse_dims) {
          if (ShardCountAtDim(hlo->sharding(), dim) > 1 ||
              (source_sharding.IsTiled() &&
               ShardCountAtDim(source_sharding, dim) > 1)) {
            // TODO(wmoses): Add support slice of reversed shardable dimension.
            slice_expand_eligible = false;
            break;
          }
        }
      }

      if (reshape_desc.has_value()) {
        // TODO(wmoses): Add support slice of reshape and reverse
        if (!reverse_dims.empty()) {
          slice_expand_eligible = false;
        }
        post_to_pre.resize(hlo->shape().dimensions().size());
        int64_t pre_idx = 0;
        int64_t post_idx = 0;
        while (post_idx < hlo->shape().dimensions().size()) {
          if (std::find(reshape_desc->deleted_dimensions.begin(),
                        reshape_desc->deleted_dimensions.end(),
                        pre_idx) != reshape_desc->deleted_dimensions.end()) {
            pre_idx++;
          } else if (std::find(reshape_desc->inserted_dimensions.begin(),
                               reshape_desc->inserted_dimensions.end(),
                               post_idx) !=
                     reshape_desc->inserted_dimensions.end()) {
            post_to_pre[post_idx] = -1;
            post_idx++;
          } else {
            post_to_pre[post_idx] = pre_idx;
            post_idx++;
            pre_idx++;
          }
        }
      } else {
        post_to_pre.resize(hlo->shape().dimensions().size());
        for (int i = 0; i < hlo->shape().dimensions().size(); ++i) {
          post_to_pre[i] = i;
        }
      }

      std::vector<int64_t> pre_to_post(sd->shape.dimensions().size(), -1);
      for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
        if (post_to_pre[i] != -1) {
          pre_to_post[post_to_pre[i]] = i;
        }
      }

      size_t num_dims = sd->shape.dimensions().size();
      std::vector<int64_t> new_slice_starts(num_dims, 0);
      std::vector<int64_t> new_slice_limits(num_dims, 0);
      std::vector<int64_t> new_slice_strides(num_dims, 1);

      PaddingConfig padding_config2;
      for (int64_t i = 0; i < sd->shape.dimensions().size(); ++i) {
        int64_t orig_slice_start = sd->starts[i];
        int64_t orig_slice_limit = sd->limits[i];

        if (absl::c_linear_search(reverse_dims, i)) {
          orig_slice_start = sd->source->shape().dimensions(i) - sd->limits[i];
          orig_slice_limit = sd->source->shape().dimensions(i) - sd->starts[i];
        }

        int64_t slice_start = orig_slice_start;
        int64_t slice_stride = sd->strides[i];

        if (slice_stride != 1) {
          slice_expand_eligible = false;
          break;
        }

        new_slice_limits[i] = sd->source->shape().dimensions(i);

        auto* padding_dim = padding_config2.add_dimensions();
        padding_dim->set_interior_padding(0);

        int64_t dus_dim = pre_to_post[i];
        if (dus_dim != -1) {
          int64_t dus_start = piece_dus_starts[dus_dim];
          int64_t dus_limit = hlo->shape().dimensions(dus_dim);

          int64_t length_of_operand_to_pad = sd->source->shape().dimensions(i);
          if (slice_start > dus_start) {
            needs_slice = true;
            new_slice_starts[i] = slice_start - dus_start;
            length_of_operand_to_pad -= new_slice_starts[i];
            padding_dim->set_edge_padding_low(0);
          } else {
            padding_dim->set_edge_padding_low(dus_start - slice_start);
            needs_pad |= slice_start != dus_start;
          }

          int64_t new_ending =
              padding_dim->edge_padding_low() + length_of_operand_to_pad;

          if (new_ending > dus_limit) {
            needs_slice = true;
            new_slice_limits[i] -= (new_ending - dus_limit);
            padding_dim->set_edge_padding_high(0);
          } else {
            if (new_ending != dus_limit) {
              needs_pad = true;
            }
            padding_dim->set_edge_padding_high(dus_limit - new_ending);
          }
        } else {
          // Deleted dimension
          new_slice_starts[i] = slice_start;
          new_slice_limits[i] = orig_slice_limit;
          padding_dim->set_edge_padding_low(0);
          padding_dim->set_edge_padding_high(0);
          if (new_slice_limits[i] - new_slice_starts[i] <
              sd->source->shape().dimensions(i)) {
            needs_slice = true;
          }
        }
      }
      if (slice_expand_eligible) {
        PartitionedHlo replacement = GetPartitionedHlo(sd->source);
        // None of the reverse dimensions are sharded so we can reverse them
        // locally on each partition.
        if (!reverse_dims.empty()) {
          replacement = replacement.CloneWithNewHlo(b_.AddInstruction(
              HloInstruction::CreateReverse(replacement.hlo()->shape(),
                                            replacement.hlo(), reverse_dims)));
        }

        if (reshape_desc.has_value()) {
          // Fallback path for rank-changing reshapes
          bool is_communication_free = true;
          const HloSharding& rep_sharding = replacement.sharding();
          const HloSharding& hlo_sharding = hlo->sharding();

          if (!rep_sharding.IsTiled() || !hlo_sharding.IsTiled()) {
            is_communication_free = false;
          } else {
            for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
              int64_t pre_dim = post_to_pre[i];
              if (pre_dim != -1) {
                if (ShardCountAtDim(hlo_sharding, i) !=
                    ShardCountAtDim(rep_sharding, pre_dim)) {
                  is_communication_free = false;
                  break;
                }
              }
            }
            if (is_communication_free) {
              for (int64_t i = 0; i < rep_sharding.TiledDataRank(); ++i) {
                if (std::find(post_to_pre.begin(), post_to_pre.end(), i) ==
                    post_to_pre.end()) {
                  if (rep_sharding.dimension(i) > 1) {
                    is_communication_free = false;
                    break;
                  }
                }
              }
            }
          }

          std::vector<int64_t> local_starts_comms_free = new_slice_starts;
          std::vector<int64_t> local_limits_comms_free = new_slice_limits;
          PaddingConfig local_pc_comms_free = padding_config2;

          if (is_communication_free) {
            for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
              int64_t pre_dim = post_to_pre[i];
              if (pre_dim != -1 && ShardCountAtDim(hlo_sharding, i) > 1) {
                int64_t dus_start = piece_dus_starts[i];
                int64_t slice_start = sd->starts[pre_dim];
                int64_t slice_size = sd->shape.dimensions(pre_dim);
                if (dus_start != slice_start) {
                  is_communication_free = false;
                  break;
                }
                int64_t shard_size = hlo->shape().dimensions(i) /
                                     ShardCountAtDim(hlo_sharding, i);
                local_starts_comms_free[pre_dim] = slice_start % shard_size;
                local_limits_comms_free[pre_dim] =
                    local_starts_comms_free[pre_dim] + slice_size;
                local_pc_comms_free.mutable_dimensions(pre_dim)
                    ->set_edge_padding_low(0);
                local_pc_comms_free.mutable_dimensions(pre_dim)
                    ->set_edge_padding_high(0);
              }
            }
          }

          if (is_communication_free) {
            new_slice_starts = local_starts_comms_free;
            new_slice_limits = local_limits_comms_free;
            padding_config2 = local_pc_comms_free;
            needs_slice = true;
            needs_pad = false;
          }

          ABSL_ASSIGN_OR_RETURN(
              std::optional<PartitionedHlo> sliced,
              SliceSourceAndApplyPendingUnaries(
                  hlo, piece_update_tensor, piece_dus_starts, *sd, sd->sharding,
                  replacement, needs_slice, new_slice_starts, new_slice_limits,
                  new_slice_strides, pending_unaries, &b_));
          if (!sliced.has_value()) {
            return nullptr;
          }
          replacement = *sliced;

          if (needs_pad) {
            Shape base_padded_shape = replacement.base_shape();
            for (int i = 0; i < sd->shape.dimensions().size(); ++i) {
              base_padded_shape.set_dimensions(
                  i, padding_config2.dimensions(i).edge_padding_low() +
                         base_padded_shape.dimensions(i) +
                         padding_config2.dimensions(i).edge_padding_high());
            }

            newOperand =
                PadHelper(*this, replacement, zeroElemOp, padding_config2,
                          base_padded_shape, replacement.sharding(),
                          /*mask_invalid_region=*/false);
            if (!newOperand) {
              ABSL_ASSIGN_OR_RETURN(Shape padded_shape,
                               ShapeInference::InferPadShape(
                                   replacement.hlo()->shape(),
                                   zeroElemOp->shape(), padding_config2));
              newOperand = add_hlo(
                  HloInstruction::CreatePad(padded_shape, replacement.hlo(),
                                            zeroElemOp, padding_config2));
              newOperand->set_sharding(replacement.sharding());
            }
          } else {
            newOperand = replacement.hlo();
          }

          auto partitioned_dus_shape =
              MakePartitionedShape(hlo->shape(), hlo->sharding());
          newOperand = add_hlo(
              HloInstruction::CreateReshape(partitioned_dus_shape, newOperand));
          newOperand->set_sharding(hlo->sharding());
        } else {
          // Original path
          ABSL_ASSIGN_OR_RETURN(
              newOperand,
              TryExtractCommunicationFreeSliceOperand(
                  hlo, piece_update_tensor, piece_dus_starts, *sd, reverse_dims,
                  replacement, new_slice_starts, new_slice_limits,
                  new_slice_strides, padding_config2, zeroElemOp,
                  pending_unaries, &b_));
          if (newOperand == nullptr) {
            // Building a narrow piece on the shards that it is written to
            // usually moves less data than slicing it out of its source for
            // every shard.
            ABSL_ASSIGN_OR_RETURN(HloInstruction * localized,
                             TryLocalizeNarrowBoundaryUpdate(
                                 hlo, piece_update_tensor, piece_dus_starts,
                                 hlo->shape(), zeroElemOp, pending_unaries));
            if (localized != nullptr) {
              return localized;
            }

            // Keep the expanded window in `hlo->sharding()` rather than
            // `sd->sharding` so a narrow slice replicated along the update
            // dimension does not all-gather the wider window only for
            // PadHelper to partition it back. If `replacement` is already
            // replicated (or unsharded along every sliced dimension), keep
            // its sharding so slicing and padding stay local.
            bool source_local_slice = replacement.sharding().IsReplicated() ||
                                      replacement.sharding().IsTiled();
            for (int64_t i = 0; source_local_slice && i < num_dims; ++i) {
              if ((new_slice_starts[i] > 0 ||
                   new_slice_limits[i] < sd->source->shape().dimensions(i)) &&
                  ShardCountAtDim(replacement.sharding(), i) > 1) {
                source_local_slice = false;
              }
            }
            const HloSharding& slice_sharding =
                source_local_slice ? replacement.sharding() : hlo->sharding();
            ABSL_ASSIGN_OR_RETURN(
                std::optional<PartitionedHlo> sliced,
                SliceSourceAndApplyPendingUnaries(
                    hlo, piece_update_tensor, piece_dus_starts, *sd,
                    slice_sharding, replacement, needs_slice, new_slice_starts,
                    new_slice_limits, new_slice_strides, pending_unaries, &b_));
            if (!sliced.has_value()) {
              return nullptr;
            }
            replacement = *sliced;

            if (needs_pad) {
              newOperand =
                  PadHelper(*this, replacement, zeroElemOp, padding_config2,
                            hlo->shape(), hlo->sharding(),
                            /*mask_invalid_region=*/false);
              CHECK_NE(newOperand, nullptr);
            } else {
              // The source may be laid out differently from the DUS (a
              // get-tuple-element left without a sharding is replicated by
              // default); the piece has to be in the DUS's layout.
              if (replacement.sharding() != hlo->sharding()) {
                replacement = replacement.Reshard(hlo->sharding());
              }
              newOperand = replacement.hlo();
            }
          }
        }
        TF_RET_CHECK(
            ShapeUtil::Compatible(newOperand->shape(), current_input->shape()))
            << newOperand->shape() << " vs. " << current_input->shape();
      }
    }
  }

  return newOperand;
}

absl::StatusOr<bool>
SpmdPartitioningVisitor::TryHandleConcatenateWithConstantOffsets(
    HloInstruction* hlo) {
  const HloSharding& sharding = hlo->sharding();
  // Preprocess strips manual subgroups only from direct operands, while
  // ProcessUpdatePiece traverses deeper operands.
  if (hlo->shape().IsTuple() || !sharding.IsTiled() ||
      hlo->operand_count() < 2 || device_groups_.has_value()) {
    return false;
  }
  const int64_t dim = hlo->concatenate_dimension();
  const int64_t num_shards = sharding.dimension(dim);
  if (num_shards <= 1) {
    return false;
  }
  const int64_t rank = hlo->shape().dimensions().size();
  const int64_t full_size = hlo->shape().dimensions(dim);
  const int64_t shard_size = CeilOfRatio(full_size, num_shards);

  // The largest operand stays where it is; the others are written in around
  // it.
  int64_t largest = 0;
  std::vector<int64_t> offsets(hlo->operand_count());
  int64_t offset = 0;
  for (int64_t i = 0; i < hlo->operand_count(); ++i) {
    offsets[i] = offset;
    offset += hlo->operand(i)->shape().dimensions(dim);
    if (hlo->operand(i)->shape().dimensions(dim) >
        hlo->operand(largest)->shape().dimensions(dim)) {
      largest = i;
    }
  }
  // Halo exchange only reaches the direct neighbour, so every shift has to be
  // smaller than a shard: the largest operand's offset, and the size of each
  // operand written in over it. The largest operand must match the output
  // sharding so only a shift along `dim` is needed; narrow operands may also be
  // replicated along `dim` (or fully replicated), letting ProcessUpdatePiece
  // localize them onto the update shard or slice/pad locally.
  if (offsets[largest] >= shard_size ||
      !hlo->operand(largest)->has_sharding() ||
      hlo->operand(largest)->sharding() != sharding) {
    return false;
  }
  const HloSharding replicated_on_dim =
      hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(sharding, {dim});
  for (int64_t i = 0; i < hlo->operand_count(); ++i) {
    if (i == largest) {
      continue;
    }
    const HloInstruction* operand = hlo->operand(i);
    if (operand->shape().dimensions(dim) >= shard_size ||
        !operand->has_sharding()) {
      return false;
    }
    const HloSharding& operand_sharding = operand->sharding();
    if (operand_sharding != sharding && operand_sharding != replicated_on_dim &&
        !operand_sharding.IsReplicated()) {
      return false;
    }
  }

  PaddingConfig padding_config;
  for (int64_t d = 0; d < rank; ++d) {
    auto* padding_dim = padding_config.add_dimensions();
    padding_dim->set_interior_padding(0);
    padding_dim->set_edge_padding_low(d == dim ? offsets[largest] : 0);
    padding_dim->set_edge_padding_high(
        d == dim ? full_size - offsets[largest] -
                       hlo->operand(largest)->shape().dimensions(dim)
                 : 0);
  }
  HloInstruction* zero = b_.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::Zero(hlo->shape().element_type())));
  HloInstruction* current =
      PadHelper(*this, GetPartitionedHlo(hlo->operand(largest)), zero,
                padding_config, hlo->shape(), sharding,
                /*mask_invalid_region=*/false);
  if (current == nullptr) {
    return false;
  }
  for (int64_t i = 0; i < hlo->operand_count(); ++i) {
    if (i == largest) {
      continue;
    }
    std::vector<int64_t> starts(rank, 0);
    starts[dim] = offsets[i];
    ABSL_ASSIGN_OR_RETURN(current,
                     ProcessUpdatePiece(hlo, /*input_tensor=*/nullptr,
                                        hlo->operand(i), starts, current));
  }
  SetPartitionedHlo(hlo, current);
  return true;
}

absl::Status
SpmdPartitioningVisitor::HandleDUSAllPartitionedSliceDimsHaveConstantIndices(
    HloInstruction* hlo, const HloInstruction* input_tensor,
    const HloInstruction* update_tensor) {
  // Partitioned slice dimensions have constant starts (or full-size slices,
  // whose start is clamped to 0). AnalyzeDynamicUpdateSlice allows runtime
  // starts only on dimensions that are not partitioned: there every shard
  // holds the dimension in full, so the update is applied to the region at
  // those starts, cut out with a dynamic-slice and put back with a
  // dynamic-update-slice (which clamp the starts identically).
  const int64_t rank = hlo->shape().dimensions().size();
  std::vector<int64_t> top_dus_starts(rank, 0);
  Shape region_shape = hlo->shape();
  std::vector<HloInstruction*> region_starts(rank, nullptr);
  bool has_dynamic_start = false;
  for (int64_t d = 0; d < rank; ++d) {
    const HloInstruction* dus_index = hlo->operand(d + 2);
    if (update_tensor->shape().dimensions(d) == hlo->shape().dimensions(d)) {
      continue;
    }
    if (dus_index->IsConstant()) {
      top_dus_starts[d] = dus_index->literal().GetIntegralAsS64({}).value();
      continue;
    }
    CHECK_EQ(hlo->sharding().dimension(d), 1);
    region_shape.set_dimensions(d, update_tensor->shape().dimensions(d));
    region_starts[d] = GetPartitionedHlo(dus_index).Replicate().hlo();
    has_dynamic_start = true;
  }

  HloInstruction* current_result =
      GetPartitionedHlo(input_tensor).Reshard(hlo->sharding()).hlo();

  if (!has_dynamic_start) {
    ABSL_ASSIGN_OR_RETURN(current_result,
                     ProcessUpdatePiece(hlo, input_tensor, update_tensor,
                                        top_dus_starts, current_result));
    SetPartitionedHlo(hlo, current_result);
    return absl::OkStatus();
  }

  const Shape& index_shape = hlo->operand(2)->shape();
  for (HloInstruction*& start : region_starts) {
    if (start == nullptr) {
      start = CreateZero(index_shape, &b_);
    }
  }
  const Shape shard_region_shape =
      MakePartitionedShape(region_shape, hlo->sharding());
  HloInstruction* region = b_.AddInstruction(HloInstruction::CreateDynamicSlice(
      shard_region_shape, current_result, region_starts,
      shard_region_shape.dimensions()));
  ABSL_ASSIGN_OR_RETURN(region,
                   ProcessUpdatePiece(hlo, input_tensor, update_tensor,
                                      top_dus_starts, region, &region_shape));
  current_result = b_.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
      current_result->shape(), current_result, region, region_starts));

  SetPartitionedHlo(hlo, current_result);
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleDynamicUpdateSlice(
    HloInstruction* hlo) {
  if (hlo->sharding().IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }
  const HloInstruction* input_tensor = hlo->operand(0);
  const HloInstruction* update_tensor = hlo->operand(1);

  std::vector<HloInstruction*> new_indices;
  new_indices.reserve(hlo->shape().dimensions().size());
  for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
    const HloInstruction* index = hlo->operand(i + 2);
    if (update_tensor->shape().dimensions(i) == hlo->shape().dimensions(i)) {
      new_indices.emplace_back(CreateZero(index->shape(), &b_));
    } else {
      // Replicate the indices.
      new_indices.emplace_back(GetPartitionedHlo(index).Replicate().hlo());
    }
  }

  // Refer to go/dus-spmd for more details.
  DynamicUpdateSliceAnalysis analysis = AnalyzeDynamicUpdateSlice(hlo);

  // All partitioned slice dimensions have compile-time constant indices. It is
  // currently enabled for enzyme only. Skip under manual subgroups because
  // Preprocess strips them only from direct operands, not deeper operands.
  if (analysis.method == DynamicUpdateSliceMethod::
                             kAllPartitionedSliceDimsHaveConstantIndices &&
      module_->config().debug_options().xla_enable_enzyme_comms_opt() &&
      !device_groups_.has_value()) {
    return HandleDUSAllPartitionedSliceDimsHaveConstantIndices(
        hlo, input_tensor, update_tensor);
  }

  // Keep the sharding for input and output since the update is fully contained
  // in a single partition.
  if (analysis.method == DynamicUpdateSliceMethod::kUpdateOnASinglePartition) {
    return HandleDUSSinglePartitionUpdate(hlo, input_tensor, update_tensor,
                                          new_indices, analysis.slice_dims,
                                          analysis.partitioned_slice_dims);
  }

  // The default method is to replicate the slice dimensions for all involved
  // tensors.
  return HandleDUSDefault(hlo, input_tensor, update_tensor, new_indices,
                          analysis.slice_dims);
}

absl::Status SpmdPartitioningVisitor::HandleGetTupleElement(
    HloInstruction* hlo) {
  if (hlo->sharding().IsManual()) {
    return DefaultAction(hlo);
  }
  const auto& tuple = GetPartitionedHlo(hlo->operand(0));
  auto gte = b_.AddInstruction(HloInstruction::CreateGetTupleElement(
      ShapeUtil::GetTupleElementShape(tuple.hlo()->shape(), hlo->tuple_index()),
      tuple.hlo(), hlo->tuple_index()));
  const auto source_sharding =
      tuple.sharding().GetSubSharding(tuple.base_shape(), {hlo->tuple_index()});
  gte->set_sharding(source_sharding);
  PartitionedHlo source_partitioned_gte(
      gte, tuple.base_shape().tuple_shapes(hlo->tuple_index()),
      MakePartitioningState());
  SetPartitionedHlo(hlo, source_partitioned_gte.Reshard(hlo->sharding()));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleInfeed(HloInstruction* hlo) {
  const Shape& shape = ShapeUtil::GetTupleElementShape(hlo->shape(), 0);
  auto token = GetPartitionedHlo(hlo->operand(0)).hlo();
  if (ShapeUtil::GetLeafCount(shape) == 0) {
    // TODO(b/155819021): HloSharding has issues with tuple-shaped sharding: it
    // requires one element for an empty tuple, but leaf-count number of
    // elements for non-empty tuple. So if it has a nested empty tuple, we
    // cannot invoke GetSubSharding() since it expects a sharding for the empty
    // tuple. This is a workaround for that case.
    SetPartitionedHlo(hlo, b_.AddInstruction(HloInstruction::CreateInfeed(
                               shape, token, hlo->infeed_config())));
    return absl::OkStatus();
  }
  auto sharding = hlo->sharding().GetSubSharding(hlo->shape(), {0});
  auto shard_shape = MakePartitionedShape(shape, sharding);
  if (EvenlyPartitions(shape, sharding)) {
    SetPartitionedHlo(hlo, b_.AddInstruction(HloInstruction::CreateInfeed(
                               shard_shape, token, hlo->infeed_config())));
    return absl::OkStatus();
  }

  if (hlo->sharding().UniqueDevice()) {
    return HandleSingleDevice(hlo);
  }

  // Create a branch for each unique partitioned shape.
  std::vector<Shape> per_branch_partitioned_shapes;
  std::vector<int32_t> conditional_branch_indices(num_partitions_);
  for (int64_t i = 0; i < num_partitions_; ++i) {
    auto partitioned_shape =
        MakeNonPaddedShapeForGivenPartition(shape, sharding, i);
    int64_t matching_existing_index = 0;
    for (; matching_existing_index < per_branch_partitioned_shapes.size();
         ++matching_existing_index) {
      if (ShapeUtil::Compatible(
              partitioned_shape,
              per_branch_partitioned_shapes[matching_existing_index])) {
        break;
      }
    }
    if (matching_existing_index < per_branch_partitioned_shapes.size()) {
      conditional_branch_indices[i] = matching_existing_index;
    } else {
      conditional_branch_indices[i] = per_branch_partitioned_shapes.size();
      per_branch_partitioned_shapes.push_back(std::move(partitioned_shape));
    }
  }

  HloInstruction* branch_index;
  auto state = MakePartitioningState();
  if (per_branch_partitioned_shapes.size() == num_partitions_) {
    // Use partition ID as the branch index if each partition has its own
    // branch.
    branch_index = state.partition_id;
    // PartitionId's output is U32 but conditional requires S32.
    if (branch_index->shape().element_type() != S32) {
      branch_index = b_.AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(branch_index->shape(), S32),
          branch_index));
    }
  } else {
    // Otherwise, use a constant table to look up the branch index.
    auto branch_index_table = b_.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR1<int32_t>(conditional_branch_indices)));
    branch_index = b_.AddInstruction(HloInstruction::CreateDynamicSlice(
        ShapeUtil::MakeShape(S32, {1}), branch_index_table,
        {state.partition_id}, {1}));
    branch_index = b_.AddInstruction(HloInstruction::CreateReshape(
        ShapeUtil::MakeShape(S32, {}), branch_index));
  }

  std::vector<HloComputation*> branches(per_branch_partitioned_shapes.size());
  for (int64_t i = 0; i < branches.size(); ++i) {
    SpmdBuilder branch_b(absl::StrCat("infeed_branch_", i), visiting_hlo_);
    auto param = branch_b.AddInstruction(HloInstruction::CreateParameter(
        /*parameter_number=*/0, token->shape(), "infeed_token_param"));
    auto infeed = branch_b.AddInstruction(HloInstruction::CreateInfeed(
        per_branch_partitioned_shapes[i], param, hlo->infeed_config()));
    if (!ShapeUtil::Compatible(per_branch_partitioned_shapes[i], shard_shape)) {
      std::function<HloInstruction*(const ShapeIndex&, HloInstruction*)>
          pad_infeed = [&](const ShapeIndex& index,
                           HloInstruction* infeed_element) -> HloInstruction* {
        if (index == ShapeIndex({1})) {
          // Token.
          return infeed_element;
        }
        const Shape& element_shape =
            ShapeUtil::GetSubshape(infeed->shape(), index);
        if (element_shape.IsTuple() &&
            element_shape.tuple_shapes().size() > 0) {
          std::vector<HloInstruction*> padded_elements(
              element_shape.tuple_shapes().size());
          for (int64_t i = 0; i < padded_elements.size(); ++i) {
            auto sub_index = index;
            sub_index.push_back(i);
            padded_elements[i] = pad_infeed(
                sub_index,
                branch_b.AddInstruction(HloInstruction::CreateGetTupleElement(
                    ShapeUtil::GetSubshape(element_shape, {i}), infeed_element,
                    i)));
          }
          return branch_b.AddInstruction(
              HloInstruction::CreateTuple(padded_elements));
        }
        const Shape& pad_shape = ShapeUtil::GetSubshape(
            shard_shape, ShapeIndexView(index).subspan(1));
        if (ShapeUtil::Compatible(element_shape, pad_shape)) {
          return infeed_element;
        }
        if (element_shape.IsArray()) {
          CHECK(pad_shape.IsArray());
          return PadToShape(infeed_element, pad_shape, &branch_b);
        }
        CHECK(element_shape.IsTuple());
        CHECK(element_shape.tuple_shapes().empty());
        return CreateZero(pad_shape, &branch_b);
      };
      pad_infeed({}, infeed);
    }
    branches[i] = module_->AddEmbeddedComputation(branch_b.Build());
  }
  SetPartitionedHlo(
      hlo, b_.AddInstruction(HloInstruction::CreateConditional(
               ShapeUtil::MakeTupleShape({shard_shape, token->shape()}),
               branch_index, branches,
               std::vector<HloInstruction*>(branches.size(), token))));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandlePad(HloInstruction* hlo) {
  auto result = PadHelper(*this, GetPartitionedHlo(hlo->operand(0)),
                          GetPartitionedHlo(hlo->operand(1)).Replicate().hlo(),
                          hlo->padding_config(), hlo->shape(), hlo->sharding());
  if (!result) {
    return DefaultAction(hlo);
  }
  SetPartitionedHlo(hlo, result);
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleParameter(HloInstruction* hlo) {
  SetPartitionedHlo(hlo, [&]() {
    auto shard_shape = MakePartitionedShape(hlo->shape(), hlo->sharding());
    auto new_param = b_.AddInstruction(HloInstruction::CreateParameter(
        hlo->parameter_number(), shard_shape, "param"));
    if (hlo->parameter_replicated_at_leaf_buffers()) {
      new_param->set_parameter_replicated_at_leaf_buffers(
          *hlo->parameter_replicated_at_leaf_buffers());
    }
    return new_param;
  });
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleReduce(HloInstruction* hlo) {
  int64_t input_count = 1;
  if (hlo->shape().IsTuple()) {
    input_count = hlo->shape().tuple_shapes().size();
    CHECK_GT(input_count, 0);
  }
  if (hlo->sharding().IsSingleDevice()) {
    std::vector<HloInstruction*> new_operands(input_count * 2, nullptr);
    for (auto i = 0; i != input_count; ++i) {
      // Handle variadic reduce sharding.
      HloSharding subsharding =
          hlo->sharding().IsTuple()
              ? hlo->sharding().GetSubSharding(hlo->shape(), {i})
              : hlo->sharding();
      CHECK(!subsharding.IsTuple() && subsharding.IsSingleDevice());
      // Partition reduce operands and init values.
      new_operands[i] =
          GetPartitionedHlo(hlo->operand(i)).Reshard(subsharding).hlo();
      new_operands[input_count + i] =
          GetPartitionedHlo(hlo->operand(input_count + i))
              .Reshard(subsharding)
              .hlo();
    }
    auto clone = b_.AddInstruction(
        hlo->CloneWithNewOperands(hlo->shape(), new_operands));
    clone->copy_sharding(hlo);
    SetPartitionedHlo(
        hlo, PartitionedHlo(clone, hlo->shape(), MakePartitioningState())
                 .Reshard(hlo->sharding()));
    return absl::OkStatus();
  }

  std::vector<PartitionedHlo> inputs;
  std::vector<HloInstruction*> inits;
  std::vector<int64_t> preserved_dims;
  for (int64_t i = 0; i < hlo->operand(0)->shape().dimensions().size(); ++i) {
    if (!absl::c_linear_search(hlo->dimensions(), i)) {
      preserved_dims.push_back(i);
    }
  }

  for (int64_t operand_id = 0; operand_id < input_count; ++operand_id) {
    inits.push_back(GetPartitionedHlo(hlo->operand(operand_id + input_count))
                        .Replicate()
                        .hlo());
    inputs.push_back(GetPartitionedHlo(hlo->operand(operand_id)));
    if (operand_id > 0) {
      // Make sure all operands are sharded in the same way.
      inputs.back() = inputs.back().Reshard(inputs[0].sharding());
    }
    if (!inputs[0].sharding().IsReplicatedOrSingleDevice()) {
      inputs.back() =
          inputs.back().PadWithValue(inits[operand_id], /*left_padded_dims=*/{},
                                     /*skipped_dims=*/preserved_dims);
    }
  }

  std::vector<const Shape*> new_operand_shapes(input_count * 2);
  for (int64_t i = 0; i < input_count; ++i) {
    new_operand_shapes[i] = &inputs[i].hlo()->shape();
    new_operand_shapes[i + input_count] = &inits[i]->shape();
  }
  // Create the shard shape of the reduce result.
  ABSL_ASSIGN_OR_RETURN(
      auto reduce_shape,
      ShapeInference::InferReduceShape(new_operand_shapes, hlo->dimensions(),
                                       hlo->to_apply()->ComputeProgramShape()));

  std::vector<HloInstruction*> input_hlos(input_count);
  for (int64_t i = 0; i < input_count; ++i) {
    input_hlos[i] = inputs[i].hlo();
  }
  auto local_reduce = b_.AddInstruction(HloInstruction::CreateReduce(
      reduce_shape, input_hlos, inits, hlo->dimensions(), hlo->to_apply()));
  if (hlo->has_frontend_attribute(sdy::kHasUnreducedAxes)) {
    local_reduce->add_frontend_attribute(sdy::kHasUnreducedAxes, "true");
  }

  SetPartitionedHlo(hlo, [&]() {
    HloInstruction* reduce = local_reduce;
    const bool reduce_sharded_dimension =
        !inputs[0].sharding().IsReplicatedOrSingleDevice() &&
        absl::c_any_of(hlo->dimensions(), [&](int64_t i) {
          return inputs[0].sharding().dimension(i) > 1;
        });
    if (reduce_sharded_dimension) {
      if (inputs[0].sharding().HasPartialReplication()) {
        preserved_dims.push_back(inputs[0].base_shape().dimensions().size());
      }
      if (local_reduce->shape().IsArray()) {
        reduce = partitioner_->AllReduceAlongShardingDims(
            &b_, local_reduce, inputs[0].sharding(), next_channel_id_,
            hlo->dimensions(), collective_ops_creator_, hlo->to_apply());
      } else {
        auto grouped = hlo_sharding_util::GroupShardingOnDims(
            inputs[0].sharding(), preserved_dims);
        auto grouped_state = CreatePerGroupPartitioningState(
            inputs[0].state(), grouped.device_groups, &b_);
        std::vector<HloInstruction*> all_gathered_partial_results(input_count);
        for (int64_t i = 0; i < input_count; ++i) {
          auto gte = b_.AddInstruction(HloInstruction::CreateGetTupleElement(
              ShapeUtil::GetTupleElementShape(reduce_shape, i), local_reduce,
              i));
          auto expanded_shape = input_hlos[i]->shape();
          auto all_gather_shape = input_hlos[i]->shape();
          for (int64_t dim : hlo->dimensions()) {
            expanded_shape.set_dimensions(dim, 1);
            all_gather_shape.set_dimensions(
                dim, inputs[0].sharding().dimension(dim));
          }
          auto reshape = b_.AddInstruction(
              HloInstruction::CreateReshape(expanded_shape, gte));
          // Replicate per group.
          reshape->set_sharding(grouped.sharding);
          all_gathered_partial_results[i] =
              PartitionedHlo(reshape, all_gather_shape, grouped_state)
                  .Replicate()
                  .hlo();
        }
        reduce = b_.AddInstruction(HloInstruction::CreateReduce(
            reduce_shape, all_gathered_partial_results, inits,
            hlo->dimensions(), hlo->to_apply()));
      }
    }
    auto sharding = hlo_sharding_util::RemoveShapeDimensions(
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            inputs[0].sharding(), hlo->dimensions()),
        hlo->dimensions());
    if (local_reduce->shape().IsArray()) {
      reduce->set_sharding(sharding);
    } else {
      reduce->set_sharding(HloSharding::Tuple(
          reduce->shape(), std::vector<HloSharding>(input_count, sharding)));
    }
    return PartitionedHlo(reduce, hlo->shape(), MakePartitioningState())
        .Reshard(hlo->sharding())
        .hlo();
  });
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleReverse(HloInstruction* hlo) {
  auto reverse = Cast<HloReverseInstruction>(hlo);
  if (reverse->sharding().IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }
  auto operand = GetPartitionedHlo(reverse->operand(0))
                     .Reshard(hlo_sharding_util::ReverseSharding(
                         reverse->sharding(), reverse->dimensions()));
  auto left_padded_operand =
      HaloExchangeToPadOnLeft(operand, reverse->dimensions());
  if (!left_padded_operand) {
    return DefaultAction(hlo);
  }
  SetPartitionedHlo(hlo,
                    b_.AddInstruction(hlo->CloneWithNewOperands(
                        left_padded_operand->shape(), {left_padded_operand})));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleShuffle(HloInstruction* hlo) {
  auto* shuffle = Cast<HloShuffleInstruction>(hlo);
  if (shuffle->mode() != ShuffleMode::kRotate ||
      shuffle->sharding().IsReplicatedOrSingleDevice() ||
      (shuffle->operand(0)->has_sharding() &&
       shuffle->operand(0)->sharding().IsReplicated())) {
    return DefaultAction(hlo);
  }
  const HloSharding& sharding = shuffle->sharding();
  for (int64_t dim : shuffle->dimensions()) {
    TF_RET_CHECK(sharding.dimension(dim) == 1 ||
                 shuffle->shape().dimensions(dim) == 0)
        << "Shuffle (mode " << ShuffleModeToString(shuffle->mode())
        << ") along sharded dimension " << dim
        << " should have been preprocessed into custom call: "
        << hlo->ToString();
  }
  PartitionedHlo operand =
      GetPartitionedHlo(shuffle->operand(0)).Reshard(shuffle->sharding());
  SetPartitionedHlo(hlo, b_.AddInstruction(hlo->CloneWithNewOperands(
                             operand.hlo()->shape(), {operand.hlo()})));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleWhile(HloInstruction* hlo) {
  const HloSharding& sharding = hlo->sharding();
  HloInstruction* whileOp = b_.AddInstruction(HloInstruction::CreateWhile(
      MakePartitionedShape(hlo->shape(), sharding), hlo->while_condition(),
      hlo->while_body(),
      GetPartitionedHlo(hlo->operand(0)).Reshard(sharding).hlo()));
  hlo->SetupDerivedInstruction(whileOp);
  SetPartitionedHlo(hlo, whileOp);
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleConditional(HloInstruction* hlo) {
  std::vector<HloInstruction*> branch_args;
  branch_args.reserve(hlo->branch_count());
  for (int64_t i = 0; i < hlo->branch_count(); ++i) {
    branch_args.push_back(GetPartitionedHlo(hlo->operand(i + 1)).hlo());
  }

  SetPartitionedHlo(hlo, [&] {
    HloInstruction* cond = GetPartitionedHlo(hlo->operand(0)).hlo();
    if (!hlo->operand(0)->sharding().IsManual()) {
      // We replicate the predicate of the conditional (the first operand) so
      // that all partitions follow the same control flow.
      if (hlo->operand(0)->sharding().IsManualSubgroup()) {
        auto grouped_sharding = hlo_sharding_util::GetManualSubgroupSharding(
            hlo->operand(0)->sharding());
        grouped_sharding.sharding = HloSharding::Replicate();
        cond =
            GetPartitionedHlo(hlo->operand(0))
                .Reshard(hlo_sharding_util::UngroupSharding(grouped_sharding))
                .hlo();
      } else {
        cond = GetPartitionedHlo(hlo->operand(0)).Replicate().hlo();
      }
    }
    return b_.AddInstruction(HloInstruction::CreateConditional(
        MakePartitionedShape(hlo->shape(), hlo->sharding()), cond,
        hlo->called_computations(), branch_args));
  });
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleOptimizationBarrier(
    HloInstruction* hlo) {
  return HandleElementwise(hlo);
}

absl::Status SpmdPartitioningVisitor::HandleOutfeed(HloInstruction* hlo) {
  if (hlo->sharding().IsSingleDevice()) {
    return HandleSingleDevice(hlo);
  }
  if (hlo->sharding().IsManual()) {
    std::vector<HloInstruction*> new_operands;
    new_operands.reserve(hlo->operand_count());
    for (int64_t i = 0; i < hlo->operand_count(); ++i) {
      new_operands.push_back(
          GetPartitionedHlo(hlo->operand(i)).Reshard(hlo->sharding()).hlo());
    }
    auto clone = b_.AddInstruction(
        hlo->CloneWithNewOperands(hlo->shape(), new_operands));
    SetPartitionedHlo(hlo, clone);
    return absl::OkStatus();
  }

  // TODO(b/260756663): Remove this fixup once this bug is fixed.
  // The sharding for an outfeed might include sharding for the outfeed_shape
  // and sharding for the output tuple. Piece out the sharding for the outfeed
  // shape if needed.
  HloSharding sharding = hlo->sharding();
  const Shape& shape = hlo->operand(0)->shape();
  const int64_t required_leaves = HloSharding::RequiredLeaves(shape);

  // if the sharding is a tuple with one extra element as compared to outfeed
  // shape, "fix up" the sharding to exclude the output tuple.
  if (sharding.IsTuple() &&
      sharding.tuple_elements().size() == required_leaves + 1) {
    if (shape.IsTuple()) {
      sharding = HloSharding::Tuple(
          shape,
          absl::MakeSpan(sharding.tuple_elements().data(), required_leaves));
    } else {
      sharding = sharding.tuple_elements().front();
    }
  }

  auto partitioned_operand =
      GetPartitionedHlo(hlo->operand(0)).Reshard(sharding);
  const auto& operand = partitioned_operand.hlo();
  auto token = GetPartitionedHlo(hlo->operand(1)).hlo();

  if (EvenlyPartitions(shape, sharding)) {
    Shape outfeed_shape = operand->shape();
    ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(hlo->outfeed_shape(),
                                                        &outfeed_shape));
    SetPartitionedHlo(
        hlo, b_.AddInstruction(HloInstruction::CreateOutfeed(
                 outfeed_shape, operand, token, hlo->outfeed_config())));
    return absl::OkStatus();
  }

  // Create a branch for each unique partitioned shape.
  std::vector<Shape> per_branch_partitioned_shapes;
  std::vector<int32_t> conditional_branch_indices(num_partitions_);
  for (int64_t i = 0; i < num_partitions_; ++i) {
    auto partitioned_shape =
        MakeNonPaddedShapeForGivenPartition(shape, sharding, i);
    int64_t matching_existing_index = 0;
    for (; matching_existing_index < per_branch_partitioned_shapes.size();
         ++matching_existing_index) {
      if (ShapeUtil::Compatible(
              partitioned_shape,
              per_branch_partitioned_shapes[matching_existing_index])) {
        break;
      }
    }
    if (matching_existing_index < per_branch_partitioned_shapes.size()) {
      conditional_branch_indices[i] = matching_existing_index;
    } else {
      conditional_branch_indices[i] = per_branch_partitioned_shapes.size();
      per_branch_partitioned_shapes.push_back(std::move(partitioned_shape));
    }
  }

  // Get branch index for this partition.
  HloInstruction* branch_index;
  auto state = MakePartitioningState();
  if (per_branch_partitioned_shapes.size() == num_partitions_) {
    // Use partition ID as the branch index if each partition has its own
    // branch.
    branch_index = state.partition_id;
    // PartitionId's output is U32 but conditional requires S32.
    if (branch_index->shape().element_type() != S32) {
      branch_index = b_.AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(branch_index->shape(), S32),
          branch_index));
    }
  } else {
    // Otherwise, use a constant table to look up the branch index.
    auto branch_index_table = b_.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR1<int32_t>(conditional_branch_indices)));
    branch_index = b_.AddInstruction(HloInstruction::CreateDynamicSlice(
        ShapeUtil::MakeShape(S32, {1}), branch_index_table, {partition_id_},
        {1}));
    branch_index = b_.AddInstruction(HloInstruction::CreateReshape(
        ShapeUtil::MakeShape(S32, {}), branch_index));
  }

  // Flatten tuple-shaped operand elements together with token so the
  // conditional branch parameter is a flat tuple.
  HloInstruction* branch_arg = PackFlatTuple({operand, token}, &b_);

  // Create conditional for the outfeed.
  std::vector<HloComputation*> branches(per_branch_partitioned_shapes.size());
  for (int64_t i = 0; i < branches.size(); ++i) {
    SpmdBuilder branch_b(absl::StrCat("outfeed_branch_", i), visiting_hlo_);
    // Create flat tuple param within the branch.
    HloInstruction* param =
        branch_b.AddInstruction(HloInstruction::CreateParameter(
            /*parameter_number=*/0, branch_arg->shape(),
            "outfeed_token_param"));
    std::vector<HloInstruction*> unpacked =
        UnpackFlatTuple(param, {operand, token}, &branch_b);
    HloInstruction* outfeed_data = MaybeSliceOutfeedData(
        unpacked[0], per_branch_partitioned_shapes[i], &branch_b);
    HloInstruction* outfeed_token = unpacked[1];
    ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(
        hlo->outfeed_shape(), &per_branch_partitioned_shapes[i]));
    branch_b.AddInstruction(HloInstruction::CreateOutfeed(
        per_branch_partitioned_shapes[i], outfeed_data, outfeed_token,
        hlo->outfeed_config()));
    branches[i] = module_->AddEmbeddedComputation(branch_b.Build());
  }
  SetPartitionedHlo(
      hlo, b_.AddInstruction(HloInstruction::CreateConditional(
               token->shape(), branch_index, branches,
               std::vector<HloInstruction*>(branches.size(), branch_arg))));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleRng(HloInstruction* hlo) {
  if (hlo->sharding().IsSingleDevice()) {
    return HandleSingleDevice(hlo);
  }
  auto clone_from_original = [&](const HloSharding& shared_sharding) {
    std::vector<HloInstruction*> new_operands;
    new_operands.reserve(hlo->operand_count());
    for (int64_t i = 0; i < hlo->operand_count(); ++i) {
      new_operands.push_back(
          GetPartitionedHlo(hlo->operand(i)).Reshard(shared_sharding).hlo());
    }
    auto clone = b_.AddInstruction(
        hlo->CloneWithNewOperands(hlo->shape(), new_operands));
    clone->set_sharding(shared_sharding);
    return clone;
  };

  if (hlo->sharding().IsManual()) {
    SetPartitionedHlo(hlo, clone_from_original(hlo->sharding()));
    return absl::OkStatus();
  }

  if (hlo->sharding().IsReplicated()) {
    SetPartitionedHlo(hlo, [&] {
      // Run on a single device (0) and distribute the data to all other cores.
      auto clone = clone_from_original(HloSharding::SingleDevice(0));
      return PartitionedHlo(clone, hlo->shape(), MakePartitioningState())
          .Replicate()
          .hlo();
    });
    return absl::OkStatus();
  }

  TF_RET_CHECK(!hlo->sharding().IsReplicatedOrSingleDevice());
  // Replicate the operands and run partitioned Rng on all devices.
  std::vector<HloInstruction*> new_operands;
  new_operands.reserve(hlo->operand_count());
  for (int64_t i = 0; i < hlo->operand_count(); ++i) {
    new_operands.push_back(
        GetPartitionedHlo(hlo->operand(i)).Replicate().hlo());
  }

  if (!hlo->sharding().HasPartialReplication()) {
    SetPartitionedHlo(hlo,
                      b_.AddInstruction(HloInstruction::CreateRng(
                          MakePartitionedShape(hlo->shape(), hlo->sharding()),
                          hlo->random_distribution(), new_operands)));
  } else {
    HloSharding tiled_sharding =
        hlo->sharding().UseNamedShardingLeaf()
            ? HloSharding::V3ToV2Sharding(hlo->sharding().named_sharding())
            : hlo->sharding();
    std::vector<int64_t> group_dims(tiled_sharding.num_dimensions());
    absl::c_iota(group_dims, 0);
    int64_t replication_dim = tiled_sharding.SubgroupReplicationDim();
    group_dims.erase(group_dims.begin() + replication_dim);

    auto sharding_grouped =
        hlo_sharding_util::GroupShardingOnDims(tiled_sharding, group_dims);
    auto per_group_state = CreatePerGroupPartitioningState(
        MakePartitioningState(), sharding_grouped.device_groups, &b_);
    auto rng = b_.AddInstruction(HloInstruction::CreateRng(
        MakePartitionedShape(hlo->shape(), tiled_sharding),
        hlo->random_distribution(), new_operands));
    rng->set_sharding(HloSharding::SingleDevice(0));
    SetPartitionedHlo(hlo, [&]() {
      return PartitionedHlo(rng, rng->shape(), per_group_state)
          .Replicate()
          .hlo();
    });
  }
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleRngGetAndUpdateState(
    HloInstruction* hlo) {
  if (hlo->sharding().IsSingleDevice()) {
    return HandleSingleDevice(hlo);
  }

  // Tile sharding on rng-get-and-update-state does not make sense, so only
  // replicated one is supported.
  TF_RET_CHECK(hlo->sharding().IsReplicated());

  // A replicated rng-get-and-update-state can be achieved by just replicating
  // the instruction (since the RNG key is initialized to the compile time
  // constant value).
  auto clone = b_.AddInstruction(hlo->CloneWithNewOperands(hlo->shape(), {}));
  clone->set_sharding(hlo->sharding());
  SetPartitionedHlo(hlo,
                    PartitionedHlo(clone, hlo->shape(), MakePartitioningState())
                        .Reshard(hlo->sharding()));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleReduceWindow(HloInstruction* hlo) {
  // Align all variadic inputs onto a single common tiled sharding before
  // `reduce-window`, then reshard the output to `hlo->sharding()`.
  auto tiles = [](const auto& s) { return s.IsTiled() ? s.NumTiles() : 0; };
  const HloSharding& sharding =
      hlo->sharding().IsTuple()
          ? *absl::c_max_element(
                hlo->sharding().tuple_elements(),
                [&](auto& a, auto& b) { return tiles(a) < tiles(b); })
          : hlo->sharding();
  if (!sharding.IsTiled()) {
    return DefaultAction(hlo);
  }
  auto* reduce_window = Cast<HloReduceWindowInstruction>(hlo);
  absl::Span<HloInstruction* const> input_arrays = reduce_window->inputs();
  absl::Span<HloInstruction* const> init_values = reduce_window->init_values();
  absl::InlinedVector<PartitionedHlo::WindowedInputShardReturnValue, 2>
      sharded_results;
  absl::InlinedVector<const Shape*, 2> sharded_input_shapes,
      replicated_init_shapes;
  absl::InlinedVector<HloInstruction*, 2> sharded_inputs, replicated_inits;

  int64_t input_idx = 0;
  for (const HloInstruction* input_array : input_arrays) {
    PartitionedHlo operand = GetPartitionedHlo(input_array);
    operand = input_arrays.size() > 1 ? operand.Reshard(sharding) : operand;
    // Replicate init
    PartitionedHlo replicated_init =
        GetPartitionedHlo(init_values[input_idx]).Replicate();

    auto resharded_operand_and_window = operand.ReshardAsWindowedInput(
        hlo->window(), sharding, replicated_init.hlo());
    if (!resharded_operand_and_window.has_value()) {
      return DefaultAction(hlo);
    }
    sharded_results.push_back(resharded_operand_and_window.value());
    sharded_inputs.push_back(resharded_operand_and_window->sharded_input);
    sharded_input_shapes.push_back(&sharded_inputs.back()->shape());
    replicated_inits.push_back(replicated_init.hlo());
    replicated_init_shapes.push_back(&replicated_inits.back()->shape());
    input_idx++;
  }
  ABSL_ASSIGN_OR_RETURN(Shape sharded_rw_shape,
                   ShapeInference::InferReduceWindowShape(
                       sharded_input_shapes, replicated_init_shapes,
                       sharded_results[0].shard_window,
                       hlo->to_apply()->ComputeProgramShape()));
  HloSharding out = HloSharding::Single(hlo->shape(), sharding);
  Shape shard_shape = MakePartitionedShape(hlo->shape(), out);
  ABSL_RETURN_IF_ERROR(
      LayoutUtil::CopyLayoutBetweenShapes(shard_shape, &sharded_rw_shape));
  HloInstruction* rw = [&]() {
    HloInstruction* sharded_rw =
        b_.AddInstruction(HloInstruction::CreateReduceWindow(
            sharded_rw_shape, sharded_inputs, replicated_inits,
            sharded_results[0].shard_window, hlo->to_apply()));
    if (!sharded_results[0].dynamic_slice_index_on_output.has_value()) {
      CHECK(ShapeUtil::Compatible(shard_shape, sharded_rw->shape()))
          << shard_shape << " vs " << sharded_rw->shape() << "\n";
      return sharded_rw;
    }
    if (shard_shape.IsTuple()) {
      const auto& idx = *sharded_results[0].dynamic_slice_index_on_output;
      std::vector<HloInstruction*> elems(input_arrays.size());
      for (int64_t i = 0; i < input_arrays.size(); ++i) {
        const Shape& s = shard_shape.tuple_shapes(i);
        auto* g = b_.AddInstruction(
            HloInstruction::CreateGetTupleElement(sharded_rw, i));
        elems[i] = b_.AddInstruction(
            HloInstruction::CreateDynamicSlice(s, g, idx, s.dimensions()));
      }
      return b_.AddInstruction(HloInstruction::CreateTuple(elems));
    }
    return b_.AddInstruction(HloInstruction::CreateDynamicSlice(
        shard_shape, sharded_rw,
        *sharded_results[0].dynamic_slice_index_on_output,
        shard_shape.dimensions()));
  }();
  rw->set_sharding(out);
  PartitionedHlo phlo(rw, hlo->shape(), MakePartitioningState());
  SetPartitionedHlo(hlo, phlo.Reshard(hlo->sharding()));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleSelectAndScatter(
    HloInstruction* hlo) {
  if (hlo->sharding().IsReplicatedOrSingleDevice()) {
    return DefaultAction(hlo);
  }
  auto operand = GetPartitionedHlo(hlo->operand(0));
  auto source = GetPartitionedHlo(hlo->mutable_operand(1));
  if (hlo->sharding() != operand.sharding()) {
    operand = operand.Reshard(hlo->sharding());
  }
  if (hlo->sharding() != source.sharding()) {
    source = source.Reshard(hlo->sharding());
  }

  // For F32 and BF16 types, we can use NaN padding to workaround the issue with
  // low/high padding, since comparison will return false with NaN input.
  if (hlo->shape().element_type() != F32 &&
      hlo->shape().element_type() != BF16) {
    return DefaultAction(hlo);
  }

  auto select = hlo->called_computations()[0];
  auto select_root = select->root_instruction();
  if (select_root->opcode() != HloOpcode::kCompare ||
      select_root->operand(0)->opcode() != HloOpcode::kParameter ||
      select_root->operand(1)->opcode() != HloOpcode::kParameter ||
      select_root->operand(0)->parameter_number() +
              select_root->operand(1)->parameter_number() !=
          1) {
    return DefaultAction(hlo);
  }

  float float_pad_value;
  if (select_root->comparison_direction() == ComparisonDirection::kGe ||
      select_root->comparison_direction() == ComparisonDirection::kGt) {
    if (select_root->operand(0)->parameter_number() == 0) {
      float_pad_value = -std::numeric_limits<float>::infinity();
    } else {
      float_pad_value = std::numeric_limits<float>::infinity();
    }
  } else if (select_root->comparison_direction() == ComparisonDirection::kLe ||
             select_root->comparison_direction() == ComparisonDirection::kLt) {
    if (select_root->operand(0)->parameter_number() == 0) {
      float_pad_value = std::numeric_limits<float>::infinity();
    } else {
      float_pad_value = -std::numeric_limits<float>::infinity();
    }
  } else {
    return DefaultAction(hlo);
  }

  auto pad_value = b_.AddInstruction(HloInstruction::CreateConstant(
      hlo->shape().element_type() == BF16
          ? LiteralUtil::CreateR0<bfloat16>(
                static_cast<bfloat16>(float_pad_value))
          : LiteralUtil::CreateR0<float>(float_pad_value)));

  // Replicate init
  auto replicated_init = GetPartitionedHlo(hlo->mutable_operand(2)).Replicate();

  auto state = MakePartitioningState();
  auto partition_ordinals =
      MakeTiledPartitionOrdinals(hlo->sharding(), state.partition_id, &b_);

  // The first window for each dimension that overlaps with the shard area.
  std::vector<OffsetCalculation> first_window(hlo->shape().dimensions().size());
  // The first window for each dimension that goes beyond with the shard area.
  std::vector<OffsetCalculation> limit_window(hlo->shape().dimensions().size());
  std::vector<OffsetCalculation> data_left_halo_sizes(
      hlo->shape().dimensions().size());
  std::vector<OffsetCalculation> data_right_halo_sizes(
      hlo->shape().dimensions().size());
  std::vector<OffsetCalculation> source_left_halo_sizes(
      hlo->shape().dimensions().size());
  std::vector<OffsetCalculation> source_right_halo_sizes(
      hlo->shape().dimensions().size());
  auto unpadded_data_shard_shape =
      MakePartitionedShape(hlo->shape(), hlo->sharding());
  auto unpadded_source_shard_shape =
      MakePartitionedShape(hlo->operand(1)->shape(), hlo->sharding());
  auto source_shard_hlo = source.hlo();
  auto data_shard_hlo = operand.hlo();
  for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
    int64_t shard_count = hlo->sharding().dimension(i);
    if (shard_count == 1) {
      continue;
    }
    // If stride > window_size, there will be gaps between windows. These gaps
    // will also exist in the output, so we keep them during halo exchange.
    //
    // TODO(yuanzx): This could introduce overhead if partitions start at
    // different offsets in a gap.
    auto wd = hlo->window().dimensions(i);
    if (wd.stride() > wd.size()) {
      wd.set_size(wd.stride());
    }
    // Use floor division when padding_low is negative so negative non multiple
    // numerators do not truncate toward zero and produce negative left halos.
    auto window_offset = [&](int64_t mult, int64_t offset, int64_t div) {
      if (wd.padding_low() < 0 && offset < 0 && div > 1) {
        int64_t r = offset % div;
        int64_t q = offset / div - (r < 0 ? 1 : 0);
        return MultiplyAddDivideOffsetCalculation(mult, r < 0 ? r + div : r,
                                                  div) +
               MultiplyAddDivideOffsetCalculation(0, q, 1);
      }
      return OffsetCalculation(
          MultiplyAddDivideOffsetCalculation(mult, offset, div));
    };
    // shard_size * i < stride * k - pad_low + window_size  =>
    //   k > (shard_size * i + pad_low - window_size) / stride  =>
    //   first_k == (shard_size * i + pad_low - window_size + stride) / stride
    first_window[i] =
        window_offset(unpadded_data_shard_shape.dimensions(i),
                      wd.padding_low() - wd.size() + wd.stride(), wd.stride());
    // shard_size * (i + 1) <= stride * k - pad_low  =>
    //   k >= (shard_size * i + shard_size + pad_low) / stride  =>
    //   limit_k == (shard_size * i + shard_size + pad_low + stride - 1) /
    //     stride
    limit_window[i] = window_offset(unpadded_data_shard_shape.dimensions(i),
                                    unpadded_data_shard_shape.dimensions(i) +
                                        wd.padding_low() + wd.stride() - 1,
                                    wd.stride());
    source_left_halo_sizes[i] =
        OffsetCalculation(MultiplyAddDivideOffsetCalculation(
            unpadded_source_shard_shape.dimensions(i), 0, 1)) -
        first_window[i];
    source_right_halo_sizes[i] =
        limit_window[i] - OffsetCalculation(MultiplyAddDivideOffsetCalculation(
                              unpadded_source_shard_shape.dimensions(i),
                              unpadded_source_shard_shape.dimensions(i), 1));
    OffsetCalculation stride_offset(
        MultiplyAddDivideOffsetCalculation(0, wd.stride(), 1));
    data_left_halo_sizes[i] =
        OffsetCalculation(MultiplyAddDivideOffsetCalculation(
            unpadded_data_shard_shape.dimensions(i), wd.padding_low(), 1)) -
        OffsetCalculation(HloOpcode::kMultiply, first_window[i], stride_offset);
    data_right_halo_sizes[i] =
        OffsetCalculation(HloOpcode::kMultiply, limit_window[i],
                          stride_offset) -
        OffsetCalculation(MultiplyAddDivideOffsetCalculation(
            unpadded_data_shard_shape.dimensions(i),
            unpadded_data_shard_shape.dimensions(i) + wd.stride() +
                wd.padding_low() - wd.size(),
            1));

    int64_t max_windows =
        (limit_window[i] - first_window[i]).MaxInRange(0, shard_count);
    auto first_window_hlo =
        first_window[i].Calculate(partition_ordinals[i], &b_);
    int64_t padded_source_size =
        std::max(limit_window[i].Calculate(shard_count - 1),
                 first_window[i].MaxInRange(0, shard_count) + max_windows);
    // Padding on the source is filled with the init value so they do not change
    // the data on overlapping windows.
    auto resharded_source = ExchangeHaloAndGetValidData(
        source_shard_hlo, source.base_shape(), source_left_halo_sizes[i],
        source_right_halo_sizes[i], 0, padded_source_size, max_windows, i,
        hlo->sharding(), first_window_hlo, replicated_init.hlo(),
        partition_ordinals[i], collective_ops_creator_, next_channel_id_, &b_);
    if (!resharded_source) {
      return DefaultAction(hlo);
    }
    source_shard_hlo = *resharded_source;

    auto offset_start_in_data =
        MultiplyAddDivideOffsetCalculation(wd.stride(), 0, 1)
            .Calculate(first_window_hlo, &b_);
    int64_t data_shard_size = (max_windows - 1) * wd.stride() + wd.size();
    int64_t padded_data_size = std::max(
        (limit_window[i].Calculate(shard_count - 1) - 1) * wd.stride() +
            wd.size(),
        first_window[i].MaxInRange(0, shard_count) * wd.stride() +
            data_shard_size);
    auto resharded_data = ExchangeHaloAndGetValidData(
        data_shard_hlo, operand.base_shape(), data_left_halo_sizes[i],
        data_right_halo_sizes[i], wd.padding_low(), padded_data_size,
        data_shard_size, i, hlo->sharding(), offset_start_in_data, pad_value,
        partition_ordinals[i], collective_ops_creator_, next_channel_id_, &b_);
    if (!resharded_data) {
      return DefaultAction(hlo);
    }
    data_shard_hlo = *resharded_data;
  }

  Window window_on_shard = hlo->window();
  for (int64_t i = 0; i < window_on_shard.dimensions_size(); ++i) {
    int64_t shard_count = hlo->sharding().dimension(i);
    if (shard_count == 1) {
      continue;
    }
    auto reshard_wd = window_on_shard.mutable_dimensions(i);
    // The shards are already explicitly padded.
    reshard_wd->set_padding_low(0);
    reshard_wd->set_padding_high(0);
  }

  auto sharded_select_and_scatter =
      b_.AddInstruction(HloInstruction::CreateSelectAndScatter(
          data_shard_hlo->shape(), data_shard_hlo, select, window_on_shard,
          source_shard_hlo, replicated_init.hlo(),
          hlo->called_computations()[1]));
  SetPartitionedHlo(hlo, [&]() {
    auto shard_shape = MakePartitionedShape(hlo->shape(), hlo->sharding());
    if (ShapeUtil::Compatible(sharded_select_and_scatter->shape(),
                              shard_shape)) {
      return sharded_select_and_scatter;
    }
    PrimitiveType index_type = S32;
    for (int64_t i = 0; i < window_on_shard.dimensions_size(); ++i) {
      if (hlo->sharding().dimension(i) == 1) {
        continue;
      }
      if (shard_shape.dimensions(i) >= std::numeric_limits<int32_t>::max() ||
          partition_ordinals[i]->shape().element_type() == S64) {
        index_type = S64;
        break;
      }
    }
    const Shape scalar_index_shape = ShapeUtil::MakeShape(index_type, {});
    auto zero = b_.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0(index_type, 0)));
    std::vector<HloInstruction*> slice_offsets(shard_shape.dimensions().size(),
                                               zero);
    for (int64_t i = 0; i < window_on_shard.dimensions_size(); ++i) {
      if (hlo->sharding().dimension(i) == 1) {
        continue;
      }
      HloInstruction* shard_ordinal = partition_ordinals[i];
      if (shard_ordinal->shape().element_type() != index_type) {
        shard_ordinal = b_.AddInstruction(
            HloInstruction::CreateConvert(scalar_index_shape, shard_ordinal));
      }
      auto left_halo_size =
          data_left_halo_sizes[i].Calculate(shard_ordinal, &b_);
      if (left_halo_size->shape().element_type() != index_type) {
        left_halo_size = b_.AddInstruction(
            HloInstruction::CreateConvert(scalar_index_shape, left_halo_size));
      }
      slice_offsets[i] = left_halo_size;
    }
    return b_.AddInstruction(HloInstruction::CreateDynamicSlice(
        shard_shape, sharded_select_and_scatter, slice_offsets,
        shard_shape.dimensions()));
  });
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleTuple(HloInstruction* hlo) {
  std::vector<HloInstruction*> new_operands;
  new_operands.reserve(hlo->operand_count());
  for (int64_t i = 0; i < hlo->operand_count(); ++i) {
    new_operands.push_back(
        GetPartitionedHlo(hlo->operand(i))
            .Reshard(hlo->sharding().GetSubSharding(hlo->shape(), {i}))
            .hlo());
  }
  SetPartitionedHlo(
      hlo, b_.AddInstruction(HloInstruction::CreateTuple(new_operands)));
  return absl::OkStatus();
}

absl::StatusOr<bool> SpmdPartitioningVisitor::DoPartition(
    HloComputation* computation, const HloSharding& root_sharding) {
  VLOG(2) << "Partitioning computation " << computation->name() << " for "
          << num_replicas_ << " replicas and " << num_partitions_
          << " partitions" << " with root sharding " << root_sharding;
  ABSL_RETURN_IF_ERROR(computation->Accept(this));

  HloModule* module = computation->parent();
  auto new_root =
      GetPartitionedHlo(computation->root_instruction()).Reshard(root_sharding);
  auto new_computation =
      module->AddEmbeddedComputation(b_.Build(new_root.hlo()));
  ABSL_RETURN_IF_ERROR(DoCodeMotionForWindowedDotGeneralLoops());

  // Replace the original computation with the new SPMD computation.
  absl::flat_hash_map<HloComputation*, HloComputation*> replacement;
  replacement[computation] = new_computation;
  module->ReplaceComputations(replacement);
  return changed_;
}

absl::Status SpmdPartitioningVisitor::HandlePartitionId(HloInstruction* hlo) {
  if (hlo->has_sharding() && hlo->sharding().IsManual()) {
    hlo->set_sharding(HloSharding::SingleDevice(0));
    return DefaultAction(hlo);
  }

  return Unimplemented(
      "PartitionId instruction is not supported for SPMD partitioning since "
      "the meaning is ambiguous -- whether the instruction is replicated or "
      "the data is replicated, and if the latter which data is replicated.");
}

absl::Status SpmdPartitioningVisitor::HandleRaggedDot(HloInstruction* hlo) {
  CHECK(hlo->parent()->parent()->config().use_shardy_partitioner())
      << "RaggedDot is only supported with Shardy.";

  const RaggedDotDimensionNumbers& ragged_dot_dnums =
      hlo->ragged_dot_dimension_numbers();
  const DotDimensionNumbers& dot_dnums =
      ragged_dot_dnums.dot_dimension_numbers();

  CHECK_EQ(ragged_dot_dnums.lhs_ragged_dimensions_size(), 1);
  int64_t lhs_ragged_dim = ragged_dot_dnums.lhs_ragged_dimensions(0);

  // Bind by value so local padding or copying does not mutate cached operands.
  PartitionedHlo lhs = GetPartitionedHlo(hlo->operand(0));
  PartitionedHlo rhs = GetPartitionedHlo(hlo->operand(1));
  const PartitionedHlo& group_sizes = GetPartitionedHlo(hlo->operand(2));
  if (lhs.hlo() == rhs.hlo()) {
    rhs = MakeACopyAndReturnItsPartitionedHlo(rhs, builder());
  }

  std::vector<int64_t> sharded_lhs_contracting_dims;
  if (lhs.sharding().IsTiled()) {
    for (int64_t dim : dot_dnums.lhs_contracting_dimensions()) {
      if (lhs.sharding().dimension(dim) > 1) {
        sharded_lhs_contracting_dims.push_back(dim);
      }
    }
  }

  if (!sharded_lhs_contracting_dims.empty()) {
    lhs =
        lhs.PadWithZeroOnSpecifiedDims(dot_dnums.lhs_contracting_dimensions());
    rhs =
        rhs.PadWithZeroOnSpecifiedDims(dot_dnums.rhs_contracting_dimensions());
  }

  HloInstruction* phlo;
  Shape pshape = MakePartitionedShape(hlo->shape(), hlo->sharding());
  if (absl::c_linear_search(dot_dnums.lhs_batch_dimensions(), lhs_ragged_dim)) {
    phlo = b_.AddInstruction(HloInstruction::CreateDot(
        pshape, lhs.hlo(), rhs.hlo(), dot_dnums, hlo->precision_config()));
  } else {
    phlo = b_.AddInstruction(hlo->CloneWithNewOperands(
        pshape, {lhs.hlo(), rhs.hlo(), group_sizes.hlo()}));
  }
  if (hlo->has_frontend_attribute(sdy::kHasUnreducedAxes)) {
    phlo->add_frontend_attribute(sdy::kHasUnreducedAxes, "true");
  }

  if (!sharded_lhs_contracting_dims.empty()) {
    phlo = lhs.state().partitioner->AllReduceAlongShardingDims(
        lhs.state().b, phlo, lhs.sharding(), lhs.state().next_channel_id,
        sharded_lhs_contracting_dims, lhs.state().collective_ops_creator,
        MakeBinaryAdd(phlo->shape().element_type(), lhs.state().module));
  }

  SetPartitionedHlo(hlo, phlo);
  return absl::OkStatus();
}

HloInstruction* CreateAllReduceListsOfLists(
    int64_t num_replicas, int64_t num_partitions, SpmdBuilder* b,
    HloInstruction* operand, HloComputation* reduction,
    const CollectiveDeviceListBase& device_list, int64_t channel_id) {
  std::vector<std::vector<int64_t>> normalized_subgroups =
      device_list.flattened_replica_groups();
  if (normalized_subgroups.size() <= 1) {
    normalized_subgroups.assign(1, std::vector<int64_t>(num_partitions));
    std::iota(normalized_subgroups[0].begin(), normalized_subgroups[0].end(),
              0);
  }

  auto create_replica_group = [&](int64_t rid,
                                  const std::vector<int64_t>& pids) {
    ReplicaGroup group;
    group.mutable_replica_ids()->Reserve(pids.size());
    for (int64_t pid : pids) {
      group.add_replica_ids(rid * num_partitions + pid);
    }
    return group;
  };

  std::vector<ReplicaGroup> device_groups;
  device_groups.reserve(num_replicas * normalized_subgroups.size());
  for (int64_t rid = 0; rid < num_replicas; ++rid) {
    for (const auto& pgroup : normalized_subgroups) {
      device_groups.push_back(create_replica_group(rid, pgroup));
    }
  }

  HloComputation* reduction_clone =
      reduction->parent()->AddComputationAndUnifyNamesAndIds(reduction->Clone(),
                                                             false);
  return b->AddInstruction(HloInstruction::CreateAllReduce(
      operand->shape(), {operand}, reduction_clone,
      std::make_shared<CollectiveDeviceList>(device_groups),
      /*constrain_layout=*/false, channel_id,
      /*use_global_device_ids=*/true));
}

HloInstruction* CreateAllToAllListsOfLists(
    SpmdBuilder* b, absl::Span<HloInstruction* const> operands,
    const CollectiveDeviceListBase& device_list, int64_t channel_id,
    std::optional<int64_t> split_dimension) {
  const std::vector<std::vector<int64_t>>& partition_subgroups =
      device_list.flattened_replica_groups();
  std::vector<Shape> shapes(operands.size(), operands[0]->shape());
  const Shape output_shape =
      (shapes.size() == 1) ? shapes[0]
                           : ShapeUtil::MakeValidatedTupleShape(shapes).value();
  std::vector<ReplicaGroup> groups(partition_subgroups.size());
  for (int64_t i = 0; i < groups.size(); ++i) {
    for (int64_t id : partition_subgroups[i]) {
      groups[i].add_replica_ids(id);
    }
  }
  return b->AddInstruction(HloInstruction::CreateAllToAll(
      output_shape, operands, std::make_shared<CollectiveDeviceList>(groups),
      /*constrain_layout=*/false, channel_id, split_dimension));
}

HloInstruction* CreateAllGatherListsOfLists(
    int64_t num_replicas, int64_t num_partitions, SpmdBuilder* b,
    HloInstruction* operand, const Shape& ag_shape,
    const CollectiveDeviceListBase& device_list, int64_t channel_id,
    int64_t all_gather_dimension) {
  const std::vector<std::vector<int64_t>>& partition_subgroups =
      device_list.flattened_replica_groups();
  std::vector<ReplicaGroup> device_groups;
  device_groups.reserve(partition_subgroups.size() * num_replicas);
  for (int64_t i = 0; i < num_replicas; ++i) {
    for (const auto& pgroup : partition_subgroups) {
      device_groups.emplace_back();
      for (int64_t pid : pgroup) {
        device_groups.back().add_replica_ids(i * num_partitions + pid);
      }
    }
  }
  return b->AddInstruction(HloInstruction::CreateAllGather(
      ag_shape, {operand}, all_gather_dimension,
      std::make_shared<CollectiveDeviceList>(device_groups),
      /*constrain_layout=*/false, channel_id,
      /*use_global_device_ids=*/true));
}

std::optional<IotaReplicaGroupList> TryExpandingPartitionGroupList(
    const CollectiveDeviceListBase& device_list, int64_t num_replicas,
    int64_t num_partitions) {
  std::optional<IotaReplicaGroupList> iota_list =
      device_list.MaybeConvertToIotaReplicaGroupList();
  if (iota_list.has_value() &&
      iota_list->num_total_devices() == num_partitions) {
    return ExpandPartitionGroupListAcrossReplicas(*iota_list, num_replicas,
                                                  num_partitions);
  }
  return std::nullopt;
}

std::optional<MeshAxesReplicaGroupList> TryExpandingMeshAxesDeviceList(
    const CollectiveDeviceListBase& device_list, int64_t num_replicas,
    int64_t num_partitions) {
  if (device_list.version() == CollectiveDeviceListVersion::kMeshAxes) {
    const auto& mesh_axes_list =
        static_cast<const MeshAxesReplicaGroupList&>(device_list);
    return num_replicas > 1 ? ExpandPartitionGroupListAcrossReplicas(
                                  mesh_axes_list, num_replicas, num_partitions)
                            : mesh_axes_list;
  }
  return std::nullopt;
}

// SPMD-partitioned collectives are derived from the HLO operations they
// reshard. This propagates the merged frontend attributes and metadata of
// those operand(s) onto the derived collective so we keep the original source
// information for debugging, and tags it with the kSpmdGeneratedAttr
// frontend attribute, then returns it. Uses the same merge semantics as the
// collective combiners (MergeFrontendAttributes/MergeMetadata) so this
// information survives later combining. Backend-specific passes can use the
// kSpmdGeneratedAttr provenance to make scheduling/backend decisions for
// partitioner-inserted collectives.
static HloInstruction* PropagateMetadata(
    absl::Span<HloInstruction* const> operands, HloInstruction* collective) {
  if (!operands.empty()) {
    collective->set_frontend_attributes(MergeFrontendAttributes(operands));
    collective->set_metadata(MergeMetadata(operands));
  }
  // Resharding collectives read the full local shard buffer and must not
  // inherit disjoint region assertions from operands or the visited op.
  frontend::EraseDisjointReadWriteRegionsAttr(collective);
  collective->set_frontend_attribute(kSpmdGeneratedAttr, "true");
  return collective;
}

SPMDCollectiveOpsCreator GetDefaultCollectiveOpsCreator(int64_t num_partitions,
                                                        int64_t num_replicas) {
  SPMDCollectiveOpsCreator result = {
      .create_partition_id =
          [](SpmdBuilder* b) {
            return b->AddInstruction(HloInstruction::CreatePartitionId());
          },
      .create_all_reduce =
          [num_replicas, num_partitions](
              SpmdBuilder* b, HloInstruction* operand,
              HloComputation* reduction,
              const CollectiveDeviceListBase& device_list, int64_t channel_id) {
            if (std::optional<MeshAxesReplicaGroupList> expanded_mesh_axes =
                    TryExpandingMeshAxesDeviceList(device_list, num_replicas,
                                                   num_partitions)) {
              HloComputation* reduction_clone =
                  reduction->parent()->AddComputationAndUnifyNamesAndIds(
                      reduction->Clone(), false);
              return PropagateMetadata(
                  {operand}, b->AddInstruction(HloInstruction::CreateAllReduce(
                                 operand->shape(), {operand}, reduction_clone,
                                 std::make_shared<MeshAxesReplicaGroupList>(
                                     *expanded_mesh_axes),
                                 /*constrain_layout=*/false, channel_id,
                                 /*use_global_device_ids=*/true)));
            }
            if (std::optional<IotaReplicaGroupList> expanded =
                    TryExpandingPartitionGroupList(device_list, num_replicas,
                                                   num_partitions)) {
              HloComputation* reduction_clone =
                  reduction->parent()->AddComputationAndUnifyNamesAndIds(
                      reduction->Clone(), false);
              return PropagateMetadata(
                  {operand},
                  b->AddInstruction(HloInstruction::CreateAllReduce(
                      operand->shape(), {operand}, reduction_clone,
                      std::make_shared<IotaReplicaGroupList>(*expanded),
                      /*constrain_layout=*/false, channel_id,
                      /*use_global_device_ids=*/true)));
            }
            return PropagateMetadata(
                {operand}, CreateAllReduceListsOfLists(
                               num_replicas, num_partitions, b, operand,
                               reduction, device_list, channel_id));
          },
      .create_collective_permute =
          [num_partitions](
              SpmdBuilder* b, HloInstruction* operand,
              std::vector<std::pair<int64_t, int64_t>>& src_dst_pairs,
              int64_t channel_id) {
            /* optimize trivial collective permute */
            if (src_dst_pairs.empty()) {
              // If the src/dst pairs are empty, then the collective permute
              // just initializes the output to zero.
              return CreateZero(operand->shape(), b);
            }
            // A collective-permute is a copy if all pairs are "identity" and
            // all partitions are listed.
            bool is_copy =
                src_dst_pairs.size() == num_partitions &&
                absl::c_all_of(src_dst_pairs,
                               [](const std::pair<int64_t, int64_t>& pair) {
                                 return pair.first == pair.second;
                               });
            if (is_copy) {
              return operand;
            }
            return PropagateMetadata(
                {operand},
                b->AddInstruction(HloInstruction::CreateCollectivePermute(
                    operand->shape(), operand, src_dst_pairs, channel_id)));
          },
      .create_all_to_all =
          [num_replicas, num_partitions](
              SpmdBuilder* b, absl::Span<HloInstruction* const> operands,
              const CollectiveDeviceListBase& device_list, int64_t channel_id,
              std::optional<int64_t> split_dimension) {
            std::vector<Shape> shapes;
            shapes.reserve(operands.size());
            for (const auto* operand : operands) {
              shapes.push_back(operand->shape());
            }
            Shape output_shape;
            if (shapes.size() == 1) {
              output_shape = shapes[0];
            } else {
              auto status_or_shape = ShapeUtil::MakeValidatedTupleShape(shapes);
              CHECK_OK(status_or_shape.status());
              output_shape = *status_or_shape;
            }

            if (std::optional<MeshAxesReplicaGroupList> expanded_mesh_axes =
                    TryExpandingMeshAxesDeviceList(device_list, num_replicas,
                                                   num_partitions)) {
              return PropagateMetadata(
                  operands, b->AddInstruction(HloInstruction::CreateAllToAll(
                                output_shape, operands,
                                std::make_shared<MeshAxesReplicaGroupList>(
                                    *expanded_mesh_axes),
                                /*constrain_layout=*/false, channel_id,
                                split_dimension)));
            }
            if (std::optional<IotaReplicaGroupList> expanded =
                    TryExpandingPartitionGroupList(device_list, num_replicas,
                                                   num_partitions)) {
              return PropagateMetadata(
                  operands,
                  b->AddInstruction(HloInstruction::CreateAllToAll(
                      output_shape, operands,
                      std::make_shared<IotaReplicaGroupList>(*expanded),
                      /*constrain_layout=*/false, channel_id,
                      split_dimension)));
            }
            return PropagateMetadata(
                operands,
                CreateAllToAllListsOfLists(b, operands, device_list, channel_id,
                                           split_dimension));
          },
      .create_all_gather =
          [num_replicas, num_partitions](
              SpmdBuilder* b, HloInstruction* operand, const Shape& ag_shape,
              const CollectiveDeviceListBase& device_list, int64_t channel_id,
              int64_t all_gather_dimension) {
            if (std::optional<MeshAxesReplicaGroupList> expanded_mesh_axes =
                    TryExpandingMeshAxesDeviceList(device_list, num_replicas,
                                                   num_partitions)) {
              return PropagateMetadata(
                  {operand}, b->AddInstruction(HloInstruction::CreateAllGather(
                                 ag_shape, {operand}, all_gather_dimension,
                                 std::make_shared<MeshAxesReplicaGroupList>(
                                     *expanded_mesh_axes),
                                 /*constrain_layout=*/false, channel_id,
                                 /*use_global_device_ids=*/true)));
            }
            if (std::optional<IotaReplicaGroupList> expanded =
                    TryExpandingPartitionGroupList(device_list, num_replicas,
                                                   num_partitions)) {
              return PropagateMetadata(
                  {operand},
                  b->AddInstruction(HloInstruction::CreateAllGather(
                      ag_shape, {operand}, all_gather_dimension,
                      std::make_shared<IotaReplicaGroupList>(*expanded),
                      /*constrain_layout=*/false, channel_id,
                      /*use_global_device_ids=*/true)));
            }
            return PropagateMetadata(
                {operand},
                CreateAllGatherListsOfLists(num_replicas, num_partitions, b,
                                            operand, ag_shape, device_list,
                                            channel_id, all_gather_dimension));
          },
  };
  return result;
}

SpmdPartitioner::SpmdPartitioner(int64_t num_partitions, int64_t num_replicas,
                                 SpmdPartitionerOptions options)
    : SpmdPartitioner(
          num_partitions, num_replicas, std::move(options),
          GetDefaultCollectiveOpsCreator(num_partitions, num_replicas)) {}

HloInstruction* SpmdPartitioner::AllGatherShards(
    SpmdBuilder* b, HloInstruction* operand, const HloSharding& sharding,
    int64_t* next_channel_id, absl::Span<const int64_t> selected_dims,
    const SPMDCollectiveOpsCreator& collectives_creator) {
  return AllGatherShardsInternal(b, operand, sharding, next_channel_id,
                                 selected_dims, collectives_creator,
                                 /*per_dim_ag=*/true)
      .first;
}

std::pair<HloInstruction*, HloInstruction*>
SpmdPartitioner::AllGatherShardsInternal(
    SpmdBuilder* b, HloInstruction* operand, const HloSharding& sharding,
    int64_t* next_channel_id, absl::Span<const int64_t> selected_dims,
    const SPMDCollectiveOpsCreator& collectives_creator, bool per_dim_ag) {
  if (selected_dims.empty()) {
    return {operand, nullptr};
  }
  CHECK(!sharding.IsReplicatedOrSingleDevice());
  const bool enable_rgv3 = this->enable_rgv3();
  if (per_dim_ag || selected_dims.size() == 1) {
    HloInstruction* result = operand;
    Shape result_shape = operand->shape();
    for (auto it = selected_dims.rbegin(); it != selected_dims.rend(); ++it) {
      if (sharding.dimension(*it) == 1) {
        continue;
      }
      std::unique_ptr<CollectiveDeviceListBase> partition_group_list =
          GetPartitionGroupsForReplication(sharding, {*it}, enable_rgv3);
      result_shape.set_dimensions(
          *it, result_shape.dimensions(*it) *
                   partition_group_list->num_devices_per_group());
      result = collectives_creator.create_all_gather(
          b, result, result_shape, *partition_group_list, (*next_channel_id)++,
          /*all_gather_dimension=*/*it);
    }
    return {result, result};
  }

  std::vector<int64_t> shape;
  shape.push_back(1);
  for (int64_t dim : operand->shape().dimensions()) {
    shape.push_back(dim);
  }
  // Add one leading dimension to gather all partitions.
  auto reshape = b->AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(operand->shape().element_type(), shape), operand));
  HloInstruction* ag = nullptr;
  HloInstruction* result = reshape;

  std::unique_ptr<CollectiveDeviceListBase> partition_group_list =
      GetPartitionGroupsForReplication(sharding, selected_dims, enable_rgv3);
  shape[0] *= partition_group_list->num_devices_per_group();
  result = collectives_creator.create_all_gather(
      b, result, ShapeUtil::MakeShape(operand->shape().element_type(), shape),
      *partition_group_list, (*next_channel_id)++,
      /*all_gather_dimension=*/0);

  ag = result;
  // If n > 1 dimensions are partitioned, split the leading dimension to n.
  std::vector<int64_t> tiled_dims;
  for (int64_t i = 0; i < sharding.num_dimensions(); ++i) {
    if (sharding.dimension(i) > 1 && absl::c_linear_search(selected_dims, i)) {
      tiled_dims.push_back(i);
    }
  }
  if (tiled_dims.size() > 1) {
    std::vector<int64_t> split_dim_shape;
    split_dim_shape.reserve(tiled_dims.size() +
                            operand->shape().dimensions().size());
    for (int64_t i : tiled_dims) {
      split_dim_shape.push_back(sharding.dimension(i));
    }
    for (int64_t dim : operand->shape().dimensions()) {
      split_dim_shape.push_back(dim);
    }
    result = b->AddInstruction(HloInstruction::CreateReshape(
        ShapeUtil::MakeShape(operand->shape().element_type(), split_dim_shape),
        result));
  }
  // Transpose the gathered dimensions to next to their corresponding
  // partitioned dimensions.
  std::vector<int64_t> xpose_permutation(result->shape().dimensions().size());
  int64_t split_dims_added = 0;
  for (int64_t i = 0; i < xpose_permutation.size(); ++i) {
    if (sharding.dimension(i - split_dims_added) == 1 ||
        !absl::c_linear_search(selected_dims, i - split_dims_added)) {
      xpose_permutation[i] = i + tiled_dims.size() - split_dims_added;
    } else {
      xpose_permutation[i] = split_dims_added;
      xpose_permutation[i + 1] = i + tiled_dims.size() - split_dims_added;
      split_dims_added++;
      i++;
    }
  }
  result = b->AddInstruction(HloInstruction::CreateTranspose(
      ShapeInference::InferTransposeShape(result->shape(), xpose_permutation)
          .value(),
      result, xpose_permutation));
  // Reshape to the desired shape.
  auto ag_shape = operand->shape();
  for (int64_t i : tiled_dims) {
    ag_shape.set_dimensions(i, ag_shape.dimensions(i) * sharding.dimension(i));
  }
  result = b->AddInstruction(HloInstruction::CreateReshape(ag_shape, result));
  return {result, ag};
}

HloInstruction* SpmdPartitioner::AllReduceAlongShardingDims(
    SpmdBuilder* b, HloInstruction* operand, const HloSharding& sharding,
    int64_t* next_channel_id, absl::Span<const int64_t> selected_dims,
    const SPMDCollectiveOpsCreator& collectives_creator,
    HloComputation* reduction) {
  return AllReduceAlongShardingDimsInternal(
      b, operand, sharding, next_channel_id, selected_dims, collectives_creator,
      reduction, /*per_dim_ar=*/true);
}

HloInstruction* SpmdPartitioner::AllReduceAlongShardingDimsInternal(
    SpmdBuilder* b, HloInstruction* operand, const HloSharding& sharding,
    int64_t* next_channel_id, absl::Span<const int64_t> selected_dims,
    const SPMDCollectiveOpsCreator& collectives_creator,
    HloComputation* reduction, bool per_dim_ar) {
  // Skip adding AR if the operand has unreduced axes in its sharding,
  // represented by the frontend attribute.
  if (operand->has_frontend_attribute(sdy::kHasUnreducedAxes)) {
    return operand;
  }

  const bool enable_rgv3 = this->enable_rgv3();
  std::unique_ptr<CollectiveDeviceListBase> partition_group_list =
      GetPartitionGroupsForReplication(sharding, selected_dims, enable_rgv3);
  if (!per_dim_ar) {
    return collectives_creator.create_all_reduce(
        b, operand, reduction, *partition_group_list, (*next_channel_id)++);
  }

  auto result = operand;
  for (auto it = selected_dims.rbegin(); it != selected_dims.rend(); ++it) {
    if (sharding.dimension(*it) == 1) {
      continue;
    }
    std::unique_ptr<CollectiveDeviceListBase> partition_group_list =
        GetPartitionGroupsForReplication(sharding, {*it}, enable_rgv3);
    result = collectives_creator.create_all_reduce(
        b, result, reduction, *partition_group_list, (*next_channel_id)++);
  }
  return result;
}

absl::StatusOr<bool> SpmdPartitioner::PartitionComputation(
    HloComputation* computation, const HloSharding& root_sharding,
    int64_t* next_channel_id, SpmdLogger* logger, const CallGraph& call_graph) {
  auto visitor = CreateVisitor(computation, num_partitions_, num_replicas_,
                               collective_ops_creator_, next_channel_id, logger,
                               options_, call_graph);
  return visitor->DoPartition(computation, root_sharding);
}

std::unique_ptr<SpmdPartitioningVisitor> SpmdPartitioner::CreateVisitor(
    HloComputation* computation, int64_t num_partitions, int64_t num_replicas,
    const SPMDCollectiveOpsCreator& collective_ops_creator,
    int64_t* next_channel_id, SpmdLogger* logger,
    SpmdPartitionerOptions options, const CallGraph& call_graph) {
  return std::make_unique<SpmdPartitioningVisitor>(
      computation, num_partitions, num_replicas, collective_ops_creator,
      next_channel_id, logger, std::move(options), this, call_graph);
}

int64_t SpmdPartitioner::MemoryCostInBytes(HloInstruction* hlo) {
  auto memory_cost_for_operands = [](HloInstruction* hlo) {
    int64_t memory = 0;
    for (const HloInstruction* operand : hlo->operands()) {
      memory += ShapeSizeInBytes(operand->shape());
    }
    return memory;
  };
  switch (hlo->opcode()) {
    // Calculate memory cost for operands only for ops that re-use input buffers
    // for their output buffers.
    case HloOpcode::kAllReduce:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kScatter:
    case HloOpcode::kWhile:
    case HloOpcode::kTuple:
      return memory_cost_for_operands(hlo);
    default:
      // TODO(b/311194120): Consider fusion of element-wise ops and other ops
      // which doesn't need the full buffer for all operands.
      return memory_cost_for_operands(hlo) + ShapeSizeInBytes(hlo->shape());
  }
}

int64_t SpmdPartitioner::CommunicationCostInBytes(HloInstruction* hlo) {
  CHECK(IsCollective(hlo));
  switch (hlo->opcode()) {
    case HloOpcode::kAllReduce:
      return ShapeSizeInBytes(hlo->shape()) * 2;
    case HloOpcode::kCollectivePermute:
      return ShapeSizeInBytes(hlo->shape());
    case HloOpcode::kAllGather: {
      HloAllGatherInstruction* ag = Cast<HloAllGatherInstruction>(hlo);
      int64_t group_size =
          ag->shape().dimensions(ag->all_gather_dimension()) /
          ag->operand(0)->shape().dimensions(ag->all_gather_dimension());
      return ShapeSizeInBytes(hlo->shape()) * (group_size - 1) / group_size;
    }
    case HloOpcode::kAllToAll: {
      int64_t group_size;
      if (hlo->has_replica_groups()) {
        group_size = hlo->device_list()->num_devices_per_group();
      } else {
        group_size = hlo->channel_id() ? num_partitions_ : num_replicas_;
      }
      return ShapeSizeInBytes(hlo->shape()) * (group_size - 1) / group_size;
    }
    default:
      return 0;
  }
}

/* static */ void SpmdPartitioner::RecordInputsOutputsSharding(
    HloModule* module) {
  // Add the parameters' and output's shardings to the module.
  std::vector<HloSharding> entry_params_shardings;
  const auto num_parameters = module->entry_computation()->num_parameters();
  entry_params_shardings.reserve(num_parameters);
  for (int64_t i = 0; i < num_parameters; ++i) {
    auto param = module->entry_computation()->parameter_instruction(i);
    CHECK(param->has_sharding()) << "Missing sharding in entry parameter " << i;
    entry_params_shardings.push_back(param->sharding());
  }
  module->set_spmd_parameters_shardings(entry_params_shardings);
  auto entry_root = module->entry_computation()->root_instruction();
  CHECK(entry_root->has_sharding()) << "Missing sharding in entry root.";
  module->set_spmd_output_sharding(entry_root->sharding());
}

absl::StatusOr<bool> SpmdPartitioner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  enable_rgv3_ =
      module->config().debug_options().xla_enable_rgv3_materialization();
  set_execution_threads(execution_threads);
  bool changed = false;
  if (module->config().debug_options().xla_enable_enzyme_comms_opt()) {
    // A scalar constant passed through the loop state hides the constant
    // slice and update offsets of the loop body, which are partitioned without
    // gathering only when they are known. Only a tuple root passes loop state
    // through unchanged; the operands of any other root are its inputs.
    WhileLoopConstantSinking sinking(
        /*sink_broadcast_of_constants=*/false,
        /*sink_only_scalar_constants=*/true,
        [&execution_threads](const HloInstruction&,
                             const HloInstruction& body_gte) {
          return HloInstruction::IsThreadIncluded(
                     body_gte.parent()->execution_thread(),
                     execution_threads) &&
                 body_gte.parent()->root_instruction()->opcode() ==
                     HloOpcode::kTuple;
        });
    ABSL_ASSIGN_OR_RETURN(changed, sinking.Run(module, execution_threads));
  }
  ABSL_RETURN_IF_ERROR(PreprocessSharding(module, execution_threads));
  ABSL_ASSIGN_OR_RETURN(bool call_sites_changed,
                   PreprocessCallSites(module, execution_threads));
  changed |= call_sites_changed;
  ABSL_RETURN_IF_ERROR(PreprocessHlos(module, execution_threads));

  XLA_VLOG_LINES(1, SpmdLogger::ReportBeforePartition(
                        *module, options_.report_instruction_count));
  RecordInputsOutputsSharding(module);
  // Convert unreduced sharding after recording inputs/output onto module so
  // that unreduced sharding can be recovered at the end of this pass.
  ABSL_RETURN_IF_ERROR(ConvertUnreducedSharding(module, execution_threads));

  SpmdLogger logger(options_.report_instruction_count,
                    /*disabled=*/!VLOG_IS_ON(1));
  auto program_shape = module->entry_computation()->ComputeProgramShape();
  int64_t next_channel_id = hlo_query::NextChannelId(*module);
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module);
  ABSL_RETURN_IF_ERROR(
      call_graph->VisitNodes([&](const CallGraphNode& node) -> absl::Status {
        HloComputation* computation = node.computation();
        if (computation->IsEntryComputation()) {
          // Copy the root sharding since the partitioner visitor may
          // temporarily change the sharding to work around manual sharding.
          HloSharding root_sharding =
              module->entry_computation()->root_instruction()->sharding();
          ABSL_ASSIGN_OR_RETURN(
              bool partition_changed,
              PartitionComputation(computation, root_sharding, &next_channel_id,
                                   &logger, *call_graph));
          changed |= partition_changed;
          return absl::OkStatus();
        }
        if (!execution_threads.empty() &&
            !execution_threads.contains(computation->execution_thread())) {
          return absl::OkStatus();
        }
        if (!IsControlFlowLikeCallee(node)) {
          return absl::OkStatus();
        }
        // PreprocessCallSites made sure a computation is only used by a single
        // opcode and with a single sharding on the arguments and result.
        HloInstruction* caller = node.caller_callsites()[0].instruction();
        if (caller->opcode() == HloOpcode::kAsyncStart) {
          // TODO: b/501070020 - Handle async start.
          return absl::OkStatus();
        }
        switch (caller->opcode()) {
          case HloOpcode::kWhile: {
            bool is_body = (caller->while_body() == computation);
            bool is_condition = (caller->while_condition() == computation);
            // We don't expect the same computation to be both the body and the
            // condition. Bail out.
            if (is_body == is_condition) {
              return absl::InternalError(
                  "Expected a computation used by kWhile to be the while's "
                  "body or condition (but not both).");
            }
            bool partition_changed;
            if (is_body) {
              ABSL_ASSIGN_OR_RETURN(
                  partition_changed,
                  PartitionComputation(computation, caller->sharding(),
                                       &next_channel_id, &logger, *call_graph));
            } else {
              HloInstruction* cond_root = computation->root_instruction();
              const HloSharding cond_root_sharding = cond_root->sharding();
              ABSL_ASSIGN_OR_RETURN(
                  partition_changed,
                  PartitionComputation(computation, cond_root_sharding,
                                       &next_channel_id, &logger, *call_graph));
            }
            changed |= partition_changed;
            break;
          }
          case HloOpcode::kCall:
          case HloOpcode::kConditional:
          case HloOpcode::kCustomCall: {
            ABSL_RETURN_IF_ERROR(
                PartitionComputation(computation, caller->sharding(),
                                     &next_channel_id, &logger, *call_graph)
                    .status());
            break;
          }
          default:
            return absl::InternalError(absl::StrFormat(
                "Unexpected control-flow callsite in SPMD partitioner: %s",
                caller->ToString()));
        }
        return absl::OkStatus();
      }));

  // For the entry computation, make sure that the root instruction and the
  // parameters preserve their signatures if there are any partitioning changes.
  ProgramShape new_program_shape =
      module->entry_computation()->ComputeProgramShape();
  if (program_shape.parameters_size() != new_program_shape.parameters_size()) {
    return absl::InvalidArgumentError(
        "Parameter count changed for the entry computation from: " +
        std::to_string(program_shape.parameters_size()) +
        " to: " + std::to_string(new_program_shape.parameters_size()));
  }

  if (options_.allow_module_signature_change) {
    // Inherit the layout from the old global shape to the new local shape. If
    // the new local shape's dimensions differs from the old global shape,
    // update the layout. Otherwise, do not update the pre-set layout in the
    // old global shape unless allow_module_layout_signature_change is true.
    auto update_layout = [&](Shape* new_local_shape,
                             const Shape& old_global_shape) -> absl::Status {
      ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(old_global_shape,
                                                          new_local_shape));
      ShapeUtil::ForEachMutableSubshape(
          new_local_shape, [&](Shape* subshape, const xla::ShapeIndex& index) {
            if (subshape->IsArray() && subshape->has_layout() &&
                // AUTO layout may have memory space but no minor_to_major.
                (subshape->layout().minor_to_major().size() ==
                 subshape->dimensions().size()) &&
                (options_.allow_module_layout_signature_change ||
                 !Shape::Equal().IgnoreLayout()(
                     *subshape,
                     ShapeUtil::GetSubshape(old_global_shape, index)))) {
              UpdateLayout(subshape);
            }
          });
      return absl::OkStatus();
    };

    for (int64_t i = 0; i < new_program_shape.parameters_size(); ++i) {
      ABSL_RETURN_IF_ERROR(
          update_layout(new_program_shape.mutable_parameters(i),
                        module->entry_computation_layout().parameter_shape(i)));
    }

    ABSL_RETURN_IF_ERROR(
        update_layout(new_program_shape.mutable_result(),
                      module->entry_computation_layout().result_shape()));

    for (int64_t i = 0; i < new_program_shape.parameters_size(); ++i) {
      MergeMemorySpace(module->entry_computation_layout().parameter_shape(i),
                       new_program_shape.mutable_parameters(i));
    }
    MergeMemorySpace(module->entry_computation_layout().result_shape(),
                     new_program_shape.mutable_result());

    *module->mutable_entry_computation_layout() =
        ComputationLayout(new_program_shape, /*ignore_layouts=*/false);
  } else {
    if (!Shape::Equal()(program_shape.result(), new_program_shape.result())) {
      return absl::InvalidArgumentError(
          "Result shape changed for the entry computation from: " +
          program_shape.result().ToString() +
          " to: " + new_program_shape.result().ToString());
    }
    for (int64_t i = 0; i < program_shape.parameters_size(); ++i) {
      if (!Shape::Equal()(program_shape.parameters(i),
                          new_program_shape.parameters(i))) {
        return absl::InvalidArgumentError(
            "Parameter shape changed for the entry computation parameter " +
            std::to_string(i) +
            " from: " + program_shape.parameters(i).ToString() +
            " to: " + new_program_shape.parameters(i).ToString());
      }
    }
  }

  XLA_VLOG_LINES(1, SpmdLogger::ReportAfterPartition(
                        *module, options_.report_instruction_count));
  XLA_VLOG_LINES(1, logger.MakeReport());

  ABSL_RETURN_IF_ERROR(ClearShardingAttributes(
      module, num_replicas() * num_partitions(), execution_threads));

  if (changed) {
    HloPassPipeline pass("spmd-cleanup");
    pass.AddPass<HloDCE>(/*remove_cross_partition_collective_ops=*/true);
    pass.AddPass<TupleSimplifier>();
    pass.AddPass<HloDCE>(/*remove_cross_partition_collective_ops=*/true);
    pass.AddPass<HloCSE>(/*is_layout_sensitive=*/false);
    ABSL_RETURN_IF_ERROR(pass.Run(module, execution_threads).status());
  }
  return changed;
}

absl::Status SpmdPartitioner::PreprocessSharding(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    for (HloInstruction* hlo : computation->MakeInstructionPostOrder()) {
      if (hlo->HasSideEffectNoRecurse() && hlo->opcode() != HloOpcode::kRng &&
          hlo->opcode() != HloOpcode::kRngGetAndUpdateState &&
          (hlo->opcode() != HloOpcode::kCustomCall ||
           GetCustomCallPartitioner(hlo->custom_call_target()) == nullptr)) {
        if (hlo->opcode() == HloOpcode::kCustomCall) {
          TF_RET_CHECK(hlo->custom_call_target().rfind("xla.sdy", 0) != 0)
              << "Unexpected custom call named 'xla.sdy.*' in the XLA "
                 "partitioner: "
              << hlo->ToString();
        }
        TF_RET_CHECK(hlo->has_sharding())
            << "Side-effect HLO must have sharding: " << hlo->ToString();
        TF_RET_CHECK(!HasReplicatedSharding(hlo->sharding()) ||
                     CanSideEffectingHaveReplicatedSharding(hlo))
            << "side-effect HLO cannot have a replicated sharding: "
            << hlo->ToString();
      }

      // Store the original sharding of operands for xla.debug.Log before they
      // risk losing fidelity in ConvertUnreducedSharding or other
      // simplification passes. This is necessary for full reconstruction of
      // logged tensors.
      // TODO(b/449756032): When original value tracking has a better solution
      // to store original shardings, we can remove this workaround.
      if (hlo->opcode() == HloOpcode::kCustomCall &&
          hlo->custom_call_target() == "xla.debug.Log") {
        for (HloInstruction* operand : hlo->operands()) {
          if (operand->has_sharding() &&
              !operand->sharding().IsReplicatedOrSingleDevice()) {
            operand->add_frontend_attribute("original_sharding",
                                            operand->sharding().ToString());
          }
        }
      }

      // For unassigned HLOs, annotate with replicated sharding.
      //
      // Among side-effecting ops, only Rng is allowed to omit the annotation.
      // In that case, we currently force it to run on core 0, since we don't
      // support partitioning or replicating the Rng op (the values depend on
      // the seed provided to each device).
      //
      // TODO(hyouklee): Should we also convert single-device shardings (without
      // side-effects) into replicated?
      if (!hlo->has_sharding()) {
        bool enable_hlo_sharding_v3 =
            module->config().debug_options().xla_enable_hlo_sharding_v3();
        if (hlo->opcode() == HloOpcode::kRng) {
          hlo->set_sharding(enable_hlo_sharding_v3
                                ? HloSharding(NamedSharding::SingleDevice(0))
                                : HloSharding::SingleDevice(0));
        } else if (hlo->opcode() == HloOpcode::kReverse &&
                   hlo->operand(0)->has_sharding()) {
          HloSharding reversed_sharding = hlo_sharding_util::ReverseSharding(
              hlo->operand(0)->sharding(), hlo->dimensions());
          hlo->set_sharding(reversed_sharding);
        } else if (hlo->opcode() == HloOpcode::kGetTupleElement &&
                   hlo->operand(0)->has_sharding() &&
                   hlo->operand(0)->sharding().IsTuple()) {
          // An element of a sharded tuple stays laid out as the tuple says
          // (the custom calls of the communication optimizer carry per-result
          // shardings their get-tuple-elements were exported without);
          // replicating it would gather the whole array.
          hlo->set_sharding(hlo->operand(0)->sharding().GetSubSharding(
              hlo->operand(0)->shape(), {hlo->tuple_index()}));
        } else {
          hlo->set_sharding(HloSharding::Single(
              hlo->shape(), enable_hlo_sharding_v3
                                ? HloSharding(NamedSharding::Replicate())
                                : HloSharding::Replicate()));
        }
      }
    }
  }

  return absl::OkStatus();
}

absl::Status SpmdPartitioner::ConvertUnreducedSharding(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  for (HloComputation* computation : module->computations(execution_threads)) {
    for (HloInstruction* hlo : computation->instructions()) {
      const HloSharding& sharding = hlo->sharding();
      auto convert_unreduced_sharding =
          [&](HloInstruction* hlo) -> HloSharding {
        hlo->add_frontend_attribute(sdy::kHasUnreducedAxes, "true");
        HloSharding res = HloSharding::Replicate(sharding.metadata());
        res.set_reduction_op(sharding.reduction_op());
        return res;
      };
      auto convert_unreduced_subgroup_sharding =
          [](HloInstruction* hlo, const HloSharding& sharding) -> HloSharding {
        hlo->add_frontend_attribute(sdy::kHasUnreducedAxes, "true");
        std::vector<OpSharding::Type> subgroup_types(
            sharding.subgroup_types().begin(), sharding.subgroup_types().end());
        absl::c_replace(subgroup_types, OpSharding::UNREDUCED,
                        OpSharding::REPLICATED);
        HloSharding res = HloSharding::Subgroup(
            sharding.tile_assignment(), subgroup_types, sharding.metadata());
        res.set_reduction_op(sharding.reduction_op());
        return res;
      };
      auto convert_unreduced_named_sharding =
          [](HloInstruction* hlo, const HloSharding& sharding) -> HloSharding {
        const NamedSharding& named_sharding = sharding.named_sharding();
        hlo->add_frontend_attribute(sdy::kHasUnreducedAxes, "true");
        std::vector<AxisRef> new_replicated_axes(
            named_sharding.replicated_axes().begin(),
            named_sharding.replicated_axes().end());
        new_replicated_axes.insert(new_replicated_axes.end(),
                                   named_sharding.unreduced_axes().begin(),
                                   named_sharding.unreduced_axes().end());
        SortAndMergeAxes(new_replicated_axes, named_sharding.mesh());
        return HloSharding(NamedSharding(
            named_sharding.mesh(), named_sharding.dim_shardings(),
            new_replicated_axes, /*unreduced_axes=*/{},
            named_sharding.manual_axes(), named_sharding.metadata(),
            named_sharding.reduction_op()));
      };

      if (sharding.IsTuple()) {
        std::vector<HloSharding> subshardings = sharding.tuple_elements();
        bool should_convert = false;
        for (HloSharding& subsharding : subshardings) {
          if (subsharding.IsUnreducedSubgroup()) {
            if (subsharding.UseNamedShardingLeaf()) {
              subsharding = convert_unreduced_named_sharding(hlo, subsharding);
            } else {
              subsharding =
                  convert_unreduced_subgroup_sharding(hlo, subsharding);
            }
            should_convert = true;
          } else if (subsharding.IsUnreduced()) {
            subsharding = convert_unreduced_sharding(hlo);
            should_convert = true;
          }
        }
        if (should_convert) {
          hlo->set_sharding(HloSharding::Tuple(hlo->shape(), subshardings));
        }
      } else {
        if (sharding.IsUnreducedSubgroup()) {
          if (sharding.UseNamedShardingLeaf()) {
            hlo->set_sharding(convert_unreduced_named_sharding(hlo, sharding));
          } else {
            hlo->set_sharding(
                convert_unreduced_subgroup_sharding(hlo, sharding));
          }
        } else if (sharding.IsUnreduced()) {
          hlo->set_sharding(convert_unreduced_sharding(hlo));
        }
      }
    }
  }
  return absl::OkStatus();
}

namespace {

HloInstruction* SkipCopyOperands(HloInstruction* operand,
                                 bool check_single_use = true) {
  while (operand->user_count() == 1 && operand->opcode() == HloOpcode::kCopy) {
    operand = operand->mutable_operand(0);
  }
  if (check_single_use && operand->user_count() != 1) {
    return nullptr;
  }
  return operand;
};

}  // namespace

absl::Status SpmdPartitioner::PreprocessHlos(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  for (HloComputation* computation : module->computations(execution_threads)) {
    for (HloInstruction* hlo : computation->MakeInstructionPostOrder()) {
      if (!hlo->sharding().IsTiled()) {
        continue;
      }

      if (hlo->opcode() == HloOpcode::kSlice) {
        HloInstruction* operand = SkipCopyOperands(hlo->mutable_operand(0));
        if (operand == nullptr || operand->sharding() != hlo->sharding()) {
          continue;
        }

        // Merge pad->slice to avoid multiple halo exchanges.
        if (operand->opcode() == HloOpcode::kPad) {
          if (operand->operand(0)->sharding() != operand->sharding()) {
            continue;
          }
          std::optional<PaddingConfig> merged_padding =
              operand->padding_config();
          bool may_have_multi_halo_exchanges = false;
          for (int64_t i = 0; i < hlo->shape().dimensions().size(); ++i) {
            const auto& dim = operand->padding_config().dimensions(i);
            if (dim.interior_padding() != 0 || hlo->slice_strides(i) != 1) {
              merged_padding = std::nullopt;
              break;
            }
            if (hlo->sharding().dimension(i) != 1 &&
                (dim.edge_padding_low() != 0 || dim.edge_padding_high() != 0) &&
                hlo->shape().dimensions(i) != operand->shape().dimensions(i)) {
              // There are padding, slicing, and sharding on this dim.
              may_have_multi_halo_exchanges = true;
            }

            auto* merged_dim = merged_padding->mutable_dimensions(i);
            merged_dim->set_edge_padding_low(dim.edge_padding_low() -
                                             hlo->slice_starts(i));
            merged_dim->set_edge_padding_high(
                hlo->slice_limits(i) -
                (operand->shape().dimensions(i) - dim.edge_padding_high()));
          }
          if (merged_padding.has_value() && may_have_multi_halo_exchanges) {
            // Rewrite to a single Pad.
            HloInstruction* new_pad =
                computation->AddInstruction(HloInstruction::CreatePad(
                    hlo->shape(), operand->mutable_operand(0),
                    operand->mutable_operand(1), *merged_padding));
            new_pad->set_metadata(operand->metadata());
            new_pad->set_sharding(hlo->sharding());
            ABSL_RETURN_IF_ERROR(hlo->ReplaceAllUsesWith(new_pad));
            ABSL_RETURN_IF_ERROR(
                computation->RemoveInstructionAndUnusedOperands(hlo));
          }
        }
      }
      while (std::optional<RotateRightPatternMatch> match =
                 FindRotateRightPattern(hlo)) {
        HloInstruction* to_rotate =
            (hlo->opcode() == HloOpcode::kConcatenate)
                ? SkipCopyOperands(hlo->mutable_operand(0))->mutable_operand(0)
                : hlo->mutable_operand(0);

        HloInstruction* comm_rotate = computation->AddInstruction(
            CreateCustomCallSPMDInternal_RotateRight(to_rotate, match->dim,
                                                     match->amount));
        comm_rotate->set_metadata(hlo->metadata());
        comm_rotate->set_sharding(hlo->sharding());

        if (match->rotate_dim_idx < 0) {
          // A concat pattern expresses a rotation in a single dimension, so we
          // replace it with the rotate right.
          ABSL_RETURN_IF_ERROR(hlo->ReplaceAllUsesWith(comm_rotate));
          ABSL_RETURN_IF_ERROR(computation->RemoveInstructionAndUnusedOperands(hlo));
          hlo = comm_rotate;
          break;
        }
        // Preserve control predecessors so the collective cannot hoist ahead of
        // hlo's control dependencies.
        for (HloInstruction* ctrl_pred : hlo->control_predecessors()) {
          ABSL_RETURN_IF_ERROR(ctrl_pred->AddControlDependencyTo(comm_rotate));
        }
        // Peel only the matched dimension; leave remaining rotate dimensions
        // on hlo for later iterations or local execution.
        ABSL_RETURN_IF_ERROR(hlo->ReplaceOperandWith(0, comm_rotate));
        ABSL_ASSIGN_OR_RETURN(hlo, PopRotateDimension(hlo, match->rotate_dim_idx));
      }
      if (hlo->opcode() == HloOpcode::kConcatenate) {
        const int64_t dim = hlo->concatenate_dimension();
        if (hlo->sharding().dimension(dim) == 1) {
          continue;
        }

        if (std::optional<PadWithWrapPattern> pad_pattern =
                spmd::FindPadWithWrapPattern(hlo)) {
          HloInstruction* lhs = SkipCopyOperands(hlo->mutable_operand(0));
          HloInstruction* mid = SkipCopyOperands(hlo->mutable_operand(1),
                                                 /*check_single_use=*/false);
          HloInstruction* rhs = SkipCopyOperands(hlo->mutable_operand(2));
          // Since the concat requires that the size of all operands along the
          // non-concat dimension is the same, it implies that the lhs/rhs slice
          // is slicing along the concat dims.
          const int64_t low_pad = lhs->shape().dimensions(dim);
          const int64_t high_pad = rhs->shape().dimensions(dim);
          const int64_t padded_size = hlo->shape().dimensions(dim);
          const int64_t shard_count = hlo->sharding().dimension(dim);
          const int64_t shard_size = CeilOfRatio(padded_size, shard_count);
          if (padded_size > std::numeric_limits<int32_t>::max() &&
              (!mid->has_sharding() || mid->sharding() != hlo->sharding() ||
               !EvenlyPartitions(hlo->shape(), hlo->sharding()) ||
               !EvenlyPartitions(mid->shape(), mid->sharding()) ||
               low_pad + high_pad >
                   std::min<int64_t>(std::numeric_limits<int32_t>::max(),
                                     shard_size))) {
            continue;
          }

          // Step 1: Pad the mid operand to the final size. The low padding is
          // the size of the lhs shape, and high padding is size of rhs shape.
          PaddingConfig padding_config =
              MakeNoPaddingConfig(hlo->shape().dimensions().size());
          auto* padding_config_dim = padding_config.mutable_dimensions(dim);
          padding_config_dim->set_edge_padding_low(low_pad);
          padding_config_dim->set_edge_padding_high(high_pad);
          HloInstruction* zero =
              computation->AddInstruction(HloInstruction::CreateConstant(
                  LiteralUtil::Zero(hlo->shape().element_type())));
          zero->set_sharding(HloSharding::Replicate());
          HloInstruction* pad =
              computation->AddInstruction(HloInstruction::CreatePad(
                  hlo->shape(), mid, zero, padding_config));
          pad->set_metadata(hlo->metadata());
          pad->set_sharding(hlo->sharding());

          // Step 2: rotate the padded value so that the lhs slice aligns to the
          // low of the padded size.
          //  padded_operand = low_pad | mid | high_pad.
          //  slice_start in padded_operand = lhs->slice_start + low_pad.
          //  Rotate left by (lhs->slice_start + low_pad)
          //  i.e., rotate right = padded_size - (lhs_slice_start + low_pad).
          const int64_t rotate_lhs_amount =
              padded_size - (pad_pattern->lhs_slice_start + low_pad);
          HloInstruction* rotate_lhs = computation->AddInstruction(
              CreateCustomCallSPMDInternal_RotateRight(pad, dim,
                                                       rotate_lhs_amount));
          rotate_lhs->set_metadata(hlo->metadata());
          rotate_lhs->set_sharding(hlo->sharding());

          auto apply_modifiers =
              [&](HloInstruction* inst,
                  const std::vector<const HloInstruction*>& modifiers) {
                // Apply the modifiers in the reverse order.
                for (auto it = modifiers.crbegin(), end = modifiers.crend();
                     it != end; ++it) {
                  const HloInstruction* modifier = *it;
                  // New shape has same element type as the modifier, but dims
                  // as inst.
                  Shape new_shape = ShapeUtil::ChangeElementType(
                      inst->shape(), modifier->shape().element_type());
                  inst = computation->AddInstruction(
                      modifier->CloneWithNewOperands(new_shape, {inst}));
                }
                return inst;
              };
          rotate_lhs = apply_modifiers(rotate_lhs, pad_pattern->lhs_modifiers);

          // Step 3: rotate the padded value so that the rhs slice aligns to
          // high of the padded size.
          //  padded_operand = low_pad | mid | high_pad.
          //  slice_start in padded_operand = rhs->slice_start + low_pad.
          //  slice_end in padded_operand = rhs->slice_start + low_pad +
          //  high_pad; Rotate right by padded_size - (rhs->slice_start +
          //  low_pad + high_pad)
          const int64_t rotate_rhs_amount =
              padded_size - (pad_pattern->rhs_slice_start + low_pad + high_pad);
          HloInstruction* rotate_rhs = computation->AddInstruction(
              CreateCustomCallSPMDInternal_RotateRight(pad, dim,
                                                       rotate_rhs_amount));
          rotate_rhs->set_metadata(hlo->metadata());
          rotate_rhs->set_sharding(hlo->sharding());
          rotate_rhs = apply_modifiers(rotate_rhs, pad_pattern->rhs_modifiers);

          // Now merge the 3 results using appropriate selects.
          PrimitiveType iota_type =
              (padded_size >= std::numeric_limits<int32_t>::max() ||
               hlo->shape().dimensions(dim) >=
                   std::numeric_limits<int32_t>::max())
                  ? U64
                  : U32;
          const Shape iota_shape =
              ShapeUtil::ChangeElementType(hlo->shape(), iota_type);
          HloInstruction* iota = computation->AddInstruction(
              HloInstruction::CreateIota(iota_shape, dim));
          iota->set_metadata(hlo->metadata());
          iota->set_sharding(hlo->sharding());

          struct SelectSpec {
            int64_t limit;
            HloInstruction* hlo;
            Comparison::Direction cmp;
          };
          const std::array<SelectSpec, 2> selects = {
              {// All elements < low_pad come from rotate_lhs.
               {low_pad, rotate_lhs, Comparison::Direction::kLt},
               // All elements >= padded_size - high_pad come from rotate_rhs
               {padded_size - high_pad, rotate_rhs,
                Comparison::Direction::kGe}}};

          Shape pred_shape = ShapeUtil::ChangeElementType(hlo->shape(), PRED);

          HloInstruction* merged = pad;
          for (const SelectSpec& select_spec : selects) {
            HloInstruction* limit =
                computation->AddInstruction(HloInstruction::CreateConstant(
                    LiteralUtil::CreateR0(iota_type, select_spec.limit)));
            limit->set_sharding(HloSharding::Replicate());
            HloInstruction* limit_bcast = computation->AddInstruction(
                HloInstruction::CreateBroadcast(iota_shape, limit, {}));
            limit_bcast->set_metadata(hlo->metadata());
            limit_bcast->set_sharding(hlo->sharding());
            HloInstruction* compare =
                computation->AddInstruction(HloInstruction::CreateCompare(
                    pred_shape, iota, limit_bcast, select_spec.cmp));
            compare->set_metadata(hlo->metadata());
            compare->set_sharding(hlo->sharding());
            merged = computation->AddInstruction(HloInstruction::CreateTernary(
                hlo->shape(), HloOpcode::kSelect, compare, select_spec.hlo,
                merged));
            merged->set_metadata(hlo->metadata());
            merged->set_sharding(hlo->sharding());
          }

          ABSL_RETURN_IF_ERROR(hlo->ReplaceAllUsesWith(merged));
          ABSL_RETURN_IF_ERROR(computation->RemoveInstructionAndUnusedOperands(hlo));
        }
      }
    }
  }
  if (module->config().debug_options().xla_enable_enzyme_comms_opt()) {
    ABSL_RETURN_IF_ERROR(HaloShardAligner().Run(module, execution_threads).status());
  }
  return absl::OkStatus();
}

namespace {
struct CallSiteInfo {
  HloOpcode opcode;
  std::vector<std::shared_ptr<const HloSharding>> param_sharding;
  std::shared_ptr<const HloSharding> result_sharding;

  bool operator==(const CallSiteInfo& other) const {
    if (opcode != other.opcode) {
      return false;
    }
    if (*result_sharding != *other.result_sharding) {
      return false;
    }
    if (param_sharding.size() != other.param_sharding.size()) {
      return false;
    }
    for (int64_t i = 0; i < param_sharding.size(); ++i) {
      if (*param_sharding[i] != *other.param_sharding[i]) {
        return false;
      }
    }
    return true;
  }

  template <typename H>
  friend H AbslHashValue(H h, const CallSiteInfo& call_site_info) {
    h = H::combine(std::move(h), call_site_info.opcode,
                   *call_site_info.result_sharding);
    for (const auto& param_sharding : call_site_info.param_sharding) {
      h = H::combine(std::move(h), *param_sharding);
    }
    return h;
  }
};

// We want to group the call-sites of every computation (that's used in a
// control-flow context) based on (a) the opcode of the caller, (b) how the
// parameters are sharded, and (c) how the result is sharded.
// Given a computation and a calling instruction for that computation,
// `GetCallSiteInfos` extracts the aforementioned information.
absl::StatusOr<std::vector<CallSiteInfo>> GetCallSiteInfos(
    HloInstruction* caller, HloComputation* computation) {
  std::vector<CallSiteInfo> call_site_infos;
  // For `while` and `call`, a computation should only be referenced once, so we
  // only have a single callsite info. For `conditional`, we may have the same
  // computation called on multiple branches, and with different sharding, so we
  // may need multiple.
  switch (caller->opcode()) {
    case HloOpcode::kWhile: {
      CallSiteInfo call_site_info;
      call_site_info.opcode = caller->opcode();
      call_site_info.param_sharding.push_back(caller->sharding_ptr());
      call_site_info.result_sharding = caller->sharding_ptr();
      call_site_infos.push_back(call_site_info);
      break;
    }
    case HloOpcode::kCall:
    case HloOpcode::kCustomCall: {
      CallSiteInfo call_site_info;
      call_site_info.opcode = caller->opcode();
      call_site_info.param_sharding.reserve(caller->operand_count());
      for (HloInstruction* operand : caller->operands()) {
        call_site_info.param_sharding.push_back(operand->sharding_ptr());
      }
      call_site_info.result_sharding = caller->sharding_ptr();
      call_site_infos.push_back(call_site_info);
      break;
    }
    case HloOpcode::kConditional: {
      for (int64_t i = 0; i < caller->branch_count(); ++i) {
        if (caller->branch_computation(i) == computation) {
          CallSiteInfo call_site_info;
          call_site_info.opcode = caller->opcode();
          call_site_info.param_sharding.push_back(
              caller->operand(i + 1)->sharding_ptr());
          call_site_info.result_sharding = caller->sharding_ptr();
          call_site_infos.push_back(call_site_info);
        }
      }
      break;
    }
    default:
      return absl::InternalError(absl::StrFormat(
          "Unexpected opcode in GetCallSiteInfos: %s", caller->ToString()));
  }
  return call_site_infos;
}

// Do we already know which computation callsites that use a particular sharding
// should refer to? If not, create one, otherwise reuse the existing one.
HloComputation* GetCanonicalComputation(
    HloComputation* computation, const CallSiteInfo& call_site_info,
    absl::flat_hash_map<CallSiteInfo, HloComputation*>& info_to_computation,
    bool& changed) {
  HloComputation* canonical_computation = nullptr;
  if (auto it = info_to_computation.find(call_site_info);
      it == info_to_computation.end()) {
    if (info_to_computation.empty()) {
      // Don't actually make a copy for the first callsite info we
      // encounter, just reuse the original computation. This is
      // likely the common case - either there's only one callsite,
      // or all the callsites agree on how the arguments and result
      // are partitioned.
      canonical_computation = computation;
    } else {
      canonical_computation =
          computation->parent()->AddEmbeddedComputation(computation->Clone());
      changed = true;
    }
    info_to_computation[call_site_info] = canonical_computation;
  } else {
    canonical_computation = it->second;
  }
  return canonical_computation;
}
}  // namespace

absl::StatusOr<bool> SpmdPartitioner::PreprocessCallSites(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module);

  // For each computation that is used in multiple contexts, make
  // duplicates that will avoid conflicts.
  absl::flat_hash_map<HloComputation*,
                      absl::flat_hash_map<CallSiteInfo, HloComputation*>>
      canonical_computations;
  ABSL_RETURN_IF_ERROR(call_graph->VisitNodes([&](const CallGraphNode& node)
                                             -> absl::Status {
    HloComputation* computation = node.computation();
    if (!execution_threads.empty() &&
        !execution_threads.contains(computation->execution_thread())) {
      return absl::OkStatus();
    }
    if (!IsControlFlowLikeCallee(node)) {
      return absl::OkStatus();
    }
    for (const CallSite& call_site : node.caller_callsites()) {
      HloInstruction* caller = call_site.instruction();
      if (caller->opcode() == HloOpcode::kAsyncStart) {
        // TODO: b/501070020 - Handle async start.
        continue;
      }
      absl::flat_hash_map<CallSiteInfo, HloComputation*>& info_to_computation =
          canonical_computations[computation];
      ABSL_ASSIGN_OR_RETURN(std::vector<CallSiteInfo> call_site_infos,
                       GetCallSiteInfos(caller, computation));
      switch (caller->opcode()) {
        case HloOpcode::kWhile:
        case HloOpcode::kCall:
        case HloOpcode::kCustomCall: {
          CHECK_EQ(call_site_infos.size(), 1)
              << "Unexpected number of call site infos for "
              << caller->ToString();
          const CallSiteInfo& call_site_info = call_site_infos[0];
          HloComputation* canonical_computation = GetCanonicalComputation(
              computation, call_site_info, info_to_computation, changed);
          call_site.instruction()->ReplaceCalledComputations(
              [&](HloComputation* called) {
                return (called == computation) ? canonical_computation : called;
              });
          break;
        }
        case HloOpcode::kConditional: {
          // Since call_site_infos only contains information for branches
          // that refer to `computation`, rather than all branches, we need
          // to keep track of how many branches of this kConditional
          // actually point to `computation`. (Note that in most cases, this
          // will be 1, but more general cases are supported.)
          int64_t matched_branches = 0;
          for (int i = 0; i < caller->branch_count(); ++i) {
            HloComputation* branch = caller->branch_computation(i);
            if (branch != computation) {
              continue;
            }
            const CallSiteInfo& call_site_info =
                call_site_infos[matched_branches++];
            HloComputation* canonical_computation = GetCanonicalComputation(
                computation, call_site_info, info_to_computation, changed);
            call_site.instruction()->set_branch_computation(
                i, canonical_computation);
          }
          break;
        }
        default:
          return absl::InternalError(
              absl::StrFormat("Unexpected opcode in PreprocessCallSites: %s",
                              caller->ToString()));
      }
    }
    return absl::OkStatus();
  }));

  // We've ensured that there are no more conflicts between different callsites
  // of the same computation by specializing the required computations. So now
  // we can continue the fixup process under the assumption we can always
  // propagate from arguments to the corresponding parameters.
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    for (HloInstruction* hlo : computation->MakeInstructionPostOrder()) {
      // We must make sure that the inputs and outputs of the called computation
      // have the same sharding as the arguments being passed in.
      switch (hlo->opcode()) {
        case HloOpcode::kWhile: {
          hlo->while_condition()->parameter_instruction(0)->set_sharding(
              hlo->sharding());
          hlo->while_body()->parameter_instruction(0)->set_sharding(
              hlo->sharding());
          // The condition root must be replicated so that all partitions follow
          // the same control flow.
          HloInstruction* cond_root =
              hlo->while_condition()->root_instruction();
          const HloSharding cond_root_sharding =
              hlo_sharding_util::ReplicateAllDataDims(cond_root->sharding());
          cond_root->set_sharding(cond_root_sharding);
          break;
        }
        case HloOpcode::kConditional: {
          for (int64_t i = 0; i < hlo->branch_count(); ++i) {
            hlo->branch_computation(i)->parameter_instruction(0)->set_sharding(
                hlo->operand(i + 1)->sharding());
          }
          break;
        }
        case HloOpcode::kCustomCall: {
          if (!IsCallLikeCustomCall(hlo)) {
            break;
          }
          [[fallthrough]];
        }
        case HloOpcode::kCall: {
          for (int64_t i = 0; i < hlo->operand_count(); ++i) {
            hlo->to_apply()->parameter_instruction(i)->set_sharding(
                hlo->operand(i)->sharding());
          }
          break;
        }
        default:
          break;
      }
    }
  }
  return changed;
}

void SpmdPartitioningVisitor::SetPartitionedHlo(
    const HloInstruction* hlo, PartitionedHlo&& partitioned_hlo) {
  CHECK(!partitioned_instructions_.contains(hlo));
  const HloSharding& sharding = partitioned_hlo.sharding();
  if (sharding.IsManual()) {
    // Skip manual sharding because our toolings currently don't support it.
    // TODO(b/444750067): handle manual sharding.
    partitioned_hlo.hlo()->set_original_value(nullptr);
  } else if (sharding.IsReplicated()) {
    // Propagate the original value because replicated means all partitions have
    // the same value.
    partitioned_hlo.hlo()->set_original_value(hlo->original_value());
  } else {
    // Adds recovery computation to the original value recovery table.
    auto* module = const_cast<HloModule*>(hlo->parent()->parent());
    auto build_recovery_computation =
        [&](const ShapeIndex& index, const OriginalArray&,
            const xla::Shape& old_shape, const xla::Shape& new_shape)
        -> std::optional<std::unique_ptr<HloModule>> {
      SpmdBuilder builder("recovery_computation", nullptr);
      auto* param = builder.AddInstruction(
          xla::HloInstruction::CreateParameter(0, new_shape, "param"));
      if (sharding.IsTuple()) {
        const HloSharding sub_sharding =
            sharding.GetSubSharding(hlo->shape(), index);
        if (sub_sharding.IsReplicated()) {
          return nullptr;
        }
        param->set_sharding(sub_sharding);
      } else {
        param->set_sharding(sharding);
      }

      xla::HloModuleConfig config;
      auto recovery_module =
          std::make_unique<HloModule>("recovery_module", config);
      PartitionedHlo::ReshardCache reshard_cache;
      int64_t next_channel_id = hlo_query::NextChannelId(*recovery_module);

      xla::spmd::PartitionedHlo::PartitioningState partitioning_state =
          partitioned_hlo.state();
      partitioning_state.b = &builder;
      partitioning_state.module = recovery_module.get();
      partitioning_state.partition_id =
          partitioning_state.collective_ops_creator.create_partition_id(
              &builder);
      partitioning_state.next_channel_id = &next_channel_id;
      partitioning_state.reshard_cache = &reshard_cache;

      PartitionedHlo param_partitioned_hlo(param, old_shape,
                                           partitioning_state);
      // Creates computation to recover the partitioned value.
      param_partitioned_hlo.Replicate();
      // SpmdPartitioner::Preprocess overwrites the manual subgroup sharding
      // with an automatically manageable sharding attribute. The original
      // sharding is saved in visiting_hlo_sharding_. This recovers the original
      // sharding so tools like the TPU logger that need the manual dimensions
      // in the manual subgroup sharding can work correctly.
      if (visiting_hlo_sharding_ != nullptr) {
        param->set_sharding(*visiting_hlo_sharding_);
      }
      recovery_module->AddEntryComputation(builder.Build());
      return recovery_module;
    };

    module->mutable_original_value_recovery_table().AddRecoveryComputation(
        hlo, partitioned_hlo.hlo(), build_recovery_computation);
  }

  partitioned_instructions_.emplace(hlo, std::move(partitioned_hlo));
  changed_ = true;
}

void SpmdPartitioningVisitor::SetPartitionedHlo(const HloInstruction* hlo,
                                                HloInstruction* new_hlo) {
  new_hlo->set_sharding(hlo->sharding());
  SetPartitionedHlo(
      hlo, PartitionedHlo(new_hlo, hlo->shape(), MakePartitioningState()));
  changed_ = true;
}

SpmdPartitionerOptions SpmdPartitionerOptionsFromHloPassOptions(
    const HloPassOptions& options) {
  SpmdPartitionerOptions spmd_options;
  auto set = [&](absl::string_view key, auto& field) {
    if (auto val = options.Get<std::decay_t<decltype(field)>>(key)) {
      field = *val;
    }
  };
  set("conv_halo_exchange_always_on_lhs",
      spmd_options.conv_halo_exchange_always_on_lhs);
  set("report_instruction_count", spmd_options.report_instruction_count);
  set("threshold_for_windowed_einsum_mib",
      spmd_options.threshold_for_windowed_einsum_mib);
  set("unroll_windowed_einsum", spmd_options.unroll_windowed_einsum);
  set("bidirectional_windowed_einsum",
      spmd_options.bidirectional_windowed_einsum);
  set("allow_module_signature_change",
      spmd_options.allow_module_signature_change);
  set("allow_module_layout_signature_change",
      spmd_options.allow_module_layout_signature_change);
  set("cache_all_gather", spmd_options.cache_all_gather);
  set("choose_faster_windowed_einsum_over_mem",
      spmd_options.choose_faster_windowed_einsum_over_mem);
  set("skip_checking_windowed_einsum_users",
      spmd_options.skip_checking_windowed_einsum_users);
  set("enable_windowed_einsum_for_all_gather",
      spmd_options.enable_windowed_einsum_for_all_gather);
  set("enable_windowed_einsum_for_reduce_scatter",
      spmd_options.enable_windowed_einsum_for_reduce_scatter);
  set("enable_dynamic_slice_collective_broadcast",
      spmd_options.enable_dynamic_slice_collective_broadcast);
  set("max_dynamic_slice_collective_broadcast_partitions",
      spmd_options.max_dynamic_slice_collective_broadcast_partitions);
  set("disable_ag_rewrite_for_multiple_consumers",
      spmd_options.disable_ag_rewrite_for_multiple_consumers);
  set("partial_windowed_einsum", spmd_options.partial_windowed_einsum);
  if (std::optional<int64_t> val =
          options.Get<int64_t>("total_bytes_windowed_einsum_threshold");
      val.has_value() && *val >= 0) {
    spmd_options.total_bytes_windowed_einsum_threshold = *val;
  }
  set("max_windowed_einsum_iteration",
      spmd_options.max_windowed_einsum_iteration);
  set("need_resolve_conflicts", spmd_options.need_resolve_conflicts);
  return spmd_options;
}

namespace {

absl::StatusOr<int64_t> GetRequiredIntOption(const HloPassOptions& options,
                                             absl::string_view key) {
  if (std::optional<int64_t> val = options.Get<int64_t>(key)) {
    return *val;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Missing int64 pass option '", key, "'"));
}

class SpmdPartitionerFactory : public HloPassFactory {
 public:
  absl::string_view name() const override { return "spmd-partitioning"; }

  absl::StatusOr<std::unique_ptr<HloPassInterface>> Create(
      const HloPassContext&, const HloPassOptions& options) const override {
    ABSL_ASSIGN_OR_RETURN(int64_t num_partitions,
                     GetRequiredIntOption(options, "num_partitions"));
    ABSL_ASSIGN_OR_RETURN(int64_t num_replicas,
                     GetRequiredIntOption(options, "num_replicas"));
    return std::make_unique<SpmdPartitioner>(
        num_partitions, num_replicas,
        SpmdPartitionerOptionsFromHloPassOptions(options));
  }
};

const HloPassFactory* const kSpmdPartitionerRegistration =
    RegisterHloPassFactory<SpmdPartitionerFactory>();

}  // namespace

}  // namespace spmd
}  // namespace xla
