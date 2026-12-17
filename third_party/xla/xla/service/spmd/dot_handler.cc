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

#include "xla/service/spmd/dot_handler.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/types/span.h"
#include "xla/array.h"
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/hlo/transforms/sharding_propagation.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/literal_util.h"
#include "xla/service/call_graph.h"
#include "xla/service/dot_as_convolution_util.h"
#include "xla/service/shape_inference.h"
#include "xla/service/spmd/convolution_handler.h"
#include "xla/service/spmd/custom_call_handler.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/spmd_partitioner.h"
#include "xla/service/spmd/spmd_partitioner_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/window_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace spmd {

namespace {

using dot_as_convolution_util::DotConvolutionDimsInfo;
using hlo_sharding_util::GroupedSharding;

template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDot(
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    SpmdPartitioningVisitor* visitor);

PartitionedHlo MakePartitionedHloMaybeMX(
    const PartitionedHlo& p, const Shape& base_shape,
    const PartitionedHlo::PartitioningState& state) {
  return PartitionedHlo(p.hlo(), base_shape, state);
}

PartitionedHloMX MakePartitionedHloMaybeMX(
    const PartitionedHloMX& p, const std::pair<Shape, Shape>& base_shapes,
    const PartitionedHlo::PartitioningState& state) {
  return PartitionedHloMX(
      PartitionedHlo(p.operand().hlo(), base_shapes.first, state),
      PartitionedHlo(p.scale().hlo(), base_shapes.second, state));
}

PartitionedHlo ReplicatePartiallySharded(
    const PartitionedHlo& partitioned, absl::Span<const int64_t> batch_dims,
    const GroupedSharding& grouped, SpmdBuilder* b,
    const PartitionedHlo::PartitioningState& state) {
  HloInstruction* partially_sharded = PerGroupSliceFromReplicated(
      partitioned.Replicate().hlo(), partitioned.state().partition_id,
      grouped.device_groups, batch_dims, grouped.group_dim_sizes, b);
  partially_sharded->set_sharding(HloSharding::Replicate());
  return PartitionedHlo(partially_sharded, partially_sharded->shape(), state);
}

PartitionedHloMX ReplicatePartiallySharded(
    const PartitionedHloMX& partitioned, absl::Span<const int64_t> batch_dims,
    const GroupedSharding& grouped, SpmdBuilder* b,
    const PartitionedHlo::PartitioningState& state) {
  return PartitionedHloMX(
      ReplicatePartiallySharded(partitioned.operand(), batch_dims, grouped, b,
                                state),
      ReplicatePartiallySharded(partitioned.scale(), batch_dims, grouped, b,
                                state));
}

}  // namespace

std::pair<Shape, Shape> GetPerGroupBaseShape(
    const hlo_sharding_util::GroupedSharding& grouped_sharding,
    const PartitionedHloMX::ShapesMX& original_base_shapes) {
  std::pair<Shape, Shape> shapes(original_base_shapes);
  return {GetPerGroupBaseShape(grouped_sharding, shapes.first),
          GetPerGroupBaseShape(grouped_sharding, shapes.second)};
}

// Functor class for creating sharded dots with operands of type PartitionedHlo.
class CreateShardedDotFunctor final
    : public CreateShardedFunctorBase<PartitionedHlo> {
 public:
  explicit CreateShardedDotFunctor(HloDotInstruction* dot) : dot_(dot) {}

  // Implements the creation of sharded dots.
  absl::StatusOr<HloInstruction*> CreateSharded(const PartitionedHlo& ll,
                                                const PartitionedHlo& rr,
                                                SpmdBuilder* b,
                                                const Window&) const override {
    HloInstruction* l = ll.hlo();
    HloInstruction* r = rr.hlo();
    CHECK(!dot_->sparsity_config().has_lhs() &&
          !dot_->sparsity_config().has_rhs());
    CHECK(!dot_->block_scaling_config().has_lhs() &&
          !dot_->block_scaling_config().has_rhs());
    ABSL_ASSIGN_OR_RETURN(
        auto sharded_dot_shape,
        ShapeInference::InferDotOpShape(
            l->shape(), r->shape(), dot_->dot_dimension_numbers(),
            /*preferred_element_type=*/dot_->shape().element_type()));
    HloInstruction* sharded_dot = b->AddInstruction(HloInstruction::CreateDot(
        sharded_dot_shape, l, r, dot_->dot_dimension_numbers(),
        dot_->precision_config()));
    if (dot_->has_frontend_attribute(sdy::kHasUnreducedAxes)) {
      sharded_dot->add_frontend_attribute(sdy::kHasUnreducedAxes, "true");
    }
    return sharded_dot;
  }

 private:
  HloDotInstruction* dot_;
};

absl::Status SpmdPartitioningVisitor::HandleDot(HloInstruction* hlo) {
  if (hlo->sharding().IsSingleDevice()) {
    return DefaultAction(hlo);
  }
  // TODO(b/535773961): Support sharding for scaled / sparse dots.
  if (hlo->block_scaling_config().has_lhs() ||
      hlo->block_scaling_config().has_rhs() ||
      hlo->sparsity_config().has_lhs() || hlo->sparsity_config().has_rhs()) {
    return DefaultAction(hlo);
  }
  if (!options_.need_resolve_conflicts &&
      !options_.enable_windowed_einsum_for_all_gather &&
      !options_.enable_windowed_einsum_for_reduce_scatter) {
    return HandleDotWithoutConflicts(hlo);
  }

  DotConvolutionDimsInfo mapping =
      dot_as_convolution_util::ParseDotGeneralFromDot(hlo);

  HloDotInstruction* dot = Cast<HloDotInstruction>(hlo);

  CreateShardedDotFunctor create_sharded_dot_functor(dot);
  return HandleDotHelper<CreateShardedDotFunctor>(hlo, mapping,
                                                  create_sharded_dot_functor);
}

absl::Status SpmdPartitioningVisitor::HandleDotWithoutConflicts(
    HloInstruction* hlo) {
  // Bind by value so local padding or copying does not mutate cached operands.
  PartitionedHlo lhs = GetPartitionedHlo(hlo->operand(0));
  PartitionedHlo rhs = GetPartitionedHlo(hlo->operand(1));
  if (lhs.hlo() == rhs.hlo()) {
    rhs = MakeACopyAndReturnItsPartitionedHlo(rhs, builder());
  }

  const DotDimensionNumbers& dot_dnums = hlo->dot_dimension_numbers();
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

  Shape pshape = MakePartitionedShape(hlo->shape(), hlo->sharding());
  HloInstruction* phlo = b_.AddInstruction(HloInstruction::CreateDot(
      pshape, lhs.hlo(), rhs.hlo(), dot_dnums, hlo->precision_config()));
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

namespace {

enum class WindowedEinsumOperand { LHS, RHS };

enum class DotComponent { LHS, RHS, OUTPUT };

int64_t GetPartitionsForDims(
    const HloSharding& sharding,
    absl::Span<const DotConvolutionDimsInfo::DimNums> dims,
    DotComponent component) {
  int64_t partitions = 1;
  if (sharding.IsReplicatedOrSingleDevice()) {
    return partitions;
  }
  for (const auto& dim : dims) {
    if (component == DotComponent::LHS) {
      partitions *= ShardCountAtDim(sharding, dim.lhs);
    } else if (component == DotComponent::RHS) {
      partitions *= ShardCountAtDim(sharding, dim.rhs);
    } else {
      partitions *= ShardCountAtDim(sharding, dim.output);
    }
  }
  return partitions;
}

struct WindowedEinsumConfig {
  WindowedEinsumOperand windowed_op;
  bool windowed_at_contracting_dims;
  bool windowed_at_batch_dims;
  bool operands_sharded_at_contracting_dims;
  bool is_ag_einsum;
  // Only used with partial windowing in the presence of multiple sharded
  // dimensions:
  std::vector<int64_t> windowing_dims = {};
};

struct DotDimensionIndexMapping {
  std::vector<int64_t> lhs_to_rhs_indices;
  std::vector<int64_t> lhs_to_output_indices;
  std::vector<int64_t> rhs_to_lhs_indices;
  std::vector<int64_t> rhs_to_output_indices;
  std::vector<int64_t> output_to_lhs_indices;
  std::vector<int64_t> output_to_rhs_indices;
};

void UpdateDDNums(DotDimensionNumbers* new_ddnums, int64_t reshaped_dim,
                  bool lhs) {
  auto update_dims =
      [&reshaped_dim](tsl::protobuf::RepeatedField<int64_t>* dims) {
        std::optional<int64_t> insert_pos;
        if (auto it = absl::c_find(*dims, reshaped_dim); it != dims->end()) {
          insert_pos = it - dims->begin();
        }
        for (int64_t& dim : *dims) {
          if (reshaped_dim <= dim) {
            dim += 1;
          }
        }
        if (insert_pos.has_value()) {
          dims->Add(reshaped_dim);
          // Contracting and batch dimensions pair by list position, so insert
          // at the original position rather than sorting by dimension index.
          for (int64_t i = dims->size() - 1; i > *insert_pos; --i) {
            dims->SwapElements(i - 1, i);
          }
        }
      };

  if (lhs) {
    update_dims(new_ddnums->mutable_lhs_contracting_dimensions());
    update_dims(new_ddnums->mutable_lhs_batch_dimensions());
  } else {  // rhs
    update_dims(new_ddnums->mutable_rhs_contracting_dimensions());
    update_dims(new_ddnums->mutable_rhs_batch_dimensions());
  }
}

DotDimensionIndexMapping ComputeDimensionIndexMapping(
    const DotConvolutionDimsInfo& dims_mapping, int64_t lhs_rank,
    int64_t rhs_rank, int64_t output_rank) {
  std::vector<int64_t> lhs_to_rhs_indices(lhs_rank, -1);
  std::vector<int64_t> lhs_to_output_indices(lhs_rank, -1);
  std::vector<int64_t> rhs_to_lhs_indices(rhs_rank, -1);
  std::vector<int64_t> rhs_to_output_indices(rhs_rank, -1);
  std::vector<int64_t> output_to_lhs_indices(output_rank, -1);
  std::vector<int64_t> output_to_rhs_indices(output_rank, -1);
  auto populate_indices_mapping =
      [&](const DotConvolutionDimsInfo::DimNums& mapping) {
        if (mapping.lhs >= 0) {
          lhs_to_rhs_indices[mapping.lhs] = mapping.rhs;
          lhs_to_output_indices[mapping.lhs] = mapping.output;
        }
        if (mapping.rhs >= 0) {
          rhs_to_lhs_indices[mapping.rhs] = mapping.lhs;
          rhs_to_output_indices[mapping.rhs] = mapping.output;
        }
        if (mapping.output >= 0) {
          output_to_lhs_indices[mapping.output] = mapping.lhs;
          output_to_rhs_indices[mapping.output] = mapping.rhs;
        }
      };
  for (const auto& mapping : dims_mapping.batch_dims) {
    populate_indices_mapping(mapping);
  }
  for (const auto& mapping : dims_mapping.contracting_dims) {
    populate_indices_mapping(mapping);
  }
  for (const auto& mapping : dims_mapping.lhs_non_contracting_dims) {
    populate_indices_mapping(mapping);
  }
  for (const auto& mapping : dims_mapping.rhs_non_contracting_dims) {
    populate_indices_mapping(mapping);
  }
  for (const auto& mapping : dims_mapping.conv_spatial_dims) {
    populate_indices_mapping(mapping);
  }
  return DotDimensionIndexMapping{lhs_to_rhs_indices,    lhs_to_output_indices,
                                  rhs_to_lhs_indices,    rhs_to_output_indices,
                                  output_to_lhs_indices, output_to_rhs_indices};
}

// Returns true iff all of the following conditions are simultaneously true:
// 1) 'lhs/rhs_sharding' have different partition counts on a dimension in
//    'dims'.
// 2) 'lhs/rhs_sharding' BOTH have partitions on at least one dimension in
//    'dims'.
bool RequiresTransposeSharding(
    const HloSharding& lhs_sharding, const HloSharding& rhs_sharding,
    const std::vector<DotConvolutionDimsInfo::DimNums>& dims) {
  int64_t lhs_total_partitions = 1;
  int64_t rhs_total_partitions = 1;
  bool has_different_lhs_rhs_dim_sharding = false;
  for (const auto& dim : dims) {
    int64_t lhs_dim_partitions = ShardCountAtDim(lhs_sharding, dim.lhs);
    lhs_total_partitions *= lhs_dim_partitions;

    int64_t rhs_dim_partitions = ShardCountAtDim(rhs_sharding, dim.rhs);
    rhs_total_partitions *= rhs_dim_partitions;

    if (lhs_dim_partitions != rhs_dim_partitions) {
      has_different_lhs_rhs_dim_sharding = true;
    }
  }
  return lhs_total_partitions > 1 && rhs_total_partitions > 1 &&
         has_different_lhs_rhs_dim_sharding;
}

bool should_enable_windowed_einsum_with_threshold(
    const SpmdPartitionerOptions& options, const HloInstruction* lhs,
    const HloInstruction* rhs, int64_t operand_or_output_shape_size) {
  if (options.total_bytes_windowed_einsum_threshold) {
    if (lhs == nullptr || rhs == nullptr) {
      return false;
    }
    int64_t total_operand_bytes = (ShapeUtil::ByteSizeOf(rhs->shape()) +
                                   ShapeUtil::ByteSizeOf(lhs->shape()));
    return total_operand_bytes >=
           *options.total_bytes_windowed_einsum_threshold;
  }
  return operand_or_output_shape_size >=
         options.threshold_for_windowed_einsum_mib * 1024 * 1024;
}

template <typename CreateShardedFunctor>
std::optional<WindowedEinsumConfig> GetWindowedEinsumConfiguration(
    int64_t num_partitions, int64_t output_lhs_non_contracting_partitions,
    int64_t output_rhs_non_contracting_partitions,
    int64_t rhs_contracting_partitions, int64_t rhs_non_contracting_partitions,
    int64_t rhs_batch_partitions, int64_t lhs_contracting_partitions,
    int64_t lhs_non_contracting_partitions, int64_t lhs_batch_partitions,
    int64_t rhs_shape_size, int64_t lhs_shape_size, int64_t output_shape_size,
    const SpmdPartitionerOptions& options,
    const std::optional<HloSharding>& output_sharding_transposed_to_match_lhs,
    const std::optional<HloSharding>& output_sharding_transposed_to_match_rhs,
    const std::optional<HloSharding>& lhs_sharding_transposed_to_match_rhs,
    const std::optional<HloSharding>& rhs_sharding_transposed_to_match_lhs,
    const HloSharding& lhs_sharding, const HloSharding& rhs_sharding,
    const HloSharding& output_sharding, const Window& conv_window,
    const DotConvolutionDimsInfo& dims_mapping,
    const DotDimensionIndexMapping& indices_map, const CallGraph& call_graph,
    int64_t max_iterations = INT64_MAX,
    const HloInstruction* original_hlo = nullptr,
    const PartitionedHlo* const partitioned_lhs = nullptr,
    const PartitionedHlo* const partitioned_rhs = nullptr,
    std::optional<CreateShardedFunctor> create_sharded_dot = std::nullopt,
    SpmdBuilder* b = nullptr, HloModule* module = nullptr,
    SpmdPartitioningVisitor* visitor = nullptr) {
  if (num_partitions > max_iterations) {
    return std::nullopt;
  }

  const HloInstruction* lhs = nullptr;
  const HloInstruction* rhs = nullptr;
  if (original_hlo) {
    lhs = original_hlo->operand(0);
    rhs = original_hlo->operand(1);
  }

  // Determine if any of the users have the same shardings that can allow
  // reuse of the resharding for the operand with original_hlo.
  auto check_users_sharding = [original_hlo, &call_graph,
                               &options](const HloInstruction* to_loop_over) {
    if (options.skip_checking_windowed_einsum_users) {
      VLOG(2) << "skip_checking_windowed_einsum_users";
      return true;
    }
    if (to_loop_over->users().size() <= 1) {
      return true;
    }
    constexpr int kAggressiveness = 3;
    std::optional<HloSharding> original_ideal_sharding =
        ShardingPropagation::GetShardingFromUser(
            *to_loop_over, *original_hlo, kAggressiveness,
            /*is_spmd=*/true, call_graph, /*sharding_helper=*/nullptr);
    // Default to perform collective matmul if GetShardingFromUser() couldn't
    // determine the sharding.
    if (!original_ideal_sharding) {
      return true;
    }
    for (HloInstruction* user : to_loop_over->users()) {
      if (user == original_hlo) {
        continue;
      }
      // Sharding conversion not required if tuple sharding as
      // GetShardingFromUser() just returns leaf sharding.
      if (user->has_sharding() && !user->sharding().IsTuple() &&
          user->sharding().UseNamedShardingLeaf()) {
        user->set_sharding(
            HloSharding::V3ToV2Sharding(user->sharding().named_sharding()));
      }
      std::optional<HloSharding> from_user =
          ShardingPropagation::GetShardingFromUser(
              *to_loop_over, *user, kAggressiveness,
              /*is_spmd=*/true, call_graph, /*sharding_helper=*/nullptr);
      // Could't determine sharding. Skip to next one and pretend it wouldn't
      // share the resharding.
      if (!from_user) {
        continue;
      }
      // This user doesn't require resharding, so even if has different sharding
      // than original_hlo its ok to do collective matmul.
      if (*from_user == to_loop_over->sharding()) {
        continue;
      }
      // Same sharding needed, so we would share the resharding. Do not do
      // collective matmul.
      if (*original_ideal_sharding == *from_user) {
        return false;
      }
    }
    return true;
  };

  // Disable windowed einsum when the overheads may overweigh the benefits.
  // Specifically, when max(computation time, communication time after
  // decomposition) + extra prologue or epilogue collecitve permute is longer
  // than the sum of computation time and the original communication time
  // which can use more communication links. This is checked with the premise
  // that communication/computation is large enough. For super small
  // communication/computation generated by unit tests, we always allow windowed
  // einsum to have meaningful unit tests.
  auto disable_windowed_einsum = [&](bool lhs_needs_ag, bool rhs_needs_ag) {
    if (visitor == nullptr) {
      return false;
    }

    double computation_time_in_ms = 0.0;
    double communication_time_in_ms = 0.0;
    HloInstruction* dot;
    HloInstruction* collective;
    if (lhs_needs_ag || rhs_needs_ag) {
      CHECK(!lhs_needs_ag || !rhs_needs_ag);
      auto new_lhs = lhs_needs_ag
                         ? PartitionedHlo(partitioned_lhs->hlo(),
                                          partitioned_lhs->base_shape(),
                                          partitioned_lhs->state())
                               .Replicate()
                         : *partitioned_lhs;
      auto new_rhs = rhs_needs_ag
                         ? PartitionedHlo(partitioned_rhs->hlo(),
                                          partitioned_rhs->base_shape(),
                                          partitioned_rhs->state())
                               .Replicate()
                         : *partitioned_rhs;
      dot = (*create_sharded_dot)(new_lhs, new_rhs, b, conv_window).value();
      computation_time_in_ms = visitor->GetComputationTimeInMilliSec(dot);

      collective = lhs_needs_ag ? new_lhs.hlo() : new_rhs.hlo();
      while (collective->opcode() != HloOpcode::kAllGather &&
             collective->opcode() != HloOpcode::kAllReduce &&
             collective->operand_count() > 0 &&
             collective != (lhs_needs_ag ? partitioned_lhs->hlo()
                                         : partitioned_rhs->hlo())) {
        collective = collective->mutable_operand(0);
      }
      if (collective->opcode() == HloOpcode::kAllGather ||
          collective->opcode() == HloOpcode::kAllReduce) {
        communication_time_in_ms = visitor->GetCommunicationTimeInMilliSec(
            ShapeUtil::ByteSizeOf(collective->shape()),
            *collective->device_list());
      }
    } else {
      auto new_lhs =
          PartitionedHlo(partitioned_lhs->hlo(), partitioned_lhs->base_shape(),
                         partitioned_lhs->state());
      auto new_rhs =
          PartitionedHlo(partitioned_rhs->hlo(), partitioned_rhs->base_shape(),
                         partitioned_rhs->state());

      // Check if contracting dimension sharding requires lhs/rhs resharding due
      // to differing dimension shard counts or device order.
      if (rhs_sharding_transposed_to_match_lhs.has_value() &&
          lhs_sharding_transposed_to_match_rhs.has_value() &&
          lhs_sharding != *rhs_sharding_transposed_to_match_lhs) {
        if (ShapeSizeInBytes(new_lhs.hlo()->shape()) <
            ShapeSizeInBytes(new_rhs.hlo()->shape())) {
          new_lhs = new_lhs.Reshard(*rhs_sharding_transposed_to_match_lhs);
        } else {
          new_rhs = new_rhs.Reshard(*lhs_sharding_transposed_to_match_rhs);
        }
      }
      new_lhs = new_lhs.PadWithZero();
      new_rhs = new_rhs.PadWithZero();

      dot = (*create_sharded_dot)(new_lhs, new_rhs, b, conv_window).value();
      computation_time_in_ms = visitor->GetComputationTimeInMilliSec(dot);

      std::vector<int64_t> lhs_contracting_dims;
      lhs_contracting_dims.reserve(dims_mapping.contracting_dims.size());
      for (const auto& cd : dims_mapping.contracting_dims) {
        lhs_contracting_dims.push_back(cd.lhs);
      }
      collective = new_lhs.state().partitioner->AllReduceAlongShardingDims(
          b, dot, new_lhs.sharding(), new_lhs.state().next_channel_id,
          lhs_contracting_dims, new_lhs.state().collective_ops_creator,
          MakeBinaryAdd(dot->shape().element_type(), module));
      if (collective->opcode() == HloOpcode::kConvert) {
        collective = collective->mutable_operand(0);
      }
      communication_time_in_ms = visitor->GetCommunicationTimeInMilliSec(
          ShapeUtil::ByteSizeOf(dot->shape()), *collective->device_list());
    }

    double extra_collective_permute_time = 0.0;
    if (communication_time_in_ms != 0.0) {
      extra_collective_permute_time =
          communication_time_in_ms *
          visitor->GetCommunicationMultiplier(*collective->device_list()) * 2 /
          num_partitions;
      VLOG(2) << "GetCommunicationMultiplier: "
              << visitor->GetCommunicationMultiplier(
                     *collective->device_list());
    }
    VLOG(2) << "collective: " << collective->ToString() << "\n"
            << "dot: " << dot->ToString() << "\n"
            << "num_partitions: " << num_partitions << "\n"
            << "computation_time_in_ms: " << computation_time_in_ms
            << " communication_time_in_ms: " << communication_time_in_ms
            << " extra_collective_permute_time: "
            << extra_collective_permute_time << "\n"
            << "lhr_needs_ag: " << lhs_needs_ag
            << " rhs_needs_ag: " << rhs_needs_ag;
    if (communication_time_in_ms > 1e-5 &&
        (std::max(
             computation_time_in_ms,
             communication_time_in_ms * visitor->GetCommunicationMultiplier(
                                            *collective->device_list())) +
         extra_collective_permute_time) >=
            (computation_time_in_ms + communication_time_in_ms)) {
      VLOG(2) << "Overhead outweighs benefit. Skipping windowed einsum";
      return true;
    } else {
      return false;
    }
  };

  // Slicing an outer output dim inside a windowed loop slices each sub window
  // and interleaves elements across outer contracting groups.
  auto overlaps_sliced_output_dims =
      [&](const HloSharding& sharding, absl::Span<const int64_t> output_to_op) {
        return create_sharded_dot.has_value() &&
               absl::c_any_of(
                   create_sharded_dot->sliced_output_dims(), [&](int64_t dim) {
                     return output_to_op[dim] >= 0 &&
                            ShardCountAtDim(sharding, output_to_op[dim]) > 1;
                   });
      };
  auto output_overlaps_sliced_output_dims = [&]() {
    return create_sharded_dot.has_value() &&
           absl::c_any_of(create_sharded_dot->sliced_output_dims(),
                          [&](int64_t dim) {
                            return ShardCountAtDim(output_sharding, dim) > 1;
                          });
  };

  if (output_lhs_non_contracting_partitions == num_partitions &&
      output_sharding_transposed_to_match_lhs == lhs_sharding &&
      should_enable_windowed_einsum_with_threshold(options, lhs, rhs,
                                                   rhs_shape_size) &&
      (!rhs || check_users_sharding(rhs)) &&
      !overlaps_sliced_output_dims(rhs_sharding,
                                   indices_map.output_to_rhs_indices) &&
      !disable_windowed_einsum(/*lhs_needs_ag=*/false, /*rhs_needs_ag=*/true) &&
      options.enable_windowed_einsum_for_all_gather) {
    if (rhs_contracting_partitions == num_partitions) {
      return WindowedEinsumConfig{
          /*windowed_op=*/WindowedEinsumOperand::RHS,
          /*windowed_at_contracting_dims*/ true,
          /*windowed_at_batch_dims=*/false,
          /*operands_sharded_at_contracting_dims=*/false,
          /*is_ag_einsum=*/true};
    }
    if (rhs_non_contracting_partitions == num_partitions) {
      return WindowedEinsumConfig{
          /*windowed_op=*/WindowedEinsumOperand::RHS,
          /*windowed_at_contracting_dims*/ false,
          /*windowed_at_batch_dims=*/false,
          /*operands_sharded_at_contracting_dims=*/false,
          /*is_ag_einsum=*/true};
    }
    if (rhs_batch_partitions == num_partitions) {
      return WindowedEinsumConfig{
          /*windowed_op=*/WindowedEinsumOperand::RHS,
          /*windowed_at_contracting_dims*/ false,
          /*windowed_at_batch_dims=*/true,
          /*operands_sharded_at_contracting_dims=*/false,
          /*is_ag_einsum=*/true};
    }
  }
  if (output_rhs_non_contracting_partitions == num_partitions &&
      output_sharding_transposed_to_match_rhs == rhs_sharding &&
      should_enable_windowed_einsum_with_threshold(options, lhs, rhs,
                                                   lhs_shape_size) &&
      (!lhs || check_users_sharding(lhs)) &&
      !overlaps_sliced_output_dims(lhs_sharding,
                                   indices_map.output_to_lhs_indices) &&
      !disable_windowed_einsum(/*lhs_needs_ag=*/true, /*rhs_needs_ag=*/false) &&
      options.enable_windowed_einsum_for_all_gather) {
    if (lhs_contracting_partitions == num_partitions) {
      return WindowedEinsumConfig{
          /*windowed_op=*/WindowedEinsumOperand::LHS,
          /*windowed_at_contracting_dims*/ true,
          /*windowed_at_batch_dims=*/false,
          /*operands_sharded_at_contracting_dims=*/false,
          /*is_ag_einsum=*/true};
    }
    if (lhs_non_contracting_partitions == num_partitions) {
      return WindowedEinsumConfig{
          /*windowed_op=*/WindowedEinsumOperand::LHS,
          /*windowed_at_contracting_dims*/ false,
          /*windowed_at_batch_dims=*/false,
          /*operands_sharded_at_contracting_dims=*/false,
          /*is_ag_einsum=*/true};
    }
    if (lhs_batch_partitions == num_partitions) {
      return WindowedEinsumConfig{
          /*windowed_op=*/WindowedEinsumOperand::LHS,
          /*windowed_at_contracting_dims*/ false,
          /*windowed_at_batch_dims=*/true,
          /*operands_sharded_at_contracting_dims=*/false,
          /*is_ag_einsum=*/true};
    }
  }
  if (lhs_contracting_partitions == rhs_contracting_partitions &&
      lhs_contracting_partitions == num_partitions &&
      (output_lhs_non_contracting_partitions == num_partitions ||
       output_rhs_non_contracting_partitions == num_partitions) &&
      should_enable_windowed_einsum_with_threshold(options, lhs, rhs,
                                                   output_shape_size) &&
      !output_overlaps_sliced_output_dims() &&
      !disable_windowed_einsum(/*lhs_needs_ag=*/false,
                               /*rhs_needs_ag=*/false) &&
      options.enable_windowed_einsum_for_reduce_scatter) {
    if (output_lhs_non_contracting_partitions == num_partitions) {
      return WindowedEinsumConfig{/*windowed_op=*/WindowedEinsumOperand::RHS,
                                  /*windowed_at_contracting_dims*/ false,
                                  /*windowed_at_batch_dims=*/false,
                                  /*operands_sharded_at_contracting_dims=*/true,
                                  /*is_ag_einsum=*/false};
    }
    if (output_rhs_non_contracting_partitions == num_partitions) {
      return WindowedEinsumConfig{/*windowed_op=*/WindowedEinsumOperand::LHS,
                                  /*windowed_at_contracting_dims*/ false,
                                  /*windowed_at_batch_dims=*/false,
                                  /*operands_sharded_at_contracting_dims=*/true,
                                  /*is_ag_einsum=*/false};
    }
  }
  // Partial windowed case with multiple sharded operand dimensions as seen in
  // simultaneous data and tensor parallelism.
  const int64_t output_total_partitions =
      output_lhs_non_contracting_partitions *
      output_rhs_non_contracting_partitions;
  if (lhs_non_contracting_partitions == num_partitions &&
      output_total_partitions == num_partitions &&
      rhs_non_contracting_partitions == output_rhs_non_contracting_partitions &&
      partitioned_lhs &&
      should_enable_windowed_einsum_with_threshold(options, lhs, rhs,
                                                   rhs_shape_size) &&
      !overlaps_sliced_output_dims(lhs_sharding,
                                   indices_map.output_to_lhs_indices) &&
      options.partial_windowed_einsum) {
    TileAssignment lhs_tile_assignment = lhs_sharding.tile_assignment();

    // The first operand of the dot has exactly one sharded non-contracting
    // dimension that maps to an identically sharded dimension in the output.
    // Additionally, the first operand has exactly one sharded non-contracting
    // dimension that maps to a replicated dimension in the output which becomes
    // the dimension of the windowed einsum loop.
    int lhs_windowing_dim = -1;
    int lhs_windowing_dim_count = 0;
    int lhs_non_windowing_sharded_dim = -1;
    int lhs_non_windowing_sharded_dim_count = 0;
    for (int64_t i = 0; i < lhs_tile_assignment.num_dimensions(); ++i) {
      if (lhs_tile_assignment.dim(i) > 1 &&
          output_sharding.dimension(indices_map.lhs_to_output_indices[i]) ==
              1) {
        lhs_windowing_dim = i;
        ++lhs_windowing_dim_count;
      }
      if (lhs_tile_assignment.dim(i) > 1 &&
          output_sharding.dimension(indices_map.lhs_to_output_indices[i]) ==
              lhs_tile_assignment.dim(i)) {
        lhs_non_windowing_sharded_dim = i;
        ++lhs_non_windowing_sharded_dim_count;
      }
    }

    if (lhs_windowing_dim_count != 1 ||
        lhs_non_windowing_sharded_dim_count != 1) {
      VLOG(3)
          << "Partial windowed case requires exactly one LHS windowing "
             "dimension and exactly one LHS sharded non-windowing dimension.";
      return std::nullopt;
    }

    std::vector<int64_t> indices(lhs_tile_assignment.num_dimensions(), 0);
    int64_t prev_tile_assignment = lhs_tile_assignment(indices);
    // The tile assignment in the windowed dimension of the first dot operand
    // must be monotonically increasing.
    for (int64_t k = 0;
         k < lhs_tile_assignment.dim(lhs_non_windowing_sharded_dim); ++k) {
      indices[lhs_non_windowing_sharded_dim] = k;
      for (int64_t l = 1; l < lhs_tile_assignment.dim(lhs_windowing_dim); ++l) {
        indices[lhs_windowing_dim] = l;
        if (lhs_tile_assignment(indices) < prev_tile_assignment) {
          VLOG(3)
              << "Partial windowed case requires monotonic tile assignment.";
          return std::nullopt;
        }
        prev_tile_assignment = lhs_tile_assignment(indices);
      }
    }

    // Verify that the sharding of the output represents the sharding of the
    // non-contracting dimensions of the dot operands by merging their
    // respective shardings. Set the sharding of the windowing dimension of the
    // first operand to replicated for the purpose of merging with the second
    // operand.
    std::shared_ptr<Array<int64_t>> lhs_tile_assignment_array =
        lhs_tile_assignment.shared_array_clone();
    std::vector<int64_t> lhs_tile_assignment_dimensions(
        lhs_tile_assignment_array->dimensions().begin(),
        lhs_tile_assignment_array->dimensions().end());
    while (lhs_tile_assignment_dimensions.size() <=
           partitioned_lhs->num_dimensions()) {
      lhs_tile_assignment_dimensions.push_back(1);
    }
    lhs_tile_assignment_array->Reshape(lhs_tile_assignment_dimensions);

    std::vector<int64_t> transpose_order(lhs_tile_assignment_dimensions.size());
    absl::c_iota(transpose_order, 0);
    transpose_order.back() = lhs_windowing_dim;
    transpose_order[lhs_windowing_dim] =
        lhs_tile_assignment_dimensions.size() - 1;
    lhs_tile_assignment_array->TransposeDimensions(transpose_order);
    TileAssignment lhs_transposed_tile_assignment =
        TileAssignment(lhs_tile_assignment_array);
    HloSharding lhs_transposed_sharding =
        HloSharding::PartialTile(lhs_transposed_tile_assignment);

    // Pad the tile assignment of the second dot operand for the purpose of
    // merging the sharding with the first operand.
    std::shared_ptr<Array<int64_t>> rhs_tile_assignment_array =
        rhs_sharding.tile_assignment().shared_array_clone();
    std::vector<int64_t> rhs_tile_assignment_dimensions(
        rhs_tile_assignment_array->dimensions().begin(),
        rhs_tile_assignment_array->dimensions().end());
    while (rhs_tile_assignment_dimensions.size() <
           lhs_transposed_tile_assignment.num_dimensions()) {
      rhs_tile_assignment_dimensions.insert(
          rhs_tile_assignment_dimensions.begin(), 1);
    }
    rhs_tile_assignment_array->Reshape(rhs_tile_assignment_dimensions);
    TileAssignment rhs_padded_tile_assignment =
        TileAssignment(rhs_tile_assignment_array);
    HloSharding rhs_padded_sharding =
        HloSharding::PartialTile(rhs_padded_tile_assignment);

    bool merged = hlo_sharding_util::MergeShardingIfCompatible(
        lhs_transposed_sharding, &rhs_padded_sharding);
    if (merged && rhs_padded_sharding == output_sharding) {
      return WindowedEinsumConfig{
          /*windowed_op=*/WindowedEinsumOperand::LHS,
          /*windowed_at_contracting_dims*/ false,
          /*windowed_at_batch_dims=*/false,
          /*operands_sharded_at_contracting_dims=*/false,
          /*is_ag_einsum=*/true,
          /*windowing_dims=*/{lhs_windowing_dim}};
    }
  }

  return std::nullopt;
}

std::shared_ptr<CollectiveDeviceListBase> GetLoopReplicaGroups(
    HloInstruction* while_loop) {
  std::vector<ReplicaGroup> groups;
  for (auto inst : while_loop->while_body()->instructions()) {
    if (inst->opcode() == HloOpcode::kCollectivePermute) {
      std::vector<std::pair<int64_t, int64_t>> st_pairs =
          inst->source_target_pairs();
      std::vector<int64_t> source_index(st_pairs.size());
      for (int64_t i = 0; i < st_pairs.size(); ++i) {
        source_index[st_pairs[i].first] = i;
      }

      absl::flat_hash_set<int64_t> visited;
      for (const std::pair<int64_t, int64_t>& pair : st_pairs) {
        if (visited.contains(pair.first)) {
          continue;
        }
        std::vector<int64_t> replica_group;
        int64_t source = pair.first;
        int64_t target = pair.second;
        replica_group.push_back(source);
        replica_group.push_back(target);
        visited.insert(source);
        visited.insert(target);
        while (target != source) {
          target = st_pairs[source_index[target]].second;
          if (target != source) {
            replica_group.push_back(target);
            visited.insert(target);
          }
        }
        absl::c_sort(replica_group);
        groups.emplace_back();
        for (auto id : replica_group) {
          groups.back().add_replica_ids(id);
        }
      }

      VLOG(3) << "while loop: " << while_loop->name()
              << ", replica groups: " << ReplicaGroupsToString(groups);
      break;
    }
  }
  return std::make_shared<CollectiveDeviceList>(groups);
}

// Try to emit windowed DotGeneral when one operand is partitioned in the same
// way as the output along non-contracting dimensions, but the other operand
// is tiled in other dimensions. Or both operands are partitioned in the same
// way along contracting dimensions, but the output is partitioned along
// non-contracting dimensions.
template <typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> EmitWindowedDotGeneral(
    PartitionedHlo lhs, PartitionedHlo rhs, const Shape& output_base_shape,
    const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    int64_t loop_partitions, const CreateShardedFunctor& create_sharded_dot,
    const Window& conv_window, HloModule* module, HloInstruction* original_hlo,
    SpmdPartitionerOptions options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    const WindowedEinsumConfig& einsum_config,
    DotDimensionIndexMapping indices_map,
    std::optional<HloSharding> lhs_sharding_transposed_to_match_output,
    std::optional<HloSharding> rhs_sharding_transposed_to_match_output,
    std::optional<HloSharding> rhs_sharding_transposed_to_match_lhs,
    std::optional<HloSharding> lhs_sharding_transposed_to_match_rhs,
    std::optional<HloSharding> output_sharding_transposed_to_match_rhs,
    std::optional<HloSharding> output_sharding_transposed_to_match_lhs) {
  CHECK(!einsum_config.windowed_at_batch_dims ||
        !einsum_config.windowed_at_contracting_dims);
  CHECK_EQ(num_partitions % loop_partitions, 0);
  // Bidirectional windowed einsum builds raw dot/convolve ops instead of
  // returning create_sharded_dot, so disable it when a custom creator is set.
  if (create_sharded_dot.HasCustomCreateSharded()) {
    options.bidirectional_windowed_einsum = false;
  }
  const bool windowed_at_batch_dims = einsum_config.windowed_at_batch_dims;
  const bool windowed_at_contracting_dims =
      einsum_config.windowed_at_contracting_dims;
  const bool operands_sharded_at_contracting_dims =
      einsum_config.operands_sharded_at_contracting_dims;
  auto unpadded_result_buffer_shape =
      MakePartitionedShape(output_base_shape, output_sharding);
  auto padded_result_buffer_shape = unpadded_result_buffer_shape;
  const bool windowed_op_is_lhs =
      einsum_config.windowed_op == WindowedEinsumOperand::LHS;
  // For windowing at batch/non-contracting dims, we produce the result one
  // partition at a time, so we need to pad the shape in case of uneven
  // partitioning in order to make dynamic-update-slice in-bound.
  if (!windowed_at_contracting_dims && !operands_sharded_at_contracting_dims) {
    padded_result_buffer_shape = GetPaddedShapeForUnevenPartitioning(
        padded_result_buffer_shape,
        windowed_op_is_lhs ? *lhs_sharding_transposed_to_match_output
                           : *rhs_sharding_transposed_to_match_output);
  }
  // Mask the padding area of the windowed operand with zero if there is
  // uneven partitioning.
  if (windowed_at_contracting_dims) {
    auto& to_mask = windowed_op_is_lhs ? lhs : rhs;
    to_mask = to_mask.PadWithZero();
  }
  if (operands_sharded_at_contracting_dims) {
    lhs = lhs.PadWithZero();
    rhs = rhs.PadWithZero();
  }

  // Check if contracting dimension sharding requires lhs/rhs resharding due to
  // differing dimension shard counts or device order.
  if (operands_sharded_at_contracting_dims &&
      rhs_sharding_transposed_to_match_lhs.has_value() &&
      lhs_sharding_transposed_to_match_rhs.has_value() &&
      lhs.sharding() != *rhs_sharding_transposed_to_match_lhs) {
    if (ShapeSizeInBytes(lhs.hlo()->shape()) <
        ShapeSizeInBytes(rhs.hlo()->shape())) {
      lhs = lhs.Reshard(*rhs_sharding_transposed_to_match_lhs).PadWithZero();
    } else {
      rhs = rhs.Reshard(*lhs_sharding_transposed_to_match_rhs).PadWithZero();
    }
  }

  // Get slice sharding, sharding dim, and lhs/rhs concat dim.
  const HloSharding* slice_sharding;
  if (operands_sharded_at_contracting_dims) {
    slice_sharding = windowed_op_is_lhs
                         ? &*output_sharding_transposed_to_match_rhs
                         : &*output_sharding_transposed_to_match_lhs;
  } else if (windowed_at_contracting_dims || windowed_at_batch_dims) {
    slice_sharding = windowed_op_is_lhs
                         ? &*lhs_sharding_transposed_to_match_rhs
                         : &*rhs_sharding_transposed_to_match_lhs;
  } else {
    slice_sharding = windowed_op_is_lhs
                         ? &*lhs_sharding_transposed_to_match_output
                         : &*rhs_sharding_transposed_to_match_output;
  }
  CHECK_EQ(Product(slice_sharding->dimensions()), num_partitions);
  int64_t slice_sharding_dim = -1;
  for (int64_t i = 0; i < slice_sharding->num_dimensions(); ++i) {
    if (slice_sharding->dimension(i) > 1) {
      slice_sharding_dim = i;
      break;
    }
  }
  int64_t lhs_concat_dim = -1;
  int64_t rhs_concat_dim = -1;
  if (operands_sharded_at_contracting_dims) {
    if (windowed_op_is_lhs) {
      rhs_concat_dim = slice_sharding_dim;
    } else {
      lhs_concat_dim = slice_sharding_dim;
    }
  } else if (windowed_at_contracting_dims || windowed_at_batch_dims) {
    lhs_concat_dim = windowed_op_is_lhs
                         ? indices_map.rhs_to_lhs_indices[slice_sharding_dim]
                         : slice_sharding_dim;
    rhs_concat_dim = windowed_op_is_lhs
                         ? slice_sharding_dim
                         : indices_map.lhs_to_rhs_indices[slice_sharding_dim];
  } else {
    if (windowed_op_is_lhs) {
      lhs_concat_dim = indices_map.output_to_lhs_indices[slice_sharding_dim];
    } else {
      rhs_concat_dim = indices_map.output_to_rhs_indices[slice_sharding_dim];
    }
  }

  auto lhs_hlo = lhs.hlo();
  auto rhs_hlo = rhs.hlo();
  // Reshape lhs and rhs before the loop for bidirectional communication case.
  if (options.bidirectional_windowed_einsum && num_partitions % 4 == 0) {
    if (lhs_concat_dim != -1 && windowed_op_is_lhs &&
        !operands_sharded_at_contracting_dims) {
      std::vector<int64_t> reshaped_dims(lhs_hlo->shape().dimensions().begin(),
                                         lhs_hlo->shape().dimensions().end());
      reshaped_dims.insert(reshaped_dims.begin() + lhs_concat_dim, 1);
      lhs_hlo = b->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(lhs_hlo->shape().element_type(), reshaped_dims),
          lhs_hlo));
    }
    if (rhs_concat_dim != -1 && !windowed_op_is_lhs &&
        !operands_sharded_at_contracting_dims) {
      std::vector<int64_t> reshaped_dims(rhs_hlo->shape().dimensions().begin(),
                                         rhs_hlo->shape().dimensions().end());
      reshaped_dims.insert(reshaped_dims.begin() + rhs_concat_dim, 1);
      rhs_hlo = b->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(rhs_hlo->shape().element_type(), reshaped_dims),
          rhs_hlo));
    }
  }

  auto result_buffer = CreateZero(padded_result_buffer_shape, b);
  auto extra_buffer =
      (!(options.bidirectional_windowed_einsum && num_partitions % 4 == 0) ||
       operands_sharded_at_contracting_dims)
          ? CreateZero(padded_result_buffer_shape, b)
      : windowed_op_is_lhs ? lhs_hlo
                           : rhs_hlo;

  if (options.bidirectional_windowed_einsum && num_partitions % 4 == 0 &&
      !operands_sharded_at_contracting_dims) {
    std::vector<std::pair<int64_t, int64_t>> pre_sd_pairs(num_partitions);
    for (int64_t source = 0; source < num_partitions; ++source) {
      // 0 -> 1, 1 -> 2, 2 -> 3, ...
      pre_sd_pairs[source] = {source, (source + 1) % num_partitions};
    }
    extra_buffer = lhs.state().collective_ops_creator.create_collective_permute(
        b, extra_buffer, pre_sd_pairs, (*lhs.state().next_channel_id)++);
  }

  auto iteration = b->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<uint32_t>(0)));

  // Create a while loop that computes one window per iteration. During each
  // iteration, each partition sends its input window to its neighbor using
  // collective-permute for the next iteration.
  std::string body_name = "windowed_dot_general_body";
  body_name += (einsum_config.is_ag_einsum) ? "_ag" : "_rs";
  SpmdBuilder body_b(body_name, original_hlo);

  // Generate partial results used by bidirectional algorithm.
  auto get_partial_bid_results =
      [&](HloInstruction* l, HloInstruction* r, HloInstruction* o,
          HloInstruction* extra_inout, HloInstruction* cw_cp_output,
          HloInstruction* i) -> absl::StatusOr<std::vector<HloInstruction*>> {
    auto partition_id =
        lhs.state().collective_ops_creator.create_partition_id(&body_b);
    auto partition_count = body_b.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR0<uint32_t>(num_partitions)));
    auto ccw_data_partition_id =
        body_b.AddInstruction(HloInstruction::CreateBinary(
            i->shape(), HloOpcode::kAdd, i, partition_id));
    auto cw_data_partition_id =
        body_b.AddInstruction(HloInstruction::CreateBinary(
            i->shape(), HloOpcode::kAdd, partition_count, partition_id));
    if (operands_sharded_at_contracting_dims) {
      ccw_data_partition_id =
          body_b.AddInstruction(HloInstruction::CreateBinary(
              i->shape(), HloOpcode::kAdd, ccw_data_partition_id,
              body_b.AddInstruction(HloInstruction::CreateConstant(
                  LiteralUtil::CreateR0<uint32_t>(num_partitions / 2 + 1)))));
      cw_data_partition_id = body_b.AddInstruction(HloInstruction::CreateBinary(
          i->shape(), HloOpcode::kSubtract, cw_data_partition_id,
          body_b.AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0<uint32_t>(num_partitions / 2)))));
    } else {
      cw_data_partition_id = body_b.AddInstruction(HloInstruction::CreateBinary(
          i->shape(), HloOpcode::kSubtract, cw_data_partition_id,
          CreateOne(cw_data_partition_id->shape(), &body_b)));
    }
    ccw_data_partition_id = body_b.AddInstruction(
        HloInstruction::CreateBinary(i->shape(), HloOpcode::kRemainder,
                                     ccw_data_partition_id, partition_count));
    cw_data_partition_id = body_b.AddInstruction(HloInstruction::CreateBinary(
        i->shape(), HloOpcode::kSubtract, cw_data_partition_id, i));
    cw_data_partition_id = body_b.AddInstruction(
        HloInstruction::CreateBinary(i->shape(), HloOpcode::kRemainder,
                                     cw_data_partition_id, partition_count));

    DotDimensionNumbers new_ddnums;
    if (original_hlo->opcode() == HloOpcode::kDot) {
      new_ddnums = original_hlo->dot_dimension_numbers();
    }

    auto dot_lhs = l;
    auto dot_rhs = r;
    auto original_dot_lhs = l;
    auto original_dot_rhs = r;
    // Recover original lhs and rhs, will not be used in real computation.
    if (lhs_concat_dim != -1 && windowed_op_is_lhs) {
      std::vector<int64_t> reshaped_dims(
          original_dot_lhs->shape().dimensions().begin(),
          original_dot_lhs->shape().dimensions().end());
      reshaped_dims.erase(reshaped_dims.begin() + lhs_concat_dim);
      original_dot_lhs = body_b.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(original_dot_lhs->shape().element_type(),
                               reshaped_dims),
          original_dot_lhs));
    }
    if (rhs_concat_dim != -1 && !windowed_op_is_lhs) {
      std::vector<int64_t> reshaped_dims(
          original_dot_rhs->shape().dimensions().begin(),
          original_dot_rhs->shape().dimensions().end());
      reshaped_dims.erase(reshaped_dims.begin() + rhs_concat_dim);
      original_dot_rhs = body_b.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(original_dot_rhs->shape().element_type(),
                               reshaped_dims),
          original_dot_rhs));
    }

    if (windowed_at_contracting_dims || windowed_at_batch_dims ||
        operands_sharded_at_contracting_dims) {
      // Slice the matching operand according to the partitioned dimensions
      // on the windowed operand or the output.
      auto slice_operand = !windowed_op_is_lhs ? l : r;

      // Pad the sharding dim first (then the concat dim) for correctness.
      auto sharding_dim_size =
          slice_operand->shape().dimensions(slice_sharding_dim);
      if (sharding_dim_size % num_partitions != 0) {
        slice_operand = PadBaseShapeBeforeUnevenTiledSharding(
            slice_operand, *slice_sharding, &body_b);
      }

      // We do this by treating the matching operand as replicated, and
      // resharding it to match the windowed operand or the output.
      auto gen_slice = [&](HloInstruction* data_partition_id,
                           bool ccw) -> HloInstruction* {
        std::vector<int64_t> new_dims;
        const int64_t dimensions_size =
            slice_operand->shape().dimensions().size();
        new_dims.reserve(dimensions_size + 1);
        for (int64_t i = 0; i < dimensions_size; ++i) {
          if (i == slice_sharding_dim) {
            new_dims.push_back(1);
          }
          new_dims.push_back(slice_operand->shape().dimensions(i));
        }
        auto reshaped_slice_operand =
            body_b.AddInstruction(HloInstruction::CreateReshape(
                ShapeUtil::MakeShape(slice_operand->shape().element_type(),
                                     new_dims),
                slice_operand));
        auto pad_value = body_b.AddInstruction(HloInstruction::CreateConstant(
            ShapeUtil::ElementIsFloating(reshaped_slice_operand->shape())
                ? LiteralUtil::MinValue(
                      reshaped_slice_operand->shape().element_type())
                : LiteralUtil::Zero(
                      reshaped_slice_operand->shape().element_type())));

        std::vector<int64_t> padding(
            reshaped_slice_operand->shape().dimensions().size());
        auto padded_slice_operand = reshaped_slice_operand;
        auto padded_shape = padded_slice_operand->shape();
        int64_t padding_dim = slice_sharding_dim;
        padded_shape.set_dimensions(padding_dim, 2);
        if (ccw) {
          // ccw pad high
          PaddingConfig ccw_pad_config =
              window_util::MakeSymmetricPadding(padding);
          ccw_pad_config.mutable_dimensions(padding_dim)
              ->set_edge_padding_low(0);
          ccw_pad_config.mutable_dimensions(padding_dim)
              ->set_edge_padding_high(1);
          padded_slice_operand = body_b.AddInstruction(
              HloInstruction::CreatePad(padded_shape, padded_slice_operand,
                                        pad_value, ccw_pad_config));
        } else {
          // cw pad low
          PaddingConfig cw_pad_config =
              window_util::MakeSymmetricPadding(padding);
          cw_pad_config.mutable_dimensions(padding_dim)
              ->set_edge_padding_low(1);
          cw_pad_config.mutable_dimensions(padding_dim)
              ->set_edge_padding_high(0);
          padded_slice_operand = body_b.AddInstruction(
              HloInstruction::CreatePad(padded_shape, padded_slice_operand,
                                        pad_value, cw_pad_config));
        }

        padded_slice_operand->set_sharding(HloSharding::Replicate());
        auto state = lhs.state();
        state.b = &body_b;
        state.partition_id = data_partition_id;
        state.reshard_cache->per_hlo_cache.erase(padded_slice_operand);
        auto padded_slice_sharding = hlo_sharding_util::ReshapeSharding(
            slice_operand->shape(), reshaped_slice_operand->shape(),
            *slice_sharding);
        auto padded_slice = PartitionedHlo(padded_slice_operand,
                                           padded_slice_operand->shape(), state)
                                .Reshard(*padded_slice_sharding)
                                .hlo();
        padded_slice_operand->clear_sharding();
        return padded_slice;
      };

      auto ccw_slice = gen_slice(ccw_data_partition_id, true);
      auto cw_slice = gen_slice(cw_data_partition_id, false);
      auto slice = body_b.AddInstruction(HloInstruction::CreateBinary(
          ccw_slice->shape(),
          ShapeUtil::ElementIsFloating(ccw_slice->shape()) ? HloOpcode::kMaximum
                                                           : HloOpcode::kAdd,
          ccw_slice, cw_slice));
      // Reshape. The reshaped slice will not be used to produce the final
      // result, but used as a hint for the shape inference.
      std::vector<int64_t> reshaped_slice_dims;
      const int64_t dim_size = slice->shape().dimensions().size();
      reshaped_slice_dims.reserve(dim_size);
      for (int64_t i = 0; i < dim_size; ++i) {
        auto dim_size = slice->shape().dimensions(i);
        if (i == (slice_sharding_dim + 1)) {
          reshaped_slice_dims.push_back(dim_size * 2);
        } else if (i != slice_sharding_dim) {
          reshaped_slice_dims.push_back(dim_size);
        }
      }
      auto reshaped_slice = body_b.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(slice->shape().element_type(),
                               reshaped_slice_dims),
          slice));

      if (!windowed_op_is_lhs) {
        dot_lhs = slice;
        original_dot_lhs = reshaped_slice;
        if (original_hlo->opcode() == HloOpcode::kDot) {
          UpdateDDNums(&new_ddnums, slice_sharding_dim, true);
        }
      } else {
        dot_rhs = slice;
        original_dot_rhs = reshaped_slice;
        if (original_hlo->opcode() == HloOpcode::kDot) {
          UpdateDDNums(&new_ddnums, slice_sharding_dim, false);
        }
      }
    }

    auto ccw_dot_lhs = l;
    auto ccw_dot_rhs = r;
    auto cw_dot_lhs = windowed_op_is_lhs ? extra_inout : l;
    auto cw_dot_rhs = windowed_op_is_lhs ? r : extra_inout;
    if (lhs_concat_dim != -1 && windowed_op_is_lhs) {
      // Concat
      auto lhs_concat_shape = ccw_dot_lhs->shape();
      lhs_concat_shape.set_dimensions(lhs_concat_dim, 2);
      dot_lhs = body_b.AddInstruction(HloInstruction::CreateConcatenate(
          lhs_concat_shape, {ccw_dot_lhs, cw_dot_lhs}, lhs_concat_dim));

      std::vector<int64_t> reshaped_dims(
          ccw_dot_lhs->shape().dimensions().begin(),
          ccw_dot_lhs->shape().dimensions().end());
      reshaped_dims.erase(reshaped_dims.begin() + lhs_concat_dim);
      reshaped_dims[lhs_concat_dim] *= 2;
      original_dot_lhs = body_b.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(dot_lhs->shape().element_type(), reshaped_dims),
          dot_lhs));

      if (original_hlo->opcode() == HloOpcode::kDot) {
        UpdateDDNums(&new_ddnums, lhs_concat_dim, true);
      }
    }
    if (rhs_concat_dim != -1 && !windowed_op_is_lhs) {
      // Concat
      auto rhs_concat_shape = ccw_dot_rhs->shape();
      rhs_concat_shape.set_dimensions(rhs_concat_dim, 2);
      dot_rhs = body_b.AddInstruction(HloInstruction::CreateConcatenate(
          rhs_concat_shape, {ccw_dot_rhs, cw_dot_rhs}, rhs_concat_dim));

      std::vector<int64_t> reshaped_dims(
          ccw_dot_rhs->shape().dimensions().begin(),
          ccw_dot_rhs->shape().dimensions().end());
      reshaped_dims.erase(reshaped_dims.begin() + rhs_concat_dim);
      reshaped_dims[rhs_concat_dim] *= 2;
      original_dot_rhs = body_b.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(dot_rhs->shape().element_type(), reshaped_dims),
          dot_rhs));

      if (original_hlo->opcode() == HloOpcode::kDot) {
        UpdateDDNums(&new_ddnums, rhs_concat_dim, false);
      }
    }

    // The generated original dot will not be used.
    ABSL_ASSIGN_OR_RETURN(
        auto original_dot,
        create_sharded_dot(
            PartitionedHlo(original_dot_lhs, lhs.base_shape(), lhs.state()),
            PartitionedHlo(original_dot_rhs, rhs.base_shape(), rhs.state()),
            &body_b, conv_window));
    VLOG(2) << original_dot->ToString();

    // Generate the correct shape of the new dot/conv.
    auto original_sharded_dot_shape = original_dot->shape();
    auto new_dot_shape = original_sharded_dot_shape;
    std::vector<int64_t> new_dims(new_dot_shape.dimensions().begin(),
                                  new_dot_shape.dimensions().end());
    if (!windowed_at_contracting_dims) {
      auto slice_dim = lhs_concat_dim != -1
                           ? indices_map.lhs_to_output_indices[lhs_concat_dim]
                           : indices_map.rhs_to_output_indices[rhs_concat_dim];
      new_dims[slice_dim] /= 2;
      new_dims.insert(new_dims.begin() + slice_dim, 2);
    } else if (original_hlo->opcode() != HloOpcode::kDot) {
      new_dims.push_back(1);
    }
    new_dot_shape =
        ShapeUtil::MakeShape(original_hlo->shape().element_type(), new_dims);

    HloInstruction* dot;
    if (original_hlo->opcode() == HloOpcode::kDot) {
      dot = body_b.AddInstruction(
          HloInstruction::CreateDot(new_dot_shape, dot_lhs, dot_rhs, new_ddnums,
                                    original_hlo->precision_config()));
    } else {
      if (!windowed_at_contracting_dims && !windowed_at_batch_dims) {
        if (lhs_concat_dim != -1) {
          std::vector<int64_t> new_dims(dot_rhs->shape().dimensions().begin(),
                                        dot_rhs->shape().dimensions().end());
          new_dims.push_back(1);
          dot_rhs = body_b.AddInstruction(HloInstruction::CreateReshape(
              ShapeUtil::MakeShape(dot_rhs->shape().element_type(), new_dims),
              dot_rhs));
        }
        if (rhs_concat_dim != -1) {
          std::vector<int64_t> new_dims(dot_lhs->shape().dimensions().begin(),
                                        dot_lhs->shape().dimensions().end());
          new_dims.push_back(1);
          dot_lhs = body_b.AddInstruction(HloInstruction::CreateReshape(
              ShapeUtil::MakeShape(dot_lhs->shape().element_type(), new_dims),
              dot_lhs));
        }
      }

      dot = body_b.AddInstruction(HloInstruction::CreateConvolve(
          new_dot_shape, {dot_lhs, dot_rhs},
          original_dot->feature_group_count(),
          original_dot->batch_group_count(),
          GenNewWindow(original_dot, dot_lhs, dot_rhs, lhs_concat_dim,
                       rhs_concat_dim, windowed_at_contracting_dims,
                       windowed_at_batch_dims),
          GenNewConvDNums(original_dot, dot_lhs, dot_rhs, lhs_concat_dim,
                          rhs_concat_dim, windowed_at_contracting_dims,
                          windowed_at_batch_dims,
                          indices_map.lhs_to_output_indices,
                          indices_map.rhs_to_output_indices, new_dot_shape),
          original_dot->precision_config()));
    }
    VLOG(2) << dot->ToString();

    if (windowed_at_contracting_dims) {
      if (original_hlo->opcode() != HloOpcode::kDot) {
        // Reshape to the original sharded dot shape.
        dot = body_b.AddInstruction(
            HloInstruction::CreateReshape(original_sharded_dot_shape, dot));
      }

      // Accumulate the partial output to the result buffer.
      o = body_b.AddInstruction(
          HloInstruction::CreateBinary(o->shape(), HloOpcode::kAdd, o, dot));
    } else {
      // The windowing operand is partitioned along batch/non-contracting
      // dimensions, so we need a dynamic-update-slice to save the partial
      // output in the result buffer.
      auto slice_shape = dot->shape();
      auto slice_dim = lhs_concat_dim != -1
                           ? indices_map.lhs_to_output_indices[lhs_concat_dim]
                           : indices_map.rhs_to_output_indices[rhs_concat_dim];
      slice_shape.set_dimensions(slice_dim, 1);
      std::vector<int64_t> ccw_start_indices(dot->shape().dimensions().size(),
                                             0);
      std::vector<int64_t> cw_start_indices(dot->shape().dimensions().size(),
                                            0);
      cw_start_indices[slice_dim] = 1;
      auto ccw_dot = body_b.AddInstruction(HloInstruction::CreateSlice(
          slice_shape, dot, ccw_start_indices, slice_shape.dimensions(),
          std::vector<int64_t>(dot->shape().dimensions().size(), 1)));
      auto cw_dot = body_b.AddInstruction(HloInstruction::CreateSlice(
          slice_shape, dot, cw_start_indices, dot->shape().dimensions(),
          std::vector<int64_t>(dot->shape().dimensions().size(), 1)));

      std::vector<int64_t> reshaped_dims(
          original_sharded_dot_shape.dimensions().begin(),
          original_sharded_dot_shape.dimensions().end());
      reshaped_dims[slice_dim] /= 2;
      ccw_dot = body_b.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(ccw_dot->shape().element_type(), reshaped_dims),
          ccw_dot));
      cw_dot = body_b.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(cw_dot->shape().element_type(), reshaped_dims),
          cw_dot));

      if (operands_sharded_at_contracting_dims) {
        // Accumulate the partial output to the result buffer.
        o = body_b.AddInstruction(HloInstruction::CreateBinary(
            o->shape(), HloOpcode::kAdd, o, ccw_dot));
        cw_cp_output = body_b.AddInstruction(HloInstruction::CreateBinary(
            o->shape(), HloOpcode::kAdd, cw_cp_output, cw_dot));
      } else {
        auto ccw_offsets = MakePartitionOffsets(
            o->shape(),
            windowed_op_is_lhs ? *lhs_sharding_transposed_to_match_output
                               : *rhs_sharding_transposed_to_match_output,
            ccw_data_partition_id, &body_b);
        auto cw_offsets = MakePartitionOffsets(
            o->shape(),
            windowed_op_is_lhs ? *lhs_sharding_transposed_to_match_output
                               : *rhs_sharding_transposed_to_match_output,
            cw_data_partition_id, &body_b);
        o = body_b.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
            o->shape(), o, ccw_dot, ccw_offsets));
        o = body_b.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
            o->shape(), o, cw_dot, cw_offsets));
      }
    }

    std::vector<HloInstruction*> partial_results;
    partial_results.push_back(o);
    partial_results.push_back(cw_cp_output);
    return partial_results;
  };

  // Generate partial result used by unidirectional algorithm.
  auto get_partial_unid_result =
      [&](HloInstruction* l, HloInstruction* r, HloInstruction* o,
          HloInstruction* i) -> absl::StatusOr<HloInstruction*> {
    auto partition_id =
        lhs.state().collective_ops_creator.create_partition_id(&body_b);
    auto data_partition_id = body_b.AddInstruction(HloInstruction::CreateBinary(
        i->shape(), HloOpcode::kAdd, i, partition_id));
    auto partition_count = body_b.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR0<uint32_t>(num_partitions)));
    data_partition_id = body_b.AddInstruction(HloInstruction::CreateBinary(
        i->shape(), HloOpcode::kRemainder, data_partition_id, partition_count));
    auto dot_lhs = l;
    auto dot_rhs = r;
    if (windowed_at_contracting_dims || windowed_at_batch_dims ||
        operands_sharded_at_contracting_dims) {
      // Slice the matching operand according to the partitioned dimensions on
      // the windowed operand or the output.
      auto slice_operand = !windowed_op_is_lhs ? l : r;
      // We do this by treating the matching operand as replicated, and
      // resharding it to match the windowed operand or the output.
      slice_operand->set_sharding(HloSharding::Replicate());
      auto state = lhs.state();
      state.b = &body_b;
      state.partition_id = data_partition_id;
      state.reshard_cache->per_hlo_cache.erase(slice_operand);
      auto slice = PartitionedHlo(slice_operand, slice_operand->shape(), state)
                       .Reshard(*slice_sharding)
                       .hlo();
      slice_operand->clear_sharding();
      if (!windowed_op_is_lhs) {
        dot_lhs = slice;
      } else {
        dot_rhs = slice;
      }
    }
    ABSL_ASSIGN_OR_RETURN(auto dot,
                     create_sharded_dot(
                         PartitionedHlo(dot_lhs, lhs.base_shape(), lhs.state()),
                         PartitionedHlo(dot_rhs, rhs.base_shape(), rhs.state()),
                         &body_b, conv_window));
    if (windowed_at_contracting_dims || operands_sharded_at_contracting_dims) {
      // Accumulate the partial output to the result buffer.
      o = body_b.AddInstruction(
          HloInstruction::CreateBinary(o->shape(), HloOpcode::kAdd, o, dot));
    } else {
      // The windowing operand is partitioned along batch/non-contracting
      // dimensions, so we need a dynamic-update-slice to save the partial
      // output in the result buffer.
      auto offsets = MakePartitionOffsets(
          o->shape(),
          windowed_op_is_lhs ? *lhs_sharding_transposed_to_match_output
                             : *rhs_sharding_transposed_to_match_output,
          data_partition_id, &body_b, einsum_config.windowing_dims);
      o = body_b.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
          o->shape(), o, dot, offsets));
    }
    return o;
  };

  auto param = body_b.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0,
      ShapeUtil::MakeTupleShapeWithPtrs(
          {&lhs_hlo->shape(), &rhs_hlo->shape(), &result_buffer->shape(),
           &extra_buffer->shape(), &iteration->shape()}),
      "param"));
  auto l = body_b.AddInstruction(
      HloInstruction::CreateGetTupleElement(lhs_hlo->shape(), param, 0));
  auto r = body_b.AddInstruction(
      HloInstruction::CreateGetTupleElement(rhs_hlo->shape(), param, 1));
  auto o = body_b.AddInstruction(
      HloInstruction::CreateGetTupleElement(result_buffer->shape(), param, 2));
  auto extra_inout = body_b.AddInstruction(
      HloInstruction::CreateGetTupleElement(extra_buffer->shape(), param, 3));
  auto i = body_b.AddInstruction(
      HloInstruction::CreateGetTupleElement(iteration->shape(), param, 4));

  // The bidirectional collective permute implementation has loop unrolling
  // of degree 2, so num_partitions is required to be a multiple of 4.
  if (options.bidirectional_windowed_einsum && num_partitions % 4 == 0 &&
      num_partitions == loop_partitions) {
    std::vector<std::pair<int64_t, int64_t>> ccw_sd_pairs(num_partitions);
    for (int64_t source = 0; source < num_partitions; ++source) {
      // 0 -> n-1, 1 -> 0, 2 -> 1, ...
      ccw_sd_pairs[source] = {source,
                              (source - 1 + num_partitions) % num_partitions};
    }
    std::vector<std::pair<int64_t, int64_t>> cw_sd_pairs(num_partitions);
    for (int64_t source = 0; source < num_partitions; ++source) {
      // 0 -> 1, 1 -> 2, 2 -> 3, ...
      cw_sd_pairs[source] = {source, (source + 1) % num_partitions};
    }

    // Even number iteration.
    auto next_l = l;
    auto next_r = r;
    auto ccw_cp_input = operands_sharded_at_contracting_dims ? o
                        : windowed_op_is_lhs                 ? l
                                                             : r;
    auto ccw_cp_output =
        lhs.state().collective_ops_creator.create_collective_permute(
            &body_b, ccw_cp_input, ccw_sd_pairs,
            (*lhs.state().next_channel_id)++);
    if (operands_sharded_at_contracting_dims) {
      o = ccw_cp_output;
    } else if (windowed_op_is_lhs) {
      next_l = ccw_cp_output;
    } else {
      next_r = ccw_cp_output;
    }
    auto cw_cp_input = extra_inout;
    auto cw_cp_output =
        lhs.state().collective_ops_creator.create_collective_permute(
            &body_b, cw_cp_input, cw_sd_pairs,
            (*lhs.state().next_channel_id)++);

    ABSL_ASSIGN_OR_RETURN(auto outputs, get_partial_bid_results(l, r, o, extra_inout,
                                                           cw_cp_output, i));
    o = outputs[0];
    cw_cp_output = outputs[1];

    // ++i
    i = body_b.AddInstruction(HloInstruction::CreateBinary(
        i->shape(), HloOpcode::kAdd, i, CreateOne(i->shape(), &body_b)));

    // Odd number iteration.
    auto second_next_l = next_l;
    auto second_next_r = next_r;
    ccw_cp_input = operands_sharded_at_contracting_dims ? o
                   : windowed_op_is_lhs                 ? next_l
                                                        : next_r;
    ccw_cp_output =
        lhs.state().collective_ops_creator.create_collective_permute(
            &body_b, ccw_cp_input, ccw_sd_pairs,
            (*lhs.state().next_channel_id)++);
    if (operands_sharded_at_contracting_dims) {
      o = ccw_cp_output;
    } else if (windowed_op_is_lhs) {
      second_next_l = ccw_cp_output;
    } else {
      second_next_r = ccw_cp_output;
    }
    auto next_cw_cp_input = cw_cp_output;
    auto next_cw_cp_output =
        lhs.state().collective_ops_creator.create_collective_permute(
            &body_b, next_cw_cp_input, cw_sd_pairs,
            (*lhs.state().next_channel_id)++);

    ABSL_ASSIGN_OR_RETURN(outputs,
                     get_partial_bid_results(next_l, next_r, o, cw_cp_output,
                                             next_cw_cp_output, i));
    o = outputs[0];
    next_cw_cp_output = outputs[1];

    // ++i
    i = body_b.AddInstruction(HloInstruction::CreateBinary(
        i->shape(), HloOpcode::kAdd, i, CreateOne(i->shape(), &body_b)));

    body_b.AddInstruction(HloInstruction::CreateTuple(
        {second_next_l, second_next_r, o, next_cw_cp_output, i}));

  } else if (options.unroll_windowed_einsum && num_partitions % 2 == 0 &&
             num_partitions == loop_partitions) {
    if (operands_sharded_at_contracting_dims) {
      std::vector<std::pair<int64_t, int64_t>> output_sd_pairs(num_partitions);
      for (int64_t source = 0; source < num_partitions; ++source) {
        // 0 -> n-2, 1 -> n-1, 2 -> 0, ...
        output_sd_pairs[source] = {
            source, (source - 2 + num_partitions) % num_partitions};
      }

      o = lhs.state().collective_ops_creator.create_collective_permute(
          &body_b, o, output_sd_pairs, (*lhs.state().next_channel_id)++);

      ABSL_ASSIGN_OR_RETURN(extra_inout,
                       get_partial_unid_result(l, r, extra_inout, i));

      extra_inout =
          lhs.state().collective_ops_creator.create_collective_permute(
              &body_b, extra_inout, output_sd_pairs,
              (*lhs.state().next_channel_id)++);

      // i+2
      i = body_b.AddInstruction(HloInstruction::CreateBinary(
          i->shape(), HloOpcode::kAdd, i,
          body_b.AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0<uint32_t>(2)))));
      auto real_i = body_b.AddInstruction(HloInstruction::CreateBinary(
          i->shape(), HloOpcode::kAdd, i,
          body_b.AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0<uint32_t>(1)))));

      ABSL_ASSIGN_OR_RETURN(o, get_partial_unid_result(l, r, o, real_i));
      body_b.AddInstruction(
          HloInstruction::CreateTuple({l, r, o, extra_inout, i}));
    } else {
      std::vector<std::pair<int64_t, int64_t>> sd_pairs(num_partitions);
      for (int64_t source = 0; source < num_partitions; ++source) {
        // 0 -> n-1, 1 -> 0, 2 -> 1, ...
        sd_pairs[source] = {source,
                            (source - 1 + num_partitions) % num_partitions};
      }

      // Even number iteration.
      auto next_l = l;
      auto next_r = r;
      auto cp_input = windowed_op_is_lhs ? l : r;
      auto cp_output =
          lhs.state().collective_ops_creator.create_collective_permute(
              &body_b, cp_input, sd_pairs, (*lhs.state().next_channel_id)++);
      if (windowed_op_is_lhs) {
        next_l = cp_output;
      } else {
        next_r = cp_output;
      }
      ABSL_ASSIGN_OR_RETURN(o, get_partial_unid_result(l, r, o, i));

      // ++i
      i = body_b.AddInstruction(HloInstruction::CreateBinary(
          i->shape(), HloOpcode::kAdd, i,
          body_b.AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0<uint32_t>(1)))));

      // Odd number iteration.
      auto second_next_l = next_l;
      auto second_next_r = next_r;
      cp_input = windowed_op_is_lhs ? next_l : next_r;
      cp_output = lhs.state().collective_ops_creator.create_collective_permute(
          &body_b, cp_input, sd_pairs, (*lhs.state().next_channel_id)++);
      if (windowed_op_is_lhs) {
        second_next_l = cp_output;
      } else {
        second_next_r = cp_output;
      }
      ABSL_ASSIGN_OR_RETURN(o, get_partial_unid_result(next_l, next_r, o, i));

      // ++i
      i = body_b.AddInstruction(HloInstruction::CreateBinary(
          i->shape(), HloOpcode::kAdd, i,
          body_b.AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0<uint32_t>(1)))));

      body_b.AddInstruction(HloInstruction::CreateTuple(
          {second_next_l, second_next_r, o, extra_inout, i}));
    }
  } else {
    auto real_i = i;
    if (operands_sharded_at_contracting_dims) {
      // For reduce-scatter case, start from the data_partition_id + 1 to make
      // the data_partition_id of the final data shard in each partition the
      // same as the corresponding partition_id.
      real_i = body_b.AddInstruction(
          HloInstruction::CreateBinary(real_i->shape(), HloOpcode::kAdd, real_i,
                                       CreateOne(real_i->shape(), &body_b)));
    }
    ABSL_ASSIGN_OR_RETURN(o, get_partial_unid_result(l, r, o, real_i));

    // ++i
    i = body_b.AddInstruction(HloInstruction::CreateBinary(
        i->shape(), HloOpcode::kAdd, i,
        body_b.AddInstruction(HloInstruction::CreateConstant(
            LiteralUtil::CreateR0<uint32_t>(1)))));
    auto has_more = body_b.AddInstruction(HloInstruction::CreateCompare(
        ShapeUtil::MakeShape(PRED, {}), i,
        body_b.AddInstruction(HloInstruction::CreateConstant(
            LiteralUtil::CreateR0<uint32_t>(loop_partitions))),
        ComparisonDirection::kLt));
    // Collective-permute for the next window. We don't need it for the last
    // iteration, so we use a conditional around the collective-permute.
    HloInstruction* conditional;
    {
      SpmdBuilder cp_b("window_collective_permute", original_hlo);
      {
        auto p = cp_b.AddInstruction(HloInstruction::CreateParameter(
            0,
            operands_sharded_at_contracting_dims ? o->shape()
            : windowed_op_is_lhs                 ? l->shape()
                                                 : r->shape(),
            "window"));
        std::vector<std::pair<int64_t, int64_t>> sd_pairs(num_partitions);
        for (int64_t source = 0; source < num_partitions; ++source) {
          // There are K = loop_partitions / num_partitions groups with
          // n = loop_partitions pairs in each group of the form
          // {m, m + n - 1}, {m + 1, m}, ... {m + n - 1, m + n - 2}
          // where m = k * n with k = 0 ... K - 1 is the lowest partition index
          // of group k.
          sd_pairs[source] = {source,
                              (source + loop_partitions - 1) % loop_partitions +
                                  (source / loop_partitions) * loop_partitions};
        }
        lhs.state().collective_ops_creator.create_collective_permute(
            &cp_b, p, sd_pairs, (*lhs.state().next_channel_id)++);
      }
      SpmdBuilder ncp_b("last_iteration_noop", original_hlo);
      {
        ncp_b.AddInstruction(HloInstruction::CreateParameter(
            0,
            operands_sharded_at_contracting_dims ? o->shape()
            : windowed_op_is_lhs                 ? l->shape()
                                                 : r->shape(),
            "window"));
      }
      conditional = body_b.AddInstruction(HloInstruction::CreateConditional(
          operands_sharded_at_contracting_dims ? o->shape()
          : windowed_op_is_lhs                 ? l->shape()
                                               : r->shape(),
          has_more,
          operands_sharded_at_contracting_dims ? o
          : windowed_op_is_lhs                 ? l
                                               : r,
          module->AddEmbeddedComputation(cp_b.Build()),
          operands_sharded_at_contracting_dims ? o
          : windowed_op_is_lhs                 ? l
                                               : r,
          module->AddEmbeddedComputation(ncp_b.Build())));
    }
    if (operands_sharded_at_contracting_dims) {
      o = conditional;
    } else if (windowed_op_is_lhs) {
      l = conditional;
    } else {
      r = conditional;
    }
    body_b.AddInstruction(
        HloInstruction::CreateTuple({l, r, o, extra_inout, i}));
  }

  std::string cond_name = "windowed_dot_general_cond";
  cond_name += (einsum_config.is_ag_einsum) ? "_ag" : "_rs";
  SpmdBuilder cond_b(cond_name, original_hlo);
  auto cond_param = cond_b.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0,
      ShapeUtil::MakeTupleShapeWithPtrs(
          {&lhs_hlo->shape(), &rhs_hlo->shape(), &result_buffer->shape(),
           &extra_buffer->shape(), &iteration->shape()}),
      "param"));
  auto cond_i = cond_b.AddInstruction(
      HloInstruction::CreateGetTupleElement(iteration->shape(), cond_param, 4));
  int64_t adapted_loop_partitions =
      (options.bidirectional_windowed_einsum && loop_partitions % 4 == 0)
          ? loop_partitions / 2
          : loop_partitions;
  cond_b.AddInstruction(HloInstruction::CreateCompare(
      ShapeUtil::MakeShape(PRED, {}), cond_i,
      cond_b.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0<uint32_t>(adapted_loop_partitions))),
      ComparisonDirection::kLt));
  auto while_loop = b->AddInstruction(HloInstruction::CreateWhile(
      cond_param->shape(), module->AddEmbeddedComputation(cond_b.Build()),
      module->AddEmbeddedComputation(body_b.Build()),
      b->AddInstruction(HloInstruction::CreateTuple(
          {lhs_hlo, rhs_hlo, result_buffer, extra_buffer, iteration}))));
  windowed_dot_general_loops->push_back(
      {while_loop, windowed_op_is_lhs ? 0 : 1, windowed_at_contracting_dims,
       windowed_at_batch_dims, operands_sharded_at_contracting_dims,
       num_partitions, GetLoopReplicaGroups(while_loop)});
  auto result = b->AddInstruction(HloInstruction::CreateGetTupleElement(
      result_buffer->shape(), while_loop, 2));
  if (((options.bidirectional_windowed_einsum && num_partitions % 4 == 0) ||
       (options.unroll_windowed_einsum && num_partitions % 2 == 0)) &&
      loop_partitions == num_partitions &&
      operands_sharded_at_contracting_dims) {
    std::vector<std::pair<int64_t, int64_t>> extra_sd_pairs(num_partitions);
    for (int64_t source = 0; source < num_partitions; ++source) {
      // 0 -> 1, 1 -> 2, 2 -> 3, ...
      extra_sd_pairs[source] = {source, (source + 1) % num_partitions};
    }
    auto extra_result = b->AddInstruction(HloInstruction::CreateGetTupleElement(
        extra_buffer->shape(), while_loop, 3));
    if (options.bidirectional_windowed_einsum && num_partitions % 4 == 0) {
      extra_result =
          lhs.state().collective_ops_creator.create_collective_permute(
              b, extra_result, extra_sd_pairs,
              (*lhs.state().next_channel_id)++);
    }
    if (options.unroll_windowed_einsum && num_partitions % 2 == 0) {
      result = lhs.state().collective_ops_creator.create_collective_permute(
          b, result, extra_sd_pairs, (*lhs.state().next_channel_id)++);
    }
    result = b->AddInstruction(HloInstruction::CreateBinary(
        result->shape(), HloOpcode::kAdd, result, extra_result));
  }
  if (!ShapeUtil::Compatible(padded_result_buffer_shape,
                             unpadded_result_buffer_shape)) {
    result = b->AddInstruction(HloInstruction::CreateSlice(
        unpadded_result_buffer_shape, result,
        std::vector<int64_t>(padded_result_buffer_shape.dimensions().size(), 0),
        unpadded_result_buffer_shape.dimensions(),
        std::vector<int64_t>(padded_result_buffer_shape.dimensions().size(),
                             1)));
  }
  return result;
}

// We use a recursive approach where sets of matching dimensions are recognized
// one at a time. The base shapes and shardings can be changed during the
// recursion as we group devices together. So refer to the passed in shapes and
// shardings for inputs and output, and do not use shape inference.
template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionBaseCaseBeforePartialMatch(
    PartitionedHloMaybeMX lhs, PartitionedHloMaybeMX rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    const CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    SpmdPartitioningVisitor* visitor) {
  if (output_sharding.ReplicateOnLastTileDim()) {
    return nullptr;
  }

  const HloSharding& lhs_sharding = lhs.sharding();
  const HloSharding& rhs_sharding = rhs.sharding();
  const int64_t lhs_batch_partitions = GetPartitionsForDims(
      lhs_sharding, dims_mapping.batch_dims, DotComponent::LHS);
  const int64_t rhs_batch_partitions = GetPartitionsForDims(
      rhs_sharding, dims_mapping.batch_dims, DotComponent::RHS);
  const int64_t output_batch_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.batch_dims, DotComponent::OUTPUT);
  const int64_t lhs_contracting_partitions = GetPartitionsForDims(
      lhs_sharding, dims_mapping.contracting_dims, DotComponent::LHS);
  const int64_t rhs_contracting_partitions = GetPartitionsForDims(
      rhs_sharding, dims_mapping.contracting_dims, DotComponent::RHS);
  const int64_t lhs_non_contracting_partitions = GetPartitionsForDims(
      lhs_sharding, dims_mapping.lhs_non_contracting_dims, DotComponent::LHS);
  const int64_t rhs_non_contracting_partitions = GetPartitionsForDims(
      rhs_sharding, dims_mapping.rhs_non_contracting_dims, DotComponent::RHS);
  const int64_t output_lhs_non_contracting_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.lhs_non_contracting_dims,
      DotComponent::OUTPUT);
  const int64_t output_rhs_non_contracting_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.rhs_non_contracting_dims,
      DotComponent::OUTPUT);

  DotDimensionIndexMapping indices_map = ComputeDimensionIndexMapping(
      dims_mapping, lhs.base_shape().dimensions().size(),
      rhs.base_shape().dimensions().size(),
      output_base_shape.dimensions().size());
  auto lhs_sharding_transposed_to_match_rhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          lhs_sharding, indices_map.lhs_to_rhs_indices,
          indices_map.rhs_to_lhs_indices);
  auto rhs_sharding_transposed_to_match_lhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          rhs_sharding, indices_map.rhs_to_lhs_indices,
          indices_map.lhs_to_rhs_indices);
  auto lhs_sharding_transposed_to_match_output =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          lhs_sharding, indices_map.lhs_to_output_indices,
          indices_map.output_to_lhs_indices);
  auto rhs_sharding_transposed_to_match_output =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          rhs_sharding, indices_map.rhs_to_output_indices,
          indices_map.output_to_rhs_indices);
  auto output_sharding_transposed_to_match_lhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          output_sharding, indices_map.output_to_lhs_indices,
          indices_map.lhs_to_output_indices);
  auto output_sharding_transposed_to_match_rhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          output_sharding, indices_map.output_to_rhs_indices,
          indices_map.rhs_to_output_indices);

  // LHS and RHS are partitioned the same way and only partitioned in batch
  // dimensions.
  if (lhs_batch_partitions == rhs_batch_partitions &&
      rhs_batch_partitions == num_partitions &&
      lhs_sharding_transposed_to_match_rhs == rhs_sharding) {
    ABSL_ASSIGN_OR_RETURN(auto dot, create_sharded_dot(lhs, rhs, b, conv_window));
    dot->set_sharding(*lhs_sharding_transposed_to_match_output);
    return PartitionedHlo(dot, output_base_shape, lhs.state())
        .Reshard(output_sharding)
        .hlo();
  }

  // Try emit batch-partitioned einsum with one operand resharded. Returns
  // partitioned HLO or nullptr if the attempt fails. If
  // may_reshard_with_allreduce is false, reshard must be done using
  // all-to-all/collective-permute; otherwise this attempt fails.
  auto try_emit_output_batch_partitioned_einsum_with_reshard =
      [&](bool may_reshard_with_allreduce) -> absl::StatusOr<HloInstruction*> {
    // LHS and output are batch partitioned in the same way.
    if (lhs_batch_partitions == num_partitions &&
        output_batch_partitions == num_partitions &&
        lhs_sharding_transposed_to_match_output == output_sharding) {
      if (!may_reshard_with_allreduce &&
          !CanReshardWithCollectivePermute(
              rhs.sharding(), *lhs_sharding_transposed_to_match_rhs) &&
          !GetReshardAllToAllSourceTargetDims(
              rhs.sharding(), *lhs_sharding_transposed_to_match_rhs)) {
        return nullptr;
      }
      auto resharded_rhs = rhs.Reshard(*lhs_sharding_transposed_to_match_rhs);
      return create_sharded_dot(lhs, resharded_rhs, b, conv_window);
    }
    // RHS and output are batch partitioned in the same way.
    if (rhs_batch_partitions == num_partitions &&
        output_batch_partitions == num_partitions &&
        rhs_sharding_transposed_to_match_output == output_sharding) {
      if (!may_reshard_with_allreduce &&
          !CanReshardWithCollectivePermute(
              lhs.sharding(), *rhs_sharding_transposed_to_match_lhs) &&
          !GetReshardAllToAllSourceTargetDims(
              lhs.sharding(), *rhs_sharding_transposed_to_match_lhs)) {
        return nullptr;
      }
      auto resharded_lhs = lhs.Reshard(*rhs_sharding_transposed_to_match_lhs);
      return create_sharded_dot(resharded_lhs, rhs, b, conv_window);
    }
    return nullptr;
  };

  {
    // Try batch-parallel by resharding one operand, and not using all-reduce.
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * partitioned_dot,
        try_emit_output_batch_partitioned_einsum_with_reshard(false));
    if (partitioned_dot) {
      return partitioned_dot;
    }
  }

  // If we see a dot that shares the same operand with a windowed einsum ag loop
  // and disable_ag_rewrite_for_multiple_consumers is true. We skip rewriting
  // the current dot. We also skip any reshape operand as long as it only has
  // the lhs or rhs of the dot as the only user since reshape ops won't change
  // the functional meaning of the pattern.
  auto has_reshape_operand = [](auto& partitioned_hlo_maybe_mx) -> bool {
    return partitioned_hlo_maybe_mx.hlo()->opcode() == HloOpcode::kReshape ||
           partitioned_hlo_maybe_mx.hlo()->opcode() == HloOpcode::kBitcast ||
           partitioned_hlo_maybe_mx.hlo()->opcode() == HloOpcode::kTranspose;
  };
  bool should_skip_windowed_einsum =
      original_hlo->get_frontend_attribute(kXlaCollectiveMatmulAttr) ==
      kXlaCollectiveMatmulNone;
  if (!should_skip_windowed_einsum &&
      options.disable_ag_rewrite_for_multiple_consumers) {
    auto lhs_operand =
        has_reshape_operand(lhs) ? lhs.hlo()->operand(0) : lhs.hlo();
    auto rhs_operand =
        has_reshape_operand(rhs) ? rhs.hlo()->operand(0) : rhs.hlo();
    for (const auto& loop : *windowed_dot_general_loops) {
      if (loop.while_loop->while_body()->name().find(
              "windowed_dot_general_body_ag") == 0) {
        auto cm_lhs = loop.while_loop->operand(0)->operand(0);
        if (cm_lhs == lhs_operand || cm_lhs == rhs_operand) {
          VLOG(2) << "Skip processing: " << original_hlo->ToString();
          VLOG(2) << "It shares the same operand with "
                  << loop.while_loop->ToString()
                  << " and disable_ag_rewrite_for_multiple_consumers is set to "
                     "true.";
          should_skip_windowed_einsum = true;
        }
      }
    }
  }

  // Disable windowed einsums for block-scaled dot.
  if constexpr (std::is_same_v<PartitionedHloMaybeMX, PartitionedHlo>) {
    std::optional<WindowedEinsumConfig> e_config = std::nullopt;
    if (!should_skip_windowed_einsum) {
      e_config = GetWindowedEinsumConfiguration<CreateShardedFunctor>(
          num_partitions, output_lhs_non_contracting_partitions,
          output_rhs_non_contracting_partitions, rhs_contracting_partitions,
          rhs_non_contracting_partitions, rhs_batch_partitions,
          lhs_contracting_partitions, lhs_non_contracting_partitions,
          lhs_batch_partitions, ShapeSizeInBytes(rhs.base_shape()),
          ShapeSizeInBytes(lhs.base_shape()),
          ShapeSizeInBytes(output_base_shape), options,
          output_sharding_transposed_to_match_lhs,
          output_sharding_transposed_to_match_rhs,
          lhs_sharding_transposed_to_match_rhs,
          rhs_sharding_transposed_to_match_lhs, lhs_sharding, rhs_sharding,
          output_sharding, conv_window, dims_mapping, indices_map,
          visitor->call_graph(), options.max_windowed_einsum_iteration,
          original_hlo, &lhs, &rhs, create_sharded_dot, b, module, visitor);
    }
    if (e_config) {
      int64_t loop_partitions = 1;
      if (e_config->windowing_dims.empty()) {
        loop_partitions = num_partitions;
      } else {
        CHECK_EQ(e_config->windowed_op, WindowedEinsumOperand::LHS);
        for (int64_t dim : e_config->windowing_dims) {
          loop_partitions *= lhs_sharding.dimension(dim);
        }
      }

      return EmitWindowedDotGeneral(
          lhs, rhs, output_base_shape, output_sharding, dims_mapping,
          num_partitions, loop_partitions, create_sharded_dot, conv_window,
          module, original_hlo, options, b, windowed_dot_general_loops,
          *e_config, indices_map, lhs_sharding_transposed_to_match_output,
          rhs_sharding_transposed_to_match_output,
          rhs_sharding_transposed_to_match_lhs,
          lhs_sharding_transposed_to_match_rhs,
          output_sharding_transposed_to_match_rhs,
          output_sharding_transposed_to_match_lhs);
    }
  }

  {
    // Try batch-parallel by resharding one operand, and allowing all-reduce.
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * partitioned_dot,
        try_emit_output_batch_partitioned_einsum_with_reshard(true));
    if (partitioned_dot) {
      return partitioned_dot;
    }
  }

  // LHS and output have the same partitioned non-contracting dimensions.
  if (lhs_non_contracting_partitions == num_partitions &&
      output_lhs_non_contracting_partitions == num_partitions &&
      lhs_sharding_transposed_to_match_output == output_sharding) {
    return create_sharded_dot(lhs, rhs.Replicate(), b, conv_window);
  }

  // RHS and output have the same partitioned non-contracting dimensions.
  if (rhs_non_contracting_partitions == num_partitions &&
      output_rhs_non_contracting_partitions == num_partitions &&
      rhs_sharding_transposed_to_match_output == output_sharding) {
    return create_sharded_dot(lhs.Replicate(), rhs, b, conv_window);
  }

  return nullptr;
}

template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionBaseCaseAfterPartialMatch(
    PartitionedHloMaybeMX lhs, PartitionedHloMaybeMX rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    const CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, SpmdBuilder* b) {
  if (output_sharding.ReplicateOnLastTileDim()) {
    return nullptr;
  }

  const HloSharding& lhs_sharding = lhs.sharding();
  const HloSharding& rhs_sharding = rhs.sharding();
  const int64_t output_batch_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.batch_dims, DotComponent::OUTPUT);
  const int64_t lhs_contracting_partitions = GetPartitionsForDims(
      lhs_sharding, dims_mapping.contracting_dims, DotComponent::LHS);
  const int64_t rhs_contracting_partitions = GetPartitionsForDims(
      rhs_sharding, dims_mapping.contracting_dims, DotComponent::RHS);
  const int64_t output_lhs_non_contracting_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.lhs_non_contracting_dims,
      DotComponent::OUTPUT);
  const int64_t output_rhs_non_contracting_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.rhs_non_contracting_dims,
      DotComponent::OUTPUT);

  DotDimensionIndexMapping indices_map = ComputeDimensionIndexMapping(
      dims_mapping, lhs.base_shape().dimensions().size(),
      rhs.base_shape().dimensions().size(),
      output_base_shape.dimensions().size());
  auto lhs_sharding_transposed_to_match_rhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          lhs_sharding, indices_map.lhs_to_rhs_indices,
          indices_map.rhs_to_lhs_indices);
  auto rhs_sharding_transposed_to_match_lhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          rhs_sharding, indices_map.rhs_to_lhs_indices,
          indices_map.lhs_to_rhs_indices);
  auto output_sharding_transposed_to_match_lhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          output_sharding, indices_map.output_to_lhs_indices,
          indices_map.lhs_to_output_indices);
  auto output_sharding_transposed_to_match_rhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          output_sharding, indices_map.output_to_rhs_indices,
          indices_map.rhs_to_output_indices);

  // Output is batch partitioned.
  if (output_batch_partitions == num_partitions) {
    auto resharded_lhs = lhs.Reshard(*output_sharding_transposed_to_match_lhs);
    auto resharded_rhs = rhs.Reshard(*output_sharding_transposed_to_match_rhs);
    return create_sharded_dot(resharded_lhs, resharded_rhs, b, conv_window);
  }
  // Output is partitioned along LHS non-contracting dimensions.
  if (output_lhs_non_contracting_partitions == num_partitions) {
    auto resharded_lhs = lhs.Reshard(*output_sharding_transposed_to_match_lhs);
    auto replicated_rhs = rhs.Replicate();
    return create_sharded_dot(resharded_lhs, replicated_rhs, b, conv_window);
  }
  // Output is partitioned along RHS non-contracting dimensions.
  if (output_rhs_non_contracting_partitions == num_partitions) {
    auto replicated_lhs = lhs.Replicate();
    auto resharded_rhs = rhs.Reshard(*output_sharding_transposed_to_match_rhs);
    return create_sharded_dot(replicated_lhs, resharded_rhs, b, conv_window);
  }

  if (!output_sharding.IsReplicated()) {
    return nullptr;
  }

  // When the output is replicated and one of the operands is fully partitioned
  // along contracting dimensions, align the other operand to be partitioned
  // along the contracting dimensions.

  // If LHS and output are replicated, we compare the cost of all-gather on RHS
  // vs all-reduce on the output.
  const bool rhs_contracting_fully_partitioned =
      (rhs_contracting_partitions == num_partitions) &&
      lhs.sharding().IsReplicated() &&
      ShapeUtil::ElementsIn(rhs.base_shape()) >
          ShapeUtil::ElementsIn(output_base_shape);
  const bool lhs_contracting_fully_partitioned =
      (lhs_contracting_partitions == num_partitions) &&
      rhs.sharding().IsReplicated() &&
      ShapeUtil::ElementsIn(lhs.base_shape()) >
          ShapeUtil::ElementsIn(output_base_shape);

  if (rhs_contracting_fully_partitioned) {
    lhs = lhs.Reshard(*rhs_sharding_transposed_to_match_lhs);
  } else if (lhs_contracting_fully_partitioned) {
    rhs = rhs.Reshard(*lhs_sharding_transposed_to_match_rhs);
  } else {
    return nullptr;
  }

  lhs = lhs.PadWithZero();
  rhs = rhs.PadWithZero();

  ABSL_ASSIGN_OR_RETURN(auto dot, create_sharded_dot(lhs, rhs, b, conv_window));

  std::vector<int64_t> lhs_contracting_dims;
  lhs_contracting_dims.reserve(dims_mapping.contracting_dims.size());
  for (const auto& cd : dims_mapping.contracting_dims) {
    lhs_contracting_dims.push_back(cd.lhs);
  }
  return lhs.state().partitioner->AllReduceAlongShardingDims(
      b, dot, lhs.sharding(), lhs.state().next_channel_id, lhs_contracting_dims,
      lhs.state().collective_ops_creator,
      MakeBinaryAdd(output_base_shape.element_type(), module));
}

}  // namespace

namespace {
template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDotGroupOnBatchImpl(
    PartitionedHloMaybeMX lhs, PartitionedHloMaybeMX rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    int64_t lhs_contracting_partitions, int64_t rhs_contracting_partitions,
    int64_t lhs_non_contracting_partitions,
    int64_t rhs_non_contracting_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    bool require_matching_devices_to_group,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    SpmdPartitioningVisitor* visitor) {
  std::vector<std::pair<PartitionedHloMaybeMX, HloSharding>>
      top_level_sharding_to_reset;
  absl::Cleanup cleaner = [&top_level_sharding_to_reset] {
    for (auto& to_reset : top_level_sharding_to_reset) {
      to_reset.first.set_sharding(to_reset.second);
    }
  };
  std::vector<int64_t> lhs_dims;
  std::vector<int64_t> rhs_dims;
  std::vector<int64_t> output_dims;
  auto lhs_sharding_dims_adjusted_to_output =
      lhs.sharding().IsReplicated()
          ? std::vector<int64_t>(lhs.base_shape().dimensions().size(), 1)
          : std::vector<int64_t>(lhs.sharding().dimensions().begin(),
                                 lhs.sharding().dimensions().end());
  auto rhs_sharding_dims_adjusted_to_output =
      rhs.sharding().IsReplicated()
          ? std::vector<int64_t>(rhs.base_shape().dimensions().size(), 1)
          : std::vector<int64_t>(rhs.sharding().dimensions().begin(),
                                 rhs.sharding().dimensions().end());
  std::vector<int64_t> output_sharding_dims_adjusted_to_lhs(
      output_sharding.dimensions().begin(), output_sharding.dimensions().end());
  bool lhs_rhs_dims_matching = true;
  for (const auto& dim : dims_mapping.batch_dims) {
    lhs_dims.push_back(dim.lhs);
    rhs_dims.push_back(dim.rhs);
    output_dims.push_back(dim.output);
    if (lhs_sharding_dims_adjusted_to_output[dim.lhs] !=
        rhs_sharding_dims_adjusted_to_output[dim.rhs]) {
      lhs_rhs_dims_matching = false;
    }
    lhs_sharding_dims_adjusted_to_output[dim.lhs] =
        ShardCountAtDim(output_sharding, dim.output);
    rhs_sharding_dims_adjusted_to_output[dim.rhs] =
        ShardCountAtDim(output_sharding, dim.output);
    output_sharding_dims_adjusted_to_lhs[dim.output] =
        ShardCountAtDim(lhs.sharding(), dim.lhs);
  }
  if (require_matching_devices_to_group && lhs_rhs_dims_matching) {
    lhs_rhs_dims_matching =
        rhs.sharding() ==
        UngroupSharding(AlignGroupsWith(
            hlo_sharding_util::GroupShardingOnDims(rhs.sharding(), rhs_dims),
            hlo_sharding_util::GroupShardingOnDims(lhs.sharding(), lhs_dims)));
  }
  auto output_grouped =
      hlo_sharding_util::GroupShardingOnDims(output_sharding, output_dims);
  PartitionedHloMaybeMX per_group_lhs = lhs;
  PartitionedHloMaybeMX per_group_rhs = rhs;
  if (lhs_rhs_dims_matching) {
    auto lhs_grouped =
        hlo_sharding_util::GroupShardingOnDims(lhs.sharding(), lhs_dims);
    auto rhs_grouped =
        hlo_sharding_util::GroupShardingOnDims(rhs.sharding(), rhs_dims);
    if (ShapeUtil::ByteSizeOf(lhs.hlo()->shape()) >
        ShapeUtil::ByteSizeOf(rhs.hlo()->shape())) {
      rhs_grouped = AlignGroupsWith(std::move(rhs_grouped), lhs_grouped);
      rhs = rhs.Reshard(UngroupSharding(rhs_grouped));
    } else {
      lhs_grouped = AlignGroupsWith(std::move(lhs_grouped), rhs_grouped);
      lhs = lhs.Reshard(UngroupSharding(lhs_grouped));
    }
    auto reshaped_output_tiling = output_sharding.tile_assignment().Reshape(
        output_sharding_dims_adjusted_to_lhs);
    output_grouped = AlignGroupsWith(
        hlo_sharding_util::GroupShardingOnDims(
            output_sharding.ReplicateOnLastTileDim()
                ? HloSharding::PartialTile(reshaped_output_tiling)
                : HloSharding::Tile(reshaped_output_tiling),
            output_dims),
        lhs_grouped);
    auto per_group_partitioner_state = CreatePerGroupPartitioningState(
        lhs.state(), lhs_grouped.device_groups, b);
    top_level_sharding_to_reset.emplace_back(lhs, lhs.sharding());
    lhs.set_sharding(lhs_grouped.sharding);
    top_level_sharding_to_reset.emplace_back(rhs, rhs.sharding());
    rhs.set_sharding(rhs_grouped.sharding);
    CHECK(lhs.hlo() != rhs.hlo() ||
          lhs_grouped.sharding == rhs_grouped.sharding);
    per_group_lhs = MakePartitionedHloMaybeMX(
        lhs, GetPerGroupBaseShape(lhs_grouped, lhs.base_shape()),
        per_group_partitioner_state);
    per_group_rhs = MakePartitionedHloMaybeMX(
        rhs, GetPerGroupBaseShape(rhs_grouped, rhs.base_shape()),
        per_group_partitioner_state);
  } else {
    auto per_group_partitioner_state = CreatePerGroupPartitioningState(
        lhs.state(), output_grouped.device_groups, b);
    auto reshard_to_output_batch =
        [&](const PartitionedHloMaybeMX& operand,
            absl::Span<const int64_t> batch_dims,
            absl::Span<const int64_t> contracting_dims,
            absl::Span<const int64_t> non_contracting_dims,
            int64_t contracting_dim_partitions,
            int64_t non_contracting_dim_partitions,
            int64_t other_contracting_dim_partitions,
            std::vector<int64_t>* sharding_dims_adjusted_to_output)
        -> std::optional<PartitionedHloMaybeMX> {
      if (operand.sharding().IsReplicatedOrSingleDevice()) {
        return ReplicatePartiallySharded(operand, batch_dims, output_grouped, b,
                                         per_group_partitioner_state);
      }
      auto& original_tiling = operand.sharding().tile_assignment();
      // It's possible that the operand is not initially sharded on batch
      // dimensions in the same way as the output, although being tiled. In that
      // case, the current sharding_dims_adjusted_to_output may contain more
      // partitions than available devices. We remove partitioning on other
      // dimensions.
      if (Product(*sharding_dims_adjusted_to_output) >
          original_tiling.num_elements()) {
        if (Product(*sharding_dims_adjusted_to_output) %
                original_tiling.num_elements() !=
            0) {
          return std::nullopt;
        }
        int64_t ratio = Product(*sharding_dims_adjusted_to_output) /
                        original_tiling.num_elements();
        if (operand.sharding().ReplicateOnLastTileDim() &&
            original_tiling.dimensions().back() % ratio == 0) {
          sharding_dims_adjusted_to_output->back() /= ratio;
          if (sharding_dims_adjusted_to_output->back() == 1) {
            sharding_dims_adjusted_to_output->pop_back();
          }
        } else if (ratio == non_contracting_dim_partitions &&
                   (ratio != contracting_dim_partitions ||
                    contracting_dim_partitions ==
                        other_contracting_dim_partitions)) {
          for (int64_t dim : non_contracting_dims) {
            (*sharding_dims_adjusted_to_output)[dim] = 1;
          }
        } else if (ratio == contracting_dim_partitions) {
          for (int64_t dim : contracting_dims) {
            (*sharding_dims_adjusted_to_output)[dim] = 1;
          }
        } else {
          return std::nullopt;
        }
      }
      // If the operand is initially sharded more ways than the output in the
      // batch dimensions, sharding_dims_adjusted_to_output currently contains
      // fewer partitions than available devices. We do not handle this case.
      if (Product(*sharding_dims_adjusted_to_output) <
          original_tiling.num_elements()) {
        return std::nullopt;
      }
      auto reshaped_tiling =
          original_tiling.Reshape(*sharding_dims_adjusted_to_output);
      auto grouped =
          AlignGroupsWith(hlo_sharding_util::GroupShardingOnDims(
                              operand.base_shape().dimensions().size() <
                                      sharding_dims_adjusted_to_output->size()
                                  ? HloSharding::PartialTile(reshaped_tiling)
                                  : HloSharding::Tile(reshaped_tiling),
                              batch_dims),
                          output_grouped);
      if (require_matching_devices_to_group &&
          operand.sharding() != UngroupSharding(grouped)) {
        return std::nullopt;
      }
      auto resharded = operand.Reshard(UngroupSharding(grouped));
      top_level_sharding_to_reset.emplace_back(resharded, resharded.sharding());
      resharded.set_sharding(grouped.sharding);
      return MakePartitionedHloMaybeMX(
          resharded, GetPerGroupBaseShape(grouped, operand.base_shape()),
          per_group_partitioner_state);
    };
    std::vector<int64_t> lhs_contracting_dims;
    std::vector<int64_t> rhs_contracting_dims;
    lhs_contracting_dims.reserve(dims_mapping.contracting_dims.size());
    rhs_contracting_dims.reserve(dims_mapping.contracting_dims.size());
    for (const auto& dim : dims_mapping.contracting_dims) {
      lhs_contracting_dims.push_back(dim.lhs);
      rhs_contracting_dims.push_back(dim.rhs);
    }
    std::vector<int64_t> lhs_non_contracting_dims;
    std::vector<int64_t> rhs_non_contracting_dims;
    lhs_non_contracting_dims.reserve(
        dims_mapping.lhs_non_contracting_dims.size());
    rhs_non_contracting_dims.reserve(
        dims_mapping.rhs_non_contracting_dims.size());
    for (const auto& dim : dims_mapping.lhs_non_contracting_dims) {
      lhs_non_contracting_dims.push_back(dim.lhs);
    }
    for (const auto& dim : dims_mapping.rhs_non_contracting_dims) {
      rhs_non_contracting_dims.push_back(dim.rhs);
    }
    if (auto resharded = reshard_to_output_batch(
            lhs, lhs_dims, lhs_contracting_dims, lhs_non_contracting_dims,
            lhs_contracting_partitions, lhs_non_contracting_partitions,
            rhs_contracting_partitions,
            &lhs_sharding_dims_adjusted_to_output)) {
      per_group_lhs = *resharded;
    } else {
      return nullptr;
    }
    if (auto resharded = reshard_to_output_batch(
            rhs, rhs_dims, rhs_contracting_dims, rhs_non_contracting_dims,
            rhs_contracting_partitions, rhs_non_contracting_partitions,
            lhs_contracting_partitions,
            &rhs_sharding_dims_adjusted_to_output)) {
      per_group_rhs = *resharded;
    } else {
      return nullptr;
    }
    CHECK(lhs.hlo() != rhs.hlo() ||
          per_group_lhs.sharding() == per_group_rhs.sharding());
  }
  ABSL_ASSIGN_OR_RETURN(
      auto dot,
      PartitionDot(per_group_lhs, per_group_rhs,
                   GetPerGroupBaseShape(output_grouped, output_base_shape),
                   output_grouped.sharding, dims_mapping,
                   num_partitions / output_grouped.device_groups.num_groups(),
                   create_sharded_dot, conv_window, module, original_hlo,
                   options, b, windowed_dot_general_loops, visitor));
  dot->set_sharding(UngroupSharding(output_grouped));
  return PartitionedHlo(dot, output_base_shape, lhs.state())
      .Reshard(output_sharding)
      .hlo();
}

GroupedSharding GetNonContractingPartitionGroupedShardingForMatchedOperand(
    bool lhs_matching, const HloSharding& matching_sharding,
    const HloSharding& output_sharding,
    absl::Span<const DotConvolutionDimsInfo::DimNums> partitioned_dims) {
  std::vector<int64_t> matching_sharding_dims(
      matching_sharding.dimensions().begin(),
      matching_sharding.dimensions().end());
  std::vector<int64_t> matching_dims;
  std::vector<int64_t> output_dims;
  // Make sure the partitioning on matching's non-contracting dimensions
  // defines the same device groups for both matching and output.
  for (const auto& dim : partitioned_dims) {
    int64_t md = lhs_matching ? dim.lhs : dim.rhs;
    matching_sharding_dims[md] = ShardCountAtDim(output_sharding, dim.output);
    matching_dims.push_back(md);
    output_dims.push_back(dim.output);
  }
  GroupedSharding output_grouped =
      hlo_sharding_util::GroupShardingOnDims(output_sharding, output_dims);
  auto reshaped_matching_tiling =
      matching_sharding.tile_assignment().Reshape(matching_sharding_dims);
  return AlignGroupsWith(
      hlo_sharding_util::GroupShardingOnDims(
          matching_sharding.ReplicateOnLastTileDim()
              ? HloSharding::PartialTile(reshaped_matching_tiling)
              : HloSharding::Tile(reshaped_matching_tiling),
          matching_dims),
      output_grouped);
}

std::optional<GroupedSharding>
GetNonContractingPartitionGroupedShardingForOtherOperand(
    bool lhs_matching, const Shape& output_base_shape, const Shape& other_shape,
    int64_t other_contracting_partitions,
    int64_t other_non_contracting_partitions,
    int64_t matching_contracting_partitions,
    int64_t output_other_non_contracting_partitions,
    const HloSharding& other_sharding, const HloSharding& output_sharding,
    absl::Span<const DotConvolutionDimsInfo::DimNums> matching_partitioned_dims,
    absl::Span<const DotConvolutionDimsInfo::DimNums>
        other_non_contracting_dims,
    absl::Span<const DotConvolutionDimsInfo::DimNums> other_contracting_dims) {
  int64_t group_count = 1;
  std::vector<int64_t> output_dims;
  output_dims.reserve(matching_partitioned_dims.size());
  for (const auto& dim : matching_partitioned_dims) {
    output_dims.push_back(dim.output);
    group_count *= ShardCountAtDim(output_sharding, dim.output);
  }
  GroupedSharding output_grouped =
      hlo_sharding_util::GroupShardingOnDims(output_sharding, output_dims);
  std::vector<int64_t> other_group_dims;
  // Try to match on the replicated dimensions first.
  if (other_sharding.ReplicateOnLastTileDim() &&
      other_sharding.dimensions().back() % group_count == 0) {
    // Try to aggressively match the replicated dimension with the current
    // output device groups. If fails then try find a dimension to swap instead
    // of reordering the mesh with collective permutes that can create weird
    // patterns. If that fails also do the traditional replication matching.
    for (int64_t i = other_sharding.num_dimensions() - 1; i >= 0; --i) {
      if (other_sharding.dimensions()[i] % group_count == 0) {
        std::vector<int64_t> perm(other_sharding.num_dimensions(), 0);
        absl::c_iota(perm, 0);
        std::swap(perm[i], perm[other_sharding.num_dimensions() - 1]);
        auto sharding_to_match =
            i == other_sharding.num_dimensions() - 1
                ? other_sharding
                : hlo_sharding_util::TransposeSharding(other_sharding, perm);
        if (auto grouped_sharding = hlo_sharding_util::
                PartialReplicatedGroupShardingWithAssignedDeviceGroups(
                    sharding_to_match,
                    sharding_to_match.dimensions().back() / group_count,
                    output_grouped.device_groups)) {
          return grouped_sharding.value();
        }
      }
    }
    other_group_dims.push_back(other_sharding.num_dimensions() - 1);
  }
  if (other_group_dims.empty()) {
    const bool may_replicate_other_contracting_dims =
        (other_contracting_partitions == group_count &&
         other_non_contracting_partitions ==
             output_other_non_contracting_partitions);
    const bool may_replicate_other_non_contracting_dims =
        group_count == other_non_contracting_partitions &&
        matching_contracting_partitions == other_contracting_partitions;

    if (auto found_dims = FindMatchingPartitionedDimsForGrouping(
            other_sharding, output_grouped.device_groups)) {
      other_group_dims = std::move(*found_dims);
    } else if (other_sharding.ReplicateOnLastTileDim() &&
               // Match grouping non-matching replicated dimension at a lower
               // priority than finding matched dimensions as it usually pro
               other_sharding.dimensions().back() % group_count == 0) {
      other_group_dims.push_back(other_sharding.num_dimensions() - 1);
    } else if (may_replicate_other_contracting_dims &&
               (!may_replicate_other_non_contracting_dims ||
                ShapeUtil::ByteSizeOf(other_shape) <=
                    ShapeUtil::ByteSizeOf(MakePartitionedShape(
                        output_base_shape, output_sharding)))) {
      for (const auto& dim : other_contracting_dims) {
        other_group_dims.push_back(lhs_matching ? dim.rhs : dim.lhs);
      }
    } else if (may_replicate_other_non_contracting_dims) {
      for (const auto& dim : other_non_contracting_dims) {
        other_group_dims.push_back(lhs_matching ? dim.rhs : dim.lhs);
      }
    } else {
      return std::nullopt;
    }
  }
  if (other_group_dims.size() == 1 &&
      other_group_dims[0] == other_sharding.num_dimensions() - 1) {
    std::vector<int64_t> group_dim_shards = {
        other_sharding.dimensions().back() / group_count};
    return AlignGroupsWith(
        hlo_sharding_util::GroupShardingOnDims(
            other_sharding, {other_group_dims[0]}, group_dim_shards),
        output_grouped, /*ignore_group_order=*/true);

  } else if (!other_sharding.IsReplicated()) {
    return AlignGroupsWith(hlo_sharding_util::GroupShardingOnDims(
                               other_sharding, other_group_dims),
                           output_grouped,
                           /*ignore_group_order=*/true);
  }
  return std::nullopt;
}

template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDotGroupOnNonContractingImpl(
    bool lhs_matching, PartitionedHloMaybeMX matching,
    PartitionedHloMaybeMX other, int64_t matching_contracting_partitions,
    int64_t other_contracting_partitions,
    absl::Span<const DotConvolutionDimsInfo::DimNums>
        partitioned_non_contracting_dims,
    int64_t other_non_contracting_partitions,
    int64_t output_other_non_contracting_partitions,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    bool require_matching_devices_to_group,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    SpmdPartitioningVisitor* visitor) {
  std::vector<std::pair<PartitionedHloMaybeMX, HloSharding>>
      top_level_sharding_to_reset;
  absl::Cleanup cleaner = [&top_level_sharding_to_reset] {
    for (auto& to_reset : top_level_sharding_to_reset) {
      to_reset.first.set_sharding(to_reset.second);
    }
  };

  std::vector<int64_t> output_dims;
  output_dims.reserve(partitioned_non_contracting_dims.size());
  for (const auto& dim : partitioned_non_contracting_dims) {
    output_dims.push_back(dim.output);
  }
  GroupedSharding output_grouped =
      hlo_sharding_util::GroupShardingOnDims(output_sharding, output_dims);
  GroupedSharding matching_grouped =
      GetNonContractingPartitionGroupedShardingForMatchedOperand(
          lhs_matching, matching.sharding(), output_sharding,
          partitioned_non_contracting_dims);
  if (require_matching_devices_to_group &&
      matching.sharding() != UngroupSharding(matching_grouped)) {
    return nullptr;
  }

  auto try_sharding_for_other_operand = [&](const HloSharding& sharding) {
    PartitionedHloMaybeMX other_reshard = other.Reshard(sharding);
    std::optional<GroupedSharding> grouped_sharding =
        GetNonContractingPartitionGroupedShardingForOtherOperand(
            lhs_matching, output_base_shape, other_reshard.hlo()->shape(),
            other_contracting_partitions, other_non_contracting_partitions,
            matching_contracting_partitions,
            output_other_non_contracting_partitions, other_reshard.sharding(),
            output_sharding, partitioned_non_contracting_dims,
            lhs_matching ? dims_mapping.rhs_non_contracting_dims
                         : dims_mapping.lhs_non_contracting_dims,
            dims_mapping.contracting_dims);
    if (grouped_sharding) {
      other = other_reshard;
    }
    return grouped_sharding;
  };
  std::optional<GroupedSharding> other_grouped =
      try_sharding_for_other_operand(other.sharding());
  if (!other_grouped && !other.sharding().IsReplicated() &&
      dims_mapping.conv_spatial_dims.empty()) {
    const HloSharding expected_other_sharding =
        hlo_sharding_util::InferDotOperandSharding(
            &output_sharding, &matching.sharding(), lhs_matching ? 1 : 0,
            dims_mapping, true, true);
    // Try the expected sharding since it is no worse than the last resort
    // (replicated sharding).
    other_grouped = try_sharding_for_other_operand(expected_other_sharding);
  }
  if (!other_grouped) {
    other = other.Replicate();
  }

  matching = matching.Reshard(UngroupSharding(matching_grouped));
  auto per_group_partitioner_state = CreatePerGroupPartitioningState(
      matching.state(), matching_grouped.device_groups, b);
  top_level_sharding_to_reset.emplace_back(matching, matching.sharding());
  matching.set_sharding(matching_grouped.sharding);
  PartitionedHloMaybeMX matching_p = MakePartitionedHloMaybeMX(
      matching, GetPerGroupBaseShape(matching_grouped, matching.base_shape()),
      per_group_partitioner_state);

  PartitionedHloMaybeMX partially_replicated_other = other;
  if (other_grouped && other_grouped->group_dims.size() == 1 &&
      other_grouped->group_dims[0] == other.base_shape().dimensions().size()) {
    // Group on replication dim.
    other = other.Reshard(UngroupSharding(*other_grouped));
    partially_replicated_other = other;
    top_level_sharding_to_reset.emplace_back(other, other.sharding());
    partially_replicated_other.set_sharding(other_grouped->sharding);
  } else if (other_grouped && !other.sharding().IsReplicated()) {
    HloSharding target_sharding = UngroupSharding(*other_grouped);
    DimensionVector dims_to_replicate = other_grouped->group_dims;
    for (auto it = dims_to_replicate.begin(); it != dims_to_replicate.end();) {
      if (*it >= other.base_shape().dimensions().size()) {
        it = dims_to_replicate.erase(it);
      } else {
        ++it;
      }
    }

    // Skip resharding to target_sharding when other is already partially
    // replicated and replicating dims_to_replicate directly yields the same
    // partial replicate device groups.
    if (!other.sharding().ReplicateOnLastTileDim() ||
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            other.sharding(), dims_to_replicate) !=
            hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
                target_sharding, dims_to_replicate)) {
      other = other.Reshard(target_sharding);
    }

    partially_replicated_other =
        other.Reshard(hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            other.sharding(), dims_to_replicate));
    top_level_sharding_to_reset.emplace_back(
        partially_replicated_other, partially_replicated_other.sharding());
    partially_replicated_other.set_sharding(other_grouped->sharding);
  }

  PartitionedHloMaybeMX other_p =
      MakePartitionedHloMaybeMX(partially_replicated_other, other.base_shape(),
                                per_group_partitioner_state);
  return PartitionDot(
      lhs_matching ? matching_p : other_p, lhs_matching ? other_p : matching_p,
      GetPerGroupBaseShape(output_grouped, output_base_shape),
      output_grouped.sharding, dims_mapping,
      num_partitions / matching_grouped.device_groups.num_groups(),
      create_sharded_dot, conv_window, module, original_hlo, options, b,
      windowed_dot_general_loops, visitor);
}

std::pair<HloSharding, HloSharding>
GetDotGroupPartitionContractingOutputShardings(
    const DotConvolutionDimsInfo& dims_mapping,
    const GroupedSharding& lhs_grouped, const GroupedSharding& rhs_grouped,
    const Shape& output_base_shape, HloSharding output_sharding,
    int64_t group_count, int64_t output_lhs_non_contracting_partitions,
    int64_t output_rhs_non_contracting_partitions,
    int64_t output_batch_partitions,
    std::vector<int64_t>* output_slice_dims_out,
    bool* output_replicate_dim_grouped = nullptr) {
  HloSharding inner_output_sharding = HloSharding::Replicate();
  HloSharding outer_output_tmp_sharding = HloSharding::Replicate();

  // Try to match the case where we can group the replicated dimension to match
  // contracting dimensions groups.
  // Handle the case where the output dimension is a subtiling of one of the
  // non-contracting dimensions of the operands.
  if (output_sharding.IsTiled() &&
      (!output_sharding.ReplicateOnLastTileDim() ||
       output_sharding.dimensions().back() % group_count != 0)) {
    DotDimensionIndexMapping indices_map = ComputeDimensionIndexMapping(
        dims_mapping, lhs_grouped.data_rank, rhs_grouped.data_rank,
        output_sharding.TiledDataRank());
    std::vector<int64_t> contracting_dims;
    contracting_dims.reserve(dims_mapping.contracting_dims.size());
    std::optional<HloSharding> operand_sharding;
    absl::Span<const int64_t> operand_to_output;
    absl::Span<const int64_t> output_to_operand;
    if (lhs_grouped.sharding.IsReplicated() &&
        !rhs_grouped.sharding.IsReplicated()) {
      operand_sharding = hlo_sharding_util::UngroupSharding(rhs_grouped);
      for (const auto& dim : dims_mapping.contracting_dims) {
        contracting_dims.push_back(dim.rhs);
      }
      operand_to_output = indices_map.rhs_to_output_indices;
      output_to_operand = indices_map.output_to_rhs_indices;
    }
    if (!lhs_grouped.sharding.IsReplicated() &&
        rhs_grouped.sharding.IsReplicated()) {
      operand_sharding = hlo_sharding_util::UngroupSharding(lhs_grouped);
      for (const auto& dim : dims_mapping.contracting_dims) {
        contracting_dims.push_back(dim.lhs);
      }
      operand_to_output = indices_map.lhs_to_output_indices;
      output_to_operand = indices_map.output_to_lhs_indices;
    }
    if (!contracting_dims.empty()) {
      operand_sharding =
          hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
              *operand_sharding, contracting_dims);
      HloSharding out_operand_shard =
          *hlo_sharding_util::TransposeShardingWithCollapsedDims(
              *operand_sharding, operand_to_output, output_to_operand);
      if (hlo_sharding_util::IsSubTilingOrEqualSharding(
              output_base_shape, output_sharding, out_operand_shard)) {
        output_sharding = out_operand_shard;
      }
    }
  }

  std::vector<int64_t> output_slice_dims;
  if (output_sharding.ReplicateOnLastTileDim() &&
      output_sharding.dimensions().back() % group_count == 0) {
    std::vector<int64_t> group_dim_shards = {
        output_sharding.dimensions().back() / group_count};
    auto grouped = AlignGroupsWith(
        hlo_sharding_util::GroupShardingOnDims(
            output_sharding, {output_sharding.num_dimensions() - 1},
            group_dim_shards),
        lhs_grouped,
        /*ignore_group_order=*/true);
    outer_output_tmp_sharding = UngroupSharding(grouped);
    inner_output_sharding = std::move(grouped.sharding);
  } else if (auto found_dims = FindMatchingPartitionedDimsForGrouping(
                 output_sharding, lhs_grouped.device_groups)) {
    output_slice_dims = std::move(*found_dims);
    if (!output_slice_dims.empty()) {
      // Align within group device order to lhs_grouped while preserving group
      // order when all groups share a single within group permutation.
      auto grouped = hlo_sharding_util::GroupShardingOnDims(output_sharding,
                                                            output_slice_dims);
      if (auto aligned = AlignGroupsWithIfCompatible(
              grouped, lhs_grouped, /*ignore_group_order=*/true)) {
        inner_output_sharding = std::move(aligned->sharding);
      outer_output_tmp_sharding = output_sharding;
      } else {
        grouped = AlignGroupsWith(std::move(grouped), lhs_grouped,
                                  /*ignore_group_order=*/true);
        outer_output_tmp_sharding = UngroupSharding(grouped);
        inner_output_sharding = std::move(grouped.sharding);
      }
    }
  } else if (!output_sharding.IsReplicated()) {
    if (output_lhs_non_contracting_partitions == group_count) {
      for (const auto& dim : dims_mapping.lhs_non_contracting_dims) {
        output_slice_dims.push_back(dim.output);
      }
    } else if (output_rhs_non_contracting_partitions == group_count) {
      for (const auto& dim : dims_mapping.rhs_non_contracting_dims) {
        output_slice_dims.push_back(dim.output);
      }
    } else if (output_batch_partitions == group_count) {
      for (const auto& dim : dims_mapping.batch_dims) {
        output_slice_dims.push_back(dim.output);
      }
    }
    if (!output_slice_dims.empty()) {
      auto grouped = AlignGroupsWith(hlo_sharding_util::GroupShardingOnDims(
                                         output_sharding, output_slice_dims),
                                     lhs_grouped);
      inner_output_sharding = grouped.sharding;
      outer_output_tmp_sharding = UngroupSharding(grouped);
    }
  }

  bool replicate_dim_grouped = absl::c_linear_search(
      output_slice_dims, output_base_shape.dimensions().size());
  // Remove the replication group dim and any unsharded (size 1) dims.
  std::erase_if(output_slice_dims, [&](int64_t dim) {
    return dim == output_base_shape.dimensions().size() ||
           ShardCountAtDim(outer_output_tmp_sharding, dim) <= 1;
  });
  // Clear output_slice_dims up front when an actually sliced batch dim is
  // still sharded on an inner operand: inner batch parallel or batch grouping
  // paths (or InferDotOperandSharding on non contracting grouping) can leave
  // that dim sharded on the leaf, interleaving local shards if sliced early.
  if (!output_slice_dims.empty() &&
      absl::c_any_of(dims_mapping.batch_dims, [&](const auto& dim) {
        return dim.output >= 0 &&
               absl::c_linear_search(output_slice_dims, dim.output) &&
               ((dim.lhs >= 0 &&
                 ShardCountAtDim(lhs_grouped.sharding, dim.lhs) > 1) ||
                (dim.rhs >= 0 &&
                 ShardCountAtDim(rhs_grouped.sharding, dim.rhs) > 1));
      })) {
    outer_output_tmp_sharding =
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            outer_output_tmp_sharding, output_slice_dims);
    output_slice_dims.clear();
    replicate_dim_grouped = false;
  }
  if (output_replicate_dim_grouped) {
    *output_replicate_dim_grouped = replicate_dim_grouped;
  }
  if (output_slice_dims_out) {
    (*output_slice_dims_out) = std::move(output_slice_dims);
  }
  return std::make_pair(inner_output_sharding, outer_output_tmp_sharding);
}

template <typename PartitionedHloMaybeMX>
std::pair<HloSharding, HloSharding>
GetDotGroupPartitionContractingLhsRhsShardings(
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    absl::Span<const DotConvolutionDimsInfo::DimNums>
        partitioned_contracting_dims) {
  HloSharding lhs_sharding = lhs.sharding();
  HloSharding rhs_sharding = rhs.sharding();
  std::vector<int64_t> lhs_tile_shape(lhs_sharding.dimensions().begin(),
                                      lhs_sharding.dimensions().end());
  std::vector<int64_t> rhs_tile_shape(rhs_sharding.dimensions().begin(),
                                      rhs_sharding.dimensions().end());
  if (ShapeUtil::ByteSizeOf(lhs.hlo()->shape()) >
      ShapeUtil::ByteSizeOf(rhs.hlo()->shape())) {
    for (const auto& dim : partitioned_contracting_dims) {
      rhs_tile_shape[dim.rhs] = lhs_tile_shape[dim.lhs];
    }
    auto new_tile = rhs.sharding().tile_assignment().Reshape(rhs_tile_shape);
    rhs_sharding = rhs_sharding.ReplicateOnLastTileDim()
                       ? HloSharding::PartialTile(new_tile)
                       : HloSharding::Tile(new_tile);
  } else {
    for (const auto& dim : partitioned_contracting_dims) {
      lhs_tile_shape[dim.lhs] = rhs_tile_shape[dim.rhs];
    }
    auto new_tile = lhs.sharding().tile_assignment().Reshape(lhs_tile_shape);
    lhs_sharding = lhs_sharding.ReplicateOnLastTileDim()
                       ? HloSharding::PartialTile(new_tile)
                       : HloSharding::Tile(new_tile);
  }
  return std::make_pair(lhs_sharding, rhs_sharding);
}

bool MayEmitInnerWindowedEinsum(const PartitionedHlo& inner_lhs,
                                const PartitionedHlo& inner_rhs,
                                const Shape& output_base_shape,
                                const HloSharding& inner_output_sharding,
                                int64_t inner_num_partitions,
                                const HloInstruction* original_hlo,
                                const SpmdPartitionerOptions& options) {
  return inner_num_partitions > 1 && !inner_output_sharding.IsReplicated() &&
         (!inner_lhs.sharding().IsReplicated() ||
          !inner_rhs.sharding().IsReplicated()) &&
         (options.enable_windowed_einsum_for_all_gather ||
          options.enable_windowed_einsum_for_reduce_scatter ||
          options.partial_windowed_einsum) &&
         original_hlo->get_frontend_attribute(kXlaCollectiveMatmulAttr) !=
             kXlaCollectiveMatmulNone &&
         should_enable_windowed_einsum_with_threshold(
             options, original_hlo->operand(0), original_hlo->operand(1),
             std::max({ShapeSizeInBytes(inner_lhs.base_shape()),
                       ShapeSizeInBytes(inner_rhs.base_shape()),
                       ShapeSizeInBytes(output_base_shape)}));
}

template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDotGroupOnContractingImpl(
    PartitionedHloMaybeMX lhs, PartitionedHloMaybeMX rhs,
    absl::Span<const DotConvolutionDimsInfo::DimNums>
        partitioned_contracting_dims,
    int64_t output_batch_partitions,
    int64_t output_lhs_non_contracting_partitions,
    int64_t output_rhs_non_contracting_partitions,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    bool require_matching_devices_to_group,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    SpmdPartitioningVisitor* visitor) {
  std::vector<std::pair<PartitionedHloMaybeMX, HloSharding>>
      top_level_sharding_to_reset;
  absl::Cleanup cleaner = [&top_level_sharding_to_reset] {
    for (auto& to_reset : top_level_sharding_to_reset) {
      to_reset.first.set_sharding(to_reset.second);
    }
  };
  std::vector<int64_t> lhs_dims;
  std::vector<int64_t> rhs_dims;
  int64_t group_count = 1;
  for (const auto& dim : partitioned_contracting_dims) {
    lhs_dims.push_back(dim.lhs);
    rhs_dims.push_back(dim.rhs);
    group_count *= ShardCountAtDim(lhs.sharding(), dim.lhs);
  }
  HloSharding lhs_sharding = HloSharding::Replicate();
  HloSharding rhs_sharding = HloSharding::Replicate();
  std::tie(lhs_sharding, rhs_sharding) =
      GetDotGroupPartitionContractingLhsRhsShardings(
          lhs, rhs, partitioned_contracting_dims);
  auto lhs_grouped =
      hlo_sharding_util::GroupShardingOnDims(lhs_sharding, lhs_dims);
  auto rhs_grouped =
      hlo_sharding_util::GroupShardingOnDims(rhs_sharding, rhs_dims);
  if (ShapeUtil::ByteSizeOf(lhs.hlo()->shape()) >
      ShapeUtil::ByteSizeOf(rhs.hlo()->shape())) {
    rhs_grouped = AlignGroupsWith(rhs_grouped, lhs_grouped);
    rhs_sharding = UngroupSharding(rhs_grouped);
    if (require_matching_devices_to_group && rhs.sharding() != rhs_sharding) {
      return nullptr;
    }
    rhs = rhs.Reshard(rhs_sharding);
  } else {
    lhs_grouped = AlignGroupsWith(lhs_grouped, rhs_grouped);
    lhs_sharding = UngroupSharding(lhs_grouped);
    if (require_matching_devices_to_group && lhs.sharding() != lhs_sharding) {
      return nullptr;
    }
    lhs = lhs.Reshard(lhs_sharding);
  }
  // Mask out invalid data.
  lhs = lhs.PadWithZeroOnSpecifiedDims(lhs_dims);
  rhs = rhs.PadWithZeroOnSpecifiedDims(rhs_dims);

  top_level_sharding_to_reset.emplace_back(lhs, lhs_sharding);
  lhs.set_sharding(lhs_grouped.sharding);
  top_level_sharding_to_reset.emplace_back(rhs, rhs_sharding);
  rhs.set_sharding(rhs_grouped.sharding);

  HloSharding inner_output_sharding = HloSharding::Replicate();
  HloSharding outer_output_tmp_sharding = HloSharding::Replicate();
  std::vector<int64_t> output_slice_dims;
  bool output_replicate_dim_grouped;
  std::tie(inner_output_sharding, outer_output_tmp_sharding) =
      GetDotGroupPartitionContractingOutputShardings(
          dims_mapping, lhs_grouped, rhs_grouped, output_base_shape,
          output_sharding, group_count, output_lhs_non_contracting_partitions,
          output_rhs_non_contracting_partitions, output_batch_partitions,
          &output_slice_dims, &output_replicate_dim_grouped);
  Shape inner_output_base_shape = output_base_shape;
  auto get_non_slice_dims = [&] {
    std::vector<int64_t> non_group_dims;
    for (int64_t i = 0; i < output_base_shape.dimensions().size(); ++i) {
      if (!absl::c_linear_search(output_slice_dims, i)) {
        non_group_dims.push_back(i);
      }
    }
    return non_group_dims;
  };
  if (!output_slice_dims.empty()) {
    inner_output_base_shape = MakePartitionedShape(
        output_base_shape,
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            output_sharding, get_non_slice_dims()));
  }

  std::function<absl::StatusOr<HloInstruction*>(const PartitionedHloMaybeMX&,
                                                const PartitionedHloMaybeMX&,
                                                SpmdBuilder*, const Window&)>
      inner_creator =
          [&](const PartitionedHloMaybeMX& l, const PartitionedHloMaybeMX& r,
              SpmdBuilder* b,
              const Window& conv_window) -> absl::StatusOr<HloInstruction*> {
    // Invoke create_sharded_dot with custom creation enabled so nested
    // contracting groups chain any outer custom creator instead of dropping it.
    ABSL_ASSIGN_OR_RETURN(HloInstruction * inner_dot,
                     create_sharded_dot(l, r, b, conv_window));
    HloInstruction* result = inner_dot;
    if (!output_slice_dims.empty()) {
      // Create an AllReduce along slice dims first to allow a reduce-scatter.
      result = lhs.state().partitioner->AllReduceAlongShardingDims(
          b, result, outer_output_tmp_sharding, lhs.state().next_channel_id,
          output_slice_dims, lhs.state().collective_ops_creator,
          MakeBinaryAdd(output_base_shape.element_type(), module));
      // Use resharding to slice the output. Use a temporary reshard cache since
      // we are faking with replicated sharding.
      PartitionedHlo::PartitioningState new_state = lhs.state();
      new_state.b = b;
      new_state.partition_id =
          lhs.state().collective_ops_creator.create_partition_id(b);
      PartitionedHlo::ReshardCache tmp_cache;
      new_state.reshard_cache = &tmp_cache;
      result->set_sharding(HloSharding::Replicate());
      result =
          PartitionedHlo(result, result->shape(), new_state)
              .Reshard(hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
                  outer_output_tmp_sharding, get_non_slice_dims()))
              .hlo();
      // If the output has partial replication, and the last tile dim is used
      // for grouping, we need to do a separate allreduce after reduce-scatter.
      if (output_replicate_dim_grouped) {
        result = lhs.state().partitioner->AllReduceAlongShardingDims(
            b, result, outer_output_tmp_sharding, lhs.state().next_channel_id,
            {static_cast<int64_t>(output_base_shape.dimensions().size())},
            lhs.state().collective_ops_creator,
            MakeBinaryAdd(output_base_shape.element_type(), module));
      }
    } else {
      result = lhs.state().partitioner->AllReduceAlongShardingDims(
          b, result, lhs_sharding, lhs.state().next_channel_id, lhs_dims,
          lhs.state().collective_ops_creator,
          MakeBinaryAdd(output_base_shape.element_type(), module));
    }
    return result;
  };

  PartitionedHlo::PartitioningState inner_state =
      CreatePerGroupPartitioningState(lhs.state(), lhs_grouped.device_groups,
                                      b);
  const int64_t inner_num_partitions = num_partitions / group_count;
  const PartitionedHloMaybeMX inner_lhs = MakePartitionedHloMaybeMX(
      lhs, GetPerGroupBaseShape(lhs_grouped, lhs.base_shape()), inner_state);
  const PartitionedHloMaybeMX inner_rhs = MakePartitionedHloMaybeMX(
      rhs, GetPerGroupBaseShape(rhs_grouped, rhs.base_shape()), inner_state);

  // Tentatively disables the inner reshard when windowed einsum is possible and
  // either the "faster windowed einsum" flag is enabled (because windowed
  // einsum is slow with inner reshards) or output_slice_dims is empty (no
  // memory savings from per step reduction, keeping bidirectional windowed
  // einsum with a single post loop AllReduce).
  bool defer_outer_all_reduce = false;
  if constexpr (std::is_same_v<PartitionedHloMaybeMX, PartitionedHlo>) {
    defer_outer_all_reduce =
        (options.choose_faster_windowed_einsum_over_mem ||
         output_slice_dims.empty()) &&
        MayEmitInnerWindowedEinsum(inner_lhs, inner_rhs, output_base_shape,
                                   inner_output_sharding, inner_num_partitions,
                                   original_hlo, options);
  }
  if (defer_outer_all_reduce) {
    int original_num_windowed_loops = windowed_dot_general_loops->size();
    Shape predicted_inner_output_base_shape = output_base_shape;
    auto predicted_inner_creator = create_sharded_dot;
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * maybe_windowed_dot,
        PartitionDot(inner_lhs, inner_rhs, predicted_inner_output_base_shape,
                     inner_output_sharding, dims_mapping, inner_num_partitions,
                     predicted_inner_creator, conv_window, module, original_hlo,
                     options, b, windowed_dot_general_loops, visitor));
    if (maybe_windowed_dot &&
        windowed_dot_general_loops->size() > original_num_windowed_loops) {
      HloInstruction* ar = lhs.state().partitioner->AllReduceAlongShardingDims(
          b, maybe_windowed_dot, lhs_sharding, lhs.state().next_channel_id,
          lhs_dims, lhs.state().collective_ops_creator,
          MakeBinaryAdd(output_base_shape.element_type(), module));
      outer_output_tmp_sharding =
          hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
              outer_output_tmp_sharding, output_slice_dims);
      ar->set_sharding(outer_output_tmp_sharding);
      return PartitionedHlo(ar, output_base_shape, lhs.state())
          .Reshard(output_sharding)
          .hlo();
    }
  }

  // Pass a copy with inner_creator installed so recursive PartitionDot calls
  // neither overwrite create_sharded_dot in place nor leak on null fallbacks.
  CreateShardedFunctor next_create_sharded_dot = create_sharded_dot;
  next_create_sharded_dot.SetCustomCreateSharded(std::move(inner_creator));
  for (int64_t dim : output_slice_dims) {
    next_create_sharded_dot.AddSlicedOutputDim(dim);
  }

  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * inner_dot,
      PartitionDot(inner_lhs, inner_rhs, inner_output_base_shape,
                   inner_output_sharding, dims_mapping, inner_num_partitions,
                   next_create_sharded_dot, conv_window, module, original_hlo,
                   options, b, windowed_dot_general_loops, visitor));

  if (!inner_dot) {
    return nullptr;
  }

  inner_dot->set_sharding(outer_output_tmp_sharding);
  return PartitionedHlo(inner_dot, output_base_shape, lhs.state())
      .Reshard(output_sharding)
      .hlo();
}

DotConvolutionDimsInfo ConvertDimNumsWithFeatureGroupCount(
    const DotConvolutionDimsInfo& dims_mapping, HloInstruction* original_hlo) {
  const auto& dnums = original_hlo->convolution_dimension_numbers();
  DotConvolutionDimsInfo new_dims_mapping;
  new_dims_mapping.lhs_shape_rank = dims_mapping.lhs_shape_rank;
  new_dims_mapping.rhs_shape_rank = dims_mapping.rhs_shape_rank;
  new_dims_mapping.output_shape_rank = dims_mapping.output_shape_rank;
  new_dims_mapping.batch_dims = dims_mapping.batch_dims;
  new_dims_mapping.conv_spatial_dims = dims_mapping.conv_spatial_dims;
  // Append batch dims.
  new_dims_mapping.batch_dims.emplace_back();
  new_dims_mapping.batch_dims.back().lhs = dnums.input_feature_dimension();
  new_dims_mapping.batch_dims.back().rhs =
      dnums.kernel_output_feature_dimension();
  new_dims_mapping.batch_dims.back().output = dnums.output_feature_dimension();
  new_dims_mapping.batch_dims.back().spatial_dim = -1;
  // Setup non contracting dims.
  new_dims_mapping.lhs_non_contracting_dims.emplace_back();
  new_dims_mapping.lhs_non_contracting_dims.back().lhs =
      dnums.input_batch_dimension();
  new_dims_mapping.lhs_non_contracting_dims.back().rhs = -1;
  new_dims_mapping.lhs_non_contracting_dims.back().output = -1;
  new_dims_mapping.lhs_non_contracting_dims.back().spatial_dim = -1;
  new_dims_mapping.rhs_non_contracting_dims.emplace_back();
  new_dims_mapping.rhs_non_contracting_dims.back().rhs =
      dnums.kernel_input_feature_dimension();
  new_dims_mapping.rhs_non_contracting_dims.back().lhs = -1;
  new_dims_mapping.rhs_non_contracting_dims.back().output = -1;
  new_dims_mapping.rhs_non_contracting_dims.back().spatial_dim = -1;
  return new_dims_mapping;
}

DotConvolutionDimsInfo ConvertDimNumsWithBatchGroupCount(
    const DotConvolutionDimsInfo& dims_mapping, HloInstruction* original_hlo) {
  const auto& dnums = original_hlo->convolution_dimension_numbers();
  DotConvolutionDimsInfo new_dims_mapping;
  new_dims_mapping.lhs_shape_rank = dims_mapping.lhs_shape_rank;
  new_dims_mapping.rhs_shape_rank = dims_mapping.rhs_shape_rank;
  new_dims_mapping.output_shape_rank = dims_mapping.output_shape_rank;
  new_dims_mapping.batch_dims = dims_mapping.batch_dims;
  new_dims_mapping.conv_spatial_dims = dims_mapping.conv_spatial_dims;
  new_dims_mapping.contracting_dims = dims_mapping.contracting_dims;
  // Append batch dims.
  new_dims_mapping.batch_dims.emplace_back();
  new_dims_mapping.batch_dims.back().lhs = dnums.input_batch_dimension();
  new_dims_mapping.batch_dims.back().rhs =
      dnums.kernel_output_feature_dimension();
  new_dims_mapping.batch_dims.back().output = dnums.output_feature_dimension();
  new_dims_mapping.batch_dims.back().spatial_dim = -1;
  return new_dims_mapping;
}

// Estimate the number of iterations of a subsequent windowed einsum
// partitioning if its partitioned in the non-contracting dimensions.
// First value returned is the estimate of the number of iterations if LHS is
// matched while the second is the number of iterations if RHS is matched.
std::pair<std::optional<int64_t>, std::optional<int64_t>>
EstimateWindowedEinsumIterationsForNonContractingPartitioning(
    const DotConvolutionDimsInfo& dims_mapping, const PartitionedHlo& lhs,
    const PartitionedHlo& rhs, const Shape& output_base_shape,
    const HloSharding& output_sharding, const SpmdPartitionerOptions& options,
    int64_t num_partitions, int64_t lhs_non_contracting_partitions,
    int64_t rhs_non_contracting_partitions, int64_t lhs_matching_partitions,
    int64_t rhs_matching_partitions, int64_t lhs_contracting_partitions,
    int64_t rhs_contracting_partitions,
    int64_t output_lhs_non_contracting_partitions,
    int64_t output_rhs_non_contracting_partitions, int64_t lhs_batch_partitions,
    int64_t rhs_batch_partitions, const Window& conv_window,
    SpmdPartitioningVisitor* visitor) {
  const DotDimensionIndexMapping indices_map = ComputeDimensionIndexMapping(
      dims_mapping, lhs.base_shape().dimensions().size(),
      rhs.base_shape().dimensions().size(),
      output_base_shape.dimensions().size());
  auto subsequent_einsum_iterations_estimate =
      [&](bool assume_lhs_match) -> std::optional<int64_t> {
    const std::vector<DotConvolutionDimsInfo::DimNums>&
        matching_non_contracting_dims =
            assume_lhs_match ? dims_mapping.lhs_non_contracting_dims
                             : dims_mapping.rhs_non_contracting_dims;
    const std::vector<DotConvolutionDimsInfo::DimNums>&
        other_non_contracting_dims =
            assume_lhs_match ? dims_mapping.rhs_non_contracting_dims
                             : dims_mapping.lhs_non_contracting_dims;
    const std::vector<int64_t>& output_to_matching_indices =
        assume_lhs_match ? indices_map.output_to_lhs_indices
                         : indices_map.output_to_rhs_indices;
    const std::vector<int64_t>& output_to_other_indices =
        assume_lhs_match ? indices_map.output_to_rhs_indices
                         : indices_map.output_to_lhs_indices;
    const std::vector<int64_t>& matching_to_output_indices =
        assume_lhs_match ? indices_map.lhs_to_output_indices
                         : indices_map.rhs_to_output_indices;
    const std::vector<int64_t>& other_to_output_indices =
        assume_lhs_match ? indices_map.rhs_to_output_indices
                         : indices_map.lhs_to_output_indices;
    const HloSharding& matching_sharding =
        assume_lhs_match ? lhs.sharding() : rhs.sharding();
    const HloSharding& other_sharding =
        assume_lhs_match ? rhs.sharding() : lhs.sharding();
    const PartitionedHlo& matching_partitioned = assume_lhs_match ? lhs : rhs;
    const PartitionedHlo& other_partitioned = assume_lhs_match ? rhs : lhs;
    const int64_t matching_non_contracting_partitions =
        assume_lhs_match ? lhs_non_contracting_partitions
                         : rhs_non_contracting_partitions;
    const int64_t other_non_contracting_partitions =
        assume_lhs_match ? rhs_non_contracting_partitions
                         : lhs_non_contracting_partitions;
    const int64_t matching_contracting_partitions =
        assume_lhs_match ? lhs_contracting_partitions
                         : rhs_contracting_partitions;
    const int64_t other_contracting_partitions =
        assume_lhs_match ? rhs_contracting_partitions
                         : lhs_contracting_partitions;
    const int64_t output_matching_non_contracting_partitions =
        assume_lhs_match ? output_lhs_non_contracting_partitions
                         : output_rhs_non_contracting_partitions;
    const int64_t output_other_non_contracting_partitions =
        assume_lhs_match ? output_rhs_non_contracting_partitions
                         : output_lhs_non_contracting_partitions;
    const int64_t matching_batch_partitions =
        assume_lhs_match ? lhs_batch_partitions : rhs_batch_partitions;
    const int64_t other_batch_partitions =
        assume_lhs_match ? rhs_batch_partitions : lhs_batch_partitions;
    const int64_t matching_matched_non_contracting_partitions =
        assume_lhs_match ? lhs_non_contracting_partitions
                         : rhs_non_contracting_partitions;
    std::vector<int64_t> output_dims;
    output_dims.reserve(matching_non_contracting_dims.size());
    for (const DotConvolutionDimsInfo::DimNums& dim :
         matching_non_contracting_dims) {
      output_dims.push_back(dim.output);
    }
    GroupedSharding output_grouped =
        hlo_sharding_util::GroupShardingOnDims(output_sharding, output_dims);
    GroupedSharding matching_grouped =
        GetNonContractingPartitionGroupedShardingForMatchedOperand(
            assume_lhs_match, matching_sharding, output_sharding,
            matching_non_contracting_dims);
    std::optional<GroupedSharding> other_grouped =
        GetNonContractingPartitionGroupedShardingForOtherOperand(
            assume_lhs_match, output_base_shape,
            other_partitioned.hlo()->shape(), other_contracting_partitions,
            other_non_contracting_partitions, matching_contracting_partitions,
            output_other_non_contracting_partitions, other_sharding,
            output_sharding, matching_non_contracting_dims,
            other_non_contracting_dims, dims_mapping.contracting_dims);
    if (!other_grouped) {
      return std::nullopt;
    }
    std::optional<HloSharding> output_sharding_transposed_to_match_matching =
        hlo_sharding_util::TransposeShardingWithCollapsedDims(
            output_grouped.sharding, output_to_matching_indices,
            matching_to_output_indices);
    std::optional<HloSharding> output_sharding_transposed_to_match_other =
        hlo_sharding_util::TransposeShardingWithCollapsedDims(
            output_grouped.sharding, output_to_other_indices,
            other_to_output_indices);
    auto lhs_sharding_transposed_to_match_rhs =
        hlo_sharding_util::TransposeShardingWithCollapsedDims(
            lhs.sharding(), indices_map.lhs_to_rhs_indices,
            indices_map.rhs_to_lhs_indices);
    auto rhs_sharding_transposed_to_match_lhs =
        hlo_sharding_util::TransposeShardingWithCollapsedDims(
            rhs.sharding(), indices_map.rhs_to_lhs_indices,
            indices_map.lhs_to_rhs_indices);
    const int64_t new_num_partitions =
        num_partitions / matching_non_contracting_partitions;
    std::optional<WindowedEinsumConfig> e_config =
        GetWindowedEinsumConfiguration<CreateShardedDotFunctor>(
            new_num_partitions, output_matching_non_contracting_partitions,
            output_other_non_contracting_partitions,
            other_contracting_partitions, other_non_contracting_partitions,
            other_batch_partitions, matching_contracting_partitions,
            matching_non_contracting_partitions /
                matching_matched_non_contracting_partitions,
            matching_batch_partitions,
            ShapeSizeInBytes(other_partitioned.base_shape()),
            ShapeSizeInBytes(matching_partitioned.base_shape()) /
                matching_non_contracting_partitions,
            ShapeSizeInBytes(
                GetPerGroupBaseShape(output_grouped, output_base_shape)),
            options, output_sharding_transposed_to_match_matching,
            output_sharding_transposed_to_match_other,
            lhs_sharding_transposed_to_match_rhs,
            rhs_sharding_transposed_to_match_lhs, matching_grouped.sharding,
            other_grouped->sharding, output_sharding, conv_window, dims_mapping,
            indices_map, visitor->call_graph());
    return e_config ? new_num_partitions : std::optional<int64_t>(std::nullopt);
  };
  std::optional<int64_t> lhs_matching_iterations;
  if (lhs_matching_partitions != 0) {
    lhs_matching_iterations = subsequent_einsum_iterations_estimate(true);
  }
  std::optional<int64_t> rhs_matching_iterations;
  if (rhs_matching_partitions != 0) {
    rhs_matching_iterations = subsequent_einsum_iterations_estimate(false);
  }
  return std::make_pair(lhs_matching_iterations, rhs_matching_iterations);
}

// Return if we should prioritize partitioning in the contracting dimensions
// first then non-contracting dimensions if we estimate that would be faster.
// The general idea is similar as the one in
// LhsIsBestMatchForNonContractingPartitioning with one all-gather replaced by
// reduce-scatter.
template <typename CreateShardedFunctor>
bool PrioritizeContractingDimensionsPartitioning(
    const DotConvolutionDimsInfo& dims_mapping, const PartitionedHlo& lhs,
    const PartitionedHlo& rhs, const Shape& output_base_shape,
    const HloSharding& output_sharding, const SpmdPartitionerOptions& options,
    int64_t num_partitions, int64_t lhs_non_contracting_partitions,
    int64_t rhs_non_contracting_partitions, int64_t lhs_contracting_partitions,
    int64_t rhs_contracting_partitions,
    int64_t output_lhs_non_contracting_partitions,
    int64_t output_rhs_non_contracting_partitions, int64_t lhs_batch_partitions,
    int64_t rhs_batch_partitions, int64_t output_batch_partitions,
    bool require_matching_devices_to_group, SpmdBuilder* b,
    const Window& conv_window, const CreateShardedFunctor& create_sharded_dot,
    SpmdPartitioningVisitor* visitor) {
  const bool may_group_on_lhs_non_contracting =
      lhs_non_contracting_partitions == output_lhs_non_contracting_partitions &&
      lhs_non_contracting_partitions > 1;
  const bool may_group_on_rhs_non_contracting =
      rhs_non_contracting_partitions == output_rhs_non_contracting_partitions &&
      rhs_non_contracting_partitions > 1;
  if (!options.choose_faster_windowed_einsum_over_mem) {
    return false;
  }
  // Check only for perfect dimensions match for now.
  if (!may_group_on_lhs_non_contracting && !may_group_on_rhs_non_contracting) {
    return false;
  }
  std::optional<int64_t> lhs_matching_iterations;
  std::optional<int64_t> rhs_matching_iterations;
  const int64_t lhs_matching_non_contracting_partitions =
      may_group_on_lhs_non_contracting ? lhs_non_contracting_partitions : 0;
  const int64_t rhs_matching_non_contracting_partitions =
      may_group_on_rhs_non_contracting ? rhs_non_contracting_partitions : 0;
  std::tie(lhs_matching_iterations, rhs_matching_iterations) =
      EstimateWindowedEinsumIterationsForNonContractingPartitioning(
          dims_mapping, lhs, rhs, output_base_shape, output_sharding, options,
          num_partitions, lhs_non_contracting_partitions,
          rhs_non_contracting_partitions,
          lhs_matching_non_contracting_partitions,
          rhs_matching_non_contracting_partitions, lhs_contracting_partitions,
          rhs_contracting_partitions, output_lhs_non_contracting_partitions,
          output_rhs_non_contracting_partitions, lhs_batch_partitions,
          rhs_batch_partitions, conv_window, visitor);
  if (!lhs_matching_iterations && !rhs_matching_iterations) {
    return false;
  }
  // Be conservative and handle only case where the two partitions in rhs and
  // lhs match
  if (!(lhs_contracting_partitions == rhs_contracting_partitions &&
        lhs_contracting_partitions > 1)) {
    return false;
  }

  // Return false if lhs/rhs sharding would have to be transposed.
  if (RequiresTransposeSharding(lhs.hlo()->sharding(), rhs.hlo()->sharding(),
                                dims_mapping.contracting_dims)) {
    return false;
  }

  // Estimate the iterations in the case we perform the partitioning on the
  // contracting dimensions instead.
  std::vector<int64_t> lhs_dims;
  std::vector<int64_t> rhs_dims;
  int64_t group_count = 1;
  for (const auto& dim : dims_mapping.contracting_dims) {
    lhs_dims.push_back(dim.lhs);
    rhs_dims.push_back(dim.rhs);
    group_count *= ShardCountAtDim(lhs.sharding(), dim.lhs);
  }
  HloSharding lhs_sharding = HloSharding::Replicate();
  HloSharding rhs_sharding = HloSharding::Replicate();
  std::tie(lhs_sharding, rhs_sharding) =
      GetDotGroupPartitionContractingLhsRhsShardings(
          lhs, rhs, dims_mapping.contracting_dims);
  auto lhs_grouped =
      hlo_sharding_util::GroupShardingOnDims(lhs_sharding, lhs_dims);
  auto rhs_grouped =
      hlo_sharding_util::GroupShardingOnDims(rhs_sharding, rhs_dims);
  rhs_grouped = AlignGroupsWith(rhs_grouped, lhs_grouped);
  rhs_sharding = UngroupSharding(rhs_grouped);

  if (require_matching_devices_to_group && rhs.sharding() != rhs_sharding) {
    return false;
  }
  const int64_t new_num_partitions =
      num_partitions / lhs_contracting_partitions;

  HloSharding inner_output_sharding = HloSharding::Replicate();
  HloSharding outer_output_tmp_sharding = HloSharding::Replicate();
  std::vector<int64_t> output_slice_dims;
  std::tie(inner_output_sharding, outer_output_tmp_sharding) =
      GetDotGroupPartitionContractingOutputShardings(
          dims_mapping, lhs_grouped, rhs_grouped, output_base_shape,
          output_sharding, group_count, output_lhs_non_contracting_partitions,
          output_rhs_non_contracting_partitions, output_batch_partitions,
          &output_slice_dims);
  Shape inner_output_base_shape = output_base_shape;
  if (!output_slice_dims.empty()) {
    std::vector<int64_t> non_group_dims;
    for (int64_t i = 0; i < output_base_shape.dimensions().size(); ++i) {
      if (!absl::c_linear_search(output_slice_dims, i)) {
        non_group_dims.push_back(i);
      }
    }
    inner_output_base_shape = MakePartitionedShape(
        output_base_shape,
        hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
            output_sharding, non_group_dims));
  }
  int64_t new_output_lhs_non_contracting_partitions = 1;
  int64_t new_output_rhs_non_contracting_partitions = 1;
  if (!inner_output_sharding.IsReplicatedOrSingleDevice()) {
    for (const auto& dim : dims_mapping.lhs_non_contracting_dims) {
      new_output_lhs_non_contracting_partitions *=
          ShardCountAtDim(inner_output_sharding, dim.output);
    }
    for (const auto& dim : dims_mapping.rhs_non_contracting_dims) {
      if (dim.output != -1) {
        new_output_rhs_non_contracting_partitions *=
            ShardCountAtDim(inner_output_sharding, dim.output);
      }
    }
  }

  const DotDimensionIndexMapping indices_map = ComputeDimensionIndexMapping(
      dims_mapping, lhs.base_shape().dimensions().size(),
      rhs.base_shape().dimensions().size(),
      inner_output_base_shape.dimensions().size());
  std::optional<HloSharding> output_sharding_transposed_to_match_lhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          inner_output_sharding, indices_map.output_to_lhs_indices,
          indices_map.lhs_to_output_indices);
  std::optional<HloSharding> output_sharding_transposed_to_match_rhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          inner_output_sharding, indices_map.output_to_rhs_indices,
          indices_map.rhs_to_output_indices);
  auto lhs_sharding_transposed_to_match_rhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          lhs_sharding, indices_map.lhs_to_rhs_indices,
          indices_map.rhs_to_lhs_indices);
  auto rhs_sharding_transposed_to_match_lhs =
      hlo_sharding_util::TransposeShardingWithCollapsedDims(
          rhs_sharding, indices_map.rhs_to_lhs_indices,
          indices_map.lhs_to_rhs_indices);
  std::optional<WindowedEinsumConfig> e_config =
      GetWindowedEinsumConfiguration<CreateShardedFunctor>(
          new_num_partitions, new_output_lhs_non_contracting_partitions,
          new_output_rhs_non_contracting_partitions, 1,
          rhs_non_contracting_partitions, rhs_batch_partitions, 1,
          lhs_non_contracting_partitions, lhs_batch_partitions,
          ShapeSizeInBytes(GetPerGroupBaseShape(rhs_grouped, rhs.base_shape())),
          ShapeSizeInBytes(GetPerGroupBaseShape(lhs_grouped, lhs.base_shape())),
          ShapeSizeInBytes(inner_output_base_shape), options,
          output_sharding_transposed_to_match_lhs,
          output_sharding_transposed_to_match_rhs,
          lhs_sharding_transposed_to_match_rhs,
          rhs_sharding_transposed_to_match_lhs, lhs_grouped.sharding,
          output_sharding, rhs_grouped.sharding, conv_window, dims_mapping,
          indices_map, visitor->call_graph());
  if (!e_config) {
    return false;
  }

  int64_t num_iterations = lhs_matching_iterations ? *lhs_matching_iterations
                                                   : *rhs_matching_iterations;
  HloInstruction* other_hlo = lhs_matching_iterations ? rhs.hlo() : lhs.hlo();
  auto other_non_contracting_dims = lhs_matching_iterations
                                        ? dims_mapping.rhs_non_contracting_dims
                                        : dims_mapping.lhs_non_contracting_dims;
  auto other_sharding =
      lhs_matching_iterations ? rhs.sharding() : lhs.sharding();
  auto other_grouped = lhs_matching_iterations ? rhs_grouped : lhs_grouped;
  Shape other_base_shape =
      lhs_matching_iterations ? rhs.base_shape() : lhs.base_shape();

  const int64_t all_gather_bytes =
      ShapeUtil::ByteSizeOf(other_hlo->shape()) * new_num_partitions;
  const int64_t reduce_scatter_bytes =
      ShapeUtil::ByteSizeOf(inner_output_base_shape) / new_num_partitions *
      num_iterations;
  std::vector<int64_t> ag_replication_dims;
  ag_replication_dims.reserve(other_non_contracting_dims.size());
  for (const DotConvolutionDimsInfo::DimNums& dim :
       other_non_contracting_dims) {
    ag_replication_dims.push_back(lhs_matching_iterations ? dim.rhs : dim.lhs);
  }

  const bool enable_rgv3 = visitor->module()
                               ->config()
                               .debug_options()
                               .xla_enable_rgv3_materialization();
  auto all_gather_subgroups = GetPartitionGroupsForReplication(
      other_sharding, ag_replication_dims, enable_rgv3);
  auto reduce_scatter_subgroups =
      output_slice_dims.empty()
          ? GetPartitionGroupsForReplication(lhs_sharding, lhs_dims,
                                             enable_rgv3)
          : GetPartitionGroupsForReplication(outer_output_tmp_sharding,
                                             output_slice_dims, enable_rgv3);
  const double all_gather_time_in_ms = visitor->GetCommunicationTimeInMilliSec(
      all_gather_bytes, *all_gather_subgroups);
  const double reduce_scatter_time_in_ms =
      visitor->GetCommunicationTimeInMilliSec(reduce_scatter_bytes,
                                              *reduce_scatter_subgroups);

  Shape other_original_shape = other_hlo->shape();
  *other_hlo->mutable_shape() =
      GetPerGroupBaseShape(other_grouped, other_base_shape);
  HloInstruction* dot =
      create_sharded_dot(
          lhs_matching_iterations
              ? lhs
              : PartitionedHlo(other_hlo, other_base_shape, rhs.state()),
          lhs_matching_iterations
              ? PartitionedHlo(other_hlo, other_base_shape, lhs.state())
              : rhs,
          b, conv_window)
          .value();
  const double computation_time_in_ms =
      visitor->GetComputationTimeInMilliSec(dot);
  *other_hlo->mutable_shape() = other_original_shape;

  VLOG(2) << "lhs: " << lhs.hlo()->ToString() << "\n"
          << "rhs: " << rhs.hlo()->ToString() << "\n"
          << "new_num_partitions: " << new_num_partitions
          << " num_iterations: " << num_iterations << "\n"
          << "all_gather_bytes: " << all_gather_bytes
          << " reduce_scatter_bytes: " << reduce_scatter_bytes << "\n"
          << "all_gather_time_in_ms: " << all_gather_time_in_ms
          << " reduce_scatter_time_in_ms: " << reduce_scatter_time_in_ms << "\n"
          << "dot: " << dot->ToString() << "\n"
          << "computation_time_in_ms: " << computation_time_in_ms;
  if (computation_time_in_ms == 0.0 || all_gather_time_in_ms == 0.0 ||
      reduce_scatter_time_in_ms == 0.0) {
    const int64_t min_nc_iterations = std::min(
        lhs_matching_iterations ? *lhs_matching_iterations : INT64_MAX,
        rhs_matching_iterations ? *rhs_matching_iterations : INT64_MAX);
    return min_nc_iterations > new_num_partitions;
  }
  if ((computation_time_in_ms <= all_gather_time_in_ms) &&
      (computation_time_in_ms <= reduce_scatter_time_in_ms)) {
    return all_gather_bytes / new_num_partitions <
           reduce_scatter_bytes / num_iterations;
  }
  return all_gather_time_in_ms > reduce_scatter_time_in_ms;
}

// Return if it would be better to match the LHS operand or RHS operand
// of a dot for non-contracting partitioning.
template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
bool LhsIsBestMatchForNonContractingPartitioning(
    const DotConvolutionDimsInfo& dims_mapping,
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const SpmdPartitionerOptions& options, int64_t num_partitions,
    int64_t lhs_non_contracting_partitions,
    int64_t rhs_non_contracting_partitions, int64_t lhs_matching_partitions,
    int64_t rhs_matching_partitions, int64_t lhs_contracting_partitions,
    int64_t rhs_contracting_partitions,
    int64_t output_lhs_non_contracting_partitions,
    int64_t output_rhs_non_contracting_partitions, int64_t lhs_batch_partitions,
    int64_t rhs_batch_partitions, SpmdBuilder* b, const Window& conv_window,
    const CreateShardedFunctor& create_sharded_dot,
    SpmdPartitioningVisitor* visitor) {
  const bool may_group_on_lhs_non_contracting =
      lhs_non_contracting_partitions == output_lhs_non_contracting_partitions &&
      lhs_non_contracting_partitions > 1;
  const bool may_group_on_rhs_non_contracting =
      rhs_non_contracting_partitions == output_rhs_non_contracting_partitions &&
      rhs_non_contracting_partitions > 1;
  // If both match output non-contracting dimensions, choose the one which
  // will result in smaller replication of the other operand.
  bool lhs_matching = may_group_on_lhs_non_contracting &&
                      (!may_group_on_rhs_non_contracting ||
                       lhs_non_contracting_partitions *
                               ShapeUtil::ByteSizeOf(rhs.hlo()->shape()) <
                           rhs_non_contracting_partitions *
                               ShapeUtil::ByteSizeOf(lhs.hlo()->shape()));
  // If both grouping are available and the option to choose faster windowed
  // einsums vs saving memory is enabled then try to determine which of the
  // operands will have more overlapping benefits for the windowed einsum
  // when matched (if a windowed einsum is gonna be generated at all).
  // 1) When computation is shorter than both all_gathers, we choose to overlap
  // with the smaller all_gather as it has potentially smaller extra
  // collective-permute overhead outside of the while loop; 2) Otherwise, we
  // choose the all_gather with longer runtime to overlap with.
  //
  // Disable windowed einsums for block-scaled dot.
  if constexpr (std::is_same_v<PartitionedHloMaybeMX, PartitionedHlo>) {
    if (may_group_on_lhs_non_contracting && may_group_on_rhs_non_contracting &&
        options.choose_faster_windowed_einsum_over_mem) {
      const DotDimensionIndexMapping indices_map = ComputeDimensionIndexMapping(
          dims_mapping, lhs.base_shape().dimensions().size(),
          rhs.base_shape().dimensions().size(),
          output_base_shape.dimensions().size());
      std::optional<int64_t> lhs_matching_iterations;
      std::optional<int64_t> rhs_matching_iterations;
      std::tie(lhs_matching_iterations, rhs_matching_iterations) =
          EstimateWindowedEinsumIterationsForNonContractingPartitioning(
              dims_mapping, lhs, rhs, output_base_shape, output_sharding,
              options, num_partitions, lhs_non_contracting_partitions,
              rhs_non_contracting_partitions, lhs_matching_partitions,
              rhs_matching_partitions, lhs_contracting_partitions,
              rhs_contracting_partitions, output_lhs_non_contracting_partitions,
              output_rhs_non_contracting_partitions, lhs_batch_partitions,
              rhs_batch_partitions, conv_window, visitor);
      if (lhs_matching_iterations && rhs_matching_iterations) {
        const int64_t lhs_all_gather_bytes =
            ShapeUtil::ByteSizeOf(lhs.hlo()->shape()) *
            rhs_non_contracting_partitions;
        const int64_t rhs_all_gather_bytes =
            ShapeUtil::ByteSizeOf(rhs.hlo()->shape()) *
            lhs_non_contracting_partitions;
        auto lhs_grouped =
            GetNonContractingPartitionGroupedShardingForMatchedOperand(
                /*lhs_matching=*/true, lhs.sharding(), output_sharding,
                dims_mapping.lhs_non_contracting_dims);
        auto lhs_all_gather_subgroups = lhs_grouped.device_groups;
        auto rhs_grouped =
            GetNonContractingPartitionGroupedShardingForMatchedOperand(
                /*lhs_matching=*/false, rhs.sharding(), output_sharding,
                dims_mapping.rhs_non_contracting_dims);
        auto rhs_all_gather_subgroups = rhs_grouped.device_groups;
        const double lhs_all_gather_time_in_ms =
            visitor->GetCommunicationTimeInMilliSec(
                lhs_all_gather_bytes,
                *visitor->CreateReplicaGroups(lhs_all_gather_subgroups));
        const double rhs_all_gather_time_in_ms =
            visitor->GetCommunicationTimeInMilliSec(
                rhs_all_gather_bytes,
                *visitor->CreateReplicaGroups(rhs_all_gather_subgroups));

        HloInstruction* compute_lhs = lhs.hlo();
        Shape lhs_original_shape = compute_lhs->shape();
        *compute_lhs->mutable_shape() =
            GetPerGroupBaseShape(lhs_grouped, lhs.base_shape());
        HloInstruction* compute_rhs = rhs.hlo();
        Shape rhs_original_shape = compute_rhs->shape();
        *compute_rhs->mutable_shape() =
            GetPerGroupBaseShape(rhs_grouped, rhs.base_shape());
        HloInstruction* dot =
            create_sharded_dot(
                PartitionedHlo(compute_lhs, lhs.base_shape(), lhs.state()),
                PartitionedHlo(compute_rhs, rhs.base_shape(), rhs.state()), b,
                conv_window)
                .value();
        const double computation_time_in_ms =
            visitor->GetComputationTimeInMilliSec(dot);
        *compute_lhs->mutable_shape() = lhs_original_shape;
        *compute_rhs->mutable_shape() = rhs_original_shape;

        VLOG(2) << "lhs: " << lhs.hlo()->ToString() << "\n"
                << "rhs: " << rhs.hlo()->ToString() << "\n"
                << "lhs_non_contracting_partitions: "
                << lhs_non_contracting_partitions
                << " rhs_non_contracting_partitions: "
                << rhs_non_contracting_partitions << "\n"
                << "lhs_matching_iterations: " << *lhs_matching_iterations
                << " rhs_matching_iterations: " << *rhs_matching_iterations
                << "\n"
                << "lhs_all_gather_bytes: " << lhs_all_gather_bytes
                << " rhs_all_gather_bytes: " << rhs_all_gather_bytes << "\n"
                << "lhs_all_gather_time_in_ms: " << lhs_all_gather_time_in_ms
                << " rhs_all_gather_time_in_ms: " << rhs_all_gather_time_in_ms
                << "\n"
                << "dot: " << dot->ToString() << "\n"
                << "computation_time_in_ms: " << computation_time_in_ms;
        if (computation_time_in_ms == 0.0 || lhs_all_gather_time_in_ms == 0.0 ||
            rhs_all_gather_time_in_ms == 0.0) {
          lhs_matching = *lhs_matching_iterations < *rhs_matching_iterations;
        } else if ((computation_time_in_ms <= lhs_all_gather_time_in_ms) &&
                   (computation_time_in_ms <= rhs_all_gather_time_in_ms)) {
          lhs_matching = lhs_all_gather_bytes / rhs_non_contracting_partitions >
                         rhs_all_gather_bytes / lhs_non_contracting_partitions;
        } else {
          lhs_matching = lhs_all_gather_time_in_ms > rhs_all_gather_time_in_ms;
        }
      } else {
        lhs_matching = lhs_matching_iterations.has_value();
      }
    }
  }
  return lhs_matching;
}

absl::StatusOr<std::optional<HloInstruction*>>
PartitionConvOnBatchOrFeatureGroupedDims(
    const PartitionedHlo& lhs, const PartitionedHlo& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedConvolutionFunctor& create_sharded_dot,
    const Window& conv_window, HloModule* module, HloInstruction* original_hlo,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    bool require_matching_devices_to_group, SpmdPartitioningVisitor* visitor) {
  if (original_hlo->feature_group_count() > 1 ||
      original_hlo->batch_group_count() > 1) {
    const auto& dnums = original_hlo->convolution_dimension_numbers();
    const int64_t output_feature_shards =
        ShardCountAtDim(output_sharding, dnums.output_feature_dimension());
    std::optional<DotConvolutionDimsInfo> new_dims_mapping;
    if (original_hlo->feature_group_count() > 1) {
      const int64_t input_feature_dim = dnums.input_feature_dimension();
      const int64_t kernel_output_feature_dim =
          dnums.kernel_output_feature_dimension();
      // If the input and output feature dims are not equal, we require the
      // feature_group_count to be evenly partitioned; otherwise, there will
      // be different padding in the input/output.
      // TODO(xla): Use halo exchange to solve this problem. Can be a
      // preprocessing that uses padding/slicing to make the shape evenly
      // shardable.
      if ((lhs.base_shape().dimensions(input_feature_dim) ==
               rhs.base_shape().dimensions(kernel_output_feature_dim) &&
           original_hlo->feature_group_count() ==
               lhs.base_shape().dimensions(input_feature_dim)) ||
          (lhs.sharding().IsTiled() &&
           original_hlo->feature_group_count() %
                   ShardCountAtDim(lhs.sharding(), input_feature_dim) ==
               0 &&
           original_hlo->feature_group_count() % output_feature_shards == 0)) {
        new_dims_mapping =
            ConvertDimNumsWithFeatureGroupCount(dims_mapping, original_hlo);
      }
    }

    if (original_hlo->batch_group_count() > 1) {
      const int64_t input_batch_dim = dnums.input_batch_dimension();
      const int64_t kernel_output_feature_dim =
          dnums.kernel_output_feature_dimension();
      if ((lhs.base_shape().dimensions(input_batch_dim) ==
               rhs.base_shape().dimensions(kernel_output_feature_dim) &&
           original_hlo->batch_group_count() ==
               lhs.base_shape().dimensions(input_batch_dim)) ||
          (lhs.sharding().IsTiled() &&
           original_hlo->batch_group_count() %
                   ShardCountAtDim(lhs.sharding(), input_batch_dim) ==
               0 &&
           original_hlo->batch_group_count() % output_feature_shards == 0)) {
        new_dims_mapping =
            ConvertDimNumsWithBatchGroupCount(dims_mapping, original_hlo);
      }
    }
    if (!new_dims_mapping.has_value()) {
      return nullptr;
    }

    const int64_t conv_lhs_contracting_partitions = GetPartitionsForDims(
        lhs.sharding(), new_dims_mapping->contracting_dims, DotComponent::LHS);
    const int64_t conv_rhs_contracting_partitions = GetPartitionsForDims(
        rhs.sharding(), new_dims_mapping->contracting_dims, DotComponent::RHS);
    const int64_t conv_lhs_non_contracting_partitions = GetPartitionsForDims(
        lhs.sharding(), new_dims_mapping->lhs_non_contracting_dims,
        DotComponent::LHS);
    const int64_t conv_rhs_non_contracting_partitions = GetPartitionsForDims(
        rhs.sharding(), new_dims_mapping->rhs_non_contracting_dims,
        DotComponent::RHS);
    const int64_t conv_lhs_batch_partitions = GetPartitionsForDims(
        lhs.sharding(), new_dims_mapping->batch_dims, DotComponent::LHS);
    const int64_t conv_rhs_batch_partitions = GetPartitionsForDims(
        rhs.sharding(), new_dims_mapping->batch_dims, DotComponent::RHS);
    const int64_t conv_output_batch_partitions = GetPartitionsForDims(
        output_sharding, new_dims_mapping->batch_dims, DotComponent::OUTPUT);
    if ((conv_lhs_batch_partitions == conv_output_batch_partitions ||
         conv_rhs_batch_partitions == conv_output_batch_partitions) &&
        conv_output_batch_partitions > 1) {
      ABSL_ASSIGN_OR_RETURN(
          auto try_partitioned_conv,
          PartitionDotGroupOnBatchImpl(
              lhs, rhs, output_base_shape, output_sharding, *new_dims_mapping,
              num_partitions, conv_lhs_contracting_partitions,
              conv_rhs_contracting_partitions,
              conv_lhs_non_contracting_partitions,
              conv_rhs_non_contracting_partitions, create_sharded_dot,
              conv_window, module, original_hlo,
              require_matching_devices_to_group, options, b,
              windowed_dot_general_loops, visitor));
      if (try_partitioned_conv) {
        return try_partitioned_conv;
      }
    }
    // For batch/feature grouped convs, we try to at least partition them on
    // the batch dimensions and partially replicate other dimensions, instead
    // of replicating everything.
    const int64_t max_batch_partitions =
        std::max(std::max(conv_lhs_batch_partitions, conv_rhs_batch_partitions),
                 conv_output_batch_partitions);
    if (!require_matching_devices_to_group && max_batch_partitions > 1 &&
        ((original_hlo->batch_group_count() > 1 &&
          original_hlo->batch_group_count() % max_batch_partitions == 0) ||
         (original_hlo->feature_group_count() > 1 &&
          original_hlo->feature_group_count() % max_batch_partitions == 0))) {
      const int64_t conv_lhs_batch_dim = original_hlo->batch_group_count() > 1
                                             ? dnums.input_batch_dimension()
                                             : dnums.input_feature_dimension();
      const int64_t conv_rhs_batch_dim =
          dnums.kernel_output_feature_dimension();
      const int64_t conv_output_batch_dim = dnums.output_feature_dimension();
      PartitionedHlo resharded_lhs = lhs;
      PartitionedHlo resharded_rhs = rhs;
      HloSharding aligned_output_sharding = HloSharding::Replicate();
      HloInstruction* sharded_conv = nullptr;
      DotDimensionIndexMapping indices_map = ComputeDimensionIndexMapping(
          *new_dims_mapping, lhs.base_shape().dimensions().size(),
          rhs.base_shape().dimensions().size(),
          output_base_shape.dimensions().size());
      if (max_batch_partitions == conv_lhs_batch_partitions) {
        resharded_lhs = resharded_lhs.Reshard(
            hlo_sharding_util::PartiallyReplicateTiledShardingOnAllDimsExcept(
                resharded_lhs.sharding(), {conv_lhs_batch_dim}));
        auto lhs_sharding_transposed_to_match_rhs =
            hlo_sharding_util::TransposeShardingWithCollapsedDims(
                resharded_lhs.sharding(), indices_map.lhs_to_rhs_indices,
                indices_map.rhs_to_lhs_indices);
        resharded_rhs =
            resharded_rhs.Reshard(*lhs_sharding_transposed_to_match_rhs);
        ABSL_ASSIGN_OR_RETURN(
            sharded_conv,
            create_sharded_dot(resharded_lhs, resharded_rhs, b, conv_window));
        auto lhs_sharding_transposed_to_match_output =
            hlo_sharding_util::TransposeShardingWithCollapsedDims(
                resharded_lhs.sharding(), indices_map.lhs_to_output_indices,
                indices_map.output_to_lhs_indices);
        sharded_conv->set_sharding(*lhs_sharding_transposed_to_match_output);
      } else if (max_batch_partitions == conv_rhs_batch_partitions) {
        resharded_rhs = resharded_rhs.Reshard(
            hlo_sharding_util::PartiallyReplicateTiledShardingOnAllDimsExcept(
                resharded_rhs.sharding(), {conv_rhs_batch_dim}));
        auto rhs_sharding_transposed_to_match_lhs =
            hlo_sharding_util::TransposeShardingWithCollapsedDims(
                resharded_rhs.sharding(), indices_map.rhs_to_lhs_indices,
                indices_map.lhs_to_rhs_indices);
        resharded_lhs =
            resharded_lhs.Reshard(*rhs_sharding_transposed_to_match_lhs);
        ABSL_ASSIGN_OR_RETURN(
            sharded_conv,
            create_sharded_dot(resharded_lhs, resharded_rhs, b, conv_window));
        auto rhs_sharding_transposed_to_match_output =
            hlo_sharding_util::TransposeShardingWithCollapsedDims(
                resharded_rhs.sharding(), indices_map.rhs_to_output_indices,
                indices_map.output_to_rhs_indices);
        sharded_conv->set_sharding(*rhs_sharding_transposed_to_match_output);
      } else {
        CHECK_EQ(max_batch_partitions, conv_output_batch_partitions);
        HloSharding target_output_sharding =
            hlo_sharding_util::PartiallyReplicateTiledShardingOnAllDimsExcept(
                output_sharding, {conv_output_batch_dim});
        auto output_sharding_transposed_to_match_lhs =
            hlo_sharding_util::TransposeShardingWithCollapsedDims(
                target_output_sharding, indices_map.output_to_lhs_indices,
                indices_map.lhs_to_output_indices);
        resharded_lhs =
            resharded_lhs.Reshard(*output_sharding_transposed_to_match_lhs);
        auto output_sharding_transposed_to_match_rhs =
            hlo_sharding_util::TransposeShardingWithCollapsedDims(
                target_output_sharding, indices_map.output_to_rhs_indices,
                indices_map.rhs_to_output_indices);
        resharded_rhs =
            resharded_rhs.Reshard(*output_sharding_transposed_to_match_rhs);
        ABSL_ASSIGN_OR_RETURN(
            sharded_conv,
            create_sharded_dot(resharded_lhs, resharded_rhs, b, conv_window));
        sharded_conv->set_sharding(target_output_sharding);
      }

      return PartitionedHlo(sharded_conv, output_base_shape, lhs.state())
          .Reshard(output_sharding)
          .hlo();
    }
    return nullptr;
  }
  return std::nullopt;
}

absl::StatusOr<std::optional<HloInstruction*>> PartitionConv(
    const PartitionedHlo& lhs, const PartitionedHlo& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedConvolutionFunctor& create_sharded_dot,
    const Window& conv_window, HloModule* module, HloInstruction* original_hlo,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    bool require_matching_devices_to_group, SpmdPartitioningVisitor* visitor) {
  const int64_t lhs_batch_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.batch_dims, DotComponent::LHS);
  const int64_t rhs_batch_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.batch_dims, DotComponent::RHS);
  const int64_t output_batch_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.batch_dims, DotComponent::OUTPUT);
  const int64_t lhs_contracting_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.contracting_dims, DotComponent::LHS);
  const int64_t rhs_contracting_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.contracting_dims, DotComponent::RHS);
  const int64_t lhs_conv_spatial_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.conv_spatial_dims, DotComponent::LHS);
  const int64_t rhs_conv_spatial_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.conv_spatial_dims, DotComponent::RHS);
  const int64_t output_conv_spatial_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.conv_spatial_dims, DotComponent::OUTPUT);

  // Try partition the purely spatially-partitioned convolution with
  // convolution spatial dimension partitioned or depthwise parallel
  // dimension partitioned.
  bool is_conv_spatial_dim_partitioned =
      (lhs_conv_spatial_partitions > 1 || rhs_conv_spatial_partitions > 1 ||
       output_conv_spatial_partitions > 1);
  bool is_conv_batch_or_contracting_dim_partitioned =
      (lhs_batch_partitions > 1 || rhs_batch_partitions > 1 ||
       output_batch_partitions > 1 ||
       (lhs_contracting_partitions > 1 && rhs_contracting_partitions > 1));
  if ((!dims_mapping.conv_spatial_dims.empty() &&
       is_conv_spatial_dim_partitioned &&
       !is_conv_batch_or_contracting_dim_partitioned) ||
      (original_hlo->opcode() == HloOpcode::kConvolution &&
       (original_hlo->batch_group_count() > 1 ||
        original_hlo->feature_group_count() > 1))) {
    // Partition with kernel_input_feature_dim > 1 and feature_group_count >
    // 1 is not supported.
    const auto& dnums = original_hlo->convolution_dimension_numbers();
    if (original_hlo->feature_group_count() > 1 &&
        rhs.base_shape().dimensions(dnums.kernel_input_feature_dimension()) >
            1) {
      return nullptr;
    }

    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * partitioned_conv,
        PartitionConvolution(lhs, rhs, output_base_shape, output_sharding,
                             dims_mapping, create_sharded_dot, conv_window,
                             original_hlo, num_partitions, options,
                             lhs.state().partition_id, module, b));

    if (partitioned_conv) {
      return partitioned_conv;
    }
    ABSL_ASSIGN_OR_RETURN(
        std::optional<HloInstruction*> partitioned_conv_depthwise,
        PartitionConvOnBatchOrFeatureGroupedDims(
            lhs, rhs, output_base_shape, output_sharding, dims_mapping,
            num_partitions, create_sharded_dot, conv_window, module,
            original_hlo, options, b, windowed_dot_general_loops,
            require_matching_devices_to_group, visitor));
    if (partitioned_conv_depthwise.has_value()) {
      return *partitioned_conv_depthwise;
    }
  }
  return std::nullopt;
}

template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDotGroupOnBatchDims(
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    bool require_matching_devices_to_group, SpmdPartitioningVisitor* visitor) {
  const int64_t lhs_batch_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.batch_dims, DotComponent::LHS);
  const int64_t rhs_batch_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.batch_dims, DotComponent::RHS);
  const int64_t output_batch_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.batch_dims, DotComponent::OUTPUT);
  const int64_t lhs_contracting_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.contracting_dims, DotComponent::LHS);
  const int64_t rhs_contracting_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.contracting_dims, DotComponent::RHS);
  const int64_t lhs_non_contracting_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.lhs_non_contracting_dims, DotComponent::LHS);
  const int64_t rhs_non_contracting_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.rhs_non_contracting_dims, DotComponent::RHS);
  if ((lhs_batch_partitions == output_batch_partitions ||
       rhs_batch_partitions == output_batch_partitions) &&
      output_batch_partitions > 1) {
    ABSL_ASSIGN_OR_RETURN(
        auto dot,
        PartitionDotGroupOnBatchImpl(
            lhs, rhs, output_base_shape, output_sharding, dims_mapping,
            num_partitions, lhs_contracting_partitions,
            rhs_contracting_partitions, lhs_non_contracting_partitions,
            rhs_non_contracting_partitions, create_sharded_dot, conv_window,
            module, original_hlo, require_matching_devices_to_group, options, b,
            windowed_dot_general_loops, visitor));
    if (dot) {
      return dot;
    }
  }
  return nullptr;
}

template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDotGroupOnNonContractingDims(
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    bool require_matching_devices_to_group, SpmdPartitioningVisitor* visitor) {
  const int64_t lhs_batch_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.batch_dims, DotComponent::LHS);
  const int64_t rhs_batch_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.batch_dims, DotComponent::RHS);
  const int64_t output_batch_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.batch_dims, DotComponent::OUTPUT);
  const int64_t lhs_contracting_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.contracting_dims, DotComponent::LHS);
  const int64_t rhs_contracting_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.contracting_dims, DotComponent::RHS);
  const int64_t lhs_non_contracting_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.lhs_non_contracting_dims, DotComponent::LHS);
  const int64_t rhs_non_contracting_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.rhs_non_contracting_dims, DotComponent::RHS);
  const int64_t output_lhs_non_contracting_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.lhs_non_contracting_dims,
      DotComponent::OUTPUT);
  const int64_t output_rhs_non_contracting_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.rhs_non_contracting_dims,
      DotComponent::OUTPUT);
  const bool may_group_on_lhs_non_contracting =
      lhs_non_contracting_partitions == output_lhs_non_contracting_partitions &&
      lhs_non_contracting_partitions > 1;
  const bool may_group_on_rhs_non_contracting =
      rhs_non_contracting_partitions == output_rhs_non_contracting_partitions &&
      rhs_non_contracting_partitions > 1;
  bool lhs_matching = false;
  std::vector<DotConvolutionDimsInfo::DimNums> matching_dims;
  if (may_group_on_lhs_non_contracting || may_group_on_rhs_non_contracting) {
    lhs_matching = LhsIsBestMatchForNonContractingPartitioning(
        dims_mapping, lhs, rhs, output_base_shape, output_sharding, options,
        num_partitions, lhs_non_contracting_partitions,
        rhs_non_contracting_partitions, lhs_non_contracting_partitions,
        rhs_non_contracting_partitions, lhs_contracting_partitions,
        rhs_contracting_partitions, output_lhs_non_contracting_partitions,
        output_rhs_non_contracting_partitions, lhs_batch_partitions,
        rhs_batch_partitions, b, conv_window, create_sharded_dot, visitor);
    matching_dims = lhs_matching ? dims_mapping.lhs_non_contracting_dims
                                 : dims_mapping.rhs_non_contracting_dims;
  } else if (lhs_non_contracting_partitions > 1 &&
             output_lhs_non_contracting_partitions > 1) {
    lhs_matching = true;
    for (const auto& dim : dims_mapping.lhs_non_contracting_dims) {
      int64_t lhs_partitions = ShardCountAtDim(lhs.sharding(), dim.lhs);
      if (lhs_partitions > 1 &&
          lhs_partitions == ShardCountAtDim(output_sharding, dim.output)) {
        matching_dims.push_back(dim);
      }
    }
  } else if (rhs_non_contracting_partitions > 1 &&
             output_rhs_non_contracting_partitions > 1) {
    lhs_matching = false;
    for (const auto& dim : dims_mapping.rhs_non_contracting_dims) {
      int64_t rhs_partitions = ShardCountAtDim(rhs.sharding(), dim.rhs);
      if (rhs_partitions > 1 &&
          rhs_partitions == ShardCountAtDim(output_sharding, dim.output)) {
        matching_dims.push_back(dim);
      }
    }
  }

  bool prioritize_contracting_for_faster_windowed_einsum = false;
  // Disable windowed einsum path for block-scaled dot.
  if constexpr (std::is_same_v<PartitionedHloMaybeMX, PartitionedHlo>) {
    prioritize_contracting_for_faster_windowed_einsum =
        PrioritizeContractingDimensionsPartitioning(
            dims_mapping, lhs, rhs, output_base_shape, output_sharding, options,
            num_partitions, lhs_non_contracting_partitions,
            rhs_non_contracting_partitions, lhs_contracting_partitions,
            rhs_contracting_partitions, output_lhs_non_contracting_partitions,
            output_rhs_non_contracting_partitions, lhs_batch_partitions,
            rhs_batch_partitions, output_batch_partitions,
            require_matching_devices_to_group, b, conv_window,
            create_sharded_dot, visitor);
  }
  if (!(matching_dims.empty() ||
        prioritize_contracting_for_faster_windowed_einsum)) {
    ABSL_ASSIGN_OR_RETURN(
        auto dot,
        PartitionDotGroupOnNonContractingImpl(
            lhs_matching, lhs_matching ? lhs : rhs, lhs_matching ? rhs : lhs,
            lhs_matching ? lhs_contracting_partitions
                         : rhs_contracting_partitions,
            lhs_matching ? rhs_contracting_partitions
                         : lhs_contracting_partitions,
            matching_dims,
            lhs_matching ? rhs_non_contracting_partitions
                         : lhs_non_contracting_partitions,
            lhs_matching ? output_rhs_non_contracting_partitions
                         : output_lhs_non_contracting_partitions,
            output_base_shape, output_sharding, dims_mapping, num_partitions,
            create_sharded_dot, conv_window, module, original_hlo,
            require_matching_devices_to_group, options, b,
            windowed_dot_general_loops, visitor));
    if (dot) {
      return dot;
    }
  }
  return nullptr;
}

template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDotGroupOnContractingDims(
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    bool require_matching_devices_to_group, SpmdPartitioningVisitor* visitor) {
  const int64_t output_batch_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.batch_dims, DotComponent::OUTPUT);
  const int64_t lhs_contracting_partitions = GetPartitionsForDims(
      lhs.sharding(), dims_mapping.contracting_dims, DotComponent::LHS);
  const int64_t rhs_contracting_partitions = GetPartitionsForDims(
      rhs.sharding(), dims_mapping.contracting_dims, DotComponent::RHS);
  const int64_t output_lhs_non_contracting_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.lhs_non_contracting_dims,
      DotComponent::OUTPUT);
  const int64_t output_rhs_non_contracting_partitions = GetPartitionsForDims(
      output_sharding, dims_mapping.rhs_non_contracting_dims,
      DotComponent::OUTPUT);
  if (lhs_contracting_partitions == rhs_contracting_partitions &&
      lhs_contracting_partitions > 1) {
    ABSL_ASSIGN_OR_RETURN(
        auto dot,
        PartitionDotGroupOnContractingImpl(
            lhs, rhs, dims_mapping.contracting_dims, output_batch_partitions,
            output_lhs_non_contracting_partitions,
            output_rhs_non_contracting_partitions, output_base_shape,
            output_sharding, dims_mapping, num_partitions, create_sharded_dot,
            conv_window, module, original_hlo,
            require_matching_devices_to_group, options, b,
            windowed_dot_general_loops, visitor));
    if (dot) {
      return dot;
    }
  }

  if (lhs_contracting_partitions > 1 && rhs_contracting_partitions > 1) {
    // If part of contracting dims match, try them.
    std::vector<DotConvolutionDimsInfo::DimNums> matching_dims;
    for (const auto& dim : dims_mapping.contracting_dims) {
      int64_t lhs_partitions = ShardCountAtDim(lhs.sharding(), dim.lhs);
      if (lhs_partitions > 1 &&
          lhs_partitions == ShardCountAtDim(rhs.sharding(), dim.rhs)) {
        matching_dims.push_back(dim);
      }
    }
    if (!matching_dims.empty()) {
      ABSL_ASSIGN_OR_RETURN(
          auto dot, PartitionDotGroupOnContractingImpl(
                        lhs, rhs, matching_dims, output_batch_partitions,
                        output_lhs_non_contracting_partitions,
                        output_rhs_non_contracting_partitions,
                        output_base_shape, output_sharding, dims_mapping,
                        num_partitions, create_sharded_dot, conv_window, module,
                        original_hlo, require_matching_devices_to_group,
                        options, b, windowed_dot_general_loops, visitor));
      if (dot) {
        return dot;
      }
    }
  }
  return nullptr;
}

template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDotRemovingOutputPartialReplication(
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    SpmdPartitioningVisitor* visitor) {
  if (lhs.sharding().IsReplicated() && rhs.sharding().IsReplicated() &&
      output_sharding.ReplicateOnLastTileDim()) {
    auto grouped_output = hlo_sharding_util::GroupShardingOnDims(
        output_sharding,
        {static_cast<int64_t>(output_base_shape.dimensions().size())});
    auto inner_state = CreatePerGroupPartitioningState(
        lhs.state(), grouped_output.device_groups, b);
    ABSL_ASSIGN_OR_RETURN(
        auto dot,
        PartitionDot(
            MakePartitionedHloMaybeMX(lhs, lhs.base_shape(), inner_state),
            MakePartitionedHloMaybeMX(rhs, rhs.base_shape(), inner_state),
            output_base_shape, grouped_output.sharding, dims_mapping,
            output_sharding.NumTiles(), create_sharded_dot, conv_window, module,
            original_hlo, options, b, windowed_dot_general_loops, visitor));
    if (dot) {
      return dot;
    }
  }
  return nullptr;
}

// Recursive partitioning function. If there are partial dimensions matching
// in the operands and output, group the devices and recursively partition
// the in-group dot.
template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDot(
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    bool require_matching_devices_to_group,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    SpmdPartitioningVisitor* visitor) {
  // Recursively partition on different types of dimensions.

  // Case 0: Try partition the purely spatially-partitioned convolution with
  // convolution spatial dimension partitioned or depthwise parallel
  // dimension partitioned.
  if constexpr (std::is_same_v<CreateShardedFunctor,
                               CreateShardedConvolutionFunctor>) {
    ABSL_ASSIGN_OR_RETURN(
        std::optional<HloInstruction*> partitioned_conv,
        PartitionConv(lhs, rhs, output_base_shape, output_sharding,
                      dims_mapping, num_partitions, create_sharded_dot,
                      conv_window, module, original_hlo, options, b,
                      windowed_dot_general_loops,
                      require_matching_devices_to_group, visitor));
    if (partitioned_conv.has_value()) {
      return *partitioned_conv;
    }
  }

  HloInstruction* partitioned_dot;

  // Before we find partial matches along the dimensions, invoke base cases
  // where we cannot reshard if mismatch.
  ABSL_ASSIGN_OR_RETURN(
      partitioned_dot,
      PartitionBaseCaseBeforePartialMatch(
          lhs, rhs, output_base_shape, output_sharding, dims_mapping,
          num_partitions, create_sharded_dot, conv_window, module, original_hlo,
          options, b, windowed_dot_general_loops, visitor));
  if (partitioned_dot) {
    return partitioned_dot;
  }

  // Case 1: Group partitions by batch.
  ABSL_ASSIGN_OR_RETURN(
      partitioned_dot,
      PartitionDotGroupOnBatchDims(
          lhs, rhs, output_base_shape, output_sharding, dims_mapping,
          num_partitions, create_sharded_dot, conv_window, module, original_hlo,
          options, b, windowed_dot_general_loops,
          require_matching_devices_to_group, visitor));
  if (partitioned_dot) {
    return partitioned_dot;
  }

  // Case 2: Group partitions by non-contracting dimensions.
  ABSL_ASSIGN_OR_RETURN(
      partitioned_dot,
      PartitionDotGroupOnNonContractingDims(
          lhs, rhs, output_base_shape, output_sharding, dims_mapping,
          num_partitions, create_sharded_dot, conv_window, module, original_hlo,
          options, b, windowed_dot_general_loops,
          require_matching_devices_to_group, visitor));
  if (partitioned_dot) {
    return partitioned_dot;
  }

  // Case 3: Group partitions by contracting dimensions.
  ABSL_ASSIGN_OR_RETURN(
      partitioned_dot,
      PartitionDotGroupOnContractingDims(
          lhs, rhs, output_base_shape, output_sharding, dims_mapping,
          num_partitions, create_sharded_dot, conv_window, module, original_hlo,
          options, b, windowed_dot_general_loops,
          require_matching_devices_to_group, visitor));
  if (partitioned_dot) {
    return partitioned_dot;
  }

  // Case 4: If operands are replicated but output is partially replicated,
  // recursive call with partial replication removed.
  ABSL_ASSIGN_OR_RETURN(
      partitioned_dot,
      PartitionDotRemovingOutputPartialReplication(
          lhs, rhs, output_base_shape, output_sharding, dims_mapping,
          num_partitions, create_sharded_dot, conv_window, module, original_hlo,
          options, b, windowed_dot_general_loops, visitor));
  if (partitioned_dot) {
    return partitioned_dot;
  }

  // We failed to find partial matches. Invoke base cases where we can reshard
  // if mismatch.
  ABSL_ASSIGN_OR_RETURN(
      partitioned_dot,
      PartitionBaseCaseAfterPartialMatch(
          lhs, rhs, output_base_shape, output_sharding, dims_mapping,
          num_partitions, create_sharded_dot, conv_window, module, b));
  if (partitioned_dot) {
    return partitioned_dot;
  }
  return nullptr;
}

bool CanReshardOperandsToMatchOutputSharding(
    const DotConvolutionDimsInfo& dims_mapping,
    const HloSharding& output_sharding, const HloInstruction* original_hlo) {
  if (!dims_mapping.conv_spatial_dims.empty()) {
    return false;
  }
  if (original_hlo == nullptr ||
      original_hlo->opcode() != HloOpcode::kConvolution) {
    return true;
  }
  const bool has_feature_groups = original_hlo->feature_group_count() > 1;
  const bool has_batch_groups = original_hlo->batch_group_count() > 1;
  if (!has_feature_groups && !has_batch_groups) {
    return true;
  }
  // ConvertDimNumsWith{Feature,Batch}GroupCount rewrites the dims mapping with
  // a synthetic group batch dim, which InferDotOperandSharding cannot consume.
  if (absl::c_any_of(dims_mapping.batch_dims,
                     [](const DotConvolutionDimsInfo::DimNums& dim) {
                       return dim.spatial_dim < 0;
                     })) {
    return false;
  }
  const auto& dnums = original_hlo->convolution_dimension_numbers();
  if (ShardCountAtDim(output_sharding, dnums.output_feature_dimension()) > 1) {
    return false;
  }
  if (has_batch_groups &&
      ShardCountAtDim(output_sharding, dnums.output_batch_dimension()) > 1) {
    return false;
  }
  return true;
}

// Reshard the LHS and RHS to match the output sharding.
template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> ReshardLHSRHSToMatchOutputSharding(
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping,
    const CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    SpmdBuilder* b) {
  const bool consider_other_operand = false;
  const bool may_combine_partial_sharding = false;
  const HloSharding infered_lhs_sharding =
      hlo_sharding_util::InferDotOperandSharding(
          &output_sharding, &lhs.sharding(), 0, dims_mapping,
          consider_other_operand, may_combine_partial_sharding);
  const HloSharding infered_rhs_sharding =
      hlo_sharding_util::InferDotOperandSharding(
          &output_sharding, &rhs.sharding(), 1, dims_mapping,
          consider_other_operand, may_combine_partial_sharding);

  return create_sharded_dot(lhs.Reshard(infered_lhs_sharding),
                            rhs.Reshard(infered_rhs_sharding), b, conv_window);
}

template <typename PartitionedHloMaybeMX, typename CreateShardedFunctor>
absl::StatusOr<HloInstruction*> PartitionDot(
    const PartitionedHloMaybeMX& lhs, const PartitionedHloMaybeMX& rhs,
    const Shape& output_base_shape, const HloSharding& output_sharding,
    const DotConvolutionDimsInfo& dims_mapping, int64_t num_partitions,
    CreateShardedFunctor& create_sharded_dot, const Window& conv_window,
    HloModule* module, HloInstruction* original_hlo,
    const SpmdPartitionerOptions& options, SpmdBuilder* b,
    std::vector<SpmdPartitioningVisitor::WindowedDotGeneralLoop>*
        windowed_dot_general_loops,
    SpmdPartitioningVisitor* visitor) {
  // First try partitioning without resharding the groups, then try allow
  // resharding the groups.
  for (bool require_matching_devices_to_group : {true, false}) {
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * try_partition,
        PartitionDot(lhs, rhs, output_base_shape, output_sharding, dims_mapping,
                     num_partitions, create_sharded_dot, conv_window, module,
                     original_hlo, require_matching_devices_to_group, options,
                     b, windowed_dot_general_loops, visitor));
    if (try_partition) {
      return try_partition;
    }
  }

  if (CanReshardOperandsToMatchOutputSharding(dims_mapping, output_sharding,
                                              original_hlo)) {
    return ReshardLHSRHSToMatchOutputSharding(lhs, rhs, output_sharding,
                                              dims_mapping, create_sharded_dot,
                                              conv_window, b);
  }

  // Default action.
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * dot,
      create_sharded_dot(lhs.Replicate(), rhs.Replicate(), b, conv_window));
  dot->set_sharding(HloSharding::Replicate());
  return PartitionedHlo(dot, output_base_shape, lhs.state())
      .Reshard(output_sharding)
      .hlo();
}

}  // namespace

template <typename CreateShardedFunctor>
absl::Status SpmdPartitioningVisitor::HandleDotHelper(
    HloInstruction* hlo, const DotConvolutionDimsInfo& dims_mapping,
    CreateShardedFunctor& create_sharded_dot) {
  if (hlo->sharding().IsSingleDevice()) {
    return DefaultAction(hlo);
  }

  if (hlo->has_sharding() && hlo->sharding().UseNamedShardingLeaf()) {
    hlo->set_sharding(
        HloSharding::V3ToV2Sharding(hlo->sharding().named_sharding()));
  }
  for (int i = 0; i < hlo->operand_count(); ++i) {
    if (hlo->operand(i)->has_sharding() &&
        hlo->operand(i)->sharding().UseNamedShardingLeaf()) {
      hlo->mutable_operand(i)->set_sharding(HloSharding::V3ToV2Sharding(
          hlo->operand(i)->sharding().named_sharding()));
    }
  }

  HloInstruction* partitioned_dot;
  Window conv_window;
  if constexpr (std::is_same_v<CreateShardedFunctor,
                               CreateShardedScaledDotFunctor>) {
    HloCustomCallInstruction* block_scaled_dot =
        Cast<HloCustomCallInstruction>(hlo);
    PartitionedHlo& lhs_operand =
        GetPartitionedHlo(block_scaled_dot->operand(0));
    PartitionedHlo& raw_rhs_operand =
        GetPartitionedHlo(block_scaled_dot->operand(1));
    PartitionedHlo& lhs_scale = GetPartitionedHlo(block_scaled_dot->operand(2));
    PartitionedHlo& raw_rhs_scale =
        GetPartitionedHlo(block_scaled_dot->operand(3));
    // If lhs and rhs are the same instruction, make a copy for rhs.
    const PartitionedHlo& rhs_operand =
        (lhs_operand.hlo() == raw_rhs_operand.hlo())
            ? MakeACopyAndReturnItsPartitionedHlo(raw_rhs_operand, builder())
            : raw_rhs_operand;
    const PartitionedHlo& rhs_scale =
        (lhs_operand.hlo() == raw_rhs_operand.hlo())
            ? MakeACopyAndReturnItsPartitionedHlo(raw_rhs_scale, builder())
            : raw_rhs_scale;

    HloSharding original_output_sharding = hlo->sharding();

    lhs_operand.set_sharding_may_convert_to_v2();
    rhs_operand.set_sharding_may_convert_to_v2();
    lhs_scale.set_sharding_may_convert_to_v2();
    rhs_scale.set_sharding_may_convert_to_v2();

    HloSharding v2_output_sharding = original_output_sharding;
    if (v2_output_sharding.UseNamedShardingLeaf()) {
      v2_output_sharding =
          HloSharding::V3ToV2Sharding(v2_output_sharding.named_sharding());
    }

    // The sharded block-scaled dot infers the block size from the shard shapes,
    // so each shard along the contracting dimension must hold whole blocks.
    // Check against both scales since PartitionDot may reshard one operand to
    // the other's contracting sharding. Otherwise, replicate that dimension.
    const int64_t k_dim = lhs_operand.base_shape().dimensions().size() - 1;
    const int64_t k = lhs_operand.base_shape().dimensions(k_dim);
    auto holds_whole_blocks = [&](const PartitionedHlo& scale,
                                  int64_t k_shards) {
      const int64_t scale_k = scale.base_shape().dimensions(k_dim);
      return scale_k > 0 && k % scale_k == 0 && scale_k % k_shards == 0;
    };
    auto reshard_to_whole_blocks = [&](const PartitionedHlo& operand) {
      if (!operand.sharding().IsTiled()) {
        return operand;
      }
      const int64_t k_shards = ShardCountAtDim(operand.sharding(), k_dim);
      if (k_shards == 1 || (holds_whole_blocks(lhs_scale, k_shards) &&
                            holds_whole_blocks(rhs_scale, k_shards))) {
        return operand;
      }
      return operand.Reshard(
          hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
              operand.sharding(), {k_dim}));
    };
    const PartitionedHlo lhs = reshard_to_whole_blocks(lhs_operand);
    const PartitionedHlo rhs = reshard_to_whole_blocks(rhs_operand);

    PartitionedHloMX lhs_mx(lhs, lhs_scale.Reshard(lhs.sharding()));
    PartitionedHloMX rhs_mx(rhs, rhs_scale.Reshard(rhs.sharding()));

    ABSL_ASSIGN_OR_RETURN(
        partitioned_dot,
        PartitionDot(lhs_mx, rhs_mx, hlo->shape(), v2_output_sharding,
                     dims_mapping, num_partitions_, create_sharded_dot,
                     conv_window, module_, hlo, options_, &b_,
                     &windowed_dot_general_loops_, this));
  } else {
    PartitionedHlo lhs = GetPartitionedHlo(hlo->operand(0));
    PartitionedHlo raw_rhs = GetPartitionedHlo(hlo->operand(1));
    // If lhs and rhs are the same instruction, make a copy for rhs.
    const PartitionedHlo rhs =
        (lhs.hlo() == raw_rhs.hlo())
            ? MakeACopyAndReturnItsPartitionedHlo(raw_rhs, builder())
            : raw_rhs;

    if (hlo->opcode() == HloOpcode::kConvolution) {
      conv_window = hlo->window();
    }

    HloSharding original_output_sharding = hlo->sharding();

    lhs.set_sharding_may_convert_to_v2();
    rhs.set_sharding_may_convert_to_v2();

    HloSharding v2_output_sharding = original_output_sharding;
    if (v2_output_sharding.UseNamedShardingLeaf()) {
      v2_output_sharding =
          HloSharding::V3ToV2Sharding(v2_output_sharding.named_sharding());
    }

    ABSL_ASSIGN_OR_RETURN(
        partitioned_dot,
        PartitionDot(lhs, rhs, hlo->shape(), v2_output_sharding, dims_mapping,
                     num_partitions_, create_sharded_dot, conv_window, module_,
                     hlo, options_, &b_, &windowed_dot_general_loops_, this));
  }
  SetPartitionedHlo(hlo, partitioned_dot);
  return absl::OkStatus();
}

template absl::Status
SpmdPartitioningVisitor::HandleDotHelper<CreateShardedDotFunctor>(
    HloInstruction*, const DotConvolutionDimsInfo&, CreateShardedDotFunctor&);
template absl::Status
SpmdPartitioningVisitor::HandleDotHelper<CreateShardedScaledDotFunctor>(
    HloInstruction*, const DotConvolutionDimsInfo&,
    CreateShardedScaledDotFunctor&);
template absl::Status
SpmdPartitioningVisitor::HandleDotHelper<CreateShardedConvolutionFunctor>(
    HloInstruction*, const DotConvolutionDimsInfo&,
    CreateShardedConvolutionFunctor&);

namespace {

// Finds a cluster of nodes that produce the inputs for `hlo` which only
// depend on small operands, which means the cluster should start with
// broadcasts, constants and iotas. All other internal nodes must be
// non-side-effecting elementwise ops. Returns the set of nodes, and the small
// operands. E.g., for the following graph,
//
//     a -> broadcast -> multiply
//     iota  ---> add--/
//     constant/
//
// FindInputNodesIfOnlyDependOnSmallOperands(multiply) will return
//    <{broadcast, iota, constant, add, multiply}, [a]>.
std::pair<absl::flat_hash_set<HloInstruction*>, std::vector<HloInstruction*>>
FindInputNodesIfOnlyDependOnSmallOperands(HloInstruction* hlo) {
  absl::flat_hash_set<HloInstruction*> nodes_found;
  std::vector<HloInstruction*> new_operands;
  absl::flat_hash_set<const HloInstruction*> new_operands_set;
  std::vector<HloInstruction*> worklist;
  worklist.push_back(hlo);
  while (!worklist.empty()) {
    auto inst = worklist.back();
    worklist.pop_back();
    if (nodes_found.contains(inst)) {
      continue;
    }
    if (inst->opcode() == HloOpcode::kBroadcast ||
        inst->opcode() == HloOpcode::kConstant ||
        inst->opcode() == HloOpcode::kIota) {
      nodes_found.insert(inst);
      for (auto o : inst->operands()) {
        auto res = new_operands_set.emplace(o);
        if (res.second) {
          new_operands.push_back(o);
        }
      }
    } else if (inst->IsElementwise() && !inst->HasSideEffectNoRecurse() &&
               absl::c_all_of(inst->operands(),
                              [inst](const HloInstruction* o) {
                                return ShapeUtil::CompatibleIgnoringElementType(
                                    o->shape(), inst->shape());
                              })) {
      nodes_found.insert(inst);
      for (auto o : inst->operands()) {
        worklist.push_back(o);
      }
    } else {
      nodes_found.clear();
      new_operands.clear();
      break;
    }
  }
  return {std::move(nodes_found), std::move(new_operands)};
}

// Mutates `tuple` in-place by replacing the operand at `replaced_index` with
// `new_operands[0]` and appending the remaining `new_operands` at the end.
absl::Status ReplaceAndAppendTupleElements(
    HloInstruction* tuple, int64_t replaced_index,
    absl::Span<HloInstruction* const> new_operands) {
  CHECK_EQ(tuple->opcode(), HloOpcode::kTuple);
  CHECK_GE(replaced_index, 0);
  CHECK_LT(replaced_index, tuple->operand_count());
  CHECK(!new_operands.empty());
  ABSL_RETURN_IF_ERROR(
      tuple->ReplaceOperandWithDifferentShape(replaced_index, new_operands[0]));
  ShapeUtil::UpdateTupleShape(new_operands[0]->shape(), replaced_index,
                              tuple->mutable_shape());
  tuple->AppendOperands(new_operands.subspan(1));
  for (const HloInstruction* op : new_operands.subspan(1)) {
    ShapeUtil::AppendShapeToTuple(op->shape(), tuple->mutable_shape());
  }
  return absl::OkStatus();
}

// Updates `loop`'s input tuple in-place by replacing the operand at
// `replaced_index` with `new_operands[0]` and appending the remaining
// `new_operands` at the end. Updates the tuple shapes on `loop` and its
// condition and body parameters.
absl::Status ReplaceWhileLoopInputTupleElements(
    HloInstruction* loop, int64_t replaced_index,
    absl::Span<HloInstruction* const> new_operands) {
  HloInstruction* input_tuple = loop->mutable_operand(0);
  ABSL_RETURN_IF_ERROR(
      ReplaceAndAppendTupleElements(input_tuple, replaced_index, new_operands));
  for (HloInstruction* tuple :
       {loop, loop->while_condition()->parameter_instruction(0),
        loop->while_body()->parameter_instruction(0)}) {
    *tuple->mutable_shape() = input_tuple->shape();
  }
  return absl::OkStatus();
}

// Moves a cluster of memory-reducing nodes into the windowed dot-general loop
// on contracting dimensions. Such a loop has a dynamic slice on the
// non-windowed operand. If we move the input nodes into the loop, the
// dynamic-slice could be merged with them by later optimization passes, which
// reduces memory.
//
// small_operands             small_operands
//        |                          |
// input_nodes                loop { |
//        |          =>         input_nodes
// loop { |                          |
//    dynamic-slice             dynamic-slice
//    ...                       ...
// }                          }
//
// Later optimization passes (TpuPadSliceMover) will merge the dynamic slice
// with the input nodes.
absl::Status SinkInputNodesIntoWindowedDotGeneralLoopOnContractingDimensions(
    HloInstruction* loop, int64_t non_windowed_operand_index) {
  auto input_tuple = loop->mutable_operand(0);
  auto old_operand = input_tuple->mutable_operand(non_windowed_operand_index);
  auto input_nodes = FindInputNodesIfOnlyDependOnSmallOperands(old_operand);
  auto to_sink = std::move(input_nodes.first);
  auto new_operands = std::move(input_nodes.second);
  if (to_sink.empty()) {
    return absl::OkStatus();
  }
  if (new_operands.empty()) {
    new_operands.push_back(
        loop->parent()->AddInstruction(HloInstruction::CreateConstant(
            LiteralUtil::Zero(old_operand->shape().element_type()))));
  }
  auto body = loop->while_body();
  auto body_param = body->parameter_instruction(0);
  // Collect old_operand_gtes before creating new GTEs at
  // non_windowed_operand_index.
  std::vector<HloInstruction*> old_operand_gtes;
  for (HloInstruction* u : body_param->users()) {
    if (u->opcode() == HloOpcode::kGetTupleElement &&
        u->tuple_index() == non_windowed_operand_index) {
      old_operand_gtes.push_back(u);
    }
  }
  const int64_t new_operands_start_index = input_tuple->operand_count();
  // Replace the old operand at non_windowed_operand_index with new_operands[0]
  // and append the remaining small operands as flat elements at the end of the
  // loop tuple.
  ABSL_RETURN_IF_ERROR(ReplaceWhileLoopInputTupleElements(
      loop, non_windowed_operand_index, new_operands));

  // Create nodes inside the loop body.
  std::vector<HloInstruction*> worklist;
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> outside_to_inside;
  auto add_users_if_available = [&](HloInstruction* inst) {
    for (auto u : inst->users()) {
      if (!outside_to_inside.contains(u) && to_sink.contains(u) &&
          absl::c_all_of(u->operands(), [&](const HloInstruction* o) {
            return outside_to_inside.contains(o);
          })) {
        worklist.push_back(u);
      }
    }
  };
  std::vector<HloInstruction*> new_operand_gtes_inside(new_operands.size());
  for (int64_t i = 0; i < new_operands.size(); ++i) {
    const int64_t tuple_index = (i == 0) ? non_windowed_operand_index
                                         : (new_operands_start_index + i - 1);
    new_operand_gtes_inside[i] =
        body->AddInstruction(HloInstruction::CreateGetTupleElement(
            new_operands[i]->shape(), body_param, tuple_index));
    outside_to_inside[new_operands[i]] = new_operand_gtes_inside[i];
    add_users_if_available(new_operands[i]);
  }
  // HLOs to sink without operands.
  std::vector<HloInstruction*> nullaries_to_sink;
  for (auto inst : to_sink) {
    if (inst->operand_count() == 0) {
      nullaries_to_sink.push_back(inst);
    }
  }
  // Sort nullaries_to_sink to make it deterministic.
  absl::c_sort(nullaries_to_sink,
               [](const HloInstruction* a, const HloInstruction* b) {
                 return a->unique_id() < b->unique_id();
               });
  worklist.reserve(nullaries_to_sink.size());
  for (auto inst : nullaries_to_sink) {
    worklist.push_back(inst);
  }
  while (!worklist.empty()) {
    auto inst = worklist.back();
    worklist.pop_back();
    std::vector<HloInstruction*> inst_new_operands(inst->operand_count());
    for (int64_t i = 0; i < inst->operand_count(); ++i) {
      inst_new_operands[i] = outside_to_inside[inst->operand(i)];
    }
    outside_to_inside[inst] = body->AddInstruction(
        inst->CloneWithNewOperands(inst->shape(), inst_new_operands));
    add_users_if_available(inst);
  }
  TF_RET_CHECK(outside_to_inside.contains(old_operand));

  ABSL_RETURN_IF_ERROR(ReplaceAndAppendTupleElements(body->root_instruction(),
                                                non_windowed_operand_index,
                                                new_operand_gtes_inside));

  for (HloInstruction* ou : old_operand_gtes) {
    ABSL_RETURN_IF_ERROR(ou->ReplaceAllUsesWith(outside_to_inside[old_operand]));
    ABSL_RETURN_IF_ERROR(body->RemoveInstruction(ou));
  }
  return absl::OkStatus();
}

// Checks a condition holds true for all recursive operands of an hlo.
bool CheckOperandsRecursive(
    const HloInstruction* hlo,
    absl::FunctionRef<bool(const HloInstruction*)> check) {
  std::deque<const HloInstruction*> worklist;
  worklist.push_front(hlo);
  while (!worklist.empty()) {
    auto inst = worklist.back();
    worklist.pop_back();
    for (HloInstruction* operand : inst->operands()) {
      if (!check(operand)) {
        return false;
      }
      worklist.push_front(operand);
    }
  }
  return true;
}

// Moves a cluster of memory-reducing nodes (with reduce nodes at the end)
// into the windowed dot-general loop on non-contracting dimensions. Such a
// loop has a dynamic-update-slice at the output. If we move the user nodes
// into the loop and before the dynamic-update-slice, the user nodes can
// operate on smaller shapes, which reduces memory.
//
// small_operands                   small_operands
//  | |                 =>                  | |
//  | |  loop {                     loop {  | |
//  | |    conv                             | broadcast      conv
//  | |      |                              |     |           /
//  | | dynamic-update-slice                |  dynamic-slice /
//  | |         |                           |     |         /
//  | |  }      |                           |  multiply-----
//  |broadcast  /                           |    /
//  | |        /                            reduce
//  |multiply--                             |
//  \ |                                dynamic-update-slice
//   reduce                         }
//
// Later optimization passes (TpuPadSliceMover) will merge the dynamic slice
// with the input nodes (broadcast).
absl::Status MoveUsersIntoWindowedDotGeneralLoopOnNonContractingDimensions(
    HloInstruction* loop) {
  CHECK_EQ(loop->user_count(), 1);
  // There should be a single direct user of the while loop, which is the
  // gte for the dot output.
  auto* user_gte = loop->users().front();
  CHECK_EQ(user_gte->opcode(), HloOpcode::kGetTupleElement);
  const int64_t old_output_index = user_gte->tuple_index();
  CHECK_EQ(old_output_index, 2);
  auto* computation = loop->parent();

  // Find the reduce outputs and the input nodes they depend on, if input
  // nodes only have small operands.
  absl::flat_hash_set<HloInstruction*> to_move;
  std::vector<HloInstruction*> new_operands;
  absl::flat_hash_set<const HloInstruction*> new_operands_set;
  std::vector<HloInstruction*> reduce_outputs;
  std::vector<HloInstruction*> worklist;
  Shape padded_shape = user_gte->shape();
  Shape unpadded_shape = user_gte->shape();
  auto* original_output = user_gte;

  if (user_gte->user_count() == 1 &&
      user_gte->users().back()->opcode() == HloOpcode::kSlice) {
    original_output = user_gte->users().back();
    unpadded_shape = original_output->shape();
  }
  for (auto* u : original_output->users()) {
    worklist.push_back(u);
  }
  to_move.insert(original_output);
  while (!worklist.empty()) {
    auto* inst = worklist.back();
    worklist.pop_back();
    if (to_move.contains(inst)) {
      continue;
    }
    // We only support reduces with simple reduction function, since we may
    // need to accumulate across iterations manually.
    if (inst->opcode() == HloOpcode::kReduce &&
        inst->to_apply()->instruction_count() == 3 &&
        inst->to_apply()->num_parameters() == 2 &&
        inst->to_apply()->root_instruction()->IsElementwise()) {
      to_move.insert(inst);
      auto* other_operand = inst->mutable_operand(1);
      auto res = new_operands_set.emplace(other_operand);
      if (res.second) {
        new_operands.push_back(other_operand);
      }
      reduce_outputs.push_back(inst);
    } else if (inst != computation->root_instruction() &&
               inst->user_count() > 0 && inst->IsElementwise() &&
               !inst->HasSideEffectNoRecurse() &&
               absl::c_all_of(inst->operands(),
                              [inst](const HloInstruction* o) {
                                return ShapeUtil::CompatibleIgnoringElementType(
                                    o->shape(), inst->shape());
                              })) {
      // For an elementwise op, we need to make sure that they depend on only
      // nodes already in to_move and nodes with small operands.
      bool can_include = true;
      for (auto* operand : inst->operands()) {
        if (to_move.contains(operand)) {
          continue;
        }
        auto find_result = FindInputNodesIfOnlyDependOnSmallOperands(operand);
        if (find_result.first.empty()) {
          can_include = false;
          break;
        }
        for (auto* n : find_result.first) {
          to_move.insert(n);
        }
        for (auto* new_operand : find_result.second) {
          auto res = new_operands_set.insert(new_operand);
          if (res.second) {
            new_operands.push_back(new_operand);
          }
        }
      }
      if (!can_include) {
        to_move.clear();
        break;
      }
      to_move.insert(inst);
      for (auto* u : inst->users()) {
        worklist.push_back(u);
      }
    } else {
      to_move.clear();
      break;
    }
  }
  // If nothing is found, to_move could contain only original_output, or
  // cleared by the above code.
  if (to_move.size() <= 1) {
    return absl::OkStatus();
  }

  // If there is a reduce that's dependent of another reduce, then we can't do
  // code motion, as it will create a circular dependencies.
  if (reduce_outputs.size() > 10) {
    // When there are many reduces, it might be faster to build a reachibility
    // map, and then check pair-wise reachability.
    auto reachability = HloReachabilityMap::Build(computation);
    for (const HloInstruction* reduce : reduce_outputs) {
      for (const HloInstruction* other_reduce : reduce_outputs) {
        if (reduce != other_reduce &&
            reachability->IsReachable(reduce, other_reduce)) {
          return absl::OkStatus();
        }
      }
    }
  } else if (reduce_outputs.size() > 1) {
    // When there are only few reduces, we can do traversal to check dependency.
    for (const HloInstruction* reduce : reduce_outputs) {
      auto reduce_outputs_do_not_contain = [&](const HloInstruction* inst) {
        return !absl::c_linear_search(reduce_outputs, inst);
      };
      if (!CheckOperandsRecursive(reduce, reduce_outputs_do_not_contain)) {
        return absl::OkStatus();
      }
    }
  }

  // We will replace the original loop output with reduce-shape outputs.
  // Create the initial buffers before the loop.
  for (auto* out : reduce_outputs) {
    Shape padded_out_shape = out->shape();
    int64_t operand_dim = 0;
    int64_t output_dim = 0;
    while (output_dim < padded_out_shape.dimensions().size()) {
      if (absl::c_linear_search(out->dimensions(), operand_dim)) {
        // Dimension colapsed.
        ++operand_dim;
        continue;
      }
      // Kept dimensions have the same size of the padded shape.
      padded_out_shape.set_dimensions(output_dim,
                                      padded_shape.dimensions(operand_dim));
      ++operand_dim;
      ++output_dim;
    }
    auto* broadcast =
        computation->AddInstruction(HloInstruction::CreateBroadcast(
            padded_out_shape, out->mutable_operand(1), {}));
    new_operands.push_back(broadcast);
  }

  const int64_t new_operands_start_index = loop->operand(0)->operand_count();
  // Replace the old output slot with new_operands[0] and append the remaining
  // small operands and reduce-shape result buffers as flat elements at the end
  // of the loop tuple.
  ABSL_RETURN_IF_ERROR(
      ReplaceWhileLoopInputTupleElements(loop, old_output_index, new_operands));
  auto* body = loop->while_body();
  auto* body_param = body->parameter_instruction(0);
  auto* body_root = body->root_instruction();
  CHECK_EQ(body_root->opcode(), HloOpcode::kTuple);

  // Represents a cluster that's associated to a single dynamic-update-slice op,
  // which should be moved to inside of the windowed dot-general loop. There
  // might be multiple clusters associated with multiple dynamic-update-slice
  // ops which all need moving.
  struct MotionCluster {
    HloInstruction* dus;
    absl::flat_hash_map<const HloInstruction*, HloInstruction*>
        outside_to_inside;
    std::vector<HloInstruction*> slice_offsets;
  };

  std::vector<MotionCluster> motion_clusters;

  // The elementwise nodes will be created with sliced shape. The original
  // loop output corresponds to the dynamic-update-slice's update slice.
  {
    HloInstruction* dus = body_root->mutable_operand(old_output_index);
    while (dus->opcode() == HloOpcode::kDynamicUpdateSlice) {
      motion_clusters.emplace_back();
      motion_clusters.back().dus = dus;
      motion_clusters.back().outside_to_inside[original_output] =
          dus->mutable_operand(1);
      motion_clusters.back().slice_offsets.reserve(
          padded_shape.dimensions().size());
      for (int64_t i = 0; i < padded_shape.dimensions().size(); ++i) {
        motion_clusters.back().slice_offsets.push_back(
            motion_clusters.back().dus->mutable_operand(i + 2));
      }
      dus = dus->mutable_operand(0);
    }
  }
  // This is at least one cluster that needs moving.
  CHECK_GE(motion_clusters.size(), 1);
  MotionCluster& base_motion_cluster = motion_clusters[0];

  worklist.clear();
  auto add_users_if_available = [&](HloInstruction* inst) {
    for (auto* u : inst->users()) {
      if (!base_motion_cluster.outside_to_inside.contains(u) &&
          to_move.contains(u) &&
          absl::c_all_of(u->operands(), [&](const HloInstruction* o) {
            return base_motion_cluster.outside_to_inside.contains(o);
          })) {
        worklist.push_back(u);
      }
    }
  };

  for (int64_t i = 0; i < new_operands.size(); ++i) {
    const int64_t tuple_index =
        (i == 0) ? old_output_index : (new_operands_start_index + i - 1);
    auto* operand_gte =
        body->AddInstruction(HloInstruction::CreateGetTupleElement(
            new_operands[i]->shape(), body_param, tuple_index));
    for (MotionCluster& motion_cluster : motion_clusters) {
      motion_cluster.outside_to_inside[new_operands[i]] = operand_gte;
    }
    add_users_if_available(new_operands[i]);
  }
  add_users_if_available(original_output);

  // Now create the moved nodes inside the loop body.
  auto get_slice = [&](HloInstruction* padded,
                       absl::Span<HloInstruction* const> slice_offsets,
                       HloInstruction* dus) {
    return body->AddInstruction(HloInstruction::CreateDynamicSlice(
        ShapeUtil::ChangeElementType(dus->operand(1)->shape(),
                                     padded->shape().element_type()),
        padded, slice_offsets, dus->operand(1)->shape().dimensions()));
  };
  // Helper functions to create nodes with small operands.
  auto add_broadcast = [&](const HloInstruction* broadcast) {
    Shape padded_operand_shape = broadcast->operand(0)->shape();
    for (int64_t i = 0; i < broadcast->dimensions().size(); ++i) {
      padded_operand_shape.set_dimensions(
          i, padded_shape.dimensions(broadcast->dimensions(i)));
    }
    auto* padded_operand = spmd::PadToShape(
        base_motion_cluster.outside_to_inside[broadcast->operand(0)],
        padded_operand_shape, body);
    auto* inside_broadcast =
        body->AddInstruction(broadcast->CloneWithNewOperands(
            ShapeUtil::ChangeElementType(padded_shape,
                                         padded_operand_shape.element_type()),
            {padded_operand}));
    for (MotionCluster& motion_cluster : motion_clusters) {
      motion_cluster.outside_to_inside[broadcast] = get_slice(
          inside_broadcast, motion_cluster.slice_offsets, motion_cluster.dus);
    }
  };
  auto add_iota = [&](const HloInstruction* iota) {
    auto* inside_iota = body->AddInstruction(iota->CloneWithNewOperands(
        ShapeUtil::ChangeElementType(padded_shape,
                                     iota->shape().element_type()),
        {}));
    for (MotionCluster& motion_cluster : motion_clusters) {
      motion_cluster.outside_to_inside[iota] = get_slice(
          inside_iota, motion_cluster.slice_offsets, motion_cluster.dus);
    }
  };
  auto add_constant = [&](const HloInstruction* constant) {
    auto* constant_clone = body->AddInstruction(constant->Clone());
    auto* inside_constant =
        spmd::PadToShape(constant_clone,
                         ShapeUtil::ChangeElementType(
                             padded_shape, constant->shape().element_type()),
                         body);
    for (MotionCluster& motion_cluster : motion_clusters) {
      motion_cluster.outside_to_inside[constant] = get_slice(
          inside_constant, motion_cluster.slice_offsets, motion_cluster.dus);
    }
  };
  auto add_other_inst = [&](const HloInstruction* inst) {
    std::vector<HloInstruction*> operands_inside(inst->operand_count());
    for (MotionCluster& motion_cluster : motion_clusters) {
      for (int64_t i = 0; i < operands_inside.size(); ++i) {
        operands_inside[i] = motion_cluster.outside_to_inside[inst->operand(i)];
      }
      motion_cluster.outside_to_inside[inst] =
          body->AddInstruction(inst->CloneWithNewOperands(
              ShapeUtil::ChangeElementType(
                  motion_cluster.dus->operand(1)->shape(),
                  inst->shape().element_type()),
              operands_inside));
    }
  };

  while (!worklist.empty()) {
    auto* inst = worklist.back();
    worklist.pop_back();
    if (absl::c_all_of(motion_clusters,
                       [inst](const MotionCluster& motion_cluster) {
                         return motion_cluster.outside_to_inside.contains(inst);
                       })) {
      continue;
    }
    if (inst->opcode() == HloOpcode::kBroadcast) {
      add_broadcast(inst);
    } else if (inst->opcode() == HloOpcode::kIota) {
      add_iota(inst);
    } else if (inst->opcode() == HloOpcode::kConstant) {
      add_constant(inst);
    } else if (inst->opcode() == HloOpcode::kReduce) {
      // This is an output, for which we has special handling later.
    } else if (inst->IsElementwise()) {
      add_other_inst(inst);
    } else {
      // Skip cloning other non-elementwise ops.
    }
    add_users_if_available(inst);
  }
  std::vector<HloInstruction*> new_outputs_inside(new_operands.size());
  for (int64_t i = 0; i < new_outputs_inside.size(); ++i) {
    new_outputs_inside[i] =
        base_motion_cluster.outside_to_inside[new_operands[i]];
  }

  // Now create the reduce outputs inside of the loop.
  for (int64_t i = 0; i < reduce_outputs.size(); ++i) {
    auto* reduce_outside = reduce_outputs[i];
    CHECK_EQ(reduce_outside->opcode(), HloOpcode::kReduce);
    int64_t index_in_operand = new_operands.size() - reduce_outputs.size() + i;
    auto* last_iter_result =
        base_motion_cluster.outside_to_inside[new_operands[index_in_operand]];

    auto create_inside_reduce =
        [&](absl::flat_hash_map<const HloInstruction*, HloInstruction*>&
                outside_to_inside,
            absl::Span<HloInstruction* const> slice_offsets,
            HloInstruction* last_iter_result)
        -> absl::StatusOr<HloInstruction*> {
      HloInstruction* operand0 = outside_to_inside[reduce_outside->operand(0)];
      HloInstruction* operand1 = outside_to_inside[reduce_outside->operand(1)];
      ABSL_ASSIGN_OR_RETURN(Shape reduce_shape,
                       ShapeInference::InferReduceShape(
                           {&operand0->shape(), &operand1->shape()},
                           reduce_outside->dimensions(),
                           reduce_outside->to_apply()->ComputeProgramShape()));
      *reduce_shape.mutable_layout() = reduce_outside->shape().layout();
      std::vector<HloInstruction*> reduce_dus_offsets;
      // If any collapsed dimension is windowed, we need to accumulate with last
      // iteration's result. If such a dimension has padding, we also need to
      // mask off invalid data.
      bool needs_accumulate = false;
      std::vector<int64_t> dims_to_mask;
      for (int64_t i = 0; i < slice_offsets.size(); ++i) {
        if (absl::c_linear_search(reduce_outside->dimensions(), i)) {
          if (reduce_outside->operand(0)->shape().dimensions(i) !=
              operand0->shape().dimensions(i)) {
            needs_accumulate = true;
            if (unpadded_shape.dimensions(i) != padded_shape.dimensions(i)) {
              dims_to_mask.push_back(i);
            }
          }
          continue;
        }
        reduce_dus_offsets.push_back(slice_offsets[i]);
      }
      // Mask off invalid data in collapsed dimensions.
      for (int64_t dim : dims_to_mask) {
        int64_t dim_size = reduce_outside->operand(0)->shape().dimensions(dim);
        HloInstruction* slice_offset = slice_offsets[dim];
        PrimitiveType index_type =
            (dim_size >= std::numeric_limits<int32_t>::max() ||
             padded_shape.dimensions(dim) >=
                 std::numeric_limits<int32_t>::max() ||
             slice_offset->shape().element_type() == S64)
                ? S64
                : S32;
        auto* iota = body->AddInstruction(HloInstruction::CreateIota(
            ShapeUtil::ChangeElementType(operand0->shape(), index_type), dim));
        if (slice_offset->shape().element_type() != index_type) {
          slice_offset = body->AddInstruction(HloInstruction::CreateConvert(
              ShapeUtil::MakeShape(index_type, {}), slice_offset));
        }
        auto* add = body->AddInstruction(HloInstruction::CreateBinary(
            iota->shape(), HloOpcode::kAdd, iota,
            body->AddInstruction(HloInstruction::CreateBroadcast(
                iota->shape(), slice_offset, {}))));
        auto* limit = body->AddInstruction(HloInstruction::CreateBroadcast(
            iota->shape(),
            body->AddInstruction(HloInstruction::CreateConstant(
                LiteralUtil::CreateR0(index_type, dim_size))),
            {}));
        auto* compare = body->AddInstruction(HloInstruction::CreateCompare(
            ShapeUtil::ChangeElementType(iota->shape(), PRED), add, limit,
            ComparisonDirection::kLt));
        operand0 = body->AddInstruction(HloInstruction::CreateTernary(
            operand0->shape(), HloOpcode::kSelect, compare, operand0,
            body->AddInstruction(HloInstruction::CreateBroadcast(
                operand0->shape(), operand1, {}))));
      }
      auto* output_inside =
          body->AddInstruction(reduce_outside->CloneWithNewOperands(
              reduce_shape, {operand0, operand1}));
      // Accumulate with previous results if needed.
      if (needs_accumulate) {
        auto* input_slice =
            body->AddInstruction(HloInstruction::CreateDynamicSlice(
                output_inside->shape(), last_iter_result, reduce_dus_offsets,
                output_inside->shape().dimensions()));
        output_inside = body->AddInstruction(HloInstruction::CreateBinary(
            output_inside->shape(),
            reduce_outside->to_apply()->root_instruction()->opcode(),
            output_inside, input_slice));
      }
      // Dynamic-update-slice if needed.
      if (!ShapeUtil::Compatible(output_inside->shape(),
                                 last_iter_result->shape())) {
        output_inside =
            body->AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
                last_iter_result->shape(), last_iter_result, output_inside,
                reduce_dus_offsets));
      }
      return output_inside;
    };
    for (MotionCluster& motion_cluster : motion_clusters) {
      ABSL_ASSIGN_OR_RETURN(
          last_iter_result,
          create_inside_reduce(motion_cluster.outside_to_inside,
                               motion_cluster.slice_offsets, last_iter_result));
    }
    new_outputs_inside[index_in_operand] = last_iter_result;
  }

  // Body output.
  ABSL_RETURN_IF_ERROR(ReplaceAndAppendTupleElements(body_root, old_output_index,
                                                new_outputs_inside));
  ABSL_RETURN_IF_ERROR(
      body->RemoveInstructionAndUnusedOperands(base_motion_cluster.dus));
  // Replace uses of the reduces outside the loop.
  for (int64_t i = 0; i < reduce_outputs.size(); ++i) {
    int64_t index_in_operand = new_operands.size() - reduce_outputs.size() + i;
    const int64_t tuple_index =
        (index_in_operand == 0)
            ? old_output_index
            : (new_operands_start_index + index_in_operand - 1);
    auto* new_output =
        computation->AddInstruction(HloInstruction::CreateGetTupleElement(
            new_outputs_inside[index_in_operand]->shape(), loop, tuple_index));
    if (!ShapeUtil::Compatible(new_output->shape(),
                               reduce_outputs[i]->shape())) {
      new_output = computation->AddInstruction(HloInstruction::CreateSlice(
          reduce_outputs[i]->shape(), new_output,
          std::vector<int64_t>(new_output->shape().dimensions().size(), 0),
          reduce_outputs[i]->shape().dimensions(),
          std::vector<int64_t>(new_output->shape().dimensions().size(), 1)));
    }
    ABSL_RETURN_IF_ERROR(reduce_outputs[i]->ReplaceAllUsesWith(new_output));
    ABSL_RETURN_IF_ERROR(
        computation->RemoveInstructionAndUnusedOperands(reduce_outputs[i]));
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status SpmdPartitioningVisitor::DoCodeMotionForWindowedDotGeneralLoops() {
  for (auto& loop : windowed_dot_general_loops_) {
    if (loop.windowed_in_contracting_dims || loop.windowed_in_batch_dims ||
        loop.operands_sharded_at_contracting_dims) {
      // We have a dynamic-slice for the non-windowed operand in
      // batch/contracting-dim/noncontracting-dim windowed dot-general. So
      // moving the broadcast/iota/elementwise ops into the loop could help
      // reduce memory via fusion.
      ABSL_RETURN_IF_ERROR(
          SinkInputNodesIntoWindowedDotGeneralLoopOnContractingDimensions(
              loop.while_loop, 1 - loop.windowed_operand));
    }
    // Currently unrolled loop does not support this optimization.
    if (!loop.windowed_in_contracting_dims &&
        !loop.operands_sharded_at_contracting_dims) {
      // We have a dynamic-update-slice for the output in
      // batch/non-contracting-dim windowed dot-general. So moving reduce ops
      // into the loop could help reduce memory.
      ABSL_RETURN_IF_ERROR(
          MoveUsersIntoWindowedDotGeneralLoopOnNonContractingDimensions(
              loop.while_loop));
    }
  }
  return absl::OkStatus();
}

}  // namespace spmd
}  // namespace xla
