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

#include "xla/backends/gpu/hlo/transforms/collectives/dot_reduce_scatter_rewriter.h"

#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/collective_combiner_utils.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {
// Put the batch, all contracting dimensions in dot order, and one free
// dimension into [experts, tokens, features].
std::vector<int64_t> OperandOrder(const HloDotInstruction* dot, int operand) {
  const auto& d = dot->dot_dimension_numbers();
  const auto& b =
      operand == 0 ? d.lhs_batch_dimensions() : d.rhs_batch_dimensions();
  const auto& k = operand == 0 ? d.lhs_contracting_dimensions()
                               : d.rhs_contracting_dimensions();
  const auto& shape = dot->operand(operand)->shape();
  if (b.size() != 1 || k.empty() || shape.dimensions().size() != 2 + k.size()) {
    return {};
  }
  std::vector<int64_t> order{b[0]};
  order.insert(order.end(), k.begin(), k.end());
  for (int64_t i = 0; i < shape.dimensions().size(); ++i) {
    if (!absl::c_linear_search(order, i)) {
      order.push_back(i);
      break;
    }
  }
  return order;
}
HloInstruction* Transpose(HloInstruction* input,
                          const std::vector<int64_t>& perm) {
  if (absl::c_is_sorted(perm)) {
    return input;
  }
  return input->parent()->AddInstruction(HloInstruction::CreateTranspose(
      ShapeUtil::PermuteDimensions(perm, input->shape()), input, perm));
}
HloInstruction* Reshape(HloInstruction* input,
                        std::initializer_list<int64_t> dims) {
  return input->parent()->AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(input->shape().element_type(), dims), input));
}

absl::StatusOr<bool> Eligible(const HloReduceScatterInstruction* rs,
                              const HloDotInstruction* dot,
                              int64_t partitions) {
  if (!dot || rs->operand_count() != 1) {
    return false;
  }
  const PrimitiveType type = rs->shape().element_type();
  if (type != BF16 && type != F16 && type != F32 && type != F64) {
    return false;
  }
  if (dot->shape().element_type() != type ||
      rs->shape().dimensions().size() != 3 || rs->scatter_dimension() < 1 ||
      rs->scatter_dimension() > 2 || !rs->use_global_device_ids() ||
      !rs->channel_id() || rs->constrain_layout() ||
      rs->HasControlDependencies() || dot->HasControlDependencies() ||
      dot->user_count() != 1 || dot->operand_count() != 2 ||
      dot->precision_config().algorithm() != PrecisionConfig::ALG_UNSET ||
      dot->sparsity_config().ByteSizeLong() ||
      dot->block_scaling_config().ByteSizeLong() ||
      MatchReductionComputation(rs->to_apply()) != ReductionKind::SUM) {
    return false;
  }
  // These annotations describe the collective's execution, not just its value.
  // Copying them to the replacement dot would not preserve the user's intent
  // for the new collectives, which can also be shared by multiple gradients.
  for (absl::string_view attribute : std::initializer_list<absl::string_view>{
           kCombinerKeyAttr, kCollectiveGroupKeyAttr, kXlaSchedulingGroupIdAttr,
           kXlaStreamAnnotationAttr, kCollectiveCommunicationDomainAttr,
           kIsPipelineableAttr, kCollectiveStreamAttrName,
           kXlaSchedulingGroupDeepPipelineAttr, kXlaComputeTypeAttr}) {
    if (rs->has_frontend_attribute(attribute)) {
      return false;
    }
  }
  // Domain legalization moves the frontend annotation into backend config
  // before this pass. Shared exchanges cannot inherit per-collective execution
  // constraints without also constraining other gradients that reuse them.
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig config,
                   rs->backend_config<GpuBackendConfig>());
  if (config.has_collective_backend_config()) {
    // UpdateCollectiveAttributes preserves SPMD provenance on the exchanges.
    auto* collective_config = config.mutable_collective_backend_config();
    collective_config->clear_is_spmd_generated();
    if (collective_config->ByteSizeLong() == 0) {
      config.clear_collective_backend_config();
    }
  }
  // The replacement instructions start with default backend configs.
  if (config.ByteSizeLong() != 0) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig dot_config,
                   dot->backend_config<GpuBackendConfig>());
  if (dot_config.ByteSizeLong() != 0) {
    return false;
  }
  const auto& device_list = *rs->device_list();
  if (device_list.num_replica_groups() != 1 ||
      device_list.num_devices_per_group() != partitions) {
    return false;
  }
  int64_t partition = 0;
  for (int64_t replica_id :
       device_list.replica_groups().front().replica_ids()) {
    if (replica_id != partition++) {
      return false;
    }
  }
  for (auto* operand : dot->operands()) {
    if (!operand->shape().is_static() ||
        operand->shape().element_type() != type ||
        ShapeUtil::ElementsIn(operand->shape()) == 0) {
      return false;
    }
  }
  return true;
}

struct ExchangeKey {
  int64_t input_id;
  std::vector<int64_t> order;
  bool is_split;

  bool operator==(const ExchangeKey&) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const ExchangeKey& key) {
    return H::combine(std::move(h), key.input_id, key.order, key.is_split);
  }
};

struct Exchange {
  HloInstruction* operand;
  HloInstruction* collective;
};

void UpdateCollectiveAttributes(HloInstruction* collective,
                                HloInstruction* rs) {
  const bool spmd_generated =
      IsSpmdGenerated(*collective) || IsSpmdGenerated(*rs);
  collective->set_frontend_attributes(
      MergeFrontendAttributes({collective, rs}));
  // Shared exchanges retain provenance from any contributing gradient. Do not
  // leave a merged "false,true" string that IsSpmdGenerated cannot recognize.
  if (spmd_generated) {
    collective->set_frontend_attribute(kSpmdGeneratedAttr, "true");
  }
}

// Model logical bytes sent per partition. A reduce-scatter sends one output
// shard to each peer. In the rewrite each peer receives one slice of the split
// operand and a full copy of the other operand. Charge both collectives even
// if another gradient might reuse an exchange.
bool IsProfitable(const HloDotInstruction& dot, int split, int64_t group_size) {
  const double scatter_elements_per_peer =
      ShapeUtil::ElementsIn(dot.shape()) / group_size;
  const double split_elements_per_peer =
      ShapeUtil::ElementsIn(dot.operand(split)->shape()) / group_size;
  const double exchange_elements_per_peer =
      split_elements_per_peer +
      ShapeUtil::ElementsIn(dot.operand(1 - split)->shape());
  const double bytes_saved =
      (scatter_elements_per_peer - exchange_elements_per_peer) *
      (group_size - 1) *
      ShapeUtil::ByteSizeOfPrimitiveType(dot.shape().element_type());
  // Require a fourfold reduction in logical traffic to leave headroom for the
  // second collective launch, operand repacking, and the changed GEMM shape.
  // A small byte saving alone does not imply a faster execution, even when
  // all devices are in one NVLink slice.
  constexpr int64_t kMinBytesSavedPerPartition = 128 * 1024 * 1024;
  constexpr double kMinFractionSaved = 0.75;
  return bytes_saved >= kMinBytesSavedPerPartition &&
         exchange_elements_per_peer <=
             scatter_elements_per_peer * (1 - kMinFractionSaved);
}
}  // namespace

absl::StatusOr<bool> DotReduceScatterRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const int64_t group_size = module->config().num_partitions();
  if (group_size < 2 || module->config().replica_count() != 1) {
    return false;
  }
  int64_t next_channel = 0;
  bool changed = false;
  for (auto* comp : module->MakeNonfusionComputations(execution_threads)) {
    // The pass only accepts the full, ordered partition group. Share exchanges
    // of an identical operand with identical logical axes in this computation.
    absl::flat_hash_map<ExchangeKey, Exchange> exchanges;
    for (auto* inst : comp->MakeInstructionPostOrder()) {
      auto* rs = DynCast<HloReduceScatterInstruction>(inst);
      if (!rs) {
        continue;
      }
      auto* dot = DynCast<HloDotInstruction>(rs->mutable_operand(0));
      ABSL_ASSIGN_OR_RETURN(bool eligible, Eligible(rs, dot, group_size));
      if (!eligible) {
        continue;
      }
      std::vector<int64_t> order[2] = {OperandOrder(dot, 0),
                                       OperandOrder(dot, 1)};
      if (order[0].empty() || order[1].empty()) {
        continue;
      }
      const int split = rs->scatter_dimension() - 1;
      const auto& shape = dot->shape();
      const int64_t e = shape.dimensions(0);
      const int64_t f[] = {shape.dimensions(1), shape.dimensions(2)};
      // The target is expert weight gradients: many small per-expert matmuls
      // whose few tokens make the operand exchange cheaper than the
      // reduce-scatter. Unit-batch gradients were not evaluated.
      if (e == 1 || f[split] % group_size != 0 ||
          !IsProfitable(*dot, split, group_size)) {
        continue;
      }
      const int64_t tokens =
          ShapeUtil::ElementsIn(dot->operand(0)->shape()) / e / f[0];
      // Avoid scanning the module for channel IDs when every candidate is
      // skipped.
      if (!changed) {
        next_channel = hlo_query::NextChannelId(*module);
      }
      HloInstruction* operands[2];
      for (int i = 0; i < 2; ++i) {
        HloInstruction* input = dot->mutable_operand(i);
        const bool is_split = i == split;
        ExchangeKey key{input->unique_id(), std::move(order[i]), is_split};
        auto it = exchanges.find(key);
        if (it != exchanges.end()) {
          operands[i] = it->second.operand;
          UpdateCollectiveAttributes(it->second.collective, rs);
          continue;
        }
        auto* x = Reshape(Transpose(input, key.order), {e, tokens, f[i]});
        HloInstruction* collective;
        if (is_split) {
          int64_t shard = f[i] / group_size;
          // [destination, expert, token, feature/shard] becomes indexed by
          // sender after all-to-all. Pack senders into the dot's token axis.
          auto* packed = Transpose(Reshape(x, {e, tokens, group_size, shard}),
                                   {2, 0, 1, 3});
          HloInstruction* received =
              comp->AddInstruction(HloInstruction::CreateAllToAll(
                  packed->shape(), {packed}, rs->device_list(), false,
                  next_channel++, 0));
          received->set_metadata(rs->metadata());
          collective = received;
          operands[i] = Reshape(Transpose(received, {1, 0, 2, 3}),
                                {e, group_size * tokens, shard});
        } else {
          HloInstruction* gathered =
              comp->AddInstruction(HloInstruction::CreateAllGather(
                  ShapeUtil::MakeShape(x->shape().element_type(),
                                       {e, group_size * tokens, f[i]}),
                  {x}, 1, rs->device_list(), false, next_channel++, true));
          gathered->set_metadata(rs->metadata());
          collective = gathered;
          operands[i] = gathered;
        }
        UpdateCollectiveAttributes(collective, rs);
        exchanges.emplace(std::move(key), Exchange{operands[i], collective});
      }
      DotDimensionNumbers dims;
      dims.add_lhs_batch_dimensions(0);
      dims.add_rhs_batch_dimensions(0);
      dims.add_lhs_contracting_dimensions(1);
      dims.add_rhs_contracting_dimensions(1);
      auto* result = comp->AddInstruction(
          HloInstruction::CreateDot(rs->shape(), operands[0], operands[1], dims,
                                    dot->precision_config()));
      result->set_metadata(dot->metadata());
      result->set_frontend_attributes(dot->frontend_attributes());
      ABSL_ASSIGN_OR_RETURN(
          bool replaced,
          comp->ReplaceInstruction(rs, result, /*preserve_sharding=*/false,
                                   /*relay_control_dependency=*/false,
                                   /*remove_unused_operands=*/true,
                                   /*preserve_frontend_attributes=*/false));
      changed |= replaced;
    }
  }
  return changed;
}
}  // namespace xla::gpu
