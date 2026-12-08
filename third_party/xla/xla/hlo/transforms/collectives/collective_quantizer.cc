/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/collective_quantizer.h"

#include <cstdint>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/hlo_replication_analysis.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace m = match;

// The minimum number of bytes by which the output of an all-gather must shrink
// for each reduction of its output that is replaced with an all-reduce. The
// all-reduce is an additional collective whose latency does not depend on its
// size, so narrowing a small all-gather does not make up for it.
//
// The value is an estimate, not a measured crossover: it was chosen so that the
// bytes saved on the wire clearly outweigh the latency of one extra
// single-element all-reduce (tens of microseconds) on NVLink or network
// bandwidths of hundreds of GB/s, with a wide margin. It is independent of the
// device type and has not been tuned by benchmarking. If a workload shows the
// rewrite is skipped when it would pay off, or applied when it does not, this
// is the value to adjust.
constexpr int64_t kMinBytesSavedPerReplacedReduction = int64_t{16} << 20;

// A reduction of all elements of an instruction, or of their absolute values,
// to their minimum or maximum.
struct ExtremumReduction {
  HloInstruction* reduce = nullptr;
  // The abs instruction between the reduced instruction and reduce, if any.
  HloInstruction* abs = nullptr;
};

// Holds the ops of a subgraph describing quantization (conversion to a narrower
// type after scaling by a broadcasted scalar and clamping), dequantization
// (scaling by a broadcasted scalar after type conversion to a wider type) or
// plain type conversion.
struct ConversionSubgraph {
  HloInstruction* convert = nullptr;
  HloInstruction* binary = nullptr;
  HloInstruction* clamp = nullptr;
  HloInstruction* scale_bcast = nullptr;
  // Unary instructions following a dequantization or preceding a quantization
  // in top-down order (operand-to-user).
  std::vector<HloInstruction*> unaries;
  // Reductions to the minimum or maximum of the output of the collective which
  // branch off the unary instructions preceding a quantization.
  std::vector<ExtremumReduction> reductions;

  std::string ToString() const {
    auto short_string = [](const HloInstruction* instr) -> std::string {
      return instr ? instr->ToShortString() : "null";
    };

    std::ostringstream oss;
    oss << "conversion: " << short_string(convert)
        << ", binary: " << short_string(binary)
        << ", clamp: " << short_string(clamp)
        << ", scale broadcast: " << short_string(scale_bcast);
    for (int k = 0; k < unaries.size(); ++k) {
      oss << ", unary" << k << ": " << short_string(unaries[k]);
    }
    for (int k = 0; k < reductions.size(); ++k) {
      oss << ", reduction" << k << ": " << short_string(reductions[k].reduce);
    }
    return oss.str();
  }
};

// Matches a broadcast of a scalar operand.
template <typename... Args>
auto ScalarBroadcast(Args... args) {
  return m::Broadcast(args...).WithPredicate([](const HloInstruction* instr) {
    return ShapeUtil::IsEffectiveScalar(instr->operand(0)->shape());
  });
}

// Matches a bitcast that preserves the element type of the operand.
auto BitcastPreservesElementType() {
  return m::Bitcast().WithPredicate([](const HloInstruction* instr) {
    return ShapeUtil::SameElementType(instr->shape(),
                                      instr->operand(0)->shape());
  });
}

// Matches a type conversion to a type with a smaller byte size than that of the
// operand.
auto ConvertToNarrowerType() {
  auto converts_to_narrower_type = [](const HloInstruction* instr) -> bool {
    return ShapeUtil::ByteSizeOfPrimitiveType(instr->shape().element_type()) <
           ShapeUtil::ByteSizeOfPrimitiveType(
               instr->operand(0)->shape().element_type());
  };
  return m::Convert().WithPredicate(converts_to_narrower_type);
}

// Matches a type conversion to a type with a larger byte size than that of the
// operand.
auto ConvertToWiderType() {
  auto converts_to_wider_type = [](const HloInstruction* instr) -> bool {
    return ShapeUtil::ByteSizeOfPrimitiveType(instr->shape().element_type()) >
           ShapeUtil::ByteSizeOfPrimitiveType(
               instr->operand(0)->shape().element_type());
  };
  return m::Convert().WithPredicate(converts_to_wider_type);
}

bool IsSupportedCollective(HloInstruction* instr) {
  return instr->operand_count() == 1 &&
         (instr->opcode() == HloOpcode::kAllGather ||
          instr->opcode() == HloOpcode::kAllToAll ||
          instr->opcode() == HloOpcode::kCollectiveBroadcast ||
          instr->opcode() == HloOpcode::kCollectivePermute);
}

// Sequentially applies the ops in unaries to the output of instr.
HloInstruction* ApplyUnaries(HloInstruction* instr,
                             const std::vector<HloInstruction*>& unaries) {
  for (HloInstruction* unary : unaries) {
    instr = instr->AddInstruction(unary->CloneWithNewOperands(
        ShapeUtil::MakeShapeWithDenseLayout(
            instr->shape().element_type(), unary->shape().dimensions(),
            unary->shape().layout().minor_to_major()),
        {instr}));
  }
  return instr;
}

// Returns whether instr is replicated across replica_groups. When
// replica_groups is empty, returns whether instr is replicated across all
// partitions associated with module. Returns false when there are multiple
// replicas.
absl::StatusOr<bool> InstrIsReplicated(
    HloModule* module, HloInstruction* instr,
    absl::Span<const ReplicaGroup> replica_groups) {
  // The replication analysis only verifies the replication of instr across
  // partitions, not replicas. The replica count must be one to ensure instr is
  // replicated across all devices.
  if (module->config().replica_count() > 1) {
    return false;
  }

  ABSL_ASSIGN_OR_RETURN(auto replication_analysis,
                   HloReplicationAnalysis::RunWithPartialReplication(
                       module,
                       /*cross_partition_spmd=*/true));
  return replication_analysis->HloInstructionIsReplicatedAt(instr, {},
                                                            replica_groups);
}

// Recursively collects and returns unary, divide, or multiply operands of instr
// until a conversion to a wider type is reached. Returns the collected ops in
// bottom-up order (user-to-operand). Returns an empty vector when no conversion
// is reached.
std::vector<HloInstruction*> FindDequantizationSubgraphRecursive(
    HloInstruction* instr, absl::flat_hash_set<int>& visited_instrs,
    std::vector<HloInstruction*> subgraph) {
  // Avoid visiting the same instruction more than once.
  if (!visited_instrs.emplace(instr->unique_id()).second) {
    return {};
  }

  subgraph.push_back(instr);
  if (Match(instr, ConvertToWiderType())) {
    return subgraph;
  }
  if (instr->operand_count() == 1 || instr->opcode() == HloOpcode::kDivide) {
    return FindDequantizationSubgraphRecursive(instr->mutable_operand(0),
                                               visited_instrs, subgraph);
  }
  if (instr->opcode() == HloOpcode::kMultiply) {
    for (HloInstruction* operand : instr->unique_operands()) {
      auto binary_subgraph = FindDequantizationSubgraphRecursive(
          operand, visited_instrs, subgraph);
      if (!binary_subgraph.empty()) {
        return binary_subgraph;
      }
    }
  }
  return {};
}

// Returns non-nullopt if instr describes a dequantization, i.e. a
// multiplication or division by a broadcasted scalar operating on a type
// conversion, or a plain type conversion to a wider type. Also returns
// non-nullopt if instr is the last instruction of a sequence of unary bitcast,
// copy, reshape or slice ops preceded by a dequantization.
std::optional<ConversionSubgraph> IsSupportedDequantization(
    HloInstruction* instr) {
  ConversionSubgraph subgraph;
  absl::flat_hash_set<int> visited_instrs;
  std::vector<HloInstruction*> candidate_subgraph =
      FindDequantizationSubgraphRecursive(instr, visited_instrs,
                                          std::vector<HloInstruction*>{});
  absl::c_reverse(candidate_subgraph);

  // In the dequantization case, the type conversion is followed by a
  // multiplication or division by a broadcasted scalar.
  if (candidate_subgraph.size() > 1 &&
      (Match(
           candidate_subgraph[1],
           m::MultiplyAnyOrder(&subgraph.binary, m::Convert(&subgraph.convert),
                               ScalarBroadcast(&subgraph.scale_bcast))) ||
       Match(candidate_subgraph[1],
             m::Divide(&subgraph.binary, m::Convert(&subgraph.convert),
                       ScalarBroadcast(&subgraph.scale_bcast))))) {
    subgraph.unaries = {candidate_subgraph.begin() + 2,
                        candidate_subgraph.end()};
  } else if (!candidate_subgraph.empty() &&
             Match(candidate_subgraph[0], m::Convert(&subgraph.convert))) {
    subgraph.unaries = {candidate_subgraph.begin() + 1,
                        candidate_subgraph.end()};
  } else {
    VLOG(5) << "Did not find type conversion or dequantization pattern.";
    return std::nullopt;
  }

  VLOG(5) << "Found type conversion or dequantization pattern for instruction "
          << instr->ToShortString() << " " << subgraph.ToString();

  // The collected unary ops between dequantization/type conversion and
  // collective may only include bitcast, copy, reshape and slice instructions.
  for (HloInstruction* unary : subgraph.unaries) {
    if (!Match(unary, m::AnyOf<HloInstruction>(m::Bitcast(), m::Copy(),
                                               m::Reshape(), m::Slice()))) {
      VLOG(5) << "Unexpected instruction in unary ops.";
      return std::nullopt;
    }
  }
  return std::make_optional<ConversionSubgraph>(std::move(subgraph));
}

// Returns non-nullopt if user, together with its own user in case user is an
// abs instruction, reduces all elements of instr to their minimum or maximum.
std::optional<ExtremumReduction> MatchExtremumReduction(
    HloInstruction* user, const HloInstruction* instr) {
  ExtremumReduction reduction;
  HloInstruction* reduce = user;
  const HloInstruction* reduced = instr;
  if (user->opcode() == HloOpcode::kAbs) {
    if (user->user_count() != 1) {
      return std::nullopt;
    }
    reduction.abs = user;
    reduce = user->users()[0];
    reduced = user;
  }
  if (reduce->opcode() != HloOpcode::kReduce || reduce->operand_count() != 2 ||
      reduce->operand(0) != reduced ||
      reduce->operand(1)->opcode() != HloOpcode::kConstant ||
      !ShapeUtil::IsScalar(reduce->shape())) {
    return std::nullopt;
  }
  std::optional<ReductionKind> kind =
      MatchReductionComputation(reduce->to_apply());
  if (kind != ReductionKind::MAX && kind != ReductionKind::MIN) {
    return std::nullopt;
  }
  // Control dependencies would neither be transferred to the replacement nor
  // allow the replaced instructions to be removed.
  if (reduce->HasControlDependencies() ||
      (reduction.abs != nullptr && reduction.abs->HasControlDependencies())) {
    return std::nullopt;
  }
  reduction.reduce = reduce;
  return reduction;
}

// Splits the users of instr into reductions to the minimum or maximum of
// instr, which are appended to reductions, and remaining users. Returns the
// remaining user if there is exactly one, and nullptr otherwise.
HloInstruction* SplitUsers(HloInstruction* instr,
                           std::vector<ExtremumReduction>* reductions) {
  HloInstruction* remaining = nullptr;
  std::vector<ExtremumReduction> matched;
  for (HloInstruction* user : instr->users()) {
    if (std::optional<ExtremumReduction> reduction =
            MatchExtremumReduction(user, instr)) {
      matched.push_back(*reduction);
      continue;
    }
    if (remaining != nullptr) {
      return nullptr;
    }
    remaining = user;
  }
  if (remaining != nullptr) {
    reductions->insert(reductions->end(), matched.begin(), matched.end());
  }
  return remaining;
}

// Returns non-nullopt if instr describes a quantization, i.e. a multiplication
// or division by a broadcasted scalar followed by a clamp and a type
// conversion, or a plain type conversion to a narrower type. Also returns
// non-nullopt if instr is the first instruction of a sequence of unary bitcast,
// copy, reshape or slice ops followed by a quantization. When
// allow_extremum_reductions is set, the bitcast, copy and reshape ops ahead of
// the first other op may additionally be used by reductions to the minimum or
// maximum, which are returned in the subgraph.
std::optional<ConversionSubgraph> IsSupportedQuantization(
    HloInstruction* instr, bool allow_extremum_reductions) {
  ConversionSubgraph subgraph;
  std::vector<HloInstruction*> ops;
  // Whether reductions may branch off the ops collected so far. The ops must
  // retain all elements of their operand. They must also be free of control
  // dependencies, as the replacement of a reduction bypasses them.
  bool allows_reductions = allow_extremum_reductions;
  while (true) {
    allows_reductions =
        allows_reductions && !instr->HasControlDependencies() &&
        Match(instr, m::AnyOf<HloInstruction>(BitcastPreservesElementType(),
                                              m::Copy(), m::Reshape()));
    HloInstruction* user = nullptr;
    if (instr->user_count() == 1) {
      user = instr->users()[0];
    } else if (instr->user_count() > 1) {
      if (allows_reductions) {
        user = SplitUsers(instr, &subgraph.reductions);
      }
      if (user == nullptr) {
        break;
      }
    }

    if (Match(instr, m::AnyOf<HloInstruction>(
                         BitcastPreservesElementType(), m::Copy(), m::Reshape(),
                         m::Slice(), m::Multiply(), m::Divide(), m::Clamp()))) {
      if (user != nullptr) {
        ops.push_back(instr);
        instr = user;
        continue;
      }
      break;
    }

    if (Match(instr, ConvertToNarrowerType())) {
      ops.push_back(instr);
      break;
    }
    VLOG(5) << "Unsupported instruction.";
    return std::nullopt;
  }

  // In the quantization case, the type conversion is preceded by a
  // multiplication or division by a broadcasted scalar and a clamp instruction.
  if (ops.size() > 2 &&
      (Match(
           ops.back(),
           m::Convert(&subgraph.convert,
                      m::Clamp(&subgraph.clamp, ScalarBroadcast(m::Constant()),
                               m::MultiplyAnyOrder(
                                   &subgraph.binary, m::Op(),
                                   ScalarBroadcast(&subgraph.scale_bcast)),
                               ScalarBroadcast(m::Constant())))) ||
       Match(ops.back(),
             m::Convert(
                 &subgraph.convert,
                 m::Clamp(&subgraph.clamp, ScalarBroadcast(m::Constant()),
                          m::Divide(&subgraph.binary, m::Op(),
                                    ScalarBroadcast(&subgraph.scale_bcast)),
                          ScalarBroadcast(m::Constant())))))) {
    subgraph.unaries = {ops.begin(), ops.end() - 3};
  } else if (!ops.empty() && Match(ops.back(), m::Convert(&subgraph.convert))) {
    subgraph.unaries = {ops.begin(), ops.end() - 1};
  } else {
    VLOG(5) << "Did not find type conversion or quantization pattern.";
    return std::nullopt;
  }

  VLOG(5) << "Found type conversion or quantization pattern for instruction "
          << instr->ToShortString() << " " << subgraph.ToString();

  // The collected unary ops between collective and quantization/type conversion
  // may only include bitcast, copy, reshape and slice instructions.
  for (HloInstruction* unary : subgraph.unaries) {
    if (!Match(unary, m::AnyOf<HloInstruction>(m::Bitcast(), m::Copy(),
                                               m::Reshape(), m::Slice()))) {
      VLOG(5) << "Unexpected instruction in unary ops.";
      return std::nullopt;
    }
  }
  return std::make_optional<ConversionSubgraph>(std::move(subgraph));
}

absl::StatusOr<bool> MatchDequantization(HloInstruction* instr) {
  VLOG(5) << "Attempting to identify dequantization or conversion to wider "
             "type preceding collective "
          << instr->ToShortString();
  std::optional<ConversionSubgraph> subgraph =
      IsSupportedDequantization(instr->mutable_operand(0));

  if (!subgraph.has_value()) {
    return false;
  }

  if (subgraph->scale_bcast) {
    // The scale must be replicated across the sets of replica groups
    // participating in the collective. The group mode of the collective must be
    // kCrossPartition or kFlattenedID since the replication is verified aross
    // partitions, not replicas.
    ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                     GetCollectiveOpGroupMode(instr));
    if (group_mode !=
            CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_PARTITION &&
        group_mode !=
            CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID) {
      return false;
    }
    ABSL_ASSIGN_OR_RETURN(
        bool scale_is_replicated,
        InstrIsReplicated(instr->parent()->parent(), subgraph->scale_bcast,
                          instr->opcode() == HloOpcode::kCollectivePermute
                              ? absl::Span<const ReplicaGroup>{}
                              : instr->replica_groups()));
    if (!scale_is_replicated) {
      return false;
    }
  }

  HloInstruction* new_coll_operand = subgraph->convert->mutable_operand(0);

  // Insert the collected unary ops ahead of the new collective.
  new_coll_operand = ApplyUnaries(new_coll_operand, subgraph->unaries);

  // Move the collective before the conversion to the wider type.
  Shape new_coll_shape = ShapeUtil::ChangeElementType(
      instr->shape(), new_coll_operand->shape().element_type());
  HloInstruction* new_collective = instr->AddInstruction(
      instr->CloneWithNewOperands(new_coll_shape, {new_coll_operand}));
  Shape new_convert_shape = ShapeUtil::ChangeElementType(
      new_collective->shape(), subgraph->convert->shape().element_type());
  HloInstruction* new_convert =
      instr->AddInstruction(subgraph->convert->CloneWithNewOperands(
          new_convert_shape, {new_collective}));

  HloInstruction* new_binary;
  // When there is a dequantization, insert the scale ops.
  if (subgraph->binary) {
    HloInstruction* new_scale_bcast = instr->AddInstruction(
        subgraph->scale_bcast->CloneWithNewShape(new_convert->shape()));
    new_binary = instr->AddInstruction(subgraph->binary->CloneWithNewOperands(
        new_convert->shape(), {new_convert, new_scale_bcast}));
  }

  ABSL_RETURN_IF_ERROR(
      instr->ReplaceAllUsesWith(subgraph->binary ? new_binary : new_convert));

  VLOG(5) << "Collective " << instr->ToString() << " has been replaced with "
          << new_collective->ToString();

  return true;
}

absl::StatusOr<bool> MatchQuantization(HloInstruction* instr) {
  VLOG(5) << "Attempting to identify quantization or conversion to narrower "
             "type following collective "
          << instr->ToShortString();
  // The minimum or maximum of the output of an all-gather is the minimum or
  // maximum across the participating devices of the minima or maxima of the
  // operands. Reductions of this kind which use the output of the all-gather
  // next to the quantization are therefore replaced with an all-reduce and do
  // not require the unquantized all-gather to be retained. The results are
  // identical unless the operand of the all-gather contains NaNs, which the
  // all-reduce is not guaranteed to propagate. An all-gather with control
  // dependencies is excluded, as the replacement of a reduction bypasses it.
  const bool allow_extremum_reductions =
      instr->opcode() == HloOpcode::kAllGather &&
      !instr->HasControlDependencies();
  std::optional<ConversionSubgraph> subgraph;
  std::vector<ExtremumReduction> reductions;
  HloInstruction* user = nullptr;
  if (instr->user_count() == 1) {
    user = instr->users()[0];
  } else if (allow_extremum_reductions && instr->user_count() > 1) {
    user = SplitUsers(instr, &reductions);
  }
  if (user != nullptr) {
    subgraph = IsSupportedQuantization(user, allow_extremum_reductions);
  }

  if (!subgraph.has_value()) {
    return false;
  }
  reductions.insert(reductions.end(), subgraph->reductions.begin(),
                    subgraph->reductions.end());

  // Each replaced reduction adds an all-reduce of a single element. Only
  // replace the reductions when the narrowing of the all-gather saves enough
  // bytes to make up for the additional collectives.
  if (!reductions.empty()) {
    const int64_t bytes_saved =
        ShapeUtil::ByteSizeOfElements(instr->shape()) -
        ShapeUtil::ByteSizeOfElements(ShapeUtil::ChangeElementType(
            instr->shape(), subgraph->convert->shape().element_type()));
    if (bytes_saved < kMinBytesSavedPerReplacedReduction *
                          static_cast<int64_t>(reductions.size())) {
      VLOG(5) << "Narrowing the all-gather saves " << bytes_saved
              << " bytes, which does not make up for replacing "
              << reductions.size() << " reductions with all-reduces.";
      return false;
    }
  }

  if (subgraph->scale_bcast) {
    // The scale must be replicated across the sets of replica groups
    // participating in the collective. The group mode of the collective must be
    // kCrossPartition or kFlattenedID since the replication is verified aross
    // partitions, not replicas.
    ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                     GetCollectiveOpGroupMode(instr));
    if (group_mode !=
            CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_PARTITION &&
        group_mode !=
            CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID) {
      return false;
    }
    ABSL_ASSIGN_OR_RETURN(
        bool scale_is_replicated,
        InstrIsReplicated(instr->parent()->parent(), subgraph->scale_bcast,
                          instr->opcode() == HloOpcode::kCollectivePermute
                              ? absl::Span<const ReplicaGroup>{}
                              : instr->replica_groups()));
    if (!scale_is_replicated) {
      return false;
    }
  }

  HloInstruction* coll_operand = instr->mutable_operand(0);

  HloInstruction *new_binary, *new_clamp;
  // When there is a quantization, insert the scale and clamp ops.
  if (subgraph->binary) {
    HloInstruction* new_scale_bcast = instr->AddInstruction(
        subgraph->scale_bcast->CloneWithNewShape(coll_operand->shape()));
    new_binary = instr->AddInstruction(subgraph->binary->CloneWithNewOperands(
        coll_operand->shape(), {coll_operand, new_scale_bcast}));
    HloInstruction* new_clamp_lower = instr->AddInstruction(
        subgraph->clamp->operand(0)->CloneWithNewShape(coll_operand->shape()));
    HloInstruction* new_clamp_upper = instr->AddInstruction(
        subgraph->clamp->operand(2)->CloneWithNewShape(coll_operand->shape()));
    new_clamp = instr->AddInstruction(subgraph->clamp->CloneWithNewOperands(
        coll_operand->shape(), {new_clamp_lower, new_binary, new_clamp_upper}));
  }

  // Move the collective past the conversion to the narrow type.
  Shape new_convert_shape = ShapeUtil::ChangeElementType(
      coll_operand->shape(), subgraph->convert->shape().element_type());
  HloInstruction* new_convert =
      instr->AddInstruction(subgraph->convert->CloneWithNewOperands(
          new_convert_shape, {subgraph->binary ? new_clamp : coll_operand}));
  Shape new_collective_shape = ShapeUtil::ChangeElementType(
      instr->shape(), subgraph->convert->shape().element_type());
  HloInstruction* new_collective = instr->AddInstruction(
      instr->CloneWithNewOperands(new_collective_shape, {new_convert}));

  // Insert the collected unary ops after the new collective.
  new_collective = ApplyUnaries(new_collective, subgraph->unaries);
  ABSL_RETURN_IF_ERROR(subgraph->convert->ReplaceAllUsesWith(new_collective));

  // Reduce the operand of the all-gather on each device and combine the results
  // across the devices participating in the all-gather.
  if (!reductions.empty()) {
    auto* all_gather = Cast<HloAllGatherInstruction>(instr);
    HloModule* module = instr->GetModule();
    int64_t next_channel_id = hlo_query::NextChannelId(*module);
    std::vector<int64_t> all_dims(coll_operand->shape().dimensions().size());
    std::iota(all_dims.begin(), all_dims.end(), 0);
    for (const ExtremumReduction& reduction : reductions) {
      HloInstruction* reduce = reduction.reduce;
      HloInstruction* reduce_operand = coll_operand;
      if (reduction.abs != nullptr) {
        // The absolute value of a complex type is of the component type.
        reduce_operand =
            instr->AddInstruction(reduction.abs->CloneWithNewOperands(
                ShapeUtil::ChangeElementType(
                    coll_operand->shape(),
                    reduction.abs->shape().element_type()),
                {coll_operand}));
      }
      HloInstruction* local_reduce =
          instr->AddInstruction(HloInstruction::CreateReduce(
              reduce->shape(), reduce_operand, reduce->mutable_operand(1),
              all_dims, reduce->to_apply()));
      reduce->SetupDerivedInstruction(local_reduce);
      std::optional<int64_t> channel_id;
      if (all_gather->channel_id().has_value()) {
        channel_id = next_channel_id++;
      }
      HloInstruction* all_reduce =
          instr->AddInstruction(HloInstruction::CreateAllReduce(
              reduce->shape(), {local_reduce},
              module->AddEmbeddedComputation(reduce->to_apply()->Clone()),
              all_gather->device_list(), /*constrain_layout=*/false, channel_id,
              all_gather->use_global_device_ids()));
      reduce->SetupDerivedInstruction(all_reduce);
      all_reduce->CopyOriginalValue(reduce, /*clone=*/false);
      ABSL_RETURN_IF_ERROR(reduce->ReplaceAllUsesWith(all_reduce));
    }
  }

  VLOG(5) << "Collective " << instr->ToString() << " has been replaced with "
          << new_collective->ToString();

  return true;
}

}  // namespace

absl::StatusOr<bool> CollectiveQuantizer::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;

  for (HloComputation* comp : module->MakeComputationPostOrder()) {
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      if (IsSupportedCollective(instr)) {
        ABSL_ASSIGN_OR_RETURN(bool instr_changed, MatchDequantization(instr));
        if (!instr_changed) {
          ABSL_ASSIGN_OR_RETURN(instr_changed, MatchQuantization(instr));
        }
        changed |= instr_changed;
      }
    }
  }

  return changed;
}

}  // namespace xla
