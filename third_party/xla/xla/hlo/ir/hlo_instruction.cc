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

#include "xla/hlo/ir/hlo_instruction.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/ascii.h"
#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "google/protobuf/repeated_ptr_field.h"
#include "xla/comparison_util.h"
#include "xla/error_util.h"
#include "xla/hlo/ir/backend_config.h"
#include "xla/hlo/ir/dfs_hlo_visitor.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_module_metadata.h"
#include "xla/hlo/ir/hlo_op_metadata.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/ir/hlo_original_value_util.h"
#include "xla/hlo/ir/hlo_payload_deduplicator.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/ptrvec.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/hlo/parser/hlo_lexer.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/printer.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/mapped_ptr_container_sorter.h"
#include "xla/service/name_uniquer.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/sort_json.h"
#include "xla/status_macros.h"
#include "xla/tsl/lib/gtl/iterator_range.h"
#include "xla/tsl/lib/gtl/map_util.h"
#include "xla/tsl/platform/logging.h"  // IWYU pragma: keep
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {

namespace {
HloInstruction* FindUpstreamAsyncProducer(HloInstruction* instr) {
  while (instr != nullptr && !instr->IsAsyncProducer()) {
    if (instr->operand_count() == 0) {
      return nullptr;
    }
    instr = instr->mutable_operand(0);
  }
  return instr;
}
}  // namespace

using absl::CEscape;
using absl::StrAppend;
using absl::StrCat;
using absl::StrJoin;

// Empty static objects
const HloInstruction::Rare* const HloInstruction::kEmptyRare =
    new HloInstruction::Rare;
const OpMetadata* const HloInstruction::kEmptyMetadata = new OpMetadata;

HloInstruction::Users::~Users() = default;

void HloInstruction::Users::Clear() {
  users_.clear();
  user_map_.reset(nullptr);
  DCHECK(CheckInvariants());
}

bool HloInstruction::Users::Contains(const HloInstruction* instruction) const {
  if (user_map_ == nullptr) {
    return absl::c_linear_search(users_, instruction);
  }
  return user_map_->contains(instruction);
}

void HloInstruction::Users::AddUser(HloInstruction* user) {
  if (!Contains(user)) {
    // Create hash table if user list is large.
    if (user_map_ == nullptr && users_.size() >= kMapThreshold) {
      user_map_ =
          std::make_unique<absl::flat_hash_map<const HloInstruction*, int64_t>>(
              users_.size());
      RebuildMap();
      DCHECK(CheckInvariants());
    }

    if (user_map_ != nullptr) {
      user_map_->emplace(user, users_.size());
    }
    users_.push_back(user);
    DCHECK(CheckInvariants());
  }
}

int64_t HloInstruction::Users::UserId(HloInstruction* user) {
  if (user_map_ == nullptr) {
    auto it = absl::c_find(users_, user);
    CHECK(it != users_.end());
    return it - users_.begin();
  }
  auto result = user_map_->find(user);
  CHECK(result != user_map_->end());
  return result->second;
}

void HloInstruction::Users::MaybeRemoveUser(HloInstruction* user) {
  if (Contains(user)) {
    RemoveUser(user);
    DCHECK(CheckInvariants());
  }
}

void HloInstruction::Users::RemoveUser(HloInstruction* user) {
  const int64_t index = UserId(user);
  CHECK_EQ(users_[index], user);

  // Move the last user into the position of the removed user.
  HloInstruction* last = users_.back();

  // Update map if allocated.
  if (user_map_ != nullptr) {
    (*user_map_)[last] = index;
    user_map_->erase(user);
  }

  // Replace found user with last slot from the vector.
  users_[index] = last;
  users_.pop_back();

  DCHECK(CheckInvariants());
}

void HloInstruction::Users::SortInstructionUsers(
    absl::FunctionRef<bool(const HloInstruction*, const HloInstruction*)>
        compare) {
  absl::c_sort(users_, compare);
  if (user_map_ != nullptr) {
    user_map_->clear();
    RebuildMap();
  }
  DCHECK(CheckInvariants());
}

void HloInstruction::Users::SortInstructionUsers(
    const MappedPtrContainerSorter<HloInstruction>::MapPtrFn& map_fn,
    const Users& sorted_instruction_users) {
  using Sorter = MappedPtrContainerSorter<HloInstruction>;
  auto status = Sorter::Sort(map_fn, Sorter::IndexAfterMappedElementsFn(),
                             sorted_instruction_users.users_, users_);
  if (!status.ok()) {
    LOG(ERROR) << "Failed to sort instruction users: " << status;
  }
  if (user_map_ != nullptr) {
    user_map_->clear();
    RebuildMap();
  }
  DCHECK(CheckInvariants());
}

void HloInstruction::Users::RebuildMap() {
  for (uint64_t i = 0; i < users_.size(); ++i) {
    (*user_map_)[users_[i]] = i;
  }
}

bool HloInstruction::Users::CheckInvariants() {
  if (user_map_ != nullptr) {
    // Avoid quadratic behavior by doing a quick and dirty check on
    // size instead of actually comparing mapped indices.
    CHECK_EQ(users_.size(), user_map_->size());
  }
  return true;
}

void HloInstruction::AppendComputation(HloComputation* computation) {
  // In .cc file since PtrVec<T*>::push_back() wants to check the alignment
  // of T and hlo_instruction.h does not include hlo_computation.h.
  mutable_rare()->called_computations.push_back(computation);
  if (parent() != nullptr) {
    parent()->AddCallee(this, computation);
  }
}

void HloInstruction::set_called_computation(int index,
                                            HloComputation* computation) {
  // TODO(b/399394039): Consider also enforcing that computation->parent() !=
  // nullptr.
  CHECK(parent() == nullptr || parent()->parent() == nullptr ||
        computation == nullptr || parent()->parent() == computation->parent())
      << ToString();
  HloComputation* old_computation = computation;
  std::swap(old_computation, mutable_rare()->called_computations[index]);
  if (parent() != nullptr) {
    if (old_computation != nullptr) {
      parent()->RemoveCallee(this, old_computation);
    }
    if (computation != nullptr) {
      parent()->AddCallee(this, computation);
    }
  }
}

const PtrVec<HloComputation*>& HloInstruction::called_computations() const {
  if (has_rare()) {
    return rare()->called_computations;
  }

  static const absl::NoDestructor<PtrVec<HloComputation*>> empty;
  return *empty;
}

void HloInstruction::ReplaceCalledComputations(
    absl::FunctionRef<HloComputation*(HloComputation*)> map_function) {
  for (int64_t i = 0; i < called_computations().size(); ++i) {
    set_called_computation(i, map_function(rare()->called_computations[i]));
  }
}

void HloInstruction::ClearCalledComputations() {
  if (has_rare()) {
    if (parent() != nullptr) {
      for (HloComputation* computation : called_computations()) {
        if (computation != nullptr) {
          parent()->RemoveCallee(this, computation);
        }
      }
    }
    mutable_rare()->called_computations.clear();
  }
}

HloInstruction* HloInstruction::AddInstruction(
    std::unique_ptr<HloInstruction> derived_instruction,
    absl::string_view new_name) {
  if (!new_name.empty()) {
    derived_instruction->SetAndSanitizeName(new_name);
  }
  HloInstruction* derived =
      parent()->AddInstruction(std::move(derived_instruction));
  const bool has_prior_sharding = derived->has_sharding();
  SetupDerivedInstruction(derived);
  if (!has_prior_sharding && (derived->opcode() == HloOpcode::kReshape ||
                              derived->opcode() == HloOpcode::kTranspose)) {
    derived->clear_sharding();
  }
  return derived;
}

/* static */
absl::StatusOr<std::unique_ptr<HloInstruction>> HloInstruction::CreateFromProto(
    const HloInstructionProto& proto,
    const absl::flat_hash_map<int64_t, HloInstruction*>& instruction_map,
    const absl::flat_hash_map<int64_t, HloComputation*>& computation_map,
    bool prohibit_empty_literal,
    absl::Span<const std::shared_ptr<BackendConfigWrapper>> backend_configs) {
  TF_RET_CHECK(!proto.opcode().empty());
  HloOpcode opcode;
  auto opcode_or = StringToHloOpcode(proto.opcode());
  std::optional<ComparisonDirection> comparison_direction;
  if (opcode_or.ok()) {
    opcode = std::move(opcode_or).value();
  } else {
    // Unknown opcode. Try auto-upgrading deprecated "less-than",
    // "greater-than", etc opcodes, which are now rolled into the kCompare
    // opcode.
    if (proto.opcode() == "equal-to") {
      comparison_direction = ComparisonDirection::kEq;
    } else if (proto.opcode() == "not-equal-to") {
      comparison_direction = ComparisonDirection::kNe;
    } else if (proto.opcode() == "greater-than-or-equal-to") {
      comparison_direction = ComparisonDirection::kGe;
    } else if (proto.opcode() == "greater-than") {
      comparison_direction = ComparisonDirection::kGt;
    } else if (proto.opcode() == "less-than-or-equal-to") {
      comparison_direction = ComparisonDirection::kLe;
    } else if (proto.opcode() == "less-than") {
      comparison_direction = ComparisonDirection::kLt;
    }
    if (comparison_direction.has_value()) {
      opcode = HloOpcode::kCompare;
    } else {
      return InvalidArgument("Unknown opcode: %s", proto.opcode());
    }
  }

  TF_RET_CHECK(proto.has_shape());

  std::unique_ptr<HloInstruction> instruction;
  const auto operands = [&instruction_map, &proto](int index) {
    return instruction_map.at(CalculateLocalId(proto.operand_ids(index)));
  };
  const auto all_operands = [&instruction_map, &proto]() {
    std::vector<HloInstruction*> result(proto.operand_ids_size());
    absl::c_transform(proto.operand_ids(), result.begin(),
                      [&instruction_map](int64_t operand_id) {
                        return instruction_map.at(CalculateLocalId(operand_id));
                      });
    return result;
  };
  const auto output_to_operand_aliasing = [&proto]() {
    std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>>
        output_to_operand_aliasing;
    output_to_operand_aliasing.reserve(proto.output_operand_aliasing_size());
    for (const auto& aliasing : proto.output_operand_aliasing()) {
      output_to_operand_aliasing.emplace_back(
          ShapeIndex(aliasing.output_shape_index().begin(),
                     aliasing.output_shape_index().end()),
          std::make_pair(aliasing.operand_index(),
                         ShapeIndex(aliasing.operand_shape_index().begin(),
                                    aliasing.operand_shape_index().end())));
    }
    return output_to_operand_aliasing;
  };
  const auto computations = [&computation_map, &proto](int index) {
    return computation_map.at(proto.called_computation_ids(index));
  };
  const auto all_computations = [&computation_map, &proto]() {
    std::vector<HloComputation*> result(proto.called_computation_ids_size());
    absl::c_transform(proto.called_computation_ids(), result.begin(),
                      [&computation_map](int64_t computation_id) {
                        return computation_map.at(computation_id);
                      });
    return result;
  };

  TF_RET_CHECK(absl::c_all_of(proto.operand_ids(),
                              [&](int64_t id) {
                                return instruction_map.contains(
                                    CalculateLocalId(id));
                              }))
      << proto.name() << " instruction contains invalid operand id(s)";
  TF_RET_CHECK(
      absl::c_all_of(proto.called_computation_ids(),
                     [&](int64_t id) { return computation_map.contains(id); }))
      << proto.name() << " instruction references invalid computation id(s)";

  ABSL_ASSIGN_OR_RETURN(Shape shape, Shape::FromProto(proto.shape()));
  ABSL_RETURN_IF_ERROR(ShapeUtil::ValidateShapeWithOptionalLayout(shape));

  std::optional<int> arity = HloOpcodeArity(opcode);
  if (arity.has_value()) {
    TF_RET_CHECK(proto.operand_ids_size() == *arity)
        << proto.opcode() << " instruction should have " << *arity
        << " operands but sees " << proto.operand_ids_size();
  }

  std::optional<int64_t> channel_id;
  if (proto.channel_id() > 0) {
    channel_id = proto.channel_id();
  }

  switch (opcode) {
    // Ops migrated to subclasses.
    case HloOpcode::kBatchNormTraining:
      instruction =
          CreateBatchNormTraining(shape, operands(0), operands(1), operands(2),
                                  proto.epsilon(), proto.feature_index());
      break;
    case HloOpcode::kBatchNormInference:
      instruction = CreateBatchNormInference(
          shape, operands(0), operands(1), operands(2), operands(3),
          operands(4), proto.epsilon(), proto.feature_index());
      break;
    case HloOpcode::kBatchNormGrad:
      instruction = CreateBatchNormGrad(shape, operands(0), operands(1),
                                        operands(2), operands(3), operands(4),
                                        proto.epsilon(), proto.feature_index());
      break;
    case HloOpcode::kFft: {
      std::vector<int64_t> fft_length(proto.fft_length().begin(),
                                      proto.fft_length().end());
      instruction = CreateFft(shape, operands(0), proto.fft_type(),
                              absl::Span<const int64_t>(fft_length));
      break;
    }
    case HloOpcode::kAsyncStart: {
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "Async start instruction should have 1 called computation but "
             "sees "
          << proto.called_computation_ids_size();
      instruction = CreateAsyncStart(shape, all_operands(), computations(0),
                                     proto.async_execution_thread().empty()
                                         ? kMainExecutionThread
                                         : proto.async_execution_thread());
      instruction->set_output_to_operand_aliasing(output_to_operand_aliasing());
      break;
    }
    case HloOpcode::kAsyncUpdate: {
      TF_RET_CHECK(proto.operand_ids_size() >= 1)
          << "Async update requires at least one operand";
      TF_RET_CHECK(proto.called_computation_ids_size() <= 1)
          << "Async update can have at most one called computation, got "
          << proto.called_computation_ids_size();
      HloInstruction* prev_op = operands(0);
      HloInstruction* async_op = prev_op->IsAsynchronous()
                                     ? prev_op
                                     : FindUpstreamAsyncProducer(prev_op);
      if (async_op != nullptr) {
        if (!proto.async_execution_thread().empty()) {
          TF_RET_CHECK(proto.async_execution_thread() ==
                       async_op->async_execution_thread())
              << "Async update should have "
              << async_op->async_execution_thread()
              << " async_execution_thread, but sees "
              << proto.async_execution_thread();
        }
        if (!proto.called_computation_ids().empty()) {
          HloComputation* expected_comp = async_op->async_wrapped_computation();
          TF_RET_CHECK(computations(0) == expected_comp)
              << "Async update should have "
              << (expected_comp != nullptr ? expected_comp->name() : "nullptr")
              << " async_wrapped_computation, but sees "
              << computations(0)->name();
        }
      }
      HloComputation* async_computation =
          proto.called_computation_ids().empty() ? nullptr : computations(0);
      instruction = CreateAsyncUpdate(shape, all_operands(),
                                      /*async_wrapped_opcode=*/std::nullopt,
                                      async_computation);
      instruction->set_output_to_operand_aliasing(output_to_operand_aliasing());
      break;
    }
    case HloOpcode::kAsyncDone: {
      TF_RET_CHECK(proto.operand_ids_size() == 1)
          << "Async done requires one singular operand";
      TF_RET_CHECK(proto.called_computation_ids_size() <= 1)
          << "Async done can have at most one called computation, got "
          << proto.called_computation_ids_size();
      HloInstruction* prev_op = operands(0);
      HloInstruction* async_op = prev_op->IsAsynchronous()
                                     ? prev_op
                                     : FindUpstreamAsyncProducer(prev_op);
      if (async_op != nullptr) {
        if (!proto.async_execution_thread().empty()) {
          TF_RET_CHECK(proto.async_execution_thread() ==
                       async_op->async_execution_thread())
              << "Async done should have " << async_op->async_execution_thread()
              << " async_execution_thread, but sees "
              << proto.async_execution_thread();
        }
        if (!proto.called_computation_ids().empty()) {
          HloComputation* expected_comp = async_op->async_wrapped_computation();
          TF_RET_CHECK(computations(0) == expected_comp)
              << "Async done should have "
              << (expected_comp != nullptr ? expected_comp->name() : "nullptr")
              << " async_wrapped_computation, but sees "
              << computations(0)->name();
        }
      }
      HloComputation* async_computation =
          proto.called_computation_ids().empty() ? nullptr : computations(0);
      instruction = CreateAsyncDone(shape, prev_op,
                                    /*async_wrapped_opcode=*/std::nullopt,
                                    async_computation);
      break;
    }
    case HloOpcode::kCopyStart: {
      std::optional<int> cross_program_prefetch_index;
      if (proto.optional_cross_program_prefetch_index_case() ==
          HloInstructionProto::kCrossProgramPrefetchIndex) {
        cross_program_prefetch_index =
            std::make_optional(proto.cross_program_prefetch_index());

        // Silently upgrade HLO protos using the old field.
      } else if (proto.is_cross_program_prefetch()) {
        cross_program_prefetch_index = 0;
      }

      instruction =
          CreateCopyStart(shape, operands(0), cross_program_prefetch_index);
      break;
    }
    case HloOpcode::kCompare: {
      // Auto-upgraded from deprecated opcode skips the following.
      if (!comparison_direction) {
        ABSL_ASSIGN_OR_RETURN(
            comparison_direction,
            StringToComparisonDirection(proto.comparison_direction()));
      }
      std::optional<ComparisonOrder> comparison_order;
      if (!proto.comparison_order().empty()) {
        ABSL_ASSIGN_OR_RETURN(comparison_order, ShortStringToComparisonOrder(
                                               proto.comparison_order()));
      } else if (!proto.comparison_type().empty()) {
        // If a comparison type is specified, it *must* be valid.
        ABSL_ASSIGN_OR_RETURN(comparison_order,
                         ComparisonTypeToOrder(proto.comparison_type()));
      }
      instruction = CreateCompare(shape, operands(0), operands(1),
                                  *comparison_direction, comparison_order);
      break;
    }
    case HloOpcode::kTriangularSolve: {
      instruction = CreateTriangularSolve(shape, operands(0), operands(1),
                                          proto.triangular_solve_options());
      break;
    }
    case HloOpcode::kCholesky: {
      instruction =
          CreateCholesky(shape, operands(0), proto.cholesky_options());
      break;
    }
    case HloOpcode::kSend:
      instruction = CreateSend(operands(0), operands(1), channel_id,
                               proto.is_host_transfer());
      // CreateSend will create an assumed layout-less u32[] in the output
      // shape, so copy over the shape from the proto to ensure no information
      // is lost.
      *instruction->mutable_shape() = shape;
      break;
    case HloOpcode::kSendDone:
      TF_RET_CHECK(DynCast<HloSendInstruction>(operands(0)) != nullptr)
          << "SendDone must take the context operand from Send";
      instruction =
          CreateSendDone(operands(0), channel_id, proto.is_host_transfer());
      break;
    case HloOpcode::kRecv:
      instruction = CreateRecv(shape.tuple_shapes(0), operands(0), channel_id,
                               proto.is_host_transfer());
      // CreateRecv will create an assumed layout-less u32[] in the output
      // shape, so copy over the shape from the proto to ensure no information
      // is lost.
      *instruction->mutable_shape() = shape;
      break;
    case HloOpcode::kRecvDone:
      TF_RET_CHECK(DynCast<HloRecvInstruction>(operands(0)) != nullptr)
          << "RecvDone must take the context operand from Recv";
      instruction =
          CreateRecvDone(operands(0), channel_id, proto.is_host_transfer());
      break;
    case HloOpcode::kReverse:
      instruction =
          CreateReverse(shape, operands(0),
                        std::vector<int64_t>(proto.dimensions().begin(),
                                             proto.dimensions().end()));
      break;
    case HloOpcode::kShuffle:
      instruction =
          CreateShuffle(shape, operands(0),
                        std::vector<int64_t>(proto.dimensions().begin(),
                                             proto.dimensions().end()),
                        proto.shuffle_mode());
      break;
    case HloOpcode::kConcatenate:
      TF_RET_CHECK(proto.dimensions().size() == 1)
          << "Concatenate instruction should have 1 dimension but sees "
          << proto.dimensions().size();
      instruction =
          CreateConcatenate(shape, all_operands(), proto.dimensions(0));
      break;
    case HloOpcode::kConditional: {
      TF_RET_CHECK(proto.called_computation_ids_size() > 0)
          << "conditional should have at least 1 called computation";
      if (operands(0)->shape().element_type() == PRED) {
        TF_RET_CHECK(proto.called_computation_ids_size() == 2)
            << "conditional should have exactly 2 called computations but got "
            << proto.called_computation_ids_size();
      }
      TF_RET_CHECK(proto.operand_ids_size() ==
                   proto.called_computation_ids_size() + 1)
          << "conditional should have one branch_index operand plus one "
             "operand per called computation but got "
          << proto.operand_ids_size() << " operands for "
          << proto.called_computation_ids_size() << " branch computations";
      auto cond_operands = all_operands();
      instruction =
          CreateConditional(shape, cond_operands[0], all_computations(),
                            absl::MakeSpan(cond_operands).subspan(1));
      break;
    }
    case HloOpcode::kReduce:
      TF_RET_CHECK(proto.operand_ids_size() % 2 == 0)
          << "Reduce instruction should have an even number of operands but "
             "sees "
          << proto.operand_ids_size();
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "Reduce instruction should have 1 called computation but sees "
          << proto.called_computation_ids_size();
      {
        const auto reduce_operands = all_operands();
        auto inputs = absl::MakeSpan(reduce_operands)
                          .subspan(0, reduce_operands.size() / 2);
        auto init_values =
            absl::MakeSpan(reduce_operands)
                .subspan(reduce_operands.size() / 2, reduce_operands.size());
        instruction =
            CreateReduce(shape, inputs, init_values,
                         std::vector<int64_t>(proto.dimensions().begin(),
                                              proto.dimensions().end()),
                         computations(0));
      }
      break;
    case HloOpcode::kSort: {
      TF_RET_CHECK(proto.operand_ids_size() >= 1)
          << "Sort instruction should have at least 1 operand but has "
          << proto.operand_ids_size();
      TF_RET_CHECK(proto.dimensions().size() == 1)
          << "Sort instruction should have 1 dimension";
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "Sort instruction should one called computation but sees "
          << proto.called_computation_ids_size();
      auto sort_operands = all_operands();
      instruction = CreateSort(shape, proto.dimensions(0), all_operands(),
                               computations(0), proto.is_stable());
      break;
    }
    case HloOpcode::kTopK: {
      TF_RET_CHECK(proto.operand_ids_size() == 1)
          << "TopK instruction should have exactly 1 operand but has "
          << proto.operand_ids_size();
      instruction = CreateTopK(shape, all_operands()[0], proto.k(),
                               proto.largest(), proto.is_stable());
      break;
    }
    case HloOpcode::kTranspose:
      instruction =
          CreateTranspose(shape, operands(0),
                          std::vector<int64_t>(proto.dimensions().begin(),
                                               proto.dimensions().end()));
      break;
    case HloOpcode::kBroadcast:
      instruction =
          CreateBroadcast(shape, operands(0),
                          std::vector<int64_t>(proto.dimensions().begin(),
                                               proto.dimensions().end()));
      break;
    case HloOpcode::kMap:
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "Map instruction should have 1 called computation but sees "
          << proto.called_computation_ids_size();
      instruction = CreateMap(shape, all_operands(), computations(0));
      break;
    case HloOpcode::kScan: {
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "Scan instruction should have 1 called computation but sees "
          << proto.called_computation_ids_size();
      int64_t num_carries = proto.num_carries();
      TF_RET_CHECK(num_carries >= 0 && num_carries <= proto.operand_ids_size());
      int64_t num_inputs = proto.operand_ids_size() - num_carries;
      const auto scan_operands = all_operands();
      auto inputs = absl::MakeSpan(scan_operands).subspan(0, num_inputs);
      auto inits =
          absl::MakeSpan(scan_operands).subspan(num_inputs, num_carries);
      instruction =
          CreateScan(shape, inputs, inits, computations(0), proto.dimensions(0),
                     proto.is_reverse(), proto.is_associative());
      break;
    }
    case HloOpcode::kSlice: {
      std::vector<int64_t> slice_starts, slice_limits, slice_strides;
      for (const HloInstructionProto::SliceDimensions& slice_dimensions :
           proto.slice_dimensions()) {
        slice_starts.push_back(slice_dimensions.start());
        slice_limits.push_back(slice_dimensions.limit());
        slice_strides.push_back(slice_dimensions.stride());
      }
      instruction = CreateSlice(shape, operands(0), slice_starts, slice_limits,
                                slice_strides);
      break;
    }
    case HloOpcode::kConstant: {
      // TODO(b/110214922): Revert this to CHECK(proto.has_literal()).
      if (proto.has_literal()) {
        ABSL_ASSIGN_OR_RETURN(
            auto literal,
            Literal::CreateFromProto(proto.literal(), prohibit_empty_literal));
        instruction = CreateConstant(std::move(literal));
        // Literal's shape may have no/different tiling info.
        TF_RET_CHECK(Shape::Equal().MinorToMajorOnlyInLayout()(
            instruction->shape(), shape))
            << instruction->shape().ToString(true) << " vs "
            << shape.ToString(true);
        *instruction->mutable_shape() = shape;
      } else if (prohibit_empty_literal) {
        // A constant instruction with no literal is only valid when the
        // caller explicitly opts out of this check (e.g. tooling that
        // intentionally dumps a module with oversized constants dropped).
        // Without this, HloEvaluator::GetEvaluatedLiteralFor() would later
        // dereference a null literal_ and crash (b/110214922).
        return absl::InvalidArgumentError(
            "Constant instruction proto has no literal");
      } else {
        instruction = std::make_unique<HloConstantInstruction>(shape);
      }
      break;
    }
    case HloOpcode::kFusion: {
      // In the proto, fused computations are held exclusively within the
      // HloInstructionProto and do not appear as an HloComputationProto within
      // the HloModuleProto.
      TF_RET_CHECK(!proto.fusion_kind().empty());
      ABSL_ASSIGN_OR_RETURN(FusionKind fusion_kind,
                       StringToFusionKind(proto.fusion_kind()));

      // Find the fused computation and set its fusion instruction.
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "Expect 1 called computation for fusion instruction but sees "
          << proto.called_computation_ids_size();
      const int64_t fusion_id = proto.called_computation_ids(0);
      auto* fused_computation =
          tsl::gtl::FindPtrOrNull(computation_map, fusion_id);
      TF_RET_CHECK(fused_computation != nullptr)
          << "No fusion computation with id " << fusion_id;
      instruction =
          CreateFusion(shape, fusion_kind, all_operands(), fused_computation);
      auto* fusion_instr = DynCast<HloFusionInstruction>(instruction.get());
      fusion_instr->set_output_to_operand_aliasing(
          output_to_operand_aliasing());
      break;
    }
    case HloOpcode::kRng:
      instruction = CreateRng(shape, proto.distribution(), all_operands());
      break;
    case HloOpcode::kRngBitGenerator:
      instruction =
          CreateRngBitGenerator(shape, operands(0), proto.rng_algorithm());
      break;
    case HloOpcode::kRngGetAndUpdateState:
      instruction = CreateRngGetAndUpdateState(shape, proto.delta());
      break;
    case HloOpcode::kParameter:
      instruction =
          CreateParameter(proto.parameter_number(), shape, proto.name());
      if (!proto.parameter_replication().replicated_at_leaf_buffers().empty()) {
        instruction->set_parameter_replicated_at_leaf_buffers(
            proto.parameter_replication().replicated_at_leaf_buffers());
      }
      break;
    case HloOpcode::kGetTupleElement:
      instruction =
          CreateGetTupleElement(shape, operands(0), proto.tuple_index());
      break;
    case HloOpcode::kReducePrecision:
      instruction = CreateReducePrecision(
          shape, operands(0), proto.exponent_bits(), proto.mantissa_bits());
      break;
    case HloOpcode::kInfeed: {
      TF_RET_CHECK(shape.IsTuple() &&
                   (ShapeUtil::TupleElementCount(shape) == 2))
          << "Infeed should have a tuple shape with 2 operands, but has: "
          << shape;
      const Shape& data_shape = ShapeUtil::GetTupleElementShape(shape, 0);
      instruction =
          CreateInfeed(data_shape, operands(0), proto.infeed_config());
    } break;
    case HloOpcode::kOutfeed: {
      ABSL_ASSIGN_OR_RETURN(Shape outfeed_shape,
                       Shape::FromProto(proto.outfeed_shape()));
      ABSL_RETURN_IF_ERROR(
          ShapeUtil::ValidateShapeWithOptionalLayout(outfeed_shape));
      instruction = CreateOutfeed(outfeed_shape, operands(0), operands(1),
                                  proto.outfeed_config());
      break;
    }
    case HloOpcode::kAllGather:
    case HloOpcode::kAllGatherStart: {
      TF_RET_CHECK(proto.dimensions().size() == 1)
          << "AllGather cannot have more than 1 all-gather dimensions";
      int64_t all_gather_dimension = proto.dimensions(0);
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CollectiveDeviceListBase> device_list,
                       CollectiveDeviceListBase::DeviceListFromProto(proto));

      if (opcode == HloOpcode::kAllGather) {
        instruction =
            CreateAllGather(shape, all_operands(), all_gather_dimension,
                            std::move(device_list), proto.constrain_layout(),
                            channel_id, proto.use_global_device_ids());
      } else {
        instruction = CreateAllGatherStart(
            shape, all_operands(), all_gather_dimension, std::move(device_list),
            proto.constrain_layout(), channel_id,
            proto.use_global_device_ids());
      }
      break;
    }
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kCollectiveReduce: {
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "AllReduce should have 1 called computation but sees "
          << proto.called_computation_ids_size();
      TF_RET_CHECK(proto.channel_id() <= 0 || proto.all_reduce_id() <= 0)
          << "AllReduce cannot have both channel_id() and all_reduce_id()";
      std::optional<int64_t> channel_id;
      if (proto.channel_id() > 0) {
        channel_id = proto.channel_id();
      }
      if (proto.all_reduce_id() > 0) {
        channel_id = proto.all_reduce_id();
      }
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CollectiveDeviceListBase> device_list,
                       CollectiveDeviceListBase::DeviceListFromProto(proto));
      if (opcode == HloOpcode::kAllReduce) {
        instruction =
            CreateAllReduce(shape, all_operands(), computations(0),
                            std::move(device_list), proto.constrain_layout(),
                            channel_id, proto.use_global_device_ids());
      } else if (opcode == HloOpcode::kReduceScatter) {
        TF_RET_CHECK(proto.dimensions().size() == 1)
            << "ReduceScatter cannot have more than 1 scatter dimensions";
        int64_t scatter_dimension = proto.dimensions(0);
        instruction = CreateReduceScatter(
            shape, all_operands(), computations(0), std::move(device_list),
            proto.constrain_layout(), channel_id, proto.use_global_device_ids(),
            scatter_dimension);
      } else if (opcode == HloOpcode::kCollectiveReduce) {
        instruction = CreateCollectiveReduce(
            shape, all_operands(), computations(0), std::move(device_list),
            proto.constrain_layout(), channel_id, proto.use_global_device_ids(),
            proto.has_dynamic_root());
      } else {
        instruction = CreateAllReduceStart(
            shape, all_operands(), computations(0), std::move(device_list),
            proto.constrain_layout(), channel_id,
            proto.use_global_device_ids());
      }
      break;
    }
    case HloOpcode::kAllToAll: {
      std::optional<int64_t> split_dimension;
      if (!proto.dimensions().empty()) {
        TF_RET_CHECK(proto.dimensions().size() == 1)
            << "AllToAll cannot have more than 1 dimension (split dimension)";
        TF_RET_CHECK(all_operands().size() == 1)
            << "AllToAll must have a single operand when the split dimension "
               "is specified";
        split_dimension = proto.dimensions(0);
      }
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CollectiveDeviceListBase> device_list,
                       CollectiveDeviceListBase::DeviceListFromProto(proto));
      instruction =
          CreateAllToAll(shape, all_operands(), std::move(device_list),
                         proto.constrain_layout(), channel_id, split_dimension);
      break;
    }
    case HloOpcode::kRaggedAllToAll: {
      TF_RET_CHECK(all_operands().size() == 6)
          << "RaggedAllToAll must have 6 operands";
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CollectiveDeviceListBase> device_list,
                       CollectiveDeviceListBase::DeviceListFromProto(proto));
      instruction = CreateRaggedAllToAll(shape, all_operands(),
                                         std::move(device_list), channel_id);
      break;
    }
    case HloOpcode::kCollectiveBroadcast: {
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CollectiveDeviceListBase> device_list,
                       CollectiveDeviceListBase::DeviceListFromProto(proto));
      bool has_dynamic_root = proto.has_dynamic_root();
      instruction = CreateCollectiveBroadcast(shape, all_operands(),
                                              std::move(device_list), false,
                                              channel_id, has_dynamic_root);
      break;
    }
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kCollectivePermuteStart: {
      std::vector<std::pair<int64_t, int64_t>> source_target_pairs;
      source_target_pairs.reserve(proto.source_target_pairs_size());
      for (const auto& pair : proto.source_target_pairs()) {
        source_target_pairs.emplace_back(pair.source(), pair.target());
      }
      if (proto.dynamic_slice_sizes_size() == 0) {
        if (opcode == HloOpcode::kCollectivePermute) {
          instruction = CreateCollectivePermute(
              shape, all_operands(), source_target_pairs, channel_id);
        } else if (opcode == HloOpcode::kCollectivePermuteStart) {
          instruction = CreateCollectivePermuteStart(
              shape, all_operands(), source_target_pairs, channel_id);
        } else {
          LOG(FATAL) << "Expect CollectivePermute or CollectivePermuteStart, "
                     << "but got " << opcode;
        }
      } else {
        TF_RET_CHECK(proto.operand_ids_size() == 4)
            << "In-place " << proto.opcode()
            << " instruction should have 4 operands but sees "
            << proto.operand_ids_size();
        std::vector<std::vector<int64_t>> slice_sizes;
        HloInstruction* input = operands(0);
        HloInstruction* input_start_indices = operands(2);
        // The operand shapes determine how dynamic_slice_sizes is split into
        // slices. Neither has been verified yet, so check them before use.
        const auto is_nonempty_tuple = [](const Shape& shape) {
          return shape.IsTuple() && !shape.tuple_shapes().empty();
        };
        TF_RET_CHECK(is_nonempty_tuple(input_start_indices->shape()))
            << proto.name() << " instruction has invalid start indices";
        int proto_index = 0;
        if (input->shape().IsTuple()) {
          TF_RET_CHECK(absl::c_all_of(
              input->shape().tuple_shapes(),
              [](const Shape& shape) { return shape.IsArray(); }))
              << proto.name() << " instruction has invalid input buffers";
          TF_RET_CHECK(input_start_indices->shape().tuple_shapes().size() ==
                       input->shape().tuple_shapes().size())
              << proto.name() << " instruction has invalid start indices";
          TF_RET_CHECK(
              is_nonempty_tuple(input_start_indices->shape().tuple_shapes(0)))
              << proto.name() << " instruction has invalid start indices";
          if (input_start_indices->shape()
                  .tuple_shapes(0)
                  .tuple_shapes(0)
                  .IsArray()) {
            slice_sizes.resize(input->shape().tuple_shapes().size());
            for (int i = 0; i < input->shape().tuple_shapes().size(); ++i) {
              TF_RET_CHECK(is_nonempty_tuple(
                               input_start_indices->shape().tuple_shapes(i)) &&
                           input_start_indices->shape()
                               .tuple_shapes(i)
                               .tuple_shapes(0)
                               .IsArray())
                  << proto.name() << " instruction has invalid start indices";
              slice_sizes[i].resize(
                  input->shape().tuple_shapes(i).dimensions().size());
              for (int j = 0;
                   j < input->shape().tuple_shapes(i).dimensions().size();
                   ++j) {
                TF_RET_CHECK(proto_index < proto.dynamic_slice_sizes_size());
                slice_sizes[i][j] = proto.dynamic_slice_sizes(proto_index);
                proto_index += 1;
              }
            }
          } else {
            const int64_t slices_per_buffer = ShapeUtil::TupleElementCount(
                input_start_indices->shape().tuple_shapes(0));
            slice_sizes.resize(input->shape().tuple_shapes().size() *
                               slices_per_buffer);
            int slice_sizes_count = 0;
            for (int i = 0; i < input->shape().tuple_shapes().size(); ++i) {
              TF_RET_CHECK(
                  input_start_indices->shape().tuple_shapes(i).IsTuple() &&
                  ShapeUtil::TupleElementCount(
                      input_start_indices->shape().tuple_shapes(i)) ==
                      slices_per_buffer)
                  << proto.name() << " instruction has invalid start indices";
              for (int j = 0; j < slices_per_buffer; ++j) {
                slice_sizes[slice_sizes_count].resize(
                    input->shape().tuple_shapes(i).dimensions().size());
                for (int k = 0;
                     k < input->shape().tuple_shapes(i).dimensions().size();
                     ++k) {
                  TF_RET_CHECK(proto_index < proto.dynamic_slice_sizes_size());
                  slice_sizes[slice_sizes_count][k] =
                      proto.dynamic_slice_sizes(proto_index);
                  proto_index += 1;
                }
                slice_sizes_count += 1;
              }
            }
          }
        } else {
          TF_RET_CHECK(input->shape().IsArray())
              << proto.name() << " instruction has an invalid input buffer";
          slice_sizes.resize(
              ShapeUtil::TupleElementCount(input_start_indices->shape()));
          if (input_start_indices->shape().tuple_shapes(0).IsTuple()) {
            for (int i = 0;
                 i < ShapeUtil::TupleElementCount(input_start_indices->shape());
                 ++i) {
              slice_sizes[i].resize(input->shape().dimensions().size());
              for (int j = 0; j < input->shape().dimensions().size(); ++j) {
                TF_RET_CHECK(proto_index < proto.dynamic_slice_sizes_size());
                slice_sizes[i][j] = proto.dynamic_slice_sizes(proto_index);
                proto_index += 1;
              }
            }
          } else {
            slice_sizes.resize(1);
            slice_sizes[0].resize(input->shape().dimensions().size());
            for (int j = 0; j < input->shape().dimensions().size(); ++j) {
              TF_RET_CHECK(proto_index < proto.dynamic_slice_sizes_size());
              slice_sizes[0][j] = proto.dynamic_slice_sizes(proto_index);
              proto_index += 1;
            }
          }
        }
        TF_RET_CHECK(proto_index == proto.dynamic_slice_sizes_size())
            << proto.name() << " instruction has invalid dynamic slice sizes";
        if (opcode == HloOpcode::kCollectivePermute) {
          instruction = CreateCollectivePermute(
              shape, operands(0), operands(1), operands(2), operands(3),
              source_target_pairs, slice_sizes, channel_id);
        } else if (opcode == HloOpcode::kCollectivePermuteStart) {
          instruction = CreateCollectivePermuteStart(
              shape, operands(0), operands(1), operands(2), operands(3),
              source_target_pairs, slice_sizes, channel_id);
        } else {
          LOG(FATAL) << "Expect CollectivePermute or CollectivePermuteStart, "
                     << "but got " << opcode;
        }
      }
      break;
    }
    case HloOpcode::kReplicaId: {
      instruction = CreateReplicaId(shape);
      break;
    }
    case HloOpcode::kPartitionId: {
      instruction = CreatePartitionId(shape);
      break;
    }
    case HloOpcode::kConvolution: {
      TF_RET_CHECK(proto.has_window());
      TF_RET_CHECK(proto.has_convolution_dimension_numbers());
      TF_RET_CHECK(absl::c_all_of(proto.precision_config().operand_precision(),
                                  PrecisionConfig::Precision_IsValid));
      PrecisionConfig precision_config = proto.precision_config();
      precision_config.mutable_operand_precision()->Resize(
          proto.operand_ids_size(), PrecisionConfig::DEFAULT);
      instruction = CreateConvolve(
          shape, all_operands(),
          std::max<int64_t>(proto.feature_group_count(), 1),
          std::max<int64_t>(proto.batch_group_count(), 1), proto.window(),
          proto.convolution_dimension_numbers(), precision_config,
          proto.sparsity_config(), proto.block_scaling_config(),
          proto.conv_kind(), all_computations());
      break;
    }
    case HloOpcode::kReduceWindow:
      TF_RET_CHECK(proto.operand_ids_size() % 2 == 0)
          << "Reduce window should have an even number of operands but "
             "sees "
          << proto.operand_ids_size();
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "ReduceWindow should have 1 called computation but sees "
          << proto.called_computation_ids_size();
      {
        const auto reduce_operands = all_operands();
        auto inputs = absl::MakeSpan(reduce_operands)
                          .subspan(0, reduce_operands.size() / 2);
        auto init_values =
            absl::MakeSpan(reduce_operands)
                .subspan(reduce_operands.size() / 2, reduce_operands.size());
        instruction = CreateReduceWindow(shape, inputs, init_values,
                                         proto.window(), computations(0));
      }
      break;
    case HloOpcode::kSelectAndScatter:
      TF_RET_CHECK(proto.called_computation_ids_size() == 2)
          << "SelectAndScatter should have 2 called computations but sees "
          << proto.called_computation_ids_size();
      instruction = CreateSelectAndScatter(shape, operands(0), computations(0),
                                           proto.window(), operands(1),
                                           operands(2), computations(1));
      break;
    case HloOpcode::kCustomCall: {
      if (proto.constrain_layout()) {
        // A proto RepeatedPtrField cannot be converted to a Span (it is a
        // vector of pointers essentially) so create a vector of shapes to pass
        // in.
        std::vector<Shape> operand_shapes;
        const auto& operand_shapes_with_layout =
            proto.operand_shapes_with_layout();
        operand_shapes.reserve(operand_shapes_with_layout.size());
        for (const ShapeProto& shape_proto : operand_shapes_with_layout) {
          ABSL_ASSIGN_OR_RETURN(Shape shape, Shape::FromProto(shape_proto));
          operand_shapes.emplace_back(std::move(shape));
        }
        TF_RET_CHECK(proto.called_computation_ids_size() <= 1);
        if (proto.called_computation_ids_size() == 1) {
          instruction =
              CreateCustomCall(shape, all_operands(), computations(0),
                               proto.custom_call_target(), operand_shapes,
                               proto.backend_config());
        } else {
          instruction = CreateCustomCall(
              shape, all_operands(), proto.custom_call_target(), operand_shapes,
              proto.backend_config());
        }
      } else {
        if (proto.called_computation_ids_size() == 1) {
          instruction = CreateCustomCall(shape, all_operands(), computations(0),
                                         proto.custom_call_target(),
                                         proto.backend_config());
        } else if (proto.called_computation_ids_size() > 1) {
          instruction = CreateCustomCall(
              shape, all_operands(), all_computations(),
              proto.custom_call_target(), proto.backend_config());

        } else {
          instruction = CreateCustomCall(shape, all_operands(),
                                         proto.custom_call_target(),
                                         proto.backend_config());
        }
      }
      auto custom_call_instr =
          Cast<HloCustomCallInstruction>(instruction.get());
      if (proto.has_window()) {
        custom_call_instr->set_window(proto.window());
      }
      if (proto.has_literal()) {
        ABSL_ASSIGN_OR_RETURN(
            auto literal,
            Literal::CreateFromProto(proto.literal(), prohibit_empty_literal));
        custom_call_instr->set_literal(std::move(literal));
      }
      if (proto.has_convolution_dimension_numbers()) {
        custom_call_instr->set_convolution_dimension_numbers(
            proto.convolution_dimension_numbers());
      }
      custom_call_instr->set_feature_group_count(std::max(
          static_cast<int64_t>(proto.feature_group_count()), int64_t{1}));
      custom_call_instr->set_batch_group_count(std::max(
          static_cast<int64_t>(proto.batch_group_count()), int64_t{1}));
      custom_call_instr->set_custom_call_has_side_effect(
          proto.custom_call_has_side_effect());
      custom_call_instr->set_padding_type(proto.padding_type());

      TF_RET_CHECK(absl::c_all_of(proto.precision_config().operand_precision(),
                                  PrecisionConfig::Precision_IsValid));
      PrecisionConfig precision_config = proto.precision_config();
      precision_config.mutable_operand_precision()->Resize(
          proto.operand_ids_size(), PrecisionConfig::DEFAULT);
      *custom_call_instr->mutable_precision_config() = precision_config;
      custom_call_instr->set_output_to_operand_aliasing(
          output_to_operand_aliasing());
      custom_call_instr->set_custom_call_schedule(proto.custom_call_schedule());
      custom_call_instr->set_api_version(proto.custom_call_api_version());
      break;
    }
    case HloOpcode::kPad:
      TF_RET_CHECK(proto.has_padding_config());
      instruction =
          CreatePad(shape, operands(0), operands(1), proto.padding_config());
      break;
    case HloOpcode::kDynamicSlice: {
      std::vector<int64_t> slice_sizes(proto.dynamic_slice_sizes_size());
      absl::c_copy(proto.dynamic_slice_sizes(), slice_sizes.begin());
      TF_RET_CHECK(proto.operand_ids_size() >= 1)
          << "DynamicSlice instruction should have at least 1 operands but "
             "sees "
          << proto.operand_ids_size();
      // TODO(b/118437727): Old form, make the check unconditional.
      if (proto.operand_ids_size() != 2 ||
          operands(1)->shape().dimensions().size() != 1) {
        auto expected_operands = 1 + operands(0)->shape().dimensions().size();
        TF_RET_CHECK(proto.operand_ids_size() == expected_operands)
            << "DynamicSlice instruction should have " << expected_operands
            << " operands, but has " << proto.operand_ids_size();
      }
      const auto& operand_vector = all_operands();
      instruction = CreateDynamicSlice(
          shape, operands(0), absl::MakeSpan(operand_vector).subspan(1),
          slice_sizes);
      break;
    }
    case HloOpcode::kDynamicUpdateSlice: {
      TF_RET_CHECK(proto.operand_ids_size() >= 2)
          << "DynamicUpdateSlice instruction should have at least 2 operands "
             "but sees "
          << proto.operand_ids_size();
      // TODO(b/118437727): Old form, make the check unconditional.
      if (proto.operand_ids_size() != 3 ||
          operands(2)->shape().dimensions().size() != 1) {
        auto expected_operands = 2 + operands(0)->shape().dimensions().size();
        TF_RET_CHECK(proto.operand_ids_size() == expected_operands)
            << "DynamicUpdateSlice instruction should have "
            << expected_operands << " operands, but has "
            << proto.operand_ids_size();
      }
      const auto& operand_vector = all_operands();
      instruction =
          CreateDynamicUpdateSlice(shape, operands(0), operands(1),
                                   absl::MakeSpan(operand_vector).subspan(2));

      break;
    }
    case HloOpcode::kGather: {
      TF_RET_CHECK(proto.has_gather_dimension_numbers())
          << "Gather instruction should have GatherDimensionNumbers set.";
      auto gather_dimension_numbers = std::make_unique<GatherDimensionNumbers>(
          proto.gather_dimension_numbers());
      const std::vector<int64_t> gather_slice_sizes(
          proto.gather_slice_sizes().begin(), proto.gather_slice_sizes().end());
      instruction = CreateGather(shape, operands(0), operands(1),
                                 *gather_dimension_numbers, gather_slice_sizes,
                                 proto.indices_are_sorted());
      break;
    }
    case HloOpcode::kScatter: {
      TF_RET_CHECK(proto.has_scatter_dimension_numbers())
          << "Scatter instruction should have ScatterDimensionNumbers set.";
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "Scatter instruction should have 1 called computation but sees "
          << proto.called_computation_ids_size();
      auto scatter_dimension_numbers =
          std::make_unique<ScatterDimensionNumbers>(
              proto.scatter_dimension_numbers());
      const std::vector<HloInstruction*> scatter_operands = all_operands();
      absl::Span<HloInstruction* const> operand_span(scatter_operands);
      const size_t input_count = scatter_operands.size() / 2;
      instruction = CreateScatter(
          shape, operand_span.first(input_count), scatter_operands[input_count],
          operand_span.last(input_count), computations(0),
          *scatter_dimension_numbers, proto.indices_are_sorted(),
          proto.unique_indices());
      break;
    }
    case HloOpcode::kIota:
      TF_RET_CHECK(proto.dimensions().size() == 1)
          << "Iota instruction should have 1 dimension but sees "
          << proto.dimensions().size();
      instruction = CreateIota(shape, proto.dimensions(0));
      break;
    case HloOpcode::kDot: {
      TF_RET_CHECK(proto.has_dot_dimension_numbers())
          << "Dot instruction should have dot_dimension_numbers.";
      TF_RET_CHECK(absl::c_all_of(proto.precision_config().operand_precision(),
                                  PrecisionConfig::Precision_IsValid));
      PrecisionConfig precision_config = proto.precision_config();
      precision_config.mutable_operand_precision()->Resize(
          proto.operand_ids_size(), PrecisionConfig::DEFAULT);
      instruction = std::make_unique<HloDotInstruction>(
          shape, all_operands(), proto.dot_dimension_numbers(),
          precision_config, proto.sparsity_config(),
          proto.block_scaling_config());
      break;
    }
    case HloOpcode::kDotGeneral: {
      TF_RET_CHECK(proto.operand_ids_size() >= 2)
          << "DotGeneral instruction should have at least 2 operands but sees "
          << proto.operand_ids_size();
      TF_RET_CHECK(proto.has_dot_dimension_numbers())
          << "DotGeneral instruction should have dot_dimension_numbers.";
      TF_RET_CHECK(absl::c_all_of(proto.precision_config().operand_precision(),
                                  PrecisionConfig::Precision_IsValid));
      PrecisionConfig precision_config = proto.precision_config();
      // Only the lhs and rhs have precisions.
      precision_config.mutable_operand_precision()->Resize(
          2, PrecisionConfig::DEFAULT);
      instruction = std::make_unique<HloDotGeneralInstruction>(
          shape, all_operands(), proto.dot_dimension_numbers(),
          precision_config, proto.sparsity_config(),
          proto.block_scaling_config());
      break;
    }
    case HloOpcode::kRaggedDot: {
      int expected_operands = HloRaggedDotInstruction::kOperands;
      TF_RET_CHECK(proto.operand_ids_size() == expected_operands)
          << proto.opcode() << " instruction should have " << expected_operands
          << " operands but sees " << proto.operand_ids_size();
      TF_RET_CHECK(proto.has_ragged_dot_dimension_numbers())
          << "RaggedDot instruction should have ragged_dot_dimension_numbers.";
      TF_RET_CHECK(absl::c_all_of(proto.precision_config().operand_precision(),
                                  PrecisionConfig::Precision_IsValid));
      PrecisionConfig precision_config = proto.precision_config();
      // Only the lhs and rhs have precisions.
      precision_config.mutable_operand_precision()->Resize(
          HloRaggedDotInstruction::kOperands - 1, PrecisionConfig::DEFAULT);
      auto operand_vector = all_operands();
      instruction = std::make_unique<HloRaggedDotInstruction>(
          shape, operands(0), operands(1), operands(2),
          proto.ragged_dot_dimension_numbers(), precision_config);
      break;
    }
    case HloOpcode::kScaledDot: {
      int expected_operands = HloScaledDotInstruction::kOperands;
      TF_RET_CHECK(proto.operand_ids_size() == expected_operands)
          << proto.opcode() << " instruction should have " << expected_operands
          << " operands but sees " << proto.operand_ids_size();
      TF_RET_CHECK(proto.has_dot_dimension_numbers())
          << "ScaledDot instruction should have dot_dimension_numbers.";
      TF_RET_CHECK(absl::c_all_of(proto.precision_config().operand_precision(),
                                  PrecisionConfig::Precision_IsValid));
      PrecisionConfig precision_config = proto.precision_config();
      // Only the lhs and rhs have precisions.
      precision_config.mutable_operand_precision()->Resize(
          HloScaledDotInstruction::kOperands - 2, PrecisionConfig::DEFAULT);
      auto operand_vector = all_operands();
      instruction = std::make_unique<HloScaledDotInstruction>(
          shape, operands(0), operands(1), operands(2), operands(3),
          proto.dot_dimension_numbers(), precision_config);
      break;
    }
    case HloOpcode::kGetDimensionSize:
      TF_RET_CHECK(proto.dimensions().size() == 1);
      instruction =
          CreateGetDimensionSize(shape, operands(0), proto.dimensions(0));
      break;
    case HloOpcode::kSetDimensionSize:
      TF_RET_CHECK(proto.dimensions().size() == 1);
      instruction = CreateSetDimensionSize(shape, operands(0), operands(1),
                                           proto.dimensions(0));
      break;
    case HloOpcode::kReshape: {
      int64_t inferred_dimension = -1;
      if (!proto.dimensions().empty()) {
        inferred_dimension = proto.dimensions()[0];
      }
      TF_RET_CHECK(shape.IsArray() && operands(0)->shape().IsArray() &&
                   (operands(0)->shape().is_unbounded_dynamic() ||
                    ShapeUtil::StaticExtentProduct(shape) ==
                        ShapeUtil::StaticExtentProduct(operands(0)->shape())))
          << "shape: " << ShapeUtil::HumanString(shape)
          << " operand: " << ShapeUtil::HumanString(operands(0)->shape());
      instruction = CreateReshape(shape, operands(0), inferred_dimension);
      break;
    }
    case HloOpcode::kDynamicReshape: {
      TF_RET_CHECK(shape.IsArray() && operands(0)->shape().IsArray() &&
                   ShapeUtil::StaticExtentProduct(shape) ==
                       ShapeUtil::StaticExtentProduct(operands(0)->shape()))
          << "shape: " << ShapeUtil::HumanString(shape)
          << " operand: " << ShapeUtil::HumanString(operands(0)->shape());
      const auto& operand_vector = all_operands();
      instruction = CreateDynamicReshape(
          shape, operands(0), absl::MakeSpan(operand_vector).subspan(1));
      break;
    }
    case HloOpcode::kCall: {
      TF_RET_CHECK(proto.called_computation_ids_size() == 1)
          << "Call should have 1 called computation but has "
          << proto.called_computation_ids_size();
      TF_RET_CHECK(!proto.has_precision_config())
          << instruction->opcode() << proto.name();
      TF_RET_CHECK(!proto.has_dot_dimension_numbers()) << instruction->opcode();

      if (proto.is_composite()) {
        TF_RET_CHECK(proto.has_frontend_attributes())
            << "A composite call op must have frontend attributes";
        auto map = proto.frontend_attributes().map();
        auto name = map.find("composite.name");
        TF_RET_CHECK(name != map.end() && !name->second.empty())
            << "A composite call op must have frontend attributes with key "
               "composite.name whose value is non-empty";

        auto attributes = map.find("composite.attributes");
        TF_RET_CHECK(attributes == map.end() || !attributes->second.empty())
            << "A composite call op must have frontend attributes with key "
               "composite.attributes whose value is default: {} or non-empty";

        auto version_str = map.find("composite.version");
        int64_t version = 0;
        TF_RET_CHECK(
            version_str == map.end() ||
            (absl::SimpleAtoi(version_str->second, &version) && version >= 0))
            << "A composite call op must have frontend attributes with a "
               "composite.version whose value is a non-negative integer but "
               "got: "
            << version_str->second;

        instruction = CreateCompositeCall(
            shape, all_operands(),
            computation_map.at(proto.called_computation_ids()[0]), name->second,
            attributes == map.end() ? "{}" : attributes->second, version);
        instruction->set_output_to_operand_aliasing(
            output_to_operand_aliasing());
      } else {
        instruction = std::make_unique<HloCallInstruction>(
            shape, all_operands(),
            computation_map.at(proto.called_computation_ids()[0]));
        instruction->set_output_to_operand_aliasing(
            output_to_operand_aliasing());
      }
      break;
      case HloOpcode::kAsin:
      case HloOpcode::kAsinh:
      case HloOpcode::kAcos:
      case HloOpcode::kAcosh:
      case HloOpcode::kAtanh:
      case HloOpcode::kCos:
      case HloOpcode::kCosh:
      case HloOpcode::kErf:
      case HloOpcode::kExp:
      case HloOpcode::kExp2:
      case HloOpcode::kExpm1:
      case HloOpcode::kLog:
      case HloOpcode::kLog1p:
      case HloOpcode::kLog2:
      case HloOpcode::kRsqrt:
      case HloOpcode::kLogistic:
      case HloOpcode::kSin:
      case HloOpcode::kSinh:
      case HloOpcode::kSqrt:
      case HloOpcode::kCbrt:
      case HloOpcode::kTanh:
      case HloOpcode::kTan:
        ResultAccuracy result_accuracy = proto.result_accuracy();

        TF_RET_CHECK(ResultAccuracy::Mode_IsValid(result_accuracy.mode()))
            << "Unknown accuracy mode: " << result_accuracy.mode();

        TF_RET_CHECK(result_accuracy.tolerance().rtol() >= 0 &&
                     result_accuracy.tolerance().atol() >= 0 &&
                     result_accuracy.tolerance().ulps() >= 0)
            << "Negative tolerance: "
            << ResultAccuracyToleranceToString(result_accuracy.tolerance());
        instruction = CreateUnary(shape, opcode, operands(0), result_accuracy);
        break;
    }
    default: {
      instruction = absl::WrapUnique(new HloInstruction(opcode, shape));
      if (instruction->opcode() == HloOpcode::kWhile) {
        TF_RET_CHECK(proto.called_computation_ids_size() == 2)
            << "While should have 2 called computation but has "
            << proto.called_computation_ids_size();
      }

      for (const int64_t operand_id : proto.operand_ids()) {
        instruction->AppendOperand(
            instruction_map.at(CalculateLocalId(operand_id)));
      }
      for (const int64_t computation_id : proto.called_computation_ids()) {
        instruction->AppendComputation(computation_map.at(computation_id));
      }

      TF_RET_CHECK(!proto.has_precision_config())
          << instruction->opcode() << proto.DebugString();
      TF_RET_CHECK(!proto.has_dot_dimension_numbers()) << instruction->opcode();
      break;
    }
  }

  for (const int64_t predecessor_id : proto.control_predecessor_ids()) {
    int32_t local_predecessor_id = CalculateLocalId(predecessor_id);
    auto predecessor_it = instruction_map.find(local_predecessor_id);
    TF_RET_CHECK(predecessor_it != instruction_map.end())
        << "No instruction with id " << predecessor_id
        << " (local id: " << local_predecessor_id << ") in computation "
        << proto.name();
    ABSL_RETURN_IF_ERROR(
        predecessor_it->second->AddControlDependencyTo(instruction.get()));
  }

  TF_RET_CHECK(!proto.name().empty());
  instruction->SetAndSanitizeName(proto.name());
  if (!tsl::protobuf::util::MessageDifferencer::Equals(proto.metadata(),
                                                       *kEmptyMetadata)) {
    instruction->mutable_metadata() = proto.metadata();
  }
  if (proto.has_backend_config_payload()) {
    if (proto.backend_config_payload().has_id()) {
      const int id = proto.backend_config_payload().id();
      if (id < 0 || id >= backend_configs.size()) {
        return Internal("Backend config id %d is out of range [0, %d)", id,
                        backend_configs.size());
      }
      instruction->backend_config_ = backend_configs[id];
    } else {
      instruction->backend_config_ = std::make_shared<BackendConfigWrapper>(
          proto.backend_config_payload().value());
    }
  } else {
    instruction->backend_config_ =
        std::make_shared<BackendConfigWrapper>(proto.backend_config());
  }

  TF_RET_CHECK(proto.id() >= 0)
      << "Instruction with negative id: " << proto.id();
  // Drops the most significant 32 bits to ignore parent prefix.
  instruction->local_id_ = CalculateLocalId(proto.id());

  if (proto.has_sharding()) {
    ABSL_ASSIGN_OR_RETURN(HloSharding sharding,
                     HloSharding::FromProto(proto.sharding()));
    // To allow for existing Hlo protos to not fail verification, apply tuple
    // sharding normalization.
    sharding = sharding.NormalizeTupleSharding(instruction->shape());
    instruction->set_sharding(sharding);
  }

  if (proto.has_frontend_attributes()) {
    instruction->set_frontend_attributes(proto.frontend_attributes());
  }

  if (proto.has_statistics_viz()) {
    instruction->set_statistics_viz(proto.statistics_viz());
  }

  if (proto.has_original_value()) {
    const OriginalValueProto& original_value = proto.original_value();
    // Reject shape indices that do not exist in the instruction's shape, as
    // the size of the original value's tuple tree is otherwise unbounded. The
    // elements of a synthetic call are ignored.
    if (!original_value.is_synthetic_call()) {
      for (const OriginalValueElementProto& element :
           original_value.elements()) {
        if (!ShapeUtil::IndexIsValid(instruction->shape(),
                                     element.shape_index())) {
          return InvalidArgument(
              "Original value of instruction %s has shape index {%s} that is "
              "invalid for shape %s",
              proto.name(), absl::StrJoin(element.shape_index(), ","),
              ShapeUtil::HumanString(instruction->shape()));
        }
      }
    }
    instruction->set_original_value(OriginalValue::FromProto(original_value));
  }

  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateParameter(
    int64_t parameter_number, const Shape& shape, absl::string_view name) {
  return std::make_unique<HloParameterInstruction>(parameter_number, shape,
                                                   name);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateConstant(
    Literal literal) {
  return std::make_unique<HloConstantInstruction>(std::move(literal));
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateIota(
    const Shape& shape, int64_t iota_dimension) {
  return std::make_unique<HloIotaInstruction>(shape, iota_dimension);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateTopK(
    const Shape& shape, HloInstruction* input, int64_t k, bool largest,
    bool is_stable) {
  return std::make_unique<HloTopKInstruction>(shape, input, k, largest,
                                              is_stable);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateGetTupleElement(const Shape& shape,
                                      HloInstruction* operand, int64_t index) {
  return std::make_unique<HloGetTupleElementInstruction>(shape, operand, index);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateGetTupleElement(HloInstruction* operand, int64_t index) {
  return std::make_unique<HloGetTupleElementInstruction>(
      operand->shape().tuple_shapes(index), operand, index);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateRng(
    const Shape& shape, RandomDistribution distribution,
    absl::Span<HloInstruction* const> parameters) {
  return std::make_unique<HloRngInstruction>(shape, distribution, parameters);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateRngGetAndUpdateState(const Shape& shape, int64_t delta) {
  return std::make_unique<HloRngGetAndUpdateStateInstruction>(shape, delta);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateRngBitGenerator(const Shape& shape, HloInstruction* state,
                                      RandomAlgorithm algorithm) {
  return std::make_unique<HloRngBitGeneratorInstruction>(shape, state,
                                                         algorithm);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateNary(
    const Shape& shape, HloOpcode opcode,
    absl::Span<HloInstruction* const> operands) {
  if (opcode == HloOpcode::kCopy) {
    // It is impossible to copy an opaque shape, we don't know how big it is.
    CHECK(!shape.IsOpaque());
  }
  auto instruction = absl::WrapUnique(new HloInstruction(opcode, shape));
  for (auto operand : operands) {
    instruction->AppendOperand(operand);
  }
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateUnary(
    const Shape& shape, HloOpcode opcode, HloInstruction* operand,
    std::optional<ResultAccuracy> result_accuracy) {
  // Only certain opcodes are supported with CreateUnary: opcodes of unary
  // instructions with no auxiliary fields.
  switch (opcode) {
    case HloOpcode::kAbs:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kBitcast:
    case HloOpcode::kCeil:
    case HloOpcode::kCollectivePermuteDone:
    case HloOpcode::kCopy:
    case HloOpcode::kCopyDone:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kClz:
    case HloOpcode::kFloor:
    case HloOpcode::kImag:
    case HloOpcode::kIsFinite:
    case HloOpcode::kNot:
    case HloOpcode::kNegate:
    case HloOpcode::kPopulationCount:
    case HloOpcode::kReal:
    case HloOpcode::kSign:
      return CreateNary(shape, opcode, {operand});
    case HloOpcode::kAcos:
    case HloOpcode::kAcosh:
    case HloOpcode::kAsin:
    case HloOpcode::kAsinh:
    case HloOpcode::kAtanh:
    case HloOpcode::kCos:
    case HloOpcode::kCosh:
    case HloOpcode::kErf:
    case HloOpcode::kExp:
    case HloOpcode::kExp2:
    case HloOpcode::kExpm1:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kLog2:
    case HloOpcode::kRsqrt:
    case HloOpcode::kLogistic:
    case HloOpcode::kSin:
    case HloOpcode::kSinh:
    case HloOpcode::kSqrt:
    case HloOpcode::kCbrt:
    case HloOpcode::kTanh:
    case HloOpcode::kTan:
      if (result_accuracy.has_value()) {
        std::unique_ptr<HloInstruction> instruction =
            CreateNary(shape, opcode, {operand});
        if (!IsValidResultAccuracy(*result_accuracy)) {
          LOG(FATAL) << "Invalid result accuracy";
        }
        instruction->set_result_accuracy(result_accuracy.value());
        return instruction;
      }
      return CreateNary(shape, opcode, {operand});
    default:
      LOG(FATAL) << "Invalid unary instruction opcode " << opcode;
  }
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateBinary(
    const Shape& shape, HloOpcode opcode, HloInstruction* lhs,
    HloInstruction* rhs) {
  // Only certain opcodes are supported with CreateBinary: opcodes of binary
  // instructions with no auxiliary fields.
  switch (opcode) {
    case HloOpcode::kAdd:
    case HloOpcode::kAtan2:
    case HloOpcode::kDivide:
    case HloOpcode::kComplex:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kMultiply:
    case HloOpcode::kMulhi:
    case HloOpcode::kPower:
    case HloOpcode::kRemainder:
    case HloOpcode::kSubtract:
    case HloOpcode::kAnd:
    case HloOpcode::kOr:
    case HloOpcode::kXor:
    case HloOpcode::kShiftLeft:
    case HloOpcode::kShiftRightArithmetic:
    case HloOpcode::kShiftRightLogical:
    case HloOpcode::kStochasticConvert:
      break;
    default:
      LOG(FATAL) << "Invalid binary instruction opcode " << opcode;
  }
  return CreateNary(shape, opcode, {lhs, rhs});
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateTernary(
    const Shape& shape, HloOpcode opcode, HloInstruction* lhs,
    HloInstruction* rhs, HloInstruction* ehs) {
  // Only certain opcodes are supported with CreateTernary: opcodes of ternary
  // instructions with no auxiliary fields.
  switch (opcode) {
    case HloOpcode::kClamp:
    case HloOpcode::kFma:
    case HloOpcode::kSelect:
      break;
    default:
      LOG(FATAL) << "Invalid ternary instruction opcode " << opcode;
  }
  return CreateNary(shape, opcode, {lhs, rhs, ehs});
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateVariadic(
    const Shape& shape, HloOpcode opcode,
    absl::Span<HloInstruction* const> operands) {
  std::optional<int> arity = HloOpcodeArity(opcode);
  CHECK(!arity.has_value() || arity.value() == operands.size());
  return CreateNary(shape, opcode, operands);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateMap(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* map_computation) {
  return std::make_unique<HloMapInstruction>(shape, operands, map_computation);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateConvolve(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    int64_t feature_group_count, int64_t batch_group_count,
    const Window& window, const ConvolutionDimensionNumbers& dimension_numbers,
    const PrecisionConfig& precision_config,
    const SparsityConfig& sparsity_config,
    const BlockScalingConfig& block_scaling_config,
    ConvolutionKind convolution_kind,
    absl::Span<HloComputation* const> called_computations) {
  return std::make_unique<HloConvolutionInstruction>(
      shape, operands, feature_group_count, batch_group_count, window,
      dimension_numbers, precision_config, sparsity_config,
      block_scaling_config, convolution_kind, called_computations);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateFft(
    const Shape& shape, HloInstruction* operand, FftType fft_type,
    absl::Span<const int64_t> fft_length) {
  return std::make_unique<HloFftInstruction>(shape, operand, fft_type,
                                             fft_length);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAsyncStart(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* async_computation,
    absl::string_view async_execution_thread) {
  return std::make_unique<HloAsyncStartInstruction>(
      HloOpcode::kAsyncStart, shape, operands, async_computation,
      async_execution_thread);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAsyncUpdate(
    const Shape& shape, HloInstruction* operand,
    std::optional<HloOpcode> async_wrapped_opcode,
    HloComputation* async_computation) {
  return CreateAsyncUpdate(shape, absl::Span<HloInstruction* const>({operand}),
                           async_wrapped_opcode, async_computation);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAsyncUpdate(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    std::optional<HloOpcode> async_wrapped_opcode,
    HloComputation* async_computation) {
  CHECK_GE(operands.size(), 1);
  CHECK_NE(operands[0], nullptr);
  auto instruction = std::make_unique<HloAsyncUpdateInstruction>(
      shape, operands, async_wrapped_opcode);

  HloComputation* upstream_comp = nullptr;
  HloInstruction* prev_async = operands[0];
  if (HloInstruction* producer = FindUpstreamAsyncProducer(prev_async)) {
    if (auto* async_inst = DynCast<HloAsyncInstruction>(producer)) {
      upstream_comp = async_inst->async_wrapped_computation();
    }
  }
  if (async_computation != nullptr && async_computation != upstream_comp) {
    instruction->AppendComputation(async_computation);
  }

  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAsyncDone(
    const Shape& shape, HloInstruction* operand,
    std::optional<HloOpcode> async_wrapped_opcode,
    HloComputation* async_computation) {
  HloComputation* upstream_comp = nullptr;
  if (HloInstruction* producer = FindUpstreamAsyncProducer(operand)) {
    if (auto* async_inst = DynCast<HloAsyncInstruction>(producer)) {
      upstream_comp = async_inst->async_wrapped_computation();
    }
  }
  auto instruction = absl::WrapUnique(new HloAsyncInstruction(
      HloOpcode::kAsyncDone, shape,
      absl::Span<HloInstruction* const>({operand}), async_wrapped_opcode));
  if (async_computation != nullptr && async_computation != upstream_comp) {
    instruction->AppendComputation(async_computation);
  }
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCopyStart(
    const Shape& shape, HloInstruction* operand,
    std::optional<int> cross_program_prefetch) {
  return std::make_unique<HloCopyStartInstruction>(shape, operand,
                                                   cross_program_prefetch);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCompare(
    const Shape& shape, HloInstruction* lhs, HloInstruction* rhs,
    ComparisonDirection direction, std::optional<ComparisonOrder> order) {
  return std::make_unique<HloCompareInstruction>(shape, lhs, rhs, direction,
                                                 order);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateTriangularSolve(const Shape& shape, HloInstruction* a,
                                      HloInstruction* b,
                                      const TriangularSolveOptions& options) {
  return std::make_unique<HloTriangularSolveInstruction>(shape, a, b, options);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCholesky(
    const Shape& shape, HloInstruction* a, const CholeskyOptions& options) {
  return std::make_unique<HloCholeskyInstruction>(shape, a, options);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateDot(
    const Shape& shape, HloInstruction* lhs, HloInstruction* rhs,
    const DotDimensionNumbers& dimension_numbers,
    const PrecisionConfig& precision_config) {
  return CreateDot(shape, {lhs, rhs}, dimension_numbers, precision_config);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateDot(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    const DotDimensionNumbers& dimension_numbers,
    const PrecisionConfig& precision_config,
    const SparsityConfig& sparsity_config,
    const BlockScalingConfig& block_scaling_config) {
  return std::make_unique<HloDotInstruction>(shape, operands, dimension_numbers,
                                             precision_config, sparsity_config,
                                             block_scaling_config);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateDotGeneral(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    const DotDimensionNumbers& dimension_numbers,
    const PrecisionConfig& precision_config,
    const SparsityConfig& sparsity_config,
    const BlockScalingConfig& block_scaling_config) {
  return std::make_unique<HloDotGeneralInstruction>(
      shape, operands, dimension_numbers, precision_config, sparsity_config,
      block_scaling_config);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateRaggedDot(
    const Shape& shape, HloInstruction* lhs, HloInstruction* rhs,
    HloInstruction* group_sizes,
    const RaggedDotDimensionNumbers& dimension_numbers,
    const PrecisionConfig& precision_config) {
  return std::make_unique<HloRaggedDotInstruction>(
      shape, lhs, rhs, group_sizes, dimension_numbers, precision_config);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateScaledDot(
    const Shape& shape, HloInstruction* lhs, HloInstruction* rhs,
    HloInstruction* lhs_scale, HloInstruction* rhs_scale,
    const DotDimensionNumbers& dimension_numbers,
    const PrecisionConfig& precision_config) {
  return std::make_unique<HloScaledDotInstruction>(shape, lhs, rhs, lhs_scale,
                                                   rhs_scale, dimension_numbers,
                                                   precision_config);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateReducePrecision(const Shape& shape,
                                      HloInstruction* operand,
                                      const int exponent_bits,
                                      const int mantissa_bits) {
  return std::make_unique<HloReducePrecisionInstruction>(
      shape, operand, exponent_bits, mantissa_bits);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAllGather(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    int64_t all_gather_dimension,
    std::shared_ptr<CollectiveDeviceListBase> device_list,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    bool use_global_device_ids) {
  return std::make_unique<HloAllGatherInstruction>(
      HloOpcode::kAllGather, shape, operands, all_gather_dimension,
      std::move(device_list), constrain_layout, channel_id,
      use_global_device_ids);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAllGather(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    int64_t all_gather_dimension, absl::Span<const ReplicaGroup> replica_groups,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    bool use_global_device_ids) {
  return CreateAllGather(shape, operands, all_gather_dimension,
                         std::make_shared<CollectiveDeviceList>(replica_groups),
                         constrain_layout, channel_id, use_global_device_ids);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateAllGatherStart(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    int64_t all_gather_dimension,
    std::shared_ptr<CollectiveDeviceListBase> device_list,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    bool use_global_device_ids) {
  return std::make_unique<HloAllGatherInstruction>(
      HloOpcode::kAllGatherStart, shape, operands, all_gather_dimension,
      std::move(device_list), constrain_layout, channel_id,
      use_global_device_ids);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateAllGatherStart(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    int64_t all_gather_dimension, absl::Span<const ReplicaGroup> replica_groups,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    bool use_global_device_ids) {
  return CreateAllGatherStart(
      shape, operands, all_gather_dimension,
      std::make_shared<CollectiveDeviceList>(replica_groups), constrain_layout,
      channel_id, use_global_device_ids);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAllReduce(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* reduce_computation,
    std::shared_ptr<CollectiveDeviceListBase> device_list,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    bool use_global_device_ids) {
  return std::make_unique<HloAllReduceInstruction>(
      HloOpcode::kAllReduce, shape, operands, reduce_computation,
      std::move(device_list), constrain_layout, channel_id,
      use_global_device_ids);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAllReduce(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* reduce_computation,
    absl::Span<const ReplicaGroup> replica_groups, bool constrain_layout,
    const std::optional<int64_t>& channel_id, bool use_global_device_ids) {
  return CreateAllReduce(shape, operands, reduce_computation,
                         std::make_shared<CollectiveDeviceList>(replica_groups),
                         constrain_layout, channel_id, use_global_device_ids);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateReduceScatter(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* reduce_computation,
    std::shared_ptr<CollectiveDeviceListBase> device_list,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    bool use_global_device_ids, int64_t scatter_dimension) {
  return std::make_unique<HloReduceScatterInstruction>(
      shape, operands, reduce_computation, std::move(device_list),
      constrain_layout, channel_id, use_global_device_ids, scatter_dimension);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateReduceScatter(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* reduce_computation,
    absl::Span<const ReplicaGroup> replica_groups, bool constrain_layout,
    const std::optional<int64_t>& channel_id, bool use_global_device_ids,
    int64_t scatter_dimension) {
  return CreateReduceScatter(
      shape, operands, reduce_computation,
      std::make_shared<CollectiveDeviceList>(replica_groups), constrain_layout,
      channel_id, use_global_device_ids, scatter_dimension);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateAllReduceStart(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* reduce_computation,
    std::shared_ptr<CollectiveDeviceListBase> device_list,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    bool use_global_device_ids) {
  return std::make_unique<HloAllReduceInstruction>(
      HloOpcode::kAllReduceStart, shape, operands, reduce_computation,
      std::move(device_list), constrain_layout, channel_id,
      use_global_device_ids);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateAllReduceStart(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* reduce_computation,
    absl::Span<const ReplicaGroup> replica_groups, bool constrain_layout,
    const std::optional<int64_t>& channel_id, bool use_global_device_ids) {
  return CreateAllReduceStart(
      shape, operands, reduce_computation,
      std::make_shared<CollectiveDeviceList>(replica_groups), constrain_layout,
      channel_id, use_global_device_ids);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAllToAll(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    std::shared_ptr<CollectiveDeviceListBase> device_list,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    const std::optional<int64_t>& split_dimension) {
  return std::make_unique<HloAllToAllInstruction>(
      shape, operands, std::move(device_list), constrain_layout, channel_id,
      split_dimension);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAllToAll(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    absl::Span<const ReplicaGroup> replica_groups, bool constrain_layout,
    const std::optional<int64_t>& channel_id,
    const std::optional<int64_t>& split_dimension) {
  return CreateAllToAll(shape, operands,
                        std::make_shared<CollectiveDeviceList>(replica_groups),
                        constrain_layout, channel_id, split_dimension);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateRaggedAllToAll(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    std::shared_ptr<CollectiveDeviceListBase> device_list,
    const std::optional<int64_t>& channel_id) {
  return std::make_unique<HloRaggedAllToAllInstruction>(
      shape, operands, std::move(device_list), channel_id);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateRaggedAllToAll(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    absl::Span<const ReplicaGroup> replica_groups,
    const std::optional<int64_t>& channel_id) {
  return CreateRaggedAllToAll(
      shape, operands, std::make_shared<CollectiveDeviceList>(replica_groups),
      channel_id);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCollectiveReduce(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* reduce_computation,
    std::shared_ptr<CollectiveDeviceListBase> device_list,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    bool use_global_device_ids, bool has_dynamic_root) {
  return std::make_unique<HloCollectiveReduceInstruction>(
      shape, operands, reduce_computation, std::move(device_list),
      constrain_layout, channel_id, use_global_device_ids, has_dynamic_root);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCollectiveBroadcast(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    std::shared_ptr<CollectiveDeviceListBase> device_list,
    bool constrain_layout, const std::optional<int64_t>& channel_id,
    bool has_dynamic_root) {
  return std::make_unique<HloCollectiveBroadcastInstruction>(
      HloOpcode::kCollectiveBroadcast, shape, operands, std::move(device_list),
      constrain_layout, channel_id, has_dynamic_root);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCollectiveBroadcast(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    absl::Span<const ReplicaGroup> replica_groups, bool constrain_layout,
    const std::optional<int64_t>& channel_id, bool has_dynamic_root) {
  return CreateCollectiveBroadcast(
      shape, operands, std::make_shared<CollectiveDeviceList>(replica_groups),
      constrain_layout, channel_id, has_dynamic_root);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCollectivePermute(
    const Shape& shape, HloInstruction* operand,
    const std::vector<std::pair<int64_t, int64_t>>& source_target_pairs,
    const std::optional<int64_t>& channel_id) {
  return std::make_unique<HloCollectivePermuteInstruction>(
      HloOpcode::kCollectivePermute, shape,
      absl::Span<HloInstruction* const>(&operand, 1), source_target_pairs,
      channel_id);
}
// overloaded function of above CreateCollectivePermute for multiple operands
/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCollectivePermute(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    const std::vector<std::pair<int64_t, int64_t>>& source_target_pairs,
    const std::optional<int64_t>& channel_id) {
  return std::make_unique<HloCollectivePermuteInstruction>(
      HloOpcode::kCollectivePermute, shape, operands, source_target_pairs,
      channel_id);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCollectivePermute(
    const Shape& shape, HloInstruction* input, HloInstruction* output,
    HloInstruction* input_start_indices, HloInstruction* output_start_indices,
    absl::Span<const std::pair<int64_t, int64_t>> source_target_pairs,
    absl::Span<const std::vector<int64_t>> slice_sizes,
    const std::optional<int64_t>& channel_id) {
  return std::make_unique<HloCollectivePermuteInstruction>(
      HloOpcode::kCollectivePermute, shape, input, output, input_start_indices,
      output_start_indices, source_target_pairs, slice_sizes, channel_id);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCollectivePermuteStart(
    const Shape& shape, HloInstruction* operand,
    const std::vector<std::pair<int64_t, int64_t>>& source_target_pairs,
    const std::optional<int64_t>& channel_id) {
  return std::make_unique<HloCollectivePermuteInstruction>(
      HloOpcode::kCollectivePermuteStart, shape,
      absl::Span<HloInstruction* const>(&operand, 1), source_target_pairs,
      channel_id);
}
// overloaded function of above CreateCollectivePermuteStart for multiple
// operands
/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCollectivePermuteStart(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    const std::vector<std::pair<int64_t, int64_t>>& source_target_pairs,
    const std::optional<int64_t>& channel_id) {
  return std::make_unique<HloCollectivePermuteInstruction>(
      HloOpcode::kCollectivePermuteStart, shape, operands, source_target_pairs,
      channel_id);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCollectivePermuteStart(
    const Shape& shape, HloInstruction* input, HloInstruction* output,
    HloInstruction* input_start_indices, HloInstruction* output_start_indices,
    absl::Span<const std::pair<int64_t, int64_t>> source_target_pairs,
    absl::Span<const std::vector<int64_t>> slice_sizes,
    const std::optional<int64_t>& channel_id) {
  return std::make_unique<HloCollectivePermuteInstruction>(
      HloOpcode::kCollectivePermuteStart, shape, input, output,
      input_start_indices, output_start_indices, source_target_pairs,
      slice_sizes, channel_id);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateReplicaId(
    const Shape& shape) {
  CHECK(Shape::Equal().IgnoreLayout()(shape, ShapeUtil::MakeShape(U32, {})))
      << "HloInstruction replica-id must have a shape of u32[], but "
      << shape.ToString() << " is specified";
  return absl::WrapUnique(new HloInstruction(HloOpcode::kReplicaId, shape));
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreatePartitionId(
    const Shape& shape) {
  CHECK(Shape::Equal().IgnoreLayout()(shape, ShapeUtil::MakeShape(U32, {})))
      << "HloInstruction partition-id must have a shape of u32[], but "
      << shape.ToString() << " is specified";
  return absl::WrapUnique(new HloInstruction(HloOpcode::kPartitionId, shape));
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateInfeed(
    const Shape& infeed_shape, HloInstruction* token_operand,
    absl::string_view config) {
  return std::make_unique<HloInfeedInstruction>(infeed_shape, token_operand,
                                                std::string(config));
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateOutfeed(
    const Shape& outfeed_shape, HloInstruction* operand,
    HloInstruction* token_operand, absl::string_view outfeed_config) {
  return std::make_unique<HloOutfeedInstruction>(outfeed_shape, operand,
                                                 token_operand, outfeed_config);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateSend(
    HloInstruction* operand, HloInstruction* token,
    std::optional<int64_t> channel_id, bool is_host_transfer) {
  return std::make_unique<HloSendInstruction>(operand, token, channel_id,
                                              is_host_transfer);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateSendDone(
    HloInstruction* operand, std::optional<int64_t> channel_id,
    bool is_host_transfer) {
  return std::make_unique<HloSendDoneInstruction>(operand, channel_id,
                                                  is_host_transfer);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateRecv(
    const Shape& shape, HloInstruction* token,
    std::optional<int64_t> channel_id, bool is_host_transfer) {
  return std::make_unique<HloRecvInstruction>(shape, token, channel_id,
                                              is_host_transfer);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateRecvDone(
    HloInstruction* operand, std::optional<int64_t> channel_id,
    bool is_host_transfer) {
  return std::make_unique<HloRecvDoneInstruction>(operand, channel_id,
                                                  is_host_transfer);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateReverse(
    const Shape& shape, HloInstruction* operand,
    absl::Span<const int64_t> dimensions) {
  return std::make_unique<HloReverseInstruction>(shape, operand, dimensions);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateShuffle(
    const Shape& shape, HloInstruction* operand,
    absl::Span<const int64_t> dimensions, const ShuffleMode& mode) {
  return std::make_unique<HloShuffleInstruction>(shape, operand, dimensions,
                                                 mode);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateAfterAll(
    absl::Span<HloInstruction* const> operands) {
  CHECK(!operands.empty());
  auto instruction = absl::WrapUnique(
      new HloInstruction(HloOpcode::kAfterAll, ShapeUtil::MakeTokenShape()));
  for (auto operand : operands) {
    instruction->AppendOperand(operand);
  }
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateToken() {
  return absl::WrapUnique(
      new HloInstruction(HloOpcode::kAfterAll, ShapeUtil::MakeTokenShape()));
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateAddDependency(HloInstruction* data_operand,
                                    HloInstruction* token_operand) {
  auto instruction = absl::WrapUnique(
      new HloInstruction(HloOpcode::kAddDependency, data_operand->shape()));
  instruction->AppendOperand(data_operand);
  instruction->AppendOperand(token_operand);
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateWhile(
    const Shape& shape, HloComputation* condition, HloComputation* body,
    HloInstruction* init) {
  auto instruction =
      absl::WrapUnique(new HloInstruction(HloOpcode::kWhile, shape));
  instruction->AppendOperand(init);
  // Body comes before condition computation in the vector.
  instruction->AppendComputation(body);
  instruction->AppendComputation(condition);
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateConditional(
    const Shape& shape, HloInstruction* pred,
    HloInstruction* true_computation_arg, HloComputation* true_computation,
    HloInstruction* false_computation_arg, HloComputation* false_computation) {
  auto instruction =
      absl::WrapUnique(new HloInstruction(HloOpcode::kConditional, shape));
  instruction->AppendOperand(pred);
  instruction->AppendOperand(true_computation_arg);
  instruction->AppendOperand(false_computation_arg);
  // In called_computations, the index of true_computation must be 0 and that
  // of false computation must be 1, as defined by kTrueComputationIndex and
  // kFalseComputationIndex.
  instruction->AppendComputation(true_computation);
  instruction->AppendComputation(false_computation);
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateConditional(
    const Shape& shape, HloInstruction* branch_index,
    absl::Span<HloComputation* const> branch_computations,
    absl::Span<HloInstruction* const> branch_computation_args) {
  auto instruction =
      absl::WrapUnique(new HloInstruction(HloOpcode::kConditional, shape));
  instruction->AppendOperand(branch_index);
  CHECK_EQ(branch_computations.size(), branch_computation_args.size());
  for (int i = 0; i < branch_computations.size(); ++i) {
    instruction->AppendComputation(branch_computations[i]);
    instruction->AppendOperand(branch_computation_args[i]);
  }
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateSlice(
    const Shape& shape, HloInstruction* operand,
    absl::Span<const int64_t> start_indices,
    absl::Span<const int64_t> limit_indices,
    absl::Span<const int64_t> strides) {
  return std::make_unique<HloSliceInstruction>(shape, operand, start_indices,
                                               limit_indices, strides);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateDynamicSlice(
    const Shape& shape, HloInstruction* operand,
    absl::Span<HloInstruction* const> start_indices,
    absl::Span<const int64_t> slice_sizes) {
  return std::make_unique<HloDynamicSliceInstruction>(
      shape, operand, start_indices, slice_sizes);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateDynamicUpdateSlice(
    const Shape& shape, HloInstruction* operand, HloInstruction* update,
    absl::Span<HloInstruction* const> start_indices) {
  return std::make_unique<HloDynamicUpdateSliceInstruction>(
      shape, operand, update, start_indices);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateConcatenate(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    int64_t dimension) {
  return std::make_unique<HloConcatenateInstruction>(shape, operands,
                                                     dimension);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateConvert(
    const Shape& shape, HloInstruction* operand) {
  auto instruction =
      absl::WrapUnique(new HloInstruction(HloOpcode::kConvert, shape));
  instruction->AppendOperand(operand);
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateBitcastConvert(const Shape& shape,
                                     HloInstruction* operand) {
  auto instruction =
      absl::WrapUnique(new HloInstruction(HloOpcode::kBitcastConvert, shape));
  instruction->AppendOperand(operand);
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateStochasticConvert(const Shape& shape,
                                        HloInstruction* operand,
                                        HloInstruction* random) {
  auto instruction = absl::WrapUnique(
      new HloInstruction(HloOpcode::kStochasticConvert, shape));
  instruction->AppendOperand(operand);
  instruction->AppendOperand(random);
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateBitcast(
    const Shape& shape, HloInstruction* operand) {
  auto instruction =
      absl::WrapUnique(new HloInstruction(HloOpcode::kBitcast, shape));
  instruction->AppendOperand(operand);
  return instruction;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateReduce(
    const Shape& shape, HloInstruction* operand, HloInstruction* init_value,
    absl::Span<const int64_t> dimensions_to_reduce,
    HloComputation* reduce_computation) {
  return absl::WrapUnique(new HloReduceInstruction(
      shape, {operand, init_value}, dimensions_to_reduce, reduce_computation));
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateReduce(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    absl::Span<HloInstruction* const> init_values,
    absl::Span<const int64_t> dimensions_to_reduce,
    HloComputation* reduce_computation) {
  std::vector<HloInstruction*> all_args;
  all_args.reserve(operands.size() * 2);
  all_args.insert(all_args.end(), operands.begin(), operands.end());
  all_args.insert(all_args.end(), init_values.begin(), init_values.end());
  return std::make_unique<HloReduceInstruction>(
      shape, all_args, dimensions_to_reduce, reduce_computation);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateReduce(
    const Shape& shape, HloInstruction* tuple_of_instructions,
    absl::Span<HloInstruction* const> init_values,
    absl::Span<const int64_t> dimensions_to_reduce,
    HloComputation* reduce_computation) {
  if (!tuple_of_instructions->shape().IsTuple()) {
    CHECK_EQ(init_values.size(), 1)
        << "The first input has to be a tuple, or the number of init values "
           "has to be one.";
    return CreateReduce(shape, tuple_of_instructions, init_values[0],
                        dimensions_to_reduce, reduce_computation);
  }
  const int tuple_size = tuple_of_instructions->shape().tuple_shapes().size();
  absl::InlinedVector<HloInstruction*, 4> inputs;
  inputs.reserve(tuple_size);
  for (int idx = 0; idx < tuple_size; ++idx) {
    std::unique_ptr<HloInstruction> gte =
        HloInstruction::CreateGetTupleElement(tuple_of_instructions, idx);
    inputs.push_back(
        tuple_of_instructions->parent()->AddInstruction(std::move(gte)));
  }
  return CreateReduce(shape, inputs, init_values, dimensions_to_reduce,
                      reduce_computation);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateScan(
    const Shape& shape, absl::Span<HloInstruction* const> inputs,
    absl::Span<HloInstruction* const> inits, HloComputation* to_apply,
    int64_t scan_dimension, bool is_reverse, TriState is_associative) {
  return std::make_unique<HloScanInstruction>(shape, inputs, inits, to_apply,
                                              scan_dimension, is_reverse,
                                              is_associative);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateReduceWindow(
    const Shape& shape, HloInstruction* operand, HloInstruction* init_value,
    const Window& window, HloComputation* reduce_computation) {
  return std::make_unique<HloReduceWindowInstruction>(
      shape, operand, init_value, window, reduce_computation);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateReduceWindow(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    absl::Span<HloInstruction* const> init_values, const Window& window,
    HloComputation* reduce_computation) {
  return std::make_unique<HloReduceWindowInstruction>(
      shape, operands, init_values, window, reduce_computation);
}
/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateBatchNormTraining(const Shape& shape,
                                        HloInstruction* operand,
                                        HloInstruction* scale,
                                        HloInstruction* offset, float epsilon,
                                        int64_t feature_index) {
  return std::make_unique<HloBatchNormTrainingInstruction>(
      shape, operand, scale, offset, epsilon, feature_index);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateBatchNormInference(
    const Shape& shape, HloInstruction* operand, HloInstruction* scale,
    HloInstruction* offset, HloInstruction* mean, HloInstruction* variance,
    float epsilon, int64_t feature_index) {
  return std::make_unique<HloBatchNormInferenceInstruction>(
      shape, operand, scale, offset, mean, variance, epsilon, feature_index);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateBatchNormGrad(const Shape& shape, HloInstruction* operand,
                                    HloInstruction* scale, HloInstruction* mean,
                                    HloInstruction* variance,
                                    HloInstruction* grad_output, float epsilon,
                                    int64_t feature_index) {
  return std::make_unique<HloBatchNormGradInstruction>(
      shape, operand, scale, mean, variance, grad_output, epsilon,
      feature_index);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateSelectAndScatter(
    const Shape& shape, HloInstruction* operand, HloComputation* select,
    const Window& window, HloInstruction* source, HloInstruction* init_value,
    HloComputation* scatter) {
  return std::make_unique<HloSelectAndScatterInstruction>(
      shape, operand, select, window, source, init_value, scatter);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateBroadcast(
    const Shape& shape, HloInstruction* operand,
    absl::Span<const int64_t> broadcast_dimensions) {
  return std::make_unique<HloBroadcastInstruction>(shape, operand,
                                                   broadcast_dimensions);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateGetDimensionSize(const Shape& shape,
                                       HloInstruction* operand,
                                       int64_t dimension) {
  return std::make_unique<HloGetDimensionSizeInstruction>(shape, operand,
                                                          dimension);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateSetDimensionSize(const Shape& shape,
                                       HloInstruction* operand,
                                       HloInstruction* val, int64_t dimension) {
  return std::make_unique<HloSetDimensionSizeInstruction>(shape, operand, val,
                                                          dimension);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateBroadcastSequence(
    const Shape& output_shape, HloInstruction* operand,
    absl::FunctionRef<HloInstruction*(std::unique_ptr<HloInstruction>)> adder) {
  CHECK(ShapeUtil::IsScalar(operand->shape()) ||
        operand->shape().dimensions().size() ==
            output_shape.dimensions().size());
  Shape broadcast_shape = ShapeUtil::ChangeElementType(
      output_shape, operand->shape().element_type());
  // Do explicit broadcast for scalar.
  if (ShapeUtil::IsScalar(operand->shape())) {
    auto broadcast =
        HloInstruction::CreateBroadcast(broadcast_shape, operand, {});
    broadcast->set_metadata(operand->metadata());
    if (operand->has_sharding()) {
      broadcast->copy_sharding(operand);
    }
    broadcast->set_frontend_attributes(operand->frontend_attributes());
    broadcast->set_statistics_viz(operand->statistics_viz());
    return broadcast;
  }
  // Do explicit broadcast for degenerate broadcast.
  std::vector<int64_t> broadcast_dimensions;
  std::vector<int64_t> reshaped_dimensions;
  for (int i = 0; i < operand->shape().dimensions().size(); ++i) {
    if (operand->shape().dimensions(i) == output_shape.dimensions(i)) {
      broadcast_dimensions.push_back(i);
      reshaped_dimensions.push_back(operand->shape().dimensions(i));
    } else {
      CHECK_EQ(operand->shape().dimensions(i), 1)
          << "An explicit broadcast sequence requires the broadcasted "
             "dimensions to be trivial; operand: "
          << operand->ToString() << "; output_shape: " << output_shape;
    }
  }
  // Eliminate the size one dimensions.
  HloInstruction* reshaped_operand = adder(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(operand->shape().element_type(),
                           reshaped_dimensions),
      operand));
  reshaped_operand->set_metadata(operand->metadata());
  if (operand->has_sharding()) {
    reshaped_operand->copy_sharding(operand);
  }
  reshaped_operand->set_frontend_attributes(operand->frontend_attributes());
  reshaped_operand->set_statistics_viz(operand->statistics_viz());
  // Broadcast 'reshape' up to the larger size.
  auto broadcast = HloInstruction::CreateBroadcast(
      broadcast_shape, reshaped_operand, broadcast_dimensions);
  broadcast->set_metadata(operand->metadata());
  if (operand->has_sharding()) {
    broadcast->copy_sharding(operand);
  }
  broadcast->set_frontend_attributes(operand->frontend_attributes());
  broadcast->set_statistics_viz(operand->statistics_viz());
  return broadcast;
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreatePad(
    const Shape& shape, HloInstruction* operand, HloInstruction* padding_value,
    const PaddingConfig& padding_config) {
  return std::make_unique<HloPadInstruction>(shape, operand, padding_value,
                                             padding_config);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateReshape(
    const Shape& shape, HloInstruction* operand, int64_t inferred_dimension) {
  CHECK(operand->shape().is_unbounded_dynamic() ||
        ShapeUtil::StaticExtentProduct(shape) ==
            ShapeUtil::StaticExtentProduct(operand->shape()))
      << "shape: " << ShapeUtil::HumanString(shape)
      << " operand: " << ShapeUtil::HumanString(operand->shape());
  return std::make_unique<HloReshapeInstruction>(shape, operand,
                                                 inferred_dimension);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateDynamicReshape(
    const Shape& shape, HloInstruction* data_operand,
    absl::Span<HloInstruction* const> dim_sizes) {
  CHECK_EQ(ShapeUtil::StaticExtentProduct(shape),
           ShapeUtil::StaticExtentProduct(data_operand[0].shape()))
      << "shape: " << ShapeUtil::HumanString(shape)
      << " operand: " << ShapeUtil::HumanString(data_operand[0].shape());
  CHECK_EQ(shape.dimensions().size(), dim_sizes.size());
  return std::make_unique<HloDynamicReshapeInstruction>(shape, data_operand,
                                                        dim_sizes);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateTranspose(
    const Shape& shape, HloInstruction* operand,
    absl::Span<const int64_t> dimensions) {
  return std::make_unique<HloTransposeInstruction>(shape, operand, dimensions);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateSort(
    const Shape& shape, int64_t dimension,
    absl::Span<HloInstruction* const> operands, HloComputation* compare,
    bool is_stable) {
  return std::make_unique<HloSortInstruction>(shape, dimension, operands,
                                              compare, is_stable);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateFusion(
    const Shape& shape, FusionKind fusion_kind, HloInstruction* fused_root,
    absl::string_view prefix) {
  return std::make_unique<HloFusionInstruction>(shape, fusion_kind, fused_root,
                                                prefix);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateFusion(
    const Shape& shape, FusionKind fusion_kind,
    absl::Span<HloInstruction* const> operands,
    HloComputation* fusion_computation, absl::string_view prefix) {
  return std::make_unique<HloFusionInstruction>(shape, fusion_kind, operands,
                                                fusion_computation, prefix);
}

void HloInstruction::set_single_sharding(const HloSharding& sharding) {
  CHECK(!sharding.IsTuple()) << sharding;
  if (shape().IsTuple()) {
    set_sharding(HloSharding::Tuple(sharding.GetAsShapeTree(shape())));
  } else {
    set_sharding(sharding);
  }
}

void HloInstruction::SetupDerivedInstruction(
    HloInstruction* derived_instruction) const {
  if (!ShapeUtil::CompatibleKind(shape(), derived_instruction->shape())) {
    derived_instruction->clear_sharding();
  } else if (sharding_ != nullptr) {
    // Only copy sharding if the tuple tree shapes of the two instructions are
    // compatible. Copying sharding between instructions with incompatible
    // shapes can produce error.
    derived_instruction->set_sharding(*sharding_);
  }

  derived_instruction->set_metadata(metadata());
  if (has_rare()) {
    if (has_result_accuracy() &&
        IsUnaryOpWithResultAccuracy(derived_instruction->opcode())) {
      derived_instruction->set_result_accuracy(result_accuracy());
    } else if (derived_instruction->has_rare()) {
      derived_instruction->set_result_accuracy(ResultAccuracy());
    }
    derived_instruction->set_frontend_attributes(frontend_attributes());
    // Offload annotations should not be implicitly derived.
    derived_instruction->erase_frontend_attribute(kXlaComputeTypeAttr);
    derived_instruction->set_statistics_viz(statistics_viz());
  } else if (derived_instruction->has_rare()) {
    derived_instruction->set_result_accuracy(ResultAccuracy());
    derived_instruction->mutable_rare()->frontend_attributes.Clear();
    derived_instruction->mutable_rare()->statistics_viz.Clear();
  }
  // If the derived instruction has the same opcode as current, then the backend
  // config is also applicable (only if derived instruction doesn't have its own
  // backend config which might be different from the original one).
  if (opcode() == derived_instruction->opcode() && has_backend_config() &&
      !derived_instruction->has_backend_config()) {
    derived_instruction->CopyBackendConfigFrom(this);
  }
}

bool HloInstruction::HasSideEffectNoRecurse() const {
  switch (opcode_) {
    case HloOpcode::kSend:
    case HloOpcode::kSendDone:
    case HloOpcode::kRecv:
    case HloOpcode::kRecvDone:
    case HloOpcode::kRng:
    case HloOpcode::kRngGetAndUpdateState:
    case HloOpcode::kInfeed:
    case HloOpcode::kOutfeed:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kCollectiveBroadcast:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kCollectivePermuteDone:
      return true;

    case HloOpcode::kAllToAll:
    case HloOpcode::kAllGather:
    case HloOpcode::kAllReduce:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kCollectiveReduce:
      if (Cast<HloCollectiveInstruction>(this)->constrain_layout()) {
        return true;
      }
      [[fallthrough]];
    case HloOpcode::kCollectivePermute:
      // Collective instructions with channel_id are side effecting only if
      // they are used in non-spmd context.
      return Cast<HloChannelInstruction>(this)->channel_id().has_value() &&
             GetModule()->config().ChannelIdSensitive();

    case HloOpcode::kCustomCall:
      return Cast<HloCustomCallInstruction>(this)
          ->custom_call_has_side_effect();
    default:
      return false;
  }
}

bool HloInstruction::HasSideEffect() const {
  if (HasSideEffectNoRecurse()) {
    return true;
  }
  // Check if any of the called computations has a side effect.
  return absl::c_any_of(called_computations(),
                        [](const HloComputation* computation) {
                          return computation->HasSideEffect();
                        });
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCall(
    const Shape& shape, HloInstruction* called_computation_root) {
  return std::make_unique<HloCallInstruction>(shape, called_computation_root);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCall(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* computation) {
  return std::make_unique<HloCallInstruction>(shape, operands, computation);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCompositeCall(const Shape& shape,
                                    HloInstruction* decomposition_root,
                                    const std::string& name,
                                    const std::string& attributes,
                                    int64_t version) {
  return std::make_unique<HloCallInstruction>(shape, decomposition_root, name,
                                              attributes, version);
}

/* static */ std::unique_ptr<HloInstruction>
HloInstruction::CreateCompositeCall(const Shape& shape,
                                    absl::Span<HloInstruction* const> operands,
                                    HloComputation* decomposition,
                                    const std::string& name,
                                    const std::string& attributes,
                                    int64_t version) {
  return std::make_unique<HloCallInstruction>(shape, operands, decomposition,
                                              name, attributes, version);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCustomCall(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    absl::string_view custom_call_target, std::string opaque,
    CustomCallApiVersion api_version) {
  return std::make_unique<HloCustomCallInstruction>(
      shape, operands, custom_call_target, std::move(opaque), api_version);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCustomCall(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* to_apply, absl::string_view custom_call_target,
    std::string opaque, CustomCallApiVersion api_version) {
  return std::make_unique<HloCustomCallInstruction>(
      shape, operands, to_apply, custom_call_target, std::move(opaque),
      api_version);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCustomCall(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    absl::Span<HloComputation* const> called_computations,
    absl::string_view custom_call_target, std::string opaque,
    CustomCallApiVersion api_version) {
  return std::make_unique<HloCustomCallInstruction>(
      shape, operands, called_computations, custom_call_target,
      std::move(opaque), api_version);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCustomCall(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    absl::string_view custom_call_target,
    absl::Span<const Shape> operand_shapes_with_layout, std::string opaque,
    CustomCallApiVersion api_version) {
  return std::make_unique<HloCustomCallInstruction>(
      shape, operands, custom_call_target, std::move(opaque),
      operand_shapes_with_layout, api_version);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateCustomCall(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloComputation* to_apply, absl::string_view custom_call_target,
    absl::Span<const Shape> operand_shapes_with_layout, std::string opaque,
    CustomCallApiVersion api_version) {
  return std::make_unique<HloCustomCallInstruction>(
      shape, operands, to_apply, custom_call_target, std::move(opaque),
      operand_shapes_with_layout, api_version);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateTuple(
    absl::Span<HloInstruction* const> elements) {
  std::vector<const Shape*> element_shapes;
  element_shapes.reserve(elements.size());
  for (const HloInstruction* element : elements) {
    element_shapes.push_back(&element->shape());
  }
  Shape tuple_shape = ShapeUtil::MakeTupleShapeWithPtrs(element_shapes);
  return CreateVariadic(tuple_shape, HloOpcode::kTuple, elements);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateGather(
    const Shape& shape, HloInstruction* operand, HloInstruction* start_indices,
    const GatherDimensionNumbers& gather_dim_numbers,
    absl::Span<const int64_t> slice_sizes, bool indices_are_sorted) {
  return std::make_unique<HloGatherInstruction>(shape, operand, start_indices,
                                                gather_dim_numbers, slice_sizes,
                                                indices_are_sorted);
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateScatter(
    const Shape& shape, HloInstruction* operand,
    HloInstruction* scatter_indices, HloInstruction* updates,
    HloComputation* update_computation,
    const ScatterDimensionNumbers& scatter_dim_numbers, bool indices_are_sorted,
    bool unique_indices) {
  return absl::WrapUnique(new HloScatterInstruction(
      shape, {operand, scatter_indices, updates}, update_computation,
      scatter_dim_numbers, indices_are_sorted, unique_indices));
}

/* static */ std::unique_ptr<HloInstruction> HloInstruction::CreateScatter(
    const Shape& shape, absl::Span<HloInstruction* const> operands,
    HloInstruction* scatter_indices, absl::Span<HloInstruction* const> updates,
    HloComputation* update_computation,
    const ScatterDimensionNumbers& scatter_dim_numbers, bool indices_are_sorted,
    bool unique_indices) {
  absl::InlinedVector<HloInstruction*, 3> args;
  args.reserve(operands.size() + updates.size() + 1);
  absl::c_copy(operands, std::back_inserter(args));
  args.push_back(scatter_indices);
  absl::c_copy(updates, std::back_inserter(args));
  return std::make_unique<HloScatterInstruction>(
      shape, args, update_computation, scatter_dim_numbers, indices_are_sorted,
      unique_indices);
}

/* static */ bool HloInstruction::IsThreadIncluded(
    absl::string_view execution_thread,
    const absl::flat_hash_set<absl::string_view>& execution_threads_set) {
  return execution_threads_set.empty() ||
         execution_threads_set.contains(execution_thread);
}

void HloInstruction::AddSuffixToInstructionName(
    const absl::string_view suffix) {
  // If an instruction is cloned multiple times avoid names like
  // foo.suffix.suffix.suffix. Instead of repeating the suffix add a numeric
  // suffix. Specifically, the clone of foo.suffix is named foo.suffix2, the
  // clone of foo.suffix2 is named foo.suffix3 and so on.
  const std::string dot_suffix = absl::StrCat(".", suffix);
  size_t index = name().rfind(dot_suffix);
  if (index == std::string::npos) {
    // Existing name does not include ".suffix".
    this->name_ = absl::StrCat(name(), dot_suffix);
  } else {
    // Existing name includes ".suffix". Determine if substring after
    // ".suffix" is numeric and should be replaced with an incremented number.
    auto after_suffix = name().substr(index + dot_suffix.size());
    if (after_suffix.empty()) {
      // Existing name ends in ".suffix". New name should end in ".suffix2".
      this->name_ = absl::StrCat(name(), "2");
    } else {
      // If names ends with .suffix[0-9]+ then replace with a suffix with the
      // numeric value incremented.
      int64_t numeric_suffix;
      if (absl::SimpleAtoi(after_suffix, &numeric_suffix)) {
        this->name_ =
            StrCat(name().substr(0, index), dot_suffix, numeric_suffix + 1);
      } else {
        // Substring after ".suffix" is non-numeric.
        this->name_ = absl::StrCat(name(), dot_suffix);
      }
    }
  }
}

std::unique_ptr<HloInstruction> HloInstruction::CloneWithNewOperands(
    const Shape& shape, absl::Span<HloInstruction* const> new_operands,
    HloCloneContext* context) const {
  return CloneWithNewOperands(shape, new_operands, "", context);
}

std::unique_ptr<HloInstruction> HloInstruction::CloneWithNewOperands(
    const Shape& shape, absl::Span<HloInstruction* const> new_operands,
    absl::string_view suffix, HloCloneContext* context) const {
  VLOG(3) << "CloneWithNewOperands:\n  " << ToString();
  VLOG(3) << "  new operands:";
  for (const HloInstruction* new_operand : new_operands) {
    VLOG(3) << "    %" << new_operand->name();
  }

  std::unique_ptr<HloInstruction> clone;
  // Explicitly call the factory for the instruction type. This is more robust
  // in the face of code changes than copying fields explicitly. This also
  // properly sets the user fields of the operands.
  switch (opcode_) {
    // Ops migrated to subclasses.
    // TODO(b/80131774): Remove this switch when migration is complete.
    case HloOpcode::kBatchNormTraining:
    case HloOpcode::kBatchNormInference:
    case HloOpcode::kBatchNormGrad:
    case HloOpcode::kFft:
    case HloOpcode::kCompare:
    case HloOpcode::kAsyncStart:
    case HloOpcode::kAsyncUpdate:
    case HloOpcode::kAsyncDone:
    case HloOpcode::kCopyStart:
    case HloOpcode::kSend:
    case HloOpcode::kSendDone:
    case HloOpcode::kRecv:
    case HloOpcode::kRecvDone:
    case HloOpcode::kReverse:
    case HloOpcode::kShuffle:
    case HloOpcode::kConcatenate:
    case HloOpcode::kReduce:
    case HloOpcode::kTranspose:
    case HloOpcode::kBroadcast:
    case HloOpcode::kReshape:
    case HloOpcode::kDynamicReshape:
    case HloOpcode::kMap:
    case HloOpcode::kSlice:
    case HloOpcode::kConstant:
    case HloOpcode::kFusion:
    case HloOpcode::kRng:
    case HloOpcode::kRngBitGenerator:
    case HloOpcode::kRngGetAndUpdateState:
    case HloOpcode::kParameter:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kReducePrecision:
    case HloOpcode::kAllGather:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllReduce:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kCollectiveReduce:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllToAll:
    case HloOpcode::kRaggedAllToAll:
    case HloOpcode::kCollectiveBroadcast:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kInfeed:
    case HloOpcode::kOutfeed:
    case HloOpcode::kConvolution:
    case HloOpcode::kCustomCall:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kSelectAndScatter:
    case HloOpcode::kPad:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kSort:
    case HloOpcode::kScan:
    case HloOpcode::kGather:
    case HloOpcode::kScatter:
    case HloOpcode::kIota:
    case HloOpcode::kDot:
    case HloOpcode::kDotGeneral:
    case HloOpcode::kRaggedDot:
    case HloOpcode::kScaledDot:
    case HloOpcode::kGetDimensionSize:
    case HloOpcode::kSetDimensionSize:
    case HloOpcode::kTriangularSolve:
    case HloOpcode::kCholesky:
    case HloOpcode::kTopK:
      clone = CloneWithNewOperandsImpl(shape, new_operands, context);
      break;
    // Unary ops.
    case HloOpcode::kAbs:
    case HloOpcode::kAsin:
    case HloOpcode::kAsinh:
    case HloOpcode::kAcos:
    case HloOpcode::kAcosh:
    case HloOpcode::kAtanh:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kBitcast:
    case HloOpcode::kCeil:
    case HloOpcode::kClz:
    case HloOpcode::kCollectivePermuteDone:
    case HloOpcode::kCopy:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kCopyDone:
    case HloOpcode::kCos:
    case HloOpcode::kCosh:
    case HloOpcode::kErf:
    case HloOpcode::kExp:
    case HloOpcode::kExp2:
    case HloOpcode::kExpm1:
    case HloOpcode::kImag:
    case HloOpcode::kIsFinite:
    case HloOpcode::kFloor:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kLog2:
    case HloOpcode::kNot:
    case HloOpcode::kNegate:
    case HloOpcode::kPopulationCount:
    case HloOpcode::kReal:
    case HloOpcode::kRsqrt:
    case HloOpcode::kLogistic:
    case HloOpcode::kSign:
    case HloOpcode::kSin:
    case HloOpcode::kSinh:
    case HloOpcode::kSqrt:
    case HloOpcode::kCbrt:
    case HloOpcode::kTan:
    case HloOpcode::kTanh:
      CHECK_EQ(new_operands.size(), 1);
      clone = CreateUnary(shape, opcode_, new_operands[0], result_accuracy());
      break;
    // Binary ops.
    case HloOpcode::kAdd:
    case HloOpcode::kAtan2:
    case HloOpcode::kComplex:
    case HloOpcode::kDivide:
    case HloOpcode::kMultiply:
    case HloOpcode::kMulhi:
    case HloOpcode::kSubtract:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kPower:
    case HloOpcode::kRemainder:
    case HloOpcode::kAnd:
    case HloOpcode::kOr:
    case HloOpcode::kXor:
    case HloOpcode::kShiftLeft:
    case HloOpcode::kShiftRightArithmetic:
    case HloOpcode::kShiftRightLogical:
      CHECK_EQ(new_operands.size(), 2);
      clone = CreateBinary(shape, opcode_, new_operands[0], new_operands[1]);
      break;
    // Ternary ops.
    case HloOpcode::kClamp:
    case HloOpcode::kFma:
    case HloOpcode::kSelect:
      CHECK_EQ(new_operands.size(), 3);
      clone = CreateTernary(shape, opcode_, new_operands[0], new_operands[1],
                            new_operands[2]);
      break;
    // Other supported ops.
    case HloOpcode::kCall:
      clone = CreateCall(shape, new_operands, to_apply());
      clone->set_is_composite(is_composite());
      break;
    case HloOpcode::kConvert:
      CHECK_EQ(new_operands.size(), 1);
      clone = CreateConvert(shape, new_operands[0]);
      break;
    case HloOpcode::kBitcastConvert:
      CHECK_EQ(new_operands.size(), 1);
      clone = CreateBitcastConvert(shape, new_operands[0]);
      break;
    case HloOpcode::kStochasticConvert:
      CHECK_EQ(new_operands.size(), 2);
      clone = CreateStochasticConvert(shape, new_operands[0], new_operands[1]);
      break;
    case HloOpcode::kDynamicUpdateSlice:
      clone = CreateDynamicUpdateSlice(shape, new_operands[0], new_operands[1],
                                       new_operands.subspan(2));
      break;
    case HloOpcode::kTuple:
      clone = CreateTuple(new_operands);
      *clone->mutable_shape() = shape;
      break;
    case HloOpcode::kWhile:
      CHECK_EQ(new_operands.size(), 1);
      clone =
          CreateWhile(shape, while_condition(), while_body(), new_operands[0]);
      break;
    case HloOpcode::kConditional:
      CHECK_EQ(new_operands.size(), branch_count() + 1);
      clone = CreateConditional(shape, new_operands[0],
                                absl::MakeSpan(branch_computations()),
                                new_operands.subspan(1));
      break;
    case HloOpcode::kAfterAll:
      if (new_operands.empty()) {
        clone = CreateToken();
      } else {
        clone = CreateAfterAll(new_operands);
      }
      break;
    case HloOpcode::kAddDependency:
      CHECK_EQ(new_operands.size(), 2);
      clone = CreateAddDependency(new_operands[0], new_operands[1]);
      break;
    case HloOpcode::kReplicaId:
      CHECK_EQ(new_operands.size(), 0);
      clone = CreateReplicaId(shape);
      break;
    case HloOpcode::kPartitionId:
      CHECK_EQ(new_operands.size(), 0);
      clone = CreatePartitionId(shape);
      break;
    default:
      CHECK(0) << "Unsupported opcode: " << opcode_;
  }
  // SetupDerivedInstruction will setup the precision_config_ field.
  SetupDerivedInstruction(clone.get());
  clone->backend_config_ = backend_config_;
  clone->set_frontend_attributes(frontend_attributes());
  // The new instruction's name will be uniquified when it's added to a
  // computation.
  clone->SetAndSanitizeName(name());
  if (context != nullptr) {
    context->MapInstruction(this, clone.get());
    clone->ReplaceCalledComputations([&](HloComputation* callee) {
      return callee->parent() != context->module()
                 ? context->module()->DeepCloneComputation(callee, context)
                 : callee;
    });
  }

  if (!suffix.empty()) {
    clone->AddSuffixToInstructionName(suffix);
  }
  // Copy the original value of the instruction if its shape is compatible with
  // the clone.
  clone->CopyOriginalValue(this);
  return clone;
}

void HloInstruction::DetachFromOperandsAndUsers() {
  DetachFromOperandsAndUsersOutside(/*computation=*/nullptr);
}

void HloInstruction::DetachFromOperandsAndUsersOutside(
    const HloComputation* computation) {
  if (cleaned_up_) {
    return;
  }
  DCHECK(computation == nullptr || computation == parent());
  cleaned_up_ = true;
  // Detach from operands. An instruction may be repeated as an operand. To
  // avoid calling RemoveUser twice on the same operand, check before remove.
  for (HloInstruction*& operand : operands_) {
    if (operand == nullptr ||
        (computation != nullptr && operand->parent() == computation)) {
      continue;
    }
    operand->users_.MaybeRemoveUser(this);
    operand = nullptr;
  }

  // Update users. Set `nullptr` to the corresponding operand slot for users.
  for (HloInstruction* user : users()) {
    if (computation != nullptr && user->parent() == computation) {
      continue;
    }
    for (HloInstruction*& operand : user->operands_) {
      if (operand == this) {
        operand = nullptr;
      }
    }
  }
}

std::unique_ptr<HloInstruction> HloInstruction::CloneWithNewShape(
    const Shape& shape, absl::string_view suffix,
    HloCloneContext* context) const {
  std::unique_ptr<HloInstruction> clone =
      CloneWithNewOperands(shape, operands_, context);
  if (suffix.empty()) {
    clone->name_.assign(name().begin(), name().end());
  } else {
    clone->AddSuffixToInstructionName(suffix);
  }
  return clone;
}

std::unique_ptr<HloInstruction> HloInstruction::Clone(
    absl::string_view suffix, HloCloneContext* context) const {
  std::unique_ptr<HloInstruction> clone =
      CloneWithNewShape(shape(), suffix, context);
  return clone;
}

std::pair<const HloInstruction*, ShapeIndex>
HloInstruction::LatestNonGteAncestorAndIndex() const {
  const HloInstruction* hlo = this;
  ShapeIndex index;
  while (hlo->opcode() == HloOpcode::kGetTupleElement) {
    index.push_back(hlo->tuple_index());
    hlo = hlo->operand(0);
  }

  // We built up index in the reverse order from what we want.
  absl::c_reverse(index);

  return {hlo, index};
}

const HloInstruction* HloInstruction::LatestNonGteAncestor() const {
  const HloInstruction* hlo = this;
  while (hlo->opcode() == HloOpcode::kGetTupleElement) {
    hlo = hlo->operand(0);
  }
  return hlo;
}

const HloInstruction* HloInstruction::operand(int64_t i) const {
  return operands_[i];
}

HloInstruction* HloInstruction::mutable_operand(int64_t i) {
  CHECK(operands_[i] != nullptr);
  return operands_[i];
}

int64_t HloInstruction::operand_index(const HloInstruction* target) const {
  auto it = absl::c_find(operands_, target);
  if (it != operands_.end()) {
    return it - operands_.begin();
  }
  LOG(FATAL) << "target was not an operand: " << target->ToString();
}

std::vector<int64_t> HloInstruction::operand_indices(
    const HloInstruction* target) const {
  std::vector<int64_t> indices;
  for (int64_t i = 0; i < operand_count(); ++i) {
    if (target == operand(i)) {
      indices.push_back(i);
    }
  }
  if (indices.empty()) {
    LOG(FATAL) << "target was not an operand: " << target->ToString();
  }
  return indices;
}

HloInstruction::InstructionVector HloInstruction::unique_operands() const {
  InstructionVector unique;
  absl::flat_hash_set<const HloInstruction*> seen;
  for (HloInstruction* operand : operands()) {
    if (seen.insert(operand).second) {
      unique.push_back(operand);
    }
  }
  return unique;
}

std::optional<int64_t> HloInstruction::MapUnaryOutputDimToOperandDim(
    int64_t output_dim_idx) const {
  if (operand_count() != 1) {
    return std::nullopt;
  }
  if (IsElementwise()) {
    return output_dim_idx;
  }
  switch (opcode()) {
    case HloOpcode::kBroadcast: {
      // dimensions() maps operand dim -> output dim.
      const auto& bcast_dims = dimensions();
      auto it = absl::c_find(bcast_dims, output_dim_idx);
      if (it == bcast_dims.end()) {
        return std::nullopt;
      }
      return std::distance(bcast_dims.begin(), it);
    }
    case HloOpcode::kReshape:
    case HloOpcode::kBitcast: {
      if (!ShapeUtil::InsertedOrDeleted1SizedDimensions(operand(0)->shape(),
                                                        shape())) {
        return std::nullopt;
      }
      auto unmodified_dims = ShapeUtil::DimensionsUnmodifiedByReshape(
          operand(0)->shape(), shape());
      for (const auto& [input_dim, output_dim] : unmodified_dims) {
        if (output_dim == output_dim_idx) {
          return input_dim;
        }
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

absl::Status HloInstruction::AddControlDependencyTo(
    HloInstruction* instruction) {
  TF_RET_CHECK(instruction->parent() == parent());
  if (!absl::c_linear_search(control_successors(), instruction)) {
    mutable_rare()->control_successors.push_back(instruction);
    TF_RET_CHECK(!absl::c_linear_search(
        instruction->rare()->control_predecessors, this));
    instruction->mutable_rare()->control_predecessors.push_back(this);
  }
  return absl::OkStatus();
}

absl::Status HloInstruction::RemoveControlDependencyTo(
    HloInstruction* instruction) {
  TF_RET_CHECK(instruction->parent() == parent());
  if (has_rare()) {
    EraseElementFromVector(&mutable_rare()->control_successors, instruction);
  }
  if (instruction->has_rare()) {
    EraseElementFromVector(&instruction->mutable_rare()->control_predecessors,
                           this);
  }
  return absl::OkStatus();
}

absl::Status HloInstruction::DropAllControlDeps() {
  if (has_rare()) {
    for (HloInstruction* ctrl_succ : rare()->control_successors) {
      EraseElementFromVector(&ctrl_succ->mutable_rare()->control_predecessors,
                             this);
    }
    for (HloInstruction* ctrl_pred : rare()->control_predecessors) {
      EraseElementFromVector(&ctrl_pred->mutable_rare()->control_successors,
                             this);
    }
    Rare* r = mutable_rare();
    r->control_successors.clear();
    r->control_predecessors.clear();
  }
  return absl::OkStatus();
}

absl::Status HloInstruction::SafelyDropAllControlDependencies() {
  // Add all pairs of transitive dependencies from predecessors to successors.
  if (has_rare()) {
    for (HloInstruction* predecessor : rare()->control_predecessors) {
      for (HloInstruction* successor : rare()->control_successors) {
        ABSL_RETURN_IF_ERROR(predecessor->AddControlDependencyTo(successor));
      }
    }
  }
  ABSL_RETURN_IF_ERROR(DropAllControlDeps());
  return absl::OkStatus();
}

bool HloInstruction::HasControlDependencies() const {
  const Rare* r = rare();
  return (!r->control_predecessors.empty() || !r->control_successors.empty());
}

bool HloInstruction::HasSuccessorControlDependencies() const {
  const Rare* r = rare();
  return (!r->control_successors.empty());
}

absl::Status HloInstruction::CopyAllControlDepsTo(HloInstruction* start,
                                                  HloInstruction* end) const {
  for (HloInstruction* ctrl_pred : control_predecessors()) {
    ABSL_RETURN_IF_ERROR(ctrl_pred->AddControlDependencyTo(start));
  }
  for (HloInstruction* ctrl_succ : control_successors()) {
    ABSL_RETURN_IF_ERROR(end->AddControlDependencyTo(ctrl_succ));
  }
  return absl::OkStatus();
}

bool HloInstruction::IdenticalInternal(
    const HloInstruction& other,
    absl::FunctionRef<bool(const HloInstruction*, const HloInstruction*)>
        eq_operands,
    absl::FunctionRef<bool(const HloComputation*, const HloComputation*)>
        eq_computations,
    bool layout_sensitive, bool sharding_sensitive,
    bool ignore_channel_id_values,
    bool ignore_commutative_operand_order) const {
  // An instruction is always identical to itself.
  if (this == &other) {
    return true;
  }

  // Identical instruction must have the same opcode, shape, shardings and
  // identical operands.
  if (opcode() != other.opcode()) {
    return false;
  }
  if (!(layout_sensitive ? ShapeUtil::Equal(shape(), other.shape())
                         : ShapeUtil::Compatible(shape(), other.shape()))) {
    return false;
  }
  if (sharding_sensitive) {
    if (has_sharding() && other.has_sharding() &&
        sharding() != other.sharding()) {
      return false;
    }
    if (get_frontend_attribute(HloSharding::kShardingFrontendAttrName) !=
        other.get_frontend_attribute(HloSharding::kShardingFrontendAttrName)) {
      return false;
    }
  }
  if (operands().size() != other.operands().size()) {
    return false;
  }
  if (!equal_result_accuracy(&other)) {
    return false;
  }

  // Check that operands are equal.
  //
  // Use an explicit loop rather than ContainerEquals, because copying around
  // std::functions may be too expensive in some cases.
  if (ignore_commutative_operand_order &&
      HloOpcodeIsBinaryCommutative(opcode())) {
    CHECK_EQ(operand_count(), 2);
    if (!(eq_operands(operand(0), other.operand(0)) &&
          eq_operands(operand(1), other.operand(1))) &&
        !(eq_operands(operand(0), other.operand(1)) &&
          eq_operands(operand(1), other.operand(0)))) {
      return false;
    }
  } else {
    for (size_t i = 0; i < operands().size(); ++i) {
      if (!eq_operands(operand(i), other.operand(i))) {
        return false;
      }
    }
  }

  if (*backend_config_ != *other.backend_config_) {
    return false;
  }

  if (ignore_channel_id_values) {
    if (const auto* channel_inst = DynCast<HloChannelInstruction>(this)) {
      return channel_inst->IdenticalSlowPathIgnoringChannelIdValues(
          other, eq_computations);
    }
  }
  return IdenticalSlowPath(other, eq_computations);
}

void HloInstruction::AppendOperand(HloInstruction* operand) {
  DCHECK(!operand->IsMarkedAsDead())
      << "Operand " << operand->name() << " is already marked dead";
  operands_.push_back(operand);
  operand->AddUser(this);
}

void HloInstruction::AppendOperands(
    absl::Span<HloInstruction* const> operands) {
  for (HloInstruction* operand : operands) {
    HloInstruction::AppendOperand(operand);
  }
}

void HloInstruction::RemoveOperandsAtAscendingIndices(
    absl::Span<const int> ascending_indices) {
  if (ascending_indices.empty()) {
    return;
  }
  int next_index = 0;
  int removed_count = 0;
  for (int to_remove : ascending_indices) {
    while (next_index < to_remove) {
      operands_[next_index - removed_count] = operands_[next_index];
      ++next_index;
    }
    CHECK_LT(to_remove, operands_.size());
    ++removed_count;
    ++next_index;
  }
  while (next_index < operands_.size()) {
    operands_[next_index - removed_count] = operands_[next_index];
    ++next_index;
  }
  CHECK_EQ(removed_count, ascending_indices.size());
  operands_.resize(operands_.size() - removed_count);
}

bool HloInstruction::equal_result_accuracy(const HloInstruction* other) const {
  return result_accuracy().has_tolerance() ==
             other->result_accuracy().has_tolerance() &&
         result_accuracy().tolerance().atol() ==
             other->result_accuracy().tolerance().atol() &&
         result_accuracy().tolerance().rtol() ==
             other->result_accuracy().tolerance().rtol() &&
         result_accuracy().tolerance().ulps() ==
             other->result_accuracy().tolerance().ulps() &&
         result_accuracy().mode() == other->result_accuracy().mode();
}

bool HloInstruction::HasConstantOperand() const {
  return absl::c_any_of(operands_, [](const HloInstruction* operand) {
    return operand->IsConstant();
  });
}

bool HloInstruction::IdenticalSlowPath(
    const HloInstruction& other,
    absl::FunctionRef<bool(const HloComputation*, const HloComputation*)>
        eq_computations) const {
  // Perform opcode specific checks.
  switch (opcode()) {
    // The result of these instructions only depend upon their opcode and
    // operands.
    case HloOpcode::kAbs:
    case HloOpcode::kAcos:
    case HloOpcode::kAcosh:
    case HloOpcode::kAsin:
    case HloOpcode::kAsinh:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kAtan2:
    case HloOpcode::kAtanh:
    case HloOpcode::kAdd:
    case HloOpcode::kBitcast:
    case HloOpcode::kBitcastConvert:
    case HloOpcode::kCeil:
    case HloOpcode::kClamp:
    case HloOpcode::kClz:
    case HloOpcode::kCollectivePermuteDone:
    case HloOpcode::kComplex:
    case HloOpcode::kConvert:
    case HloOpcode::kCopy:
    case HloOpcode::kCopyStart:
    case HloOpcode::kCopyDone:
    case HloOpcode::kCos:
    case HloOpcode::kCosh:
    case HloOpcode::kDivide:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kErf:
    case HloOpcode::kExp:
    case HloOpcode::kExp2:
    case HloOpcode::kExpm1:
    case HloOpcode::kFloor:
    case HloOpcode::kFma:
    case HloOpcode::kImag:
    case HloOpcode::kIsFinite:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kLog2:
    case HloOpcode::kAnd:
    case HloOpcode::kNot:
    case HloOpcode::kOr:
    case HloOpcode::kXor:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kMultiply:
    case HloOpcode::kMulhi:
    case HloOpcode::kNegate:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kPartitionId:
    case HloOpcode::kPopulationCount:
    case HloOpcode::kPower:
    case HloOpcode::kReal:
    case HloOpcode::kRemainder:
    case HloOpcode::kReshape:
    case HloOpcode::kDynamicReshape:
    case HloOpcode::kReplicaId:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kRsqrt:
    case HloOpcode::kSelect:
    case HloOpcode::kShiftLeft:
    case HloOpcode::kShiftRightArithmetic:
    case HloOpcode::kShiftRightLogical:
    case HloOpcode::kLogistic:
    case HloOpcode::kSign:
    case HloOpcode::kSin:
    case HloOpcode::kSinh:
    case HloOpcode::kSqrt:
    case HloOpcode::kStochasticConvert:
    case HloOpcode::kCbrt:
    case HloOpcode::kSubtract:
    case HloOpcode::kTan:
    case HloOpcode::kTanh:
    case HloOpcode::kTuple:
    case HloOpcode::kAfterAll:
    case HloOpcode::kAddDependency:
      return true;

    // Remaining instructions with special values.
    case HloOpcode::kCall:
      return eq_computations(to_apply(), other.to_apply());
    case HloOpcode::kConditional:
      for (int j = 0; j < branch_count(); ++j) {
        if (!eq_computations(branch_computation(j),
                             other.branch_computation(j))) {
          return false;
        }
      }
      return true;
    case HloOpcode::kWhile:
      return (eq_computations(while_body(), other.while_body()) &&
              eq_computations(while_condition(), other.while_condition()));

    // Ops migrated to subclasses should never come to this line.
    // TODO(b/80131774): Remove this switch when migration is complete.
    case HloOpcode::kAsyncStart:
    case HloOpcode::kAsyncUpdate:
    case HloOpcode::kAsyncDone:
    case HloOpcode::kBatchNormTraining:
    case HloOpcode::kBatchNormInference:
    case HloOpcode::kBatchNormGrad:
    case HloOpcode::kFft:
    case HloOpcode::kCompare:
    case HloOpcode::kSend:
    case HloOpcode::kSendDone:
    case HloOpcode::kRecv:
    case HloOpcode::kRecvDone:
    case HloOpcode::kReverse:
    case HloOpcode::kConcatenate:
    case HloOpcode::kReduce:
    case HloOpcode::kSort:
    case HloOpcode::kScan:
    case HloOpcode::kTranspose:
    case HloOpcode::kBroadcast:
    case HloOpcode::kMap:
    case HloOpcode::kSlice:
    case HloOpcode::kConstant:
    case HloOpcode::kIota:
    case HloOpcode::kFusion:
    case HloOpcode::kRng:
    case HloOpcode::kRngBitGenerator:
    case HloOpcode::kRngGetAndUpdateState:
    case HloOpcode::kParameter:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kReducePrecision:
    case HloOpcode::kInfeed:
    case HloOpcode::kOutfeed:
    case HloOpcode::kAllGather:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllReduce:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kCollectiveReduce:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllToAll:
    case HloOpcode::kCollectiveBroadcast:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kConvolution:
    case HloOpcode::kCustomCall:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kSelectAndScatter:
    case HloOpcode::kPad:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kGather:
    case HloOpcode::kScatter:
    case HloOpcode::kDot:
    case HloOpcode::kDotGeneral:
    case HloOpcode::kRaggedDot:
    case HloOpcode::kScaledDot:
    case HloOpcode::kGetDimensionSize:
    case HloOpcode::kRaggedAllToAll:
    case HloOpcode::kSetDimensionSize:
    case HloOpcode::kTriangularSolve:
    case HloOpcode::kCholesky:
    case HloOpcode::kTopK:
    case HloOpcode::kShuffle:
      LOG(FATAL) << "Base class impl called for opcode with subclass: "
                 << opcode();
  }
  return false;
}

absl::Status HloInstruction::ReplaceUseWith(HloInstruction* user,
                                            HloInstruction* new_producer) {
  TF_RET_CHECK(
      ShapeUtil::CompatibleIgnoringFpPrecision(shape(), new_producer->shape()))
      << "this shape: " << ShapeUtil::HumanString(shape())
      << ", replacement shape: "
      << ShapeUtil::HumanString(new_producer->shape());
  return ReplaceUseWithDifferentShape(user, new_producer);
}

absl::Status HloInstruction::ReplaceUseWithDifferentShape(
    HloInstruction* user, HloInstruction* new_producer) {
  VLOG(3) << "Replacing uses of " << name() << " in " << user->name()
          << " with " << new_producer->name();

  RemoveUser(user);

  TF_RET_CHECK(absl::c_count(user->operands_, this) > 0);
  absl::c_replace(user->operands_, this, new_producer);
  new_producer->AddUser(user);
  // Custom fusions may not be able to handle deduplicated operands.
  if (user->opcode() == HloOpcode::kFusion) {
    ABSL_RETURN_IF_ERROR(
        Cast<HloFusionInstruction>(user)->DeduplicateFusionOperands());
  }
  return absl::OkStatus();
}

absl::Status HloInstruction::ReplaceUseWith(HloInstruction* user,
                                            int operand_number,
                                            HloInstruction* new_producer) {
  TF_RET_CHECK(
      ShapeUtil::CompatibleIgnoringFpPrecision(shape(), new_producer->shape()))
      << "this shape: " << ShapeUtil::HumanString(shape())
      << ", replacement shape: "
      << ShapeUtil::HumanString(new_producer->shape());
  return ReplaceUseWithDifferentShape(user, operand_number, new_producer);
}

absl::Status HloInstruction::ReplaceUseWithDifferentShape(
    HloInstruction* user, int operand_number, HloInstruction* new_producer) {
  VLOG(3) << "Replacing operand " << operand_number << " of " << name()
          << " in " << user->name() << " with " << new_producer->name();

  if (absl::c_count(user->operands_, this) == 1) {
    RemoveUser(user);
  }

  TF_RET_CHECK(user->operand(operand_number) == this)
      << "Expected operand " << operand_number << " of " << user->ToString()
      << " to be equal to " << ToString();
  user->operands_[operand_number] = new_producer;
  new_producer->AddUser(user);
  return absl::OkStatus();
}

absl::Status HloInstruction::ReplaceOperandWith(int64_t operand_num,
                                                HloInstruction* new_operand) {
  const HloInstruction* old_operand = operand(operand_num);
  TF_RET_CHECK(ShapeUtil::CompatibleIgnoringFpPrecision(old_operand->shape(),
                                                        new_operand->shape()))
      << old_operand->shape() << " is not compatible with "
      << new_operand->shape();
  return ReplaceOperandWithDifferentShape(operand_num, new_operand);
}

absl::Status HloInstruction::ReplaceOperandWithDifferentShape(
    int64_t operand_num, HloInstruction* new_operand) {
  TF_RET_CHECK(operand_num >= 0);
  TF_RET_CHECK(operand_num < operand_count());
  HloInstruction* old_operand = mutable_operand(operand_num);
  if (old_operand == new_operand) {
    return absl::OkStatus();
  }

  operands_[operand_num] = new_operand;

  VLOG(3) << "Replacing operand " << operand_num << " of " << name() << " with "
          << new_operand->name() << ", was " << old_operand->name();

  if (!absl::c_linear_search(operands_, old_operand)) {
    old_operand->RemoveUser(this);
  }
  new_operand->AddUser(this);
  return absl::OkStatus();
}

// Copy all the instructions in the given fusion instruction into the fusion
// instruction's parent computation and replace the use of the fusion
// instruction with the copy of the fusion expression root.
absl::Status HloInstruction::Defuse() {
  if (opcode() != HloOpcode::kFusion) {
    return absl::OkStatus();
  }
  VLOG(2) << "Defusing instruction: " << ToString();

  HloComputation* fused_computation = fused_instructions_computation();

  // A map from fused instruction to its defused clone.
  absl::flat_hash_map<const HloInstruction*, HloInstruction*>
      defused_instructions;
  defused_instructions.reserve(fused_computation->instruction_count());
  // Initialize map to contain the fusion instruction parameters mapping
  // to the operands of the fusion instruction.
  for (int64_t i = 0; i < operand_count(); ++i) {
    defused_instructions[fused_computation->parameter_instruction(i)] =
        mutable_operand(i);
  }

  // Create a clone of each instruction of the fused computation in the same
  // computation as the fusion instruction itself.
  // TODO(b/68227302): Moving instruction to new computation rather than
  // cloning and deleting.
  HloInstruction* first_defused = nullptr;
  InstructionVector new_operands;
  for (HloInstruction* fused_instruction :
       fused_computation->MakeInstructionPostOrder()) {
    if (fused_instruction->opcode() == HloOpcode::kParameter) {
      continue;
    }
    new_operands.clear();
    for (HloInstruction* operand : fused_instruction->operands()) {
      new_operands.push_back(defused_instructions.at(operand));
    }
    HloInstruction* defused_instruction =
        parent()->AddInstruction(fused_instruction->CloneWithNewOperands(
            fused_instruction->shape(), new_operands));
    if (first_defused == nullptr) {
      first_defused = defused_instruction;
    }
    defused_instructions[fused_instruction] = defused_instruction;
  }

  HloInstruction* defused_root =
      defused_instructions.at(fused_expression_root());
  ABSL_RETURN_IF_ERROR(ReplaceAllUsesWith(defused_root));
  if (HasControlDependencies()) {
    if (first_defused != nullptr) {
      // Preserve ordering: control predecessors run before every defused
      // instruction, and control successors run after the defused root.
      for (HloInstruction* predecessor : control_predecessors()) {
        for (HloInstruction* fused_instruction :
             fused_computation->instructions()) {
          if (fused_instruction->opcode() == HloOpcode::kParameter) {
            continue;
          }
          ABSL_RETURN_IF_ERROR(predecessor->AddControlDependencyTo(
              defused_instructions.at(fused_instruction)));
        }
      }
      for (HloInstruction* successor : control_successors()) {
        ABSL_RETURN_IF_ERROR(defused_root->AddControlDependencyTo(successor));
      }
      ABSL_RETURN_IF_ERROR(DropAllControlDeps());
    } else {
      ABSL_RETURN_IF_ERROR(SafelyDropAllControlDependencies());
    }
  }

  HloModule* module = GetModule();
  ABSL_RETURN_IF_ERROR(parent()->RemoveInstruction(this));
  return module->RemoveEmbeddedComputation(fused_computation);
}

absl::StatusOr<HloInstruction*> HloInstruction::UnfuseInstruction(
    HloInstruction* instruction) {
  CHECK_EQ(opcode(), HloOpcode::kFusion);

  std::vector<HloInstruction*> new_operands;
  new_operands.reserve(instruction->operand_count());
  // Gather the operands that need to be extracted from the fusion.
  for (const HloInstruction* operand : instruction->operands()) {
    if (operand->opcode() == HloOpcode::kParameter) {
      // If the operand is a parameter of the fusion, we need to extract it.
      HloInstruction* extracted_operand =
          mutable_operand(operand->parameter_number());
      new_operands.push_back(extracted_operand);
    } else if (operand->opcode() == HloOpcode::kConstant) {
      HloInstruction* cloned_constant = AddInstruction(operand->Clone());
      new_operands.push_back(cloned_constant);
    } else if (operand->opcode() == HloOpcode::kBroadcast &&
               operand->operand(0)->opcode() == HloOpcode::kConstant) {
      HloInstruction* cloned_constant =
          AddInstruction(operand->operand(0)->Clone());
      new_operands.push_back(AddInstruction(
          operand->CloneWithNewOperands(operand->shape(), {cloned_constant})));
    } else {
      return InvalidArgument(
          "Unsupported operand type for unfusing: %s. Currently only "
          "parameters and constants are supported.",
          operand->ToString());
    }
  }

  // Clone the instruction to be unfused.
  HloInstruction* unfused_instruction = AddInstruction(
      instruction->CloneWithNewOperands(instruction->shape(), new_operands));

  // Add the unfused instruction as a parameter to the fusion instruction.
  HloComputation* fusion_computation = fused_instructions_computation();

  HloInstruction* new_parameter = AddFusionOperand(unfused_instruction);
  // Replace the instruction in the fusion computation with the new parameter.
  ABSL_RETURN_IF_ERROR(instruction->ReplaceAllUsesWith(new_parameter));

  // Remove the original instruction from the fusion computation.
  ABSL_RETURN_IF_ERROR(
      fusion_computation->RemoveInstructionAndUnusedOperands(instruction));

  return unfused_instruction;
}

absl::Status HloInstruction::ReplaceUsesWith(
    absl::Span<HloInstruction* const> users, HloInstruction* new_producer) {
  TF_RET_CHECK(
      ShapeUtil::CompatibleIgnoringFpPrecision(shape(), new_producer->shape()))
      << shape() << " is not compatible with " << new_producer->shape();
  return ReplaceAllUsesWithDifferentShape(users, new_producer);
}

absl::Status HloInstruction::ReplaceAllUsesWithDifferentShape(
    absl::Span<HloInstruction* const> users, HloInstruction* new_producer) {
  // Make a copy since users span might get mutated during the loop. An inline
  // capacity of 4 fits in a single 64-byte cache line (40 bytes on 64-bit
  // platforms) and covers typical HLO instruction fanout (1-4 users) without
  // heap allocation.
  absl::InlinedVector<HloInstruction*, 4> users_vector(users.begin(),
                                                       users.end());
  for (HloInstruction* user : users_vector) {
    ABSL_RETURN_IF_ERROR(ReplaceUseWithDifferentShape(user, new_producer));
  }

  if (parent_ != nullptr && parent_->root_instruction() == this) {
    parent_->set_root_instruction(new_producer,
                                  /*accept_different_shape=*/true);
  }
  return absl::OkStatus();
}

absl::Status HloInstruction::ReplaceAllUsesWith(HloInstruction* new_producer,
                                                absl::string_view trigger) {
  auto print_options = HloPrintOptions::ShortParsable()
                           .set_print_operand_shape(true)
                           .set_print_extra_attributes(false);
  TF_RET_CHECK(
      ShapeUtil::CompatibleIgnoringFpPrecision(shape(), new_producer->shape()))
      << "The shape doesn't match when replacing '" << ToString(print_options)
      << "' with '" << new_producer->ToString(print_options) << "'. " << shape()
      << " is not compatible with " << new_producer->shape() << "\n '"
      << trigger << "' triggered this wrong replacement.";
  return ReplaceAllUsesWithDifferentShape(new_producer);
}

absl::Status HloInstruction::ReplaceAllUsesWithDifferentShape(
    HloInstruction* new_producer) {
  bool new_producer_is_user = false;
  for (HloInstruction* user : users()) {
    if (user == new_producer) {
      // It's possible that new_producer is a user of this instruction as might
      // be the case when replacing an instruction with a kCopy of itself. In
      // this case, don't do the replacement to avoid creating a cycle in the
      // graph. new_producer remains the only user of this instruction.
      new_producer_is_user = true;
    } else {
      absl::c_replace(user->operands_, this, new_producer);
      new_producer->AddUser(user);
      if (user->opcode() == HloOpcode::kFusion) {
        ABSL_RETURN_IF_ERROR(
            Cast<HloFusionInstruction>(user)->DeduplicateFusionOperands());
      }
    }
  }
  users_.Clear();
  if (new_producer_is_user) {
    AddUser(new_producer);
  }
  if (parent_ != nullptr && parent_->root_instruction() == this) {
    parent_->set_root_instruction(new_producer,
                                  /*accept_different_shape=*/true);
  }
  // Copy the original value recovery table from this instruction to the new
  // producer instruction if their shapes are compatible.
  new_producer->CopyOriginalValue(/*instruction=*/this);

  return absl::OkStatus();
}

bool HloInstruction::IsEffectiveBitcast(HloOpcode opcode) const {
  DCHECK_EQ(opcode, opcode_);
  return opcode == HloOpcode::kBitcast ||
         (opcode == HloOpcode::kTranspose &&
          ShapeUtil::TransposeIsBitcast(operand(0)->shape(), shape(),
                                        dimensions()));
}

HloComputation* HloInstruction::to_apply() const {
  if (has_to_apply()) {
    CHECK_EQ(called_computations().size(), 1)
        << "Expected a to_apply computation for " << opcode();
    return called_computations()[0];
  }
  LOG(FATAL) << "Invalid opcode for to_apply(): " << opcode();
}

void HloInstruction::set_to_apply(HloComputation* computation) {
  if (has_to_apply()) {
    CHECK_EQ(called_computations().size(), 1)
        << "Expected a to_apply computation for " << opcode();
    set_called_computation(0, computation);
    return;
  }
  LOG(FATAL) << "Invalid opcode for to_apply(): " << opcode();
}

bool HloInstruction::has_to_apply() const {
  switch (opcode_) {
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kCall:
    case HloOpcode::kMap:
    case HloOpcode::kReduce:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kCollectiveReduce:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kScatter:
    case HloOpcode::kSort:
    case HloOpcode::kScan:
      return true;
    case HloOpcode::kCustomCall:
      // CustomCall can have a to_apply computation, but it is not required to
      // have one.
      return called_computations().size() == 1;
    default:
      return false;
  }
}

HloComputation* HloInstruction::while_condition() const {
  CHECK_EQ(HloOpcode::kWhile, opcode_);
  return called_computations()[kConditionComputationIndex];
}

HloComputation* HloInstruction::while_body() const {
  CHECK_EQ(HloOpcode::kWhile, opcode_);
  return called_computations()[kBodyComputationIndex];
}

void HloInstruction::set_while_condition(HloComputation* computation) {
  CHECK_EQ(HloOpcode::kWhile, opcode_);
  set_called_computation(kConditionComputationIndex, computation);
}

void HloInstruction::set_while_body(HloComputation* computation) {
  CHECK_EQ(HloOpcode::kWhile, opcode_);
  set_called_computation(kBodyComputationIndex, computation);
}

HloInstruction* HloInstruction::while_init() const {
  CHECK_EQ(HloOpcode::kWhile, opcode_);
  return operands_[0];
}

HloComputation* HloInstruction::true_computation() const {
  CHECK_EQ(HloOpcode::kConditional, opcode_);
  CHECK_EQ(PRED, operand(0)->shape().element_type());
  return called_computations()[kTrueComputationIndex];
}

HloComputation* HloInstruction::false_computation() const {
  CHECK_EQ(HloOpcode::kConditional, opcode_);
  CHECK_EQ(PRED, operand(0)->shape().element_type());
  return called_computations()[kFalseComputationIndex];
}

const PtrVec<HloComputation*>& HloInstruction::branch_computations() const {
  CHECK(HloOpcode::kConditional == opcode_);
  return called_computations();
}

int32_t HloInstruction::branch_count() const {
  CHECK(HloOpcode::kConditional == opcode_);
  return called_computations().size();
}

HloComputation* HloInstruction::branch_computation(int32_t b) const {
  CHECK_EQ(HloOpcode::kConditional, opcode_);
  CHECK_GE(b, 0);
  CHECK_LT(b, called_computations().size());
  return called_computations()[b];
}

int32_t HloInstruction::branch_index(HloComputation* computation) const {
  CHECK_EQ(HloOpcode::kConditional, opcode_);
  CHECK_NE(computation, nullptr);
  for (int32_t idx = 0; idx < branch_count(); ++idx) {
    if (branch_computation(idx) == computation) {
      return idx;
    }
  }
  LOG(FATAL) << absl::StrFormat("Conditional %s does not contain branch %s",
                                name(), computation->name());
}

void HloInstruction::set_branch_computation(int b,
                                            HloComputation* computation) {
  CHECK_EQ(HloOpcode::kConditional, opcode_);
  set_called_computation(b, computation);
}

std::string HloInstruction::SignatureString() const {
  std::string operands =
      StrJoin(operands_, ", ", [](std::string* out, HloInstruction* operand) {
        StrAppend(out, ShapeUtil::HumanString(operand->shape()));
      });
  return StrCat("(", operands, ") -> ", ShapeUtil::HumanString(shape()));
}

absl::string_view PrintName(absl::string_view name, bool print_ids) {
  if (print_ids) {
    return name;
  }
  size_t dot_position = name.find_first_of('.');
  return name.substr(0, dot_position);
}

namespace {

using DFSStack = absl::InlinedVector<std::pair<int64_t, HloInstruction*>, 16>;

void PrintNameInternal(Printer* printer, absl::string_view name,
                       const HloPrintOptions& options) {
  if (options.print_percent()) {
    printer->Append("%");
  }
  printer->Append(PrintName(name, options.print_ids()));
}

std::string PrintCycle(const HloInstruction* child, DFSStack* dfs_stack,
                       bool ignore_control_predecessors) {
  // This set contains HloInstructions from the top of `DFSStack` that might
  // belong to the cycle, i.e. if  DFSStack :=[back,...,child,...,top], then
  // `subgraph` := {child,...,top}.
  absl::flat_hash_set<const HloInstruction*> subgraph;
  while (!dfs_stack->empty() && dfs_stack->back().second != child) {
    subgraph.insert(dfs_stack->back().second);
    dfs_stack->pop_back();
  }
  // Start dfs at `child` and find a cycle with all nodes in `subgraph`.
  absl::flat_hash_set<const HloInstruction*> visited;
  absl::InlinedVector<const HloInstruction*, 16> dfs;
  dfs.push_back(child);
  std::string result;
  while (!dfs.empty() && result.empty()) {
    bool found_next_instr = false;
    auto process_users_or_successors =
        [&](absl::Span<HloInstruction* const> users_or_successors) {
          for (const HloInstruction* user : users_or_successors) {
            if (user == child) {
              dfs.push_back(child);
              result = "\n\nDirected cycle:\n  " +
                       absl::StrJoin(
                           dfs, "\n ",
                           [](std::string* out, const HloInstruction* instr) {
                             absl::StrAppend(out, instr->name());
                           });
              return;
            }
            if (!subgraph.contains(user) || !visited.insert(user).second) {
              continue;
            }
            dfs.push_back(user);
            found_next_instr = true;
          }
        };
    const HloInstruction* back = dfs.back();
    process_users_or_successors(back->users());
    if (!ignore_control_predecessors) {
      process_users_or_successors(back->control_successors());
    }
    if (!found_next_instr) {
      dfs.pop_back();
    }
  }

  return result;
}

}  // namespace

void HloInstruction::Print(Printer* printer,
                           const HloPrintOptions& options) const {
  CanonicalNameMap new_map;
  PrintWithCanonicalNameMap(printer, options, &new_map);
}

std::string HloInstruction::ToString(const HloPrintOptions& options) const {
  StringPrinter printer;
  Print(&printer, options);
  return std::move(printer).ToString();
}

std::string HloInstruction::ToString() const {
  HloPrintOptions options = HloPrintOptions::Default();
  options.set_print_large_constants(false);
  return ToString(options);
}

bool HloInstruction::IsOpElementwise(HloOpcode opcode) {
  switch (opcode) {
    // Unary elementwise operations.
    case HloOpcode::kAbs:
    case HloOpcode::kAcos:
    case HloOpcode::kAcosh:
    case HloOpcode::kAsin:
    case HloOpcode::kAsinh:
    case HloOpcode::kAtanh:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kCeil:
    case HloOpcode::kClz:
    case HloOpcode::kConvert:
    case HloOpcode::kBitcastConvert:
    case HloOpcode::kCopy:
    case HloOpcode::kCos:
    case HloOpcode::kCosh:
    case HloOpcode::kErf:
    case HloOpcode::kExp:
    case HloOpcode::kExp2:
    case HloOpcode::kExpm1:
    case HloOpcode::kFloor:
    case HloOpcode::kImag:
    case HloOpcode::kIsFinite:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kLog2:
    case HloOpcode::kNot:
    case HloOpcode::kNegate:
    case HloOpcode::kPopulationCount:
    case HloOpcode::kReal:
    case HloOpcode::kReducePrecision:
    case HloOpcode::kRsqrt:
    case HloOpcode::kLogistic:
    case HloOpcode::kSign:
    case HloOpcode::kSin:
    case HloOpcode::kSinh:
    case HloOpcode::kSqrt:
    case HloOpcode::kCbrt:
    case HloOpcode::kTan:
    case HloOpcode::kTanh:
      return true;

    // Binary elementwise operations, the same as in IsElementwiseBinary().
    case HloOpcode::kAdd:
    case HloOpcode::kAtan2:
    case HloOpcode::kCompare:
    case HloOpcode::kComplex:
    case HloOpcode::kDivide:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kMultiply:
    case HloOpcode::kMulhi:
    case HloOpcode::kPower:
    case HloOpcode::kRemainder:
    case HloOpcode::kSubtract:
    case HloOpcode::kAnd:
    case HloOpcode::kOr:
    case HloOpcode::kXor:
    case HloOpcode::kShiftLeft:
    case HloOpcode::kShiftRightArithmetic:
    case HloOpcode::kShiftRightLogical:
    case HloOpcode::kStochasticConvert:
      return true;

    // Ternary elementwise operations.
    case HloOpcode::kSelect:
    case HloOpcode::kClamp:
    case HloOpcode::kFma:
      return true;

    default:
      return false;
  }
}

bool HloInstruction::IsElementwiseImpl(
    const std::optional<int64_t>& operand_idx) const {
  if (opcode_ == HloOpcode::kDynamicUpdateSlice) {
    return operand_idx.has_value() && operand_idx.value() == 0;
  }
  if (opcode_ == HloOpcode::kBitcastConvert &&
      primitive_util::StorageBitWidth(shape().element_type()) !=
          primitive_util::StorageBitWidth(
              operands_[0]->shape().element_type())) {
    return false;
  }
  return IsOpElementwise(opcode_);
}

bool HloInstruction::IsCrossModuleAllReduce() const {
  if (opcode() == HloOpcode::kAllReduce ||
      opcode() == HloOpcode::kAllReduceStart) {
    return channel_id().has_value();
  }
  if (opcode() == HloOpcode::kAllReduceDone) {
    if (operand_count() > 0 && operand(0) != nullptr) {
      const HloInstruction* start = operand(0);
      while (start != nullptr &&
             start->opcode() != HloOpcode::kAllReduceStart) {
        if (start->operand_count() == 0 || start->operand(0) == nullptr) {
          return false;
        }
        start = start->operand(0);
      }
      if (start != nullptr && start->opcode() == HloOpcode::kAllReduceStart) {
        return start->channel_id().has_value();
      }
    }
    return false;
  }
  return false;
}

bool HloInstruction::IsCrossReplicaAllReduce() const {
  if (opcode() == HloOpcode::kAllReduce ||
      opcode() == HloOpcode::kAllReduceStart) {
    return channel_id() == std::nullopt;
  }
  if (opcode() == HloOpcode::kAllReduceDone) {
    if (operand_count() > 0 && operand(0) != nullptr) {
      const HloInstruction* start = operand(0);
      while (start != nullptr &&
             start->opcode() != HloOpcode::kAllReduceStart) {
        if (start->operand_count() == 0 || start->operand(0) == nullptr) {
          return false;
        }
        start = start->operand(0);
      }
      if (start != nullptr && start->opcode() == HloOpcode::kAllReduceStart) {
        return start->channel_id() == std::nullopt;
      }
    }
    return false;
  }
  return false;
}

void HloInstruction::PrintWithCanonicalNameMap(
    Printer* printer, const HloPrintOptions& options,
    CanonicalNameMap* canonical_name_map) const {
  // Logic to print the instruction name (e.g. "%foo = ").
  if (options.canonicalize_instruction_names()) {
    if (options.is_in_nested_computation()) {
      // If we are canonicalizing instruction names and this is a top-level
      // HloInstruction::ToString() call, don't print an instruction name.
      DCHECK(!options.print_percent());  // no need to call PrintNameInternal
      printer->Append(canonical_name_map->LookupOrInsert(unique_id()));
      printer->Append(" = ");
    }
  } else {
    PrintNameInternal(printer, name(), options);
    printer->Append(" = ");
  }

  if (options.print_result_shape()) {
    // Print shape.
    if (options.include_layout_in_shapes()) {
      ShapeUtil::PrintHumanStringWithLayout(printer, shape());
    } else {
      ShapeUtil::PrintHumanString(printer, shape());
    }
    printer->Append(" ");
  }

  // Print opcode, operand(s).
  if (options.syntax_sugar_async_ops() && HloOpcodeIsAsync(opcode()) &&
      (async_wrapped_computation() != nullptr &&
       async_wrapped_computation()->CanExpandIntoSingleInstruction())) {
    absl::string_view suffix = [&]() {
      switch (opcode()) {
        case HloOpcode::kAsyncStart:
          return "-start";
        case HloOpcode::kAsyncUpdate:
          return "-update";
        default:
          CHECK(opcode() == HloOpcode::kAsyncDone)
              << "Unexpected async opcode: " << opcode();
          return "-done";
      }
    }();
    printer->Append(HloOpcodeString(async_wrapped_opcode()));
    printer->Append(suffix);
  } else {
    printer->Append(HloOpcodeString(opcode()));
  }
  printer->Append("(");
  PrintOperandsWithCanonicalNameMap(printer, options, canonical_name_map);
  printer->Append(")");

  // Print additional attributes. If an instruction contains a subcomputation,
  // the subcomputation is also printed here.
  AttributePrinter attr_printer([printer]() {
    printer->Append(", ");
    return printer;
  });
  PrintExtraAttributes(attr_printer, options);

  if (options.print_original_value() && original_value_ != nullptr) {
    printer->Append(", origin={");
    printer->Append(original_value()->ToString());
    printer->Append("}");
  }

  if (options.print_metadata() &&
      (metadata_ != nullptr &&
       (!metadata_->op_type().empty() || !metadata_->op_name().empty() ||
        !metadata_->source_file().empty() ||
        !metadata_->scheduling_name().empty() ||
        metadata_->stack_frame_id() != 0 ||
        metadata_->scheduler_cost_us() != 0 ||
        !metadata_->scheduler_cost_source().empty() ||
        metadata_->has_metadata_payload()))) {
    printer->Append(", metadata={");
    if (options.print_inline_stack_frames() &&
        metadata_->stack_frame_id() != 0 && GetModule() != nullptr) {
      OpMetadata metadata = *metadata_;
      metadata.set_stack_frame_id(0);
      auto frame = GetModule()->get_stack_frame(
          StackFrameId{metadata_->stack_frame_id()});
      if (!frame.empty()) {
        metadata.set_source_file(frame.file_name);
        metadata.set_source_line(frame.line);
        metadata.set_source_column(frame.column);
      }
      printer->Append(xla::OpMetadataToString(
          metadata, options.print_metadata_only_op_name()));
    } else {
      printer->Append(xla::OpMetadataToString(
          *metadata_, options.print_metadata_only_op_name()));
    }
    printer->Append("}");
  }
  if (options.print_backend_config() && !backend_config_->empty()) {
    absl::string_view config = backend_config_->GetRawString();
    std::string sorted_config;
    if (options.sort_backend_config()) {
      // Use `value_or` below, because the backend config string isn't
      // guaranteed to be a JSON string.
      sorted_config = SortJson(config).value_or(std::string(config));
      config = sorted_config;
    }
    printer->Append(", backend_config=");
    // In the common case that the backend-config is valid-ish JSON, the parser
    // doesn't need it delimited by quotes, so we can print it without
    // CEscape'ing.  This is much easier to read.
    //
    // Also, if we are just computing a fingerprint/hash, we do not need to do
    // any escaping.
    if (printer->is_hasher() || LexesAsJsonDict(config)) {
      printer->Append(config);
    } else {
      printer->Append("\"");
      printer->Append(CEscape(config));
      printer->Append("\"");
    }
  }
}

void HloInstruction::PrintOperandsWithCanonicalNameMap(
    Printer* printer, const HloPrintOptions& options,
    CanonicalNameMap* canonical_name_map) const {
  if (operands_.empty()) {
    return;
  }
  absl::Span<HloInstruction* const> slice(operands_);
  constexpr int64_t kMaxOperandsToShowIfCompact = 4;
  if (options.compact_operands() &&
      slice.size() > kMaxOperandsToShowIfCompact) {
    slice.remove_suffix(slice.size() - kMaxOperandsToShowIfCompact);
  }
  auto print_one = [&](const HloInstruction* operand) {
    // If operand is already been deleted, put `null` to the string output.
    if (operand == nullptr) {
      printer->Append("null ");
      return;
    }
    bool add_space = false;
    if (options.print_operand_shape()) {
      if (options.include_layout_in_shapes()) {
        ShapeUtil::PrintHumanStringWithLayout(printer, operand->shape());
      } else {
        ShapeUtil::PrintHumanString(printer, operand->shape());
      }
      add_space = true;
    }

    bool should_print_name = false;
    if (options.canonicalize_instruction_names()) {
      should_print_name = options.is_in_nested_computation();
    } else {
      should_print_name = options.print_operand_names();
    }

    if (should_print_name) {
      if (add_space) {
        printer->Append(" ");
      }
      if (options.compact_gte() &&
          operand->opcode() == HloOpcode::kGetTupleElement) {
        auto [ancestor, index] = operand->LatestNonGteAncestorAndIndex();
        if (options.canonicalize_instruction_names()) {
          printer->Append(
              canonical_name_map->LookupOrInsert(ancestor->unique_id()));
        } else {
          PrintNameInternal(printer, ancestor->name(), options);
        }
        for (int64_t i : index) {
          printer->Append(absl::StrCat("#", i));
        }
      } else {
        if (options.canonicalize_instruction_names()) {
          printer->Append(
              canonical_name_map->LookupOrInsert(operand->unique_id()));
        } else {
          PrintNameInternal(printer, operand->name(), options);
        }
      }
    }
  };
  print_one(slice[0]);
  for (int64_t i = 1; i < slice.size(); ++i) {
    if (options.print_operand_index_annotation_interval() != 0 &&
        i % options.print_operand_index_annotation_interval() == 0) {
      printer->Append(absl::StrFormat(", /*index=%lld*/", i));
    } else {
      printer->Append(", ");
    }
    print_one(slice[i]);
  }
  const int64_t remaining = operands_.size() - slice.size();
  if (remaining > 0) {
    printer->Append(", ...(+");
    printer->Append(remaining);
    printer->Append(")");
  }
}

namespace {

bool IsSequentialCall(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kCall:
    case HloOpcode::kConditional:
    case HloOpcode::kWhile:
      return true;
    default:
      return false;
  }
}

}  // namespace

void HloInstruction::PrintExtraAttributes(
    AttributePrinter& printer, const HloPrintOptions& options) const {
  if (options.print_extra_attributes()) {
    PrintExtraAttributesImpl(printer, options);
  }

  const auto subcomputation_mode = options.print_subcomputation_mode();
  if (subcomputation_mode ==
      HloPrintOptions::PrintSubcomputationMode::kNameOnly) {
    if (opcode() == HloOpcode::kWhile) {
      printer.Next([this, &options](Printer* printer) {
        printer->Append("condition=");
        PrintNameInternal(printer, while_condition()->name(), options);
      });
      printer.Next([this, &options](Printer* printer) {
        printer->Append("body=");
        PrintNameInternal(printer, while_body()->name(), options);
      });
    } else if (opcode() == HloOpcode::kSelectAndScatter) {
      printer.Next([this, &options](Printer* printer) {
        printer->Append("select=");
        PrintNameInternal(printer, select()->name(), options);
      });
      printer.Next([this, &options](Printer* printer) {
        printer->Append("scatter=");
        PrintNameInternal(printer, scatter()->name(), options);
      });
    } else if (opcode() == HloOpcode::kConditional) {
      if (operand(0)->shape().element_type() == PRED) {
        printer.Next([this, &options](Printer* printer) {
          printer->Append("true_computation=");
          PrintNameInternal(printer, true_computation()->name(), options);
        });
        printer.Next([this, &options](Printer* printer) {
          printer->Append("false_computation=");
          PrintNameInternal(printer, false_computation()->name(), options);
        });
      } else {
        printer.Next([this, &options](Printer* printer) {
          printer->Append("branch_computations={");
          AppendJoin(printer, branch_computations(), ", ",
                     [&](Printer* printer, const HloComputation* computation) {
                       PrintNameInternal(printer, computation->name(), options);
                     });
          printer->Append("}");
        });
      }
    } else if (opcode() == HloOpcode::kCall || opcode() == HloOpcode::kMap ||
               opcode() == HloOpcode::kReduceWindow ||
               opcode() == HloOpcode::kReduce ||
               opcode() == HloOpcode::kAllReduce ||
               opcode() == HloOpcode::kReduceScatter ||
               opcode() == HloOpcode::kCollectiveReduce ||
               opcode() == HloOpcode::kAllReduceStart ||
               opcode() == HloOpcode::kScatter ||
               opcode() == HloOpcode::kSort || opcode() == HloOpcode::kScan) {
      if (!called_computations().empty()) {
        printer.Next([this, &options](Printer* printer) {
          printer->Append("to_apply=");
          PrintNameInternal(printer, to_apply()->name(), options);
        });
      }
      if (opcode() == HloOpcode::kCall && is_composite()) {
        printer.Next(
            [](Printer* printer) { printer->Append("is_composite=true"); });
      }
    } else if (opcode() == HloOpcode::kCustomCall) {
      if (!called_computations().empty()) {
        printer.Next([this, &options](Printer* printer) {
          printer->Append("called_computations={");
          AppendJoin(printer, called_computations(), ", ",
                     [&](Printer* printer, const HloComputation* computation) {
                       PrintNameInternal(printer, computation->name(), options);
                     });
          printer->Append("}");
        });
      }
    } else if (HloOpcodeIsAsync(opcode())) {
      if (opcode() == HloOpcode::kAsyncStart &&
          (!options.syntax_sugar_async_ops() ||
           (async_wrapped_computation() != nullptr &&
            !async_wrapped_computation()->CanExpandIntoSingleInstruction()))) {
        printer.Next([this, &options](Printer* printer) {
          printer->Append("calls=");
          PrintNameInternal(printer, async_wrapped_computation()->name(),
                            options);
        });
      }
    } else if (opcode() == HloOpcode::kConvolution) {
      // Scale computations are printed inline inside block_scaling_config.
    } else if (!called_computations().empty()) {
      printer.Next([this, &options](Printer* printer) {
        printer->Append("calls=");
        AppendJoin(printer, called_computations(), ", ",
                   [&](Printer* printer, const HloComputation* computation) {
                     PrintNameInternal(printer, computation->name(), options);
                   });
      });
    }
  } else if ((subcomputation_mode ==
              HloPrintOptions::PrintSubcomputationMode::kFullBodies) ||
             (subcomputation_mode == HloPrintOptions::PrintSubcomputationMode::
                                         kNonSequentialBodies &&
              !IsSequentialCall(opcode()))) {
    HloPrintOptions new_options = options;
    new_options.set_is_in_nested_computation(true);
    switch (opcode()) {
      case HloOpcode::kWhile:
        printer.Next([this, &new_options](Printer* printer) {
          printer->Append("condition=\n");
          while_condition()->Print(printer, new_options);
        });
        printer.Next([this, &new_options](Printer* printer) {
          printer->Append("body=\n");
          while_body()->Print(printer, new_options);
        });
        break;
      case HloOpcode::kSelectAndScatter:
        printer.Next([this, &new_options](Printer* printer) {
          printer->Append("select=\n");
          select()->Print(printer, new_options);
        });
        printer.Next([this, &new_options](Printer* printer) {
          printer->Append("scatter=\n");
          scatter()->Print(printer, new_options);
        });
        break;
      case HloOpcode::kConditional:
        if (operand(0)->shape().element_type() == PRED) {
          printer.Next([this, &new_options](Printer* printer) {
            printer->Append("true_computation=\n");
            true_computation()->Print(printer, new_options);
          });
          printer.Next([this, &new_options](Printer* printer) {
            printer->Append("false_computation=\n");
            false_computation()->Print(printer, new_options);
          });
        } else {
          printer.Next([this, &new_options](Printer* printer) {
            printer->Append("branch_computations={\n");
            AppendJoin(
                printer, branch_computations(), ",\n",
                [&](Printer* printer, const HloComputation* computation) {
                  computation->Print(printer, new_options);
                });
            printer->Append("\n}");
          });
        }
        break;
      case HloOpcode::kCall:
      case HloOpcode::kMap:
      case HloOpcode::kReduceWindow:
      case HloOpcode::kReduce:
      case HloOpcode::kAllReduce:
      case HloOpcode::kAllReduceStart:
      case HloOpcode::kCollectiveReduce:
      case HloOpcode::kScatter:
      case HloOpcode::kSort:
        if (!called_computations().empty()) {
          printer.Next([this, &new_options](Printer* printer) {
            printer->Append("to_apply=\n");
            to_apply()->Print(printer, new_options);
          });
        }
        if (opcode() == HloOpcode::kCall && is_composite()) {
          printer.Next(
              [](Printer* printer) { printer->Append("is_composite=true"); });
        }
        break;
      case HloOpcode::kCustomCall:
      case HloOpcode::kConvolution:
        if (!called_computations().empty()) {
          printer.Next([this, &new_options](Printer* printer) {
            printer->Append("called_computations={\n");
            AppendJoin(
                printer, called_computations(), ",\n",
                [&](Printer* printer, const HloComputation* computation) {
                  computation->Print(printer, new_options);
                });
            printer->Append("\n}");
          });
        }
        break;
      case HloOpcode::kAsyncUpdate:
      case HloOpcode::kAsyncDone:
        break;
      default:
        if (!called_computations().empty()) {
          printer.Next([this, &new_options](Printer* printer) {
            printer->Append("calls=\n");
            AppendJoin(
                printer, called_computations(), ", ",
                [&](Printer* printer, const HloComputation* computation) {
                  computation->Print(printer, new_options);
                });
          });
        }
        break;
    }
  }

  if (has_sharding()) {
    printer.Next([this, &options](Printer* printer) {
      printer->Append("sharding=");
      sharding().Print(printer, options.print_metadata());
    });
  }
  if (options.print_frontend_attributes() && has_frontend_attributes()) {
    printer.Next([this](Printer* printer) {
      AppendCat(printer, "frontend_attributes=",
                FrontendAttributesToString(frontend_attributes()));
    });
  }

  if (opcode() != HloOpcode::kCall) {
    CHECK(!is_composite())
        << "Only kCall instructions should have is_composite set";
  }

  if (options.print_control_dependencies() && !control_predecessors().empty()) {
    printer.Next([this, &options](Printer* printer) {
      printer->Append("control-predecessors={");
      AppendJoin(printer, control_predecessors(), ", ",
                 [&](Printer* printer, HloInstruction* pre) {
                   PrintNameInternal(printer, pre->name(), options);
                 });
      printer->Append("}");
    });
  }

  if (!statistics_viz().statistics().empty()) {
    printer.Next([this](Printer* printer) {
      AppendCat(printer,
                "statistics=", StatisticsVizToString(statistics_viz()));
    });
  }
  // ResultAccuracy can only be one of mode or tolerance.
  // Don't print anything if the result accuracy is set to default.
  if (result_accuracy().mode() != ResultAccuracy::DEFAULT) {
    printer.Next([this](Printer* printer) {
      printer->Append("result_accuracy={mode=");
      printer->Append(ResultAccuracyToString(result_accuracy().mode()));
      printer->Append("}");
    });
  } else if (result_accuracy().has_tolerance()) {
    printer.Next([this](Printer* printer) {
      AppendCat(printer, "result_accuracy={",
                ResultAccuracyToleranceToString(result_accuracy().tolerance()),
                "}");
    });
  }
}

std::vector<std::string> HloInstruction::ExtraAttributesToString(
    const HloPrintOptions& options) const {
  class MultiStringPrinter : public Printer {
   public:
    void Append(const absl::AlphaNum& a) override {
      if (strings_.empty()) {
        strings_.push_back({});
      }
      absl::StrAppend(&strings_.back(), a);
    }

    void Next() { strings_.push_back({}); }

    std::vector<std::string> ConsumeStrings() && { return std::move(strings_); }

   private:
    std::vector<std::string> strings_;
  } multi_string_printer;
  AttributePrinter attr_printer(/*next_printer=*/[&multi_string_printer] {
    multi_string_printer.Next();
    return &multi_string_printer;
  });
  PrintExtraAttributes(attr_printer, options);
  return std::move(multi_string_printer).ConsumeStrings();
}

std::string FrontendAttributesToString(
    const FrontendAttributes& frontend_attributes) {
  std::vector<std::pair<std::string, std::string>> sorted_attributes(
      frontend_attributes.map().begin(), frontend_attributes.map().end());
  absl::c_sort(sorted_attributes);
  const auto formatter = [](std::string* out,
                            const std::pair<std::string, std::string>& item) {
    if (LexesAsJsonDict(item.second)) {
      absl::StrAppend(out, item.first, "=", item.second);
    } else {
      absl::StrAppend(out, item.first, "=\"", CEscape(item.second), "\"");
    }
  };
  return absl::StrFormat("{%s}",
                         absl::StrJoin(sorted_attributes, ",", formatter));
}

std::string HloInstruction::ToShortString() const {
  return StrCat("%", name(), " = ", HloOpcodeString(opcode()), "(",
                StrJoin(operands_, ", ",
                        [](std::string* out, HloInstruction* operand) {
                          StrAppend(out, "%", operand->name());
                        }),
                ")");
}

void HloInstruction::ToProto(HloInstructionProto* proto) const {
  CHECK(local_id_ != -1)
      << "This instruction does not have a valid id. Please make sure the "
         "instruction is inside a module before dumping it.";
  proto->set_id(unique_id());
  proto->set_name(name_);
  *proto->mutable_opcode() = std::string(HloOpcodeString(opcode_));
  shape().ToProto(*proto->mutable_shape());
  proto->mutable_operand_ids()->Reserve(proto->operand_ids_size() +
                                        operands_.size());
  for (const HloInstruction* operand : operands_) {
    proto->add_operand_ids(operand->unique_id());
  }
  for (const HloInstruction* control : control_predecessors()) {
    proto->add_control_predecessor_ids(control->unique_id());
  }

  *proto->mutable_metadata() = metadata();
  proto->set_backend_config(backend_config_->GetRawString());
  proto->clear_backend_config_payload();

  if (opcode() != HloOpcode::kFusion) {
    for (const HloComputation* computation : called_computations()) {
      proto->add_called_computation_ids(computation->unique_id());
    }
  }

  if (has_sharding()) {
    *proto->mutable_sharding() = sharding().ToProto();
  }

  *proto->mutable_frontend_attributes() = frontend_attributes();
  proto->set_is_composite(is_composite());

  *proto->mutable_statistics_viz() = statistics_viz();

  if (original_value_ != nullptr) {
    *proto->mutable_original_value() = original_value_->ToProto();
  }

  if (has_result_accuracy()) {
    *proto->mutable_result_accuracy() = result_accuracy();
  }
}

void HloInstruction::ToProto(HloInstructionProto* proto,
                             HloProtoOptions options) const {
  ToProto(proto);
  if (options.deduplicate_backend_config && !backend_config_->empty() &&
      backend_config_->GetRawString().size() >=
          options.min_backend_config_size) {
    if (options.payload_deduplicator == nullptr) {
      LOG_FIRST_N(WARNING, 1)
          << "Backend config deduplication requested without a payload "
             "deduplicator. Falling back to non-deduplicated serialization.";
    } else {
      proto->mutable_backend_config_payload()->set_id(
          options.payload_deduplicator->Deduplicate(backend_config_.get()));
      proto->clear_backend_config();
    }
  }
  if (metadata().has_metadata_payload()) {
    const Payload& payload = metadata().metadata_payload();
    if (!payload.has_value()) {
      return;
    }
    const std::string& value = payload.value();
    if (options.deduplicate_metadata) {
      if (options.payload_deduplicator == nullptr) {
        LOG_FIRST_N(WARNING, 1)
            << "Metadata deduplication requested without a payload "
               "deduplicator. Falling back to non-deduplicated serialization.";
        proto->mutable_metadata()->mutable_metadata_payload()->set_value(value);
      } else {
        proto->mutable_metadata()->mutable_metadata_payload()->set_id(
            options.payload_deduplicator->Deduplicate(value));
      }
    } else {
      proto->mutable_metadata()->mutable_metadata_payload()->set_value(value);
    }
  }
}

std::string HloInstruction::ToCategory() const {
  if (opcode() == HloOpcode::kTranspose || opcode() == HloOpcode::kCopy ||
      opcode() == HloOpcode::kReshape ||
      opcode() == HloOpcode::kDynamicReshape) {
    return "data formatting";
  }

  if (IsElementwise()) {
    return "non-fusion elementwise";
  }

  return std::string(HloOpcodeString(opcode()));
}

bool HloInstruction::IsFused() const {
  return parent_ != nullptr && parent_->IsFusionComputation();
}

bool HloInstruction::IsCustomCall(absl::string_view target) const {
  return opcode() == HloOpcode::kCustomCall && custom_call_target() == target;
}

bool HloInstruction::IsCustomCall(
    absl::Span<const absl::string_view> targets) const {
  return opcode() == HloOpcode::kCustomCall &&
         absl::c_linear_search(targets, custom_call_target());
}

bool HloInstruction::IsAllowedAsyncIntermediaryCustomCall() const {
  static constexpr absl::string_view kMetadataTargets[] = {
      "Sharding",
      "LocalToGlobalShape",
      "GlobalToLocalShape",
      "xla.sdy.LocalToGlobalShape",
      "xla.sdy.GlobalToLocalShape",
      "xla.sdy.FuncResultSharding",
  };
  return IsCustomCall(kMetadataTargets);
}

bool HloInstruction::IsAllowedAsyncIntermediary() const {
  switch (opcode()) {
    case HloOpcode::kTuple:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kCopy:
    case HloOpcode::kParameter:
    case HloOpcode::kWhile: {
      return true;
    }
    case HloOpcode::kCustomCall: {
      return IsAllowedAsyncIntermediaryCustomCall();
    }
    default: {
      return false;
    }
  }
}

bool HloInstruction::IsInputFusion() const {
  return opcode() == HloOpcode::kFusion && fusion_kind() == FusionKind::kInput;
}

bool HloInstruction::IsLoopFusion() const {
  return opcode() == HloOpcode::kFusion && fusion_kind() == FusionKind::kLoop;
}

bool HloInstruction::IsOutputFusion() const {
  return opcode() == HloOpcode::kFusion && fusion_kind() == FusionKind::kOutput;
}

bool HloInstruction::IsCustomFusion() const {
  return opcode() == HloOpcode::kFusion && fusion_kind() == FusionKind::kCustom;
}

bool HloInstruction::IsFusible() const {
  // Some kinds of instructions don't make sense to fuse.
  switch (opcode_) {
    case HloOpcode::kParameter:
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kCall:
      return false;
    // Fusions are always fusible.
    case HloOpcode::kFusion:
    // Side effecting reduce and reduce window would be invalid HLO.
    case HloOpcode::kMap:
    case HloOpcode::kReduce:
    case HloOpcode::kReduceWindow:
      return true;
    case HloOpcode::kRng:
      return user_count() <= 1;
    // Side effecting instructions cannot be fused.
    default:
      return !HasSideEffect();
  }
}

HloInstruction::HloInstruction(HloOpcode opcode, const Shape& shape)
    : local_id_(-1),
      opcode_(opcode),
      is_default_config_(false),
      cleaned_up_(false),
      marked_as_dead_(false),
      is_root_(false),
      shape_is_canonicalized_(false),
      shape_(std::make_shared<Shape>(shape)),
      name_(HloOpcodeString(opcode)) {
  DCHECK_OK(ShapeUtil::ValidateShapeWithOptionalLayout(*shape_));
}

template <typename HloInstructionPtr>
absl::Status HloInstruction::Visit(
    DfsHloVisitorBase<HloInstructionPtr>* visitor) {
  auto impl = [&]() -> absl::Status {
    switch (opcode_) {
      case HloOpcode::kAbs:
        return visitor->HandleAbs(this);
      case HloOpcode::kAcos:
        return visitor->HandleAcos(this);
      case HloOpcode::kAcosh:
        return visitor->HandleAcosh(this);
      case HloOpcode::kAsin:
        return visitor->HandleAsin(this);
      case HloOpcode::kAsinh:
        return visitor->HandleAsinh(this);
      case HloOpcode::kAtan2:
        return visitor->HandleAtan2(this);
      case HloOpcode::kAtanh:
        return visitor->HandleAtanh(this);
      case HloOpcode::kRoundNearestAfz:
        return visitor->HandleRound(this);
      case HloOpcode::kRoundNearestEven:
        return visitor->HandleRoundNearestEven(this);
      case HloOpcode::kBatchNormTraining:
        return visitor->HandleBatchNormTraining(this);
      case HloOpcode::kBatchNormInference:
        return visitor->HandleBatchNormInference(this);
      case HloOpcode::kBatchNormGrad:
        return visitor->HandleBatchNormGrad(this);
      case HloOpcode::kErf:
        return visitor->HandleErf(this);
      case HloOpcode::kLogistic:
        return visitor->HandleLogistic(this);
      case HloOpcode::kSign:
        return visitor->HandleSign(this);
      case HloOpcode::kConstant:
        return visitor->HandleConstant(this);
      case HloOpcode::kGetTupleElement:
        return visitor->HandleGetTupleElement(this);
      case HloOpcode::kParameter:
        return visitor->HandleParameter(this);
      case HloOpcode::kCompare:
        return visitor->HandleCompare(this);
      case HloOpcode::kComplex:
        return visitor->HandleComplex(this);
      case HloOpcode::kAdd:
        return visitor->HandleAdd(this);
      case HloOpcode::kDivide:
        return visitor->HandleDivide(this);
      case HloOpcode::kSubtract:
        return visitor->HandleSubtract(this);
      case HloOpcode::kMaximum:
        return visitor->HandleMaximum(this);
      case HloOpcode::kMinimum:
        return visitor->HandleMinimum(this);
      case HloOpcode::kAnd:
        return visitor->HandleAnd(this);
      case HloOpcode::kOr:
        return visitor->HandleOr(this);
      case HloOpcode::kXor:
        return visitor->HandleXor(this);
      case HloOpcode::kShiftLeft:
        return visitor->HandleShiftLeft(this);
      case HloOpcode::kShiftRightArithmetic:
        return visitor->HandleShiftRightArithmetic(this);
      case HloOpcode::kShiftRightLogical:
        return visitor->HandleShiftRightLogical(this);
      case HloOpcode::kConcatenate:
        return visitor->HandleConcatenate(this);
      case HloOpcode::kConvert:
        return visitor->HandleConvert(this);
      case HloOpcode::kBitcastConvert:
        return visitor->HandleBitcastConvert(this);
      case HloOpcode::kStochasticConvert:
        return visitor->HandleStochasticConvert(this);
      case HloOpcode::kCopy:
        return visitor->HandleCopy(this);
      case HloOpcode::kMultiply:
        return visitor->HandleMultiply(this);
      case HloOpcode::kMulhi:
        return visitor->HandleMulhi(this);
      case HloOpcode::kDot:
        return visitor->HandleDot(this);
      case HloOpcode::kDotGeneral:
        return visitor->HandleDotGeneral(this);
      case HloOpcode::kRaggedDot:
        return visitor->HandleRaggedDot(this);
      case HloOpcode::kScaledDot:
        return visitor->HandleScaledDot(this);
      case HloOpcode::kPower:
        return visitor->HandlePower(this);
      case HloOpcode::kRemainder:
        return visitor->HandleRemainder(this);
      case HloOpcode::kSelect:
        return visitor->HandleSelect(this);
      case HloOpcode::kConvolution:
        return visitor->HandleConvolution(this);
      case HloOpcode::kFft:
        return visitor->HandleFft(this);
      case HloOpcode::kAllGather:
        return visitor->HandleAllGather(this);
      case HloOpcode::kAllGatherStart:
        return visitor->HandleAllGatherStart(this);
      case HloOpcode::kAllGatherDone:
        return visitor->HandleAllGatherDone(this);
      case HloOpcode::kAllReduce:
        return visitor->HandleAllReduce(this);
      case HloOpcode::kReduceScatter:
        return visitor->HandleReduceScatter(this);
      case HloOpcode::kAllReduceStart:
        return visitor->HandleAllReduceStart(this);
      case HloOpcode::kAllReduceDone:
        return visitor->HandleAllReduceDone(this);
      case HloOpcode::kAllToAll:
        return visitor->HandleAllToAll(this);
      case HloOpcode::kRaggedAllToAll:
        return visitor->HandleRaggedAllToAll(this);
      case HloOpcode::kCollectiveReduce:
        return visitor->HandleCollectiveReduce(this);
      case HloOpcode::kCollectiveBroadcast:
        return visitor->HandleCollectiveBroadcast(this);
      case HloOpcode::kCollectivePermute:
        return visitor->HandleCollectivePermute(this);
      case HloOpcode::kCollectivePermuteStart:
        return visitor->HandleCollectivePermuteStart(this);
      case HloOpcode::kCollectivePermuteDone:
        return visitor->HandleCollectivePermuteDone(this);
      case HloOpcode::kReplicaId:
        return visitor->HandleReplicaId(this);
      case HloOpcode::kPartitionId:
        return visitor->HandlePartitionId(this);
      case HloOpcode::kTuple:
        return visitor->HandleTuple(this);
      case HloOpcode::kMap:
        return visitor->HandleMap(this);
      case HloOpcode::kClamp:
        return visitor->HandleClamp(this);
      case HloOpcode::kFma:
        return visitor->HandleFma(this);
      case HloOpcode::kReduce:
        return visitor->HandleReduce(this);
      case HloOpcode::kScan:
        return visitor->HandleScan(this);
      case HloOpcode::kReduceWindow:
        return visitor->HandleReduceWindow(this);
      case HloOpcode::kSelectAndScatter:
        return visitor->HandleSelectAndScatter(this);
      case HloOpcode::kNegate:
        return visitor->HandleNegate(this);
      case HloOpcode::kExp:
        return visitor->HandleExp(this);
      case HloOpcode::kExp2:
        return visitor->HandleExp2(this);
      case HloOpcode::kExpm1:
        return visitor->HandleExpm1(this);
      case HloOpcode::kFloor:
        return visitor->HandleFloor(this);
      case HloOpcode::kCeil:
        return visitor->HandleCeil(this);
      case HloOpcode::kClz:
        return visitor->HandleClz(this);
      case HloOpcode::kLog:
        return visitor->HandleLog(this);
      case HloOpcode::kLog1p:
        return visitor->HandleLog1p(this);
      case HloOpcode::kLog2:
        return visitor->HandleLog2(this);
      case HloOpcode::kTan:
        return visitor->HandleTan(this);
      case HloOpcode::kTanh:
        return visitor->HandleTanh(this);
      case HloOpcode::kCos:
        return visitor->HandleCos(this);
      case HloOpcode::kCosh:
        return visitor->HandleCosh(this);
      case HloOpcode::kSin:
        return visitor->HandleSin(this);
      case HloOpcode::kSinh:
        return visitor->HandleSinh(this);
      case HloOpcode::kSqrt:
        return visitor->HandleSqrt(this);
      case HloOpcode::kCbrt:
        return visitor->HandleCbrt(this);
      case HloOpcode::kRsqrt:
        return visitor->HandleRsqrt(this);
      case HloOpcode::kReal:
        return visitor->HandleReal(this);
      case HloOpcode::kImag:
        return visitor->HandleImag(this);
      case HloOpcode::kIsFinite:
        return visitor->HandleIsFinite(this);
      case HloOpcode::kNot:
        return visitor->HandleNot(this);
      case HloOpcode::kPopulationCount:
        return visitor->HandlePopulationCount(this);
      case HloOpcode::kBitcast:
        return visitor->HandleBitcast(this);
      case HloOpcode::kBroadcast:
        return visitor->HandleBroadcast(this);
      case HloOpcode::kPad:
        return visitor->HandlePad(this);
      case HloOpcode::kReshape:
        return visitor->HandleReshape(this);
      case HloOpcode::kDynamicReshape:
        return visitor->HandleDynamicReshape(this);
      case HloOpcode::kTranspose:
        return visitor->HandleTranspose(this);
      case HloOpcode::kReverse:
        return visitor->HandleReverse(this);
      case HloOpcode::kShuffle:
        return visitor->HandleShuffle(this);
      case HloOpcode::kReducePrecision:
        return visitor->HandleReducePrecision(this);
      case HloOpcode::kSlice:
        return visitor->HandleSlice(this);
      case HloOpcode::kDynamicSlice:
        return visitor->HandleDynamicSlice(this);
      case HloOpcode::kDynamicUpdateSlice:
        return visitor->HandleDynamicUpdateSlice(this);
      case HloOpcode::kSort:
        return visitor->HandleSort(this);
      case HloOpcode::kInfeed:
        return visitor->HandleInfeed(this);
      case HloOpcode::kOutfeed:
        return visitor->HandleOutfeed(this);
      case HloOpcode::kRng:
        return visitor->HandleRng(this);
      case HloOpcode::kRngBitGenerator:
        return visitor->HandleRngBitGenerator(this);
      case HloOpcode::kRngGetAndUpdateState:
        return visitor->HandleRngGetAndUpdateState(this);
      case HloOpcode::kWhile:
        return visitor->HandleWhile(this);
      case HloOpcode::kFusion:
        return visitor->HandleFusion(this);
      case HloOpcode::kCall:
        return visitor->HandleCall(this);
      case HloOpcode::kConditional:
        return visitor->HandleConditional(this);
      case HloOpcode::kCustomCall:
        return visitor->HandleCustomCall(this);
      case HloOpcode::kAsyncStart:
        return visitor->HandleAsyncStart(this);
      case HloOpcode::kAsyncUpdate:
        return visitor->HandleAsyncUpdate(this);
      case HloOpcode::kAsyncDone:
        return visitor->HandleAsyncDone(this);
      case HloOpcode::kCopyStart:
        return visitor->HandleCopyStart(this);
      case HloOpcode::kCopyDone:
        return visitor->HandleCopyDone(this);
      case HloOpcode::kRecv:
        return visitor->HandleRecv(this);
      case HloOpcode::kTopK:
        return visitor->HandleTopK(this);
      case HloOpcode::kRecvDone:
        return visitor->HandleRecvDone(this);
      case HloOpcode::kSend:
        return visitor->HandleSend(this);
      case HloOpcode::kSendDone:
        return visitor->HandleSendDone(this);
      case HloOpcode::kGather:
        return visitor->HandleGather(this);
      case HloOpcode::kScatter:
        return visitor->HandleScatter(this);
      case HloOpcode::kAfterAll:
        return visitor->HandleAfterAll(this);
      case HloOpcode::kAddDependency:
        return visitor->HandleAddDependency(this);
      case HloOpcode::kIota:
        return visitor->HandleIota(this);
      case HloOpcode::kGetDimensionSize:
        return visitor->HandleGetDimensionSize(this);
      case HloOpcode::kSetDimensionSize:
        return visitor->HandleSetDimensionSize(this);
      case HloOpcode::kTriangularSolve:
        return visitor->HandleTriangularSolve(this);
      case HloOpcode::kCholesky:
        return visitor->HandleCholesky(this);
      case HloOpcode::kOptimizationBarrier:
        return visitor->HandleOptimizationBarrier(this);
      default:
        return Internal(
            "Unhandled HloOpcode for DfsHloVisitor: %s. This should not happen "
            "- "
            "please file a bug for XLA.",
            HloOpcodeString(opcode_));
    }
  };
  auto status = impl();
  if (!status.ok() && has_metadata()) {
    status = WrapWithPythonStacktrace(
        std::move(status), GetStackTraceStringFromMetadata(/*indent=*/2));
  }
  return status;
}

// Explicit instantiations.
template absl::Status HloInstruction::Visit(DfsHloVisitor* visitor);
template absl::Status HloInstruction::Visit(ConstDfsHloVisitor* visitor);

// Push "child" onto the dfs_stack if not already visited.  Returns false if a
// cycle was detected, and true otherwise.
template <typename Visitor>
inline bool PushDFSChild(Visitor* visitor, DFSStack* dfs_stack,
                         HloInstruction* child) {
  CHECK(child != nullptr);
  const int64_t id = child->unique_id();
  CHECK_GE(id, 0) << "instruction may not have a parent computation";
  switch (visitor->GetVisitState(id)) {
    case Visitor::kVisiting:
      return false;

    case Visitor::kVisited:
      // Nothing to do
      return true;

    case Visitor::kNotVisited:
      dfs_stack->emplace_back(id, child);
      return true;
  }
}

using InternalCompareFunction =
    absl::FunctionRef<bool(std::pair<int64_t, const HloInstruction*>,
                           std::pair<int64_t, const HloInstruction*>)>;
template <typename Visitor>
static absl::Status PostOrderDFS(
    HloInstruction* root, Visitor* visitor,
    std::optional<InternalCompareFunction> operand_order,
    bool ignore_control_predecessors, bool cross_computation) {
  visitor->ReserveVisitStates(root->parent()->instruction_count());

  // dfs_stack holds pairs of <HloInstruction*->unique_id, HloInstruction*>.
  //
  // We need to keep track of both the id and the instruction because
  // instructions can get deleted while they are on the stack, so we
  // can't always use the (potentially dead) instruction object to grab
  // its id.
  DFSStack dfs_stack;
  dfs_stack.emplace_back(root->unique_id(), root);

  do {
    DCHECK(!dfs_stack.empty());

    int64_t current_id = dfs_stack.back().first;
    HloInstruction* current_node = dfs_stack.back().second;
    CHECK_GE(current_id, 0) << current_id << ": " << current_node->name()
                            << ": instruction may not have parent computation";
    typename Visitor::VisitState visit_state =
        visitor->GetVisitState(current_id);
    if (visit_state == Visitor::kVisited) {
      dfs_stack.pop_back();
      VLOG(3) << "Not visiting HLO (id = " << current_id
              << ") as it was already visited.";
      continue;
    }

    if (visit_state == Visitor::kVisiting) {
      dfs_stack.pop_back();

      if (visitor->ShouldProcessNode(current_node)) {
        ABSL_RETURN_IF_ERROR(visitor->Preprocess(current_node));
        VLOG(2) << "Visiting HLO %" << current_node->name();
        ABSL_RETURN_IF_ERROR(current_node->Visit(visitor));
        visitor->SetVisitState(current_id, Visitor::kVisited);
        ABSL_RETURN_IF_ERROR(visitor->Postprocess(current_node));
      } else {
        visitor->SetVisitState(current_id, Visitor::kVisited);
      }
      continue;
    }

    visitor->SetVisitState(current_id, Visitor::kVisiting);

    const size_t old_dfs_stack_size = dfs_stack.size();
    for (HloInstruction* child : current_node->operands()) {
      if (!ABSL_PREDICT_TRUE(PushDFSChild(visitor, &dfs_stack, child))) {
        return FailedPrecondition(
            "A cycle is detected while visiting instruction %s %s",
            current_node->ToString(),
            PrintCycle(child, &dfs_stack, ignore_control_predecessors));
      }
    }

    if (!ignore_control_predecessors) {
      for (HloInstruction* child : current_node->control_predecessors()) {
        if (!ABSL_PREDICT_TRUE(PushDFSChild(visitor, &dfs_stack, child))) {
          return FailedPrecondition(
              "A cycle is detected while visiting instruction %s %s",
              current_node->ToString(),
              PrintCycle(child, &dfs_stack, ignore_control_predecessors));
        }
      }
    }

    // If `cross_computation` is enabled, and the current visiting instruction
    // is a caller of other computations, we try to push the root instruction of
    // those called computations onto the stack .
    if (cross_computation) {
      for (const HloComputation* called_computation :
           current_node->called_computations()) {
        HloInstruction* root_instruction =
            called_computation->root_instruction();
        if (!ABSL_PREDICT_TRUE(
                PushDFSChild(visitor, &dfs_stack, root_instruction))) {
          return FailedPrecondition(
              "A cycle is detected while visiting instruction %s %s",
              current_node->ToString(),
              PrintCycle(root_instruction, &dfs_stack,
                         ignore_control_predecessors));
        }
      }
    }

    if (operand_order.has_value()) {
      std::sort(dfs_stack.begin() + old_dfs_stack_size, dfs_stack.end(),
                *operand_order);
    }

    // This makes the traversal order the same as what you'd expect
    // out of a recursive algorithm.
    std::reverse(dfs_stack.begin() + old_dfs_stack_size, dfs_stack.end());
  } while (!dfs_stack.empty());

  return absl::OkStatus();
}

template <typename HloInstructionPtr>
absl::Status HloInstruction::Accept(
    DfsHloVisitorBase<HloInstructionPtr>* visitor, bool call_finish_visit,
    bool ignore_control_predecessors, bool cross_computation) {
  VLOG(3) << "HloInstruction::Accept(%" << name() << ")";
  ABSL_RETURN_IF_ERROR(PostOrderDFS(this, visitor, std::nullopt,
                               ignore_control_predecessors, cross_computation));
  if (call_finish_visit) {
    ABSL_RETURN_IF_ERROR(visitor->FinishVisit(this));
  }
  return absl::OkStatus();
}

// Explicit instantiations.
template absl::Status HloInstruction::Accept(DfsHloVisitor*, bool, bool, bool);
template absl::Status HloInstruction::Accept(ConstDfsHloVisitor*, bool, bool,
                                             bool);

absl::Status HloInstruction::AcceptWithOperandOrder(
    DfsHloVisitor* visitor, CompareFunction operand_order,
    bool call_finish_visit) {
  VLOG(2) << "HloInstruction::AcceptWithOperandOrder(%" << name() << ")";
  auto func = [operand_order](std::pair<int64_t, const HloInstruction*> a,
                              std::pair<int64_t, const HloInstruction*> b) {
    // Call the client's comparison function on the actual HloInstruction*
    // objects (ignoring the internal ids we also have in our stack entries)
    return operand_order(a.second, b.second);
  };
  ABSL_RETURN_IF_ERROR(PostOrderDFS(this, visitor, func,
                               /*ignore_control_predecessors=*/false,
                               /*cross_computation=*/false));
  if (call_finish_visit) {
    VLOG(3) << "HloInstruction::AcceptWithOperandOrder BEFORE FINISH VISIT";
    ABSL_RETURN_IF_ERROR(visitor->FinishVisit(this));
    VLOG(3) << "HloInstruction::AcceptWithOperandOrder AFTER FINISH VISIT";
  }
  VLOG(2) << "HloInstruction::AcceptWithOperandOrder EXIT";
  return absl::OkStatus();
}

absl::InlinedVector<int64_t, 4> HloInstruction::OperandIndices(
    const HloInstruction* operand) const {
  const size_t num_operands = operand_count();
  const HloInstruction* const* operand_ptr = operands_.data();
  absl::InlinedVector<int64_t, 4> result;
  for (size_t i = 0; i < num_operands; ++i) {
    if (operand_ptr[i] == operand) {
      result.push_back(i);
    }
  }
  return result;
}

bool HloInstruction::IsElementwiseBinary() const {
  return IsElementwise() && operand_count() == 2;
}

bool HloInstruction::IsElementwise() const {
  return IsElementwiseImpl(std::nullopt);
}

bool HloInstruction::IsElementwiseOnOperand(int64_t operand_idx) const {
  return IsElementwiseImpl(operand_idx);
}

namespace {

// Indicates how an instruction uses a value (such as an operand).
//
// Does it (a) use it multiple times, (b) use it, or (c) not use it?
enum class UseKind { kReuse = 0, kUse = 1, kNoUse = 2 };

// A helper class for memoized, recursive computation of HloOpcode::kFusion
// in HloInstruction::OperandElementUse below.
class FusionReusesParamElements {
 public:
  static UseKind Compute(int64_t i, const HloInstruction& hlo) {
    absl::flat_hash_map<const HloInstruction*, UseKind> memoization_cache;
    return ComputeInternal(i, hlo, &memoization_cache);
  }

 private:
  static UseKind ComputeInternal(
      int64_t outer_param_num, const HloInstruction& hlo,
      absl::flat_hash_map<const HloInstruction*, UseKind>* cache);
};

}  // namespace

// Returns how this instruction uses elements of its operand at operand_num.
static UseKind OperandElementUse(const HloInstruction& instr,
                                 int64_t operand_num) {
  switch (instr.opcode()) {
    case HloOpcode::kBitcast:
    case HloOpcode::kConcatenate:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
    case HloOpcode::kGather:
    case HloOpcode::kShuffle:
      return UseKind::kUse;
    case HloOpcode::kPad:
      // Pad reuses the padding value but not the padded array elements.
      return operand_num > 0 ? UseKind::kReuse : UseKind::kUse;
    case HloOpcode::kReduce:
      // Reduce reuses the init values but not the operand array elements.
      return operand_num >= Cast<HloReduceInstruction>(&instr)->input_count()
                 ? UseKind::kReuse
                 : UseKind::kUse;
    case HloOpcode::kFusion:
      // Uses the memoizing, recursive computation defined above.
      return FusionReusesParamElements::Compute(operand_num,
                                                *instr.fused_expression_root());
    case HloOpcode::kDot:
      // Matrix-vector dots do not reuse the matrix operand.
      if (instr.shape().dimensions().size() <= 1) {
        if ((operand_num == 0 &&
             instr.operand(1)->shape().dimensions().size() <= 1) ||
            (operand_num == 1 &&
             instr.operand(0)->shape().dimensions().size() <= 1)) {
          return UseKind::kUse;
        }
      }
      return UseKind::kReuse;
    case HloOpcode::kDynamicSlice:
      // Dynamic-slice reuses only start_indices.
      return operand_num == 0 ? UseKind::kUse : UseKind::kReuse;
    case HloOpcode::kDynamicUpdateSlice:
      // Dynamic-update-slice reuses only start_indices.
      if (operand_num == 0 || operand_num == 1) {
        return UseKind::kUse;
      }
      return UseKind::kReuse;
    default:
      return instr.IsElementwise() ? UseKind::kUse : UseKind::kReuse;
  }
}

UseKind FusionReusesParamElements::ComputeInternal(
    int64_t outer_param_num, const HloInstruction& hlo,
    absl::flat_hash_map<const HloInstruction*, UseKind>* cache) {
  if (const auto* hlo_param = DynCast<HloParameterInstruction>(&hlo)) {
    if (hlo_param->parameter_number() == outer_param_num) {
      return UseKind::kUse;
    }
  }

  auto p = cache->emplace(&hlo, UseKind::kNoUse);
  auto value_it = p.first;
  const bool key_is_new = p.second;

  if (!key_is_new) {
    return value_it->second;
  }

  // Our dataflow graph has no loops, so we don't need the fixed point
  // computation.
  for (int64_t operand_num = 0; operand_num < hlo.operands().size();
       ++operand_num) {
    UseKind old_val = value_it->second;

    // Compute updated value.
    UseKind new_val = [&] {
      // How does the HLO use this operand.
      UseKind hlo_use = OperandElementUse(hlo, operand_num);

      // If the HLO does not use the outer operand, return previous value.
      if (hlo_use == UseKind::kNoUse) {
        return old_val;
      }

      UseKind operand_use =
          ComputeInternal(outer_param_num, *hlo.operand(operand_num), cache);

      // If the operand does not use the outer operand, return the previous
      // value.
      if (operand_use == UseKind::kNoUse) {
        return old_val;
      }

      // Meet operator on a lattice:
      //
      //   kReuse < kUse < kNoUse.
      return std::min({old_val, hlo_use, operand_use});
    }();

    value_it = cache->find(&hlo);
    value_it->second = new_val;
    // Fold() minimizes the UseKind value. If it is already minimum, we do not
    // have to check all the remaining operands.
    if (new_val == UseKind::kReuse) {
      break;
    }
  }
  return value_it->second;
}

bool HloInstruction::ReusesOperandElements(int64_t i) const {
  return OperandElementUse(*this, i) == UseKind::kReuse;
}

std::optional<ShapeUtil::ShapeEqualityDescriptor>
HloInstruction::ReshapeMerelyInsertsOrDeletes1SizedDimensions() const {
  if (HloOpcode::kReshape != opcode_) {
    return std::nullopt;
  }
  return ShapeUtil::InsertedOrDeleted1SizedDimensions(operand(0)->shape(),
                                                      shape());
}

absl::string_view ToString(HloInstruction::FusionKind kind) {
  switch (kind) {
    case HloInstruction::FusionKind::kLoop:
      return "kLoop";
    case HloInstruction::FusionKind::kInput:
      return "kInput";
    case HloInstruction::FusionKind::kOutput:
      return "kOutput";
    case HloInstruction::FusionKind::kCustom:
      return "kCustom";
  }
}

absl::StatusOr<HloInstruction::FusionKind> StringToFusionKind(
    absl::string_view kind_name) {
  if (kind_name == "kLoop") {
    return HloInstruction::FusionKind::kLoop;
  }
  if (kind_name == "kInput") {
    return HloInstruction::FusionKind::kInput;
  }
  if (kind_name == "kOutput") {
    return HloInstruction::FusionKind::kOutput;
  }
  if (kind_name == "kCustom") {
    return HloInstruction::FusionKind::kCustom;
  }
  return InvalidArgument("Unknown fusion kind: %s", kind_name);
}

std::string StatisticsVizToString(const StatisticsViz& statistics_viz) {
  // Statistics is either empty, or always starts with the index of the
  // statistic that is rendered on the graph, followed by the statistics that
  // are being tracked. The index is 0 based, starting from the first statistic
  // being tracked. The index and statistics are within a comma-separated list
  // of attribute=value pairs,
  // e.g., statistics={visualizing_index=0, count_nan=100, count_inf=200}.

  if (statistics_viz.statistics().empty()) {
    return "{}";
  }

  std::vector<Statistic> all_statistics(statistics_viz.statistics().begin(),
                                        statistics_viz.statistics().end());

  const auto formatter = [](std::string* out, const Statistic& item) {
    absl::StrAppend(out, item.stat_name(), "=", item.stat_val());
  };
  return absl::StrFormat("{%s,%s}",
                         absl::StrCat("visualizing_index=",
                                      statistics_viz.stat_index_to_visualize()),
                         absl::StrJoin(all_statistics, ",", formatter));
}

std::string PaddingConfigToString(const PaddingConfig& padding) {
  bool has_interior_padding =
      absl::c_any_of(padding.dimensions(),
                     [](const PaddingConfig::PaddingConfigDimension& dim) {
                       return dim.interior_padding() != 0;
                     });
  return StrJoin(
      padding.dimensions(), "x",
      [&](std::string* out, const PaddingConfig::PaddingConfigDimension& dim) {
        StrAppend(
            out, dim.edge_padding_low(), "_", dim.edge_padding_high(),
            has_interior_padding ? StrCat("_", dim.interior_padding()) : "");
      });
}

std::string RandomDistributionToString(const RandomDistribution& distribution) {
  return absl::AsciiStrToLower(RandomDistribution_Name(distribution));
}
std::string RandomAlgorithmToString(const RandomAlgorithm& algorithm) {
  return absl::AsciiStrToLower(RandomAlgorithm_Name(algorithm));
}

std::string PrecisionToString(const PrecisionConfig::Precision& precision) {
  return absl::AsciiStrToLower(PrecisionConfig::Precision_Name(precision));
}

std::string ShuffleModeToString(ShuffleMode::ModeCase shuffle_mode) {
  switch (shuffle_mode) {
    case ShuffleMode::kRotate:
      return "rotate";
    case ShuffleMode::MODE_NOT_SET:
      return "invalid";
  }
}

template <typename Sink>
void AbslStringify(Sink& sink, const ResultAccuracy::Tolerance& tolerance) {
  absl::Format(&sink, "tolerance={atol=%v,rtol=%v,ulps=%v}", tolerance.atol(),
               tolerance.rtol(), tolerance.ulps());
}

template <typename Sink>
void AbslStringify(Sink& sink, ResultAccuracy::Mode accuracy_mode) {
  absl::Format(&sink, "%v",
               absl::AsciiStrToLower(ResultAccuracy::Mode_Name(accuracy_mode)));
}

std::string ResultAccuracyToleranceToString(
    const ResultAccuracy::Tolerance& tolerance) {
  return absl::StrFormat("%v", tolerance);
}

std::string ResultAccuracyToString(ResultAccuracy::Mode accuracy_mode) {
  return absl::StrFormat("%v", accuracy_mode);
}

bool IsValidResultAccuracy(const ResultAccuracy& accuracy) {
  bool valid_mode = ResultAccuracy::Mode_IsValid(accuracy.mode());
  bool valid_tolerance =
      (accuracy.tolerance().rtol() >= 0 && accuracy.tolerance().ulps() >= 0 &&
       accuracy.tolerance().atol() >= 0);
  return valid_mode && valid_tolerance;
}

bool IsUnaryOpWithResultAccuracy(HloOpcode opcode) {
  return
      // clang-format off
    // go/keep-sorted start
    opcode == HloOpcode::kAcos ||
    opcode == HloOpcode::kAcosh ||
    opcode == HloOpcode::kAsin ||
    opcode == HloOpcode::kAsinh ||
    opcode == HloOpcode::kAtanh ||
    opcode == HloOpcode::kCbrt ||
    opcode == HloOpcode::kCos ||
    opcode == HloOpcode::kCosh ||
    opcode == HloOpcode::kErf ||
    opcode == HloOpcode::kExp ||
    opcode == HloOpcode::kExp2 ||
    opcode == HloOpcode::kExpm1 ||
    opcode == HloOpcode::kLog ||
    opcode == HloOpcode::kLog1p ||
    opcode == HloOpcode::kLog2 ||
    opcode == HloOpcode::kLogistic ||
    opcode == HloOpcode::kRsqrt ||
    opcode == HloOpcode::kSin ||
    opcode == HloOpcode::kSinh ||
    opcode == HloOpcode::kSqrt ||
    opcode == HloOpcode::kTan ||
    opcode == HloOpcode::kTanh;
    // go/keep-sorted end
  // clang-format on
}

std::string AlgorithmToString(const PrecisionConfig::Algorithm& algorithm) {
  constexpr absl::string_view kPrefix = "ALG_";
  const std::string& name = PrecisionConfig::Algorithm_Name(algorithm);
  DCHECK(absl::StartsWith(name, kPrefix));
  return absl::AsciiStrToLower(name.substr(kPrefix.size()));
}

static std::string CustomCallScheduleToString(
    const CustomCallSchedule& schedule) {
  return absl::AsciiStrToLower(CustomCallSchedule_Name(schedule));
}

static std::string CustomCallApiVersionToString(
    const CustomCallApiVersion& schedule) {
  return absl::AsciiStrToLower(CustomCallApiVersion_Name(schedule));
}

std::string DotDimensionNumbersToString(const DotDimensionNumbers& dnums) {
  std::vector<std::string> result;
  if (!dnums.lhs_batch_dimensions().empty()) {
    result.push_back(StrCat("lhs_batch_dims={",
                            StrJoin(dnums.lhs_batch_dimensions(), ","), "}"));
  }
  result.push_back(StrCat("lhs_contracting_dims={",
                          StrJoin(dnums.lhs_contracting_dimensions(), ","),
                          "}"));

  if (!dnums.rhs_batch_dimensions().empty()) {
    result.push_back(StrCat("rhs_batch_dims={",
                            StrJoin(dnums.rhs_batch_dimensions(), ","), "}"));
  }
  result.push_back(StrCat("rhs_contracting_dims={",
                          StrJoin(dnums.rhs_contracting_dimensions(), ","),
                          "}"));

  return StrJoin(result, ", ");
}

std::string RaggedDotDimensionNumbersToString(
    const RaggedDotDimensionNumbers& dnums) {
  std::vector<std::string> result;
  result.push_back(DotDimensionNumbersToString(dnums.dot_dimension_numbers()));
  if (!dnums.lhs_ragged_dimensions().empty()) {
    result.push_back(StrCat("lhs_ragged_dims={",
                            StrJoin(dnums.lhs_ragged_dimensions(), ","), "}"));
  }
  if (!dnums.rhs_group_dimensions().empty()) {
    result.push_back(StrCat("rhs_group_dims={",
                            StrJoin(dnums.rhs_group_dimensions(), ","), "}"));
  }
  return StrJoin(result, ", ");
}

std::string SparsityConfigToString(const SparsityConfig& sparsity_config) {
  std::vector<std::string> result;
  if (sparsity_config.has_lhs()) {
    std::string sparsity_str =
        absl::StrCat(sparsity_config.lhs().num_non_zero(), "x",
                     sparsity_config.lhs().block_size());
    result.push_back(StrCat("lhs={sparsity=", sparsity_str,
                            " dimension=", sparsity_config.lhs().dimension(),
                            " stride=", sparsity_config.lhs().stride(),
                            " idx=", sparsity_config.lhs().idx(), "}"));
  }
  if (sparsity_config.has_rhs()) {
    std::string sparsity_str =
        absl::StrCat(sparsity_config.rhs().num_non_zero(), "x",
                     sparsity_config.rhs().block_size());
    result.push_back(StrCat("rhs={sparsity=", sparsity_str,
                            " dimension=", sparsity_config.rhs().dimension(),
                            " stride=", sparsity_config.rhs().stride(),
                            " idx=", sparsity_config.rhs().idx(), "}"));
  }
  return StrJoin(result, " ");
}

std::string BlockScalingConfigToString(
    const BlockScalingConfig& block_scaling_config) {
  StringPrinter printer;
  PrintBlockScalingConfig(&printer, block_scaling_config,
                          /*called_computations=*/{},
                          HloPrintOptions::Canonical());
  return std::move(printer).ToString();
}

void PrintBlockScalingConfig(
    Printer* absl_nonnull printer,
    const BlockScalingConfig& block_scaling_config,
    absl::Span<HloComputation* const> called_computations,
    const HloPrintOptions& options) {
  auto print_side =
      [&](absl::string_view side_name,
          const BlockScalingConfig::TensorBlockScalingConfig& side_config) {
        printer->Append(side_name);
        printer->Append("={");
        bool is_first_field = true;
        auto append_separator = [&]() {
          if (!is_first_field) {
            printer->Append(" ");
          }
          is_first_field = false;
        };
        if (side_config.has_scale_idx()) {
          append_separator();
          AppendCat(printer, "scale_idx=", side_config.scale_idx());
        }
        if (side_config.has_zero_idx()) {
          append_separator();
          AppendCat(printer, "zero_idx=", side_config.zero_idx());
        }
        if (!side_config.strides().empty()) {
          append_separator();
          AppendCat(printer, "strides=", StrJoin(side_config.strides(), "x"));
        }
        if (!side_config.steps().empty()) {
          append_separator();
          AppendCat(printer, "steps=", StrJoin(side_config.steps(), "x"));
        }
        if (!side_config.block_sizes().empty()) {
          append_separator();
          AppendCat(printer,
                    "block_sizes=", StrJoin(side_config.block_sizes(), "x"));
        }
        if (!side_config.scale_subdimensions().empty()) {
          append_separator();
          AppendCat(
              printer, "scale_subdimensions={",
              StrJoin(side_config.scale_subdimensions(), ",",
                      [](std::string* out,
                         const BlockScalingConfig::ScaleSubdimensions& s) {
                        StrAppend(out, "{", StrJoin(s.dimensions(), ","), "}");
                      }),
              "}");
        }
        if (side_config.has_quantization_config()) {
          const BlockScalingConfig::BlockQuantizationConfig& quant_config =
              side_config.quantization_config();
          append_separator();
          printer->Append("quantization_config={");
          bool is_first_quant_field = true;
          auto append_quant_separator = [&]() {
            if (!is_first_quant_field) {
              printer->Append(" ");
            }
            is_first_quant_field = false;
          };
          if (quant_config.scales_type() != PRIMITIVE_TYPE_INVALID) {
            append_quant_separator();
            AppendCat(printer, "scales_type=",
                      primitive_util::LowercasePrimitiveTypeName(
                          quant_config.scales_type()));
          }
          if (quant_config.values_type() != PRIMITIVE_TYPE_INVALID) {
            append_quant_separator();
            AppendCat(printer, "values_type=",
                      primitive_util::LowercasePrimitiveTypeName(
                          quant_config.values_type()));
          }
          if (quant_config.has_computation_idx() &&
              options.print_subcomputation_mode() !=
                  HloPrintOptions::PrintSubcomputationMode::kOff) {
            const int32_t computation_idx = quant_config.computation_idx();
            if (options.print_subcomputation_mode() ==
                    HloPrintOptions::PrintSubcomputationMode::kNameOnly &&
                computation_idx >= 0 &&
                computation_idx <
                    static_cast<int32_t>(called_computations.size())) {
              append_quant_separator();
              printer->Append("scale_fn=");
              PrintNameInternal(printer,
                                called_computations[computation_idx]->name(),
                                options);
            } else {
              append_quant_separator();
              AppendCat(printer, "computation_idx=", computation_idx);
            }
          }
          printer->Append("}");
        }
        printer->Append("}");
      };
  bool is_first_side = true;
  if (block_scaling_config.has_lhs()) {
    print_side("lhs", block_scaling_config.lhs());
    is_first_side = false;
  }
  if (block_scaling_config.has_rhs()) {
    if (!is_first_side) {
      printer->Append(" ");
    }
    print_side("rhs", block_scaling_config.rhs());
  }
}

std::string ConvolutionDimensionNumbersToString(
    const ConvolutionDimensionNumbers& dnums) {
  auto len_required = [](int64_t a, int64_t b, absl::Span<const int64_t> cs) {
    return std::max({a, b, cs.empty() ? 0 : *absl::c_max_element(cs)}) + 1;
  };

  // lhs_dims[i] is the symbol of the logical dimension i for the lhs
  // operand. E.g. if batch has dimension number 2, then lhs_dims[2] == "b".
  std::vector<std::string> lhs_dims(
      len_required(dnums.input_batch_dimension(),
                   dnums.input_feature_dimension(),
                   dnums.input_spatial_dimensions()),
      "?");
  lhs_dims[dnums.input_batch_dimension()] = 'b';
  lhs_dims[dnums.input_feature_dimension()] = 'f';
  for (int64_t i = 0; i < dnums.input_spatial_dimensions().size(); ++i) {
    lhs_dims[dnums.input_spatial_dimensions(i)] = StrCat(i);
  }

  std::vector<std::string> rhs_dims(
      len_required(dnums.kernel_input_feature_dimension(),
                   dnums.kernel_output_feature_dimension(),
                   dnums.kernel_spatial_dimensions()),
      "?");
  rhs_dims[dnums.kernel_input_feature_dimension()] = "i";
  rhs_dims[dnums.kernel_output_feature_dimension()] = "o";
  for (int64_t i = 0; i < dnums.kernel_spatial_dimensions().size(); ++i) {
    rhs_dims[dnums.kernel_spatial_dimensions(i)] = StrCat(i);
  }

  std::vector<std::string> output_dims(
      len_required(dnums.output_batch_dimension(),
                   dnums.output_feature_dimension(),
                   dnums.output_spatial_dimensions()),
      "?");
  output_dims[dnums.output_batch_dimension()] = 'b';
  output_dims[dnums.output_feature_dimension()] = 'f';
  for (int64_t i = 0; i < dnums.output_spatial_dimensions().size(); ++i) {
    output_dims[dnums.output_spatial_dimensions(i)] = StrCat(i);
  }

  return StrCat(StrJoin(lhs_dims, ""), "_", StrJoin(rhs_dims, ""), "->",
                StrJoin(output_dims, ""));
}

namespace {

// Converts a string to a protobuf enum value.
template <typename T, typename F>
absl::StatusOr<T> StringToEnum(absl::string_view value_name, F enum_to_string,
                               const char* type_name) {
  static const absl::NoDestructor<absl::flat_hash_map<std::string, T>> map(
      [enum_to_string] {
        absl::flat_hash_map<std::string, T> map;
        const tsl::protobuf::EnumDescriptor* enum_descriptor =
            tsl::protobuf::GetEnumDescriptor<T>();
        for (int i = 0; i < enum_descriptor->value_count(); ++i) {
          T value = static_cast<T>(enum_descriptor->value(i)->number());
          map[enum_to_string(value)] = value;
        }
        return map;
      }());
  auto found = map->find(absl::AsciiStrToLower(value_name));
  if (found == map->end()) {
    return InvalidArgument("Unknown %s", type_name);
  }
  return found->second;
}

}  // namespace

absl::StatusOr<RandomAlgorithm> StringToRandomAlgorithm(
    absl::string_view name) {
  return StringToEnum<RandomAlgorithm>(name, RandomAlgorithmToString,
                                       "algorithm");
}

absl::StatusOr<RandomDistribution> StringToRandomDistribution(
    absl::string_view name) {
  return StringToEnum<RandomDistribution>(name, RandomDistributionToString,
                                          "distribution");
}

absl::StatusOr<PrecisionConfig::Precision> StringToPrecision(
    absl::string_view name) {
  return StringToEnum<PrecisionConfig::Precision>(name, PrecisionToString,
                                                  "precision");
}

absl::StatusOr<ShuffleMode::ModeCase> StringToShuffleMode(
    absl::string_view mode) {
  if (mode == "rotate") {
    return ShuffleMode::ModeCase::kRotate;
  }
  return InvalidArgument("Unknown shuffle mode: %s", mode);
  // return StringToEnum<ShuffleMode::ModeCase>(mode, ShuffleModeToString,
  //                                            "shuffle mode");
}

absl::StatusOr<ResultAccuracy::Mode> StringToResultAccuracy(
    absl::string_view name) {
  return StringToEnum<ResultAccuracy::Mode>(name, ResultAccuracyToString,
                                            "accuracy mode");
}

absl::StatusOr<PrecisionConfig::Algorithm> StringToAlgorithm(
    absl::string_view name) {
  return StringToEnum<PrecisionConfig::Algorithm>(name, AlgorithmToString,
                                                  "algorithm");
}

absl::StatusOr<CustomCallSchedule> StringToCustomCallSchedule(
    absl::string_view name) {
  return StringToEnum<CustomCallSchedule>(name, CustomCallScheduleToString,
                                          "schedule");
}

absl::StatusOr<CustomCallApiVersion> StringToCustomCallApiVersion(
    absl::string_view name) {
  return StringToEnum<CustomCallApiVersion>(name, CustomCallApiVersionToString,
                                            "API version");
}

std::ostream& operator<<(std::ostream& os, HloInstruction::FusionKind kind) {
  return os << ToString(kind);
}

bool HloPtrComparator::operator()(const HloInstruction* const& lhs,
                                  const HloInstruction* const& rhs) const {
  if (rhs == nullptr) {
    // Nothing compares less than nullptr.
    return false;
  }
  if (lhs == nullptr) {
    return true;
  }
  const HloModule* lhs_module = lhs->GetModule();
  const HloModule* rhs_module = rhs->GetModule();
  CHECK((lhs_module == nullptr && rhs_module == nullptr) ||
        (lhs_module != nullptr && rhs_module != nullptr));
  if (lhs_module != nullptr &&
      lhs_module->unique_id() != rhs_module->unique_id()) {
    return lhs_module->unique_id() < rhs_module->unique_id();
  }
  return lhs->unique_id() < rhs->unique_id();
}

bool HloPtrComparatorInternal::operator()(
    const HloInstruction* const& lhs, const HloInstruction* const& rhs) const {
  // Nothing compares less than nullptr.
  if (rhs == nullptr) {
    return false;
  }
  if (lhs == nullptr) {
    return true;
  }
  CHECK(lhs->GetModule() == rhs->GetModule())
      << "Instructions are not in the same module or both outside a module.";
  return lhs->local_id() < rhs->local_id();
}

bool HloInstruction::SupportsPrecisionConfig() const {
  switch (opcode_) {
    case HloOpcode::kConvolution:
    case HloOpcode::kDot:
    case HloOpcode::kDotGeneral:
    // In practice, the precision config value makes no sense for `scaled_dot`
    // because it cannot produce anything better than default.
    case HloOpcode::kScaledDot:
    case HloOpcode::kRaggedDot:
    case HloOpcode::kCustomCall:
      return true;
    default:
      return false;
  }
}

const PrecisionConfig& HloInstruction::precision_config() const {
  CHECK(SupportsPrecisionConfig());
  switch (opcode_) {
    case HloOpcode::kConvolution:
      return Cast<HloConvolutionInstruction>(this)->precision_config();
    case HloOpcode::kDot:
      return Cast<HloDotInstruction>(this)->precision_config();
    case HloOpcode::kDotGeneral:
      return Cast<HloDotGeneralInstruction>(this)->precision_config();
    case HloOpcode::kScaledDot:
      return Cast<HloScaledDotInstruction>(this)->precision_config();
    case HloOpcode::kRaggedDot:
      return Cast<HloRaggedDotInstruction>(this)->precision_config();
    case HloOpcode::kCustomCall:
      return Cast<HloCustomCallInstruction>(this)->precision_config();
    default:
      LOG(FATAL) << "Unimplemented method: " << opcode_;
  }
}

PrecisionConfig* HloInstruction::mutable_precision_config() {
  CHECK(SupportsPrecisionConfig());
  switch (opcode_) {
    case HloOpcode::kConvolution:
      return Cast<HloConvolutionInstruction>(this)->mutable_precision_config();
    case HloOpcode::kDot:
      return Cast<HloDotInstruction>(this)->mutable_precision_config();
    case HloOpcode::kDotGeneral:
      return Cast<HloDotGeneralInstruction>(this)->mutable_precision_config();
    case HloOpcode::kScaledDot:
      return Cast<HloScaledDotInstruction>(this)->mutable_precision_config();
    case HloOpcode::kRaggedDot:
      return Cast<HloRaggedDotInstruction>(this)->mutable_precision_config();
    case HloOpcode::kCustomCall:
      return Cast<HloCustomCallInstruction>(this)->mutable_precision_config();
    default:
      LOG(FATAL) << "Unimplemented method: " << opcode_;
  }
}

HloModule* HloInstruction::GetModule() const {
  if (parent_ != nullptr) {
    return parent_->parent();
  }
  return nullptr;
}

Shape* HloInstruction::mutable_shape() {
  DCHECK(shape_ != nullptr) << "Instruction shape must be set";
  if (shape_is_canonicalized_) {
    shape_ = std::make_shared<Shape>(*shape_);
    shape_is_canonicalized_ = false;
  }
  return &*shape_;
}

void HloInstruction::set_sharding(HloSharding sharding) {
  set_sharding(std::make_shared<HloSharding>(std::move(sharding)));
}

void HloInstruction::set_sharding(std::shared_ptr<const HloSharding> sharding) {
  sharding_ = std::move(sharding);
}

void HloInstruction::SetAndSanitizeName(absl::string_view name) {
  name_ = NameUniquer::GetSanitizedName(name);
}

void HloInstruction::clear_backend_config() {
  backend_config_ = std::make_shared<BackendConfigWrapper>();
}

absl::Status HloInstruction::set_backend_config(
    const tsl::protobuf::Message& proto) {
  backend_config_ = std::make_shared<BackendConfigWrapper>(proto);
  return absl::OkStatus();
}

void HloInstruction::set_raw_backend_config_string(std::string config_str) {
  backend_config_ =
      std::make_shared<BackendConfigWrapper>(std::move(config_str));
}

const FrontendAttributes& HloInstruction::frontend_attributes() const {
  return rare()->frontend_attributes;
}

bool HloInstruction::has_frontend_attributes() const {
  return has_rare() && !rare()->frontend_attributes.map().empty();
}

bool HloInstruction::has_frontend_attribute(absl::string_view key) const {
  if (!has_frontend_attributes()) {
    return false;
  }
  return frontend_attributes().map().contains(key);
}

bool HloInstruction::has_any_frontend_attribute(
    absl::Span<const absl::string_view> keys) const {
  if (!has_frontend_attributes()) {
    return false;
  }
  const auto& map = frontend_attributes().map();
  return absl::c_any_of(
      keys, [&map](absl::string_view key) { return map.contains(key); });
}

std::optional<std::string> HloInstruction::get_frontend_attribute(
    absl::string_view key) const {
  if (!has_frontend_attributes()) {
    return std::nullopt;
  }
  const auto& map = frontend_attributes().map();
  auto it = map.find(key);
  if (it == map.end()) {
    return std::nullopt;
  }
  return it->second;
}

void HloInstruction::set_frontend_attributes(
    FrontendAttributes frontend_attributes) {
  if (!has_rare() && frontend_attributes.map().empty()) {
    return;
  }
  mutable_rare()->frontend_attributes = std::move(frontend_attributes);
}

void HloInstruction::set_frontend_attribute(absl::string_view key,
                                            absl::string_view value) {
  (*mutable_rare()->frontend_attributes.mutable_map())[key] = value;
}

size_t HloInstruction::add_frontend_attributes(
    FrontendAttributes frontend_attributes) {
  if (frontend_attributes.map().empty()) {
    return 0;
  }
  auto* map = mutable_rare()->frontend_attributes.mutable_map();
  const size_t size_before = map->size();
  map->insert(frontend_attributes.map().begin(),
              frontend_attributes.map().end());
  return map->size() - size_before;
}

bool HloInstruction::add_frontend_attribute(absl::string_view key,
                                            absl::string_view value) {
  auto it = mutable_rare()->frontend_attributes.mutable_map()->insert(
      {std::string(key), std::string(value)});
  return it.second;
}

bool HloInstruction::erase_frontend_attribute(absl::string_view key) {
  if (!has_frontend_attributes()) {
    return false;
  }
  return mutable_rare()->frontend_attributes.mutable_map()->erase(key) > 0;
}

void HloInstruction::set_metadata(const OpMetadata& metadata) {
  if (&metadata == kEmptyMetadata) {
    metadata_.reset();
  } else {
    mutable_metadata() = metadata;
  }
}

OpMetadata& HloInstruction::mutable_metadata() {
  if (metadata_ == nullptr) {
    metadata_ = std::make_unique<OpMetadata>();
  }
  return *metadata_;
}

HloInstruction::Rare* HloInstruction::mutable_rare() {
  if (rare_ == nullptr) {
    rare_ = std::make_unique<Rare>();
  }
  return rare_.get();
}

void HloInstruction::UniquifyName(NameUniquer* name_uniquer) {
  name_ = name_uniquer->GetUniqueName(name_);
}

void HloInstruction::UniquifyName(HloModule* module) {
  UniquifyName(&module->instruction_name_uniquer());
}

int64_t HloInstruction::unique_id() const {
  CHECK(parent_ != nullptr)
      << "Instruction " << name()
      << " must have a parent in order to have a unique ID.";
  // The parent's unique ID is stored in the most significant 32 bits of the
  // unique ID.
  return CalculateUniqueId(parent_->unique_id(), local_id_);
}

int64_t HloInstruction::CalculateUniqueId(int32_t computation_unique_id,
                                          int32_t instruction_local_id) {
  return ((static_cast<int64_t>(computation_unique_id) << 32) |
          static_cast<int64_t>(instruction_local_id));
}

void HloInstruction::SortInstructionUsersAndControlLists(
    const MappedPtrContainerSorter<HloInstruction>::MapPtrFn& map_fn,
    const HloInstruction& sorted_instruction) {
  using Sorter = MappedPtrContainerSorter<HloInstruction>;
  users_.SortInstructionUsers(map_fn, sorted_instruction.users_);

  absl::Status status;
  if (has_rare()) {
    status = Sorter::Sort(map_fn, Sorter::IndexAfterMappedElementsFn(),
                          sorted_instruction.control_predecessors(),
                          mutable_rare()->control_predecessors);
  }
  if (!status.ok()) {
    LOG(ERROR) << "Failed to sort instruction control predecessors for "
               << name() << "; " << status;
  }
  if (has_rare()) {
    status = Sorter::Sort(map_fn, Sorter::IndexAfterMappedElementsFn(),
                          sorted_instruction.control_successors(),
                          mutable_rare()->control_successors);
  }
  if (!status.ok()) {
    LOG(ERROR) << "Failed to sort instruction control successors for " << name()
               << "; " << status;
  }
}

// TODO(b/80131774): Remove these temporary methods after transition.
int64_t HloInstruction::feature_index() const {
  return Cast<HloBatchNormInstruction>(this)->feature_index();
}

float HloInstruction::epsilon() const {
  return Cast<HloBatchNormInstruction>(this)->epsilon();
}

FftType HloInstruction::fft_type() const {
  return Cast<HloFftInstruction>(this)->fft_type();
}

const std::vector<int64_t>& HloInstruction::fft_length() const {
  return Cast<HloFftInstruction>(this)->fft_length();
}

int64_t HloInstruction::concatenate_dimension() const {
  return Cast<HloConcatenateInstruction>(this)->concatenate_dimension();
}

int64_t HloInstruction::dimension() const {
  if (auto* set_size = DynCast<HloSetDimensionSizeInstruction>(this)) {
    return set_size->dimension();
  }
  return Cast<HloGetDimensionSizeInstruction>(this)->dimension();
}

int64_t HloInstruction::inferred_dimension() const {
  return Cast<HloReshapeInstruction>(this)->inferred_dimension();
}

int64_t HloInstruction::slice_starts(int64_t dimension) const {
  return Cast<HloSliceInstruction>(this)->slice_starts(dimension);
}

const std::vector<int64_t>& HloInstruction::slice_starts() const {
  return Cast<HloSliceInstruction>(this)->slice_starts();
}

std::vector<int64_t>* HloInstruction::mutable_slice_starts() {
  return Cast<HloSliceInstruction>(this)->mutable_slice_starts();
}

int64_t HloInstruction::slice_limits(int64_t dimension) const {
  return Cast<HloSliceInstruction>(this)->slice_limits(dimension);
}

const std::vector<int64_t>& HloInstruction::slice_limits() const {
  return Cast<HloSliceInstruction>(this)->slice_limits();
}

std::vector<int64_t>* HloInstruction::mutable_slice_limits() {
  return Cast<HloSliceInstruction>(this)->mutable_slice_limits();
}

int64_t HloInstruction::slice_strides(int64_t dimension) const {
  return Cast<HloSliceInstruction>(this)->slice_strides(dimension);
}

const std::vector<int64_t>& HloInstruction::slice_strides() const {
  return Cast<HloSliceInstruction>(this)->slice_strides();
}

std::vector<int64_t>* HloInstruction::mutable_slice_strides() {
  return Cast<HloSliceInstruction>(this)->mutable_slice_strides();
}

const Literal& HloInstruction::literal() const {
  return Cast<HloConstantInstruction>(this)->literal();
}

bool HloInstruction::IsConstant() const {
  return DynCast<HloConstantInstruction>(this) != nullptr;
}

void HloInstruction::RelayoutConstant(const Layout& new_layout,
                                      const ShapeIndex& shape_index) {
  Cast<HloConstantInstruction>(this)->RelayoutConstant(new_layout, shape_index);
}

// Delegates to HloCallableInstruction::AppendInstructionIntoCalledComputation.
HloInstruction* HloInstruction::AppendInstructionIntoCalledComputation(
    HloInstruction* instruction_to_append, bool add_output) {
  return Cast<HloCallableInstruction>(this)
      ->AppendInstructionIntoCalledComputation(instruction_to_append,
                                               add_output);
}

HloInstruction* HloInstruction::AddFusionOperand(HloInstruction* new_operand) {
  return Cast<HloFusionInstruction>(this)->AddFusionOperand(new_operand);
}

// Delegates to HloFusionInstruction::MergeFusionInstruction.
void HloInstruction::MergeFusionInstruction(
    HloInstruction* instruction_to_merge, bool remove_computation) {
  return Cast<HloFusionInstruction>(this)->MergeFusionInstruction(
      Cast<HloFusionInstruction>(instruction_to_merge), remove_computation);
}

// Delegates to HloFusionInstruction::MergeFusionInstructionIntoMultiOutput.
void HloInstruction::MergeFusionInstructionIntoMultiOutput(
    HloInstruction* instruction_to_merge, bool remove_computation) {
  return Cast<HloFusionInstruction>(this)
      ->MergeFusionInstructionIntoMultiOutput(
          Cast<HloFusionInstruction>(instruction_to_merge), remove_computation);
}

HloInstruction* HloInstruction::FuseInstruction(
    HloInstruction* instruction_to_fuse) {
  return Cast<HloFusionInstruction>(this)->FuseInstruction(instruction_to_fuse);
}

HloInstruction* HloInstruction::FuseInstructionIntoMultiOutput(
    HloInstruction* instruction_to_fuse) {
  return Cast<HloFusionInstruction>(this)->FuseInstructionIntoMultiOutput(
      instruction_to_fuse);
}

HloComputation* HloInstruction::fused_instructions_computation() const {
  return Cast<HloFusionInstruction>(this)->fused_instructions_computation();
}

HloInstruction* HloInstruction::fused_expression_root() const {
  return Cast<HloFusionInstruction>(this)->fused_expression_root();
}

tsl::gtl::iterator_range<HloInstructionUnwrappingConstIterator>
HloInstruction::fused_instructions() const {
  return Cast<HloFusionInstruction>(this)->fused_instructions();
}

tsl::gtl::iterator_range<HloInstructionUnwrappingIterator>
HloInstruction::fused_instructions() {
  return Cast<HloFusionInstruction>(this)->fused_instructions();
}

int64_t HloInstruction::fused_instruction_count() const {
  return Cast<HloFusionInstruction>(this)->fused_instruction_count();
}

HloInstruction* HloInstruction::fused_parameter(
    int64_t parameter_number) const {
  return Cast<HloFusionInstruction>(this)->fused_parameter(parameter_number);
}

const HloInstruction::InstructionVector& HloInstruction::fused_parameters()
    const {
  return Cast<HloFusionInstruction>(this)->fused_parameters();
}

bool HloInstruction::IsMultiOutputFusion() const {
  const HloFusionInstruction* fusion = DynCast<HloFusionInstruction>(this);
  return fusion != nullptr && fusion->IsMultiOutputFusion();
}

HloInstruction::FusionKind HloInstruction::fusion_kind() const {
  return Cast<HloFusionInstruction>(this)->fusion_kind();
}

void HloInstruction::set_fusion_kind(FusionKind kind) {
  return Cast<HloFusionInstruction>(this)->set_fusion_kind(kind);
}

RandomDistribution HloInstruction::random_distribution() const {
  return Cast<HloRngInstruction>(this)->random_distribution();
}

int64_t HloInstruction::parameter_number() const {
  return Cast<HloParameterInstruction>(this)->parameter_number();
}

void HloInstruction::set_parameter_replicated_at_leaf_buffers(
    absl::Span<const bool> parameter_replicated_at_leaf_buffers) {
  return Cast<HloParameterInstruction>(this)
      ->set_parameter_replicated_at_leaf_buffers(
          parameter_replicated_at_leaf_buffers);
}

void HloInstruction::set_parameter_replicated_at_leaf_buffers(
    const std::vector<bool>& parameter_replicated_at_leaf_buffers) {
  return Cast<HloParameterInstruction>(this)
      ->set_parameter_replicated_at_leaf_buffers(
          parameter_replicated_at_leaf_buffers);
}

const std::optional<std::vector<bool>>&
HloInstruction::parameter_replicated_at_leaf_buffers() const {
  return Cast<HloParameterInstruction>(this)
      ->parameter_replicated_at_leaf_buffers();
}

int64_t HloInstruction::tuple_index() const {
  return Cast<HloGetTupleElementInstruction>(this)->tuple_index();
}

void HloInstruction::set_tuple_index(int64_t new_tuple_index) {
  return Cast<HloGetTupleElementInstruction>(this)->set_tuple_index(
      new_tuple_index);
}

int32_t HloInstruction::exponent_bits() const {
  return Cast<HloReducePrecisionInstruction>(this)->exponent_bits();
}

int32_t HloInstruction::mantissa_bits() const {
  return Cast<HloReducePrecisionInstruction>(this)->mantissa_bits();
}

std::string HloInstruction::infeed_config() const {
  return Cast<HloInfeedInstruction>(this)->infeed_config();
}

void HloInstruction::set_infeed_config(absl::string_view config) {
  return Cast<HloInfeedInstruction>(this)->set_infeed_config(
      std::string(config));
}

const Shape& HloInstruction::outfeed_shape() const {
  return Cast<HloOutfeedInstruction>(this)->outfeed_shape();
}

Shape* HloInstruction::mutable_outfeed_shape() {
  return Cast<HloOutfeedInstruction>(this)->mutable_outfeed_shape();
}

const std::string& HloInstruction::outfeed_config() const {
  return Cast<HloOutfeedInstruction>(this)->outfeed_config();
}

void HloInstruction::set_outfeed_config(absl::string_view config) {
  return Cast<HloOutfeedInstruction>(this)->set_outfeed_config(
      std::string(config));
}

const std::vector<ReplicaGroup>& HloInstruction::replica_groups() const {
  return Cast<HloCollectiveInstruction>(this)->replica_groups();
}

const std::shared_ptr<CollectiveDeviceListBase>& HloInstruction::device_list()
    const {
  return Cast<HloCollectiveInstruction>(this)->device_list();
}

bool HloInstruction::has_replica_groups() const {
  return device_list()->num_replica_groups() > 0;
}

const std::vector<std::pair<int64_t, int64_t>>&
HloInstruction::source_target_pairs() const {
  return Cast<HloCollectivePermuteInstruction>(this)->source_target_pairs();
}

std::optional<int64_t> HloInstruction::channel_id() const {
  return Cast<HloChannelInstruction>(this)->channel_id();
}

void HloInstruction::set_channel_id(const std::optional<int64_t>& channel_id) {
  return Cast<HloChannelInstruction>(this)->set_channel_id(channel_id);
}

const ConvolutionDimensionNumbers&
HloInstruction::convolution_dimension_numbers() const {
  if (auto* convolution = DynCast<HloConvolutionInstruction>(this)) {
    return convolution->convolution_dimension_numbers();
  }
  if (auto* custom_call = DynCast<HloCustomCallInstruction>(this)) {
    return custom_call->convolution_dimension_numbers();
  }
  LOG(FATAL) << "Unimplemented method.";
}

void HloInstruction::set_convolution_dimension_numbers(
    const ConvolutionDimensionNumbers& dnums) {
  if (auto* convolution = DynCast<HloConvolutionInstruction>(this)) {
    convolution->set_convolution_dimension_numbers(dnums);
  } else if (auto* custom_call = DynCast<HloCustomCallInstruction>(this)) {
    custom_call->set_convolution_dimension_numbers(dnums);
  } else {
    LOG(FATAL) << "Unimplemented method.";
  }
}

int64_t HloInstruction::feature_group_count() const {
  if (auto* convolution = DynCast<HloConvolutionInstruction>(this)) {
    return convolution->feature_group_count();
  }
  return Cast<HloCustomCallInstruction>(this)->feature_group_count();
}

void HloInstruction::set_feature_group_count(int64_t feature_group_count) {
  if (auto* convolution = DynCast<HloConvolutionInstruction>(this)) {
    return convolution->set_feature_group_count(feature_group_count);
  }
  Cast<HloCustomCallInstruction>(this)->set_feature_group_count(
      feature_group_count);
}

int64_t HloInstruction::batch_group_count() const {
  if (auto* convolution = DynCast<HloConvolutionInstruction>(this)) {
    return convolution->batch_group_count();
  }
  return Cast<HloCustomCallInstruction>(this)->batch_group_count();
}

void HloInstruction::set_batch_group_count(int64_t batch_group_count) {
  if (auto* convolution = DynCast<HloConvolutionInstruction>(this)) {
    return convolution->set_batch_group_count(batch_group_count);
  }
  Cast<HloCustomCallInstruction>(this)->set_batch_group_count(
      batch_group_count);
}

HloComputation* HloInstruction::select() const {
  return Cast<HloSelectAndScatterInstruction>(this)->select();
}

HloComputation* HloInstruction::scatter() const {
  return Cast<HloSelectAndScatterInstruction>(this)->scatter();
}

void HloInstruction::set_select(HloComputation* computation) {
  return Cast<HloSelectAndScatterInstruction>(this)->set_select(computation);
}

void HloInstruction::set_scatter(HloComputation* computation) {
  return Cast<HloSelectAndScatterInstruction>(this)->set_scatter(computation);
}

const std::string& HloInstruction::custom_call_target() const {
  return Cast<HloCustomCallInstruction>(this)->custom_call_target();
}
void HloInstruction::set_custom_call_target(absl::string_view target) {
  Cast<HloCustomCallInstruction>(this)->set_custom_call_target(target);
}

const PaddingConfig& HloInstruction::padding_config() const {
  return Cast<HloPadInstruction>(this)->padding_config();
}

PaddingType HloInstruction::padding_type() const {
  return Cast<HloCustomCallInstruction>(this)->padding_type();
}

PaddingConfig* HloInstruction::mutable_padding_config() {
  return Cast<HloPadInstruction>(this)->mutable_padding_config();
}

int64_t HloInstruction::slice_sizes(int64_t dimension) const {
  return Cast<HloDynamicSliceInstruction>(this)->slice_sizes(dimension);
}

const std::vector<int64_t>& HloInstruction::dynamic_slice_sizes() const {
  return Cast<HloDynamicSliceInstruction>(this)->dynamic_slice_sizes();
}

const std::vector<std::vector<int64_t>>&
HloInstruction::dynamic_slice_sizes_list() const {
  return Cast<HloCollectivePermuteInstruction>(this)
      ->dynamic_slice_sizes_list();
}

const GatherDimensionNumbers& HloInstruction::gather_dimension_numbers() const {
  return Cast<HloGatherInstruction>(this)->gather_dimension_numbers();
}

absl::Span<const int64_t> HloInstruction::gather_slice_sizes() const {
  return Cast<HloGatherInstruction>(this)->gather_slice_sizes();
}

const ScatterDimensionNumbers& HloInstruction::scatter_dimension_numbers()
    const {
  return Cast<HloScatterInstruction>(this)->scatter_dimension_numbers();
}

const DotDimensionNumbers& HloInstruction::dot_dimension_numbers() const {
  if (auto* scaled_dot = DynCast<HloScaledDotInstruction>(this)) {
    return scaled_dot->dot_dimension_numbers();
  }
  if (auto* dot_general = DynCast<HloDotGeneralInstruction>(this)) {
    return dot_general->dot_dimension_numbers();
  }
  return Cast<HloDotInstruction>(this)->dot_dimension_numbers();
}

const RaggedDotDimensionNumbers& HloInstruction::ragged_dot_dimension_numbers()
    const {
  return Cast<HloRaggedDotInstruction>(this)->ragged_dot_dimension_numbers();
}

const SparsityConfig& HloInstruction::sparsity_config() const {
  if (auto* d = DynCast<HloDotInstruction>(this)) {
    return d->sparsity_config();
  }
  if (auto* d = DynCast<HloDotGeneralInstruction>(this)) {
    return d->sparsity_config();
  }
  return Cast<HloConvolutionInstruction>(this)->sparsity_config();
}

void HloInstruction::set_sparsity_config(
    const SparsityConfig& sparsity_config) {
  if (auto* d = DynCast<HloDotInstruction>(this)) {
    return d->set_sparsity_config(sparsity_config);
  }
  if (auto* d = DynCast<HloDotGeneralInstruction>(this)) {
    return d->set_sparsity_config(sparsity_config);
  }
  Cast<HloConvolutionInstruction>(this)->set_sparsity_config(sparsity_config);
}

const BlockScalingConfig& HloInstruction::block_scaling_config() const {
  if (auto* d = DynCast<HloDotInstruction>(this)) {
    return d->block_scaling_config();
  }
  if (auto* d = DynCast<HloDotGeneralInstruction>(this)) {
    return d->block_scaling_config();
  }
  return Cast<HloConvolutionInstruction>(this)->block_scaling_config();
}

void HloInstruction::set_block_scaling_config(
    const BlockScalingConfig& block_scaling_config) {
  if (auto* d = DynCast<HloDotInstruction>(this)) {
    return d->set_block_scaling_config(block_scaling_config);
  }
  if (auto* d = DynCast<HloDotGeneralInstruction>(this)) {
    return d->set_block_scaling_config(block_scaling_config);
  }
  Cast<HloConvolutionInstruction>(this)->set_block_scaling_config(
      block_scaling_config);
}

HloInstruction* HloInstruction::async_chain_start() const {
  if (auto* async_inst = DynCast<HloAsyncInstruction>(this)) {
    return async_inst->async_chain_start();
  }
  return nullptr;
}

HloInstruction* HloInstruction::async_chain_next() const {
  if (auto* async_inst = DynCast<HloAsyncInstruction>(this)) {
    return async_inst->async_chain_next();
  }
  return nullptr;
}

HloInstruction* HloInstruction::async_chain_done() const {
  if (auto* async_inst = DynCast<HloAsyncInstruction>(this)) {
    return async_inst->async_chain_done();
  }
  return nullptr;
}

HloComputation* HloInstruction::async_wrapped_computation() const {
  if (auto* async_inst = DynCast<HloAsyncInstruction>(this)) {
    return async_inst->async_wrapped_computation();
  }
  return nullptr;
}

HloInstruction* HloInstruction::async_wrapped_instruction() const {
  if (auto* async_inst = DynCast<HloAsyncInstruction>(this)) {
    return async_inst->async_wrapped_instruction();
  }
  return nullptr;
}

HloOpcode HloInstruction::async_wrapped_opcode() const {
  if (auto* async_inst = DynCast<HloAsyncInstruction>(this)) {
    return async_inst->async_wrapped_opcode();
  }
  return opcode();
}

absl::string_view HloInstruction::async_execution_thread() const {
  if (auto* async_inst = DynCast<HloAsyncInstruction>(this)) {
    return async_inst->async_execution_thread();
  }
  return HloInstruction::kMainExecutionThread;
}

void HloInstruction::set_async_execution_thread(
    absl::string_view async_execution_thread) {
  if (auto* async_inst = DynCast<HloAsyncInstruction>(this)) {
    async_inst->set_async_execution_thread(async_execution_thread);
  }
}

void HloInstruction::set_called_computations_execution_thread(
    absl::string_view async_execution_thread) {
  Cast<HloCallableInstruction>(this)->RecursivelySetComputationsThreadName(
      async_execution_thread);
}

bool HloInstruction::IsAsyncStart() const {
  switch (opcode()) {
    case HloOpcode::kAsyncStart:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kCollectivePermuteStart: {
      return true;
    }
    default: {
      return false;
    }
  }
}

bool HloInstruction::IsAsyncDone() const {
  switch (opcode()) {
    case HloOpcode::kAsyncDone:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kCollectivePermuteDone: {
      return true;
    }
    default: {
      return false;
    }
  }
}

bool HloInstruction::IsAsyncProducer() const {
  return opcode() == HloOpcode::kAsyncUpdate || IsAsyncStart();
}

bool HloInstruction::IsAsyncConsumer() const {
  return opcode() == HloOpcode::kAsyncUpdate || IsAsyncDone();
}

std::optional<int> HloInstruction::cross_program_prefetch_index() const {
  return Cast<HloCopyStartInstruction>(this)->cross_program_prefetch_index();
}

ComparisonDirection HloInstruction::comparison_direction() const {
  return Cast<HloCompareInstruction>(this)->direction();
}

ComparisonOrder HloInstruction::comparison_order() const {
  return Cast<HloCompareInstruction>(this)->order();
}

const TriangularSolveOptions& HloInstruction::triangular_solve_options() const {
  return Cast<HloTriangularSolveInstruction>(this)->triangular_solve_options();
}

const CholeskyOptions& HloInstruction::cholesky_options() const {
  return Cast<HloCholeskyInstruction>(this)->cholesky_options();
}

const std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>>&
HloInstruction::output_operand_aliasing() const {
  const HloAliasible* aliasable = dynamic_cast<const HloAliasible*>(this);
  CHECK(aliasable != nullptr)
      << "Instruction does not support aliasing: " << ToShortString();
  return aliasable->output_to_operand_aliasing();
}

void HloInstruction::set_output_to_operand_aliasing(
    std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>>
        aliasing) {
  HloAliasible* aliasable = dynamic_cast<HloAliasible*>(this);
  CHECK(aliasable != nullptr)
      << "Instruction does not support aliasing: " << ToShortString();
  aliasable->set_output_to_operand_aliasing(std::move(aliasing));
}

std::shared_ptr<OriginalValue> HloInstruction::original_value() const {
  if (original_value_ != nullptr || opcode_ != HloOpcode::kGetTupleElement) {
    return original_value_;
  }
  const HloInstruction* tuple = operand(0);
  return tuple->opcode() == HloOpcode::kTuple
             ? tuple->operand(tuple_index())->original_value()
             : nullptr;
}

void HloInstruction::set_original_value(
    std::shared_ptr<OriginalValue> original_value) {
  original_value_ = std::move(original_value);
}

void HloInstruction::CopyOriginalValue(const HloInstruction* instruction,
                                       bool clone, bool issue_warning) {
  ::xla::CopyOriginalValue(/*src_instruction=*/instruction,
                           /*dest_instruction=*/this, clone, issue_warning);
}

std::vector<HloStackFrame> HloInstruction::GetStackTraceFromMetadata() const {
  std::vector<HloStackFrame> frames;
  const OpMetadata& metadata = this->metadata();
  if (metadata.stack_frame_id() == 0) {
    return frames;
  }

  const HloModule* hlo_module = GetModule();
  if (hlo_module == nullptr) {
    return frames;
  }

  StackFrameId frame_id = {metadata.stack_frame_id()};
  while (frame_id.valid()) {
    HloStackFrame frame = hlo_module->get_stack_frame(frame_id);
    if (frame.empty()) {
      break;
    }
    frame_id = frame.parent_frame_id;
    frames.push_back(std::move(frame));
  }
  return frames;
}

std::string HloInstruction::GetStackTraceStringFromMetadata(int indent) const {
  std::vector<std::string> frame_strings;
  std::string indentation(indent, ' ');
  for (const auto& frame : GetStackTraceFromMetadata()) {
    frame_strings.push_back(absl::StrCat(indentation, frame));
  }

  const OpMetadata& metadata = this->metadata();
  if (frame_strings.empty() && !metadata.source_file().empty() &&
      metadata.source_line() != 0) {
    frame_strings.push_back(absl::StrCat(indentation, metadata.source_file(),
                                         ":", metadata.source_line()));
  }

  if (frame_strings.empty()) {
    return absl::StrCat(indentation, "<no source information>");
  }

  return absl::StrJoin(frame_strings, "\n");
}

}  // namespace xla
