/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/tools/hlo_extractor.h"

#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/tsl/platform/errors.h"

#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/compilation_environments.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

// Visitor that build a new HLO module with an given root HLO instruction. Only
// HLOs that are reachable from the new root instruction are included in the new
// module.
//
// The constructor allows specifying a set of boundary HLOs to prune the HLO
// graph. HLOs at the boundary are replaced with parameters. Can be nullptr
// which means no boundary.
//
// This visitor keeps a map `old_computations_to_builders_` that maps the
// original computations to computation builders. When visiting a root
// instruction of a computation, we know that all the instructions in that
// computation have been visited and will not be visited again (since visitor is
// post-order DFS that tracks the visited instructions), so we build the
// computation and and put it in the `clone_context_`. When we visit the users
// of this computation (in the original HLO module), it would be replaced with
// the newly-built computation (in the extracted HLO module).
class ExtractionVisitor : public ConstDfsHloVisitorWithDefault {
 public:
  ExtractionVisitor(const HloInstruction* root_instruction,
                    absl::flat_hash_set<const HloInstruction*>* boundary,
                    ExtractSelector extract_selector,
                    ReplaceTypeSelector replace_type_selector,
                    bool inherit_hlo_module_config, bool inherit_schedule)
      : root_instruction_(root_instruction),
        old_module_(root_instruction->GetModule()),
        module_(inherit_hlo_module_config
                    ? std::make_unique<HloModule>(
                          "extracted",
                          root_instruction->GetModule()->shared_config(),
                          std::make_unique<CompilationEnvironments>(
                              old_module_->comp_envs()))
                    : std::make_unique<HloModule>(
                          "extracted", HloModuleConfig(),
                          std::make_unique<CompilationEnvironments>(
                              old_module_->comp_envs()))),
        clone_context_(module_.get()),
        boundary_(boundary),
        extract_selector_(extract_selector),
        replace_type_selector_(replace_type_selector),
        inherit_schedule_(inherit_schedule) {}

  absl::Status Run(bool cross_computation) {
    enum class VisitState { kVisiting, kVisited };
    absl::flat_hash_map<const HloInstruction*, VisitState> visit_state;
    std::vector<const HloInstruction*> dfs_stack;
    dfs_stack.push_back(root_instruction_);

    while (!dfs_stack.empty()) {
      const HloInstruction* current_node = dfs_stack.back();
      auto it = visit_state.find(current_node);
      if (it != visit_state.end()) {
        dfs_stack.pop_back();
        if (it->second == VisitState::kVisited) {
          continue;
        }
        CHECK_EQ(it->second, VisitState::kVisiting);
        it->second = VisitState::kVisited;
        ABSL_RETURN_IF_ERROR(current_node->Visit(this));
        continue;
      }

      visit_state.emplace(current_node, VisitState::kVisiting);
      if (ShouldReplace(current_node)) {
        continue;
      }

      const size_t old_dfs_stack_size = dfs_stack.size();
      auto push_child = [&](const HloInstruction* child) {
        if (!visit_state.contains(child)) {
          dfs_stack.push_back(child);
        }
      };
      for (const HloInstruction* child : current_node->operands()) {
        push_child(child);
      }
      if (cross_computation) {
        for (const HloComputation* called_computation :
             current_node->called_computations()) {
          push_child(called_computation->root_instruction());
        }
      }
      std::reverse(dfs_stack.begin() + old_dfs_stack_size, dfs_stack.end());
    }

    return FinishVisit(root_instruction_);
  }

  absl::Status HandleParameter(const HloInstruction* parameter) override {
    // Entry parameters need renumbering.
    return ReplaceWithParameter(parameter);
  }

  absl::Status DefaultAction(const HloInstruction* hlo) override {
    // Replace the following two types of instructions with parameters/constants
    // (1) the instructions at the boundary with (2) the instructions that are
    // not selected by the hlo_selector.
    if (ShouldReplace(hlo)) {
      if (replace_type_selector_ != nullptr) {
        switch (replace_type_selector_(hlo)) {
          case ReplaceType::kReplaceConst:
            return ReplaceWithConstant(hlo);
          case ReplaceType::kReplaceParam:
            CHECK(hlo->parent() == root_instruction_->parent())
                << "Replacing instructions at non-entry computation with "
                   "parameters is not supported.";
            return ReplaceWithParameter(hlo);
          case ReplaceType::kReplaceZeroBroadcast:
            return ReplaceWithConstantBroadcast(
                hlo, ReplaceType::kReplaceZeroBroadcast);
          case ReplaceType::kReplaceRandomBroadcast:
            return ReplaceWithConstantBroadcast(
                hlo, ReplaceType::kReplaceRandomBroadcast);
          default:
            QCHECK(false) << "Unsupported replacement type";
        }
      }

      return ReplaceWithParameter(hlo);
    }

    // Clone the visiting hlo and add it to computation builder.
    std::vector<HloInstruction*> new_operands;
    for (auto operand : hlo->operands()) {
      new_operands.push_back(clone_context_.GetInstruction(operand));
    }
    auto instruction =
        hlo->CloneWithNewOperands(hlo->shape(), new_operands, &clone_context_);

    HloComputation::Builder* builder = GetComputationBuilder(hlo->parent());
    builder->AddInstruction(std::move(instruction));

    // If the visiting `hlo` is the root instruction of a computation (except
    // for the root of the entry computation), we can build the new computation
    // now and put it in `clone_context_`. The entry computation would be built
    // in `FinishVisit()` when all the instructions are visited.
    if (hlo->IsRoot() && hlo != root_instruction_) {
      CHECK(clone_context_.FindComputation(hlo->parent()) == nullptr);
      auto new_computation = module_->AddEmbeddedComputation(builder->Build());
      clone_context_.MapComputation(hlo->parent(), new_computation);
    }

    return absl::OkStatus();
  }

  absl::Status FinishVisit(const HloInstruction* /*root*/) override {
    // Create the entry computation for the extracted module.
    auto new_entry_computation = module_->AddEntryComputation(
        GetComputationBuilder(root_instruction_->parent())->Build());
    clone_context_.MapComputation(root_instruction_->parent(),
                                  new_entry_computation);

    // Rename HLOs so that their name matches the original. By default,
    // HLOs get new unique names when adding a new entry computation to
    // a module.
    for (const auto& instruction_mapping :
         clone_context_.cloned_instructions()) {
      auto old_instruction = instruction_mapping.first;
      auto new_instruction = instruction_mapping.second;
      new_instruction->SetAndSanitizeName(old_instruction->name());
    }
    // For the extra created instructions (e.g., the ones created when replacing
    // with broadcasted zeros), we make sure they have unique names without
    // breaking the matches made at above code.
    for (HloInstruction* instruction : extra_created_instructions_) {
      module_->SetAndUniquifyInstrName(instruction, instruction->name());
    }

    // Preserve any existing schedule.
    if (inherit_schedule_) {
      if (!old_module_->has_schedule()) {
        return absl::InvalidArgumentError(
            "Cannot inherit schedule from module without a schedule.");
      }
      const HloSchedule& old_schedule = old_module_->schedule();
      HloSchedule new_schedule(module_.get());
      // If the extracted instruction was scheduled, schedule the entry
      // computation.
      if (old_schedule.is_computation_scheduled(root_instruction_->parent())) {
        new_schedule.set_sequence(
            module_->entry_computation(),
            module_->entry_computation()->MakeInstructionPostOrder());
      }
      // Schedule any called computations.
      for (const auto& [old_computation, new_computation] :
           clone_context_.cloned_computations()) {
        if (old_computation == root_instruction_->parent()) {
          continue;
        }
        if (old_schedule.is_computation_scheduled(old_computation)) {
          HloInstructionSequence new_sequence;
          for (const HloInstruction* old_instruction :
               old_schedule.sequence(old_computation).instructions()) {
            HloInstruction* new_instruction =
                clone_context_.FindInstruction(old_instruction);
            if (new_instruction != nullptr) {
              new_sequence.push_back(new_instruction);
            }
          }
          new_schedule.set_sequence(new_computation, new_sequence);
        }
      }
      if (!new_schedule.empty()) {
        ABSL_RETURN_IF_ERROR(module_->set_schedule(std::move(new_schedule)));
      }
    }

    return absl::OkStatus();
  }

  HloModule* module() { return module_.get(); }

  std::unique_ptr<HloModule> ConsumeModule() { return std::move(module_); }

 private:
  bool ShouldReplace(const HloInstruction* hlo) const {
    const bool in_root_async_chain =
        hlo->IsAsynchronous() && root_instruction_->IsAsynchronous() &&
        hlo->async_chain_start() == root_instruction_->async_chain_start();
    return !in_root_async_chain &&
           ((boundary_ != nullptr && boundary_->contains(hlo)) ||
            (extract_selector_ != nullptr && !extract_selector_(hlo)));
  }

  // Replace the `hlo` with Constant of the same shape.
  absl::Status ReplaceWithConstant(const HloInstruction* hlo) {
    absl::StatusOr<Literal> literal_status = MakeFakeLiteral(hlo->shape());
    CHECK_OK(literal_status.status());
    auto new_const =
        HloInstruction::CreateConstant(std::move(literal_status.value()));
    clone_context_.MapInstruction(hlo, new_const.get());
    HloComputation::Builder* builder = GetComputationBuilder(hlo->parent());
    builder->AddInstruction(std::move(new_const));
    return absl::OkStatus();
  }

  // Replace the `hlo` with Parameter of the same shape.
  absl::Status ReplaceWithParameter(const HloInstruction* hlo) {
    auto new_parameter = HloInstruction::CreateParameter(
        parameter_numbers_[hlo->parent()]++, hlo->shape(), hlo->name());
    clone_context_.MapInstruction(hlo, new_parameter.get());
    HloComputation::Builder* builder = GetComputationBuilder(hlo->parent());
    builder->AddInstruction(std::move(new_parameter));
    return absl::OkStatus();
  }

  // Helper to create constant instruction (that return a constant tensor) of
  // the given shape. If the shape is of tuple type, we recursively reuse/create
  // constant instruction for each of its sub-type. If it is not tuple type, we
  // just create a constant and broadcast it to the desired shape.
  // Currently the constant could be either a zero or a random number, depending
  // on `replace_type`.
  HloInstruction* ReplaceWithConstantBroadcastHelper(
      const Shape& shape, HloComputation::Builder* builder,
      ReplaceType replace_type) {
    if (shape.IsTuple()) {
      // If it is a tuple, recursively create a zero instruction.
      std::vector<HloInstruction*> tuple_operands;
      for (const auto& subshape : shape.tuple_shapes()) {
        tuple_operands.push_back(ReplaceWithConstantBroadcastHelper(
            subshape, builder, replace_type));
      }
      auto zero_tuple =
          builder->AddInstruction(HloInstruction::CreateTuple(tuple_operands));
      extra_created_instructions_.push_back(zero_tuple);
      return zero_tuple;
    } else {
      // If not a tuple, we need to create a zero constant of
      // `shape.element_type()`, and then broadcast it into the shape we want.

      // Create a constant of `shape.element_type()`. The constant could be
      // either a zero or a random number, depending on `replace_type`.
      Shape constant_shape = ShapeUtil::MakeShape(shape.element_type(), {});
      HloInstruction* constant_instruction;
      CHECK(replace_type == ReplaceType::kReplaceZeroBroadcast ||
            replace_type == ReplaceType::kReplaceRandomBroadcast);
      if (replace_type == ReplaceType::kReplaceZeroBroadcast) {
        constant_instruction =
            builder->AddInstruction(HloInstruction::CreateConstant(
                LiteralUtil::Zero(constant_shape.element_type())));
      } else {
        absl::StatusOr<Literal> literal_status =
            MakeFakeLiteral(constant_shape);
        CHECK_OK(literal_status.status());
        constant_instruction = builder->AddInstruction(
            HloInstruction::CreateConstant(std::move(literal_status.value())));
      }
      extra_created_instructions_.push_back(constant_instruction);

      // Broadcast `constant_instruction` to create an hlo of the desired
      // shape.
      auto broadcast_constant_instruction = builder->AddInstruction(
          HloInstruction::CreateBroadcast(shape, constant_instruction, {}));
      extra_created_instructions_.push_back(broadcast_constant_instruction);
      return broadcast_constant_instruction;
    }
  }

  // Replace with `hlo` with a broadcasted constant of the same shape. The
  // constant could be either a zero or a random number, depending on
  // `replace_type`.
  absl::Status ReplaceWithConstantBroadcast(const HloInstruction* hlo,
                                            ReplaceType replace_type) {
    CHECK(replace_type == ReplaceType::kReplaceZeroBroadcast ||
          replace_type == ReplaceType::kReplaceRandomBroadcast);
    HloComputation::Builder* builder = GetComputationBuilder(hlo->parent());
    HloInstruction* zero_broadcast =
        ReplaceWithConstantBroadcastHelper(hlo->shape(), builder, replace_type);
    clone_context_.MapInstruction(hlo, zero_broadcast);
    return absl::OkStatus();
  }

  HloComputation::Builder* GetComputationBuilder(
      const HloComputation* computation) {
    return (old_computations_to_builders_.try_emplace(
                computation,
                std::make_unique<HloComputation::Builder>(computation->name())))
        .first->second.get();
  }

  const HloInstruction* root_instruction_;
  HloModule* old_module_;
  std::unique_ptr<HloModule> module_;
  HloCloneContext clone_context_;
  // Map from the old (i.e., original) computations to the builders (that build
  // the new computations in the extracted module).
  absl::flat_hash_map<const HloComputation*,
                      std::unique_ptr<HloComputation::Builder>>
      old_computations_to_builders_;
  // Keep track of the number of parameters of each computation, as the counter
  // is necessary to create a valid Parameter op.
  absl::flat_hash_map<const HloComputation*, int> parameter_numbers_;
  absl::flat_hash_set<const HloInstruction*>* boundary_;
  ExtractSelector extract_selector_;
  ReplaceTypeSelector replace_type_selector_;
  std::vector<HloInstruction*> extra_created_instructions_;
  bool inherit_schedule_;
};

void ComputeBoundary(const HloInstruction* root, int64_t limit,
                     absl::flat_hash_set<const HloInstruction*>* boundary) {
  std::deque<const HloInstruction*> worklist;
  absl::flat_hash_map<const HloInstruction*, int64_t> visited;
  worklist.push_back(root);
  visited.emplace(root, 0);
  while (!worklist.empty()) {
    auto hlo = worklist.front();
    worklist.pop_front();
    int64_t hops = visited[hlo];
    if (hops > limit) {
      boundary->insert(hlo);
      continue;
    }
    for (const HloInstruction* operand : hlo->operands()) {
      if (visited.contains(operand)) {
        continue;
      }
      const bool in_same_async_chain =
          hlo->IsAsynchronous() && operand->IsAsynchronous() &&
          hlo->async_chain_start() == operand->async_chain_start();
      worklist.push_back(operand);
      visited.emplace(operand, in_same_async_chain ? hops : hops + 1);
    }
  }
}

absl::Status Inline(HloModule* module) {
  for (HloComputation* computation : module->computations()) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kFusion) {
        HloInstruction* new_instruction =
            computation->AddInstruction(HloInstruction::CreateCall(
                /*shape=*/instruction->shape(),
                /*operands=*/instruction->operands(),
                /*computation=*/
                instruction->fused_instructions_computation()));
        ABSL_RETURN_IF_ERROR(computation
                            ->ReplaceInstruction(
                                /*old_instruction=*/instruction,
                                /*new_instruction=*/new_instruction,
                                /*preserve_sharding=*/false,
                                /*relay_control_dependency=*/true,
                                /*remove_unused_operands=*/true)
                            .status());
      }
    }
  }
  ABSL_RETURN_IF_ERROR(CallInliner().Run(module).status());
  ABSL_RETURN_IF_ERROR(
      AlgebraicSimplifier(AlgebraicSimplifierOptions{}).Run(module).status());
  ABSL_RETURN_IF_ERROR(HloDCE(true).Run(module).status());
  return absl::OkStatus();
}

}  // namespace

std::unique_ptr<HloModule> ExtractModule(
    const HloInstruction* instruction, int64_t height,
    ExtractSelector extract_selector, ReplaceTypeSelector replace_type_selector,
    bool cross_computation, bool inline_calls_and_fusions, bool run_verifier,
    bool inherit_module_config, bool inherit_schedule) {
  QCHECK(height == -1 || !cross_computation)
      << "Boundary cannnot be calculated across the computations.";

  const HloInstruction* root = instruction;
  if (instruction->IsAsynchronous() &&
      instruction->async_chain_done() != nullptr) {
    root = instruction->async_chain_done();
  }

  absl::flat_hash_set<const HloInstruction*> boundary;
  if (height != -1) {
    ComputeBoundary(root, height, &boundary);
  }
  ExtractionVisitor visitor(root, &boundary, extract_selector,
                            replace_type_selector, inherit_module_config,
                            inherit_schedule);

  CHECK_OK(visitor.Run(cross_computation));
  std::unique_ptr<HloModule> extracted = visitor.ConsumeModule();

  // Inline called computations and fusions if the flag
  // `inline_calls_and_fusions` is true.
  if (inline_calls_and_fusions) {
    CHECK_OK(Inline(extracted.get()));

    // Inlining may leave unused parameter instructions in the entry
    // computation. Do another extraction pass to remove unused parameters in
    // the entry computation. This is done because HloComputation does not allow
    // removing parameters after the computation has been built.
    ExtractionVisitor cleanup_visitor(
        extracted->entry_computation()->root_instruction(),
        /*boundary=*/nullptr,
        /*extract_selector=*/nullptr,
        /*replace_type_selector=*/nullptr,
        /*inherit_hlo_module_config=*/inherit_module_config, inherit_schedule);
    CHECK_OK(cleanup_visitor.Run(/*cross_computation=*/false));
    extracted = cleanup_visitor.ConsumeModule();
  }

  if (run_verifier) {
    HloVerifier verifier(/*layout_sensitive=*/false,
                         /*allow_mixed_precision=*/true);
    CHECK_OK(verifier.Run(extracted.get()).status());
  }
  return extracted;
}

}  // namespace xla
