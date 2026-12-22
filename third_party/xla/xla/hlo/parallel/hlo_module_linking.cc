/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/hlo/parallel/hlo_module_linking.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <stack>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/parallel/hlo_linking_manifest.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/service/compilation_environments.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo_module_config.h"
#include "xla/xla_data.pb.h"

namespace xla::parallel {

namespace {
struct TraversalState {
  // The principal computation to link
  const HloComputation* absl_nonnull principal;
  // The original stub this principal replaces
  const HloComputation* absl_nonnull stub;
  // True if we started linking `computation`; callees pushed.
  bool entered = false;
};

// Helper class to encapsulate the state and logic of linking HLO computations.
class HloLinker {
 public:
  HloLinker(HloModule* absl_nonnull module,
            const HloLinkingManifest& linking_manifest,
            const HloComputation* absl_nonnull root_computation)
      : module_(module),
        linking_manifest_(linking_manifest),
        root_computation_(root_computation),
        clone_context_(module) {}

  absl::StatusOr<HloComputation*> Link() {
    // Slightly abusing `TraversalState` here to avoid adding more boilerplate.
    // Stub field should hold a stub, but here stub == root_computation.
    stack_.push({root_computation_, root_computation_, false});

    HloComputation* result = nullptr;

    while (!stack_.empty()) {
      TraversalState& current = stack_.top();

      if (SkipIfFinished(current)) {
        VLOG(6) << "Already linked: " << current.stub->name();
        stack_.pop();

      } else if (!current.entered) {
        VLOG(6) << "First visit to link: " << current.principal->name();
        ABSL_RETURN_IF_ERROR(HandleFirstVisit(current));

      } else {
        VLOG(6) << "Second visit to link: " << current.principal->name();
        HloComputation* linked_computation = HandleSecondVisit(current);
        if (current.principal == root_computation_) {
          result = linked_computation;
        }
        stack_.pop();
      }
    }

    CHECK(result != nullptr)
        << "Failed to produce a linked version of the root computation: "
        << root_computation_->name();
    return result;
  }

 private:
  // If the principal computation corresponding to state.stub has already been
  // linked, map state.stub to the existing linked computation and pops state
  // from stack_. Returns true if we popped, false otherwise.
  bool SkipIfFinished(const TraversalState& state) {
    if (auto it = finished_principals_.find(state.principal);
        it != finished_principals_.end()) {
      clone_context_.MapComputation(state.stub, it->second);
      return true;
    }
    return false;
  }

  // First time visiting `state.principal`: check for cycles, mark as entered,
  // and push dependencies to stack_.
  absl::Status HandleFirstVisit(TraversalState& state) {
    if (state.principal->parent() == module_ ||
        (state.stub != nullptr && state.stub->parent() == module_)) {
      return absl::InvalidArgumentError(
          "Linked principals and stubs must belong to a different module than "
          "target module.");
    }
    if (!being_linked_.insert(state.principal).second) {
      // Computation is currently being linked, which indicates we entered
      // but have not finished all children and exited, i.e. we came back
      // to it through its descendants forming a cycle.
      return absl::InternalError(absl::StrCat(
          "Discovered a cycle during linking, involving computation: ",
          state.principal->name()));
    }
    state.entered = true;

    PushDependencies(state.principal);
    return absl::OkStatus();
  }

  // Pushes dependencies of `principal` onto stack_ if they are stubs
  // that need to be linked (including stubs called inside non-stub
  // subcomputations such as non-split `kCall`, `kWhile`, `kConditional`, or
  // `kAsyncStart`).
  void PushDependencies(const HloComputation* principal) {
    VLOG(6) << "Processing callees:";
    absl::flat_hash_set<const HloComputation*> visited;
    std::vector<const HloComputation*> worklist = {principal};
    while (!worklist.empty()) {
      const HloComputation* current = worklist.back();
      worklist.pop_back();
      // Avoid rescanning shared non-stub subcomputations reachable via multiple
      // paths (e.g., diamonds).
      if (!visited.insert(current).second) {
        continue;
      }
      std::vector<const HloComputation*> to_visit;
      for (const HloInstruction* inst : current->MakeInstructionPostOrder()) {
        if (inst->opcode() == HloOpcode::kCall) {
          HloComputation* callee = inst->to_apply();
          // If callee is a stub it will be in the linking manifest.
          // Non-stub callees within the same source module are handled
          // automatically by CloneInContext.
          if (auto it = linking_manifest_.stub_links.find(callee);
              it != linking_manifest_.stub_links.end()) {
            // Only push if its principal hasn't been mapped yet.
            if (clone_context_.FindComputation(callee) == nullptr) {
              const HloComputation* callee_principal = it->second;
              stack_.push({callee_principal, callee, false});
            }
            continue;
          }
        }
        for (const HloComputation* subcomputation :
             inst->called_computations()) {
          to_visit.push_back(subcomputation);
        }
      }
      for (auto it = to_visit.rbegin(); it != to_visit.rend(); ++it) {
        worklist.push_back(*it);
      }
    }
  }

  // Second time visiting `state.principal`: all dependencies are linked.
  // Clone `state.principal` into module_, update context, and pop from stack_.
  HloComputation* HandleSecondVisit(TraversalState& state) {
    // We are missing const overload for DeepCloneComputations with non-null
    // context.
    HloComputation* mutable_principal = const_cast<HloComputation*>(  // NOLINT
        state.principal);  // This method is effectively const.

    HloComputation* linked_computation =
        module_->DeepCloneComputation(mutable_principal, &clone_context_);
    // TODO: b/429370488 - Add original names to `HloLinkingManifest`.
    // Nested computations are cloned under their original names, which can
    // already take any name we pick, so let the uniquer number them.
    module_->SetAndUniquifyComputationName(linked_computation, "linked");
    VLOG(6) << "Processed: " << linked_computation->ToString() << " unique_id("
            << linked_computation->unique_id() << ")";

    clone_context_.MapComputation(state.stub, linked_computation);
    finished_principals_.insert({state.principal, linked_computation});

    being_linked_.erase(state.principal);
    return linked_computation;
  }

  HloModule* absl_nonnull module_;
  const HloLinkingManifest& linking_manifest_;
  const HloComputation* absl_nonnull root_computation_;

  // Cycle detection.
  absl::flat_hash_set<const HloComputation*> being_linked_;
  absl::flat_hash_map<const HloComputation*, HloComputation*>
      finished_principals_;
  std::stack<TraversalState> stack_;

  HloCloneContext clone_context_;
};
}  // namespace

absl::StatusOr<HloComputation* absl_nonnull> LinkComputationInto(
    HloModule* absl_nonnull target_module,
    const HloLinkingManifest& linking_manifest,
    const HloComputation* absl_nonnull source_root_computation) {
  if (target_module == nullptr) {
    return absl::InvalidArgumentError("Target module must not be null.");
  }
  if (source_root_computation->parent() == target_module) {
    return absl::InvalidArgumentError(
        "source_root_computation must belong to a different module than "
        "target_module.");
  }
  VLOG(6) << "Root computation: " << source_root_computation->name();
  HloLinker linker(target_module, linking_manifest, source_root_computation);
  ABSL_ASSIGN_OR_RETURN(HloComputation * linked_clone_ptr, linker.Link());

  // Snapshot entry-level configs before `ReplaceEntryComputation`, which resets
  // entry layout, aliasing, and buffer-donor configs.
  const HloModule* source_module = source_root_computation->parent();
  const bool preserve_entry_configs =
      source_module != nullptr && source_module->has_entry_computation() &&
      source_root_computation->IsEntryComputation();
  std::optional<ComputationLayout> saved_entry_layout;
  std::optional<HloInputOutputAliasConfig> saved_alias_config;
  std::optional<HloBufferDonorConfig> saved_donor_config;
  std::optional<FrontendAttributes> saved_frontend_attributes;
  if (preserve_entry_configs) {
    if (source_module->config().has_entry_computation_layout()) {
      saved_entry_layout = source_module->entry_computation_layout();
    }
    saved_alias_config = source_module->input_output_alias_config();
    saved_donor_config = source_module->buffer_donor_config();
    saved_frontend_attributes = source_module->frontend_attributes();
  }

  target_module->ReplaceEntryComputation(linked_clone_ptr);
  if (preserve_entry_configs) {
    if (saved_entry_layout.has_value()) {
      *target_module->mutable_entry_computation_layout() =
          std::move(*saved_entry_layout);
    } else {
      target_module->mutable_config().SetComputationLayoutIfExists(
          linked_clone_ptr->ComputeProgramShape());
    }
    target_module->set_input_output_alias_config(
        std::move(*saved_alias_config));
    target_module->set_buffer_donor_config(std::move(*saved_donor_config));
    target_module->set_frontend_attributes(
        std::move(*saved_frontend_attributes));
    // Keep the target module's canonical ID (matching `HloModule::Clone` for
    // freshly created modules while retaining an existing target's ID) so
    // `DumpHloModuleMetadata` does not collide with `source_module`. Skip
    // overwriting metadata if an HLO pass is actively running on
    // `target_module`, so `HloPassPipeline::RecordPassEndMetadata` does not
    // lose `running_passes_`.
    if (!target_module->metadata()->GetCurrentHloPassMetadata().ok()) {
      const int64_t target_canonical_module_id =
          target_module->metadata()->proto().canonical_module_id();
      *target_module->metadata() = source_module->metadata();
      target_module->metadata()->set_canonical_module_id(
          target_canonical_module_id);
    }
  } else {
    target_module->mutable_config().SetComputationLayoutIfExists(
        linked_clone_ptr->ComputeProgramShape());
  }
  xla::HloDCE dce_pass;
  ABSL_RETURN_IF_ERROR(dce_pass.Run(target_module).status());
  target_module->CleanupComputations();
  return linked_clone_ptr;
}

absl::StatusOr<std::unique_ptr<HloModule>> LinkComputation(
    const HloLinkingManifest& linking_manifest,
    const HloComputation* absl_nonnull root_computation) {
  VLOG(6) << "Root computation: " << root_computation->name();
  auto linked_module = std::make_unique<HloModule>(
      "linked_module", linking_manifest.module_config,
      std::make_unique<CompilationEnvironments>(
          *linking_manifest.compilation_environment));

  ABSL_RETURN_IF_ERROR(LinkComputationInto(linked_module.get(), linking_manifest,
                                      root_computation)
                      .status());

  if (VLOG_IS_ON(6)) {
    for (const HloComputation* comp : linked_module->computations()) {
      LOG(INFO) << comp->name() << " [" << comp->unique_id() << "]";
      for (const HloInstruction* instr : comp->instructions()) {
        LOG(INFO) << "  " << instr->ToString() << " [" << instr->unique_id()
                  << "]";
      }
    }
    LOG(INFO) << linked_module->ToString(HloPrintOptions().set_print_ids(true));
  }
  return linked_module;
}

}  // namespace xla::parallel
