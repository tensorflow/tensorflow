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

#ifndef XLA_HLO_IR_HLO_MODULE_H_
#define XLA_HLO_IR_HLO_MODULE_H_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/backend_config.h"
#include "xla/hlo/ir/dynamic_parameter_binding.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module_metadata.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/stack_frames.h"
#include "xla/iterator_util.h"
#include "xla/online_topsort.h"
#include "xla/printer.h"
#include "xla/service/compilation_environments.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/name_uniquer.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/lib/gtl/iterator_range.h"
#include "xla/tsl/platform/logging.h"
#include "xla/xla.pb.h"
#include "tsl/platform/fingerprint.h"

namespace xla {

inline constexpr absl::string_view kOriginalValuePlaceholderDelimiter = "__ovp";

using LayoutCanonicalizationCallback =
    std::function<absl::StatusOr<std::pair<std::vector<Shape>, Shape>>(
        const HloModule& module)>;

using NumericOrString = std::variant<std::string, int64_t, double>;

// Describes a compilation unit at the HLO level.
//
// HloModule is the top-level unit in the HLO IR.  It corresponds to a whole
// "program".  Running a module, from beginning to end, is the only way to run
// an XLA program.
//
// A module contains one "entry computation"; this HloComputation is like main()
// in a C program.  The result of running the module is the result of running
// this computation.
//
// A module also contains some number of "nested computations".  Each nested
// computation is attached to an HloInstruction within some other computation.
// The meaning of the nested computation depends on the instruction it's
// attached to.

class HloModule {
 public:
  HloModule(const std::string& name, HloModuleConfig config);
  // REQUIRED: comp_envs must not be null.
  HloModule(const std::string& name, HloModuleConfig config,
            std::unique_ptr<CompilationEnvironments> comp_envs);

  // You can share a config from other modules by passing
  // HloModule::shared_config()
  HloModule(const std::string& name,
            std::shared_ptr<const HloModuleConfig> config,
            std::unique_ptr<CompilationEnvironments> comp_envs);
  virtual ~HloModule();

  // Adds an entry computation to the module. A module can only have one entry
  // computation. Returns a pointer to the newly added computation.
  HloComputation* AddEntryComputation(
      std::unique_ptr<HloComputation> computation);

  // Same as the AddEntryComputation function above but the module's
  // entry_computation_layout is updated to match the layout of the new entry
  // computation.
  HloComputation* AddEntryComputationWithLayouts(
      std::unique_ptr<HloComputation> computation);

  // Replaces the current entry computation with another computation.
  // The new entry computation must be a computation that is already in the
  // module.
  void ReplaceEntryComputation(HloComputation* entry_computation);

  // Adds an embedded computation to the module.
  HloComputation* AddEmbeddedComputation(
      std::unique_ptr<HloComputation> computation);

  // Removes an embedded computation.
  absl::Status RemoveEmbeddedComputation(
      std::vector<std::unique_ptr<HloComputation>>::iterator to_remove);
  absl::Status RemoveEmbeddedComputation(HloComputation* to_remove);

  // Removes unused computations.
  absl::Status RemoveUnusedComputations();

  // Marks duplicate fusions with the same name to be able to group them for
  // analysis purposes (e.g. through Xprof).
  void MarkFusionDuplications(
      const absl::flat_hash_map<HloComputation*, HloComputation*>& replacements)
      const;

  // Replaces all uses of computations that are keys of 'replacements' with
  // the corresponding values in 'replacements'. Replaces the entry computation,
  // if applicable.
  //
  // Note: This function deletes the computations being replaced from the
  // computations_ field of the HloModule, but it does not add the replacement
  // computations. Therefore, along with invoking this function, if a
  // replacement computation is not already present in module, it should be
  // separately added into the module using `AddEmbeddedComputation`.
  void ReplaceComputations(
      const absl::flat_hash_map<HloComputation*, HloComputation*>&
          replacements);

  const std::string& name() const { return name_; }
  void set_name(std::string name) { name_ = std::move(name); }

  // Move computations from the input module to this one, while ensuring that
  // the names of instructions within the computations are unchanged.
  void MoveComputationsFrom(HloModule* module, bool make_names_unique = false);

  // Returns a deep copy of this module including all reachable computations.
  // Optionally, a custom config can be provided.
  std::unique_ptr<HloModule> Clone(
      const std::string& suffix = "clone",
      std::optional<const HloModuleConfig> config = std::nullopt) const;

  // Performs a deep clone of the module and also returns clone context with
  // the cloned object mappings.
  std::pair<std::unique_ptr<HloModule>, std::unique_ptr<HloCloneContext>>
  CloneWithContext(
      const std::string& suffix,
      std::optional<const HloModuleConfig> config = std::nullopt) const;

  // Performs a deep clone of the computation, by recursively cloning all
  // the called computations as well. If the clone context is specified, it
  // will be populated with the cloned object mappings.
  HloComputation* DeepCloneComputation(HloComputation* computation,
                                       HloCloneContext* context = nullptr);

  // Return a pointer to the entry computation of the module.
  HloComputation* entry_computation() const {
    CHECK_NE(nullptr, entry_computation_);
    return entry_computation_;
  }

  bool has_entry_computation() const { return entry_computation_ != nullptr; }

  // Returns the output shape in entry computation layout. This is the final
  // result shape when HLO finishes the full compilation.
  const Shape& output_shape() const {
    return entry_computation_layout().result_shape();
  }

  // Returns the shape of the HLO root instruction.
  // This can be different from the output_shape() when HLO is in an
  // intermediate state. E.g. when compilation exits early.
  //
  // Precondition: entry_computation_ is not nullptr.
  const Shape& result_shape() const {
    CHECK_NE(nullptr, entry_computation_);
    return entry_computation()->root_instruction()->shape();
  }

  // Creates the ComputationLayout which describes the current status of the HLO
  // module entry computation.
  ComputationLayout compute_computation_layout() const {
    return ComputationLayout(entry_computation()->ComputeProgramShape(),
                             /*ignore_layouts=*/false);
  }

  ComputationLayout* mutable_entry_computation_layout() {
    return mutable_config().mutable_entry_computation_layout();
  }

  const ComputationLayout& entry_computation_layout() const {
    return config().entry_computation_layout();
  }

  void set_frontend_attributes(FrontendAttributes frontend_attributes) {
    frontend_attributes_ = std::move(frontend_attributes);
  }

  void add_frontend_attribute(std::string key, std::string value) {
    frontend_attributes_.mutable_map()->emplace(std::move(key),
                                                std::move(value));
  }

  const FrontendAttributes& frontend_attributes() const {
    return frontend_attributes_;
  }

  void set_use_auto_spmd_partitioning(bool use) {
    use_auto_spmd_partitioning_ = use;
  }

  bool use_auto_spmd_partitioning() const {
    return use_auto_spmd_partitioning_;
  }

  // Based on module's entry_computation sharded shapes,
  // layout_canonicalization_callback_ computes and
  // returns <argument_layouts, result_layout> for module's entry computation.
  // argument_layouts is std::vector<Shape> and results_layout is Shape.
  // layout_canonicalization_callback_ is used only when
  // use_auto_spmd_partitioning_ = true.
  void set_layout_canonicalization_callback(
      LayoutCanonicalizationCallback callback) {
    layout_canonicalization_callback_ = std::move(callback);
  }

  LayoutCanonicalizationCallback layout_canonicalization_callback() const {
    return layout_canonicalization_callback_;
  }

  // Generates a hash value of an HLO module. Hash considers
  // information on opcode, shape, operands, and typically a root instruction.
  // This function returns the same hash value for equivalent HLO modules,
  // with respect to HloInstruction::Identical() method.
  template <typename H>
  friend H AbslHashValue(H h, const HloModule& module) {
    if (module.config().has_entry_computation_layout()) {
      h = H::combine(std::move(h), module.entry_computation_layout());
    }
    // Use MakeComputationSorted() instead of MakeComputationPostOrder()
    // because naming may affect the order of MakeComputationPostOrder() but not
    // MakeComputationSorted().
    const std::vector<HloComputation*> computations =
        module.MakeComputationSorted();
    for (const HloComputation* computation : computations) {
      h = H::combine(std::move(h), *computation);
    }
    return H::combine(std::move(h), computations.size());
  }

  // Gets the computations in this module.
  //
  // Returns a view of HloComputation*s, so you can iterate over this in the
  // natural way:
  //
  //   for (HloComputation* c : module->computations()) { ... }
  //
  tsl::gtl::iterator_range<FilteringUnwrappingIterator<
      std::vector<std::unique_ptr<HloComputation>>::const_iterator,
      bool (*)(const HloComputation*)>>
  computations() const {
    bool (*not_deleted)(const HloComputation*) =
        +[](const HloComputation* computation) {
          return computation != nullptr;
        };
    return MakeFilteringUnwrappingIteratorRange(
        computations_.begin(), computations_.end(), not_deleted);
  }
  tsl::gtl::iterator_range<FilteringUnwrappingIterator<
      std::vector<std::unique_ptr<HloComputation>>::iterator,
      bool (*)(const HloComputation*)>>
  computations() {
    bool (*not_deleted)(const HloComputation*) =
        +[](const HloComputation* computation) {
          return computation != nullptr;
        };
    return MakeFilteringUnwrappingIteratorRange(
        computations_.begin(), computations_.end(), not_deleted);
  }

  // Similar as above, but return a filtered view of computations for specified
  // `execution_threads`. Empty `execution_threads` list means all execution
  // threads are included.
  tsl::gtl::iterator_range<FilteringUnwrappingIterator<
      std::vector<std::unique_ptr<HloComputation>>::const_iterator,
      std::function<bool(const HloComputation*)>>>
  computations(
      const absl::flat_hash_set<absl::string_view>& execution_threads) const {
    // Pass execution_threads by value to the predicate to ensure it lives
    // beyond this function.
    std::function<bool(const HloComputation*)> pred =
        [execution_threads](const HloComputation* computation) {
          // This computation was deleted.
          if (computation == nullptr) {
            return false;
          }
          if (execution_threads.empty()) {
            return true;
          }
          return execution_threads.contains(computation->execution_thread());
        };
    return MakeFilteringUnwrappingIteratorRange(computations_.begin(),
                                                computations_.end(), pred);
  }

  // Returns the computation in this module that has the name `name`.  Returns
  // null if there is no such computation.
  HloComputation* GetComputationWithName(absl::string_view name) const;

  // Gets the number of computations in this module.
  int64_t computation_count() const {
    const size_t all_computations = computations_.size();
    const size_t deleted_computations = to_be_deleted_computations_.size();
    CHECK_GE(all_computations, deleted_computations);
    return all_computations - deleted_computations;
  }

  // Gets the number of instructions in this module.
  int64_t instruction_count() const;

  // Deallocates computations that were marked for deletion during
  // RemoveEmbeddedComputation.
  void CleanupComputations();

  // Runs HloModule::CleanupComputations() and HloComputation::Cleanup() on all
  // computations. Cleanup can cause instruction's unique ids to change so it
  // will also update the schedule's ids.
  void Cleanup() {
    CleanupComputations();
    for (HloComputation* comp : computations()) {
      comp->Cleanup();
      if (schedule_.has_value() && schedule_->is_computation_scheduled(comp)) {
        // Update the schedule's instruction unique IDs.
        schedule_->GetOrCreateSequence(comp).update_id_sequence();
      }
    }
  }

  // Canonicalizes the local_ids of all instructions in all computations
  // in this module and updates the schedule's instruction unique IDs.
  //
  // WARNING: This is a dangerous API because it reassigns local IDs in all
  // computations. It should only be used in contexts where you are certain
  // that nothing is caching instruction unique IDs or relying on the stability
  // of local IDs.
  void CanonicalizeComputationLocalIds();

  // Reorders the computations in the module to match the post-order.
  //
  // Many analysis and optimization passes benefit from processing computations
  // in post-order (callees before callers). Canonicalizing them in this order
  // makes simple iteration over computations() yield a valid traversal order,
  // improving determinism.
  absl::Status ReorderComputationsToPostOrder();

  // Compute and return a topological sort of all computations in the module.
  // The sort is defined like so: if computation A has an instruction which
  // calls computation B, then A will appear after B in the sort.
  // If `dfs_postorder` is true, the order is a DFS postorder determined by the
  // root computation order in `computations()`, each computation's instruction
  // storage (`local_id_`) order, and each instruction's `called_computations()`
  // order. It is preserved across `ToProto()` / `CreateFromProto()` round-trips
  // when `preserve_instruction_ids` is true (the default), because both live
  // instruction order and relative root order are preserved; when
  // `preserve_instruction_ids` is false, instructions are reindexed into
  // `MakeInstructionPostOrder()`, which can change the DFS order unless each
  // computation's instruction order is already a fixed point of
  // `MakeInstructionPostOrder()`. Otherwise it returns an online reverse
  // topological sort whose tie-breaking also depends on prior computation and
  // edge insertion history. `dfs_postorder` is more expensive to compute, so
  // pass true only when a consistent order independent of `TopologicalSort`
  // history is required (e.g., printing, serialization, content sorting, or
  // analyses whose iteration order affects compiled output).
  std::vector<HloComputation*> MakeComputationPostOrder(
      bool dfs_postorder = false) const {
    return MakeComputationPostOrder({}, dfs_postorder);
  }
  // Similar as above but only returns computations with specified
  // `execution_threads`. Empty `execution_threads` list means all execution
  // threads are included.
  std::vector<HloComputation*> MakeComputationPostOrder(
      const absl::flat_hash_set<absl::string_view>& execution_threads,
      bool dfs_postorder = false) const;
  // Same as MakeComputationPostOrder() but only returns the computations that
  // are on specified `execution_threads` and are also found in the passed in
  // allowList. Empty `execution_threads` list means all execution threads are
  // included.
  std::vector<HloComputation*> MakeComputationPostOrder(
      const absl::flat_hash_set<absl::string_view>& execution_threads,
      const absl::flat_hash_set<HloComputation*>& allow_list,
      bool dfs_postorder = false) const;

  // If config().content_aware_computation_sorting() is true, sorts computations
  // by their contents, otherwise returns
  // MakeComputationPostOrder(/*dfs_postorder=*/true). Note that the sort is
  // potentially expensive, so this should be used only if a consistent order is
  // required.
  std::vector<HloComputation*> MakeComputationSorted() const {
    return MakeComputationSorted({});
  }
  // Same as above but only for specified `execution_threads`. Empty
  // `execution_threads` list means all execution threads are included.
  std::vector<HloComputation*> MakeComputationSorted(
      const absl::flat_hash_set<absl::string_view>& execution_threads) const;

  // Gets the computations in this module which aren't for fusion nodes.
  //
  // Postcondition: All computations in the returned list have
  // !IsFusionComputation().
  //
  // Note: Callers can and do rely on the return value here being a *snapshot*
  // of the module's non-fusion computations -- that is, it's OK to add or
  // remove computations from a module while iterating over
  // MakeNonfusionComputations().
  std::vector<HloComputation*> MakeNonfusionComputations() const {
    return MakeNonfusionComputations({});
  }
  // Same as above but only for specified `execution_threads`. Empty
  // `execution_threads` list means all execution threads are included.
  std::vector<HloComputation*> MakeNonfusionComputations(
      const absl::flat_hash_set<absl::string_view>& execution_threads) const;

  // Filters MakeComputationPostOrder(/*dfs_postorder=*/true) to non-fusion
  // computations, and sorts the result by content if
  // config().content_aware_computation_sorting() is true (unlike
  // MakeNonfusionComputations(), which uses `dfs_postorder=false`). Note that
  // the sort is potentially expensive, so this should be used only if a
  // consistent order is required.
  std::vector<HloComputation*> MakeNonfusionComputationsSorted() const {
    return MakeNonfusionComputationsSorted({});
  }
  // Same as above but only for specified `execution_threads`. Empty
  // `execution_threads` list means all execution threads are included.
  // `print_options` controls how computations are fingerprinted for sorting.
  std::vector<HloComputation*> MakeNonfusionComputationsSorted(
      const absl::flat_hash_set<absl::string_view>& execution_threads,
      const HloPrintOptions& print_options =
          HloPrintOptions::ModuleFingerprint()) const;

  // Returns a config for modifications in current module. If the config is
  // shared with other modules, it creates a copy.
  HloModuleConfig& mutable_config() {
    if (config_.use_count() > 1) {
      config_ = std::make_shared<const HloModuleConfig>(*config_);
    }
    return const_cast<HloModuleConfig&>(*config_);
  }

  // Returns a config for read-only purposes assuming the config won't be
  // changed during the life time of the returned object.
  const HloModuleConfig& config() const { return *config_; }

  void set_config(HloModuleConfig config) {
    config_ = std::make_shared<const HloModuleConfig>(std::move(config));
  }

  // Shares the config which can be used in other HloModules,
  // thus reducing the memory footprint. It can also be used to access the
  // config for read-only purposes. Modules can modify their own config
  // afterwards through mutable_config().
  std::shared_ptr<const HloModuleConfig> shared_config() const {
    return config_;
  }

  bool is_dynamic() const { return is_dynamic_; }
  void set_is_dynamic(bool is_dynamic) { is_dynamic_ = is_dynamic; }

 private:
  // Private constructor which accepts the id to allow specifying pre-allocated
  // module id.
  HloModule(const std::string& name, HloModuleConfig config,
            std::unique_ptr<CompilationEnvironments> comp_envs, int module_id);
  std::vector<HloComputation*> MakeComputationSortedInternal(
      const absl::flat_hash_set<absl::string_view>& execution_threads,
      const HloPrintOptions& print_options) const;
  void PrintComputations(Printer* printer,
                         const HloPrintOptions& options) const;
  void PrintConfig(Printer* printer, const HloModuleConfig& config) const;
  void PrintStackFrameIndex(Printer* printer,
                            const HloPrintOptions& options) const;

 public:
  // Prints a string representation of the module.
  //
  // (We express the default options using an overload rather than a default
  // param because gdb ignores default params, but does resolve overloads.)
  void Print(Printer* printer) const {
    Print(printer, HloPrintOptions::Default(), {});
  }
  void Print(Printer* printer, const HloPrintOptions& options) const {
    Print(printer, options, {});
  }
  void Print(
      Printer* printer, const HloPrintOptions& options,
      const absl::btree_map<std::string, NumericOrString>& custom_fields) const;

  // Return a string representation of the module.
  //
  // By default, we take the default print options but adjust them based on
  // debug options flags.
  std::string ToString() const;
  std::string ToString(const HloPrintOptions& options) const;

  // Returns a Cord representation of the module.
  //
  // (We express the default options using an overload rather than a default
  // param because gdb ignores default params, but does resolve overloads.)
  absl::Cord ToCord() const { return ToCord(HloPrintOptions::Default()); }
  absl::Cord ToCord(const HloPrintOptions& options) const;

  // Returns a stable fingerprint of the module using the given print options.
  //
  // (We express the default options using an overload rather than a default
  // param because gdb ignores default params, but does resolve overloads.)
  uint64_t ToFingerprint(const HloPrintOptions& options) const {
    return ToFingerprint(options, {});
  }
  uint64_t ToFingerprint(
      const HloPrintOptions& options,
      const absl::btree_map<std::string, NumericOrString>& custom_fields) const;

  // Remaps the instruction ids in the proto to be consecutive. This is useful
  // for loading a proto that had its ids manually created, created incorrectly
  // or in an older version of the compiler. Instructions will only have the
  // local id in the id field.
  ABSL_DEPRECATED(
      "Use CreateFromProto with preserve_instruction_ids=false "
      "instead.")
  static absl::StatusOr<HloModuleProto> RemapInstructionIds(
      const HloModuleProto& proto);

  // Updates the instruction ids in the computation's schedule to match the new
  // instruction ids as defined by the old_instr_id_to_new_id map. The map only
  // needs to be consistent and unique within the computation level.
  ABSL_DEPRECATED(
      "Use CreateFromProto with preserve_instruction_ids=false "
      "instead when loading the HLO module.")
  static absl::Status UpdateIdsInSchedule(
      HloModuleProto& proto, int64_t computation_proto_id,
      absl::flat_hash_map<int64_t, int64_t>& old_instr_id_to_new_id);

  // Updates all instruction ids in the buffer assignment proto with modified
  // instruction ids as defined in the map.
  static absl::Status UpdateBufferAssignmentProto(
      BufferAssignmentProto* buffer_assignment_proto,
      const absl::flat_hash_map<int64_t, absl::flat_hash_map<int64_t, int64_t>>&
          computation_id_to_id_remap_map);

  // Convert an HloModule to a proto.
  void ToProto(HloModuleProto* proto,
               HloProtoOptions options = HloProtoOptions()) const;

  HloModuleProto ToProto(HloProtoOptions options = HloProtoOptions()) const {
    HloModuleProto proto;
    ToProto(&proto, std::move(options));
    return proto;
  }

  // Converts an HloModuleProto to an HloModule. If preserve_instruction_ids is
  // true, the instruction ids in the proto will be preserved. Otherwise, the
  // instruction ids will be remapped to be consecutive starting from 0. If the
  // conversion is using too much memory, preserve_instruction_ids should be
  // set to false. If a pointer to a buffer assignment proto is provided, that
  // means the proto will be updated to keep the HloModule and the Buffer
  // Assignment proto consistent.
  static absl::StatusOr<std::unique_ptr<HloModule>> CreateFromProto(
      const HloModuleProto& proto, const HloModuleConfig& module_config,
      bool prohibit_empty_literal = true,
      std::unique_ptr<CompilationEnvironments> comp_envs = nullptr,
      bool preserve_instruction_ids = true,
      BufferAssignmentProto* buffer_assignment_proto = nullptr);

  static absl::StatusOr<std::unique_ptr<HloModule>> CreateFromProto(
      const HloModuleProto& proto, const HloModuleConfig& module_config,
      BufferAssignmentProto* buffer_assignment_proto,
      bool preserve_instruction_ids = true);

  // Convert an HloModule to or from a proto that includes module configuration
  void ToProtoWithConfig(HloModuleProtoWithConfig* proto,
                         HloProtoOptions options = HloProtoOptions()) const;

  HloModuleProtoWithConfig ToProtoWithConfig(
      HloProtoOptions options = HloProtoOptions()) const {
    HloModuleProtoWithConfig proto;
    ToProtoWithConfig(&proto, std::move(options));
    return proto;
  }

  static absl::StatusOr<std::unique_ptr<HloModule>> CreateFromProtoWithConfig(
      const HloModuleProtoWithConfig& proto, bool prohibit_empty_literal = true,
      std::unique_ptr<CompilationEnvironments> comp_envs = nullptr,
      bool preserve_instruction_ids = true,
      BufferAssignmentProto* buffer_assignment_proto = nullptr);

  static absl::StatusOr<std::unique_ptr<HloModule>> CreateFromProtoWithConfig(
      const HloModuleProtoWithConfig& proto,
      BufferAssignmentProto* buffer_assignment_proto,
      bool preserve_instruction_ids = true);

  // Replaces the contents of this module in place with the HloModule described
  // by `proto`.
  absl::Status UpdateFromProto(const HloModuleProto& proto);

  // Creates and returns an HloModuleConfig with an appropriate program shape
  // for the HLO module in the given proto.
  static absl::StatusOr<HloModuleConfig> CreateModuleConfigFromProto(
      const HloModuleProto& module, const DebugOptions& debug_options,
      const ExecutionOptions* execution_options = nullptr);

  // Creates and returns an HloModuleConfig with an appropriate program shape
  // for the HLO module in the given proto.
  static absl::StatusOr<HloModuleConfig> CreateModuleConfigFromShape(
      const ProgramShape& program_shape, const DebugOptions& debug_options,
      const ExecutionOptions* execution_options = nullptr);

  // Outlines the given expression from the given computation.
  // instructions_to_outline contains the instructions that form the expression.
  //
  // Precondition: instructions in instructions_to_outline are in topological
  // order (root of outlined instructions last). TODO(jingyue): takes a set of
  // instructions and topologically sorts them.
  HloInstruction* OutlineExpressionFromComputation(
      absl::Span<HloInstruction* const> instructions_to_outline,
      const std::string& outlined_computation_name,
      HloComputation* computation);

  // Returns a randomly generated uint64_t.
  uint64_t RandomNew64() const;

  // Returns the NameUniquer for uniquing instruction names in this module.
  NameUniquer& instruction_name_uniquer() {
    DCHECK(computation_name_uniquer_.has_value())
        << "Can't get instruction name uniquer after HloModule was finalized";
    return *instruction_name_uniquer_;
  }

  // Returns the NameUniquer for uniquing computation names in this module.
  NameUniquer& computation_name_uniquer() {
    DCHECK(computation_name_uniquer_.has_value())
        << "Can't get computation name uniquer after HloModule was finalized";
    return *computation_name_uniquer_;
  }
  // Returns the next unique computation id that will be handed out by this
  // module.
  int64_t next_unique_computation_id() const {
    return ReadNextUniqueComputationId();
  }

  // input_output_alias_config indicates the list of aliased buffers that are
  // expected from the module.
  HloInputOutputAliasConfig& input_output_alias_config() {
    return input_output_alias_config_;
  }
  const HloInputOutputAliasConfig& input_output_alias_config() const {
    return input_output_alias_config_;
  }
  void set_input_output_alias_config(HloInputOutputAliasConfig config) {
    input_output_alias_config_ = std::move(config);
  }

  // buffer_donor_config_ indicates the set of input buffer donors that are
  // expected from the module.
  HloBufferDonorConfig& buffer_donor_config() { return buffer_donor_config_; }
  const HloBufferDonorConfig& buffer_donor_config() const {
    return buffer_donor_config_;
  }
  void set_buffer_donor_config(HloBufferDonorConfig config) {
    buffer_donor_config_ = std::move(config);
  }

  // Returns an id that is unique to this module across all modules created over
  // the lifetime of this process.
  int unique_id() const { return unique_id_; }

  // Sets the schedule of the module to the given schedule.
  absl::Status set_schedule(HloSchedule schedule);

  // Clears the schedule of the module.
  void clear_schedule() { schedule_.reset(); }

  // Returns true if the module has a schedule set.
  bool has_schedule() const { return schedule_.has_value(); }

  // Returns the schedule of the module. CHECK fails if no schedule is set.
  const HloSchedule& schedule() const { return schedule_.value(); }
  HloSchedule& schedule() { return schedule_.value(); }

  HloComputation* AddComputation(std::unique_ptr<HloComputation> computation,
                                 bool is_entry) {
    return AddComputationInternal(std::move(computation), is_entry,
                                  /*uniquify_identifiers=*/false,
                                  /*preserve_entry_layouts=*/true);
  }

  HloComputation* AddComputationAndUnifyNamesAndIds(
      std::unique_ptr<HloComputation> computation, bool is_entry) {
    return AddComputationInternal(std::move(computation), is_entry,
                                  /*uniquify_identifiers=*/true,
                                  /*preserve_entry_layouts=*/true);
  }

  void SetAndUniquifyInstrName(HloInstruction* instr, absl::string_view name) {
    instr->SetAndSanitizeName(name);
    instr->UniquifyName(&instruction_name_uniquer());
  }

  void SetAndUniquifyComputationName(HloComputation* computation,
                                     absl::string_view name) {
    computation->SetAndSanitizeName(name);
    computation->UniquifyName(&computation_name_uniquer());
  }

  absl::Status CheckUniqueNamesAndIdsForComputationsAndInstructions() const;

  // Checks if this config has a list of entry parameters' HLO shardings for
  // SPMD.
  bool has_spmd_parameters_shardings() const {
    return spmd_parameters_shardings_.has_value();
  }

  // Getter and setter for the list of entry parameters' HLO shardings for SPMD.
  const std::vector<HloSharding>& spmd_parameters_shardings() const {
    CHECK(spmd_parameters_shardings_.has_value());
    return *spmd_parameters_shardings_;
  }
  void set_spmd_parameters_shardings(absl::Span<const HloSharding> shardings) {
    spmd_parameters_shardings_.emplace(shardings.begin(), shardings.end());
  }

  // Checks if this config has the entry computation output's HLO sharding for
  // SPMD.
  bool has_spmd_output_sharding() const {
    return spmd_output_sharding_.has_value();
  }

  // Getter and setter for the entry computation output's HLO shardings for
  // SPMD.
  const HloSharding& spmd_output_sharding() const {
    CHECK(spmd_output_sharding_.has_value());
    return *spmd_output_sharding_;
  }
  void set_spmd_output_sharding(const HloSharding& sharding) {
    spmd_output_sharding_ = sharding;
  }

  // Returns the next unique module id.
  static int GetNextUniqueModuleId() { return next_unique_module_id_++; }

  // Base class for cached backend-specific data.
  class CacheEntry {
   public:
    virtual ~CacheEntry() = default;
    virtual tsl::Fprint128 GetCacheKey() const = 0;
  };

  // Returns a shared pointer to a cached entry of type T for the given
  // fingerprint. Returns nullptr if not found, or if a key exists but the
  // stored entry is not of type T. T must be a subclass of CacheEntry. The
  // object pointed to by the shared pointer remains valid as long as the caller
  // holds a reference to it, even if the entry is removed from the cache. The
  // entry remains in the cache until the module is destroyed or the cache entry
  // is overwritten.
  template <typename T>
  std::shared_ptr<T> GetCacheEntry(tsl::Fprint128 key) const {
    static_assert(std::is_base_of_v<CacheEntry, T>);
    absl::MutexLock lock(cache_mutex_);
    auto it = cache_.find(key);
    // dynamic_pointer_cast will return nullptr if the key exists but the
    // stored entry is of a different type than T.
    return it == cache_.end() ? nullptr
                              : std::dynamic_pointer_cast<T>(it->second);
  }

  // Sets a cached entry of type T for the given fingerprint. T must be a
  // subclass of CacheEntry. If 'overwrite' is false (the default), this method
  // will not overwrite an existing entry for the given key and will return
  // false. If 'overwrite' is true, it will overwrite any existing entry.
  // Returns true if the cache entry was set, false if it was not.
  template <typename T>
  bool SetCacheEntry(std::shared_ptr<T> entry, bool overwrite = false) {
    static_assert(std::is_base_of_v<CacheEntry, T>);
    if (entry == nullptr) {
      return false;
    }
    tsl::Fprint128 key = entry->GetCacheKey();
    absl::MutexLock lock(cache_mutex_);
    if (overwrite) {
      cache_.insert_or_assign(key, std::move(entry));
      return true;
    }
    return cache_.try_emplace(key, std::move(entry)).second;
  }

  // Describes a buffer to be used for cross program prefetching.
  struct CrossProgramPrefetchInfo {
    // The parameter to prefetch.
    int64_t parameter;
    // Index of the buffer within a tuple-typed parameter.
    ShapeIndex index;
    // Offset into alt memory where the cross program pretched buffer will be
    // stored.
    std::optional<int64_t> alt_memory_offset;
  };

  // Add a program argument to be prefetched across programs.
  void AddCrossProgramPrefetch(
      int64_t parameter, const ShapeIndex& index,
      std::optional<int64_t> alt_memory_offset = std::nullopt) {
    cross_program_prefetches_.emplace_back(
        CrossProgramPrefetchInfo{parameter, index, alt_memory_offset});
  }

  absl::Status SetCrossProgramPrefetchOffset(int64_t prefetch_index,
                                             int64_t offset) {
    TF_RET_CHECK(prefetch_index < cross_program_prefetches_.size());
    auto& [parameter, index, optional_offset] =
        cross_program_prefetches_[prefetch_index];
    TF_RET_CHECK(!optional_offset.has_value());
    optional_offset = offset;
    return absl::OkStatus();
  }

  // Get the list of program arguments to be prefetch across programs.
  absl::Span<const CrossProgramPrefetchInfo> CrossProgramPrefetches() const {
    return cross_program_prefetches_;
  }

  // Validates that a cross-program prefetch references an in-bounds parameter
  // of `entry_computation` and a valid non-tuple subshape index.
  static absl::Status ValidateCrossProgramPrefetch(
      const HloComputation& entry_computation, int64_t parameter,
      const ShapeIndex& index);

  const HloModuleMetadata& metadata() const { return metadata_; }
  HloModuleMetadata* metadata() { return &metadata_; }

  bool hlo_passes_started() const { return hlo_passes_started_; }
  void set_hlo_passes_started(bool started) { hlo_passes_started_ = started; }

  // Increment a per-pass-name invocation counter (returning the 0-based index
  // of the current invocation). Used by tre --xla_disable_hlo_passes flag.
  int64_t IncrementPassOccurrenceCount(const std::string& pass_name) {
    return pass_occurrence_counts_[pass_name]++;
  }

  // Moves (not copies) metadata from this HloModule to `module`. To be used
  // when metadata should be transferred out of a module before it's destroyed.
  void MoveMetadataToModule(HloModule* module) {
    module->metadata_ = std::move(metadata_);
  }

  int64_t profile_version() const { return profile_version_; }

  void set_profile_version(int64_t profile_version) {
    profile_version_ = profile_version;
  }

  void add_profile_info(const HloModuleProto::ProfileInfo& profile_info) {
    profile_info_list_.push_back(profile_info);
  }

  void set_profile_info(
      absl::Span<const HloModuleProto::ProfileInfo> profile_info) {
    profile_info_list_.assign(profile_info.begin(), profile_info.end());
  }

  const std::vector<HloModuleProto::ProfileInfo>& profile_info() const {
    return profile_info_list_;
  }

  void set_autofdo_profile_key(HloModuleProto::ProfileType profile_type,
                               absl::string_view profile_key) {
    autofdo_profile_keys_[profile_type] = std::string(profile_key);
  }

  void set_autofdo_profile_keys(
      const absl::flat_hash_map<HloModuleProto::ProfileType, std::string>&
          profile_keys) {
    for (const auto& [profile_type, profile_key] : profile_keys) {
      autofdo_profile_keys_[profile_type] = profile_key;
    }
  }

  const absl::flat_hash_map<HloModuleProto::ProfileType, std::string>&
  autofdo_profile_keys() const {
    return autofdo_profile_keys_;
  }

  bool has_module_autofdo_profiles() const {
    return !profile_info_list_.empty();
  }

  void set_relative_speedup(double relative_speedup) {
    relative_speedup_ = relative_speedup;
  }

  // Sets the **unoptimized** fingerprint for the module. This fingerprint is
  // prior to any optimizations.
  void set_autofdo_fingerprint(absl::string_view fingerprint) {
    autofdo_fingerprint_ = std::string(fingerprint);
  }

  std::string autofdo_fingerprint() const { return autofdo_fingerprint_; }

  void set_unoptimized_fingerprint(absl::string_view fingerprint) {
    unoptimized_fingerprint_ = std::string(fingerprint);
  }

  absl::string_view unoptimized_fingerprint() const {
    return unoptimized_fingerprint_;
  }

  CompilationEnvironments& comp_envs() const { return *comp_envs_; }

  // Get 128-bit fingerprint of the module by printing it using the given print
  // options.
  std::string GetFingerprint128(const HloPrintOptions& options =
                                    HloPrintOptions::ModuleFingerprint()) const;

  // Describes a stack frame.
  using StackFrame = HloStackFrame;

  // Getter for the specific stack frame.
  HloStackFrame get_stack_frame(StackFrameId id) const;

  // Setter for the stack frame DAG.
  void set_stack_frames(StackFrames stack_frames) {
    stack_frames_ = std::move(stack_frames);
  }

  // Getter for the stack frame DAG.
  const StackFrames& stack_frames() const { return stack_frames_; }
  StackFrames& mutable_stack_frames() { return stack_frames_; }

  // Finalizes this module by destroying internal data structures that might be
  // used for building or modifying the module. It is undefined behavior to
  // modify the module (add computations or instructions) after the call. Should
  // be called once, after HLO module is compiled to executable.
  void Finalize();

  // Populates the stack_frames metadata from `index_proto`. Canonicalizes
  // the stack frame IDs and remaps any stack frame IDs in the module's
  // instructions' metadata to refer to the canonical `StackFrameId`s.
  void CanonicalizeStackFrameIds(const StackFrameIndexProto& index_proto);

  // Backend config accessors for HloModule.
  template <typename ConfigProto>
    requires IsProtoMessage<ConfigProto>
  absl::StatusOr<ConfigProto> backend_config() const {
    ConfigProto proto;
    ABSL_RETURN_IF_ERROR(backend_config_->GetProto(&proto));
    return proto;
  }

  template <typename ConfigProto>
    requires IsProtoMessage<ConfigProto>
  absl::Status MutateBackendConfig(
      const std::function<absl::Status(ConfigProto*)>& fn) {
    if (backend_config_.use_count() > 1) {
      backend_config_ =
          std::make_shared<BackendConfigWrapper>(*backend_config_);
    }
    return backend_config_->ApplyFnOnProto(fn);
  }

  absl::Status set_backend_config(const tsl::protobuf::Message& proto) {
    backend_config_ = std::make_shared<BackendConfigWrapper>(proto);
    return absl::OkStatus();
  }

  const std::string& raw_backend_config_string() const {
    return backend_config_->GetRawString();
  }

  void set_raw_backend_config_string(std::string config_str) {
    backend_config_ =
        std::make_shared<BackendConfigWrapper>(std::move(config_str));
  }

  bool has_backend_config() const { return !backend_config_->empty(); }

  void clear_backend_config() {
    backend_config_ = std::make_shared<BackendConfigWrapper>();
  }

 private:
  friend class HloComputation;
  friend class HloPassInterface;

  HloComputation* AddComputationInternal(
      std::unique_ptr<HloComputation> computation, bool is_entry,
      bool uniquify_identifiers, bool preserve_entry_layouts);

  // Performs a deep clone of current module to context->module, and populate
  // the context with the cloned object mappings.
  void Clone(const std::string& suffix, HloCloneContext* context,
             std::optional<const HloModuleConfig> config) const;

  std::string name_;

  // Sharabled copy-on-write instance.
  // If you want to modify it, use mutable_config().
  std::shared_ptr<const HloModuleConfig> config_;

  std::shared_ptr<BackendConfigWrapper> backend_config_ =
      std::make_shared<BackendConfigWrapper>();

  HloComputation* entry_computation_ = nullptr;
  std::vector<std::unique_ptr<HloComputation>> computations_;
  std::vector<std::unique_ptr<HloComputation>> to_be_deleted_computations_;

  // Random number generator engine to use when generating random numbers per
  // HloModule compilation.
  // TODO(b/25995601): Replace with better seed setting or dev/random for
  // where we don't need deterministic execution.
  mutable std::mt19937_64 rng_{42};
  mutable absl::Mutex rng_mutex_;

  // Unique name generator for computation and instruction names, which are
  // unique per module. Will be reset to nullopt when Finalize() is called.
  std::optional<NameUniquer> computation_name_uniquer_{/*separator=*/"."};
  std::optional<NameUniquer> instruction_name_uniquer_{/*separator=*/"."};

  // Used to keep track of the next unique module id that should be assigned.
  static std::atomic<int> next_unique_module_id_;

  // Used to keep track of the next unique computation id that should be
  // assigned to computations in this module.
  mutable absl::Mutex next_unique_computation_id_mutex_;
  int32_t next_unique_computation_id_
      ABSL_GUARDED_BY(next_unique_computation_id_mutex_) = 0;

  void SetNextUniqueComputationId(int32_t next_unique_computation_id)
      ABSL_LOCKS_EXCLUDED(next_unique_computation_id_mutex_) {
    absl::MutexLock mx_lock(next_unique_computation_id_mutex_);
    next_unique_computation_id_ = next_unique_computation_id;
  }

  void ResyncNextUniqueComputationId(int32_t last_assigned_unique_id)
      ABSL_LOCKS_EXCLUDED(next_unique_computation_id_mutex_) {
    absl::MutexLock mx_lock(next_unique_computation_id_mutex_);
    next_unique_computation_id_ =
        std::max(next_unique_computation_id_, last_assigned_unique_id + 1);
  }

  int32_t ReadAndIncrementNextUniqueComputationId()
      ABSL_LOCKS_EXCLUDED(next_unique_computation_id_mutex_) {
    absl::MutexLock mx_lock(next_unique_computation_id_mutex_);
    return next_unique_computation_id_++;
  }

  int32_t ReadNextUniqueComputationId() const
      ABSL_LOCKS_EXCLUDED(next_unique_computation_id_mutex_) {
    absl::MutexLock mx_lock(next_unique_computation_id_mutex_);
    return next_unique_computation_id_;
  }
  // A unique id to label modules with.
  const int unique_id_;

  // The HloSchedule of the module. The schedule if it exists contains a
  // sequential order of instructions for each non-fusion computation in the
  // module.
  std::optional<HloSchedule> schedule_;

  // alias_config indicates the alias information of input/output buffers that
  // are expected from the module.
  HloInputOutputAliasConfig input_output_alias_config_;

  // buffer_donor_config_ indicates the donor information of input buffers that
  // are expected from the module.
  HloBufferDonorConfig buffer_donor_config_;

  // Attributes passed from the frontend to give hints to the backend about
  // how to compile this HLO.
  FrontendAttributes frontend_attributes_;

  // The HLO shardings of the entry computation's parameters for
  // SPMD-partitioned programs.
  std::optional<std::vector<HloSharding>> spmd_parameters_shardings_;

  // The HLO sharding of the entry computation's output (root) for
  // SPMD-partitioned programs.
  std::optional<HloSharding> spmd_output_sharding_;

  // Arguments to be prefetched across programs.
  std::vector<CrossProgramPrefetchInfo> cross_program_prefetches_;

  // Metadata for this module, such as its canonical id and the HLO passes run.
  HloModuleMetadata metadata_;

  // True if the module contains dynamic computation.
  bool is_dynamic_ = false;

  // This only has an effect when debug_options.xla_run_hlo_passes_starting_from
  // is not empty.
  // - false: We are skipping passes until we reach the pass specified by
  // debug_options.xla_run_hlo_passes_starting_from.
  // - true: We have reached the starting pass and passes are run as normal.
  bool hlo_passes_started_ = false;

  // Per-pass-name invocation counter for the xla_disable_hlo_passes runtime
  // gate. Transient (not serialized).
  absl::flat_hash_map<std::string, int64_t> pass_occurrence_counts_;

  // Non-owning pointer to the active layout updater callback for the currently
  // executing HloPassInterface::Run() scope, or nullptr if none is active.
  // Transient (not serialized, not copied on Clone()).
  const std::function<void(Shape*)>* active_layout_updater_ = nullptr;

  // Optional compilation profile handle.
  int64_t profile_version_ = 0;

  // An array of ProfileInfo specifying what optimization profiles this module
  // contains, along with the relative speedups.
  std::vector<HloModuleProto::ProfileInfo> profile_info_list_;

  // Relative speedup of best config compared to default config.
  double relative_speedup_;

  // The unoptimized module fingerprint.
  std::string autofdo_fingerprint_;

  // The unoptimized module fingerprint returned by SymbolUploader.
  std::string unoptimized_fingerprint_;

  // The keys used to retrieve the optimization profiles this module is compiled
  // with, per profile type.
  absl::flat_hash_map<HloModuleProto::ProfileType, std::string>
      autofdo_profile_keys_;

  bool use_auto_spmd_partitioning_ = false;

  // Layout canonicalization callback, used only when
  // use_auto_spmd_partitioning_ = true.
  LayoutCanonicalizationCallback layout_canonicalization_callback_;

  // Compilation environments (protos that carry command line flags and
  // environment variables).
  std::unique_ptr<CompilationEnvironments> comp_envs_;

  // Stack frame representation.
  StackFrames stack_frames_;

  // Topological ordering of the computations in this module.
  // The topological order only contains computations whose parent() is this
  // module.
  TopologicalSort<HloComputation, int32_t, &HloComputation::index_in_module_,
                  HloComputation::NeighborIterator,
                  &HloComputation::callers_begin, &HloComputation::callers_end,
                  HloComputation::NeighborIterator,
                  &HloComputation::callees_begin, &HloComputation::callees_end>
      topological_sort_;

 public:
  struct DebugAttributes {
    enum class DebugLogMode {
      // No debug log.
      kNone,
      // Log using TPU logging without perturbing the execution.
      kDefault,
      // Log using Fusion Debugger, without perturbing the execution.
      kFusionDebugger,
    };
    DebugLogMode log_mode = DebugLogMode::kNone;
    int64_t callback_id = 0;
    // Whether to undo automatic sharding when logging the tensor.
    bool partitioned = false;
    // The operand index in the xla_debug_log custom call in the original HLO
    // module that this tensor is associated with.
    int64_t op_id = 0;

    std::string ToString() const;
  };

  class OriginalValueRecoveryTable {
   public:
    using Table = absl::flat_hash_map<
        OriginalArray, std::pair<OriginalArray, std::unique_ptr<HloModule>>>;
    using iterator = Table::iterator;
    using const_iterator = Table::const_iterator;
    std::string ToString(HloPrintOptions options = HloPrintOptions()) const;

    OriginalValueRecoveryTableProto ToProto() const;

    static absl::StatusOr<HloModule::OriginalValueRecoveryTable> FromProto(
        const xla::OriginalValueRecoveryTableProto&
            original_value_recovery_table);

    // Populates the original value recovery table for a transformation that
    // replaces `old_inst` with `new_inst`.
    //
    // This method facilitates tracking of "original values" across HLO passes.
    // When an instruction is replaced, this method helps establish the link
    // between the original values of the old instruction and the new one.
    //
    // It iterates through each `OriginalArray` associated with the
    // `old_inst`. For each, it invokes the `build_recovery_computation`
    // callback to determine how to recover the original value. The callback can
    // either provide a recovery computation (as an `HloModule`), indicate that
    // the original value can be directly propagated, or that it cannot be
    // recovered. If the callback is not provided, the original value is
    // passed through unchanged. This is the same as if the callback always
    // returns `nullptr` (see below).
    //
    // Precondition: `old_inst` and `new_inst` must have shapes with
    // identical tuple structures.
    //
    // The `build_recovery_computation` callback has the following signature:
    // `std::optional<std::unique_ptr<HloModule>>(
    //     const ShapeIndex& index,
    //     const OriginalArray& old_original_array,
    //     const xla::Shape& old_shape,
    //     const xla::Shape& new_shape)`
    //
    // It is called for each `OriginalArray` in `old_inst` and should
    // return one of the following:
    //
    //  - A valid `std::unique_ptr<HloModule>`: This HLO module represents the
    //    recovery computation. Its entry computation must take one parameter
    //    (the value corresponding to the `OriginalArray` in `new_inst`)
    //    and return the recovered value (which should produce the value of the
    //    `OriginalArray` in `old_inst`). An entry will be added to the
    //    recovery table.
    //
    //  - `nullptr` (as a `std::unique_ptr<HloModule>`): This indicates that the
    //    original value should be passed through unchanged.
    //    - If `new_inst` does not have an `OriginalArray` at this
    //      `ShapeIndex`, the `OriginalArray` from `old_inst` is directly
    //      propagated to it. No entry is added to the recovery table.
    //    - If `new_inst` already has an `OriginalArray`, an entry is
    //      added to the table mapping the old `OriginalArray` to the new one
    //      with a `nullptr` recovery module, signifying they are equivalent.
    //
    //  - `std::nullopt`: This indicates that the original value cannot be
    //    recovered and should be dropped.
    //
    // This method will create `OriginalValue` and placeholder `OriginalArray`s
    // for `new_inst` if they don't already exist and a recovery is
    // established.
    void AddRecoveryComputation(
        const HloInstruction* old_inst, HloInstruction* new_inst,
        std::function<std::optional<std::unique_ptr<HloModule>>(
            const ShapeIndex& index, const OriginalArray& old_original_array,
            const xla::Shape& old_shape, const xla::Shape& new_shape)>&&
            build_recovery_computation = nullptr);

    // Similar to `AddRecoveryComputation`, but the callback is provided an
    // HLO module builder so that caller can directly build the recovery
    // computation with less boilerplate.
    void BuildAndAddRecoveryComputation(
        const HloInstruction* old_inst, HloInstruction* new_inst,
        std::function<std::optional<HloInstruction*>(
            xla::HloComputation::Builder& builder, const ShapeIndex& index,
            const OriginalArray& old_original_array,
            const xla::Shape& old_shape, const xla::Shape& new_shape)>&&
            build_recovery_computation);

    bool empty() const { return table_.empty(); }

    void emplace(const OriginalArray& old_original_array,
                 std::pair<OriginalArray, std::unique_ptr<HloModule>>&&
                     recovery_computation) {
      table_.emplace(old_original_array, std::move(recovery_computation));
    }

    iterator begin() { return table_.begin(); }
    iterator end() { return table_.end(); }
    const_iterator begin() const { return table_.begin(); }
    const_iterator end() const { return table_.end(); }

    size_t size() const { return table_.size(); }

   private:
    friend class HloModule;
    Table table_;
  };

  const OriginalValueRecoveryTable& original_value_recovery_table() const {
    return original_value_recovery_table_;
  }
  OriginalValueRecoveryTable& mutable_original_value_recovery_table() {
    return original_value_recovery_table_;
  }

  void set_original_value_recovery_table(
      OriginalValueRecoveryTable&& original_value_recovery_table) {
    original_value_recovery_table_.table_ =
        std::move(original_value_recovery_table.table_);
  }

  void AddDebugAttributes(const OriginalArray& original_array,
                          const DebugAttributes& debug_attributes) {
    debug_attributes_[original_array].push_back(debug_attributes);
  }

  const absl::flat_hash_map<OriginalArray, std::vector<DebugAttributes>>&
  debug_attributes() const {
    return debug_attributes_;
  }

  bool IsEntryComputationUnboundedDynamic() const;

 private:
  absl::flat_hash_map<OriginalArray, std::vector<DebugAttributes>>
      debug_attributes_;
  OriginalValueRecoveryTable original_value_recovery_table_;

  mutable absl::Mutex cache_mutex_;
  absl::flat_hash_map<tsl::Fprint128, std::shared_ptr<CacheEntry>,
                      tsl::Fprint128Hasher>
      cache_ ABSL_GUARDED_BY(cache_mutex_);
};

using OriginalValueRecoveryTable = HloModule::OriginalValueRecoveryTable;

}  // namespace xla

#endif  // XLA_HLO_IR_HLO_MODULE_H_
