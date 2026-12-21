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

#ifndef XLA_HLO_PASS_HLO_PASS_INTERFACE_H_
#define XLA_HLO_PASS_HLO_PASS_INTERFACE_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"

namespace xla {

// Base class for HLO passes. These are used with the HloPassPipeline to
// organize a sequence of passes. An HLO pass should not extend this class
// directly; it should extend HloModulePass.
class HloPassInterface {
 public:
  using LayoutUpdater = std::function<void(Shape*)>;

  // Struct that holds states of pass runs across multiple iterations.
  struct RunState {
    // The current iteration number.
    int iteration = 0;
    // Set of all changed computations from all pass runs using this state.
    absl::flat_hash_set<HloComputation*> changed;
    // Set of changed computation from previous iteration.
    absl::flat_hash_set<HloComputation*> changed_last_iteration;
    // Set of changed computation from current iteration.
    absl::flat_hash_set<HloComputation*> changed_this_iteration;

    RunState() = default;
    explicit RunState(HloModule* module)
        : changed_last_iteration(module->computations().begin(),
                                 module->computations().end()) {}

    // Transition to the next iteration.
    //
    // Depending on the pass implementation, one iteration includes all the work
    // done between two IncrementIteration calls, there can be arbitrary number
    // of passes that ran arbitrary times with this state.
    void IncrementIteration() {
      using std::swap;
      changed.insert(changed_this_iteration.begin(),
                     changed_this_iteration.end());
      swap(changed_last_iteration, changed_this_iteration);
      changed_this_iteration.clear();
      ++iteration;
    }
  };
  virtual ~HloPassInterface() = default;
  virtual absl::string_view name() const = 0;

  // Run the pass on the given HLO module with specified execution_threads.
  // Empty execution_threads list means all execution_threads are included.
  // Returns whether it modified the module.
  absl::StatusOr<bool> Run(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads = {});

  // Run the pass on computation on changed computations from last iteration in
  // given HLO module for specified execution_threads, with caller provided
  // RunState which holds the state information across multiple iterations.
  //
  // NOTE: This is a temporary default implementation that conservatively treats
  // all computations as changed. Eventually all passes should override this
  // method instead of Run() and Run() will call into this method instead.
  virtual absl::Status RunOnChangedComputations(
      HloModule* module, RunState* run_state,
      const absl::flat_hash_set<absl::string_view>& execution_threads) {
    ABSL_ASSIGN_OR_RETURN(bool changed, Run(module, execution_threads));
    if (changed) {
      auto computations = module->computations(execution_threads);
      run_state->changed_this_iteration.insert(computations.begin(),
                                               computations.end());
    }
    return absl::OkStatus();
  }

  virtual bool IsPassPipeline() const { return false; }

  // Sets a backend-specific callback for updating modified shapes during Run()
  // and dynamically propagates it to any nested passes or pipelines executed on
  // the same module within Run(). Passing nullptr explicitly resets to the
  // default subbyte packing behavior for this pass/pipeline and its dynamic
  // scope, overriding any enclosing pipeline's updater. If never called, this
  // pass or pipeline inherits the active updater of its enclosing scope (or
  // uses default subbyte packing at the top level). When both an enclosing and
  // inner pass/pipeline call SetLayoutUpdater, the innermost explicit setting
  // wins. Note that HloModulePass subclasses overriding UpdateLayout(Shape*)
  // virtually take precedence over this callback for themselves unless they
  // delegate to HloModulePass::UpdateLayout.
  virtual void SetLayoutUpdater(LayoutUpdater layout_updater) {
    layout_updater_ = std::move(layout_updater);
  }

  // If an HloPassMetadata has previously been created, it adds a (key, value)
  // pair metric if none was already set or updates the existing value.
  // If an HloPassMetadata doesn't exist, it simply returns.
  static void SetKVMetric(HloModule* module, absl::string_view key,
                          int64_t value) {
    auto status = module->metadata()->set_key_value_metric(key, value);
    if (!status.ok()) {
      // Only logging since this should not crash the application.
      // It usually means the pass was invoked on its own.
      LOG(WARNING) << "Failed to set stat: " << status;
    }
  }

 protected:
  // RAII guard that binds the effective LayoutUpdater onto `module` and the
  // current thread's active pass binding for the duration of a pass execution
  // (Run or RunOnChangedComputations).
  class ScopedLayoutUpdater {
   public:
    ScopedLayoutUpdater(const HloPassInterface* pass, HloModule* module);
    ~ScopedLayoutUpdater();

    ScopedLayoutUpdater(const ScopedLayoutUpdater&) = delete;
    ScopedLayoutUpdater& operator=(const ScopedLayoutUpdater&) = delete;

   private:
    HloModule* module_;
    const LayoutUpdater* prev_module_updater_;
    const HloPassInterface* prev_pass_;
    const LayoutUpdater* prev_pass_updater_;
  };

  const LayoutUpdater* EffectiveLayoutUpdater() const;

  virtual absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) = 0;

 private:
  std::optional<LayoutUpdater> layout_updater_;
};

// Base class for passes which are module-scoped.
class HloModulePass : public HloPassInterface {
 public:
  // Updates the backend layout after a shape change.
  //
  // This pass inherits an updater only while it is the innermost pass running
  // on the calling thread. A nested Run() on the same module establishes its
  // own binding, but calling UpdateLayout() directly on a worker thread uses
  // this pass's explicit updater or the default subbyte packing.
  virtual void UpdateLayout(Shape* shape) {
    if (const LayoutUpdater* updater = EffectiveLayoutUpdater();
        updater != nullptr && *updater) {
      (*updater)(shape);
      return;
    }
    // CPU/GPU backends require shapes of subbyte types to be packed.
    ShapeUtil::UpdateElementSizeInBits(shape, /*pack_subbyte_types=*/true);
  }
};

}  // namespace xla

#endif  // XLA_HLO_PASS_HLO_PASS_INTERFACE_H_
