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

#include "xla/hlo/pass/hlo_pass_interface.h"

#include <memory>
#include <string>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/logging.h"
#include "xla/xla.pb.h"

namespace xla {

namespace {

struct ActivePassLayoutUpdater {
  const HloPassInterface* pass = nullptr;
  const HloPassInterface::LayoutUpdater* updater = nullptr;
};

// Tracks the active pass-to-updater binding on the current thread so
// HloModulePass::UpdateLayout(Shape*) can read the module-scoped effective
// updater without mutating HloPassInterface (allowing stateless passes to run
// concurrently on distinct HloModule instances).
constinit thread_local ActivePassLayoutUpdater g_active_pass_layout_updater;

bool ShouldRunPass(HloModule* module, absl::string_view pass_name,
                   bool is_pipeline) {
  const DebugOptions& debug_options = module->config().debug_options();
  const std::string& starting_pass =
      debug_options.xla_run_hlo_passes_starting_from();
  if (starting_pass.empty() || module->hlo_passes_started()) {
    return true;
  }

  if (pass_name == starting_pass) {
    module->set_hlo_passes_started(true);
    VLOG(1) << "Starting HLO passes from " << starting_pass;
    return true;
  }

  // If the pass is a pipeline, we should go into the pipeline & skip individual
  // passes within the pipeline, not the pipeline itself.
  return is_pipeline;
}

}  // namespace

HloPassInterface::ScopedLayoutUpdater::ScopedLayoutUpdater(
    const HloPassInterface* pass, HloModule* module)
    : module_(module),
      prev_module_updater_(module->active_layout_updater_),
      prev_pass_(g_active_pass_layout_updater.pass),
      prev_pass_updater_(g_active_pass_layout_updater.updater) {
  const LayoutUpdater* effective_updater = pass->layout_updater_.has_value()
                                               ? &*pass->layout_updater_
                                               : prev_module_updater_;
  module_->active_layout_updater_ = effective_updater;
  g_active_pass_layout_updater = {pass, effective_updater};
}

HloPassInterface::ScopedLayoutUpdater::~ScopedLayoutUpdater() {
  module_->active_layout_updater_ = prev_module_updater_;
  g_active_pass_layout_updater = {prev_pass_, prev_pass_updater_};
}

const HloPassInterface::LayoutUpdater*
HloPassInterface::EffectiveLayoutUpdater() const {
  if (g_active_pass_layout_updater.pass == this) {
    return g_active_pass_layout_updater.updater;
  }
  return layout_updater_.has_value() ? &*layout_updater_ : nullptr;
}

absl::StatusOr<bool> HloPassInterface::Run(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  if (!ShouldRunPass(module, name(), IsPassPipeline())) {
    return false;
  }

  ScopedLayoutUpdater layout_updater_guard(this, module);
  auto* env = tsl::Env::Default();
  std::unique_ptr<tsl::ThreadNote> thread_note;
  thread_note = env->AddThreadNote(absl::StrCat("Running HLO pass on module ",
                                                module->name(), ": ", name()));
  return RunImpl(module, execution_threads);
}

}  // namespace xla
