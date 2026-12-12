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

#ifndef XLA_CORE_HOST_OFFLOADING_HLO_HOST_DEVICE_TYPE_CALL_WRAPPER_H_
#define XLA_CORE_HOST_OFFLOADING_HLO_HOST_DEVICE_TYPE_CALL_WRAPPER_H_

#include <functional>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Wraps host instructions annotated as host compute into calls and annotates
// the device type as host.
class HloHostDeviceTypeCallWrapper : public HloModulePass {
 public:
  struct Options {
    // Function that sets the device type of the instruction to host.
    // Implementation of the function is device specific.
    std::function<absl::Status(HloInstruction*)> set_backend_config_fn;
    // Function that clears the device type from the backend config.
    std::function<absl::Status(HloInstruction*)>
        clear_backend_config_device_type;
    // If true, only inline calls that are annotated as host compute or contain
    // host compute instructions.
    bool inline_only_host_computations = false;
  };

  explicit HloHostDeviceTypeCallWrapper(const Options& options)
      : options_(options) {}

  absl::string_view name() const override {
    return "hlo_host_device_type_call_wrapper";
  }

  // Materializes constants on the host computation to avoid unnecessary device
  // to host transfers. Dead parameters are removed together with their call
  // operands. If the called computation has multiple callers, clones it before
  // mutating so other callers are unaffected. The clone shares its nested
  // subcomputations (e.g., `while` bodies) with the original, so a caller that
  // needs those to have a single caller must flatten the call graph afterwards.
  //
  // Returns an updated call instruction/computation that does not contain
  // constant operands/parameters. Returns `call` itself, without cloning, when
  // there is nothing to materialize or remove. Otherwise, the returned call may
  // target a clone, so callers must re-read `called_computation()` from it.
  static absl::StatusOr<HloCallInstruction*>
  MaterializeConstantsOnHostComputation(HloCallInstruction* call);

  // Removes tuple parameter/operands from the call instruction. Each used leaf
  // of a tuple parameter becomes a separate parameter of the called
  // computation. Parameters of the called computation that are dead (including
  // ones that were already dead before this transformation) are removed
  // together with their call operands. If the called computation has multiple
  // callers, clones it before mutating so other callers are unaffected. The
  // clone shares its nested subcomputations (e.g. `while` bodies) with the
  // original, so a caller that needs those to have a single caller must flatten
  // the call graph afterwards.
  //
  // Returns an updated call instruction/computation that does not contain
  // tuple parameters/operands. The returned call may target a clone, so
  // callers must re-read `called_computation()` from it.
  static absl::StatusOr<HloCallInstruction*> RemoveTupleParameters(
      HloCallInstruction* call);

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  Options options_;
};

}  // namespace xla

#endif  // XLA_CORE_HOST_OFFLOADING_HLO_HOST_DEVICE_TYPE_CALL_WRAPPER_H_
