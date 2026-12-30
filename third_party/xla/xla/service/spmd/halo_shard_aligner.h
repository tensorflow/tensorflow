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

#ifndef XLA_SERVICE_SPMD_HALO_SHARD_ALIGNER_H_
#define XLA_SERVICE_SPMD_HALO_SHARD_ALIGNER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla::spmd {

// Aligns tiled dimensions just below a multiple of their partition count P up
// to `S_lo * P + 1` (shard size `S_lo + 1`) when doing so strictly reduces net
// `S_lo` / `S_lo + 1` shard-size transitions under XLA's uniform `ceil(D / P)`
// layout. Entry parameter and module root shapes remain unchanged.
class HaloShardAligner : public HloModulePass {
 public:
  struct Options {
    // When true, align a `while` loop only if its converged sub-plan (body,
    // condition, and loop entry/exit boundary resizes) is strictly net-positive
    // on its own, rather than allowing promotion that only pays off by
    // eliminating transitions in surrounding code.
    bool require_profitable_while_loops = false;
  };

  HaloShardAligner() = default;
  explicit HaloShardAligner(const Options& options) : options_(options) {}

  absl::string_view name() const override { return "halo-shard-aligner"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  Options options_;
};

}  // namespace xla::spmd

#endif  // XLA_SERVICE_SPMD_HALO_SHARD_ALIGNER_H_
