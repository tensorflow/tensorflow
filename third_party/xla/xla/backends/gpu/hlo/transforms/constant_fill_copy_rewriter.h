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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONSTANT_FILL_COPY_REWRITER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONSTANT_FILL_COPY_REWRITER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla::gpu {

// Replaces entry-computation copies of large scalar-constant or iota fill
// fusions with independent fills, looking through the same single-user bitcasts
// as CopyFusion. If a separate control successor forces a copy to run early,
// keep the copy for ordering and redirect its data users to a fresh fill.
// Leave ordinary copies for CopyFusion when the remaining data uses and
// copy control edges all lead to the same consumer.
// Run after CopyInsertion and before CopyFusion so the scheduler can
// initialize separate writable buffers independently.
class ConstantFillCopyRewriter : public HloModulePass {
 public:
  absl::string_view name() const override {
    return "constant-fill-copy-rewriter";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONSTANT_FILL_COPY_REWRITER_H_
