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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_POST_CANONICALIZATION_CHECKER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_POST_CANONICALIZATION_CHECKER_H_

#include "absl/strings/string_view.h"
#include "xla/hlo/transforms/hlo_invariant_checker.h"

namespace xla::gpu {

// Read-only pass checking the HLO invariants that hold after GPU
// canonicalization, scoped to `main` and `parallel` GPU execution threads so
// host-offloaded computations are skipped. Registered in
// `HloPassRegistry::Global()` under `kName`.
class PostCanonicalizationChecker : public HloInvariantChecker {
 public:
  static constexpr absl::string_view kName =
      "gpu-post-canonicalization-checker";

  PostCanonicalizationChecker();
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_POST_CANONICALIZATION_CHECKER_H_
