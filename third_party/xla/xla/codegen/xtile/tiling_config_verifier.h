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

#ifndef XLA_CODEGEN_XTILE_TILING_CONFIG_VERIFIER_H_
#define XLA_CODEGEN_XTILE_TILING_CONFIG_VERIFIER_H_

#include "absl/status/status.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"

namespace xla::xtile {

// Checks anchor references and tile sizes against the fusion body. Tiling
// analysis separately checks whether the tiles can propagate through the body.
absl::Status VerifyTilingConfig(const HloComputation& fusion,
                                const TilingConfig& config);

// Rejects mixed formats. Leaves legacy-only configs to their consumers.
absl::Status VerifyTilingConfig(const HloComputation& fusion,
                                const BlockLevelFusionConfig& config);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_TILING_CONFIG_VERIFIER_H_
