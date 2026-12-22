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

#ifndef XLA_HLO_PARALLEL_HLO_MODULE_LINKING_H_
#define XLA_HLO_PARALLEL_HLO_MODULE_LINKING_H_

#include <memory>

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parallel/hlo_linking_manifest.h"

namespace xla::parallel {

// Links `source_root_computation` and any cross-module callees mapped in
// `linking_manifest.stub_links` into `target_module`, replacing
// `target_module`'s entry computation and removing any now-dead computations.
// Returns the newly linked entry computation inside `target_module`.
//
// `source_root_computation` and all computations referenced in
// `linking_manifest.stub_links` must belong to modules other than
// `target_module`. If `source_root_computation` is its source module's entry
// computation, entry-level configs (layout, aliasing, buffer donors, frontend
// attributes) and module metadata are copied over while keeping
// `target_module`'s canonical ID (skipping metadata if an HLO pass is currently
// running on `target_module`). Returns an error on invalid arguments or
// call-graph cycles.
absl::StatusOr<HloComputation* absl_nonnull> LinkComputationInto(
    HloModule* absl_nonnull target_module,
    const HloLinkingManifest& linking_manifest,
    const HloComputation* absl_nonnull source_root_computation);

// Create a new module by linking computations starting from `root_computation`.
absl::StatusOr<std::unique_ptr<HloModule>> LinkComputation(
    const HloLinkingManifest& linking_manifest,
    const HloComputation* absl_nonnull root_computation);

}  // namespace xla::parallel

#endif  // XLA_HLO_PARALLEL_HLO_MODULE_LINKING_H_
