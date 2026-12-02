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

#ifndef XLA_BACKENDS_CPU_CODEGEN_WORK_DIMENSIONS_UTIL_H_
#define XLA_BACKENDS_CPU_CODEGEN_WORK_DIMENSIONS_UTIL_H_

#include <cstdint>

#include "absl/status/statusor.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/shape.h"

namespace xla::cpu {

// Resolves the CPU fusion hero for `instr`, returning the unique `kConcatenate`
// hero when reachable through supported elementwise or bitcast intermediates,
// or `instr` itself for standard loop emission.
HloInstructionAdaptor FindCpuNonTrivialHero(const HloInstructionAdaptor& instr);
const HloInstruction& FindCpuNonTrivialHero(const HloInstruction& instr);

// If `fusion` is a `kLoop` or `kOutput` fusion dispatched to
// `ConcatenateFusionKernelEmitter`, returns its `kConcatenate` hero
// instruction; otherwise returns `nullptr`.
const HloInstruction* FindCpuConcatenateFusionHero(
    const HloFusionInstruction& fusion);

// Builds the `HloFusionSpec` used by CPU `kLoop`/`kOutput`, concatenate, and
// dynamic update slice fusion emitters. Requires `fusion.fusion_kind()` to be
// `kLoop` or `kOutput`.
HloFusionSpec GetCpuLoopFusionSpec(const HloFusionInstruction& fusion);

// Returns whether `fusion_spec` should be routed to
// `DynamicUpdateSliceKernelEmitter` on CPU.
absl::StatusOr<bool> CanEmitCpuDynamicUpdateSliceFusion(
    const HloFusionSpec& fusion_spec);

// Returns the requested workgroup count (the saturating product of
// `outer_dimension_partitions` in `fusion`'s backend config, or 1 if unset or
// if any entry is nonpositive).
int64_t GetCpuFusionWorkGroupCount(const HloFusionInstruction& fusion);

// Returns the maximum number of packed sub byte elements sharing one storage
// byte across all array subshapes of `shape` (for example 2 for 4 bit types,
// 4 for 2 bit types, or 1 when no packed sub byte array is present).
int64_t GetMaxSubByteElementsPerByte(const Shape& shape);

// Controls how `GetCpuWorkDimensions` handles packed sub byte outputs.
enum class SubByteWorkGroupPolicy {
  // Round the split tile size up to the byte packing factor so distinct
  // workgroups never share a storage byte.
  kAlignTileToByte,
  // Clamp execution to a single workgroup when packed sub byte outputs exist.
  kForceSingleWorkGroup,
};

// Partitions `indexing_shape` across `requested_work_groups` along leading
// physical dimensions, handling packed sub byte `output_shape` arrays according
// to `sub_byte_policy`.
WorkDimensions GetCpuWorkDimensions(
    const Shape& indexing_shape, const Shape& output_shape,
    int64_t requested_work_groups,
    SubByteWorkGroupPolicy sub_byte_policy =
        SubByteWorkGroupPolicy::kAlignTileToByte);

WorkDimensions GetCpuLoopWorkDimensions(const HloFusionInstruction& fusion,
                                        const HloFusionSpec& fusion_spec);

WorkDimensions GetCpuConcatenateWorkDimensions(
    const HloFusionInstruction& fusion, const HloFusionSpec& fusion_spec);

WorkDimensions GetCpuDynamicUpdateSliceWorkDimensions(
    const HloFusionInstruction& fusion, const HloFusionSpec& fusion_spec);

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_CODEGEN_WORK_DIMENSIONS_UTIL_H_
