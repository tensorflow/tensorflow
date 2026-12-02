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

#ifndef XLA_SERVICE_CPU_IR_EMISSION_UTILS_H_
#define XLA_SERVICE_CPU_IR_EMISSION_UTILS_H_

#include <cstdint>

#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/codegen/device_spec.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/shape.h"

namespace xla {
namespace cpu {

bool PotentiallyImplementedAsEigenConvolution(
    const HloInstruction& convolution,
    const TargetMachineFeatures& target_machine_features);

bool CanUseEigenConvolution(
    const HloInstruction& convolution,
    const TargetMachineFeatures& target_machine_features);

// Computes the minimum alignment guaranteed for a tensor of shape `shape` on
// the target machine.
int64_t GetMinimumAlignmentForArray(
    const Shape& shape, const TargetMachineFeatures& target_machine_features);

// Returns true if no thunks are emitted for `hlo`: its semantics are encoded by
// buffer assignment, by the schedule, or by constants owned by the executable.
bool EmitsNoThunks(const HloInstruction& hlo);

// Returns true if `instruction` is a fusion whose root is `kScatter` (routed to
// `CpuScatterFusion` in CPU thunk emission).
bool IsCpuScatterFusion(const HloInstruction& instruction);

// Returns true if `scatter`'s `to_apply` computation ignores all destination
// accumulator parameters and purely overwrites each target element.
bool IsCpuScatterOverwrite(const HloScatterInstruction& scatter);

// Returns true if multi workgroup execution of non unique `scatter` lowers to a
// direct integer `llvm.atomicrmw` instruction rather than a compare and swap
// loop.
bool IsCpuScatterDirectAtomicRmw(const HloScatterInstruction& scatter);

// Returns the maximum deterministic workgroup count in `[1, max(1,
// num_updates)]` that `ParallelTaskAssigner` may assign to `fusion` before
// `CopyInsertion` and `BufferAssignment` (via `IsScatterDeterministic`, while
// keeping non unique floating point scatters on one workgroup) so CPU scatter
// execution stays bitwise reproducible across runs.
int64_t GetCpuScatterMaxWorkGroups(const HloFusionInstruction& fusion,
                                   int64_t requested_workgroups,
                                   const CpuDeviceSpec& cpu_device_spec);

// Returns the active workgroup count in `[1, max(1, num_updates)]` for a CPU
// scatter fusion, checking simplified scatter layout, exclusive operand
// parameters, byte addressable operand types, variadic index uniqueness, and
// target atomic bit widths. Assumes non overlapping buffer assignment slices
// from `CopyInsertion`, and returns 1 when multi workgroup emission is
// unsupported.
int64_t GetCpuScatterEffectiveWorkGroups(const HloFusionInstruction& fusion,
                                         const CpuDeviceSpec& cpu_device_spec);

}  // namespace cpu
}  // namespace xla

#endif  // XLA_SERVICE_CPU_IR_EMISSION_UTILS_H_
