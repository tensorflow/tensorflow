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

#include "xla/backends/gpu/hlo/utils/hlo_utils.h"

#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/collective_ops_utils.h"

namespace xla::gpu {

bool IsCustomCallToTopK(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kTopKCustomCallTarget;
}

bool EmitsNoThunks(const HloInstruction& hlo) {
  switch (hlo.opcode()) {
    // The module is already scheduled, so instructions that only order other
    // instructions are no-ops.
    case HloOpcode::kAddDependency:
    case HloOpcode::kAfterAll:
    // Their semantics are encoded by buffer assignment.
    case HloOpcode::kBitcast:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kParameter:
    case HloOpcode::kTuple:
    // Constants are emitted as globals that are initialized when the
    // executable is loaded.
    case HloOpcode::kConstant:
      return true;
    case HloOpcode::kCustomCall:
      return hlo.custom_call_target() == kNopCustomCallTarget ||
             hlo.custom_call_target() == kPinCustomCallTarget ||
             hlo.custom_call_target() == kUnpinCustomCallTarget ||
             hlo.custom_call_target() == kCreateBufferCustomCallTarget;
    default:
      return false;
  }
}

}  // namespace xla::gpu
