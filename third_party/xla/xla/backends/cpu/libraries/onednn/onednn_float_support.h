/* Copyright 2023 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_CPU_LIBRARIES_ONEDNN_ONEDNN_FLOAT_SUPPORT_H_
#define XLA_BACKENDS_CPU_LIBRARIES_ONEDNN_ONEDNN_FLOAT_SUPPORT_H_

#include <cstdint>

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/float_support.h"

namespace xla {
namespace cpu {

class OneDnnFloatSupport : public FloatSupport {
 public:
  using CallLibraryChecker = std::function<bool(const HloInstruction& hlo)>;

  explicit OneDnnFloatSupport(PrimitiveType low_precision_type,
                              CallLibraryChecker call_library_for_instruction)
      : FloatSupport(low_precision_type),
        call_library_for_instruction_(call_library_for_instruction) {}

  bool SupportsLowPrecisionOperand(const HloInstruction& hlo,
                                   int64_t operand_index) const override {
    return FloatSupport::SupportsLowPrecisionOperand(hlo, operand_index) ||
           IsSupported(hlo);
  }

  bool SupportsLowPrecisionOutput(const HloInstruction& hlo) const override {
    return FloatSupport::SupportsLowPrecisionOutput(hlo) || IsSupported(hlo);
  }

  bool ShouldSkipInstruction(const HloInstruction& hlo) const override {
    return (hlo.opcode() == HloOpcode::kReduce ||
            hlo.opcode() == HloOpcode::kReduceWindow) &&
           call_library_for_instruction_(hlo);
  }

  bool ShouldSkipComputationsOf(const HloInstruction& hlo) const override {
    return (hlo.opcode() == HloOpcode::kReduce ||
            hlo.opcode() == HloOpcode::kReduceWindow) &&
           call_library_for_instruction_(hlo);
  }

 private:
  bool IsSupported(const HloInstruction& hlo) const;
  // Performs early check for things that cannot be delayed becuase some later
  // passes may change the shape of dot inputs.
  bool DotSupported(const HloInstruction& hlo) const;

  CallLibraryChecker call_library_for_instruction_;
};
}  // namespace cpu
}  // namespace xla

#endif  // XLA_BACKENDS_CPU_LIBRARIES_ONEDNN_ONEDNN_FLOAT_SUPPORT_H_
