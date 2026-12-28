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

#include "xla/backends/gpu/hlo/transforms/post_canonicalization_checker.h"

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/transforms/hlo_invariant_checker.h"
#include "xla/hlo/utils/hlo_invariants.h"

namespace xla::gpu {
namespace {

const HloPassFactory* const kPostCanonicalizationCheckerRegistration =
    RegisterHloPassFactory<DefaultHloPassFactory<PostCanonicalizationChecker>>(
        PostCanonicalizationChecker::kName);

HloInvariants MakePostCanonicalizationInvariants() {
  return HloInvariants{
      .forbidden_opcodes = {
          HloOpcode::kAsyncUpdate,         // Unsupported on GPU
          HloOpcode::kBatchNormGrad,       // BatchNormExpander
          HloOpcode::kBatchNormInference,  // BatchNormExpander
          HloOpcode::kBatchNormTraining,   // BatchNormExpander
          HloOpcode::kCholesky,            // CholeskyExpander
          HloOpcode::kDotGeneral,          // Unsupported on GPU
          HloOpcode::kDynamicReshape,      // DynamicPadder
          HloOpcode::kGetDimensionSize,    // DynamicPadder
          HloOpcode::kLogistic,            // LogisticExpander
          HloOpcode::kRng,                 // RngExpander
          HloOpcode::kRngBitGenerator,     // RngBitGeneratorExpander
          HloOpcode::kSelectAndScatter,    // SelectAndScatterExpander
          HloOpcode::kSetDimensionSize,    // DynamicPadder
          HloOpcode::kShuffle,             // ShuffleExpander
          HloOpcode::kStochasticConvert,   // StochasticConvertDecomposer
          HloOpcode::kTopK,                // TopkDecomposer
      },
      .instruction_invariants = {
          NoStableSortInvariant(),
          SimplifiedGatherInvariant(),
          SimplifiedScatterInvariant(),
      },
      .execution_threads = {
          HloInstruction::kMainExecutionThread,
          HloInstruction::kParallelExecutionThread,
      },
  };
}

}  // namespace

PostCanonicalizationChecker::PostCanonicalizationChecker()
    : HloInvariantChecker(kName, MakePostCanonicalizationInvariants()) {}

}  // namespace xla::gpu
