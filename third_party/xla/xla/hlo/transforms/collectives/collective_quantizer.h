/* Copyright 2024 The OpenXLA Authors.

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

#ifndef XLA_HLO_TRANSFORMS_COLLECTIVES_COLLECTIVE_QUANTIZER_H_
#define XLA_HLO_TRANSFORMS_COLLECTIVES_COLLECTIVE_QUANTIZER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Reduces the amount of data transferred in all-gather, all-to-all,
// collective-broadcast and collective-permute ops by exchanging the collectives
// with subsequent quantizations or type conversions to a narrower type as well
// as preceding dequantizations or type conversions to a wider type. When
// present, unary ops such as bitcasts, copies, reshapes and slices between
// collective and quantization/dequantiation/type conversion are shifted, i.e.
// transforms
//
//   collective --> unary --> quantization/type conversion
//
// into
//
//   quantization/type conversion --> collective --> unary
//
// and
//
//   dequantization/type conversion --> unary --> collective
//
// into
//
//   unary --> collective --> dequantization/type conversion.
//
// The bitcasts, copies and reshapes between an all-gather and a quantization or
// type conversion may additionally be used by reductions of all elements, or of
// their absolute values, to the minimum or maximum. These are replaced with a
// reduction of the operand of the all-gather followed by an all-reduce. The
// results are identical unless the operand contains NaNs, which the all-reduce
// is not guaranteed to propagate. As each all-reduce is an additional
// collective, the reductions are only replaced when the all-gather shrinks by
// a minimum number of bytes per reduction.
class CollectiveQuantizer : public HloModulePass {
 public:
  absl::string_view name() const override { return "collective-quantizer"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_COLLECTIVES_COLLECTIVE_QUANTIZER_H_
