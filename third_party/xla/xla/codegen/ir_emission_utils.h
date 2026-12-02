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

#ifndef XLA_CODEGEN_IR_EMISSION_UTILS_H_
#define XLA_CODEGEN_IR_EMISSION_UTILS_H_

#include <functional>
#include <string>

#include "absl/status/statusor.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "xla/codegen/hlo_fusion_utils.h"  // IWYU pragma: export
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/buffer_assignment.h"
#include "xla/shape_util.h"

namespace xla {

// Returns whether the fusion represented by 'fusion_adaptor' can be emitted
// with the dynamic update slice in-place emitter. If 'fusion_adaptor'
// represents a single fusion computation, 'fusion' should provide the fusion
// instruction corresponding to that fusion computation. 'get_allocation_slice'
// is a callback for getting the allocated buffer slice, given an instruction
// and a shape index. This is ignored in case 'fusion' is a nullptr.
absl::StatusOr<bool> CanEmitFusedDynamicUpdateSliceInPlace(
    const HloFusionAdaptor& fusion_adaptor,
    std::function<absl::StatusOr<BufferAllocation::Slice>(
        const HloInstruction* instr, const ShapeIndex& index)>
        get_allocation_slice,
    const HloInstruction* fusion = nullptr);

// Same as above, but uses the buffer assignment to get the allocated buffer
// slices.
absl::StatusOr<bool> CanEmitFusedDynamicUpdateSliceInPlace(
    const HloFusionAdaptor& fusion_adaptor,
    const BufferAssignment* buffer_assignment, const HloInstruction* fusion);

}  // namespace xla

namespace mlir {
namespace detail {

// Returns a string representation of the given MLIR entity.
template <typename T>
std::string MlirToString(const T& value) {
  std::string result;
  llvm::raw_string_ostream os(result);
  value.print(os);
  return result;
}

}  // namespace detail

// ADL for mlir types for absl::StrFormat and friends.
template <typename Sink>
void AbslStringify(Sink& sink, const mlir::Value& value) {
  sink.Append(detail::MlirToString(value));
}

template <typename Sink>
void AbslStringify(Sink& sink, const mlir::Type& value) {
  sink.Append(detail::MlirToString(value));
}

template <typename Sink>
void AbslStringify(Sink& sink, const mlir::Attribute& value) {
  sink.Append(detail::MlirToString(value));
}

}  // namespace mlir

#endif  // XLA_CODEGEN_IR_EMISSION_UTILS_H_
