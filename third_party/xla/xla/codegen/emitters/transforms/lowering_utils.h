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

#ifndef XLA_CODEGEN_EMITTERS_TRANSFORMS_LOWERING_UTILS_H_
#define XLA_CODEGEN_EMITTERS_TRANSFORMS_LOWERING_UTILS_H_

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"

namespace xla {
namespace emitters {

// Emits MLIR operations to convert float `value` (scalar or shaped) to integer
// type `dst_element_ty` (signed or unsigned), applying bounds clamping and
// mapping NaN to 0.
mlir::Value EmitFloatToIntConvertWithClamping(
    mlir::ImplicitLocOpBuilder& builder, mlir::Value value,
    mlir::FloatType src_fp_element_ty, mlir::IntegerType dst_element_ty,
    mlir::Type src_ty, mlir::Type dst_ty);

}  // namespace emitters
}  // namespace xla

#endif  // XLA_CODEGEN_EMITTERS_TRANSFORMS_LOWERING_UTILS_H_
