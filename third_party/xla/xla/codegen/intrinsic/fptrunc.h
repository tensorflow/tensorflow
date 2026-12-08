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

#ifndef XLA_CODEGEN_INTRINSIC_FPTRUNC_H_
#define XLA_CODEGEN_INTRINSIC_FPTRUNC_H_

#include <cstdint>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Value.h"
#include "xla/codegen/intrinsic/intrinsic.h"
#include "xla/codegen/intrinsic/type.h"
#include "xla/xla_data.pb.h"

namespace xla::codegen::intrinsics {

// XLA intrinsic for truncating floating point values (scalars and vectors).
class FpTrunc : public Intrinsic<FpTrunc> {
 public:
  static constexpr absl::string_view kName = "fptrunc";
  static constexpr bool kLastArgIsReturnType = true;
  static constexpr int8_t kNumArgs = 2;  // Second arg is the return type.

  static bool IsSupported(absl::string_view /*features*/,
                          llvm::ArrayRef<Type> types) {
    if (!HasSupportedFloatCastWidth(types)) {
      return false;
    }
    const PrimitiveType src = types[0].element_type();
    const PrimitiveType dst = types[1].element_type();
    if (src == F32 && dst == BF16) {
      return true;
    }
    return (src == F16 || src == BF16 || src == F32 || src == F64) &&
           GetByteFloatSemantics(dst) != nullptr;
  }

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features = "") {
    std::vector<std::vector<Type>> supported_types = {
        {Type::S(xla::F32), Type::S(xla::BF16)},
        {Type::V(xla::F32, 2), Type::V(xla::BF16, 2)},
        {Type::V(xla::F32, 4), Type::V(xla::BF16, 4)},
        {Type::V(xla::F32, 8), Type::V(xla::BF16, 8)},
        {Type::V(xla::F32, 16), Type::V(xla::BF16, 16)},
    };

    // Handle all Fxx -> F8 conversions.
    supported_types.reserve(supported_types.size() + kF8Types.size() * 4 * 5);
    for (PrimitiveType fx_type : {F16, BF16, F32, F64}) {
      for (PrimitiveType f8_type : kF8Types) {
        supported_types.push_back({Type::S(fx_type), Type::S(f8_type)});
        for (int8_t vector_width : {2, 4, 8, 16}) {
          supported_types.push_back(
              {Type::V(fx_type, vector_width), Type::V(f8_type, vector_width)});
        }
      }
    }
    return supported_types;
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(llvm::Module* module,
                                                          Type from, Type to);
};

}  // namespace xla::codegen::intrinsics

#endif  // XLA_CODEGEN_INTRINSIC_FPTRUNC_H_
