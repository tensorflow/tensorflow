/* Copyright 2022 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/mlir/tools/mlir_interpreter/dialects/math.h"

#include <cmath>

#include "xla/mlir/tools/mlir_interpreter/dialects/cwise_math.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value_util.h"
#include "xla/mlir/tools/mlir_interpreter/framework/registration.h"

namespace mlir {
namespace interpreter {
namespace {

struct CopySign : CwiseFloat {
  template <typename T>
  static T Apply(T a, T b) {
    return std::copysign(a, b);
  }
};

}  // namespace

void RegisterMathOps(OpRegistry& registry) {
  registry.Register("math.absf", ApplyCwiseMap<Abs>);
  registry.Register("math.absi", ApplyCwiseMap<Abs>);
  registry.Register("math.atan", ApplyCwiseMap<ATan>);
  registry.Register("math.atan2", ApplyCwiseBinaryMap<ATan2>);
  registry.Register("math.cbrt", ApplyCwiseMap<Cbrt>);
  registry.Register("math.ceil", ApplyCwiseMap<Ceil>);
  registry.Register("math.copysign", ApplyCwiseBinaryMap<CopySign>);
  registry.Register("math.cos", ApplyCwiseMap<Cos>);
  registry.Register("math.ctlz", ApplyCwiseMap<Clz>);
  registry.Register("math.ctpop", ApplyCwiseMap<PopCount>);
  registry.Register("math.cttz", ApplyCwiseMap<Ctz>);
  registry.Register("math.erf", ApplyCwiseMap<Erf>);
  registry.Register("math.exp", ApplyCwiseMap<Exp>);
  registry.Register("math.exp2", ApplyCwiseMap<Exp2>);
  registry.Register("math.expm1", ApplyCwiseMap<ExpM1>);
  registry.Register("math.floor", ApplyCwiseMap<Floor>);
  registry.Register("math.ipowi", ApplyCwiseBinaryMap<Power>);
  registry.Register("math.log", ApplyCwiseMap<Log>);
  registry.Register("math.log10", ApplyCwiseMap<Log10>);
  registry.Register("math.log1p", ApplyCwiseMap<Log1P>);
  registry.Register("math.log2", ApplyCwiseMap<Log2>);
  registry.Register("math.powf", ApplyCwiseBinaryMap<Power>);
  registry.Register("math.round", ApplyCwiseMap<Round>);
  registry.Register("math.roundeven", ApplyCwiseMap<NearbyInt>);
  registry.Register("math.rsqrt", ApplyCwiseMap<RSqrt>);
  registry.Register("math.sin", ApplyCwiseMap<Sin>);
  registry.Register("math.sqrt", ApplyCwiseMap<Sqrt>);
  registry.Register("math.tan", ApplyCwiseMap<Tan>);
  registry.Register("math.tanh", ApplyCwiseMap<TanH>);
  registry.Register("math.trunc", ApplyCwiseMap<Trunc>);
}

}  // namespace interpreter
}  // namespace mlir
