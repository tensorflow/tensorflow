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

// X-macro list of all XLA intrinsics registered in `IntrinsicFunctionLib` and
// lowered by `LowerXlaIntrinsicLibPass`.
//
// Define `XLA_INTRINSIC(INTRINSIC_CLASS, MLIR_OP)` before including this file.
// `XLA_INTRINSIC` is undefined automatically at the end of the file.

#ifndef XLA_INTRINSIC
#error "Define XLA_INTRINSIC(INTRINSIC_CLASS, MLIR_OP) before including."
#endif

XLA_INTRINSIC(Acos, mlir::math::AcosOp)
XLA_INTRINSIC(Asin, mlir::math::AsinOp)
XLA_INTRINSIC(Atan, mlir::math::AtanOp)
XLA_INTRINSIC(Cos, mlir::math::CosOp)
XLA_INTRINSIC(Cosh, mlir::math::CoshOp)
XLA_INTRINSIC(Erf, mlir::math::ErfOp)
XLA_INTRINSIC(Exp2, mlir::math::Exp2Op)
XLA_INTRINSIC(FpExt, mlir::arith::ExtFOp)
XLA_INTRINSIC(FpTrunc, mlir::arith::TruncFOp)
XLA_INTRINSIC(Rsqrt, mlir::math::RsqrtOp)
XLA_INTRINSIC(Sin, mlir::math::SinOp)
XLA_INTRINSIC(Sinh, mlir::math::SinhOp)
XLA_INTRINSIC(Tanh, mlir::math::TanhOp)
XLA_INTRINSIC(YnnExp, mlir::math::ExpOp)
XLA_INTRINSIC(YnnExpm1, mlir::math::ExpM1Op)
XLA_INTRINSIC(YnnLog, mlir::math::LogOp)
XLA_INTRINSIC(YnnLog1p, mlir::math::Log1pOp)
XLA_INTRINSIC(YnnPow, mlir::math::PowFOp)

#undef XLA_INTRINSIC
