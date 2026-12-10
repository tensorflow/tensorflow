/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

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

// Native XLA implementations of simple unary Ops

#include <array>
#include <cmath>

#include "absl/status/statusor.h"
#include "tensorflow/compiler/tf2xla/xla_helpers.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/lib/constants.h"
#include "xla/hlo/builder/lib/math.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"

namespace tensorflow {
namespace {

constexpr std::array<DataType, 7> kReciprocalGpuTypes = {
    {DT_HALF, DT_FLOAT, DT_DOUBLE, DT_BFLOAT16, DT_INT64, DT_COMPLEX64,
     DT_COMPLEX128}};

#define XLAJIT_MAKE_UNARY(NAME, COMPUTATION)                           \
  class NAME##Op : public XlaOpKernel {                                \
   public:                                                             \
    explicit NAME##Op(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {} \
    void Compile(XlaOpKernelContext* ctx) override {                   \
      xla::XlaBuilder* b = ctx->builder();                             \
      (void)b;                                                         \
      xla::XlaOp x = ctx->Input(0);                                    \
      xla::XlaOp y = COMPUTATION;                                      \
      ctx->SetOutput(0, y);                                            \
    }                                                                  \
  };                                                                   \
  REGISTER_XLA_OP(Name(#NAME), NAME##Op);

// We don't have kernels for all integer types, so we limit the supported types.
#define REGISTER_XLA_RECIPROCAL_OP(BUILDER, OP)                      \
  REGISTER_XLA_OP(BUILDER.TypeConstraint("T", kFloatAndComplexTypes) \
                      .Device(DEVICE_CPU_XLA_JIT),                   \
                  OP);                                               \
  REGISTER_XLA_OP(BUILDER.TypeConstraint("T", kReciprocalGpuTypes)   \
                      .Device(DEVICE_GPU_XLA_JIT),                   \
                  OP)

XLAJIT_MAKE_UNARY(ComplexAbs, xla::Abs(x));

XLAJIT_MAKE_UNARY(Angle, xla::Atan2(xla::Imag(x), xla::Real(x)));

XLAJIT_MAKE_UNARY(Conj, xla::Conj(x));

// Return x if x>0, otherwise -x.
XLAJIT_MAKE_UNARY(Abs, xla::Abs(x));
XLAJIT_MAKE_UNARY(Acos, xla::Acos(x));
// xla::Acosh computes log(x + sqrt((x + 1) * (x - 1))), which lands on the
// negative branch (Re < 0) for complex inputs with Re(x) <= 0. Compute
// log(x + sqrt(x + 1) * sqrt(x - 1)) directly for complex inputs to match the
// principal branch (Re >= 0) of chlo.acosh / C99 cacosh.
XLAJIT_MAKE_UNARY(
    Acosh,
    DataTypeIsComplex(ctx->input_type(0))
        ? xla::Log(xla::Add(
              x, xla::Mul(xla::Sqrt(xla::Add(x, xla::ScalarLike(x, 1))),
                          xla::Sqrt(xla::Sub(x, xla::ScalarLike(x, 1))))))
        : xla::Acosh(x));
XLAJIT_MAKE_UNARY(Asin, xla::Asin(x));
XLAJIT_MAKE_UNARY(Asinh, xla::Asinh(x));
XLAJIT_MAKE_UNARY(Atan, xla::Atan(x));
XLAJIT_MAKE_UNARY(Atanh, xla::Atanh(x));
XLAJIT_MAKE_UNARY(Ceil, xla::Ceil(x));
XLAJIT_MAKE_UNARY(Cos, xla::Cos(x));
XLAJIT_MAKE_UNARY(Cosh, xla::Cosh(x));
XLAJIT_MAKE_UNARY(Sin, xla::Sin(x));
XLAJIT_MAKE_UNARY(Tan, xla::Tan(x));
XLAJIT_MAKE_UNARY(Exp, xla::Exp(x));
XLAJIT_MAKE_UNARY(Expm1, xla::Expm1(x));
XLAJIT_MAKE_UNARY(Floor, xla::Floor(x));
XLAJIT_MAKE_UNARY(IsFinite, xla::IsFinite(x));
XLAJIT_MAKE_UNARY(IsInf, xla::IsInf(x));
XLAJIT_MAKE_UNARY(IsNan, xla::IsNan(x));
// Return 1/x
XLAJIT_MAKE_UNARY(Inv, xla::ScalarLike(x, 1) / x);
REGISTER_XLA_RECIPROCAL_OP(Name("Inv"), InvOp);
REGISTER_XLA_OP(Name("Reciprocal"), InvOp);
REGISTER_XLA_RECIPROCAL_OP(Name("Reciprocal"), InvOp);
XLAJIT_MAKE_UNARY(Log, xla::Log(x));
XLAJIT_MAKE_UNARY(Log1p, xla::Log1p(x));

XLAJIT_MAKE_UNARY(Invert, xla::Not(x));
XLAJIT_MAKE_UNARY(LogicalNot, xla::Not(x));
XLAJIT_MAKE_UNARY(PopulationCount,
                  xla::ConvertElementType(xla::PopulationCount(x), xla::U8));
XLAJIT_MAKE_UNARY(Neg, -x);

XLAJIT_MAKE_UNARY(Rint, xla::RoundToEven(x));

class RoundOp : public XlaOpKernel {
 public:
  explicit RoundOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {}
  void Compile(XlaOpKernelContext* ctx) override {
    xla::XlaOp x = ctx->Input(0);
    // Round on integers is a no-op; xla::RoundToEven rejects non-float types.
    if (DataTypeIsInteger(ctx->input_type(0))) {
      ctx->SetOutput(0, x);
    } else {
      ctx->SetOutput(0, xla::RoundToEven(x));
    }
  }
};
REGISTER_XLA_OP(Name("Round"), RoundOp);

XLAJIT_MAKE_UNARY(Rsqrt, xla::Rsqrt(x));

XLAJIT_MAKE_UNARY(Sigmoid, xla::Logistic(x));

// Returns NaN if x is NaN, 0 if x is 0, -1 if x < 0 and 1 if x > 0.
XLAJIT_MAKE_UNARY(Sign, xla::Sign(x));
XLAJIT_MAKE_UNARY(Sinh, xla::Sinh(x));

static xla::XlaOp Softplus(xla::XlaBuilder* b, xla::XlaOp features) {
  return b->ReportErrorOrReturn([&]() -> absl::StatusOr<xla::XlaOp> {
    TF_ASSIGN_OR_RETURN(auto shape, b->GetShape(features));
    xla::XlaOp threshold =
        Log(xla::Epsilon(b, shape.element_type())) + ScalarLike(features, 2.0);
    // Value above which exp(x) may overflow, but softplus(x) == x
    // is within machine epsilon.
    xla::XlaOp too_large = Gt(features, -threshold);
    // Value below which exp(x) may underflow, but softplus(x) == exp(x)
    // is within machine epsilon.
    xla::XlaOp too_small = Lt(features, threshold);
    xla::XlaOp features_exp = Exp(features);
    xla::XlaOp output =
        Select(too_large, features,
               Select(too_small, features_exp, Log1p(features_exp)));
    return output;
  });
}
XLAJIT_MAKE_UNARY(Softplus, Softplus(b, x));

// softsign(x) = x / (abs(x) + 1)
XLAJIT_MAKE_UNARY(Softsign, x / (xla::Abs(x) + xla::ScalarLike(x, 1.0)));
XLAJIT_MAKE_UNARY(Sqrt, xla::Sqrt(x));
XLAJIT_MAKE_UNARY(Square, x* x);
XLAJIT_MAKE_UNARY(Tanh, xla::Tanh(x));

class RealOp : public XlaOpKernel {
 public:
  explicit RealOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {}
  void Compile(XlaOpKernelContext* ctx) override {
    ctx->SetOutput(
        0, XlaHelpers::ConvertElementType(xla::Real(ctx->Input(0)),
                                          ctx->expected_output_dtype(0)));
  }
};
REGISTER_XLA_OP(Name("Real"), RealOp);

class ImagOp : public XlaOpKernel {
 public:
  explicit ImagOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {}
  void Compile(XlaOpKernelContext* ctx) override {
    ctx->SetOutput(
        0, XlaHelpers::ConvertElementType(xla::Imag(ctx->Input(0)),
                                          ctx->expected_output_dtype(0)));
  }
};
REGISTER_XLA_OP(Name("Imag"), ImagOp);

XLAJIT_MAKE_UNARY(Erf, xla::Erf(x));
XLAJIT_MAKE_UNARY(Erfc, xla::Erfc(x));
XLAJIT_MAKE_UNARY(Erfinv, xla::ErfInv(x));
// ndtri = sqrt(2) * erfinv(2 * x - 1)
XLAJIT_MAKE_UNARY(Ndtri, xla::ScalarLike(x, std::sqrt(2.0)) *
                             xla::ErfInv(xla::ScalarLike(x, 2.0) * x -
                                         xla::ScalarLike(x, 1.0)));
XLAJIT_MAKE_UNARY(Lgamma, xla::Lgamma(x));
XLAJIT_MAKE_UNARY(Digamma, xla::Digamma(x));
XLAJIT_MAKE_UNARY(BesselI0e, xla::BesselI0e(x));
XLAJIT_MAKE_UNARY(BesselI1e, xla::BesselI1e(x));
XLAJIT_MAKE_UNARY(BesselI0, xla::BesselI0e(x) * xla::Exp(xla::Abs(x)));
XLAJIT_MAKE_UNARY(BesselI1, xla::BesselI1e(x) * xla::Exp(xla::Abs(x)));

}  // namespace
}  // namespace tensorflow
