/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include <array>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/lib/matrix.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/xla_data.pb.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tsl/platform/tensor_float_32_utils.h"

namespace tensorflow {
namespace {

constexpr std::array<DataType, 9> kEinsumTypes = {
    {DT_INT32, DT_INT64, DT_UINT64, DT_HALF, DT_BFLOAT16, DT_FLOAT, DT_DOUBLE,
     DT_COMPLEX64, DT_COMPLEX128}};

xla::PrecisionConfig::Precision GetEinsumPrecision(DataType dtype) {
  return (dtype == DT_FLOAT && !tsl::tensor_float_32_execution_enabled())
             ? xla::PrecisionConfig::HIGHEST
             : xla::PrecisionConfig::DEFAULT;
}

class EinsumOp : public XlaOpKernel {
 public:
  explicit EinsumOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("equation", &equation_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    OP_REQUIRES(
        ctx, ctx->num_inputs() == 1 || ctx->num_inputs() == 2,
        absl::InvalidArgumentError(absl::StrCat(
            "Expected either 1 or 2 inputs, got: ", ctx->num_inputs())));
    if (ctx->num_inputs() == 1) {
      OP_REQUIRES(ctx, !absl::StrContains(equation_, ","),
                  absl::InvalidArgumentError(absl::StrCat(
                      "Expected equation without ',' for unary einsum, got: ",
                      equation_)));
      ctx->SetOutput(0, xla::Einsum(ctx->Input(0), equation_));
      return;
    }
    ctx->SetOutput(0, xla::Einsum(ctx->Input(0), ctx->Input(1), equation_,
                                  GetEinsumPrecision(ctx->input_type(0))));
  }

 private:
  std::string equation_;
  EinsumOp(const EinsumOp&) = delete;
  void operator=(const EinsumOp&) = delete;
};

class XlaEinsumOp : public XlaOpKernel {
 public:
  explicit XlaEinsumOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("equation", &equation_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    ctx->SetOutput(0, xla::Einsum(ctx->Input(0), ctx->Input(1), equation_,
                                  GetEinsumPrecision(ctx->input_type(0))));
  }

 private:
  std::string equation_;
  XlaEinsumOp(const XlaEinsumOp&) = delete;
  void operator=(const XlaEinsumOp&) = delete;
};

REGISTER_XLA_OP(Name("XlaEinsum").TypeConstraint("T", kEinsumTypes),
                XlaEinsumOp);
REGISTER_XLA_OP(Name("Einsum").TypeConstraint("T", kEinsumTypes), EinsumOp);

}  // namespace
}  // namespace tensorflow
