/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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

#include <algorithm>
#include <cstdint>
#include <limits>

#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/xla_builder.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"

namespace tensorflow {
namespace {

int ClampToInt(int64_t value) {
  constexpr int64_t kMin = std::numeric_limits<int>::min();
  constexpr int64_t kMax = std::numeric_limits<int>::max();
  return static_cast<int>(std::clamp(value, kMin, kMax));
}

class XlaReducePrecisionOp : public XlaOpKernel {
 public:
  explicit XlaReducePrecisionOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    int64_t exponent_bits = 0;
    int64_t mantissa_bits = 0;
    OP_REQUIRES_OK(ctx, ctx->GetAttr("exponent_bits", &exponent_bits));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("mantissa_bits", &mantissa_bits));
    exponent_bits_ = ClampToInt(exponent_bits);
    mantissa_bits_ = ClampToInt(mantissa_bits);
  }

  void Compile(XlaOpKernelContext* ctx) override {
    ctx->SetOutput(
        0, xla::ReducePrecision(ctx->Input(0), exponent_bits_, mantissa_bits_));
  }

 private:
  int exponent_bits_ = 0;
  int mantissa_bits_ = 0;
  XlaReducePrecisionOp(const XlaReducePrecisionOp&) = delete;
  void operator=(const XlaReducePrecisionOp&) = delete;
};

REGISTER_XLA_OP(Name("XlaReducePrecision"), XlaReducePrecisionOp);

}  // namespace
}  // namespace tensorflow
