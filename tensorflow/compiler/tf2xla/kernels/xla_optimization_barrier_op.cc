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

#include <vector>

#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/xla_builder.h"
#include "tensorflow/core/framework/op_kernel.h"

namespace tensorflow {
namespace {

class XlaOptimizationBarrierOp : public XlaOpKernel {
 public:
  explicit XlaOptimizationBarrierOp(OpKernelConstruction* ctx)
      : XlaOpKernel(ctx) {}

  void Compile(XlaOpKernelContext* ctx) override {
    const int num_inputs = ctx->num_inputs();
    std::vector<xla::XlaOp> inputs;
    inputs.reserve(num_inputs);
    for (int i = 0; i < num_inputs; ++i) {
      inputs.push_back(ctx->Input(i));
    }
    xla::XlaOp barrier =
        xla::OptimizationBarrier(xla::Tuple(ctx->builder(), inputs));
    for (int i = 0; i < num_inputs; ++i) {
      ctx->SetOutput(i, xla::GetTupleElement(barrier, i));
    }
  }

 private:
  XlaOptimizationBarrierOp(const XlaOptimizationBarrierOp&) = delete;
  void operator=(const XlaOptimizationBarrierOp&) = delete;
};

REGISTER_XLA_OP(Name("XlaOptimizationBarrier"), XlaOptimizationBarrierOp);

}  // namespace
}  // namespace tensorflow
