/* Copyright 2018 The TensorFlow Authors. All Rights Reserved.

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

#include <cstdint>
#include <vector>

#include "absl/status/status.h"
#include "tensorflow/compiler/tf2xla/xla_compiler.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/lib/comparators.h"
#include "xla/hlo/builder/xla_builder.h"
#include "tensorflow/core/framework/attr_value.pb.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor_shape.h"

namespace tensorflow {
namespace {

class XlaSortOp : public XlaOpKernel {
 public:
  explicit XlaSortOp(OpKernelConstruction* context) : XlaOpKernel(context) {}

  void Compile(XlaOpKernelContext* context) override {
    xla::XlaOp result =
        xla::Sort({context->Input(0)},
                  xla::CreateScalarLtComputation({context->input_xla_type(0)},
                                                 context->builder()),
                  /*dimension=*/-1, /*is_stable=*/false);
    context->SetOutput(0, result);
  }
};

REGISTER_XLA_OP(Name("XlaSort"), XlaSortOp);

class XlaKeyValueSortOp : public XlaOpKernel {
 public:
  explicit XlaKeyValueSortOp(OpKernelConstruction* context)
      : XlaOpKernel(context) {}

  void Compile(XlaOpKernelContext* context) override {
    xla::XlaOp result = xla::Sort(
        {context->Input("keys"), context->Input("values")},
        xla::CreateScalarLtComputation(
            {context->InputXlaType("keys"), context->InputXlaType("values")},
            context->builder()));
    context->SetOutput(0, xla::GetTupleElement(result, 0));
    context->SetOutput(1, xla::GetTupleElement(result, 1));
  }
};

REGISTER_XLA_OP(Name("XlaKeyValueSort"), XlaKeyValueSortOp);

class XlaVariadicSortOp : public XlaOpKernel {
 public:
  explicit XlaVariadicSortOp(OpKernelConstruction* context)
      : XlaOpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("is_stable", &is_stable_));
    OP_REQUIRES_OK(context, context->GetAttr("comparator", &comparator_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    OP_REQUIRES(ctx, ctx->compiler() != nullptr,
                absl::InvalidArgumentError(
                    "XlaVariadicSort requires a valid XlaCompiler context"));

    std::vector<xla::XlaOp> inputs;
    std::vector<TensorShape> input_shapes;
    OP_REQUIRES_OK(ctx, ctx->InputList("inputs", &inputs, &input_shapes));
    OP_REQUIRES(ctx, !inputs.empty(),
                absl::InvalidArgumentError(
                    "XlaVariadicSort requires at least one input"));

    int64_t dimension = -1;
    OP_REQUIRES_OK(ctx, ctx->ConstantInputAsIntScalar("dimension", &dimension));

    const int num_inputs = inputs.size();
    std::vector<XlaCompiler::Argument> comp_args;
    comp_args.reserve(2 * num_inputs);
    for (int i = 0; i < num_inputs; ++i) {
      XlaCompiler::Argument arg;
      arg.kind = XlaCompiler::Argument::kParameter;
      arg.type = ctx->input_type(i);
      arg.shape = TensorShape();
      comp_args.push_back(arg);
      comp_args.push_back(arg);
    }

    XlaCompiler::CompileOptions compile_options;
    compile_options.use_tuple_arg = false;
    compile_options.always_return_tuple = false;
    compile_options.is_entry_computation = false;
    XlaCompiler::CompilationResult comparator_result;
    OP_REQUIRES_OK(
        ctx, ctx->compiler()->CompileFunction(compile_options, *comparator_,
                                              comp_args, &comparator_result));

    xla::XlaOp result = xla::Sort(inputs, *comparator_result.computation,
                                  dimension, is_stable_);
    if (num_inputs == 1) {
      ctx->SetOutput(0, result);
      return;
    }
    for (int i = 0; i < num_inputs; ++i) {
      ctx->SetOutput(i, xla::GetTupleElement(result, i));
    }
  }

 private:
  bool is_stable_ = false;
  const NameAttrList* comparator_ = nullptr;
};

REGISTER_XLA_OP(Name("XlaVariadicSort").CompileTimeConstantInput("dimension"),
                XlaVariadicSortOp);
}  // namespace
}  // namespace tensorflow
