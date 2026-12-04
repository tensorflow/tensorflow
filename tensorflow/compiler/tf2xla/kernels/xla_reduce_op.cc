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
#include "absl/strings/str_cat.h"
#include "tensorflow/compiler/tf2xla/xla_compiler.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/xla_builder.h"
#include "tensorflow/core/framework/attr_value.pb.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor_shape.h"

namespace tensorflow {
namespace {

class XlaReduceBaseOp : public XlaOpKernel {
 public:
  XlaReduceBaseOp(OpKernelConstruction* context, const char* input_name,
                  const char* init_name, bool is_variadic)
      : XlaOpKernel(context),
        input_name_(input_name),
        init_name_(init_name),
        is_variadic_(is_variadic) {
    OP_REQUIRES_OK(context, context->GetAttr("dimensions_to_reduce",
                                             &dimensions_to_reduce_));
    OP_REQUIRES_OK(context, context->GetAttr("reducer", &reducer_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    OP_REQUIRES(ctx, ctx->compiler() != nullptr,
                absl::InvalidArgumentError(
                    "XlaReduce requires a valid XlaCompiler context"));

    std::vector<xla::XlaOp> inputs;
    std::vector<TensorShape> input_shapes;
    std::vector<xla::XlaOp> init_values;
    std::vector<TensorShape> init_shapes;
    std::vector<DataType> arg_dtypes;

    if (is_variadic_) {
      OP_REQUIRES_OK(ctx, ctx->InputList(input_name_, &inputs, &input_shapes));
      OP_REQUIRES_OK(ctx,
                     ctx->InputList(init_name_, &init_values, &init_shapes));
      OP_REQUIRES(ctx, inputs.size() == init_values.size(),
                  absl::InvalidArgumentError(absl::StrCat(
                      "Mismatched number of inputs (", inputs.size(),
                      ") and init_values (", init_values.size(), ")")));
      OP_REQUIRES(ctx, !inputs.empty(),
                  absl::InvalidArgumentError(
                      "XlaVariadicReduce requires at least one input"));
      arg_dtypes.reserve(inputs.size());
      for (int i = 0; i < inputs.size(); ++i) {
        arg_dtypes.push_back(ctx->input_type(i));
      }
    } else {
      inputs.push_back(ctx->Input(input_name_));
      init_values.push_back(ctx->Input(init_name_));
      arg_dtypes.push_back(ctx->input_type(0));
    }

    const int num_inputs = inputs.size();
    std::vector<XlaCompiler::Argument> reducer_args(2 * num_inputs);
    for (int i = 0; i < num_inputs; ++i) {
      reducer_args[i].kind = XlaCompiler::Argument::kParameter;
      reducer_args[i].type = arg_dtypes[i];
      reducer_args[i].shape = TensorShape();
      reducer_args[num_inputs + i].kind = XlaCompiler::Argument::kParameter;
      reducer_args[num_inputs + i].type = arg_dtypes[i];
      reducer_args[num_inputs + i].shape = TensorShape();
    }

    XlaCompiler::CompileOptions compile_options;
    compile_options.use_tuple_arg = false;
    compile_options.always_return_tuple = (num_inputs > 1);
    compile_options.is_entry_computation = false;
    XlaCompiler::CompilationResult reducer_result;
    OP_REQUIRES_OK(
        ctx, ctx->compiler()->CompileFunction(compile_options, *reducer_,
                                              reducer_args, &reducer_result));

    if (num_inputs == 1) {
      ctx->SetOutput(
          0, xla::Reduce(inputs[0], init_values[0], *reducer_result.computation,
                         dimensions_to_reduce_));
      return;
    }

    xla::XlaOp reduced =
        xla::Reduce(ctx->builder(), inputs, init_values,
                    *reducer_result.computation, dimensions_to_reduce_);
    for (int i = 0; i < num_inputs; ++i) {
      ctx->SetOutput(i, xla::GetTupleElement(reduced, i));
    }
  }

 private:
  const char* input_name_;
  const char* init_name_;
  bool is_variadic_;
  std::vector<int64_t> dimensions_to_reduce_;
  const NameAttrList* reducer_ = nullptr;
};

class XlaReduceOp : public XlaReduceBaseOp {
 public:
  explicit XlaReduceOp(OpKernelConstruction* context)
      : XlaReduceBaseOp(context, "input", "init_value",
                        /*is_variadic=*/false) {}
};

class XlaVariadicReduceOp : public XlaReduceBaseOp {
 public:
  explicit XlaVariadicReduceOp(OpKernelConstruction* context)
      : XlaReduceBaseOp(context, "input", "init_value",
                        /*is_variadic=*/true) {}
};

class XlaVariadicReduceV2Op : public XlaReduceBaseOp {
 public:
  explicit XlaVariadicReduceV2Op(OpKernelConstruction* context)
      : XlaReduceBaseOp(context, "inputs", "init_values",
                        /*is_variadic=*/true) {}
};

REGISTER_XLA_OP(Name("XlaReduce"), XlaReduceOp);
REGISTER_XLA_OP(Name("XlaVariadicReduce"), XlaVariadicReduceOp);
REGISTER_XLA_OP(Name("XlaVariadicReduceV2"), XlaVariadicReduceV2Op);

}  // namespace
}  // namespace tensorflow
