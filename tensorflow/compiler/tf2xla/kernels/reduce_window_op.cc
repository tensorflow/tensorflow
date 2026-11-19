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
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "tensorflow/compiler/tf2xla/xla_compiler.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/literal.h"
#include "tensorflow/core/framework/attr_value.pb.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor_shape.h"

namespace tensorflow {
namespace {

class XlaReduceWindowOp : public XlaOpKernel {
 public:
  explicit XlaReduceWindowOp(OpKernelConstruction* context)
      : XlaOpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("computation", &computation_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    OP_REQUIRES(ctx, ctx->compiler() != nullptr,
                absl::InvalidArgumentError(
                    "XlaReduceWindow requires a valid XlaCompiler context"));

    std::vector<int64_t> window_dimensions;
    OP_REQUIRES_OK(ctx, ctx->ConstantInputAsIntVector("window_dimensions",
                                                      &window_dimensions));
    std::vector<int64_t> window_strides;
    OP_REQUIRES_OK(
        ctx, ctx->ConstantInputAsIntVector("window_strides", &window_strides));
    std::vector<int64_t> base_dilations;
    OP_REQUIRES_OK(
        ctx, ctx->ConstantInputAsIntVector("base_dilations", &base_dilations));
    std::vector<int64_t> window_dilations;
    OP_REQUIRES_OK(ctx, ctx->ConstantInputAsIntVector("window_dilations",
                                                      &window_dilations));

    xla::Literal padding_literal;
    OP_REQUIRES_OK(
        ctx, ctx->ConstantInputAsInt64Literal("padding", &padding_literal));
    OP_REQUIRES(
        ctx,
        padding_literal.shape().dimensions_size() == 2 &&
            padding_literal.shape().dimensions(1) == 2,
        absl::InvalidArgumentError("padding must be a 2D [N, 2] tensor"));

    const int64_t rank = padding_literal.shape().dimensions(0);
    std::vector<std::pair<int64_t, int64_t>> padding;
    padding.reserve(rank);
    for (int64_t i = 0; i < rank; ++i) {
      padding.emplace_back(padding_literal.Get<int64_t>({i, 0}),
                           padding_literal.Get<int64_t>({i, 1}));
    }

    const DataType dtype = ctx->input_type(0);
    XlaCompiler::Argument arg;
    arg.kind = XlaCompiler::Argument::kParameter;
    arg.type = dtype;
    arg.shape = TensorShape();

    XlaCompiler::CompileOptions compile_options;
    compile_options.use_tuple_arg = false;
    compile_options.always_return_tuple = false;
    compile_options.is_entry_computation = false;
    XlaCompiler::CompilationResult comp_result;
    OP_REQUIRES_OK(
        ctx, ctx->compiler()->CompileFunction(compile_options, *computation_,
                                              {arg, arg}, &comp_result));

    ctx->SetOutput(
        0, xla::ReduceWindowWithGeneralPadding(
               ctx->Input("input"), ctx->Input("init_value"),
               *comp_result.computation, window_dimensions, window_strides,
               base_dilations, window_dilations, padding));
  }

 private:
  const NameAttrList* computation_ = nullptr;
};

REGISTER_XLA_OP(Name("XlaReduceWindow")
                    .CompileTimeConstantInput("window_dimensions")
                    .CompileTimeConstantInput("window_strides")
                    .CompileTimeConstantInput("base_dilations")
                    .CompileTimeConstantInput("window_dilations")
                    .CompileTimeConstantInput("padding"),
                XlaReduceWindowOp);

}  // namespace
}  // namespace tensorflow
