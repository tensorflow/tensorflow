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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "tensorflow/compiler/tf2xla/type_util.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/literal.h"
#include "xla/xla_data.pb.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/types.pb.h"

namespace tensorflow {
namespace {

class XlaConvOp : public XlaOpKernel {
 public:
  explicit XlaConvOp(OpKernelConstruction* context) : XlaOpKernel(context) {
    std::string dnums_attr;
    OP_REQUIRES_OK(context, context->GetAttr("dimension_numbers", &dnums_attr));
    OP_REQUIRES(
        context, dnums_.ParsePartialFromString(dnums_attr),
        absl::InvalidArgumentError("Error parsing conv dimension numbers"));

    std::string precision_config_attr;
    OP_REQUIRES_OK(
        context, context->GetAttr("precision_config", &precision_config_attr));
    OP_REQUIRES(context,
                precision_config_.ParsePartialFromString(precision_config_attr),
                absl::InvalidArgumentError("Error parsing precision config"));

    if (context->HasAttr("batch_group_count")) {
      OP_REQUIRES_OK(
          context, context->GetAttr("batch_group_count", &batch_group_count_));
    }
    if (context->HasAttr("preferred_element_type")) {
      DataType preferred_dtype;
      OP_REQUIRES_OK(context, context->GetAttr("preferred_element_type",
                                               &preferred_dtype));
      xla::PrimitiveType preferred_type;
      OP_REQUIRES_OK(context,
                     DataTypeToPrimitiveType(preferred_dtype, &preferred_type));
      preferred_element_type_ = preferred_type;
    }
  }

  void Compile(XlaOpKernelContext* ctx) override {
    std::vector<int64_t> window_strides;
    OP_REQUIRES_OK(
        ctx, ctx->ConstantInputAsIntVector("window_strides", &window_strides));
    std::vector<int64_t> lhs_dilation;
    OP_REQUIRES_OK(
        ctx, ctx->ConstantInputAsIntVector("lhs_dilation", &lhs_dilation));
    std::vector<int64_t> rhs_dilation;
    OP_REQUIRES_OK(
        ctx, ctx->ConstantInputAsIntVector("rhs_dilation", &rhs_dilation));
    int64_t feature_group_count = 1;
    OP_REQUIRES_OK(ctx, ctx->ConstantInputAsIntScalar("feature_group_count",
                                                      &feature_group_count));

    xla::Literal padding_literal;
    OP_REQUIRES_OK(
        ctx, ctx->ConstantInputAsInt64Literal("padding", &padding_literal));
    OP_REQUIRES(
        ctx,
        padding_literal.shape().dimensions_size() == 2 &&
            padding_literal.shape().dimensions(1) == 2,
        absl::InvalidArgumentError("padding must be a 2D [N, 2] tensor"));

    const int64_t num_spatial_dims = padding_literal.shape().dimensions(0);
    std::vector<std::pair<int64_t, int64_t>> padding;
    padding.reserve(num_spatial_dims);
    for (int64_t i = 0; i < num_spatial_dims; ++i) {
      padding.emplace_back(padding_literal.Get<int64_t>({i, 0}),
                           padding_literal.Get<int64_t>({i, 1}));
    }

    ctx->SetOutput(0, xla::ConvGeneralDilated(
                          ctx->Input("lhs"), ctx->Input("rhs"), window_strides,
                          padding, lhs_dilation, rhs_dilation, dnums_,
                          feature_group_count, batch_group_count_,
                          &precision_config_, preferred_element_type_));
  }

 private:
  xla::ConvolutionDimensionNumbers dnums_;
  xla::PrecisionConfig precision_config_;
  int64_t batch_group_count_ = 1;
  std::optional<xla::PrimitiveType> preferred_element_type_;
};

REGISTER_XLA_OP(Name("XlaConv")
                    .CompileTimeConstantInput("window_strides")
                    .CompileTimeConstantInput("lhs_dilation")
                    .CompileTimeConstantInput("rhs_dilation")
                    .CompileTimeConstantInput("feature_group_count")
                    .CompileTimeConstantInput("padding"),
                XlaConvOp);

REGISTER_XLA_OP(Name("XlaConvV2")
                    .CompileTimeConstantInput("window_strides")
                    .CompileTimeConstantInput("lhs_dilation")
                    .CompileTimeConstantInput("rhs_dilation")
                    .CompileTimeConstantInput("feature_group_count")
                    .CompileTimeConstantInput("padding"),
                XlaConvOp);

}  // namespace
}  // namespace tensorflow
