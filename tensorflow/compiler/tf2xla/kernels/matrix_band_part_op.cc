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

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/lib/constants.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor_shape.h"

namespace tensorflow {
namespace {

class MatrixBandPartOp : public XlaOpKernel {
 public:
  explicit MatrixBandPartOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {}

  void Compile(XlaOpKernelContext* ctx) override {
    const TensorShape input_shape = ctx->InputShape(0);
    const TensorShape num_lower_shape = ctx->InputShape(1);
    const TensorShape num_upper_shape = ctx->InputShape(2);
    OP_REQUIRES(ctx, TensorShapeUtils::IsMatrixOrHigher(input_shape),
                absl::InvalidArgumentError(absl::StrCat(
                    "input must be at least 2-dim, received shape: ",
                    input_shape.DebugString())));
    OP_REQUIRES(ctx, TensorShapeUtils::IsScalar(num_lower_shape),
                absl::InvalidArgumentError(
                    absl::StrCat("num_lower must be scalar, received shape: ",
                                 num_lower_shape.DebugString())));
    OP_REQUIRES(ctx, TensorShapeUtils::IsScalar(num_upper_shape),
                absl::InvalidArgumentError(
                    absl::StrCat("num_upper must be scalar, received shape: ",
                                 num_upper_shape.DebugString())));

    xla::XlaOp input = ctx->Input(0);
    if (input_shape.num_elements() == 0) {
      ctx->SetOutput(0, input);
      return;
    }

    const int rank = input_shape.dims();
    const int64_t m = input_shape.dim_size(rank - 2);
    const int64_t n = input_shape.dim_size(rank - 1);
    xla::XlaBuilder* b = ctx->builder();
    const xla::Shape index_shape = xla::ShapeUtil::MakeShape(xla::S64, {m, n});
    xla::XlaOp row_iota = xla::Iota(b, index_shape, /*iota_dimension=*/0);
    xla::XlaOp col_iota = xla::Iota(b, index_shape, /*iota_dimension=*/1);
    xla::XlaOp offset = xla::Sub(col_iota, row_iota);

    xla::XlaOp num_lower = xla::ConvertElementType(ctx->Input(1), xla::S64);
    xla::XlaOp num_upper = xla::ConvertElementType(ctx->Input(2), xla::S64);
    xla::XlaOp zero = xla::ConstantR0<int64_t>(b, 0);
    xla::XlaOp lower_ok =
        xla::Or(xla::Lt(num_lower, zero), xla::Le(xla::Neg(num_lower), offset));
    xla::XlaOp upper_ok =
        xla::Or(xla::Lt(num_upper, zero), xla::Le(offset, num_upper));
    xla::XlaOp indicator = xla::And(lower_ok, upper_ok);
    indicator = xla::BroadcastInDim(indicator, input_shape.dim_sizes(),
                                    {rank - 2, rank - 1});
    ctx->SetOutput(0, xla::Select(indicator, input, xla::ZerosLike(input)));
  }
};

REGISTER_XLA_OP(Name("MatrixBandPart"), MatrixBandPartOp);

}  // namespace
}  // namespace tensorflow
