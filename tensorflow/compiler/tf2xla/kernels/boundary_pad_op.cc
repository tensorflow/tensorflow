/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

// XLA lowerings of the BoundaryPad and BoundaryPadGrad ops. See
// tensorflow/core/kernels/image/boundary_pad_op.h for the TF kernels.

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "tensorflow/compiler/tf2xla/type_util.h"
#include "tensorflow/compiler/tf2xla/xla_helpers.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/lib/arithmetic.h"
#include "xla/hlo/builder/lib/constants.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/literal.h"
#include "xla/shape.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/platform/errors.h"

namespace tensorflow {
namespace {

enum class Mode { kCircular, kEdge };

absl::Status ParseMode(OpKernelConstruction* ctx, Mode* mode) {
  std::string mode_str;
  TF_RETURN_IF_ERROR(ctx->GetAttr("mode", &mode_str));
  if (mode_str == "CIRCULAR") {
    *mode = Mode::kCircular;
  } else if (mode_str == "EDGE") {
    *mode = Mode::kEdge;
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("mode must be either CIRCULAR or EDGE, got ", mode_str));
  }
  return absl::OkStatus();
}

// Same checks as the TF kernel: `size` is the unpadded dimension size.
absl::Status ValidatePadding(Mode mode, int64_t before, int64_t after,
                             int64_t size) {
  if (before < 0 || after < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "paddings must be non-negative: ", before, ", ", after));
  }
  if (mode == Mode::kCircular) {
    if (before > size || after > size) {
      return absl::InvalidArgumentError(absl::StrCat(
          "paddings must be no greater than the dimension size in CIRCULAR "
          "mode: ",
          before, ", ", after, " greater than ", size));
    }
  } else if (size == 0 && (before > 0 || after > 0)) {
    return absl::InvalidArgumentError(
        "cannot pad an empty dimension in EDGE mode");
  }
  return absl::OkStatus();
}

// Validates the common operand shapes and returns the paddings as an int64
// literal of shape [rank, 2].
absl::Status GetPaddings(XlaOpKernelContext* ctx, xla::Literal* pad_literal) {
  const TensorShape input_shape = ctx->InputShape("input");
  const TensorShape pad_shape = ctx->InputShape("paddings");
  if (!TensorShapeUtils::IsMatrix(pad_shape) || pad_shape.dim_size(1) != 2) {
    return errors::InvalidArgument("paddings must be a matrix with 2 columns: ",
                                   pad_shape.DebugString());
  }
  if (input_shape.dims() != pad_shape.dim_size(0)) {
    return errors::InvalidArgument(
        "The first dimension of paddings must be the rank of inputs",
        pad_shape.DebugString(), " ", input_shape.DebugString());
  }
  return ctx->ConstantInputAsInt64Literal("paddings", pad_literal);
}

// Returns `slice` (of size 1 in `dimno`) broadcast to size `count` in `dimno`.
absl::StatusOr<xla::XlaOp> RepeatInDim(xla::XlaBuilder* b, xla::XlaOp slice,
                                       int64_t dimno, int64_t count) {
  TF_ASSIGN_OR_RETURN(xla::Shape shape, b->GetShape(slice));
  std::vector<int64_t> out_dims(shape.dimensions().begin(),
                                shape.dimensions().end());
  out_dims[dimno] = count;
  std::vector<int64_t> broadcast_dims(out_dims.size());
  for (int64_t i = 0; i < out_dims.size(); ++i) broadcast_dims[i] = i;
  // BroadcastInDim expands the degenerate (size 1) dimension to `count`.
  return xla::BroadcastInDim(slice, out_dims, broadcast_dims);
}

class BoundaryPadOp : public XlaOpKernel {
 public:
  explicit BoundaryPadOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ParseMode(ctx, &mode_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    xla::Literal pad_literal;
    OP_REQUIRES_OK(ctx, GetPaddings(ctx, &pad_literal));
    const TensorShape input_shape = ctx->InputShape("input");

    xla::XlaBuilder* b = ctx->builder();
    xla::XlaOp accum = ctx->Input("input");
    // Each dimension is padded independently; padding a dimension does not
    // change the size of the others, so the original sizes remain valid.
    for (int64_t dimno = input_shape.dims() - 1; dimno >= 0; --dimno) {
      const int64_t before = pad_literal.Get<int64_t>({dimno, 0});
      const int64_t after = pad_literal.Get<int64_t>({dimno, 1});
      const int64_t size = input_shape.dim_size(dimno);
      OP_REQUIRES_OK(ctx, ValidatePadding(mode_, before, after, size));
      if (before == 0 && after == 0) continue;

      xla::XlaOp lhs_pad, rhs_pad;
      if (mode_ == Mode::kCircular) {
        // [1, 2, 3] padded by [2, 1] -> [2, 3 | 1, 2, 3 | 1].
        lhs_pad = xla::SliceInDim(accum, size - before, size, 1, dimno);
        rhs_pad = xla::SliceInDim(accum, 0, after, 1, dimno);
      } else {
        // [1, 2, 3] padded by [2, 1] -> [1, 1 | 1, 2, 3 | 3].
        auto lhs_or = RepeatInDim(
            b, xla::SliceInDim(accum, 0, 1, 1, dimno), dimno, before);
        OP_REQUIRES_OK(ctx, lhs_or.status());
        auto rhs_or = RepeatInDim(
            b, xla::SliceInDim(accum, size - 1, size, 1, dimno), dimno, after);
        OP_REQUIRES_OK(ctx, rhs_or.status());
        lhs_pad = *lhs_or;
        rhs_pad = *rhs_or;
      }
      accum = xla::ConcatInDim(b, {lhs_pad, accum, rhs_pad}, dimno);
    }
    ctx->SetOutput(0, accum);
  }

 private:
  Mode mode_;
};

REGISTER_XLA_OP(Name("BoundaryPad").CompileTimeConstantInput("paddings"),
                BoundaryPadOp);

class BoundaryPadGradOp : public XlaOpKernel {
 public:
  explicit BoundaryPadGradOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ParseMode(ctx, &mode_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    xla::Literal pad_literal;
    OP_REQUIRES_OK(ctx, GetPaddings(ctx, &pad_literal));
    const TensorShape input_shape = ctx->InputShape("input");
    const DataType dtype = input_type(0);
    const DataType accum_type = XlaHelpers::SumAccumulationType(dtype);
    xla::PrimitiveType accum_xla_type;
    OP_REQUIRES_OK(ctx, DataTypeToPrimitiveType(accum_type, &accum_xla_type));

    xla::XlaBuilder* b = ctx->builder();
    xla::XlaOp grad = ctx->Input("input");
    // Fold one dimension at a time. Folding dimension i shrinks only
    // dimension i, so the padded sizes of the others stay valid.
    for (int64_t dimno = input_shape.dims() - 1; dimno >= 0; --dimno) {
      const int64_t before = pad_literal.Get<int64_t>({dimno, 0});
      const int64_t after = pad_literal.Get<int64_t>({dimno, 1});
      const int64_t padded_size = input_shape.dim_size(dimno);
      OP_REQUIRES(ctx, before >= 0 && after >= 0,
                  absl::InvalidArgumentError(absl::StrCat(
                      "Paddings must be non-negative: ", before, ", ", after)));
      OP_REQUIRES(ctx, before <= padded_size - after,
                  absl::InvalidArgumentError(absl::StrCat(
                      "Total paddings must be no greater than the input "
                      "dimension size: ",
                      before, " + ", after, " greater than ", padded_size)));
      const int64_t size = padded_size - before - after;
      OP_REQUIRES_OK(ctx, ValidatePadding(mode_, before, after, size));
      if (before == 0 && after == 0) continue;

      xla::XlaOp core =
          xla::SliceInDim(grad, before, before + size, 1, dimno);
      xla::XlaOp lhs = xla::SliceInDim(grad, 0, before, 1, dimno);
      xla::XlaOp rhs = xla::SliceInDim(grad, before + size, padded_size, 1,
                                       dimno);
      const xla::XlaOp zero = xla::ScalarLike(grad, 0);

      xla::XlaOp lhs_folded, rhs_folded;
      if (mode_ == Mode::kCircular) {
        // The left padding copied the last `before` elements, and the right
        // padding copied the first `after` elements.
        lhs_folded = xla::PadInDim(lhs, zero, dimno, /*pad_lo=*/size - before,
                                   /*pad_hi=*/0);
        rhs_folded = xla::PadInDim(rhs, zero, dimno, /*pad_lo=*/0,
                                   /*pad_hi=*/size - after);
      } else {
        // All of the left (right) padding copied the first (last) element, so
        // its gradient is summed into that element.
        auto lhs_sum = SumInDim(b, lhs, dimno, accum_type, dtype,
                                accum_xla_type);
        OP_REQUIRES_OK(ctx, lhs_sum.status());
        auto rhs_sum = SumInDim(b, rhs, dimno, accum_type, dtype,
                                accum_xla_type);
        OP_REQUIRES_OK(ctx, rhs_sum.status());
        lhs_folded = xla::PadInDim(*lhs_sum, zero, dimno, /*pad_lo=*/0,
                                   /*pad_hi=*/size - 1);
        rhs_folded = xla::PadInDim(*rhs_sum, zero, dimno, /*pad_lo=*/size - 1,
                                   /*pad_hi=*/0);
      }
      grad = core + lhs_folded + rhs_folded;
    }
    ctx->SetOutput(0, grad);
  }

 private:
  // Sums `x` over `dimno`, keeping `dimno` as a dimension of size 1. The sum
  // is accumulated in `accum_type` (e.g. float for half inputs).
  static absl::StatusOr<xla::XlaOp> SumInDim(
      xla::XlaBuilder* b, xla::XlaOp x, int64_t dimno, DataType accum_type,
      DataType dtype, xla::PrimitiveType accum_xla_type) {
    TF_ASSIGN_OR_RETURN(xla::Shape shape, b->GetShape(x));
    xla::XlaOp x_accum = XlaHelpers::ConvertElementType(x, accum_type);
    xla::XlaOp sum =
        xla::Reduce(x_accum, XlaHelpers::Zero(b, accum_type),
                    xla::CreateScalarAddComputation(accum_xla_type, b),
                    {dimno});
    sum = XlaHelpers::ConvertElementType(sum, dtype);
    std::vector<int64_t> out_dims(shape.dimensions().begin(),
                                  shape.dimensions().end());
    out_dims[dimno] = 1;
    std::vector<int64_t> broadcast_dims;
    for (int64_t i = 0; i < out_dims.size(); ++i) {
      if (i != dimno) broadcast_dims.push_back(i);
    }
    return xla::BroadcastInDim(sum, out_dims, broadcast_dims);
  }

  Mode mode_;
};

REGISTER_XLA_OP(Name("BoundaryPadGrad").CompileTimeConstantInput("paddings"),
                BoundaryPadGradOp);

}  // namespace
}  // namespace tensorflow
