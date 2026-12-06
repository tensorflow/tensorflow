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

#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/literal.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.pb.h"

namespace tensorflow {
namespace {

absl::InlinedVector<xla::XlaOp, 4> SliceVector(xla::XlaOp input, int64_t rank) {
  absl::InlinedVector<xla::XlaOp, 4> scalar_indices;
  scalar_indices.reserve(rank);
  for (int i = 0; i < rank; i++)
    scalar_indices.push_back(
        xla::Reshape(xla::Slice(input, {i}, {i + 1}, {1}), {}));
  return scalar_indices;
}

class DynamicUpdateSliceOp : public XlaOpKernel {
 public:
  explicit DynamicUpdateSliceOp(OpKernelConstruction* context)
      : XlaOpKernel(context) {}

  void Compile(XlaOpKernelContext* ctx) override {
    DataType index_type = ctx->InputType("indices");
    CHECK(index_type == DT_INT32 || index_type == DT_INT64);

    const TensorShape input_shape = ctx->InputShape("input");
    const TensorShape update_shape = ctx->InputShape("update");
    const TensorShape index_shape = ctx->InputShape("indices");

    int64_t rank = input_shape.dims();
    OP_REQUIRES(ctx,
                TensorShapeUtils::IsVector(index_shape) &&
                    index_shape.num_elements() == rank,
                absl::InvalidArgumentError(
                    "index must be a vector with length equal to "
                    "the number of input dimensions"));
    OP_REQUIRES(ctx, rank == update_shape.dims(),
                absl::InvalidArgumentError(absl::StrCat(
                    "input and update must have the same rank,"
                    " input shape is ",
                    input_shape.DebugString(), "; update shape is ",
                    update_shape.DebugString())));

    xla::XlaOp indices = ctx->Input("indices");
    xla::XlaOp result = xla::DynamicUpdateSlice(
        ctx->Input("input"), ctx->Input("update"), SliceVector(indices, rank));
    ctx->SetOutput(0, result);
  }
};

REGISTER_XLA_OP(Name("XlaDynamicUpdateSlice"), DynamicUpdateSliceOp);

class DynamicSliceOp : public XlaOpKernel {
 public:
  explicit DynamicSliceOp(OpKernelConstruction* context)
      : XlaOpKernel(context) {}

  void Compile(XlaOpKernelContext* ctx) override {
    const DataType start_index_type = ctx->InputType("start_indices");
    const DataType size_index_type = ctx->InputType("size_indices");
    OP_REQUIRES(
        ctx,
        (start_index_type == DT_INT32 || start_index_type == DT_INT64) &&
            (size_index_type == DT_INT32 || size_index_type == DT_INT64),
        absl::InvalidArgumentError(
            "start_indices and size_indices must be int32 or int64"));

    const TensorShape input_shape = ctx->InputShape("input");
    const TensorShape start_indices_shape = ctx->InputShape("start_indices");
    const TensorShape size_indices_shape = ctx->InputShape("size_indices");

    OP_REQUIRES(ctx, TensorShapeUtils::IsVector(start_indices_shape),
                absl::InvalidArgumentError(
                    absl::StrCat("start_indices must be a 1D tensor, got ",
                                 start_indices_shape.DebugString())));
    OP_REQUIRES(ctx, TensorShapeUtils::IsVector(size_indices_shape),
                absl::InvalidArgumentError(
                    absl::StrCat("size_indices must be a 1D tensor, got ",
                                 size_indices_shape.DebugString())));
    OP_REQUIRES(
        ctx,
        start_indices_shape.num_elements() == size_indices_shape.num_elements(),
        absl::InvalidArgumentError(absl::StrCat(
            "XlaDynamicSlice has mismatched number of slice sizes (",
            size_indices_shape.num_elements(),
            ") and number of start indices (",
            start_indices_shape.num_elements(), ")")));
    const int64_t rank = input_shape.dims();
    OP_REQUIRES(ctx, size_indices_shape.num_elements() == rank,
                absl::InvalidArgumentError(absl::StrCat(
                    "size_indices must have length equal to input rank ", rank,
                    ", got ", size_indices_shape.num_elements())));

    std::vector<int64_t> size_indices;
    OP_REQUIRES_OK(
        ctx, ctx->ConstantInputAsIntVector("size_indices", &size_indices));
    OP_REQUIRES(ctx, static_cast<int64_t>(size_indices.size()) == rank,
                absl::InvalidArgumentError(absl::StrCat(
                    "size_indices must have length equal to input rank ", rank,
                    ", got ", size_indices.size())));

    xla::Literal start_literal;
    const bool has_const_start =
        ctx->ConstantInputAsInt64Literal("start_indices", &start_literal).ok();
    for (int64_t i = 0; i < rank; ++i) {
      if (size_indices[i] == -1) {
        OP_REQUIRES(ctx, has_const_start,
                    absl::InvalidArgumentError(
                        "XlaDynamicSlice slice size -1 requires constant "
                        "start_indices"));
        size_indices[i] =
            input_shape.dim_size(i) - start_literal.Get<int64_t>({i});
      }
      OP_REQUIRES(ctx, size_indices[i] >= 0,
                  absl::InvalidArgumentError(absl::StrCat(
                      "XlaDynamicSlice slice size must be non-negative, got ",
                      size_indices[i])));
    }

    ctx->SetOutput(
        0, xla::DynamicSlice(ctx->Input("input"),
                             SliceVector(ctx->Input("start_indices"), rank),
                             size_indices));
  }
};

REGISTER_XLA_OP(
    Name("XlaDynamicSlice").CompileTimeConstantInput("size_indices"),
    DynamicSliceOp);

}  // namespace
}  // namespace tensorflow
