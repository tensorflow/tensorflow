/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tensorflow/compiler/tf2xla/lib/broadcast.h"
#include "tensorflow/compiler/tf2xla/type_util.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/lib/constants.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/literal.h"
#include "xla/shape.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla_data.pb.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/util/quantization/uniform_quant_ops_attr.pb.h"
#include "tensorflow/core/util/quantization/uniform_quant_ops_params.h"

namespace tensorflow {
namespace {

struct QuantParams {
  std::vector<float> scales;
  std::vector<int32_t> zero_points;
  int axis = -1;
};

std::vector<int64_t> AxisBroadcastDims(int axis) {
  if (axis >= 0) {
    return {axis};
  }
  return {};
}

bool HasNonZeroValue(absl::Span<const int32_t> values) {
  return std::any_of(values.begin(), values.end(),
                     [](int32_t v) { return v != 0; });
}

bool HasNonZeroFloat(absl::Span<const float> values) {
  return std::any_of(values.begin(), values.end(),
                     [](float v) { return v != 0.0f; });
}

bool NeedsCombinedScale(absl::Span<const float> scales) {
  return std::any_of(scales.begin(), scales.end(), [](float scale) {
    return std::abs(static_cast<double>(scale) - 1.0) > 1e-3;
  });
}

xla::XlaOp MakeFloatConstOp(xla::XlaBuilder* b, absl::Span<const float> vals,
                            int axis) {
  if (axis >= 0) {
    return xla::ConstantR1<float>(b, vals);
  }
  return xla::ConstantR0<float>(b, vals[0]);
}

xla::XlaOp MakeInt32ConstOp(xla::XlaBuilder* b, absl::Span<const int32_t> vals,
                            int axis) {
  if (axis >= 0) {
    return xla::ConstantR1<int32_t>(b, vals);
  }
  return xla::ConstantR0<int32_t>(b, vals[0]);
}

absl::StatusOr<QuantParams> ExtractQuantParams(
    XlaOpKernelContext* ctx, absl::string_view scales_name,
    absl::string_view zero_points_name, int axis, const TensorShape& ref_shape,
    bool check_axis_against_ref) {
  if (axis < -1) {
    return absl::InvalidArgumentError(
        absl::StrCat("quantization_axis must be >= -1, got ", axis));
  }
  if (check_axis_against_ref && axis >= ref_shape.dims()) {
    return absl::InvalidArgumentError(absl::StrCat("quantization_axis ", axis,
                                                   " out of range for shape ",
                                                   ref_shape.DebugString()));
  }

  xla::Literal scales_lit;
  xla::Literal zps_lit;
  TF_RETURN_IF_ERROR(ctx->ConstantInput(scales_name, &scales_lit));
  TF_RETURN_IF_ERROR(ctx->ConstantInput(zero_points_name, &zps_lit));

  if (scales_lit.shape().element_type() != xla::F32 ||
      zps_lit.shape().element_type() != xla::S32) {
    return absl::InvalidArgumentError(
        "scales must have F32 type and zero_points must have S32 type");
  }

  const int scales_rank = scales_lit.shape().dimensions_size();
  const int zps_rank = zps_lit.shape().dimensions_size();
  if (axis == -1) {
    if (scales_rank != 0 || zps_rank != 0) {
      return absl::InvalidArgumentError(
          "Per-tensor scales and zero_points must be scalars");
    }
  } else {
    if (scales_rank != 1 || zps_rank != 1 ||
        scales_lit.element_count() != zps_lit.element_count()) {
      return absl::InvalidArgumentError(
          "Per-axis scales and zero_points must be 1D tensors of equal size");
    }
    if (check_axis_against_ref &&
        scales_lit.element_count() != ref_shape.dim_size(axis)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Per-axis scales/zero_points size ", scales_lit.element_count(),
          " must match dimension ", axis, " size ", ref_shape.dim_size(axis)));
    }
  }

  QuantParams params;
  params.axis = axis;
  absl::Span<const float> scales_span = scales_lit.data<float>();
  for (float scale : scales_span) {
    if (scale <= 0.0f) {
      return absl::InvalidArgumentError("All scales must be positive");
    }
  }
  params.scales.assign(scales_span.begin(), scales_span.end());
  absl::Span<const int32_t> zps_span = zps_lit.data<int32_t>();
  params.zero_points.assign(zps_span.begin(), zps_span.end());
  return params;
}

xla::XlaOp ClampS32(xla::XlaOp val_s32, int64_t min_val, int64_t max_val) {
  if (min_val > std::numeric_limits<int32_t>::min() ||
      max_val < std::numeric_limits<int32_t>::max()) {
    return xla::Clamp(xla::ScalarLike(val_s32, static_cast<int32_t>(min_val)),
                      val_s32,
                      xla::ScalarLike(val_s32, static_cast<int32_t>(max_val)));
  }
  return val_s32;
}

xla::XlaOp ClampAndRoundFloatToStorage(xla::XlaOp val_f32, int64_t min_val,
                                       int64_t max_val,
                                       xla::PrimitiveType out_type) {
  // Only clamp in F32 for sub-32-bit storage types because casting INT32_MAX
  // to float rounds up to 2^31 and overflows conversion to S32.
  if (out_type != xla::S32) {
    val_f32 = xla::Clamp(xla::ScalarLike(val_f32, static_cast<float>(min_val)),
                         val_f32,
                         xla::ScalarLike(val_f32, static_cast<float>(max_val)));
  }
  val_f32 = xla::RoundNearestEven(val_f32);
  xla::XlaOp out = xla::ConvertElementType(val_f32, out_type);
  if (out_type == xla::S32) {
    out = ClampS32(out, min_val, max_val);
  }
  return out;
}

bool QuantParamsEqual(const QuantParams& lhs, const QuantParams& rhs) {
  return (lhs.axis < 0) == (rhs.axis < 0) && lhs.scales == rhs.scales &&
         lhs.zero_points == rhs.zero_points;
}

xla::XlaOp RequantizeValue(xla::XlaBuilder* b, xla::XlaOp input,
                           const QuantParams& in_params,
                           const QuantParams& out_params, int64_t out_min,
                           int64_t out_max, xla::PrimitiveType out_type,
                           int active_axis) {
  if (QuantParamsEqual(in_params, out_params)) {
    xla::XlaOp converted = xla::ConvertElementType(input, out_type);
    if (out_type == xla::S32) {
      return ClampS32(converted, out_min, out_max);
    }
    if (out_type == xla::S8 || out_type == xla::U8) {
      xla::XlaOp s32 = xla::ConvertElementType(converted, xla::S32);
      return xla::ConvertElementType(ClampS32(s32, out_min, out_max), out_type);
    }
    return converted;
  }

  const size_t channel_size =
      active_axis >= 0
          ? std::max(in_params.scales.size(), out_params.scales.size())
          : 1;
  std::vector<float> merged_scales(channel_size);
  std::vector<float> merged_zps(channel_size);
  for (size_t i = 0; i < channel_size; ++i) {
    const double in_scale =
        in_params.scales.size() > 1 ? in_params.scales[i] : in_params.scales[0];
    const double out_scale = out_params.scales.size() > 1
                                 ? out_params.scales[i]
                                 : out_params.scales[0];
    const double in_zp = in_params.zero_points.size() > 1
                             ? in_params.zero_points[i]
                             : in_params.zero_points[0];
    const double out_zp = out_params.zero_points.size() > 1
                              ? out_params.zero_points[i]
                              : out_params.zero_points[0];
    const double ratio = in_scale / out_scale;
    merged_scales[i] = static_cast<float>(ratio);
    merged_zps[i] = static_cast<float>(out_zp - in_zp * ratio);
  }

  const std::vector<int64_t> bcast = AxisBroadcastDims(active_axis);
  xla::XlaOp val_f32 = xla::ConvertElementType(input, xla::F32);
  val_f32 =
      xla::Mul(val_f32, MakeFloatConstOp(b, merged_scales, active_axis), bcast);
  if (HasNonZeroFloat(merged_zps)) {
    val_f32 =
        xla::Add(val_f32, MakeFloatConstOp(b, merged_zps, active_axis), bcast);
  }
  return ClampAndRoundFloatToStorage(val_f32, out_min, out_max, out_type);
}

xla::XlaOp FinalizeQuantizedDotOrConvOutput(
    xla::XlaBuilder* b, xla::XlaOp acc_s32, const QuantParams& lhs_params,
    const QuantParams& rhs_params, const QuantParams& out_params,
    int output_feature_dim, int64_t out_min, int64_t out_max) {
  const bool per_axis = rhs_params.axis >= 0 || out_params.axis >= 0;
  const int scale_axis = per_axis ? output_feature_dim : -1;
  const size_t channels =
      per_axis ? std::max(rhs_params.scales.size(), out_params.scales.size())
               : 1;
  std::vector<float> combined_scales(channels);
  for (size_t i = 0; i < channels; ++i) {
    const double rhs_scale = rhs_params.scales.size() > 1
                                 ? rhs_params.scales[i]
                                 : rhs_params.scales[0];
    const double out_scale = out_params.scales.size() > 1
                                 ? out_params.scales[i]
                                 : out_params.scales[0];
    combined_scales[i] = static_cast<float>(
        static_cast<double>(lhs_params.scales[0]) * rhs_scale / out_scale);
  }

  xla::XlaOp res_s32 = acc_s32;
  if (NeedsCombinedScale(combined_scales)) {
    xla::XlaOp res_f32 = xla::ConvertElementType(res_s32, xla::F32);
    res_f32 =
        xla::Mul(res_f32, MakeFloatConstOp(b, combined_scales, scale_axis),
                 AxisBroadcastDims(scale_axis));
    res_s32 = xla::ConvertElementType(xla::RoundNearestEven(res_f32), xla::S32);
  }
  if (HasNonZeroValue(out_params.zero_points)) {
    res_s32 = xla::Add(
        res_s32, MakeInt32ConstOp(b, out_params.zero_points, out_params.axis),
        AxisBroadcastDims(out_params.axis));
  }
  return ClampS32(res_s32, out_min, out_max);
}

xla::ConvolutionDimensionNumbers ToXlaConvDimensionNumbers(
    const UniformQuantizedConvolutionDimensionNumbersAttr& dnums) {
  xla::ConvolutionDimensionNumbers xla_dnums;
  xla_dnums.set_input_batch_dimension(dnums.input_batch_dimension());
  xla_dnums.set_input_feature_dimension(dnums.input_feature_dimension());
  for (int64_t dim : dnums.input_spatial_dimensions()) {
    xla_dnums.add_input_spatial_dimensions(dim);
  }
  xla_dnums.set_kernel_input_feature_dimension(
      dnums.kernel_input_feature_dimension());
  xla_dnums.set_kernel_output_feature_dimension(
      dnums.kernel_output_feature_dimension());
  for (int64_t dim : dnums.kernel_spatial_dimensions()) {
    xla_dnums.add_kernel_spatial_dimensions(dim);
  }
  xla_dnums.set_output_batch_dimension(dnums.output_batch_dimension());
  xla_dnums.set_output_feature_dimension(dnums.output_feature_dimension());
  for (int64_t dim : dnums.output_spatial_dimensions()) {
    xla_dnums.add_output_spatial_dimensions(dim);
  }
  return xla_dnums;
}

class UniformQuantizeOp : public XlaOpKernel {
 public:
  explicit UniformQuantizeOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("quantization_axis", &quantization_axis_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("quantization_min_val", &quantization_min_val_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("quantization_max_val", &quantization_max_val_));
    OP_REQUIRES(ctx, quantization_min_val_ <= quantization_max_val_,
                absl::InvalidArgumentError(
                    "quantization_min_val must be <= quantization_max_val"));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    xla::PrimitiveType out_type;
    OP_REQUIRES_OK(
        ctx, DataTypeToPrimitiveType(ctx->expected_output_dtype(0), &out_type));
    const TensorShape input_shape = ctx->InputShape("input");
    OP_REQUIRES_VALUE(
        QuantParams params, ctx,
        ExtractQuantParams(ctx, "scales", "zero_points", quantization_axis_,
                           input_shape, /*check_axis_against_ref=*/true));

    xla::XlaBuilder* b = ctx->builder();
    const std::vector<int64_t> bcast = AxisBroadcastDims(params.axis);
    xla::XlaOp val_f32 =
        xla::Div(ctx->Input("input"),
                 MakeFloatConstOp(b, params.scales, params.axis), bcast);
    if (HasNonZeroValue(params.zero_points)) {
      std::vector<float> zps_f32(params.zero_points.begin(),
                                 params.zero_points.end());
      val_f32 =
          xla::Add(val_f32, MakeFloatConstOp(b, zps_f32, params.axis), bcast);
    }
    ctx->SetOutput(
        0, ClampAndRoundFloatToStorage(val_f32, quantization_min_val_,
                                       quantization_max_val_, out_type));
  }

 private:
  int quantization_axis_ = -1;
  int64_t quantization_min_val_ = 0;
  int64_t quantization_max_val_ = 0;
};

class UniformDequantizeOp : public XlaOpKernel {
 public:
  explicit UniformDequantizeOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("quantization_axis", &quantization_axis_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    const TensorShape input_shape = ctx->InputShape("input");
    OP_REQUIRES_VALUE(
        QuantParams params, ctx,
        ExtractQuantParams(ctx, "scales", "zero_points", quantization_axis_,
                           input_shape, /*check_axis_against_ref=*/true));

    xla::XlaBuilder* b = ctx->builder();
    const std::vector<int64_t> bcast = AxisBroadcastDims(params.axis);
    xla::XlaOp in_s32 = xla::ConvertElementType(ctx->Input("input"), xla::S32);
    if (HasNonZeroValue(params.zero_points)) {
      in_s32 = xla::Sub(
          in_s32, MakeInt32ConstOp(b, params.zero_points, params.axis), bcast);
    }
    ctx->SetOutput(
        0, xla::Mul(xla::ConvertElementType(in_s32, xla::F32),
                    MakeFloatConstOp(b, params.scales, params.axis), bcast));
  }

 private:
  int quantization_axis_ = -1;
};

class UniformRequantizeOp : public XlaOpKernel {
 public:
  explicit UniformRequantizeOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("input_quantization_axis", &input_axis_));
    OP_REQUIRES_OK(ctx,
                   ctx->GetAttr("output_quantization_axis", &output_axis_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("output_quantization_min_val", &output_min_val_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("output_quantization_max_val", &output_max_val_));
    OP_REQUIRES(ctx, output_min_val_ <= output_max_val_,
                absl::InvalidArgumentError(
                    "output_quantization_min_val must be <= max_val"));
    OP_REQUIRES(
        ctx,
        !(input_axis_ >= 0 && output_axis_ >= 0 && input_axis_ != output_axis_),
        absl::InvalidArgumentError(
            "input_quantization_axis and output_quantization_axis must match "
            "when both are per-axis"));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    xla::PrimitiveType out_type;
    OP_REQUIRES_OK(
        ctx, DataTypeToPrimitiveType(ctx->expected_output_dtype(0), &out_type));
    const TensorShape input_shape = ctx->InputShape("input");
    OP_REQUIRES_VALUE(
        QuantParams in_params, ctx,
        ExtractQuantParams(ctx, "input_scales", "input_zero_points",
                           input_axis_, input_shape,
                           /*check_axis_against_ref=*/true));
    OP_REQUIRES_VALUE(
        QuantParams out_params, ctx,
        ExtractQuantParams(ctx, "output_scales", "output_zero_points",
                           output_axis_, input_shape,
                           /*check_axis_against_ref=*/true));

    const int active_axis =
        out_params.axis >= 0 ? out_params.axis : in_params.axis;
    ctx->SetOutput(0, RequantizeValue(ctx->builder(), ctx->Input("input"),
                                      in_params, out_params, output_min_val_,
                                      output_max_val_, out_type, active_axis));
  }

 private:
  int input_axis_ = -1;
  int output_axis_ = -1;
  int64_t output_min_val_ = 0;
  int64_t output_max_val_ = 0;
};

class UniformQuantizedAddOp : public XlaOpKernel {
 public:
  explicit UniformQuantizedAddOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("lhs_quantization_axis", &lhs_axis_));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("rhs_quantization_axis", &rhs_axis_));
    OP_REQUIRES_OK(ctx,
                   ctx->GetAttr("output_quantization_axis", &output_axis_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("output_quantization_min_val", &output_min_val_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("output_quantization_max_val", &output_max_val_));
    OP_REQUIRES(ctx, output_min_val_ <= output_max_val_,
                absl::InvalidArgumentError(
                    "output_quantization_min_val must be <= max_val"));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    const TensorShape lhs_shape = ctx->InputShape("lhs");
    const TensorShape rhs_shape = ctx->InputShape("rhs");
    OP_REQUIRES_VALUE(
        QuantParams lhs_params, ctx,
        ExtractQuantParams(ctx, "lhs_scales", "lhs_zero_points", lhs_axis_,
                           lhs_shape, /*check_axis_against_ref=*/true));
    OP_REQUIRES_VALUE(
        QuantParams rhs_params, ctx,
        ExtractQuantParams(ctx, "rhs_scales", "rhs_zero_points", rhs_axis_,
                           rhs_shape, /*check_axis_against_ref=*/true));

    xla::XlaBuilder* b = ctx->builder();
    xla::XlaOp lhs_op = ctx->Input("lhs");
    xla::XlaOp rhs_op = ctx->Input("rhs");
    OP_REQUIRES_OK(ctx, BroadcastOpsToSame(&lhs_op, &rhs_op));
    OP_REQUIRES_VALUE(xla::Shape bcast_xla_shape, ctx, b->GetShape(lhs_op));
    TensorShape out_shape;
    for (int64_t dim : bcast_xla_shape.dimensions()) {
      out_shape.AddDim(dim);
    }

    OP_REQUIRES_VALUE(
        QuantParams out_params, ctx,
        ExtractQuantParams(ctx, "output_scales", "output_zero_points",
                           output_axis_, out_shape,
                           /*check_axis_against_ref=*/true));

    OP_REQUIRES(
        ctx,
        !(lhs_axis_ >= 0 && output_axis_ >= 0 &&
          lhs_shape.dims() - lhs_axis_ != out_shape.dims() - output_axis_),
        absl::InvalidArgumentError(
            "lhs and output per-axis quantization axes must align from "
            "trailing dimension"));
    OP_REQUIRES(
        ctx,
        !(rhs_axis_ >= 0 && output_axis_ >= 0 &&
          rhs_shape.dims() - rhs_axis_ != out_shape.dims() - output_axis_),
        absl::InvalidArgumentError(
            "rhs and output per-axis quantization axes must align from "
            "trailing dimension"));
    OP_REQUIRES(
        ctx,
        output_axis_ == -1 ||
            (lhs_axis_ >= 0 && rhs_axis_ >= 0 &&
             lhs_shape.dim_size(lhs_axis_) ==
                 out_shape.dim_size(output_axis_) &&
             rhs_shape.dim_size(rhs_axis_) == out_shape.dim_size(output_axis_)),
        absl::InvalidArgumentError(
            "Per-axis UniformQuantizedAdd requires per-axis lhs and rhs with "
            "matching channel size"));

    const int64_t s32_min = std::numeric_limits<int32_t>::min();
    const int64_t s32_max = std::numeric_limits<int32_t>::max();
    xla::XlaOp lhs_req =
        RequantizeValue(b, ctx->Input("lhs"), lhs_params, out_params, s32_min,
                        s32_max, xla::S32, lhs_params.axis);
    xla::XlaOp rhs_req =
        RequantizeValue(b, ctx->Input("rhs"), rhs_params, out_params, s32_min,
                        s32_max, xla::S32, rhs_params.axis);
    OP_REQUIRES_OK(ctx, BroadcastOpsToSame(&lhs_req, &rhs_req));

    xla::XlaOp sum = xla::Add(lhs_req, rhs_req);
    if (HasNonZeroValue(out_params.zero_points)) {
      sum = xla::Sub(
          sum, MakeInt32ConstOp(b, out_params.zero_points, out_params.axis),
          AxisBroadcastDims(out_params.axis));
    }
    ctx->SetOutput(0, ClampS32(sum, output_min_val_, output_max_val_));
  }

 private:
  int lhs_axis_ = -1;
  int rhs_axis_ = -1;
  int output_axis_ = -1;
  int64_t output_min_val_ = 0;
  int64_t output_max_val_ = 0;
};

class UniformQuantizedClipByValueOp : public XlaOpKernel {
 public:
  explicit UniformQuantizedClipByValueOp(OpKernelConstruction* ctx)
      : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("quantization_axis", &quantization_axis_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    const TensorShape operand_shape = ctx->InputShape("operand");
    OP_REQUIRES_VALUE(
        QuantParams params, ctx,
        ExtractQuantParams(ctx, "scales", "zero_points", quantization_axis_,
                           operand_shape, /*check_axis_against_ref=*/true));

    const TensorShape scales_shape = ctx->InputShape("scales");
    OP_REQUIRES(ctx, ctx->InputShape("min").IsSameSize(scales_shape),
                absl::InvalidArgumentError(
                    "min shape must match scales/zero_points shape"));
    OP_REQUIRES(ctx, ctx->InputShape("max").IsSameSize(scales_shape),
                absl::InvalidArgumentError(
                    "max shape must match scales/zero_points shape"));

    const std::vector<int64_t> bcast = AxisBroadcastDims(params.axis);
    xla::XlaOp clipped =
        xla::Max(ctx->Input("operand"), ctx->Input("min"), bcast);
    clipped = xla::Min(clipped, ctx->Input("max"), bcast);
    ctx->SetOutput(0, clipped);
  }

 private:
  int quantization_axis_ = -1;
};

class UniformQuantizedDotOp : public XlaOpKernel {
 public:
  explicit UniformQuantizedDotOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("lhs_quantization_axis", &lhs_axis_));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("rhs_quantization_axis", &rhs_axis_));
    OP_REQUIRES_OK(ctx,
                   ctx->GetAttr("output_quantization_axis", &output_axis_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("output_quantization_min_val", &output_min_val_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("output_quantization_max_val", &output_max_val_));
    OP_REQUIRES(
        ctx, lhs_axis_ == -1,
        absl::InvalidArgumentError(
            "UniformQuantizedDot requires lhs_quantization_axis == -1"));
    OP_REQUIRES(
        ctx, rhs_axis_ == -1 || rhs_axis_ == 1,
        absl::InvalidArgumentError(
            "UniformQuantizedDot requires rhs_quantization_axis in {-1, 1}"));
    OP_REQUIRES(ctx, output_axis_ == -1 || output_axis_ == 1,
                absl::InvalidArgumentError(
                    "UniformQuantizedDot requires output_quantization_axis in "
                    "{-1, 1}"));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    const TensorShape lhs_shape = ctx->InputShape("lhs");
    const TensorShape rhs_shape = ctx->InputShape("rhs");
    OP_REQUIRES(ctx, lhs_shape.dims() == 2 && rhs_shape.dims() == 2,
                absl::InvalidArgumentError(
                    "UniformQuantizedDot requires rank-2 lhs and rhs"));
    OP_REQUIRES(ctx, lhs_shape.dim_size(1) == rhs_shape.dim_size(0),
                absl::InvalidArgumentError(
                    "UniformQuantizedDot inner dimensions must match"));
    const TensorShape out_shape({lhs_shape.dim_size(0), rhs_shape.dim_size(1)});

    OP_REQUIRES_VALUE(
        QuantParams lhs_params, ctx,
        ExtractQuantParams(ctx, "lhs_scales", "lhs_zero_points", lhs_axis_,
                           lhs_shape, /*check_axis_against_ref=*/true));
    OP_REQUIRES_VALUE(
        QuantParams rhs_params, ctx,
        ExtractQuantParams(ctx, "rhs_scales", "rhs_zero_points", rhs_axis_,
                           rhs_shape, /*check_axis_against_ref=*/true));
    OP_REQUIRES_VALUE(
        QuantParams out_params, ctx,
        ExtractQuantParams(ctx, "output_scales", "output_zero_points",
                           output_axis_, out_shape,
                           /*check_axis_against_ref=*/true));
    OP_REQUIRES(ctx, lhs_params.zero_points.size() == 1,
                absl::InvalidArgumentError("lhs_zero_points must be scalar"));

    xla::XlaBuilder* b = ctx->builder();
    xla::XlaOp lhs_s32 = xla::ConvertElementType(ctx->Input("lhs"), xla::S32);
    if (lhs_params.zero_points[0] != 0) {
      lhs_s32 = xla::Sub(
          lhs_s32, xla::ConstantR0<int32_t>(b, lhs_params.zero_points[0]));
    }
    xla::XlaOp rhs_s32 = xla::ConvertElementType(ctx->Input("rhs"), xla::S32);
    if (HasNonZeroValue(rhs_params.zero_points)) {
      rhs_s32 = xla::Sub(
          rhs_s32, MakeInt32ConstOp(b, rhs_params.zero_points, rhs_params.axis),
          AxisBroadcastDims(rhs_params.axis));
    }
    xla::XlaOp dot_s32 = xla::Dot(lhs_s32, rhs_s32);
    ctx->SetOutput(
        0, FinalizeQuantizedDotOrConvOutput(
               b, dot_s32, lhs_params, rhs_params, out_params,
               /*output_feature_dim=*/1, output_min_val_, output_max_val_));
  }

 private:
  int lhs_axis_ = -1;
  int rhs_axis_ = -1;
  int output_axis_ = -1;
  int64_t output_min_val_ = 0;
  int64_t output_max_val_ = 0;
};

class UniformQuantizedConvolutionOp : public XlaOpKernel {
 public:
  explicit UniformQuantizedConvolutionOp(OpKernelConstruction* ctx)
      : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, conv_params_.LoadFromAttrs(*ctx));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("lhs_quantization_axis", &lhs_axis_));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("rhs_quantization_axis", &rhs_axis_));
    OP_REQUIRES_OK(ctx,
                   ctx->GetAttr("output_quantization_axis", &output_axis_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("output_quantization_min_val", &output_min_val_));
    OP_REQUIRES_OK(
        ctx, ctx->GetAttr("output_quantization_max_val", &output_max_val_));
    OP_REQUIRES(
        ctx, lhs_axis_ == -1,
        absl::InvalidArgumentError("UniformQuantizedConvolution requires "
                                   "lhs_quantization_axis == -1"));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    const TensorShape lhs_shape = ctx->InputShape("lhs");
    const TensorShape rhs_shape = ctx->InputShape("rhs");
    UniformQuantizedConvolutionParams params = conv_params_;
    OP_REQUIRES_OK(
        ctx, params.ValidateOrFillParamsAndValidateShape(lhs_shape, rhs_shape));
    OP_REQUIRES_VALUE(TensorShape out_shape, ctx,
                      params.CalculateOutputShape(lhs_shape, rhs_shape));

    const int rhs_feature_dim =
        params.dimension_numbers().kernel_output_feature_dimension();
    const int out_feature_dim =
        params.dimension_numbers().output_feature_dimension();
    OP_REQUIRES(ctx, rhs_axis_ == -1 || rhs_axis_ == rhs_feature_dim,
                absl::InvalidArgumentError(absl::StrCat(
                    "rhs_quantization_axis must be -1 or ", rhs_feature_dim)));
    OP_REQUIRES(
        ctx, output_axis_ == -1 || output_axis_ == out_feature_dim,
        absl::InvalidArgumentError(absl::StrCat(
            "output_quantization_axis must be -1 or ", out_feature_dim)));

    OP_REQUIRES_VALUE(
        QuantParams lhs_params, ctx,
        ExtractQuantParams(ctx, "lhs_scales", "lhs_zero_points", lhs_axis_,
                           lhs_shape, /*check_axis_against_ref=*/true));
    OP_REQUIRES_VALUE(
        QuantParams rhs_params, ctx,
        ExtractQuantParams(ctx, "rhs_scales", "rhs_zero_points", rhs_axis_,
                           rhs_shape, /*check_axis_against_ref=*/true));
    OP_REQUIRES_VALUE(
        QuantParams out_params, ctx,
        ExtractQuantParams(ctx, "output_scales", "output_zero_points",
                           output_axis_, out_shape,
                           /*check_axis_against_ref=*/true));
    OP_REQUIRES(ctx, lhs_params.zero_points.size() == 1,
                absl::InvalidArgumentError("lhs_zero_points must be scalar"));

    xla::XlaBuilder* b = ctx->builder();
    xla::XlaOp lhs_s32 = xla::ConvertElementType(ctx->Input("lhs"), xla::S32);
    if (lhs_params.zero_points[0] != 0) {
      // Subtracting lhs_zero_point before convolution makes zero-padding in
      // ConvGeneralDilated match zero-point padding in original units.
      lhs_s32 = xla::Sub(
          lhs_s32, xla::ConstantR0<int32_t>(b, lhs_params.zero_points[0]));
    }
    xla::XlaOp rhs_s32 = xla::ConvertElementType(ctx->Input("rhs"), xla::S32);
    if (HasNonZeroValue(rhs_params.zero_points)) {
      rhs_s32 = xla::Sub(
          rhs_s32, MakeInt32ConstOp(b, rhs_params.zero_points, rhs_params.axis),
          AxisBroadcastDims(rhs_params.axis));
    }

    const int64_t num_spatial_dims = lhs_shape.dims() - 2;
    OP_REQUIRES(ctx, num_spatial_dims >= 0,
                absl::InvalidArgumentError("lhs must have rank >= 2"));
    const std::vector<int>& padding_list = params.padding_list();
    OP_REQUIRES(
        ctx, static_cast<int64_t>(padding_list.size()) == 2 * num_spatial_dims,
        absl::InvalidArgumentError(
            absl::StrCat("padding_list must have length ", 2 * num_spatial_dims,
                         ", got ", padding_list.size())));
    std::vector<int64_t> window_strides(params.window_strides().begin(),
                                        params.window_strides().end());
    std::vector<int64_t> lhs_dilation(params.lhs_dilation().begin(),
                                      params.lhs_dilation().end());
    std::vector<int64_t> rhs_dilation(params.rhs_dilation().begin(),
                                      params.rhs_dilation().end());
    std::vector<std::pair<int64_t, int64_t>> padding;
    padding.reserve(num_spatial_dims);
    for (int64_t i = 0; i < num_spatial_dims; ++i) {
      padding.emplace_back(padding_list[2 * i], padding_list[2 * i + 1]);
    }

    xla::XlaOp conv_s32 = xla::ConvGeneralDilated(
        lhs_s32, rhs_s32, window_strides, padding, lhs_dilation, rhs_dilation,
        ToXlaConvDimensionNumbers(params.dimension_numbers()),
        params.feature_group_count(), params.batch_group_count(),
        /*precision_config=*/nullptr, xla::S32);
    ctx->SetOutput(0, FinalizeQuantizedDotOrConvOutput(
                          b, conv_s32, lhs_params, rhs_params, out_params,
                          out_feature_dim, output_min_val_, output_max_val_));
  }

 private:
  UniformQuantizedConvolutionParams conv_params_;
  int lhs_axis_ = -1;
  int rhs_axis_ = -1;
  int output_axis_ = -1;
  int64_t output_min_val_ = 0;
  int64_t output_max_val_ = 0;
};

REGISTER_XLA_OP(Name("UniformQuantize")
                    .CompileTimeConstantInput("scales")
                    .CompileTimeConstantInput("zero_points"),
                UniformQuantizeOp);
REGISTER_XLA_OP(Name("UniformDequantize")
                    .CompileTimeConstantInput("scales")
                    .CompileTimeConstantInput("zero_points"),
                UniformDequantizeOp);
REGISTER_XLA_OP(Name("UniformRequantize")
                    .CompileTimeConstantInput("input_scales")
                    .CompileTimeConstantInput("input_zero_points")
                    .CompileTimeConstantInput("output_scales")
                    .CompileTimeConstantInput("output_zero_points"),
                UniformRequantizeOp);
REGISTER_XLA_OP(Name("UniformQuantizedAdd")
                    .CompileTimeConstantInput("lhs_scales")
                    .CompileTimeConstantInput("lhs_zero_points")
                    .CompileTimeConstantInput("rhs_scales")
                    .CompileTimeConstantInput("rhs_zero_points")
                    .CompileTimeConstantInput("output_scales")
                    .CompileTimeConstantInput("output_zero_points"),
                UniformQuantizedAddOp);
REGISTER_XLA_OP(Name("UniformQuantizedClipByValue")
                    .CompileTimeConstantInput("scales")
                    .CompileTimeConstantInput("zero_points"),
                UniformQuantizedClipByValueOp);
REGISTER_XLA_OP(Name("UniformQuantizedConvolution")
                    .CompileTimeConstantInput("lhs_scales")
                    .CompileTimeConstantInput("lhs_zero_points")
                    .CompileTimeConstantInput("rhs_scales")
                    .CompileTimeConstantInput("rhs_zero_points")
                    .CompileTimeConstantInput("output_scales")
                    .CompileTimeConstantInput("output_zero_points"),
                UniformQuantizedConvolutionOp);
REGISTER_XLA_OP(Name("UniformQuantizedDot")
                    .CompileTimeConstantInput("lhs_scales")
                    .CompileTimeConstantInput("lhs_zero_points")
                    .CompileTimeConstantInput("rhs_scales")
                    .CompileTimeConstantInput("rhs_zero_points")
                    .CompileTimeConstantInput("output_scales")
                    .CompileTimeConstantInput("output_zero_points"),
                UniformQuantizedDotOp);

}  // namespace
}  // namespace tensorflow
