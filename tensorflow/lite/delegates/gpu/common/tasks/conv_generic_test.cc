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

#include "tensorflow/lite/delegates/gpu/common/tasks/conv_generic.h"

#include <string>

#include <gtest/gtest.h>
#include "absl/strings/match.h"
#include "tensorflow/lite/delegates/gpu/common/data_type.h"
#include "tensorflow/lite/delegates/gpu/common/gpu_info.h"
#include "tensorflow/lite/delegates/gpu/common/operations.h"
#include "tensorflow/lite/delegates/gpu/common/precision.h"
#include "tensorflow/lite/delegates/gpu/common/shape.h"
#include "tensorflow/lite/delegates/gpu/common/task/gpu_operation.h"
#include "tensorflow/lite/delegates/gpu/common/task/tensor_desc.h"

namespace tflite {
namespace gpu {
namespace {

GpuInfo MakeAppleMetalGpuInfo(const std::string& description) {
  GpuInfo gpu_info;
  GetGpuInfoFromDeviceDescription(description, GpuApi::kMetal, &gpu_info);
  return gpu_info;
}

OperationDef MakeConvDef(bool include_dynamic_weights) {
  OperationDef def;
  def.precision = CalculationsPrecision::F32;
  const TensorDescriptor tensor_desc{DataType::FLOAT32,
                                     TensorStorageType::BUFFER, Layout::HWC};
  def.src_tensors.push_back(tensor_desc);
  if (include_dynamic_weights) {
    def.src_tensors.push_back(tensor_desc);
  }
  def.dst_tensors.push_back(tensor_desc);
  return def;
}

TEST(ConvGenericTest, AppleDisablesLinearThreadMappingForHeightWeights) {
  const BHWC dst_shape(1, 36, 4, 16);
  const OHWI weights_shape(16, 1, 1, 16);

  for (const std::string& description :
       {"Apple A7 GPU", "Apple Unlisted GPU", "Apple A19 GPU"}) {
    const GpuInfo gpu_info = MakeAppleMetalGpuInfo(description);

    // BatchedMatMul uses GuessBestParamsPointwise (different_weights_for_height
    // = true) and must not linearize spatial/all dimensions across height.
    const ConvGeneric height_weights_op = CreateConvGenericBatchedMatMul(
        gpu_info, MakeConvDef(/*include_dynamic_weights=*/true), weights_shape,
        &dst_shape);
    EXPECT_FALSE(absl::StrContains(height_weights_op.code_, "linear_spatial"))
        << description;
    EXPECT_FALSE(absl::StrContains(height_weights_op.code_, "linear_all"))
        << description;

    // Regular 1x1 conv (different_weights_for_height = false) on the same shape
    // still uses linearized thread mapping.
    Convolution2DAttributes attr;
    attr.padding.prepended = HW(0, 0);
    attr.padding.appended = HW(0, 0);
    attr.strides = HW(1, 1);
    attr.dilations = HW(1, 1);
    attr.weights.shape = weights_shape;
    attr.weights.data.resize(weights_shape.DimensionsProduct(), 0.0f);
    attr.bias.shape = Linear(weights_shape.o);
    attr.bias.data.resize(weights_shape.o, 0.0f);
    const ConvGeneric standard_op = CreateConvGeneric(
        gpu_info, MakeConvDef(/*include_dynamic_weights=*/false), attr,
        &dst_shape);
    EXPECT_TRUE(absl::StrContains(standard_op.code_, "linear_spatial") ||
                absl::StrContains(standard_op.code_, "linear_all"))
        << description;
  }
}

}  // namespace
}  // namespace gpu
}  // namespace tflite
