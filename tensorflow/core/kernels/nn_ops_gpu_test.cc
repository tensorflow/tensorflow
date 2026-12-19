/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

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

#define EIGEN_USE_THREADS

#if (defined(GOOGLE_CUDA) && GOOGLE_CUDA) || \
    (defined(TENSORFLOW_USE_ROCM) && TENSORFLOW_USE_ROCM)
#define EIGEN_USE_GPU
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#include <cstdint>
#include <string>

#include "absl/status/status.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "tensorflow/core/framework/device_factory.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/public/session_options.h"

#if (GOOGLE_CUDA || TENSORFLOW_USE_ROCM) && !defined(PLATFORM_WINDOWS)
#include "tensorflow/core/framework/numeric_types.h"
#endif  // (GOOGLE_CUDA || TENSORFLOW_USE_ROCM) && !defined(PLATFORM_WINDOWS)

#if GOOGLE_CUDA && !defined(PLATFORM_WINDOWS)
#include <vector>

#include "tensorflow/core/kernels/pooling_ops_common.h"
#include "tensorflow/core/util/padding.h"
#include "tensorflow/core/util/tensor_format.h"
#endif  // GOOGLE_CUDA && !defined(PLATFORM_WINDOWS)

namespace tensorflow {
namespace {

class MaxPoolingGpuTest : public OpsTestBase {};

TEST_F(MaxPoolingGpuTest, MaxPoolGradGradWithArgmaxOutOfBounds) {
  SetDevice(DEVICE_GPU,
            DeviceFactory::NewDevice("GPU", {}, "/job:a/replica:0/task:0"));
  DataType dtype = DT_FLOAT;
  TF_ASSERT_OK(NodeDefBuilder("maxpoolgradgradwithargmax_op",
                              "MaxPoolGradGradWithArgmax")
                   .Input(FakeInput(dtype))
                   .Input(FakeInput(dtype))
                   .Input(FakeInput(DT_INT64))
                   .Attr("ksize", {1, 1, 1, 1})
                   .Attr("strides", {1, 1, 1, 1})
                   .Attr("padding", "SAME")
                   .Attr("include_batch_in_index", false)
                   .Attr("T", dtype)
                   .Finalize(node_def()));
  TF_ASSERT_OK(InitOp());
  AddInputFromArray<float>(TensorShape({1, 1, 1, 1}), {42.0});
  AddInputFromArray<float>(TensorShape({1, 1, 1, 1}), {1.0});
  AddInputFromArray<int64_t>(TensorShape({1, 1, 1, 1}), {-1});
  TF_ASSERT_OK(RunOpKernel());
  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 1, 1, 1}));
  test::FillValues<float>(&expected, {0.0});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

#if GOOGLE_CUDA && !defined(PLATFORM_WINDOWS)
TEST_F(MaxPoolingGpuTest, NchwVectCLaunchWritesOnlyOutputSlice) {
  SetDevice(DEVICE_GPU,
            DeviceFactory::NewDevice("GPU", {}, "/job:a/replica:0/task:0"));
  TF_ASSERT_OK(NodeDefBuilder("maxpoolv2_op", "MaxPoolV2")
                   .Input(FakeInput(DT_QINT8))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Attr("padding", "VALID")
                   .Attr("data_format", "NCHW_VECT_C")
                   .Attr("T", DT_QINT8)
                   .Finalize(node_def()));
  TF_ASSERT_OK(InitOp());
  CreateContext();
  TF_ASSERT_OK(context_->status());

  constexpr int kChannelGroups = 2;
  constexpr int kPacketSize = 4;
  constexpr int8_t kSentinel = 42;

  // Allocate 4x the slice size so trailing elements remain in valid storage
  // and detect writes beyond the single-batch output slice.
  Tensor input_buf(allocator(), DT_QINT8,
                   TensorShape({4, kChannelGroups, 2, 2, kPacketSize}));
  input_buf.flat<qint8>().setConstant(qint8(5));
  auto input_5d = input_buf.tensor<qint8, 5>();
  for (int g = 0; g < kChannelGroups; ++g) {
    for (int c = 0; c < kPacketSize; ++c) {
      input_5d(0, g, 1, 1, c) = qint8(10 + g * kPacketSize + c);
    }
  }
  Tensor input = input_buf.Slice(0, 1);

  Tensor output_buf(allocator(), DT_QINT8,
                    TensorShape({4, kChannelGroups, 1, 1, kPacketSize}));
  output_buf.flat<qint8>().setConstant(qint8(kSentinel));
  Tensor output = output_buf.Slice(0, 1);

  PoolParameters pool_params(context_.get(), /*ksize=*/{1, 1, 2, 2},
                             /*stride=*/{1, 1, 1, 1}, Padding::VALID,
                             /*explicit_paddings=*/{}, FORMAT_NCHW_VECT_C,
                             input.shape());
  TF_ASSERT_OK(context_->status());

  LaunchMaxPoolingNoMask_NCHW_VECT_C<GPUDevice>::launch(
      context_.get(), pool_params, input, &output);
  context_->eigen_gpu_device().synchronize();
  TF_ASSERT_OK(context_->status());

  auto out_flat = output_buf.flat<qint8>();
  constexpr int kSliceElements = kChannelGroups * kPacketSize;
  for (int i = 0; i < kSliceElements; ++i) {
    EXPECT_EQ(out_flat(i).value, 10 + i) << "at output index " << i;
  }
  for (int i = kSliceElements; i < out_flat.size(); ++i) {
    EXPECT_EQ(out_flat(i).value, kSentinel) << "at trailing index " << i;
  }
}

TEST_F(MaxPoolingGpuTest, MaxPoolV2NchwVectCComputesMax) {
  SetDevice(DEVICE_GPU,
            DeviceFactory::NewDevice("GPU", {}, "/job:a/replica:0/task:0"));
  TF_ASSERT_OK(NodeDefBuilder("maxpoolv2_ok", "MaxPoolV2")
                   .Input(FakeInput(DT_QINT8))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Attr("padding", "VALID")
                   .Attr("data_format", "NCHW_VECT_C")
                   .Attr("T", DT_QINT8)
                   .Finalize(node_def()));
  TF_ASSERT_OK(InitOp());
  std::vector<qint8> in(32, qint8(5));
  for (int g = 0; g < 2; ++g) {
    for (int c = 0; c < 4; ++c) {
      in[g * 16 + 12 + c] = qint8(10 + g * 4 + c);
    }
  }
  AddInputFromArray<qint8>(TensorShape({1, 2, 2, 2, 4}), in);
  AddInputFromArray<int32_t>(TensorShape({4}), {1, 1, 2, 2});
  AddInputFromArray<int32_t>(TensorShape({4}), {1, 1, 1, 1});
  TF_ASSERT_OK(RunOpKernel());
  ASSERT_EQ(GetOutput(0)->shape(), TensorShape({1, 2, 1, 1, 4}));
  auto out = GetOutput(0)->flat<qint8>();
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(out(i).value, 10 + i) << "at index " << i;
  }
}
#endif  // GOOGLE_CUDA && !defined(PLATFORM_WINDOWS)

#if (GOOGLE_CUDA || TENSORFLOW_USE_ROCM) && !defined(PLATFORM_WINDOWS)

TEST_F(MaxPoolingGpuTest, MaxPoolV2Qint8RejectsNhwcFormat) {
  SetDevice(DEVICE_GPU,
            DeviceFactory::NewDevice("GPU", {}, "/job:a/replica:0/task:0"));
  TF_ASSERT_OK(NodeDefBuilder("maxpoolv2_qint8_nhwc", "MaxPoolV2")
                   .Input(FakeInput(DT_QINT8))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Attr("padding", "VALID")
                   .Attr("data_format", "NHWC")
                   .Attr("T", DT_QINT8)
                   .Finalize(node_def()));
  const absl::Status status = InitOp();
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
  EXPECT_NE(status.message().find(
                "qint8 should be used with data_format NCHW_VECT_C"),
            std::string::npos)
      << status;
}

TEST_F(MaxPoolingGpuTest, MaxPoolV2NchwVectCRejectsInvalidInnerDim) {
  SetDevice(DEVICE_GPU,
            DeviceFactory::NewDevice("GPU", {}, "/job:a/replica:0/task:0"));
  TF_ASSERT_OK(NodeDefBuilder("maxpoolv2_bad_inner", "MaxPoolV2")
                   .Input(FakeInput(DT_QINT8))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Attr("padding", "VALID")
                   .Attr("data_format", "NCHW_VECT_C")
                   .Attr("T", DT_QINT8)
                   .Finalize(node_def()));
  TF_ASSERT_OK(InitOp());
  AddInputFromArray<qint8>(TensorShape({1, 1, 2, 2, 2}),
                           {qint8(0), qint8(0), qint8(0), qint8(0), qint8(0),
                            qint8(0), qint8(0), qint8(0)});
  AddInputFromArray<int32_t>(TensorShape({4}), {1, 1, 2, 2});
  AddInputFromArray<int32_t>(TensorShape({4}), {1, 1, 2, 2});
  const absl::Status status = RunOpKernel();
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
  EXPECT_NE(status.message().find("inner channel dimension 4"),
            std::string::npos)
      << status;
}
#endif  // (GOOGLE_CUDA || TENSORFLOW_USE_ROCM) && !defined(PLATFORM_WINDOWS)

TEST_F(MaxPoolingGpuTest, MaxPoolV2CpuFloatRejectsNchwVectC) {
  TF_ASSERT_OK(NodeDefBuilder("maxpoolv2_cpu_float_vect_c", "MaxPoolV2")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Attr("padding", "VALID")
                   .Attr("data_format", "NCHW_VECT_C")
                   .Attr("T", DT_FLOAT)
                   .Finalize(node_def()));
  const absl::Status status = InitOp();
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
  EXPECT_NE(status.message().find(
                "qint8 should be used with data_format NCHW_VECT_C"),
            std::string::npos)
      << status;
}

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
TEST_F(MaxPoolingGpuTest, MaxPoolV2FloatRejectsNchwVectC) {
  SetDevice(DEVICE_GPU,
            DeviceFactory::NewDevice("GPU", {}, "/job:a/replica:0/task:0"));
  TF_ASSERT_OK(NodeDefBuilder("maxpoolv2_float_vect_c", "MaxPoolV2")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Attr("padding", "VALID")
                   .Attr("data_format", "NCHW_VECT_C")
                   .Attr("T", DT_FLOAT)
                   .Finalize(node_def()));
  const absl::Status status = InitOp();
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
  EXPECT_NE(status.message().find("NHWC or NCHW"), std::string::npos) << status;
}

TEST_F(MaxPoolingGpuTest, MaxPoolV2EigenFloatRejectsNchwVectC) {
  SetDevice(DEVICE_GPU,
            DeviceFactory::NewDevice("GPU", {}, "/job:a/replica:0/task:0"));
  TF_ASSERT_OK(NodeDefBuilder("maxpoolv2_eigen_float_vect_c", "MaxPoolV2")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Attr("padding", "VALID")
                   .Attr("data_format", "NCHW_VECT_C")
                   .Attr("_kernel", "eigen_tensor")
                   .Attr("T", DT_FLOAT)
                   .Finalize(node_def()));
  const absl::Status status = InitOp();
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
  EXPECT_NE(status.message().find(
                "qint8 should be used with data_format NCHW_VECT_C"),
            std::string::npos)
      << status;
}
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

}  // namespace
}  // namespace tensorflow
