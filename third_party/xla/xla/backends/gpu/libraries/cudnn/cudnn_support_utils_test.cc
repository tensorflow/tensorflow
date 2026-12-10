/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/tsl/protobuf/dnn.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::stream_executor::dnn::ConvolutionKind;

TEST(CudnnSupportUtilsTest, CudnnConvKindToProto) {
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kBackwardFilter),
            ConvolutionKind::BACKWARD_FILTER);
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kBackwardInput),
            ConvolutionKind::BACKWARD_DATA);
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kForward),
            ConvolutionKind::FORWARD);
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kForwardActivation),
            ConvolutionKind::FORWARD_BIAS_ACTIVATION);
  EXPECT_EQ(CudnnConvKindToProto(CudnnConvKind::kForwardGraph),
            ConvolutionKind::FORWARD_GRAPH);
}

TEST(CudnnSupportUtilsTest, CudnnConvKindFromProto) {
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::BACKWARD_FILTER),
              IsOkAndHolds(CudnnConvKind::kBackwardFilter));
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::BACKWARD_DATA),
              IsOkAndHolds(CudnnConvKind::kBackwardInput));
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::FORWARD),
              IsOkAndHolds(CudnnConvKind::kForward));
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::FORWARD_BIAS_ACTIVATION),
              IsOkAndHolds(CudnnConvKind::kForwardActivation));
  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::FORWARD_GRAPH),
              IsOkAndHolds(CudnnConvKind::kForwardGraph));

  EXPECT_THAT(CudnnConvKindFromProto(ConvolutionKind::INVALID),
              StatusIs(absl::StatusCode::kInternal));
}

}  // namespace
}  // namespace xla::gpu
