/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/core/launch_dimensions.h"

#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "google/protobuf/text_format.h"
#include "xla/backends/gpu/core/launch_dimensions.pb.h"
#include "xla/runtime/work_cluster.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {
using ::tsl::proto_testing::EqualsProto;

TEST(LaunchDimensionsTest, DefaultConstruction) {
  LaunchDimensions dimensions{};
  EXPECT_EQ(dimensions.block_counts().x, 1);
  EXPECT_EQ(dimensions.block_counts().y, 1);
  EXPECT_EQ(dimensions.block_counts().z, 1);
  EXPECT_EQ(dimensions.thread_counts_per_block().x, 1);
  EXPECT_EQ(dimensions.thread_counts_per_block().y, 1);
  EXPECT_EQ(dimensions.thread_counts_per_block().z, 1);
  EXPECT_EQ(dimensions.cluster_dims(), std::nullopt);
}

TEST(LaunchDimensionsTest, ConstexprAndClusterDims) {
  constexpr LaunchDimensions kUnclustered{se::BlockDim(8, 2, 1),
                                          se::ThreadDim(128, 1, 1)};
  constexpr LaunchDimensions kClustered{
      se::BlockDim(8, 2, 1), se::ThreadDim(128, 1, 1), se::ClusterDim(2, 2, 1)};
  static_assert(!kUnclustered.cluster_dims().has_value());
  static_assert(kClustered.cluster_dims() == se::ClusterDim(2, 2, 1));
  static_assert(kUnclustered != kClustered);
  static_assert(kClustered == LaunchDimensions(se::BlockDim(8, 2, 1),
                                               se::ThreadDim(128, 1, 1),
                                               se::ClusterDim(2, 2, 1)));

  EXPECT_EQ(kUnclustered.ToString(),
            "blocks: {8, 2, 1}, threads/block: {128, 1, 1}");
  EXPECT_EQ(kClustered.ToString(),
            "blocks: {8, 2, 1}, threads/block: {128, 1, 1}, "
            "cluster: {2, 2, 1}");
  EXPECT_EQ(kClustered.AsWorkDimensions().num_work_clusters, NumWorkClusters{});
}

TEST(LaunchDimensionsTest, LinearConstruction) {
  constexpr int kNumBlocks = 42;
  constexpr int kNumThreads = 123;
  LaunchDimensions dimensions{kNumBlocks, kNumThreads};
  EXPECT_EQ(dimensions.block_counts().x, kNumBlocks);
  EXPECT_EQ(dimensions.block_counts().y, 1);
  EXPECT_EQ(dimensions.block_counts().z, 1);
  EXPECT_EQ(dimensions.thread_counts_per_block().x, kNumThreads);
  EXPECT_EQ(dimensions.thread_counts_per_block().y, 1);
  EXPECT_EQ(dimensions.thread_counts_per_block().z, 1);
}

TEST(LaunchDimensionsTest, ToProto) {
  se::BlockDim block_dimensions{1, 2, 3};
  se::ThreadDim thread_dimensions{4, 5, 6};
  LaunchDimensions dimensions{block_dimensions, thread_dimensions};

  LaunchDimensionsProto proto = dimensions.ToProto();
  EXPECT_THAT(proto, EqualsProto(R"pb(
                block_counts { coordinates { x: 1, y: 2, z: 3 } }
                thread_counts_per_block { coordinates { x: 4 y: 5 z: 6 } }
              )pb"));
}

TEST(LaunchDimensionsTest, ToAndFromProto) {
  se::BlockDim block_dimensions{10, 20, 30};
  se::ThreadDim thread_dimensions{44, 55, 66};
  LaunchDimensions dimensions{block_dimensions, thread_dimensions};

  EXPECT_THAT(LaunchDimensions::FromProto(dimensions.ToProto()),
              absl_testing::IsOkAndHolds(dimensions));
}

TEST(LaunchDimensionsTest, FromAndToProto) {
  LaunchDimensionsProto proto;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        block_counts { coordinates { x: 10, y: 20, z: 30 } }
        thread_counts_per_block { coordinates { x: 44 y: 55 z: 66 } }
      )pb",
      &proto));

  ASSERT_OK_AND_ASSIGN(LaunchDimensions launch_dimensions,
                       LaunchDimensions::FromProto(proto));
  EXPECT_THAT(launch_dimensions.ToProto(), EqualsProto(proto));
}

TEST(LaunchDimensionsTest, ToAndFromProtoWithClusterDims) {
  LaunchDimensions dimensions{se::BlockDim{10, 20, 30},
                              se::ThreadDim{44, 55, 66},
                              se::ClusterDim{2, 4, 5}};

  LaunchDimensionsProto proto = dimensions.ToProto();
  EXPECT_THAT(proto, EqualsProto(R"pb(
                block_counts { coordinates { x: 10 y: 20 z: 30 } }
                thread_counts_per_block { coordinates { x: 44 y: 55 z: 66 } }
                cluster_dims { coordinates { x: 2 y: 4 z: 5 } }
              )pb"));
  EXPECT_THAT(LaunchDimensions::FromProto(proto),
              absl_testing::IsOkAndHolds(dimensions));
}

TEST(LaunchDimensionsTest, CalculateLaunchDimensionsWithMaxThreadsPerBlock) {
  se::DeviceDescription device;
  device.set_threads_per_warp(32);
  device.set_block_dim_limit(se::BlockDim(2147483647, 65535, 65535));

  EXPECT_EQ(
      CalculateLaunchDimensions(ShapeUtil::MakeShape(S32, {296}), device),
      LaunchDimensions(/*block_x_count=*/3, /*thread_x_count_per_block=*/128));
  EXPECT_EQ(CalculateLaunchDimensions(ShapeUtil::MakeShape(S32, {296}), device,
                                      /*unroll_factor=*/1,
                                      /*max_threads_per_block=*/1024),
            LaunchDimensions(/*block_x_count=*/1,
                             /*thread_x_count_per_block=*/296));
  EXPECT_EQ(CalculateLaunchDimensions(ShapeUtil::MakeShape(S32, {2048}), device,
                                      /*unroll_factor=*/1,
                                      /*max_threads_per_block=*/1024),
            LaunchDimensions(/*block_x_count=*/2,
                             /*thread_x_count_per_block=*/1024));
  EXPECT_EQ(CalculateLaunchDimensions(ShapeUtil::MakeShape(S32, {2048}), device,
                                      /*unroll_factor=*/2,
                                      /*max_threads_per_block=*/1024),
            LaunchDimensions(/*block_x_count=*/1,
                             /*thread_x_count_per_block=*/1024));
}

}  // namespace
}  // namespace xla::gpu
