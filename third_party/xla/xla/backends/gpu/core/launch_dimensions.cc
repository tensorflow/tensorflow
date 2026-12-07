/* Copyright 2020 The OpenXLA Authors.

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

#include <algorithm>
#include <cstdint>
#include <optional>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/core/launch_dimensions.pb.h"
#include "xla/runtime/work_cluster.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/runtime/work_group.h"
#include "xla/runtime/work_item.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/util.h"

namespace xla {
namespace gpu {

absl::StatusOr<LaunchDimensions> LaunchDimensions::FromWorkDimensions(
    const WorkDimensions& work_dimensions) {
  if (work_dimensions.num_work_clusters != NumWorkClusters{}) {
    return absl::InvalidArgumentError(
        "Provided work_dimensions can't be represented as LaunchDimensions.");
  }
  return LaunchDimensions{
      se::BlockDim{work_dimensions.num_work_groups.x,
                   work_dimensions.num_work_groups.y,
                   work_dimensions.num_work_groups.z},
      se::ThreadDim{work_dimensions.num_work_items.x,
                    work_dimensions.num_work_items.y,
                    work_dimensions.num_work_items.z},
  };
}

WorkDimensions LaunchDimensions::AsWorkDimensions() const {
  // Shared emitters use `WorkDimensions` for flat `(block_id, thread_id)`
  // indexing (`num_work_groups` maps to total grid blocks) and ignore
  // `NumWorkClusters`. GPU cluster launch configuration is carried directly on
  // `LaunchDimensions::cluster_dims()`, so leave `NumWorkClusters` at its
  // default `{1, 1, 1}`.
  return WorkDimensions{
      NumWorkClusters{},
      NumWorkGroups{block_counts_.x, block_counts_.y, block_counts_.z},
      NumWorkItems{thread_counts_per_block_.x, thread_counts_per_block_.y,
                   thread_counts_per_block_.z}};
}

LaunchDimensions CalculateLaunchDimensions(
    const Shape& shape, const se::DeviceDescription& gpu_device_info,
    int unroll_factor, std::optional<int64_t> max_threads_per_block) {
  int64_t num_elements = ShapeUtil::ElementsIn(shape);
  if (num_elements <= 1) {
    return LaunchDimensions();
  }
  num_elements = CeilOfRatio(num_elements, int64_t{unroll_factor});
  const int kWarpSchedulers = 4;

  const int64_t max_threads = max_threads_per_block.value_or(
      gpu_device_info.threads_per_warp() * kWarpSchedulers);
  CHECK_GT(max_threads, 0) << "max_threads_per_block must be positive";
  int64_t threads_per_block = std::min<int64_t>(max_threads, num_elements);

  int64_t num_blocks_total = CeilOfRatio(num_elements, threads_per_block);
  int64_t num_blocks_y = CeilOfRatio<uint64_t>(
      num_blocks_total, gpu_device_info.block_dim_limit().x);
  int64_t num_blocks_x = CeilOfRatio(num_blocks_total, num_blocks_y);

  return LaunchDimensions(se::BlockDim(num_blocks_x, num_blocks_y, 1),
                          se::ThreadDim(threads_per_block, 1, 1));
}

LaunchDimensionsProto LaunchDimensions::ToProto() const {
  LaunchDimensionsProto proto;
  *proto.mutable_block_counts() = block_counts_.ToProto();
  *proto.mutable_thread_counts_per_block() = thread_counts_per_block_.ToProto();
  if (cluster_dims_.has_value()) {
    *proto.mutable_cluster_dims() = cluster_dims_->ToProto();
  }
  return proto;
}

absl::StatusOr<LaunchDimensions> LaunchDimensions::FromProto(
    const LaunchDimensionsProto& proto) {
  ABSL_ASSIGN_OR_RETURN(stream_executor::BlockDim block_counts,
                   stream_executor::BlockDim::FromProto(proto.block_counts()));
  ABSL_ASSIGN_OR_RETURN(
      stream_executor::ThreadDim thread_counts_per_block,
      stream_executor::ThreadDim::FromProto(proto.thread_counts_per_block()));
  std::optional<stream_executor::ClusterDim> cluster_dims;
  if (proto.has_cluster_dims()) {
    ABSL_ASSIGN_OR_RETURN(cluster_dims, stream_executor::ClusterDim::FromProto(
                                       proto.cluster_dims()));
  }
  return LaunchDimensions{block_counts, thread_counts_per_block, cluster_dims};
}
}  // namespace gpu
}  // namespace xla
