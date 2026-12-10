/* Copyright 2019 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_RUNTIME_ALL_GATHER_THUNK_H_
#define XLA_BACKENDS_GPU_RUNTIME_ALL_GATHER_THUNK_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/base/call_once.h"
#include "absl/container/node_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/core/collectives/communicator.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/buffer_allocation.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/stream.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

struct AllGatherConfig {
  CollectiveConfig config;
  bool enable_gxl = false;
};

// Thunk that performs an All-Gather among CUDA GPU-based replicas.
class AllGatherThunk : public CollectiveThunk {
 public:
  AllGatherThunk(ThunkInfo thunk_info, const HloAllGatherInstruction* inst,
                 std::vector<Buffer> buffers);
  AllGatherThunk(ThunkInfo thunk_info, AllGatherConfig config,
                 std::vector<Buffer> buffers,
                 CollectivesMode collectives_mode =
                     DebugOptions::COLLECTIVES_PRIVATE_MEMORY);
  AllGatherThunk(ThunkInfo thunk_info, CollectiveConfig config,
                 std::vector<Buffer> buffers,
                 CollectivesMode collectives_mode =
                     DebugOptions::COLLECTIVES_PRIVATE_MEMORY);

  static const char* GetHloOpName() { return "all-gather-start"; }

  static absl::Status CheckImplementable(const HloAllGatherInstruction* inst,
                                         int64_t replica_count,
                                         int64_t partition_count);

  static CollectiveOpGroupMode GetGroupMode(
      const HloAllGatherInstruction* inst);

  const CollectiveConfig& config() const override { return config_.config; }

  CollectiveCliqueRequests::CliqueRequirements GetCliqueRequirements(
      const GpuCliqueKey& clique_key, const PrepareParams& params) override;

  static absl::StatusOr<std::unique_ptr<AllGatherThunk>> FromProto(
      ThunkInfo thunk_info, const AllGatherThunkProto& thunk_proto,
      absl::Span<const BufferAllocation> buffer_allocations);

  absl::StatusOr<ThunkProto> ToProto() const override;

  absl::StatusOr<bool> SupportsLaunchCompletion(
      const ExecuteParams& params) const override;

 protected:
  bool RequiresRendezvous() const override { return true; }

  bool CanUseSymmetricBuffer() const override { return true; }

  absl::Status PrepareCollective(const PrepareParams& params,
                                 const GpuCliqueKey& clique_key) override;

  absl::Status RunCollective(const ExecuteParams& params,
                             const GpuCliqueKey& clique_key, se::Stream& stream,
                             Communicator& comm) override;

 private:
  const AllGatherConfig config_;
};

// Takes the launch event only if there is at least one launch that records it.
absl::Status RunAllGather(
    std::vector<DeviceBufferPair>& buffers, se::Stream& stream,
    Communicator& comm,
    absl::FunctionRef<absl::StatusOr<se::Event*>()> take_launch_event =
        []() -> absl::StatusOr<se::Event*> { return nullptr; });

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_ALL_GATHER_THUNK_H_
