/* Copyright 2024 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_RUNTIME_COLLECTIVE_GROUP_THUNK_H_
#define XLA_BACKENDS_GPU_RUNTIME_COLLECTIVE_GROUP_THUNK_H_

#include <memory>
#include <string>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/backends/gpu/runtime/traced_command.h"
#include "xla/service/buffer_allocation.h"
#include "xla/stream_executor/command_buffer.h"

namespace xla::gpu {

// Collective group thunk fuses together a set of arbitrary collective
// operations into a single group call in order for them to be dispatched
// together. Implementation is backend-specific and might not be supported by
// all collective implementations.
class CollectiveGroupThunk : public TracedCommand {
 public:
  CollectiveGroupThunk(ThunkInfo thunk_info, Thunk::Kind kind,
                       ThunkSequence thunks);
  absl::Status Prepare(const PrepareParams& params) override;
  absl::Status ExecuteOnStream(const Thunk::ExecuteParams& params) override;
  absl::Status Initialize(const InitializeParams& params) override;
  absl::StatusOr<const se::CommandBuffer::Command*> Record(
      const ExecuteParams& execute_params, const RecordParams& record_params,
      RecordAction record_action, se::CommandBuffer* command_buffer) override;

  bool requires_update_on_initialize() const override { return true; }
  bool requires_warmup() const override { return true; }

  BufferUses buffer_uses() const override;

  const ThunkSequence& thunks() const { return executor_.thunks(); }

  absl::Status WalkNested(Walker pre_order, Walker post_order) override;
  absl::Status TransformNested(Transformer callback) override;

  static absl::StatusOr<std::unique_ptr<CollectiveGroupThunk>> FromProto(
      ThunkInfo thunk_info, const CollectiveGroupThunkProto& thunk_proto,
      absl::Span<const BufferAllocation> buffer_allocations,
      const Deserializer& deserializer);

  absl::StatusOr<ThunkProto> ToProto() const override;

  std::string ToString(int indent) const override;

 private:
  // Launches the thunks that the filter accepts as one group.
  absl::Status ExecuteGroup(const ExecuteParams& params,
                            absl::FunctionRef<bool(const Thunk&)> in_group);

  ThunkExecutor executor_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_COLLECTIVE_GROUP_THUNK_H_
