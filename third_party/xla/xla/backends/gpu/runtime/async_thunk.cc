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

#include "xla/backends/gpu/runtime/async_thunk.h"

#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <variant>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "xla/backends/gpu/runtime/async_execution.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_state.h"
#include "xla/backends/gpu/runtime/execution_stream_id.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/backends/gpu/runtime/traced_command_buffer.h"
#include "xla/debug_options_flags.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/trace_command_buffer_factory.h"
#include "xla/util.h"

namespace xla::gpu {

namespace {

bool IsCommunicationThunk(const Thunk* thunk) {
  if (thunk->IsCollective()) {
    return true;
  }
  switch (thunk->kind()) {
    case Thunk::kCollectiveKernel:
    case Thunk::kCollectiveMetadata:
    case Thunk::kHostRecv:
    case Thunk::kHostRecvDone:
    case Thunk::kHostSend:
    case Thunk::kHostSendDone:
      return true;
    case Thunk::kAsyncStart:
      return static_cast<const AsyncStartThunk*>(thunk)
          ->execution_stream_id()
          .is_communication();
    default:
      return false;
  }
}

}  // namespace

//===----------------------------------------------------------------------===//
// AsyncStartThunk
//===----------------------------------------------------------------------===//

AsyncStartThunk::AsyncStartThunk(ThunkInfo thunk_info,
                                 ExecutionStreamId execution_stream_id,
                                 ThunkSequence thunks, int devices_per_host)
    : Command(Thunk::kAsyncStart, std::move(thunk_info)),
      execution_stream_id_(execution_stream_id),
      executor_(std::move(thunks)),
      async_execution_(std::make_shared<AsyncExecution>(this->thunk_info(),
                                                        devices_per_host)) {}

AsyncStartThunk::AsyncStartThunk(
    ThunkInfo thunk_info, ExecutionStreamId execution_stream_id,
    ThunkSequence thunks, std::shared_ptr<AsyncExecution> async_execution)
    : Command(Thunk::kAsyncStart, std::move(thunk_info)),
      execution_stream_id_(execution_stream_id),
      executor_(std::move(thunks)),
      async_execution_(std::move(async_execution)) {}

std::string AsyncStartThunk::ToString(int indent) const {
  std::string result;
  absl::StrAppendFormat(&result, "stream=%v, async_id=%v\n",
                        execution_stream_id_, async_execution_id());
  absl::StrAppend(&result, executor_.thunks().ToString(indent + 1));
  return result;
}

absl::Status AsyncStartThunk::Prepare(const PrepareParams& params) {
  if (execution_stream_id_.is_locality_domain()) {
    ABSL_RETURN_IF_ERROR(
        executor_.thunks().WalkNested([&](Thunk* thunk) -> absl::Status {
          if (IsCommunicationThunk(thunk)) {
            return InvalidArgument(
                "Locality-domain async start contains unsupported "
                "communication thunk: %s",
                Thunk::KindToString(thunk->kind()));
          }
          return absl::OkStatus();
        }));
  }
  return executor_.Prepare(params);
}

absl::Status AsyncStartThunk::Initialize(const InitializeParams& params) {
  ABSL_RETURN_IF_ERROR(executor_.Initialize(params));
  return async_execution_->Initialize(params.execution_scoped_state,
                                      params.executor);
}

absl::Status AsyncStartThunk::ExecuteOnStream(const ExecuteParams& params) {
  auto get_async_stream = [&]() -> absl::StatusOr<se::Stream*> {
    if (execution_stream_id_.is_computation()) {
      uint64_t idx = execution_stream_id_.computation_id().value();
      if (idx >= params.additional_compute_streams.size()) {
        return InvalidArgument(
            "Invalid computation stream id: %v; only %d additional "
            "compute streams available",
            execution_stream_id_, params.additional_compute_streams.size());
      }
      return params.additional_compute_streams[idx];
    }
    if (execution_stream_id_.is_memcpy()) {
      MemcpyStreamId id = execution_stream_id_.memcpy_id();
      if (id != kMemcpyD2HStreamId && id != kMemcpyH2DStreamId) {
        return InvalidArgument("Invalid memcpy stream id: %d", id.value());
      }
      bool is_d2h = id == kMemcpyD2HStreamId;
      se::Stream* stream =
          is_d2h ? params.device_to_host_stream : params.host_to_device_stream;
      if (stream == nullptr) {
        return Internal("%s stream is not available for async execution",
                        is_d2h ? "device_to_host" : "host_to_device");
      }
      return stream;
    }
    if (execution_stream_id_.is_communication()) {
      return params.collective_params->async_streams.at(
          execution_stream_id_.communication_id().value());
    }
    auto it = params.locality_domain_streams.find(
        execution_stream_id_.locality_domain_id());
    if (it == params.locality_domain_streams.end()) {
      return InvalidArgument(
          "No execution stream available for locality-domain stream id: %v",
          execution_stream_id_);
    }
    if (it->second == nullptr) {
      return InvalidArgument(
          "Null execution stream for locality-domain stream id: %v",
          execution_stream_id_);
    }
    return it->second;
  };

  ABSL_ASSIGN_OR_RETURN(se::Stream * async_stream, std::invoke(get_async_stream));
  XLA_VLOG_DEVICE(1, async_stream->parent()->device_ordinal())
      << absl::StreamFormat("Execute async for `%s`: stream_id=%v, stream=%p",
                            profile_annotation(), execution_stream_id_,
                            async_stream);

  // Execute the nested thunks on the async stream. The guard will record the
  // completion event when it goes out of scope.
  ABSL_ASSIGN_OR_RETURN(auto guard,
                   async_execution_->Start(params.execution_scoped_state,
                                           params.stream, async_stream));
  return ExecuteNestedOnStream(params, async_stream);
}

absl::Status AsyncStartThunk::ExecuteNestedOnStream(const ExecuteParams& params,
                                                    se::Stream* stream,
                                                    bool track_execution) {
  if (stream == nullptr) {
    return InvalidArgument("Async nested execution stream must not be null");
  }
  ExecuteParams nested_params = params.WithComputeStream(stream);
  return track_execution
             ? executor_.ExecuteOnStream(nested_params)
             : executor_.ExecuteOnStreamWithoutTracking(nested_params);
}

Thunk::BufferUses AsyncStartThunk::buffer_uses() const {
  if (!execution_stream_id_.is_locality_domain()) {
    return {};
  }
  BufferUses uses;
  for (const std::unique_ptr<Thunk>& thunk : executor_.thunks()) {
    thunk->Walk([&](const Thunk* nested) {
      BufferUses nested_uses = nested->buffer_uses();
      uses.insert(uses.end(), std::make_move_iterator(nested_uses.begin()),
                  std::make_move_iterator(nested_uses.end()));
    });
  }
  return uses;
}

bool AsyncStartThunk::requires_update_on_execute() const {
  if (!execution_stream_id_.is_locality_domain()) {
    return false;
  }
  bool requires_update = false;
  for (const std::unique_ptr<Thunk>& thunk : executor_.thunks()) {
    thunk->Walk([&](const Thunk* nested) {
      if (const auto* command = dynamic_cast<const Command*>(nested)) {
        requires_update |= command->requires_update_on_execute();
      }
    });
  }
  return requires_update;
}

absl::Status AsyncStartThunk::WalkNestedCommands(CommandWalker callback) {
  return executor_.thunks().WalkNested([&](Thunk* nested) -> absl::Status {
    if (auto* command = dynamic_cast<Command*>(nested)) {
      return callback(command);
    }
    return absl::OkStatus();
  });
}

// TODO(keshavb): Support per-node green-context binding in CudaCommandBuffer
// (via cuCtxFromGreenCtx) and lower locality-domain AsyncStartThunks via a
// nested CommandExecutor so each wrapped thunk uses its own Record()
// implementation instead of whole-region stream capture.
absl::StatusOr<const se::CommandBuffer::Command*> AsyncStartThunk::Record(
    const Thunk::ExecuteParams& execute_params,
    const RecordParams& record_params, RecordAction record_action,
    se::CommandBuffer* command_buffer) {
  if (!execution_stream_id_.is_locality_domain()) {
    return Unimplemented(
        "AsyncStartThunk::Record is only supported for locality domains");
  }
  LocalityDomainStreamId locality_domain_id =
      execution_stream_id_.locality_domain_id();
  auto stream_it =
      execute_params.locality_domain_streams.find(locality_domain_id);
  if (stream_it == execute_params.locality_domain_streams.end()) {
    return InvalidArgument(
        "No command-buffer trace stream for locality domain %d",
        locality_domain_id.value());
  }
  se::Stream* locality_stream = stream_it->second;
  if (locality_stream == nullptr) {
    return InvalidArgument(
        "Null command-buffer trace stream for locality domain %d",
        locality_domain_id.value());
  }
  if (execute_params.stream == nullptr ||
      locality_stream->parent() != execute_params.stream->parent()) {
    return FailedPrecondition(
        "Locality-domain command buffer stream belongs to a different "
        "executor for locality domain %d",
        locality_domain_id.value());
  }

  auto trace = [&](se::Stream* capture_stream) {
    Thunk::ExecuteParams record_execute_params = execute_params;
    record_execute_params.launch_ordering = nullptr;
    return ExecuteNestedOnStream(record_execute_params, capture_stream,
                                 /*track_execution=*/false);
  };
  se::CommandBuffer* child = nullptr;
  if (requires_update_on_execute()) {
    struct UncachedChildState : public CommandState {
      std::unique_ptr<se::CommandBuffer> command_buffer;
    };
    auto* state = record_params.state.GetOrCreate<UncachedChildState>(
        this, command_buffer);
    ABSL_ASSIGN_OR_RETURN(state->command_buffer,
                     se::TraceCommandBufferFactory::Create(
                         locality_stream->parent(), locality_stream,
                         std::move(trace), se::CommandBuffer::Mode::kNested));
    if (priority() != se::StreamPriority::Default) {
      ABSL_RETURN_IF_ERROR(state->command_buffer->SetPriority(priority()));
    }
    child = state->command_buffer.get();
  } else {
    TracedCommandBuffer* traced =
        record_params.state.GetOrCreate<TracedCommandBuffer>(
            this, command_buffer, [&] {
              const auto& debug_options = xla::GetDebugOptionsFromFlags();
              return std::make_unique<TracedCommandBuffer>(
                  this, buffer_uses(),
                  debug_options.xla_cmd_buffer_trace_cache_size());
            });
    ABSL_ASSIGN_OR_RETURN(
        child, traced->GetOrTraceCommandBuffer(
                   execute_params.buffer_allocations, locality_stream->parent(),
                   locality_stream, trace, priority()));
  }

  if (auto* create = std::get_if<RecordCreate>(&record_action)) {
    return command_buffer->CreateChildCommand(*child, create->dependencies);
  }
  if (auto* update = std::get_if<RecordUpdate>(&record_action)) {
    ABSL_RETURN_IF_ERROR(
        command_buffer->UpdateChildCommand(update->command, *child));
    return update->command;
  }
  return Internal("Invalid locality-domain command record action");
}

absl::Status AsyncStartThunk::WalkNested(Walker pre_order, Walker post_order) {
  return executor_.thunks().WalkNested(pre_order, post_order);
}

absl::Status AsyncStartThunk::TransformNested(Transformer callback) {
  return executor_.thunks().TransformNested(callback);
}

AsyncExecutionId AsyncStartThunk::async_execution_id() const {
  return AsyncExecutionId(thunk_info().thunk_id.value());
}

std::shared_ptr<AsyncExecution> AsyncStartThunk::async_execution() const {
  return async_execution_;
}

//===----------------------------------------------------------------------===//
// AsyncDoneThunk
//===----------------------------------------------------------------------===//

AsyncDoneThunk::AsyncDoneThunk(ThunkInfo thunk_info,
                               std::shared_ptr<AsyncExecution> async_execution)
    : Command(Kind::kAsyncDone, std::move(thunk_info)),
      async_execution_(std::move(async_execution)) {}

std::string AsyncDoneThunk::ToString(int indent) const {
  return absl::StrFormat("async_id=%v", async_execution_id());
}

absl::Status AsyncDoneThunk::ExecuteOnStream(const ExecuteParams& params) {
  return async_execution_->Done(params.execution_scoped_state, params.stream);
}

absl::StatusOr<const se::CommandBuffer::Command*> AsyncDoneThunk::Record(
    const Thunk::ExecuteParams& execute_params,
    const RecordParams& record_params, RecordAction record_action,
    se::CommandBuffer* command_buffer) {
  if (auto* create = std::get_if<RecordCreate>(&record_action)) {
    return command_buffer->CreateEmptyCmd(create->dependencies, priority());
  }
  if (auto* update = std::get_if<RecordUpdate>(&record_action)) {
    // No parameters to update; return existing node unchanged.
    return update->command;
  }
  return Internal("Invalid record action");
}

AsyncExecutionId AsyncDoneThunk::async_execution_id() const {
  return AsyncExecutionId(async_execution_->start_thunk_id().value());
}

std::shared_ptr<AsyncExecution> AsyncDoneThunk::async_execution() const {
  return async_execution_;
}

//===----------------------------------------------------------------------===//
// AsyncStartThunk/AsyncDoneThunk serialization
//===----------------------------------------------------------------------===//

absl::StatusOr<ThunkProto> AsyncStartThunk::ToProto() const {
  ThunkProto proto;
  *proto.mutable_thunk_info() = thunk_info().ToProto();

  AsyncStartThunkProto* start_proto = proto.mutable_async_start_thunk();
  start_proto->set_async_execution_id(async_execution_id().value());

  if (execution_stream_id_.is_computation()) {
    start_proto->set_computation_stream_id(
        execution_stream_id_.computation_id().value());
  } else if (execution_stream_id_.is_memcpy()) {
    start_proto->set_memcpy_stream_id(execution_stream_id_.memcpy_id().value());
  } else if (execution_stream_id_.is_communication()) {
    start_proto->set_communication_stream_id(
        execution_stream_id_.communication_id().value());
  } else {
    start_proto->set_locality_domain_stream_id(
        execution_stream_id_.locality_domain_id().value());
  }

  start_proto->mutable_thunks();
  for (const auto& thunk : executor_.thunks()) {
    ABSL_ASSIGN_OR_RETURN(*start_proto->mutable_thunks()->add_thunks(),
                     thunk->ToProto());
  }
  return proto;
}

absl::StatusOr<std::unique_ptr<AsyncStartThunk>> AsyncStartThunk::FromProto(
    ThunkInfo thunk_info, const AsyncStartThunkProto& proto,
    const Deserializer& deserializer, AsyncExecutionMap& async_executions,
    int devices_per_host) {
  auto make_stream_id = [&]() -> absl::StatusOr<ExecutionStreamId> {
    switch (proto.execution_stream_id_case()) {
      case AsyncStartThunkProto::kComputationStreamId:
        return ComputationStreamId(proto.computation_stream_id());
      case AsyncStartThunkProto::kCommunicationStreamId:
        return CommunicationStreamId(proto.communication_stream_id());
      case AsyncStartThunkProto::kMemcpyStreamId: {
        MemcpyStreamId id(proto.memcpy_stream_id());
        if (id != kMemcpyD2HStreamId && id != kMemcpyH2DStreamId) {
          return InvalidArgument(
              "Invalid memcpy stream id in AsyncStartThunk: %d", id.value());
        }
        return id;
      }
      case AsyncStartThunkProto::kLocalityDomainStreamId:
        return LocalityDomainStreamId(proto.locality_domain_stream_id());
      default:
        return Internal("Unknown execution stream id type in AsyncStartThunk");
    }
  };
  ABSL_ASSIGN_OR_RETURN(ExecutionStreamId execution_stream_id, make_stream_id());

  ThunkSequence nested;
  for (const auto& thunk_proto : proto.thunks().thunks()) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Thunk> thunk, deserializer(thunk_proto));
    nested.push_back(std::move(thunk));
  }

  auto start_thunk = std::make_unique<AsyncStartThunk>(
      std::move(thunk_info), execution_stream_id, std::move(nested),
      devices_per_host);

  AsyncExecutionId id(proto.async_execution_id());
  async_executions[id] = start_thunk->async_execution();

  return start_thunk;
}

absl::StatusOr<ThunkProto> AsyncDoneThunk::ToProto() const {
  ThunkProto proto;
  *proto.mutable_thunk_info() = thunk_info().ToProto();

  AsyncDoneThunkProto* done_proto = proto.mutable_async_done_thunk();
  done_proto->set_async_execution_id(async_execution_id().value());
  return proto;
}

absl::StatusOr<std::unique_ptr<AsyncDoneThunk>> AsyncDoneThunk::FromProto(
    ThunkInfo thunk_info, const AsyncDoneThunkProto& proto,
    AsyncExecutionMap& async_executions) {
  AsyncExecutionId id(proto.async_execution_id());
  auto it = async_executions.find(id);
  if (it == async_executions.end()) {
    return Internal(
        "Async execution not found for id %d. AsyncStartThunk must be "
        "deserialized before AsyncDoneThunk.",
        id.value());
  }
  return std::make_unique<AsyncDoneThunk>(std::move(thunk_info), it->second);
}

}  // namespace xla::gpu
