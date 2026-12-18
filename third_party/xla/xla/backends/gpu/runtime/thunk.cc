/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/thunk.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/execution_stream_id.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/backends/gpu/runtime/launch_ordering.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_id.h"
#include "xla/backends/gpu/runtime/thunk_kind.pb.h"
#include "xla/executable_run_options.h"
#include "xla/ffi/execution_context.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/runtime/buffer_use.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/stream_executor/stream.h"
#include "xla/util.h"

namespace xla::gpu {

//===----------------------------------------------------------------------===//
// Thunk::ExecutableSource
//===----------------------------------------------------------------------===//

const BinaryMap& Thunk::ExecutableSource::EmptyDnnCompiledGraphs() {
  static const absl::NoDestructor<BinaryMap> kEmpty;
  return *kEmpty;
}

//===----------------------------------------------------------------------===//
// Thunk::ExecuteParams
//===----------------------------------------------------------------------===//

Thunk::ExecuteParams Thunk::ExecuteParams::Create(
    const ServiceExecutableRunOptions& run_options,
    const BufferAllocations& buffer_allocations, se::Stream* stream,
    se::Stream* command_buffer_trace_stream,
    CollectiveParams* collective_params, CollectiveCliques* collective_cliques,
    CollectiveMemory* collective_memory,
    std::vector<se::Stream*> additional_compute_streams,
    ExecutionScopedState* execution_scoped_state,
    std::optional<absl::Span<const BufferAllocation::Index>>
        persistent_alloc_indices,
    absl::flat_hash_map<LocalityDomainStreamId, se::Stream*>
        locality_domain_streams) {
  const gpu::GpuExecutableRunOptions* gpu_opts =
      run_options.run_options().gpu_executable_run_options();

  bool enable_mock_collectives =
      gpu_opts ? gpu_opts->enable_mock_collectives() : false;

  uint64_t rng_seed =
      static_cast<uint64_t>(run_options.run_options().rng_seed());

  return ExecuteParams(
      &buffer_allocations, stream, command_buffer_trace_stream,
      collective_params, collective_cliques, collective_memory,
      run_options.run_options().device_to_host_stream(),
      run_options.run_options().host_to_device_stream(),
      run_options.run_options().send_device_memory_function(),
      run_options.run_options().recv_device_memory_function(),
      run_options.run_options().custom_options(),
      run_options.run_options().ffi_execution_context(),
      additional_compute_streams, execution_scoped_state,
      enable_mock_collectives, run_options.run_options().run_id().ToInt(),
      rng_seed, persistent_alloc_indices, std::move(locality_domain_streams));
}

Thunk::ExecuteParams Thunk::ExecuteParams::CloneWithNewAllocations(
    const Thunk::ExecuteParams& params,
    const BufferAllocations& buffer_allocations) {
  ExecuteParams new_params = params;
  new_params.buffer_allocations = &buffer_allocations;
  return new_params;
}

Thunk::ExecuteParams Thunk::ExecuteParams::WithComputeStream(
    se::Stream* stream) const {
  ExecuteParams params = *this;
  params.stream = stream;
  return params;
}

Thunk::ExecuteParams::ExecuteParams(
    const BufferAllocations* buffer_allocations, se::Stream* stream,
    se::Stream* command_buffer_trace_stream,
    CollectiveParams* collective_params, CollectiveCliques* collective_cliques,
    CollectiveMemory* collective_memory, se::Stream* device_to_host_stream,
    se::Stream* host_to_device_stream,
    SendDeviceMemoryFunction* send_device_memory_function,
    RecvDeviceMemoryFunction* recv_device_memory_function,
    const CustomOptions* custom_options,
    const ffi::ExecutionContext* ffi_execution_context,
    std::vector<se::Stream*> additional_compute_streams,
    ExecutionScopedState* execution_scoped_state, bool mock_collectives,
    int64_t execution_id, uint64_t rng_seed,
    std::optional<absl::Span<const BufferAllocation::Index>>
        persistent_alloc_indices,
    absl::flat_hash_map<LocalityDomainStreamId, se::Stream*>
        locality_domain_streams)
    : buffer_allocations(buffer_allocations),
      stream(stream),
      command_buffer_trace_stream(command_buffer_trace_stream),
      collective_params(collective_params),
      collective_cliques(collective_cliques),
      collective_memory(collective_memory),
      device_to_host_stream(device_to_host_stream),
      host_to_device_stream(host_to_device_stream),
      send_device_memory_function(send_device_memory_function),
      recv_device_memory_function(recv_device_memory_function),
      custom_options(custom_options),
      ffi_execution_context(ffi_execution_context),
      additional_compute_streams(additional_compute_streams),
      locality_domain_streams(std::move(locality_domain_streams)),
      execution_scoped_state(execution_scoped_state),
      mock_collectives(mock_collectives),
      execution_id(execution_id),
      rng_seed(rng_seed),
      persistent_alloc_indices(persistent_alloc_indices) {}

//===----------------------------------------------------------------------===//

ThunkKindProto Thunk::KindToProto(Kind kind) {
  switch (kind) {
    case kAllGather:
      return THUNK_KIND_ALL_GATHER;
    case kAllReduce:
      return THUNK_KIND_ALL_REDUCE;
    case kAllToAll:
      return THUNK_KIND_ALL_TO_ALL;
    case kAsyncDone:
      return THUNK_KIND_ASYNC_DONE;
    case kAsyncStart:
      return THUNK_KIND_ASYNC_START;
    case kBuffersDebugChecksum:
      return THUNK_KIND_BUFFERS_DEBUG_CHECKSUM;
    case kBuffersDebugFloatCheck:
      return THUNK_KIND_BUFFERS_DEBUG_FLOAT_CHECK;
    case kCollectiveBroadcast:
      return THUNK_KIND_COLLECTIVE_BROADCAST;
    case kCollectiveReduce:
      return THUNK_KIND_COLLECTIVE_REDUCE;
    case kCollectiveKernel:
      return THUNK_KIND_COLLECTIVE_KERNEL;
    case kCollectiveMetadata:
      return THUNK_KIND_COLLECTIVE_METADATA;
    case kCollectivePermute:
      return THUNK_KIND_COLLECTIVE_PERMUTE;
    case kCommand:
      return THUNK_KIND_UNSPECIFIED;
    case kCommandBuffer:
      return THUNK_KIND_COMMAND_BUFFER;
    case kConditional:
      return THUNK_KIND_CONDITIONAL;
    case kConvolution:
      return THUNK_KIND_CONVOLUTION;
    case kConvolutionReorder:
      return THUNK_KIND_CONVOLUTION_REORDER;
    case kCopy:
      return THUNK_KIND_COPY;
    case kCuDnn:
      return THUNK_KIND_CU_DNN;
    case kCublasLtMatmul:
      return THUNK_KIND_CUBLAS_LT_MATMUL;
    case kCustomCall:
      return THUNK_KIND_CUSTOM_CALL;
    case kCustomKernel:
      return THUNK_KIND_CUSTOM_KERNEL;
    case kDynamicSliceFusion:
      return THUNK_KIND_DYNAMIC_SLICE_FUSION;
    case kFft:
      return THUNK_KIND_FFT;
    case kGemm:
      return THUNK_KIND_GEMM;
    case kGroup:
      return THUNK_KIND_GROUP;
    case kHostExecuteDone:
      return THUNK_KIND_HOST_EXECUTE_DONE;
    case kHostExecuteStart:
      return THUNK_KIND_HOST_EXECUTE_START;
    case kHostRecv:
      return THUNK_KIND_HOST_RECV;
    case kHostRecvDone:
      return THUNK_KIND_HOST_RECV_DONE;
    case kHostSend:
      return THUNK_KIND_HOST_SEND;
    case kHostSendDone:
      return THUNK_KIND_HOST_SEND_DONE;
    case kInfeed:
      return THUNK_KIND_INFEED;
    case kKernel:
      return THUNK_KIND_KERNEL;
    case kMemset32BitValue:
      return THUNK_KIND_MEMSET32_BIT_VALUE;
    case kMemzero:
      return THUNK_KIND_MEMZERO;
    case kNorm:
      return THUNK_KIND_NORM;
    case kOutfeed:
      return THUNK_KIND_OUTFEED;
    case kPartitionId:
      return THUNK_KIND_PARTITION_ID;
    case kRaggedAllToAll:
      return THUNK_KIND_RAGGED_ALL_TO_ALL;
    case kRecv:
      return THUNK_KIND_RECV;
    case kReduceScatter:
      return THUNK_KIND_REDUCE_SCATTER;
    case kReplicaId:
      return THUNK_KIND_REPLICA_ID;
    case kRngGetAndUpdateState:
      return THUNK_KIND_RNG_GET_AND_UPDATE_STATE;
    case kRngSeed:
      return THUNK_KIND_RNG_SEED;
    case kSend:
      return THUNK_KIND_SEND;
    case kSequential:
      return THUNK_KIND_SEQUENTIAL;
    case kTriangularSolve:
      return THUNK_KIND_TRIANGULAR_SOLVE;
    case kWhile:
      return THUNK_KIND_WHILE;
  };
}

absl::StatusOr<Thunk::Kind> Thunk::KindFromProto(ThunkKindProto kind) {
  switch (kind) {
    case THUNK_KIND_ALL_GATHER:
      return kAllGather;
    case THUNK_KIND_ALL_REDUCE:
      return kAllReduce;
    case THUNK_KIND_ALL_TO_ALL:
      return kAllToAll;
    case THUNK_KIND_ASYNC_DONE:
      return kAsyncDone;
    case THUNK_KIND_ASYNC_START:
      return kAsyncStart;
    case THUNK_KIND_BUFFERS_DEBUG_CHECKSUM:
      return kBuffersDebugChecksum;
    case THUNK_KIND_BUFFERS_DEBUG_FLOAT_CHECK:
      return kBuffersDebugFloatCheck;
    case THUNK_KIND_COLLECTIVE_BROADCAST:
      return kCollectiveBroadcast;
    case THUNK_KIND_COLLECTIVE_REDUCE:
      return kCollectiveReduce;
    case THUNK_KIND_COLLECTIVE_KERNEL:
      return kCollectiveKernel;
    case THUNK_KIND_COLLECTIVE_METADATA:
      return kCollectiveMetadata;
    case THUNK_KIND_COLLECTIVE_PERMUTE:
      return kCollectivePermute;
    case THUNK_KIND_COMMAND_BUFFER:
      return kCommandBuffer;
    case THUNK_KIND_CONDITIONAL:
      return kConditional;
    case THUNK_KIND_CONVOLUTION:
      return kConvolution;
    case THUNK_KIND_CONVOLUTION_REORDER:
      return kConvolutionReorder;
    case THUNK_KIND_COPY:
      return kCopy;
    case THUNK_KIND_CU_DNN:
      return kCuDnn;
    case THUNK_KIND_CUBLAS_LT_MATMUL:
      return kCublasLtMatmul;
    case THUNK_KIND_CUSTOM_CALL:
      return kCustomCall;
    case THUNK_KIND_CUSTOM_KERNEL:
      return kCustomKernel;
    case THUNK_KIND_DYNAMIC_SLICE_FUSION:
      return kDynamicSliceFusion;
    case THUNK_KIND_FFT:
      return kFft;
    case THUNK_KIND_GEMM:
      return kGemm;
    case THUNK_KIND_GROUP:
      return kGroup;
    case THUNK_KIND_HOST_EXECUTE_DONE:
      return kHostExecuteDone;
    case THUNK_KIND_HOST_EXECUTE_START:
      return kHostExecuteStart;
    case THUNK_KIND_HOST_RECV:
      return kHostRecv;
    case THUNK_KIND_HOST_RECV_DONE:
      return kHostRecvDone;
    case THUNK_KIND_HOST_SEND:
      return kHostSend;
    case THUNK_KIND_HOST_SEND_DONE:
      return kHostSendDone;
    case THUNK_KIND_INFEED:
      return kInfeed;
    case THUNK_KIND_KERNEL:
      return kKernel;
    case THUNK_KIND_MEMSET32_BIT_VALUE:
      return kMemset32BitValue;
    case THUNK_KIND_MEMZERO:
      return kMemzero;
    case THUNK_KIND_NORM:
      return kNorm;
    case THUNK_KIND_OUTFEED:
      return kOutfeed;
    case THUNK_KIND_PARTITION_ID:
      return kPartitionId;
    case THUNK_KIND_RAGGED_ALL_TO_ALL:
      return kRaggedAllToAll;
    case THUNK_KIND_RECV:
      return kRecv;
    case THUNK_KIND_REDUCE_SCATTER:
      return kReduceScatter;
    case THUNK_KIND_REPLICA_ID:
      return kReplicaId;
    case THUNK_KIND_RNG_GET_AND_UPDATE_STATE:
      return kRngGetAndUpdateState;
    case THUNK_KIND_RNG_SEED:
      return kRngSeed;
    case THUNK_KIND_SEND:
      return kSend;
    case THUNK_KIND_SEQUENTIAL:
      return kSequential;
    case THUNK_KIND_TRIANGULAR_SOLVE:
      return kTriangularSolve;
    case THUNK_KIND_WHILE:
      return kWhile;
    default:
      return absl::InternalError(absl::StrCat("Unknown ThunkKindProto:", kind));
  };
}

/*static*/ absl::string_view Thunk::KindToString(Thunk::Kind kind) {
#define CASE(x)  \
  case Thunk::x: \
    return #x
  switch (kind) {
    // # go/keep-sorted start
    CASE(kAllGather);
    CASE(kAllReduce);
    CASE(kAllToAll);
    CASE(kAsyncDone);
    CASE(kAsyncStart);
    CASE(kBuffersDebugChecksum);
    CASE(kBuffersDebugFloatCheck);
    CASE(kCollectiveBroadcast);
    CASE(kCollectiveKernel);
    CASE(kCollectiveMetadata);
    CASE(kCollectivePermute);
    CASE(kCollectiveReduce);
    CASE(kCommand);
    CASE(kCommandBuffer);
    CASE(kConditional);
    CASE(kConvolution);
    CASE(kConvolutionReorder);
    CASE(kCopy);
    CASE(kCuDnn);
    CASE(kCublasLtMatmul);
    CASE(kCustomCall);
    CASE(kCustomKernel);
    CASE(kDynamicSliceFusion);
    CASE(kFft);
    CASE(kGemm);
    CASE(kGroup);
    CASE(kHostExecuteDone);
    CASE(kHostExecuteStart);
    CASE(kHostRecv);
    CASE(kHostRecvDone);
    CASE(kHostSend);
    CASE(kHostSendDone);
    CASE(kInfeed);
    CASE(kKernel);
    CASE(kMemset32BitValue);
    CASE(kMemzero);
    CASE(kNorm);
    CASE(kOutfeed);
    CASE(kPartitionId);
    CASE(kRaggedAllToAll);
    CASE(kRecv);
    CASE(kReduceScatter);
    CASE(kReplicaId);
    CASE(kRngGetAndUpdateState);
    CASE(kRngSeed);
    CASE(kSend);
    CASE(kSequential);
    CASE(kTriangularSolve);
    CASE(kWhile);
    // # go/keep-sorted end
  }
}

std::ostream& operator<<(std::ostream& os, Thunk::Kind kind) {
  return os << Thunk::KindToString(kind);
}

bool IsReductionCollective(Thunk::Kind kind) {
  return kind == Thunk::kAllReduce || kind == Thunk::kReduceScatter ||
         kind == Thunk::kCollectiveReduce;
}

absl::StatusOr<Thunk::ThunkInfo> Thunk::ThunkInfo::FromProto(
    const ThunkInfoProto& proto) {
  Thunk::ThunkInfo thunk_info;
  thunk_info.profile_annotation = proto.profile_annotation();
  thunk_info.thunk_id = ThunkId(proto.thunk_id());
  if (proto.has_concurrent_region_id()) {
    thunk_info.concurrent_region_id = proto.concurrent_region_id();
  }
  return thunk_info;
}

Thunk::ThunkInfo Thunk::ThunkInfo::WithProfileAnnotation(
    const HloInstruction* instr, ThunkId thunk_id) {
  ThunkInfo thunk_info;
  thunk_info.profile_annotation = instr->name();
  thunk_info.thunk_id = thunk_id;
  auto gpu_backend_config = instr->backend_config<GpuBackendConfig>();
  return thunk_info;
}

absl::StatusOr<se::Event*> Thunk::ExecuteParams::TakeLaunchEvent(
    const Thunk* thunk, se::Stream* stream) const {
  if (launch_ordering == nullptr) {
    return nullptr;
  }
  return launch_ordering->TakeLaunchEvent(stream, thunk->profile_annotation());
}

bool Thunk::IsCollective() const {
  switch (kind()) {
    // go/keep-sorted start
    case kAllGather:
    case kAllReduce:
    case kAllToAll:
    case kCollectiveBroadcast:
    case kCollectivePermute:
    case kCollectiveReduce:
    case kGroup:
    case kRaggedAllToAll:
    case kRecv:
    case kReduceScatter:
    case kSend:
      // go/keep-sorted end
      return true;
    default:
      return false;
  }
}

absl::Status Thunk::WalkNested(Walker, Walker) { return absl::OkStatus(); }

absl::Status Thunk::WalkNested(ConstWalker, ConstWalker) const {
  return absl::OkStatus();
}

ThunkMetadataProto Thunk::ToMetadataProto() const {
  ThunkMetadataProto metadata_proto;
  *metadata_proto.mutable_thunk_info() = thunk_info_.ToProto();
  metadata_proto.set_thunk_kind(KindToString(kind_));
  return metadata_proto;
}

ThunkMetadataListProto GetMetadataListProtoFromThunkGraph(
    const ThunkSequence& thunk_sequence) {
  ThunkMetadataListProto metadata_list_proto;
  for (auto& thunk : thunk_sequence) {
    thunk->Walk([&metadata_list_proto](const Thunk* thunk) {
      *metadata_list_proto.add_thunk_metadata() = thunk->ToMetadataProto();
    });
  }
  return metadata_list_proto;
}

ThunkInfoProto Thunk::ThunkInfo::ToProto() const {
  ThunkInfoProto proto;
  proto.set_profile_annotation(profile_annotation);
  proto.set_thunk_id(thunk_id.value());
  if (concurrent_region_id.has_value()) {
    proto.set_concurrent_region_id(*concurrent_region_id);
  }
  return proto;
}

//===----------------------------------------------------------------------===//
// ThunkSequence implementation.
//===----------------------------------------------------------------------===//

// Returns index of the nearest thunk before `i` that conflicts on buffers.
static std::optional<int64_t> PrevDep(
    absl::Span<const BufferUse::ReadWriteSet> rw_sets, int64_t i) {
  for (int64_t j = i - 1; j >= 0; --j) {
    if (rw_sets[j].HasConflicts(rw_sets[i])) {
      return j;
    }
  }
  return std::nullopt;
}

// Returns index of the nearest thunk after `i` that conflicts on buffers.
static std::optional<int64_t> NextDep(
    absl::Span<const BufferUse::ReadWriteSet> rw_sets, int64_t i) {
  for (int64_t j = i + 1; j < rw_sets.size(); ++j) {
    if (rw_sets[j].HasConflicts(rw_sets[i])) {
      return j;
    }
  }
  return std::nullopt;
}

ThunkSequence::ThunkSequence(int64_t len)
    : std::vector<std::unique_ptr<Thunk>>(len) {}

ThunkSequence::ThunkSequence(std::vector<std::unique_ptr<Thunk>> thunks)
    : std::vector<std::unique_ptr<Thunk>>(std::move(thunks)) {}

ThunkSequence ThunkSequence::Empty() { return ThunkSequence(); }

ThunkSequence ThunkSequence::Of(std::unique_ptr<Thunk> thunk) {
  ThunkSequence thunks;
  thunks.Append(std::move(thunk));
  return thunks;
}

Thunk* ThunkSequence::Append(std::unique_ptr<Thunk> thunk) {
  return emplace_back(std::move(thunk)).get();
}

absl::Status ThunkSequence::WalkNested(Thunk::Walker callback) {
  for (auto& thunk : *this) {
    ABSL_RETURN_IF_ERROR(thunk->Walk(callback));
  }
  return absl::OkStatus();
}

absl::Status ThunkSequence::WalkNested(Thunk::ConstWalker callback) const {
  for (const auto& thunk : *this) {
    ABSL_RETURN_IF_ERROR(thunk->Walk(callback));
  }
  return absl::OkStatus();
}

absl::Status ThunkSequence::WalkNested(Thunk::Walker pre_order,
                                       Thunk::Walker post_order) {
  for (auto& thunk : *this) {
    ABSL_RETURN_IF_ERROR(thunk->Walk(pre_order, post_order));
  }
  return absl::OkStatus();
}

absl::Status ThunkSequence::WalkNested(Thunk::ConstWalker pre_order,
                                       Thunk::ConstWalker post_order) const {
  for (const auto& thunk : *this) {
    ABSL_RETURN_IF_ERROR(thunk->Walk(pre_order, post_order));
  }
  return absl::OkStatus();
}

absl::Status ThunkSequence::TransformNested(Thunk::Transformer callback) {
  for (std::unique_ptr<Thunk>& thunk : *this) {
    ABSL_RETURN_IF_ERROR(thunk->TransformNested(callback));
    ABSL_ASSIGN_OR_RETURN(thunk, callback(std::move(thunk)));
  }
  return absl::OkStatus();
}

// Format: one line per thunk, columns aligned:
//
//   ID:  KIND [prev=PPP (D) | next=NNN (D)] DESCRIPTION
//
//   ID:   three-digit thunk id
//   KIND: thunk kind, padded to the width of the longest kind
//   PPP:  thunk id of the nearest preceding thunk with a buffer conflict,
//         or "source" if there is no preceding conflict
//   NNN:  thunk id of the nearest following thunk with a buffer conflict,
//         or "sink" if there is no following conflict
//   D:    distance (in thunks) to that conflict
//
// Example:
//   001: kReplicaId      [source       | next=002 (1)] ...
//   002: kAsyncStart     [prev=001 (1) | next=003 (1)] ...
//   003: kAsyncDone      [prev=002 (1) | sink        ] ...
std::string ThunkSequence::ToString(int indent) const {
  std::string indent_str(indent * 2, ' ');

  if (empty()) {
    return absl::StrCat(indent_str, "No thunks.");
  }

  // Pre-compute buffer read-write sets for all thunks in this sequence.
  std::vector<BufferUse::ReadWriteSet> rw_sets(size());
  for (size_t i = 0; i < size(); ++i) {
    at(i)->Walk([&](auto* thunk) { rw_sets[i].AddAll(thunk->buffer_uses()); });
  }

  // Find a thunk with a longest kind string representation.
  size_t max_thunk_kind_len = 0;
  for (const auto& thunk : *this) {
    max_thunk_kind_len = std::max(max_thunk_kind_len,
                                  Thunk::KindToString(thunk->kind()).length());
  }

  // Pre-compute prev/next dependency strings and find max column widths.
  std::vector<std::string> prev_strs(size()), next_strs(size());
  size_t max_prev_len = 0, max_next_len = 0;
  for (int64_t i = 0; i < size(); ++i) {
    std::optional<int64_t> prev = PrevDep(rw_sets, i);
    std::optional<int64_t> next = NextDep(rw_sets, i);
    prev_strs[i] =
        prev.has_value()
            ? absl::StrFormat("prev=%03d (%d)",
                              at(*prev)->thunk_info().thunk_id.value(),
                              i - *prev)
            : "source";
    next_strs[i] =
        next.has_value()
            ? absl::StrFormat("next=%03d (%d)",
                              at(*next)->thunk_info().thunk_id.value(),
                              *next - i)
            : "sink";
    max_prev_len = std::max(max_prev_len, prev_strs[i].size());
    max_next_len = std::max(max_next_len, next_strs[i].size());
  }

  std::string result;
  for (int64_t i = 0; i < size(); ++i) {
    const std::unique_ptr<Thunk>& thunk = at(i);
    std::string description = thunk->ToString(indent + 1);
    if (description.empty()) {
      description = "(no description)";
    }
    absl::StrAppendFormat(
        &result, "%s%03d: %-*s [%-*s | %-*s] %s", indent_str,
        thunk->thunk_info().thunk_id.value(), max_thunk_kind_len,
        Thunk::KindToString(thunk->kind()), max_prev_len, prev_strs[i],
        max_next_len, next_strs[i], description);
    if (description.back() != '\n') {
      absl::StrAppend(&result, "\n");
    }
  }

  return result;
}

}  // namespace xla::gpu
