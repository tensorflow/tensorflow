/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/cpu/collectives/gloo_communicator.h"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "gloo/allgather.h"
#include "gloo/allreduce.h"
#include "gloo/context.h"
#include "gloo/math.h"
#include "gloo/transport/device.h"
#include "gloo/transport/unbound_buffer.h"
#include "gloo/types.h"
#include "xla/backends/cpu/collectives/cpu_collectives.h"
#include "xla/backends/cpu/collectives/gloo_reduce_scatter.h"
#include "xla/backends/cpu/collectives/packed_all_gather.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/future.h"
#include "xla/primitive_util.h"
#include "xla/service/collective_rendezvous.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/fingerprint.h"

namespace xla::cpu {

GlooCommunicator::GlooCommunicator(std::shared_ptr<gloo::Context> context,
                                   size_t rank, size_t num_ranks)
    : context_(std::move(context)), rank_(rank), num_ranks_(num_ranks) {}

GlooCommunicator::~GlooCommunicator() = default;

Future<> GlooCommunicator::AllGatherMany(
    absl::Span<const AllGatherBuffer> buffers, const Executor& executor) {
  if (buffers.size() <= 1) {
    return Communicator::AllGatherMany(buffers, executor);
  }
  if (num_ranks_ == 0) {
    return absl::InvalidArgumentError("All-gather requires at least one rank");
  }

  std::vector<PackedAllGather::Buffer> copies;
  copies.reserve(buffers.size());
  bool has_subbyte = false;
  for (const AllGatherBuffer& buffer : buffers) {
    if (!primitive_util::IsArrayType(buffer.dtype)) {
      return absl::InvalidArgumentError("Invalid all-gather datatype");
    }
    if (primitive_util::IsSubByteNonPredType(buffer.dtype)) {
      has_subbyte = true;
    }
    const size_t width = primitive_util::ByteWidth(buffer.dtype);
    if (width == 0 || buffer.count > buffer.send_buffer.size() / width ||
        buffer.count > buffer.recv_buffer.size() / width / num_ranks_) {
      return absl::InvalidArgumentError("Invalid all-gather buffer size");
    }
    const size_t bytes = buffer.count * width;
    if (bytes != 0 &&
        (!buffer.send_buffer.opaque() || !buffer.recv_buffer.opaque())) {
      return absl::InvalidArgumentError("Null all-gather buffer");
    }
    copies.push_back(
        {buffer.send_buffer.opaque(), buffer.recv_buffer.opaque(), bytes});
  }
  if (has_subbyte) {
    return Communicator::AllGatherMany(buffers, executor);
  }

  constexpr size_t kScratchLimit = 8 * 1024 * 1024;
  std::optional<PackedAllGather> layout =
      PackedAllGather::Create(copies, num_ranks_, kScratchLimit);
  if (!layout || layout->packet_bytes() == 0) {
    return Communicator::AllGatherMany(buffers, executor);
  }
  auto send = std::make_unique_for_overwrite<char[]>(layout->packet_bytes());
  auto receive =
      std::make_unique_for_overwrite<char[]>(layout->receive_bytes());
  ABSL_RETURN_IF_ERROR(layout->Pack(copies, send.get()));
  auto input = se::DeviceAddressBase(send.get(), layout->packet_bytes());
  auto output = se::DeviceAddressBase(receive.get(), layout->receive_bytes());
  ABSL_RETURN_IF_ERROR(
      AllGather(input, output, U8, layout->packet_bytes(), executor).Await());
  ABSL_RETURN_IF_ERROR(layout->Unpack(copies, receive.get()));
  return absl::OkStatus();
}

Future<> GlooCommunicator::AllReduceMany(
    absl::Span<const AllReduceBuffer> buffers, PrimitiveType dtype,
    ReductionKind reduction_kind, const Executor& executor) {
  if (buffers.size() <= 1) {
    return Communicator::AllReduceMany(buffers, dtype, reduction_kind,
                                       executor);
  }

  if (!primitive_util::IsArrayType(dtype)) {
    return absl::InvalidArgumentError("Invalid all-reduce datatype");
  }
  const size_t width = primitive_util::ByteWidth(dtype);
  size_t bytes = 0;
  for (const AllReduceBuffer& buffer : buffers) {
    if (buffer.count > std::numeric_limits<size_t>::max() / width ||
        buffer.count * width > buffer.send_buffer.size() ||
        buffer.count * width > buffer.recv_buffer.size()) {
      return absl::InvalidArgumentError("Invalid all-reduce buffer size");
    }
    const size_t size = buffer.count * width;
    if (size > std::numeric_limits<size_t>::max() - bytes) {
      return absl::InvalidArgumentError("All-reduce packed size overflow");
    }
    bytes += size;
  }
  if (bytes == 0) {
    return absl::OkStatus();
  }

  // Align scratch storage for any supported scalar type. Reduce in place and
  // avoid initializing storage that will be overwritten when packing inputs.
  const size_t words = bytes / sizeof(std::max_align_t) +
                       (bytes % sizeof(std::max_align_t) != 0);
  std::unique_ptr<std::max_align_t[]> scratch(new std::max_align_t[words]);
  char* scratch_data = reinterpret_cast<char*>(scratch.get());
  size_t offset = 0;
  for (const AllReduceBuffer& buffer : buffers) {
    const size_t size = buffer.count * width;
    if (size != 0) {
      std::memcpy(scratch_data + offset, buffer.send_buffer.opaque(), size);
    }
    offset += size;
  }

  // Gloo completes synchronously. Keep scratch alive until the reduction
  // succeeds, then scatter to the original destinations (which may be
  // in-place).
  se::DeviceAddressBase packed_buffer(scratch_data, bytes);
  ABSL_RETURN_IF_ERROR(AllReduce(packed_buffer, packed_buffer, dtype, bytes / width,
                            reduction_kind, executor)
                      .Await());
  offset = 0;
  for (const AllReduceBuffer& buffer : buffers) {
    const size_t size = buffer.count * width;
    if (size != 0) {
      std::memcpy(buffer.recv_buffer.opaque(), scratch_data + offset, size);
    }
    offset += size;
  }
  return absl::OkStatus();
}

uint32_t GlooCommunicator::NextTag(const RendezvousKey& key) {
  uint32_t loop_counter;
  {
    absl::MutexLock lock(mu_);
    auto it = absl::c_find_if(run_states_, [&](const RunState& state) {
      return state.run_id == key.run_id;
    });
    if (it == run_states_.end()) {
      if (run_states_.size() == kMaxTrackedRunIds) {
        run_states_.pop_back();
      }
      run_states_.insert(run_states_.begin(), RunState{key.run_id, {}});
      it = run_states_.begin();
    } else if (it != run_states_.begin()) {
      std::rotate(run_states_.begin(), it, it + 1);
      it = run_states_.begin();
    }
    loop_counter = it->loop_counters[key.op_id]++;
  }
  const int64_t values[3] = {key.op_id, key.run_id.ToInt(),
                             static_cast<int64_t>(loop_counter)};
  return tsl::Fingerprint32(
      absl::string_view(reinterpret_cast<const char*>(values), sizeof(values)));
}

template <typename T>
static absl::Status SetAllReduceOptions(ReductionKind reduction_kind,
                                        se::DeviceAddressBase input_buffer,
                                        se::DeviceAddressBase output_buffer,
                                        size_t num_elements,
                                        gloo::AllreduceOptions& options) {
  // With no separate input, Gloo reduces the output buffer in place instead of
  // first copying input to output.
  if (input_buffer.opaque() != output_buffer.opaque()) {
    options.setInput(
        reinterpret_cast<T*>(  // REINTERPRET_CAST_OK=existing code.
            input_buffer.opaque()),
        num_elements);
  }
  options.setOutput(reinterpret_cast<T*>(  // REINTERPRET_CAST_OK=existing code.
                        output_buffer.opaque()),
                    num_elements);

  using ReductionFn = void (*)(void*, const void*, const void*, size_t);

  switch (reduction_kind) {
    case ReductionKind::SUM:
      options.setReduceFunction(static_cast<ReductionFn>(&gloo::sum<T>));
      break;
    case ReductionKind::PRODUCT:
      options.setReduceFunction(static_cast<ReductionFn>(&gloo::product<T>));
      break;
    case ReductionKind::MIN:
      if constexpr (!is_complex_v<T>) {
        options.setReduceFunction(static_cast<ReductionFn>(&gloo::min<T>));
      } else {
        return absl::InvalidArgumentError(
            "MIN reduction not supported for complex types");
      }
      break;
    case ReductionKind::MAX:
      if constexpr (!is_complex_v<T>) {
        options.setReduceFunction(static_cast<ReductionFn>(&gloo::max<T>));
      } else {
        return absl::InvalidArgumentError(
            "MAX reduction not supported for complex types");
      }
      break;
  }
  return absl::OkStatus();
}

Future<> GlooCommunicator::AllReduce(se::DeviceAddressBase send_buffer,
                                     se::DeviceAddressBase recv_buffer,
                                     PrimitiveType dtype, size_t count,
                                     ReductionKind reduction_kind,
                                     const Executor& executor) {
  ABSL_ASSIGN_OR_RETURN(auto cpu_executor, CpuCollectives::TryCast(&executor));

  gloo::AllreduceOptions options(context_);
  switch (dtype) {
    case S8:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<int8_t>(reduction_kind, send_buffer,
                                                  recv_buffer, count, options));
      break;
    case PRED:
    case U8:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<uint8_t>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case S16:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<int16_t>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case U16:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<uint16_t>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case S32:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<int32_t>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case U32:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<uint32_t>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case S64:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<int64_t>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case U64:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<uint64_t>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case F16:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<gloo::float16>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case BF16:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<bfloat16>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case F32:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<float>(reduction_kind, send_buffer,
                                                 recv_buffer, count, options));
      break;
    case F64:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<double>(reduction_kind, send_buffer,
                                                  recv_buffer, count, options));
      break;
    case C64:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<std::complex<float>>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    case C128:
      ABSL_RETURN_IF_ERROR(SetAllReduceOptions<std::complex<double>>(
          reduction_kind, send_buffer, recv_buffer, count, options));
      break;
    default:
      return absl::InvalidArgumentError("Unknown datatype in allreduce");
  }
  options.setTag(NextTag(cpu_executor->rendezvous_key()));
  options.setAlgorithm(gloo::AllreduceOptions::Algorithm::RING);
  options.setTimeout(absl::ToChronoMilliseconds(cpu_executor->timeout()));

  try {
    gloo::allreduce(options);
  } catch (std::exception& e) {
    return absl::UnknownError(
        absl::StrCat("Gloo all-reduce failed: ", e.what()));
  }
  return absl::OkStatus();
}

Future<> GlooCommunicator::CollectivePermute(
    se::DeviceAddressBase send_buffer, se::DeviceAddressBase recv_buffer,
    PrimitiveType dtype, size_t count, std::optional<RankId> source_rank,
    absl::Span<const RankId> target_ranks, const Executor& executor) {
  ABSL_ASSIGN_OR_RETURN(auto cpu_executor, CpuCollectives::TryCast(&executor));
  uint32_t tag = NextTag(cpu_executor->rendezvous_key());
  const auto slot = gloo::Slot::build(kCollectivePermuteSlotPrefix, tag);
  size_t num_bytes = count * primitive_util::ByteWidth(dtype);

  try {
    std::unique_ptr<gloo::transport::UnboundBuffer> in;
    std::unique_ptr<gloo::transport::UnboundBuffer> out;
    for (RankId target : target_ranks) {
      if (target != context_->rank) {
        VLOG(1) << "send from " << context_->rank << " to " << target.value();
        if (!in) {
          in = context_->createUnboundBuffer(send_buffer.opaque(), num_bytes);
        }
        in->send(target.value(), slot);
      }
    }
    if (source_rank) {
      if (*source_rank == context_->rank) {
        std::memcpy(recv_buffer.opaque(), send_buffer.opaque(), num_bytes);
      } else {
        VLOG(1) << "recv at " << context_->rank << " from "
                << source_rank->value();
        out = context_->createUnboundBuffer(recv_buffer.opaque(), num_bytes);
        out->recv(source_rank->value(), slot);
      }
    } else {
      std::memset(recv_buffer.opaque(), 0, num_bytes);
    }
    VLOG(1) << "wait for send at " << context_->rank;
    auto deadline = absl::ToChronoTime(absl::Now() + cpu_executor->timeout());
    if (in) {
      in->waitSend(deadline);
    }
    VLOG(1) << "wait for recv at " << context_->rank;
    if (out) {
      out->waitRecv(deadline);
    }
    VLOG(1) << "done waiting at " << context_->rank;
  } catch (std::exception& e) {
    return absl::UnknownError(
        absl::StrCat("Gloo collective permute failed: ", e.what()));
  }
  return absl::OkStatus();
}

Future<> GlooCommunicator::AllToAll(
    absl::InlinedVector<se::DeviceAddressBase, 4> send_buffers,
    absl::InlinedVector<se::DeviceAddressBase, 4> recv_buffers,
    PrimitiveType dtype, size_t count, const Executor& executor) {
  // We can't use Gloo's all-to-all implementation directly because it assumes
  // that the inputs and outputs are contiguous. No big deal; it's just built
  // on top of send/recv and we can do the same as it.
  int my_rank = context_->rank;
  int world_size = context_->size;

  TF_RET_CHECK(world_size == send_buffers.size());
  TF_RET_CHECK(world_size == recv_buffers.size());

  ABSL_ASSIGN_OR_RETURN(auto cpu_executor, CpuCollectives::TryCast(&executor));
  uint32_t tag = NextTag(cpu_executor->rendezvous_key());
  size_t chunk_bytes = count * primitive_util::ByteWidth(dtype);

  try {
    const auto slot = gloo::Slot::build(gloo::kAlltoallSlotPrefix, tag);
    std::vector<std::unique_ptr<gloo::transport::UnboundBuffer>> ins(
        context_->size);
    std::vector<std::unique_ptr<gloo::transport::UnboundBuffer>> outs(
        context_->size);
    for (size_t i = 0; i < world_size; ++i) {
      if (i != my_rank) {
        ins[i] = context_->createUnboundBuffer(send_buffers[i].opaque(),
                                               chunk_bytes);
        outs[i] = context_->createUnboundBuffer(recv_buffers[i].opaque(),
                                                chunk_bytes);
      }
    }

    for (int i = 1; i < world_size; i++) {
      int send_rank = (my_rank + i) % world_size;
      int recv_rank = (my_rank + world_size - i) % world_size;
      ins[send_rank]->send(send_rank, slot);
      outs[recv_rank]->recv(recv_rank, slot);
    }

    std::memcpy(recv_buffers[my_rank].opaque(), send_buffers[my_rank].opaque(),
                chunk_bytes);

    auto deadline = absl::ToChronoTime(absl::Now() + cpu_executor->timeout());
    for (int i = 0; i < world_size; i++) {
      if (i != my_rank) {
        ins[i]->waitSend(deadline);
        outs[i]->waitRecv(deadline);
      }
    }
  } catch (std::exception& e) {
    return absl::UnknownError(
        absl::StrCat("Gloo all-to-all failed: ", e.what()));
  }
  return absl::OkStatus();
}

Future<> GlooCommunicator::AllGather(se::DeviceAddressBase send_buffer,
                                     se::DeviceAddressBase recv_buffer,
                                     PrimitiveType dtype, size_t count,
                                     const Executor& executor) {
  ABSL_ASSIGN_OR_RETURN(auto cpu_executor, CpuCollectives::TryCast(&executor));
  uint32_t tag = NextTag(cpu_executor->rendezvous_key());
  size_t chunk_bytes = count * primitive_util::ByteWidth(dtype);

  if (chunk_bytes == 0) {
    return absl::OkStatus();
  }

  gloo::AllgatherOptions options(context_);
  options.setTag(tag);
  options.setTimeout(absl::ToChronoMilliseconds(cpu_executor->timeout()));
  options.setInput(reinterpret_cast<char*>(send_buffer.opaque()), chunk_bytes);
  options.setOutput(reinterpret_cast<char*>(recv_buffer.opaque()),
                    chunk_bytes * context_->size);

  try {
    gloo::allgather(options);
  } catch (std::exception& e) {
    return absl::UnknownError(
        absl::StrCat("Gloo AllGather failed: ", e.what()));
  }
  return absl::OkStatus();
}

Future<> GlooCommunicator::ReduceScatter(se::DeviceAddressBase send_buffer,
                                         se::DeviceAddressBase recv_buffer,
                                         PrimitiveType dtype, size_t count,
                                         ReductionKind reduction_kind,
                                         const Executor& executor) {
  ABSL_ASSIGN_OR_RETURN(auto cpu_executor, CpuCollectives::TryCast(&executor));
  uint32_t tag = NextTag(cpu_executor->rendezvous_key());
  return GlooReduceScatter(context_, send_buffer, recv_buffer, dtype, count,
                           reduction_kind, cpu_executor->timeout(), tag);
}

}  // namespace xla::cpu
