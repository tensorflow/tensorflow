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

#include "xla/backends/gpu/runtime/rng_get_and_update_state_thunk.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/service/buffer_assignment.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/util/safe_reinterpret_cast.h"

namespace xla::gpu {
namespace {

// Writes `state` as a 16 byte little endian `{low, high}` `u64[2]` value using
// asynchronous `Memset32` calls and one coalesced trailing `MemZero`.
absl::Status WriteStateToDevice(se::Stream* stream,
                                se::DeviceAddressBase dest_addr,
                                absl::uint128 state) {
  static_assert(std::endian::native == std::endian::little,
                "RngGetAndUpdateStateThunk requires a little endian target");
  const uint64_t low = absl::Uint128Low64(state);
  const uint64_t high = absl::Uint128High64(state);
  const std::array<uint32_t, 4> words = {
      static_cast<uint32_t>(low),
      static_cast<uint32_t>(low >> 32),
      static_cast<uint32_t>(high),
      static_cast<uint32_t>(high >> 32),
  };
  static_assert(sizeof(words) == RngGetAndUpdateStateThunk::kStateSizeBytes);

  size_t nonzero_prefix = words.size();
  while (nonzero_prefix > 0 && words[nonzero_prefix - 1] == 0) {
    --nonzero_prefix;
  }

  constexpr uint64_t kWordBytes = sizeof(uint32_t);
  for (size_t i = 0; i < nonzero_prefix; ++i) {
    se::DeviceAddressBase word_addr =
        dest_addr.GetByteSlice(i * kWordBytes, kWordBytes);
    ABSL_RETURN_IF_ERROR(stream->Memset32(&word_addr, words[i], kWordBytes));
  }
  if (nonzero_prefix < words.size()) {
    const uint64_t zero_offset = nonzero_prefix * kWordBytes;
    const uint64_t zero_bytes =
        RngGetAndUpdateStateThunk::kStateSizeBytes - zero_offset;
    se::DeviceAddressBase tail_addr =
        dest_addr.GetByteSlice(zero_offset, zero_bytes);
    ABSL_RETURN_IF_ERROR(stream->MemZero(&tail_addr, zero_bytes));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<absl::uint128> RngState::GetAndUpdateState(int device_ordinal,
                                                          int64_t delta) {
  ABSL_ASSIGN_OR_RETURN(DeviceState * device_state,
                   per_device_state_.GetOrCreate(device_ordinal));
  absl::MutexLock lock(device_state->mu);
  const absl::uint128 old_value = device_state->value;
  device_state->value += absl::uint128(delta);
  return old_value;
}

absl::StatusOr<std::unique_ptr<RngGetAndUpdateStateThunk>>
RngGetAndUpdateStateThunk::Create(ThunkInfo thunk_info,
                                  BufferAllocation::Slice dest, int64_t delta,
                                  std::shared_ptr<RngState> rng_state) {
  if (rng_state == nullptr) {
    return absl::InvalidArgumentError(
        "RngGetAndUpdateStateThunk requires a non null RngState");
  }
  if (dest.allocation() == nullptr) {
    return absl::InvalidArgumentError(
        "RngGetAndUpdateStateThunk destination slice must have an allocation");
  }
  if (dest.size() != kStateSizeBytes) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "RngGetAndUpdateStateThunk destination slice must be %d bytes, got %d",
        kStateSizeBytes, dest.size()));
  }
  if (dest.offset() < 0 || dest.allocation()->size() < kStateSizeBytes ||
      dest.offset() > dest.allocation()->size() - kStateSizeBytes) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "RngGetAndUpdateStateThunk destination slice offset %d of size %d is "
        "out of bounds for allocation of size %d",
        dest.offset(), dest.size(), dest.allocation()->size()));
  }
  return absl::WrapUnique(new RngGetAndUpdateStateThunk(
      std::move(thunk_info), dest, delta, std::move(rng_state)));
}

RngGetAndUpdateStateThunk::RngGetAndUpdateStateThunk(
    ThunkInfo thunk_info, BufferAllocation::Slice dest, int64_t delta,
    std::shared_ptr<RngState> rng_state)
    : Thunk(Kind::kRngGetAndUpdateState, std::move(thunk_info)),
      dest_(dest),
      delta_(delta),
      rng_state_(std::move(rng_state)) {}

absl::Status RngGetAndUpdateStateThunk::ExecuteOnStream(
    const ExecuteParams& params) {
  TF_RET_CHECK(params.buffer_allocations != nullptr);
  TF_RET_CHECK(params.stream != nullptr);
  se::StreamExecutor* executor = params.stream->parent();
  TF_RET_CHECK(executor != nullptr);

  if (dest_.index() < 0 || static_cast<uint64_t>(dest_.index()) >=
                               params.buffer_allocations->size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "RngGetAndUpdateStateThunk buffer allocation index %d is out of range "
        "for %d allocations",
        dest_.index(), params.buffer_allocations->size()));
  }
  const se::DeviceAddressBase base_addr =
      params.buffer_allocations->GetDeviceAddress(dest_.index());
  if (base_addr.is_null()) {
    return absl::InvalidArgumentError(
        "RngGetAndUpdateStateThunk destination device address is null");
  }
  const uint64_t offset = static_cast<uint64_t>(dest_.offset());
  const uint64_t required_bytes = static_cast<uint64_t>(kStateSizeBytes);
  if (base_addr.size() < required_bytes ||
      offset > base_addr.size() - required_bytes) {
    return absl::InvalidArgumentError(
        absl::StrFormat("RngGetAndUpdateStateThunk destination device address "
                        "of size %d is too small for offset %d and size %d",
                        base_addr.size(), dest_.offset(), kStateSizeBytes));
  }
  const se::DeviceAddressBase dest_addr =
      base_addr.GetByteSlice(offset, required_bytes);
  TF_RET_CHECK(dest_addr.size() == required_bytes);
  if (tsl::safe_reinterpret_cast<std::uintptr_t>(dest_addr.opaque()) %
          alignof(uint32_t) !=
      0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "RngGetAndUpdateStateThunk destination device address %p must be %d "
        "byte aligned",
        dest_addr.opaque(), alignof(uint32_t)));
  }

  const int device_ordinal = executor->device_ordinal();
  ABSL_ASSIGN_OR_RETURN(const absl::uint128 old_state,
                   rng_state_->GetAndUpdateState(device_ordinal, delta_));
  VLOG(3) << "RngGetAndUpdateStateThunk: device_ordinal=" << device_ordinal
          << " delta=" << delta_ << " dest=" << dest_ << " ("
          << dest_addr.opaque() << ")";
  return WriteStateToDevice(params.stream, dest_addr, old_state);
}

absl::StatusOr<ThunkProto> RngGetAndUpdateStateThunk::ToProto() const {
  ThunkProto proto;
  *proto.mutable_thunk_info() = thunk_info().ToProto();

  RngGetAndUpdateStateThunkProto* rng_proto =
      proto.mutable_rng_get_and_update_state_thunk();
  ABSL_ASSIGN_OR_RETURN(*rng_proto->mutable_dest_buffer(), dest_.ToProto());
  rng_proto->set_delta(delta_);
  return proto;
}

absl::StatusOr<std::unique_ptr<RngGetAndUpdateStateThunk>>
RngGetAndUpdateStateThunk::FromProto(
    ThunkInfo thunk_info, const RngGetAndUpdateStateThunkProto& thunk_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    std::shared_ptr<RngState> rng_state) {
  if (!thunk_proto.has_dest_buffer()) {
    return absl::InvalidArgumentError(
        "RngGetAndUpdateStateThunkProto missing dest_buffer");
  }
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice dest,
                   BufferAllocation::Slice::FromProto(thunk_proto.dest_buffer(),
                                                      buffer_allocations));
  return Create(std::move(thunk_info), dest, thunk_proto.delta(),
                std::move(rng_state));
}

}  // namespace xla::gpu
