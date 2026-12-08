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

#ifndef XLA_BACKENDS_GPU_RUNTIME_RNG_GET_AND_UPDATE_STATE_THUNK_H_
#define XLA_BACKENDS_GPU_RUNTIME_RNG_GET_AND_UPDATE_STATE_THUNK_H_

#include <cstdint>
#include <memory>

#include "absl/base/thread_annotations.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/per_device_state.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/runtime/buffer_use.h"
#include "xla/service/buffer_assignment.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

// Executable scoped, per physical device 128 bit RNG counter shared by all
// `RngGetAndUpdateStateThunk` instances within a `GpuExecutable`.
//
// Each non negative device ordinal owns an independent mutex and counter via
// `PerDeviceState`, supporting unknown device counts (`num_devices <= 0`) and
// sparse ordinals without cross device lock contention.
class RngState {
 public:
  // Non zero initial counter value so initial draws pass statistical tests.
  static constexpr absl::uint128 kInitialValue = 0x7012395ULL;

  explicit RngState(int num_devices = 0) : per_device_state_(num_devices) {}

  RngState(const RngState&) = delete;
  RngState& operator=(const RngState&) = delete;

  // Atomically returns the current 128 bit state for physical `device_ordinal`
  // and advances it by `delta` using 128 bit two's complement addition.
  absl::StatusOr<absl::uint128> GetAndUpdateState(int device_ordinal,
                                                  int64_t delta);

 private:
  struct DeviceState {
    absl::Mutex mu;
    absl::uint128 value ABSL_GUARDED_BY(mu) = kInitialValue;
  };

  PerDeviceState<DeviceState> per_device_state_;
};

// Executes an `rng-get-and-update-state` instruction by advancing the
// executable's host side `RngState` for the stream's physical device ordinal
// and writing the prior 128 bit `{low, high}` state into `dest` asynchronously.
class RngGetAndUpdateStateThunk : public Thunk {
 public:
  // Byte size of the 128 bit `u64[2]` state produced by
  // `rng-get-and-update-state`.
  static constexpr int64_t kStateSizeBytes = 16;

  static absl::StatusOr<std::unique_ptr<RngGetAndUpdateStateThunk>> Create(
      ThunkInfo thunk_info, BufferAllocation::Slice dest, int64_t delta,
      std::shared_ptr<RngState> rng_state);

  absl::Status ExecuteOnStream(const ExecuteParams& params) override;

  BufferAllocation::Slice dest() const { return dest_; }
  int64_t delta() const { return delta_; }
  const std::shared_ptr<RngState>& rng_state() const { return rng_state_; }

  BufferUses buffer_uses() const override {
    return {BufferUse::Write(dest_, ShapeUtil::MakeShape(U64, {2}))};
  }

  absl::StatusOr<ThunkProto> ToProto() const override;

  static absl::StatusOr<std::unique_ptr<RngGetAndUpdateStateThunk>> FromProto(
      ThunkInfo thunk_info, const RngGetAndUpdateStateThunkProto& thunk_proto,
      absl::Span<const BufferAllocation> buffer_allocations,
      std::shared_ptr<RngState> rng_state);

 private:
  RngGetAndUpdateStateThunk(ThunkInfo thunk_info, BufferAllocation::Slice dest,
                            int64_t delta, std::shared_ptr<RngState> rng_state);

  const BufferAllocation::Slice dest_;
  const int64_t delta_;
  std::shared_ptr<RngState> rng_state_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_RNG_GET_AND_UPDATE_STATE_THUNK_H_
